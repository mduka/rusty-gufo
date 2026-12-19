//! Shared session state (Gufo #715): requests reserve the state they may
//! write before they take a session and wait for it in arrival order,
//! decoding requests claim more as they go and pause when they cannot, and
//! when every running request is paused the most recently admitted stops.

use super::*;

/// A decoding request claims more tokens when fewer than this many remain
/// of its claim: more than a few decode rounds between two checks
/// (`kStateLeadTokens`).
const STATE_LEAD_TOKENS: usize = 1024;

impl<R: TextModelRunner> Worker<R> {
    /// Reserves the tokens `work` claims at admission, crediting the idle
    /// live frontier it continues and reclaiming idle state when short
    /// (`ReserveState`, Gufo #1716). False when they do not fit now; an
    /// error for a request that can never fit.
    pub(super) fn reserve_state(&self, work: &mut Work<R>) -> Result<bool> {
        if work.state_ticket.is_some() {
            return Ok(true);
        }
        let Some(tokens) = self.pool.state_claim_tokens(work.prompt.len(), work.token_limit) else {
            return Err(Error::generation(
                GenerationErrorCode::InsufficientMemoryPermanent,
                format!(
                    "prompt has {} tokens but the shared session state holds at most {}",
                    work.prompt.len(),
                    self.pool.max_prompt_tokens()
                ),
            ));
        };
        let Some(ticket) = self.pool.reserve_state(
            tokens,
            &work.prompt,
            work.prompt_context.as_deref(),
            &work.lora,
            work.cache_prompt,
            work.cache_prefix_tokens,
            work.cache_capture,
        ) else {
            return Ok(false);
        };
        work.state_ticket = Some(ticket);
        Ok(true)
    }

    /// `event=state_wait`, `state_wait_end`, `state_paused`,
    /// `state_resumed` and `state_preempted` (`LogStateWait`).
    pub(super) fn log_state_wait(&self, work: &Work<R>, event: &str) {
        let prompt_tokens = work
            .runner_request
            .as_ref()
            .map_or(work.prompt.len(), |request| request.prompt_tokens());
        let mut line = format!(
            "event={event} request={} prompt_tokens={prompt_tokens} generated_tokens={} \
             chargeable_bytes={}",
            work.shared.id,
            work.result.tokens.len(),
            gufo_mem::StateLedger::process().chargeable_bytes()
        );
        if let Some(start) = work.memory_wait_start {
            let _ = write!(line, " wait_ms={}", metrics::format_general(elapsed_ms(start)));
        }
        logging::info("memory", &line);
    }

    /// Gives memory waiters their state in arrival order
    /// (`UpdateMemoryWaiters`): a later one never passes the oldest, so a
    /// long prompt is not starved by short ones. They wait as requests wait
    /// for a session, until their deadline: state frees as running requests
    /// end, and a waiter fits once nothing else runs (submission refuses one
    /// that never would).
    pub(super) fn update_memory_waiters(&self, waiting: &mut VecDeque<Box<Work<R>>>) {
        let mut index = 0;
        while index < waiting.len() {
            if !waiting[index].memory_waiting || waiting[index].is_terminal() {
                index += 1;
                continue;
            }
            match self.reserve_state(&mut waiting[index]) {
                Ok(true) => {
                    self.log_state_wait(&waiting[index], "state_wait_end");
                    waiting[index].memory_waiting = false;
                    index += 1;
                }
                Ok(false) => return,
                Err(failure) => {
                    if let Some(mut work) = waiting.remove(index) {
                        self.complete_failure(&mut work, failure);
                    }
                }
            }
        }
    }

    /// Parks `work` until its state fits when earlier requests wait for
    /// state or its own does not fit now (the shared-state step of
    /// `Admit`); an error for a request that can never fit.
    pub(super) fn wait_for_state(
        &self,
        work: &mut Work<R>,
        waiting: &VecDeque<Box<Work<R>>>,
    ) -> Result<bool> {
        if work.state_ticket.is_some() {
            return Ok(false);
        }
        let behind = waiting.iter().any(|waiter| waiter.memory_waiting);
        if !behind && self.reserve_state(work)? {
            return Ok(false);
        }
        work.memory_waiting = true;
        work.memory_wait_start = Some(Instant::now());
        self.shared.state_waits.fetch_add(1, Ordering::Relaxed);
        self.log_state_wait(work, "state_wait");
        Ok(true)
    }

    /// Keeps each decoding request's claim ahead of its position
    /// (`ExtendDecodeState`). A request whose claim cannot grow, even after
    /// reclaiming idle sessions' state, pauses in `paused` until state
    /// frees; paused requests resume first.
    pub(super) fn extend_decode_state(
        &self,
        decoding: &mut VecDeque<Box<Work<R>>>,
        paused: &mut VecDeque<Box<Work<R>>>,
    ) {
        let context = self.pool.descriptor().max_context as usize;
        let extend = |work: &Work<R>| -> bool {
            let Some(request) = work.runner_request.as_ref() else {
                return true;
            };
            let Some(account) = request.state_account() else {
                return true;
            };
            let prompt = request.prompt_tokens();
            let position = prompt + work.result.tokens.len();
            // Where this request ends: its token limit, or the context.
            let end = context.min(prompt + work.token_limit);
            let need = account.need_tokens();
            if need >= end || need >= position + STATE_LEAD_TOKENS {
                return true;
            }
            self.pool.extend_state(
                request,
                &work.lora,
                end.min(position + TextRunnerPool::<R>::STATE_DECODE_TOKENS),
            )
        };
        let mut index = 0;
        while index < paused.len() {
            if self.complete_if_stopped(&mut paused[index]) {
                paused.remove(index);
                continue;
            }
            if !extend(&paused[index]) {
                index += 1;
                continue;
            }
            if let Some(mut work) = paused.remove(index) {
                self.log_state_wait(&work, "state_resumed");
                work.memory_wait_start = None;
                self.enter_runnable(&mut work);
                work.decode_due = true;
                decoding.push_back(work);
            }
        }
        let mut index = 0;
        while index < decoding.len() {
            if extend(&decoding[index]) {
                index += 1;
                continue;
            }
            if let Some(mut work) = decoding.remove(index) {
                work.memory_wait_start = Some(Instant::now());
                self.shared.state_pauses.fetch_add(1, Ordering::Relaxed);
                self.log_state_wait(&work, "state_paused");
                // A paused row of the grouped round's unserved prefix leaves
                // it.
                let ordinary = self.ordinary_remaining.get();
                if index < ordinary {
                    self.ordinary_remaining.set(ordinary - 1);
                }
                self.leave_runnable(&mut work);
                paused.push_back(work);
            }
        }
    }

    /// When every running request is paused for state, none can free any:
    /// stops the most recently admitted one, retryably, so the others
    /// continue (`PreemptForState`).
    pub(super) fn preempt_for_state(&self, paused: &mut VecDeque<Box<Work<R>>>) {
        let Some(youngest) = paused
            .iter()
            .enumerate()
            .max_by_key(|(_, work)| work.shared.id)
            .map(|(index, _)| index)
        else {
            return;
        };
        let Some(mut work) = paused.remove(youngest) else {
            return;
        };
        self.shared.state_preemptions.fetch_add(1, Ordering::Relaxed);
        metrics::metrics().request_preemptions.add(1);
        self.log_state_wait(&work, "state_preempted");
        self.complete_failure(
            &mut work,
            Error::generation(
                GenerationErrorCode::MemoryPressure,
                "stopped to free shared session state for older requests",
            ),
        );
    }
}
