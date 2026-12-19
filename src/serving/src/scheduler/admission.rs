//! Admitting queued requests: shared prefixes, waiting for published
//! checkpoints, and acquiring a session.

use super::*;

impl<R: TextModelRunner> Worker<R> {
    /// Aligns a replayed answer to the frontier that sampled it
    /// (`AlignToLiveFrontier`). Admission runs after earlier requests on
    /// this scheduler committed their frontiers, so an immediate retry after
    /// a cancelled stream sees the cancelled frontier whenever its HTTP
    /// request arrived.
    pub(super) fn align_to_live_frontier(&self, work: &mut Work<R>) {
        let Some(chat_template) = work.align_frontier.take() else {
            return;
        };
        if !self.pool.align_to_live_frontier(
            &mut work.prompt,
            &mut work.prompt_context,
            work.lora.selection(),
            &mut work.cache_prefix_tokens,
            chat_template,
        ) {
            return;
        }
        // The aligned prompt stays below the context; keep its output room.
        let context = self.pool.descriptor().max_context as usize;
        work.result.prompt_tokens = work.prompt.len();
        work.token_limit = work.token_limit.min(context.saturating_sub(work.prompt.len()));
        work.shared.prompt_tokens.store(work.prompt.len(), Ordering::Relaxed);
        work.shared.token_limit.store(work.token_limit, Ordering::Relaxed);
    }

    /// Parks a cold request behind a resident one still prefilling the
    /// longest prefix both prompts share: that request publishes a checkpoint
    /// there, which this one restores instead of prefilling the same tokens
    /// in lockstep. Prefill runs one request at a time, so waiting costs
    /// nothing.
    pub(super) fn wait_for_shared_prefix(
        &self,
        work: &mut Work<R>,
        prefilling: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
        waiting: usize,
    ) -> bool {
        if std::mem::replace(&mut work.prefix_considered, true)
            || !work.cache_prompt
            // Parked requests hold no runner lease; bound their reservations
            // like admitted ones.
            || waiting + 1 >= self.pool.capacity()
        {
            return false;
        }
        let input = work.cache_inputs().map_or_else(InputIdentity::default, |inputs| {
            InputIdentity { complete: inputs.cache_identity(), prefixes: inputs.cache_prefixes() }
        });
        let mut leader: Option<&mut Box<Work<R>>> = None;
        let mut common = 0;
        for resident in prefilling.iter_mut().chain(capturing.iter_mut()) {
            let Some(request) =
                resident.runner_request.as_ref().filter(|r| r.is_active() && !r.prefill_complete())
            else {
                continue;
            };
            // A read-only resident shares no checkpoint, and another
            // selection's checkpoint is no prefix of this prompt's.
            if resident.shared.is_terminal()
                || !resident.cache_capture
                || resident.lora.selection() != work.lora.selection()
            {
                continue;
            }
            let shared =
                work.prompt.iter().zip(request.prompt()).take_while(|(a, b)| a == b).count();
            if shared <= common
                || shared <= request.prefill_position()
                || input.at(shared) != request.input_identity(shared)
            {
                continue;
            }
            common = shared;
            leader = Some(resident);
        }
        let Some(leader) = leader.filter(|_| common >= SHARED_PREFIX_MIN_TOKENS) else {
            return false;
        };
        // A longer retained prefix, such as the conversation's previous
        // turn, already beats waiting for a peer.
        let cached = self.pool.cached_prefix_tokens(
            &work.prompt,
            work.prompt_context.as_deref(),
            &work.lora,
        );
        if common < cached + SHARED_PREFIX_MIN_TOKENS {
            return false;
        }
        let Some(request) = leader.runner_request.as_mut() else {
            return false;
        };
        let position = request.share_checkpoint(common);
        if position < cached + SHARED_PREFIX_MIN_TOKENS {
            return false;
        }
        work.prefix_leader = Some(leader.shared.clone());
        work.prefix_position = position;
        work.prefix_wait_start = Some(Instant::now());
        true
    }

    /// Whether a parked request may resume: its leader's checkpoint is
    /// retained, or the leader can no longer publish it.
    pub(super) fn shared_prefix_settled(
        &self,
        work: &Work<R>,
        prefilling: &VecDeque<Box<Work<R>>>,
        capturing: &VecDeque<Box<Work<R>>>,
    ) -> bool {
        let Some(leader) = &work.prefix_leader else {
            return true;
        };
        let Some(request) = prefilling
            .iter()
            .chain(capturing.iter())
            .find(|w| Arc::ptr_eq(&w.shared, leader))
            .and_then(|w| w.runner_request.as_ref())
            .filter(|r| r.is_active())
        else {
            return true;
        };
        if leader.is_terminal()
            || request.prefill_complete()
            || request.prefill_position() > work.prefix_position
        {
            return true;
        }
        request.prefill_position() == work.prefix_position
            && self.pool.cached_prefix_tokens(
                &work.prompt,
                work.prompt_context.as_deref(),
                &work.lora,
            ) >= work.prefix_position
    }

    /// Drops stopped parked requests and releases settled ones; released
    /// requests are admitted before newer queued ones, in arrival order.
    /// Parks a request whose prompt extends a checkpoint still being
    /// written to disk when the saving exceeds
    /// [`PendingPublication::MINIMUM_GAIN_TOKENS`] (`PendingPublication`):
    /// at most as long as prefilling that saving takes at the recent rate.
    pub(super) fn wait_for_publication(&self, work: &mut Work<R>) -> bool {
        // Unlike a shared-prefix wait no resident leader is needed: admission
        // already left this request a session to reserve while parked.
        if std::mem::replace(&mut work.publication_considered, true) || !work.cache_prompt {
            return false;
        }
        let context = work.prompt_context.as_deref();
        let Some(pending) = self.pool.pending_publication(&work.prompt, context, &work.lora, None)
        else {
            return false;
        };
        let id = work.shared.id;
        let Some(limit) = self.publication_estimate.limit(pending.gain()) else {
            logging::info(
                "cache",
                &format!(
                    "event=publication_wait request={id} stage=skip checkpoint_id={} \
                     pending_tokens={} available_tokens={} release=no_estimate",
                    pending.checkpoint_id, pending.pending_tokens, pending.available_tokens
                ),
            );
            return false;
        };
        logging::info(
            "cache",
            &format!(
                "event=publication_wait request={id} stage=start checkpoint_id={} \
                 pending_tokens={} available_tokens={} limit_ms={:.1}",
                pending.checkpoint_id,
                pending.pending_tokens,
                pending.available_tokens,
                limit.as_secs_f64() * 1e3
            ),
        );
        work.publication = Some(PublicationWait {
            checkpoint_id: pending.checkpoint_id,
            pending_tokens: pending.pending_tokens,
            limit,
            start: Instant::now(),
        });
        true
    }

    /// Releases a request parked for a publication once its checkpoint is
    /// written (`not_pending`), the prefix is available otherwise
    /// (`available`), or the wait costs as much as the prefill it saves
    /// (`cost_bound`, at most `cap`).
    pub(super) fn update_publication_wait(&self, work: &mut Work<R>) {
        let Some(wait) = &mut work.publication else {
            return;
        };
        let context = work.prompt_context.as_deref();
        let available = self.pool.cached_prefix_tokens(&work.prompt, context, &work.lora);
        let pending = self.pool.pending_publication(
            &work.prompt,
            context,
            &work.lora,
            Some(wait.checkpoint_id),
        );
        if let Some(limit) = pending.and_then(|p| {
            self.publication_estimate
                .limit(PendingPublication { available_tokens: available, ..p }.gain())
        }) {
            wait.limit = wait.limit.min(limit);
        }
        let waited = wait.start.elapsed();
        let release = if pending.is_none() {
            "not_pending"
        } else if available >= wait.pending_tokens {
            "available"
        } else if waited >= wait.limit {
            // Its write is not worth waiting for longer: admission does not
            // wait for it again.
            work.publication_exhausted = wait.checkpoint_id;
            if wait.limit >= PublicationWaitEstimate::MAXIMUM_WAIT { "cap" } else { "cost_bound" }
        } else {
            return;
        };
        logging::info(
            "cache",
            &format!(
                "event=publication_wait request={} stage=end checkpoint_id={} \
                 pending_tokens={} available_tokens={available} limit_ms={:.1} wait_ms={:.1} \
                 release={release}",
                work.shared.id,
                wait.checkpoint_id,
                wait.pending_tokens,
                wait.limit.as_secs_f64() * 1e3,
                waited.as_secs_f64() * 1e3
            ),
        );
        work.publication = None;
    }

    /// How long work beside running decoders and captures may stop them
    /// before it runs beside them; `Duration::MAX` when nothing runs. The
    /// pool runs a restore's copies beside them only with a copy engine
    /// ([`Self::restore_beside_after`]), but its wait for a disk write
    /// always (Gufo #1480).
    pub(super) fn beside_after(&self, decoders: usize) -> Duration {
        if decoders == 0 {
            return Duration::MAX;
        }
        self.restore_beside_decoders_after
            .max(self.decode_round_estimate(decoders).mul_f64(self.restore_beside_rounds))
    }

    /// [`Self::beside_after`] for a restore's copies; `Duration::MAX` also
    /// when restores copy where decode work holds them up.
    pub(super) fn restore_beside_after(&self, decoders: usize) -> Duration {
        if !self.pool.restores_beside_decode() {
            return Duration::MAX;
        }
        self.beside_after(decoders)
    }

    /// Parks a request, once, while others run and its checkpoint is only
    /// on disk, until a worker has read it into the page cache: the restore
    /// runs on this thread and stops every resident request while it reads.
    /// A restore that would copy beside running work (`beside_after`) reads
    /// its files there instead, when nothing else waits.
    pub(super) fn wait_for_disk_warm(
        &self,
        work: &mut Work<R>,
        busy: bool,
        alone: bool,
        beside_after: Duration,
    ) -> bool {
        if !work.cache_prompt || work.disk_warm_start.is_some() || !busy {
            return false;
        }
        work.disk_warm_start = Some(Instant::now());
        let Some(warm) = self.pool.warm_disk(
            &work.prompt,
            work.prompt_context.as_deref(),
            &work.lora,
            work.cache_prefix_tokens,
            if alone { beside_after } else { Duration::MAX },
        ) else {
            return false;
        };
        if warm.load(Ordering::Acquire) {
            return false;
        }
        work.disk_warm = Some(warm);
        true
    }

    /// Releases a request parked for its disk warm-up once the files are
    /// read, or once nothing else runs: restoring then stops no one.
    fn update_disk_warm(&self, work: &mut Work<R>, busy: bool) {
        let Some(warm) = &work.disk_warm else {
            return;
        };
        let read = warm.load(Ordering::Acquire);
        if busy && !read {
            return;
        }
        logging::info(
            "cache",
            &format!(
                "event=disk_warm_wait request={} read={} wait_ms={:.6}",
                work.shared.id,
                u8::from(read),
                work.disk_warm_start.map_or(0.0, elapsed_ms)
            ),
        );
        work.disk_warm = None;
    }

    pub(super) fn update_waiting(
        &self,
        waiting: &mut VecDeque<Box<Work<R>>>,
        prefilling: &VecDeque<Box<Work<R>>>,
        capturing: &VecDeque<Box<Work<R>>>,
        busy: bool,
    ) {
        let mut index = 0;
        while index < waiting.len() {
            if self.complete_if_stopped(&mut waiting[index]) {
                waiting.remove(index);
                continue;
            }
            if waiting[index].prefix_leader.is_some()
                && self.shared_prefix_settled(&waiting[index], prefilling, capturing)
            {
                let work = &mut waiting[index];
                work.result.shared_prefix_wait_ms = work.prefix_wait_start.map_or(0.0, elapsed_ms);
                work.prefix_leader = None;
            }
            self.update_disk_warm(&mut waiting[index], busy);
            self.update_publication_wait(&mut waiting[index]);
            index += 1;
        }
    }

    /// Admits queued and released requests while sessions are free;
    /// `paused` requests (shared session state) hold sessions too.
    pub(super) fn admit(
        &mut self,
        prefilling: &mut VecDeque<Box<Work<R>>>,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
        waiting: &mut VecDeque<Box<Work<R>>>,
        paused: usize,
    ) {
        let busy = |prefilling: &VecDeque<Box<Work<R>>>,
                    decoding: &VecDeque<Box<Work<R>>>,
                    capturing: &VecDeque<Box<Work<R>>>| {
            !prefilling.is_empty() || !decoding.is_empty() || !capturing.is_empty()
        };
        self.update_waiting(waiting, prefilling, capturing, busy(prefilling, decoding, capturing));
        let shared_state = self.pool.shared_state();
        if shared_state {
            self.update_memory_waiters(waiting);
        }
        // Captures keep their runner lease until decoding resumes, and
        // paused requests theirs until they resume.
        while !self.stop_requested()
            && prefilling.len() + decoding.len() + capturing.len() + paused < self.pool.capacity()
        {
            let released = waiting.iter().position(|w| {
                w.prefix_leader.is_none()
                    && w.publication.is_none()
                    && w.disk_warm.is_none()
                    && !w.memory_waiting
            });
            let mut work = match released.and_then(|index| waiting.remove(index)) {
                Some(work) => work,
                None => {
                    // Parked requests already reserve a visible session; they
                    // resume in place, but new arrivals respect it.
                    if prefilling.len() + decoding.len() + capturing.len() + waiting.len() + paused
                        >= self.pool.capacity()
                    {
                        return;
                    }
                    let Some(work) = self.pop_queued() else {
                        return;
                    };
                    work
                }
            };
            if self.complete_if_stopped(&mut work) {
                continue;
            }
            self.align_to_live_frontier(&mut work);
            // A restore runs beside decoders and captures
            // (`run_beside_decoders`) where its copies run on a copy engine
            // and it would take `beside_after` or longer, but holds up other
            // prompts' prefill and admission: when any wait or prefill, or
            // the restore would stop running work, read its files first so
            // they proceed meanwhile.
            let beside_after = self.beside_after(decoding.len() + capturing.len());
            let restore_beside_after = self.restore_beside_after(decoding.len() + capturing.len());
            let alone = prefilling.is_empty() && waiting.is_empty() && self.queued_count() == 0;
            if self.wait_for_shared_prefix(&mut work, prefilling, capturing, waiting.len())
                || self.wait_for_publication(&mut work)
                || self.wait_for_disk_warm(
                    &mut work,
                    busy(prefilling, decoding, capturing),
                    alone,
                    restore_beside_after,
                )
            {
                waiting.push_back(work);
                continue;
            }
            // Shared session state: reserve the tokens this request may
            // write, or wait behind earlier waiters until they fit.
            if shared_state {
                match self.wait_for_state(&mut work, waiting) {
                    Ok(false) => {}
                    Ok(true) => {
                        waiting.push_back(work);
                        continue;
                    }
                    Err(failure) => {
                        self.complete_failure(&mut work, failure);
                        continue;
                    }
                }
            }
            // Decoders paused for shared state keep their sessions too.
            let resident = prefilling.len() + decoding.len() + capturing.len() + paused;
            if let Err(failure) =
                self.acquire(&mut work, resident, beside_after, decoding, capturing)
            {
                self.complete_failure(&mut work, failure);
                continue;
            }
            if work.is_terminal() {
                continue;
            }
            if work.prefill_complete() {
                work.decode_due = true;
                decoding.push_back(work);
            } else {
                // The policy picks the order; it ages from here.
                work.prefill_mark = self.prefilled_tokens;
                prefilling.push_back(work);
            }
        }
    }

    /// Leases a session for `work`. A restore that would take
    /// `beside_after` or longer copies beside `decoding` and `capturing`,
    /// which keep stepping meanwhile.
    pub(super) fn acquire(
        &mut self,
        work: &mut Work<R>,
        resident: usize,
        beside_after: Duration,
        decoding: &mut VecDeque<Box<Work<R>>>,
        capturing: &mut VecDeque<Box<Work<R>>>,
    ) -> Result<()> {
        let weak: Weak<RequestShared> = Arc::downgrade(&work.shared);
        let stop = self.shared.stop.clone();
        let check: CancellationCheck = Arc::new(move || {
            stop.load(Ordering::Acquire)
                || weak
                    .upgrade()
                    .is_none_or(|r| r.cancellation_requested() || r.deadline_exceeded())
        });
        let pool = self.pool.clone();
        let this = &mut *self;
        // A restore's copies use restore streams only, and a wait for a disk
        // write uses none, so running decoders keep stepping while they run.
        // That wait does not poll its cancellation: between the rounds,
        // wake it once this request is cancelled.
        let wake_pool = pool.clone();
        let wake_check = check.clone();
        let mut beside_decoders = (beside_after != Duration::MAX).then_some(
            move |estimate: Duration,
                  copies: &mut (dyn FnMut() -> gufo_cache::Result<()> + Send)| {
                if estimate < beside_after {
                    copies()
                } else {
                    let mut woken = false;
                    this.run_beside_decoders(copies, decoding, capturing, &mut || {
                        if !woken && wake_check() {
                            woken = true;
                            wake_pool.wake_write_waits();
                        }
                    })
                }
            },
        );
        let request = pool.acquire_restoring(
            std::mem::take(&mut work.prompt),
            AcquireOptions {
                sampling: work.sampling.clone(),
                is_cancelled: Some(check),
                context: work.prompt_context.take(),
                reuse_prompt: work.cache_prompt,
                persist: work.cache_persist,
                capture: work.cache_capture,
                cache_prefix_tokens: work.cache_prefix_tokens,
                shared_prefix_tokens: work.shared_prefix_tokens,
                stop_at_eos: work.stop_at_eos,
                // What the session does not claim returns to the budget.
                state: work.state_ticket.take(),
                // A publication wait that ran out already decided how long
                // its write is worth: admission does not wait for it again.
                // One released for a small remaining gain (`available`) or
                // without an estimate leaves the decision to the cache's own
                // cost bound.
                waited_checkpoint: work.publication_exhausted,
                lora: work.lora.clone(),
            },
            beside_decoders.as_mut().map(|run| run as crate::pool::RestoreRunner<'_>),
        )?;
        // Each admission may restore or capture a checkpoint of its own.
        self.advance_progress();
        if !request.is_active() {
            self.complete_cancelled(work);
            return Ok(());
        }
        let result = &mut work.result;
        result.component_cache = request.component_cache_metrics();
        result.cache_hit = request.cache_hit();
        let lookup = request.cache_lookup();
        result.cache_miss_reason = lookup.miss_reason.into();
        result.cache_common_prefix_tokens = lookup.common_prefix_tokens;
        result.cache_checkpoint_tokens = lookup.checkpoint_tokens;
        result.cached_prompt_tokens = request.cached_prompt_tokens();
        let m = metrics::metrics();
        m.logical_prompt_tokens.add(result.prompt_tokens as u64);
        if work.cache_prompt {
            m.prefix_cache_queries.add(result.prompt_tokens as u64);
            m.prefix_cache_hits.add(result.cached_prompt_tokens.min(result.prompt_tokens) as u64);
        }
        work.shared.live_cached_prompt_tokens.store(result.cached_prompt_tokens, Ordering::Relaxed);
        result.cache_restore_bytes = request.cache_restore_bytes();
        result.cache_restore_ms = request.cache_restore_ms();
        result.cache_disk_hit = request.cache_disk_hit();
        result.incremental_prefill_supported = self.incremental_prefill_supported;
        result.queue_ms = elapsed_ms(work.request_start);
        m.queue_seconds.observe(result.queue_ms / 1e3);
        result.resident_requests_at_admission = resident + 1;
        let prefill_complete = request.prefill_complete();
        work.runner_request = Some(request);
        self.enter_runnable(work);
        work.publish_admission();
        work.publish_prompt_progress();
        work.shared.set_phase(TextRequestPhase::Admitted);
        work.shared.set_phase(if prefill_complete {
            TextRequestPhase::DecodeReady
        } else {
            TextRequestPhase::Prefilling
        });
        Ok(())
    }
}
