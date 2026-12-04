//! The scheduler over a runner served through the component cache: the
//! cache-related cases of Gufo v0.34.0
//! `tests/cli/text_generation_scheduler_test.cpp` (shared prefixes, the
//! component report in the result) and the caller side of #1158 (a replayed
//! answer re-tokenized differently continues the live frontier).

mod component_fixture;
mod fake_cache;

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use component_fixture::{FakeRunner, Hooks, lock};
use gufo_cache::testing::FakeSlot;
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{Result, TextPrefillStep, TextRunnerDescriptor, Token};
use gufo_serve::backend::GenerationResult;
use gufo_serve::pool::TextRunnerPool;
use gufo_serve::scheduler::{
    RequestMetadata, SchedulerRequest, TextGenerationScheduler, TextSchedulerPolicy,
};

type Scheduler = TextGenerationScheduler<FakeRunner>;

fn scheduler(runner: FakeRunner, sessions: usize) -> (Arc<FakeRunner>, Scheduler) {
    let runner = Arc::new(runner);
    let pool = Arc::new(TextRunnerPool::new(runner.clone(), sessions, None).expect("pool"));
    let scheduler =
        TextGenerationScheduler::new(pool, TextSchedulerPolicy::default()).expect("scheduler");
    (runner, scheduler)
}

fn submit(scheduler: &Scheduler, prompt: &[Token], max_tokens: usize) -> SchedulerRequest {
    scheduler
        .submit_simple(prompt.to_vec(), max_tokens, 0.0)
        .expect("submit")
}

fn wait(request: &mut SchedulerRequest) -> GenerationResult {
    request.wait(None).expect("wait")
}

/// `shared` tokens common to every prompt, then `tail` tokens from
/// `tail_start`.
fn shared_prompt(shared: usize, tail_start: Token, tail: usize) -> Vec<Token> {
    (0..shared as Token)
        .map(|t| t + 1)
        .chain((0..tail as Token).map(|t| tail_start + t))
        .collect()
}

/// The first prefill step blocks until released; every step prefills at
/// most 256 tokens, so a long prompt stays resident while others arrive.
#[derive(Default)]
struct Gate {
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    entered: bool,
    released: bool,
}

impl Gate {
    fn wait_entered(&self) {
        let guard = lock(&self.state);
        let (guard, timeout) = self
            .changed
            .wait_timeout_while(guard, Duration::from_secs(5), |s| !s.entered)
            .expect("gate");
        assert!(!timeout.timed_out() && guard.entered, "prefill started");
    }

    fn release(&self) {
        lock(&self.state).released = true;
        self.changed.notify_all();
    }
}

struct GatedPrefill(Arc<Gate>);

impl Hooks for GatedPrefill {
    fn prefill(
        &self,
        runner: &FakeRunner,
        state: &mut FakeSlot,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> Option<Result<TextPrefillStep>> {
        let gate = &self.0;
        let mut guard = lock(&gate.state);
        if !guard.entered {
            guard.entered = true;
            gate.changed.notify_all();
            while !guard.released {
                guard = gate.changed.wait(guard).expect("gate");
            }
        }
        drop(guard);
        Some(runner.default_prefill(state, prompt, offset, budget.min(256)))
    }
}

/// Concurrent prompts sharing a long prefix prefill it once: arrivals wait
/// for the leader's checkpoint and restore it
/// (`TestConcurrentSharedPrefixesPrefillOnce`).
#[test]
fn concurrent_shared_prefixes_prefill_once() {
    let gate = Arc::new(Gate::default());
    let (_runner, scheduler) = scheduler(FakeRunner::with_hooks(GatedPrefill(gate.clone())), 4);
    let leader_prompt = shared_prompt(1200, 7000, 100);
    let mut leader = submit(&scheduler, &leader_prompt, 2);
    gate.wait_entered();
    // While the leader prefills: an identical prompt, one diverging after
    // the shared system prompt, and one sharing too little to wait for.
    let mut identical = submit(&scheduler, &leader_prompt, 2);
    let mut diverging = submit(&scheduler, &shared_prompt(1200, 8000, 100), 2);
    let mut unrelated = submit(&scheduler, &shared_prompt(100, 9000, 900), 2);
    std::thread::sleep(Duration::from_millis(50));
    gate.release();
    let a = wait(&mut leader);
    let b = wait(&mut identical);
    let d = wait(&mut diverging);
    let e = wait(&mut unrelated);
    assert_eq!(
        b.tokens, a.tokens,
        "an identical prompt continues identically"
    );
    assert!(
        a.prefill_tokens == 1300 && a.shared_prefix_wait_ms == 0.0,
        "the leader prefills its prompt without waiting"
    );
    assert!(
        b.cached_prompt_tokens == 1299 && b.prefill_tokens == 1 && b.shared_prefix_wait_ms > 0.0,
        "an identical arrival restores the leader's last prefill position: {} {} {}",
        b.cached_prompt_tokens,
        b.prefill_tokens,
        b.shared_prefix_wait_ms
    );
    assert!(
        d.cached_prompt_tokens == 1200 && d.prefill_tokens == 100 && d.shared_prefix_wait_ms > 0.0,
        "a diverging arrival restores the shared prefix and prefills its tail: {} {} {}",
        d.cached_prompt_tokens,
        d.prefill_tokens,
        d.shared_prefix_wait_ms
    );
    assert!(
        e.cached_prompt_tokens == 0 && e.prefill_tokens == 1000 && e.shared_prefix_wait_ms == 0.0,
        "a short shared prefix is prefilled without waiting"
    );
    for result in [&a, &b, &d, &e] {
        let report = result.component_cache.as_ref().expect("component report");
        assert_eq!(
            report.prefilled, result.prefill_tokens,
            "the report counts this request's prefill"
        );
    }
}

/// Every finished request carries the component cache's report, and a
/// follow-up reuses the conversation's live frontier. A capped reply whose
/// state is retained executes its final token, so the frontier covers the
/// whole reply (Gufo #1248).
#[test]
fn results_carry_the_component_report() {
    let (_runner, scheduler) = scheduler(FakeRunner::default(), 2);
    let prompt: Vec<Token> = (1..=40).collect();
    let first = wait(&mut submit(&scheduler, &prompt, 4));
    let report = first.component_cache.as_ref().expect("component report");
    assert_eq!(report.prefilled, 40);
    assert!(report.captures >= 1, "the prompt was checkpointed");
    let mut follow_up = prompt.clone();
    follow_up.extend_from_slice(&first.tokens);
    follow_up.extend_from_slice(&[500, 501]);
    let second = wait(&mut submit(&scheduler, &follow_up, 2));
    assert!(second.cache_hit, "the follow-up reuses the conversation");
    assert_eq!(
        second.cached_prompt_tokens, 44,
        "the live frontier holds every generated token of the capped reply"
    );
    let report = second.component_cache.as_ref().expect("component report");
    assert_eq!(report.prefilled, 2, "only the new turn is prefilled");
}

/// Pieces of a fake vocabulary where one token can spell two others.
#[derive(Default)]
struct Spelling {
    merged: Mutex<HashMap<Token, Vec<Token>>>,
}

impl Spelling {
    fn piece(&self, token: Token, out: &mut Vec<u8>) {
        match lock(&self.merged).get(&token) {
            Some(parts) => {
                for &part in parts {
                    out.extend_from_slice(format!("<{part}>").as_bytes());
                }
            }
            None => out.extend_from_slice(format!("<{token}>").as_bytes()),
        }
    }
}

struct ExactText(Arc<Spelling>);

impl Hooks for ExactText {
    fn descriptor(
        &self,
        _runner: &FakeRunner,
        mut base: TextRunnerDescriptor,
    ) -> TextRunnerDescriptor {
        base.capabilities.incremental_text_is_exact = true;
        base
    }

    fn decode(&self, tokens: &[Token]) -> Option<Result<Vec<u8>>> {
        let mut text = Vec::new();
        for &token in tokens {
            self.0.piece(token, &mut text);
        }
        Some(Ok(text))
    }
}

/// A client replays the previous answer as text, and the next prompt's
/// tokenization of it splits it differently from the sampled tokens; the
/// scheduler aligns the prompt to the idle live frontier before admission,
/// so the conversation continues there (#1154/#1158).
#[test]
fn retokenized_answer_continues_the_live_frontier() {
    let spelling = Arc::new(Spelling::default());
    let (_runner, scheduler) = scheduler(FakeRunner::with_hooks(ExactText(spelling.clone())), 2);
    let prompt: Vec<Token> = (1..=40).collect();
    let first = wait(&mut submit(&scheduler, &prompt, 3));
    // The live frontier holds the prompt and the three generated tokens (a
    // retained capped reply executes its final token); spell the first two
    // as one token in the replay.
    let merged: Token = 999_999;
    lock(&spelling.merged).insert(merged, first.tokens[..2].to_vec());
    let mut replay = prompt.clone();
    replay.push(merged);
    replay.push(first.tokens[2]);
    replay.extend_from_slice(&[600, 601, 602]);
    let request = scheduler
        .submit(
            replay,
            2,
            &SamplingConfig::default(),
            None,
            false,
            RequestMetadata::default(),
        )
        .expect("submit");
    let mut request = request;
    let second = wait(&mut request);
    assert!(second.cache_hit, "the replay reuses the conversation");
    assert_eq!(
        second.cached_prompt_tokens, 43,
        "the replayed answer continues the live frontier, not the prompt checkpoint"
    );
    assert_eq!(
        second.prompt_tokens, 46,
        "the replay took the frontier's two tokens for its one"
    );
}
