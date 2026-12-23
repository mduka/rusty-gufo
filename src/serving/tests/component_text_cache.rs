//! Port of `tests/cli/component_text_cache_test.cpp`: the component cache
//! and the runner pool's component path, on gufo-cache's fake adapter.

mod component_fixture;
mod fake_cache;

use std::sync::atomic::Ordering;
use std::sync::{Arc, Once};

use gufo_cache::ResourceCategory;
use gufo_cache::testing::{DRAFT, TARGET};
use gufo_core::text::Token;
use gufo_serve::component_text_cache::{ComponentLease, ComponentTextCache};
use gufo_serve::continuation_types::SnapshotPurpose;
use gufo_serve::text_lora::RequestLora;

use component_fixture::FakeRunner;

fn iota(count: usize, first: Token) -> Vec<Token> {
    (0..count as Token).map(|i| first + i).collect()
}

fn cache(runner: &Arc<FakeRunner>, sessions: usize) -> ComponentTextCache<FakeRunner> {
    ComponentTextCache::new(runner.clone(), sessions, 1 << 22, None, false, 0, true)
        .expect("component cache")
}

fn acquire(
    cache: &ComponentTextCache<FakeRunner>,
    prompt: &[Token],
    reuse: bool,
) -> ComponentLease<FakeRunner> {
    cache
        .acquire(prompt, None, None, reuse, 0, true, true)
        .expect("acquire")
        .expect("not cancelled")
}

fn append(runner: &FakeRunner, lease: &mut ComponentLease<FakeRunner>, tokens: &[Token]) {
    runner.adapter().append(lease.state_mut().expect("state"), tokens, tokens).expect("append");
}

fn hash(runner: &FakeRunner, lease: &ComponentLease<FakeRunner>) -> u64 {
    runner.adapter().recurrent_hash(lease.state().expect("state"))
}

/// Reserves and publishes a continuation checkpoint of the current
/// frontier for `tokens`.
fn publish(lease: &mut ComponentLease<FakeRunner>, tokens: &[Token]) -> usize {
    let bytes = lease.capture_bytes().expect("capture bytes");
    assert!(lease.try_reserve_snapshot(
        bytes,
        tokens.len(),
        false,
        SnapshotPurpose::Continuation,
        tokens
    ));
    let snapshot = lease.capture().expect("capture");
    lease.publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false).expect("publish")
}

fn guard_rows(runner: &FakeRunner, lease: &mut ComponentLease<FakeRunner>, rows: usize) {
    let adapter = runner.adapter();
    let state = lease.state_mut().expect("state");
    adapter.guard_rows(state, TARGET, 0, rows as u64).expect("guard target");
    adapter.guard_rows(state, DRAFT, 0, rows as u64).expect("guard draft");
}

fn reserved_assigned(lease: &ComponentLease<FakeRunner>) -> usize {
    lease.metrics().ledger.reserved_bytes[ResourceCategory::BackingAssigned.index()]
}

/// The slot a lease executes, as an address for identity checks.
fn slot_id(lease: &ComponentLease<FakeRunner>) -> usize {
    lease.state().expect("state") as *const _ as usize
}

#[test]
fn cold_acquire_resets_once() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 1);
    let prompt = [1, 2, 3];
    let mut first = acquire(&cache, &prompt, true);
    assert_eq!(runner.adapter().invalidations(), 1);
    append(&runner, &mut first, &prompt);
    first.commit(prompt.to_vec(), None, prompt.to_vec()).expect("commit");
    let second = acquire(&cache, &prompt, false);
    assert!(!second.cache_hit());
    assert_eq!(runner.adapter().invalidations(), 2);
}

fn cold_assignment_avoids_draining_cancelled_slot(deep: bool) {
    let runner = Arc::new(FakeRunner::default());
    runner.defer_idle.store(true, Ordering::Relaxed);
    let cache = cache(&runner, 2);
    let prompt = iota(if deep { 4096 } else { 3 }, 1);
    let mut completed = acquire(&cache, &prompt, true);
    let ready_slot = slot_id(&completed);
    append(&runner, &mut completed, &prompt);
    let expected = hash(&runner, &completed);
    if deep {
        assert!(publish(&mut completed, &prompt) != 0);
        guard_rows(&runner, &mut completed, prompt.len());
    }
    completed.commit(Vec::new(), None, prompt.clone()).expect("commit");

    let long_prompt = [11, 12, 13];
    let mut cancelled = acquire(&cache, &long_prompt, true);
    // Slots do not move while not leased: the boxed state keeps its address.
    let draining = slot_id(&cancelled);
    assert_ne!(draining, ready_slot);
    runner.adapter().set_execution_complete(cancelled.state().expect("state"), false);
    cancelled.invalidate();

    let unrelated = [21, 22, 23];
    let mut peer = acquire(&cache, &unrelated, true);
    assert_eq!(
        slot_id(&peer),
        ready_slot,
        "an unrelated peer waited for a draining cancelled slot"
    );
    // Readiness is a preference, not an admission condition.
    let mut fallback = acquire(&cache, &unrelated, false);
    assert_eq!(slot_id(&fallback), draining);
    runner.adapter().set_execution_complete(fallback.state().expect("state"), true);
    peer.invalidate();
    fallback.invalidate();
    if deep {
        let restored = acquire(&cache, &prompt, true);
        assert_eq!(restored.cached_tokens(), prompt.len());
        assert_eq!(hash(&runner, &restored), expected);
    }
}

#[test]
fn cold_assignment_avoids_draining_cancelled_slot_shallow() {
    cold_assignment_avoids_draining_cancelled_slot(false);
}

#[test]
fn cold_assignment_avoids_draining_cancelled_slot_deep() {
    cold_assignment_avoids_draining_cancelled_slot(true);
}

#[test]
fn cold_assignment_keeps_one_duplicate_deep_frontier() {
    let runner = Arc::new(FakeRunner::default());
    runner.defer_idle.store(true, Ordering::Relaxed);
    let cache = cache(&runner, 3);
    let conversation = iota(4096, 10);
    let prefix = &conversation[..4088];
    let reply = &conversation[4088..];
    let mut first = acquire(&cache, &conversation, true);
    append(&runner, &mut first, prefix);
    assert!(publish(&mut first, prefix) != 0);
    guard_rows(&runner, &mut first, prefix.len());
    // A sibling restores the same ancestor while the leader stays leased.
    let mut second = acquire(&cache, &conversation, true);
    assert_eq!(second.cached_tokens(), prefix.len());
    append(&runner, &mut first, reply);
    append(&runner, &mut second, reply);
    let expected = hash(&runner, &first);
    assert_eq!(hash(&runner, &second), expected);
    first.commit(Vec::new(), None, conversation.clone()).expect("commit");
    second.commit(Vec::new(), None, conversation.clone()).expect("commit");

    let short_prompt = [2, 3, 4];
    let mut cancelled = acquire(&cache, &short_prompt, true);
    let draining = slot_id(&cancelled);
    runner.adapter().set_execution_complete(cancelled.state().expect("state"), false);
    cancelled.invalidate();
    let peer = acquire(&cache, &short_prompt, false);
    assert_ne!(slot_id(&peer), draining);
    // Once one copy is reassigned, the other is unique and must stay live.
    let fallback = acquire(&cache, &short_prompt, false);
    assert_eq!(slot_id(&fallback), draining);
    let retained = acquire(&cache, &conversation, true);
    assert_eq!(retained.cached_tokens(), conversation.len());
    assert_eq!(retained.restored_snapshot_bytes(), 0);
    assert_eq!(hash(&runner, &retained), expected);
    runner.adapter().set_execution_complete(fallback.state().expect("state"), true);
}

#[test]
fn failed_restore_resets_once() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 2);
    let prompt = [1, 2, 3];
    let mut source = acquire(&cache, &prompt, true);
    append(&runner, &mut source, &prompt);
    assert!(publish(&mut source, &prompt) != 0);
    let before = runner.adapter().invalidations();
    runner.adapter().fail_next_transfer();
    let mut failed = acquire(&cache, &prompt, true);
    assert!(!failed.cache_hit());
    assert_eq!(runner.adapter().invalidations(), before + 2);
    append(&runner, &mut failed, &prompt);
    assert_eq!(hash(&runner, &failed), hash(&runner, &source));
}

#[test]
fn restore_from_busy_borrowed_source() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 2);
    let prompt = iota(40, 10);
    let mut source = acquire(&cache, &prompt, true);
    append(&runner, &mut source, &prompt);
    let expected = hash(&runner, &source);
    assert!(publish(&mut source, &prompt) != 0);
    assert_eq!(reserved_assigned(&source), 320);
    let peer = acquire(&cache, &prompt, true);
    assert_eq!(peer.cached_tokens(), prompt.len());
    assert_eq!(hash(&runner, &peer), expected);
    // Reading the prefix neither takes the source's execution lease nor
    // forces it to materialize. A later overwrite is still guarded.
    assert_eq!(reserved_assigned(&source), 320);
    append(&runner, &mut source, &[999]);
    assert_eq!(reserved_assigned(&source), 0);
    assert_eq!(hash(&runner, &peer), expected);
}

/// A restore makes session pages; at the host's free floor the state pool
/// sheds checkpoints for them. The shed must not evict the checkpoint being
/// restored, which frees nothing while the restore pins it, nor may the
/// restore be thrown away afterwards (Gufo #1444).
#[test]
fn session_shed_keeps_the_restoring_checkpoint() {
    type Installed = Arc<std::sync::Mutex<Option<gufo_cache::backing::Shed>>>;
    struct InstallShed(Installed);
    impl component_fixture::Hooks for InstallShed {
        fn resources(
            &self,
            _runner: &FakeRunner,
            resources: &mut component_fixture::FakeResources,
            _ledger: &gufo_cache::ResourceLedger,
            _ram: usize,
        ) -> gufo_core::text::Result<()> {
            let installed = self.0.clone();
            resources.set_shed =
                Some(Arc::new(move |shed| *installed.lock().expect("shed") = shed));
            Ok(())
        }
    }
    let installed = Installed::default();
    let runner = Arc::new(FakeRunner::with_hooks(InstallShed(installed.clone())));
    let cache = cache(&runner, 2);
    let prompt = iota(40, 10);
    let mut source = acquire(&cache, &prompt, true);
    append(&runner, &mut source, &prompt);
    let expected = hash(&runner, &source);
    assert!(publish(&mut source, &prompt) != 0);
    let shed = installed.lock().expect("shed").clone().expect("a shed is installed");
    let shed_result = Arc::new(std::sync::Mutex::new(None));
    {
        let (shed, shed_result) = (shed.clone(), shed_result.clone());
        runner
            .adapter()
            .before_copy_in(Box::new(move || *shed_result.lock().expect("result") = Some(shed())));
    }
    let mut peer = acquire(&cache, &prompt, true);
    // The only checkpoint was being restored: nothing to shed.
    assert_eq!(*shed_result.lock().expect("result"), Some(false));
    assert_eq!(peer.cached_tokens(), prompt.len());
    assert_eq!(hash(&runner, &peer), expected);
    peer.invalidate();
    // The restore is over, so the checkpoint is evictable again, and kept
    // until then.
    assert!(shed());
}

#[test]
fn cold_assignment_prefers_preserved_slot() {
    let runner = Arc::new(FakeRunner::default());
    runner.defer_idle.store(true, Ordering::Relaxed);
    let cache = cache(&runner, 2);
    let prompt = iota(40, 10);
    let mut source = acquire(&cache, &prompt, true);
    append(&runner, &mut source, &prompt);
    assert!(publish(&mut source, &prompt) != 0);
    source.commit(prompt.clone(), None, prompt.clone()).expect("commit");
    // Idle streams are unavailable. Replacing the first slot would need
    // foreground preservation; the untouched second slot needs no copy.
    let mut unrelated = prompt.clone();
    unrelated[0] = 999;
    let replacement = cache
        .acquire(&unrelated, None, None, true, 0, true, false)
        .expect("acquire")
        .expect("not cancelled");
    assert!(!replacement.cache_hit());
    let metrics = replacement.metrics();
    assert_eq!(metrics.spill.foreground_bytes, 0);
    assert_eq!(reserved_assigned(&replacement), 320);
}

use component_fixture::{FakeContext, Hooks};
use gufo_core::text::{ContinuationInputPrefix, TextPrefillStep};
use gufo_serve::pool::{AcquireOptions, PoolRequest, TextRunnerPool};

fn acquire_with(
    cache: &ComponentTextCache<FakeRunner>,
    prompt: &[Token],
    context: Option<Arc<FakeContext>>,
) -> ComponentLease<FakeRunner> {
    cache
        .acquire(prompt, None, context, true, 0, true, true)
        .expect("acquire")
        .expect("not cancelled")
}

fn pool(runner: &Arc<FakeRunner>, sessions: usize) -> TextRunnerPool<FakeRunner> {
    TextRunnerPool::new(runner.clone(), sessions, None).expect("pool")
}

fn options(reuse: bool, stable: usize) -> AcquireOptions<FakeContext> {
    AcquireOptions { reuse_prompt: reuse, cache_prefix_tokens: stable, ..AcquireOptions::default() }
}

fn request(
    pool: &TextRunnerPool<FakeRunner>,
    prompt: &[Token],
    options: AcquireOptions<FakeContext>,
) -> PoolRequest<FakeRunner> {
    pool.acquire_with(prompt.to_vec(), options).expect("acquire")
}

fn prefill(request: &mut PoolRequest<FakeRunner>) {
    while !request.prefill_complete() {
        request.prefill(8).expect("prefill");
    }
}

fn generate(request: &mut PoolRequest<FakeRunner>) -> Token {
    let token = request.select_next().expect("select").token;
    request.advance().expect("advance");
    token
}

#[test]
fn image_after_cached_text_prefix_captures() {
    // #584: a request that appends the first image after a cached text-only
    // prefix restores that prefix, whose input identity is empty, and must
    // still capture past the image.
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 2);
    let text = iota(40, 10);
    let mut root = acquire(&cache, &text, true);
    append(&runner, &mut root, &text);
    assert!(publish(&mut root, &text) != 0);
    drop(root);
    let mut image = text.clone();
    image.extend([50, 51, 52, 53]);
    image.extend([7; 16]);
    image.extend([60, 61]);
    let mut context = FakeContext {
        identity: vec![1, 2, 3],
        prefixes: vec![ContinuationInputPrefix { token_count: 44, identity: Vec::new() }],
        ..FakeContext::default()
    };
    let cold_runner = Arc::new(FakeRunner::default());
    let cold_cache = super_cache(&cold_runner, 1);
    let mut inherited = text.len();
    for second_image in [false, true] {
        if second_image {
            // A second image keeps the first image's prefix identity too.
            image.extend([62, 63, 64, 65]);
            context.prefixes.push(ContinuationInputPrefix {
                token_count: image.len(),
                identity: vec![1, 2, 3],
            });
            context.identity = vec![4, 5, 6];
            image.extend([8; 16]);
            image.extend([70, 71]);
        }
        let shared = Arc::new(context.clone());
        let mut lease = acquire_with(&cache, &image, Some(shared.clone()));
        assert_eq!(lease.cached_tokens(), inherited);
        append(&runner, &mut lease, &image[inherited..]);
        let expected_hash = hash(&runner, &lease);
        assert!(publish(&mut lease, &image) != 0);
        // The retry after a discarded assistant: the image prompt unchanged,
        // a short text suffix appended. The source lease stays active, so
        // the retry restores a checkpoint in the other slot.
        let mut retry_prompt = image.clone();
        retry_prompt.push(99);
        let mut retry = acquire_with(&cache, &retry_prompt, Some(shared.clone()));
        assert_eq!(retry.cached_tokens(), image.len());
        assert!(retry.restored_snapshot_bytes() > 0);
        assert_eq!(hash(&runner, &retry), expected_hash);
        // The suffix reads target and draft rows too.
        append(&runner, &mut lease, &[99]);
        append(&runner, &mut retry, &[99]);
        let mut cold = acquire_with(&cold_cache, &retry_prompt, Some(shared));
        assert_eq!(cold.cached_tokens(), 0);
        append(&cold_runner, &mut cold, &retry_prompt);
        let expected = hash(&cold_runner, &cold);
        assert_eq!(hash(&runner, &lease), expected);
        assert_eq!(hash(&runner, &retry), expected);
        inherited = image.len();
    }
    // Image placeholders alone cannot establish a reusable multimodal
    // prefix: changing the first image permits only the text checkpoint.
    let changed = Arc::new(FakeContext {
        identity: vec![9, 9, 9],
        prefixes: vec![ContinuationInputPrefix { token_count: 44, identity: Vec::new() }],
        ..FakeContext::default()
    });
    let replacement = acquire_with(&cache, &image, Some(changed));
    assert_eq!(replacement.cached_tokens(), text.len());
}

fn super_cache(runner: &Arc<FakeRunner>, sessions: usize) -> ComponentTextCache<FakeRunner> {
    cache(runner, sessions)
}

#[test]
fn cold_assignment_keeps_live_frontiers() {
    // No checkpoints are borrowed, so every slot has completed preservation.
    // Requests that cannot continue a frontier take the empty slot, then the
    // least recently used one, so the generated reply stays live (#562).
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 2);
    let turn = |tokens: &[Token]| {
        let mut lease = acquire(&cache, tokens, true);
        let live = lease.cache_hit() && lease.restored_snapshot_bytes() == 0;
        let cached = lease.cached_tokens();
        append(&runner, &mut lease, &tokens[cached..]);
        lease.commit(Vec::new(), None, tokens.to_vec()).expect("commit");
        if live { cached } else { 0 }
    };
    let mut conversation = vec![7; 12];
    turn(&conversation);
    for other in [100, 101] {
        turn(&[other; 12]);
        let frontier = conversation.len();
        conversation.push(8);
        assert_eq!(turn(&conversation), frontier);
    }
}

#[test]
fn cold_side_requests_keep_preserved_deep_frontier() {
    let runner = Arc::new(FakeRunner::default());
    runner.defer_idle.store(true, Ordering::Relaxed);
    let cache = cache(&runner, 2);
    let conversation = iota(4096, 10);
    {
        let mut source = acquire(&cache, &conversation, true);
        let prefix = &conversation[..4088];
        append(&runner, &mut source, prefix);
        assert!(publish(&mut source, prefix) != 0);
        // Deterministically finish preservation: a faster idle worker must
        // not remove the only protection of this live reply.
        guard_rows(&runner, &mut source, prefix.len());
        assert_eq!(reserved_assigned(&source), 0);
        append(&runner, &mut source, &conversation[4088..]);
        source.commit(Vec::new(), None, conversation.clone()).expect("commit");
    }
    for code in [100, 101, 102] {
        let short_prompt = [code; 12];
        let mut side = acquire(&cache, &short_prompt, true);
        append(&runner, &mut side, &short_prompt);
        // Readiness must not let short cancelled traffic evict the deep
        // reply, even though its older checkpoint finished preservation.
        runner.adapter().set_execution_complete(side.state().expect("state"), false);
        side.commit(Vec::new(), None, short_prompt.to_vec()).expect("commit");
    }
    let resumed = acquire(&cache, &conversation, true);
    assert!(
        resumed.cached_tokens() == conversation.len() && resumed.restored_snapshot_bytes() == 0,
        "short side requests evicted a preserved deep live frontier"
    );
}

#[test]
fn cancelled_prefill_keeps_completed_steps() {
    // A prefill cancelled between steps keeps the frontier it reached as a
    // live prefix when the runner retains partial prefill (#486, #491), as
    // Flash-Next does on the component path.
    for partial in [false, true] {
        let runner = Arc::new(FakeRunner { partial, ..FakeRunner::default() });
        let pool = pool(&runner, 1);
        let mut prompt = iota(40, 10);
        let mut options = options(true, 0);
        options.is_cancelled = Some(Arc::new(|| false));
        let mut request = request(&pool, &prompt, options);
        assert_eq!(request.prefill(16).expect("prefill").consumed_tokens, 16);
        request.cancel();
        prompt.push(99);
        let mut resend = self::request(&pool, &prompt, self::options(true, 0));
        assert_eq!(resend.cached_prompt_tokens(), if partial { 16 } else { 0 });
        resend.invalidate();
    }
}

/// A short system prompt shared by many short requests is learned at its
/// divergence point on the component path too, from 192 common tokens on.
#[test]
fn short_shared_system_prompt_is_learned() {
    let conversation = |shared: usize, salt: Token| {
        let mut prompt = iota(shared, 10);
        prompt.extend(iota(300, salt));
        prompt
    };
    for shared in [300, 150] {
        let runner = Arc::new(FakeRunner::default());
        let pool = pool(&runner, 1);
        let mut first = request(&pool, &conversation(shared, 40000), options(true, 0));
        prefill(&mut first);
        generate(&mut first);
        first.commit().expect("commit");
        let mut second = request(&pool, &conversation(shared, 50000), options(true, 0));
        assert_eq!(second.cached_prompt_tokens(), 0);
        let step = second.prefill(4096).expect("prefill");
        if shared == 300 {
            assert!(
                step.consumed_tokens == shared && !step.decode_ready,
                "a 300-token shared prefix stops at its divergence point"
            );
        } else {
            assert!(
                step.decode_ready,
                "a shared prefix under 192 tokens is not worth a checkpoint"
            );
        }
        prefill(&mut second);
        generate(&mut second);
        second.commit().expect("commit");
        let mut third = request(&pool, &conversation(shared, 60000), options(true, 0));
        assert_eq!(third.cached_prompt_tokens(), if shared == 300 { shared } else { 0 });
        third.invalidate();
    }
}

#[test]
fn shared_peer_reuses_the_current_stable_capture() {
    for settled in [false, true] {
        let runner = Arc::new(FakeRunner::default());
        let pool = pool(&runner, 2);
        let prompt = iota(40, 10);
        let mut leader = request(&pool, &prompt, options(true, 33));
        let first = leader.prefill(64).expect("prefill");
        assert!(first.consumed_tokens == 33 && !first.decode_ready);
        if settled {
            leader.capture_prompt_snapshot();
        }
        assert_eq!(
            leader.share_checkpoint(prompt.len()),
            33,
            "sharing inserted an extra prefill after the stable boundary"
        );
        let last = leader.prefill(64).expect("prefill");
        assert!(last.consumed_tokens == 7 && last.decode_ready);
        let mut peer = request(&pool, &prompt, options(true, 33));
        assert_eq!(peer.cached_prompt_tokens(), 33);
        assert_eq!(peer.prefill(64).expect("prefill").consumed_tokens, 7);
        assert_eq!(generate(&mut peer), generate(&mut leader));
        peer.invalidate();
        leader.invalidate();
    }
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let prompt = vec![9; 40];
    let mut leader = request(&pool, &prompt, options(true, 0));
    assert_eq!(leader.prefill(16).expect("prefill").consumed_tokens, 16);
    assert!(
        leader.share_checkpoint(prompt.len()) > 16,
        "an uncaptured partial pass cannot be offered to a peer"
    );
    leader.invalidate();
}

struct RefusingHooks;

impl Hooks for RefusingHooks {
    fn can_continue(
        &self,
        state: &gufo_cache::testing::FakeSlot,
        prompt_tokens: usize,
    ) -> Option<bool> {
        Some(prompt_tokens >= state.target().len() + 8)
    }
}

#[test]
fn refused_frontier_serves_from_shallower_boundary() {
    // A runner may keep only what longer prompts need. A prompt it refuses
    // recomputes from a shallower boundary, live or restored; a longer one
    // continues the frontier. First a live frontier a cancelled prefill
    // left.
    for next_size in [20usize, 40] {
        let runner =
            Arc::new(FakeRunner { partial: true, ..FakeRunner::with_hooks(RefusingHooks) });
        let pool = pool(&runner, 1);
        let prompt = iota(40, 10);
        let mut cancellable = options(true, 0);
        cancellable.is_cancelled = Some(Arc::new(|| false));
        let mut request = request(&pool, &prompt, cancellable);
        assert_eq!(request.prefill(16).expect("prefill").consumed_tokens, 16);
        request.cancel();
        let mut next = self::request(&pool, &prompt[..next_size], options(true, 0));
        assert_eq!(next.cached_prompt_tokens() == 16, next_size == 40);
        assert!(next.cached_prompt_tokens() <= 16);
        prefill(&mut next);
        generate(&mut next);
        next.invalidate();
    }
    // Then a checkpoint restored after another prompt replaced the slot.
    for next_size in [37usize, 60] {
        let runner = Arc::new(FakeRunner::with_hooks(RefusingHooks));
        let pool = pool(&runner, 1);
        let prompt = iota(60, 10);
        let mut seed = request(&pool, &prompt, options(true, 35));
        prefill(&mut seed);
        seed.commit().expect("commit");
        let mut unrelated = prompt.clone();
        unrelated[0] = 999;
        let mut other = request(&pool, &unrelated, options(true, 0));
        prefill(&mut other);
        other.commit().expect("commit");
        let mut next_prompt = prompt.clone();
        next_prompt.truncate(next_size);
        *next_prompt.last_mut().expect("token") = 998;
        let mut next = request(&pool, &next_prompt, options(true, 0));
        assert_eq!(next.cached_prompt_tokens() == 35, next_size == 60);
        prefill(&mut next);
        generate(&mut next);
        next.invalidate();
    }
}

#[test]
fn completed_cancelled_prompt_gets_a_retry_snapshot() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let prompt = iota(40, 10);
    {
        let mut cancelled = request(&pool, &prompt, options(true, 35));
        while !cancelled.prefill(64).expect("prefill").decode_ready {}
        // Cancellation keeps the live prompt and an immutable fallback at
        // the stable boundary, without a complete-prompt capture.
        cancelled.cancel();
    }
    let mut resumed = request(&pool, &prompt, options(true, 35));
    assert_eq!(resumed.cached_prompt_tokens(), prompt.len());
    let expected = generate(&mut resumed);
    assert!(resumed.commit().expect("commit").snapshot_bytes > 0);
    // Replace the slot so only immutable checkpoints can serve the retry.
    let mut unrelated = prompt.clone();
    unrelated[0] = 999;
    let mut replacement = request(&pool, &unrelated, options(true, 35));
    prefill(&mut replacement);
    replacement.commit().expect("commit");
    let mut replay = request(&pool, &prompt, options(true, 35));
    assert_eq!(replay.cached_prompt_tokens(), prompt.len());
    assert_eq!(generate(&mut replay), expected);
    replay.invalidate();
}

/// Fails every advance while set, as a step that cancellation interrupts.
struct InterruptedSteps(Arc<std::sync::atomic::AtomicBool>);

impl Hooks for InterruptedSteps {
    fn advance(
        &self,
        _runner: &FakeRunner,
        _state: &mut gufo_cache::testing::FakeSlot,
        _token: Token,
    ) -> Option<gufo_core::text::Result<()>> {
        self.0
            .load(Ordering::SeqCst)
            .then(|| Err(gufo_core::text::Error::runtime("generation cancelled")))
    }
}

#[test]
fn cancel_inside_a_step_keeps_no_prompt_snapshot() {
    // A cancel between steps publishes the complete prompt's snapshot,
    // taken at the first token. One inside a step finds no reusable state
    // and invalidates it first; publication then weighs a frontier rewound
    // below the snapshot's capture (`Lease::Impl::Retain`) and fails, and
    // the cancel keeps and reports nothing, as Gufo's `Request::Cancel`
    // falls back to `Invalidate`. Only the stable boundary prefill
    // published serves the next prompt.
    for interrupted in [false, true] {
        let interrupt = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Arc::new(FakeRunner::with_hooks(InterruptedSteps(interrupt.clone())));
        let pool = pool(&runner, 1);
        let prompt = iota(40, 10);
        let mut cancelled = request(&pool, &prompt, options(true, 35));
        prefill(&mut cancelled);
        generate(&mut cancelled);
        if interrupted {
            interrupt.store(true, Ordering::SeqCst);
            cancelled.select_next().expect("select");
            assert!(cancelled.advance().is_err());
        }
        let metrics = cancelled.cancel();
        assert_eq!(metrics.component_cache.is_none(), interrupted);
        assert_eq!(metrics.snapshot_bytes == 0, interrupted);
        interrupt.store(false, Ordering::SeqCst);
        let mut edited = prompt.clone();
        edited.push(999);
        let mut next = request(&pool, &edited, options(true, 40));
        assert_eq!(next.cached_prompt_tokens(), if interrupted { 35 } else { prompt.len() });
        next.invalidate();
    }
}

/// Fails the next transfer once the test's own thread takes a transfer
/// stream, after optional idle frontier work settled.
struct ForegroundFailure(Arc<std::sync::atomic::AtomicBool>);

impl Hooks for ForegroundFailure {
    fn resources(
        &self,
        runner: &FakeRunner,
        resources: &mut component_fixture::FakeResources,
        _ledger: &gufo_cache::ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let armed = self.0.clone();
        let adapter = runner.adapter();
        let foreground = std::thread::current().id();
        let stream = resources.stream.clone();
        resources.stream = Arc::new(move || {
            if std::thread::current().id() == foreground && armed.swap(false, Ordering::SeqCst) {
                adapter.fail_next_transfer();
            }
            stream()
        });
        Ok(())
    }
}

/// An adapter that cannot take an in-pass checkpoint at a boundary gives no
/// positions there; that sizes nothing and fails no request (Gufo #1240).
#[test]
fn unsupported_in_pass_boundary_is_not_an_error() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 1);
    let prompt = iota(40, 10);
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &prompt);
    // The session is already at 40 tokens: no checkpoint inside a pass
    // there.
    let logs = capture_logs(|| {
        assert_eq!(lease.capture_bytes_at(40).expect("capture bytes"), None);
        assert_eq!(lease.capture_bytes_at(12).expect("capture bytes"), None);
    });
    assert!(logs.contains("event=in_pass_unsupported tokens=40"), "{logs}");
    assert!(lease.capture_bytes_at(44).expect("capture bytes").is_some());
    assert!(lease.state().expect("state").is_valid());
    lease.invalidate();
}

#[test]
fn reuse_and_branches() {
    let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let runner = Arc::new(FakeRunner::with_hooks(ForegroundFailure(armed.clone())));
    let pool = pool(&runner, 2);
    let prompt = iota(40, 10);
    let mut initial = request(&pool, &prompt, options(true, 0));
    prefill(&mut initial);
    let token = generate(&mut initial);
    assert!(initial.commit().expect("commit").snapshot_bytes > 0);
    let mut retry = request(&pool, &prompt, options(true, 0));
    assert_eq!(retry.cached_prompt_tokens(), prompt.len());
    assert!(retry.cache_restore_bytes() > 0);
    assert_eq!(generate(&mut retry), token);
    let mut peer = request(&pool, &prompt, options(true, 0));
    assert_eq!(peer.cached_prompt_tokens(), prompt.len());
    assert_eq!(generate(&mut peer), token);
    peer.commit().expect("commit");
    retry.commit().expect("commit");
    // Inject at the foreground restore, after optional idle frontier work.
    armed.store(true, Ordering::SeqCst);
    let mut failed_restore = request(&pool, &prompt, options(true, 0));
    armed.store(false, Ordering::SeqCst);
    assert!(!failed_restore.cache_hit());
    prefill(&mut failed_restore);
    assert_eq!(generate(&mut failed_restore), token);
    failed_restore.invalidate();
    let mut history = prompt.clone();
    history.push(token);
    let mut continued = request(&pool, &history, options(true, 0));
    assert_eq!(continued.cached_prompt_tokens(), history.len());
    assert_eq!(continued.cache_restore_bytes(), 0);
    continued.cancel();
    *history.last_mut().expect("token") += 1;
    let mut edit = request(&pool, &history, options(true, 0));
    assert_eq!(edit.cached_prompt_tokens(), prompt.len());
    prefill(&mut edit);
    let edited = generate(&mut edit);
    edit.commit().expect("commit");
    let mut cold = request(&pool, &history, options(false, 0));
    assert!(!cold.cache_hit());
    prefill(&mut cold);
    assert_eq!(generate(&mut cold), edited);
    cold.invalidate();
}

/// Records prefill steps to check that backing preparation precedes them.
struct PrepareHooks {
    next_tokens: Arc<std::sync::atomic::AtomicUsize>,
    preparations: Arc<std::sync::atomic::AtomicUsize>,
}

impl Hooks for PrepareHooks {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut component_fixture::FakeResources,
        _ledger: &gufo_cache::ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let next = self.next_tokens.clone();
        let preparations = self.preparations.clone();
        resources.prepare_prefill = Some(Arc::new(move |tokens| {
            assert_ne!(tokens, 0);
            next.store(tokens, Ordering::Relaxed);
            preparations.fetch_add(1, Ordering::Relaxed);
        }));
        Ok(())
    }

    fn prefill(
        &self,
        runner: &FakeRunner,
        state: &mut gufo_cache::testing::FakeSlot,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> Option<gufo_core::text::Result<TextPrefillStep>> {
        assert_eq!(
            self.next_tokens.swap(0, Ordering::Relaxed),
            (prompt.len() - offset).min(budget)
        );
        Some(runner.default_prefill(state, prompt, offset, budget))
    }
}

/// Records what the cache asks `prepare_capture` for, and counts
/// `await_capture` calls.
struct PrepareCapture(Arc<std::sync::Mutex<Vec<usize>>>, Arc<std::sync::atomic::AtomicUsize>);

impl Hooks for PrepareCapture {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut component_fixture::FakeResources,
        _ledger: &gufo_cache::ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let prepared = self.0.clone();
        resources.prepare_capture = Some(Arc::new(move |bytes| {
            component_fixture::lock(&prepared).push(bytes);
        }));
        let awaited = self.1.clone();
        resources.await_capture = Some(Arc::new(move || {
            awaited.fetch_add(1, Ordering::SeqCst);
        }));
        Ok(())
    }
}

/// A disk-restored history shares no RAM chunks, so the capture after the
/// restore needs backing for the whole checkpoint. The cache asks for it
/// before the restore starts, so the provider can commit it off the
/// serving thread.
#[test]
fn disk_restore_prepares_capture_backing() {
    let prepared = Arc::new(std::sync::Mutex::new(Vec::new()));
    let awaited = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner =
        Arc::new(FakeRunner::with_hooks(PrepareCapture(prepared.clone(), awaited.clone())));
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = TextRunnerDiskCacheOptions {
        staging_capacity_bytes: 1 << 12,
        ..disk_options(temp.path(), 0, 0)
    };
    let prepared = || component_fixture::lock(&prepared).clone();
    let prompt = iota(96, 10);
    let other = iota(96, 200);
    {
        let pool = TextRunnerPool::new(runner.clone(), 1, Some(disk.clone())).expect("pool");
        for tokens in [&prompt, &other] {
            let mut first = request(&pool, tokens, options(true, 0));
            while !first.prefill(64).expect("prefill").decode_ready {}
            first.commit().expect("commit");
            let mut cached = request(&pool, tokens, options(true, 0));
            assert!(!cached.cache_disk_hit());
            cached.invalidate();
        }
        assert!(prepared().is_empty());
    }
    let restarted = TextRunnerPool::new(runner.clone(), 2, Some(disk)).expect("pool");
    let mut restored = request(&restarted, &prompt, options(true, 0));
    assert!(restored.cache_disk_hit() && restored.cached_prompt_tokens() > 0);
    let first = restored.cache_restore_bytes();
    assert!(first != 0 && prepared() == [first]);
    // A second restore before the first one's capture asks for both: the
    // provider's free backing must hold the two captures together.
    let mut second = request(&restarted, &other, options(true, 0));
    assert!(second.cache_disk_hit());
    assert_eq!(prepared(), [first, first + second.cache_restore_bytes()]);
    // A restore that ends uncaptured no longer counts.
    restored.invalidate();
    second.invalidate();
    let mut again = request(&restarted, &other, options(true, 0));
    assert!(again.cache_disk_hit());
    let all = prepared();
    assert!(all.len() == 3 && all[2] == again.cache_restore_bytes());
    again.invalidate();
    // Those restores stopped the serving thread, where the capture can wait
    // for its backing as well. One whose copies run beside decoders can
    // outrun the backing: it waits there, after its copies, before the
    // serving thread captures it.
    assert_eq!(awaited.load(Ordering::SeqCst), 0);
    let mut copied = false;
    let mut beside_copies = |_: std::time::Duration,
                             copies: &mut (dyn FnMut() -> gufo_cache::Result<()> + Send)|
     -> gufo_cache::Result<()> {
        let _scope = gufo_cache::streaming::BesideDecodeScope::new();
        copies()?;
        assert_eq!(awaited.load(Ordering::SeqCst), 1);
        copied = true;
        Ok(())
    };
    let mut beside = restarted
        .acquire_restoring(other.clone(), options(true, 0), Some(&mut beside_copies))
        .expect("acquire");
    assert!(beside.cache_disk_hit() && copied && awaited.load(Ordering::SeqCst) == 1);
    // A runner that keeps the copies on the serving thread does not wait.
    beside.invalidate();
    let mut inline_copies =
        |_: std::time::Duration, copies: &mut (dyn FnMut() -> gufo_cache::Result<()> + Send)| {
            copies()
        };
    let mut inline = restarted
        .acquire_restoring(other.clone(), options(true, 0), Some(&mut inline_copies))
        .expect("acquire");
    assert!(inline.cache_disk_hit() && awaited.load(Ordering::SeqCst) == 1);
    inline.invalidate();
}

#[test]
fn backing_preparation_follows_captures() {
    let preparations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = Arc::new(FakeRunner::with_hooks(PrepareHooks {
        next_tokens: Arc::default(),
        preparations: preparations.clone(),
    }));
    let pool = pool(&runner, 1);
    for size in [256usize, 600, 601] {
        let prompt = vec![8; size];
        let mut request = request(&pool, &prompt, options(true, 0));
        let before = preparations.load(Ordering::Relaxed);
        while !request.prefill(512).expect("prefill").decode_ready {}
        assert!(preparations.load(Ordering::Relaxed) > before);
        request.commit().expect("commit");
        let prepared = preparations.load(Ordering::Relaxed);
        let mut cached = self::request(&pool, &prompt, options(true, 0));
        assert_eq!(cached.cached_prompt_tokens(), prompt.len());
        assert_eq!(cached.prefill(512).expect("prefill").consumed_tokens, 0);
        assert_eq!(preparations.load(Ordering::Relaxed), prepared);
        cached.invalidate();
    }
}

use gufo_serve::pool::TextRunnerDiskCacheOptions;

/// Raises this process's soft limit of open files to its hard limit. The
/// disk tests run in parallel, each with a store of its own, and together
/// reach the usual soft limit of 1024; a disk write that cannot open a file
/// then drops its checkpoint, as a failed optional write does.
fn allow_many_open_files() {
    use rustix::process::{Resource, getrlimit, setrlimit};
    static RAISED: Once = Once::new();
    RAISED.call_once(|| {
        let mut limit = getrlimit(Resource::Nofile);
        limit.current = limit.maximum;
        setrlimit(Resource::Nofile, limit).expect("open file limit");
    });
}

fn disk_options(
    directory: &std::path::Path,
    staging: usize,
    step: usize,
) -> TextRunnerDiskCacheOptions {
    allow_many_open_files();
    TextRunnerDiskCacheOptions {
        directory: directory.to_path_buf(),
        capacity_bytes: 1 << 20,
        staging_capacity_bytes: staging,
        min_checkpoint_step_tokens: step,
        ..TextRunnerDiskCacheOptions::default()
    }
}

fn disk_pool(
    runner: &Arc<FakeRunner>,
    sessions: usize,
    disk: &TextRunnerDiskCacheOptions,
) -> TextRunnerPool<FakeRunner> {
    TextRunnerPool::new(runner.clone(), sessions, Some(disk.clone())).expect("pool")
}

fn finish(request: &mut PoolRequest<FakeRunner>) {
    while !request.prefill_complete() {
        request.prefill(64).expect("prefill");
    }
}

#[test]
fn prompt_reuse_can_be_disabled_per_request() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let mut prompt = vec![1, 2];
    {
        let mut initial = request(&pool, &prompt, options(true, 0));
        finish(&mut initial);
        prompt.push(generate(&mut initial));
        initial.commit().expect("commit");
    }
    prompt.push(7);
    let mut cold = request(&pool, &prompt, options(false, 0));
    assert!(
        !cold.cache_hit() && cold.cached_prompt_tokens() == 0,
        "cache_prompt=false bypasses live and retained frontiers"
    );
    assert_eq!(
        cold.prefill(8).expect("prefill").consumed_tokens,
        prompt.len(),
        "disabled reuse processes every prompt token"
    );
    cold.commit().expect("commit");
    prompt.push(8);
    let mut retained = request(&pool, &prompt, options(true, 0));
    assert_eq!(
        retained.cached_prompt_tokens(),
        prompt.len() - 1,
        "a no-reuse request can populate the cache for later requests"
    );
    retained.invalidate();
}

#[test]
fn stable_chat_prefix_survives_interrupted_framing() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 1 << 12, 0);
    let runner = Arc::new(FakeRunner::default());
    let resumed_prompt = [1, 2, 3, 50, 51, 60];
    {
        let pool = disk_pool(&runner, 1, &disk);
        // {1,2,3} is stable history; {40,41} opens assistant reasoning.
        let mut initial = request(&pool, &[1, 2, 3, 40, 41], options(true, 3));
        assert_eq!(
            initial.prefill(64).expect("prefill").consumed_tokens,
            3,
            "prefill stops before mutable assistant framing"
        );
        finish(&mut initial);
        generate(&mut initial);
        initial.cancel();
        // The client omits unfinished reasoning and closes the turn.
        let mut resumed = request(&pool, &resumed_prompt, options(true, 5));
        assert_eq!(
            resumed.cached_prompt_tokens(),
            3,
            "changed assistant framing retains all stable prompt tokens"
        );
        resumed.invalidate();
        pool.flush_disk();
    }
    let restarted = disk_pool(&runner, 1, &disk);
    let mut restored = request(&restarted, &resumed_prompt, options(true, 5));
    assert!(
        restored.cache_disk_hit() && restored.cached_prompt_tokens() == 3,
        "interrupted stable chat prefix survives server restart"
    );
    restored.invalidate();
}

#[test]
fn warm_turns_advance_the_stable_checkpoint() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let acquire = |prompt: &[Token], stable: usize| request(&pool, prompt, options(true, stable));
    // Cold turn: the stable boundary is 3; 40,41 is the assistant framing.
    let mut first = acquire(&[1, 2, 3, 40, 41], 3);
    assert_eq!(
        first.prefill(64).expect("prefill").consumed_tokens,
        3,
        "cold chat stops at its stable boundary"
    );
    finish(&mut first);
    let reply = generate(&mut first);
    first.commit().expect("commit");
    // A warm turn replays the assistant, then a new user turn. Its stable
    // boundary is 7, past the frontier of 6 that it reuses.
    let mut second = acquire(&[1, 2, 3, 40, 41, reply, 7, 40, 41], 7);
    assert!(
        second.cached_prompt_tokens() == 6 && second.cache_restore_bytes() == 0,
        "retained reasoning reuses generated tokens without a restore"
    );
    assert_eq!(
        second.prefill(64).expect("prefill").consumed_tokens,
        1,
        "warm prefill stops at the stable boundary before framing"
    );
    finish(&mut second);
    let again = generate(&mut second);
    second.commit().expect("commit");
    let mut repeated = acquire(&[1, 2, 3, 40, 41, reply, 7, 40, 41], 7);
    assert!(
        repeated.cached_prompt_tokens() == 9 && repeated.prefill_complete(),
        "an identical prompt reuses the complete prompt checkpoint"
    );
    assert_eq!(
        generate(&mut repeated),
        again,
        "the complete checkpoint preserves greedy selection"
    );
    repeated.commit().expect("commit");
    // Dropped reasoning rewrites 40,41 at token 7, the last stable boundary.
    let mut third = acquire(&[1, 2, 3, 40, 41, reply, 7, 50, 51, 8, 40, 41], 10);
    assert_eq!(third.cached_prompt_tokens(), 7, "a warm turn checkpoints its own stable boundary");
    finish(&mut third);
    generate(&mut third);
    third.commit().expect("commit");
    // Dropping reasoning again keeps advancing instead of falling back.
    let mut fourth = acquire(&[1, 2, 3, 40, 41, reply, 7, 50, 51, 8, 60, 61, 11, 40, 41], 13);
    assert_eq!(
        fourth.cached_prompt_tokens(),
        10,
        "successive rewritten turns resume from the latest boundary"
    );
    fourth.cancel();
}

#[test]
fn full_chat_checkpoint_restores_without_suffix_prefill() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 1 << 12, 0);
    let prompt = [1, 2, 3, 40, 41];
    let runner = Arc::new(FakeRunner::default());
    let token;
    {
        let writer = disk_pool(&runner, 1, &disk);
        let mut first = request(&writer, &prompt, options(true, 3));
        finish(&mut first);
        token = generate(&mut first);
        first.commit().expect("commit");
        writer.flush_disk();
    }
    let reader = disk_pool(&runner, 1, &disk);
    let mut exact = request(&reader, &prompt, options(true, 3));
    assert!(
        exact.cache_disk_hit()
            && exact.cached_prompt_tokens() == prompt.len()
            && exact.prefill_complete(),
        "disk restores the exact prompt instead of recomputing its suffix"
    );
    assert_eq!(generate(&mut exact), token, "a disk restore selects the same token");
    exact.commit().expect("commit");
    let mut repeated = request(&reader, &prompt, options(true, 3));
    assert!(
        !repeated.cache_disk_hit() && repeated.prefill_complete(),
        "a disk-restored prompt is retained for cheap RAM retries"
    );
    repeated.commit().expect("commit");
    let mut changed = request(&reader, &[1, 2, 3, 50, 51, 60], options(true, 5));
    assert_eq!(
        changed.cached_prompt_tokens(),
        3,
        "the earlier fallback survives exact full-prompt restoration"
    );
    changed.invalidate();
}

#[test]
fn generated_frontier_forks_before_mutation() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 2);
    let mut root = vec![1, 2, 3, 4];
    {
        let mut first = request(&pool, &root, options(true, 0));
        finish(&mut first);
        root.push(generate(&mut first));
        first.commit().expect("commit");
    }
    let (mut left, mut right) = (root.clone(), root.clone());
    left.push(5);
    right.push(6);
    let mut first = request(&pool, &left, options(true, 0));
    let mut second = request(&pool, &right, options(true, 0));
    // One fork continues live; its peer restores the exact generated
    // frontier.
    assert!(
        first.cached_prompt_tokens() == root.len() && first.cache_restore_bytes() == 0,
        "the first fork continues the live generated frontier"
    );
    assert!(
        second.cached_prompt_tokens() == root.len() && second.cache_restore_bytes() > 0,
        "the peer restores the retained generated frontier"
    );
    assert_eq!(first.prefill(64).expect("prefill").consumed_tokens, 1);
    assert_eq!(second.prefill(64).expect("prefill").consumed_tokens, 1);
    first.invalidate();
    second.invalidate();
    let mut branch = request(&pool, &[1, 2, 3, 4, 7], options(true, 0));
    assert_eq!(
        branch.cached_prompt_tokens(),
        4,
        "freezing a generated frontier preserves the prompt branch"
    );
    branch.invalidate();
}

/// Captures `prompt` as an exact retry checkpoint, appends `output` and
/// commits the frontier of both.
fn commit_with_output(
    runner: &FakeRunner,
    lease: &mut ComponentLease<FakeRunner>,
    prompt: &[Token],
    output: &[Token],
) -> Vec<Token> {
    append(runner, lease, prompt);
    capture_with(lease, prompt, SnapshotPurpose::Retry);
    append(runner, lease, output);
    let frontier = [prompt, output].concat();
    lease.commit(Vec::new(), None, frontier.clone()).expect("commit");
    frontier
}

#[test]
fn generated_frontier_keeps_the_current_retry_under_pressure() {
    let runner = Arc::new(FakeRunner { private_blocks: 1, ..FakeRunner::default() });
    let cache = cache(&runner, 1);
    let prompt = [1, 2, 3, 4];
    let output = [50, 51, 52, 53];
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &prompt);
    let expected = hash(&runner, &lease);
    capture_with(&mut lease, &prompt, SnapshotPurpose::Retry);
    append(&runner, &mut lease, &output);
    let frontier = [&prompt[..], &output[..]].concat();
    lease.commit(Vec::new(), None, frontier.clone()).expect("commit");
    acquire(&cache, &[90], true).invalidate();
    let mut retry = acquire(&cache, &prompt, true);
    assert_eq!(retry.cached_tokens(), prompt.len());
    assert_eq!(hash(&runner, &retry), expected);
    // Reusing the exact checkpoint does not publish a new prompt snapshot;
    // it still needs the same protection when this retry finishes.
    append(&runner, &mut retry, &output);
    retry.commit(Vec::new(), None, frontier.clone()).expect("commit");
    acquire(&cache, &[91], true).invalidate();
    let mut repeated = acquire(&cache, &prompt, true);
    assert_eq!(repeated.cached_tokens(), prompt.len());
    repeated.invalidate();
}

#[test]
fn optional_frontiers_leave_the_next_prompt_a_complete_capture() {
    let temp = tempfile::tempdir().expect("temporary directory");
    for disk_on in [false, true] {
        let runner = Arc::new(FakeRunner {
            private_blocks: 2,
            check_capacity: true,
            ..FakeRunner::default()
        });
        let disk = disk_on.then(|| disk_options(temp.path(), 0, 0));
        {
            let cache =
                ComponentTextCache::new(runner.clone(), 1, 1 << 22, disk.as_ref(), false, 0, true)
                    .expect("cache");
            let prompt = [1, 2, 3, 4];
            let mut first = acquire(&cache, &prompt, true);
            commit_with_output(&runner, &mut first, &prompt, &[5, 6, 7, 8]);
            let other = [90, 91, 92, 93];
            let mut peer = acquire(&cache, &other, true);
            append(&runner, &mut peer, &other);
            capture_with(&mut peer, &other, SnapshotPurpose::Retry);
            peer.invalidate();
            // The optional copy did not take the last private-state block and
            // force the next unrelated prompt to evict the earlier retry.
            let mut retry = acquire(&cache, &prompt, true);
            assert_eq!(retry.cached_tokens(), prompt.len(), "disk {disk_on}");
            retry.invalidate();
            cache.flush_disk();
        }
        if disk_on {
            let ledger = gufo_cache::ResourceLedger::new(gufo_cache::ResourceLimits::new(
                1 << 24,
                1 << 24,
                1 << 20,
                1 << 20,
            ));
            let store = gufo_cache::disk::DiskStore::open(&ledger, temp.path(), 1 << 20)
                .expect("disk store");
            for entry in store.entries() {
                assert_ne!(entry.manifest().purpose, gufo_cache::CheckpointPurpose::Generated);
            }
        }
    }
}

#[test]
fn commit_completes_deferred_work_for_the_frontier_task_only() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 2);
    let prompt = [1, 2, 3, 4];
    // A frontier past the prompt with no peer: the task captures it beside
    // the next admission, so the commit completes its deferred work.
    let mut first = acquire(&cache, &prompt, true);
    commit_with_output(&runner, &mut first, &prompt, &[5, 6, 7, 8]);
    assert_eq!(runner.adapter().frontier_materializations(), 1);
    // No frontier capture at the prompt's end.
    let other = [90, 91, 92, 93];
    let mut second = acquire(&cache, &other, true);
    append(&runner, &mut second, &other);
    second.commit(Vec::new(), None, other.to_vec()).expect("commit");
    assert_eq!(runner.adapter().frontier_materializations(), 1);
    // A busy peer: the commit captures the frontier itself, whose capture
    // scope completes the work.
    let mut peer = acquire(&cache, &[70, 71], true);
    let mut busy = acquire(&cache, &[80, 81], true);
    commit_with_output(&runner, &mut busy, &[80, 81], &[82, 83]);
    assert_eq!(runner.adapter().frontier_materializations(), 1);
    peer.invalidate();
}

#[test]
fn prompt_capture_reclaims_unused_generated_state_first() {
    let runner = Arc::new(FakeRunner { private_blocks: 2, ..FakeRunner::default() });
    let cache = cache(&runner, 1);
    let prompt = [1, 2, 3, 4];
    let mut first = acquire(&cache, &prompt, true);
    commit_with_output(&runner, &mut first, &prompt, &[50, 51, 52, 53]);
    let other = [90, 91, 92, 93];
    let mut peer = acquire(&cache, &other, true);
    append(&runner, &mut peer, &other);
    capture_with(&mut peer, &other, SnapshotPurpose::Retry);
    peer.invalidate();
    let mut retry = acquire(&cache, &prompt, true);
    assert_eq!(retry.cached_tokens(), prompt.len());
    retry.invalidate();
}

/// Blocks the first allocation another thread makes until released, or
/// refuses it.
struct FrontierGate {
    entered: std::sync::mpsc::SyncSender<()>,
    release: Mutex<std::sync::mpsc::Receiver<()>>,
    refuse: bool,
    seen: std::sync::atomic::AtomicBool,
}

struct FrontierGateHooks(Arc<FrontierGate>);

impl Hooks for FrontierGateHooks {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        _ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let gate = self.0.clone();
        let allocate = resources.allocate.clone();
        let foreground = std::thread::current().id();
        resources.allocate = Arc::new(move |request| {
            if std::thread::current().id() != foreground && !gate.seen.swap(true, Ordering::SeqCst)
            {
                if gate.refuse {
                    return Err(gufo_cache::Error::Exhausted);
                }
                let _ = gate.entered.send(());
                let _ = lock(&gate.release).recv();
            }
            allocate(request)
        });
        Ok(())
    }
}

#[test]
fn idle_frontier_capture_returns_before_copy_and_admission_waits() {
    let (entered, entered_rx) = std::sync::mpsc::sync_channel(1);
    let (release, release_rx) = std::sync::mpsc::sync_channel(1);
    let gate = Arc::new(FrontierGate {
        entered,
        release: Mutex::new(release_rx),
        refuse: false,
        seen: std::sync::atomic::AtomicBool::new(false),
    });
    let runner = Arc::new(FakeRunner::with_hooks(FrontierGateHooks(gate)));
    let cache = cache(&runner, 1);
    let prompt = [1, 2, 3];
    let frontier = [1, 2, 3, 4, 5];
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &frontier);
    lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
    // Commit returned although its idle task cannot copy the slot yet.
    entered_rx.recv().expect("frontier task started");
    std::thread::scope(|scope| {
        let next = scope.spawn(|| acquire(&cache, &[9], true));
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!next.is_finished(), "admission waits for the frontier task");
        release.send(()).expect("release");
        next.join().expect("admission").invalidate();
    });
    let mut replay = acquire(&cache, &frontier, true);
    assert_eq!(replay.cached_tokens(), frontier.len());
    replay.invalidate();
}

#[test]
fn idle_frontier_setup_refusal_keeps_the_completed_live_execution() {
    let (entered, _entered_rx) = std::sync::mpsc::sync_channel(1);
    let (_release, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let gate = Arc::new(FrontierGate {
        entered,
        release: Mutex::new(release_rx),
        refuse: true,
        seen: std::sync::atomic::AtomicBool::new(false),
    });
    let runner = Arc::new(FakeRunner::with_hooks(FrontierGateHooks(gate)));
    let cache = cache(&runner, 1);
    let prompt = [1, 2, 3];
    let frontier = [1, 2, 3, 4];
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &frontier);
    let expected = hash(&runner, &lease);
    lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
    let mut next = acquire(&cache, &frontier, true);
    assert_eq!(next.cached_tokens(), frontier.len());
    assert_eq!(next.restored_snapshot_bytes(), 0);
    assert_eq!(hash(&runner, &next), expected);
    next.invalidate();
}

/// A full ledger at the end of a turn costs the session its live record, not
/// the reply: commit returns, and the next turn restores from a checkpoint.
#[test]
fn full_ledger_leaves_the_frontier_unindexed() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 1);
    let prompt = [1, 2, 3];
    let frontier = [1, 2, 3, 4];
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &frontier);
    // Nothing is retained, so the reclaim finds nothing to free.
    let mut next = None;
    let logs = capture_logs(|| {
        runner.ledger().fail_after(gufo_cache::LedgerStep::Reserve, 0).expect("fault");
        lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
        runner.ledger().clear_faults();
        // Acquire waits for the idle frontier worker, which may log too.
        next = Some(acquire(&cache, &frontier, true));
    });
    assert!(logs.contains("event=live_frontier_refused reason=allocation tokens=4"), "{logs}");
    let mut next = next.expect("next lease");
    assert_eq!(next.cached_tokens(), frontier.len());
    assert_ne!(next.restored_snapshot_bytes(), 0);
    next.invalidate();
}

/// When the reclaim frees a record, the insert is retried and the frontier
/// stays live. The injected fault is one-shot, so this checks the retry,
/// not how many bytes the reclaim freed.
#[test]
fn full_ledger_reclaims_for_the_live_frontier() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 1);
    let prompt = [1, 2, 3];
    let frontier = [1, 2, 3, 4];
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &prompt);
    capture_with(&mut lease, &prompt, SnapshotPurpose::Continuation);
    append(&runner, &mut lease, &frontier[prompt.len()..]);
    let expected = hash(&runner, &lease);
    runner.ledger().fail_after(gufo_cache::LedgerStep::Reserve, 0).expect("fault");
    lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
    runner.ledger().clear_faults();
    let mut next = acquire(&cache, &frontier, true);
    assert_eq!(next.cached_tokens(), frontier.len());
    assert_eq!(next.restored_snapshot_bytes(), 0);
    assert_eq!(hash(&runner, &next), expected);
    next.invalidate();
}

/// A capture larger than the RAM budget goes to disk only. A full ledger
/// when it is published refuses the disk write, not the reply. In this fake
/// the frontier's tokens cost as many bytes as its rows, so the live record
/// and the idle worker's frontier write are refused too, and the next turn
/// prefills.
#[test]
fn full_ledger_refuses_the_disk_write_not_the_reply() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let runner =
        Arc::new(FakeRunner { private_blocks: 2, rows_per_chunk: 4096, ..FakeRunner::default() });
    const RAM: usize = 448 << 10;
    let cache = ComponentTextCache::new(runner.clone(), 1, RAM, Some(&disk), false, 0, true)
        .expect("cache");
    let prompt = iota(65536, 10);
    let mut frontier = prompt.clone();
    frontier.push(7);
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &prompt);
    let bytes = lease.capture_bytes().expect("capture bytes");
    assert!(bytes > RAM);
    assert!(lease.try_reserve_snapshot(
        bytes,
        prompt.len(),
        false,
        SnapshotPurpose::Continuation,
        &prompt
    ));
    let snapshot = lease.capture().expect("capture");
    append(&runner, &mut lease, &frontier[prompt.len()..]);
    let mut next = None;
    let logs = capture_logs(|| {
        runner.ledger().fail_after(gufo_cache::LedgerStep::Reserve, 0).expect("fault");
        lease.commit(prompt.clone(), Some(Arc::new(snapshot)), frontier.clone()).expect("commit");
        runner.ledger().clear_faults();
        next = Some(acquire(&cache, &frontier, true));
    });
    assert!(logs.contains("event=persistence_refused reason=allocation tokens=65536"), "{logs}");
    assert!(logs.contains("event=live_frontier_refused reason=allocation tokens=65537"), "{logs}");
    let mut next = next.expect("next lease");
    assert_eq!(next.cached_tokens(), 0);
    next.invalidate();
}

#[test]
fn generated_frontier_survives_reassignment_and_restart() {
    for disk_on in [false, true] {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk_on.then(|| disk_options(temp.path(), 0, 2048));
        let runner = Arc::new(FakeRunner { alignment: 4, ..FakeRunner::default() });
        let prompt = [1, 2, 3, 4];
        let frontier = [1, 2, 3, 4, 50, 51, 52];
        let continuation = [&frontier[..], &[60]].concat();
        let expected;
        {
            let cache =
                ComponentTextCache::new(runner.clone(), 1, 1 << 22, disk.as_ref(), false, 0, true)
                    .expect("cache");
            let mut lease = acquire(&cache, &prompt, true);
            append(&runner, &mut lease, &prompt);
            capture_with(&mut lease, &prompt, SnapshotPurpose::Continuation);
            append(&runner, &mut lease, &frontier[prompt.len()..]);
            expected = hash(&runner, &lease);
            lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
            drop(lease);
            // With one slot this destroys the live frontier. Its retained
            // copy still includes the output, below the disk step.
            acquire(&cache, &[90, 91], true).invalidate();
            let mut resumed = acquire(&cache, &continuation, true);
            assert_eq!(resumed.cached_tokens(), frontier.len(), "disk {disk_on}");
            assert_eq!(hash(&runner, &resumed), expected);
            resumed.invalidate();
            cache.flush_disk();
        }
        if disk_on {
            let cache =
                ComponentTextCache::new(runner.clone(), 1, 1 << 22, disk.as_ref(), false, 0, true)
                    .expect("cache");
            let mut resumed = acquire(&cache, &continuation, true);
            assert!(resumed.restored_from_disk());
            assert_eq!(resumed.cached_tokens(), frontier.len());
            assert_eq!(hash(&runner, &resumed), expected);
            resumed.invalidate();
        }
    }
}

fn capture_with(
    lease: &mut ComponentLease<FakeRunner>,
    tokens: &[Token],
    purpose: SnapshotPurpose,
) {
    let bytes = lease.capture_bytes().expect("capture bytes");
    assert!(lease.try_reserve_snapshot(bytes, tokens.len(), false, purpose, &[]));
    let snapshot = lease.capture().expect("capture");
    assert!(
        lease.publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false).expect("publish") != 0
    );
}

#[test]
fn edit_boundaries_survive_actual_backing_pressure() {
    let runner = Arc::new(FakeRunner { private_blocks: 4, ..FakeRunner::default() });
    let cache = cache(&runner, 1);
    for family in 100..104 {
        let tokens = [family; 12];
        let mut lease = acquire(&cache, &tokens, true);
        append(&runner, &mut lease, &tokens);
        capture_with(&mut lease, &tokens, SnapshotPurpose::Continuation);
        lease.commit(Vec::new(), None, tokens.to_vec()).expect("commit");
    }
    let prompt = iota(12, 1);
    {
        let mut lease = acquire(&cache, &prompt, true);
        for end in [4usize, 8, 12] {
            append(&runner, &mut lease, &prompt[end - 4..end]);
            capture_with(
                &mut lease,
                &prompt[..end],
                if end == prompt.len() {
                    SnapshotPurpose::Continuation
                } else {
                    SnapshotPurpose::History
                },
            );
        }
        lease.commit(Vec::new(), None, prompt.clone()).expect("commit");
    }
    for edit in [5usize, 9] {
        let mut branch = prompt.clone();
        branch[edit] += 1000;
        let mut lease = acquire(&cache, &branch, true);
        let cached = if edit < 8 { 4 } else { 8 };
        assert_eq!(lease.cached_tokens(), cached);
        append(&runner, &mut lease, &branch[cached..]);
        let restored_hash = hash(&runner, &lease);
        let cold_runner = Arc::new(FakeRunner::default());
        let cold = self::cache(&cold_runner, 1);
        let mut control = acquire(&cold, &branch, false);
        append(&cold_runner, &mut control, &branch);
        assert_eq!(restored_hash, hash(&cold_runner, &control));
    }
}

#[test]
fn reused_conversation_outlives_one_use_requests() {
    // Backing holds three private states. A continued conversation keeps its
    // latest boundary while newer one-use requests replace each other.
    let runner = Arc::new(FakeRunner { private_blocks: 3, ..FakeRunner::default() });
    let cache = cache(&runner, 1);
    let turn = |tokens: &[Token]| {
        let mut lease = acquire(&cache, tokens, true);
        let cached = lease.cached_tokens();
        append(&runner, &mut lease, &tokens[cached..]);
        capture_with(&mut lease, tokens, SnapshotPurpose::Continuation);
        lease.commit(Vec::new(), None, tokens.to_vec()).expect("commit");
        cached
    };
    let mut conversation = vec![7; 12];
    assert_eq!(turn(&conversation), 0);
    conversation.resize(16, 8);
    assert_eq!(turn(&conversation), 12);
    for other in 100..103 {
        assert_eq!(turn(&[other; 12]), 0);
    }
    conversation.push(9);
    assert_eq!(turn(&conversation), 16);
}

#[test]
fn restart_and_corruption() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 7, 2048);
    let prompt = iota(9, 10);
    let token;
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut first = request(&pool, &prompt, options(true, 0));
        prefill(&mut first);
        token = generate(&mut first);
        first.commit().expect("commit");
        pool.flush_disk();
    }
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut retry = request(&pool, &prompt, options(true, 0));
        assert!(retry.cache_disk_hit());
        assert_eq!(retry.cached_prompt_tokens(), prompt.len());
        assert_eq!(generate(&mut retry), token);
        retry.commit().expect("commit");
        pool.flush_disk();
    }
    for kind in ["chunks", "private"] {
        for file in std::fs::read_dir(temp.path().join("v2").join(kind)).expect("directory") {
            let path = file.expect("entry").path();
            let mut bytes = std::fs::read(&path).expect("read");
            bytes[0] ^= 0x5a;
            std::fs::write(&path, bytes).expect("write");
        }
    }
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, &disk);
    let mut corrupted = request(&pool, &prompt, options(true, 0));
    assert!(!corrupted.cache_hit());
    prefill(&mut corrupted);
    assert_eq!(generate(&mut corrupted), token);
    corrupted.invalidate();
}

#[test]
fn failed_capture_keeps_published_boundary() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 1);
    let prompt = iota(42, 10);
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &prompt[..40]);
    let expected = hash(&runner, &lease);
    capture_with(&mut lease, &prompt[..40], SnapshotPurpose::Continuation);
    append(&runner, &mut lease, &prompt[40..]);
    let bytes = lease.capture_bytes().expect("capture bytes");
    assert!(lease.try_reserve_snapshot(bytes, 42, false, SnapshotPurpose::Continuation, &[]));
    runner.adapter().fail_next_transfer();
    assert!(lease.capture().is_err());
    lease.invalidate();
    let restored = acquire(&cache, &prompt[..40], true);
    assert_eq!(restored.cached_tokens(), 40);
    assert_eq!(hash(&runner, &restored), expected);
}

use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use component_fixture::{FakeResources, lock};
use gufo_cache::resources::{BackingMetrics, CaptureBuffer, CaptureStorage};
use gufo_cache::testing::FakeSlot;
use gufo_cache::{
    Payload, PayloadRequest, Region, ResourceCharge, ResourceLedger, ResourceReservation, SlotLease,
};
use gufo_serve::pool::TextRunnerRamCacheOptions;

type FakeDyn = dyn gufo_cache::Adapter<Slot = FakeSlot>;

/// Counts reallocated prefixes and failed allocations under pressure.
#[derive(Default)]
struct PressureState {
    capacity_check: bool,
    inherited_boundary: AtomicUsize,
    recopied_prefixes: AtomicUsize,
    rejected_plans: AtomicUsize,
    failed_allocations: AtomicUsize,
}

struct PressureHooks(Arc<PressureState>);

impl Hooks for PressureHooks {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let state = self.0.clone();
        let allocate = resources.allocate.clone();
        resources.allocate = Arc::new(move |request: &PayloadRequest| {
            if request.category == ResourceCategory::BackingAssigned
                && (request.first as usize) < state.inherited_boundary.load(Ordering::Relaxed)
            {
                state.recopied_prefixes.fetch_add(1, Ordering::Relaxed);
            }
            let buffer = allocate(request);
            if buffer.as_ref().is_err_and(gufo_cache::Error::is_exhausted) {
                state.failed_allocations.fetch_add(1, Ordering::Relaxed);
            }
            buffer
        });
        if self.0.capacity_check {
            let state = self.0.clone();
            let ledger = ledger.clone();
            resources.can_capture = Some(Arc::new(move |payloads: &[PayloadRequest]| {
                let needs_private =
                    payloads.iter().any(|p| p.category == ResourceCategory::PrivateState);
                let fits = !needs_private
                    || ledger.snapshot().bytes[ResourceCategory::PrivateState.index()] == 0;
                if !fits {
                    state.rejected_plans.fetch_add(1, Ordering::Relaxed);
                }
                fits
            }));
        }
        Ok(())
    }
}

fn backing_pressure_keeps_shared_prefix(capacity_check: bool) {
    let state = Arc::new(PressureState { capacity_check, ..PressureState::default() });
    // The next private frontier cannot fit until the old checkpoint leaves.
    let runner = Arc::new(FakeRunner {
        private_blocks: 1,
        ..FakeRunner::with_hooks(PressureHooks(state.clone()))
    });
    let cache = cache(&runner, 1);
    let prompt = iota(80, 10);
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &prompt[..64]);
    capture_with(&mut lease, &prompt[..64], SnapshotPurpose::Continuation);
    state.inherited_boundary.store(64, Ordering::Relaxed);
    append(&runner, &mut lease, &prompt[64..]);
    let expected = hash(&runner, &lease);
    capture_with(&mut lease, &prompt, SnapshotPurpose::Continuation);
    assert_eq!(state.recopied_prefixes.load(Ordering::Relaxed), 0);
    if capacity_check {
        assert!(state.rejected_plans.load(Ordering::Relaxed) != 0);
        assert_eq!(state.failed_allocations.load(Ordering::Relaxed), 0);
    } else {
        assert!(state.failed_allocations.load(Ordering::Relaxed) != 0);
    }
    assert!(!lease.has_snapshot_for(&prompt[..64]));
    lease.invalidate();
    let restored = acquire(&cache, &prompt, true);
    assert_eq!(restored.cached_tokens(), prompt.len());
    assert_eq!(hash(&runner, &restored), expected);
}

#[test]
fn backing_pressure_keeps_shared_prefix_by_allocation() {
    backing_pressure_keeps_shared_prefix(false);
}

#[test]
fn backing_pressure_keeps_shared_prefix_by_capacity_check() {
    backing_pressure_keeps_shared_prefix(true);
}

/// A committed copy in a grouped run of pages; no borrowing.
struct CopyStorage {
    reservation: ResourceReservation,
    owner: Region,
}

impl CaptureStorage<FakeDyn> for CopyStorage {
    fn finish(self: Box<Self>) -> gufo_cache::Result<Payload> {
        let mut reservation = self.reservation;
        Payload::committed(reservation.convert()?, self.owner)
    }

    fn borrow(
        self: Box<Self>,
        _lease: &mut SlotLease<FakeDyn>,
        _source: Option<Region>,
    ) -> gufo_cache::Result<Payload> {
        Err(gufo_cache::Error::Logic("fragmented storage cannot borrow"))
    }

    fn can_borrow(&self) -> bool {
        false
    }
}

struct FragmentedHooks(Arc<AtomicUsize>);

impl Hooks for FragmentedHooks {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let mut pages = Vec::new();
        for _ in 0..6 {
            pages.push(ledger.reserve(ResourceCategory::BackingFree, 16)?.convert()?);
        }
        // Free runs of 32, 16 and 16 bytes: two 16-byte row captures and the
        // 32-byte state fit only largest first. The occupied pages cannot be
        // evicted.
        let mut occupied = Vec::new();
        for i in 0..2 {
            occupied
                .push(pages[2 + 2 * i].reserve_backing(ResourceCategory::PrivateState)?.convert()?);
        }
        let data = gufo_cache::HostMemory::zeroed(96);
        let pages = Arc::new(pages);
        resources.owner = Some(Arc::new((pages.clone(), occupied)));
        let failed = self.0.clone();
        resources.allocate = Arc::new(move |request: &PayloadRequest| {
            let count = request.bytes.div_ceil(16);
            let first = ResourceCharge::find_free_backing(&pages, count, false)?;
            if first == pages.len() {
                failed.fetch_add(1, Ordering::Relaxed);
                return Err(gufo_cache::Error::Exhausted);
            }
            let reservation = ResourceCharge::reserve_backing_group(
                &pages[first..first + count],
                request.category,
            )?;
            let owner = Region::of(data.clone(), first * 16, count * 16)?;
            Ok(CaptureBuffer::new(owner.clone(), Box::new(CopyStorage { reservation, owner })))
        });
        Ok(())
    }
}

#[test]
fn fragmented_backing_keeps_complete_prompt() {
    let failed = Arc::new(AtomicUsize::new(0));
    let runner = Arc::new(FakeRunner::with_hooks(FragmentedHooks(failed.clone())));
    let cache = cache(&runner, 1);
    let prompt = [10, 11, 12, 13];
    let mut lease = acquire(&cache, &prompt, true);
    append(&runner, &mut lease, &prompt);
    let expected = hash(&runner, &lease);
    let bytes = lease.capture_bytes().expect("capture bytes");
    assert!(lease.try_reserve_snapshot(
        bytes,
        prompt.len(),
        false,
        SnapshotPurpose::Continuation,
        &[]
    ));
    let snapshot = lease.capture().expect("fragmented backing rejected a complete prompt");
    assert!(
        lease.publish_snapshot(prompt.to_vec(), Arc::new(snapshot), false).expect("publish") != 0
    );
    assert_eq!(failed.load(Ordering::Relaxed), 0);
    lease.invalidate();
    let mut restored = acquire(&cache, &prompt, true);
    assert_eq!(restored.cached_tokens(), prompt.len());
    assert_eq!(hash(&runner, &restored), expected);
    append(&runner, &mut restored, &[99]);
}

fn managed_bytes(directory: &std::path::Path) -> u64 {
    fn walk(path: &std::path::Path) -> u64 {
        let Ok(entries) = std::fs::read_dir(path) else {
            return 0;
        };
        entries
            .flatten()
            .map(|entry| {
                let path = entry.path();
                if path.is_dir() { walk(&path) } else { entry.metadata().map_or(0, |m| m.len()) }
            })
            .sum()
    }
    walk(&directory.join("v2"))
}

/// One complete request through a fresh pool on `disk`, committed.
/// Persists `prompt` with one generated token; the executed frontier.
fn persist_prompt(disk: &TextRunnerDiskCacheOptions, prompt: &[Token]) -> Vec<Token> {
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, disk);
    let mut request = request(&pool, prompt, options(true, 0));
    prefill(&mut request);
    let token = generate(&mut request);
    assert!(request.commit().expect("commit").disk_queued_bytes > 0);
    pool.flush_disk();
    [prompt, &[token]].concat()
}

#[test]
fn disk_budget_evicts_an_unpinned_conversation() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let mut disk = disk_options(temp.path(), 7, 2048);
    disk.capacity_bytes = 1024;
    let first = iota(9, 10);
    let mut second = first.clone();
    second[0] = 999;
    persist_prompt(&disk, &first);
    let second_frontier = persist_prompt(&disk, &second);
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, &disk);
    let mut retained = request(&pool, &second_frontier, options(true, 0));
    assert!(retained.cache_disk_hit());
    retained.invalidate();
    let mut evicted = request(&pool, &first, options(true, 0));
    assert!(!evicted.cache_hit());
    evicted.invalidate();
}

#[test]
fn unpersisted_request_stays_off_disk() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let prompt = iota(9, 10);
    let acquire = |pool: &TextRunnerPool<FakeRunner>, persist: bool| {
        let mut options = options(true, 0);
        options.persist = persist;
        request(pool, &prompt, options)
    };
    let token;
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut first = acquire(&pool, false);
        prefill(&mut first);
        token = generate(&mut first);
        assert_eq!(first.commit().expect("commit").disk_queued_bytes, 0);
        // The RAM cache still serves the prompt within this process.
        let mut again = acquire(&pool, false);
        assert!(again.cache_hit() && !again.cache_disk_hit());
        assert_eq!(again.cached_prompt_tokens(), prompt.len());
        again.invalidate();
        pool.flush_disk();
    }
    assert_eq!(managed_bytes(temp.path()), 0);
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut cold = acquire(&pool, true);
        assert!(!cold.cache_hit());
        prefill(&mut cold);
        assert_eq!(generate(&mut cold), token);
        assert!(cold.commit().expect("commit").disk_queued_bytes > 0);
        pool.flush_disk();
    }
    assert!(managed_bytes(temp.path()) > 0);
    // Reading what other requests stored is allowed.
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, &disk);
    let mut reader = acquire(&pool, false);
    assert!(reader.cache_disk_hit());
    assert_eq!(reader.cached_prompt_tokens(), prompt.len());
    reader.invalidate();
}

/// A read-only request (`cache_capture: false`, Gufo #1773) reuses RAM and
/// disk checkpoints but captures nothing of its own, keeps no live frontier,
/// and still reports what it reused (`UncapturedRequestReusesWithoutCapturing`).
#[test]
fn uncaptured_request_reuses_without_capturing() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let prefix = iota(9, 10);
    let turn_a = [prefix.clone(), vec![19, 20, 21]].concat();
    let turn_b = [prefix.clone(), vec![30, 31, 32]].concat();
    let unseen = iota(9, 40);
    let acquire = |pool: &TextRunnerPool<FakeRunner>, prompt: &[Token], capture: bool| {
        let mut options = options(true, 0);
        options.capture = capture;
        request(pool, prompt, options)
    };
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut cold = acquire(&pool, &prefix, false);
        assert!(!cold.cache_hit());
        prefill(&mut cold);
        generate(&mut cold);
        let cold_commit = cold.commit().expect("commit");
        assert!(cold_commit.snapshot_bytes == 0 && cold_commit.disk_queued_bytes == 0);
        assert_eq!(pool.cached_prefix_tokens(&prefix, None, &RequestLora::default()), 0);
        // Nothing was retained in RAM or as an idle live frontier.
        let mut again = acquire(&pool, &prefix, false);
        assert!(!again.cache_hit() && again.cached_prompt_tokens() == 0);
        again.invalidate();
        pool.flush_disk();
    }
    assert_eq!(managed_bytes(temp.path()), 0);
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        // Seed a shared prefix normally (RAM and disk).
        let mut seed = acquire(&pool, &prefix, true);
        prefill(&mut seed);
        generate(&mut seed);
        assert!(seed.commit().expect("commit").disk_queued_bytes > 0);
        assert_eq!(pool.cached_prefix_tokens(&prefix, None, &RequestLora::default()), prefix.len());

        // Read-only turns reuse the prefix without capturing their own
        // tails.
        let mut ro_a = acquire(&pool, &turn_a, false);
        assert!(ro_a.cache_hit() && !ro_a.cache_disk_hit());
        assert_eq!(ro_a.cached_prompt_tokens(), prefix.len());
        assert_eq!(ro_a.share_checkpoint(turn_a.len() - 1), 0);
        prefill(&mut ro_a);
        generate(&mut ro_a);
        let ro_commit = ro_a.commit().expect("commit");
        assert!(ro_commit.snapshot_bytes == 0 && ro_commit.disk_queued_bytes == 0);
        assert_eq!(pool.cached_prefix_tokens(&turn_a, None, &RequestLora::default()), prefix.len());

        // A later read-only turn still hits the untouched shared prefix.
        let mut ro_b = acquire(&pool, &turn_b, false);
        assert!(ro_b.cache_hit() && ro_b.cached_prompt_tokens() == prefix.len());
        ro_b.invalidate();

        // Cancelling a read-only request also retains nothing.
        let mut cancelled = acquire(&pool, &unseen, false);
        prefill(&mut cancelled);
        let cancel_commit = cancelled.cancel();
        assert!(
            cancel_commit.snapshot_bytes == 0
                && cancel_commit.disk_queued_bytes == 0
                && cancel_commit.component_cache.is_some()
        );
        assert_eq!(pool.cached_prefix_tokens(&unseen, None, &RequestLora::default()), 0);
        pool.flush_disk();
    }
    let persisted = managed_bytes(temp.path());
    assert!(persisted > 0);
    {
        // After a restart, read-only requests still restore from disk
        // without capturing into RAM or queueing new disk writes.
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut disk_reader = acquire(&pool, &turn_a, false);
        assert!(disk_reader.cache_disk_hit());
        assert_eq!(disk_reader.cached_prompt_tokens(), prefix.len());
        prefill(&mut disk_reader);
        generate(&mut disk_reader);
        let commit = disk_reader.commit().expect("commit");
        assert!(commit.snapshot_bytes == 0 && commit.disk_queued_bytes == 0);
        // The response still reports what the read-only request reused.
        let component = commit.component_cache.expect("component cache report");
        assert!(
            component.selected == prefix.len()
                && component.restored_bytes > 0
                && component.captures == 0
        );
        assert_eq!(pool.cached_prefix_tokens(&turn_a, None, &RequestLora::default()), prefix.len());
        // Neither the restored prefix nor the new suffix went into RAM.
        let mut again = acquire(&pool, &turn_a, false);
        assert!(again.cache_disk_hit());
        assert_eq!(again.cached_prompt_tokens(), prefix.len());
        again.invalidate();
        pool.flush_disk();
    }
    assert_eq!(managed_bytes(temp.path()), persisted);
}

/// The stable boundary plans a prompt checkpoint: a capturing request ends
/// a prefill pass there and keeps it in RAM and on disk; a read-only one
/// prefills in one pass and keeps neither
/// (`UncapturedRequestSkipsPromptCheckpoints`).
#[test]
fn uncaptured_request_skips_prompt_checkpoints() {
    let prompt = iota(40, 10);
    let mut branch = prompt.clone();
    *branch.last_mut().expect("token") = 999;
    for capture in [true, false] {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk_options(temp.path(), 0, 1);
        {
            let runner = Arc::new(FakeRunner::default());
            let pool = disk_pool(&runner, 2, &disk);
            let mut options = options(true, 35);
            options.capture = capture;
            let mut request = request(&pool, &prompt, options);
            while !request.prefill_complete() {
                request.prefill(64).expect("prefill");
            }
            assert_eq!(runner.pass_ends(), if capture { vec![35, 40] } else { vec![40] });
            generate(&mut request);
            let commit = request.commit().expect("commit");
            assert!(capture || (commit.snapshot_bytes == 0 && commit.disk_queued_bytes == 0));
            assert_eq!(
                pool.cached_prefix_tokens(&branch, None, &RequestLora::default()),
                if capture { 35 } else { 0 }
            );
            pool.flush_disk();
        }
        assert_eq!(capture, managed_bytes(temp.path()) > 0);
    }
}

/// A read-only side request that replays a conversation must not consume
/// that conversation's idle live frontier: it would end with no frontier,
/// and the conversation's next turn would lose its live continuation. With
/// one slot it takes that frontier cold anyway, so it continues it in place
/// (`UncapturedRequestKeepsAnotherConversationsLiveFrontier`).
#[test]
fn uncaptured_request_keeps_another_conversations_live_frontier() {
    let turn = |runner: &Arc<FakeRunner>,
                cache: &ComponentTextCache<FakeRunner>,
                tokens: &[Token],
                capture: bool| {
        let mut lease = cache
            .acquire_claiming(
                tokens,
                None,
                None,
                true,
                0,
                true,
                true,
                None,
                None,
                0,
                capture,
                &RequestLora::default(),
            )
            .expect("acquire")
            .expect("not cancelled");
        let live = lease.cache_hit() && lease.restored_snapshot_bytes() == 0;
        let cached = lease.cached_tokens();
        append(runner, &mut lease, &tokens[cached..]);
        lease.commit(Vec::new(), None, tokens.to_vec()).expect("commit");
        if live { cached } else { 0 }
    };
    let runner = Arc::new(FakeRunner::default());
    let two = cache(&runner, 2);
    let mut conversation = vec![7; 12];
    turn(&runner, &two, &conversation, true);
    let mut side = conversation.clone();
    side.push(9);
    turn(&runner, &two, &side, false);
    let frontier = conversation.len();
    conversation.push(8);
    assert_eq!(turn(&runner, &two, &conversation, true), frontier);
    let runner = Arc::new(FakeRunner::default());
    let single = cache(&runner, 1);
    turn(&runner, &single, &conversation, true);
    let mut side = conversation.clone();
    side.push(9);
    assert_eq!(turn(&runner, &single, &side, false), conversation.len());
}

#[test]
fn unpersisted_over_ram_capture_is_refused() {
    // A checkpoint larger than the RAM budget would be staged for disk
    // only; a request that stays off disk refuses it instead.
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let runner =
        Arc::new(FakeRunner { private_blocks: 2, rows_per_chunk: 4096, ..FakeRunner::default() });
    const RAM: usize = 448 << 10;
    {
        let cache = ComponentTextCache::new(runner.clone(), 1, RAM, Some(&disk), false, 0, true)
            .expect("cache");
        let prompt = iota(65536, 10);
        let mut lease = cache
            .acquire(&prompt, None, None, true, 0, true, false)
            .expect("acquire")
            .expect("not cancelled");
        append(&runner, &mut lease, &prompt);
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(bytes > RAM);
        assert!(lease.try_reserve_snapshot(
            bytes,
            prompt.len(),
            false,
            SnapshotPurpose::Continuation,
            &prompt
        ));
        assert!(lease.capture().is_err());
        lease.invalidate();
        cache.flush_disk();
    }
    assert_eq!(managed_bytes(temp.path()), 0);
}

use std::cell::RefCell;
use std::rc::Rc;

use gufo_cache::disk::{DiskReadPin, DiskStore};
use gufo_serve::component_text_cache::DiskMetadataTesting;

/// What this thread logs at info level or above while `body` runs, and what
/// the other threads log meanwhile: the persistence worker tracks
/// publications on its own thread. The second part also holds concurrent
/// tests' lines, so only lines no other test can log are checked there.
fn capture_logs_and_workers(body: impl FnOnce()) -> (String, String) {
    gufo_serve::logging::capture_all(|| capture_logs(body))
}

#[test]
fn disk_metadata_allowance_retires_older_conversations() {
    // Over the allowance, each publication retires older disk checkpoints
    // instead of filling the ledger, and never itself (Gufo #1329).
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let first = iota(9, 10);
    let mut second = first.clone();
    second[0] = 999;
    let (published, workers) = capture_logs_and_workers(|| {
        // Startup orphan reclamation holds the store lock on a worker, and a
        // publication's retirement only tries that lock: join it first
        // (Gufo #1482).
        let store: Rc<RefCell<Option<Arc<DiskStore>>>> = Rc::default();
        let hook = {
            let store = store.clone();
            move |recovered: &Arc<DiskStore>| *store.borrow_mut() = Some(recovered.clone())
        };
        let _allowance = DiskMetadataTesting::new(1, Some(Box::new(hook)));
        let runner = Arc::new(FakeRunner::default());
        let cache =
            ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(&disk), false, 0, true)
                .expect("cache");
        store.borrow_mut().take().expect("disk store").wait_for_reclamation().expect("reclamation");
        // Each conversation's checkpoint publishes before the next one's
        // acquire, so the order of acquires and publications does not
        // depend on timing.
        for prompt in [&first, &second] {
            let mut lease = acquire(&cache, prompt, true);
            append(&runner, &mut lease, prompt);
            let bytes = lease.capture_bytes().expect("capture bytes");
            assert!(lease.try_reserve_snapshot(
                bytes,
                prompt.len(),
                false,
                SnapshotPurpose::Continuation,
                prompt
            ));
            let snapshot = lease.capture().expect("capture");
            lease.commit(prompt.clone(), Some(Arc::new(snapshot)), prompt.clone()).expect("commit");
            drop(lease);
            cache.flush_disk();
        }
    });
    assert!(published.contains("disk_metadata_allowance_bytes=1 "), "{published}");
    assert!(
        workers.contains("event=disk_entry_evicted reason=metadata tokens=9"),
        "{published}{workers}"
    );
    assert!(!published.contains("event=capture_refused"), "{published}");
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut retained = request(&pool, &second, options(true, 0));
        assert!(retained.cache_disk_hit());
        retained.invalidate();
        let mut evicted = request(&pool, &first, options(true, 0));
        assert!(!evicted.cache_hit());
        evicted.invalidate();
    }
    // Recovered checkpoints that are pinned stay over the allowance and warn.
    let pins: Rc<RefCell<Vec<DiskReadPin>>> = Rc::default();
    let pinned = capture_logs(|| {
        let hook = {
            let pins = pins.clone();
            move |store: &Arc<DiskStore>| {
                for entry in store.entries() {
                    pins.borrow_mut().push(store.pin(entry.manifest().checkpoint, entry.epoch()));
                }
            }
        };
        let _allowance = DiskMetadataTesting::new(1, Some(Box::new(hook)));
        let runner = Arc::new(FakeRunner::default());
        let _cache = ComponentTextCache::new(runner, 1, 1 << 22, Some(&disk), false, 0, true)
            .expect("cache");
        assert!(pins.borrow().len() == 1 && pins.borrow()[0].is_active());
        pins.borrow_mut().clear();
    });
    assert!(!pinned.contains("event=disk_evicted reason=metadata"), "{pinned}");
    assert!(pinned.contains("event=disk_over_metadata_allowance metadata_bytes="), "{pinned}");
    assert!(pinned.contains(" allowance_bytes=1"), "{pinned}");
    // Unpinned, recovered checkpoints over the allowance retire at startup.
    let recovered = capture_logs(|| {
        let _allowance = DiskMetadataTesting::new(1, None);
        let runner = Arc::new(FakeRunner::default());
        let _cache = ComponentTextCache::new(runner, 1, 1 << 22, Some(&disk), false, 0, true)
            .expect("cache");
    });
    assert!(
        recovered.contains(
            "event=disk_evicted reason=metadata entries=1 metadata_bytes=0 allowance_bytes=1"
        ),
        "{recovered}"
    );
    assert_eq!(managed_bytes(temp.path()), 0);
}

#[test]
fn lowered_disk_budget_evicts_oldest_at_startup() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let mut disk = disk_options(temp.path(), 7, 2048);
    let first = iota(9, 10);
    let mut second = first.clone();
    second[0] = 999;
    for prompt in [&first, &second] {
        // Startup orphan reclamation holds the store lock on a worker, and
        // the catalog writes each checkpoint's use history at teardown only
        // when it gets that lock. A pool torn down during
        // reclamation would leave a smaller directory and a recency that
        // depend on timing, so join reclamation before any write (Gufo
        // #1482). The allowance is the default one, far above these
        // checkpoints.
        let store: Rc<RefCell<Option<Arc<DiskStore>>>> = Rc::default();
        let hook = {
            let store = store.clone();
            move |recovered: &Arc<DiskStore>| *store.borrow_mut() = Some(recovered.clone())
        };
        let _allowance = DiskMetadataTesting::new(1 << 24, Some(Box::new(hook)));
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        store.borrow_mut().take().expect("disk store").wait_for_reclamation().expect("reclamation");
        let mut request = request(&pool, prompt, options(true, 0));
        prefill(&mut request);
        let _ = generate(&mut request);
        assert!(request.commit().expect("commit").disk_queued_bytes > 0);
        pool.flush_disk();
    }
    // Restarting below the retained bytes keeps the budget's meaning: the
    // oldest conversation leaves at startup instead of failing to start.
    disk.capacity_bytes = managed_bytes(temp.path()) as usize / 2;
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, &disk);
    assert!(managed_bytes(temp.path()) <= disk.capacity_bytes as u64);
    let mut retained = request(&pool, &second, options(true, 0));
    assert!(retained.cache_disk_hit());
    retained.invalidate();
    let mut evicted = request(&pool, &first, options(true, 0));
    assert!(!evicted.cache_hit());
    evicted.invalidate();
}

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gufo_serve::component_text_cache::DiskClockTesting;

/// A wall clock tests set, from a whole second near the real time: a stamp
/// lost to a busy flush falls back to a manifest time close to it.
struct TestClock {
    start: SystemTime,
    now: Arc<Mutex<SystemTime>>,
}

impl TestClock {
    fn new() -> (Self, DiskClockTesting) {
        let real = SystemTime::now().duration_since(UNIX_EPOCH).expect("epoch");
        let start = UNIX_EPOCH + Duration::from_secs(real.as_secs());
        let now = Arc::new(Mutex::new(start));
        let installed = {
            let now = now.clone();
            DiskClockTesting::new(Arc::new(move || *lock(&now)))
        };
        (Self { start, now }, installed)
    }

    /// Sets the clock `hours` and `seconds` after the start.
    fn set(&self, hours: u64, seconds: u64) {
        *lock(&self.now) = self.start + Duration::from_secs(hours * 3600 + seconds);
    }
}

/// Runs `body` on a disk pool whose startup orphan reclamation has ended:
/// teardown writes each checkpoint's use history only when it gets the
/// store lock, which that reclamation holds on a worker.
fn with_disk_pool(
    disk: &TextRunnerDiskCacheOptions,
    allowance: usize,
    body: impl FnOnce(&TextRunnerPool<FakeRunner>),
) {
    let store: Rc<RefCell<Option<Arc<DiskStore>>>> = Rc::default();
    let hook = {
        let store = store.clone();
        move |recovered: &Arc<DiskStore>| *store.borrow_mut() = Some(recovered.clone())
    };
    let _allowance = DiskMetadataTesting::new(allowance, Some(Box::new(hook)));
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, disk);
    store.borrow_mut().take().expect("disk store").wait_for_reclamation().expect("reclamation");
    body(&pool);
}

fn publish_conversation(pool: &TextRunnerPool<FakeRunner>, prompt: &[Token]) {
    let mut request = request(pool, prompt, options(true, 0));
    prefill(&mut request);
    let _ = generate(&mut request);
    assert!(request.commit().expect("commit").disk_queued_bytes > 0);
    pool.flush_disk();
}

/// `--cache-disk-max-age` retires a disk checkpoint whose last store or
/// restore is older than the limit, at startup and on each idle tick (Gufo
/// #2061).
#[test]
fn disk_max_age_retires_at_startup_and_while_idle() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let mut disk = disk_options(temp.path(), 7, 2048);
    let first = iota(9, 10);
    let mut second = first.clone();
    second[0] = 999;
    let (clock, _installed) = TestClock::new();
    with_disk_pool(&disk, 1 << 24, |pool| publish_conversation(pool, &first));
    clock.set(20, 0);
    with_disk_pool(&disk, 1 << 24, |pool| publish_conversation(pool, &second));
    let stored = managed_bytes(temp.path());
    clock.set(30, 0);
    // Without the limit nothing changes.
    let unlimited = capture_logs(|| with_disk_pool(&disk, 1 << 24, |_| {}));
    assert!(!unlimited.contains("reason=max_age"), "{unlimited}");
    assert_eq!(managed_bytes(temp.path()), stored);
    disk.max_age = Some(Duration::from_secs(24 * 3600));
    // Each conversation stored its prompt (9 tokens) and its generated
    // frontier (10). At startup both of the conversation stored 30 h ago
    // leave; the one stored 10 h ago stays, and its restore counts as a
    // use.
    let startup = capture_logs(|| {
        with_disk_pool(&disk, 1 << 24, |pool| {
            let mut evicted = request(pool, &first, options(true, 0));
            assert!(!evicted.cache_hit());
            evicted.invalidate();
            let mut retained = request(pool, &second, options(true, 0));
            assert!(retained.cache_disk_hit());
            retained.invalidate();
        });
    });
    assert_eq!(log_lines(&startup, "event=disk_entry_evicted reason=max_age").len(), 2);
    assert!(
        startup.contains("event=disk_evicted reason=max_age entries=2 max_age_s=86400"),
        "{startup}"
    );
    // While idle, 30 h after the store: the restored prompt stays, 20 h
    // after its restore, and the unrestored frontier leaves. Past 24 h
    // after the restore, the prompt leaves too.
    let idle = |hours: u64, seconds: u64| {
        capture_logs(|| {
            with_disk_pool(&disk, 1 << 24, |pool| {
                clock.set(hours, seconds);
                pool.idle();
            });
        })
    };
    let frontier = idle(50, 0);
    assert!(frontier.contains("reason=max_age tokens=10 "), "{frontier}");
    assert!(!frontier.contains("reason=max_age tokens=9 "), "{frontier}");
    assert!(managed_bytes(temp.path()) > 0);
    let prompt = idle(54, 1);
    assert!(prompt.contains("reason=max_age tokens=9 "), "{prompt}");
    assert_eq!(managed_bytes(temp.path()), 0);
}

/// At startup, checkpoints past the age limit leave before the metadata
/// allowance ranks what is left, so the trim never spends a younger
/// checkpoint on room that age retirement frees anyway (Gufo #2061).
#[test]
fn disk_max_age_retires_before_the_metadata_trim() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let mut disk = disk_options(temp.path(), 7, 2048);
    let first = iota(9, 10);
    let mut second = first.clone();
    second[0] = 999;
    let (clock, _installed) = TestClock::new();
    with_disk_pool(&disk, 1 << 24, |pool| publish_conversation(pool, &first));
    clock.set(20, 0);
    with_disk_pool(&disk, 1 << 24, |pool| publish_conversation(pool, &second));
    clock.set(30, 0);
    disk.max_age = Some(Duration::from_secs(24 * 3600));
    // An allowance of one byte fits nothing: the conversation stored 30 h
    // ago leaves for its age, and only the recent one for the allowance.
    let log = capture_logs(|| with_disk_pool(&disk, 1, |_| {}));
    assert!(log.contains("event=disk_evicted reason=max_age entries=2 "), "{log}");
    assert!(log.contains("event=disk_evicted reason=metadata entries=2 "), "{log}");
}

#[test]
fn orphans_leave_before_checkpoints() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let mut disk = disk_options(temp.path(), 7, 2048);
    let first = iota(9, 10);
    let mut second = first.clone();
    second[0] = 999;
    for prompt in [&first, &second] {
        persist_prompt(&disk, prompt);
    }
    // A crash left an unreferenced chunk that pushes the directory over a
    // budget the referenced checkpoints still fit; reclaiming it suffices.
    disk.capacity_bytes = managed_bytes(temp.path()) as usize;
    let orphan = temp.path().join("v2/chunks").join(format!("{}.bin", "f".repeat(32)));
    std::fs::write(&orphan, vec![b'x'; 4096]).expect("orphan");
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, &disk);
    assert!(!orphan.exists());
    assert!(managed_bytes(temp.path()) <= disk.capacity_bytes as u64);
    for prompt in [&first, &second] {
        let mut restored = request(&pool, prompt, options(true, 0));
        assert!(restored.cache_disk_hit());
        restored.invalidate();
    }
}

#[test]
fn warm_disk_reads_only_disk_checkpoints() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 2048);
    let prompt = iota(9, 10);
    let other = iota(8, 40);
    let token;
    {
        let pool = TextRunnerPool::new(Arc::new(FakeRunner::default()), 1, Some(disk.clone()))
            .expect("pool");
        assert!(
            pool.warm_disk(&prompt, None, &RequestLora::default(), 0, std::time::Duration::MAX)
                .is_none()
        );
        let mut first = request(&pool, &prompt, options(true, 0));
        prefill(&mut first);
        token = generate(&mut first);
        first.commit().expect("commit");
        // Live or in RAM: a restore reads nothing from disk.
        assert!(
            pool.warm_disk(&prompt, None, &RequestLora::default(), 0, std::time::Duration::MAX)
                .is_none()
        );
    }
    let pool = TextRunnerPool::new(Arc::new(FakeRunner::default()), 1, Some(disk)).expect("pool");
    assert!(
        pool.warm_disk(&other, None, &RequestLora::default(), 0, std::time::Duration::MAX)
            .is_none()
    );
    // None too when the host lacks the free pages it keeps.
    if let Some(warm) =
        pool.warm_disk(&prompt, None, &RequestLora::default(), 0, std::time::Duration::MAX)
    {
        // One read per checkpoint.
        let again =
            pool.warm_disk(&prompt, None, &RequestLora::default(), 0, std::time::Duration::MAX);
        assert!(
            again.is_none_or(|again| {
                Arc::ptr_eq(&again, &warm) || again.load(Ordering::Acquire)
            })
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !warm.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(warm.load(Ordering::Acquire));
    }
    let mut restored = request(&pool, &prompt, options(true, 0));
    assert!(restored.cache_disk_hit() && restored.cached_prompt_tokens() == prompt.len());
    assert_eq!(generate(&mut restored), token);
    restored.commit().expect("commit");
}

#[test]
fn staging_is_internal() {
    // The legacy option is ignored: even a value below one four-byte row
    // writes and restores through the internal staging buffer.
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 3, 2048);
    let prompt = iota(9, 10);
    persist_prompt(&disk, &prompt);
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, &disk);
    let mut restored = request(&pool, &prompt, options(true, 0));
    assert!(restored.cache_disk_hit());
    restored.invalidate();
}

/// Records the committed budget and the ledger's RAM limit, and pins host
/// bytes per slot stream when `pin` is set.
#[derive(Default)]
struct BudgetState {
    committed: AtomicUsize,
    limit: AtomicUsize,
    pins: Mutex<Vec<ResourceCharge>>,
    pin: bool,
    commit: bool,
    claim: Option<(usize, usize)>,
    /// Host ceiling beyond the 4 MiB the pinned budgets assume.
    extra_ceiling: usize,
    ledger: Mutex<Option<ResourceLedger>>,
}

const PIN: usize = 512 << 10;

struct BudgetHooks(Arc<BudgetState>);

impl Hooks for BudgetHooks {
    fn resource_claim(
        &self,
        _runner: &FakeRunner,
        mut base: gufo_core::text::TextRunnerResourceClaim,
    ) -> gufo_core::text::TextRunnerResourceClaim {
        if self.0.pin {
            let pins = lock(&self.0.pins).len();
            // Automatic is half the available RAM; the ceiling is all of it.
            base.retained_snapshot_capacity_bytes = Some((2 << 20) - pins * PIN / 2);
            base.retained_snapshot_ceiling_bytes =
                Some((4 << 20) + self.0.extra_ceiling - pins * PIN);
        } else if let Some((capacity, ceiling)) = self.0.claim {
            base.retained_snapshot_capacity_bytes = Some(capacity);
            base.retained_snapshot_ceiling_bytes = Some(ceiling);
        }
        base
    }

    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        *lock(&self.0.ledger) = Some(ledger.clone());
        if self.0.pin {
            // Each slot takes a stream as it allocates; pin one buffer per
            // slot.
            let state = self.0.clone();
            let pin_ledger = ledger.clone();
            let stream = resources.stream.clone();
            resources.stream = Arc::new(move || {
                if state.committed.load(Ordering::Relaxed) == 0
                    && let Ok(mut reservation) = pin_ledger.reserve(ResourceCategory::Metadata, PIN)
                    && let Ok(charge) = reservation.convert()
                {
                    lock(&state.pins).push(charge);
                }
                stream()
            });
            let state = self.0.clone();
            resources.pinned_bytes = Some(Arc::new(move || lock(&state.pins).len() * PIN));
        }
        if self.0.commit || self.0.pin || self.0.claim.is_some() {
            let state = self.0.clone();
            let commit_ledger = ledger.clone();
            resources.commit_backing = Some(Arc::new(move |budget| {
                state.committed.store(budget, Ordering::Relaxed);
                state.limit.store(commit_ledger.limits().ram_bytes, Ordering::Relaxed);
                Ok(())
            }));
        }
        Ok(())
    }
}

fn ram_cache(bytes: usize) -> TextRunnerRamCacheOptions {
    TextRunnerRamCacheOptions { capacity_bytes: bytes, ..TextRunnerRamCacheOptions::default() }
}

#[test]
fn staging_counts_against_ram_ceiling() {
    // Pinned staging and RAM share the ceiling: an explicit 4 MiB beside
    // the internal staging commits the 3 MiB the ceiling leaves, whatever
    // the ignored option says.
    let temp = tempfile::tempdir().expect("temporary directory");
    for option in [0usize, 4 << 20] {
        let disk = TextRunnerDiskCacheOptions {
            directory: temp.path().to_path_buf(),
            capacity_bytes: 1 << 20,
            staging_capacity_bytes: option,
            ..TextRunnerDiskCacheOptions::default()
        };
        let state = Arc::new(BudgetState {
            claim: Some((2 << 20, gufo_cache::streaming::DEFAULT_DISK_STAGING_BYTES + (3 << 20))),
            ..BudgetState::default()
        });
        let runner = Arc::new(FakeRunner::with_hooks(BudgetHooks(state.clone())));
        let _pool = TextRunnerPool::with_ram_cache(runner, 1, Some(disk), ram_cache(4 << 20))
            .expect("pool");
        assert_eq!(state.committed.load(Ordering::Relaxed), 3 << 20);
    }
}

#[test]
fn pinned_slot_bytes_count_once() {
    // Automatic, an explicit budget smaller than the pins, and one the
    // 4 MiB host ceiling cuts to make room for them.
    for (requested, backing) in [(0usize, 2usize << 20), (1 << 20, 1 << 20), (8 << 20, 3 << 20)] {
        let state = Arc::new(BudgetState { pin: true, ..BudgetState::default() });
        let runner = Arc::new(FakeRunner::with_hooks(BudgetHooks(state.clone())));
        let _pool =
            TextRunnerPool::with_ram_cache(runner, 2, None, ram_cache(requested)).expect("pool");
        assert_eq!(lock(&state.pins).len(), 2);
        assert_eq!(state.committed.load(Ordering::Relaxed), backing);
        assert_eq!(state.limit.load(Ordering::Relaxed), backing + 2 * PIN);
    }
    // Pins never raise the limit past a budget the other charges exceed:
    // the fake backing alone holds 40 KiB.
    let state = Arc::new(BudgetState { pin: true, ..BudgetState::default() });
    let runner = Arc::new(FakeRunner::with_hooks(BudgetHooks(state)));
    assert!(TextRunnerPool::with_ram_cache(runner, 2, None, ram_cache(16 << 10)).is_err());
    // Staging shares the ceiling: with 1 MiB more than staging above the
    // 4 MiB, the limit is 3 MiB.
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 2048);
    let state = Arc::new(BudgetState {
        pin: true,
        extra_ceiling: gufo_cache::streaming::DEFAULT_DISK_STAGING_BYTES - (1 << 20),
        ..BudgetState::default()
    });
    let runner = Arc::new(FakeRunner::with_hooks(BudgetHooks(state.clone())));
    let _pool =
        TextRunnerPool::with_ram_cache(runner, 2, Some(disk), ram_cache(8 << 20)).expect("pool");
    assert_eq!(state.limit.load(Ordering::Relaxed), 3 << 20);
    assert_eq!(state.committed.load(Ordering::Relaxed), 2 << 20);
}

/// Recovered manifest vectors are owned before the host recheck and belong
/// inside the total RAM budget: only their initialized bytes reduce its
/// remaining obligation (`RecoveredManifestStorageCountsOnce`).
#[test]
fn recovered_manifest_storage_counts_once() {
    const BUDGET: usize = 4 << 20;
    const STAGING: usize = gufo_cache::streaming::DEFAULT_DISK_STAGING_BYTES;
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let prompt = iota(40, 100);
    let stored = || {
        let ledger = gufo_cache::ResourceLedger::new(gufo_cache::ResourceLimits::new(
            8 << 20,
            8 << 20,
            0,
            8 << 20,
        ));
        gufo_cache::disk::DiskStore::open(&ledger, temp.path(), disk.capacity_bytes as u64)
            .expect("disk store")
            .owned_manifest_bytes()
            .expect("owned manifest bytes")
    };
    let mut expected = 0;
    for populated in [false, true] {
        if populated {
            let runner = Arc::new(FakeRunner::default());
            let cache = disk_cache(&runner, &disk);
            let mut lease = acquire(&cache, &prompt, true);
            append(&runner, &mut lease, &prompt);
            expected = hash(&runner, &lease);
            capture_with(&mut lease, &prompt, SnapshotPurpose::Continuation);
            assert!(lease.metrics().disk_queued_bytes > 0);
            lease.invalidate();
            cache.flush_disk();
        }
        let recovered = stored();
        assert_eq!(recovered != 0, populated);
        for shortfall in [0usize, 1] {
            // The post-slot observation already excludes the manifest bytes;
            // future staging remains a separate obligation.
            let state = Arc::new(BudgetState {
                claim: Some((BUDGET - recovered / 2, BUDGET + STAGING - recovered - shortfall)),
                ..BudgetState::default()
            });
            let runner = Arc::new(FakeRunner::with_hooks(BudgetHooks(state.clone())));
            let logs = capture_logs(|| {
                let cache = ComponentTextCache::new(
                    runner.clone(),
                    2,
                    BUDGET,
                    Some(&disk),
                    false,
                    2 * BUDGET,
                    true,
                )
                .expect("cache");
                // An exact fit of the remaining allocations, staging
                // included; one missing byte trims the grant by one.
                let granted = BUDGET - shortfall;
                assert_eq!(cache.ram_budget(), granted);
                assert_eq!(state.committed.load(Ordering::Relaxed), granted);
                assert_eq!(state.limit.load(Ordering::Relaxed), granted);
                let lease = acquire(&cache, &prompt, true);
                assert_eq!(lease.restored_from_disk(), populated);
                if populated {
                    assert_eq!(lease.cached_tokens(), prompt.len());
                    assert_eq!(hash(&runner, &lease), expected);
                }
            });
            let granted = BUDGET - shortfall;
            for field in [
                format!(" capacity_bytes={granted}"),
                format!(" owned_manifest_bytes={recovered}"),
                format!(" staging_capacity_bytes={STAGING}"),
                format!(" additional_bytes={}", granted - recovered + STAGING),
                format!(" automatic_bytes={BUDGET}"),
            ] {
                assert!(logs.contains(&field), "{field} missing: {logs}");
            }
            assert!(logs.contains("event=ram_admission"), "{logs}");
        }
        // Too little headroom refuses the load, releases the directory and
        // keeps the valid persisted entry.
        let state = Arc::new(BudgetState { claim: Some((0, 0)), ..BudgetState::default() });
        let runner = Arc::new(FakeRunner::with_hooks(BudgetHooks(state.clone())));
        let Err(error) =
            ComponentTextCache::new(runner, 2, BUDGET, Some(&disk), false, 2 * BUDGET, true)
        else {
            panic!("a host without headroom accepted the cache");
        };
        assert!(error.to_string().contains("host reserve"), "{error}");
        assert_eq!(state.committed.load(Ordering::Relaxed), 0);
        assert_eq!(stored(), recovered);
    }
}

#[test]
fn unpinned_runners_keep_their_limit() {
    // Without pins the limit ends at the requested budget, whether or not
    // the runner commits backing, and a budget below what is already
    // charged still fails at startup.
    for commit in [false, true] {
        let state = Arc::new(BudgetState { commit, ..BudgetState::default() });
        let runner = Arc::new(FakeRunner::with_hooks(BudgetHooks(state.clone())));
        {
            let _pool = TextRunnerPool::with_ram_cache(runner.clone(), 2, None, ram_cache(1 << 20))
                .expect("pool");
            let ledger = lock(&state.ledger).clone().expect("ledger");
            assert_eq!(ledger.limits().ram_bytes, 1 << 20);
        }
        // The fake backing alone holds 40 KiB.
        assert!(TextRunnerPool::with_ram_cache(runner, 2, None, ram_cache(16 << 10)).is_err());
    }
}

/// Counts preservation streams and backing commits.
#[derive(Default)]
struct OwnerState {
    committed: std::sync::atomic::AtomicBool,
    streams: AtomicUsize,
}

struct OwnerHooks(Arc<OwnerState>);

impl Hooks for OwnerHooks {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        _ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let state = self.0.clone();
        resources.commit_backing = Some(Arc::new(move |_| {
            state.committed.store(true, Ordering::Relaxed);
            Ok(())
        }));
        let state = self.0.clone();
        let stream = resources.stream.clone();
        resources.stream = Arc::new(move || {
            state.streams.fetch_add(1, Ordering::Relaxed);
            stream()
        });
        Ok(())
    }
}

#[test]
fn disk_directory_has_one_owner() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 7, 2048);
    {
        let _owner =
            disk_pool(&Arc::new(FakeRunner::with_hooks(OwnerHooks(Arc::default()))), 1, &disk);
        let second = Arc::new(OwnerState::default());
        let runner = Arc::new(FakeRunner::with_hooks(OwnerHooks(second.clone())));
        let Err(error) = TextRunnerPool::new(runner, 1, Some(disk.clone())) else {
            panic!("a second server opened an owned directory");
        };
        let message = error.to_string();
        assert!(message.contains("ownership"), "{message}");
        assert!(message.contains(&temp.path().display().to_string()), "{message}");
        // The losing server fails before allocating slots or committing RAM.
        assert_eq!(second.streams.load(Ordering::Relaxed), 0);
        assert!(!second.committed.load(Ordering::Relaxed));
    }
    // Ownership ends with the owning server.
    let state = Arc::new(OwnerState::default());
    let runner = Arc::new(FakeRunner::with_hooks(OwnerHooks(state.clone())));
    let _reopened = disk_pool(&runner, 1, &disk);
    assert!(state.committed.load(Ordering::Relaxed));
}

fn disk_cache(
    runner: &Arc<FakeRunner>,
    disk: &TextRunnerDiskCacheOptions,
) -> ComponentTextCache<FakeRunner> {
    ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(disk), false, 0, true).expect("cache")
}

#[test]
fn grid_does_not_suppress_first_disk_prompt() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 7, 2048);
    let prompt = iota(42, 10);
    let expected;
    {
        let runner = Arc::new(FakeRunner::default());
        let cache = disk_cache(&runner, &disk);
        let mut lease = acquire(&cache, &prompt, true);
        append(&runner, &mut lease, &prompt[..40]);
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(bytes, 40, true, SnapshotPurpose::History, &[]));
        let snapshot = lease.capture().expect("capture");
        assert!(
            lease
                .publish_snapshot(prompt[..40].to_vec(), Arc::new(snapshot), false)
                .expect("publish")
                != 0
        );
        assert!(lease.has_snapshot_for(&prompt[..40]));
        assert_eq!(lease.metrics().disk_queued_bytes, 0);
        append(&runner, &mut lease, &prompt[40..]);
        expected = hash(&runner, &lease);
        capture_with(&mut lease, &prompt, SnapshotPurpose::Continuation);
        assert!(lease.metrics().disk_queued_bytes > 0);
        lease.invalidate();
        cache.flush_disk();
    }
    let runner = Arc::new(FakeRunner::default());
    let cache = disk_cache(&runner, &disk);
    let lease = acquire(&cache, &prompt, true);
    assert!(lease.restored_from_disk() && lease.cached_tokens() == 42);
    assert_eq!(hash(&runner, &lease), expected);
}

#[test]
fn published_resident_checkpoint_keeps_disk_step() {
    // A published checkpoint that is still resident restores from RAM, so
    // its candidate carries no disk description. The next capture within
    // the step is still refused.
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 7, 16);
    let prompt = iota(48, 10);
    let first = &prompt[..40];
    let runner = Arc::new(FakeRunner::default());
    let cache = disk_cache(&runner, &disk);
    {
        let mut lease = acquire(&cache, first, true);
        append(&runner, &mut lease, first);
        capture_with(&mut lease, first, SnapshotPurpose::Continuation);
        assert!(lease.metrics().disk_queued_bytes > 0);
        lease.invalidate();
        // Invalidation releases the slot so the idle queue can publish.
        cache.flush_disk();
        assert_eq!(lease.metrics().persistence.expect("queue").completed, 1);
    }
    let mut lease = acquire(&cache, &prompt, true);
    assert!(lease.cached_tokens() == first.len() && !lease.restored_from_disk());
    append(&runner, &mut lease, &prompt[first.len()..]);
    capture_with(&mut lease, &prompt, SnapshotPurpose::Continuation);
    assert_eq!(lease.metrics().disk_queued_bytes, 0);
    lease.invalidate();
}

#[test]
fn near_tail_disk_branch_survives_restart() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 7, 2048);
    let seed = iota(1100, 10);
    let mut branch = seed[..800].to_vec();
    *branch.last_mut().expect("token") = 9999;
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut first = request(&pool, &seed, options(true, 0));
        prefill(&mut first);
        generate(&mut first);
        first.commit().expect("commit");
        let mut fork = request(&pool, &branch, options(true, 0));
        prefill(&mut fork);
        generate(&mut fork);
        fork.commit().expect("commit");
        pool.flush_disk();
    }
    let runner = Arc::new(FakeRunner::default());
    let pool = disk_pool(&runner, 1, &disk);
    *branch.last_mut().expect("token") = 8888;
    let mut restored = request(&pool, &branch, options(true, 0));
    assert!(restored.cache_disk_hit());
    assert_eq!(restored.cached_prompt_tokens(), 799);
    prefill(&mut restored);
    let token = generate(&mut restored);
    restored.invalidate();
    let mut cold = request(&pool, &branch, options(false, 0));
    prefill(&mut cold);
    assert_eq!(generate(&mut cold), token);
}

/// A branch diverging at its own stable boundary shares the prompt target
/// itself. Within the disk step of an earlier checkpoint, that learned
/// branch point is still written, so a later branch restores it after a
/// restart (`SharedStableTargetIsWrittenDespiteDiskStep`, Gufo #2238).
#[test]
fn shared_stable_target_is_written_despite_disk_step() {
    const STABLE: usize = 1600;
    for in_pass in [false, true] {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = TextRunnerDiskCacheOptions {
            capacity_bytes: 1 << 24,
            ..disk_options(temp.path(), 7, 2048)
        };
        let seed = iota(3200, 10);
        let branch = |tail: Token| {
            let mut prompt = seed[..STABLE].to_vec();
            prompt.resize(STABLE + 100, tail);
            prompt
        };
        {
            let runner = Arc::new(FakeRunner {
                in_pass,
                max_in_pass_tail: usize::MAX,
                ..FakeRunner::default()
            });
            let pool = disk_pool(&runner, 1, &disk);
            let mut first = request(&pool, &seed[..1000], options(true, 0));
            prefill(&mut first);
            generate(&mut first);
            first.commit().expect("commit");
            let mut whole = request(&pool, &seed, options(true, 0));
            prefill(&mut whole);
            generate(&mut whole);
            whole.commit().expect("commit");
            let mut fork = request(&pool, &branch(9999), options(true, STABLE));
            assert_eq!(fork.cached_prompt_tokens(), 1000, "in_pass {in_pass}");
            prefill(&mut fork);
            generate(&mut fork);
            fork.commit().expect("commit");
            pool.flush_disk();
        }
        let runner = Arc::new(FakeRunner::default());
        let pool = disk_pool(&runner, 1, &disk);
        let mut restored = request(&pool, &branch(8888), options(true, 0));
        assert!(restored.cache_disk_hit(), "in_pass {in_pass}");
        assert_eq!(
            restored.cached_prompt_tokens(),
            STABLE,
            "in_pass {in_pass}: the shared stable boundary was refused by the disk step"
        );
        restored.invalidate();
    }
}

fn window_runner(private_state: bool) -> FakeRunner {
    // Window 6 rows, ring 16, chunks of 4.
    FakeRunner { window_rows: 6, ring_rows: 16, private_state, ..FakeRunner::default() }
}

fn window_rows_reuse_and_branches(private_state: bool) {
    let runner = Arc::new(window_runner(private_state));
    let pool = pool(&runner, 2);
    let prompt = iota(40, 10);
    let mut initial = request(&pool, &prompt, options(true, 0));
    prefill(&mut initial);
    let token = generate(&mut initial);
    assert!(initial.commit().expect("commit").snapshot_bytes > 0);
    let mut retry = request(&pool, &prompt, options(true, 0));
    assert_eq!(retry.cached_prompt_tokens(), prompt.len());
    assert!(retry.cache_restore_bytes() > 0);
    assert_eq!(generate(&mut retry), token);
    retry.commit().expect("commit");
    let mut history = prompt.clone();
    history.push(token);
    history.extend(500..530);
    let mut continued = request(&pool, &history, options(true, 0));
    assert_eq!(continued.cached_prompt_tokens(), prompt.len() + 1);
    prefill(&mut continued);
    let next = generate(&mut continued);
    continued.commit().expect("commit");
    let mut edited_history = history.clone();
    edited_history[45] += 1;
    let mut edit = request(&pool, &edited_history, options(true, 0));
    assert!(edit.cache_hit() && edit.cached_prompt_tokens() <= 45);
    prefill(&mut edit);
    let edited = generate(&mut edit);
    edit.commit().expect("commit");
    for (tokens, expected) in [(&history, next), (&edited_history, edited)] {
        let mut cold = request(&pool, tokens, options(false, 0));
        assert!(!cold.cache_hit());
        prefill(&mut cold);
        assert_eq!(generate(&mut cold), expected);
        cold.invalidate();
    }
}

#[test]
fn window_rows_reuse_and_branches_with_private_state() {
    window_rows_reuse_and_branches(true);
}

#[test]
fn window_rows_reuse_and_branches_without_private_state() {
    window_rows_reuse_and_branches(false);
}

fn big_disk_cache(
    runner: &Arc<FakeRunner>,
    disk: &TextRunnerDiskCacheOptions,
) -> ComponentTextCache<FakeRunner> {
    ComponentTextCache::new(runner.clone(), 1, 1 << 24, Some(disk), false, 0, true).expect("cache")
}

fn disk_entries(
    directory: &std::path::Path,
    capacity: usize,
) -> Vec<gufo_cache::disk::DiskManifest> {
    let ledger = ResourceLedger::new(gufo_cache::ResourceLimits::new(1 << 24, 1 << 24, 0, 0));
    let store =
        gufo_cache::disk::DiskStore::open(&ledger, directory, capacity as u64).expect("store");
    store.entries().into_iter().map(|entry| entry.manifest().clone()).collect()
}

/// Rows beyond the RAM pool go to disk only. A later capture three tokens
/// deeper inherits the parent's second window chunk as its first, and both
/// restore with the window a continuation reads.
fn windowed_deep_rows_survive_disk_restart(private_state: bool) {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 8, 1);
    let mut prompt = iota(5001, 10);
    let window = |prompt: &[Token], n: usize| prompt[n - 6..n].to_vec();
    let capture = |lease: &mut ComponentLease<FakeRunner>, prompt: &[Token]| {
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            prompt.len(),
            false,
            SnapshotPurpose::Continuation,
            prompt
        ));
        let snapshot = lease.capture().expect("capture");
        assert_eq!(
            lease.publish_snapshot(prompt.to_vec(), Arc::new(snapshot), false).expect("publish"),
            0
        );
        assert!(lease.metrics().disk_queued_bytes > 40000);
        lease.commit(prompt.to_vec(), None, prompt.to_vec()).expect("commit");
    };
    let mut expected;
    {
        let runner = Arc::new(window_runner(private_state));
        let cache = big_disk_cache(&runner, &disk);
        let mut lease = acquire(&cache, &prompt, true);
        append(&runner, &mut lease, &prompt);
        expected = hash(&runner, &lease);
        capture(&mut lease, &prompt);
        cache.flush_disk();
    }
    {
        let seed_size = prompt.len();
        let appended = [8000, 8001, 8002];
        prompt.extend(appended);
        let runner = Arc::new(window_runner(private_state));
        let cache = big_disk_cache(&runner, &disk);
        let mut lease = acquire(&cache, &prompt, true);
        assert!(lease.restored_from_disk() && lease.cached_tokens() == seed_size);
        assert_eq!(hash(&runner, &lease), expected);
        assert_eq!(
            runner.adapter().window_tokens(lease.state().expect("state")).expect("window"),
            window(&prompt, seed_size)
        );
        append(&runner, &mut lease, &appended);
        expected = hash(&runner, &lease);
        capture(&mut lease, &prompt);
        cache.flush_disk();
    }
    {
        let manifests = disk_entries(temp.path(), disk.capacity_bytes);
        assert_eq!(manifests.len(), 2);
        let parent = manifests.iter().find(|m| m.tokens.len() == 5001).expect("parent");
        let child = manifests.iter().find(|m| m.tokens.len() != 5001).expect("child");
        let before = parent.components.last().expect("window");
        let after = child.components.last().expect("window");
        assert_eq!(before.descriptor.id, gufo_cache::testing::WINDOW);
        assert_eq!(after.descriptor.id, gufo_cache::testing::WINDOW);
        // Parent window chunks [4992, 5000) and tail row 5000; child
        // [4996, 5004).
        assert!(before.chunks.len() == 2 && before.tail.is_some());
        assert!(after.chunks.len() == 2 && after.tail.is_none());
        assert_eq!(before.chunks[1].file, after.chunks[0].file);
        assert_ne!(before.tail.expect("tail").file, after.chunks[1].file);
    }
    let runner = Arc::new(window_runner(private_state));
    let cache = big_disk_cache(&runner, &disk);
    let lease = acquire(&cache, &prompt, true);
    assert!(lease.restored_from_disk() && lease.cached_tokens() == prompt.len());
    assert_eq!(hash(&runner, &lease), expected);
    assert_eq!(
        runner.adapter().window_tokens(lease.state().expect("state")).expect("window"),
        window(&prompt, prompt.len())
    );
}

#[test]
fn windowed_deep_rows_survive_disk_restart_with_private_state() {
    windowed_deep_rows_survive_disk_restart(true);
}

#[test]
fn windowed_deep_rows_survive_disk_restart_without_private_state() {
    windowed_deep_rows_survive_disk_restart(false);
}

/// Holds the first observed-row copy until released.
#[derive(Default)]
struct Gate {
    entered: std::sync::atomic::AtomicBool,
    reading: (Mutex<bool>, std::sync::Condvar),
    release: (Mutex<bool>, std::sync::Condvar),
}

fn signal(event: &(Mutex<bool>, std::sync::Condvar)) {
    *lock(&event.0) = true;
    event.1.notify_all();
}

fn wait_signal(event: &(Mutex<bool>, std::sync::Condvar), timeout: std::time::Duration) -> bool {
    let guard = lock(&event.0);
    let (guard, _) = event
        .1
        .wait_timeout_while(guard, timeout, |set| !*set)
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard
}

struct HeldHooks(Arc<Gate>);

impl Hooks for HeldHooks {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        _ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let gate = self.0.clone();
        let copy = resources.copy_observed_rows.clone().expect("observed copy");
        resources.copy_observed_rows = Some(Arc::new(
            move |source: &Region, destination: &Region, stream: &mut dyn gufo_cache::Stream| {
                if !gate.entered.swap(true, Ordering::SeqCst) {
                    signal(&gate.reading);
                    wait_signal(&gate.release, std::time::Duration::from_secs(60));
                }
                copy(source, destination, stream)
            },
        ));
        Ok(())
    }
}

#[test]
fn unbacked_deep_rows_survive_disk_restart() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 8, 1);
    let mut prompt = iota(5001, 10);
    let wide = |runner: FakeRunner| FakeRunner {
        // The same over-RAM row bytes and a partial tail, without thousands
        // of tiny durable chunk files.
        rows_per_chunk: 64,
        row_backing_bytes: 64 * 4,
        ..runner
    };
    let mut expected;
    {
        let gate = Arc::new(Gate::default());
        let runner = Arc::new(wide(FakeRunner::with_hooks(HeldHooks(gate.clone()))));
        let cache = big_disk_cache(&runner, &disk);
        let mut lease = acquire(&cache, &prompt, true);
        append(&runner, &mut lease, &prompt);
        expected = hash(&runner, &lease);
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            prompt.len(),
            false,
            SnapshotPurpose::Continuation,
            &prompt
        ));
        // Over 40,000 logical row bytes exceed the 32,768-byte row pool.
        let snapshot = lease.capture().expect("capture");
        assert_eq!(
            lease.publish_snapshot(prompt.clone(), Arc::new(snapshot), false).expect("publish"),
            0
        );
        assert!(lease.metrics().disk_queued_bytes > 40000);
        assert!(wait_signal(&gate.reading, std::time::Duration::from_secs(5)));
        let pending =
            cache.pending_publication(&prompt, None, &RequestLora::default(), 0).expect("pending");
        assert!(pending.checkpoint_id != 0 && pending.pending_tokens == prompt.len());
        assert!(pending.available_tokens == 0 && pending.gain() == prompt.len());
        assert!(
            cache
                .pending_publication(
                    &prompt,
                    None,
                    &RequestLora::default(),
                    pending.checkpoint_id + 1
                )
                .is_none()
        );
        assert!(
            cache.pending_publication(&prompt[..4096], None, &RequestLora::default(), 0).is_none()
        );
        let mut different = prompt.clone();
        different[0] += 1;
        assert!(cache.pending_publication(&different, None, &RequestLora::default(), 0).is_none());
        let image = FakeContext { identity: vec![99], ..FakeContext::default() };
        assert!(
            cache.pending_publication(&prompt, Some(&image), &RequestLora::default(), 0).is_none()
        );
        lease.commit(prompt.clone(), None, prompt.clone()).expect("commit");
        // A newly usable live frontier makes the pending write unhelpful.
        // The tracked job stays identifiable; a fresh admission does not
        // wait for it.
        let tracked = cache
            .pending_publication(&prompt, None, &RequestLora::default(), pending.checkpoint_id)
            .expect("tracked");
        assert_eq!(tracked.gain(), 0);
        assert!(cache.pending_publication(&prompt, None, &RequestLora::default(), 0).is_none());
        signal(&gate.release);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while cache
            .pending_publication(&prompt, None, &RequestLora::default(), pending.checkpoint_id)
            .is_some()
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            cache
                .pending_publication(&prompt, None, &RequestLora::default(), pending.checkpoint_id)
                .is_none()
        );
    }
    {
        let seed_size = prompt.len();
        let appended = iota(63, 8000);
        prompt.extend_from_slice(&appended);
        let runner = Arc::new(wide(FakeRunner::default()));
        let cache = big_disk_cache(&runner, &disk);
        let mut lease = acquire(&cache, &prompt, true);
        assert!(lease.restored_from_disk() && lease.cached_tokens() == seed_size);
        assert_eq!(hash(&runner, &lease), expected);
        append(&runner, &mut lease, &appended);
        expected = hash(&runner, &lease);
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            prompt.len(),
            false,
            SnapshotPurpose::Continuation,
            &prompt
        ));
        let snapshot = lease.capture().expect("capture");
        assert_eq!(
            lease.publish_snapshot(prompt.clone(), Arc::new(snapshot), false).expect("publish"),
            0
        );
        assert!(lease.metrics().disk_queued_bytes > 40000);
        lease.commit(prompt.clone(), None, prompt.clone()).expect("commit");
        cache.flush_disk();
    }
    {
        let manifests = disk_entries(temp.path(), disk.capacity_bytes);
        assert_eq!(manifests.len(), 2);
        let parent = manifests.iter().find(|m| m.tokens.len() == 5001).expect("parent");
        let child = manifests.iter().find(|m| m.tokens.len() == prompt.len()).expect("child");
        let mut checked_tail = false;
        for (before, after) in parent.components.iter().zip(&child.components) {
            for (j, chunk) in before.chunks.iter().enumerate() {
                assert_eq!(chunk.file, after.chunks[j].file);
            }
            if let (Some(a), Some(b)) = (before.private_state, after.private_state) {
                assert_ne!(a.file, b.file);
            }
            if let Some(tail) = before.tail {
                checked_tail = true;
                assert!(after.chunks.len() > before.chunks.len());
                assert_ne!(tail.file, after.chunks[before.chunks.len()].file);
            }
        }
        assert!(checked_tail);
    }
    let runner = Arc::new(wide(FakeRunner::default()));
    let cache = big_disk_cache(&runner, &disk);
    let lease = acquire(&cache, &prompt, true);
    assert!(lease.restored_from_disk() && lease.cached_tokens() == prompt.len());
    assert_eq!(hash(&runner, &lease), expected);
}

/// Every line this thread logs at info level or above while `body` runs.
fn capture_logs(body: impl FnOnce()) -> String {
    gufo_serve::logging::capture_at(gufo_serve::logging::LogLevel::Info, body).1
}

/// The log lines that contain `needle`.
fn log_lines(log: &str, needle: &str) -> Vec<String> {
    log.lines().filter(|line| line.contains(needle)).map(str::to_owned).collect()
}

fn over_ram_capture_stages_private_state_under_pressure(protect: bool) {
    // An over-RAM checkpoint is captured for disk only: its rows are read
    // from the live slot, its private state staged in RAM backing, which
    // two retained checkpoints fill. Wide chunks keep the metadata in RAM.
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let runner =
        Arc::new(FakeRunner { private_blocks: 2, rows_per_chunk: 4096, ..FakeRunner::default() });
    const RAM: usize = 448 << 10;
    let log = capture_logs(|| {
        let cache = ComponentTextCache::new(runner.clone(), 1, RAM, Some(&disk), false, 0, true)
            .expect("cache");
        let history =
            |lease: &mut ComponentLease<FakeRunner>, tokens: &[Token], boundary: usize| {
                let bytes = lease.capture_bytes().expect("capture bytes");
                assert!(lease.try_reserve_snapshot(
                    bytes,
                    boundary,
                    false,
                    SnapshotPurpose::History,
                    &[]
                ));
                let snapshot = lease.capture().expect("capture");
                assert!(
                    lease
                        .publish_snapshot(tokens[..boundary].to_vec(), Arc::new(snapshot), false)
                        .expect("publish")
                        != 0
                );
            };
        let prompt = iota(65536, 10);
        if !protect {
            // The cache may reclaim another conversation's history.
            let other = [7; 4];
            let mut lease = acquire(&cache, &other, true);
            append(&runner, &mut lease, &other[..2]);
            history(&mut lease, &other, 2);
            append(&runner, &mut lease, &other[2..]);
            history(&mut lease, &other, 4);
            lease.commit(Vec::new(), None, other.to_vec()).expect("commit");
        }
        let mut lease = acquire(&cache, &prompt, true);
        if protect {
            // The cache keeps this turn's own edit boundaries.
            append(&runner, &mut lease, &prompt[..2]);
            history(&mut lease, &prompt, 2);
            append(&runner, &mut lease, &prompt[2..4]);
            history(&mut lease, &prompt, 4);
            append(&runner, &mut lease, &prompt[4..]);
        } else {
            append(&runner, &mut lease, &prompt);
        }
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(bytes > RAM);
        assert!(lease.try_reserve_snapshot(
            bytes,
            prompt.len(),
            false,
            SnapshotPurpose::Continuation,
            &prompt
        ));
        if protect {
            assert!(lease.capture().is_err());
        } else {
            let snapshot = lease.capture().expect("capture");
            assert_eq!(snapshot.payload_bytes(), bytes);
        }
        lease.invalidate();
    });
    // Larger than the budget, so disk only; staging found no room to
    // reclaim.
    let refused = log.contains("event=capture_refused reason=over_budget tokens=65536 bytes=");
    assert_eq!(protect, refused, "{log}");
    assert_eq!(
        protect,
        log.contains(&format!(" budget_bytes={RAM} site=staging requested_bytes=")),
        "{log}"
    );
    // Staging allocates from the RAM budget with the RAM cache on, and this
    // capture inherits no disk ancestor.
    let exhausted = log_lines(&log, "event=staging_exhausted ");
    assert_eq!(protect, !exhausted.is_empty(), "{log}");
    if protect {
        assert_eq!(exhausted.len(), 1, "{log}");
        let line = &exhausted[0][exhausted[0].find("event=staging_exhausted ").expect("event")..];
        assert!(line.starts_with("event=staging_exhausted tokens=65536 staged_bytes="), "{line}");
        assert!(line.contains(&format!(" backing_bytes={RAM} waited_ms=")), "{line}");
        assert!(line.ends_with(" frontier=0 ram=1 ancestor_tokens=0"), "{line}");
    }
    // Only the other conversation's history is reclaimed.
    let reclaimed = format!(
        "event=retention action={} reason={}",
        gufo_cache::retention::RetentionAction::Removed as u8,
        gufo_cache::retention::RetentionReason::ByteCapacity as u8
    );
    assert_eq!(protect, !log.contains(&reclaimed), "{log}");
    assert!(!log.contains("event=capture_failed"), "{log}");
}

#[test]
fn over_ram_capture_stages_private_state_under_pressure_protected() {
    over_ram_capture_stages_private_state_under_pressure(true);
}

#[test]
fn over_ram_capture_stages_private_state_under_pressure_reclaimed() {
    over_ram_capture_stages_private_state_under_pressure(false);
}

/// Refuses capture allocations, or the commit of staged buffers, on demand,
/// to reach each refusal site (the C++ tests' `RefusingRunner`). The C++
/// runner's stream source throws an exhaustion past staging; Rust's returns
/// no stream instead, a runtime failure, so a staged buffer that refuses to
/// commit stands in for it.
#[derive(Default)]
struct Refusals {
    allocations: std::sync::atomic::AtomicBool,
    commits: std::sync::atomic::AtomicBool,
}

struct RefusingRunner(Arc<Refusals>);

/// A staged buffer that refuses to commit for lack of room.
struct RefusedStorage(#[allow(dead_code)] CaptureBuffer<FakeDyn>);

impl CaptureStorage<FakeDyn> for RefusedStorage {
    fn finish(self: Box<Self>) -> gufo_cache::Result<Payload> {
        Err(gufo_cache::Error::Exhausted)
    }

    fn borrow(
        self: Box<Self>,
        _lease: &mut SlotLease<FakeDyn>,
        _source: Option<Region>,
    ) -> gufo_cache::Result<Payload> {
        Err(gufo_cache::Error::Exhausted)
    }

    fn can_borrow(&self) -> bool {
        false
    }
}

impl Hooks for RefusingRunner {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        _ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let refusals = self.0.clone();
        let allocate = resources.allocate.clone();
        resources.allocate = Arc::new(move |request: &PayloadRequest| {
            if refusals.allocations.load(Ordering::Relaxed) {
                return Err(gufo_cache::Error::Exhausted);
            }
            let buffer = allocate(request)?;
            if !refusals.commits.load(Ordering::Relaxed) {
                return Ok(buffer);
            }
            let region = buffer.region().clone();
            Ok(CaptureBuffer::new(region, Box::new(RefusedStorage(buffer))))
        });
        // A backing that cannot grow: the refusal names it (Gufo #1903).
        // Part of it was given back to the host, below a capacity of 8192
        // bytes (Gufo #1995).
        resources.backing_metrics = Some(Arc::new(|| BackingMetrics {
            committed_bytes: 4096,
            surrendered_bytes: 1024,
            capacity_bytes: 8192,
            ..BackingMetrics::default()
        }));
        let refusals = self.0.clone();
        resources.backing_limit = Some(Arc::new(move || {
            refusals.allocations.load(Ordering::Relaxed).then_some("host_reserve")
        }));
        Ok(())
    }
}

/// `disk_options` with room for large checkpoints.
fn large_disk(directory: &std::path::Path, step: usize) -> TextRunnerDiskCacheOptions {
    TextRunnerDiskCacheOptions { capacity_bytes: 1 << 28, ..disk_options(directory, 0, step) }
}

/// The number that follows `key` in `line`.
fn field(line: &str, key: &str) -> usize {
    let at = line.find(key).unwrap_or_else(|| panic!("{key} in {line}")) + key.len();
    let digits: String = line[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().unwrap_or_else(|_| panic!("a number after {key} in {line}"))
}

#[test]
fn disk_only_capture_refusals_name_their_site() {
    // A capture larger than the RAM budget, or any capture with the RAM
    // cache off, goes to disk only. Without persistence it is refused
    // before any staging, and its event says so with the bytes it needed
    // and the budget. With persistence, a refusal past staging names no
    // specific site (Gufo #1478).
    struct Case {
        ram_enabled: bool,
        persist: bool,
        reason: &'static str,
        site: &'static str,
    }
    for c in [
        Case { ram_enabled: true, persist: false, reason: "over_budget", site: "not_persisted" },
        Case { ram_enabled: false, persist: false, reason: "ram_off", site: "not_persisted" },
        Case { ram_enabled: true, persist: true, reason: "over_budget", site: "other" },
    ] {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = TextRunnerDiskCacheOptions {
            capacity_bytes: 1 << 20,
            ..disk_options(temp.path(), 0, 1)
        };
        let refusals = Arc::new(Refusals::default());
        let runner = Arc::new(FakeRunner {
            private_blocks: 2,
            rows_per_chunk: 4096,
            ..FakeRunner::with_hooks(RefusingRunner(refusals.clone()))
        });
        const RAM: usize = 448 << 10;
        let prompt = iota(65536, 10);
        let mut bytes = 0;
        let mut reason = String::new();
        let log = capture_logs(|| {
            let cache = ComponentTextCache::new(
                runner.clone(),
                1,
                RAM,
                Some(&disk),
                false,
                0,
                c.ram_enabled,
            )
            .expect("cache");
            let mut lease = cache
                .acquire(&prompt, None, None, true, 0, true, c.persist)
                .expect("acquire")
                .expect("not cancelled");
            append(&runner, &mut lease, &prompt);
            bytes = lease.capture_bytes().expect("capture bytes");
            assert!(bytes > RAM);
            assert!(lease.try_reserve_snapshot(
                bytes,
                prompt.len(),
                false,
                SnapshotPurpose::Continuation,
                &prompt
            ));
            // With persistence, staging fits and its buffer then refuses to
            // commit. Without it, the capture is refused before it stages.
            refusals.commits.store(true, Ordering::Relaxed);
            match lease.capture() {
                Ok(_) => panic!("the capture was not refused"),
                Err(error) => reason = error.message().to_owned(),
            }
            refusals.commits.store(false, Ordering::Relaxed);
            lease.invalidate();
        });
        assert_eq!(reason, c.reason, "{log}");
        let refused = log_lines(&log, "event=capture_refused");
        assert_eq!(refused.len(), 1, "{log}");
        let budget = field(&refused[0], " budget_bytes=");
        if c.ram_enabled {
            assert_eq!(budget, RAM);
        }
        assert!(
            refused[0].contains(&format!(
                "event=capture_refused reason={} tokens=65536 bytes={bytes} budget_bytes={budget} \
                 site={} requested_bytes=0 ledger_ram_bytes=",
                c.reason, c.site
            )),
            "{log}"
        );
    }
}

#[test]
fn ram_refusal_names_ram_or_disk_step() {
    // A capture that fits the RAM budget but finds no room after eviction
    // falls back to disk. Without a disk cache RAM was its only place, so
    // the event names `ram` and asks for the whole payload. With one, a disk
    // checkpoint already sits within the step of this boundary, so the
    // event names `disk_step` and asks the disk for nothing (Gufo #1478).
    for disk_on in [false, true] {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = TextRunnerDiskCacheOptions {
            capacity_bytes: 1 << 20,
            ..disk_options(temp.path(), 0, 64)
        };
        let refusals = Arc::new(Refusals::default());
        let runner = Arc::new(FakeRunner::with_hooks(RefusingRunner(refusals.clone())));
        let prompt = iota(72, 10);
        const RAM: usize = 1 << 22;
        let mut bytes = 0;
        let mut reason = String::new();
        let log = capture_logs(|| {
            let cache = ComponentTextCache::new(
                runner.clone(),
                1,
                RAM,
                disk_on.then_some(&disk),
                false,
                0,
                true,
            )
            .expect("cache");
            let mut lease = acquire(&cache, &prompt, true);
            let head = &prompt[..64];
            append(&runner, &mut lease, head);
            let head_bytes = lease.capture_bytes().expect("capture bytes");
            assert!(lease.try_reserve_snapshot(
                head_bytes,
                head.len(),
                false,
                SnapshotPurpose::Continuation,
                &[]
            ));
            let snapshot = lease.capture().expect("capture");
            assert!(
                lease.publish_snapshot(head.to_vec(), Arc::new(snapshot), false).expect("publish")
                    != 0
            );
            append(&runner, &mut lease, &prompt[64..]);
            bytes = lease.capture_bytes().expect("capture bytes");
            assert!(bytes != 0 && bytes <= RAM);
            assert!(lease.try_reserve_snapshot(
                bytes,
                prompt.len(),
                false,
                SnapshotPurpose::Continuation,
                &[]
            ));
            refusals.allocations.store(true, Ordering::Relaxed);
            match lease.capture() {
                Ok(_) => panic!("the capture was not refused"),
                Err(error) => reason = error.message().to_owned(),
            }
            refusals.allocations.store(false, Ordering::Relaxed);
            lease.invalidate();
        });
        assert_eq!(reason, "byte_capacity", "{log}");
        let refused = log_lines(&log, "event=capture_refused");
        assert_eq!(refused.len(), 1, "{log}");
        let site = if disk_on {
            " site=disk_step requested_bytes=0".to_owned()
        } else {
            format!(" site=ram requested_bytes={bytes}")
        };
        assert!(
            refused[0].contains(&format!(
                "event=capture_refused reason=byte_capacity tokens=72 bytes={bytes} \
                 budget_bytes={RAM}{site} ledger_ram_bytes="
            )),
            "{log}"
        );
        assert!(
            refused[0].contains(
                " backing_committed_bytes=4096 backing_surrendered_bytes=1024 \
                 backing_capacity_bytes=8192 backing_limited=host_reserve"
            ),
            "{log}"
        );
    }
}

/// The runner's maximum context (the C++ tests' `LongRunner`).
struct LongContext(u32);

impl Hooks for LongContext {
    fn descriptor(
        &self,
        _runner: &FakeRunner,
        mut base: gufo_core::text::TextRunnerDescriptor,
    ) -> gufo_core::text::TextRunnerDescriptor {
        base.max_context = self.0;
        base
    }
}

#[test]
fn ram_budget_below_context_warns() {
    // An explicit RAM budget that cannot hold a checkpoint of the whole
    // context warns once at startup with the tokens it covers. A budget that
    // covers the context, an automatic one, or the RAM cache off does not
    // warn (Gufo #1478).
    const CONTEXT: usize = 1 << 20;
    const TOKEN: usize = std::mem::size_of::<Token>();
    // The fake keeps two append-row components of one token each per row
    // and a 32-byte private state. With a 6-row window in 4-row chunks, a
    // checkpoint also holds up to 6 + 4 - 1 window rows.
    for window in [false, true] {
        let mut runner = FakeRunner::with_hooks(LongContext(CONTEXT as u32));
        if window {
            runner.window_rows = 6;
            runner.ring_rows = 12;
        }
        let runner = Arc::new(runner);
        let per_token = 2 * TOKEN;
        let fixed = 32 + if window { 9 * TOKEN } else { 0 };
        let needed = fixed + CONTEXT * per_token;
        let warnings = |ram: usize, automatic: bool, enabled: bool| {
            log_lines(
                &capture_logs(|| {
                    ComponentTextCache::new(runner.clone(), 1, ram, None, automatic, 0, enabled)
                        .expect("cache");
                }),
                "event=ram_budget_below_context",
            )
        };
        assert!(warnings(1 << 22, true, true).is_empty());
        assert!(warnings(1 << 22, false, false).is_empty());
        assert!(warnings(needed, false, true).is_empty());
        // One token short leaves the last token uncovered.
        let below = warnings(needed - per_token, false, true);
        assert_eq!(below.len(), 1);
        assert!(
            below[0].ends_with(&format!(
                "schema=component-cache-v1 event=ram_budget_below_context \
                 option=--cache-ram-bytes budget_bytes={} covered_tokens={} context_tokens={CONTEXT} \
                 bytes_per_token={per_token} needed_bytes={needed}",
                needed - per_token,
                CONTEXT - 1
            )),
            "{}",
            below[0]
        );
    }
}

/// Holds all but `spare` of what the ledger has left, as a full RAM cache
/// does.
fn hold(runner: &FakeRunner, spare: usize) -> gufo_cache::ResourceReservation {
    let ledger = runner.ledger();
    let room = ledger.limits().ram_bytes - ledger.snapshot().ram_bytes - spare;
    ledger.reserve(ResourceCategory::Metadata, room).expect("hold the ledger")
}

/// Waits until `pending` turns false, at most 10 s, as a tool call's gap
/// does for a disk write.
fn await_settled(pending: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while pending() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(!pending());
}

#[test]
fn over_budget_capture_reclaims_for_its_metadata() {
    // A disk-only capture admits its metadata as its staging does: on a full
    // ledger it reclaims RAM checkpoints and retries. It takes the RAM
    // checkpoint of its own conversation that it supersedes, which is also
    // on disk, not another conversation's, and keeps the checkpoint its turn
    // restored from (Gufo #1479).
    const RAM: usize = 4 << 20;
    let make_runner = || {
        Arc::new(FakeRunner {
            rows_per_chunk: 128,
            row_bytes: 1024,
            row_backing_bytes: 128 * 1024,
            total_row_bytes: 24 * 128 * 1024,
            ..FakeRunner::default()
        })
    };
    let reserve = |lease: &mut ComponentLease<FakeRunner>, tokens: &[Token]| {
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            tokens.len(),
            false,
            SnapshotPurpose::Continuation,
            tokens
        ));
        bytes
    };
    // 2176 tokens past the restored 256 cost 4.25 MiB, more than the budget.
    let prompt = iota(2432, 10);
    let other = iota(128, 90000);
    // A retained prefix makes the disk-step lookup reserve metadata before
    // the job itself does. Pressure at commit only refuses persistence
    // (Gufo #1973).
    {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = TextRunnerDiskCacheOptions {
            capacity_bytes: 1 << 26,
            ..disk_options(temp.path(), 0, 1)
        };
        let runner = make_runner();
        let log = capture_logs(|| {
            let cache =
                ComponentTextCache::new(runner.clone(), 2, RAM, Some(&disk), false, 0, true)
                    .expect("cache");
            let prefix = &prompt[..64];
            {
                let mut first = cache
                    .acquire(prefix, None, None, true, 0, true, false)
                    .expect("acquire")
                    .expect("not cancelled");
                append(&runner, &mut first, prefix);
                publish(&mut first, prefix);
                first.commit(Vec::new(), None, prefix.to_vec()).expect("commit");
            }
            let mut lease = acquire(&cache, &prompt, true);
            assert_eq!(lease.cached_tokens(), prefix.len());
            append(&runner, &mut lease, &prompt[prefix.len()..]);
            assert!(reserve(&mut lease, &prompt) > RAM);
            let snapshot = lease.capture().expect("capture");
            let _full = hold(&runner, 0);
            assert_eq!(
                lease
                    .commit(prompt.clone(), Some(Arc::new(snapshot)), prompt.clone())
                    .expect("commit"),
                0
            );
            assert_eq!(lease.metrics().disk_queued_bytes, 0);
        });
        assert!(log.contains("event=persistence_refused reason=allocation"), "{log}");
    }
    // The bytes the capture's metadata asks for, from a cache that has no
    // RAM checkpoint to reclaim.
    let requested = {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = large_disk(temp.path(), 1);
        let runner = make_runner();
        let log = capture_logs(|| {
            let cache =
                ComponentTextCache::new(runner.clone(), 1, RAM, Some(&disk), false, 0, true)
                    .expect("cache");
            let mut lease = acquire(&cache, &prompt, true);
            append(&runner, &mut lease, &prompt);
            assert!(reserve(&mut lease, &prompt) > RAM);
            let _full = hold(&runner, 0);
            assert!(lease.capture().is_err());
            lease.invalidate();
        });
        let lines = log_lines(&log, "event=capture_refused");
        assert_eq!(lines.len(), 1, "{log}");
        let requested = field(&lines[0], " site=metadata requested_bytes=");
        assert_ne!(requested, 0);
        requested
    };
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = large_disk(temp.path(), 1);
    let runner = make_runner();
    let log = capture_logs(|| {
        let cache = ComponentTextCache::new(runner.clone(), 1, RAM, Some(&disk), false, 0, true)
            .expect("cache");
        // Another conversation's checkpoint, then this one's at 128 and at
        // 256 tokens. Only the one at 128 is written to disk, and its write
        // ends before the capture, so no write changes the ledger meanwhile.
        for (tokens, end, persist) in
            [(&other[..], 0, false), (&prompt[..128], 0, true), (&prompt[..256], 128, false)]
        {
            let mut lease = cache
                .acquire(tokens, None, None, true, 0, true, persist)
                .expect("acquire")
                .expect("not cancelled");
            assert_eq!(lease.cached_tokens(), end);
            append(&runner, &mut lease, &tokens[end..]);
            reserve(&mut lease, tokens);
            let snapshot = lease.capture().expect("capture");
            assert!(
                lease
                    .publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false)
                    .expect("publish")
                    != 0
            );
            lease.commit(Vec::new(), None, tokens.to_vec()).expect("commit");
            let ids = lease.metrics().captured_checkpoint_ids;
            assert_eq!(ids.len(), 1);
            let ledger = runner.ledger();
            await_settled(|| {
                (persist
                    && cache
                        .pending_publication(tokens, None, &RequestLora::default(), ids[0])
                        .is_some())
                    || ledger.snapshot().persistence_pinned_bytes != 0
            });
        }
        let mut lease = acquire(&cache, &prompt, true);
        assert!(lease.cached_tokens() == 256 && !lease.restored_from_disk());
        append(&runner, &mut lease, &prompt[256..]);
        assert!(reserve(&mut lease, &prompt) > RAM);
        let snapshot = {
            // One byte short: one reclaimed checkpoint is enough.
            let _full = hold(&runner, requested - 1);
            lease.capture().expect("capture")
        };
        assert!(snapshot.payload_bytes() > RAM);
        assert_eq!(
            lease.publish_snapshot(prompt.clone(), Arc::new(snapshot), false).expect("publish"),
            0
        );
        lease.commit(Vec::new(), None, prompt.clone()).expect("commit");
        assert_eq!(
            cache.cached_prefix_tokens(&other, None, &RequestLora::default(), false),
            other.len()
        );
        assert_eq!(
            cache.cached_prefix_tokens(&prompt[..300], None, &RequestLora::default(), false),
            256
        );
    });
    assert!(log_lines(&log, "event=capture_refused").is_empty(), "{log}");
    let removed = log_lines(
        &log,
        &format!(
            "event=retention action={} reason={}",
            gufo_cache::retention::RetentionAction::Removed as u8,
            gufo_cache::retention::RetentionReason::ByteCapacity as u8
        ),
    );
    assert!(removed.len() == 1 && removed[0].contains(" tokens=128 "), "{log}");
}

/// Counts backing commits, preparations and claims.
#[derive(Default)]
struct CountingState {
    committed: AtomicUsize,
    committed_bytes: AtomicUsize,
    prepared: AtomicUsize,
    claims: AtomicUsize,
    prepare: bool,
}

struct CountingHooks(Arc<CountingState>);

impl Hooks for CountingHooks {
    fn resource_claim(
        &self,
        _runner: &FakeRunner,
        base: gufo_core::text::TextRunnerResourceClaim,
    ) -> gufo_core::text::TextRunnerResourceClaim {
        self.0.claims.fetch_add(1, Ordering::Relaxed);
        base
    }

    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        _ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let state = self.0.clone();
        resources.commit_backing = Some(Arc::new(move |bytes| {
            state.committed.fetch_add(1, Ordering::Relaxed);
            state.committed_bytes.store(bytes, Ordering::Relaxed);
            Ok(())
        }));
        if self.0.prepare {
            let state = self.0.clone();
            resources.prepare_prefill = Some(Arc::new(move |_| {
                state.prepared.fetch_add(1, Ordering::Relaxed);
            }));
        }
        Ok(())
    }
}

#[test]
fn ram_cache_off_commits_no_backing_and_keeps_live_frontiers() {
    for enabled in [true, false] {
        let state = Arc::new(CountingState { prepare: true, ..CountingState::default() });
        let runner = Arc::new(FakeRunner::with_hooks(CountingHooks(state.clone())));
        let cache = ComponentTextCache::new(runner.clone(), 2, 1 << 22, None, false, 0, enabled)
            .expect("cache");
        let mut conversation = vec![7; 12];
        for turn in 0..2 {
            let mut lease = acquire(&cache, &conversation, true);
            if !enabled {
                assert!(lease.planned_captures(conversation.len(), &[]).is_empty());
                // Off is a policy, independent of a payload estimate.
                for purpose in [
                    SnapshotPurpose::Continuation,
                    SnapshotPurpose::Retry,
                    SnapshotPurpose::BranchPoint,
                    SnapshotPurpose::History,
                ] {
                    assert!(!lease.try_reserve_snapshot(
                        0,
                        conversation.len(),
                        false,
                        purpose,
                        &conversation
                    ));
                }
            }
            let cached = lease.cached_tokens();
            lease.prepare_prefill(conversation.len() - cached);
            append(&runner, &mut lease, &conversation[cached..]);
            let bytes = lease.capture_bytes().expect("capture bytes");
            let reserved = lease.try_reserve_snapshot(
                bytes,
                conversation.len(),
                false,
                SnapshotPurpose::Continuation,
                &conversation,
            );
            assert_eq!(reserved, enabled);
            if reserved {
                let snapshot = lease.capture().expect("capture");
                assert!(
                    lease
                        .publish_snapshot(conversation.clone(), Arc::new(snapshot), false)
                        .expect("publish")
                        != 0
                );
            }
            let metrics = lease.metrics();
            assert_eq!(metrics.deepest_live, cached);
            let json = gufo_serve::component_text_cache::component_cache_json(&metrics);
            assert_eq!(json.member_str("schema", ""), "component-cache-v1");
            assert!(json.contains("captures") && json.contains("global_ram_bytes"));
            // The second turn continues the first turn's live frontier.
            assert_eq!(cached, if turn != 0 { 12 } else { 0 });
            lease.commit(Vec::new(), None, conversation.clone()).expect("commit");
            conversation.push(8);
        }
        assert_eq!(state.committed.load(Ordering::Relaxed), usize::from(enabled));
        assert_eq!(state.prepared.load(Ordering::Relaxed), if enabled { 2 } else { 0 });
        // The budget comes from the runner's claim, which off never reads.
        assert_eq!(state.claims.load(Ordering::Relaxed) != 0, enabled);
        assert_eq!(runner.captures() != 0, enabled);
    }
}

/// Tokens of the retokenized-answer test (#1154): 50 stands for
/// `<|im_end|>`, before which the template trims whitespace.
const PIECES: [(Token, &str); 14] = [
    (20, "sk"),
    (21, "\u{fd}"),
    (22, "sk\u{fd}"),
    (30, "L"),
    (31, "iev"),
    (32, "Lie"),
    (33, "v"),
    (34, "iex"),
    (40, "."),
    (41, ".\n\n"),
    (42, "\n\n"),
    (43, "\u{3000}"),
    (44, " "),
    (50, "<|im_end|>"),
];

struct TextHooks;

impl Hooks for TextHooks {
    fn tokenize(&self, text: &str) -> Option<gufo_core::text::Result<Vec<Token>>> {
        Some(Ok(PIECES
            .iter()
            .find(|(_, piece)| *piece == text)
            .map(|(token, _)| vec![*token])
            .unwrap_or_default()))
    }

    fn decode(&self, tokens: &[Token]) -> Option<gufo_core::text::Result<Vec<u8>>> {
        let mut text = String::new();
        for token in tokens {
            match PIECES.iter().find(|(t, _)| t == token) {
                Some((_, piece)) => text.push_str(piece),
                None => text.push_str(&format!("<{token}>")),
            }
        }
        Some(Ok(text.into_bytes()))
    }
}

#[test]
fn retokenized_answer_continues_the_live_frontier() {
    let runner = Arc::new(FakeRunner::with_hooks(TextHooks));
    let off = |runner: &Arc<FakeRunner>| {
        ComponentTextCache::new(runner.clone(), 1, 0, None, false, 0, false).expect("cache")
    };
    // Commits `frontier`, whose reply the model generated from `reply` on.
    let commit = |cache: &ComponentTextCache<FakeRunner>, frontier: &[Token], reply: usize| {
        let mut lease = acquire(cache, &frontier[..reply], true);
        lease.prepare_prefill(reply);
        append(&runner, &mut lease, frontier);
        lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
    };
    let acquire_stable = |cache: &ComponentTextCache<FakeRunner>, prompt: &[Token], stable| {
        cache
            .acquire(prompt, None, None, true, stable, true, true)
            .expect("acquire")
            .expect("not cancelled")
    };
    let retry_checkpoint = |lease: &mut ComponentLease<FakeRunner>, tokens: &[Token]| {
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            tokens.len(),
            false,
            SnapshotPurpose::Retry,
            tokens
        ));
        let snapshot = lease.capture().expect("capture");
        assert!(
            lease.publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false).expect("publish")
                != 0
        );
    };
    {
        // A retained generated frontier aligns a prompt after its slot was
        // reassigned (byte-identical text only).
        let cache = cache(&runner, 1);
        let frontier = [1, 2, 20, 21, 50];
        commit(&cache, &frontier, 2);
        acquire(&cache, &[90, 91], true).invalidate();
        let mut prompt = vec![1, 2, 22, 50, 6];
        let mut stable = 0;
        assert!(cache.align_to_live_frontier(
            &mut prompt,
            &mut None,
            &mut stable,
            4096,
            false,
            &[]
        ));
        assert_eq!(prompt, [1, 2, 20, 21, 50, 6]);
        let mut resumed = acquire(&cache, &prompt, true);
        assert_eq!(resumed.cached_tokens(), frontier.len());
        resumed.invalidate();
        let mut edited = vec![1, 2, 22, 34, 50, 6];
        assert!(!cache.align_to_live_frontier(
            &mut edited,
            &mut None,
            &mut stable,
            4096,
            false,
            &[]
        ));
    }
    {
        // After a restart the frontier is durable only, and its tokens live
        // only in the index tree: alignment rebuilds them for one callback
        // and must keep its own copy of the selection (Gufo #1329, #1476).
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk_options(temp.path(), 0, 2048);
        let frontier = [1, 2, 20, 21, 50];
        {
            let cache =
                ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(&disk), false, 0, true)
                    .expect("cache");
            commit(&cache, &frontier, 2);
            acquire(&cache, &[90, 91], true).invalidate();
        }
        let cache =
            ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(&disk), false, 0, true)
                .expect("cache");
        let mut prompt = vec![1, 2, 22, 50, 6];
        let mut stable = 0;
        assert!(cache.align_to_live_frontier(
            &mut prompt,
            &mut None,
            &mut stable,
            4096,
            false,
            &[]
        ));
        assert_eq!(prompt, [1, 2, 20, 21, 50, 6]);
        let mut resumed = acquire(&cache, &prompt, true);
        assert!(resumed.restored_from_disk());
        assert_eq!(resumed.cached_tokens(), frontier.len());
        resumed.invalidate();
    }
    {
        // An unchanged retry after the interrupted turn's continuation: the
        // prompt's own tokens begin the newer frontier. Rewriting it to the
        // interrupted frontier's tokens would change the identical request's
        // sampled output.
        let cache =
            ComponentTextCache::new(runner.clone(), 2, 0, None, false, 0, false).expect("cache");
        commit(&cache, &[1, 2, 20, 21, 50], 2);
        commit(&cache, &[1, 2, 22, 50, 6, 7], 5);
        let mut retry = vec![1, 2, 22, 50, 6];
        let mut stable = 0;
        assert!(!cache.align_to_live_frontier(
            &mut retry,
            &mut None,
            &mut stable,
            4096,
            false,
            &[]
        ));
        assert!(retry == [1, 2, 22, 50, 6] && stable == 0);
    }
    {
        // An unchanged retry of an aligned prompt: the live frontier now ends
        // after the retried reply, and a checkpoint retains the aligned
        // prompt. A fresh tokenization would diverge from it.
        let cache = cache(&runner, 1);
        let aligned = [1, 2, 20, 21, 50, 6];
        let mut lease = acquire_stable(&cache, &aligned, 5);
        lease.prepare_prefill(aligned.len());
        append(&runner, &mut lease, &aligned);
        retry_checkpoint(&mut lease, &aligned);
        append(&runner, &mut lease, &[7]);
        lease.commit(Vec::new(), None, [&aligned[..], &[7]].concat()).expect("commit");
        // The stable boundary before the user turn moves with the rewrite.
        let mut retry = vec![1, 2, 22, 50, 6];
        let mut stable = 4;
        assert!(cache.align_to_live_frontier(&mut retry, &mut None, &mut stable, 4096, true, &[]));
        assert!(retry == aligned && stable == 5);
        let mut again = acquire_stable(&cache, &retry, stable);
        assert!(again.cache_hit());
        again.invalidate();
        // "sk\u{fd}" ends at the same text as the frontier's "sk" "\u{fd}".
        let mut retry = vec![1, 2, 22, 50, 6];
        let mut stable = 3;
        assert!(cache.align_to_live_frontier(&mut retry, &mut None, &mut stable, 4096, true, &[]));
        assert!(retry == aligned && stable == 4);
        // Without that checkpoint a prompt ending inside the frontier stays.
        let mut shorter = vec![1, 2, 22, 50];
        let mut stable = 0;
        assert!(!cache.align_to_live_frontier(
            &mut shorter,
            &mut None,
            &mut stable,
            4096,
            true,
            &[]
        ));
        assert_eq!(shorter, [1, 2, 22, 50]);
    }
    {
        // The aligned prompt restored whitespace the template trimmed from a
        // reply's end. Its unchanged retry trims it again and aligns too.
        let cache = cache(&runner, 1);
        commit(&cache, &[1, 40, 42, 50], 1);
        let mut prompt = vec![1, 40, 50, 6];
        let mut stable = 0;
        assert!(cache.align_to_live_frontier(&mut prompt, &mut None, &mut stable, 4096, true, &[]));
        let aligned = [1, 40, 42, 50, 6];
        assert_eq!(prompt, aligned);
        let mut lease = acquire(&cache, &prompt, true);
        lease.prepare_prefill(prompt.len());
        append(&runner, &mut lease, &[6]);
        retry_checkpoint(&mut lease, &aligned);
        append(&runner, &mut lease, &[7]);
        lease.commit(Vec::new(), None, vec![1, 40, 42, 50, 6, 7]).expect("commit");
        // The stable boundary after the trimmed edge maps across it.
        let mut retry = vec![1, 40, 50, 6];
        let mut stable = 3;
        assert!(cache.align_to_live_frontier(&mut retry, &mut None, &mut stable, 4096, true, &[]));
        assert!(retry == aligned && stable == 4);
        let mut again = acquire(&cache, &retry, true);
        assert!(again.cache_hit() && again.cached_tokens() == aligned.len());
        again.invalidate();
    }
    // The prompt the cache gives `prompt` after `frontier`, or none.
    let align = |frontier: &[Token], prompt: &[Token], reply: usize, trimmed: bool| {
        let cache = off(&runner);
        commit(&cache, frontier, reply);
        let mut prompt = prompt.to_vec();
        let original = prompt.clone();
        let mut stable = 0;
        if !cache.align_to_live_frontier(&mut prompt, &mut None, &mut stable, 4096, trimmed, &[]) {
            assert!(prompt == original && stable == 0);
            return None;
        }
        let mut lease = acquire(&cache, &prompt, true);
        assert!(lease.cache_hit() && lease.cached_tokens() == frontier.len());
        lease.invalidate();
        Some(prompt)
    };
    let aligned = |frontier: &[Token], prompt: &[Token]| align(frontier, prompt, 1, true);
    // finish=length on whitespace: the prompt trims it before <|im_end|>.
    assert_eq!(aligned(&[1, 40, 42], &[1, 40, 50, 6]), Some(vec![1, 40, 42, 50, 6]));
    assert_eq!(aligned(&[1, 40, 44, 43], &[1, 40, 50, 6]), Some(vec![1, 40, 44, 43, 50, 6]));
    // finish=stop after whitespace, and whitespace merged into punctuation.
    assert_eq!(aligned(&[1, 40, 42, 50], &[1, 40, 50, 6]), Some(vec![1, 40, 42, 50, 6]));
    assert_eq!(aligned(&[1, 41], &[1, 40, 50, 6]), Some(vec![1, 41, 50, 6]));
    assert_eq!(aligned(&[1, 41, 50], &[1, 40, 50, 6]), Some(vec![1, 41, 50, 6]));
    // Leading whitespace of a reply.
    assert_eq!(
        aligned(&[1, 42, 32, 33, 50], &[1, 32, 33, 50, 6]),
        Some(vec![1, 42, 32, 33, 50, 6])
    );
    // Cut off inside "ský": the rest of that token follows the frontier.
    assert_eq!(aligned(&[1, 2, 20], &[1, 2, 22, 50, 6]), Some(vec![1, 2, 20, 21, 50, 6]));
    // Whitespace is not dropped before text that differs, nor kept where
    // the prompt continues the frontier differently.
    assert_eq!(aligned(&[1, 42, 5], &[1, 6]), None);
    assert_eq!(aligned(&[1, 40, 42, 5], &[1, 40, 50, 6]), None);
    // Text is never dropped, only whitespace.
    assert_eq!(aligned(&[1, 40, 33], &[1, 40, 50, 6]), None);
    // A fragment that does not tokenize back to itself ("ie" of "Lie").
    assert_eq!(aligned(&[1, 30], &[1, 32, 50]), None);
    // Whitespace removed inside a reply, or from a prompt the model did not
    // answer, is an edit, as is any whitespace without a template.
    assert_eq!(aligned(&[1, 40, 42, 32, 33, 50], &[1, 40, 32, 33, 50, 6]), None);
    assert_eq!(align(&[1, 40, 42, 32, 33, 50], &[1, 40, 32, 33, 50, 6], 4, true), None);
    assert_eq!(align(&[1, 40, 42], &[1, 40, 50, 6], 1, false), None);
    assert_eq!(align(&[1, 42, 32, 33, 50], &[1, 32, 33, 50, 6], 1, false), None);
    assert_eq!(
        align(&[1, 2, 20, 21, 50], &[1, 2, 22, 50, 6], 1, false),
        Some(vec![1, 2, 20, 21, 50, 6])
    );
    {
        // A later turn: the frontier keeps the whitespace an earlier one
        // restored, so the edges of that reply move with it.
        let cache = off(&runner);
        commit(&cache, &[1, 40, 42, 50], 1);
        let mut prompt = vec![1, 40, 50, 6];
        let mut stable = 0;
        assert!(cache.align_to_live_frontier(&mut prompt, &mut None, &mut stable, 4096, true, &[]));
        assert_eq!(prompt, vec![1, 40, 42, 50, 6]);
        let mut lease = acquire(&cache, &prompt, true);
        assert!(lease.cache_hit() && lease.cached_tokens() == 4);
        lease.prepare_prefill(prompt.len());
        append(&runner, &mut lease, &[6, 7]);
        lease.commit(Vec::new(), None, vec![1, 40, 42, 50, 6, 7]).expect("commit");
        let mut next = vec![1, 40, 50, 6, 7, 8];
        assert!(cache.align_to_live_frontier(&mut next, &mut None, &mut stable, 4096, true, &[]));
        assert_eq!(next, vec![1, 40, 42, 50, 6, 7, 8]);
    }
    let cache = off(&runner);
    let sampled = [1, 2, 3, 20, 21, 4, 32, 33, 5];
    commit(&cache, &sampled, 3);
    let unchanged = |prompt: &[Token], stable: usize, limit: usize| {
        let mut changed = prompt.to_vec();
        let mut new_stable = stable;
        let aligned = cache.align_to_live_frontier(
            &mut changed,
            &mut None,
            &mut new_stable,
            limit,
            true,
            &[],
        );
        !aligned && changed == prompt && new_stable == stable
    };
    // Already the frontier's own tokens.
    assert!(unchanged(&[1, 2, 3, 20, 21, 4, 32, 33, 5, 6], 0, 4096));
    // Different text inside the answer.
    assert!(unchanged(&[1, 2, 3, 22, 4, 30, 34, 5, 6], 0, 4096));
    // The prompt edits the frontier's last token.
    assert!(unchanged(&[1, 2, 3, 22, 4, 30, 31, 9, 6], 0, 4096));
    // The prompt ends before the frontier's text does.
    assert!(unchanged(&[1, 2, 3, 22, 4, 32], 0, 4096));
    // The stable boundary lies inside the replaced tokens.
    assert!(unchanged(&[1, 2, 3, 22, 4, 30, 31, 5, 6, 7], 4, 4096));
    // The aligned prompt would reach the context limit.
    assert!(unchanged(&[1, 2, 3, 22, 4, 30, 31, 5, 6, 7], 0, 11));
    let mut prompt = vec![1, 2, 3, 22, 4, 30, 31, 5, 6, 7];
    let mut stable = 8;
    assert!(cache.align_to_live_frontier(&mut prompt, &mut None, &mut stable, 4096, true, &[]));
    assert_eq!(prompt, vec![1, 2, 3, 20, 21, 4, 32, 33, 5, 6, 7]);
    assert_eq!(stable, 9);
    let mut lease = cache
        .acquire(&prompt, None, None, true, stable, true, true)
        .expect("acquire")
        .expect("not cancelled");
    assert!(lease.cache_hit() && lease.cached_tokens() == sampled.len());
    // A busy frontier is not offered.
    let mut busy = vec![1, 2, 3, 22, 4, 30, 31, 5, 6, 7];
    let mut busy_stable = 0;
    assert!(!cache.align_to_live_frontier(&mut busy, &mut None, &mut busy_stable, 4096, true, &[]));
    lease.invalidate();
}

use component_fixture::{FAKE_IMAGE_TOKEN, FakeImage};

/// The images of a [`FakeContext`], each `(first, count, pixels)`
/// (`MovableImages::Make`).
fn images(images: &[(usize, usize, u8)], movable: bool) -> Option<Arc<FakeContext>> {
    let images = images.iter().map(|&(first, count, pixels)| FakeImage { first, count, pixels });
    Some(Arc::new(FakeContext::with_images(images.collect(), movable)))
}

/// Gufo #1539: the replayed answer re-tokenizes as in #1154, and the prompt
/// carries images. Images after the replaced tokens move with the rewrite;
/// those the frontier ran must be the same ones (Gufo #1610, #1726,
/// `RetokenizedAnswerMovesLaterImages`).
#[test]
fn retokenized_answer_moves_later_images() {
    const IMAGE: Token = FAKE_IMAGE_TOKEN;
    let runner = Arc::new(FakeRunner::with_hooks(TextHooks));
    let off =
        || ComponentTextCache::new(runner.clone(), 1, 0, None, false, 0, false).expect("cache");
    let acquire = |cache: &ComponentTextCache<FakeRunner>,
                   prompt: &[Token],
                   context: Option<Arc<FakeContext>>| {
        cache
            .acquire(prompt, None, context, true, 0, true, true)
            .expect("acquire")
            .expect("not cancelled")
    };
    let retry_checkpoint = |lease: &mut ComponentLease<FakeRunner>, tokens: &[Token]| {
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            tokens.len(),
            false,
            SnapshotPurpose::Retry,
            tokens
        ));
        let snapshot = lease.capture().expect("capture");
        assert!(
            lease.publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false).expect("publish")
                != 0
        );
    };
    // Commits `frontier`, whose reply the model generated from `reply` on.
    let commit = |cache: &ComponentTextCache<FakeRunner>,
                  frontier: &[Token],
                  reply: usize,
                  context: Option<Arc<FakeContext>>| {
        let mut lease = acquire(cache, &frontier[..reply], context);
        lease.prepare_prefill(reply);
        append(&runner, &mut lease, frontier);
        lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
    };
    // The live frontier's tokens the aligned prompt resumes, or none.
    let resume = |frontier: &[Token],
                  reply: usize,
                  frontier_context: Option<Arc<FakeContext>>,
                  prompt: &[Token],
                  context: Option<Arc<FakeContext>>,
                  aligned: &[Token],
                  moved: &[(usize, u8)]|
     -> Option<usize> {
        let cache = off();
        commit(&cache, frontier, reply, frontier_context);
        let mut prompt = prompt.to_vec();
        let mut context = context;
        let (original, original_context) = (prompt.clone(), context.clone());
        let mut stable = 0;
        if !cache.align_to_live_frontier(&mut prompt, &mut context, &mut stable, 4096, true, &[]) {
            assert!(
                prompt == original
                    && match (&context, &original_context) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (a, b) => a.is_none() && b.is_none(),
                    }
            );
            return None;
        }
        assert_eq!(prompt, aligned);
        let placed = &context.as_ref().expect("a context").images;
        assert_eq!(
            placed.iter().map(|image| (image.first, image.pixels)).collect::<Vec<_>>(),
            moved
        );
        let mut lease = acquire(&cache, &prompt, context);
        let cached = lease.cached_tokens();
        lease.invalidate();
        Some(cached)
    };
    // A text-only frontier, then the session's first image.
    assert_eq!(
        resume(
            &[1, 2, 20, 21, 50],
            2,
            None,
            &[1, 2, 22, 50, 6, IMAGE, IMAGE, 7],
            images(&[(5, 2, 9)], true),
            &[1, 2, 20, 21, 50, 6, IMAGE, IMAGE, 7],
            &[(6, 9)]
        ),
        Some(5)
    );
    // A frontier with an image, then a second one.
    let imaged = [1, IMAGE, IMAGE, 2, 20, 21, 50];
    assert_eq!(
        resume(
            &imaged,
            4,
            images(&[(1, 2, 9)], true),
            &[1, IMAGE, IMAGE, 2, 22, 50, 6, IMAGE, IMAGE, 7],
            images(&[(1, 2, 9), (6, 2, 8)], true),
            &[1, IMAGE, IMAGE, 2, 20, 21, 50, 6, IMAGE, IMAGE, 7],
            &[(1, 9), (7, 8)]
        ),
        Some(imaged.len())
    );
    // The turn after: the frontier kept the aligned tokens and the image it
    // ran, and the next prompt re-tokenizes the reply before that image
    // again.
    let after = [1, 2, 20, 21, 50, 6, IMAGE, IMAGE, 7, 9];
    assert_eq!(
        resume(
            &after,
            9,
            images(&[(6, 2, 9)], true),
            &[1, 2, 22, 50, 6, IMAGE, IMAGE, 7, 9, 11, IMAGE, IMAGE],
            images(&[(5, 2, 9), (10, 2, 8)], true),
            &[1, 2, 20, 21, 50, 6, IMAGE, IMAGE, 7, 9, 11, IMAGE, IMAGE],
            &[(6, 9), (11, 8)]
        ),
        Some(after.len())
    );
    // Not when that image's pixels differ from the frontier's.
    assert_eq!(
        resume(
            &after,
            9,
            images(&[(6, 2, 9)], true),
            &[1, 2, 22, 50, 6, IMAGE, IMAGE, 7, 9, 11],
            images(&[(5, 2, 7)], true),
            &[],
            &[]
        ),
        None
    );
    // The frontier ran other pixels at the same placeholders.
    assert_eq!(
        resume(
            &imaged,
            4,
            images(&[(1, 2, 7)], true),
            &[1, IMAGE, IMAGE, 2, 22, 50, 6],
            images(&[(1, 2, 9)], true),
            &[],
            &[]
        ),
        None
    );
    // A context that cannot move its images keeps the rendered tokens.
    assert_eq!(
        resume(
            &[1, 2, 20, 21, 50],
            2,
            None,
            &[1, 2, 22, 50, 6, IMAGE, IMAGE, 7],
            images(&[(5, 2, 9)], false),
            &[],
            &[]
        ),
        None
    );
    // The frontier's session went to another request, as a cancelled
    // stream's continuation takes it: the frontier is retained in RAM only,
    // with the identity of the image it ran.
    for pixels in [9, 7] {
        let cache = cache(&runner, 1);
        commit(&cache, &after, 9, images(&[(6, 2, 9)], true));
        acquire(&cache, &[90, 91], None).invalidate();
        let mut prompt = vec![1, 2, 22, 50, 6, IMAGE, IMAGE, 7, 9, 11, IMAGE, IMAGE];
        let mut context = images(&[(5, 2, pixels), (10, 2, 8)], true);
        let mut stable = 0;
        let aligned =
            cache.align_to_live_frontier(&mut prompt, &mut context, &mut stable, 4096, true, &[]);
        // Not when the frontier ran other pixels.
        assert_eq!(aligned, pixels == 9);
        if !aligned {
            continue;
        }
        assert_eq!(prompt, [1, 2, 20, 21, 50, 6, IMAGE, IMAGE, 7, 9, 11, IMAGE, IMAGE]);
        let mut lease = acquire(&cache, &prompt, context);
        assert_eq!(lease.cached_tokens(), after.len());
        lease.invalidate();
    }
    // A turn branched off the frontier, as a stream the client cancelled to
    // send the next turn does: the live frontier now ends in other text, and
    // the retained one ends in whitespace the template trimmed from the
    // reply, which only a live frontier's reply edges allow. The checkpoint
    // of the aligned image prompt still serves a re-tokenization.
    for pixels in [9, 7] {
        let cache = cache(&runner, 1);
        let image_prompt = &after[..9];
        let trimmed = [1, 2, 20, 21, 50, 6, IMAGE, IMAGE, 7, 9, 42];
        let image_context = images(&[(6, 2, 9)], true);
        let mut lease = acquire(&cache, image_prompt, image_context.clone());
        lease.prepare_prefill(image_prompt.len());
        append(&runner, &mut lease, image_prompt);
        retry_checkpoint(&mut lease, image_prompt);
        append(&runner, &mut lease, &[9, 42]);
        lease.commit(Vec::new(), None, trimmed.to_vec()).expect("commit");
        // The branch: another user turn (13) and its cancelled reply (14).
        let mut branch = trimmed.to_vec();
        branch.push(13);
        let mut next = acquire(&cache, &branch, image_context.clone());
        assert_eq!(next.cached_tokens(), trimmed.len());
        next.prepare_prefill(branch.len());
        append(&runner, &mut next, &[13, 14]);
        branch.push(14);
        next.commit(Vec::new(), None, branch).expect("commit");
        let mut prompt = vec![1, 2, 22, 50, 6, IMAGE, IMAGE, 7, 9, 11];
        let mut context = images(&[(5, 2, pixels)], true);
        let mut stable = 0;
        let aligned =
            cache.align_to_live_frontier(&mut prompt, &mut context, &mut stable, 4096, true, &[]);
        // Not when the checkpoint ran other pixels.
        assert_eq!(aligned, pixels == 9);
        if !aligned {
            continue;
        }
        assert_eq!(prompt, [1, 2, 20, 21, 50, 6, IMAGE, IMAGE, 7, 9, 42, 11]);
        let mut resumed = acquire(&cache, &prompt, context);
        assert_eq!(resumed.cached_tokens(), trimmed.len());
        resumed.invalidate();
    }
    // Prefill stopped before the request's first image, as a cancel
    // retaining partial prefill does: the frontier ran no image, so a
    // text-only follow-up resumes it as it would without the image (Gufo
    // #1725, #1726).
    for image in [false, true] {
        let cache = off();
        let prefix = [1, 2, 20, 21, 50];
        let full = [&prefix[..], &[6, IMAGE, IMAGE, 7]].concat();
        let context = if image { images(&[(6, 2, 9)], true) } else { None };
        let mut lease = acquire(&cache, &full, context);
        lease.prepare_prefill(prefix.len());
        append(&runner, &mut lease, &prefix);
        lease.commit(Vec::new(), None, prefix.to_vec()).expect("commit");
        let follow = [&prefix[..], &[8]].concat();
        let mut resumed = acquire(&cache, &follow, None);
        assert_eq!(resumed.cached_tokens(), prefix.len(), "image {image}");
        resumed.invalidate();
    }
    // A re-tokenized prompt ending inside a live frontier, where the
    // frontier's later image turn began: the retry checkpoint there serves
    // it, whatever image the frontier ran after it (Gufo #1725, #1726).
    for image in [false, true] {
        let cache = cache(&runner, 1);
        let split = [1, 2, 20, 21, 50, 6];
        let rest = [IMAGE, IMAGE, 7];
        let mut extended = [&split[..], &rest[..]].concat();
        let context = if image { images(&[(6, 2, 9)], true) } else { None };
        let mut lease = acquire(&cache, &extended, context);
        lease.prepare_prefill(split.len());
        append(&runner, &mut lease, &split);
        retry_checkpoint(&mut lease, &split);
        lease.prepare_prefill(extended.len());
        append(&runner, &mut lease, &rest);
        append(&runner, &mut lease, &[8]);
        extended.push(8);
        lease.commit(Vec::new(), None, extended).expect("commit");
        assert_eq!(
            cache.cached_prefix_tokens(&split, None, &RequestLora::default(), false),
            split.len()
        );
        let mut retry = vec![1, 2, 22, 50, 6];
        let mut context = None;
        let mut stable = 0;
        assert!(cache.align_to_live_frontier(
            &mut retry,
            &mut context,
            &mut stable,
            4096,
            true,
            &[]
        ));
        assert_eq!(retry, split);
        let mut resumed = acquire(&cache, &retry, context);
        assert_eq!(resumed.cached_tokens(), split.len(), "image {image}");
        resumed.invalidate();
    }
}

/// Accounts a fully committed disk-capture pool without its bytes.
#[derive(Default)]
struct AccountingState {
    ledger: Mutex<Option<ResourceLedger>>,
    backing: Mutex<Option<ResourceCharge>>,
}

struct AccountingHooks(Arc<AccountingState>);

impl Hooks for AccountingHooks {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        *lock(&self.0.ledger) = Some(ledger.clone());
        let state = self.0.clone();
        let ledger = ledger.clone();
        resources.commit_backing = Some(Arc::new(move |bytes| {
            *lock(&state.backing) =
                Some(ledger.reserve(ResourceCategory::BackingFree, bytes)?.convert()?);
            Ok(())
        }));
        Ok(())
    }
}

#[test]
fn ram_cache_off_allows_large_disk_index_metadata() {
    // Disk metadata admission is independent of the RAM and disk budgets.
    for ram in [1usize, 2 << 30] {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk_options(temp.path(), 0, 2048);
        let state = Arc::new(AccountingState::default());
        let runner = Arc::new(FakeRunner::with_hooks(AccountingHooks(state.clone())));
        let _cache =
            ComponentTextCache::new(runner, 1, ram, Some(&disk), false, 0, false).expect("cache");
        let backing = lock(&state.backing).clone().expect("backing");
        let ledger = lock(&state.ledger).clone().expect("ledger");
        assert_eq!(backing.info().expect("info").bytes, 512 << 20);
        assert_eq!(
            ledger.limits().staging_bytes,
            gufo_cache::streaming::DEFAULT_DISK_STAGING_BYTES
        );
        let before = ledger.snapshot().ram_bytes;
        let _metadata = ledger.reserve(ResourceCategory::Metadata, 128 << 20).expect("metadata");
        assert_eq!(ledger.snapshot().ram_bytes, before + (128 << 20));
        let payload = backing
            .reserve_backing(ResourceCategory::PrivateState)
            .expect("assign")
            .convert()
            .expect("convert");
        let _pin = payload.pin_persistence().expect("pin");
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, 512 << 20);
        let extra = ledger
            .reserve(ResourceCategory::PrivateState, 1)
            .expect("reserve")
            .convert()
            .expect("convert");
        assert!(extra.pin_persistence().is_err());
    }
}

#[test]
fn ram_cache_off_with_disk_commits_only_staging_backing() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let prompt = iota(9, 10);
    let expected;
    {
        let state = Arc::new(CountingState::default());
        let runner = Arc::new(FakeRunner::with_hooks(CountingHooks(state.clone())));
        let cache =
            ComponentTextCache::new(runner.clone(), 1, 1 << 24, Some(&disk), false, 0, false)
                .expect("cache");
        let committed = state.committed_bytes.load(Ordering::Relaxed);
        assert!(committed != 0 && committed <= 512 << 20);
        let mut lease = acquire(&cache, &prompt, true);
        assert!(!lease.try_reserve_snapshot(
            0,
            prompt.len(),
            false,
            SnapshotPurpose::History,
            &prompt
        ));
        append(&runner, &mut lease, &prompt);
        expected = hash(&runner, &lease);
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            prompt.len(),
            false,
            SnapshotPurpose::Continuation,
            &prompt
        ));
        let snapshot = lease.capture().expect("capture");
        // The capture is queued as soon as it is staged, so its backing
        // returns without waiting for the request to publish it.
        let queued = lease.metrics().disk_queued_bytes;
        assert!(queued > 0);
        // Nothing stays in RAM; the checkpoint goes to disk alone, and
        // publication queues it no second time.
        assert_eq!(
            lease.publish_snapshot(prompt.clone(), Arc::new(snapshot), false).expect("publish"),
            0
        );
        assert_eq!(lease.metrics().disk_queued_bytes, queued);
        lease.commit(prompt.clone(), None, prompt.clone()).expect("commit");
        cache.flush_disk();
    }
    let runner = Arc::new(FakeRunner::with_hooks(CountingHooks(Arc::default())));
    let cache =
        ComponentTextCache::new(runner.clone(), 1, 1, Some(&disk), false, 0, false).expect("cache");
    let lease = acquire(&cache, &prompt, true);
    assert!(lease.restored_from_disk() && lease.cached_tokens() == prompt.len());
    assert_eq!(hash(&runner, &lease), expected);
}

/// A host with nothing above its reserve after the slots pinned buffers.
struct ShortHostHooks(Arc<BudgetState>);

impl Hooks for ShortHostHooks {
    fn resource_claim(
        &self,
        _runner: &FakeRunner,
        mut base: gufo_core::text::TextRunnerResourceClaim,
    ) -> gufo_core::text::TextRunnerResourceClaim {
        base.retained_snapshot_capacity_bytes = Some(0);
        base.retained_snapshot_ceiling_bytes = Some(0);
        base
    }

    fn resources(
        &self,
        runner: &FakeRunner,
        resources: &mut FakeResources,
        ledger: &ResourceLedger,
        ram: usize,
    ) -> gufo_core::text::Result<()> {
        BudgetHooks(self.0.clone()).resources(runner, resources, ledger, ram)
    }
}

fn short_host() -> (Arc<BudgetState>, Arc<FakeRunner>) {
    let state = Arc::new(BudgetState { pin: true, ..BudgetState::default() });
    let runner = Arc::new(FakeRunner::with_hooks(ShortHostHooks(state.clone())));
    (state, runner)
}

fn refused_for_reserve<T>(load: gufo_core::text::Result<T>) -> bool {
    match load {
        Ok(_) => false,
        Err(error) => {
            let message = error.to_string();
            message.contains("host reserve") && message.contains("--cache-ram-bytes off")
        }
    }
}

#[test]
fn host_below_reserve_refuses_unless_ram_cache_off() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let prompt = iota(9, 10);
    for enabled in [true, false] {
        // Through the pool, as serving builds it.
        let pool_temp = tempfile::tempdir().expect("temporary directory");
        let pool_disk = disk_options(pool_temp.path(), 0, 1);
        let ram = TextRunnerRamCacheOptions {
            capacity_bytes: 1 << 30,
            enabled,
            ..TextRunnerRamCacheOptions::default()
        };
        let (_, runner) = short_host();
        let pool = TextRunnerPool::with_ram_cache(runner, 1, Some(pool_disk), ram);
        if enabled {
            assert!(refused_for_reserve(pool));
            continue;
        }
        let pool = pool.expect("pool");
        let mut request = request(&pool, &prompt, options(true, 0));
        prefill(&mut request);
        assert_ne!(generate(&mut request), 0);
    }
    // An explicit RAM budget, as in --cache-ram-bytes 1073741824.
    let (_, runner) = short_host();
    assert!(refused_for_reserve(ComponentTextCache::new(
        runner,
        1,
        1 << 24,
        Some(&disk),
        false,
        0,
        true
    )));
    // The same host serves with --cache-ram-bytes off.
    let off = ComponentTextCache::<FakeRunner>::OFF_METADATA_BYTES;
    let expected;
    {
        let (state, runner) = short_host();
        let cache = ComponentTextCache::new(runner.clone(), 1, 0, Some(&disk), false, off, false)
            .expect("cache");
        assert!(!lock(&state.pins).is_empty());
        // Only the disk-only backing of the off mode.
        let committed = state.committed.load(Ordering::Relaxed);
        assert!(committed != 0 && committed <= 512 << 20);
        let mut lease = acquire(&cache, &prompt, true);
        append(&runner, &mut lease, &prompt);
        expected = hash(&runner, &lease);
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            prompt.len(),
            false,
            SnapshotPurpose::Continuation,
            &prompt
        ));
        let snapshot = lease.capture().expect("capture");
        assert_eq!(
            lease.publish_snapshot(prompt.clone(), Arc::new(snapshot), false).expect("publish"),
            0
        );
        assert!(lease.metrics().disk_queued_bytes > 0);
        lease.commit(prompt.clone(), None, prompt.clone()).expect("commit");
        cache.flush_disk();
    }
    let (_, runner) = short_host();
    let cache = ComponentTextCache::new(runner.clone(), 1, 0, Some(&disk), false, off, false)
        .expect("cache");
    let lease = acquire(&cache, &prompt, true);
    assert!(lease.restored_from_disk() && lease.cached_tokens() == prompt.len());
    assert_eq!(hash(&runner, &lease), expected);
}

#[test]
fn trimmed_ram_budget_is_reported() {
    let trim = || {
        let state =
            Arc::new(BudgetState { claim: Some((1 << 20, 2 << 20)), ..BudgetState::default() });
        Arc::new(FakeRunner::with_hooks(BudgetHooks(state)))
    };
    let trimmed =
        ComponentTextCache::new(trim(), 1, 3 << 20, None, false, 4 << 20, true).expect("cache");
    assert_eq!(trimmed.ram_budget(), 2 << 20);
    let off =
        ComponentTextCache::new(trim(), 1, 3 << 20, None, false, 4 << 20, false).expect("cache");
    assert_eq!(off.ram_budget(), 0);
}

#[test]
fn ram_cache_off_refuses_captures_within_the_disk_step() {
    for enabled in [true, false] {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk_options(temp.path(), 0, 2048);
        let runner = Arc::new(FakeRunner::default());
        let cache =
            ComponentTextCache::new(runner.clone(), 2, 1 << 22, Some(&disk), false, 0, enabled)
                .expect("cache");
        let mut prompt = iota(9, 10);
        for turn in 0..2 {
            let mut lease = acquire(&cache, &prompt, true);
            let cached = lease.cached_tokens();
            append(&runner, &mut lease, &prompt[cached..]);
            // The first turn has no checkpoint within the step; the second is
            // nine tokens past one, far inside the 2048-token step.
            let bytes = lease.capture_bytes().expect("capture bytes");
            let reserved = lease.try_reserve_snapshot(
                bytes,
                prompt.len(),
                false,
                SnapshotPurpose::Continuation,
                &prompt,
            );
            assert_eq!(reserved, turn == 0 || enabled);
            if reserved {
                // Only the RAM cache retains it; off sends it to disk alone.
                let snapshot = lease.capture().expect("capture");
                let retained = lease
                    .publish_snapshot(prompt.clone(), Arc::new(snapshot), false)
                    .expect("publish");
                assert_eq!(retained != 0, enabled);
            }
            lease.commit(prompt.clone(), None, prompt.clone()).expect("commit");
            prompt.push(99);
        }
    }
}

fn spans(spans: &[(usize, usize)]) -> Option<Arc<FakeContext>> {
    Some(Arc::new(FakeContext { spans: spans.to_vec(), ..FakeContext::default() }))
}

/// Prefills in steps of `budget` and reports where the steps ended.
fn steps(
    tokens: usize,
    budget: usize,
    context: Option<Arc<FakeContext>>,
    alignment: usize,
    stable: usize,
) -> Vec<usize> {
    let runner = Arc::new(FakeRunner { alignment, ..FakeRunner::default() });
    let pool = pool(&runner, 1);
    let mut options = options(true, stable);
    options.context = context;
    let mut request = request(&pool, &iota(tokens, 10), options);
    while !request.prefill_complete() {
        request.prefill(budget).expect("prefill");
    }
    request.invalidate();
    runner.pass_ends()
}

#[test]
fn indivisible_inputs_are_not_split() {
    // A budget stops before an input, and a step starting at one takes it
    // whole.
    assert_eq!(steps(20, 3, spans(&[(4, 14)]), 1, 0), [3, 4, 14, 17, 20]);
    assert_eq!(steps(20, 3, spans(&[(4, 10), (10, 16)]), 1, 0), [3, 4, 10, 16, 19, 20]);
    assert_eq!(steps(12, 3, spans(&[(0, 6)]), 1, 0), [6, 9, 12]);
    assert_eq!(steps(12, 3, spans(&[(8, 12)]), 1, 0), [3, 6, 8, 12]);
    // A budget ending exactly at an input's edges is not moved.
    assert_eq!(steps(20, 3, spans(&[(5, 8)]), 1, 0), [3, 5, 8, 11, 14, 17, 20]);
    // No declared spans change no step.
    assert_eq!(steps(20, 3, None, 1, 0), [3, 6, 9, 12, 15, 18, 20]);
    assert_eq!(steps(20, 3, spans(&[]), 1, 0), steps(20, 3, None, 1, 0));
    // With an alignment a stop is both aligned and outside every input.
    assert_eq!(steps(42, 6, spans(&[(10, 19)]), 4, 0), [4, 8, 20, 24, 28, 32, 36, 40, 42]);
    assert_eq!(steps(42, 64, spans(&[(22, 29)]), 4, 30), [20, 42]);
    assert_eq!(steps(42, 64, spans(&[]), 4, 30), [28, 42]);
    // A planned capture inside an input moves before it.
    let planned = steps(3000, 4096, None, 1, 0);
    assert!(planned.len() > 1);
    let capture = planned[0];
    let moved = steps(3000, 4096, spans(&[(capture - 8, capture + 8)]), 1, 0);
    assert_eq!(moved[0], capture - 8);
    assert_eq!(steps(3000, 4096, spans(&[(capture, capture + 8)]), 1, 0)[0], capture);
    // The stable boundary lies inside the input: its checkpoint moves
    // before it, captured in place by a runner that can.
    for in_pass in [false, true] {
        let runner =
            Arc::new(FakeRunner { in_pass, max_in_pass_tail: 16, ..FakeRunner::default() });
        let pool = pool(&runner, 1);
        let prompt = iota(20, 10);
        let mut first_options = options(true, 10);
        first_options.context = spans(&[(4, 14)]);
        let mut first = request(&pool, &prompt, first_options);
        while !first.prefill_complete() {
            first.prefill(64).expect("prefill");
        }
        if in_pass {
            assert_eq!(runner.pass_ends(), [20]);
            assert_eq!(*lock(&runner.in_pass_points), [4]);
        } else {
            assert_eq!(runner.pass_ends(), [4, 20]);
            assert!(lock(&runner.in_pass_points).is_empty());
        }
        first.commit().expect("commit");
        let mut edited = prompt.clone();
        edited[12] += 1000;
        let mut second_options = options(true, 10);
        second_options.context = spans(&[(4, 14)]);
        let mut second = request(&pool, &edited, second_options);
        assert_eq!(second.cached_prompt_tokens(), 4);
        second.invalidate();
    }
    // A peer's shared prefix ending inside an input stops before it.
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = pool(&runner, 1);
        let mut leader_options = options(true, 0);
        leader_options.context = spans(&[(900, 1100)]);
        let mut leader = request(&pool, &iota(1600, 10), leader_options);
        assert_eq!(leader.share_checkpoint(1000), 900);
        while !leader.prefill_complete() {
            leader.prefill(4096).expect("prefill");
        }
        assert_eq!(runner.pass_ends()[0], 900);
        leader.invalidate();
    }
    // A checkpoint or live frontier from a prompt without the input cannot
    // resume inside it, even with the same tokens.
    {
        let runner = Arc::new(FakeRunner::default());
        let pool = pool(&runner, 1);
        let prompt = iota(20, 10);
        let mut first = request(&pool, &prompt, options(true, 10));
        prefill(&mut first);
        first.commit().expect("commit");
        let mut edited = prompt.clone();
        edited[15] += 1000;
        let mut plain = request(&pool, &edited, options(true, 0));
        assert_eq!(plain.cached_prompt_tokens(), 10);
        plain.invalidate();
        let mut spanned_options = options(true, 0);
        spanned_options.context = spans(&[(4, 14)]);
        let mut spanned = request(&pool, &edited, spanned_options);
        assert_eq!(spanned.cached_prompt_tokens(), 0);
        spanned.invalidate();
    }
    for spanned in [false, true] {
        let runner = Arc::new(FakeRunner::default());
        let pool = pool(&runner, 1);
        let mut history = iota(10, 10);
        let mut first = request(&pool, &history, options(true, 0));
        prefill(&mut first);
        history.push(generate(&mut first));
        first.commit().expect("commit");
        history.resize(30, 7);
        let mut next_options = options(true, 0);
        if spanned {
            next_options.context = spans(&[(4, 14)]);
        }
        let mut next = request(&pool, &history, next_options);
        assert_eq!(next.cached_prompt_tokens(), if spanned { 0 } else { 11 });
        next.invalidate();
    }
}

struct ShortStepHooks;

impl Hooks for ShortStepHooks {
    fn prefill(
        &self,
        runner: &FakeRunner,
        state: &mut FakeSlot,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> Option<gufo_core::text::Result<TextPrefillStep>> {
        Some(runner.default_prefill(state, prompt, offset, budget.min(6)))
    }
}

#[test]
fn indivisible_inputs_fail_broken_steps_and_hooks() {
    // A runner stopping inside an input fails the request.
    {
        let pool = pool(&Arc::new(FakeRunner::with_hooks(ShortStepHooks)), 1);
        let mut options = options(true, 0);
        options.context = spans(&[(4, 14)]);
        let mut request = request(&pool, &iota(20, 10), options);
        assert!(request.prefill(64).is_err());
        request.invalidate();
    }
    // A hook moving a stop the wrong way fails instead of hanging.
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let mut options = options(true, 0);
    options.context = Some(Arc::new(FakeContext {
        spans: vec![(4, 14)],
        wrong_way: true,
        ..FakeContext::default()
    }));
    let mut request = request(&pool, &iota(20, 10), options);
    let mut failed = false;
    while !request.prefill_complete() {
        if let Err(error) = request.prefill(3) {
            assert_eq!(error.kind(), gufo_core::text::ErrorKind::Logic, "{error}");
            failed = true;
            break;
        }
    }
    assert!(failed);
    request.invalidate();
}

/// The claim of a runner whose state capacity counts lazily allocated
/// image storage: much larger than the RAM left, yet the text slots fit.
struct LazyClaimHooks(Arc<AtomicUsize>);

impl Hooks for LazyClaimHooks {
    fn resource_claim(
        &self,
        runner: &FakeRunner,
        mut base: gufo_core::text::TextRunnerResourceClaim,
    ) -> gufo_core::text::TextRunnerResourceClaim {
        let created = runner.has_adapter();
        base.state_capacity_bytes = Some(4 << 30);
        base.per_request_state_bytes = Some(1 << 30);
        base.temporary_scratch_bytes = Some(0);
        base.retained_snapshot_capacity_bytes = Some(if created { 1 << 20 } else { 2 << 20 });
        base.retained_snapshot_ceiling_bytes = Some(if created { 2 << 20 } else { 4 << 20 });
        base
    }

    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let committed = self.0.clone();
        let ledger = ledger.clone();
        resources.commit_backing = Some(Arc::new(move |budget| {
            assert_eq!(ledger.limits().ram_bytes, budget);
            committed.store(budget, Ordering::Relaxed);
            Ok(())
        }));
        Ok(())
    }
}

#[test]
fn budget_uses_allocated_slots_instead_of_lazy_state_claim() {
    for requested in [0usize, 3 << 20] {
        let committed = Arc::new(AtomicUsize::new(0));
        let runner = Arc::new(FakeRunner::with_hooks(LazyClaimHooks(committed.clone())));
        let pool =
            TextRunnerPool::with_ram_cache(runner, 2, None, ram_cache(requested)).expect("pool");
        assert_eq!(
            committed.load(Ordering::Relaxed),
            if requested != 0 { 2 << 20 } else { 1 << 20 }
        );
        let mut request = request(&pool, &[10, 11, 12, 13], options(true, 0));
        prefill(&mut request);
        assert_ne!(request.select_next().expect("select").token, 0);
    }
}

// In-pass checkpoints, lookahead, prompt end and partial prefill (Gufo #963,
// #877, #1069, `partial_prefill_retention`).

use gufo_core::text::{TextPrefillPass, TextPrefillProgress};

fn in_pass_runner(alignment: usize) -> FakeRunner {
    FakeRunner { in_pass: true, alignment, ..FakeRunner::default() }
}

fn in_pass_points(runner: &FakeRunner) -> Vec<usize> {
    lock(&runner.in_pass_points).clone()
}

#[test]
fn in_pass_capture_preserves_boundary_and_live_tail() {
    let prompt = iota(40, 10);
    let cold_runner = Arc::new(FakeRunner::default());
    let cold_pool = pool(&cold_runner, 1);
    let mut cold = request(&cold_pool, &prompt, options(false, 0));
    prefill(&mut cold);
    let expected = generate(&mut cold);
    cold.invalidate();
    for fail in [false, true] {
        let runner = Arc::new(in_pass_runner(1));
        let pool = pool(&runner, 2);
        let mut seed = request(&pool, &prompt, options(true, 35));
        if fail {
            runner.adapter().fail_next_transfer();
        }
        let step = seed.prefill(64).expect("prefill");
        assert!(step.consumed_tokens == 40 && step.decode_ready);
        assert_eq!(runner.through_calls.load(Ordering::Relaxed), 1);
        assert_eq!(generate(&mut seed), expected);
        if fail {
            seed.invalidate();
            continue;
        }
        seed.commit().expect("commit");
        let mut branch = prompt.clone();
        *branch.last_mut().expect("token") = 999;
        let mut restored = request(&pool, &branch, options(true, 35));
        assert_eq!(restored.cached_prompt_tokens(), 35);
        prefill(&mut restored);
        let resumed = generate(&mut restored);
        restored.invalidate();
        let mut independent = request(&cold_pool, &branch, options(false, 0));
        prefill(&mut independent);
        assert_eq!(generate(&mut independent), resumed);
        independent.invalidate();
    }
}

#[test]
fn aligned_prefill_keeps_aligned_boundaries() {
    // A runner whose prefill continues a prompt exactly only from multiples
    // of four (Flash-Next's sparse tiles) ends every step but the last there
    // and rounds its stable and intermediate checkpoints down. A restore
    // then starts on that boundary and re-prefills the rest. The complete
    // prompt is kept exact for an unchanged retry, but a longer prompt never
    // continues it.
    let prompt = iota(41, 10);
    let aligned = |positions: &[usize], last: usize| {
        positions.iter().all(|&position| position % 4 == 0 || position == last)
    };
    let runner = Arc::new(in_pass_runner(4));
    let pool = pool(&runner, 2);
    // The stable boundary 35 starts the final user turn.
    let mut seed = request(&pool, &prompt, options(true, 35));
    while !seed.prefill_complete() {
        seed.prefill(10).expect("prefill");
    }
    assert_eq!(runner.pass_ends(), [8, 16, 24, 32, 41]);
    assert!(in_pass_points(&runner).is_empty());
    let expected = generate(&mut seed);
    seed.commit().expect("commit");
    for (edit, cached) in [(40usize, 32usize), (36, 32), (33, 32)] {
        let mut branch = prompt.clone();
        branch[edit] = 999;
        lock(&runner.pass_ends).clear();
        lock(&runner.in_pass_points).clear();
        let mut restored = request(&pool, &branch, options(true, 35));
        assert_eq!(restored.cached_prompt_tokens(), cached, "edit at {edit}");
        while !restored.prefill_complete() {
            restored.prefill(3).expect("prefill");
        }
        assert!(aligned(&runner.pass_ends(), branch.len()));
        assert!(aligned(&in_pass_points(&runner), branch.len()));
        generate(&mut restored);
        restored.invalidate();
    }
    // A longer prompt restores the aligned boundary, not the complete
    // prompt.
    let mut longer = prompt.clone();
    longer.extend([7, 8, 9]);
    lock(&runner.pass_ends).clear();
    let mut extended = request(&pool, &longer, options(true, 35));
    assert_eq!(extended.cached_prompt_tokens(), 32);
    while !extended.prefill_complete() {
        extended.prefill(3).expect("prefill");
    }
    assert!(aligned(&runner.pass_ends(), longer.len()));
    generate(&mut extended);
    extended.invalidate();
    // An unchanged retry restores the complete prompt without prefill.
    let mut retry = request(&pool, &prompt, options(true, 35));
    assert_eq!(retry.cached_prompt_tokens(), prompt.len());
    assert!(retry.prefill_complete());
    assert_eq!(generate(&mut retry), expected);
    retry.invalidate();
}

#[test]
fn unaligned_prompt_end_publishes_before_dropping_the_frontier() {
    // A request that stops at an unaligned prompt end before advancing a
    // token (one-token completions) drops its live frontier there, but
    // still publishes the complete prompt, which an unchanged retry
    // restores without prefill.
    let prompt = iota(41, 10);
    let runner = Arc::new(in_pass_runner(4));
    let pool = pool(&runner, 2);
    let mut seed = request(&pool, &prompt, options(true, 35));
    prefill(&mut seed);
    seed.commit().expect("commit");
    let mut retry = request(&pool, &prompt, options(true, 35));
    assert_eq!(retry.cached_prompt_tokens(), prompt.len());
    assert!(retry.prefill_complete());
    generate(&mut retry);
    retry.invalidate();
}

#[test]
fn unaligned_raw_prompt_keeps_an_aligned_continuation() {
    // Raw completions have no separate stable chat boundary: keep an
    // aligned near-end fallback as well as the exact prompt retry across
    // slot reuse.
    let prompt = iota(41, 10);
    let runner = Arc::new(in_pass_runner(4));
    let pool = pool(&runner, 1);
    let mut seed = request(&pool, &prompt, options(true, 0));
    seed.prefill(64).expect("prefill");
    assert_eq!(runner.pass_ends(), [41]);
    assert_eq!(in_pass_points(&runner), [40]);
    let expected = generate(&mut seed);
    seed.commit().expect("commit");
    let mut unrelated = request(&pool, &[999, 998, 997, 996], options(true, 0));
    prefill(&mut unrelated);
    generate(&mut unrelated);
    unrelated.commit().expect("commit");
    let mut retry = request(&pool, &prompt, options(true, 0));
    assert_eq!(retry.cached_prompt_tokens(), prompt.len());
    assert!(retry.prefill_complete());
    assert_eq!(generate(&mut retry), expected);
    retry.invalidate();
    let mut longer = prompt.clone();
    longer.extend([7, 8, 9]);
    let mut extended = request(&pool, &longer, options(true, 0));
    assert_eq!(extended.cached_prompt_tokens(), 40);
    prefill(&mut extended);
    generate(&mut extended);
    extended.invalidate();
}

struct NoCheckpointHooks;

impl Hooks for NoCheckpointHooks {
    fn prefill_checkpoint_bytes(
        &self,
        _prompt: &[Token],
        _offset: usize,
        _budget: usize,
        _boundary: usize,
    ) -> Option<gufo_core::text::Result<Option<usize>>> {
        panic!("a disabled cache must not prepare a checkpoint");
    }
}

#[test]
fn disabled_cache_does_not_prepare_a_raw_prompt_checkpoint() {
    let runner = Arc::new(FakeRunner {
        alignment: 4,
        in_pass: true,
        ..FakeRunner::with_hooks(NoCheckpointHooks)
    });
    let off = TextRunnerRamCacheOptions { enabled: false, ..TextRunnerRamCacheOptions::default() };
    let pool = TextRunnerPool::with_ram_cache(runner.clone(), 1, None, off).expect("pool");
    let prompt = iota(41, 10);
    let mut request = request(&pool, &prompt, options(true, 0));
    request.prefill(64).expect("prefill");
    assert!(request.prefill_complete());
    assert_eq!(runner.pass_ends(), [41]);
    generate(&mut request);
    request.commit().expect("commit");
}

#[test]
fn grid_checkpoints_capture_in_pass() {
    // A runner that captures in place anywhere in a pass takes the grid
    // checkpoint a long pass covers inside it, without splitting the pass,
    // and a branch past it restores that checkpoint like a pass-end
    // capture.
    let prompt = iota(4000, 10);
    let mut branch = prompt.clone();
    branch[3000] = 999;
    let cold_runner = Arc::new(FakeRunner::default());
    let cold_pool = pool(&cold_runner, 1);
    let mut cold = request(&cold_pool, &branch, options(false, 0));
    prefill(&mut cold);
    let expected = generate(&mut cold);
    cold.invalidate();
    let runner = Arc::new(FakeRunner { max_in_pass_tail: usize::MAX, ..in_pass_runner(1) });
    let pool = pool(&runner, 2);
    let mut seed = request(&pool, &prompt, options(true, 3990));
    let step = seed.prefill(8192).expect("prefill");
    assert!(step.consumed_tokens == prompt.len() && step.decode_ready);
    assert_eq!(runner.pass_ends(), [4000]);
    let points = in_pass_points(&runner);
    assert!(points.contains(&2048) && points.contains(&3990), "{points:?}");
    generate(&mut seed);
    seed.commit().expect("commit");
    lock(&runner.pass_ends).clear();
    let mut restored = request(&pool, &branch, options(true, 3990));
    assert_eq!(restored.cached_prompt_tokens(), 2048);
    prefill(&mut restored);
    assert_eq!(generate(&mut restored), expected);
    restored.invalidate();
}

/// A second question about a long document diverges inside the first
/// question, below its persisted prompt checkpoint. The deepest grid far
/// enough below that checkpoint is persisted too, so the document prefix
/// survives a restart; a grid within the question's reach stays in RAM only.
#[test]
fn persisted_grid_serves_another_question_after_restart() {
    let run = |length: usize, diverge: usize| {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = TextRunnerDiskCacheOptions {
            capacity_bytes: 1 << 30,
            ..disk_options(temp.path(), 0, 1)
        };
        let prompt = iota(length, 10);
        let mut question = prompt.clone();
        question[diverge] = 999;
        let runner = Arc::new(FakeRunner { max_in_pass_tail: usize::MAX, ..in_pass_runner(1) });
        let expected = {
            let cold = pool(&runner, 1);
            let mut reference = request(&cold, &question, options(false, 0));
            prefill(&mut reference);
            let expected = generate(&mut reference);
            reference.invalidate();
            expected
        };
        lock(&runner.in_pass_points).clear();
        {
            let pool = TextRunnerPool::new(runner.clone(), 1, Some(disk.clone())).expect("pool");
            let mut first = request(&pool, &prompt, options(true, length - 10));
            first.prefill(8192).expect("prefill");
            assert!(first.prefill_complete());
            assert!(in_pass_points(&runner).contains(&2048));
            generate(&mut first);
            first.commit().expect("commit");
        }
        let restarted = TextRunnerPool::new(runner.clone(), 1, Some(disk)).expect("pool");
        let mut second = request(&restarted, &question, options(true, length - 10));
        let cached = second.cached_prompt_tokens();
        let disk_hit = second.cache_disk_hit();
        prefill(&mut second);
        assert_eq!(generate(&mut second), expected);
        second.invalidate();
        (cached, disk_hit)
    };
    // Prompt checkpoint 3990: the 2048 grid is 1942 tokens below it. A
    // persisted grid restores the shared document after a restart.
    assert_eq!(run(4000, 3000), (2048, true));
    // Prompt checkpoint 2190: the 2048 grid is within an eighth of it, so
    // it stays in RAM only.
    assert_eq!(run(2200, 2100), (0, false));
}

/// What a test's `release_host` saw: calls, the bytes last asked for, and
/// the bytes the next call releases.
#[derive(Default)]
struct HostRelease {
    calls: usize,
    asked: usize,
    releasable: usize,
}

/// Installs a `release_host` that reports to `HostRelease` (Gufo #932).
struct ReleaseHost(Arc<std::sync::Mutex<HostRelease>>);

impl Hooks for ReleaseHost {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut component_fixture::FakeResources,
        _ledger: &gufo_cache::ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        let state = self.0.clone();
        resources.release_host = Some(Arc::new(move |bytes| {
            let mut state = lock(&state);
            state.calls += 1;
            state.asked = bytes;
            std::mem::take(&mut state.releasable)
        }));
        Ok(())
    }
}

/// Host pressure from other processes (Gufo #932): the idle pool gives
/// RAM-cache memory back only when the host is short of its reserve; it
/// evicts checkpoints only while what it can release does not cover the
/// shortfall, and stops when nothing is left to evict
/// (`HostPressureReleasesRamCache`).
#[test]
fn host_pressure_releases_ram_cache() {
    use gufo_core::text::HostMemorySample;
    use std::sync::atomic::AtomicU64;
    const GIB: u64 = 1 << 30;
    let prompt = iota(4000, 10);
    let mut branch = prompt.clone();
    branch[3000] = 999;
    let release = Arc::new(std::sync::Mutex::new(HostRelease::default()));
    let runner = Arc::new(FakeRunner {
        max_in_pass_tail: usize::MAX,
        hooks: Box::new(ReleaseHost(release.clone())),
        ..in_pass_runner(1)
    });
    let pool = pool(&runner, 2);
    let available = Arc::new(AtomicU64::new(64 * GIB));
    {
        let available = available.clone();
        pool.set_host_sampler(Arc::new(move || HostMemorySample {
            available: available.load(Ordering::SeqCst),
            ..HostMemorySample::default()
        }));
    }
    let mut seed = request(&pool, &prompt, options(true, 3990));
    prefill(&mut seed);
    generate(&mut seed);
    seed.commit().expect("commit");
    let cached = || {
        let mut lease = request(&pool, &branch, options(true, 3990));
        let tokens = lease.cached_prompt_tokens();
        lease.invalidate();
        tokens
    };
    assert_eq!(cached(), 2048);

    // Above the reserve: nothing is asked.
    pool.idle();
    assert_eq!(lock(&release).calls, 0);
    // 1 GiB short, and the provider can release that plus the relief at
    // once: no checkpoint goes.
    available.store(3 * GIB, Ordering::SeqCst);
    lock(&release).releasable = 3 << 30;
    pool.idle();
    {
        let release = lock(&release);
        assert!(
            release.calls == 1
                && release.asked
                    == (1 << 30) + ComponentTextCache::<FakeRunner>::HOST_PRESSURE_RELIEF_BYTES,
            "{} calls, {} bytes asked",
            release.calls,
            release.asked
        );
    }
    assert_eq!(cached(), 2048);
    // Nothing releasable: checkpoints are evicted one at a time, asking
    // again after each, until none is left.
    lock(&release).calls = 0;
    pool.idle();
    assert!(lock(&release).calls >= 2);
    assert_eq!(cached(), 0);
    // Pressure persists with nothing left: one more ask per idle tick, no
    // eviction to make.
    lock(&release).calls = 0;
    pool.idle();
    assert_eq!(lock(&release).calls, 1);
}

/// The retention purpose the cache admitted a checkpoint of `tokens` with,
/// from its log lines.
fn admitted_purpose(logs: &str, tokens: usize) -> Option<u8> {
    let admitted = format!(
        "event=retention action={} ",
        gufo_cache::retention::RetentionAction::Admitted as u8
    );
    let at = format!(" tokens={tokens} purpose=");
    logs.lines().filter(|line| line.contains(&admitted)).find_map(|line| {
        let rest = &line[line.find(&at)? + at.len()..];
        rest.split_whitespace().next()?.parse().ok()
    })
}

#[test]
fn prompt_target_before_grid_keeps_its_purpose() {
    // A prompt target captured in a pass before a grid checkpoint of the
    // same pass is admitted as a continuation boundary, not as the grid
    // checkpoint whose reservation the lease held last.
    let prompt = iota(4000, 10);
    let runner = Arc::new(FakeRunner { max_in_pass_tail: usize::MAX, ..in_pass_runner(1) });
    let logs = capture_logs(|| {
        let pool = pool(&runner, 1);
        let mut seed = request(&pool, &prompt, options(true, 2000));
        seed.prefill(16384).expect("prefill");
        assert!(seed.prefill_complete());
        assert_eq!(runner.pass_ends(), [4000]);
        let points = in_pass_points(&runner);
        assert!(points.contains(&2000) && points.contains(&2048), "{points:?}");
        generate(&mut seed);
        seed.commit().expect("commit");
    });
    use gufo_cache::retention::RetentionPurpose;
    assert_eq!(admitted_purpose(&logs, 2000), Some(RetentionPurpose::Continuation as u8));
    assert_eq!(admitted_purpose(&logs, 2048), Some(RetentionPurpose::History as u8));
}

#[test]
fn prefill_lookahead_reaches_the_next_frontier() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let prompt = iota(4000, 10);
    let mut request = request(&pool, &prompt, options(true, 0));
    while !request.prefill(1024).expect("prefill").decode_ready {}
    let steps = lock(&runner.steps).clone();
    // A grid checkpoint splits the prompt; every step looks ahead exactly
    // to the frontier after its own.
    assert!(steps[0].frontier < prompt.len());
    for (i, step) in steps.iter().enumerate() {
        let next = steps[i + 1..]
            .iter()
            .map(|later| later.frontier)
            .find(|&frontier| frontier > step.frontier)
            .unwrap_or(prompt.len());
        let expected = if step.frontier == prompt.len() { step.frontier } else { next };
        assert_eq!(step.lookahead_end, expected, "step {i}: {steps:?}");
    }
    request.invalidate();
}

#[test]
fn prefill_steps_see_the_whole_prompt_end() {
    let runner = Arc::new(FakeRunner::default());
    let pool = pool(&runner, 1);
    let prompt = iota(4000, 10);
    let mut request = request(&pool, &prompt, options(true, 0));
    while !request.prefill(1024).expect("prefill").decode_ready {}
    request.invalidate();
    let steps = lock(&runner.steps).clone();
    // A step ending at a cache boundary still sees the whole prompt's end.
    assert!(steps[0].frontier < prompt.len());
    assert!(steps.iter().all(|step| step.prompt_end == prompt.len()));

    let through = Arc::new(in_pass_runner(1));
    let through_pool = self::pool(&through, 1);
    let short = iota(40, 10);
    let mut request = self::request(&through_pool, &short, options(true, 35));
    assert!(request.prefill(64).expect("prefill").decode_ready);
    assert_eq!(through.through_calls.load(Ordering::Relaxed), 1);
    let ends: Vec<usize> = lock(&through.steps).iter().map(|s| s.prompt_end).collect();
    assert_eq!(ends, [short.len()]);
    request.invalidate();
}

/// Records where steps left a decode frontier; only those select a next
/// token.
#[derive(Default)]
struct FrontierHooks {
    ready: Mutex<Vec<usize>>,
}

impl Hooks for FrontierHooks {
    fn prefill(
        &self,
        runner: &FakeRunner,
        state: &mut FakeSlot,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> Option<gufo_core::text::Result<TextPrefillStep>> {
        let step = runner.default_prefill(state, prompt, offset, budget);
        if step.as_ref().is_ok_and(|step| step.decode_ready) {
            lock(&self.ready).push(runner.position(state));
        }
        Some(step)
    }

    fn has_decode_frontier(&self, runner: &FakeRunner, state: &FakeSlot) -> Option<bool> {
        Some(lock(&self.ready).contains(&runner.position(state)))
    }
}

#[test]
fn partial_frontier_does_not_serve_an_equal_prompt() {
    // A prefill cancelled between steps keeps a frontier with no next
    // token. A prompt ending exactly there must recompute its tail instead
    // of decoding from a placeholder, whether the frontier is live or
    // restored.
    for replace_slot in [false, true] {
        let runner = Arc::new(FakeRunner {
            partial: true,
            ..FakeRunner::with_hooks(FrontierHooks::default())
        });
        let pool = pool(&runner, 1);
        let prompt = iota(40, 10);
        let mut cancellable = options(true, 0);
        cancellable.is_cancelled = Some(Arc::new(|| false));
        let mut request = request(&pool, &prompt, cancellable);
        assert_eq!(request.prefill(16).expect("prefill").consumed_tokens, 16);
        request.cancel();
        if replace_slot {
            let mut unrelated = prompt.clone();
            unrelated[0] = 999;
            let mut other = self::request(&pool, &unrelated, options(true, 0));
            prefill(&mut other);
            other.commit().expect("commit");
        }
        let equal = &prompt[..16];
        let mut resend = self::request(&pool, equal, options(true, 0));
        assert!(resend.cached_prompt_tokens() < equal.len());
        prefill(&mut resend);
        generate(&mut resend);
        resend.invalidate();
    }
}

/// A runner that rolls back a cancelled step (`prefill_rollback`): every
/// step after the first is interrupted, cancelling the request when
/// `cancel`.
struct InterruptedHooks {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    rollback: bool,
    cancel: bool,
}

impl Hooks for InterruptedHooks {
    fn descriptor(
        &self,
        _runner: &FakeRunner,
        mut base: gufo_core::text::TextRunnerDescriptor,
    ) -> gufo_core::text::TextRunnerDescriptor {
        base.capabilities.partial_prefill_retention = true;
        base.capabilities.prefill_rollback = self.rollback;
        base
    }

    fn begin_prefill(
        &self,
        _runner: &FakeRunner,
        _state: &mut FakeSlot,
        pass: &TextPrefillPass<'_>,
    ) -> Option<gufo_core::text::Result<TextPrefillProgress>> {
        if pass.offset == 0 {
            return None;
        }
        self.cancelled.store(self.cancel, Ordering::Relaxed);
        Some(Ok(TextPrefillProgress::Interrupted))
    }
}

#[test]
fn interrupted_prefill_retains_only_its_entry_frontier() {
    // Only a cancelled step the runner rolled back to its start keeps the
    // entry frontier; a rollback the runner does not declare, or one
    // without cancellation, fails the request and is never a cache hit. (A
    // rolled-back step that consumed tokens cannot be expressed.)
    for (rollback, cancel) in [(true, true), (false, true), (true, false)] {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Arc::new(FakeRunner::with_hooks(InterruptedHooks {
            cancelled: cancelled.clone(),
            rollback,
            cancel,
        }));
        let pool = pool(&runner, 1);
        let mut options = options(true, 5);
        let check = cancelled.clone();
        options.is_cancelled = Some(Arc::new(move || check.load(Ordering::Relaxed)));
        let mut request = request(&pool, &[1, 2, 3, 4, 5, 6], options);
        assert_eq!(
            request.prefill(4).expect("prefill").consumed_tokens,
            4,
            "a completed step precedes the interrupted pass"
        );
        let error = request.prefill(2).expect_err("interrupted");
        let valid = rollback && cancel;
        assert_eq!(
            error.message(),
            if valid { "generation cancelled" } else { "invalid interrupted prefill frontier" }
        );
        request.cancel();
        cancelled.store(false, Ordering::Relaxed);
        let mut resumed = self::request(&pool, &[1, 2, 3, 4, 5, 6, 7], self::options(true, 0));
        assert_eq!(
            resumed.cached_prompt_tokens(),
            if valid { 4 } else { 0 },
            "invalid interrupted state must never become a cache hit"
        );
        resumed.invalidate();
    }
}

/// Cancels the second step, or an in-pass step after its first boundary,
/// once (the C++ test's `CancelAfterTarget`).
struct CancelAfterTarget {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    armed: std::sync::atomic::AtomicBool,
    /// The tokens an armed in-pass step consumed up to its first boundary.
    head: Mutex<Option<usize>>,
}

impl Hooks for CancelAfterTarget {
    fn descriptor(
        &self,
        _runner: &FakeRunner,
        mut base: gufo_core::text::TextRunnerDescriptor,
    ) -> gufo_core::text::TextRunnerDescriptor {
        base.capabilities.partial_prefill_retention = true;
        base.capabilities.prefill_rollback = true;
        base
    }

    fn begin_prefill(
        &self,
        runner: &FakeRunner,
        state: &mut FakeSlot,
        pass: &TextPrefillPass<'_>,
    ) -> Option<gufo_core::text::Result<TextPrefillProgress>> {
        if !self.armed.load(Ordering::Relaxed) {
            return None;
        }
        let Some(&boundary) = pass.boundaries.first() else {
            if pass.offset == 0 {
                return None;
            }
            self.armed.store(false, Ordering::Relaxed);
            self.cancelled.store(true, Ordering::Relaxed);
            return Some(Ok(TextPrefillProgress::Interrupted));
        };
        let head = &pass.prompt[pass.offset..boundary];
        if let Err(error) = runner.adapter().append(state, head, head) {
            return Some(Err(error.into()));
        }
        *lock(&self.head) = Some(boundary - pass.offset);
        Some(Ok(TextPrefillProgress::Boundary(0)))
    }

    /// The pass after the boundary is cancelled; the one before it stays.
    fn resume_prefill(
        &self,
        _runner: &FakeRunner,
        _state: &mut FakeSlot,
    ) -> Option<gufo_core::text::Result<TextPrefillProgress>> {
        let consumed_tokens = lock(&self.head).take()?;
        self.armed.store(false, Ordering::Relaxed);
        self.cancelled.store(true, Ordering::Relaxed);
        Some(Ok(TextPrefillProgress::Done(TextPrefillStep {
            consumed_tokens,
            decode_ready: false,
        })))
    }
}

#[test]
fn in_pass_prompt_target_survives_a_cancelled_later_pass() {
    // A runner whose later pass is cancelled returns the passes before it,
    // as their separate steps would have (Qwen27). A step that then stops
    // at an in-pass prompt target keeps that capture, as a step ending
    // there does. Without in-pass checkpoints the step ends at the target
    // instead.
    let prompt = iota(40, 10);
    let mut branch = prompt.clone();
    *branch.last_mut().unwrap() = 999;
    let mut unrelated = prompt.clone();
    unrelated[0] = 777;
    for in_pass in [false, true] {
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Arc::new(FakeRunner {
            in_pass,
            ..FakeRunner::with_hooks(CancelAfterTarget {
                cancelled: cancelled.clone(),
                armed: std::sync::atomic::AtomicBool::new(true),
                head: Mutex::new(None),
            })
        });
        let pool = pool(&runner, 1);
        {
            let mut options = options(true, 35);
            let check = cancelled.clone();
            options.is_cancelled = Some(Arc::new(move || check.load(Ordering::Relaxed)));
            let mut request = request(&pool, &prompt, options);
            assert_eq!(
                request.prefill(64).expect("prefill").consumed_tokens,
                35,
                "the step keeps the passes before the cancelled one"
            );
            let error = request.prefill(64).expect_err("cancelled");
            assert_eq!(error.message(), "generation cancelled");
            request.cancel();
        }
        cancelled.store(false, Ordering::Relaxed);
        // Replace the execution slot so only immutable checkpoints can serve.
        let mut replacement = request(&pool, &unrelated, options(true, 0));
        prefill(&mut replacement);
        replacement.commit().expect("commit");
        let mut resend = request(&pool, &branch, options(true, 35));
        assert_eq!(
            resend.cached_prompt_tokens(),
            35,
            "in_pass {in_pass}: a cancelled step keeps the prompt target it stopped at"
        );
        resend.invalidate();
    }
}

#[test]
fn request_reports_the_ngram_rows_it_gathered() {
    // The pool reports the rows a request's state gathered while it ran,
    // not those of earlier requests on the same state.
    /// One row per prefilled token, cumulative over the runner's one state.
    #[derive(Default)]
    struct NgramHooks(AtomicUsize);
    impl Hooks for NgramHooks {
        fn prefill(
            &self,
            runner: &FakeRunner,
            state: &mut FakeSlot,
            prompt: &[Token],
            offset: usize,
            budget: usize,
        ) -> Option<gufo_core::text::Result<TextPrefillStep>> {
            let step = runner.default_prefill(state, prompt, offset, budget);
            if let Ok(step) = &step {
                self.0.fetch_add(step.consumed_tokens, Ordering::Relaxed);
            }
            Some(step)
        }

        fn ngram_rows(&self, _state: &FakeSlot) -> Option<gufo_core::text::TextRunnerNgramRows> {
            let rows = self.0.load(Ordering::Relaxed) as u64;
            let dedup_rows = rows.min(1);
            Some(gufo_core::text::TextRunnerNgramRows {
                rows,
                dedup_rows,
                cache_hits: rows / 2,
                disk_reads: rows - rows / 2 - dedup_rows,
            })
        }
    }
    let runner = Arc::new(FakeRunner::with_hooks(NgramHooks::default()));
    let pool = pool(&runner, 1);
    let mut prompt = iota(12, 10);
    let mut first = request(&pool, &prompt, options(true, 0));
    prefill(&mut first);
    prompt.push(generate(&mut first));
    let metrics = first.commit().expect("commit");
    assert_eq!((metrics.ngram_rows.rows, metrics.ngram_rows.dedup_rows), (12, 1));
    prompt.extend(iota(8, 500));
    let mut second = request(&pool, &prompt, options(true, 0));
    assert_eq!(second.cached_prompt_tokens(), 13);
    prefill(&mut second);
    generate(&mut second);
    let metrics = second.commit().expect("commit");
    assert_eq!(metrics.ngram_rows.rows, 8);
    assert_eq!(metrics.ngram_rows.dedup_rows, 0);
}

/// A provider that shares row storage instead of copying it (Gufo #1308):
/// the shared rows are host copies by memory, as the park is for device
/// pages, and a reader on the host must copy them through a stream.
#[derive(Default)]
struct SharingRows {
    storage: Arc<Mutex<Vec<Arc<dyn gufo_cache::Memory>>>>,
    observed: Arc<AtomicUsize>,
}

impl Hooks for SharingRows {
    fn resources(
        &self,
        runner: &FakeRunner,
        resources: &mut FakeResources,
        ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        runner.adapter().set_shared_restore(true);
        let (ledger, storage) = (ledger.clone(), self.storage.clone());
        resources.share =
            Some(Arc::new(move |request: &PayloadRequest, view: &Region| -> Option<Payload> {
                let rows = gufo_cache::HostMemory::region(view.len());
                rows.copy_from(&view.to_vec().ok()?).ok()?;
                lock(&storage).push(rows.memory().clone());
                let mut reservation = ledger.reserve_shared(request.bytes).ok()?;
                Payload::committed(reservation.convert().ok()?, rows).ok()
            }));
        let storage = self.storage.clone();
        resources.device_only = Some(Arc::new(move |region: &Region| {
            lock(&storage).iter().any(|memory| Arc::ptr_eq(memory, region.memory()))
        }));
        let copy = resources.copy_observed_rows.clone().expect("observed-row copy");
        let observed = self.observed.clone();
        resources.copy_observed_rows = Some(Arc::new(move |source, destination, stream| {
            observed.fetch_add(1, Ordering::Relaxed);
            copy(source, destination, stream)
        }));
        Ok(())
    }
}

/// A checkpoint's rows that share their storage take no pool backing and
/// no borrow, stay valid when their slot moves on, and a restore takes them
/// in place without a load; a checkpoint shorter than one chunk restores
/// from its tails; the disk writer reads shared rows through a stream, and
/// a restart restores what it wrote (Gufo #1308
/// `SharedRowsNeedNoBackingAndRestoreInPlace`).
#[test]
fn shared_rows_need_no_backing_and_restore_in_place() {
    let runner = Arc::new(FakeRunner::with_hooks(SharingRows::default()));
    let cache = cache(&runner, 2);
    let prompt = iota(40, 10);
    let mut source = acquire(&cache, &prompt, true);
    append(&runner, &mut source, &prompt);
    let expected = hash(&runner, &source);
    assert!(publish(&mut source, &prompt) != 0);
    // Two row components of 40 four-byte rows: all shared, none borrowed,
    // and charged to the budget like copies.
    let metrics = source.metrics();
    assert_eq!(metrics.shared_payload_bytes, 320);
    assert_eq!(metrics.borrowed_capacity_bytes, 320);
    assert_eq!(metrics.ledger.bytes[ResourceCategory::BackingAssigned.index()], 0);
    assert_eq!(metrics.ledger.bytes[ResourceCategory::BackingMaterialized.index()], 320);
    // The slot moves on at once: nothing to preserve, the checkpoint intact.
    append(&runner, &mut source, &[999]);
    assert_eq!(source.metrics().spill.foreground_bytes, 0);
    // A second session restores it: every chunk is taken in place.
    let peer = acquire(&cache, &prompt, true);
    assert_eq!(peer.cached_tokens(), prompt.len());
    assert_eq!(hash(&runner, &peer), expected);
    assert_eq!(runner.adapter().taken_rows(), 80);
    assert_eq!(runner.adapter().loaded_rows(), 0);
    let metrics = peer.metrics();
    assert_eq!(metrics.restored_bytes, 320 + 32);
    assert_eq!(metrics.remapped_bytes, 320);
    drop((source, peer));
    // A checkpoint shorter than one chunk has no rows to take in place: its
    // restore loads everything from the tails, and is still a restore.
    {
        let short_runner = Arc::new(FakeRunner::with_hooks(SharingRows::default()));
        let small = self::cache(&short_runner, 2);
        let few = iota(3, 10);
        let mut first = acquire(&small, &few, true);
        append(&short_runner, &mut first, &few);
        assert!(publish(&mut first, &few) != 0);
        assert_eq!(first.metrics().shared_payload_bytes, 0);
        let second = acquire(&small, &few, true);
        assert_eq!(second.cached_tokens(), few.len());
        assert_eq!(short_runner.adapter().taken_rows(), 0);
    }
    // The disk writer reads shared rows through a stream, never the
    // address: a device page has no host view. A restart restores what it
    // wrote.
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = TextRunnerDiskCacheOptions {
        directory: temp.path().to_path_buf(),
        capacity_bytes: 1 << 30,
        min_checkpoint_step_tokens: 1,
        ..TextRunnerDiskCacheOptions::default()
    };
    let sharing = SharingRows::default();
    let observed = sharing.observed.clone();
    let disk_runner = Arc::new(FakeRunner::with_hooks(sharing));
    let stable = prompt.len() - 4;
    let token;
    {
        let pool = disk_pool(&disk_runner, 1, &disk);
        let mut first = request(&pool, &prompt, options(true, stable));
        prefill(&mut first);
        token = generate(&mut first);
        first.commit().expect("commit");
        pool.flush_disk();
    }
    assert!(observed.load(Ordering::Relaxed) > 0);
    let pool = disk_pool(&disk_runner, 1, &disk);
    let mut again = request(&pool, &prompt, options(true, stable));
    assert!(again.cache_disk_hit() && again.cached_prompt_tokens() != 0);
    prefill(&mut again);
    assert_eq!(generate(&mut again), token);
    again.invalidate();
}

// Text adapter selections' prompt-cache partitions (Gufo #1536, the LoRA
// cases of `component_text_cache_test.cpp`).

use gufo_cache::Adapter as _;
use gufo_serve::selection_partitions::SelectionPartitions;
use gufo_serve::text_lora::ResolvedLora;
use sha2::{Digest as _, Sha256};

/// A text adapter selection named by `identity`, without terms
/// (`TestSelection`).
fn selection(identity: u8) -> RequestLora {
    let snapshot = ResolvedLora {
        scales: Vec::new(),
        terms: Some(Arc::new(Vec::new())),
        identity: vec![identity],
    };
    RequestLora::new(Some(Arc::new(snapshot)), None::<&FakeContext>)
}

/// Stock inputs that carry `lora`'s input bytes: another conversation.
fn carried(lora: &RequestLora) -> Arc<FakeContext> {
    Arc::new(FakeContext { identity: lora.selection().to_vec(), ..FakeContext::default() })
}

/// A capturing lease for `prompt` in `lora`'s selection.
fn acquire_lora(
    cache: &ComponentTextCache<FakeRunner>,
    prompt: &[Token],
    context: Option<Arc<FakeContext>>,
    lora: &RequestLora,
) -> ComponentLease<FakeRunner> {
    acquire_lora_capturing(cache, prompt, context, lora, true)
}

fn acquire_lora_capturing(
    cache: &ComponentTextCache<FakeRunner>,
    prompt: &[Token],
    context: Option<Arc<FakeContext>>,
    lora: &RequestLora,
    capture: bool,
) -> ComponentLease<FakeRunner> {
    cache
        .acquire_claiming(prompt, None, context, true, 0, true, true, None, None, 0, capture, lora)
        .expect("acquire")
        .expect("not cancelled")
}

/// Stock keeps the model's identity and digest; a selection's digest is
/// the first half of the model's and half a hash of it with the selection,
/// and its disk records carry it.
#[test]
fn selection_digests_keep_stock_unchanged() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let runner = Arc::new(FakeRunner::default());
    let own = selection(1);
    {
        let cache = disk_cache(&runner, &disk);
        for (tokens, lora) in [(iota(8, 10), RequestLora::default()), (iota(8, 40), own.clone())] {
            let mut lease = acquire_lora(&cache, &tokens, None, &lora);
            append(&runner, &mut lease, &tokens);
            publish(&mut lease, &tokens);
            lease.commit(Vec::new(), None, tokens.clone()).expect("commit");
        }
        cache.flush_disk();
    }
    let identity =
        gufo_cache::device_arch::with_device_arch(runner.adapter().compatibility_identity(), "");
    let stock: [u8; 32] = Sha256::digest(&identity).into();
    let adapted = SelectionPartitions::digest_for(&stock, own.selection());
    assert_eq!(SelectionPartitions::digest_for(&stock, &[]), stock);
    assert!(adapted[..16] == stock[..16] && adapted != stock);
    assert!(SelectionPartitions::adapted(&stock, &adapted));
    assert!(!SelectionPartitions::adapted(&stock, &stock));
    assert_eq!(SelectionPartitions::digest_of(&identity, &stock, &identity), Some(stock));
    let tree = [&identity[..], &adapted[..]].concat();
    assert_eq!(SelectionPartitions::digest_of(&identity, &stock, &tree), Some(adapted));
    assert_eq!(SelectionPartitions::digest_of(&identity, &stock, &tree[1..]), None);
    let manifests = disk_entries(temp.path(), 1 << 20);
    for (first, digest) in [(10, stock), (40, adapted)] {
        assert!(
            manifests.iter().any(|m| m.tokens.first() == Some(&first) && m.compatibility == digest),
            "no record of {first} under its digest"
        );
    }
    assert!(manifests.iter().all(|m| m.compatibility == stock || m.compatibility == adapted));
}

/// Each selection looks up, restores and continues only its own frontiers
/// and checkpoints, on the same tokens as stock's; stock inputs that carry
/// a selection's input bytes are another conversation.
#[test]
fn selections_keep_their_own_frontiers() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 2);
    let stock = RequestLora::default();
    let (own, other) = (selection(1), selection(2));
    let prompt = iota(8, 10);
    let mut lease = acquire(&cache, &prompt, true);
    let stock_slot = slot_id(&lease);
    append(&runner, &mut lease, &prompt);
    lease.commit(Vec::new(), None, prompt.clone()).expect("commit");
    assert_eq!(cache.cached_prefix_tokens(&prompt, None, &stock, false), prompt.len());
    // Unregistered selections hold nothing.
    for lora in [&own, &other] {
        assert_eq!(cache.cached_prefix_tokens(&prompt, None, lora, false), 0);
        assert_eq!(cache.cached_prefix_tokens(&prompt, None, lora, true), 0);
    }
    let mut lease = acquire_lora(&cache, &prompt, None, &own);
    assert!(!lease.cache_hit());
    let own_slot = slot_id(&lease);
    assert_ne!(own_slot, stock_slot);
    append(&runner, &mut lease, &prompt);
    lease.commit(Vec::new(), None, prompt.clone()).expect("commit");
    assert_eq!(cache.cached_prefix_tokens(&prompt, None, &own, false), prompt.len());
    assert_eq!(cache.cached_prefix_tokens(&prompt, None, &other, false), 0);
    let carried = carried(&own);
    assert_eq!(cache.cached_prefix_tokens(&prompt, Some(&carried), &stock, false), 0);
    // Each continues its own live frontier.
    let mut longer = prompt.clone();
    longer.push(99);
    for (lora, slot) in [(&stock, stock_slot), (&own, own_slot)] {
        let mut lease = acquire_lora(&cache, &longer, None, lora);
        assert!(lease.cache_hit() && lease.cached_tokens() == prompt.len());
        assert_eq!(slot_id(&lease), slot);
        append(&runner, &mut lease, &longer[prompt.len()..]);
        lease.commit(Vec::new(), None, longer.clone()).expect("commit");
    }
    // Another selection and the carried inputs miss both.
    for (lora, context) in [(&other, None), (&stock, Some(carried))] {
        let mut lease = acquire_lora(&cache, &longer, context, lora);
        assert!(!lease.cache_hit());
        lease.invalidate();
    }
}

/// Selections register on demand and leave once nothing holds or retains
/// them: requests with ever new selections do not grow the cache's
/// metadata.
#[test]
fn selections_leave_once_nothing_holds_them() {
    let runner = Arc::new(FakeRunner::default());
    let cache = cache(&runner, 1);
    let used: Vec<usize> = (1..=4)
        .map(|identity| {
            acquire_lora(&cache, &[90, 91], None, &selection(identity)).invalidate();
            cache.ledger().snapshot().total_bytes
        })
        .collect();
    assert!(used[0] < used[1] && used[1] == used[2] && used[2] == used[3], "{used:?}");
}

/// A read-only turn restores only its own selection's prefix, from RAM or
/// disk, also after a restart; stock, also with inputs that carry the
/// selection's input bytes, and another selection miss
/// (`ReadOnlySelectionRestoresItsOwnPrefix`).
#[test]
fn read_only_selection_restores_its_own_prefix() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let own = selection(1);
    let carried = carried(&own);
    let prefix = iota(9, 10);
    let lora_options = |lora: &RequestLora, capture: bool, context: Option<Arc<FakeContext>>| {
        AcquireOptions { lora: lora.clone(), capture, context, ..AcquireOptions::default() }
    };
    let pool = disk_pool(&Arc::new(FakeRunner::default()), 2, &disk);
    let mut seed = request(&pool, &prefix, lora_options(&own, true, None));
    prefill(&mut seed);
    let generated = generate(&mut seed);
    assert!(seed.commit().expect("commit").disk_queued_bytes > 0);
    pool.flush_disk();
    let mut turn = prefix.clone();
    turn.push(generated + 1);
    let check = |pool: &TextRunnerPool<FakeRunner>, restart: bool| {
        for (lora, context) in [
            (RequestLora::default(), Some(carried.clone())),
            (RequestLora::default(), None),
            (selection(2), None),
        ] {
            let mut miss = request(pool, &turn, lora_options(&lora, false, context));
            assert!(!miss.cache_hit() && miss.cached_prompt_tokens() == 0);
            miss.invalidate();
        }
        let mut hit = request(pool, &turn, lora_options(&own, false, None));
        assert_eq!(hit.cached_prompt_tokens(), prefix.len());
        assert_eq!(hit.cache_disk_hit(), restart);
        prefill(&mut hit);
        generate(&mut hit);
        let committed = hit.commit().expect("commit");
        assert!(committed.snapshot_bytes == 0 && committed.disk_queued_bytes == 0);
        assert_eq!(pool.cached_prefix_tokens(&turn, None, &own), prefix.len());
    };
    check(&pool, false);
    drop(pool);
    check(&disk_pool(&Arc::new(FakeRunner::default()), 2, &disk), true);
}

/// Another selection's queued write is no pending publication of a prompt:
/// neither a selection that never registered nor stock inputs carrying its
/// input bytes see it, while its own selection does, also by checkpoint ID
/// (`QueuedWriteServesOnlyItsSelection`).
#[test]
fn queued_write_serves_only_its_selection() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let prompt = iota(5001, 10);
    let gate = Arc::new(Gate::default());
    // Over-RAM rows that the write reads in place, as in
    // `unbacked_deep_rows_survive_disk_restart`.
    let runner = Arc::new(FakeRunner {
        rows_per_chunk: 64,
        row_backing_bytes: 64 * 4,
        ..FakeRunner::with_hooks(HeldHooks(gate.clone()))
    });
    let cache = big_disk_cache(&runner, &disk);
    let (own, unseen, stock) = (selection(1), selection(2), RequestLora::default());
    let mut lease = acquire_lora(&cache, &prompt, None, &own);
    append(&runner, &mut lease, &prompt);
    assert_eq!(publish(&mut lease, &prompt), 0);
    assert!(wait_signal(&gate.reading, std::time::Duration::from_secs(5)));
    let pending = cache.pending_publication(&prompt, None, &own, 0).expect("pending");
    assert!(pending.pending_tokens == prompt.len() && pending.gain() == prompt.len());
    assert!(cache.pending_publication(&prompt, None, &own, pending.checkpoint_id).is_some());
    assert!(cache.pending_publication(&prompt, None, &unseen, 0).is_none());
    assert!(cache.pending_publication(&prompt, None, &stock, 0).is_none());
    let carried = carried(&own);
    assert!(cache.pending_publication(&prompt, Some(&carried), &stock, 0).is_none());
    assert!(
        cache.pending_publication(&prompt, Some(&carried), &stock, pending.checkpoint_id).is_none()
    );
    signal(&gate.release);
    lease.commit(prompt.clone(), None, prompt.clone()).expect("commit");
    cache.flush_disk();
    assert!(cache.pending_publication(&prompt, None, &own, pending.checkpoint_id).is_none());
}

/// A write whose selection's partition was pruned while it was queued joins
/// it again when it publishes, so the selection restores it without a
/// restart (the accepted path of `UnjoinedWriteStaysUntracked`).
#[test]
fn queued_write_rejoins_its_pruned_partition() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let gate = Arc::new(Gate::default());
    let runner = Arc::new(FakeRunner::with_hooks(HeldHooks(gate.clone())));
    let cache = ComponentTextCache::new(runner.clone(), 2, 1 << 22, Some(&disk), false, 0, false)
        .expect("cache");
    let own = selection(1);
    let publish_with = |tokens: &[Token], lora: &RequestLora| {
        let mut lease = acquire_lora(&cache, tokens, None, lora);
        append(&runner, &mut lease, tokens);
        publish(&mut lease, tokens);
        lease.commit(Vec::new(), None, tokens.to_vec()).expect("commit");
    };
    // The stock write holds the writer, reading its slot in place; the
    // adapted one, shorter than a chunk, reads only staged copies and queues
    // behind it. Stock then takes the adapted slot, so the next selection
    // prunes the adapted one's partition.
    publish_with(&iota(8, 10), &RequestLora::default());
    assert!(wait_signal(&gate.reading, std::time::Duration::from_secs(5)));
    let adapted = [20, 21, 22];
    publish_with(&adapted, &own);
    acquire(&cache, &[90], true).invalidate();
    acquire_lora(&cache, &[91], None, &selection(2)).invalidate();
    assert_eq!(cache.cached_prefix_tokens(&adapted, None, &own, false), 0);
    signal(&gate.release);
    cache.flush_disk();
    let mut lease = acquire_lora_capturing(&cache, &adapted, None, &own, false);
    assert!(lease.restored_from_disk() && lease.cached_tokens() == adapted.len());
    lease.invalidate();
}

/// Gufo #1536's cases of `RetokenizedAnswerContinuesTheLiveFrontier`: a
/// replayed answer aligns only to frontiers its own adapter selection ran,
/// live, retained or on disk.
#[test]
fn retokenized_answer_keeps_its_selection() {
    let runner = Arc::new(FakeRunner::with_hooks(TextHooks));
    let fresh = |sessions: usize| cache(&runner, sessions);
    let off =
        || ComponentTextCache::new(runner.clone(), 2, 0, None, false, 0, false).expect("cache");
    // Commits `frontier`, whose reply the model generated from `reply` on.
    let commit = |cache: &ComponentTextCache<FakeRunner>,
                  frontier: &[Token],
                  reply: usize,
                  lora: &RequestLora| {
        let mut lease = acquire_lora(cache, &frontier[..reply], None, lora);
        lease.prepare_prefill(reply);
        append(&runner, &mut lease, frontier);
        lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
    };
    // Another conversation takes the only slot: the frontier is retained.
    let peer =
        |cache: &ComponentTextCache<FakeRunner>| acquire(cache, &[90, 91], true).invalidate();
    let align = |cache: &ComponentTextCache<FakeRunner>,
                 prompt: &mut Vec<Token>,
                 trimmed: bool,
                 lora: &RequestLora| {
        let mut stable = 0;
        cache.align_to_live_frontier(
            prompt,
            &mut None,
            &mut stable,
            4096,
            trimmed,
            lora.selection(),
        )
    };
    let stock = RequestLora::default();
    let (active, half) = (selection(1), selection(2));
    let frontier = [1, 2, 20, 21, 50];
    let replay = [1, 2, 22, 50, 6];
    let aligned = vec![1, 2, 20, 21, 50, 6];
    for retained in [false, true] {
        // A selection keeps the rewrite for frontiers it ran, live or
        // retained. Stock and another selection ran other states, and the
        // selection does not continue a stock frontier.
        {
            let cache = fresh(1);
            commit(&cache, &frontier, 2, &stock);
            assert!(!align(&cache, &mut replay.to_vec(), false, &active));
        }
        let cache = fresh(1);
        commit(&cache, &frontier, 2, &active);
        if retained {
            peer(&cache);
        }
        for other in [&stock, &half] {
            assert!(!align(&cache, &mut replay.to_vec(), false, other));
        }
        let mut prompt = replay.to_vec();
        assert!(align(&cache, &mut prompt, false, &active));
        assert_eq!(prompt, aligned);
        let mut resumed = acquire_lora(&cache, &prompt, None, &active);
        assert_eq!(resumed.cached_tokens(), frontier.len());
        resumed.invalidate();
    }
    for adapted in [false, true] {
        let (own, other) = if adapted { (&active, &stock) } else { (&stock, &active) };
        // A prompt ignores another selection's frontiers. One beginning with
        // the rendered tokens does not cover it: the replay keeps its own
        // selection's frontier, whose newer one keeps the retry.
        for foreign in [false, true] {
            let cache = off();
            commit(&cache, &frontier, 2, own);
            commit(&cache, &[1, 2, 22, 50, 6, 7], 5, if foreign { other } else { own });
            let mut prompt = replay.to_vec();
            assert_eq!(align(&cache, &mut prompt, false, own), foreign);
            assert_eq!(prompt, if foreign { aligned.clone() } else { replay.to_vec() });
        }
        // The same with one slot: the covering frontier, as long as the
        // prompt or longer, is retained once the replay's own frontier
        // commits, and that one too once a peer takes the slot. Another
        // selection's checkpoint leaves the replay to its own frontier.
        for foreign in [false, true] {
            for longer in [false, true] {
                for retained in [false, true] {
                    let cache = fresh(1);
                    let mut covering = replay.to_vec();
                    if longer {
                        covering.push(7);
                    }
                    commit(
                        &cache,
                        &covering,
                        covering.len() - 1,
                        if foreign { other } else { own },
                    );
                    commit(&cache, &frontier, 2, own);
                    if retained {
                        peer(&cache);
                    }
                    let mut prompt = replay.to_vec();
                    assert_eq!(align(&cache, &mut prompt, false, own), foreign);
                    if !foreign {
                        assert_eq!(prompt, replay);
                        continue;
                    }
                    assert_eq!(prompt, aligned);
                    let mut resumed = acquire_lora(&cache, &prompt, None, own);
                    assert_eq!(resumed.cached_tokens(), frontier.len());
                    resumed.invalidate();
                }
            }
        }
        // A retained checkpoint borrows reply edges only from a live
        // frontier of its selection. The whitespace before <|im_end|> was
        // the user's (the reply is <|im_end|> alone), so removing it is an
        // edit; the other selection's frontier on the same tokens replied
        // from its start.
        let cache = fresh(1);
        let trimmed_frontier = [1, 40, 42, 50];
        let edited = [1, 40, 50, 6];
        commit(&cache, &trimmed_frontier, 3, own);
        peer(&cache);
        let mut prompt = edited.to_vec();
        assert!(!align(&cache, &mut prompt, true, own));
        commit(&cache, &trimmed_frontier, 1, other);
        assert!(!align(&cache, &mut prompt, true, own));
        assert_eq!(prompt, edited);
        assert!(align(&cache, &mut prompt, true, other));
        assert_eq!(prompt, [1, 40, 42, 50, 6]);
    }
    // Durable frontiers keep their selection across a restart: another
    // selection's checkpoint covering the replay, as long as it or longer,
    // leaves it to its own selection's frontier, and the replay's own
    // covering one keeps it. A selection's recovered checkpoints serve its
    // first request after the restart.
    for adapted in [false, true] {
        let (own, other) = if adapted { (&active, &stock) } else { (&stock, &active) };
        for foreign in [false, true] {
            for longer in [false, true] {
                let temp = tempfile::tempdir().expect("temporary directory");
                let disk = disk_options(temp.path(), 0, 2048);
                let durable = || {
                    ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(&disk), false, 0, true)
                        .expect("cache")
                };
                {
                    let cache = durable();
                    let mut covering = replay.to_vec();
                    if longer {
                        covering.push(7);
                    }
                    commit(
                        &cache,
                        &covering,
                        covering.len() - 1,
                        if foreign { other } else { own },
                    );
                    commit(&cache, &frontier, 2, own);
                    peer(&cache);
                }
                let cache = durable();
                let mut prompt = replay.to_vec();
                assert_eq!(align(&cache, &mut prompt, false, own), foreign);
                if !foreign {
                    assert_eq!(prompt, replay);
                    continue;
                }
                assert_eq!(prompt, aligned);
                let mut resumed = acquire_lora(&cache, &prompt, None, own);
                assert!(resumed.restored_from_disk());
                assert_eq!(resumed.cached_tokens(), frontier.len());
                resumed.invalidate();
            }
        }
    }
}

/// Gufo #1536's cases of `RetokenizedAnswerMovesLaterImages`: an adapted
/// prompt with image positions keeps its rendered tokens, and a stock image
/// replay ignores an adapted frontier that ran its image and covers it.
#[test]
fn retokenized_images_keep_their_selection() {
    let runner = Arc::new(FakeRunner::with_hooks(TextHooks));
    // Commits `frontier`, whose reply the model generated from `reply` on.
    let commit = |cache: &ComponentTextCache<FakeRunner>,
                  frontier: &[Token],
                  reply: usize,
                  context: Option<Arc<FakeContext>>,
                  lora: &RequestLora| {
        let mut lease = acquire_lora(cache, &frontier[..reply], context, lora);
        lease.prepare_prefill(reply);
        append(&runner, &mut lease, frontier);
        lease.commit(Vec::new(), None, frontier.to_vec()).expect("commit");
    };
    let stock = RequestLora::default();
    // An adapter selection's identity covers the whole prompt, whose images
    // would move under it, so such a prompt keeps its rendered tokens.
    {
        let cache =
            ComponentTextCache::new(runner.clone(), 1, 0, None, false, 0, false).expect("cache");
        commit(&cache, &[1, 2, 20, 21, 50], 2, None, &stock);
        let rendered = vec![1, 2, 22, 50, 6, 60, 60, 7];
        let mut prompt = rendered.clone();
        let mut context = images(&[(5, 2, 9)], true);
        let mut stable = 0;
        assert!(!cache.align_to_live_frontier(
            &mut prompt,
            &mut context,
            &mut stable,
            4096,
            true,
            &[1]
        ));
        assert_eq!(prompt, rendered);
    }
    // A stock image replay ignores an adapted frontier, live or retained,
    // that ran its image and covers it, and aligns to the stock text
    // frontier. A stock frontier covering it keeps the retry.
    for retained in [false, true] {
        for foreign in [false, true] {
            let cache = ComponentTextCache::new(
                runner.clone(),
                if retained { 1 } else { 2 },
                if retained { 1 << 22 } else { 0 },
                None,
                false,
                0,
                retained,
            )
            .expect("cache");
            let rendered = vec![1, 2, 22, 50, 6, 60, 60, 7];
            let image = images(&[(5, 2, 9)], true);
            let lora = if foreign {
                let snapshot = ResolvedLora {
                    scales: Vec::new(),
                    terms: Some(Arc::new(Vec::new())),
                    identity: vec![21],
                };
                RequestLora::new(Some(Arc::new(snapshot)), image.as_deref())
            } else {
                RequestLora::default()
            };
            let mut frontier = rendered.clone();
            frontier.push(8);
            commit(&cache, &frontier, rendered.len(), image.clone(), &lora);
            commit(&cache, &[1, 2, 20, 21, 50], 2, None, &stock);
            let mut prompt = rendered.clone();
            let mut context = image.clone();
            let mut stable = 0;
            assert_eq!(
                cache.align_to_live_frontier(
                    &mut prompt,
                    &mut context,
                    &mut stable,
                    4096,
                    true,
                    &[]
                ),
                foreign
            );
            if !foreign {
                assert_eq!(prompt, rendered);
                continue;
            }
            assert_eq!(prompt, [1, 2, 20, 21, 50, 6, 60, 60, 7]);
            let mut resumed = acquire_with(&cache, &prompt, context);
            assert_eq!(resumed.cached_tokens(), 5);
            resumed.invalidate();
        }
    }
}

/// An adapted prompt's image boundary keys its prefix as a stock one's
/// does: a text-only turn's frontier serves the image prompt's text prefix,
/// and after a restart the selection restores the whole image prompt from
/// disk while other image bytes restore only the text prefix and another
/// selection nothing (`LoraRestoreUsesEveryImageBoundary`).
#[test]
fn lora_restore_uses_every_image_boundary() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk_options(temp.path(), 0, 1);
    let snapshot = |identity: u8| {
        Some(Arc::new(ResolvedLora {
            scales: Vec::new(),
            terms: Some(Arc::new(Vec::new())),
            identity: vec![identity],
        }))
    };
    let text = iota(32, 10);
    let mut image = text.clone();
    image.extend([100; 8]);
    let pictured = |pixels: u8| {
        Arc::new(FakeContext {
            identity: vec![pixels, 11],
            prefixes: vec![ContinuationInputPrefix {
                token_count: text.len(),
                identity: Vec::new(),
            }],
            ..FakeContext::default()
        })
    };
    let context = pictured(7);
    let adapted = |identity: u8, context: Option<&Arc<FakeContext>>| AcquireOptions {
        context: context.cloned(),
        lora: RequestLora::new(snapshot(identity), context.map(Arc::as_ref)),
        ..AcquireOptions::default()
    };
    {
        let pool = disk_pool(&Arc::new(FakeRunner::default()), 1, &disk);
        let mut first = request(&pool, &text, adapted(1, None));
        assert!(!first.cache_hit());
        prefill(&mut first);
        assert!(first.commit().expect("commit").disk_queued_bytes > 0);
        let mut next = request(&pool, &image, adapted(1, Some(&context)));
        assert_eq!(next.cached_prompt_tokens(), text.len());
        prefill(&mut next);
        assert!(next.commit().expect("commit").disk_queued_bytes > 0);
        pool.flush_disk();
    }
    let pool = disk_pool(&Arc::new(FakeRunner::default()), 1, &disk);
    let mut miss = request(&pool, &image, adapted(2, Some(&context)));
    assert!(!miss.cache_hit() && miss.cached_prompt_tokens() == 0);
    miss.invalidate();
    let mut restored = request(&pool, &image, adapted(1, Some(&context)));
    assert!(restored.cache_disk_hit() && restored.cached_prompt_tokens() == image.len());
    restored.invalidate();
    let mut prefix = request(&pool, &image, adapted(1, Some(&pictured(8))));
    assert!(prefix.cache_hit() && prefix.cached_prompt_tokens() == text.len());
    prefix.invalidate();
}
