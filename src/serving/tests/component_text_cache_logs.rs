//! The cases of `tests/cli/component_text_cache_test.cpp` that read what
//! every thread logs, the persistence worker's and frontier captures' lines
//! included. They run one at a time, in a process of their own, so the log
//! holds only the running test's lines.

mod component_fixture;
mod fake_cache;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gufo_cache::disk::DiskStore;
use gufo_cache::{Completion, CostEstimate, Region, ResourceLedger, ResourceLimits, Stream};
use gufo_core::text::{CancellationCheck, TextModelRunner, TextRunnerDescriptor, Token};
use gufo_serve::component_text_cache::{
    ComponentLease, ComponentTextCache, DiskMetadataTesting, PersistenceYieldTesting,
    WriteWaitTesting,
};
use gufo_serve::continuation_types::SnapshotPurpose;
use gufo_serve::pool::{
    AcquireOptions, PoolRequest, TextRunnerDiskCacheOptions, TextRunnerPool,
    TextRunnerRamCacheOptions,
};
use gufo_serve::text_lora::{RequestLora, ResolvedLora};

use component_fixture::{FakeContext, FakeResources, FakeRunner, Hooks, lock};

/// One test at a time: each replaces the process's log sink.
static SERIAL: Mutex<()> = Mutex::new(());

/// Runs `body` with every line any thread logs captured, and handed to
/// `watch` as it is logged (`CaptureCacheLog` with its `WatchedLog`).
/// `watch` runs under the logger's lock, so it must not log.
fn capture_cache_log(body: impl FnOnce(), watch: impl Fn(&str) + Send + Sync + 'static) -> String {
    let _serial = lock(&SERIAL);
    let lines = Arc::new(Mutex::new(String::new()));
    let sink = lines.clone();
    gufo_serve::logging::intercept_all(
        move |line| {
            watch(line);
            let mut lines = lock(&sink);
            lines.push_str(line);
            lines.push('\n');
        },
        body,
    );
    std::mem::take(&mut *lock(&lines))
}

/// The log lines that contain `needle`.
fn log_lines(log: &str, needle: &str) -> Vec<String> {
    log.lines().filter(|line| line.contains(needle)).map(str::to_owned).collect()
}

/// The number that follows `key` in `line`.
fn field(line: &str, key: &str) -> usize {
    let at = line.find(key).unwrap_or_else(|| panic!("{key} in {line}")) + key.len();
    let digits: String = line[at..].chars().take_while(char::is_ascii_digit).collect();
    digits.parse().unwrap_or_else(|_| panic!("a number after {key} in {line}"))
}

fn iota(count: usize, first: Token) -> Vec<Token> {
    (0..count as Token).map(|i| first + i).collect()
}

fn disk(directory: &std::path::Path, capacity: usize, step: usize) -> TextRunnerDiskCacheOptions {
    TextRunnerDiskCacheOptions {
        directory: directory.to_path_buf(),
        capacity_bytes: capacity,
        min_checkpoint_step_tokens: step,
        ..TextRunnerDiskCacheOptions::default()
    }
}

fn acquire(cache: &ComponentTextCache<FakeRunner>, prompt: &[Token]) -> ComponentLease<FakeRunner> {
    cache.acquire(prompt, None, None, true, 0, true, true).expect("acquire").expect("not cancelled")
}

#[test]
fn disk_capture_queue_refusal_is_logged() {
    // With the RAM cache off a capture is queued for disk as it is taken,
    // and a busy session holds the writer for up to its yield limit
    // (500 ms) after its first job, which the nine tiny captures below
    // finish well within. Branch points are never coalesced, so a queue full
    // of them refuses a later prompt capture, and the event says so.
    // Invalidation then retires the queued branch points' sources (Gufo
    // #1478).
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk(temp.path(), 1 << 20, 1);
    let runner = Arc::new(FakeRunner::default());
    let prompt: Vec<Token> = vec![10, 11, 12, 13, 14, 15, 16, 17];
    let log = capture_cache_log(
        || {
            let cache =
                ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(&disk), false, 0, false)
                    .expect("cache");
            let mut lease = acquire(&cache, &prompt);
            let adapter = runner.adapter();
            adapter.append(lease.state_mut().expect("state"), &prompt, &prompt).expect("append");
            let mut snapshots = Vec::new();
            let mut capture = |lease: &mut ComponentLease<FakeRunner>, purpose| {
                let bytes = lease.capture_bytes().expect("capture bytes");
                assert!(lease.try_reserve_snapshot(bytes, prompt.len(), false, purpose, &prompt));
                snapshots.push(lease.capture().expect("capture"));
            };
            // The queue holds eight jobs.
            for _ in 0..8 {
                capture(&mut lease, SnapshotPurpose::BranchPoint);
            }
            let queued = lease.metrics().disk_queued_bytes;
            assert!(queued > 0);
            capture(&mut lease, SnapshotPurpose::Continuation);
            assert_eq!(lease.metrics().disk_queued_bytes, queued);
            lease.invalidate();
        },
        |_| {},
    );
    let skipped = log_lines(&log, "event=persistence_skipped");
    assert_eq!(skipped.len(), 1, "{log}");
    assert!(
        skipped[0]
            .ends_with("event=persistence_skipped reason=queue_refused tokens=8 source=capture"),
        "{log}"
    );
    let incomplete = log_lines(&log, "event=persistence_incomplete");
    assert!(!incomplete.is_empty(), "{log}");
    for line in &incomplete {
        assert!(
            line.contains("event=persistence_incomplete checkpoint_id=")
                && line.contains(" tokens=8 reason="),
            "{line}"
        );
    }
}

fn finish(request: &mut PoolRequest<FakeRunner>, budget: usize) {
    while !request.prefill_complete() {
        request.prefill(budget).expect("prefill");
    }
}

fn generate(request: &mut PoolRequest<FakeRunner>) -> Token {
    let token = request.select_next().expect("select").token;
    request.advance().expect("advance");
    token
}

/// Waits, as a tool call's gap does, until the turn's disk-only captures
/// have published and no write still pins RAM. The reply's frontier capture
/// runs after the commit; its write-through is awaited too, once queued.
/// It waits unconditionally,
/// unlike admission, which waits for a pending write only when it would
/// restore more than 4096 tokens beyond the usable cache and a prefill
/// estimate bounds the wait. A turn of a few hundred tokens, as here, gets
/// no wait in production and can still meet the next-turn race: a restore
/// into the slot that a pending write reads.
fn await_turn_writes(
    pool: &TextRunnerPool<FakeRunner>,
    runner: &FakeRunner,
    executed: &[Token],
    captured: &[u64],
) {
    pool.await_frontier_captures();
    let ledger = runner.ledger();
    let pending = || {
        captured.iter().any(|&id| {
            pool.pending_publication(executed, None, &RequestLora::default(), Some(id)).is_some()
        }) || ledger.snapshot().persistence_pinned_bytes != 0
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    while pending() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!pending());
}

/// The runner's maximum context (the C++ tests' `LongRunner`).
struct LongContext(u32);

impl Hooks for LongContext {
    fn descriptor(
        &self,
        _runner: &FakeRunner,
        mut base: TextRunnerDescriptor,
    ) -> TextRunnerDescriptor {
        base.max_context = self.0;
        base
    }
}

/// An agent conversation outgrows the RAM budget and re-renders its reply
/// every turn. Wide rows make payload outweigh token metadata, as on a real
/// model, and the backing takes most of the budget, as a device pool does.
/// Once a checkpoint no longer fits, each turn restores the previous turn's
/// disk checkpoint, and that restore is captured into RAM again. Byte
/// pressure from the next, disk-only capture evicts that copy; demoting it
/// would rewrite a checkpoint already on disk, and the write would pin the
/// backing the eviction was meant to free, so every later capture would be
/// refused and the disk checkpoint would stay at the first over-budget turn
/// (Gufo #1479). With `at_once`, each next turn arrives before the previous
/// turn's disk write finished. A disk-only capture reads its rows in place
/// from the slot, and the next turn diverges from the live frontier, so
/// restoring into that slot would retire the write: the turn waits for it
/// instead (Gufo #1480).
fn over_budget_agent_advances_its_disk_checkpoint(at_once: bool) {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk(temp.path(), 1 << 28, 64);
    // 2 KiB per token: 4 MiB covers about 1800 tokens, and the conversation
    // reaches 3058. Its 28 backing blocks leave about a tenth of the budget
    // for metadata; the disk catalog keeps a thirty-second, as at 2 GiB.
    const RAM: usize = 4 << 20;
    let runner = Arc::new(FakeRunner {
        rows_per_chunk: 128,
        row_bytes: 1024,
        row_backing_bytes: 128 * 1024,
        total_row_bytes: 28 * 128 * 1024,
        // 10 ms per prefilled token: a turn's 318 tokens are worth waiting
        // for.
        cost: at_once.then_some(CostEstimate {
            d: 0.01,
            e: 0.0,
            ram_bytes_per_second: 1e12,
            disk_bytes_per_second: 1e12,
        }),
        ..FakeRunner::with_hooks(LongContext(1 << 16))
    });
    let mut cached = Vec::new();
    let mut from_disk = Vec::new();
    let mut frontiers = BTreeSet::new();
    let log = capture_cache_log(
        || {
            let _allowance = DiskMetadataTesting::new(RAM / 32, None);
            let pool = TextRunnerPool::with_ram_cache(
                runner.clone(),
                1,
                Some(disk.clone()),
                TextRunnerRamCacheOptions {
                    capacity_bytes: RAM,
                    ..TextRunnerRamCacheOptions::default()
                },
            )
            .expect("pool");
            let mut history = iota(512, 1000);
            let mut next: Token = 50000;
            for _ in 0..9 {
                let mut prompt = history.clone();
                prompt.extend([40, 41]);
                let mut request = pool
                    .acquire_with(
                        prompt.clone(),
                        AcquireOptions {
                            cache_prefix_tokens: history.len(),
                            ..AcquireOptions::default()
                        },
                    )
                    .expect("acquire");
                cached.push(request.cached_prompt_tokens());
                from_disk.push(request.cache_disk_hit());
                finish(&mut request, 256);
                let mut executed = prompt.clone();
                for _ in 0..16 {
                    executed.push(generate(&mut request));
                }
                frontiers.insert(executed.len());
                let metrics = request.commit().expect("commit");
                let captured =
                    metrics.component_cache.expect("component cache").captured_checkpoint_ids;
                if !at_once {
                    await_turn_writes(&pool, &runner, &executed, &captured);
                }
                // The client re-renders the reply and appends a tool result.
                history = prompt;
                for _ in 0..316 {
                    history.push(next);
                    next += 1;
                }
            }
        },
        |_| {},
    );
    // Every turn restores at least the previous turn's history boundary, and
    // the turns past the budget restore it from disk.
    for turn in 1..cached.len() {
        assert!(cached[turn] >= 512 + 318 * (turn - 1), "turn {turn}: {cached:?}\n{log}");
    }
    for (turn, &disk_hit) in from_disk.iter().enumerate().skip(5) {
        assert!(disk_hit, "turn {turn}: {from_disk:?}\n{log}");
    }
    // No capture past the budget was refused. The turn that crosses the
    // budget may still refuse an in-budget copy two tokens past its history
    // checkpoint, while that checkpoint's write pins RAM. Metadata admission
    // never finds the ledger full here;
    // `over_budget_capture_reclaims_for_its_metadata` covers it.
    for line in log_lines(&log, "event=capture_refused") {
        assert!(!line.contains("reason=over_budget"), "{line}");
    }
    // No disk checkpoint was written twice.
    let mut published = BTreeSet::new();
    for line in log_lines(&log, "event=published tokens=") {
        assert!(published.insert(field(&line, "event=published tokens=")), "{line}\n{log}");
    }
    // A write ended incomplete only when a deeper RAM checkpoint made it
    // needless, as for a RAM checkpoint written through that a later turn
    // covered; whether one does depends on timing, so the count varies.
    // Each turn that waited found the write published. With `at_once`, a
    // turn's reply frontier may also end incomplete: the client re-renders
    // the reply, so no later prompt extends it, and its saving (16 tokens)
    // is shorter than the wait gives it once the history checkpoint beside
    // it publishes. The next acquire then retires it if its row copy has not
    // finished (Gufo #1482).
    for line in log_lines(&log, "event=persistence_incomplete") {
        let tokens = field(&line, " tokens=");
        let superseded = (0..cached.len()).any(|turn| !from_disk[turn] && cached[turn] > tokens);
        assert!(superseded || (at_once && frontiers.contains(&tokens)), "{line}\n{log}");
    }
    if at_once {
        let waits = log_lines(&log, "event=disk_write_awaited");
        assert!(!waits.is_empty(), "{log}");
        for line in &waits {
            assert!(line.contains("outcome=published"), "{line}");
        }
        // Gufo also expects a wait whose deepest saving is the turn's prompt
        // checkpoint, a prefix of the next prompt (`own=1`), with the
        // frontier beside it awaited only now or next. Here that write,
        // queued at the commit, has always published by the time the
        // frontier capture after it ends and the next turn is admitted, so
        // only the frontier is awaited; the backlog case of
        // `in_place_write_waits_for_other_conversations` covers that mix.
    }
}

#[test]
fn over_budget_agent_advances_its_disk_checkpoint_after_each_write() {
    over_budget_agent_advances_its_disk_checkpoint(false);
}

#[test]
fn over_budget_agent_advances_its_disk_checkpoint_at_once() {
    over_budget_agent_advances_its_disk_checkpoint(true);
}

/// Holds disk writes while they read rows in place (`HeldWriteRunner`'s
/// gate): the next turn then finds the write pending.
#[derive(Default)]
struct WriteGate {
    /// Whether reads are held, and how many have entered.
    state: Mutex<(bool, usize)>,
    changed: Condvar,
}

impl WriteGate {
    /// Holds reads from now on; returns how many have entered so far.
    fn hold(&self, hold: bool) -> usize {
        let mut state = lock(&self.state);
        state.0 = hold;
        self.changed.notify_all();
        state.1
    }

    /// Waits until a read beyond the first `entered` is held.
    fn await_reading(&self, entered: usize) {
        let (state, _) = self
            .changed
            .wait_timeout_while(lock(&self.state), Duration::from_secs(10), |state| {
                state.1 <= entered
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(state.1 > entered, "no read was held");
    }
}

/// A runner whose disk writes block while reading rows in place, while
/// [`WriteGate::hold`] holds them. Without `engine`, its restores cannot
/// copy beside decode.
struct HeldWrites {
    gate: Arc<WriteGate>,
    engine: bool,
}

impl Hooks for HeldWrites {
    fn resources(
        &self,
        _runner: &FakeRunner,
        resources: &mut FakeResources,
        _ledger: &ResourceLedger,
        _ram: usize,
    ) -> gufo_core::text::Result<()> {
        resources.restore_beside_decode = self.engine;
        let copy = resources.copy_observed_rows.clone().expect("in-place disk writes");
        let gate = self.gate.clone();
        resources.copy_observed_rows = Some(Arc::new(
            move |source: &Region,
                  destination: &Region,
                  stream: &mut dyn Stream|
                  -> gufo_cache::Result<Completion> {
                {
                    let mut state = lock(&gate.state);
                    state.1 += 1;
                    gate.changed.notify_all();
                    while state.0 {
                        state = gate
                            .changed
                            .wait(state)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                }
                copy(source, destination, stream)
            },
        ));
        Ok(())
    }
}

/// What follows the first turn of [`in_place_write_wait`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    Own,
    NoEngine,
    Other,
    Cancel,
    /// Cancelled after the wait went to sleep, by another thread that
    /// wakes it (`wake_write_waits`).
    CancelWoken,
    SecondSlot,
    Timeout,
    TimeoutOther,
    NotWorth,
    Waited,
}

#[derive(Default)]
struct WaitResult {
    served: bool,
    cached: usize,
    from_disk: bool,
    /// The estimates the acquire passed its copy runner.
    runs: Vec<Duration>,
    waits: Vec<String>,
    log: String,
    /// `Next::Other`: what this conversation's next turn restored.
    returned: usize,
    returned_from_disk: bool,
}

/// 10 ms per prefilled token and free restores: worth the 5 s cap.
const WORTH: CostEstimate =
    CostEstimate { d: 0.01, e: 0.0, ram_bytes_per_second: 1e12, disk_bytes_per_second: 1e12 };

/// The next turn re-renders the reply, so it diverges from the frontier. A
/// whole chunk: its write reads every row in place, with no staging.
fn diverged(tokens: &[Token]) -> Vec<Token> {
    let mut tokens = tokens.to_vec();
    tokens.extend([6, 7, 8, 9]);
    tokens
}

/// Prefills `tokens` on the lease, writes them to disk as a disk-only
/// checkpoint held reading, and leaves the reply's frontier live; returns
/// the write's checkpoint ID. The previous turn's write may still be
/// queued, since the writer yields to the busy lease, but its rows are
/// retired: it fails without reading, and any read it did make would be
/// released with this one's.
fn write(
    runner: &FakeRunner,
    gate: &WriteGate,
    mut lease: ComponentLease<FakeRunner>,
    tokens: &[Token],
) -> u64 {
    let cached = lease.cached_tokens();
    runner
        .prefill(lease.state_mut().expect("state"), tokens, cached, tokens.len())
        .expect("prefill");
    let entered = gate.hold(true);
    let bytes = lease.capture_bytes().expect("capture bytes");
    assert!(lease.try_reserve_snapshot(
        bytes,
        tokens.len(),
        false,
        SnapshotPurpose::Continuation,
        tokens
    ));
    let snapshot = lease.capture().expect("capture");
    lease.publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false).expect("publish");
    let mut frontier = tokens.to_vec();
    frontier.extend([4, 5]);
    runner.advance(lease.state_mut().expect("state"), 4).expect("advance");
    runner.advance(lease.state_mut().expect("state"), 5).expect("advance");
    lease.commit(Vec::new(), None, frontier).expect("commit");
    let ids = lease.metrics().captured_checkpoint_ids;
    drop(lease);
    // Idle now, the writer starts at once and is held reading.
    gate.await_reading(entered);
    *ids.last().expect("a captured checkpoint")
}

/// The disk writer yields to a busy session until the session ends, which
/// wakes it, where Gufo polls every 2 ms. Its yield limit (20 s) is beyond
/// the test's patience (10 s), so only that wakeup can start the write in
/// time; a missed wakeup fails the test, whose teardown then drains the
/// write once the limit has passed.
#[test]
fn yielding_writer_starts_when_the_session_ends() {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk(temp.path(), 1 << 24, 1);
    let gate = Arc::new(WriteGate::default());
    let runner = Arc::new(FakeRunner {
        row_bytes: 64,
        ..FakeRunner::with_hooks(HeldWrites { gate: gate.clone(), engine: true })
    });
    let prompt = iota(512, 10);
    capture_cache_log(
        || {
            let _yield = PersistenceYieldTesting::new(Duration::from_secs(20));
            let cache =
                ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(&disk), false, 0, false)
                    .expect("cache");
            let mut lease = acquire(&cache, &prompt);
            runner
                .prefill(lease.state_mut().expect("state"), &prompt, 0, prompt.len())
                .expect("prefill");
            let entered = gate.hold(true);
            // Dropped first, also when an assertion fails: the cache's
            // teardown then finds no read held.
            struct Release(Arc<WriteGate>);
            impl Drop for Release {
                fn drop(&mut self) {
                    self.0.hold(false);
                }
            }
            let _release = Release(gate.clone());
            let bytes = lease.capture_bytes().expect("capture bytes");
            assert!(lease.try_reserve_snapshot(
                bytes,
                prompt.len(),
                false,
                SnapshotPurpose::Continuation,
                &prompt
            ));
            let snapshot = lease.capture().expect("capture");
            lease.publish_snapshot(prompt.clone(), Arc::new(snapshot), false).expect("publish");
            assert!(lease.metrics().disk_queued_bytes > 0);
            // The write is queued and yields while the session is busy.
            std::thread::sleep(Duration::from_millis(30));
            assert_eq!(lock(&gate.state).1, entered, "the writer did not yield");
            let mut frontier = prompt.clone();
            frontier.extend([4, 5]);
            runner.advance(lease.state_mut().expect("state"), 4).expect("advance");
            runner.advance(lease.state_mut().expect("state"), 5).expect("advance");
            lease.commit(Vec::new(), None, frontier).expect("commit");
            gate.await_reading(entered);
        },
        |_| {},
    );
}

/// One case of [`in_place_write_waits`].
fn in_place_write_wait(next: Next, cost: CostEstimate) -> WaitResult {
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk(temp.path(), 1 << 24, 1);
    let gate = Arc::new(WriteGate::default());
    let runner = Arc::new(FakeRunner {
        // Wide rows: decode appends past the rows the write reads in place.
        row_bytes: 64,
        cost: Some(cost),
        ..FakeRunner::with_hooks(HeldWrites { gate: gate.clone(), engine: next != Next::NoEngine })
    });
    let prompt = iota(512, 10);
    let other = iota(300, 3000);
    let mut result = WaitResult::default();
    let turn = Arc::new(AtomicUsize::new(0));
    // A timeout or a skipped wait lets the acquire fail the write: release
    // it then, since reassigning the slot waits for the read in flight.
    let watch = {
        let gate = gate.clone();
        move |line: &str| {
            if line.contains("event=disk_write_awaited")
                && (line.contains("outcome=timeout") || line.contains("outcome=backoff"))
            {
                gate.hold(false);
            }
        }
    };
    let mut runs = Vec::new();
    result.log = capture_cache_log(
        || {
            let sessions = if next == Next::SecondSlot { 2 } else { 1 };
            let cache = Arc::new(
                ComponentTextCache::new(
                    runner.clone(),
                    sessions,
                    1 << 22,
                    Some(&disk),
                    false,
                    0,
                    false,
                )
                .expect("cache"),
            );
            let first = write(&runner, &gate, acquire(&cache, &prompt), &prompt);
            // Should a case miss its signal, its assertions fail instead of
            // hanging.
            let stop = Arc::new((Mutex::new(false), Condvar::new()));
            let release = {
                let (stop, gate) = (stop.clone(), gate.clone());
                std::thread::spawn(move || {
                    let (stopped, _) = stop
                        .1
                        .wait_timeout_while(lock(&stop.0), Duration::from_secs(10), |stopped| {
                            !*stopped
                        })
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !*stopped {
                        gate.hold(false);
                    }
                })
            };
            // Two slots: another session holds the second one, so the next
            // turn takes the first.
            let side =
                Arc::new(Mutex::new((next == Next::SecondSlot).then(|| acquire(&cache, &other))));
            let checks = Arc::new(AtomicUsize::new(0));
            let canceller = Arc::new(Mutex::new(None::<std::thread::JoinHandle<()>>));
            let check: CancellationCheck = {
                let (checks, gate, side, cache, turn, other, canceller) = (
                    checks.clone(),
                    gate.clone(),
                    side.clone(),
                    cache.clone(),
                    turn.clone(),
                    other.clone(),
                    canceller.clone(),
                );
                let woken = Arc::new(AtomicBool::new(false));
                Arc::new(move || {
                    let call = checks.fetch_add(1, Ordering::SeqCst);
                    if call == 1 && matches!(next, Next::NotWorth | Next::Waited) {
                        gate.hold(false);
                    }
                    if call < 2 {
                        return false;
                    }
                    match next {
                        Next::Cancel => true,
                        Next::CancelWoken => {
                            if call == 2 {
                                let (woken, cache) = (woken.clone(), cache.clone());
                                *lock(&canceller) = Some(std::thread::spawn(move || {
                                    woken.store(true, Ordering::SeqCst);
                                    cache.wake_write_waits();
                                }));
                            }
                            // Not before the wait sleeps.
                            call > 2 && woken.load(Ordering::SeqCst)
                        }
                        Next::SecondSlot => {
                            // The cache lock is free during the wait: the
                            // other session ends, and its next request takes
                            // its slot without waiting.
                            if let Some(mut side) = lock(&side).take() {
                                side.invalidate();
                                drop(side);
                                let mut again = acquire(&cache, &other);
                                assert_eq!(again.cached_tokens(), 0);
                                again.invalidate();
                            }
                            gate.hold(false);
                            false
                        }
                        Next::Timeout | Next::TimeoutOther => {
                            // The third turn's wait, after the backoff,
                            // publishes.
                            if turn.load(Ordering::SeqCst) == 2 {
                                gate.hold(false);
                            }
                            false
                        }
                        _ => {
                            gate.hold(false);
                            false
                        }
                    }
                })
            };
            let mut run_copies =
                |estimate: Duration,
                 copies: &mut (dyn FnMut() -> gufo_cache::Result<()> + Send)| {
                    runs.push(estimate);
                    copies()
                };
            let waited = if next == Next::Waited { first } else { 0 };
            let mut acquire_waiting = |tokens: &[Token]| {
                checks.store(0, Ordering::SeqCst);
                cache
                    .acquire_claiming(
                        tokens,
                        Some(&check),
                        None,
                        true,
                        0,
                        true,
                        true,
                        Some(&mut run_copies),
                        None,
                        waited,
                        true,
                        &RequestLora::default(),
                    )
                    .expect("acquire")
            };
            // `TimeoutOther`: the other conversation's acquire times out on
            // this one's write, and this one's next turn backs off from the
            // other's write.
            let mut target = if matches!(next, Next::Other | Next::TimeoutOther) {
                other.clone()
            } else {
                diverged(&prompt)
            };
            let mut lease = acquire_waiting(&target);
            if matches!(next, Next::Timeout | Next::TimeoutOther) {
                for at in 1..if next == Next::Timeout { 3 } else { 2 } {
                    turn.store(at, Ordering::SeqCst);
                    // The third turn's write is worth the whole cap again.
                    if at == 2 {
                        runner.adapter().set_cost(Some(WORTH));
                    }
                    write(&runner, &gate, lease.expect("served"), &target);
                    target =
                        if next == Next::Timeout { diverged(&target) } else { diverged(&prompt) };
                    lease = acquire_waiting(&target);
                }
            }
            if let Some(canceller) = lock(&canceller).take() {
                canceller.join().expect("canceller thread");
            }
            result.served = lease.is_some();
            if let Some(mut lease) = lease {
                result.cached = lease.cached_tokens();
                result.from_disk = lease.restored_from_disk();
                lease.invalidate();
            } else {
                // A cancelled wait left the frontier usable: its
                // continuation reuses the session in place.
                let mut again = prompt.clone();
                again.extend([4, 5, 9]);
                let mut live = acquire(&cache, &again);
                assert!(live.cached_tokens() == prompt.len() + 2 && !live.restored_from_disk());
                gate.hold(false);
                runner.advance(live.state_mut().expect("state"), 9).expect("advance");
                live.commit(Vec::new(), None, again).expect("commit");
            }
            *lock(&stop.0) = true;
            stop.1.notify_all();
            release.join().expect("release thread");
            if next == Next::Other {
                // This conversation's next turn, after the other's wait.
                let mut lease = acquire(&cache, &diverged(&prompt));
                result.returned = lease.cached_tokens();
                result.returned_from_disk = lease.restored_from_disk();
                lease.invalidate();
            }
            drop(check);
            drop(side);
            drop(cache);
        },
        watch,
    );
    result.runs = runs;
    result.waits = log_lines(&result.log, "event=disk_write_awaited");
    result
}

#[test]
fn in_place_write_waits() {
    // A disk-only capture reads its rows in place from the session's slot,
    // so a cold acquire of that slot fails the write. The acquire waits for
    // a write worth it (it saves more prefill than restoring it costs,
    // within a cap), with only the slot marked busy. Each case releases the
    // held write on a signal, not after a delay: a cancellation check during
    // the wait (calls past the first two), the last check before the
    // acquire decides whether to wait (call 1, under the cache lock, so the
    // write cannot publish first), or the wait's own log line (Gufo #1480).
    // Gufo polls the cancellation check every 10 ms during the wait; this
    // wait checks it when it starts and on every wake, so the second call
    // comes as the wait starts.
    let contains = |line: &str, text: &str| line.contains(text);
    const CAP: Duration = Duration::from_secs(5);
    {
        // The wait and the restore both run through the copy runner.
        let r = in_place_write_wait(Next::Own, WORTH);
        assert!(r.served && r.cached == 512 && r.from_disk, "{}", r.log);
        assert!(
            r.waits.len() == 1
                && contains(&r.waits[0], "tokens=512 own=1")
                && contains(&r.waits[0], "limit_ms=5000")
                && contains(&r.waits[0], "outcome=published"),
            "{}",
            r.log
        );
        assert!(r.runs.len() == 2 && r.runs[0] == CAP, "{:?}", r.runs);
        assert!(log_lines(&r.log, "event=persistence_incomplete").is_empty(), "{}", r.log);
        // The finished write woke the wait, which does not poll.
        assert!(field(&r.waits[0], " waited_ms=") < 5000, "{}", r.log);
    }
    {
        // Without a copy engine the restore copies inline, but the wait,
        // which touches no stream, still runs through the runner beside
        // decoders.
        let r = in_place_write_wait(Next::NoEngine, WORTH);
        assert!(r.served && r.cached == 512 && r.from_disk, "{}", r.log);
        assert!(r.waits.len() == 1 && contains(&r.waits[0], "outcome=published"), "{}", r.log);
        assert!(r.runs.len() == 1 && r.runs[0] == CAP, "{:?}", r.runs);
    }
    {
        // A single slot: another conversation's request waits too, within
        // the 1.5 s cap, and the first conversation's next turn restores its
        // checkpoint. On a loaded host the write may take longer than the
        // cap; `in_place_write_waits_for_other_conversations` lifts it to
        // test publication.
        let r = in_place_write_wait(Next::Other, WORTH);
        assert!(r.served && r.cached == 0, "{}", r.log);
        assert!(
            r.waits.len() == 1
                && contains(&r.waits[0], "own=0")
                && contains(&r.waits[0], "limit_ms=1500 "),
            "{}",
            r.log
        );
        // A timeout must have run the whole cap, so a wrong limit cannot
        // pass.
        assert!(
            (contains(&r.waits[0], "outcome=timeout") && field(&r.waits[0], "waited_ms=") >= 1500)
                || (contains(&r.waits[0], "outcome=published")
                    && r.returned == 512
                    && r.returned_from_disk
                    && log_lines(&r.log, "event=persistence_incomplete").is_empty()),
            "{}",
            r.log
        );
    }
    {
        let r = in_place_write_wait(Next::Cancel, WORTH);
        assert!(!r.served, "{}", r.log);
        assert!(r.waits.len() == 1 && contains(&r.waits[0], "outcome=cancelled"), "{}", r.log);
        // The write the wait left alone still published.
        assert!(log_lines(&r.log, "event=persistence_incomplete").is_empty(), "{}", r.log);
        assert!(!log_lines(&r.log, "event=published tokens=512").is_empty(), "{}", r.log);
    }
    {
        // Not in Gufo, whose wait polls its cancellation every 10 ms: a
        // cancellation that comes while the wait sleeps takes the wake that
        // goes with it, long before the limit.
        let r = in_place_write_wait(Next::CancelWoken, WORTH);
        assert!(!r.served, "{}", r.log);
        assert!(r.waits.len() == 1 && contains(&r.waits[0], "outcome=cancelled"), "{}", r.log);
        assert!(field(&r.waits[0], " waited_ms=") < 5000, "{}", r.log);
        assert!(!log_lines(&r.log, "event=published tokens=512").is_empty(), "{}", r.log);
    }
    {
        // Two slots: the second session's requests proceed during the wait.
        let r = in_place_write_wait(Next::SecondSlot, WORTH);
        assert!(r.served && r.cached == 512 && r.from_disk, "{}", r.log);
        assert!(r.waits.len() == 1 && contains(&r.waits[0], "outcome=published"), "{}", r.log);
    }
    {
        // 0.04 ms per token: the wait gives up after the 21 ms the prefill
        // would take. The next turn's acquire skips waiting for its write,
        // and the one after waits again and finds the write published.
        let r = in_place_write_wait(
            Next::Timeout,
            CostEstimate {
                d: 4e-5,
                e: 0.0,
                ram_bytes_per_second: 1e12,
                disk_bytes_per_second: 1e12,
            },
        );
        assert_eq!(r.waits.len(), 3, "{}", r.log);
        assert!(
            // One checkpoint, written by both append-row components in
            // place.
            contains(&r.waits[0], "tokens=512 own=1 writes=2 checkpoints=1 limit_ms=21 ")
                && contains(&r.waits[0], "outcome=timeout"),
            "{}",
            r.log
        );
        assert!(
            contains(&r.waits[1], "tokens=516 own=1") && contains(&r.waits[1], "outcome=backoff"),
            "{}",
            r.log
        );
        assert!(
            contains(&r.waits[2], "tokens=520 own=1")
                && contains(&r.waits[2], "limit_ms=5000")
                && contains(&r.waits[2], "outcome=published"),
            "{}",
            r.log
        );
        assert!(r.served && r.cached == 520 && r.from_disk, "{}", r.log);
    }
    {
        // The backoff counts per slot, not per conversation: after the other
        // conversation's wait for this one's write times out, this one's
        // next turn skips waiting for the other's write.
        let r = in_place_write_wait(
            Next::TimeoutOther,
            CostEstimate {
                d: 4e-5,
                e: 0.0,
                ram_bytes_per_second: 1e12,
                disk_bytes_per_second: 1e12,
            },
        );
        assert_eq!(r.waits.len(), 2, "{}", r.log);
        assert!(
            contains(&r.waits[0], "tokens=512 own=0") && contains(&r.waits[0], "outcome=timeout"),
            "{}",
            r.log
        );
        assert!(
            contains(&r.waits[1], "tokens=300 own=0") && contains(&r.waits[1], "outcome=backoff"),
            "{}",
            r.log
        );
        assert!(r.served && r.cached == 0, "{}", r.log);
    }
    {
        // Restoring costs more than the prefill saves: no wait.
        let r = in_place_write_wait(
            Next::NotWorth,
            CostEstimate {
                d: 0.01,
                e: 0.0,
                ram_bytes_per_second: 1e12,
                disk_bytes_per_second: 1e2,
            },
        );
        assert!(r.served && r.cached == 0 && r.waits.is_empty(), "{}", r.log);
    }
    {
        // The scheduler already waited for this write (`publication_wait`):
        // no second wait.
        let r = in_place_write_wait(Next::Waited, WORTH);
        assert!(r.served && r.cached == 0 && r.waits.is_empty(), "{}", r.log);
    }
}

/// Prefills `tokens` on the lease, captures them for disk only and leaves
/// the reply's frontier live (the `write` of
/// `InPlaceWriteWaitsForOtherConversations`). The write queues behind any
/// held one, so nothing waits for it to read. Returns its checkpoint ID.
fn queue_write(
    runner: &FakeRunner,
    mut lease: ComponentLease<FakeRunner>,
    tokens: &[Token],
) -> u64 {
    let cached = lease.cached_tokens();
    runner
        .prefill(lease.state_mut().expect("state"), tokens, cached, tokens.len())
        .expect("prefill");
    let bytes = lease.capture_bytes().expect("capture bytes");
    assert!(lease.try_reserve_snapshot(
        bytes,
        tokens.len(),
        false,
        SnapshotPurpose::Continuation,
        tokens
    ));
    let snapshot = lease.capture().expect("capture");
    lease.publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false).expect("publish");
    let mut frontier = tokens.to_vec();
    frontier.extend([4, 5]);
    runner.advance(lease.state_mut().expect("state"), 4).expect("advance");
    runner.advance(lease.state_mut().expect("state"), 5).expect("advance");
    lease.commit(Vec::new(), None, frontier).expect("commit");
    let ids = lease.metrics().captured_checkpoint_ids;
    *ids.last().expect("a captured checkpoint")
}

/// Should a case miss its signal, its assertions fail instead of hanging:
/// releases the held writes after 20 s unless dropped first.
struct Safety {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Safety {
    fn new(gate: &Arc<WriteGate>) -> Self {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let thread = {
            let (stop, gate) = (stop.clone(), gate.clone());
            std::thread::spawn(move || {
                let (stopped, _) = stop
                    .1
                    .wait_timeout_while(lock(&stop.0), Duration::from_secs(20), |stopped| !*stopped)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !*stopped {
                    gate.hold(false);
                }
            })
        };
        Self { stop, thread: Some(thread) }
    }
}

impl Drop for Safety {
    fn drop(&mut self) {
        *lock(&self.stop.0) = true;
        self.stop.1.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The number after `key` in the first of `lines`.
fn first_field(lines: &[String], key: &str) -> usize {
    field(&lines[0], key)
}

/// A capture taken while a shallower write of its branch is still queued
/// inherits that write's chunk files instead of writing them again (Gufo
/// #1549).
#[test]
fn capture_inherits_from_queued_write() {
    let prompt = iota(512, 10);
    let mut deeper = prompt.clone();
    deeper.extend([4, 5, 20, 21, 22, 23, 24, 25]);
    // Prefills, captures and publishes `tokens` as a disk-only checkpoint
    // and leaves the reply's frontier live.
    let write = |runner: &FakeRunner, mut lease: ComponentLease<FakeRunner>, tokens: &[Token]| {
        let cached = lease.cached_tokens();
        runner
            .prefill(lease.state_mut().expect("state"), tokens, cached, tokens.len())
            .expect("prefill");
        let bytes = lease.capture_bytes().expect("capture bytes");
        assert!(lease.try_reserve_snapshot(
            bytes,
            tokens.len(),
            false,
            SnapshotPurpose::Continuation,
            tokens
        ));
        let snapshot = lease.capture().expect("capture");
        lease.publish_snapshot(tokens.to_vec(), Arc::new(snapshot), false).expect("publish");
        let mut frontier = tokens.to_vec();
        frontier.extend([4, 5]);
        runner.advance(lease.state_mut().expect("state"), 4).expect("advance");
        runner.advance(lease.state_mut().expect("state"), 5).expect("advance");
        lease.commit(Vec::new(), None, frontier).expect("commit");
        assert!(lease.metrics().disk_queued_bytes != 0);
    };
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = disk(temp.path(), 1 << 24, 1);
    let gate = Arc::new(WriteGate::default());
    let runner = Arc::new(FakeRunner {
        row_bytes: 64,
        ..FakeRunner::with_hooks(HeldWrites { gate: gate.clone(), engine: true })
    });
    let log = capture_cache_log(
        || {
            let cache =
                ComponentTextCache::new(runner.clone(), 1, 1 << 22, Some(&disk), false, 0, false)
                    .expect("cache");
            // The shallower write starts and holds; the deeper one is
            // captured while it is still being written.
            let entered = gate.hold(true);
            write(&runner, acquire(&cache, &prompt), &prompt);
            gate.await_reading(entered);
            write(&runner, acquire(&cache, &deeper), &deeper);
            gate.hold(false);
        },
        |_| {},
    );
    let ledger = ResourceLedger::new(ResourceLimits::new(1 << 24, 1 << 24, 1 << 20, 1 << 20));
    let store = DiskStore::open(&ledger, temp.path(), 1 << 24).expect("disk store");
    let (mut shallow_files, mut deeper_files) = (Vec::new(), Vec::new());
    for entry in store.entries() {
        let count = entry.token_count() as usize;
        let files = if count == prompt.len() {
            &mut shallow_files
        } else if count == deeper.len() {
            &mut deeper_files
        } else {
            continue;
        };
        for component in &entry.manifest().components {
            files.extend(component.chunks.iter().map(|chunk| chunk.file));
        }
    }
    assert!(!shallow_files.is_empty() && deeper_files.len() >= shallow_files.len(), "{log}");
    for file in &shallow_files {
        assert!(deeper_files.contains(file), "{log}");
    }
}

#[test]
fn in_place_write_waits_for_other_conversations() {
    // Another conversation's writes queued on the slot an acquire takes: it
    // waits only for the writes the writer runs now or next, rechecks what
    // the rest save each time one publishes, and discards the queued writes
    // whose rows it retires, before their admission can evict a disk
    // checkpoint. Holds and releases are signals, as in
    // `in_place_write_waits` (Gufo #1482).
    let contains = |line: &str, text: &str| line.contains(text);
    let prompt = iota(512, 10);
    // The next turn of `prompt` after a reply, captured 520 tokens deep.
    // Whole chunks: each write reads every row in place, with no staging.
    let mut deeper = prompt.clone();
    deeper.extend([4, 5, 20, 21, 22, 23, 24, 25]);
    let other = iota(300, 3000);
    let third = iota(200, 7000);
    let held_runner = |gate: &Arc<WriteGate>, cost: CostEstimate| {
        Arc::new(FakeRunner {
            row_bytes: 64,
            cost: Some(cost),
            ..FakeRunner::with_hooks(HeldWrites { gate: gate.clone(), engine: true })
        })
    };
    {
        // One slot. 30 ms per prefilled token and restores at 200 kB/s:
        // each of the two writes saves seconds over a cold prefill, but once
        // the shallower one publishes, the deeper one saves 240 ms of
        // prefill and costs about 0.33 s to restore. The wait then stops,
        // far within its limit of about 15 s, and the conversation's next
        // turn restores the shallower.
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk(temp.path(), 1 << 24, 1);
        let gate = Arc::new(WriteGate::default());
        let runner = held_runner(
            &gate,
            CostEstimate {
                d: 0.03,
                e: 0.0,
                ram_bytes_per_second: 1e12,
                disk_bytes_per_second: 2e5,
            },
        );
        let mut cached = 0;
        let mut from_disk = false;
        let mut shallow = 0;
        // The shallower write's completion logs its publication before the
        // writer takes the deeper one: hold that one from then on. Its read
        // blocks reassignment, so let it through once the wait ends.
        let watch = {
            let gate = gate.clone();
            move |line: &str| {
                if line.contains("event=published tokens=512 ") {
                    gate.hold(true);
                }
                if line.contains("event=disk_write_awaited") {
                    gate.hold(false);
                }
            }
        };
        let log = capture_cache_log(
            || {
                // A loaded host may write slower than the 1.5 s cap.
                let _caps = WriteWaitTesting::new(Duration::from_secs(20));
                let cache = ComponentTextCache::new(
                    runner.clone(),
                    1,
                    1 << 22,
                    Some(&disk),
                    false,
                    0,
                    false,
                )
                .expect("cache");
                let entered = gate.hold(true);
                shallow = queue_write(&runner, acquire(&cache, &prompt), &prompt);
                gate.await_reading(entered);
                queue_write(&runner, acquire(&cache, &deeper), &deeper);
                let safety = Safety::new(&gate);
                // Acquire's third cancellation check, the wait's first,
                // releases the shallower write.
                let checks = Arc::new(AtomicUsize::new(0));
                let check: CancellationCheck = {
                    let (checks, gate) = (checks.clone(), gate.clone());
                    Arc::new(move || {
                        if checks.fetch_add(1, Ordering::SeqCst) == 2 {
                            gate.hold(false);
                        }
                        false
                    })
                };
                let mut lease = cache
                    .acquire(&other, Some(&check), None, true, 0, true, true)
                    .expect("acquire")
                    .expect("not cancelled");
                assert_eq!(lease.cached_tokens(), 0);
                lease.invalidate();
                drop(lease);
                drop(safety);
                let mut next = prompt.clone();
                next.extend([6, 7, 8, 9]);
                let mut again = acquire(&cache, &next);
                cached = again.cached_tokens();
                from_disk = again.restored_from_disk();
                again.invalidate();
            },
            watch,
        );
        let waits = log_lines(&log, "event=disk_write_awaited");
        assert!(
            waits.len() == 1
                && contains(&waits[0], "tokens=520 own=0 writes=4 checkpoints=2 limit_ms=")
                && contains(&waits[0], "outcome=published"),
            "{log}"
        );
        // Within the deeper write's saving, past the lifted 1.5 s cap.
        let limit = first_field(&waits, "limit_ms=");
        assert!(limit > 10000, "{log}");
        // Only the recheck ends the wait before its limit: the deeper write
        // is held until this line is logged, within the safety's 20 s.
        assert!(first_field(&waits, "waited_ms=") < limit, "{log}");
        assert!(
            log_lines(&log, &format!("event=persistence_incomplete checkpoint_id={shallow} "))
                .is_empty(),
            "{log}"
        );
        assert!(cached == prompt.len() && from_disk, "{log}");
    }
    {
        // One slot, each cap per write: this conversation's 256-token write
        // is a prefix of the new prompt and saves 2.56 s, within its 5 s
        // cap. The 768-token write queued behind it saves 5.12 s past the
        // shared prefix, but as another branch only within a cap lowered to
        // 200 ms. The limit is the longer of the two, not the deepest
        // saving's cap. The shallower write publishes only after that cap
        // has passed, and the deeper one is held from then on: its cap
        // counts from the wait's start, so the recheck ends the wait at the
        // publication.
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk(temp.path(), 1 << 24, 1);
        let gate = Arc::new(WriteGate::default());
        let runner = held_runner(&gate, WORTH);
        let base = prompt[..256].to_vec();
        let mut branch = base.clone();
        branch.extend([4, 5]);
        let mut token = 9000;
        while branch.len() < 768 {
            branch.push(token);
            token += 1;
        }
        let mut diverged = base.clone();
        diverged.extend([6, 7, 8, 9]);
        let mut cached = 0;
        let mut from_disk = false;
        const CAP: Duration = Duration::from_millis(200);
        let published_at = Arc::new(Mutex::new(None::<Instant>));
        let ended_at = Arc::new(Mutex::new(None::<Instant>));
        // As in the first case: hold the deeper write from the shallower
        // one's publication until the wait ends, and note when each
        // happened.
        let watch = {
            let (gate, published_at, ended_at) =
                (gate.clone(), published_at.clone(), ended_at.clone());
            move |line: &str| {
                if line.contains("event=published tokens=256 ") {
                    *lock(&published_at) = Some(Instant::now());
                    gate.hold(true);
                }
                if line.contains("event=disk_write_awaited") {
                    *lock(&ended_at) = Some(Instant::now());
                    gate.hold(false);
                }
            }
        };
        let log = capture_cache_log(
            || {
                let _caps = WriteWaitTesting::new(CAP);
                let cache = ComponentTextCache::new(
                    runner.clone(),
                    1,
                    1 << 22,
                    Some(&disk),
                    false,
                    0,
                    false,
                )
                .expect("cache");
                let entered = gate.hold(true);
                queue_write(&runner, acquire(&cache, &base), &base);
                gate.await_reading(entered);
                queue_write(&runner, acquire(&cache, &branch), &branch);
                let safety = Safety::new(&gate);
                // Acquire's third cancellation check is the wait's first.
                // Gufo releases the shallower write at the first check at
                // least the cap after it, since it checks every 10 ms; this
                // wait checks only when it wakes, so a timer started at that
                // check releases it the cap later.
                let checks = Arc::new(AtomicUsize::new(0));
                let timer = Arc::new(Mutex::new(None::<std::thread::JoinHandle<()>>));
                let check: CancellationCheck = {
                    let (checks, gate, timer) = (checks.clone(), gate.clone(), timer.clone());
                    Arc::new(move || {
                        if checks.fetch_add(1, Ordering::SeqCst) == 2 {
                            let gate = gate.clone();
                            *lock(&timer) = Some(std::thread::spawn(move || {
                                std::thread::sleep(CAP);
                                gate.hold(false);
                            }));
                        }
                        false
                    })
                };
                let mut lease = cache
                    .acquire(&diverged, Some(&check), None, true, 0, true, true)
                    .expect("acquire")
                    .expect("not cancelled");
                cached = lease.cached_tokens();
                from_disk = lease.restored_from_disk();
                lease.invalidate();
                drop(lease);
                if let Some(timer) = lock(&timer).take() {
                    timer.join().expect("timer thread");
                }
                drop(safety);
            },
            watch,
        );
        let waits = log_lines(&log, "event=disk_write_awaited");
        assert!(
            waits.len() == 1
                && contains(&waits[0], "tokens=768 own=0 writes=4 checkpoints=2 limit_ms="),
            "{log}"
        );
        let limit = first_field(&waits, "limit_ms=");
        assert!(limit > 2500 && limit < 2600, "{log}");
        // The shallower write published past the cap and short of the
        // limit. Only a shallower write slower than the 2.56 s limit fails
        // this.
        let waited = first_field(&waits, "waited_ms=");
        assert!(
            contains(&waits[0], "outcome=published") && waited >= 200 && waited < limit,
            "{log}"
        );
        // A cap counted from the recheck would keep the wait 200 ms past the
        // publication.
        let published_at = lock(&published_at).expect("published");
        let ended_at = lock(&ended_at).expect("ended");
        assert!(ended_at.duration_since(published_at) < CAP, "{log}");
        assert!(cached == base.len() && from_disk, "{log}");
    }
    {
        // Two slots, this conversation's 512-token prefix write first in
        // line and deepest: it saves 30.72 s, within its 5 s cap. Two writes
        // of another conversation's slot queue behind it, then another
        // branch's 768-token write of this slot, which saves 15.36 s past
        // the shared prefix within the lifted cap. The limit is that write's
        // saving. Once the prefix write publishes, the writes behind it are
        // held, and the branch's write is the deepest left but two writes
        // back: the recheck's now-or-next rule drops it, and the wait stops
        // at the publication.
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk(temp.path(), 1 << 24, 1);
        let gate = Arc::new(WriteGate::default());
        let runner = held_runner(
            &gate,
            CostEstimate {
                d: 0.06,
                e: 0.0,
                ram_bytes_per_second: 1e12,
                disk_bytes_per_second: 1e12,
            },
        );
        let mut branch = prompt.clone();
        branch.extend([4, 5]);
        let mut token = 9000;
        while branch.len() < 768 {
            branch.push(token);
            token += 1;
        }
        let mut longer = other.clone();
        longer.extend([4, 5]);
        let mut token = 5000;
        while longer.len() < 320 {
            longer.push(token);
            token += 1;
        }
        let mut next = prompt.clone();
        next.extend([6, 7, 8, 9]);
        let mut cached = 0;
        let mut from_disk = false;
        let watch = {
            let gate = gate.clone();
            move |line: &str| {
                if line.contains("event=published tokens=512 ") {
                    gate.hold(true);
                }
                if line.contains("event=disk_write_awaited") {
                    gate.hold(false);
                }
            }
        };
        let log = capture_cache_log(
            || {
                // A loaded host may write slower than the 1.5 s cap.
                let _caps = WriteWaitTesting::new(Duration::from_secs(20));
                let cache = ComponentTextCache::new(
                    runner.clone(),
                    2,
                    1 << 22,
                    Some(&disk),
                    false,
                    0,
                    false,
                )
                .expect("cache");
                let entered = gate.hold(true);
                queue_write(&runner, acquire(&cache, &prompt), &prompt);
                gate.await_reading(entered);
                let safety = Safety::new(&gate);
                queue_write(&runner, acquire(&cache, &other), &other);
                queue_write(&runner, acquire(&cache, &longer), &longer);
                queue_write(&runner, acquire(&cache, &branch), &branch);
                // The other conversation continues in place, so this one's
                // acquire takes its own slot.
                let mut continued = longer.clone();
                continued.extend([4, 5, 9]);
                let mut side = acquire(&cache, &continued);
                assert!(
                    side.cached_tokens() == longer.len() + 2 && !side.restored_from_disk(),
                    "{}",
                    side.cached_tokens()
                );
                // Acquire's third cancellation check, the wait's first,
                // releases the prefix write.
                let checks = Arc::new(AtomicUsize::new(0));
                let check: CancellationCheck = {
                    let (checks, gate) = (checks.clone(), gate.clone());
                    Arc::new(move || {
                        if checks.fetch_add(1, Ordering::SeqCst) == 2 {
                            gate.hold(false);
                        }
                        false
                    })
                };
                let mut lease = cache
                    .acquire(&next, Some(&check), None, true, 0, true, true)
                    .expect("acquire")
                    .expect("not cancelled");
                cached = lease.cached_tokens();
                from_disk = lease.restored_from_disk();
                lease.invalidate();
                drop(lease);
                drop(safety);
                side.invalidate();
            },
            watch,
        );
        let waits = log_lines(&log, "event=disk_write_awaited");
        assert!(
            waits.len() == 1
                && contains(&waits[0], "tokens=512 own=1 writes=4 checkpoints=2 limit_ms=")
                && contains(&waits[0], "outcome=published"),
            "{log}"
        );
        let limit = first_field(&waits, "limit_ms=");
        assert!(limit > 15000 && limit < 15500, "{log}");
        // Keeping the branch's write would wait out the limit: it is held
        // until this line is logged, within the safety's 20 s.
        assert!(first_field(&waits, "waited_ms=") < limit, "{log}");
        assert!(cached == prompt.len() && from_disk, "{log}");
    }
    {
        // Two slots. Another conversation's write holds the writer, and this
        // conversation's two writes queue behind it. A third conversation
        // takes this one's slot: it waits only for the shallower write, next
        // in line, and runs out at its 21 ms limit. Both queued writes are
        // discarded before they start, so they evict nothing.
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk(temp.path(), 1 << 24, 1);
        let gate = Arc::new(WriteGate::default());
        let runner = held_runner(
            &gate,
            CostEstimate {
                d: 4e-5,
                e: 0.0,
                ram_bytes_per_second: 1e12,
                disk_bytes_per_second: 1e12,
            },
        );
        let mut shallow = 0;
        let mut deep = 0;
        // The other conversation's write publishes once released, and only
        // then does that conversation's session end.
        let published = Arc::new((Mutex::new(false), Condvar::new()));
        let watch = {
            let published = published.clone();
            move |line: &str| {
                if line.contains("event=published tokens=300 ") {
                    *lock(&published.0) = true;
                    published.1.notify_all();
                }
            }
        };
        let log = capture_cache_log(
            || {
                let cache = ComponentTextCache::new(
                    runner.clone(),
                    2,
                    1 << 22,
                    Some(&disk),
                    false,
                    0,
                    false,
                )
                .expect("cache");
                let entered = gate.hold(true);
                queue_write(&runner, acquire(&cache, &other), &other);
                gate.await_reading(entered);
                let safety = Safety::new(&gate);
                shallow = queue_write(&runner, acquire(&cache, &prompt), &prompt);
                deep = queue_write(&runner, acquire(&cache, &deeper), &deeper);
                // The other conversation continues in place, so the third
                // takes this conversation's slot.
                let mut continued = other.clone();
                continued.extend([4, 5, 9]);
                let mut side = acquire(&cache, &continued);
                assert!(side.cached_tokens() == other.len() + 2 && !side.restored_from_disk());
                let check: CancellationCheck = Arc::new(|| false);
                let mut lease = cache
                    .acquire(&third, Some(&check), None, true, 0, true, true)
                    .expect("acquire")
                    .expect("not cancelled");
                assert_eq!(lease.cached_tokens(), 0);
                lease.invalidate();
                drop(lease);
                gate.hold(false);
                let (done, _) = published
                    .1
                    .wait_timeout_while(lock(&published.0), Duration::from_secs(10), |done| !*done)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                assert!(*done);
                drop(done);
                drop(safety);
                side.invalidate();
            },
            watch,
        );
        let waits = log_lines(&log, "event=disk_write_awaited");
        assert!(
            waits.len() == 1
                && contains(&waits[0], "tokens=512 own=0 writes=2 checkpoints=1 limit_ms=21 ")
                && contains(&waits[0], "outcome=timeout"),
            "{log}"
        );
        let incomplete = log_lines(&log, "event=persistence_incomplete");
        // Only this conversation's queued writes ended incomplete.
        assert_eq!(incomplete.len(), 2, "{log}");
        for id in [shallow, deep] {
            assert_eq!(
                incomplete
                    .iter()
                    .filter(|line| contains(line, &format!("checkpoint_id={id} "))
                        && contains(line, " reason=retired"))
                    .count(),
                1,
                "{log}"
            );
        }
        assert!(!log_lines(&log, "event=published tokens=300 ").is_empty(), "{log}");
        assert!(log_lines(&log, "event=disk_entry_evicted").is_empty(), "{log}");
    }
}

/// A cold acquire values another selection's queued write on its slot as
/// another conversation's write sharing no prefix with the prompt: a stock
/// arrival with the adapted writer's 512 tokens and input bytes waits
/// exactly as it does for a stock writer of other tokens, and restores
/// nothing (Gufo #1536, `ForeignWriteWaitsAsAnotherConversation`).
#[test]
fn foreign_write_waits_as_another_conversation() {
    let prompt = iota(512, 10);
    let other = iota(512, 3000);
    let snapshot =
        ResolvedLora { scales: Vec::new(), terms: Some(Arc::new(Vec::new())), identity: vec![1] };
    let selection = RequestLora::new(Some(Arc::new(snapshot)), None::<&FakeContext>);
    // The arrival's wait line from `tokens=` up to its duration.
    let run = |adapted: bool| {
        let temp = tempfile::tempdir().expect("temporary directory");
        let disk = disk(temp.path(), 1 << 24, 1);
        let gate = Arc::new(WriteGate::default());
        let runner = Arc::new(FakeRunner {
            row_bytes: 64,
            cost: Some(CostEstimate {
                d: 0.01,
                e: 0.0,
                ram_bytes_per_second: 1e12,
                disk_bytes_per_second: 1e12,
            }),
            ..FakeRunner::with_hooks(HeldWrites { gate: gate.clone(), engine: true })
        });
        let (mut cached, mut from_disk) = (usize::MAX, true);
        let log = capture_cache_log(
            || {
                // A loaded host may write slower than the 1.5 s cap.
                let _caps = WriteWaitTesting::new(Duration::from_secs(20));
                let cache = ComponentTextCache::new(
                    runner.clone(),
                    1,
                    1 << 22,
                    Some(&disk),
                    false,
                    0,
                    false,
                )
                .expect("cache");
                let (tokens, lora) = if adapted {
                    (&prompt, selection.clone())
                } else {
                    (&other, RequestLora::default())
                };
                let entered = gate.hold(true);
                let lease = cache
                    .acquire_claiming(
                        tokens, None, None, true, 0, true, true, None, None, 0, true, &lora,
                    )
                    .expect("acquire")
                    .expect("not cancelled");
                queue_write(&runner, lease, tokens);
                gate.await_reading(entered);
                let safety = Safety::new(&gate);
                // The wait's first cancellation check releases the write.
                let checks = Arc::new(AtomicUsize::new(0));
                let check: CancellationCheck = {
                    let (checks, gate) = (checks.clone(), gate.clone());
                    Arc::new(move || {
                        if checks.fetch_add(1, Ordering::SeqCst) >= 2 {
                            gate.hold(false);
                        }
                        false
                    })
                };
                let identity = if adapted { selection.selection().to_vec() } else { Vec::new() };
                let context = Arc::new(FakeContext { identity, ..FakeContext::default() });
                let mut arrival = cache
                    .acquire(&prompt, Some(&check), Some(context), true, 0, true, true)
                    .expect("acquire")
                    .expect("not cancelled");
                cached = arrival.cached_tokens();
                from_disk = arrival.restored_from_disk();
                arrival.invalidate();
                drop(arrival);
                drop(safety);
            },
            |_| {},
        );
        assert!(cached == 0 && !from_disk, "{log}");
        let waits = log_lines(&log, "event=disk_write_awaited");
        assert!(waits.len() == 1 && waits[0].contains("outcome=published"), "{log}");
        let from = waits[0].find("tokens=").expect("tokens");
        let to = waits[0].find(" waited_ms=").expect("waited_ms");
        waits[0][from..to].to_owned()
    };
    let control = run(false);
    assert!(control.starts_with("tokens=512 own=0 writes=2 checkpoints=1 "), "{control}");
    assert_eq!(run(true), control);
}
