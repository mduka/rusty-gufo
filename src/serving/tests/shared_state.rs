//! Shared session state in the component cache (Gufo #715, the
//! `SharedStateReclaimWaitsForDiskWrites`,
//! `SharedStateReserveCreditsContinuedFrontier` and
//! `SharedStateReserveCreditsAdaptedFrontier` cases of
//! `tests/cli/component_text_cache_test.cpp`), in a process of its own: the
//! state ledger's promise cap is the process's, and every cache created
//! while it is set leases each slot once at load. The tests run one at a
//! time ([`serial`]).

mod component_fixture;
mod fake_cache;

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gufo_cache::Region;
use gufo_core::text::{Result, TextRunnerDescriptor, Token};
use gufo_mem::{PAGE_BYTES, RegionShape, StateAccount, StateLedger, StateReservation};
use gufo_serve::component_text_cache::{ComponentTextCache, StateClaim};
use gufo_serve::continuation_types::SnapshotPurpose;
use gufo_serve::pool::TextRunnerDiskCacheOptions;
use gufo_serve::text_lora::{RequestLora, ResolvedLora};

use component_fixture::{FakeContext, FakeResources, FakeRunner, Hooks, lock};

/// 1,024 tokens per page, 8 pages at full context.
const SHAPE: RegionShape =
    RegionShape { row_bytes: PAGE_BYTES / 1024, rows: 8192, segments: 1, segment_stride: 0 };

/// Holds the first observed-row copy of a disk write until released.
#[derive(Default)]
struct Gate {
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Gate {
    /// The first copy enters, tells the test, and waits for its release.
    fn enter(&self) {
        let mut state = lock(&self.state);
        if state.0 {
            return;
        }
        state.0 = true;
        self.changed.notify_all();
        let _ = self.changed.wait_timeout_while(state, Duration::from_secs(30), |state| !state.1);
    }

    fn wait_entered(&self, timeout: Duration) -> bool {
        let state = lock(&self.state);
        !self
            .changed
            .wait_timeout_while(state, timeout, |state| !state.0)
            .map_or(true, |(_, timeout)| timeout.timed_out())
    }

    fn release(&self) {
        lock(&self.state).1 = true;
        self.changed.notify_all();
    }
}

/// One test at a time shares session state: the promise cap is the
/// process's.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    lock(&LOCK)
}

/// Sessions with one region of `shape` each in an account; trims record the
/// rows they kept and unmap what those rows no longer need, as a region
/// does.
struct SharedHooks {
    gate: Arc<Gate>,
    accounts: Arc<Mutex<Vec<Arc<StateAccount>>>>,
    trims: Arc<Mutex<Vec<usize>>>,
    shape: RegionShape,
    max_context: u32,
}

impl SharedHooks {
    fn new(shape: RegionShape, max_context: u32) -> Self {
        Self {
            gate: Arc::default(),
            accounts: Arc::default(),
            trims: Arc::default(),
            shape,
            max_context,
        }
    }
}

impl Hooks for SharedHooks {
    fn descriptor(&self, _runner: &FakeRunner, base: TextRunnerDescriptor) -> TextRunnerDescriptor {
        TextRunnerDescriptor { max_context: self.max_context, ..base }
    }

    fn resources(
        &self,
        runner: &FakeRunner,
        resources: &mut FakeResources,
        _ledger: &gufo_cache::ResourceLedger,
        _ram: usize,
    ) -> Result<()> {
        let accounts = self.accounts.clone();
        let trims = self.trims.clone();
        let shape = self.shape;
        runner.adapter().set_slot_accounts(Arc::new(move || {
            let account = Arc::new(StateAccount::new(0));
            let weak = Arc::downgrade(&account);
            let trims = trims.clone();
            account.add_region(
                shape,
                1,
                Some(Arc::new(move |rows| {
                    lock(&trims).push(rows);
                    if let Some(account) = weak.upgrade() {
                        let keep = shape.page_bytes(rows);
                        let mapped = account.mapped_bytes();
                        if mapped > keep {
                            account.on_unmap(mapped - keep);
                        }
                    }
                })),
            );
            lock(&accounts).push(account.clone());
            Some(account)
        }));
        let gate = self.gate.clone();
        let copy = resources.copy_observed_rows.clone().expect("fake observed-row copy");
        resources.copy_observed_rows = Some(Arc::new(
            move |source: &Region, destination: &Region, stream: &mut dyn gufo_cache::Stream| {
                gate.enter();
                copy(source, destination, stream)
            },
        ));
        Ok(())
    }
}

fn iota(count: usize, first: Token) -> Vec<Token> {
    (0..count as Token).map(|i| first + i).collect()
}

/// Shared session state (Gufo #715): reclaiming state never fails a disk
/// write that reads a session's rows in place. Its rows stay mapped below
/// the write, and its frontier is dropped only after the write publishes,
/// so the conversation comes back from disk
/// (`SharedStateReclaimWaitsForDiskWrites`).
#[test]
fn shared_state_reclaim_waits_for_disk_writes() {
    let _serial = serial();
    const PAGE: usize = PAGE_BYTES;
    let ledger = StateLedger::process();
    assert!(ledger.charged_bytes() == 0 && ledger.promise_cap() == 0);
    ledger.set_promise_cap(7 * PAGE);
    let temp = tempfile::tempdir().expect("temporary directory");
    let disk = TextRunnerDiskCacheOptions {
        directory: temp.path().to_path_buf(),
        capacity_bytes: 1 << 20,
        staging_capacity_bytes: 8,
        min_checkpoint_step_tokens: 1,
        ..TextRunnerDiskCacheOptions::default()
    };
    let prompt = iota(5001, 10);
    let other = iota(3000, 20000);
    let hash;
    {
        let hooks = SharedHooks::new(SHAPE, 8192);
        let (gate, trims) = (hooks.gate.clone(), hooks.trims.clone());
        let runner = Arc::new(FakeRunner {
            rows_per_chunk: 64,
            row_backing_bytes: 64 * std::mem::size_of::<Token>(),
            ..FakeRunner::with_hooks(hooks)
        });
        let cache =
            ComponentTextCache::new(runner.clone(), 2, 1 << 24, Some(&disk), false, 0, true)
                .expect("component cache");
        assert!(cache.shared_state());
        let mut reservation = StateReservation::new(0);
        let mut lease = cache
            .acquire_claiming(
                &prompt,
                None,
                None,
                true,
                0,
                true,
                true,
                None,
                Some(StateClaim {
                    tokens: prompt.len(),
                    reservation: &mut reservation,
                    pinned_slot: &mut None,
                }),
                0,
                true,
                &RequestLora::default(),
            )
            .expect("acquire")
            .expect("not cancelled");
        let account = lease.state().expect("state").account().expect("an account");
        assert_eq!(account.charged_bytes(), 5 * PAGE);
        runner
            .adapter()
            .append(lease.state_mut().expect("state"), &prompt, &prompt)
            .expect("append");
        hash = runner.adapter().recurrent_hash(lease.state().expect("state"));
        // The region maps its five pages and one ahead.
        assert!(account.on_map(6 * PAGE));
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
        // The disk write reads the slot's rows in place and is held there.
        assert!(gate.wait_entered(Duration::from_secs(5)));
        let pending = cache
            .pending_publication(&prompt, None, &RequestLora::default(), 0)
            .expect("a pending publication");
        assert!(pending.checkpoint_id != 0);
        lease.commit(prompt.clone(), None, prompt.clone()).expect("commit");
        drop(lease);
        // As if a shorter request had since run on the session: its need is
        // below the rows the write still reads.
        assert!(account.set_need(1000));
        assert_eq!(ledger.chargeable_bytes(), PAGE);

        // Four pages for another prompt: the page past the write is
        // trimmed, but not the write's rows, and the frontier the write
        // reads stays.
        assert!(!cache.reclaim_state(
            4 * PAGE,
            &other,
            None,
            &RequestLora::default(),
            ComponentTextCache::<FakeRunner>::STATE_WRITE_WAIT,
            true,
            usize::MAX,
            false,
        ));
        {
            let trims = lock(&trims);
            assert!(!trims.is_empty());
            assert!(trims.iter().all(|&rows| rows >= prompt.len()));
        }
        assert_eq!(account.mapped_bytes(), 5 * PAGE);
        assert_eq!(ledger.chargeable_bytes(), 2 * PAGE);
        assert!(
            cache
                .pending_publication(&prompt, None, &RequestLora::default(), pending.checkpoint_id)
                .is_some()
        );
        // A lossless reclaim (a read-only request fitting beside a frontier,
        // Gufo #1773) skips that frontier even with no wait at all, instead
        // of dropping it with its write.
        assert!(!cache.reclaim_state(
            7 * PAGE,
            &other,
            None,
            &RequestLora::default(),
            Duration::ZERO,
            true,
            usize::MAX,
            true,
        ));
        assert_eq!(account.mapped_bytes(), 5 * PAGE);
        assert!(
            cache
                .pending_publication(&prompt, None, &RequestLora::default(), pending.checkpoint_id)
                .is_some()
        );

        // Once the write has published, the frontier goes too when the
        // whole budget is asked for.
        gate.release();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut reclaimed = false;
        while !reclaimed && Instant::now() < deadline {
            reclaimed = cache.reclaim_state(
                7 * PAGE,
                &other,
                None,
                &RequestLora::default(),
                ComponentTextCache::<FakeRunner>::STATE_WRITE_WAIT,
                true,
                usize::MAX,
                false,
            );
            if !reclaimed {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(reclaimed);
        assert!(
            cache
                .pending_publication(&prompt, None, &RequestLora::default(), pending.checkpoint_id)
                .is_none()
        );
        assert!(account.charged_bytes() == 0 && account.mapped_bytes() == 0);
        assert_eq!(ledger.chargeable_bytes(), 7 * PAGE);
    }
    assert_eq!(ledger.charged_bytes(), 0);
    ledger.set_promise_cap(0);
    // The conversation comes back from disk.
    let runner = Arc::new(FakeRunner {
        rows_per_chunk: 64,
        row_backing_bytes: 64 * std::mem::size_of::<Token>(),
        ..FakeRunner::default()
    });
    let cache = ComponentTextCache::new(runner.clone(), 1, 1 << 24, Some(&disk), false, 0, true)
        .expect("component cache");
    let lease = cache
        .acquire(&prompt, None, None, true, 0, true, true)
        .expect("acquire")
        .expect("not cancelled");
    assert!(lease.restored_from_disk() && lease.cached_tokens() == prompt.len());
    assert_eq!(runner.adapter().recurrent_hash(lease.state().expect("state")), hash);
}

/// Continuing a live frontier that already holds over half of the shared
/// state cap reserves only the incremental growth, pins that slot against
/// reclaim and cold assignment until its acquire takes it, releases the pin
/// when the ticket drops before that acquire, and reclaims the frontier when
/// reuse is off (Gufo #1673, #1716,
/// `SharedStateReserveCreditsContinuedFrontier`).
#[test]
fn shared_state_reserve_credits_continued_frontier() {
    let _serial = serial();
    const PAGE: usize = PAGE_BYTES;
    let shape = RegionShape { row_bytes: PAGE / 1000, rows: 8000, segments: 1, segment_stride: 0 };
    let ledger = StateLedger::process();
    assert!(ledger.charged_bytes() == 0 && ledger.promise_cap() == 0);
    ledger.set_promise_cap(8 * PAGE);
    {
        let hooks = SharedHooks::new(shape, 8000);
        // No disk writes here; a stray one would not wait.
        hooks.gate.release();
        let runner = Arc::new(FakeRunner::with_hooks(hooks));
        let cache = ComponentTextCache::new(runner.clone(), 2, 0, None, false, 0, false)
            .expect("component cache");
        assert!(cache.shared_state());
        let acquire =
            |prompt: &[Token],
             reuse: bool,
             tokens: usize,
             claim: &mut gufo_serve::component_text_cache::ReservedState| {
                cache
                    .acquire_claiming(
                        prompt,
                        None,
                        None,
                        reuse,
                        0,
                        true,
                        false,
                        None,
                        Some(StateClaim {
                            tokens,
                            reservation: &mut claim.reservation,
                            pinned_slot: &mut claim.pinned_slot,
                        }),
                        0,
                        true,
                        &RequestLora::default(),
                    )
                    .expect("acquire")
                    .expect("not cancelled")
            };
        let reserve = |bytes: usize, prompt: &[Token], reuse: bool| {
            cache.reserve_state(
                bytes,
                prompt,
                None,
                &RequestLora::default(),
                Duration::ZERO,
                reuse,
                usize::MAX,
                true,
            )
        };

        let turn1 = iota(5000, 100);
        {
            let mut claim1 = reserve(5 * PAGE, &turn1, true).expect("turn 1 fits");
            let mut lease1 = acquire(&turn1, true, turn1.len(), &mut claim1);
            runner
                .adapter()
                .append(lease1.state_mut().expect("state"), &turn1, &turn1)
                .expect("append");
            let account = lease1.state().expect("state").account().expect("an account");
            assert!(account.on_map(5 * PAGE));
            lease1.commit(turn1.clone(), None, turn1.clone()).expect("commit");
        }
        // The idle live frontier holds 5 pages; 3 remain chargeable.
        assert_eq!(ledger.chargeable_bytes(), 3 * PAGE);

        let mut turn2 = turn1.clone();
        turn2.extend(iota(1500, 10000));
        // 7 pages for the whole prompt, 5 already on the frontier: 2 pages.
        {
            let cancelled = reserve(7 * PAGE, &turn2, true).expect("turn 2 fits");
            assert!(cancelled.pinned_slot.is_some());
            assert_eq!(cancelled.reservation.bytes(), 2 * PAGE);
            assert_eq!(ledger.chargeable_bytes(), PAGE);
            // While pinned, neither the reclaimable bytes nor a reclaim for
            // another prompt touch the frontier.
            let cold = vec![99; 4000];
            assert_eq!(cache.reclaimable_state_bytes(), 0);
            assert!(!cache.reclaim_state(
                4 * PAGE,
                &cold,
                None,
                &RequestLora::default(),
                Duration::ZERO,
                true,
                usize::MAX,
                false,
            ));
            // Dropping the ticket, as a cancellation before the acquire
            // does, unpins the slot and returns the 2 pages.
        }
        assert_eq!(ledger.chargeable_bytes(), 3 * PAGE);
        assert_eq!(cache.reclaimable_state_bytes(), 5 * PAGE);

        // Admitting turn 2 continues the 5,000-token frontier without a
        // reclaim.
        let mut claim2 = reserve(7 * PAGE, &turn2, true).expect("turn 2 fits");
        assert!(claim2.pinned_slot.is_some());
        // A short cold acquire meanwhile takes the second slot instead of
        // the pinned one.
        {
            let short_cold = [777, 778];
            let mut side = reserve(PAGE, &short_cold, true).expect("a page fits");
            assert!(side.pinned_slot.is_none());
            let side_lease = acquire(&short_cold, true, short_cold.len(), &mut side);
            assert_eq!(side_lease.cached_tokens(), 0);
            let mut side_lease = side_lease;
            side_lease.commit(short_cold.to_vec(), None, short_cold.to_vec()).expect("commit");
        }
        let mut lease2 = acquire(&turn2, true, 7000, &mut claim2);
        assert_eq!(lease2.cached_tokens(), turn1.len());
        let account = lease2.state().expect("state").account().expect("an account");
        assert_eq!(account.charged_bytes(), 7 * PAGE);
        runner
            .adapter()
            .append(lease2.state_mut().expect("state"), &turn2[turn1.len()..], &turn2)
            .expect("append");
        assert!(account.on_map(2 * PAGE));
        lease2.commit(turn2.clone(), None, turn2.clone()).expect("commit");
        drop(lease2);

        // Without reuse of the same prefix, the reservation protects no
        // frontier and reclaims it, so the uncached request fits.
        let mut uncached = reserve(7 * PAGE, &turn2, false).expect("reclaimed");
        assert!(uncached.pinned_slot.is_none());
        let uncached_lease = acquire(&turn2, false, 7000, &mut uncached);
        assert_eq!(uncached_lease.cached_tokens(), 0);
    }
    assert_eq!(ledger.charged_bytes(), 0);
    // A read-only request keeps no frontier when it ends (Gufo #1773). It
    // first fits beside the frontier it matches by reclaiming another idle
    // session, so that frontier survives. With nothing else to reclaim it is
    // credited with the pinned frontier instead of waiting for state that
    // never frees.
    {
        let hooks = SharedHooks::new(shape, 8000);
        hooks.gate.release();
        let runner = Arc::new(FakeRunner::with_hooks(hooks));
        let cache = ComponentTextCache::new(runner.clone(), 2, 0, None, false, 0, false)
            .expect("component cache");
        let reserve = |bytes: usize, prompt: &[Token], capture: bool| {
            cache.reserve_state(
                bytes,
                prompt,
                None,
                &RequestLora::default(),
                Duration::ZERO,
                true,
                usize::MAX,
                capture,
            )
        };
        let acquire = |prompt: &[Token],
                       claim: &mut gufo_serve::component_text_cache::ReservedState,
                       capture: bool| {
            cache
                .acquire_claiming(
                    prompt,
                    None,
                    None,
                    true,
                    0,
                    true,
                    false,
                    None,
                    Some(StateClaim {
                        tokens: prompt.len(),
                        reservation: &mut claim.reservation,
                        pinned_slot: &mut claim.pinned_slot,
                    }),
                    0,
                    capture,
                    &RequestLora::default(),
                )
                .expect("acquire")
                .expect("not cancelled")
        };
        let commit = |tokens: &[Token], pages: usize| {
            let mut claim = reserve(pages * PAGE, tokens, true).expect("fits");
            assert!(claim.pinned_slot.is_none());
            let mut lease = acquire(tokens, &mut claim, true);
            assert_eq!(lease.cached_tokens(), 0);
            runner
                .adapter()
                .append(lease.state_mut().expect("state"), tokens, tokens)
                .expect("append");
            let account = lease.state().expect("state").account().expect("an account");
            assert!(account.on_map(pages * PAGE));
            lease.commit(tokens.to_vec(), None, tokens.to_vec()).expect("commit");
        };
        // The other session is older, so cold selection takes its slot.
        commit(&vec![55; 2000], 4);
        let conversation = iota(2000, 100);
        commit(&conversation, 2);
        assert_eq!(ledger.chargeable_bytes(), 2 * PAGE);

        let mut side = conversation.clone();
        side.push(42);
        {
            let mut claim = reserve(3 * PAGE, &side, false).expect("fits beside");
            assert!(claim.pinned_slot.is_none());
            assert_eq!(claim.reservation.bytes(), 3 * PAGE);
            let mut lease = acquire(&side, &mut claim, false);
            assert_eq!(lease.cached_tokens(), 0);
            lease.commit(side.clone(), None, side.clone()).expect("commit");
        }
        {
            let claim = reserve(7 * PAGE, &side, false).expect("credited");
            assert!(claim.pinned_slot.is_some());
            assert_eq!(claim.reservation.bytes(), 5 * PAGE);
        }
        // The conversation's next turn still continues its live frontier.
        let mut next = conversation.clone();
        next.push(43);
        let mut claim = reserve(3 * PAGE, &next, true).expect("fits");
        let lease = acquire(&next, &mut claim, true);
        assert_eq!(lease.cached_tokens(), conversation.len());
    }
    assert_eq!(ledger.charged_bytes(), 0);
    ledger.set_promise_cap(0);
}

/// An adapted conversation continuing its idle live frontier over half of
/// the shared state cap gets the same credit and pin as a stock one (Gufo
/// #1673), from its own selection's tree. Stock, also with inputs that carry
/// the selection's input bytes, and another selection with the same tokens
/// get neither: they reserve the whole state and reclaim the frontier, as
/// another conversation would (Gufo #1536,
/// `SharedStateReserveCreditsAdaptedFrontier`).
#[test]
fn shared_state_reserve_credits_adapted_frontier() {
    let _serial = serial();
    const PAGE: usize = PAGE_BYTES;
    let shape = RegionShape { row_bytes: PAGE / 1000, rows: 8000, segments: 1, segment_stride: 0 };
    let selection = |identity: u8| {
        let snapshot = ResolvedLora {
            scales: Vec::new(),
            terms: Some(Arc::new(Vec::new())),
            identity: vec![identity],
        };
        RequestLora::new(Some(Arc::new(snapshot)), None::<&FakeContext>)
    };
    let (own, stock, other) = (selection(1), RequestLora::default(), selection(2));
    // Stock inputs that carry the selection's input bytes.
    let carried =
        Arc::new(FakeContext { identity: own.selection().to_vec(), ..FakeContext::default() });
    let turn1 = iota(5000, 100);
    let mut turn2 = turn1.clone();
    turn2.extend(iota(1500, 10000));
    let side = [777, 778];
    let ledger = StateLedger::process();
    assert!(ledger.charged_bytes() == 0 && ledger.promise_cap() == 0);
    ledger.set_promise_cap(8 * PAGE);
    // Stock with the selection's input bytes first: without the partition
    // key it, not the selection, would take the credit.
    for (next, context) in
        [(&stock, Some(carried.clone())), (&own, None), (&stock, None), (&other, None)]
    {
        let hooks = SharedHooks::new(shape, 8000);
        hooks.gate.release();
        let runner = Arc::new(FakeRunner::with_hooks(hooks));
        let cache = ComponentTextCache::new(runner.clone(), 2, 0, None, false, 0, false)
            .expect("component cache");
        let acquire =
            |prompt: &[Token],
             context: Option<Arc<FakeContext>>,
             lora: &RequestLora,
             tokens: usize,
             claim: &mut gufo_serve::component_text_cache::ReservedState| {
                cache
                    .acquire_claiming(
                        prompt,
                        None,
                        context,
                        true,
                        0,
                        true,
                        false,
                        None,
                        Some(StateClaim {
                            tokens,
                            reservation: &mut claim.reservation,
                            pinned_slot: &mut claim.pinned_slot,
                        }),
                        0,
                        true,
                        lora,
                    )
                    .expect("acquire")
                    .expect("not cancelled")
            };
        let commit = |tokens: &[Token], lora: &RequestLora, pages: usize| {
            let mut claim = cache
                .reserve_state(
                    pages * PAGE,
                    tokens,
                    None,
                    lora,
                    Duration::ZERO,
                    true,
                    usize::MAX,
                    true,
                )
                .expect("fits");
            let mut lease = acquire(tokens, None, lora, tokens.len(), &mut claim);
            runner
                .adapter()
                .append(lease.state_mut().expect("state"), tokens, tokens)
                .expect("append");
            let account = lease.state().expect("state").account().expect("an account");
            assert!(account.on_map(pages * PAGE));
            lease.commit(tokens.to_vec(), None, tokens.to_vec()).expect("commit");
        };
        // The other selection's tree exists, with a one-page frontier of its
        // own beside the five-page one.
        commit(&side, &other, 1);
        commit(&turn1, &own, 5);
        assert_eq!(ledger.chargeable_bytes(), 2 * PAGE);
        let mut claim = cache
            .reserve_state(
                7 * PAGE,
                &turn2,
                context.as_deref(),
                next,
                Duration::ZERO,
                true,
                usize::MAX,
                true,
            )
            .expect("turn 2 fits");
        let credited = std::ptr::eq(next, &own);
        assert_eq!(claim.pinned_slot.is_some(), credited);
        assert_eq!(claim.reservation.bytes(), if credited { 2 } else { 7 } * PAGE);
        let lease = acquire(&turn2, context, next, 7000, &mut claim);
        assert_eq!(lease.cached_tokens(), if credited { turn1.len() } else { 0 });
    }
    assert_eq!(ledger.charged_bytes(), 0);
    ledger.set_promise_cap(0);
}
