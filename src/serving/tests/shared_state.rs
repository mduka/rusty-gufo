//! Shared session state in the component cache (Gufo #715, the
//! `SharedStateReclaimWaitsForDiskWrites` case of
//! `tests/cli/component_text_cache_test.cpp`), in a process of its own: the
//! state ledger's promise cap is the process's, and every cache created
//! while it is set leases each slot once at load.

mod component_fixture;
mod fake_cache;

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gufo_cache::Region;
use gufo_core::text::{Result, TextRunnerDescriptor, Token};
use gufo_mem::{PAGE_BYTES, RegionShape, StateAccount, StateLedger, StateReservation};
use gufo_serve::component_text_cache::{ComponentTextCache, StateClaim};
use gufo_serve::continuation_types::SnapshotPurpose;
use gufo_serve::pool::TextRunnerDiskCacheOptions;

use component_fixture::{FakeResources, FakeRunner, Hooks, lock};

/// 1,024 tokens per page, 8 pages at full context.
const SHAPE: RegionShape = RegionShape {
    row_bytes: PAGE_BYTES / 1024,
    rows: 8192,
    segments: 1,
    segment_stride: 0,
};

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
        let _ = self
            .changed
            .wait_timeout_while(state, Duration::from_secs(30), |state| !state.1);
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

/// Sessions with one 8-page region each in an account; trims record the
/// rows they kept and unmap what those rows no longer need, as a region
/// does.
struct SharedHooks {
    gate: Arc<Gate>,
    accounts: Arc<Mutex<Vec<Arc<StateAccount>>>>,
    trims: Arc<Mutex<Vec<usize>>>,
}

impl Hooks for SharedHooks {
    fn descriptor(&self, _runner: &FakeRunner, base: TextRunnerDescriptor) -> TextRunnerDescriptor {
        TextRunnerDescriptor {
            max_context: 8192,
            ..base
        }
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
        runner.adapter().set_slot_accounts(Arc::new(move || {
            let account = Arc::new(StateAccount::new(0));
            let weak = Arc::downgrade(&account);
            let trims = trims.clone();
            account.add_region(
                SHAPE,
                1,
                Some(Arc::new(move |rows| {
                    lock(&trims).push(rows);
                    if let Some(account) = weak.upgrade() {
                        let keep = SHAPE.page_bytes(rows);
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
        let copy = resources
            .copy_observed_rows
            .clone()
            .expect("fake observed-row copy");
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
        let hooks = SharedHooks {
            gate: Arc::default(),
            accounts: Arc::default(),
            trims: Arc::default(),
        };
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
                }),
            )
            .expect("acquire")
            .expect("not cancelled");
        let account = lease.state().expect("state").account().expect("an account");
        assert_eq!(account.charged_bytes(), 5 * PAGE);
        runner
            .adapter()
            .append(lease.state_mut().expect("state"), &prompt, &prompt)
            .expect("append");
        hash = runner
            .adapter()
            .recurrent_hash(lease.state().expect("state"));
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
            lease.publish_snapshot(prompt.clone(), Arc::new(snapshot), false),
            0
        );
        // The disk write reads the slot's rows in place and is held there.
        assert!(gate.wait_entered(Duration::from_secs(5)));
        let pending = cache
            .pending_publication(&prompt, None, 0)
            .expect("a pending publication");
        assert!(pending.checkpoint_id != 0);
        lease
            .commit(prompt.clone(), None, prompt.clone())
            .expect("commit");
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
            ComponentTextCache::<FakeRunner>::STATE_WRITE_WAIT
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
                .pending_publication(&prompt, None, pending.checkpoint_id)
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
                ComponentTextCache::<FakeRunner>::STATE_WRITE_WAIT,
            );
            if !reclaimed {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(reclaimed);
        assert!(
            cache
                .pending_publication(&prompt, None, pending.checkpoint_id)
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
    assert_eq!(
        runner
            .adapter()
            .recurrent_hash(lease.state().expect("state")),
        hash
    );
}
