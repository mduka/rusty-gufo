//! Growth ahead of a prefill and the release of free segments (the user's
//! choice for Rust: grow ahead like C++ `GrowAhead`, keep free backing within
//! the grow-ahead target, release the rest and everything free after an idle
//! period). Ports the applicable `GrowAhead` cases of
//! `tests/cache/backing_test.cpp`: there is no commit before readiness.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gufo_cache::backing::{
    BackingPoolConfig, CommittedBackingPool, GROW_AHEAD_LONG_BYTES, GROW_AHEAD_SHORT_BYTES,
    IDLE_RELEASE, LONG_PREFILL_TOKENS, PageProvider, grow_ahead_target,
};
use gufo_cache::{
    HostMemory, Memory, ResourceCategory as Category, ResourceLedger, ResourceLimits, Result,
};

const BLOCK: usize = 64 << 10;
const SEGMENT_BLOCKS: usize = 4;
const SEGMENT: usize = SEGMENT_BLOCKS * BLOCK;
const SEGMENTS: usize = 8;
const METADATA: usize = 256 << 10;
const CAPACITY: usize = SEGMENTS * SEGMENT + METADATA;

/// Host pages whose commits can be held at a gate, counting commits and the
/// most that ran at once.
#[derive(Default)]
struct Gated {
    commits: AtomicUsize,
    active: AtomicUsize,
    max_active: AtomicUsize,
    closed: Mutex<bool>,
    opened: Condvar,
    entered: AtomicUsize,
}

impl Gated {
    fn close(&self) {
        *self.closed.lock().expect("gate") = true;
    }

    fn open(&self) {
        *self.closed.lock().expect("gate") = false;
        self.opened.notify_all();
    }

    fn wait_entered(&self, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.entered.load(Ordering::SeqCst) < count {
            assert!(Instant::now() < deadline, "commit never entered");
            std::thread::yield_now();
        }
    }
}

impl PageProvider for Gated {
    fn commit(&self, bytes: usize) -> Result<Arc<dyn Memory>> {
        self.entered.fetch_add(1, Ordering::SeqCst);
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(active, Ordering::SeqCst);
        let mut closed = self.closed.lock().expect("gate");
        while *closed {
            closed = self.opened.wait(closed).expect("gate");
        }
        drop(closed);
        self.commits.fetch_add(1, Ordering::SeqCst);
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(HostMemory::zeroed(bytes))
    }
}

struct Fixture {
    ledger: ResourceLedger,
    pages: Arc<Gated>,
    events: Arc<Mutex<Vec<String>>>,
    pool: CommittedBackingPool,
}

fn fixture(idle: Duration) -> Fixture {
    let ledger = ResourceLedger::new(ResourceLimits::new(CAPACITY, CAPACITY, 0, CAPACITY));
    let pages = Arc::new(Gated::default());
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let pool = CommittedBackingPool::new(
        &ledger,
        pages.clone(),
        BackingPoolConfig {
            ram_bytes: CAPACITY,
            block_bytes: BLOCK,
            metadata_headroom_bytes: METADATA,
            segment_bytes: SEGMENT,
            admit_segment: None,
            keep_segment: None,
            idle_release: Some(idle),
            on_event: Some(Arc::new(move |line: &str| {
                sink.lock().expect("events").push(line.to_owned());
            })),
            ..Default::default()
        },
    )
    .expect("pool");
    Fixture {
        ledger,
        pages,
        events,
        pool,
    }
}

fn free(ledger: &ResourceLedger) -> usize {
    ledger.snapshot().category(Category::BackingFree)
}

const LONG: Duration = Duration::from_secs(3600);

#[test]
fn targets() {
    assert_eq!(GROW_AHEAD_LONG_BYTES, 2 << 30);
    assert_eq!(GROW_AHEAD_SHORT_BYTES, 512 << 20);
    assert_eq!(IDLE_RELEASE, Duration::from_secs(30));
    assert_eq!(
        grow_ahead_target(LONG_PREFILL_TOKENS - 1),
        GROW_AHEAD_SHORT_BYTES
    );
    assert_eq!(
        grow_ahead_target(LONG_PREFILL_TOKENS),
        GROW_AHEAD_LONG_BYTES
    );
}

/// C++ `GrowAhead` startup case without the startup commit: nothing is
/// committed until a prefill asks; then growth reaches the target ahead of
/// captures, which find it ready.
#[test]
fn ahead_of_prefill() {
    let f = fixture(LONG);
    assert_eq!(f.pool.committed_bytes(), 0);
    assert_eq!(f.pages.commits.load(Ordering::SeqCst), 0);
    f.pool.grow_ahead(3 * SEGMENT);
    f.pool.wait_for_growth();
    assert_eq!(f.pool.committed_bytes(), 3 * SEGMENT);
    assert!(free(&f.ledger) >= 3 * SEGMENT);
    let block = f
        .pool
        .try_acquire(Category::PrivateState, SEGMENT)
        .expect("acquire");
    assert!(block.is_some());
    assert_eq!(
        f.pages.commits.load(Ordering::SeqCst),
        3,
        "no commit on the capture path"
    );
    assert!(f.events.lock().expect("events").iter().any(|line| {
        line.starts_with("schema=component-cache-v1 event=backing_prepared committed_bytes=")
    }));
}

/// C++ `GrowAhead` exact case: an exact target commits exactly that much; a
/// target already met, or beyond capacity, commits no more than capacity.
#[test]
fn exact_and_bounded() {
    let f = fixture(LONG);
    f.pool.grow_ahead(2 * SEGMENT);
    f.pool.wait_for_growth();
    assert_eq!(f.pages.commits.load(Ordering::SeqCst), 2);
    f.pool.grow_ahead(2 * SEGMENT);
    f.pool.wait_for_growth();
    assert_eq!(
        f.pages.commits.load(Ordering::SeqCst),
        2,
        "a met target grows nothing"
    );
    f.pool.grow_ahead(usize::MAX);
    f.pool.wait_for_growth();
    assert_eq!(
        f.pool.committed_bytes(),
        SEGMENTS * SEGMENT,
        "bounded by capacity"
    );
    assert_eq!(f.pages.commits.load(Ordering::SeqCst), SEGMENTS);
}

/// At most one grower runs; a second request while it runs returns at once.
/// A larger reserve asked while the grower still grows a smaller one raises
/// its target instead of being dropped (C++ `OnDemandBacking`'s raised
/// case); a smaller one afterwards grows nothing.
#[test]
fn one_grower() {
    let f = fixture(LONG);
    f.pages.close();
    f.pool.grow_ahead(4 * SEGMENT);
    f.pages.wait_entered(1);
    let started = Instant::now();
    f.pool.grow_ahead(6 * SEGMENT);
    f.pool.grow_ahead(6 * SEGMENT);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "a second grower waited"
    );
    f.pages.open();
    f.pool.wait_for_growth();
    assert_eq!(f.pages.max_active.load(Ordering::SeqCst), 1);
    assert_eq!(
        f.pool.committed_bytes(),
        6 * SEGMENT,
        "the larger target was followed"
    );
    f.pool.grow_ahead(4 * SEGMENT);
    f.pool.wait_for_growth();
    assert_eq!(f.pool.committed_bytes(), 6 * SEGMENT);
}

/// A restore's worker waits for the reserve without a lock: while it does,
/// and the grower still grows, the serving thread asks for more unblocked,
/// and the waiter returns once the raised reserve is committed (C++
/// `OnDemandBacking`'s waiting case).
#[test]
fn wait_while_growing_ahead() {
    let f = fixture(LONG);
    f.pool.wait_while_growing_ahead();
    f.pages.close();
    f.pool.grow_ahead(SEGMENT);
    f.pages.wait_entered(1);
    let waited = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            f.pool.wait_while_growing_ahead();
            waited.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        f.pool.grow_ahead(2 * SEGMENT);
        assert!(started.elapsed() < Duration::from_secs(2), "a raise waited");
        assert!(!waited.load(Ordering::SeqCst) && f.pool.committed_bytes() == 0);
        f.pages.open();
    });
    assert!(waited.load(Ordering::SeqCst));
    assert_eq!(f.pool.committed_bytes(), 2 * SEGMENT);
    f.pool.wait_while_growing_ahead();
}

/// A capture while the grower commits waits for that segment and uses it.
#[test]
fn capture_during_growth() {
    let f = fixture(LONG);
    f.pages.close();
    f.pool.grow_ahead(2 * SEGMENT);
    f.pages.wait_entered(1);
    std::thread::scope(|scope| {
        let capture = scope.spawn(|| {
            f.pool
                .try_acquire(Category::PrivateTail, BLOCK)
                .expect("acquire")
                .is_some()
        });
        std::thread::sleep(Duration::from_millis(50));
        f.pages.open();
        assert!(capture.join().expect("capture"));
    });
    f.pool.wait_for_growth();
    assert_eq!(f.pages.max_active.load(Ordering::SeqCst), 1);
    assert!(f.pages.commits.load(Ordering::SeqCst) <= 3);
    assert!(f.pool.committed_bytes() >= 2 * SEGMENT);
}

/// Segments whose payloads dropped stay committed while the server works,
/// also beyond the grow-ahead target (C++ keeps them; releasing beside
/// captures stalled them): only the idle release gives them back.
#[test]
fn kept_until_idle() {
    let f = fixture(LONG);
    f.pool.grow_ahead(2 * SEGMENT);
    f.pool.wait_for_growth();
    // Fill four segments: two grown ahead, two committed by captures.
    let held: Vec<_> = (0..4)
        .map(|_| {
            f.pool
                .try_acquire(Category::PrivateState, SEGMENT)
                .expect("acquire")
                .expect("block")
        })
        .collect();
    assert_eq!(f.pool.committed_bytes(), 4 * SEGMENT);
    drop(held);
    // Four free segments beyond a two-segment target: a capture and the
    // next prefill keep them all and commit nothing.
    let block = f
        .pool
        .try_acquire(Category::PrivateState, SEGMENT)
        .expect("acquire")
        .expect("block");
    drop(block);
    f.pool.grow_ahead(2 * SEGMENT);
    f.pool.wait_for_growth();
    assert_eq!(f.pool.committed_bytes(), 4 * SEGMENT);
    assert_eq!(free(&f.ledger), 4 * SEGMENT);
    assert_eq!(f.pages.commits.load(Ordering::SeqCst), 4);
    assert!(
        !f.events
            .lock()
            .expect("events")
            .iter()
            .any(|line| line.contains("event=backing_released"))
    );
    // The idle release (here called directly) returns every free segment.
    assert_eq!(f.pool.release_free(), 4 * SEGMENT);
    assert_eq!(f.pool.committed_bytes(), 0);
    assert_eq!(free(&f.ledger), 0);
}

/// After the idle period every fully free segment is released, and the kept
/// target is forgotten until the next prefill; a segment in use stays.
#[test]
fn idle_release() {
    let f = fixture(Duration::from_millis(60));
    f.pool.grow_ahead(3 * SEGMENT);
    f.pool.wait_for_growth();
    let held = f
        .pool
        .try_acquire(Category::PrivateState, BLOCK)
        .expect("acquire")
        .expect("block");
    // The committed size drops when the segments leave the pool; their
    // ledger charges and the event follow when the release completes.
    let released = |f: &Fixture| {
        f.events
            .lock()
            .expect("events")
            .iter()
            .filter(|line| line.contains("event=backing_released reason=idle"))
            .count()
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    while released(&f) == 0 {
        assert!(Instant::now() < deadline, "idle release never ran");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(f.pool.committed_bytes(), SEGMENT, "the held segment stays");
    assert!(f.events.lock().expect("events").iter().any(|line| {
        line.starts_with("schema=component-cache-v1 event=backing_released reason=idle segments=2")
    }));
    drop(held);
    // Activity re-arms the release; then the last segment goes too.
    f.pool.note_activity();
    let deadline = Instant::now() + Duration::from_secs(10);
    while released(&f) < 2 {
        assert!(Instant::now() < deadline, "idle release never ran again");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(f.pool.committed_bytes(), 0);
    assert_eq!(free(&f.ledger), 0);
}

/// The reserve committed before readiness: committed when `reserve`
/// returns and kept by the idle release (here called directly), which still
/// returns free segments beyond it, but none that would take free backing
/// below it.
#[test]
fn reserve_survives_idle_release() {
    let f = fixture(LONG);
    f.pool.reserve(2 * SEGMENT);
    assert_eq!(f.pool.committed_bytes(), 2 * SEGMENT);
    assert_eq!(free(&f.ledger), 2 * SEGMENT);
    f.pool.grow_ahead(5 * SEGMENT);
    f.pool.wait_for_growth();
    assert_eq!(f.pool.committed_bytes(), 5 * SEGMENT);
    let held = f
        .pool
        .try_acquire(Category::PrivateState, BLOCK)
        .expect("acquire")
        .expect("block");
    // Four free segments, but releasing a third would leave less than the
    // reserve free.
    assert_eq!(f.pool.release_free(), 2 * SEGMENT);
    assert_eq!(f.pool.committed_bytes(), 3 * SEGMENT);
    assert_eq!(free(&f.ledger), 3 * SEGMENT - BLOCK);
    drop(held);
    assert_eq!(f.pool.release_free(), SEGMENT);
    assert_eq!(f.pool.committed_bytes(), 2 * SEGMENT);
    assert_eq!(free(&f.ledger), 2 * SEGMENT);
    assert_eq!(f.pool.release_free(), 0, "the reserve stays");
}

/// Under host memory pressure the pool gives back whole free segments from
/// the top, the reserve included, up to about the bytes asked for; a held
/// block keeps its segment, and released backing grows back as captures need
/// it (Gufo #932, `CommittedBackingPool::Surrender` of pinned segments).
#[test]
fn surrender_releases_free_segments() {
    let f = fixture(LONG);
    f.pool.reserve(2 * SEGMENT);
    f.pool.grow_ahead(4 * SEGMENT);
    f.pool.wait_for_growth();
    assert_eq!(f.pool.committed_bytes(), 4 * SEGMENT);
    let held = f
        .pool
        .try_acquire(Category::PrivateState, BLOCK)
        .expect("acquire")
        .expect("block");
    assert_eq!(f.pool.surrender(0), 0, "nothing asked, nothing released");
    // A little more than one segment asked: whole segments go.
    assert_eq!(f.pool.surrender(SEGMENT + 1), 2 * SEGMENT);
    assert_eq!(f.pool.committed_bytes(), 2 * SEGMENT);
    // Below the reserve, but not the segment the held block keeps.
    assert_eq!(f.pool.surrender(usize::MAX), SEGMENT);
    assert_eq!(f.pool.committed_bytes(), SEGMENT);
    assert_eq!(free(&f.ledger), SEGMENT - BLOCK);
    assert!(
        f.events
            .lock()
            .expect("events")
            .iter()
            .any(|line| line.contains("event=backing_released reason=host_pressure"))
    );
    drop(held);
    assert_eq!(f.pool.surrender(usize::MAX), SEGMENT);
    assert_eq!(f.pool.committed_bytes(), 0);
    // Captures grow it back.
    let block = f
        .pool
        .try_acquire(Category::PrivateState, BLOCK)
        .expect("acquire")
        .expect("block");
    assert_eq!(f.pool.committed_bytes(), SEGMENT);
    drop(block);
}

/// Activity before the deadline postpones the idle release.
#[test]
fn activity_postpones_release() {
    let f = fixture(Duration::from_millis(400));
    f.pool.grow_ahead(SEGMENT);
    f.pool.wait_for_growth();
    for _ in 0..4 {
        std::thread::sleep(Duration::from_millis(150));
        f.pool.note_activity();
    }
    assert_eq!(f.pool.committed_bytes(), SEGMENT);
}
