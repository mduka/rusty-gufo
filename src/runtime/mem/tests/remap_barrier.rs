//! Port of `tests/mem/remap_barrier_test.cpp`: the remap barrier's
//! bookkeeping on the CPU (which addresses are clean, which remaps wait for a
//! barrier, when it drains the device and flushes its translations, and how
//! other threads' device work is held back while one runs, with holds per
//! thread and counted as of gufo-org/gufo#1562: HoldsOthersBack with a
//! holding worker, HoldsPerThread, HoldsWaitForAPlace). Gufo's
//! AllocatesNothing would need a counting global allocator, `unsafe` this
//! crate may not hold; the holds live in fixed places here too. Whether the
//! device then reaches the new memory is the part of the region test and
//! the remap probes.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use gufo_mem::{DeviceWorkScope, RemapBarrier};

static DRAINS: AtomicI32 = AtomicI32::new(0);
static IN_DRAIN: AtomicBool = AtomicBool::new(false);
static ENTERED_DURING_DRAIN: AtomicI32 = AtomicI32::new(0);
static FLUSHES: AtomicI32 = AtomicI32::new(0);
static FLUSH_FAILURES: AtomicI32 = AtomicI32::new(0);
static DRAINS_AT_FLUSH: AtomicI32 = AtomicI32::new(0);

/// The barrier is process-wide: its tests run one at a time, as upstream's
/// run in one thread.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Returns at once, as a wait on an idle device does: a slow one would read
/// as work still running.
fn drain() -> bool {
    IN_DRAIN.store(true, Ordering::SeqCst);
    DRAINS.fetch_add(1, Ordering::SeqCst);
    IN_DRAIN.store(false, Ordering::SeqCst);
    true
}

/// A drain that may not wait here, as on a thread that captures a graph.
fn refused_drain() -> bool {
    false
}

/// Rust only: a settle whose drain is refused settles nothing (no address
/// clean, no note answered) and says so; the next settle with a drain that
/// runs does the work.
#[test]
fn a_refused_drain_settles_nothing() {
    let _serial = serial();
    RemapBarrier::set_device_drain(Some(refused_drain));
    let before = RemapBarrier::stats();
    let stamp = RemapBarrier::stamp();
    RemapBarrier::note_remap();
    assert!(!RemapBarrier::settle());
    assert!(!RemapBarrier::clean(stamp) && RemapBarrier::pending());
    let refused = RemapBarrier::stats();
    assert_eq!(refused.undrained, before.undrained + 1);
    assert_eq!(refused.settles, before.settles);
    // The gate is open again: another thread's work is not held back.
    let _work = DeviceWorkScope::new();
    drop(_work);
    RemapBarrier::set_device_drain(Some(drain));
    assert!(RemapBarrier::settle());
    assert!(RemapBarrier::clean(stamp) && !RemapBarrier::pending());
}

#[test]
fn stamps() {
    let _serial = serial();
    // An address that never had a mapping is clean.
    assert!(RemapBarrier::clean(0));
    let first = RemapBarrier::stamp();
    assert!(first != 0 && !RemapBarrier::clean(first) && !RemapBarrier::pending());
    RemapBarrier::note_remap();
    assert!(RemapBarrier::pending());
    let before = RemapBarrier::stats();
    let start = Instant::now();
    assert!(RemapBarrier::settle());
    // The barrier kept the device idle for its whole idle time.
    assert!(start.elapsed() >= Duration::from_micros(RemapBarrier::IDLE_MICROS));
    assert!(RemapBarrier::clean(first) && !RemapBarrier::pending());
    // What is unmapped afterwards waits for the next barrier.
    let second = RemapBarrier::stamp();
    assert!(second > first && !RemapBarrier::clean(second));
    let after = RemapBarrier::stats();
    assert_eq!(after.settles, before.settles + 1);
    assert!(after.micros >= before.micros + RemapBarrier::IDLE_MICROS);
    assert!(RemapBarrier::settle());
    assert!(RemapBarrier::clean(second));
}

#[test]
fn drains_before_and_after_the_idle_time() {
    let _serial = serial();
    RemapBarrier::set_device_drain(Some(drain));
    let before = DRAINS.load(Ordering::SeqCst);
    assert!(RemapBarrier::settle());
    // Once before the idle time and once after it, to find work still
    // running.
    assert!(DRAINS.load(Ordering::SeqCst) >= before + 2);
}

/// Notes the drains it follows and counts its calls; fails while
/// `FLUSH_FAILURES` is not 0 (counting a positive one down: attempts that
/// fail before one works; negative: all fail).
fn flush() -> bool {
    DRAINS_AT_FLUSH.store(DRAINS.load(Ordering::SeqCst), Ordering::SeqCst);
    FLUSHES.fetch_add(1, Ordering::SeqCst);
    let failures = FLUSH_FAILURES.load(Ordering::SeqCst);
    if failures > 0 {
        FLUSH_FAILURES.store(failures - 1, Ordering::SeqCst);
    }
    failures == 0
}

/// The barrier flushes the device's translations once per call, after the
/// idle time and its drains. A flush that keeps failing fails the call:
/// nothing it covers is clean or answered until a later call flushes
/// (`Flush`, gufo-org/gufo#1429).
#[test]
fn flushes_translations_after_the_idle_time() {
    let _serial = serial();
    RemapBarrier::set_device_drain(Some(drain));
    RemapBarrier::set_translation_flush(Some(flush));
    let flushes = || FLUSHES.load(Ordering::SeqCst);
    let start = flushes();
    let drained = DRAINS.load(Ordering::SeqCst);
    let before = RemapBarrier::stats();
    assert!(RemapBarrier::settle());
    assert_eq!(flushes(), start + 1);
    assert!(DRAINS_AT_FLUSH.load(Ordering::SeqCst) >= drained + 2);
    assert_eq!(RemapBarrier::stats().unflushed, before.unflushed);
    // One failed attempt: the next one flushes.
    FLUSH_FAILURES.store(1, Ordering::SeqCst);
    let retried = RemapBarrier::stamp();
    assert!(RemapBarrier::settle());
    assert_eq!(flushes(), start + 3);
    assert!(RemapBarrier::clean(retried));
    assert_eq!(RemapBarrier::stats().unflushed, before.unflushed);
    // Every attempt fails: the address stays dirty, the remap waits.
    FLUSH_FAILURES.store(-1, Ordering::SeqCst);
    let stamp = RemapBarrier::stamp();
    RemapBarrier::note_remap();
    let settled = RemapBarrier::settle();
    FLUSH_FAILURES.store(0, Ordering::SeqCst);
    assert!(!settled);
    assert_eq!(flushes(), start + 3 + RemapBarrier::FLUSH_ATTEMPTS as i32);
    assert!(!RemapBarrier::clean(stamp) && RemapBarrier::pending());
    assert_eq!(RemapBarrier::stats().unflushed, before.unflushed + 1);
    // The gate is open again: another thread's work is not held back.
    drop(DeviceWorkScope::new());
    // The next call that flushes settles both.
    assert!(RemapBarrier::settle());
    assert!(RemapBarrier::clean(stamp) && !RemapBarrier::pending());
    // Without a flush the barrier relies on the idle time alone.
    RemapBarrier::set_translation_flush(None);
    let flushed = flushes();
    assert!(RemapBarrier::settle());
    assert_eq!(flushes(), flushed);
    assert_eq!(RemapBarrier::stats().unflushed, before.unflushed + 1);
}

/// Stops the worker of a scope also when an assertion fails in it.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Device work another thread brackets never starts inside a barrier, and a
/// barrier waits for the work that is open when it begins; also when that
/// thread holds itself (`hold`), as a model's thread does between its
/// unmaps and its settle.
fn holds_others_back(hold: bool) {
    RemapBarrier::set_device_drain(Some(drain));
    let stop = AtomicBool::new(false);
    let scopes = AtomicI64::new(0);
    thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(Ordering::SeqCst) {
                if hold {
                    RemapBarrier::hold();
                }
                {
                    let _work = DeviceWorkScope::new();
                    if IN_DRAIN.load(Ordering::SeqCst) {
                        ENTERED_DURING_DRAIN.fetch_add(1, Ordering::SeqCst);
                    }
                    scopes.fetch_add(1, Ordering::SeqCst);
                }
                if hold {
                    RemapBarrier::release();
                }
                thread::yield_now();
            }
        });
        let stop_worker = StopOnDrop(&stop);
        while scopes.load(Ordering::SeqCst) < 100 {
            thread::yield_now();
        }
        let before = RemapBarrier::stats();
        for _ in 0..20 {
            let stamp = RemapBarrier::stamp();
            RemapBarrier::note_remap();
            assert!(RemapBarrier::settle());
            assert!(RemapBarrier::clean(stamp) && !RemapBarrier::pending());
            // The held worker resumes once the barrier ends. Barriers back to
            // back close the gate again before a waiter wakes, so give it the
            // chance.
            let resumed = scopes.load(Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(1);
            while scopes.load(Ordering::SeqCst) == resumed && Instant::now() < deadline {
                thread::yield_now();
            }
            assert!(scopes.load(Ordering::SeqCst) > resumed);
        }
        drop(stop_worker);
        // Whether each barrier found the device quiet depends on this
        // machine's scheduling; that all of them returned is the point.
        assert_eq!(RemapBarrier::stats().settles, before.settles + 20);
    });
    // The worker ran between barriers and was never inside one.
    assert_eq!(ENTERED_DURING_DRAIN.load(Ordering::SeqCst), 0);
}

#[test]
fn holds_others_back_without_and_with_their_hold() {
    let _serial = serial();
    holds_others_back(false);
    holds_others_back(true);
}

/// A hold keeps other threads' device work back until it is released, and
/// one that nobody releases ends by itself.
#[test]
fn hold_and_release() {
    let _serial = serial();
    let entered = AtomicBool::new(false);
    RemapBarrier::hold();
    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let _work = DeviceWorkScope::new();
            entered.store(true, Ordering::SeqCst);
        });
        thread::sleep(Duration::from_millis(5));
        assert!(!entered.load(Ordering::SeqCst));
        RemapBarrier::release();
        worker.join().unwrap();
    });
    assert!(entered.load(Ordering::SeqCst));
    // Released by a settle as well.
    entered.store(false, Ordering::SeqCst);
    RemapBarrier::hold();
    thread::scope(|scope| {
        let second = scope.spawn(|| {
            let _work = DeviceWorkScope::new();
            entered.store(true, Ordering::SeqCst);
        });
        assert!(RemapBarrier::settle());
        second.join().unwrap();
    });
    assert!(entered.load(Ordering::SeqCst));
    // Never released: the gate opens after the hold limit.
    RemapBarrier::hold();
    let start = Instant::now();
    thread::spawn(|| {
        let _work = DeviceWorkScope::new();
    })
    .join()
    .unwrap();
    assert!(start.elapsed() >= RemapBarrier::HOLD_LIMIT / 2);
    RemapBarrier::release();
}

/// A scope that never closes cannot hang the model: the barrier gives up
/// after a bounded wait and says so.
#[test]
fn bounded_wait() {
    let _serial = serial();
    RemapBarrier::enter();
    let before = RemapBarrier::stats();
    thread::spawn(RemapBarrier::settle).join().unwrap();
    assert!(RemapBarrier::stats().unquiet > before.unquiet);
    RemapBarrier::leave();
}

/// Another thread's release does not end this thread's hold.
#[test]
fn release_belongs_to_the_holder() {
    let _serial = serial();
    let entered = AtomicBool::new(false);
    RemapBarrier::hold();
    thread::scope(|scope| {
        scope.spawn(RemapBarrier::release).join().unwrap();
        let worker = scope.spawn(|| {
            let _work = DeviceWorkScope::new();
            entered.store(true, Ordering::SeqCst);
        });
        thread::sleep(Duration::from_millis(5));
        assert!(!entered.load(Ordering::SeqCst));
        RemapBarrier::release();
        worker.join().unwrap();
    });
    assert!(entered.load(Ordering::SeqCst));
}

/// Work another thread starts while this one holds, and when it started.
struct Worker<'scope> {
    entered: &'scope AtomicBool,
    at: &'scope Mutex<Option<Instant>>,
}

impl Worker<'_> {
    fn run(&self) {
        let _work = DeviceWorkScope::new();
        *self.at.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
        self.entered.store(true, Ordering::SeqCst);
    }

    fn started(&self) -> Instant {
        assert!(self.entered.load(Ordering::SeqCst));
        self.at.lock().unwrap_or_else(PoisonError::into_inner).expect("the worker started")
    }
}

/// Holds belong to their thread and count: another thread's settle or
/// release ends none of this thread's, a nested release not the outer hold,
/// release_all all of them. A thread that holds itself is not held back by
/// another thread's hold (`HoldsPerThread`).
#[test]
fn holds_per_thread() {
    let _serial = serial();
    // Releases this thread's last hold, begun at `held`, after a while: the
    // worker starts only then, unless the hold ran out first.
    let starts_after_release = |worker: &Worker<'_>, held: Instant, join: &dyn Fn()| {
        thread::sleep(Duration::from_millis(5));
        let released = Instant::now();
        RemapBarrier::release();
        join();
        let at = worker.started();
        assert!(released - held >= RemapBarrier::HOLD_LIMIT || at >= released);
    };
    for nested in [false, true] {
        let entered = AtomicBool::new(false);
        let at = Mutex::new(None);
        let worker = Worker { entered: &entered, at: &at };
        let held = Instant::now();
        RemapBarrier::hold();
        if nested {
            RemapBarrier::hold();
            RemapBarrier::release();
        } else {
            thread::spawn(|| {
                RemapBarrier::hold();
                assert!(RemapBarrier::settle());
                RemapBarrier::hold();
                RemapBarrier::release();
                RemapBarrier::release();
            })
            .join()
            .unwrap();
        }
        thread::scope(|scope| {
            let started = scope.spawn(|| worker.run());
            let started = Mutex::new(Some(started));
            starts_after_release(&worker, held, &|| {
                started.lock().unwrap().take().unwrap().join().unwrap();
            });
        });
    }
    // release_all ends a nested hold: work another thread started enters
    // after it, before the hold would have run out. Tried a few times, so
    // that a preempted try does not count; a hold that only runs out never
    // lets it in that early.
    let mut early = false;
    for _ in 0..20 {
        if early {
            break;
        }
        let entered = AtomicBool::new(false);
        let at = Mutex::new(None);
        let worker = Worker { entered: &entered, at: &at };
        let held = Instant::now();
        RemapBarrier::hold();
        RemapBarrier::hold();
        thread::scope(|scope| {
            let started = scope.spawn(|| worker.run());
            let released = Instant::now();
            RemapBarrier::release_all();
            started.join().unwrap();
            let at = worker.started();
            assert!(released - held >= RemapBarrier::HOLD_LIMIT || at >= released);
            early = at - held < RemapBarrier::HOLD_LIMIT;
        });
    }
    assert!(early);
    // Nothing left to end.
    RemapBarrier::release();
    // Two holding threads: the other one's work starts while this thread
    // renews its hold, which would keep it back all along.
    let entered = AtomicBool::new(false);
    RemapBarrier::hold();
    let early = thread::scope(|scope| {
        let other = scope.spawn(|| {
            RemapBarrier::hold();
            {
                let _work = DeviceWorkScope::new();
                entered.store(true, Ordering::SeqCst);
            }
            RemapBarrier::release();
        });
        let end = Instant::now() + Duration::from_secs(2);
        while !entered.load(Ordering::SeqCst) && Instant::now() < end {
            RemapBarrier::hold();
            thread::yield_now();
            RemapBarrier::release();
        }
        let early = entered.load(Ordering::SeqCst);
        RemapBarrier::release();
        other.join().unwrap();
        early
    });
    assert!(early);
}

/// With [`RemapBarrier::HOLDERS`] threads holding, another thread's hold
/// waits until one of their holds ends, unless they ran out first
/// (`HoldsWaitForAPlace`).
#[test]
fn holds_wait_for_a_place() {
    let _serial = serial();
    let holders = RemapBarrier::HOLDERS;
    let ready = AtomicUsize::new(0);
    let holding = AtomicUsize::new(0);
    let go = AtomicBool::new(false);
    let release = AtomicBool::new(false);
    let held_at = Mutex::new(None);
    let (start, released) = thread::scope(|scope| {
        for _ in 0..holders {
            scope.spawn(|| {
                ready.fetch_add(1, Ordering::SeqCst);
                while !go.load(Ordering::SeqCst) {
                    thread::yield_now();
                }
                RemapBarrier::hold();
                holding.fetch_add(1, Ordering::SeqCst);
                while !release.load(Ordering::SeqCst) {
                    thread::yield_now();
                }
                RemapBarrier::release();
            });
        }
        // All started before the holds begin, so that they run out only
        // after `start` plus the hold limit however slowly threads start.
        while ready.load(Ordering::SeqCst) < holders {
            thread::yield_now();
        }
        let start = Instant::now();
        go.store(true, Ordering::SeqCst);
        while holding.load(Ordering::SeqCst) < holders {
            thread::yield_now();
        }
        let another = scope.spawn(|| {
            RemapBarrier::hold();
            *held_at.lock().unwrap() = Some(Instant::now());
            RemapBarrier::release();
        });
        thread::sleep(Duration::from_millis(5));
        let released = Instant::now();
        release.store(true, Ordering::SeqCst);
        another.join().unwrap();
        (start, released)
    });
    let held = held_at.lock().unwrap().unwrap();
    assert!(released - start >= RemapBarrier::HOLD_LIMIT || held >= released);
}
