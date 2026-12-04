//! Port of `tests/mem/remap_barrier_test.cpp`: the remap barrier's
//! bookkeeping on the CPU (which addresses are clean, which remaps wait for a
//! barrier, when it drains the device and flushes its translations, and how
//! other threads' device work is held back while one runs). Whether the
//! device then reaches the new memory is the part of the region test and the
//! remap probes.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, Ordering};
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
/// barrier waits for the work that is open when it begins.
#[test]
fn holds_others_back() {
    let _serial = serial();
    RemapBarrier::set_device_drain(Some(drain));
    let stop = AtomicBool::new(false);
    let scopes = AtomicI64::new(0);
    thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(Ordering::SeqCst) {
                {
                    let _work = DeviceWorkScope::new();
                    if IN_DRAIN.load(Ordering::SeqCst) {
                        ENTERED_DURING_DRAIN.fetch_add(1, Ordering::SeqCst);
                    }
                    scopes.fetch_add(1, Ordering::SeqCst);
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
