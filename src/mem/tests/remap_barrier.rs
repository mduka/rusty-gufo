//! Port of `tests/mem/remap_barrier_test.cpp`: the remap barrier's
//! bookkeeping on the CPU (which addresses are clean, which remaps wait for a
//! barrier, and how other threads' device work is held back while one runs).
//! Whether the device then reaches the new memory is the region test's part.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use gufo_mem::{DeviceWorkScope, RemapBarrier};

static DRAINS: AtomicI32 = AtomicI32::new(0);
static IN_DRAIN: AtomicBool = AtomicBool::new(false);
static ENTERED_DURING_DRAIN: AtomicI32 = AtomicI32::new(0);
static FLUSHES: AtomicI32 = AtomicI32::new(0);
static FLUSH_WORKS: AtomicBool = AtomicBool::new(true);

/// The barrier is process-wide: its tests run one at a time, as upstream's
/// run in one thread.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Returns at once, as a wait on an idle device does: a slow one would read
/// as work still running.
fn drain() {
    IN_DRAIN.store(true, Ordering::SeqCst);
    DRAINS.fetch_add(1, Ordering::SeqCst);
    IN_DRAIN.store(false, Ordering::SeqCst);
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
    RemapBarrier::settle();
    // The barrier kept the device idle for its whole idle time.
    assert!(start.elapsed() >= Duration::from_micros(RemapBarrier::IDLE_MICROS));
    assert!(RemapBarrier::clean(first) && !RemapBarrier::pending());
    // What is unmapped afterwards waits for the next barrier.
    let second = RemapBarrier::stamp();
    assert!(second > first && !RemapBarrier::clean(second));
    let after = RemapBarrier::stats();
    assert_eq!(after.settles, before.settles + 1);
    assert!(after.micros >= before.micros + RemapBarrier::IDLE_MICROS);
    RemapBarrier::settle();
    assert!(RemapBarrier::clean(second));
}

#[test]
fn drains_before_and_after_the_idle_time() {
    let _serial = serial();
    RemapBarrier::set_device_drain(Some(drain));
    let before = DRAINS.load(Ordering::SeqCst);
    RemapBarrier::settle();
    // Once before the idle time and once after it, to find work still
    // running.
    assert!(DRAINS.load(Ordering::SeqCst) >= before + 2);
}

/// Counts its calls; reports a failed flush while `FLUSH_WORKS` is false.
fn flush() -> bool {
    FLUSHES.fetch_add(1, Ordering::SeqCst);
    FLUSH_WORKS.load(Ordering::SeqCst)
}

/// Rust only: a settle also flushes the device's translations, once, and
/// counts a flush that failed; the idle time still makes the address clean.
#[test]
fn flushes_translations_after_the_idle_time() {
    let _serial = serial();
    RemapBarrier::set_translation_flush(Some(flush));
    let before = RemapBarrier::stats();
    let flushes = FLUSHES.load(Ordering::SeqCst);
    let first = RemapBarrier::stamp();
    RemapBarrier::settle();
    assert_eq!(FLUSHES.load(Ordering::SeqCst), flushes + 1);
    assert!(RemapBarrier::clean(first));
    assert_eq!(RemapBarrier::stats().unflushed, before.unflushed);
    FLUSH_WORKS.store(false, Ordering::SeqCst);
    let second = RemapBarrier::stamp();
    RemapBarrier::settle();
    FLUSH_WORKS.store(true, Ordering::SeqCst);
    RemapBarrier::set_translation_flush(None);
    assert_eq!(FLUSHES.load(Ordering::SeqCst), flushes + 2);
    assert!(RemapBarrier::clean(second));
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
            RemapBarrier::settle();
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
        RemapBarrier::settle();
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
