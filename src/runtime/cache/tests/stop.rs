//! Stop-aware waits and signals that do not poll.
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gufo_cache::Signal;
use gufo_cache::stop::{
    StopSource, StopToken, StopWake, wait_for_notified, wait_until, wait_until_notified,
};

/// Long enough that only a lost wakeup reaches it.
const HANG: Duration = Duration::from_secs(10);

#[derive(Default)]
struct Shared {
    ready: Mutex<bool>,
    changed: Condvar,
}

impl StopWake for Shared {
    fn wake(&self) {
        drop(self.ready.lock().unwrap());
        self.changed.notify_all();
    }
}

/// Busy-waits `micros` microseconds: racing tests vary when the other side
/// acts, from before the waiter starts to after it sleeps.
fn spin(micros: u64) {
    let until = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

/// Runs `f` on a thread; its result if it returns within [`HANG`].
fn within<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let _ = sender.send(f());
    });
    receiver.recv_timeout(HANG).ok()
}

/// Spawns a [`wait_until`] on `shared` that counts its predicate checks;
/// returns once the waiter sleeps (it released the mutex after a check).
fn blocked_waiter(
    shared: &Arc<Shared>,
    token: StopToken,
    checks: &Arc<AtomicUsize>,
) -> mpsc::Receiver<bool> {
    let (sender, receiver) = mpsc::channel();
    {
        let (shared, checks) = (shared.clone(), checks.clone());
        thread::spawn(move || {
            let guard = shared.ready.lock().unwrap();
            let (_guard, ready) = wait_until(&shared.changed, guard, &token, &shared, |ready| {
                checks.fetch_add(1, Ordering::SeqCst);
                *ready
            });
            let _ = sender.send(ready);
        });
    }
    let deadline = Instant::now() + HANG;
    while checks.load(Ordering::SeqCst) == 0 {
        assert!(Instant::now() < deadline, "the waiter never checked");
        thread::yield_now();
    }
    drop(shared.ready.lock().unwrap());
    receiver
}

/// A stop request wakes the registered wait; meanwhile it sleeps. Polling
/// the token every 1 ms would check the predicate about 50 times here.
#[test]
fn wait_until_wakes_on_stop_without_polling() {
    let shared = Arc::new(Shared::default());
    let source = StopSource::new();
    let checks = Arc::new(AtomicUsize::new(0));
    let waiter = blocked_waiter(&shared, source.token(), &checks);
    thread::sleep(Duration::from_millis(50));
    // One check before registering, one before sleeping, and at most one
    // spurious wakeup.
    let blocked = checks.load(Ordering::SeqCst);
    assert!(blocked <= 3, "{blocked} predicate checks while blocked: the wait polls");
    source.request_stop();
    assert_eq!(waiter.recv_timeout(HANG).ok(), Some(false), "a stop request ends the wait");
}

/// A notification of the condition still ends the wait as before.
#[test]
fn wait_until_wakes_when_ready() {
    let shared = Arc::new(Shared::default());
    let source = StopSource::new();
    let checks = Arc::new(AtomicUsize::new(0));
    let waiter = blocked_waiter(&shared, source.token(), &checks);
    *shared.ready.lock().unwrap() = true;
    shared.changed.notify_all();
    assert_eq!(waiter.recv_timeout(HANG).ok(), Some(true));
}

/// A stop requested while the waiter registers, checks or starts sleeping
/// is never lost.
#[test]
fn wait_until_never_misses_a_racing_stop() {
    for i in 0..1000 {
        let shared = Arc::new(Shared::default());
        let source = StopSource::new();
        let (sender, receiver) = mpsc::channel();
        {
            let (shared, token) = (shared.clone(), source.token());
            thread::spawn(move || {
                let guard = shared.ready.lock().unwrap();
                let _ = sender.send(wait_until(&shared.changed, guard, &token, &shared, |r| *r).1);
            });
        }
        spin(i % 200);
        source.request_stop();
        assert_eq!(receiver.recv_timeout(HANG).ok(), Some(false), "lost stop request");
    }
}

#[derive(Default)]
struct Wakes(AtomicUsize);

impl StopWake for Wakes {
    fn wake(&self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

static STATIC_WAKES: Wakes = Wakes(AtomicUsize::new(0));

/// A stop request runs each wake registered at that moment once; dropped
/// registrations and wakes whose owner is gone do not run.
#[test]
fn stop_runs_registered_wakes_once() {
    let source = StopSource::new();
    let token = source.token();
    let kept = Arc::new(Wakes::default());
    let unregistered = Arc::new(Wakes::default());
    let _kept = token.register(&kept);
    let _static = token.register_static(&STATIC_WAKES);
    drop(token.register(&unregistered));
    let _gone = {
        let gone = Arc::new(Wakes::default());
        token.register(&gone)
    };
    let _without_source = StopToken::none().register(&unregistered);
    source.request_stop();
    source.request_stop();
    assert_eq!(kept.0.load(Ordering::SeqCst), 1);
    assert_eq!(STATIC_WAKES.0.load(Ordering::SeqCst), 1);
    assert_eq!(unregistered.0.load(Ordering::SeqCst), 0);
    // Registering after the request runs nothing: the waiter checks the
    // token after registering.
    let _late = token.register(&kept);
    assert_eq!(kept.0.load(Ordering::SeqCst), 1);
}

/// A notification after `seen` ends a wait at once, also one sent before
/// it started; without one it sleeps to its deadline.
#[test]
fn signal_wait_ends_on_notification_or_deadline() {
    let signal = Signal::new();
    let seen = signal.epoch();
    signal.notify();
    assert!(signal.wait(seen, None, || true));
    let seen = signal.epoch();
    let start = Instant::now();
    assert!(!signal.wait(seen, Some(start + Duration::from_millis(30)), || true));
    assert!(start.elapsed() >= Duration::from_millis(30));
}

/// A notification wakes a sleeping waiter; nothing else does. A waiter
/// that polled every 1 ms would recheck its condition about 50 times here.
#[test]
fn signal_wakes_a_sleeping_waiter_without_polling() {
    let signal = Arc::new(Signal::new());
    let checks = Arc::new(AtomicUsize::new(0));
    let seen = signal.epoch();
    let (sender, receiver) = mpsc::channel();
    {
        let (signal, checks) = (signal.clone(), checks.clone());
        thread::spawn(move || {
            let notified = signal.wait(seen, None, || {
                checks.fetch_add(1, Ordering::SeqCst);
                true
            });
            let _ = sender.send(notified);
        });
    }
    let deadline = Instant::now() + HANG;
    while checks.load(Ordering::SeqCst) == 0 {
        assert!(Instant::now() < deadline, "the waiter never checked");
        thread::yield_now();
    }
    thread::sleep(Duration::from_millis(50));
    // One check before sleeping and at most one spurious wakeup.
    let blocked = checks.load(Ordering::SeqCst);
    assert!(blocked <= 2, "{blocked} checks while blocked: the wait polls");
    signal.notify();
    assert_eq!(receiver.recv_timeout(HANG).ok(), Some(true), "a notification ends the wait");
}

/// Notifications racing a waiter that read its epoch before are never lost,
/// and neither are stop requests racing [`Signal::wait_or_stop`].
#[test]
fn signal_never_misses_a_racing_notification_or_stop() {
    for stop in [false, true] {
        for i in 0..1000 {
            let signal = Arc::new(Signal::new());
            let source = StopSource::new();
            let seen = signal.epoch();
            let (sender, receiver) = mpsc::channel();
            {
                let (signal, token) = (signal.clone(), source.token());
                thread::spawn(move || {
                    let _ = sender.send(signal.wait_or_stop(seen, &token, None));
                });
            }
            spin(i % 200);
            if stop {
                source.request_stop();
            } else {
                signal.notify();
            }
            assert_eq!(receiver.recv_timeout(HANG).ok(), Some(!stop), "lost wakeup (stop: {stop})");
        }
    }
}

/// A stop request ends a signal wait that no notification would end.
#[test]
fn signal_wait_or_stop_ends_on_stop() {
    let signal = Arc::new(Signal::new());
    let source = StopSource::new();
    let token = source.token();
    let seen = signal.epoch();
    let waiter = {
        let signal = signal.clone();
        thread::spawn(move || signal.wait_or_stop(seen, &token, None))
    };
    thread::sleep(Duration::from_millis(20));
    source.request_stop();
    let waiter = within(move || waiter.join().unwrap());
    assert_eq!(waiter, Some(false), "a stop request ends the wait");
}

/// The stopping side notifies under the mutex; the waiter returns with
/// `ready` false.
#[test]
fn wait_until_notified_returns_on_stop() {
    let shared = Arc::new(Shared::default());
    let source = StopSource::new();
    let token = source.token();
    let waiter = {
        let shared = shared.clone();
        thread::spawn(move || {
            let guard = shared.ready.lock().unwrap();
            let (_guard, ready) = wait_until_notified(&shared.changed, guard, &token, |r| *r);
            ready
        })
    };
    thread::sleep(Duration::from_millis(20));
    source.request_stop();
    {
        let _guard = shared.ready.lock().unwrap();
        shared.changed.notify_all();
    }
    assert!(!waiter.join().unwrap());
}

#[test]
fn wait_until_notified_returns_when_ready() {
    let shared = Arc::new(Shared::default());
    let token = StopSource::new().token();
    let waiter = {
        let shared = shared.clone();
        thread::spawn(move || {
            let guard = shared.ready.lock().unwrap();
            let (_guard, ready) = wait_until_notified(&shared.changed, guard, &token, |r| *r);
            ready
        })
    };
    thread::sleep(Duration::from_millis(20));
    *shared.ready.lock().unwrap() = true;
    shared.changed.notify_all();
    assert!(waiter.join().unwrap());
}

/// Notifications do not end the wait (C++ `wait_for` with a false
/// predicate); a stop does.
#[test]
fn wait_for_notified_ignores_notifications_until_stop_or_timeout() {
    let shared = Arc::new(Shared::default());
    let token = StopSource::new().token();
    let start = Instant::now();
    let notifier = {
        let shared = shared.clone();
        thread::spawn(move || {
            for _ in 0..10 {
                thread::sleep(Duration::from_millis(5));
                shared.changed.notify_all();
            }
        })
    };
    let guard = shared.ready.lock().unwrap();
    drop(wait_for_notified(&shared.changed, guard, &token, Duration::from_millis(100)));
    assert!(start.elapsed() >= Duration::from_millis(100));
    notifier.join().unwrap();

    let source = StopSource::new();
    let token = source.token();
    let waiter = {
        let shared = shared.clone();
        thread::spawn(move || {
            let start = Instant::now();
            let guard = shared.ready.lock().unwrap();
            drop(wait_for_notified(&shared.changed, guard, &token, Duration::from_secs(60)));
            start.elapsed()
        })
    };
    thread::sleep(Duration::from_millis(20));
    source.request_stop();
    {
        let _guard = shared.ready.lock().unwrap();
        shared.changed.notify_all();
    }
    assert!(waiter.join().unwrap() < Duration::from_secs(30));
}
