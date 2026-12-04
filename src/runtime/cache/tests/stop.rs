//! Stop-aware waits that do not poll their token.
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gufo_cache::stop::{StopSource, wait_for_notified, wait_until_notified};

#[derive(Default)]
struct Shared {
    ready: Mutex<bool>,
    changed: Condvar,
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
    drop(wait_for_notified(
        &shared.changed,
        guard,
        &token,
        Duration::from_millis(100),
    ));
    assert!(start.elapsed() >= Duration::from_millis(100));
    notifier.join().unwrap();

    let source = StopSource::new();
    let token = source.token();
    let waiter = {
        let shared = shared.clone();
        thread::spawn(move || {
            let start = Instant::now();
            let guard = shared.ready.lock().unwrap();
            drop(wait_for_notified(
                &shared.changed,
                guard,
                &token,
                Duration::from_secs(60),
            ));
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
