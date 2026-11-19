//! Cooperative cancellation (C++ `std::stop_source`/`std::stop_token`).
//!
//! Waits that honour a token poll it besides their condition variable, at
//! most [`POLL`] apart, so a stop wakes them without a callback registry.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, MutexGuard, PoisonError};
use std::time::Duration;

/// Longest delay between a stop request and a waiting thread noticing it.
pub const POLL: Duration = Duration::from_millis(1);

#[derive(Debug, Clone, Default)]
pub struct StopSource {
    stopped: Arc<AtomicBool>,
}

impl StopSource {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn token(&self) -> StopToken {
        StopToken {
            stopped: Some(self.stopped.clone()),
        }
    }

    pub fn request_stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    pub fn stop_requested(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

/// A token that never stops by default.
#[derive(Debug, Clone, Default)]
pub struct StopToken {
    stopped: Option<Arc<AtomicBool>>,
}

impl StopToken {
    /// A token without a source.
    pub fn none() -> Self {
        Self::default()
    }

    pub fn stop_requested(&self) -> bool {
        self.stopped
            .as_ref()
            .is_some_and(|stopped| stopped.load(Ordering::Acquire))
    }

    pub fn stop_possible(&self) -> bool {
        self.stopped.is_some()
    }
}

/// Waits until `ready` holds or the token stops. Returns the guard and
/// whether `ready` holds (false: stopped first), like C++
/// `condition_variable_any::wait(lock, stop, pred)`.
pub fn wait_until<'a, T>(
    condvar: &Condvar,
    mut guard: MutexGuard<'a, T>,
    stop: &StopToken,
    mut ready: impl FnMut(&mut T) -> bool,
) -> (MutexGuard<'a, T>, bool) {
    loop {
        if ready(&mut guard) {
            return (guard, true);
        }
        if stop.stop_requested() {
            return (guard, false);
        }
        guard = if stop.stop_possible() {
            condvar
                .wait_timeout(guard, POLL)
                .unwrap_or_else(PoisonError::into_inner)
                .0
        } else {
            condvar.wait(guard).unwrap_or_else(PoisonError::into_inner)
        };
    }
}

/// [`wait_until`] without polling the token, for a thread that waits for
/// long stretches: polling would wake its core every [`POLL`], which on
/// Strix Halo keeps an otherwise sleeping CCD awake and takes package power
/// from the GPU. The stopping side requests the stop and then notifies
/// `condvar` while holding the mutex, as the stop callback that C++
/// `condition_variable_any` registers does; otherwise a stop that falls
/// between the waiter's check and its wait is lost.
pub fn wait_until_notified<'a, T>(
    condvar: &Condvar,
    guard: MutexGuard<'a, T>,
    stop: &StopToken,
    mut ready: impl FnMut(&mut T) -> bool,
) -> (MutexGuard<'a, T>, bool) {
    let mut guard = condvar
        .wait_while(guard, |inner| !ready(inner) && !stop.stop_requested())
        .unwrap_or_else(PoisonError::into_inner);
    let ready = ready(&mut guard);
    (guard, ready)
}

/// Waits `timeout` or until the token stops, without polling the token
/// (same contract as [`wait_until_notified`]). Notifications do not end the
/// wait, as in C++ `wait_for` with a false predicate.
pub fn wait_for_notified<'a, T>(
    condvar: &Condvar,
    guard: MutexGuard<'a, T>,
    stop: &StopToken,
    timeout: Duration,
) -> MutexGuard<'a, T> {
    condvar
        .wait_timeout_while(guard, timeout, |_| !stop.stop_requested())
        .unwrap_or_else(PoisonError::into_inner)
        .0
}

/// Waits up to `timeout` or until the token stops; spurious wakeups return
/// early, as C++ `wait_for` with a false predicate does on notification.
pub fn wait_for<'a, T>(
    condvar: &Condvar,
    guard: MutexGuard<'a, T>,
    stop: &StopToken,
    timeout: Duration,
) -> MutexGuard<'a, T> {
    if stop.stop_requested() {
        return guard;
    }
    let step = if stop.stop_possible() {
        timeout.min(POLL.max(timeout / 8))
    } else {
        timeout
    };
    let deadline = std::time::Instant::now() + timeout;
    let mut guard = guard;
    loop {
        let (next, result) = condvar
            .wait_timeout(guard, step)
            .unwrap_or_else(PoisonError::into_inner);
        guard = next;
        if !result.timed_out() || stop.stop_requested() || std::time::Instant::now() >= deadline {
            return guard;
        }
    }
}
