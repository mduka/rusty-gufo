//! Cooperative cancellation (C++ `std::stop_source`/`std::stop_token`).
//!
//! A wait that honours a token registers a [`StopWake`] on it for as long as
//! it blocks, as C++ `condition_variable_any` registers a `stop_callback`:
//! [`StopSource::request_stop`] runs every registered wake, which locks the
//! mutex its waiters check the token under and notifies their condition
//! variable. No wait polls its token: on Strix Halo a thread that wakes every
//! millisecond keeps an otherwise sleeping CCD awake and takes package power
//! from the GPU.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Ends the waits of one condition variable for a stop request: locks the
/// mutex its waiters check the token under, then notifies it. Runs on the
/// stopping thread, outside the token's own lock, so that thread may hold
/// locks only that no waiter holds while it waits for the stopping thread.
pub trait StopWake: Send + Sync {
    fn wake(&self);
}

enum Registered {
    Shared(Weak<dyn StopWake>),
    Static(&'static dyn StopWake),
}

/// A registered wake, kept alive while it runs.
enum Live {
    Shared(Arc<dyn StopWake>),
    Static(&'static dyn StopWake),
}

#[derive(Default)]
struct Wakes {
    next: u64,
    registered: Vec<(u64, Registered)>,
}

/// The token's lock is a leaf: wakes run after it is released.
#[derive(Default)]
struct StopState {
    stopped: AtomicBool,
    wakes: Mutex<Wakes>,
}

impl std::fmt::Debug for StopState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StopState").field("stopped", &self.stopped).finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Default)]
pub struct StopSource {
    state: Arc<StopState>,
}

impl StopSource {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn token(&self) -> StopToken {
        StopToken { state: Some(self.state.clone()) }
    }

    /// Requests the stop, then runs the wakes registered at that moment;
    /// a wait that registers later sees the request before it blocks.
    pub fn request_stop(&self) {
        if self.state.stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        let live: Vec<Live> = lock(&self.state.wakes)
            .registered
            .iter()
            .filter_map(|(_, wake)| match wake {
                Registered::Shared(weak) => weak.upgrade().map(Live::Shared),
                Registered::Static(wake) => Some(Live::Static(*wake)),
            })
            .collect();
        // Each reference drops after its wake.
        for wake in live {
            match wake {
                Live::Shared(wake) => wake.wake(),
                Live::Static(wake) => wake.wake(),
            }
        }
    }

    pub fn stop_requested(&self) -> bool {
        self.state.stopped.load(Ordering::Acquire)
    }
}

/// A token that never stops by default.
#[derive(Debug, Clone, Default)]
pub struct StopToken {
    state: Option<Arc<StopState>>,
}

impl StopToken {
    /// A token without a source.
    pub fn none() -> Self {
        Self::default()
    }

    pub fn stop_requested(&self) -> bool {
        self.state.as_ref().is_some_and(|state| state.stopped.load(Ordering::Acquire))
    }

    pub fn stop_possible(&self) -> bool {
        self.state.is_some()
    }

    /// Runs `wake` on a stop request until the registration drops (C++
    /// `std::stop_callback`, except that it does not run at once on a token
    /// already stopped: register first, then check the token under the
    /// waiters' mutex). The token holds `wake` weakly.
    pub fn register<W: StopWake + 'static>(&self, wake: &Arc<W>) -> StopRegistration {
        let weak: Weak<dyn StopWake> = Arc::downgrade(wake) as Weak<dyn StopWake>;
        self.add(Registered::Shared(weak))
    }

    /// [`StopToken::register`] for a process-wide wake.
    pub fn register_static(&self, wake: &'static dyn StopWake) -> StopRegistration {
        self.add(Registered::Static(wake))
    }

    fn add(&self, wake: Registered) -> StopRegistration {
        let Some(state) = &self.state else {
            return StopRegistration { state: None, id: 0 };
        };
        let mut wakes = lock(&state.wakes);
        wakes.next += 1;
        let id = wakes.next;
        wakes.registered.push((id, wake));
        StopRegistration { state: Some(state.clone()), id }
    }
}

/// A registered [`StopWake`]; dropping it unregisters the wake. A stop
/// request running concurrently may still run it once.
#[must_use]
pub struct StopRegistration {
    state: Option<Arc<StopState>>,
    id: u64,
}

impl Drop for StopRegistration {
    fn drop(&mut self) {
        if let Some(state) = &self.state {
            let mut wakes = lock(&state.wakes);
            if let Some(at) = wakes.registered.iter().position(|(id, _)| *id == self.id) {
                wakes.registered.swap_remove(at);
            }
        }
    }
}

/// Waits until `ready` holds or the token stops. Returns the guard and
/// whether `ready` holds (false: stopped first), like C++
/// `condition_variable_any::wait(lock, stop, pred)`. While it blocks, `wake`
/// is registered on the token: it must lock `guard`'s mutex and notify
/// `condvar`.
pub fn wait_until<'a, T, W: StopWake + 'static>(
    condvar: &Condvar,
    mut guard: MutexGuard<'a, T>,
    stop: &StopToken,
    wake: &Arc<W>,
    mut ready: impl FnMut(&mut T) -> bool,
) -> (MutexGuard<'a, T>, bool) {
    if ready(&mut guard) {
        return (guard, true);
    }
    if stop.stop_requested() {
        return (guard, false);
    }
    // Registered under the waiters' mutex, before the check below: a stop
    // that misses the registration is seen by the check, and one that runs
    // the wake locks the mutex until this thread waits.
    let _registration = stop.register(wake);
    let mut guard = condvar
        .wait_while(guard, |inner| !ready(inner) && !stop.stop_requested())
        .unwrap_or_else(PoisonError::into_inner);
    let ready = ready(&mut guard);
    (guard, ready)
}

/// [`wait_until`] for a waiter whose stopping side notifies itself: it
/// requests the stop and then notifies `condvar` while holding the mutex,
/// as the stop callback that C++ `condition_variable_any` registers does;
/// otherwise a stop that falls between the waiter's check and its wait is
/// lost.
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

/// Waits `timeout` or until the token stops, with the stopping side's
/// notification of [`wait_until_notified`]. Notifications do not end the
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
