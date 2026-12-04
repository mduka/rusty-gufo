//! Event counts that waiters sleep on, where Gufo polls.
//!
//! A producer changes the state a waiter checks, then calls
//! [`Signal::notify`]. A waiter reads [`Signal::epoch`] before checking that
//! state and, when it must wait, sleeps in [`Signal::wait`] until a later
//! notification, its deadline or a stop request. A notification without
//! waiters costs two atomic operations, so producers notify on every change.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::stop::{StopToken, StopWake};

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The gate is a leaf: nothing else is locked while holding it.
pub struct Signal {
    epoch: AtomicU64,
    waiters: AtomicUsize,
    gate: Mutex<()>,
    changed: Condvar,
}

impl Default for Signal {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Signal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Signal").field("epoch", &self.epoch()).finish_non_exhaustive()
    }
}

impl Signal {
    pub const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            waiters: AtomicUsize::new(0),
            gate: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// The notifications so far. Read it before checking the state, then
    /// wait with it.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Announces a change, after its state is published.
    pub fn notify(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        // A waiter counts itself before it reads the epoch under the gate:
        // either it sees this notification or this sees it.
        if self.waiters.load(Ordering::SeqCst) != 0 {
            self.wake();
        }
    }

    /// Wakes the waiters to recheck their `waiting` condition, which the
    /// caller changed before.
    pub fn wake(&self) {
        drop(lock(&self.gate));
        self.changed.notify_all();
    }

    /// Sleeps until a notification after `seen`, until `waiting` turns
    /// false, or until `deadline`. `waiting` runs under the gate and may
    /// only read atomics; whoever turns it false calls [`Signal::wake`].
    /// Returns whether a notification after `seen` arrived.
    pub fn wait(&self, seen: u64, deadline: Option<Instant>, waiting: impl Fn() -> bool) -> bool {
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let mut gate = lock(&self.gate);
        while self.epoch.load(Ordering::SeqCst) == seen && waiting() {
            gate = match deadline {
                None => self.changed.wait(gate).unwrap_or_else(PoisonError::into_inner),
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    self.changed
                        .wait_timeout(gate, deadline - now)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0
                }
            };
        }
        drop(gate);
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        self.epoch.load(Ordering::SeqCst) != seen
    }

    /// [`Signal::wait`] that a stop request ends too.
    pub fn wait_or_stop(
        self: &Arc<Self>,
        seen: u64,
        stop: &StopToken,
        deadline: Option<Instant>,
    ) -> bool {
        let _registration = stop.register(self);
        self.wait(seen, deadline, || !stop.stop_requested())
    }
}

impl StopWake for Signal {
    fn wake(&self) {
        Signal::wake(self);
    }
}
