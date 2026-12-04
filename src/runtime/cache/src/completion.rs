//! Transfer completions and streams (`src/cache/{completion,stream}.hpp`).

use std::any::Any;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferResult {
    Succeeded,
    Failed,
}

/// `wait` must settle the operation, including on failure: no buffer access
/// may remain outstanding on return. `ready` does not advance or synchronize
/// work.
pub trait CompletionSignal: Send {
    fn ready(&self) -> bool;
    fn wait(&mut self) -> TransferResult;
}

/// Ownership of one transfer. Dropping it drains the work. Keep slots,
/// buffers and the stream alive until `wait` or drop completes; source data
/// must remain immutable during the transfer. Draining alone does not handle
/// a load failure: adapters latch failures independently of this handle, so
/// validation rejects discarded errors too.
pub struct Completion {
    signal: Option<Box<dyn CompletionSignal>>,
    result: Option<TransferResult>,
}

impl Completion {
    pub fn new(signal: Box<dyn CompletionSignal>) -> Self {
        Self {
            signal: Some(signal),
            result: None,
        }
    }

    /// A transfer that has already settled with `result`.
    pub fn settled(result: TransferResult) -> Self {
        Self {
            signal: None,
            result: Some(result),
        }
    }

    pub fn succeeded() -> Self {
        Self::settled(TransferResult::Succeeded)
    }

    pub fn ready(&self) -> bool {
        self.result.is_some() || self.signal.as_ref().is_none_or(|signal| signal.ready())
    }

    /// Repeated waits return the same result.
    pub fn wait(&mut self) -> TransferResult {
        if let Some(result) = self.result {
            return result;
        }
        let result = match self.signal.as_mut() {
            Some(signal) => signal.wait(),
            None => TransferResult::Failed,
        };
        self.result = Some(result);
        result
    }

    pub fn succeeded_after_wait(&mut self) -> bool {
        self.wait() == TransferResult::Succeeded
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

impl std::fmt::Debug for Completion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Completion")
            .field("result", &self.result)
            .finish_non_exhaustive()
    }
}

/// A transfer stream owned by the cache. Adapters may reject an incompatible
/// stream type (downcast through `Any`). Transfers on one stream are FIFO;
/// different streams have no implicit order. `synchronize` settles all
/// submitted work and reports any failure it drains.
pub trait Stream: Any + Send {
    fn synchronize(&mut self) -> TransferResult;
}

impl dyn Stream {
    pub fn downcast_mut<T: Stream>(&mut self) -> Option<&mut T> {
        let any: &mut dyn Any = self;
        any.downcast_mut::<T>()
    }
}

/// Leases a transfer stream; `None` while the pool is exhausted.
pub type StreamLease = Arc<dyn Fn() -> Option<Box<dyn Stream>> + Send + Sync>;

/// A stream whose work settles at submission: host copies, tests.
#[derive(Debug, Default)]
pub struct HostStream;

impl Stream for HostStream {
    fn synchronize(&mut self) -> TransferResult {
        TransferResult::Succeeded
    }
}
