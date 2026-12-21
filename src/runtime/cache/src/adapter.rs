//! The model contract of the component cache (`src/cache/adapter.hpp`).
//!
//! An adapter describes a model's continuation state as components (append
//! rows, window rows, private state) and moves them between its execution
//! slot and cache storage. In C++ a `Slot` object wraps the runner's state
//! across the extension ABI; here the adapter's [`Adapter::Slot`] is the
//! runner's state itself, executed through a [`crate::slot::SlotLease`].

use std::sync::Arc;

use crate::completion::{Completion, Stream};
use crate::error::{Error, Result};
use crate::identity::Identity;
use crate::memory::Region;
use crate::types::{Capabilities, ComponentDescriptor, ComponentId, ComponentPosition, Rows};

/// The cache's guard over rows that checkpoints may borrow from a slot. The
/// adapter calls it with the slot it guards, which the cache reads to
/// preserve borrowed rows.
pub trait MutationGuard<S>: Send + Sync {
    /// Called synchronously on the host, before invalidating execution or
    /// queuing any overwrite of `[first, end)`. Preservation copies and reader
    /// waits, across every stream, finish before return; no device-stream
    /// ordering is assumed. May refuse. Guard all ranges before changing
    /// components.
    fn before_overwrite(&self, slot: &S, id: ComponentId, first: Rows, end: Rows) -> Result<()>;

    /// Invalidation/destruction cannot refuse release. Preserves or retires
    /// every borrower and finishes all preservation transfers and readers
    /// before returning.
    fn before_release(&self, slot: &S, id: ComponentId, first: Rows, end: Rows);

    /// Called exactly once after a successful invalidation, even on an empty
    /// slot. All borrowers have been preserved or retired and all readers
    /// drained first.
    fn after_reset(&self) {}
}

/// The guard a slot receives at creation; it outlives nothing it guards.
pub type SlotGuard<S> = Arc<dyn MutationGuard<S>>;

/// What an adapter keeps while one capture reads a slot
/// ([`Adapter::begin_capture`]); dropping it ends the capture.
#[derive(Default)]
pub struct CaptureScope(Option<Box<dyn Send>>);

impl CaptureScope {
    /// A scope that drops `end` when the capture ends.
    pub fn new(end: impl Send + 'static) -> Self {
        Self(Some(Box::new(end)))
    }
}

impl std::fmt::Debug for CaptureScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("CaptureScope").field(&self.0.is_some()).finish()
    }
}

/// Rows `[first, end)` of an append component as a resident checkpoint keeps
/// them (`RestoreSource`, Gufo #1308): immutable bytes the caller pins for
/// the whole restore.
#[derive(Clone, Debug)]
pub struct RestoreSource {
    pub component: ComponentId,
    pub first: Rows,
    pub end: Rows,
    pub bytes: Region,
}

/// Rows a restore took without a load (`RestoredRows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestoredRows {
    pub component: ComponentId,
    pub first: Rows,
    pub end: Rows,
}

/// One pinned-host backing class: block size, block count and per-block host
/// metadata. Models own the arithmetic that fills it; the backing provider
/// commits what the plan asks for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackingClass {
    pub block_bytes: usize,
    pub blocks: usize,
    pub metadata_bytes: usize,
}

pub trait Adapter: Send + Sync + 'static {
    /// Model-owned execution storage: the runner's state. No execution or
    /// capture is permitted between [`Adapter::begin_restore`] and a
    /// successful [`Adapter::validate`].
    type Slot: Send + 'static;

    /// The slot may execute and be captured.
    fn is_valid(&self, slot: &Self::Slot) -> bool;

    /// Nonblocking hint for cold slot selection. A cancelled request may have
    /// restored its logical frontier while already-submitted device work
    /// drains.
    fn execution_complete(&self, _slot: &Self::Slot) -> bool {
        true
    }

    /// Host backing classes this adapter needs for `ram_bytes`. Adapters with
    /// pinned backing override it; the default reports none, so a resource
    /// provider rejects the adapter.
    fn backing_plan(&self, _ram_bytes: usize) -> Vec<BackingClass> {
        Vec::new()
    }

    /// An optional fixed model and mode estimate. Adapters without one keep
    /// the token-based behavior. Retention and capture thresholds stay
    /// token-based; the component cache uses the estimate only to bound how
    /// long a cold acquire waits for in-place disk writes, and without one
    /// it does not wait (Gufo #1480).
    fn cost(&self) -> Option<crate::cost::CostEstimate> {
        None
    }

    fn capabilities(&self) -> Capabilities;

    /// Stable for the adapter's lifetime; each ID is unique.
    ///
    /// A `WindowRows` component may keep its rows in a ring. Row numbers stay
    /// absolute: positions and transfers count every row since the start,
    /// never a ring offset. The ring holds at least `window_rows +
    /// rows_per_chunk - 1` rows, the most a checkpoint retains. Call
    /// [`MutationGuard::before_overwrite`] before evicting a row, as for any
    /// overwrite, because checkpoints may borrow it.
    /// [`Adapter::borrow_rows_view`] returns `None` for a range that wraps
    /// the ring.
    fn components(&self) -> &[ComponentDescriptor];

    fn compatibility_identity(&self) -> Identity;

    fn create_slot(&self, guard: SlotGuard<Self::Slot>) -> Result<Self::Slot>;

    fn positions(&self, slot: &Self::Slot) -> Vec<ComponentPosition>;

    /// Pure host query: strictly increasing token boundaries of the planned
    /// prefill passes, ending at `end`. No execution or state mutation.
    fn plan_prefill(&self, slot: &Self::Slot, first: Rows, end: Rows) -> Vec<Rows>;

    /// Optional pure host query: where an optional capture planned at
    /// `position`, inside a prefill pass of a prompt of `prompt` rows, goes.
    /// An adapter whose passes cost about as much split as whole (a streamed
    /// pass reads every uncached weight its rows use, however few they are)
    /// returns the nearest boundary at or before it that its runner captures
    /// in place, or 0 for none (`OptionalCaptureBoundary`, Gufo #2047).
    fn optional_capture_boundary(&self, _slot: &Self::Slot, position: Rows, _prompt: Rows) -> Rows {
        position
    }

    /// Optional pure host prediction for a supported in-pass checkpoint. The
    /// actual capture must expose these exact coherent positions.
    fn prefill_checkpoint_positions(
        &self,
        _slot: &Self::Slot,
        _boundary: Rows,
    ) -> Vec<ComponentPosition> {
        Vec::new()
    }

    /// Prepares one complete restore, including an exact shorter frontier. On
    /// the host, allocate/check capacity and guard every range that will be
    /// replaced while the old slot is still readable. Only then disable
    /// execution and allow loads. Refuse if any slot transfer is pending or a
    /// failure is latched.
    fn begin_restore(&self, slot: &mut Self::Slot, positions: &[ComponentPosition]) -> Result<()>;

    /// [`Adapter::begin_restore`] for a resident checkpoint, with where it
    /// keeps its complete chunks (`BeginSharedRestore`, Gufo #1308). An
    /// adapter whose storage can be shared takes rows from `sources` without
    /// a load (for example by mapping the pages that hold them) and returns
    /// them, in ascending order per component; the caller loads every other
    /// row as after `begin_restore`. Rows it returns are in place when this
    /// returns and count as loaded for [`Adapter::validate`]. The default
    /// takes none.
    fn begin_shared_restore(
        &self,
        slot: &mut Self::Slot,
        positions: &[ComponentPosition],
        sources: &[RestoreSource],
    ) -> Result<Vec<RestoredRows>> {
        let _ = sources;
        self.begin_restore(slot, positions)?;
        Ok(Vec::new())
    }

    /// Called once before a capture reads `slot` (its copies, borrowed views
    /// and host components). The caller holds the slot exclusively and runs
    /// no work on it until it drops the returned scope, after the capture's
    /// last transfer was submitted. An adapter may settle the work queued for
    /// the slot here, once, so that the capture's reads need no ordering of
    /// their own (Gufo synchronizes the slot's own stream per copy instead),
    /// and may complete work its execution deferred, leaving the state the
    /// capture reads equal in content (Gufo's Flash-Next applies its chained
    /// recurrent state). The default does nothing.
    fn begin_capture(&self, _slot: &mut Self::Slot) -> Result<CaptureScope> {
        Ok(CaptureScope::default())
    }

    /// Called at the commit of a live frontier that a capture beside the
    /// next request's admission reads: completes the work its execution
    /// deferred, which [`begin_capture`](Self::begin_capture) would
    /// otherwise complete there, leaving the state equal in content. Gufo's
    /// `Lease::Commit` reads the frontier's positions through the adapter's
    /// `CaptureState`, which applies Flash-Next's chained recurrent state
    /// (`MaterializeGdnBeside`). The default does nothing.
    fn materialize_frontier(&self, _slot: &mut Self::Slot) -> Result<()> {
        Ok(())
    }

    /// Transfers touch exactly the supplied range/buffer. Private state is
    /// copied whole; append rows use component-specific positions, never
    /// prompt length. Errors before submission return `Err`; once queued,
    /// transfer errors surface through [`Completion::wait`]. The adapter MUST
    /// latch any failed load, even when a completion's error is discarded.
    fn capture_private(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion>;

    fn copy_rows_out(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion>;

    /// Optional immutable view of a completed append range. Obtain it only
    /// during exclusive execution; retain a [`crate::slot::RowPin`] for every
    /// later transfer. The memory stays valid until the mutation/release
    /// guard drains its readers. [`Adapter::copy_rows_in`] must accept these
    /// views as well as host regions. `None` means the range cannot be
    /// borrowed.
    fn borrow_rows_view(
        &self,
        _slot: &Self::Slot,
        _id: ComponentId,
        _first: Rows,
        _end: Rows,
    ) -> Option<Region> {
        None
    }

    fn copy_rows_in(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion>;

    fn load_private(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion>;

    /// Bounded private-state serialization. Offsets address the descriptor's
    /// `state_bytes` representation; loads may arrive in non-overlapping
    /// pieces. Defaults support a whole buffer only. Continuation adapters
    /// override these for arbitrary pieces and validate complete coverage.
    fn capture_private_piece(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        if offset != 0 {
            return Err(Error::InvalidArgument("private capture requires piece support"));
        }
        self.capture_private(slot, id, destination, stream)
    }

    fn load_private_piece(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> Result<Completion> {
        if offset != 0 {
            return Err(Error::InvalidArgument("private restore requires piece support"));
        }
        self.load_private(slot, id, source, stream)
    }

    /// Requires an active restore; outside one, returns
    /// [`Error::Logic`] without changing the slot. Checks complete loads and
    /// exactly one position per component, not row-content integrity. Any
    /// failed load or false result since the last invalidation keeps this
    /// returning false, and latches failure.
    fn validate(&self, slot: &mut Self::Slot, positions: &[ComponentPosition]) -> Result<bool>;

    /// Returns false without changing the slot while any read/load is
    /// pending. Otherwise releases/retires borrowers, clears failure and
    /// restore metadata, and leaves a valid empty slot ready for cold
    /// prefill. Dropping the slot instead drains all outstanding transfers
    /// before the nonthrowing release path.
    fn invalidate(&self, slot: &mut Self::Slot) -> bool;
}
