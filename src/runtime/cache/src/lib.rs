//! Gufo's component cache (`src/cache`, v0.34.0) in Rust.
//!
//! A model describes its continuation state as components through an
//! [`Adapter`]: append rows shared chunk by chunk along an execution lineage,
//! window rows of sliding-window attention, and private state copied whole.
//! The cache retains checkpoints of those components in RAM (borrowing
//! completed rows from live slots until they are overwritten) and on disk,
//! finds the deepest usable checkpoint for a prompt, and decides what to
//! keep under byte and record pressure. Physical memory, streams and copies
//! come from a backing provider (the HIP one lives in gufo-hip); this crate
//! holds no `unsafe` code and no device calls.
//!
//! Design notes: `docs/development/KV-CACHE-INTERNALS.md`.

#![forbid(unsafe_code)]

pub mod adapter;
pub mod backing;
pub mod checkpoint;
pub mod completion;
pub mod cost;
pub mod device_arch;
pub mod disk;
pub mod error;
pub mod events;
pub mod identity;
pub mod ledger;
pub mod memory;
pub mod prefix_index;
pub mod resources;
pub mod retention;
pub mod signal;
pub mod slot;
pub mod stop;
pub mod streaming;
#[cfg(feature = "testing")]
pub mod testing;
mod token_trie;
pub mod types;

pub use adapter::{
    Adapter, BackingClass, CaptureScope, MutationGuard, RestoreSource, RestoredRows, SlotGuard,
};
pub use checkpoint::{
    Checkpoint, CheckpointChunk, CheckpointComponent, CheckpointId, CheckpointPurpose,
    CheckpointRequest, ChunkId, ChunkReference, ChunkReferences, ExecutionHistory, LineageId,
    Payload, PayloadRequest,
};
pub use completion::{
    Completion, CompletionSignal, HostStream, Stream, StreamLease, TransferResult,
};
pub use cost::CostEstimate;
pub use error::{Error, Result};
pub use events::{Event, EventKind, EventSink};
pub use identity::{Identity, InputIdentity, InputPrefix};
pub use ledger::{
    LedgerLockCost, LedgerStep, PersistencePin, ResourceAllocationInfo, ResourceCategory,
    ResourceCharge, ResourceLedger, ResourceLimits, ResourceReservation, ResourceSnapshot,
};
pub use memory::{HostMemory, Memory, OpaqueMemory, Region};
pub use prefix_index::{
    CandidateAvailability, ComponentAvailability, IndexEntryId, LiveFrontier, PrefixCandidate,
    PrefixIndex, PrefixLookup, PrefixQuery, SelectionReason,
};
pub use retention::{
    CaptureCandidate, CapturePlanRequest, Demotion, RetentionAction, RetentionEvent,
    RetentionEventSink, RetentionPolicy, RetentionPurpose, RetentionReason, RetentionRequest,
    grid_limit, plan_captures,
};
pub use signal::Signal;
pub use slot::{
    AssignedBacking, BorrowedRows, IdleSpillConfig, LeasedSlot, RowPin, SlotLease, SpillMetrics,
    acquire_slot,
};
pub use stop::{StopSource, StopToken};
pub use types::{
    BorrowedLocation, Capabilities, ComponentDescriptor, ComponentId, ComponentKind,
    ComponentPosition, Rows, SlotId, Token, first_chunk_row, has_rows, window_first_row,
};
