//! Gufo's demand-mapped state memory (`src/mem`, v0.36.0) in Rust: the
//! bookkeeping, without HIP.
//!
//! Sessions reserve their whole context as device addresses, but only the
//! rows they write take 2 MiB pages. The [`StateLedger`] counts what regions
//! promised, mapped and pooled, so every budget sized from free memory can
//! subtract the promise not committed yet ([`less_outstanding`]); the host
//! floors ([`host_free_floor_bytes`], [`can_create_pages_without_reclaim`])
//! say when a page may be made without reclaim and compaction. A model
//! declares its session state ([`StateDeclaration`]); a [`StateAccount`]
//! charges one session's pages, under the promise cap that [`fit_sessions`]
//! sets when more sessions are configured than fit, and a
//! [`StateReservation`] holds a request's budget before it lands on a
//! session. The [`RemapBarrier`] says when a device address that lost its
//! mapping may be mapped and used again.
//!
//! The device side (regions, the page pool, the lendable range of the RAM
//! cache, shared pages) is a backend: it implements [`LendableRange`] and
//! [`SharedRows`] and installs their factories and the barrier's device
//! drain. This crate holds no `unsafe` code and no device calls.

#![forbid(unsafe_code)]

pub mod account;
pub mod ledger;
pub mod lendable;
pub mod remap_barrier;
pub mod shared_rows;
pub mod state_declaration;

pub use account::{
    FitKind, RegionShape, SessionFit, StateAccount, StateReservation, TrimRows, fit_sessions,
};
pub use ledger::{
    PAGE_BYTES, StateLedger, StateMemoryTotals, background_floor_bytes,
    can_create_pages_without_reclaim, heap_covers_host, host_available_bytes, host_floor_bytes,
    host_free_bytes, host_free_floor_bytes, host_total_bytes, less_outstanding,
    parse_buddyinfo_page_blocks, parse_meminfo_available, parse_meminfo_free, round_up_to_page,
};
pub use lendable::{
    Decommitted, LendableRange, LendableRangeFactory, RestorePage, SelectPages,
    create_lendable_range, set_lendable_range_factory,
};
pub use remap_barrier::{DeviceWorkScope, RemapBarrier, RemapCounts};
pub use shared_rows::{
    SharedRows, SharedRowsFactory, SharedRowsView, create_shared_rows, set_shared_rows_factory,
};
pub use state_declaration::{
    ShapeError, StateBuffer, StateBufferId, StateBytes, StateDeclaration, StateKind,
};
