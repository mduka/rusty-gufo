//! The host side of a text engine ([`gufo_ext::TextEngine`]): the runner the
//! serving layer drives ([`EngineRunner`]) and the component-cache adapter
//! derived from the engine's inventory ([`InventoryAdapter`]).
//!
//! What every extension's runner and cache adapter repeated lives here once:
//! prefill stepping with layer groups and image encoding, next-token
//! selection with the device head, batching, the choice between speculation
//! rounds and shared passes, write guards before passes, captures, restores
//! and their checks.

#![forbid(unsafe_code)]

mod adapter;
pub mod gather;
mod runner;
mod slot;
#[cfg(feature = "testing")]
pub mod testing;

pub use adapter::{InventoryAdapter, backing_plan};
pub use runner::EngineRunner;
pub use slot::EngineSlot;
