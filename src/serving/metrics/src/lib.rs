//! Prometheus metrics of the server: Gufo 0.39.0's `src/serving/metrics`,
//! whose registry (`registry.rs`, `format.rs` and the tests of `tests.rs`)
//! is taken verbatim, without the C ABI: the server holds the [`Registry`]
//! and its [`Series`] directly, where Gufo's C++ wraps them in handles.

#![forbid(unsafe_code)]

mod format;
mod registry;

pub use registry::{Error, Family, Histogram, Kind, Registry, Series, Value};

#[cfg(test)]
mod tests;
