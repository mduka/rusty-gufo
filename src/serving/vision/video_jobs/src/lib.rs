//! The MiniMax H3 video job service of `gufo serve video`: admission against
//! the requested output, a bounded queue with one worker, job statuses,
//! cancellation and deletion, expiry after the artifact TTL, recovery of
//! completed jobs at startup, and the job directories with their path checks.
//! The host keeps the model ([`Host`]): it runs the generation and owns each
//! job's prompt and parameters.
//!
//! Gufo v0.42.0's `src/serving/vision/video_jobs` (#1598, #1944), every module
//! verbatim but for the lines marked `rusty-gufo:`, without its C interface
//! (`ffi.rs`, `include/gufo/video_jobs.h`) and the C++ service on top of it
//! (`cpp/`): `gufo-serve`'s `video_jobs` implements [`Host`] in Rust where
//! Gufo's C++ service passes callbacks. `storage::sha256_hex` hashes with the
//! workspace's sha2 0.10 instead of gufo-crypto.

#![forbid(unsafe_code)]

mod host;
mod model;
mod os;
mod service;
mod snapshot;
mod storage;
mod worker;

pub use host::{Generation, Host, HostFailed, LogLevel, Signals, Telemetry};
pub use model::{Output, Parameters, is_h3_model};
pub use service::{Content, Options, Refusal, Refused, Request, Service};
pub use snapshot::{Snapshot, Status};

#[cfg(test)]
mod tests;
