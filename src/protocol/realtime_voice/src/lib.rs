//! OpenAI Realtime sessions: Gufo 0.39.0's `src/protocol/realtime_voice`,
//! whose sessions (`session.rs` and `transcription/` but `ffi.rs`, with their
//! tests) are taken verbatim, without the C ABI. The server runs the
//! transcription session (`/v1/realtime?intent=transcription`) through
//! [`transcription::ffi`], a safe Rust interface where Gufo's `ffi.rs` passes
//! C callbacks and handles. The ABI tests stay with the C ABI.

#![forbid(unsafe_code)]

// The spoken conversation session (`/v1/realtime` without an intent) is not
// served here (docs/development/PARITY.md); the file stays verbatim because
// the transcription session shares its constants and helpers.
#[allow(dead_code)]
mod session;
pub mod transcription;

pub use transcription::ffi::{GufoRealtimeVadEvent, RunFailure, Transcription, TranscriptionHost};
