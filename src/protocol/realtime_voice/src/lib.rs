//! OpenAI Realtime sessions: Gufo 0.43.0's `src/protocol/realtime_voice`,
//! whose sessions (`session.rs` and `transcription/` but `ffi.rs`, with their
//! tests) are taken verbatim, without the C ABI. The server runs the
//! transcription session (`/v1/realtime?intent=transcription`) through
//! [`transcription::ffi`], a safe Rust interface where Gufo's `ffi.rs` passes
//! C callbacks and handles. The ABI tests stay with the C ABI. The events for
//! segments with speakers (`transcription/segments.rs`) are rusty-gufo's own;
//! the verbatim files reach them at the lines marked `rusty-gufo:`.

#![forbid(unsafe_code)]

// The spoken conversation session (`/v1/realtime` without an intent) is not
// served here (docs/development/PARITY.md); the file stays verbatim because
// the transcription session shares its constants and helpers.
#[allow(dead_code)]
mod session;
pub mod transcription;

pub use transcription::ffi::{
    GufoRealtimeVadEvent, Known, NO_DELAY, NO_SPEAKERS, RunFailure, Segment, Transcription,
    TranscriptionHost,
};
