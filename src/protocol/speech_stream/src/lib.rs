//! The `/v1/audio/speech/stream` WebSocket protocol: Gufo 0.39.0's
//! `src/protocol/speech_stream`, whose session (`config.rs`, `segments.rs`
//! and `session.rs`, with their tests) is taken verbatim, without the C ABI:
//! the server implements [`Host`] in Rust over its socket and speech
//! service, where Gufo passes C callbacks, and drives a [`Session`] with each
//! client text message. The session owns all protocol state.

#![forbid(unsafe_code)]

mod config;
mod segments;
mod session;
#[cfg(test)]
mod tests;

pub use config::Service;
pub use session::{Call, END, FAILED, Host, KEEP_READING, Session};
