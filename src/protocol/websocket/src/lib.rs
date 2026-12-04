//! The frames a WebSocket client sends (RFC 6455, section 5) and the
//! server's `Sec-WebSocket-Accept` key (section 4.2.2): Gufo 0.39.0's
//! `src/protocol/websocket`, whose `frames.rs` and `handshake.rs` are taken
//! verbatim, without its C ABI. The server's connection reads its frames
//! through `Reader` and owns the transport, the rest of the handshake and the
//! frames it sends.

#![forbid(unsafe_code)]

mod frames;
mod handshake;

pub use frames::{Event, INTERNAL_ERROR, INVALID_DATA, PROTOCOL_ERROR, Reader, TOO_BIG};
pub use handshake::{ACCEPT_LEN, accept_key};
