//! The frames a WebSocket client sends (RFC 6455, section 5): Gufo 0.35.0's
//! `src/core/websocket`, whose `frames.rs` is taken verbatim, without its C
//! ABI. The server's connection reads its frames through `Reader` and owns
//! the transport, the handshake and the frames it sends.

#![forbid(unsafe_code)]

mod frames;

pub use frames::{Event, INTERNAL_ERROR, INVALID_DATA, PROTOCOL_ERROR, Reader, TOO_BIG};
