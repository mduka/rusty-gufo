//! Generated text parsed into reasoning, content and tool calls, streamed
//! piece by piece or whole, as the OpenAI-compatible and Messages endpoints
//! report them: Gufo 0.39.0's `src/serving/text/generation_parse`, whose
//! modules are taken verbatim, without its C ABI (`abi.rs`). Every marker comes from the
//! [`Host`], which the server implements in Rust and which also keeps the
//! Qwen call scanner, the registered dialect scanners and the tool grammar.

#![forbid(unsafe_code)]

pub mod args;
pub mod config;
pub mod events;
pub mod framing;
pub mod markers;
pub mod markup;
pub mod parse;
pub mod quote;
pub mod reasoning;
pub mod stream;
pub mod text;

#[cfg(test)]
mod tests;

pub use config::{Config, Error, Host, Initial, Markup, Mode, Reasoning, Tool, ToolChoice};
pub use events::{Event, Sink, Span};
pub use stream::Stream;
