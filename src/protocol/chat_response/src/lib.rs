//! OpenAI Chat Completions, OpenAI Responses and Anthropic Messages
//! responses and their SSE events: Gufo 0.39.0's
//! `src/protocol/chat_response`, whose encoders (`anthropic.rs`, `chat.rs`, `format.rs`, `metrics.rs`,
//! `responses.rs`) are taken verbatim, without its C ABI (`lib.rs`). The
//! server calls them directly; every write goes through the caller's
//! `write`, which returns false once the client is gone.

#![forbid(unsafe_code)]

pub mod anthropic;
pub mod chat;
pub mod format;
pub mod metrics;
pub mod responses;

pub use anthropic::AnthropicOutput;
pub use chat::{ChatStream, FinishReason, NonStreamingInput, ToolCall, ToolDelta};
pub use metrics::Metrics;
pub use responses::{ResponsesConfig, ResponsesOutput};
