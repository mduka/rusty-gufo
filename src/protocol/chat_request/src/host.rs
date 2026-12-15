//! The serving side of a decode: the `Host` trait the decoders call (Gufo
//! 0.39.0's `host.rs` without its implementation over the C callbacks of
//! `GufoChatHost`).

use crate::error::Outcome;

/// `GufoChatOp`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Model = 0,
    MaxTokens = 1,
    Stream = 2,
    IncludeUsage = 3,
    CachePrompt = 10,
    CachePersist = 11,
    ReturnProgress = 12,
    AddVisionId = 13,
    ReasoningEnabled = 14,
    ReasoningEffort = 15,
    PreserveThinking = 16,
    BudgetTokens = 17,
    ToolChoice = 18,
    ForcedToolName = 19,
    ParallelToolCalls = 20,
    ConstrainedTools = 21,
    NamespaceKey = 22,
    NamespaceValue = 23,
    CacheCapture = 25,
    Tool = 30,
    ToolDescription = 31,
    ToolParameters = 32,
    ToolDefinition = 33,
    SelectTool = 34,
    Message = 40,
    Content = 41,
    Name = 42,
    Thought = 43,
    ToolCallId = 44,
    Image = 45,
    ImageLow = 46,
    Call = 47,
    CallName = 48,
    Argument = 49,
    ArgumentValue = 50,
    Part = 51,
    Lora = 52,
}

/// `GufoChatHostField`: a C++ helper and the value it reads.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostField {
    ResponseFormat = 0,
    Stop = 1,
    Sampling = 2,
    Logprobs = 3,
    ResponsesOptions = 4,
    TextFormat = 5,
    MessagesOptions = 6,
    StopSequences = 7,
}

/// `GufoChatRole`: `tokenization::ChatRole`.
pub const ROLE_SYSTEM: i32 = 0;
pub const ROLE_DEVELOPER: i32 = 1;
pub const ROLE_USER: i32 = 2;
pub const ROLE_ASSISTANT: i32 = 3;
pub const ROLE_TOOL: i32 = 4;

/// `GufoChatEffort`: `ReasoningEffort`.
pub const EFFORT_MINIMAL: u8 = 0;
pub const EFFORT_LOW: u8 = 1;
pub const EFFORT_MEDIUM: u8 = 2;
pub const EFFORT_HIGH: u8 = 3;
pub const EFFORT_XHIGH: u8 = 4;
pub const EFFORT_MAX: u8 = 5;

/// `GufoChatToolChoice`: `ChatRequest::ToolChoice`.
pub const TOOL_CHOICE_AUTO: i32 = 0;
pub const TOOL_CHOICE_NONE: i32 = 1;
pub const TOOL_CHOICE_REQUIRED: i32 = 2;

/// What a decoder asks of C++. Helper failures with a message come back as
/// `Failure::Invalid`, which the caller turns into its rejection.
pub trait Host {
    fn serves_model(&mut self, name: &str) -> Outcome<bool>;
    fn read_image(&mut self, url: &[u8]) -> Outcome<u32>;
    fn compile_schema(&mut self, json: &[u8]) -> Outcome<()>;
    /// Runs the helper for `field` on `json`, or on an absent value.
    fn field(&mut self, field: HostField, argument: i32, json: Option<&[u8]>) -> Outcome<()>;
    fn emit(&mut self, op: Op, index: u32, integer: i64, text: &[u8]) -> Outcome<()>;
}
