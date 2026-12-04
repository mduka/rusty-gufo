//! Errors of the text-generation stack: model runners, the continuation
//! caches, the scheduler and the serving backends. The kinds mirror the C++
//! exception types (`std::invalid_argument`, `std::logic_error`,
//! `std::length_error`, `std::runtime_error`) plus the stable
//! `TextGenerationError` codes the HTTP layer maps to status codes.

use std::fmt;

/// `TextGenerationErrorCode`: failures with a stable wire code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GenerationErrorCode {
    QueueFull,
    ClientQueueFull,
    DeadlineExceeded,
    OutputLimit,
    OutputBackpressure,
    SchedulerStopping,
    ToolChoiceUnsatisfied,
    /// The GPU context can no longer run work, for example after a reset;
    /// only a new process recovers.
    DeviceLost,
    /// The scheduler thread panicked: no work runs any more, and only a new
    /// process recovers (the C++ server terminates in this case).
    SchedulerFailed,
    /// The host lacks the memory to admit the request now, for example while
    /// other processes leave it short of its reserve; retryable.
    InsufficientMemory,
    /// The request can never fit in the shared session state (Gufo #715).
    InsufficientMemoryPermanent,
    /// A running request was stopped to let others continue when the shared
    /// session state ran out (Gufo #715); retryable.
    MemoryPressure,
}

/// The client-facing message of [`GenerationErrorCode::DeviceLost`].
pub const DEVICE_LOST_MESSAGE: &str = "GPU context lost; restart required";

/// The client-facing message of [`GenerationErrorCode::SchedulerFailed`].
pub const SCHEDULER_FAILED_MESSAGE: &str = "text generation scheduler failed; restart required";

impl GenerationErrorCode {
    pub fn http_status(self) -> u16 {
        match self {
            Self::QueueFull | Self::ClientQueueFull => 429,
            Self::DeadlineExceeded => 408,
            Self::OutputLimit
            | Self::OutputBackpressure
            | Self::SchedulerStopping
            | Self::DeviceLost
            | Self::SchedulerFailed
            | Self::InsufficientMemory
            | Self::MemoryPressure => 503,
            Self::InsufficientMemoryPermanent => 507,
            Self::ToolChoiceUnsatisfied => 502,
        }
    }

    pub fn stable_code(self) -> &'static str {
        match self {
            Self::QueueFull => "queue_full",
            Self::ClientQueueFull => "client_queue_full",
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::OutputLimit => "output_limit",
            Self::OutputBackpressure => "output_backpressure",
            Self::SchedulerStopping => "scheduler_stopping",
            Self::ToolChoiceUnsatisfied => "tool_choice_unsatisfied",
            Self::DeviceLost => "device_lost",
            Self::SchedulerFailed => "scheduler_failed",
            Self::InsufficientMemory => "insufficient_memory",
            Self::InsufficientMemoryPermanent => "insufficient_memory_permanent",
            Self::MemoryPressure => "memory_pressure",
        }
    }

    pub fn retryable(self) -> bool {
        !matches!(
            self,
            Self::OutputLimit
                | Self::ToolChoiceUnsatisfied
                | Self::DeviceLost
                | Self::SchedulerFailed
                | Self::InsufficientMemoryPermanent
        )
    }

    /// Whether only a new process recovers: the server then reports the
    /// failure on every generation and health route and shuts down.
    pub fn requires_restart(self) -> bool {
        matches!(self, Self::DeviceLost | Self::SchedulerFailed)
    }

    /// The client-facing message of a failure that requires a restart.
    pub fn restart_message(self) -> Option<&'static str> {
        match self {
            Self::DeviceLost => Some(DEVICE_LOST_MESSAGE),
            Self::SchedulerFailed => Some(SCHEDULER_FAILED_MESSAGE),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// `std::invalid_argument`: the caller passed something unusable.
    InvalidArgument,
    /// `std::logic_error`: an operation in the wrong state, or unsupported.
    Logic,
    /// `std::length_error`: a sequence exceeds a context or capacity.
    Length,
    /// `std::runtime_error`: the model or the system failed.
    Runtime,
    /// `TextGenerationError`.
    Generation(GenerationErrorCode),
}

/// The sizes of a prompt that does not fit the context
/// (`core::PromptTooLong`). Surfaces that name them, such as Anthropic's
/// "prompt is too long: N tokens > M maximum", read them here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptTooLong {
    /// The prompt length, or a lower bound when tokenization stopped at the
    /// limit.
    pub tokens: usize,
    /// The longest prompt the context accepts.
    pub maximum: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
    /// A memory refusal's bytes (`TextGenerationError::required_bytes`,
    /// `remaining_bytes`), reported in the error and `usage.gufo`.
    required_bytes: Option<u64>,
    remaining_bytes: Option<u64>,
    prompt_too_long: Option<PromptTooLong>,
}

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            required_bytes: None,
            remaining_bytes: None,
            prompt_too_long: None,
        }
    }

    /// A length error for a prompt of `tokens` where the context accepts at
    /// most `maximum`; every caller that does not read the sizes sees an
    /// ordinary length error.
    pub fn prompt_too_long(tokens: usize, maximum: usize, message: impl Into<String>) -> Self {
        Self { prompt_too_long: Some(PromptTooLong { tokens, maximum }), ..Self::length(message) }
    }

    /// The sizes of a prompt that does not fit the context.
    pub fn too_long(&self) -> Option<PromptTooLong> {
        self.prompt_too_long
    }

    /// The error with a memory refusal's required and remaining bytes.
    pub fn with_memory(mut self, required: Option<u64>, remaining: Option<u64>) -> Self {
        self.required_bytes = required;
        self.remaining_bytes = remaining;
        self
    }

    pub fn required_bytes(&self) -> Option<u64> {
        self.required_bytes
    }

    pub fn remaining_bytes(&self) -> Option<u64> {
        self.remaining_bytes
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArgument, message)
    }

    pub fn logic(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Logic, message)
    }

    pub fn length(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Length, message)
    }

    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Runtime, message)
    }

    pub fn generation(code: GenerationErrorCode, message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Generation(code), message)
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The generation code, for errors that carry one.
    pub fn generation_code(&self) -> Option<GenerationErrorCode> {
        match self.kind {
            ErrorKind::Generation(code) => Some(code),
            _ => None,
        }
    }

    /// The message, as C++ `what()`.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A component-cache failure: exhaustion and allocation refusals are runtime
/// failures of the request, broken contracts logic errors.
impl From<gufo_cache::Error> for Error {
    fn from(error: gufo_cache::Error) -> Self {
        match error {
            gufo_cache::Error::InvalidArgument(message) => Self::invalid(message),
            gufo_cache::Error::Logic(message) => Self::logic(message),
            other => Self::runtime(other.to_string()),
        }
    }
}
