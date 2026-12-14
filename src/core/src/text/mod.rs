//! The model-independent text-generation interface: chat input, errors and
//! the runner trait that serving drives.

mod chat;
mod error;
mod runner;

pub use chat::{
    ChatMessage, ChatRequest, ChatRole, ChatTool, ImageDetail, ImagePart, MessagePart,
    OutputGrammar, ReasoningEffort, ReasoningOptions, ToolArgument, ToolCall, ToolChoice,
};
pub use error::{
    DEVICE_LOST_MESSAGE, Error, ErrorKind, GenerationErrorCode, PromptTooLong, Result,
    SCHEDULER_FAILED_MESSAGE,
};
pub use runner::{
    BatchFallbackLog, BatchFallbacks, CacheLog, CancellationCheck, ComponentCacheResources,
    ContinuationInputPrefix, DeviceStatus, HOST_SNAPSHOT_HEADROOM_BYTES, HostMemorySample,
    InitialOutputState, NoPromptContext, PromptContext, ReasoningMarkup, ReasoningTags, Sampler,
    TextDecodeSelection, TextDecodeStep, TextExecutionPlan, TextExecutionPlanKind, TextModelRunner,
    TextPrefillPass, TextPrefillProgress, TextPrefillStep, TextPreparedPrompt, TextRunnerAdvance,
    TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor, TextRunnerMeasuredResources,
    TextRunnerNgramRows, TextRunnerResourceClaim, TextRunnerState, TextSchedulingProfile, Token,
    cgroup_available_bytes, component_cache_hooks, default_advance_batch, default_decode_batch,
    default_decode_step, find_placeholder_run, host_snapshot_budget_bytes,
    host_snapshot_ceiling_bytes, meminfo_available_bytes, meminfo_sample, prefix_input_identity,
    sample_host_meminfo, sample_host_memory, set_cache_log,
};
