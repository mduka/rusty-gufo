//! The model-independent text-generation interface: chat input, errors and
//! the runner trait that serving drives.

mod chat;
mod error;
mod host_budget;
pub mod lora;
mod runner;
mod tool_dialect;

pub use chat::{
    ChatMessage, ChatRequest, ChatRole, ChatTool, ImageDetail, ImagePart, MessagePart,
    OutputGrammar, ReasoningEffort, ReasoningOptions, ToolArgument, ToolCall, ToolChoice,
};
pub use error::{
    DEVICE_LOST_MESSAGE, Error, ErrorKind, GenerationErrorCode, PromptTooLong, Result,
    SCHEDULER_FAILED_MESSAGE,
};
pub use host_budget::{
    CgroupMemory, DrmClientGtt, GTT_CHARGE_PROBE_BYTES, GttChargeReading,
    HOST_SNAPSHOT_HEADROOM_BYTES, HostCeilingTerms, HostMemorySample, cgroup_available_bytes,
    drm_fdinfo_gtt, gtt_charged_to_cgroup, host_snapshot_budget_bytes, host_snapshot_ceiling_bytes,
    last_snapshot_ceiling_sample, meminfo_available_bytes, meminfo_sample, proc_meminfo_is_lxcfs,
    read_cgroup_memory, sample_host_meminfo, sample_host_memory,
};
pub use runner::{
    BatchFallbackLog, BatchFallbacks, CacheLog, CancellationCheck, ComponentCacheResources,
    ContinuationInputPrefix, DeviceStatus, InitialOutputState, NoPromptContext, PromptContext,
    ReasoningMarkup, ReasoningTags, Sampler, TextDecodeSelection, TextDecodeStep,
    TextExecutionPlan, TextExecutionPlanKind, TextModelRunner, TextPrefillPass,
    TextPrefillProgress, TextPrefillStep, TextPreparedPrompt, TextRunnerAdvance,
    TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor, TextRunnerMeasuredResources,
    TextRunnerNgramRows, TextRunnerResourceClaim, TextRunnerState, TextSchedulingProfile, Token,
    component_cache_hooks, default_advance_batch, default_decode_batch, default_decode_step,
    find_placeholder_run, prefix_input_identity, set_cache_log,
};
pub use tool_dialect::{DialectScan, ScannedArgument, ScannedCall, ToolDialect};
