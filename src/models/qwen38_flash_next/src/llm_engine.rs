//! Qwen3.8-Flash-Next as an LLM engine of the host's runner: the `qwen4exp`
//! engine's ([`gufo_qwen4exp::llm_engine`]) with this model's traits and
//! operator table.

use gufo_core::text::Result;
use gufo_engine_runner::EngineRunner;
pub use gufo_qwen4exp::llm_engine::*;

use crate::runner::RunnerOptions;

/// The host's runner over the engine of `options`
/// (`CreateQwenFlashNextTextRunner`).
pub fn new(options: &RunnerOptions) -> Result<EngineRunner<Qwen4expEngine>> {
    gufo_qwen4exp::llm_engine::new(&crate::TRAITS, &crate::OPS, options)
}
