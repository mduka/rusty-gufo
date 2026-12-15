//! `prompt` and `chat` for Inkling 2 Mini, whose provider has no driver of
//! its own (`RunRunnerPrompt`, `RunRunnerChat` and `LoadBackend` of Gufo's
//! `runner_cli.cpp`): the server's backend in-process, with one session of
//! `--context` tokens (0: the model's native context).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gufo_core::text::Error;
use gufo_inkling2::runner::Inkling2HostRunner;
use gufo_serve::pool::{TextRunnerPool, TextRunnerRamCacheOptions};
use gufo_serve::scheduled_backend::ScheduledBackend;
use gufo_serve::scheduler::TextSchedulerPolicy;

use super::PromptOptions;
use super::loom::{chat_on, loaded_backend, prompt_on};
use crate::exit::ExitCode;
use crate::speculative::SpeculativeConfig;

/// Whether the model is an Inkling 2 Mini GGUF.
pub(super) fn supports(options: &PromptOptions) -> bool {
    gufo_inkling2::runner::supports(Path::new(&options.model_path))
}

/// The server's backend with one session of `max_context` tokens
/// (`LoadBackend`), with the provider's speculative defaults (seven drafts
/// a cycle) and the vision projector of `--mmproj`.
pub(crate) fn load_backend(
    model: &str,
    max_context: u32,
    vision_model: &str,
    speculative: Result<SpeculativeConfig, String>,
    start: Instant,
) -> Option<ScheduledBackend<Inkling2HostRunner>> {
    let loaded = (|| {
        let speculative = speculative.map_err(Error::invalid)?;
        let options = crate::serve::inkling2_options(
            model,
            max_context,
            false,
            speculative.backend,
            &speculative.draft_model_path,
            DRAFT_TOKENS,
            vision_model,
        )?;
        let runner = gufo_inkling2::runner::new(&options)?;
        crate::serve::record_device_arch();
        let pool = TextRunnerPool::with_ram_cache(
            Arc::new(runner),
            1,
            None,
            TextRunnerRamCacheOptions::default(),
        )?;
        ScheduledBackend::new(Arc::new(pool), TextSchedulerPolicy::default())
    })();
    loaded_backend(loaded, model, start)
}

/// The provider's draft limit (`speculative_defaults`: the drafter's block
/// of seven proposals), which `prompt`, `chat` and `bench` use.
const DRAFT_TOKENS: u32 = 7;

fn load(options: &PromptOptions, start: Instant) -> Option<ScheduledBackend<Inkling2HostRunner>> {
    load_backend(
        &options.model_path,
        options.max_context,
        &options.vision_model_path,
        options.speculative(),
        start,
    )
}

pub(super) fn run_prompt(options: &PromptOptions, start: Instant) -> ExitCode {
    match load(options, start) {
        Some(backend) => prompt_on(&backend, options),
        None => ExitCode::from(1),
    }
}

pub(super) fn run_chat(options: &PromptOptions, start: Instant) -> ExitCode {
    match load(options, start) {
        Some(backend) => chat_on(&backend, options),
        None => ExitCode::from(1),
    }
}
