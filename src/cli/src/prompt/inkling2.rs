//! `prompt` and `chat` for Inkling 2 Mini, whose provider has no driver of
//! its own (`RunRunnerPrompt`, `RunRunnerChat` and `LoadBackend` of Gufo's
//! `runner_cli.cpp`): the server's backend in-process, with one session of
//! `--context` tokens (0: the model's native context). With text adapters,
//! [`crate::text_lora::run_adapted`] loads it through [`load_backend`].

use std::path::Path;
use std::time::Instant;

use gufo_core::text::Error;
use gufo_core::text::lora::TextLoraOptions;
use gufo_inkling2::runner::Inkling2HostRunner;
use gufo_serve::scheduled_backend::ScheduledBackend;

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
/// a cycle), the vision projector of `--mmproj` and the text adapters of
/// `lora`, whose default scales requests apply.
pub(crate) fn load_backend(
    model: &str,
    max_context: u32,
    vision_model: &str,
    speculative: Result<SpeculativeConfig, String>,
    lora: &TextLoraOptions,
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
        crate::text_lora::one_session_backend(gufo_inkling2::runner::new(&options)?, lora)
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
        &TextLoraOptions::default(),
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
