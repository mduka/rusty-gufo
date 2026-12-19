//! `gufo bench` for Inkling 2 Mini, whose provider has no driver of its own
//! (`RunRunnerBench`): the server's backend in-process with one session at
//! the model's native context, as `prompt` loads it.

use std::path::Path;
use std::time::Instant;

use gufo_core::text::lora::TextLoraOptions;

use super::CliOptions;
use super::loom::bench_on;
use crate::exit::ExitCode;

/// Whether the model is an Inkling 2 Mini GGUF.
pub(super) fn supports(o: &CliOptions) -> bool {
    gufo_inkling2::runner::supports(Path::new(&*o.model_path.borrow()))
}

pub(super) fn run(o: &CliOptions, start: Instant) -> ExitCode {
    let model = o.model_path.borrow().clone();
    let Some(backend) = crate::prompt::inkling2::load_backend(
        &model,
        0,
        "",
        o.speculative(),
        &TextLoraOptions::default(),
        start,
    ) else {
        return ExitCode::from(1);
    };
    bench_on(&backend, o)
}
