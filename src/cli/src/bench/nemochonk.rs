//! `gufo bench` for NemoChonk Nano (Mistral 5), whose provider has no driver
//! of its own (`RunRunnerBench`): the server's backend in-process with one
//! session at the model's native context, as `prompt` loads it.

use std::path::Path;
use std::time::Instant;

use super::CliOptions;
use super::loom::bench_on;
use crate::exit::ExitCode;

/// Whether the model is a NemoChonk Nano GGUF.
pub(super) fn supports(o: &CliOptions) -> bool {
    gufo_nemochonk_nano::runner::supports(Path::new(&*o.model_path.borrow()))
}

pub(super) fn run(o: &CliOptions, start: Instant) -> ExitCode {
    let model = o.model_path.borrow().clone();
    match crate::prompt::nemochonk::load_backend(&model, 0, "", o.speculative(), start) {
        Some(backend) => bench_on(&backend, o),
        None => ExitCode::from(1),
    }
}
