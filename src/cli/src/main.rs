//! The `gufo` command line (`main` in Gufo's `src/cli/main.cpp`): gufo-cli
//! parses every command line with clap and dispatches it to [`host::Cli`],
//! which runs `serve` (every modality), `arbiter`, `prompt`, `chat`,
//! `bench`, `eval`, `transcribe`, `probe`, `diagnose` and `model`, and
//! resolves `--model <ID>` naming an installed model.

#![forbid(unsafe_code)]

mod arbiter;
mod banner;
mod bench;
mod c_float;
mod diagnose;
mod exit;
mod gpu_queues;
mod host;
mod model;
mod prompt;
mod sampling_options;
mod serve;
mod serve_cli;
mod speculative;
mod text_lora;
mod transcribe;
mod video;

use std::os::unix::ffi::OsStringExt as _;

/// The semantic release version (`GUFO_RELEASE_VERSION` at build time).
const RELEASE_VERSION: &str = env!("GUFO_RELEASE_VERSION");
/// The source revision and provenance identity (`GUFO_REVISION` at build
/// time).
pub(crate) const REVISION: &str = env!("GUFO_REVISION");

fn main() -> std::process::ExitCode {
    // The arguments reach the parser byte for byte, as Gufo's `argv`.
    let args: Vec<Vec<u8>> = std::env::args_os().map(|arg| arg.into_vec()).collect();
    let args: Vec<&[u8]> = args.iter().map(Vec::as_slice).collect();
    let code = gufo_cli::dispatch(&args, &host::Cli);
    std::process::ExitCode::from(u8::try_from(code).unwrap_or(1))
}
