//! The host of gufo-cli's dispatcher: what Gufo's C++ side does once
//! gufo-cli has parsed a command line (Gufo 0.40.0's `src/cli/main.cpp` and
//! `src/cli/cli_host.cpp`), over this binary's commands. Each typed request
//! becomes the command's own options here, with the checks Gufo's host makes
//! after its parser; the commands rusty-gufo does not port are refused.

use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt as _;
use std::path::PathBuf;

use gufo_cli::provider::Declared;
use gufo_cli::{Registry, bench, decide, diagnose, prompt, rusty_gufo, serve, speak, transcribe};

use crate::serve_cli::Gemma4Options;
use crate::{RELEASE_VERSION, REVISION};

/// Where `gufo eval` finds the pinned suite: the source tree's copy while it
/// exists, else the installed one (Gufo's `GUFO_EVAL_SOURCE_DATA` and
/// `GUFO_EVAL_INSTALLED_DATA`).
const EVAL_SOURCE_DATA: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/eval/antirez-ds4.json");
const EVAL_INSTALLED_DATA: &str = "/usr/local/share/gufo/eval/antirez-ds4.json";

/// A command-line value as text; invalid UTF-8 is replaced.
pub fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// A command-line value as a path, byte for byte.
pub fn path(bytes: &[u8]) -> PathBuf {
    PathBuf::from(OsString::from_vec(bytes.to_vec()))
}

/// A refusal of what this build does not port: `Error: <message>`, exit 2.
fn refuse(message: &str) -> i32 {
    eprintln!("Error: {message} (docs/development/PARITY.md)");
    2
}

/// The options the built-in models declare for `command`, as Gufo lists an
/// installed extension's (`ProviderOptions::Describe`): Gemma 4's for the
/// text commands.
pub fn provider_options(command: &[u8]) -> Vec<Declared> {
    let option = |name: &str, hint: &str, description: &str| Declared {
        name: name.as_bytes().to_vec(),
        boolean: false,
        hint: hint.as_bytes().to_vec(),
        description: description.as_bytes().to_vec(),
    };
    let calibration = option(
        "--draft-calibration",
        "VALUE",
        "Where the calibrated policy learns: shared or request (exact seeded replay; default: \
         shared) (gemma4)",
    );
    let trace = option(
        "--draft-trace",
        "PATH",
        "Append one JSON line per MTP verification cycle to this file (gemma4)",
    );
    let image_tokens = option(
        "--image-tokens",
        "N",
        "Soft tokens per image: 70, 140, 280, 560 or 1120 (default: 280) (gemma4)",
    );
    let prefill_weights = option(
        "--prefill-weights",
        "VALUE",
        "Prefill copies of the projections: off, compact or decoded (default: off) (gemma4)",
    );
    match command {
        b"serve" | b"prompt" | b"chat" => vec![calibration, trace, image_tokens, prefill_weights],
        b"bench" => vec![calibration, trace, prefill_weights],
        _ => Vec::new(),
    }
}

/// A provider option's integer as Gufo's `ext::ParseOptions` reads it
/// (`std::from_chars`: an optional `-`, then digits only).
fn provider_integer(value: &str) -> Option<i64> {
    if value.starts_with('+') {
        return None;
    }
    value.parse().ok()
}

/// Gemma 4's options from the provider tokens (`--name=value`) the
/// command line gave, the last of each winning (`ext::ParseOptions`).
pub fn gemma4_options(tokens: &[Vec<u8>]) -> Result<Gemma4Options, String> {
    let mut options = Gemma4Options::default();
    for token in tokens {
        let token = text(token);
        let (name, value) = token.split_once('=').unwrap_or((&token, ""));
        match name {
            "--draft-calibration" => options.draft_calibration = value.to_owned(),
            "--draft-trace" => options.draft_trace = value.to_owned(),
            "--prefill-weights" => options.prefill_weights = value.to_owned(),
            "--image-tokens" => {
                options.image_tokens = Some(
                    provider_integer(value)
                        .ok_or_else(|| format!("invalid value for {name}: {value}"))?,
                );
            }
            _ => {}
        }
    }
    Ok(options)
}

/// The `gufo` binary's host.
pub struct Cli;

impl gufo_cli::Host for Cli {
    fn release_version(&self) -> &[u8] {
        RELEASE_VERSION.as_bytes()
    }

    fn revision(&self) -> &[u8] {
        REVISION.as_bytes()
    }

    fn eval_source_data(&self) -> &[u8] {
        EVAL_SOURCE_DATA.as_bytes()
    }

    fn eval_installed_data(&self) -> &[u8] {
        EVAL_INSTALLED_DATA.as_bytes()
    }

    fn print_banner(&self, options: &[&[u8]]) {
        let options: Vec<String> = options.iter().map(|option| text(option)).collect();
        crate::banner::print_startup_banner(RELEASE_VERSION, &options);
    }

    /// Every model is built in: there are no extension modules to report.
    fn print_extension_diagnostics(&self) {}

    fn diagnose(&self, request: &diagnose::Request) -> i32 {
        crate::diagnose::run(request).code()
    }

    fn extension(&self, _: &[&[u8]]) -> i32 {
        refuse("gufo extension is not ported: every model is built into gufo")
    }

    fn model(&self, args: &[&[u8]]) -> i32 {
        let args: Vec<String> = args.iter().map(|arg| text(arg)).collect();
        crate::model::run(&args).code()
    }

    fn resolve_models(&self, args: &[&[u8]]) -> Result<Vec<Vec<u8>>, i32> {
        let Some((program, rest)) = args.split_first() else {
            return Ok(Vec::new());
        };
        let given: Vec<String> = rest.iter().map(|arg| text(arg)).collect();
        let resolved = crate::model::resolve_arguments(given.clone()).map_err(|error| {
            eprintln!("Error: {error}");
            1
        })?;
        let mut args = vec![program.to_vec()];
        if resolved.len() == given.len() {
            // Arguments the resolution kept stay byte for byte.
            for ((raw, before), after) in rest.iter().zip(&given).zip(resolved) {
                args.push(if *before == after { raw.to_vec() } else { after.into_bytes() });
            }
        } else {
            args.extend(resolved.into_iter().map(String::into_bytes));
        }
        Ok(args)
    }

    fn open_registry(&self) -> Registry {
        Registry
    }

    fn close_registry(&self, _: Registry) {}

    fn provider_options(&self, _: &Registry, command: &[u8]) -> Vec<Declared> {
        provider_options(command)
    }

    fn parse_float(&self, text: &[u8]) -> Option<f32> {
        crate::c_float::stof(std::str::from_utf8(text).ok()?)
    }

    fn parse_float_chars(&self, text: &[u8]) -> Option<f32> {
        crate::c_float::from_chars(std::str::from_utf8(text).ok()?)
    }

    fn decide(&self, _: &Registry, _: &decide::Request) -> i32 {
        refuse("gufo decide is not ported: no decision model is built in")
    }

    fn transcribe(&self, _: &Registry, request: &transcribe::Request) -> i32 {
        crate::transcribe::run(request).code()
    }

    fn speak(&self, _: &speak::Request) -> i32 {
        refuse("gufo speak is not ported: no speech model here implements it")
    }

    fn video(&self, _: &gufo_cli::video::Request) -> (i32, bool) {
        (refuse("gufo video is not ported: MiniMax H3 video generation is not built in"), false)
    }

    /// Standard output and error stay as Rust buffers them.
    fn prepare_serve_process(&self) {}

    fn run_server(&self, _: &Registry, request: &serve::Request) -> (i32, bool) {
        (i32::from(crate::serve::run(request)), false)
    }

    fn prompt(
        &self,
        _: &Registry,
        command: prompt::TextCommand,
        request: &prompt::Request,
    ) -> (i32, bool) {
        let (code, print_usage) = crate::prompt::run(command, request);
        (code.code(), print_usage)
    }

    fn bench(&self, _: &Registry, request: &bench::Request) -> (i32, bool) {
        let (code, print_usage) = crate::bench::run(request);
        (code.code(), print_usage)
    }

    fn probe(&self) -> i32 {
        crate::diagnose::run_probe().code()
    }

    fn arbiter(&self, request: &rusty_gufo::Arbiter) -> i32 {
        crate::arbiter::run(request).code()
    }
}

/// A host that records the requests gufo-cli parses instead of running
/// them, for the conversions' tests.
#[cfg(test)]
pub mod record {
    use std::cell::RefCell;

    use gufo_cli::provider::Declared;
    use gufo_cli::{Registry, bench, decide, diagnose, prompt, rusty_gufo, serve, speak};
    use gufo_cli::{transcribe, video};

    /// The last request of each kind.
    #[derive(Default)]
    pub struct Recorded {
        pub serve: RefCell<Option<serve::Request>>,
        pub prompt: RefCell<Option<(prompt::TextCommand, prompt::Request)>>,
        pub bench: RefCell<Option<bench::Request>>,
        pub transcribe: RefCell<Option<transcribe::Request>>,
        pub diagnose: RefCell<Option<diagnose::Request>>,
        pub arbiter: RefCell<Option<rusty_gufo::Arbiter>>,
    }

    impl gufo_cli::Host for Recorded {
        fn release_version(&self) -> &[u8] {
            b"0"
        }
        fn revision(&self) -> &[u8] {
            b"test"
        }
        fn eval_source_data(&self) -> &[u8] {
            b""
        }
        fn eval_installed_data(&self) -> &[u8] {
            b""
        }
        fn print_banner(&self, _: &[&[u8]]) {}
        fn print_extension_diagnostics(&self) {}
        fn diagnose(&self, request: &diagnose::Request) -> i32 {
            *self.diagnose.borrow_mut() = Some(request.clone());
            0
        }
        fn extension(&self, _: &[&[u8]]) -> i32 {
            2
        }
        fn model(&self, _: &[&[u8]]) -> i32 {
            0
        }
        fn resolve_models(&self, args: &[&[u8]]) -> Result<Vec<Vec<u8>>, i32> {
            Ok(args.iter().map(|arg| arg.to_vec()).collect())
        }
        fn open_registry(&self) -> Registry {
            Registry
        }
        fn close_registry(&self, _: Registry) {}
        fn provider_options(&self, _: &Registry, command: &[u8]) -> Vec<Declared> {
            super::provider_options(command)
        }
        fn parse_float(&self, text: &[u8]) -> Option<f32> {
            crate::c_float::stof(std::str::from_utf8(text).ok()?)
        }
        fn parse_float_chars(&self, text: &[u8]) -> Option<f32> {
            crate::c_float::from_chars(std::str::from_utf8(text).ok()?)
        }
        fn decide(&self, _: &Registry, _: &decide::Request) -> i32 {
            2
        }
        fn transcribe(&self, _: &Registry, request: &transcribe::Request) -> i32 {
            *self.transcribe.borrow_mut() = Some(request.clone());
            0
        }
        fn speak(&self, _: &speak::Request) -> i32 {
            2
        }
        fn video(&self, _: &video::Request) -> (i32, bool) {
            (2, false)
        }
        fn prepare_serve_process(&self) {}
        fn run_server(&self, _: &Registry, request: &serve::Request) -> (i32, bool) {
            *self.serve.borrow_mut() = Some(request.clone());
            (0, false)
        }
        fn prompt(
            &self,
            _: &Registry,
            command: prompt::TextCommand,
            request: &prompt::Request,
        ) -> (i32, bool) {
            *self.prompt.borrow_mut() = Some((command, request.clone()));
            (0, false)
        }
        fn bench(&self, _: &Registry, request: &bench::Request) -> (i32, bool) {
            *self.bench.borrow_mut() = Some(request.clone());
            (0, false)
        }
        fn probe(&self) -> i32 {
            0
        }
        fn arbiter(&self, request: &rusty_gufo::Arbiter) -> i32 {
            *self.arbiter.borrow_mut() = Some(request.clone());
            0
        }
    }

    /// The requests `gufo <args>` gives, and the dispatcher's exit status.
    pub fn parse(args: &[&str]) -> (i32, Recorded) {
        let recorded = Recorded::default();
        let argv: Vec<&[u8]> =
            std::iter::once(&b"gufo"[..]).chain(args.iter().map(|arg| arg.as_bytes())).collect();
        let code = gufo_cli::dispatch(&argv, &recorded);
        (code, recorded)
    }
}
