//! `prompt` and `chat` for a Loom package (`RunRunnerPrompt` and
//! `RunRunnerChat` of Gufo's `runner_cli.cpp`, #1303): a model directory
//! that the Loom provider claims runs on the server's backend in-process,
//! with one session of `--context` tokens (0: the package's own). Like
//! `serve`, it makes no HIP call. Other providers without a driver of their
//! own (Inkling 2 Mini) run the same way ([`prompt_on`], [`chat_on`]); the
//! `--image` files go with the first user turn (#1639).

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, Error, ImagePart, ReasoningMarkup, Result, TextModelRunner,
};
use gufo_loom::{LoomOptions, LoomRunner};
use gufo_serve::backend::{GenerationResult, TextGenerationBackend, TokenPiece};
use gufo_serve::pool::{TextRunnerPool, TextRunnerRamCacheOptions};
use gufo_serve::scheduled_backend::ScheduledBackend;
use gufo_serve::scheduler::TextSchedulerPolicy;

use super::{PromptOptions, cpp_double};
use crate::exit::ExitCode;
use crate::speculative::{SpeculativeConfig, loom_backend};

type Backend = ScheduledBackend<LoomRunner<gufo_loom::embed::Model>>;

/// Whether the model path is a Loom package directory.
pub(super) fn supports(options: &PromptOptions) -> bool {
    gufo_loom::probe(Path::new(&options.model_path))
}

/// A model directory no model claims (`ProbeModelDirectory`): the error,
/// with exit status 1.
pub(crate) fn refuse_directory_path(path: &str) -> Option<ExitCode> {
    if !Path::new(path).is_dir() {
        return None;
    }
    eprintln!("Error: no text provider claims model directory '{path}'");
    Some(ExitCode::from(1))
}

pub(super) fn refuse_directory(options: &PromptOptions) -> Option<ExitCode> {
    refuse_directory_path(&options.model_path)
}

/// The server's backend with one session for the package (`LoadBackend`),
/// with the command line's speculative backend and draft model, as `gufo
/// serve` gives them (`PrepareRunnerOptions`): the package decides whether
/// it can draft.
pub(crate) fn load_backend(
    model: &str,
    max_context: u32,
    vision_model: &str,
    speculative: Result<SpeculativeConfig, String>,
    start: Instant,
) -> Option<Backend> {
    let loaded = (|| {
        let speculative = speculative.map_err(Error::invalid)?;
        let runner = gufo_loom::load(&LoomOptions {
            model_path: model.to_owned(),
            sessions: 1,
            max_context,
            vision_model_path: (!vision_model.is_empty()).then(|| vision_model.into()),
            speculative: loom_backend(speculative.backend),
            speculative_off: speculative.off,
            draft_model: (!speculative.draft_model_path.is_empty())
                .then(|| speculative.draft_model_path.into()),
            ..LoomOptions::default()
        })?;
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

/// Reports a backend `LoadBackend` loaded, or why it did not.
pub(crate) fn loaded_backend<B>(loaded: Result<B>, model: &str, start: Instant) -> Option<B> {
    match loaded {
        Ok(backend) => {
            eprintln!("Model loaded in {} s", cpp_double(start.elapsed().as_secs_f64()));
            Some(backend)
        }
        Err(error) => {
            eprintln!("Error loading model '{model}': {}", error.message());
            None
        }
    }
}

/// `--reasoning` as the request's thinking switch (`thinking_mode`).
fn thinking(options: &PromptOptions) -> Option<bool> {
    match options.reasoning_mode.as_str() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

fn print_stats(result: &GenerationResult) {
    let prefill = if result.prefill_ms > 0.0 {
        result.prompt_tokens as f64 / (result.prefill_ms / 1000.0)
    } else {
        0.0
    };
    let decode = if result.decode_ms > 0.0 && result.completion_tokens > 1 {
        (result.completion_tokens - 1) as f64 / (result.decode_ms / 1000.0)
    } else {
        0.0
    };
    eprintln!(
        "\n[{} prompt tokens, {} generated; prefill {} tok/s, decode {} tok/s]",
        result.prompt_tokens,
        result.completion_tokens,
        cpp_double(prefill),
        cpp_double(decode)
    );
    if result.draft_rounds > 0 {
        eprintln!(
            "[Speculative]: cycles={} drafted={} accepted={} lookup_proposed={} \
             lookup_accepted={}",
            result.draft_rounds,
            result.draft_tokens,
            result.draft_accepted_tokens,
            result.lookup_tokens,
            result.lookup_accepted_tokens
        );
    }
}

/// `AttachImages`: the `--image` files, read whole, before the text of
/// `message`.
fn attach_images(options: &PromptOptions, message: &mut ChatMessage) -> Result<(), String> {
    for path in &options.image_paths {
        let bytes = std::fs::read(path).map_err(|error| {
            // As the C++ mapped-file errors read: the step and the system's
            // description, without Rust's "(os error N)".
            let text = error.to_string();
            let reason =
                text.rsplit_once(" (os error ").map_or(text.as_str(), |(reason, _)| reason);
            let step = if std::fs::File::open(path).is_err() { "cannot open: " } else { "" };
            format!("Failed to read image '{path}': {step}{reason}")
        })?;
        message.images.push(ImagePart {
            offset: 0,
            bytes: Arc::new(bytes),
            detail: Default::default(),
        });
    }
    Ok(())
}

/// Writes each piece as it arrives.
fn print(piece: &TokenPiece<'_>) -> bool {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(piece.text);
    let _ = out.flush();
    true
}

/// Splits `<open>reasoning<close>answer` with the request's own
/// delimiters, as the server's parsers do (`SplitReasoning`).
fn split_reasoning(text: &str, markup: &ReasoningMarkup) -> (String, String) {
    let close = (!markup.end.is_empty()).then(|| text.rfind(markup.end)).flatten();
    let Some(close) = close else {
        return (String::new(), text.to_owned());
    };
    let open = (!markup.start.is_empty())
        .then(|| text.find(markup.start))
        .flatten()
        .filter(|&open| open <= close)
        .map_or(0, |open| open + markup.start.len());
    let thought = text.get(open..close).unwrap_or_default().to_owned();
    let content =
        text[close + markup.end.len()..].trim_start_matches([' ', '\t', '\r', '\n']).to_owned();
    (thought, content)
}

pub(super) fn run_prompt(options: &PromptOptions, start: Instant) -> ExitCode {
    let Some(backend) = load_backend(
        &options.model_path,
        options.max_context,
        &options.vision_model_path,
        options.speculative(),
        start,
    ) else {
        return ExitCode::from(1);
    };
    prompt_on(&backend, options)
}

/// One prompt on a loaded backend (`RunRunnerPrompt` after `LoadBackend`).
pub(super) fn prompt_on<R: TextModelRunner>(
    backend: &ScheduledBackend<R>,
    options: &PromptOptions,
) -> ExitCode {
    // Raw prompts take no images: the command line refused them.
    let result = if options.use_chat_template {
        let mut request = ChatRequest::default();
        if !options.system_prompt.is_empty() {
            request
                .messages
                .push(ChatMessage::new(ChatRole::System, options.system_prompt.as_str()));
        }
        let mut user = ChatMessage::new(ChatRole::User, options.prompt_text.as_str());
        if let Err(error) = attach_images(options, &mut user) {
            eprintln!("\nError: {error}");
            return ExitCode::from(1);
        }
        request.messages.push(user);
        request.add_vision_id = options.add_vision_id;
        request.reasoning.enabled = thinking(options);
        backend.chat(&request, options.max_tokens, &options.sampling, None, Some(&mut print))
    } else {
        backend.complete(
            &options.prompt_text,
            options.max_tokens,
            &options.sampling,
            None,
            Some(&mut print),
            "anonymous",
            &[],
            true,
            true,
            true,
        )
    };
    match result {
        Ok(result) => {
            println!();
            if options.verbose {
                print_stats(&result);
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("\nError: {}", error.message());
            ExitCode::from(1)
        }
    }
}

pub(super) fn run_chat(options: &PromptOptions, start: Instant) -> ExitCode {
    let Some(backend) = load_backend(
        &options.model_path,
        options.max_context,
        &options.vision_model_path,
        options.speculative(),
        start,
    ) else {
        return ExitCode::from(1);
    };
    chat_on(&backend, options)
}

/// A conversation on a loaded backend (`RunRunnerChat` after
/// `LoadBackend`).
pub(super) fn chat_on<R: TextModelRunner>(
    backend: &ScheduledBackend<R>,
    options: &PromptOptions,
) -> ExitCode {
    let mut request = ChatRequest::default();
    request.reasoning.enabled = thinking(options);
    request.add_vision_id = options.add_vision_id;
    if !options.system_prompt.is_empty() {
        request.messages.push(ChatMessage::new(ChatRole::System, options.system_prompt.as_str()));
    }
    let mut first_turn = true;
    let markup = backend.scheduler().runner().reasoning_markup();
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("\n> ");
        let _ = std::io::stdout().flush();
        let Some(Ok(line)) = lines.next() else {
            break;
        };
        if line == "/exit" || line == "/quit" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        let mut user = ChatMessage::new(ChatRole::User, line);
        if first_turn && let Err(error) = attach_images(options, &mut user) {
            eprintln!("\nError: {error}");
            return ExitCode::from(1);
        }
        first_turn = false;
        request.messages.push(user);
        let result = match backend.chat(
            &request,
            options.max_tokens,
            &options.sampling,
            None,
            Some(&mut print),
        ) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("\nError: {}", error.message());
                return ExitCode::from(1);
            }
        };
        let (thought, content) = split_reasoning(&String::from_utf8_lossy(&result.text), &markup);
        request
            .messages
            .push(ChatMessage { thought, ..ChatMessage::new(ChatRole::Assistant, content) });
        println!();
        if options.verbose {
            print_stats(&result);
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_splits_at_the_last_close() {
        let markup = ReasoningMarkup::default();
        assert_eq!(
            split_reasoning("<think>a</think>\n\nb", &markup),
            ("a".to_owned(), "b".to_owned())
        );
        assert_eq!(split_reasoning("a</think> b", &markup), ("a".to_owned(), "b".to_owned()));
        assert_eq!(split_reasoning("plain", &markup), (String::new(), "plain".to_owned()));
    }
}
