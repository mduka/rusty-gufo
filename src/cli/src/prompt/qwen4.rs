//! Qwen4-35B-A3B prompt and chat (`RunQwen4Prompt` and `RunQwen4Chat` in
//! the extension's `drivers.cpp`): Flash-Next's drivers over the
//! `gufo-qwen4-35b-a3b` engine at the CLI's 4,096-token context,
//! autoregressive, with MTP or DFlash2 (which the model refuses), and
//! images through the BF16 vision sidecar. Prompts follow the dialect of the
//! GGUF's chat template (`QwenChatTemplate::DialectOf`): Qwen4's encoding
//! for its pinned templates.

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_core::text::{ChatMessage, ChatRole};
use gufo_qwen::chat_template::{
    ChatTemplateOptions, Dialect, encode_rendered_with, render, resolve_dialect_options,
};
use gufo_qwen::vision::{Encoder, Prompt as VisionPrompt};
use gufo_qwen4_35b_a3b::engine::{Model, ModelOptions, Session};
use gufo_qwen4_35b_a3b::executor::SessionMode;
use gufo_qwen4_35b_a3b::runner::resolve_mtp_path;

use super::{
    PromptOptions, attach_images, cpp_double, engine_load_time, reasoning, system_message,
    token_trace,
};
use crate::exit::ExitCode;

/// The CLI context (`kDefaultContext`).
const CONTEXT: u32 = 4096;

/// Whether `options` name a Qwen4-35B-A3B artifact, which this driver
/// claims as the extension's provider does (`ProbeQwen4`).
pub(super) fn supports(options: &PromptOptions) -> bool {
    gufo_qwen4_35b_a3b::runner::supports(Path::new(&options.model_path))
}

/// The template dialect of the GGUF at `path` (`DialectOf`).
fn dialect(path: &str) -> Dialect {
    gufo_hip::MappedFile::open(Path::new(path))
        .ok()
        .and_then(|file| {
            gufo_core::gguf::Gguf::parse(file.bytes()).ok().map(|gguf| Dialect::of_gguf(&gguf))
        })
        .unwrap_or_default()
}

/// The chat options of `o` in `dialect` (`ResolveQwenChatOptions`).
fn chat_options(o: &PromptOptions, dialect: Dialect) -> ChatTemplateOptions {
    resolve_dialect_options(dialect, &reasoning(o), o.add_vision_id)
}

/// `PrepareVision`: the image prompt of `messages` in `dialect`.
fn prepare_vision(
    o: &PromptOptions,
    dialect: Dialect,
    tokenizer: &QwenTokenizer,
    messages: &[ChatMessage],
    encoder: Option<&Encoder>,
) -> Result<Arc<VisionPrompt>, String> {
    let encoder = encoder
        .ok_or_else(|| "image input requires a matching --mmproj BF16 sidecar".to_string())?;
    gufo_qwen::vision::prepare(
        tokenizer,
        messages,
        &[],
        &chat_options(o, dialect),
        encoder.identity(),
        CONTEXT,
        None,
    )
    .map(Arc::new)
    .map_err(|e| e.message().to_string())
}

/// The artifact's chat template is a pinned one.
fn validate_template(path: &str) -> Result<(), String> {
    let path = Path::new(path);
    let file =
        gufo_hip::MappedFile::open(path).map_err(|e| gufo_core::gguf::open_error(path, &e))?;
    let gguf = gufo_core::gguf::Gguf::parse(file.bytes())?;
    let qwen38 = gufo_qwen::chat_template::is_qwen38_named(&gguf);
    gufo_qwen::chat_template::ChatTemplate::validate_gguf(&gguf, qwen38)
}

/// `LoadQwen4Model`: the model and a session of the requested mode.
fn load(o: &PromptOptions, load_start: Instant) -> Option<(Model, Session)> {
    let spec = o.speculative_backend.as_str();
    if (!spec.is_empty() && spec != "mtp" && spec != "dflash2")
        || (!spec.is_empty() && o.min_draft_tokens != 1)
        || gufo_hip::device_memory().is_err()
    {
        eprintln!(
            "Flash-Next requires ROCm and supports MTP and DFlash2 with --min-draft-tokens 1"
        );
        return None;
    }
    if o.use_chat_template
        && let Err(error) = validate_template(&o.model_path)
    {
        eprintln!("Unsupported Flash-Next chat template: {error}");
        return None;
    }
    let model_path = Path::new(&o.model_path);
    let requested = (!o.mtp_model_path.is_empty()).then(|| Path::new(&o.mtp_model_path));
    let loaded = Model::load(
        model_path,
        ModelOptions {
            max_context: CONTEXT,
            mtp_model_path: if spec == "mtp" {
                resolve_mtp_path(model_path, requested)
            } else {
                None
            },
            dflash_model_path: (spec == "dflash2").then(|| o.dflash_model_path.clone().into()),
            max_draft_tokens: o.draft_tokens,
            vision_model_path: (!o.vision_model_path.is_empty())
                .then(|| o.vision_model_path.clone().into()),
            ..gufo_qwen4_35b_a3b::model_options()
        },
    );
    engine_load_time(load_start, loaded.is_ok());
    let model = match loaded {
        Ok(model) => model,
        Err(error) => {
            eprintln!("Flash-Next load failed: {error}");
            return None;
        }
    };
    let mode = if spec.is_empty() { SessionMode::Autoregressive } else { SessionMode::Speculative };
    match model.create_session(mode, CONTEXT) {
        Ok(session) => Some((model, session)),
        Err(error) => {
            eprintln!("Flash-Next session failed: {error}");
            None
        }
    }
}

/// `GenerateQwen4Response`: syncs the prompt, streams the decoded pieces,
/// then the verbose report; appends the reply's bytes to `reply`.
fn respond(
    model: &mut Model,
    session: &mut Session,
    o: &PromptOptions,
    prompt: &[u32],
    mut reply: Option<&mut Vec<u8>>,
) -> Result<(), String> {
    let context = session.context_size() as usize;
    if prompt.is_empty() || prompt.len() >= context || o.max_tokens > context - prompt.len() {
        return Err("Flash-Next prompt and output exceed the 4096-token CLI context".into());
    }
    let input: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    model.sync(session, &input).map_err(|e| format!("Flash-Next prefill failed: {e}"))?;
    let mut sampler = gufo_core::sampling::SamplerState::new(o.sampling.clone(), prompt)
        .map_err(|e| e.to_string())?;
    let mut generated: Vec<u32> = Vec::new();
    let stats_before = session.statistics();
    let start = Instant::now();
    while generated.len() < o.max_tokens {
        let decoded = model
            .decode_step(session, o.max_tokens - generated.len(), &mut sampler, true, 1)
            .map_err(|e| format!("Flash-Next decode failed: {e}"))?;
        for &token in &decoded.tokens {
            let piece = model.decode(&[token]);
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(&piece);
            let _ = out.flush();
            if let Some(reply) = reply.as_deref_mut() {
                reply.extend_from_slice(&piece);
            }
            generated.push(token as u32);
        }
        if decoded.stop {
            break;
        }
    }
    println!();
    if o.verbose {
        let seconds = start.elapsed().as_secs_f64();
        eprintln!(
            "Generated {} tokens ({} tok/s)",
            generated.len(),
            cpp_double(generated.len() as f64 / seconds)
        );
        let stats = session.statistics();
        if stats.cycles != stats_before.cycles {
            eprintln!(
                "[Speculative]: cycles={} drafted={} accepted={} lookup_proposed={} lookup_accepted={}",
                stats.cycles - stats_before.cycles,
                stats.drafted - stats_before.drafted,
                stats.accepted - stats_before.accepted,
                stats.lookup - stats_before.lookup,
                stats.lookup_accepted - stats_before.lookup_accepted
            );
        }
        token_trace(&generated);
    }
    Ok(())
}

/// `RunQwen4Prompt` after parsing: renders the prompt, loads the model,
/// then prepares the images and generates.
pub(super) fn run_prompt(o: &PromptOptions, load_start: Instant) -> ExitCode {
    let dialect = dialect(&o.model_path);
    let mut rendered = o.prompt_text.clone();
    // A raw prompt is framing throughout; a templated one keeps its message
    // text out of control-token matching.
    let mut content_spans = Vec::new();
    let mut messages: Vec<ChatMessage> = Vec::new();
    if o.use_chat_template {
        messages.extend(system_message(o));
        messages.push(ChatMessage::new(ChatRole::User, o.prompt_text.clone()));
        match render(&messages, &[], &chat_options(o, dialect)) {
            Ok(text) => {
                rendered = text.text;
                content_spans = text.content_spans;
            }
            Err(_) => {
                eprintln!("Error formatting chat template.");
                return ExitCode::from(1);
            }
        }
    }
    let Some((mut model, mut session)) = load(o, load_start) else {
        return ExitCode::from(1);
    };
    let prompt = (|| {
        if o.image_paths.is_empty() {
            return Ok(encode_rendered_with(
                dialect,
                model.tokenizer(),
                &rendered,
                0,
                rendered.len(),
                &content_spans,
            ));
        }
        if let Some(last) = messages.last_mut() {
            attach_images(o, last)?;
        }
        let vision = prepare_vision(
            o,
            dialect,
            model.tokenizer(),
            &messages,
            model.vision_encoder().map(|e| &**e),
        )?;
        let tokens: Vec<u32> = vision.tokens.clone();
        model.configure_vision(&mut session, Some(vision))?;
        Ok::<_, String>(tokens)
    })();
    let result = prompt.and_then(|prompt| respond(&mut model, &mut session, o, &prompt, None));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(1)
        }
    }
}

/// `RunQwen4Chat` after parsing: the terminal conversation, every turn
/// rendered from the whole history; the images join the first user turn.
pub(super) fn run_chat(o: &PromptOptions, load_start: Instant) -> ExitCode {
    let dialect = dialect(&o.model_path);
    let Some((mut model, mut session)) = load(o, load_start) else {
        return ExitCode::from(1);
    };
    let tokenizer = model.tokenizer().clone();
    let encoder = model.vision_encoder().cloned();
    // The C++ chat prints the load time once more.
    engine_load_time(load_start, true);
    println!("=== Gufo Interactive Chat (qwen4exp) ===\nType 'exit' or Ctrl+D to quit.\n");
    let mut history: Vec<ChatMessage> = system_message(o).into_iter().collect();
    let mut first_turn = true;
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    loop {
        print!(">>> User: ");
        let _ = std::io::stdout().flush();
        let mut line = Vec::new();
        match input.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.last() == Some(&b'\n') {
            line.pop();
        }
        let user = String::from_utf8_lossy(&line).into_owned();
        if user == "exit" || user == "quit" {
            break;
        }
        if user.is_empty() {
            continue;
        }
        history.push(ChatMessage::new(ChatRole::User, user));
        let options = chat_options(o, dialect);
        let rendered = match render(&history, &[], &options) {
            Ok(rendered) => rendered,
            Err(_) => {
                eprintln!("Error formatting chat template.");
                return ExitCode::from(1);
            }
        };
        let mut prompt = rendered.encode(&tokenizer, 0, rendered.text.len());
        print!("<<< Assistant: ");
        let _ = std::io::stdout().flush();
        let vision = (|| {
            if std::mem::take(&mut first_turn)
                && let Some(last) = history.last_mut()
            {
                attach_images(o, last)?;
            }
            if o.image_paths.is_empty() {
                return Ok(None);
            }
            let vision = prepare_vision(o, dialect, &tokenizer, &history, encoder.as_deref())?;
            model.configure_vision(&mut session, Some(vision.clone()))?;
            Ok::<_, String>(Some(vision.tokens.clone()))
        })();
        match vision {
            Ok(Some(tokens)) => prompt = tokens,
            Ok(None) => {}
            Err(error) => {
                eprintln!("Generation failed: {error}");
                return ExitCode::from(1);
            }
        }
        let mut reply_bytes = Vec::new();
        if let Err(error) = respond(&mut model, &mut session, o, &prompt, Some(&mut reply_bytes)) {
            eprintln!("{error}");
            return ExitCode::from(1);
        }
        println!();
        let reply_text = String::from_utf8_lossy(&reply_bytes).into_owned();
        let mut reply = ChatMessage::new(ChatRole::Assistant, String::new());
        if options.enable_thinking {
            const END: &str = "</think>";
            match reply_text.find(END) {
                Some(boundary) => {
                    reply.thought = reply_text[..boundary].to_owned();
                    reply.content = reply_text[boundary + END.len()..].to_owned();
                }
                None => reply.thought = reply_text,
            }
        } else {
            reply.content = reply_text;
        }
        history.push(reply);
    }
    ExitCode::SUCCESS
}
