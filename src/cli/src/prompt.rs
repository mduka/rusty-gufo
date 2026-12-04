//! `gufo prompt` and `gufo chat` (`src/cli/prompt/prompt.cpp` for the GPU
//! path): dense Qwen autoregressive, with DFlash2 or with an MTP head,
//! Flash-Next autoregressive or with MTP, images on the 27B and Flash-Next,
//! DeepSeek V4 Flash autoregressive or with DSpark (`deepseek`), Gemma 4
//! (`gemma4`), Nemotron 3.5 Bolt (`nemotron`) and Qwen3.6 35B-A3B
//! (`qwen35moe`), the chat template, the
//! verbose report and the terminal chat. The C++ `--cpu` fallback is not
//! offered.

use std::cell::RefCell;
use std::io::{BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_core::sampling::{SamplingConfig, SamplingOverrides, resolve_text_sampling};
use gufo_core::text::{ChatMessage, ChatRole, ImagePart, ReasoningEffort, ReasoningOptions};
use gufo_hip::Stream;
use gufo_qwen::chat_template::{encode_rendered, render, resolve_options};
use gufo_qwen::vision::{Encoder, Prompt as VisionPrompt};
use gufo_qwen35::dflash::draft::{DraftConfig, DraftContext};
use gufo_qwen35::dflash::executor::DraftScratch;
use gufo_qwen35::dflash::model::DFlashModel;
use gufo_qwen35::dflash::policy::DraftPolicy;
use gufo_qwen35::mtp::{MtpDraft, MtpModel};
use gufo_qwen35::verifier::{SpecExec, Verifier};
use gufo_qwen35::{Engine as Target, Speculative};
use sha2::{Digest, Sha256};

mod deepseek;
mod gemma4;
pub(crate) mod inkling2;
pub(crate) mod loom;
mod nemotron;
mod qwen35moe;

use crate::arg_parser::{ArgParser, PROVIDER_OPTIONS, provider_integer};
use crate::bench::cpp_double;
use crate::sampling_options::{
    register_sampling_options, sampling_options_supplied, text_preset_of,
};
use crate::serve_cli::DEPRECATED_DRAFT_OPTIONS;
use crate::speculative::{SpeculativeConfig, refuse_driver_without_draft, speculative_config_for};

/// `kDefaultContext`, the context `QwenGpuExecutor::CreateFromGguf` takes.
const CONTEXT: u32 = 4096;

/// `PromptOptions`.
struct PromptOptions {
    model_path: String,
    vision_model_path: String,
    image_paths: Vec<String>,
    add_vision_id: bool,
    prompt_text: String,
    prompt_file: String,
    system_prompt: String,
    max_tokens: usize,
    sampling: SamplingConfig,
    /// The sampling options given on the command line; the others follow
    /// the model's recommended defaults.
    sampling_supplied: SamplingOverrides,
    reasoning_mode: String,
    reasoning_effort: String,
    preserve_thinking: String,
    display_prompt: bool,
    use_chat_template: bool,
    verbose: bool,
    speculative_backend: String,
    mtp_model_path: String,
    dflash_model_path: String,
    draft_policy: String,
    dspark_model_path: String,
    /// The drafter's default (7; Gemma 4 MTP takes its own 15): the
    /// deprecated draft options are ignored.
    draft_tokens: u32,
    /// Always false: the drafter's default applies.
    draft_tokens_supplied: bool,
    min_draft_tokens: u32,
    /// Gemma 4's provider options; empty or `None` keeps Gemma's default.
    draft_calibration: String,
    draft_trace: String,
    prefill_weights: String,
    image_tokens: Option<i64>,
}

impl PromptOptions {
    /// The backend and draft model a runner loads with
    /// (`SpeculativeConfigFor`).
    fn speculative(&self) -> Result<SpeculativeConfig, String> {
        speculative_config_for(
            &self.speculative_backend,
            &self.mtp_model_path,
            &self.dflash_model_path,
            &self.dspark_model_path,
        )
    }

    /// A model's own driver reads the draft model from the command line,
    /// so it needs one (`PrepareForProvider` with `driver`).
    fn refuse_driver_without_draft(&self, start: Instant) -> Option<ExitCode> {
        refuse_driver_without_draft(
            &self.model_path,
            &self.speculative_backend,
            &self.mtp_model_path,
            &self.dflash_model_path,
            &self.dspark_model_path,
            start,
        )
    }
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            vision_model_path: String::new(),
            image_paths: Vec::new(),
            add_vision_id: false,
            prompt_text: String::new(),
            prompt_file: String::new(),
            system_prompt: String::new(),
            max_tokens: 128,
            sampling: SamplingConfig::default(),
            sampling_supplied: SamplingOverrides::default(),
            reasoning_mode: "auto".into(),
            reasoning_effort: "auto".into(),
            preserve_thinking: "auto".into(),
            display_prompt: true,
            use_chat_template: true,
            verbose: false,
            speculative_backend: String::new(),
            mtp_model_path: String::new(),
            dflash_model_path: String::new(),
            draft_policy: String::new(),
            dspark_model_path: String::new(),
            draft_tokens: 7,
            draft_tokens_supplied: false,
            min_draft_tokens: 1,
            draft_calibration: String::new(),
            draft_trace: String::new(),
            prefill_weights: String::new(),
            image_tokens: None,
        }
    }
}

/// `RegisterTextOptions`.
/// `-p` and the positionals of `prompt` share `text`, as in C++.
fn register<'a>(
    parser: &mut ArgParser<'a>,
    options: &'a mut PromptOptions,
    text: &'a RefCell<String>,
    speculative_explicit: &'a mut bool,
    command: &str,
) {
    let PromptOptions {
        model_path,
        vision_model_path,
        image_paths,
        add_vision_id,
        prompt_text: _,
        prompt_file,
        system_prompt,
        max_tokens,
        sampling,
        sampling_supplied: _,
        reasoning_mode,
        reasoning_effort,
        preserve_thinking,
        display_prompt,
        use_chat_template,
        verbose,
        speculative_backend,
        mtp_model_path,
        dflash_model_path,
        draft_policy,
        dspark_model_path,
        draft_tokens,
        draft_tokens_supplied: _,
        min_draft_tokens,
        draft_calibration,
        draft_trace,
        prefill_weights,
        image_tokens,
    } = options;
    parser.add_option("-m", "--model", "PATH", "Path to GGUF model file", "Model", model_path);
    // RegisterImageOptions
    parser
        .add_flag(
            "",
            "--add-vision-id",
            "Prefix image inputs with Picture N: in the chat template",
            "Prompt",
            add_vision_id,
        )
        .add_option(
            "",
            "--mmproj",
            "PATH",
            "Qwen BF16 vision sidecar (auto-discovered beside model)",
            "Model",
            vision_model_path,
        )
        .add_custom_option(
            "",
            "--image",
            "PATH",
            "PNG/JPEG attached before text in the first user turn; repeat for multiple images",
            "Prompt",
            move |_, value| {
                if value.is_empty() {
                    return Err("--image requires a file path".into());
                }
                image_paths.push(value.to_owned());
                Ok(())
            },
        );
    let prompt = command == "prompt";
    if prompt {
        parser.add_custom_option(
            "-p",
            "--prompt",
            "TEXT",
            "Direct input prompt text",
            "Prompt",
            move |_, value| {
                *text.borrow_mut() = value.to_owned();
                Ok(())
            },
        );
        parser.add_option(
            "-f",
            "--file",
            "PATH",
            "File path to read input prompt text from",
            "Prompt",
            prompt_file,
        );
    }
    parser.add_option(
        "",
        "--system",
        "PROMPT",
        "Optional system role instructions prepended to the prompt",
        "Prompt",
        system_prompt,
    );
    if prompt {
        parser
            .add_inverse_flag(
                "",
                "--raw",
                "Disable chat template framing and pass raw tokens",
                "Prompt",
                use_chat_template,
            )
            .add_inverse_flag(
                "",
                "--no-display-prompt",
                "Suppress echoing the prompt before generated response",
                "Prompt",
                display_prompt,
            );
    }
    parser.add_option(
        "-n",
        "--max-tokens",
        "N",
        "Maximum tokens to generate (default: 128)",
        "Sampling",
        max_tokens,
    );
    register_sampling_options(parser, sampling, "Sampling", true, true);
    parser
        .add_option(
            "",
            "--think",
            "MODE",
            "Reasoning mode: on, off, or auto (default: model)",
            "Reasoning",
            reasoning_mode,
        )
        .add_option(
            "",
            "--reasoning-effort",
            "auto|minimal|low|medium|high",
            "Reasoning effort budget selector (default: auto)",
            "Reasoning",
            reasoning_effort,
        )
        .add_option(
            "",
            "--preserve-thinking",
            "auto|off|on",
            "Preserve thinking trace tokens across turns (default: auto)",
            "Reasoning",
            preserve_thinking,
        );
    parser
        .add_custom_option(
            "",
            "--speculative",
            "none|mtp|dflash2|dspark",
            "Speculative decoding backend (default: none)",
            "Speculative",
            move |flag, value| {
                *speculative_explicit = true;
                match value {
                    "none" | "off" => speculative_backend.clear(),
                    "dspark" | "dflash2" | "mtp" => *speculative_backend = value.to_owned(),
                    _ => {
                        return Err(format!(
                            "Unknown speculative backend '{value}' for {flag} (must be 'none', \
                             'off', 'mtp', 'dflash2', or 'dspark')"
                        ));
                    }
                }
                Ok(())
            },
        )
        .add_option(
            "",
            "--mtp-model",
            "PATH",
            "Path to GGUF model containing MTP draft weights",
            "Speculative",
            mtp_model_path,
        )
        .add_option(
            "",
            "--dflash-model",
            "PATH",
            "Path to GGUF model containing DFlash draft weights",
            "Speculative",
            dflash_model_path,
        )
        .add_option(
            "",
            "--draft-policy",
            "POLICY",
            "Deprecated and ignored: each model sets its draft length",
            "Speculative",
            draft_policy,
        )
        .add_option(
            "",
            "--dspark-model",
            "PATH",
            "Path to GGUF model containing DSpark support weights",
            "Speculative",
            dspark_model_path,
        )
        .add_option(
            "",
            "--draft-tokens",
            "N",
            "Deprecated and ignored: each model sets its draft length",
            "Speculative",
            draft_tokens,
        )
        .add_option(
            "",
            "--min-draft-tokens",
            "N",
            "Deprecated and ignored: each model sets its draft length",
            "Speculative",
            min_draft_tokens,
        )
        .add_flag("-v", "--verbose", "Enable verbose diagnostic output", "General", verbose);
    // The Gemma 4 provider's options, as Gufo lists an installed extension's
    // (`ProviderOptions::Register`, the gemma4 extension's manifest).
    parser
        .add_option(
            "",
            "--draft-calibration",
            "VALUE",
            "Where the calibrated policy learns: shared or request (exact seeded replay; \
             default: shared) (gemma4)",
            PROVIDER_OPTIONS,
            draft_calibration,
        )
        .add_option(
            "",
            "--draft-trace",
            "PATH",
            "Append one JSON line per MTP verification cycle to this file (gemma4)",
            PROVIDER_OPTIONS,
            draft_trace,
        )
        .add_custom_option(
            "",
            "--image-tokens",
            "N",
            "Soft tokens per image: 70, 140, 280, 560 or 1120 (default: 280) (gemma4)",
            PROVIDER_OPTIONS,
            move |flag, value| {
                *image_tokens = Some(
                    provider_integer(value)
                        .ok_or_else(|| format!("invalid value for {flag}: {value}"))?,
                );
                Ok(())
            },
        )
        .add_option(
            "",
            "--prefill-weights",
            "VALUE",
            "Prefill copies of the projections: off, compact or decoded (default: off) (gemma4)",
            PROVIDER_OPTIONS,
            prefill_weights,
        );
    if prompt {
        // `JoinPositionals`.
        parser.set_positional_handler(move |value| {
            let mut text = text.borrow_mut();
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(value);
            Ok(())
        });
    }
}

/// `PrintTextHelp`.
fn help_text(command: &str) -> String {
    let mut options = PromptOptions::default();
    let text = RefCell::new(String::new());
    let mut explicit = false;
    let description = if command == "chat" {
        "Interactive conversation."
    } else {
        "Execute one prompt request and exit."
    };
    let mut parser = ArgParser::new(format!("gufo {command}"), description);
    register(&mut parser, &mut options, &text, &mut explicit, command);
    parser.format_help()
}

pub fn print_help(command: &str) {
    print!("{}", help_text(command));
    let _ = std::io::stdout().flush();
}

fn parse_effort(value: &str) -> Option<ReasoningEffort> {
    match value {
        "minimal" => Some(ReasoningEffort::Minimal),
        "low" => Some(ReasoningEffort::Low),
        "medium" => Some(ReasoningEffort::Medium),
        "high" => Some(ReasoningEffort::High),
        "xhigh" => Some(ReasoningEffort::XHigh),
        "max" => Some(ReasoningEffort::Max),
        _ => None,
    }
}

/// `PromptReasoningOptions`.
/// `ResolvePromptSampling`: the model's recommended sampling for the
/// thinking mode under the options given on the command line.
fn resolve_sampling(options: &mut PromptOptions) {
    options.sampling = resolve_text_sampling(
        text_preset_of(Path::new(&options.model_path)),
        reasoning(options).enabled,
        &options.sampling,
        &options.sampling_supplied,
    );
}

fn reasoning(options: &PromptOptions) -> ReasoningOptions {
    let mut reasoning = ReasoningOptions::default();
    match options.reasoning_mode.as_str() {
        "on" => reasoning.enabled = Some(true),
        "off" => reasoning.enabled = Some(false),
        _ => {}
    }
    if options.reasoning_effort != "auto" {
        reasoning.effort = parse_effort(&options.reasoning_effort);
        reasoning.enabled = Some(true);
    }
    match options.preserve_thinking.as_str() {
        "on" => reasoning.preserve_thinking = Some(true),
        "off" => reasoning.preserve_thinking = Some(false),
        _ => {}
    }
    reasoning
}

/// `ParseTextOptions`: `Ok(None)` for help, `Err` with the C++ message
/// (possibly empty).
fn parse(args: &[String], command: &str) -> Result<Option<PromptOptions>, String> {
    let mut o = PromptOptions::default();
    let text = RefCell::new(String::new());
    let mut explicit = false;
    let supplied;
    {
        let mut parser = ArgParser::new("gufo prompt", "Execute one prompt request and exit.");
        register(&mut parser, &mut o, &text, &mut explicit, command);
        parser.parse(args)?;
        if parser.is_help_requested() {
            return Ok(None);
        }
        supplied = sampling_options_supplied(&parser);
        // Each model sets its draft settings, as Gufo's providers do.
        for option in DEPRECATED_DRAFT_OPTIONS {
            if parser.was_supplied(option) {
                eprintln!("Warning: {option} is deprecated and ignored");
            }
        }
    }
    let defaults = PromptOptions::default();
    o.draft_tokens = defaults.draft_tokens;
    o.min_draft_tokens = defaults.min_draft_tokens;
    o.draft_policy = defaults.draft_policy;
    o.sampling_supplied = supplied;
    o.prompt_text = text.into_inner();
    o.sampling.validate().map_err(|e| e.message().to_owned())?;
    if (!o.image_paths.is_empty() || !o.vision_model_path.is_empty()) && !o.use_chat_template {
        return Err("image input requires ROCm and chat framing".into());
    }
    if !explicit {
        o.speculative_backend =
            crate::speculative::implied_backend(&o.dflash_model_path, &o.dspark_model_path).into();
    }
    // The selected model decides whether the backend needs its draft model.
    o.speculative()?;
    if !matches!(o.reasoning_mode.as_str(), "on" | "off" | "auto") {
        return Err("--think must be on, off, or auto".into());
    }
    if o.reasoning_effort != "auto" && parse_effort(&o.reasoning_effort).is_none() {
        return Err(
            "--reasoning-effort must be auto, minimal, low, medium, high, xhigh, or max".into()
        );
    }
    if o.reasoning_mode == "off" && o.reasoning_effort != "auto" {
        return Err("--reasoning-effort cannot be set while --think is off".into());
    }
    if !matches!(o.preserve_thinking.as_str(), "on" | "off" | "auto") {
        return Err("--preserve-thinking must be on, off, or auto".into());
    }
    Ok(Some(o))
}

/// Whether dense Qwen runs `options`' draft: none, DFlash2 or an MTP head.
/// The dense engine takes every artifact Flash-Next and DeepSeek do not;
/// loading reports the ones it cannot run, as does a host without a device.
fn dense_backend(options: &PromptOptions) -> bool {
    matches!(options.speculative_backend.as_str(), "" | "dflash2" | "mtp")
}

/// `CreateQwenVerifier`'s message for another draft.
fn unknown_backend(options: &PromptOptions) -> ExitCode {
    eprintln!("Unknown speculative backend: {}", options.speculative_backend);
    ExitCode::from(1)
}

/// Whether the Rust Flash-Next engine runs `options`: a `qwen4exp`
/// artifact.
fn flash_next_engine(options: &PromptOptions) -> bool {
    gufo_qwen38_flash_next::runner::supports(Path::new(&options.model_path))
}

/// `AttachImages`: the images, read from their files, before the text of
/// `message`.
fn attach_images(options: &PromptOptions, message: &mut ChatMessage) -> Result<(), String> {
    for path in &options.image_paths {
        let bytes = gufo_core::image::read_image_file(Path::new(path))
            .map_err(|e| e.message().to_string())?;
        message.images.push(ImagePart {
            offset: 0,
            bytes: std::sync::Arc::new(bytes),
            detail: Default::default(),
        });
    }
    Ok(())
}

/// `PrepareVision`: the image prompt of `messages` for `encoder`.
fn prepare_vision(
    options: &PromptOptions,
    tokenizer: &QwenTokenizer,
    messages: &[ChatMessage],
    encoder: Option<&Encoder>,
    max_context: u32,
) -> Result<std::sync::Arc<VisionPrompt>, String> {
    let encoder = encoder
        .ok_or_else(|| "image input requires a matching --mmproj BF16 sidecar".to_string())?;
    gufo_qwen::vision::prepare(
        tokenizer,
        messages,
        &[],
        &resolve_options(&reasoning(options), options.add_vision_id),
        encoder.identity(),
        max_context,
        None,
    )
    .map(std::sync::Arc::new)
    .map_err(|e| e.message().to_string())
}

/// `LoadQwenVision`: the encoder of a 27B (`qwen35`) or 35B-A3B
/// (`qwen35moe`) trunk, given its architecture and hidden size, when images
/// or a sidecar are given; without `--mmproj`, `mmproj-BF16.gguf` beside the
/// model or one directory up.
fn load_qwen_vision(
    options: &PromptOptions,
    architecture: &str,
    hidden_size: u32,
) -> Result<Option<std::sync::Arc<Encoder>>, String> {
    if options.image_paths.is_empty() && options.vision_model_path.is_empty() {
        return Ok(None);
    }
    let width = gufo_qwen::vision::projection_width(architecture, hidden_size)
        .ok_or("image input supports Qwen3.8-27B, Qwen3.6-35B-A3B and Flash-Next".to_string())?;
    Encoder::open(Path::new(&options.model_path), Path::new(&options.vision_model_path), width)
        .map_err(|e| e.message().to_string())?
        .map(Some)
        .ok_or_else(|| "image input requires a matching --mmproj BF16 sidecar".into())
}

/// The CLI context of Flash-Next (`kDefaultContext`).
const FLASH_NEXT_CONTEXT: u32 = 4096;

/// `LoadFlashNextModel`: the model and a session of the requested mode.
fn load_flash_next(
    options: &PromptOptions,
    load_start: Instant,
) -> Option<(gufo_qwen38_flash_next::engine::Model, gufo_qwen38_flash_next::engine::Session)> {
    use gufo_qwen38_flash_next::engine::{Model, ModelOptions};
    use gufo_qwen38_flash_next::executor::SessionMode;
    let spec = options.speculative_backend.as_str();
    if (!spec.is_empty() && spec != "mtp")
        || (spec == "mtp" && options.min_draft_tokens != 1)
        || gufo_hip::device_memory().is_err()
    {
        eprintln!("Flash-Next requires ROCm and supports MTP with --min-draft-tokens 1");
        return None;
    }
    if options.use_chat_template
        && let Err(error) = flash_next_template(&options.model_path)
    {
        eprintln!("Unsupported Flash-Next chat template: {error}");
        return None;
    }
    let loaded = Model::load(
        Path::new(&options.model_path),
        ModelOptions {
            max_context: FLASH_NEXT_CONTEXT,
            mtp_model_path: (spec == "mtp").then(|| options.mtp_model_path.clone().into()),
            max_draft_tokens: options.draft_tokens,
            vision_model_path: (!options.vision_model_path.is_empty())
                .then(|| options.vision_model_path.clone().into()),
            ..ModelOptions::default()
        },
    );
    load_time(load_start, loaded.is_ok());
    let model = match loaded {
        Ok(model) => model,
        Err(error) => {
            eprintln!("Flash-Next load failed: {error}");
            return None;
        }
    };
    let mode = if spec.is_empty() { SessionMode::Autoregressive } else { SessionMode::Speculative };
    match model.create_session(mode, FLASH_NEXT_CONTEXT) {
        Ok(session) => Some((model, session)),
        Err(error) => {
            eprintln!("Flash-Next session failed: {error}");
            None
        }
    }
}

/// The artifact's chat template is the pinned Qwen3.8 one.
fn flash_next_template(path: &str) -> Result<(), String> {
    let path = Path::new(path);
    let file =
        gufo_hip::MappedFile::open(path).map_err(|e| gufo_core::gguf::open_error(path, &e))?;
    let gguf = gufo_core::gguf::Gguf::parse(file.bytes())?;
    let qwen38 = gufo_qwen::chat_template::is_qwen38_named(&gguf);
    gufo_qwen::chat_template::ChatTemplate::validate_gguf(&gguf, qwen38)
}

/// `GenerateFlashNextResponse`: syncs the prompt, streams the decoded
/// pieces, then the verbose report; appends the reply's bytes to `reply`.
fn respond_flash_next(
    model: &mut gufo_qwen38_flash_next::engine::Model,
    session: &mut gufo_qwen38_flash_next::engine::Session,
    options: &PromptOptions,
    prompt: &[u32],
    mut reply: Option<&mut Vec<u8>>,
) -> Result<(), String> {
    let context = session.context_size() as usize;
    if prompt.is_empty() || prompt.len() >= context || options.max_tokens > context - prompt.len() {
        return Err("Flash-Next prompt and output exceed the 4096-token CLI context".into());
    }
    let input: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    model.sync(session, &input).map_err(|e| format!("Flash-Next prefill failed: {e}"))?;
    let mut sampler = gufo_core::sampling::SamplerState::new(options.sampling.clone(), prompt)
        .map_err(|e| e.to_string())?;
    let mut generated: Vec<u32> = Vec::new();
    let stats_before = session.statistics();
    let start = Instant::now();
    while generated.len() < options.max_tokens {
        let decoded = model
            .decode_step(session, options.max_tokens - generated.len(), &mut sampler, true, 1)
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
    if options.verbose {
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

fn load_time(start: Instant, success: bool) {
    let text = format!("[Model Load]: {} s", cpp_double(start.elapsed().as_secs_f64()));
    if success {
        println!("{text}");
    } else {
        eprintln!("{text} (failed)");
    }
}

/// `PrintTokenTrace`.
fn token_trace(tokens: &[u32]) {
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    let digest: String = Sha256::digest(&bytes).iter().map(|byte| format!("{byte:02x}")).collect();
    eprintln!("[TokenTrace]: count={} sha256={digest}", tokens.len());
}

/// The target with its session and an optional verifier.
struct Engine {
    target: Target,
    draft: Option<Draft>,
}

enum Draft {
    DFlash(Box<DFlashDraft>),
    Mtp(Speculative),
}

struct DFlashDraft {
    model: DFlashModel,
    scratch: DraftScratch,
    /// The scratch's and the draft session's stream, apart from the target's.
    stream: Stream,
    verifier: Verifier,
}

impl Engine {
    fn load(path: &str) -> Result<Self, String> {
        Ok(Self { target: Target::load(Path::new(path), CONTEXT)?, draft: None })
    }

    /// `CreateQwenVerifier`: the requested draft, if any.
    fn attach_draft(&mut self, options: &PromptOptions) -> Result<(), String> {
        match options.speculative_backend.as_str() {
            "dflash2" => self.attach_dflash(options),
            "mtp" => self.attach_mtp(options),
            _ => Ok(()),
        }
    }

    /// `CreateQwenVerifier` for the MTP head: an adaptive draft length,
    /// batched verification, no frontier logits.
    fn attach_mtp(&mut self, options: &PromptOptions) -> Result<(), String> {
        let failed = |e: String| format!("Failed to initialize MTP backend: {e}");
        let stream = self.target.model().stream();
        let model =
            MtpModel::load(stream, Path::new(&options.mtp_model_path), self.target.weights())
                .map_err(failed)?;
        let draft = MtpDraft::new(stream, &model, CONTEXT, options.draft_tokens).map_err(failed)?;
        self.draft = Some(Draft::Mtp(Speculative::mtp(
            Arc::new(model),
            draft,
            options.min_draft_tokens,
            options.draft_tokens,
        )));
        Ok(())
    }

    /// `CreateQwenVerifier` for DFlash2: a fixed block length, batched
    /// verification, no frontier logits.
    fn attach_dflash(&mut self, options: &PromptOptions) -> Result<(), String> {
        let failed = |e: String| format!("Failed to initialize DFlash backend: {e}");
        let policy = DraftPolicy::parse(&options.draft_policy)?;
        let model = DFlashModel::load(
            self.target.model().stream(),
            Path::new(&options.dflash_model_path),
            self.target.weights(),
        )
        .map_err(failed)?;
        let config = DraftConfig::for_model(&model, CONTEXT, options.draft_tokens, policy)
            .map_err(failed)?;
        let stream = Stream::new().map_err(|e| failed(format!("HIP stream: {e}")))?;
        let mut scratch = DraftScratch::new(&stream, &model, CONTEXT).map_err(failed)?;
        let mut verifier = Verifier::new(
            &DraftContext { stream: &stream, model: &model, scratch: &mut scratch },
            config,
            options.min_draft_tokens,
            options.draft_tokens,
        )
        .map_err(failed)?;
        verifier.set_retain_frontier_logits(false);
        self.draft =
            Some(Draft::DFlash(Box::new(DFlashDraft { model, scratch, stream, verifier })));
        Ok(())
    }

    fn generate(
        &mut self,
        prompt: &[u32],
        options: &PromptOptions,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>, String> {
        match &mut self.draft {
            Some(Draft::DFlash(draft)) => {
                let (model, session) = self.target.parts_mut();
                let mut exec = SpecExec {
                    model,
                    draft_model: &draft.model,
                    draft_scratch: &mut draft.scratch,
                    draft_stream: &draft.stream,
                };
                draft.verifier.generate(
                    &mut exec,
                    session,
                    prompt,
                    options.max_tokens,
                    &options.sampling,
                    on_token,
                )
            }
            Some(Draft::Mtp(speculative)) => speculative.generate(
                &mut self.target,
                prompt,
                options.max_tokens,
                &options.sampling,
                on_token,
            ),
            None => {
                let (model, session) = self.target.parts_mut();
                model.generate(session, prompt, options.max_tokens, &options.sampling, on_token)
            }
        }
    }
}

/// `GenerateQwenGpuResponse`: streams the pieces, then the verbose report;
/// appends the reply's bytes to `reply`.
fn respond(
    engine: &mut Engine,
    tokenizer: &QwenTokenizer,
    options: &PromptOptions,
    prompt: &[u32],
    mut reply: Option<&mut Vec<u8>>,
) -> Result<(), String> {
    let mut generated = Vec::new();
    let start = Instant::now();
    let result = engine.generate(prompt, options, |token| {
        let piece = tokenizer.decode(&[token]);
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(&piece);
        let _ = out.flush();
        if let Some(reply) = reply.as_deref_mut() {
            reply.extend_from_slice(&piece);
        }
        generated.push(token);
        true
    });
    let seconds = start.elapsed().as_secs_f64();
    result?;
    println!();
    if options.verbose {
        let stats = match &engine.draft {
            Some(Draft::DFlash(draft)) => {
                let s = draft.verifier.stats();
                Some((s.acceptance_rate(), s.draft_tokens, s.accepted_tokens, s.verification_steps))
            }
            Some(Draft::Mtp(speculative)) => {
                let s = speculative.stats();
                Some((
                    s.acceptance_rate(),
                    s.draft_tokens as u64,
                    s.accepted_tokens as u64,
                    s.verification_steps as u64,
                ))
            }
            None => None,
        };
        if let Some((acceptance, drafted, accepted, steps)) = stats {
            eprintln!(
                "[Speculative]: acceptance={} drafted={drafted} accepted={accepted} verification_steps={steps}",
                cpp_double(f64::from(acceptance))
            );
        }
        let rate = if seconds > 0.0 { generated.len() as f64 / seconds } else { 0.0 };
        println!(
            "Generated {} tokens on GPU in {}s ({} tok/s)",
            generated.len(),
            cpp_double(seconds),
            cpp_double(rate)
        );
        token_trace(&generated);
    }
    Ok(())
}

/// The other engines refuse Gemma 4's provider options.
fn refuse_gemma4_options(o: &PromptOptions) -> Option<ExitCode> {
    let flag = if !o.draft_calibration.is_empty() {
        "--draft-calibration"
    } else if !o.draft_trace.is_empty() {
        "--draft-trace"
    } else if !o.prefill_weights.is_empty() {
        "--prefill-weights"
    } else if o.image_tokens.is_some() {
        "--image-tokens"
    } else {
        return None;
    };
    eprintln!("Error: {flag} applies only to Gemma 4");
    Some(ExitCode::from(2))
}

fn system_message(options: &PromptOptions) -> Option<ChatMessage> {
    (!options.system_prompt.is_empty())
        .then(|| ChatMessage::new(ChatRole::System, options.system_prompt.clone()))
}

/// `RunPrompt`.
pub fn run_prompt(args: &[String]) -> ExitCode {
    let mut o = match parse(args, "prompt") {
        Ok(Some(o)) => o,
        Ok(None) => {
            print_help("prompt");
            return ExitCode::SUCCESS;
        }
        Err(error) if error.is_empty() => {
            print_help("prompt");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("Error: {error}");
            print_help("prompt");
            return ExitCode::from(2);
        }
    };
    if !o.prompt_file.is_empty() {
        let Ok(content) = std::fs::read(&o.prompt_file) else {
            eprintln!("Error: could not open prompt file '{}'", o.prompt_file);
            return ExitCode::from(1);
        };
        let content = String::from_utf8_lossy(&content).into_owned();
        o.prompt_text = if o.prompt_text.is_empty() {
            content
        } else {
            format!("{content}\n{}", o.prompt_text)
        };
    }
    if o.prompt_text.is_empty() && o.model_path.is_empty() {
        print_help("prompt");
        return ExitCode::SUCCESS;
    }
    if o.model_path.is_empty() {
        println!(
            "gufo prompt: prompt received: \"{}\"\n(Specify --model <PATH.gguf> to execute local model generation)",
            o.prompt_text
        );
        return ExitCode::SUCCESS;
    }
    let model_load_start = Instant::now();
    // A model directory the Loom provider claims runs on the server's
    // backend (`RunRunnerPrompt`).
    if loom::supports(&o) {
        resolve_sampling(&mut o);
        return loom::run_prompt(&o, model_load_start);
    }
    if let Some(code) = loom::refuse_directory(&o) {
        return code;
    }
    if gemma4::supports(&o) {
        if let Some(code) = o.refuse_driver_without_draft(model_load_start) {
            return code;
        }
        resolve_sampling(&mut o);
        return gemma4::run_prompt(&o, Instant::now());
    }
    if let Some(code) = refuse_gemma4_options(&o) {
        return code;
    }
    // Inkling 2 Mini has no driver of its own: the server's backend runs it
    // (`RunRunnerPrompt`).
    if inkling2::supports(&o) {
        resolve_sampling(&mut o);
        return inkling2::run_prompt(&o, model_load_start);
    }
    if let Some(code) = o.refuse_driver_without_draft(model_load_start) {
        return code;
    }
    if deepseek::supports(&o) {
        resolve_sampling(&mut o);
        return deepseek::run_prompt(&o, Instant::now());
    }
    if nemotron::supports(&o) {
        resolve_sampling(&mut o);
        return nemotron::run_prompt(&o, Instant::now());
    }
    if qwen35moe::supports(&o) {
        if !dense_backend(&o) {
            return unknown_backend(&o);
        }
        resolve_sampling(&mut o);
        return qwen35moe::run_prompt(&o, Instant::now());
    }
    let flash_next = flash_next_engine(&o);
    if !flash_next && !dense_backend(&o) {
        return unknown_backend(&o);
    }
    resolve_sampling(&mut o);
    let load_start = Instant::now();
    let mut rendered = o.prompt_text.clone();
    // A raw prompt is framing throughout; a templated one keeps its message
    // text out of control-token matching.
    let mut content_spans = Vec::new();
    let mut messages: Vec<ChatMessage> = Vec::new();
    if o.use_chat_template {
        messages.extend(system_message(&o));
        messages.push(ChatMessage::new(ChatRole::User, o.prompt_text.clone()));
        match render(&messages, &[], &resolve_options(&reasoning(&o), o.add_vision_id)) {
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
    if flash_next {
        let Some((mut model, mut session)) = load_flash_next(&o, load_start) else {
            return ExitCode::from(1);
        };
        let prompt = (|| {
            if o.image_paths.is_empty() {
                return Ok(encode_rendered(
                    model.tokenizer(),
                    &rendered,
                    0,
                    rendered.len(),
                    &content_spans,
                ));
            }
            if let Some(last) = messages.last_mut() {
                attach_images(&o, last)?;
            }
            let vision = prepare_vision(
                &o,
                model.tokenizer(),
                &messages,
                model.vision_encoder().map(|e| &**e),
                FLASH_NEXT_CONTEXT,
            )?;
            let tokens: Vec<u32> = vision.tokens.clone();
            model.configure_vision(&mut session, Some(vision))?;
            Ok::<_, String>(tokens)
        })();
        let prompt = match prompt {
            Ok(prompt) => prompt,
            Err(error) => {
                eprintln!("{error}");
                return ExitCode::from(1);
            }
        };
        return match respond_flash_next(&mut model, &mut session, &o, &prompt, None) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                ExitCode::from(1)
            }
        };
    }
    let mut engine = match Engine::load(&o.model_path) {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("Error creating Qwen GPU executor: {error}");
            load_time(load_start, false);
            return ExitCode::from(1);
        }
    };
    load_time(load_start, true);
    let tokenizer = engine.target.weights().tokenizer.clone();
    let mut prompt = encode_rendered(&tokenizer, &rendered, 0, rendered.len(), &content_spans);
    let vision = (|| {
        let config = engine.target.config();
        let encoder = load_qwen_vision(&o, &config.architecture, config.hidden_size)?;
        if o.image_paths.is_empty() {
            return Ok(None);
        }
        if let Some(last) = messages.last_mut() {
            attach_images(&o, last)?;
        }
        let vision = prepare_vision(&o, &tokenizer, &messages, encoder.as_deref(), CONTEXT)?;
        let (model, session) = engine.target.parts_mut();
        model.configure_vision(session, Some(vision.clone()), encoder)?;
        Ok::<_, String>(Some(vision))
    })();
    match vision {
        Ok(Some(vision)) => prompt = vision.tokens.clone(),
        Ok(None) => {}
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(1);
        }
    }
    if o.verbose {
        let c = engine.target.config();
        let mut out = std::io::stdout().lock();
        let mut text = format!(
            "[Engine]: AMD Strix Halo gfx1151 GPU Executor\nModel: {} ({} layers, hidden={}, heads={})\nPrompt tokens ({}): ",
            c.architecture,
            c.num_layers,
            c.hidden_size,
            c.num_attention_heads,
            prompt.len()
        )
        .into_bytes();
        for &token in &prompt {
            text.extend_from_slice(format!("[{token}: '").as_bytes());
            text.extend_from_slice(&tokenizer.decode(&[token]));
            text.extend_from_slice(b"'] ");
        }
        text.extend_from_slice(
            format!("\nMax tokens: {}\n--- Generation Output ---\n", o.max_tokens).as_bytes(),
        );
        let _ = out.write_all(&text);
        let _ = out.flush();
    }
    let result = (|| {
        engine.attach_draft(&o)?;
        respond(&mut engine, &tokenizer, &o, &prompt, None)
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(1)
        }
    }
}

/// The engine of a chat: dense Qwen3.8 or Flash-Next with its session.
enum ChatEngine {
    Dense(Box<Engine>),
    FlashNext(
        Box<gufo_qwen38_flash_next::engine::Model>,
        Box<gufo_qwen38_flash_next::engine::Session>,
    ),
}

/// `RunChat`.
pub fn run_chat(args: &[String]) -> ExitCode {
    let mut o = match parse(args, "chat") {
        Ok(Some(o)) => o,
        Ok(None) => {
            print_help("chat");
            return ExitCode::SUCCESS;
        }
        Err(error) if error.is_empty() => {
            print_help("chat");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("Error: {error}");
            print_help("chat");
            return ExitCode::from(2);
        }
    };
    if o.model_path.is_empty() {
        println!(
            "gufo chat: interactive conversation mode\n(Specify --model <PATH.gguf> to load model weights)"
        );
        return ExitCode::SUCCESS;
    }
    let model_load_start = Instant::now();
    if loom::supports(&o) {
        resolve_sampling(&mut o);
        return loom::run_chat(&o, model_load_start);
    }
    if let Some(code) = loom::refuse_directory(&o) {
        return code;
    }
    if gemma4::supports(&o) {
        if let Some(code) = o.refuse_driver_without_draft(model_load_start) {
            return code;
        }
        resolve_sampling(&mut o);
        return gemma4::run_chat(&o, Instant::now());
    }
    if let Some(code) = refuse_gemma4_options(&o) {
        return code;
    }
    // Inkling 2 Mini has no driver of its own: the server's backend runs it
    // (`RunRunnerChat`).
    if inkling2::supports(&o) {
        resolve_sampling(&mut o);
        return inkling2::run_chat(&o, model_load_start);
    }
    if let Some(code) = o.refuse_driver_without_draft(model_load_start) {
        return code;
    }
    if deepseek::supports(&o) {
        resolve_sampling(&mut o);
        return deepseek::run_chat(&o, Instant::now());
    }
    if nemotron::supports(&o) {
        resolve_sampling(&mut o);
        return nemotron::run_chat(&o, Instant::now());
    }
    if qwen35moe::supports(&o) {
        if !dense_backend(&o) {
            return unknown_backend(&o);
        }
        resolve_sampling(&mut o);
        return qwen35moe::run_chat(&o, Instant::now());
    }
    let flash_next = flash_next_engine(&o);
    if !flash_next && !dense_backend(&o) {
        return unknown_backend(&o);
    }
    resolve_sampling(&mut o);
    let load_start = Instant::now();
    let mut encoder = None;
    let mut engine = if flash_next {
        let Some((model, session)) = load_flash_next(&o, load_start) else {
            return ExitCode::from(1);
        };
        encoder = model.vision_encoder().cloned();
        ChatEngine::FlashNext(Box::new(model), Box::new(session))
    } else {
        let mut engine = match Engine::load(&o.model_path) {
            Ok(engine) => engine,
            Err(error) => {
                eprintln!("Error creating Qwen GPU executor: {error}");
                load_time(load_start, false);
                return ExitCode::from(1);
            }
        };
        let config = engine.target.config();
        let attached =
            load_qwen_vision(&o, &config.architecture, config.hidden_size).and_then(|vision| {
                encoder = vision;
                engine.attach_draft(&o)
            });
        if let Err(error) = attached {
            eprintln!("{error}");
            load_time(load_start, false);
            return ExitCode::from(1);
        }
        if o.verbose {
            println!("[Engine]: AMD Strix Halo gfx1151 GPU Executor");
        }
        ChatEngine::Dense(Box::new(engine))
    };
    // The C++ chat prints the load time once more after a Flash-Next load.
    load_time(load_start, true);
    let (architecture, tokenizer) = match &engine {
        ChatEngine::Dense(engine) => {
            (engine.target.config().architecture.clone(), engine.target.weights().tokenizer.clone())
        }
        ChatEngine::FlashNext(model, _) => ("qwen4exp".to_string(), model.tokenizer().clone()),
    };
    println!("=== Gufo Interactive Chat ({architecture}) ===\nType 'exit' or Ctrl+D to quit.\n");
    let mut history: Vec<ChatMessage> = system_message(&o).into_iter().collect();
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
        let options = resolve_options(&reasoning(&o), o.add_vision_id);
        let rendered = match render(&history, &[], &options) {
            Ok(rendered) => rendered,
            Err(_) => {
                eprintln!("Error formatting chat template.");
                return ExitCode::from(1);
            }
        };
        let mut prompt = encode_rendered(
            &tokenizer,
            &rendered.text,
            0,
            rendered.text.len(),
            &rendered.content_spans,
        );
        print!("<<< Assistant: ");
        let _ = std::io::stdout().flush();
        // The images join the first user turn; every turn prepares them.
        let vision = (|| {
            if std::mem::take(&mut first_turn)
                && let Some(last) = history.last_mut()
            {
                attach_images(&o, last)?;
            }
            if o.image_paths.is_empty() {
                return Ok(None);
            }
            let vision = prepare_vision(&o, &tokenizer, &history, encoder.as_deref(), CONTEXT)?;
            match &mut engine {
                ChatEngine::Dense(engine) => {
                    let (model, session) = engine.target.parts_mut();
                    model.configure_vision(session, Some(vision.clone()), encoder.clone())?
                }
                ChatEngine::FlashNext(model, session) => {
                    model.configure_vision(session, Some(vision.clone()))?
                }
            }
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
        let responded = match &mut engine {
            ChatEngine::Dense(engine) => {
                respond(engine, &tokenizer, &o, &prompt, Some(&mut reply_bytes))
            }
            ChatEngine::FlashNext(model, session) => {
                respond_flash_next(model, session, &o, &prompt, Some(&mut reply_bytes)).map_err(
                    |error| {
                        eprintln!("{error}");
                        error
                    },
                )
            }
        };
        if let Err(error) = responded {
            if !flash_next {
                eprintln!("Generation failed: {error}");
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_prompt(list: &[&str]) -> PromptOptions {
        let args: Vec<String> = list.iter().map(|s| s.to_string()).collect();
        parse(&args, "prompt").unwrap().unwrap()
    }

    /// The selected model decides whether a backend needs its draft model
    /// (upstream's `prompt_test.cpp`).
    #[test]
    fn a_backend_parses_without_its_draft_model() {
        for command in ["prompt", "chat"] {
            for backend in ["dflash2", "mtp", "dspark"] {
                let args = ["--speculative".to_owned(), backend.to_owned()];
                let o = parse(&args, command).unwrap().unwrap();
                assert_eq!(o.speculative_backend, backend, "{command}");
            }
            let args = ["--speculative".to_owned(), "eagle".to_owned()];
            assert!(parse(&args, command).is_err(), "{command}");
        }
    }

    /// A Loom package loads with the speculative configuration `gufo serve`
    /// gives it: the backend and the draft model of that backend's option,
    /// or none, so speculation is never dropped silently (upstream's
    /// `CheckRunnerSpeculative` and `CheckMissingDraftModel`).
    #[test]
    fn runners_receive_the_speculative_settings() {
        use crate::serve_cli::SpeculativeBackend as Backend;
        for command in ["prompt", "chat"] {
            for (flags, backend, draft) in [
                (
                    &["--speculative", "mtp", "--mtp-model", "mtp.gguf", "--dflash-model", "f"][..],
                    Backend::Mtp,
                    "mtp.gguf",
                ),
                (
                    &["--speculative", "dflash2", "--dflash-model", "dflash.gguf"],
                    Backend::DFlash,
                    "dflash.gguf",
                ),
                (&["--dspark-model", "dspark.gguf"], Backend::DSpark, "dspark.gguf"),
                // DFlash2 selected by its model alone (Gufo #1527).
                (&["--dflash-model", "dflash.gguf"], Backend::DFlash, "dflash.gguf"),
                (&[], Backend::Disabled, ""),
                (&["--speculative", "mtp"], Backend::Mtp, ""),
                (&["--speculative", "dflash2"], Backend::DFlash, ""),
                (&["--speculative", "dspark"], Backend::DSpark, ""),
            ] {
                let args: Vec<String> = flags.iter().map(|s| s.to_string()).collect();
                let o = parse(&args, command).unwrap().unwrap();
                assert_eq!(
                    o.speculative(),
                    Ok(SpeculativeConfig { backend, draft_model_path: draft.into() }),
                    "{command} {flags:?}"
                );
            }
        }
    }

    /// `--image` has no count limit, but needs a path.
    #[test]
    fn image_flags_take_any_count() {
        let mut args = Vec::new();
        for _ in 0..17 {
            args.extend(["--image", "a.png"]);
        }
        args.push("Compare");
        assert_eq!(parse_prompt(&args).image_paths.len(), 17);
        let empty: Vec<String> = ["--image", ""].iter().map(|s| s.to_string()).collect();
        assert!(parse(&empty, "prompt").is_err());
    }

    /// The DSpark options of the C++ `ds4.cli` contract; `bench::tests`
    /// checks the same arguments.
    #[test]
    fn dspark_options_match_the_cpp_contract() {
        for (args, backend) in [
            (&["--dspark-model", "support.gguf"][..], "dspark"),
            (&["--speculative", "dspark", "--dspark-model", "support.gguf"], "dspark"),
            (&["--speculative", "off", "--dspark-model", "support.gguf"], ""),
            (&["--dspark-model", "support.gguf", "--speculative", "off"], ""),
            // DSpark's model wins over DFlash2's (Gufo #1527).
            (&["--dflash-model", "d.gguf", "--dspark-model", "support.gguf"], "dspark"),
        ] {
            let o = parse_prompt(args);
            assert_eq!(o.speculative_backend, backend, "{args:?}");
            assert_eq!(o.dspark_model_path, "support.gguf", "{args:?}");
        }
        // The deprecated draft options are accepted and ignored: each model
        // sets its draft settings.
        let o = parse_prompt(&[
            "--dspark-model",
            "support.gguf",
            "--draft-tokens",
            "3",
            "--min-draft-tokens",
            "0",
            "--draft-policy",
            "bogus",
        ]);
        assert_eq!((o.draft_tokens, o.min_draft_tokens), (7, 1));
        assert!(o.draft_policy.is_empty() && !o.draft_tokens_supplied);
    }
}
