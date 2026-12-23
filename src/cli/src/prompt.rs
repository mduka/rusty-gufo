//! `gufo prompt` and `gufo chat` (`src/cli/prompt/prompt.cpp` for the GPU
//! path): dense Qwen autoregressive, with DFlash2 or with an MTP head,
//! Flash-Next autoregressive or with MTP, images on the 27B and Flash-Next,
//! DeepSeek V4 Flash autoregressive or with DSpark (`deepseek`), Gemma 4
//! (`gemma4`), Nemotron 3.5 Bolt (`nemotron`) and Qwen3.6 35B-A3B
//! (`qwen35moe`), the chat template, the
//! verbose report and the terminal chat. The C++ `--cpu` fallback is not
//! offered.

use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gufo_cli::prompt::{Request, TextCommand};
use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_core::sampling::{SamplingConfig, SamplingOverrides, resolve_text_sampling};
use gufo_core::text::{
    ChatMessage, ChatRole, ImagePart, ReasoningEffort, ReasoningOptions, TextModelRunner,
};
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
use gufo_serve::scheduled_backend::ScheduledBackend;
use sha2::{Digest, Sha256};

mod deepseek;
mod gemma4;
pub(crate) mod inkling2;
pub(crate) mod loom;
pub(crate) mod nemochonk;
mod nemotron;
mod qwen35moe;
mod qwen4;

use crate::bench::cpp_double;
use crate::exit::ExitCode;
use crate::host::text;
use crate::sampling_options::{provider_preset_of, sampling_of};
use crate::speculative::{
    SpeculativeConfig, default_mtp_model_path, refuse_driver_without_draft, speculative_config_for,
};

/// `kDefaultContext`, the context `QwenGpuExecutor::CreateFromGguf` takes.
const CONTEXT: u32 = 4096;

/// `PromptOptions`.
struct PromptOptions {
    model_path: String,
    /// `--context`: context tokens per session for a model without a driver
    /// of its own; 0 keeps the model's native context.
    max_context: u32,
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
    /// so it needs one, and sizes its context itself, so it refuses
    /// `--context` (`PrepareForProvider` with `driver`, Gufo #1690). A
    /// checkpoint with its own MTP block drafts from itself, as under `gufo
    /// serve` (`DefaultMtpModelPath`, Gufo #1853). The driver decodes
    /// autoregressively with an empty backend, so `off` becomes one (Gufo
    /// #2191). `id` names the model in the refusal (its provider's ID).
    fn refuse_driver_options(
        &mut self,
        id: impl FnOnce(&Self) -> &'static str,
        start: Instant,
    ) -> Option<ExitCode> {
        crate::speculative::clear_off_for_driver(&mut self.speculative_backend);
        self.mtp_model_path = default_mtp_model_path(
            &self.speculative_backend,
            &self.model_path,
            &self.mtp_model_path,
        );
        refuse_driver_without_draft(
            &self.model_path,
            &self.speculative_backend,
            &self.mtp_model_path,
            &self.dflash_model_path,
            &self.dspark_model_path,
            start,
        )
        .or_else(|| {
            (self.max_context != 0).then(|| {
                crate::speculative::refuse_driver(
                    &self.model_path,
                    &format!(
                        "--context is not supported for {} models in prompt or chat",
                        id(self)
                    ),
                    start,
                )
            })?
        })
    }
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            max_context: 0,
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

/// `ResolvePromptSampling`: the sampling the model's provider recommends
/// for the thinking mode under the options given on the command line; a
/// provider without defaults (Inkling 2 Mini's, NemoChonk Nano's) keeps the
/// command line's.
fn resolve_sampling(options: &mut PromptOptions) {
    options.sampling = resolve_text_sampling(
        provider_preset_of(Path::new(&options.model_path)),
        reasoning(options).enabled,
        &options.sampling,
        &options.sampling_supplied,
    );
}

/// `PromptReasoningOptions`: the reasoning options of a request, for the
/// drivers and the runners on the server's backend alike (Gufo #2190); the
/// automatic choices stay unset, so the model supplies its defaults.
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

/// `TextCommandLineOf` and `CheckTextCommandLine`: the options of the
/// command line gufo-cli parsed, after the checks Gufo's host makes, in its
/// order; the error is the message after `Error: ` (a usage error).
fn options_of(request: &Request) -> Result<PromptOptions, String> {
    // Raw prompts take text only (Gufo #1639).
    if request.raw && !request.images.is_empty() {
        return Err("--raw cannot be used with --image".into());
    }
    let defaults = PromptOptions::default();
    let string = |value: &Option<Vec<u8>>, default: String| value.as_deref().map_or(default, text);
    let draft = &request.draft;
    let (sampling, sampling_supplied) = sampling_of(defaults.sampling.clone(), &request.sampling);
    let gemma4 = crate::host::gemma4_options(&request.provider_options)?;
    let o = PromptOptions {
        model_path: text(&request.model),
        // gufo-cli reads `--context` as a 32-bit count.
        max_context: request
            .max_context
            .map_or(0, |context| u32::try_from(context).unwrap_or(u32::MAX)),
        vision_model_path: text(&request.mmproj),
        image_paths: request.images.iter().map(|image| text(image)).collect(),
        add_vision_id: request.add_vision_id,
        prompt_text: text(&request.prompt),
        prompt_file: text(&request.file),
        system_prompt: text(&request.system),
        max_tokens: request
            .max_tokens
            .map_or(defaults.max_tokens, |tokens| usize::try_from(tokens).unwrap_or(usize::MAX)),
        sampling,
        sampling_supplied,
        reasoning_mode: string(&request.think, defaults.reasoning_mode),
        reasoning_effort: string(&request.reasoning_effort, defaults.reasoning_effort),
        preserve_thinking: string(&request.preserve_thinking, defaults.preserve_thinking),
        // As in Gufo, nothing reads `--no-display-prompt`: the prompt is
        // never echoed.
        use_chat_template: !request.raw,
        verbose: request.verbose,
        // `off` for `none` and `off`; without `--speculative`, the draft
        // model given implies it.
        speculative_backend: crate::speculative::command_line_backend(
            draft.speculative.as_deref(),
            &text(&draft.dflash_model),
            &text(&draft.dspark_model),
        ),
        mtp_model_path: text(&draft.mtp_model),
        dflash_model_path: text(&draft.dflash_model),
        dspark_model_path: text(&draft.dspark_model),
        draft_calibration: gemma4.draft_calibration,
        draft_trace: gemma4.draft_trace,
        prefill_weights: gemma4.prefill_weights,
        image_tokens: gemma4.image_tokens,
        // Each model sets its draft settings: the deprecated options keep
        // the drafter's defaults.
        ..defaults
    };
    o.sampling.validate().map_err(|e| e.message().to_owned())?;
    if request.cpu && !o.speculative_backend.is_empty() && o.speculative_backend != "off" {
        return Err("speculative decoding requires the ROCm backend; remove --cpu".into());
    }
    // The selected model decides whether the backend needs its draft model.
    o.speculative()?;
    for (option, given) in [
        ("--draft-tokens", draft.draft_tokens.is_some()),
        ("--min-draft-tokens", draft.min_draft_tokens.is_some()),
        ("--draft-policy", draft.draft_policy.is_some()),
    ] {
        if given {
            eprintln!("Warning: {option} is deprecated and ignored");
        }
    }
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
    Ok(o)
}

/// Runs `gufo prompt` or `gufo chat` as gufo-cli parsed it (`RunPrompt`,
/// `RunChat`): the exit status, and whether the command's help follows.
pub fn run(command: TextCommand, request: &Request) -> (ExitCode, bool) {
    let mut o = match options_of(request) {
        Ok(o) => o,
        Err(message) => {
            eprintln!("Error: {message}");
            return (ExitCode::from(2), true);
        }
    };
    if request.cpu {
        eprintln!(
            "Error: --cpu is not ported: text models run on the GPU only \
             (docs/development/PARITY.md)"
        );
        return (ExitCode::from(2), false);
    }
    let lora = crate::text_lora::options(&request.lora);
    if command == TextCommand::Chat {
        if let Some(code) = crate::text_lora::refuse(&o.model_path, &lora) {
            return (code, false);
        }
        if lora.requested() {
            return (run_adapted(&mut o, &lora, TextCommand::Chat), false);
        }
        return (run_chat(o), false);
    }
    if !o.prompt_file.is_empty() {
        let Ok(content) = std::fs::read(&o.prompt_file) else {
            eprintln!("Error: could not open prompt file '{}'", o.prompt_file);
            return (ExitCode::from(1), false);
        };
        let content = String::from_utf8_lossy(&content).into_owned();
        o.prompt_text = if o.prompt_text.is_empty() {
            content
        } else {
            format!("{content}\n{}", o.prompt_text)
        };
    }
    if o.prompt_text.is_empty() && o.model_path.is_empty() {
        return (ExitCode::SUCCESS, true);
    }
    if let Some(code) = crate::text_lora::refuse(&o.model_path, &lora) {
        return (code, false);
    }
    if lora.requested() {
        return (run_adapted(&mut o, &lora, TextCommand::Prompt), false);
    }
    (run_prompt(o), false)
}

/// `prompt` or `chat` with text adapters (`RunRunnerPrompt`,
/// `RunRunnerChat`): the model's runner on the server's backend
/// in-process, with one session of `--context` tokens (0: the model's
/// native context); requests apply the adapters' default scales and the
/// sampling defaults of the model's provider, which `RunPrompt` and
/// `RunChat` resolve for `opt.lora` (Qwen's, Flash-Next's and
/// Qwen4-35B-A3B's; Inkling 2 Mini's provider has none, so it keeps the
/// command line's sampling, as without adapters).
fn run_adapted(
    o: &mut PromptOptions,
    lora: &gufo_core::text::lora::TextLoraOptions,
    command: TextCommand,
) -> ExitCode {
    let start = Instant::now();
    resolve_sampling(o);
    let o: &PromptOptions = o;
    let speculative = match o.speculative() {
        Ok(speculative) => speculative,
        Err(message) => {
            eprintln!("Error loading model '{}': {message}", o.model_path);
            return ExitCode::from(1);
        }
    };
    let load = crate::text_lora::AdaptedLoad {
        model: &o.model_path,
        max_context: o.max_context,
        speculative: &speculative,
        vision_model: &o.vision_model_path,
        lora,
    };
    crate::text_lora::run_adapted(&load, start, &Adapted { options: o, command })
}

/// The adapted `prompt` or `chat` of [`run_adapted`].
struct Adapted<'a> {
    options: &'a PromptOptions,
    command: TextCommand,
}

impl crate::text_lora::OnBackend for Adapted<'_> {
    fn run<R: TextModelRunner + 'static>(&self, backend: &ScheduledBackend<R>) -> ExitCode {
        match self.command {
            TextCommand::Chat => loom::chat_on(backend, self.options),
            TextCommand::Prompt => loom::prompt_on(backend, self.options),
        }
    }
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

/// Whether the Rust Flash-Next engine runs `options`: a 2560-wide
/// `qwen4exp` artifact.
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
    if (!spec.is_empty() && spec != "mtp" && spec != "dflash2")
        || (!spec.is_empty() && options.min_draft_tokens != 1)
        || gufo_hip::device_memory().is_err()
    {
        eprintln!(
            "Flash-Next requires ROCm and supports MTP and DFlash2 with --min-draft-tokens 1"
        );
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
            dflash_model_path: (spec == "dflash2")
                .then(|| options.dflash_model_path.clone().into()),
            max_draft_tokens: options.draft_tokens,
            vision_model_path: (!options.vision_model_path.is_empty())
                .then(|| options.vision_model_path.clone().into()),
            ..gufo_qwen38_flash_next::model_options()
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

/// `PrintModelLoadTime` of Gufo's Flash-Next and Qwen4 drivers: the load's
/// whole milliseconds on standard error.
fn engine_load_time(start: Instant, success: bool) {
    let outcome = if success { "success" } else { "failed" };
    eprintln!("Model loaded in {} ms ({outcome}).", start.elapsed().as_millis());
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

/// The ID of the provider whose driver runs `options`' model, after Gemma 4,
/// Inkling 2, NemoChonk and Loom: Gufo's provider IDs, and for the models Gufo runs
/// as extensions ours (Nemotron 3.5 Bolt's model ID, the Qwen3.6
/// extension's provider ID).
fn driver_id(options: &PromptOptions) -> &'static str {
    driver_id_of(Path::new(&options.model_path))
}

/// The ID of the provider whose own driver runs the model at `model`, but
/// for Gemma 4's: dense Qwen's takes every artifact the others do not.
pub(crate) fn driver_id_of(model: &Path) -> &'static str {
    if gufo_deepseek_v4_flash::runner::supports(model) {
        "deepseek4"
    } else if gufo_nemotron::runner::supports(model) {
        "nemotron-3.5-bolt"
    } else if gufo_qwen4_35b_a3b::runner::supports(model) {
        "qwen4-35b-a3b-q4"
    } else if gufo_qwen35moe::runner::is_qwen35moe(model) {
        "qwen35moe"
    } else if gufo_qwen38_flash_next::runner::supports(model) {
        "flash-next-q4"
    } else {
        "qwen27-q4"
    }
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

/// `RunPrompt` once the prompt is read.
fn run_prompt(mut o: PromptOptions) -> ExitCode {
    if o.model_path.is_empty() {
        println!(
            "gufo prompt: prompt received: \"{}\"\n(Specify --model <PATH.gguf> to execute local model generation)",
            o.prompt_text
        );
        return ExitCode::SUCCESS;
    }
    let model_load_start = Instant::now();
    // A model directory the Loom provider claims runs on the server's
    // backend (`RunRunnerPrompt`) with the command line's sampling.
    if loom::supports(&o) {
        return loom::run_prompt(&o, model_load_start);
    }
    if let Some(code) = loom::refuse_directory(&o) {
        return code;
    }
    if gemma4::supports(&o) {
        if let Some(code) = o.refuse_driver_options(|_| "gemma4", model_load_start) {
            return code;
        }
        resolve_sampling(&mut o);
        return gemma4::run_prompt(&o, Instant::now());
    }
    if let Some(code) = refuse_gemma4_options(&o) {
        return code;
    }
    // Inkling 2 Mini and NemoChonk Nano have no driver of their own: the
    // server's backend runs them (`RunRunnerPrompt`) with the command line's
    // sampling, which Gufo resolves only for a driver or adapters.
    if inkling2::supports(&o) {
        return inkling2::run_prompt(&o, model_load_start);
    }
    if nemochonk::supports(&o) {
        return nemochonk::run_prompt(&o, model_load_start);
    }
    if let Some(code) = o.refuse_driver_options(driver_id, model_load_start) {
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
    if qwen4::supports(&o) {
        resolve_sampling(&mut o);
        return qwen4::run_prompt(&o, Instant::now());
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
fn run_chat(mut o: PromptOptions) -> ExitCode {
    if o.model_path.is_empty() {
        println!(
            "gufo chat: interactive conversation mode\n(Specify --model <PATH.gguf> to load model weights)"
        );
        return ExitCode::SUCCESS;
    }
    let model_load_start = Instant::now();
    if loom::supports(&o) {
        return loom::run_chat(&o, model_load_start);
    }
    if let Some(code) = loom::refuse_directory(&o) {
        return code;
    }
    if gemma4::supports(&o) {
        if let Some(code) = o.refuse_driver_options(|_| "gemma4", model_load_start) {
            return code;
        }
        resolve_sampling(&mut o);
        return gemma4::run_chat(&o, Instant::now());
    }
    if let Some(code) = refuse_gemma4_options(&o) {
        return code;
    }
    // Inkling 2 Mini and NemoChonk Nano have no driver of their own: the
    // server's backend runs them (`RunRunnerChat`) with the command line's
    // sampling.
    if inkling2::supports(&o) {
        return inkling2::run_chat(&o, model_load_start);
    }
    if nemochonk::supports(&o) {
        return nemochonk::run_chat(&o, model_load_start);
    }
    if let Some(code) = o.refuse_driver_options(driver_id, model_load_start) {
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
    if qwen4::supports(&o) {
        resolve_sampling(&mut o);
        return qwen4::run_chat(&o, Instant::now());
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
    // The C++ chat prints the load time once more after a Flash-Next load,
    // in that driver's form.
    match &engine {
        ChatEngine::Dense(_) => load_time(load_start, true),
        ChatEngine::FlashNext(..) => engine_load_time(load_start, true),
    }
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

    /// `gufo <command> <args>` through gufo-cli's parser, then
    /// [`options_of`]; `None` when the parser refused the command line.
    fn parse(args: &[&str], command: &str) -> Option<Result<PromptOptions, String>> {
        let argv: Vec<&str> = std::iter::once(command).chain(args.iter().copied()).collect();
        let (_, recorded) = crate::host::record::parse(&argv);
        let (_, request) = recorded.prompt.into_inner()?;
        Some(options_of(&request))
    }

    fn parse_prompt(args: &[&str]) -> PromptOptions {
        parse(args, "prompt").unwrap().unwrap()
    }

    /// The selected model decides whether a backend needs its draft model
    /// (upstream's `prompt_test.cpp`).
    #[test]
    fn a_backend_parses_without_its_draft_model() {
        for command in ["prompt", "chat"] {
            for backend in ["dflash2", "mtp", "dspark"] {
                let o = parse(&["--speculative", backend], command).unwrap().unwrap();
                assert_eq!(o.speculative_backend, backend, "{command}");
            }
            // The parser refuses another backend.
            assert!(parse(&["--speculative", "eagle"], command).is_none(), "{command}");
        }
    }

    /// A Loom package, Inkling 2 Mini and an adapted run load with the
    /// speculative configuration `gufo serve` gives them: the backend and
    /// the draft model of that backend's option, or none, so speculation is
    /// never dropped silently, and an explicit `off` or `none`, which turns
    /// off a drafter of the model's own (upstream's `CheckRunnerSpeculative`
    /// and `CheckMissingDraftModel`, Gufo #2191).
    #[test]
    fn runners_receive_the_speculative_settings() {
        use crate::serve_cli::SpeculativeBackend as Backend;
        for command in ["prompt", "chat"] {
            for (flags, backend, draft, off) in [
                (
                    &["--speculative", "mtp", "--mtp-model", "mtp.gguf", "--dflash-model", "f"][..],
                    Backend::Mtp,
                    "mtp.gguf",
                    false,
                ),
                (
                    &["--speculative", "dflash2", "--dflash-model", "dflash.gguf"],
                    Backend::DFlash,
                    "dflash.gguf",
                    false,
                ),
                (&["--dspark-model", "dspark.gguf"], Backend::DSpark, "dspark.gguf", false),
                // DFlash2 selected by its model alone (Gufo #1527).
                (&["--dflash-model", "dflash.gguf"], Backend::DFlash, "dflash.gguf", false),
                (&[], Backend::Disabled, "", false),
                (&["--speculative", "mtp"], Backend::Mtp, "", false),
                (&["--speculative", "dflash2"], Backend::DFlash, "", false),
                (&["--speculative", "dspark"], Backend::DSpark, "", false),
                (&["--speculative", "off"], Backend::Disabled, "", true),
                (
                    &["--speculative", "none", "--dflash-model", "ignored.gguf"],
                    Backend::Disabled,
                    "",
                    true,
                ),
            ] {
                let o = parse(flags, command).unwrap().unwrap();
                assert_eq!(
                    o.speculative(),
                    Ok(SpeculativeConfig { backend, draft_model_path: draft.into(), off }),
                    "{command} {flags:?}"
                );
            }
        }
    }

    /// A model's own driver decodes an explicit `off` or `none`
    /// autoregressively, with an empty backend, even beside a draft model;
    /// `--cpu` accepts `off` but refuses drafting a draft model implies
    /// (`CheckSpeculativeDefaults`, Gufo #2191).
    #[test]
    fn drivers_take_off_as_no_backend() {
        for command in ["prompt", "chat"] {
            for flags in [
                &["--speculative", "off"][..],
                &["--speculative", "none", "--dflash-model", "ignored"],
            ] {
                let mut o = parse(flags, command).unwrap().unwrap();
                assert_eq!(o.speculative_backend, "off", "{command} {flags:?}");
                // A model path that opens as no GGUF is left to the driver.
                o.model_path = "missing.gguf".into();
                assert_eq!(o.refuse_driver_options(|_| "qwen27-q4", Instant::now()), None);
                assert_eq!(o.speculative_backend, "", "{command} {flags:?}");
            }
            assert!(parse(&["--cpu", "--speculative", "off"], command).unwrap().is_ok());
            assert_eq!(
                parse(&["--cpu", "--dflash-model", "draft"], command).unwrap().err().unwrap(),
                "speculative decoding requires the ROCm backend; remove --cpu"
            );
        }
    }

    /// Every reasoning option reaches the request, for a model's own driver
    /// and the runners on the server's backend alike; the automatic choices
    /// stay unset, and an effort turns thinking on (`CheckPromptSession` and
    /// `CheckChatSession`, Gufo #2190).
    #[test]
    fn requests_receive_the_reasoning_options() {
        let reasoning_of =
            |flags: &[&str], command| reasoning(&parse(flags, command).unwrap().unwrap());
        assert_eq!(
            reasoning_of(&["--reasoning-effort", "low", "--preserve-thinking", "off"], "prompt"),
            ReasoningOptions {
                enabled: Some(true),
                effort: Some(ReasoningEffort::Low),
                preserve_thinking: Some(false),
                budget_tokens: None,
            }
        );
        assert_eq!(reasoning_of(&[], "prompt"), ReasoningOptions::default());
        assert_eq!(
            reasoning_of(&["--reasoning-effort", "xhigh", "--preserve-thinking", "on"], "chat"),
            ReasoningOptions {
                enabled: Some(true),
                effort: Some(ReasoningEffort::XHigh),
                preserve_thinking: Some(true),
                budget_tokens: None,
            }
        );
        assert_eq!(
            reasoning_of(&["--reasoning-effort", "max"], "chat").effort,
            Some(ReasoningEffort::Max)
        );
        assert_eq!(reasoning_of(&["--think", "off"], "chat").enabled, Some(false));
    }

    /// A GGUF whose only metadata is `general.architecture`.
    fn architecture_gguf(dir: &Path, architecture: &str) -> String {
        let string = |bytes: &mut Vec<u8>, text: &str| {
            bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        };
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, architecture);
        let path = dir.join(format!("{architecture}.gguf"));
        std::fs::write(&path, bytes).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// The sampling `prompt` and `chat` resolve (`ResolvePromptSampling`):
    /// the defaults of the model's provider under the options given, for
    /// its driver and, with adapters, its runner. Inkling 2 Mini's provider
    /// has none, so `-s 42` alone stays greedy, with or without adapters, as
    /// in Gufo; `serve` keeps its runner's defaults (temperature 1). NemoChonk
    /// Nano's has none either.
    #[test]
    fn sampling_follows_the_providers_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let resolved = |architecture: &str, flags: &[&str]| {
            let model = architecture_gguf(dir.path(), architecture);
            let mut args = vec!["--model", model.as_str()];
            args.extend_from_slice(flags);
            let [prompt, chat] = ["prompt", "chat"].map(|command| {
                let mut o = parse(&args, command).unwrap().unwrap();
                resolve_sampling(&mut o);
                o.sampling
            });
            assert_eq!(prompt, chat, "{args:?}");
            prompt
        };
        let sampled = |temperature, top_k, top_p| SamplingConfig {
            temperature,
            top_k,
            top_p,
            seed: 42,
            ..SamplingConfig::default()
        };
        let inkling2 = architecture_gguf(dir.path(), "inkling2_loop");
        assert_eq!(
            crate::sampling_options::text_preset_of(Path::new(&inkling2)),
            gufo_core::sampling::TextModelPreset::Inkling2
        );
        assert_eq!(resolved("inkling2_loop", &["-s", "42"]), sampled(0.0, 0, 1.0));
        assert_eq!(resolved("nemochonk", &["-s", "42"]), sampled(0.0, 0, 1.0));
        assert_eq!(
            resolved("inkling2_loop", &["--think", "off", "-s", "42"]),
            sampled(0.0, 0, 1.0)
        );
        assert_eq!(resolved("inkling2_loop", &["-s", "42", "-t", "0.7"]), sampled(0.7, 0, 1.0));
        // Qwen3.6 35B-A3B's provider recommends nothing either.
        assert_eq!(resolved("qwen35moe", &["-s", "42"]), sampled(0.0, 0, 1.0));
        // Flash-Next and Qwen4-35B-A3B (`qwen4exp`).
        assert_eq!(resolved("qwen4exp", &["-s", "42"]), sampled(1.0, 20, 0.95));
        assert_eq!(
            resolved("qwen4exp", &["--think", "off", "-s", "42"]),
            SamplingConfig { presence_penalty: 1.5, ..sampled(0.7, 20, 0.8) }
        );
        assert_eq!(resolved("deepseek4", &["-s", "42"]), sampled(1.0, 0, 0.95));
        assert_eq!(resolved("nemotron_h_moe", &["-s", "42"]), sampled(1.0, 0, 0.95));
        assert_eq!(resolved("gemma4", &["-s", "42"]), sampled(1.0, 64, 0.95));
        assert_eq!(resolved("gemma4", &["-s", "42", "-t", "0"]), sampled(0.0, 64, 0.95));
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
        assert!(parse(&["--image", ""], "prompt").is_none());
    }

    /// The DSpark options of the C++ `ds4.cli` contract; `bench::tests`
    /// checks the same arguments.
    #[test]
    fn dspark_options_match_the_cpp_contract() {
        for (args, backend) in [
            (&["--dspark-model", "support.gguf"][..], "dspark"),
            (&["--speculative", "dspark", "--dspark-model", "support.gguf"], "dspark"),
            // An explicit off keeps its name until a driver takes it.
            (&["--speculative", "off", "--dspark-model", "support.gguf"], "off"),
            (&["--dspark-model", "support.gguf", "--speculative", "off"], "off"),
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

    /// Gufo's host checks after its parser, in its order, and rusty-gufo's
    /// refusal of the CPU fallback after them.
    #[test]
    fn checks_after_the_parser() {
        let refused = |args: &[&str]| parse(args, "prompt").unwrap().err().unwrap_or_default();
        assert_eq!(
            refused(&["--cpu", "--dflash-model", "d.gguf"]),
            "speculative decoding requires the ROCm backend; remove --cpu"
        );
        assert_eq!(refused(&["--think", "maybe"]), "--think must be on, off, or auto");
        assert_eq!(
            refused(&["--think", "off", "--reasoning-effort", "high"]),
            "--reasoning-effort cannot be set while --think is off"
        );
        assert_eq!(refused(&["--image-tokens", "x"]), "invalid value for --image-tokens: x");
        // Raw prompts take no images, but a raw prompt may name a sidecar
        // (Gufo #1639).
        assert_eq!(
            refused(&["--raw", "--image", "a.png", "Compare"]),
            "--raw cannot be used with --image"
        );
        assert!(parse(&["--raw", "--mmproj", "m.gguf", "a"], "prompt").unwrap().is_ok());
        let o = parse_prompt(&["-p", "a", "b", "--raw", "--no-display-prompt", "-n", "9"]);
        assert_eq!(o.prompt_text, "a b");
        assert!(!o.use_chat_template);
        assert_eq!(o.max_tokens, 9);
        assert_eq!(o.max_context, 0);
        assert_eq!(parse_prompt(&["-c", "8192"]).max_context, 8192);
        let o = parse_prompt(&["--image-tokens", "560", "--prefill-weights=compact"]);
        assert_eq!((o.image_tokens, o.prefill_weights.as_str()), (Some(560), "compact"));
        // The CPU fallback is not ported.
        let (_, recorded) = crate::host::record::parse(&["prompt", "--cpu"]);
        let (command, request) = recorded.prompt.into_inner().unwrap();
        assert_eq!(run(command, &request), (ExitCode::from(2), false));
        // Neither prompt nor model: the help follows.
        let (_, recorded) = crate::host::record::parse(&["prompt"]);
        let (command, request) = recorded.prompt.into_inner().unwrap();
        assert_eq!(run(command, &request), (ExitCode::SUCCESS, true));
    }
}
