//! `gufo serve` up to model loading: the configuration of gufo-cli's parsed
//! command line (Gufo's `src/cli/serve/serve_request.cpp`), every check
//! Gufo's host makes after its parser with its message and exit code, and
//! the configuration the serving wiring loads. Voice presets are built
//! separately ([`build_voice_presets`]) because Gufo builds them inside the
//! model load log.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use gufo_cli::serve as cli;
use gufo_core::json::Value;
use gufo_core::sampling::{SamplingConfig, SamplingOverrides};
use gufo_core::text::lora::TextLoraOptions;
use gufo_core::text::{ReasoningEffort, ReasoningOptions};
use gufo_ext_asr::LiveDelay;
use gufo_ext_image::ImageLora;
use gufo_serve::image_api::{ImageLoraOptions, validate_lora_options};
use gufo_serve::logging::LogLevel;
use gufo_serve::openai_chat::{ApiCompat, ResponsesReasoningTarget};
use gufo_serve::pool::{
    TextRunnerDiskCacheOptions, TextRunnerRamCacheOptions, parse_ram_cache_option,
};
use gufo_serve::sampling_request::parse_sampling_config;
use gufo_serve::scheduler::{
    DEFAULT_MAX_BUFFERED_OUTPUT_BYTES, DEFAULT_MAX_BUFFERED_OUTPUT_BYTES_TOTAL,
    DEFAULT_MAX_OUTPUT_BYTES, TextSchedulerPolicy,
};
use gufo_serve::tts_service::TtsVoicePreset;
use gufo_serve::wav::decode_wav;

use crate::host::{live_delay, path, text};
use crate::sampling_options::sampling_of;

/// Options every modality shares; they are accepted on either side of the
/// modality word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerOptions {
    pub host: String,
    pub port: i32,
    pub session_count: usize,
    pub max_connections: usize,
    pub max_request_body_bytes: usize,
    pub api_key: String,
    /// llama-server's `--sse-ping-interval`: seconds a stream may stay
    /// silent before a ping comment; zero or -1 disables pings.
    pub sse_ping_interval: i64,
    /// `-v`, shorthand for `--log-level=debug`.
    pub verbose: bool,
    pub log_level: Option<LogLevel>,
    /// `--arbiter`: the `gufo arbiter` to report to; empty runs alone.
    pub arbiter: String,
}

impl ServerOptions {
    /// The log threshold `--log-level` or `-v` selected; `Info` by default.
    pub fn resolved_log_level(&self) -> LogLevel {
        if self.verbose { LogLevel::Debug } else { self.log_level.unwrap_or(LogLevel::Info) }
    }
}

impl Default for ServerOptions {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            session_count: 1,
            max_connections: 16,
            max_request_body_bytes: 128 * 1024 * 1024,
            api_key: String::new(),
            sse_ping_interval: 15,
            verbose: false,
            log_level: None,
            arbiter: String::new(),
        }
    }
}

/// `TextSpeculativeBackend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeBackend {
    Disabled,
    DFlash,
    DSpark,
    Mtp,
}

impl SpeculativeBackend {
    /// The `speculative=` value of the load log.
    pub fn name(self) -> &'static str {
        match self {
            Self::DFlash => "dflash2",
            Self::DSpark => "dspark",
            Self::Mtp => "mtp",
            Self::Disabled => "off",
        }
    }
}

/// The Gemma 4 provider options (the extension's `extension.json`); an
/// option that was not given keeps Gemma's default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gemma4Options {
    /// `--draft-calibration`: shared or request.
    pub draft_calibration: String,
    /// `--draft-trace`: one JSON line per MTP verification cycle.
    pub draft_trace: String,
    /// `--prefill-weights`: off, compact or decoded.
    pub prefill_weights: String,
    /// `--image-tokens`: soft tokens per image.
    pub image_tokens: Option<i64>,
}

impl Gemma4Options {
    /// The first option given, for the refusal of other models.
    pub fn first_given(&self) -> Option<&'static str> {
        if !self.draft_calibration.is_empty() {
            Some("--draft-calibration")
        } else if !self.draft_trace.is_empty() {
            Some("--draft-trace")
        } else if !self.prefill_weights.is_empty() {
            Some("--prefill-weights")
        } else if self.image_tokens.is_some() {
            Some("--image-tokens")
        } else {
            None
        }
    }
}

/// Everything `serve llm` loads with (the arguments of
/// `InferenceBackend::load` and the backend defaults).
#[derive(Debug, Clone, PartialEq)]
pub struct LlmOptions {
    pub model: String,
    /// `--lora`, `--lora-scaled`, `--steering-ablation` and
    /// `--steering-addition`: the adapter files in adapter ID order, which
    /// the runner registers (`TextLoraOptions`).
    pub lora: TextLoraOptions,
    /// `--mmproj`; empty when not given.
    pub vision_model: String,
    /// `--served-model-name` in command-line order, the first primary; empty
    /// keeps the model's own ID.
    pub served_model_names: Vec<String>,
    /// Zero: the model's native context, resolved at load.
    pub max_context: u32,
    /// Zero: until EOS or the remaining context is exhausted.
    pub max_tokens: usize,
    pub sampling: SamplingConfig,
    /// The sampling options given on the command line; the others follow
    /// the model's recommended defaults.
    pub sampling_supplied: SamplingOverrides,
    pub reasoning: ReasoningOptions,
    /// `--responses-reasoning-target`: where `/v1/responses` puts the raw
    /// reasoning.
    pub responses_reasoning_target: ResponsesReasoningTarget,
    /// `--api-compat`: where the compatibility routes follow llama.cpp.
    pub api_compat: ApiCompat,
    /// `--enable-yarn`: Flash-Next's YaRN, required for a context above the
    /// native one; each session scales only past the native context.
    pub enable_yarn: bool,
    pub speculative: SpeculativeBackend,
    /// `--speculative off` was given: a Loom package with its own drafter
    /// decodes without it (Gufo #1907).
    pub speculative_off: bool,
    /// The DSpark, MTP or (for every other backend) DFlash2 path.
    pub draft_model_path: String,
    pub max_draft_tokens: u32,
    /// Always false: the drafter's default applies (7, Gemma 4 MTP 15).
    pub draft_tokens_supplied: bool,
    pub min_draft_tokens: u32,
    /// Empty: the drafter's default policy (DFlash2 adaptive, Gemma 4 MTP
    /// calibrated).
    pub draft_policy: String,
    /// The deprecated draft options the command line gave. Each model sets
    /// its draft settings, as Gufo's providers do, so they are ignored with
    /// a warning.
    pub ignored_draft_options: Vec<&'static str>,
    /// Gemma 4 only.
    pub gemma4: Gemma4Options,
    /// `--prefill-chunk` was given: deprecated and ignored with a warning,
    /// as every runner splits prompt passes beside decoders by layers.
    pub prefill_chunk_supplied: bool,
    pub scheduler: TextSchedulerPolicy,
    /// `--cache-ram-bytes`: zero is automatic, `off` disables the RAM cache;
    /// see `TextRunnerRamCacheOptions`.
    pub cache_ram: TextRunnerRamCacheOptions,
    /// `--cache-ram-reserve-bytes`: host RAM the cache leaves to the OS and
    /// other processes. `None` keeps the default reserve and automatic
    /// budget.
    pub cache_ram_reserve_bytes: Option<u64>,
    /// Empty disables the disk cache.
    pub cache_disk_directory: PathBuf,
    pub cache_disk_bytes: usize,
    pub cache_disk_staging_bytes: usize,
    /// `--cache-disk-max-age`: retire a disk checkpoint not stored or
    /// restored for this long. `None` keeps checkpoints until their space
    /// is needed.
    pub cache_disk_max_age: Option<Duration>,
}

impl LlmOptions {
    /// The disk cache the `--cache-disk*` options describe.
    pub fn disk_cache(&self) -> TextRunnerDiskCacheOptions {
        TextRunnerDiskCacheOptions {
            directory: self.cache_disk_directory.clone(),
            capacity_bytes: self.cache_disk_bytes,
            staging_capacity_bytes: self.cache_disk_staging_bytes,
            max_age: self.cache_disk_max_age,
            ..TextRunnerDiskCacheOptions::default()
        }
    }
}

/// `serve tts` and `serve asr` (`SpeechOptions`); the voice fields are
/// TTS-only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechOptions {
    pub model: PathBuf,
    pub context: usize,
    /// `--served-model-name` in command-line order, the first primary; empty
    /// keeps the model's own ID.
    pub served_model_names: Vec<String>,
    /// `--voice NAME=PATH` in command-line order.
    pub voice_specs: Vec<(String, String)>,
    pub voice_text_specs: BTreeMap<String, String>,
    pub voice_lang_specs: BTreeMap<String, String>,
    /// `--diarization-model` of `serve asr`; empty without one.
    pub diarization_model: PathBuf,
    /// `--speaker-model` of `serve asr`; empty without one.
    pub speaker_model: PathBuf,
    /// `--live-delay` of `serve asr`.
    pub live_delay: Option<LiveDelay>,
}

/// `serve video` (`VideoServeConfig`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoOptions {
    pub model: PathBuf,
    /// The job storage root (default `video-jobs`).
    pub root: PathBuf,
    /// `--manifest`; `None` checks the root against the model's own source
    /// manifest, where Gufo reads its installed copy.
    pub manifest: Option<PathBuf>,
    /// Completed artifacts expire after this many seconds (default 3600).
    pub ttl_seconds: u64,
    /// Every name is an alias of the root `minimax-h3`: the canonical
    /// names select presets (Gufo #957).
    pub served_model_names: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Modality {
    Llm(Box<LlmOptions>),
    Tts(SpeechOptions),
    Asr(SpeechOptions),
    Image {
        model: PathBuf,
        /// The first is primary; empty serves `Qwen-Image-2.1`.
        served_model_names: Vec<String>,
        /// `--lora` adapters and the `--lora-default` set.
        loras: ImageLoraOptions,
        /// `--steps-default`: steps for requests that omit them; zero keeps
        /// the checkpoint default.
        steps_default: i32,
    },
    Embedding {
        model: PathBuf,
        /// The first is primary; empty serves `embeddinggemma-2`.
        served_model_names: Vec<String>,
        /// Checkpoint prompt for text inputs without `prompt_name`; empty
        /// applies none.
        default_prompt_name: String,
    },
    Rerank {
        model: PathBuf,
        /// The first is primary; empty serves the model's own ID.
        served_model_names: Vec<String>,
    },
    Video(VideoOptions),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServeRequest {
    pub server: ServerOptions,
    pub modality: Modality,
}

/// The raw `serve llm` options before validation.
struct LlmCli {
    model: String,
    /// The adapter files in adapter ID order.
    lora: TextLoraOptions,
    served_model_names: Vec<String>,
    /// Zero: the model's native context.
    max_context: u32,
    /// -1: until EOS or the context is full.
    max_tokens: i64,
    sampling: SamplingConfig,
    sampling_supplied: SamplingOverrides,
    reasoning_mode: String,
    reasoning_effort: String,
    preserve_thinking: String,
    /// -1: unlimited.
    reasoning_budget: i64,
    responses_reasoning_target: String,
    api_compat: String,
    enable_yarn: bool,
    speculative_backend: String,
    dflash_model_path: String,
    draft_policy: String,
    dspark_model_path: String,
    mtp_model_path: String,
    vision_model_path: String,
    draft_tokens: usize,
    /// Set after parsing.
    /// The deprecated draft options given ([`LlmOptions::ignored_draft_options`]).
    ignored_draft_options: Vec<&'static str>,
    min_draft_tokens: usize,
    gemma4: Gemma4Options,
    /// Set after parsing.
    prefill_chunk_supplied: bool,
    max_pending_requests: usize,
    max_pending_requests_per_client: usize,
    request_timeout_ms: u64,
    stall_timeout_ms: u64,
    max_output_bytes: usize,
    max_buffered_output_bytes: usize,
    max_buffered_output_bytes_total: usize,
    cache_ram: TextRunnerRamCacheOptions,
    cache_ram_warm_bytes: Option<usize>,
    cache_ram_reserve_bytes: Option<u64>,
    cache_disk_directory: PathBuf,
    cache_disk_bytes: usize,
    cache_disk_staging_bytes: usize,
    cache_disk_max_age: Option<Duration>,
    log_progress: bool,
}

impl LlmCli {
    fn new() -> Self {
        Self {
            model: String::new(),
            lora: TextLoraOptions::default(),
            served_model_names: Vec::new(),
            max_context: 0,
            max_tokens: -1,
            sampling: SamplingConfig::default(),
            sampling_supplied: SamplingOverrides::default(),
            reasoning_mode: "auto".into(),
            reasoning_effort: "auto".into(),
            preserve_thinking: "auto".into(),
            reasoning_budget: -1,
            responses_reasoning_target: "summary".into(),
            api_compat: "gufo".into(),
            enable_yarn: false,
            speculative_backend: String::new(),
            dflash_model_path: String::new(),
            draft_policy: String::new(),
            dspark_model_path: String::new(),
            mtp_model_path: String::new(),
            vision_model_path: String::new(),
            draft_tokens: 7,
            ignored_draft_options: Vec::new(),
            min_draft_tokens: 1,
            gemma4: Gemma4Options::default(),
            prefill_chunk_supplied: false,
            max_pending_requests: 16,
            // `--max-pending` unless supplied, set after parsing.
            max_pending_requests_per_client: 0,
            request_timeout_ms: 0,
            stall_timeout_ms: 0,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_buffered_output_bytes: DEFAULT_MAX_BUFFERED_OUTPUT_BYTES,
            max_buffered_output_bytes_total: DEFAULT_MAX_BUFFERED_OUTPUT_BYTES_TOTAL,
            cache_ram: TextRunnerRamCacheOptions::default(),
            cache_ram_warm_bytes: None,
            cache_ram_reserve_bytes: None,
            cache_disk_directory: PathBuf::new(),
            cache_disk_bytes: TextRunnerDiskCacheOptions::DEFAULT_CAPACITY_BYTES,
            // Zero: automatic, see `ContinuationDiskStoreOptions`.
            cache_disk_staging_bytes: 0,
            cache_disk_max_age: None,
            log_progress: false,
        }
    }
}

/// `ParseReasoningEffort`.
fn parse_reasoning_effort(value: &str) -> Option<ReasoningEffort> {
    Some(match value {
        "minimal" => ReasoningEffort::Minimal,
        "low" => ReasoningEffort::Low,
        "medium" => ReasoningEffort::Medium,
        "high" => ReasoningEffort::High,
        "xhigh" => ReasoningEffort::XHigh,
        "max" => ReasoningEffort::Max,
        _ => return None,
    })
}

/// `ResolveReasoningDefaults`.
pub fn resolve_reasoning_defaults(
    mode: &str,
    effort: &str,
    preserve: &str,
) -> Result<ReasoningOptions, String> {
    let mut options = ReasoningOptions::default();
    match mode {
        "on" => options.enabled = Some(true),
        "off" => options.enabled = Some(false),
        "auto" => {}
        _ => return Err("--think must be on, off, or auto".into()),
    }
    if effort != "auto" {
        let parsed = parse_reasoning_effort(effort)
            .ok_or("--reasoning-effort must be auto, minimal, low, medium, high, xhigh, or max")?;
        if options.enabled == Some(false) {
            return Err("--reasoning-effort cannot be set while --think is off".into());
        }
        options.enabled = Some(true);
        options.effort = Some(parsed);
    }
    match preserve {
        "on" => options.preserve_thinking = Some(true),
        "off" => options.preserve_thinking = Some(false),
        "auto" => {}
        _ => return Err("--preserve-thinking must be on, off, or auto".into()),
    }
    Ok(options)
}

/// `PORT` as a whole decimal integer (`EnvPortValue`: `std::from_chars`
/// into an `int`); `None` keeps the default. A whole integer outside `int`
/// saturates, so the port check refuses it instead of the default applying.
fn env_port_value(value: &str) -> Option<i32> {
    // `std::from_chars` reads an optional minus and digits, and the whole
    // value must be read.
    let digits = value.strip_prefix('-').unwrap_or(value);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    match value.parse::<i32>() {
        Ok(port) => Some(port),
        Err(error) => match error.kind() {
            std::num::IntErrorKind::PosOverflow => Some(i32::MAX),
            std::num::IntErrorKind::NegOverflow => Some(i32::MIN),
            _ => None,
        },
    }
}

/// The shortest `--stall-timeout-ms`: deep snapshot captures and
/// post-failure device probes legitimately hold progress for tens of
/// seconds.
const MIN_STALL_TIMEOUT_MS: u64 = 60_000;

/// `HOST:PORT` with a non-empty host and a port from 1 to 65535.
fn is_host_port(value: &str) -> bool {
    value.rsplit_once(':').is_some_and(|(host, port)| {
        !host.is_empty() && port.parse::<u16>().is_ok_and(|port| port != 0)
    })
}

/// The checks of the server options (`PrepareServerOptions`), with
/// rusty-gufo's own after Gufo's limits.
fn check_server_options(server: &ServerOptions) -> Result<(), String> {
    let message = if !gufo_serve::http::server::is_listen_address(&server.host) {
        "--host must be an IPv4 or IPv6 address"
    } else if !(0..=65535).contains(&server.port) {
        "--port must be between 0 and 65535"
    } else if server.session_count == 0
        || server.max_connections == 0
        || server.max_request_body_bytes == 0
    {
        "server limits must be positive"
    } else if server.sse_ping_interval < -1 {
        "--sse-ping-interval must be -1 or more"
    } else if !server.arbiter.is_empty() && !is_host_port(&server.arbiter) {
        "--arbiter must be HOST:PORT"
    } else if server.verbose && server.log_level.is_some() {
        // Two spellings of one setting conflict rather than take precedence.
        "--verbose is shorthand for --log-level=debug, so it cannot combine with --log-level"
    } else {
        return Ok(());
    };
    Err(message.into())
}

/// A count the parser read as an unsigned integer, as a `usize`.
fn size(value: u64) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

/// The server options (`ServerOf`): without `--host` or `--port`, the
/// non-empty `HOST` and `PORT` of `env`, else the defaults.
fn server_of(server: &cli::Server, env: &dyn Fn(&str) -> Option<String>) -> ServerOptions {
    let defaults = ServerOptions::default();
    let non_empty = |name: &str| env(name).filter(|value| !value.is_empty());
    let own = &server.rusty_gufo;
    ServerOptions {
        host: match &server.host {
            Some(host) => text(host),
            None => non_empty("HOST").unwrap_or(defaults.host),
        },
        port: match server.port {
            Some(port) => port,
            None => {
                non_empty("PORT").and_then(|port| env_port_value(&port)).unwrap_or(defaults.port)
            }
        },
        session_count: server.session_count.map_or(defaults.session_count, size),
        max_connections: server.max_connections.map_or(defaults.max_connections, size),
        max_request_body_bytes: server
            .max_request_bytes
            .map_or(defaults.max_request_body_bytes, size),
        api_key: own.api_key.as_deref().map(text).unwrap_or_default(),
        sse_ping_interval: own.sse_ping_interval.unwrap_or(defaults.sse_ping_interval),
        verbose: server.verbose,
        // The parser checked the name.
        log_level: server.log_level.as_deref().and_then(|name| LogLevel::from_name(&text(name))),
        arbiter: own.arbiter.as_deref().map(text).unwrap_or_default(),
    }
}

fn names(names: &[Vec<u8>]) -> Vec<String> {
    names.iter().map(|name| text(name)).collect()
}

fn pairs(pairs: &[(Vec<u8>, Vec<u8>)]) -> impl Iterator<Item = (String, String)> {
    pairs.iter().map(|(name, value)| (text(name), text(value)))
}

/// The raw `serve llm` options of `config` (`TextOf`) and the provider
/// tokens Gemma 4 reads.
fn llm_cli_of(config: &cli::text::Config, tokens: &[Vec<u8>]) -> Result<LlmCli, String> {
    if !config.trace_path.is_empty() {
        return Err(
            "--trace is not ported: it writes client content to disk (docs/development/PARITY.md)"
                .into(),
        );
    }
    let mut cli = LlmCli::new();
    let own = &config.rusty_gufo;
    let string = |value: &Option<Vec<u8>>, default: String| value.as_deref().map_or(default, text);
    cli.model = text(&config.model);
    cli.lora = crate::text_lora::options(&config.lora);
    cli.vision_model_path = text(&config.vision_model_path);
    cli.served_model_names = names(&config.served_model_names);
    // The parser bounded the context to 32 bits.
    cli.max_context =
        config.max_context.map_or(0, |context| u32::try_from(context).unwrap_or(u32::MAX));
    cli.enable_yarn = config.enable_yarn;
    cli.max_tokens = config.max_tokens.unwrap_or(cli.max_tokens);
    (cli.sampling, cli.sampling_supplied) =
        sampling_of(SamplingConfig::default(), &config.sampling);
    cli.reasoning_mode = string(&config.reasoning_mode, cli.reasoning_mode);
    cli.reasoning_effort = string(&config.reasoning_effort, cli.reasoning_effort);
    cli.preserve_thinking = string(&config.preserve_thinking, cli.preserve_thinking);
    cli.reasoning_budget = config.reasoning_budget.unwrap_or(cli.reasoning_budget);
    cli.responses_reasoning_target =
        string(&own.responses_reasoning_target, cli.responses_reasoning_target);
    cli.api_compat = string(&own.api_compat, cli.api_compat);
    cli.speculative_backend = text(&config.speculative_backend);
    cli.dflash_model_path = text(&config.dflash_model_path);
    cli.dspark_model_path = text(&config.dspark_model_path);
    cli.mtp_model_path = text(&config.mtp_model_path);
    // Each model sets its draft settings: the deprecated options keep their
    // defaults and are reported.
    cli.ignored_draft_options = [
        ("--draft-tokens", config.draft_tokens_given),
        ("--min-draft-tokens", config.min_draft_tokens_given),
        ("--draft-policy", config.draft_policy_given),
    ]
    .into_iter()
    .filter_map(|(option, given)| given.then_some(option))
    .collect();
    cli.gemma4 = crate::host::gemma4_options(tokens)?;
    cli.prefill_chunk_supplied = config.prefill_chunk_given;
    cli.max_pending_requests = config.max_pending_requests.map_or(cli.max_pending_requests, size);
    // The per-client cap defaults to the whole queue; an explicit value
    // stays bounded by it.
    cli.max_pending_requests_per_client =
        config.max_pending_requests_per_client.map_or(cli.max_pending_requests, size);
    cli.request_timeout_ms = config.request_timeout_ms.unwrap_or(cli.request_timeout_ms);
    cli.stall_timeout_ms = config.stall_timeout_ms.unwrap_or(cli.stall_timeout_ms);
    cli.max_output_bytes = config.max_output_bytes.map_or(cli.max_output_bytes, size);
    cli.max_buffered_output_bytes =
        config.max_buffered_output_bytes.map_or(cli.max_buffered_output_bytes, size);
    cli.max_buffered_output_bytes_total =
        config.max_buffered_output_bytes_total.map_or(cli.max_buffered_output_bytes_total, size);
    if let Some(value) = &config.cache_ram {
        // The parser checked the value.
        cli.cache_ram = parse_ram_cache_option(&text(value))?;
    }
    cli.cache_ram_warm_bytes = own.cache_ram_warm_bytes.map(size);
    cli.cache_disk_directory = path(&config.cache_disk_directory);
    cli.cache_ram_reserve_bytes = config.cache_ram_reserve_bytes;
    cli.cache_disk_bytes = config.cache_disk_bytes.map_or(cli.cache_disk_bytes, size);
    cli.cache_disk_staging_bytes =
        config.cache_disk_staging_bytes.map_or(cli.cache_disk_staging_bytes, size);
    // The parser checked the value.
    cli.cache_disk_max_age = config.cache_disk_max_age_seconds.map(Duration::from_secs);
    cli.log_progress = config.log_progress;
    Ok(cli)
}

/// The refusal of `gufo serve video` without `--model`, after which Gufo
/// prints the video usage.
pub const VIDEO_MODEL_REQUIRED: &str = "--model <DIR> is required for video server";

/// What `gufo serve` loads for `request` (`ServeConfigOf`), after the checks
/// that follow Gufo's parser, in the order rusty-gufo always made them; the
/// error is the message after `Error: ` (exit status 2). `env` gives `HOST`
/// and `PORT`.
pub fn request_of(
    request: &cli::Request,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<ServeRequest, String> {
    let server = server_of(&request.server, env);
    let modality = match &request.modality {
        cli::Modality::Text(config) => {
            let cli = llm_cli_of(config, &request.provider_options)?;
            check_server_options(&server)?;
            // A quieter threshold would discard every progress line.
            if cli.log_progress && server.resolved_log_level() > LogLevel::Info {
                return Err("--log-progress needs --log-level=info or --log-level=debug".into());
            }
            Modality::Llm(Box::new(resolve_llm(cli)?))
        }
        cli::Modality::Speech(config) => {
            let name = if config.tts { "tts" } else { "asr" };
            if !config.mmproj.is_empty() {
                return Err("this model does not take --mmproj".into());
            }
            check_server_options(&server)?;
            if config.model.is_empty() {
                return Err(format!("--model <DIR> is required for {name} server"));
            }
            let options = SpeechOptions {
                model: path(&config.model),
                context: size(config.context),
                served_model_names: names(&config.served_model_names),
                voice_specs: pairs(&config.voices).collect(),
                voice_text_specs: pairs(&config.voice_texts).collect(),
                voice_lang_specs: pairs(&config.voice_languages).collect(),
                diarization_model: path(&config.diarization_model),
                speaker_model: path(&config.speaker_model),
                live_delay: live_delay(&config.live_delay)?,
            };
            if !config.speaker_model.is_empty() && config.diarization_model.is_empty() {
                return Err("--speaker-model requires --diarization-model".into());
            }
            let minimum = if config.tts { 1 } else { 32 };
            if options.context < minimum {
                return Err(format!("--context must be at least {minimum}"));
            }
            if config.tts { Modality::Tts(options) } else { Modality::Asr(options) }
        }
        cli::Modality::Image(config) => {
            check_server_options(&server)?;
            if config.model.is_empty() {
                return Err("--model <DIR> is required for image server".into());
            }
            let loras = ImageLoraOptions {
                files: config.loras.iter().map(|(name, file)| (text(name), path(file))).collect(),
                defaults: config
                    .lora_defaults
                    .iter()
                    .map(|(name, scale)| ImageLora { name: text(name), scale: *scale })
                    .collect(),
            };
            // Adapter names and defaults are usage errors: report them
            // before any weights load.
            validate_lora_options(&loras).map_err(|error| error.message().to_owned())?;
            Modality::Image {
                model: path(&config.model),
                served_model_names: names(&config.served_model_names),
                loras,
                // The parser bounded it to 2..=100.
                steps_default: config.steps_default.map_or(0, |steps| steps as i32),
            }
        }
        cli::Modality::Embedding(config) => {
            check_server_options(&server)?;
            if config.model.is_empty() {
                return Err("--model <DIR> is required for embedding server".into());
            }
            Modality::Embedding {
                model: path(&config.model),
                served_model_names: names(&config.served_model_names),
                default_prompt_name: text(&config.default_prompt_name),
            }
        }
        // `LaunchVideoServer`'s checks, in its order.
        cli::Modality::Video(config) => {
            check_server_options(&server)?;
            let ttl_seconds = config.ttl_seconds.unwrap_or(3600);
            if ttl_seconds == 0 || ttl_seconds > i64::MAX as u64 {
                return Err("--ttl must be a positive duration".into());
            }
            if config.model.is_empty() {
                return Err(VIDEO_MODEL_REQUIRED.into());
            }
            Modality::Video(VideoOptions {
                model: path(&config.model),
                root: config.root.as_deref().map_or_else(|| PathBuf::from("video-jobs"), path),
                manifest: config.manifest.as_deref().map(path),
                ttl_seconds,
                served_model_names: names(&config.served_model_names),
            })
        }
        cli::Modality::Decision(_) => {
            return Err("gufo serve decision is not ported: no decision model is built in \
                        (docs/development/PARITY.md)"
                .into());
        }
        cli::Modality::Rerank(config) => {
            check_server_options(&server)?;
            if config.model.is_empty() {
                return Err("--model <DIR> is required for rerank server".into());
            }
            Modality::Rerank {
                model: path(&config.model),
                served_model_names: names(&config.served_model_names),
            }
        }
        cli::Modality::Media(config) => return Err(refuse_media(config, &server)),
    };
    Ok(ServeRequest { server, modality })
}

/// The longest `--ttl` of a media server, one year (`kMaxTtlSeconds`).
const MAX_MEDIA_TTL_SECONDS: u64 = 365 * 24 * 60 * 60;

/// `LaunchMediaServer`'s checks, in its order, for Gufo's experimental media
/// modalities (audio generation, frame postprocessing, object generation):
/// only Gufo's extensions provide them and no built-in model does, so a
/// command line that passes the checks ends in Gufo's refusal when no
/// provider claims the model (status 2). The job root is neither created
/// nor locked.
fn refuse_media(config: &cli::media::Config, server: &ServerOptions) -> String {
    if let Err(message) = check_server_options(server) {
        return message;
    }
    let subcommand = text(&config.modality);
    if config.model.is_empty() {
        return format!("--model <DIR> is required for the {subcommand} server");
    }
    let ttl_seconds = config.ttl_seconds.unwrap_or(3600);
    if ttl_seconds == 0 || ttl_seconds > MAX_MEDIA_TTL_SECONDS {
        return format!("--ttl must be between 1 and {MAX_MEDIA_TTL_SECONDS} seconds");
    }
    format!("no {} provider claims {}", subcommand.replace('-', "_"), text(&config.model))
}

/// The checks of `serve llm` after parsing, in C++ order.
fn resolve_llm(mut cli: LlmCli) -> Result<LlmOptions, String> {
    let sampling_valid = parse_sampling_config(&Value::object(), &cli.sampling).is_ok();
    // `std::chrono::milliseconds` holds at most i64::MAX.
    if cli.max_tokens < -1
        || cli.max_tokens == 0
        || cli.max_tokens > i64::from(u32::MAX)
        || cli.max_pending_requests_per_client > cli.max_pending_requests
        || cli.max_output_bytes == 0
        || cli.max_buffered_output_bytes == 0
        || cli.max_buffered_output_bytes_total == 0
        || (!cli.cache_disk_directory.as_os_str().is_empty() && cli.cache_disk_bytes == 0)
        || cli.request_timeout_ms > i64::MAX as u64
        || cli.stall_timeout_ms > i64::MAX as u64
        || (cli.stall_timeout_ms != 0 && cli.stall_timeout_ms < MIN_STALL_TIMEOUT_MS)
        || !sampling_valid
    {
        return Err("sampling and scheduling limits are invalid".into());
    }
    let mut reasoning = resolve_reasoning_defaults(
        &cli.reasoning_mode,
        &cli.reasoning_effort,
        &cli.preserve_thinking,
    )?;
    if cli.reasoning_budget < -1 {
        return Err("--reasoning-budget must be -1 or nonnegative".into());
    }
    reasoning.budget_tokens = usize::try_from(cli.reasoning_budget).ok();
    let responses_reasoning_target =
        ResponsesReasoningTarget::parse(&cli.responses_reasoning_target)
            .ok_or("--responses-reasoning-target must be summary, reasoning-text, or reasoning")?;
    let api_compat =
        ApiCompat::parse(&cli.api_compat).ok_or("--api-compat must be gufo or llama.cpp")?;
    if cli.speculative_backend.is_empty() {
        cli.speculative_backend =
            crate::speculative::implied_backend(&cli.dflash_model_path, &cli.dspark_model_path)
                .into();
    }
    let speculative = match cli.speculative_backend.as_str() {
        "" | "off" => SpeculativeBackend::Disabled,
        "dflash2" => SpeculativeBackend::DFlash,
        "dspark" => SpeculativeBackend::DSpark,
        "mtp" => SpeculativeBackend::Mtp,
        other => {
            return Err(format!(
                "speculative backend '{other}' is not supported by the HTTP server"
            ));
        }
    };
    // A missing draft model is the runner's to reject: a checkpoint may carry
    // its own draft.
    let draft_model_path = match speculative {
        SpeculativeBackend::DSpark => cli.dspark_model_path,
        SpeculativeBackend::Mtp => cli.mtp_model_path,
        _ => cli.dflash_model_path,
    };
    if cli.model.is_empty() {
        return Err("--model <PATH> is required".into());
    }
    // A GGUF that carries its own MTP block drafts from itself, as bench and
    // prompt do (Gufo #1853). Anything that is not a readable GGUF file is
    // left to the runner.
    let draft_model_path = match speculative {
        SpeculativeBackend::Mtp => {
            crate::speculative::default_mtp_model_path("mtp", &cli.model, &draft_model_path)
        }
        _ => draft_model_path,
    };
    Ok(LlmOptions {
        model: cli.model,
        lora: cli.lora,
        vision_model: cli.vision_model_path,
        served_model_names: cli.served_model_names,
        max_context: cli.max_context,
        max_tokens: usize::try_from(cli.max_tokens).unwrap_or(0),
        sampling: cli.sampling,
        sampling_supplied: cli.sampling_supplied,
        reasoning,
        responses_reasoning_target,
        api_compat,
        enable_yarn: cli.enable_yarn,
        speculative,
        speculative_off: cli.speculative_backend == "off",
        draft_model_path,
        max_draft_tokens: cli.draft_tokens as u32,
        draft_tokens_supplied: false,
        min_draft_tokens: cli.min_draft_tokens as u32,
        draft_policy: cli.draft_policy,
        ignored_draft_options: cli.ignored_draft_options,
        gemma4: cli.gemma4,
        prefill_chunk_supplied: cli.prefill_chunk_supplied,
        scheduler: TextSchedulerPolicy {
            max_pending_requests: cli.max_pending_requests,
            max_pending_requests_per_client: cli.max_pending_requests_per_client,
            max_output_bytes_per_request: cli.max_output_bytes,
            max_buffered_output_bytes_per_request: cli.max_buffered_output_bytes,
            max_buffered_output_bytes_total: cli.max_buffered_output_bytes_total,
            request_timeout: Duration::from_millis(cli.request_timeout_ms),
            stall_timeout: Duration::from_millis(cli.stall_timeout_ms),
            log_progress: cli.log_progress,
            ..TextSchedulerPolicy::default()
        },
        cache_ram: TextRunnerRamCacheOptions {
            warm_bytes: cli.cache_ram_warm_bytes,
            ..cli.cache_ram
        },
        cache_ram_reserve_bytes: cli.cache_ram_reserve_bytes,
        cache_disk_directory: cli.cache_disk_directory,
        cache_disk_bytes: cli.cache_disk_bytes,
        cache_disk_staging_bytes: cli.cache_disk_staging_bytes,
        cache_disk_max_age: cli.cache_disk_max_age,
    })
}

/// `ReadTextFile`: the file's text without trailing line breaks, or `None`
/// when it cannot be opened. Unreadable content counts as empty (a
/// directory opens but reads nothing), and invalid UTF-8 is replaced.
fn read_text_file(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    let _ = file.read_to_end(&mut bytes);
    let mut text = String::from_utf8_lossy(&bytes).into_owned();
    while text.ends_with('\n') || text.ends_with('\r') {
        text.pop();
    }
    Some(text)
}

/// `ResolveReferenceText`: an existing file's contents, otherwise the value
/// itself as the transcript.
fn resolve_reference_text(value: &str) -> String {
    let path = Path::new(value);
    if path.is_file()
        && let Some(text) = read_text_file(path)
    {
        return text;
    }
    value.to_owned()
}

/// `BuildVoicePresets`: the registered voices from `--voice NAME=WAV` with
/// their `--voice-text` and `--voice-lang` overrides, in any flag order.
/// C++ runs it after the load log started; its error goes to
/// `Error: <message>` with exit code 2.
pub fn build_voice_presets(
    options: &SpeechOptions,
) -> Result<BTreeMap<String, TtsVoicePreset>, String> {
    let mut presets = BTreeMap::new();
    for (name, wav) in &options.voice_specs {
        if presets.contains_key(name) {
            return Err(format!("duplicate --voice name '{name}'"));
        }
        let wav_path = Path::new(wav);
        let Ok(mut file) = std::fs::File::open(wav_path) else {
            return Err(format!("cannot open voice reference {}", wav_path.display()));
        };
        let mut bytes = Vec::new();
        let _ = file.read_to_end(&mut bytes);
        let reference_audio =
            decode_wav(&bytes).map_err(|error| format!("{}: {error}", wav_path.display()))?;
        // An explicit --voice-text wins; otherwise a `.txt` sidecar beside the
        // WAV. With neither, the voice clones from the speaker embedding
        // alone, which needs no transcript.
        let reference_text = match options.voice_text_specs.get(name) {
            Some(text) => resolve_reference_text(text),
            None => read_text_file(&wav_path.with_extension("txt")).unwrap_or_default(),
        };
        presets.insert(
            name.clone(),
            TtsVoicePreset {
                reference_audio,
                speaker_embedding_only: reference_text.is_empty(),
                reference_text,
                language: options.voice_lang_specs.get(name).cloned().unwrap_or_default(),
            },
        );
    }
    if let Some(name) = options.voice_text_specs.keys().find(|name| !presets.contains_key(*name)) {
        return Err(format!("--voice-text names unknown voice '{name}'"));
    }
    if let Some(name) = options.voice_lang_specs.keys().find(|name| !presets.contains_key(*name)) {
        return Err(format!("--voice-lang names unknown voice '{name}'"));
    }
    Ok(presets)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `gufo serve <args>` through gufo-cli's parser, then [`request_of`]
    /// with `env`: the request, or the exit status and the error message
    /// after the parser (a parser error prints its own message and gives
    /// none here).
    fn parse(args: &[&str], env: &[(&str, &str)]) -> Result<ServeRequest, (i32, String)> {
        let args: Vec<&str> = std::iter::once("serve").chain(args.iter().copied()).collect();
        let (code, recorded) = crate::host::record::parse(&args);
        let Some(request) = recorded.serve.into_inner() else {
            return Err((code, String::new()));
        };
        let env: Vec<(String, String)> =
            env.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        let lookup = move |name: &str| {
            env.iter().find(|(key, _)| key == name).map(|(_, value)| value.clone())
        };
        request_of(&request, &lookup).map_err(|message| (2, message))
    }

    fn run_request(args: &[&str], env: &[(&str, &str)]) -> ServeRequest {
        parse(args, env).unwrap_or_else(|error| panic!("{args:?}: {error:?}"))
    }

    /// The error after the parser for `args`.
    fn refused(args: &[&str]) -> String {
        match parse(args, &[]) {
            Err((2, message)) => message,
            other => panic!("{args:?}: {:?}", other.map(|_| ())),
        }
    }

    /// `--max-pending-per-client` defaults to `--max-pending`, so lowering
    /// the queue alone is valid; an explicit value stays bounded by it. 0
    /// turns the queue off: work only runs on a free session
    /// (`serve_test.py`).
    #[test]
    fn per_client_queue_cap_defaults_to_the_queue() {
        let caps = |extra: &[&str]| {
            let args: Vec<&str> =
                ["llm", "--model", "missing.gguf"].iter().chain(extra).copied().collect();
            let Modality::Llm(options) = run_request(&args, &[]).modality else {
                panic!("llm");
            };
            (
                options.scheduler.max_pending_requests,
                options.scheduler.max_pending_requests_per_client,
            )
        };
        assert_eq!(caps(&[]), (16, 16));
        assert_eq!(caps(&["--max-pending", "2"]), (2, 2));
        assert_eq!(caps(&["--max-pending", "1"]), (1, 1));
        assert_eq!(caps(&["--max-pending", "2", "--max-pending-per-client", "2"]), (2, 2));
        assert_eq!(caps(&["--max-pending-per-client", "16"]), (16, 16));
        assert_eq!(caps(&["--max-pending-per-client", "3"]), (16, 3));
        assert_eq!(caps(&["--max-pending", "0"]), (0, 0));
        assert_eq!(caps(&["--max-pending-per-client", "0"]), (16, 0));
        assert_eq!(caps(&["--max-pending", "0", "--max-pending-per-client", "0"]), (0, 0));
        for extra in [
            &["--max-pending", "2", "--max-pending-per-client", "3"][..],
            &["--max-pending-per-client", "17"],
            &["--max-pending", "0", "--max-pending-per-client", "1"],
        ] {
            let args: Vec<&str> =
                ["llm", "--model", "missing.gguf"].iter().chain(extra).copied().collect();
            assert_eq!(refused(&args), "sampling and scheduling limits are invalid", "{extra:?}");
        }
    }

    /// `--log-level` and its `-v` shorthand select one threshold; both
    /// together conflict, and `--log-progress` needs the info tier.
    #[test]
    fn log_level_options() {
        let load = ["llm", "--model", "missing.gguf"];
        let level = |extra: &[&str]| {
            let args: Vec<&str> = load.iter().chain(extra).copied().collect();
            run_request(&args, &[]).server.resolved_log_level()
        };
        assert_eq!(level(&[]), LogLevel::Info);
        for spelling in [&["-v"][..], &["--verbose"], &["--log-level", "debug"]] {
            assert_eq!(level(spelling), LogLevel::Debug, "{spelling:?}");
        }
        assert_eq!(level(&["--log-level=warn"]), LogLevel::Warn);
        // Server options are accepted on either side of the modality.
        assert_eq!(
            run_request(&["--log-level", "error", "llm", "--model", "m.gguf"], &[])
                .server
                .resolved_log_level(),
            LogLevel::Error
        );
        let fails = |extra: &[&str], message: &str| {
            let args: Vec<&str> = load.iter().chain(extra).copied().collect();
            assert!(refused(&args).contains(message), "{extra:?}");
        };
        for both in [
            &["--log-level", "info", "-v"][..],
            &["-v", "--log-level", "warn"],
            &["--verbose", "--log-level=debug"],
        ] {
            fails(both, "cannot combine with --log-level");
        }
        // The parser refuses another level.
        for bad in ["trace", "Debug", "", "info,debug"] {
            let args: Vec<&str> = load.iter().chain(&["--log-level", bad]).copied().collect();
            assert_eq!(parse(&args, &[]).map(|_| ()), Err((2, String::new())), "{bad}");
        }
        for quiet in ["warn", "error"] {
            fails(
                &["--log-progress", "--log-level", quiet],
                "--log-progress needs --log-level=info",
            );
        }
        for chatty in [&["--log-level=info"][..], &["--log-level=debug"], &["-v"]] {
            let args: Vec<&str> =
                load.iter().chain(&["--log-progress"]).chain(chatty).copied().collect();
            let _ = run_request(&args, &[]);
        }
    }

    /// llama-server's `--sse-ping-interval`, in seconds; -1 disables.
    #[test]
    fn sse_ping_interval_option() {
        let interval = |extra: &[&str]| {
            let args: Vec<&str> =
                ["llm", "--model", "m.gguf"].iter().chain(extra).copied().collect();
            run_request(&args, &[]).server.sse_ping_interval
        };
        assert_eq!(interval(&[]), 15);
        assert_eq!(interval(&["--sse-ping-interval", "30"]), 30);
        assert_eq!(interval(&["--sse-ping-interval=-1"]), -1);
        // Before the modality too, as every server option.
        assert_eq!(
            run_request(&["--sse-ping-interval", "5", "tts", "-m", "x"], &[])
                .server
                .sse_ping_interval,
            5
        );
        assert_eq!(
            refused(&["llm", "--model", "m.gguf", "--sse-ping-interval=-2"]),
            "--sse-ping-interval must be -1 or more"
        );
    }

    /// `--api-key` and `--arbiter` are server options of every modality,
    /// on either side of the modality word.
    #[test]
    fn api_key_and_arbiter_options() {
        let request =
            run_request(&["-p", "80", "--api-key", "k", "tts", "-m", "x", "--arbiter=h:9"], &[]);
        assert_eq!((request.server.api_key.as_str(), request.server.port), ("k", 80));
        assert_eq!(request.server.arbiter, "h:9");
        assert!(matches!(request.modality, Modality::Tts(_)));
        assert_eq!(
            refused(&["embedding", "-m", "x", "--arbiter", "h"]),
            "--arbiter must be HOST:PORT"
        );
    }

    /// `--api-compat` selects Gufo's or llama.cpp's request semantics; Gufo
    /// is the default and no other value is accepted.
    #[test]
    fn api_compat_option() {
        let compat = |extra: &[&str]| {
            let args: Vec<&str> =
                ["llm", "--model", "m.gguf"].iter().chain(extra).copied().collect();
            let Modality::Llm(options) = run_request(&args, &[]).modality else {
                panic!("llm");
            };
            options.api_compat
        };
        assert_eq!(compat(&[]), ApiCompat::Gufo);
        assert_eq!(compat(&["--api-compat", "gufo"]), ApiCompat::Gufo);
        assert_eq!(compat(&["--api-compat", "llama.cpp"]), ApiCompat::LlamaCpp);
        for value in ["llama-cpp", "upstream", ""] {
            assert_eq!(
                refused(&["llm", "--model", "m.gguf", "--api-compat", value]),
                "--api-compat must be gufo or llama.cpp",
                "{value}"
            );
        }
    }

    #[test]
    fn responses_reasoning_target_option() {
        let target = |extra: &[&str]| {
            let args: Vec<&str> =
                ["llm", "--model", "m.gguf"].iter().chain(extra).copied().collect();
            let Modality::Llm(options) = run_request(&args, &[]).modality else {
                panic!("llm");
            };
            options.responses_reasoning_target
        };
        assert_eq!(target(&[]), ResponsesReasoningTarget::Summary);
        for (value, expected) in [
            ("summary", ResponsesReasoningTarget::Summary),
            ("reasoning-text", ResponsesReasoningTarget::ReasoningText),
            ("reasoning", ResponsesReasoningTarget::Reasoning),
        ] {
            assert_eq!(target(&["--responses-reasoning-target", value]), expected);
        }
        // One target only: no lists, no aliases.
        for value in ["summary,reasoning-text", "reasoning_text", "none"] {
            assert_eq!(
                refused(&["llm", "--model", "m.gguf", "--responses-reasoning-target", value]),
                "--responses-reasoning-target must be summary, reasoning-text, or reasoning",
                "{value}"
            );
        }
    }

    #[test]
    fn llm_options_resolve() {
        let request = run_request(
            &[
                "-p",
                "9000",
                "llm",
                "-m",
                "model.gguf",
                "--mmproj",
                "vision.gguf",
                "-c",
                "8192",
                "-n",
                "64",
                "-t",
                "0.7",
                "--seed",
                "3",
                "--think",
                "on",
                "--reasoning-effort",
                "high",
                "--preserve-thinking",
                "off",
                "--speculative",
                "dflash2",
                "--dflash-model",
                "draft.gguf",
                "--draft-policy",
                "fixed",
                "-d",
                "5",
                "--prefill-chunk",
                "256",
                "--max-pending",
                "8",
                "--max-pending-per-client",
                "2",
                "--request-timeout-ms",
                "1500",
                "--cache-ram-warm-bytes",
                "0",
                "--cache-ram-bytes",
                "1073741824",
                "--cache-ram-reserve-bytes",
                "17179869184",
                "--cache-disk",
                "cache",
                "--cache-disk-max-age",
                "24h",
                "-j",
                "4",
                "--api-key=k",
                "-v",
            ],
            &[("HOST", "0.0.0.0")],
        );
        assert_eq!(
            request.server,
            ServerOptions {
                host: "0.0.0.0".into(),
                port: 9000,
                session_count: 4,
                api_key: "k".into(),
                verbose: true,
                ..ServerOptions::default()
            }
        );
        let Modality::Llm(options) = request.modality else {
            panic!("llm");
        };
        assert_eq!(options.model, "model.gguf");
        assert_eq!(options.vision_model, "vision.gguf");
        assert_eq!((options.max_context, options.max_tokens), (8192, 64));
        assert_eq!(options.sampling.temperature, 0.7);
        assert_eq!(options.sampling.seed, 3);
        assert_eq!(
            options.reasoning,
            ReasoningOptions {
                enabled: Some(true),
                effort: Some(ReasoningEffort::High),
                preserve_thinking: Some(false),
                budget_tokens: None,
            }
        );
        assert_eq!(options.speculative, SpeculativeBackend::DFlash);
        assert_eq!(options.speculative.name(), "dflash2");
        assert_eq!(options.draft_model_path, "draft.gguf");
        // The deprecated draft options are ignored: the model's defaults
        // apply.
        assert_eq!((options.max_draft_tokens, options.min_draft_tokens), (7, 1));
        assert_eq!(options.ignored_draft_options, ["--draft-tokens", "--draft-policy"]);
        assert!(options.prefill_chunk_supplied);
        assert_eq!(options.scheduler.max_pending_requests, 8);
        assert_eq!(options.scheduler.max_pending_requests_per_client, 2);
        assert_eq!(options.scheduler.request_timeout, Duration::from_millis(1500));
        assert_eq!(options.cache_disk_directory, PathBuf::from("cache"));
        assert_eq!(options.cache_disk_bytes, 8 << 30);
        assert_eq!(options.cache_disk_staging_bytes, 0, "no staging option");
        assert_eq!(options.cache_disk_max_age, Some(Duration::from_secs(86400)));
        assert_eq!(options.disk_cache().max_age, Some(Duration::from_secs(86400)));
        assert_eq!(options.cache_ram_reserve_bytes, Some(16 << 30));
        // The warm backing stays set whatever the budget option's position.
        assert_eq!(
            options.cache_ram,
            TextRunnerRamCacheOptions {
                capacity_bytes: 1 << 30,
                enabled: true,
                warm_bytes: Some(0),
            }
        );

        // Defaults, and DSpark selected by its model alone.
        let request = run_request(
            &["--dspark-model", "s.gguf", "-m", "m.gguf"],
            &[("PORT", "x"), ("GUFO_PORT", "7")],
        );
        // An invalid PORT keeps the default; GUFO_PORT is no alias.
        assert_eq!(request.server.port, 8080);
        let Modality::Llm(options) = request.modality else {
            panic!("llm");
        };
        assert_eq!(options.model, "m.gguf");
        assert_eq!(options.speculative, SpeculativeBackend::DSpark);
        assert_eq!(options.draft_model_path, "s.gguf");
        // The per-client cap defaults to the whole queue.
        assert_eq!(
            options.scheduler,
            TextSchedulerPolicy {
                max_pending_requests_per_client: 16,
                ..TextSchedulerPolicy::default()
            }
        );
        assert!(!options.prefill_chunk_supplied);
        assert_eq!(options.cache_disk_max_age, None, "no age limit by default");
        assert_eq!(options.reasoning, ReasoningOptions::default());
        assert_eq!(options.sampling, SamplingConfig::default());
        // Unset: the model's default, and the default host reserve.
        assert_eq!(options.cache_ram.warm_bytes, None);
        assert_eq!(options.cache_ram_reserve_bytes, None);

        let request = run_request(
            &["--dflash-model", "d.gguf", "-m", "m.gguf"],
            &[("PORT", "7"), ("HOST", "1.2.3.4"), ("GUFO_HOST", "5.6.7.8")],
        );
        assert_eq!((request.server.host.as_str(), request.server.port), ("1.2.3.4", 7));
        let Modality::Llm(options) = request.modality else {
            panic!("llm");
        };
        // DFlash2 selected by its model alone (Gufo #1527).
        assert_eq!(options.speculative, SpeculativeBackend::DFlash);
        assert_eq!(options.draft_model_path, "d.gguf");

        let request =
            run_request(&["-m", "m.gguf"], &[("GUFO_PORT", "7"), ("GUFO_HOST", "1.2.3.4")]);
        assert_eq!(
            (request.server.host.as_str(), request.server.port),
            (ServerOptions::default().host.as_str(), 8080),
            "the GUFO_HOST and GUFO_PORT aliases are gone"
        );
        // `--trace` is not ported.
        assert!(refused(&["-m", "m.gguf", "--trace", "t.jsonl"]).starts_with("--trace is not"));
    }

    /// Every whole decimal integer `PORT` applies, so one outside the port
    /// range is refused even beyond `int`; anything else keeps the default
    /// (Gufo #1738, `serve_port_env_test.py`).
    #[test]
    fn whole_integer_ports_apply() {
        let port = |value: &str| match parse(&["llm", "-m", "m.gguf"], &[("PORT", value)]) {
            Ok(request) => Ok(request.server.port),
            Err((_, message)) => Err(message),
        };
        const REFUSED: &str = "--port must be between 0 and 65535";
        for (value, applied) in [("8080", 8080), ("40000", 40000), ("65535", 65535)] {
            assert_eq!(port(value), Ok(applied), "PORT={value}");
        }
        for value in [
            "65536",
            "70000",
            "-5",
            "2147483647",
            "2147483648",
            "3000000000",
            "99999999999",
            "-3000000000",
        ] {
            assert_eq!(port(value), Err(REFUSED.to_owned()), "PORT={value}");
        }
        for value in ["8080abc", "", "+80", " 80", "99999999999abc", "-"] {
            assert_eq!(port(value), Ok(8080), "PORT={value:?}");
        }
        assert_eq!(env_port_value("-0"), Some(0));
        assert_eq!(env_port_value("-2147483648"), Some(i32::MIN));
    }

    /// Gemma 4's provider options parse into [`Gemma4Options`]; the
    /// deprecated draft options are accepted and ignored, so Gemma 4 MTP
    /// keeps its own defaults (15 tokens, calibrated).
    #[test]
    fn gemma4_options_parse() {
        let Modality::Llm(options) = run_request(
            &[
                "llm",
                "-m",
                "gemma.gguf",
                "--speculative",
                "mtp",
                "--mtp-model",
                "mtp.gguf",
                "--draft-policy",
                "confidence",
                "--draft-calibration",
                "request",
                "--draft-trace",
                "trace.jsonl",
                "--prefill-weights",
                "compact",
                "--image-tokens",
                "560",
            ],
            &[],
        )
        .modality
        else {
            panic!("llm");
        };
        assert_eq!(options.speculative, SpeculativeBackend::Mtp);
        assert_eq!(options.draft_model_path, "mtp.gguf");
        assert_eq!(options.draft_policy, "");
        assert_eq!(options.ignored_draft_options, ["--draft-policy"]);
        assert!(!options.draft_tokens_supplied);
        assert_eq!(
            options.gemma4,
            Gemma4Options {
                draft_calibration: "request".into(),
                draft_trace: "trace.jsonl".into(),
                prefill_weights: "compact".into(),
                image_tokens: Some(560),
            }
        );
        assert_eq!(options.gemma4.first_given(), Some("--draft-calibration"));
        let Modality::Llm(options) =
            run_request(&["llm", "-m", "m.gguf", "-d", "3", "--min-draft-tokens", "2"], &[])
                .modality
        else {
            panic!("llm");
        };
        assert!(!options.draft_tokens_supplied);
        assert_eq!((options.max_draft_tokens, options.min_draft_tokens), (7, 1));
        assert_eq!(options.ignored_draft_options, ["--draft-tokens", "--min-draft-tokens"]);
        assert_eq!(options.gemma4, Gemma4Options::default());
        assert_eq!(options.gemma4.first_given(), None);
        // An explicit budget is kept for the runner to check, zero included.
        let Modality::Llm(options) =
            run_request(&["llm", "-m", "m.gguf", "--image-tokens", "0"], &[]).modality
        else {
            panic!("llm");
        };
        assert_eq!(options.gemma4.image_tokens, Some(0));
        assert_eq!(
            refused(&["llm", "-m", "m.gguf", "--image-tokens", "x"]),
            "invalid value for --image-tokens: x"
        );
        for extra in [
            &["--speculative", "mtp", "--draft-policy", "adaptive"][..],
            &["--draft-policy", "calibrated"],
            // The runner decides on a missing draft model.
            &["--speculative", "dflash2", "--min-draft-tokens", "2"],
            &["--speculative", "dflash2", "--dflash-model", "d", "--draft-policy", "fixed"],
        ] {
            let args: Vec<&str> = ["llm", "-m", "m.gguf"].iter().chain(extra).copied().collect();
            assert!(parse(&args, &[]).is_ok(), "{extra:?}");
        }
    }

    #[test]
    fn llm_defaults_follow_the_model() {
        let limits = |args: &[&str]| {
            let Modality::Llm(options) = run_request(args, &[]).modality else {
                panic!("llm");
            };
            (options.max_context, options.max_tokens)
        };
        assert_eq!(limits(&["llm", "-m", "m"]), (0, 0), "native context, until EOS");
        assert_eq!(limits(&["llm", "-m", "m", "-n", "-1"]), (0, 0));
        assert_eq!(limits(&["llm", "-m", "m", "-c", "4096", "-n", "7"]), (4096, 7));
    }

    #[test]
    fn the_embedding_modality_resolves() {
        let request = run_request(&["-p", "8090", "embedding", "--model", "eg2"], &[]);
        assert_eq!(request.server.port, 8090);
        assert_eq!(
            request.modality,
            Modality::Embedding {
                model: "eg2".into(),
                served_model_names: Vec::new(),
                default_prompt_name: String::new(),
            }
        );
        let request =
            run_request(&["embedding", "-m", "eg2", "--default-prompt-name", "query"], &[]);
        assert!(matches!(
            request.modality,
            Modality::Embedding { default_prompt_name, .. } if default_prompt_name == "query"
        ));
        let request = run_request(
            &[
                "embedding",
                "-m",
                "eg2",
                "--served-model-name",
                "vectors",
                "--served-model-name=text-embedding-3-small",
            ],
            &[],
        );
        assert!(matches!(
            request.modality,
            Modality::Embedding { served_model_names, .. }
                if served_model_names == ["vectors", "text-embedding-3-small"]
        ));
        assert_eq!(refused(&["embedding"]), "--model <DIR> is required for embedding server");
        // The parser refuses the options of other modalities.
        for args in [&["embedding", "-m", "x", "-j", "2"][..], &["embedding", "--context", "8"]] {
            assert_eq!(parse(args, &[]).map(|_| ()), Err((2, String::new())), "{args:?}");
        }
    }

    /// `tests/cli/serve_test.py`'s adapter cases: `--lora`/`--lora-default`
    /// syntax, and names and defaults refused as usage errors before any
    /// file is opened.
    #[test]
    fn image_lora_options() {
        let request = run_request(
            &[
                "image",
                "-m",
                "img",
                "--lora",
                "style=/x/style.safetensors",
                "--lora=ink=/y/ink.safetensors",
                "--lora-default",
                "style:0.8",
                "--lora-default",
                "ink:-1e-1",
            ],
            &[],
        );
        let Modality::Image { loras, .. } = request.modality else {
            panic!("image modality");
        };
        assert_eq!(
            loras.files,
            [
                ("style".to_owned(), PathBuf::from("/x/style.safetensors")),
                ("ink".to_owned(), PathBuf::from("/y/ink.safetensors")),
            ]
        );
        let lora = |name: &str, scale| ImageLora { name: name.into(), scale };
        assert_eq!(loras.defaults, [lora("style", 0.8), lora("ink", -0.1)]);
        // The parser refuses malformed specs.
        let malformed = |args: &[&str]| {
            assert_eq!(parse(args, &[]).map(|_| ()), Err((2, String::new())), "{args:?}");
        };
        malformed(&["image", "--model", "x", "--lora", "bad"]);
        for spec in ["x", "x:", ":1", "x:1y", "x:+1", "x:1e40"] {
            malformed(&["image", "--model", "x", "--lora-default", spec]);
        }
        malformed(&["tts", "--lora", "a=b"]);
        let usage = |args: &[&str], message: &str| {
            assert!(refused(args).contains(message), "{args:?}");
        };
        usage(
            &["image", "--model", "/missing", "--lora", "a b=/x"],
            "must be 1-64 of [A-Za-z0-9._-]",
        );
        usage(
            &["image", "--model", "/missing", "--lora", "a=/x", "--lora-default", "b:1"],
            "--lora-default names unknown adapter",
        );
        usage(
            &["image", "--model", "/missing", "--lora", "a=/x", "--lora-default", "a:inf"],
            "LoRA scale must be finite and at most 10 in magnitude",
        );
    }

    /// `serve image --steps-default N` reaches the image service; the parser
    /// refuses a count outside 2..=100 (Gufo #1860, `serve_test.py`).
    #[test]
    fn image_steps_default() {
        let steps = |extra: &[&str]| {
            let args: Vec<&str> = ["image", "-m", "img"].iter().chain(extra).copied().collect();
            let Modality::Image { steps_default, .. } = run_request(&args, &[]).modality else {
                panic!("image modality");
            };
            steps_default
        };
        assert_eq!(steps(&[]), 0);
        assert_eq!(steps(&["--steps-default", "20"]), 20);
        assert_eq!(steps(&["--steps-default=100"]), 100);
        for value in ["1", "101", "x"] {
            let args = ["image", "--model", "x", "--steps-default", value];
            assert_eq!(parse(&args, &[]).map(|_| ()), Err((2, String::new())), "{value}");
        }
    }

    #[test]
    fn media_modalities_resolve() {
        let request = run_request(&["image", "-m", "img", "--served-model-name", "pic"], &[]);
        assert_eq!(
            request.modality,
            Modality::Image {
                model: "img".into(),
                served_model_names: vec!["pic".into()],
                loras: ImageLoraOptions::default(),
                steps_default: 0,
            }
        );
        // Every modality takes the 128 MiB default (Gufo #2021); an explicit
        // limit before or after the modality is kept.
        assert_eq!(request.server.max_request_body_bytes, 128 << 20);
        for args in [
            &["--max-request-bytes", "1000", "image", "-m", "img"][..],
            &["image", "-m", "img", "--max-request-bytes", "1000"],
        ] {
            assert_eq!(run_request(args, &[]).server.max_request_body_bytes, 1000);
        }
        assert_eq!(run_request(&["tts", "-m", "x"], &[]).server.max_request_body_bytes, 128 << 20);
        // Every modality takes aliases after the primary ID, each once: the
        // parser refuses a repeated one.
        for modality in ["image", "tts", "asr", "embedding"] {
            let args =
                [modality, "-m", "x", "--served-model-name", "a", "--served-model-name", "a"];
            assert_eq!(parse(&args, &[]).map(|_| ()), Err((2, String::new())), "{modality}");
        }
        let request = run_request(
            &[
                "asr",
                "-m",
                "asr",
                "--served-model-name",
                "whisper-1",
                "--served-model-name",
                "gpt-4o-transcribe",
            ],
            &[],
        );
        assert!(matches!(
            request.modality,
            Modality::Asr(SpeechOptions { served_model_names, .. })
                if served_model_names == ["whisper-1", "gpt-4o-transcribe"]
        ));
        let request = run_request(&["asr", "-m", "asr", "--diarization-model", "who"], &[]);
        assert!(matches!(
            request.modality,
            Modality::Asr(SpeechOptions { diarization_model, .. })
                if diarization_model == Path::new("who")
        ));
        let both = ["asr", "-m", "asr", "--diarization-model", "who", "--speaker-model=voices"];
        assert!(matches!(
            run_request(&both, &[]).modality,
            Modality::Asr(SpeechOptions { speaker_model, .. })
                if speaker_model == Path::new("voices")
        ));
        let request = run_request(&["asr", "-m", "asr", "--live-delay", "xhigh"], &[]);
        assert!(matches!(
            request.modality,
            Modality::Asr(SpeechOptions { live_delay: Some(LiveDelay::XHigh), .. })
        ));
        let request = run_request(
            &[
                "tts",
                "-m",
                "tts",
                "--voice",
                "a=a.wav",
                "--voice-text=a=hello",
                "--voice-lang",
                "a=german",
                "-c",
                "1",
            ],
            &[],
        );
        let Modality::Tts(options) = request.modality else {
            panic!("tts");
        };
        assert_eq!(options.context, 1);
        assert_eq!(options.voice_specs, [("a".to_owned(), "a.wav".to_owned())]);
        assert_eq!(options.voice_text_specs["a"], "hello");
        assert_eq!(options.voice_lang_specs["a"], "german");
        let request = run_request(&["asr", "--model", "asr"], &[]);
        let Modality::Asr(options) = request.modality else {
            panic!("asr");
        };
        assert_eq!(options.context, 1024);
        assert_eq!(refused(&["asr", "-m", "x", "-c", "31"]), "--context must be at least 32");
        assert_eq!(
            refused(&["tts", "-m", "x", "--mmproj", "p"]),
            "this model does not take --mmproj"
        );
    }

    #[test]
    fn the_rerank_modality_resolves() {
        let request = run_request(&["-p", "8091", "rerank", "--model", "qr"], &[]);
        assert_eq!(request.server.port, 8091);
        assert_eq!(
            request.modality,
            Modality::Rerank { model: "qr".into(), served_model_names: Vec::new() }
        );
        let request = run_request(
            &["rerank", "-m", "qr", "--served-model-name", "ranker", "--served-model-name=r2"],
            &[],
        );
        assert!(matches!(
            request.modality,
            Modality::Rerank { served_model_names, .. } if served_model_names == ["ranker", "r2"]
        ));
        assert_eq!(refused(&["rerank"]), "--model <DIR> is required for rerank server");
        // The parser refuses the options of other modalities.
        for args in [&["rerank", "-m", "x", "-j", "2"][..], &["rerank", "--context", "8"]] {
            assert_eq!(parse(args, &[]).map(|_| ()), Err((2, String::new())), "{args:?}");
        }
    }

    /// `serve llm --speculative mtp` without `--mtp-model` drafts from a GGUF
    /// that carries its own MTP block, as prompt and bench do; anything else
    /// keeps the given path for the runner to judge (Gufo #1853,
    /// `DefaultMtpModelPathForFile`).
    #[test]
    fn mtp_drafts_from_a_gguf_with_its_mtp_block() {
        let dir = tempfile::tempdir().unwrap();
        let (head, plain) = (dir.path().join("head.gguf"), dir.path().join("plain.gguf"));
        crate::speculative::tests::mtp_gguf(&head, true);
        crate::speculative::tests::mtp_gguf(&plain, false);
        let draft = |model: &Path, extra: &[&str]| {
            let model = model.to_string_lossy().into_owned();
            let args: Vec<&str> =
                ["llm", "-m", model.as_str()].iter().chain(extra).copied().collect();
            let Modality::Llm(options) = run_request(&args, &[]).modality else {
                panic!("llm");
            };
            options.draft_model_path
        };
        let mtp = ["--speculative", "mtp"];
        assert_eq!(draft(&head, &mtp), head.to_string_lossy());
        assert_eq!(draft(&head, &["--speculative", "mtp", "--mtp-model", "d.gguf"]), "d.gguf");
        assert_eq!(draft(&head, &[]), "");
        assert_eq!(draft(&head, &["--speculative", "dflash2"]), "");
        assert_eq!(draft(&plain, &mtp), "");
        assert_eq!(draft(dir.path(), &mtp), "");
        assert_eq!(draft(&dir.path().join("missing.gguf"), &mtp), "");
    }

    /// `--lora`, `--lora-scaled` and the steering options give the adapter
    /// files in adapter ID order, across all four options, with their scales
    /// and kinds; the apply flag alone gives none (Gufo #1536, #1978).
    #[test]
    fn text_adapters_reach_the_load() {
        use gufo_core::text::lora::TextAdapterKind;
        let lora = |extra: &[&str]| {
            let args: Vec<&str> = ["llm", "-m", "m.gguf"].iter().chain(extra).copied().collect();
            let Modality::Llm(options) = run_request(&args, &[]).modality else {
                panic!("llm");
            };
            options.lora
        };
        assert!(!lora(&[]).requested());
        let alone = lora(&["--lora-init-without-apply"]);
        assert!(!alone.requested() && alone.init_without_apply);
        let files = lora(&[
            "--lora",
            "a.gguf,\"b,c.gguf\"",
            "--steering-ablation",
            "s.gguf:0.25",
            "--lora-scaled",
            "d.gguf:0.5",
            "--steering-addition",
            "t.gguf:-1",
        ])
        .files;
        let listed: Vec<_> =
            files.iter().map(|file| (file.path.as_str(), file.scale, file.kind)).collect();
        assert_eq!(
            listed,
            [
                ("a.gguf", 1.0, TextAdapterKind::Lora),
                ("b,c.gguf", 1.0, TextAdapterKind::Lora),
                ("s.gguf", 0.25, TextAdapterKind::SteeringAblation),
                ("d.gguf", 0.5, TextAdapterKind::Lora),
                ("t.gguf", -1.0, TextAdapterKind::SteeringAddition),
            ]
        );
    }

    /// The modality rusty-gufo does not port parses as Gufo's does and is
    /// refused after the parser.
    #[test]
    fn the_unported_modality_is_refused() {
        let message = refused(&["decision", "-m", "x"]);
        assert!(message.starts_with("gufo serve decision is not ported"), "{message}");
    }

    /// Gufo's experimental media modalities parse as Gufo's do and take
    /// `LaunchMediaServer`'s checks; past them, no provider claims the model
    /// (Gufo #1832).
    #[test]
    fn the_media_modalities_have_no_provider() {
        for (modality, capability) in [
            ("audio-generation", "audio_generation"),
            ("frame-postprocess", "frame_postprocess"),
            ("object-generation", "object_generation"),
        ] {
            assert_eq!(
                refused(&[modality, "--model", "/m/x", "--served-model-name", "a"]),
                format!("no {capability} provider claims /m/x")
            );
            assert_eq!(
                refused(&["-p", "1", modality, "--ttl", "31536000", "-m", "x"]),
                format!("no {capability} provider claims x")
            );
            assert_eq!(
                refused(&[modality, "--root", "r"]),
                format!("--model <DIR> is required for the {modality} server")
            );
            for ttl in ["0", "31536001"] {
                assert_eq!(
                    refused(&[modality, "-m", "x", "--ttl", ttl]),
                    "--ttl must be between 1 and 31536000 seconds",
                    "{ttl}"
                );
            }
            assert_eq!(
                refused(&[modality, "-m", "x", "-p", "70000"]),
                "--port must be between 0 and 65535"
            );
        }
    }

    /// `serve video` takes `LaunchVideoServer`'s defaults and checks: every
    /// served name an alias, the manifest only when given.
    #[test]
    fn video_requests() {
        let request = run_request(&["video", "-m", "h3"], &[]);
        let Modality::Video(options) = request.modality else {
            panic!("video");
        };
        assert_eq!(
            options,
            VideoOptions {
                model: PathBuf::from("h3"),
                root: PathBuf::from("video-jobs"),
                manifest: None,
                ttl_seconds: 3600,
                served_model_names: Vec::new(),
            }
        );
        let args = [
            "video",
            "--model",
            "h3",
            "--root",
            "jobs",
            "--manifest",
            "m.json",
            "--ttl",
            "60",
            "--served-model-name",
            "sora-2",
            "--served-model-name",
            "video",
        ];
        let Modality::Video(options) = run_request(&args, &[]).modality else {
            panic!("video");
        };
        assert_eq!(options.root, PathBuf::from("jobs"));
        assert_eq!(options.manifest, Some(PathBuf::from("m.json")));
        assert_eq!(options.ttl_seconds, 60);
        assert_eq!(options.served_model_names, ["sora-2", "video"]);
        assert_eq!(refused(&["video"]), "--model <DIR> is required for video server");
        // The TTL is checked before the model, the server options first.
        assert_eq!(refused(&["video", "--ttl", "0"]), "--ttl must be a positive duration");
        assert_eq!(
            refused(&["video", "-m", "h3", "--ttl", "9223372036854775808"]),
            "--ttl must be a positive duration"
        );
        assert_eq!(
            refused(&["video", "-p", "70000", "--ttl", "0"]),
            "--port must be between 0 and 65535"
        );
    }

    fn wav(path: &Path) {
        // 16 kHz mono PCM16, four samples.
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&44u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&16000u32.to_le_bytes());
        bytes.extend_from_slice(&32000u32.to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&[0, 0, 0, 64, 0, 192, 0, 0]);
        std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn voice_presets_follow_the_cpp_rules() {
        let directory = tempfile::tempdir().unwrap_or_else(|e| panic!("{e}"));
        let dir = directory.path();
        let (a, b, c) = (dir.join("a.wav"), dir.join("b.wav"), dir.join("c.wav"));
        wav(&a);
        wav(&b);
        wav(&c);
        std::fs::write(dir.join("a.txt"), "sidecar text\r\n\n").unwrap_or_else(|e| panic!("{e}"));
        let transcript = dir.join("transcript.txt");
        std::fs::write(&transcript, "from file\n").unwrap_or_else(|e| panic!("{e}"));
        let mut options = SpeechOptions {
            model: PathBuf::new(),
            context: 4096,
            served_model_names: Vec::new(),
            voice_specs: Vec::new(),
            voice_text_specs: BTreeMap::new(),
            voice_lang_specs: BTreeMap::new(),
            diarization_model: PathBuf::new(),
            speaker_model: PathBuf::new(),
            live_delay: None,
        };
        let spec = |name: &str, path: &Path| (name.to_owned(), path.display().to_string());
        options.voice_specs = vec![spec("a", &a), spec("b", &b), spec("c", &c)];
        options.voice_text_specs.insert("b".into(), transcript.display().to_string());
        options.voice_lang_specs.insert("c".into(), "german".into());
        let presets = build_voice_presets(&options).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(presets["a"].reference_text, "sidecar text");
        assert!(!presets["a"].speaker_embedding_only);
        assert_eq!(presets["b"].reference_text, "from file");
        assert_eq!(presets["c"].reference_text, "");
        assert!(presets["c"].speaker_embedding_only);
        assert_eq!(presets["c"].language, "german");
        assert_eq!(presets["a"].reference_audio.sample_rate, 16000);

        options.voice_text_specs.insert("b".into(), "inline words".into());
        let presets = build_voice_presets(&options).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(presets["b"].reference_text, "inline words");

        let mut duplicate = options.clone();
        duplicate.voice_specs.push(spec("a", &a));
        assert_eq!(build_voice_presets(&duplicate), Err("duplicate --voice name 'a'".into()));
        let mut missing = options.clone();
        let absent = dir.join("absent.wav");
        missing.voice_specs = vec![spec("z", &absent)];
        missing.voice_text_specs.clear();
        missing.voice_lang_specs.clear();
        assert_eq!(
            build_voice_presets(&missing),
            Err(format!("cannot open voice reference {}", absent.display()))
        );
        let bad = dir.join("bad.wav");
        std::fs::write(&bad, b"not a wav").unwrap_or_else(|e| panic!("{e}"));
        missing.voice_specs = vec![spec("z", &bad)];
        assert_eq!(
            build_voice_presets(&missing),
            Err(format!("{}: reference audio must be a RIFF WAV", bad.display()))
        );
        let mut unknown = options.clone();
        unknown.voice_text_specs.insert("q".into(), "x".into());
        unknown.voice_lang_specs.insert("p".into(), "x".into());
        assert_eq!(
            build_voice_presets(&unknown),
            Err("--voice-text names unknown voice 'q'".into())
        );
        unknown.voice_text_specs.remove("q");
        assert_eq!(
            build_voice_presets(&unknown),
            Err("--voice-lang names unknown voice 'p'".into())
        );
    }

    #[test]
    fn reasoning_defaults_resolve() {
        assert_eq!(
            resolve_reasoning_defaults("auto", "low", "on"),
            Ok(ReasoningOptions {
                enabled: Some(true),
                effort: Some(ReasoningEffort::Low),
                preserve_thinking: Some(true),
                budget_tokens: None,
            })
        );
        assert_eq!(
            resolve_reasoning_defaults("off", "auto", "auto"),
            Ok(ReasoningOptions { enabled: Some(false), ..ReasoningOptions::default() })
        );
    }
}
