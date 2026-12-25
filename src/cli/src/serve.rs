//! `gufo serve`, after parsing (`RunServe` of the C++ server): loads the
//! modality's model, builds its service and runs the HTTP server. Dense
//! Qwen3.8, Qwen3.6 35B-A3B, Qwen3.8-Flash-Next, DeepSeek V4 Flash, Nemotron
//! 3.5 Bolt and Gemma 4 (text) run under the pool and scheduler; ASR, TTS
//! (Qwen3-TTS, OmniVoice, VoxCPM2), image, embeddings and reranking have
//! their own services.

use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use gufo_core::text::{ChatRequest, Error, GenerationErrorCode, Result, TextModelRunner};
use gufo_embedding_gemma2::embedding::EmbeddingGemma2;
use gufo_ext_asr::{AsrModel, SpeakerPrints};
use gufo_ext_embedding::MAX_INPUT_TOKENS;
use gufo_ext_rerank::RerankModel;
use gufo_ext_tts::TtsModel;
use gufo_minimax_h3::video_model::{MinimaxH3, PROVIDER_ID};
use gufo_nemotron_asr::asr::NemotronAsr;
use gufo_nemotron_diarization::diarizer::NemotronDiarizer;
use gufo_omnivoice::tts::OmniVoiceTts;
use gufo_qwen_image_21::image_model::QwenImage;
use gufo_qwen3_asr::asr::Qwen3Asr;
use gufo_qwen3_reranker::Qwen3Reranker;
use gufo_qwen3_tts::tts::Qwen3Tts;
use gufo_qwen35::dflash::policy::DraftPolicy;
use gufo_qwen35::runner::{DFlashOptions as QwenDFlashOptions, RunnerOptions as QwenRunnerOptions};
use gufo_redimnet2::prints::Redimnet2Prints;
use gufo_serve::arbiter::{ArbiterClient, Identity, PlaybackBuffer, Presence, StatusSource};
use gufo_serve::asr_service::{AsrService, AsrServiceOptions, unrecognized_model};
use gufo_serve::backend::TextGenerationBackend;
use gufo_serve::embedding_service::{
    EmbeddingService, EmbeddingServiceOptions, INVALID_MODEL, load_sentence_transformer_prompts,
};
use gufo_serve::gpu_share::GpuShare;
use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices, LoadStage, LoadingResponder};
use gufo_serve::image_api::{ImageLoraOptions, ImageService, ImageServiceOptions};
use gufo_serve::logging;
use gufo_serve::pool::{TextRunnerDiskCacheOptions, TextRunnerPool};
use gufo_serve::rerank_service::{RerankProvider, RerankService, RerankServiceOptions};
use gufo_serve::scheduled_backend::ScheduledBackend;
use gufo_serve::speakers::SpeakerModels;
use gufo_serve::text_lora::TextLoraRegistry;
use gufo_serve::tts_service::{TtsService, TtsServiceOptions};
use gufo_serve::video_jobs::{VideoJobService, VideoJobServiceOptions};
use gufo_titanet::prints::TitanetPrints;
use gufo_voxcpm::tts::VoxCpmTts;

use crate::gpu_queues::{
    QueueProfile, describe_queue_plan, describe_queue_pressure, plan_queues, query_queue_census,
};
use crate::sampling_options::text_preset_of;
use crate::serve_cli::{self, LlmOptions, Modality, SpeechOptions, VideoOptions};

/// `ModelLoadLog`: start, completion or failure of a model load.
struct ModelLoadLog {
    kind: String,
    start: Instant,
    completed: bool,
    /// Whether a failure may ask HIP for device memory; false for a Loom
    /// package, whose process makes no HIP call.
    hip: bool,
}

impl ModelLoadLog {
    fn new(kind: &str, artifact: &Path) -> Self {
        logging::info(
            "loader",
            &format!(
                "event=load_started kind={kind} artifact={} {}",
                artifact.display(),
                logging::memory_status()
            ),
        );
        Self { kind: kind.into(), start: Instant::now(), completed: false, hip: true }
    }

    fn complete(&mut self, details: &str, gpu_loaded: bool) {
        self.completed = true;
        let mut message = format!(
            "event=load_completed kind={} elapsed_ms={} {details} {}",
            self.kind,
            self.start.elapsed().as_millis(),
            logging::memory_status()
        );
        // The device's own usage: hipMemGetInfo as it reports it.
        if gpu_loaded && let Ok((free, total)) = gufo_hip::device_memory_raw() {
            message.push_str(&format!(
                " gpu_device_used_mib={} gpu_device_total_mib={}",
                (total - free) / (1024 * 1024),
                total / (1024 * 1024)
            ));
        }
        // State promised to sessions at full context but mapped only as
        // written.
        let state = gufo_mem::StateLedger::process().totals();
        if state.reserved_bytes != 0 {
            const MIB: usize = 1024 * 1024;
            message.push_str(&format!(
                " state_reserved_mib={} state_mapped_mib={} state_pooled_mib={} \
                 state_outstanding_mib={}",
                state.reserved_bytes / MIB,
                state.mapped_bytes / MIB,
                state.pooled_bytes / MIB,
                state.outstanding_bytes / MIB
            ));
        }
        logging::info("loader", &message);
    }
}

impl Drop for ModelLoadLog {
    fn drop(&mut self) {
        if !self.completed {
            logging::error(
                "loader",
                &format!(
                    "event=load_failed kind={} {}{}",
                    self.kind,
                    logging::memory_status(),
                    gpu_memory_status(self.hip)
                ),
            );
        }
    }
}

/// GPU memory at a failed load, after its partial allocations are freed.
/// HIP's free bytes are what the kernel still lets this process map (GTT,
/// TTM and the system-wide GPU limit, which counts other processes); with
/// plenty of host memory available, a small value names another GPU user.
/// The GTT counters come from amdgpu sysfs. Gufo asks HIP even for a
/// provider without HIP; here `hip` false leaves the device values out.
fn gpu_memory_status(hip: bool) -> String {
    let mut out = String::new();
    if hip && let Ok((free, total)) = gufo_hip::device_memory_raw() {
        out.push_str(&format!(
            " gpu_device_free_mib={} gpu_device_total_mib={}",
            free / (1024 * 1024),
            total / (1024 * 1024)
        ));
    }
    if let Some(gtt) = crate::diagnose::sysfs::LinuxSysfs::default().query_gtt() {
        out.push_str(&format!(
            " gtt_used_mib={} gtt_total_mib={}",
            gtt.used_bytes / (1024 * 1024),
            gtt.total_bytes / (1024 * 1024)
        ));
    }
    out
}

/// Asks the HIP runtime for no more hardware compute queues than the
/// modality needs and the device has left, before anything starts it, and
/// logs the plan; an overfull device is warned about, not refused.
fn budget_hardware_queues(modality: &Modality) {
    let (kind, profile) = match modality {
        Modality::Llm(_) => ("llm", QueueProfile::Text),
        Modality::Tts(_) => ("tts", QueueProfile::Audio),
        Modality::Asr(_) => ("asr", QueueProfile::Audio),
        Modality::Image { .. } => ("image", QueueProfile::Unmeasured),
        Modality::Embedding { .. } => ("embedding", QueueProfile::Unmeasured),
        Modality::Rerank { .. } => ("rerank", QueueProfile::Unmeasured),
        Modality::Video(_) => ("video", QueueProfile::Unmeasured),
    };
    let census = query_queue_census(Path::new("/sys"));
    let operator = std::env::var("GPU_MAX_HW_QUEUES").ok();
    let plan = plan_queues(profile, &census, operator.as_deref());
    if plan.cap != 0
        && let Err(error) = gufo_hip::cap_hardware_queues(plan.cap)
    {
        logging::warn("server", &format!("event=queue_budget_unapplied error=\"{error}\""));
    }
    logging::info("server", &describe_queue_plan(kind, &plan));
    if plan.may_exceed_budget {
        logging::warn("server", &describe_queue_pressure(&plan));
    }
}

/// Runs the `gufo serve` command line gufo-cli parsed: the checks after
/// the parser (`Error: <message>`, exit status 2), then the model load and
/// the server; `HOST` and `PORT` come from the process environment. The flag
/// asks for the modality's usage after the error, which Gufo's
/// `LaunchVideoServer` prints when `--model` is missing.
pub fn run(request: &gufo_cli::serve::Request) -> (u8, bool) {
    let env = |name: &str| std::env::var_os(name).map(|value| value.to_string_lossy().into_owned());
    match serve_cli::request_of(request, &env) {
        Ok(request) => (serve(request), false),
        Err(message) => {
            eprintln!("Error: {message}");
            (2, message == serve_cli::VIDEO_MODEL_REQUIRED)
        }
    }
}

/// Loads the model of a checked request and runs its server.
fn serve(request: serve_cli::ServeRequest) -> u8 {
    let server_options = request.server;
    // Armed before the first startup line, so every modality, loader and
    // queue diagnostic follows it.
    let log_level = server_options.resolved_log_level();
    logging::set_level(log_level);
    budget_hardware_queues(&request.modality);
    // The only record of what was asked for when a load fails or hangs
    // before the listening banner.
    logging::debug(
        "server",
        &format!(
            "event=options host={} port={} max_connections={} max_request_bytes={} api_key={} \
             log_level={}",
            server_options.host,
            server_options.port,
            server_options.max_connections,
            server_options.max_request_body_bytes,
            if server_options.api_key.is_empty() { "unset" } else { "set" },
            log_level.name()
        ),
    );
    let mut backend: Option<Arc<dyn TextGenerationBackend>> = None;
    let mut services = HttpServices::default();
    // `--arbiter`: text generation follows the arbiter's GPU grants and a
    // streamed TTS reports its playback buffer; other servers only report.
    let arbiter = (!server_options.arbiter.is_empty()).then(|| server_options.arbiter.clone());
    let gpu_share = arbiter.as_ref().map(|_| Arc::new(GpuShare::default()));
    let playback = arbiter.as_ref().map(|_| Arc::new(PlaybackBuffer::default()));
    let modality_name = match &request.modality {
        Modality::Llm(_) => "llm",
        Modality::Tts(_) => "tts",
        Modality::Asr(_) => "asr",
        Modality::Image { .. } => "image",
        Modality::Embedding { .. } => "embedding",
        Modality::Rerank { .. } => "rerank",
        Modality::Video(_) => "video",
    };
    let (responses_reasoning_target, api_compat) = match &request.modality {
        Modality::Llm(options) => (options.responses_reasoning_target, options.api_compat),
        _ => Default::default(),
    };
    match request.modality {
        Modality::Image { model, served_model_names, loras, steps_default } => {
            match load_image(&model, &served_model_names, loras, steps_default) {
                Ok(service) => services.images = Some(Arc::new(service)),
                Err(code) => return code,
            }
        }
        Modality::Tts(options) => match load_tts(&options, playback.clone()) {
            Ok(service) => services.tts = Some(Arc::new(service)),
            Err(code) => return code,
        },
        Modality::Asr(options) => match load_asr(&options) {
            Ok(service) => services.asr = Some(Arc::new(service)),
            Err(code) => return code,
        },
        Modality::Embedding { model, served_model_names, default_prompt_name } => {
            match load_embedding(&model, &served_model_names, &default_prompt_name) {
                Ok(service) => services.embeddings = Some(Arc::new(service)),
                Err(code) => return code,
            }
        }
        Modality::Rerank { model, served_model_names } => {
            match load_rerank(&model, &served_model_names) {
                Ok(service) => services.rerank = Some(Arc::new(service)),
                Err(code) => return code,
            }
        }
        Modality::Video(options) => match load_video(options) {
            Ok(service) => services.video_jobs = Some(Arc::new(service)),
            Err(code) => return code,
        },
        Modality::Llm(mut options) => {
            // Before any runner samples the host for its cache budget.
            gufo_mem::set_host_reserve_bytes(options.cache_ram_reserve_bytes);
            // Every text runner declares a scheduling profile and the host
            // splits prompt passes beside decoders by layers.
            if options.prefill_chunk_supplied {
                logging::warn(
                    "scheduling",
                    "event=deprecated_option option=--prefill-chunk action=ignored \
                     reason=layered_prefill",
                );
            }
            // Each model sets its draft settings, as Gufo's providers do.
            for option in &options.ignored_draft_options {
                logging::warn(
                    "speculative",
                    &format!(
                        "event=deprecated_option option={option} action=ignored reason=model_owned"
                    ),
                );
            }
            options.scheduler.gpu_share = gpu_share.clone();
            // Loading, the disk snapshot tier included, can take minutes:
            // the port answers 503 `Loading model` meanwhile, as
            // llama-server's does, so supervisors see a loading server
            // rather than a refused connection.
            let mut loading = LoadingResponder::start(&server_options.host, server_options.port);
            let loaded = load_text(&options, server_options.session_count, loading.stage());
            loading.stop();
            match loaded {
                Ok(loaded) => backend = Some(loaded),
                Err(code) => return code,
            }
        }
    }

    let text_backend = backend.clone();
    let model_id = backend
        .as_ref()
        .map(|b| b.model_id())
        .or_else(|| services.tts.as_ref().map(|t| t.model_id()))
        .or_else(|| services.asr.as_ref().map(|a| a.model_id()))
        .or_else(|| services.embeddings.as_ref().map(|e| e.model_id()))
        .or_else(|| services.rerank.as_ref().map(|r| r.model_id()))
        .or_else(|| services.images.as_ref().map(|i| i.model_id().to_owned()))
        .or_else(|| services.video_jobs.as_ref().map(|_| PROVIDER_ID.to_owned()))
        .unwrap_or_default();
    let host = server_options.host.clone();
    let server = match HttpServer::new(
        &server_options.host,
        server_options.port,
        backend,
        services,
        HttpServerOptions {
            max_request_body_bytes: server_options.max_request_body_bytes,
            max_connections: server_options.max_connections,
            api_key: server_options.api_key,
            sse_heartbeat_interval: std::time::Duration::from_secs(
                server_options.sse_ping_interval.max(0).unsigned_abs(),
            ),
            responses_reasoning_target,
            api_compat,
            keep_alive: true,
            ..HttpServerOptions::default()
        },
    ) {
        Ok(server) => server,
        Err(error) => {
            eprintln!("Error starting HTTP server: {error}");
            return 1;
        }
    };
    if let Err(error) = server.start() {
        eprintln!("Error starting HTTP server: {error}");
        return 1;
    }
    // Reports from the bound address until `run` returns.
    let _arbiter = match arbiter {
        Some(address) => {
            let source: Arc<dyn StatusSource> = match (&gpu_share, &playback, modality_name) {
                (Some(share), _, "llm") => share.clone(),
                (_, Some(playback), "tts") => playback.clone(),
                _ => Arc::new(Presence),
            };
            let identity = Identity {
                modality: modality_name.to_owned(),
                model: model_id,
                address: format!("{host}:{}", server.port()),
                pid: std::process::id(),
            };
            let share = gpu_share.filter(|_| modality_name == "llm");
            match ArbiterClient::start(address, identity, source, share) {
                Ok(client) => Some(client),
                Err(error) => {
                    eprintln!("Error starting the arbiter connection: {error}");
                    return 1;
                }
            }
        }
        None => None,
    };
    // `run` joins every request thread, so no hook call outlives it.
    let fatal = Arc::new(OnceLock::new());
    {
        let fatal = fatal.clone();
        server.on_fatal_failure(move |code| {
            let _ = fatal.set(code);
            shutdown_for_restart(code);
        });
    }
    server.run(true);
    // Releasing model state on a lost device can block or crash, and a
    // failed scheduler left it mid-step; the kernel reclaims it. The backend
    // is checked too: an external SIGTERM can stop the server after the
    // failure but before a request ran the hook.
    if let Some(code) =
        fatal.get().copied().or_else(|| text_backend.and_then(|b| b.fatal_failure()))
    {
        gufo_hip::exit_immediately(restart_exit_status(code));
    }
    0
}

/// The exit status after the GPU context is lost (`EX_TEMPFAIL`): only a
/// new process recovers, so a supervisor must restart it.
const DEVICE_LOST_EXIT_STATUS: i32 = 75;

/// The exit status after the scheduler thread panicked (`EX_SOFTWARE`).
const SCHEDULER_FAILED_EXIT_STATUS: i32 = 70;

fn restart_exit_status(code: GenerationErrorCode) -> i32 {
    match code {
        GenerationErrorCode::SchedulerFailed => SCHEDULER_FAILED_EXIT_STATUS,
        _ => DEVICE_LOST_EXIT_STATUS,
    }
}

/// Leaves through the `SIGTERM` shutdown, so a supervisor restarts the
/// server, and bounds that teardown: joining requests or freeing device
/// memory may block on the dead device. The watchdog is armed before
/// logging, so a blocked log cannot prevent the exit. The shutdown closes
/// every connection at once, so it waits for the requests the failure took
/// down to send their answers, which name it.
fn shutdown_for_restart(code: GenerationErrorCode) {
    const ANSWERS: std::time::Duration = std::time::Duration::from_millis(250);
    const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
    let status = restart_exit_status(code);
    let watchdog = std::thread::Builder::new().name("gufo-restart".into()).spawn(move || {
        std::thread::sleep(ANSWERS);
        let _ =
            rustix::process::kill_process(rustix::process::getpid(), rustix::process::Signal::TERM);
        std::thread::sleep(TIMEOUT - ANSWERS);
        gufo_hip::exit_immediately(status)
    });
    if watchdog.is_err() {
        gufo_hip::exit_immediately(status);
    }
    logging::error(
        "server",
        &format!(
            "event={}_shutdown exit_status={status} timeout_s={}",
            code.stable_code(),
            TIMEOUT.as_secs()
        ),
    );
}

/// The primary served ID (empty when none was given, so the model's default
/// applies) and the accepted aliases after it.
fn served_ids(names: &[String]) -> (String, Vec<String>) {
    match names.split_first() {
        Some((primary, aliases)) => (primary.clone(), aliases.to_vec()),
        None => (String::new(), Vec::new()),
    }
}

/// The embedding service of `--model`, or the exit status after printing
/// why it cannot serve.
fn load_embedding(
    model: &Path,
    names: &[String],
    default_prompt_name: &str,
) -> std::result::Result<EmbeddingService, u8> {
    let (model_id, model_aliases) = served_ids(names);
    let mut load_log = ModelLoadLog::new("embedding_gemma2", model);
    let prompts = match load_sentence_transformer_prompts(model) {
        Ok(prompts) => prompts,
        Err(error) => {
            eprintln!("Error: {error}");
            return Err(1);
        }
    };
    let loaded = if gufo_embedding_gemma2::looks_like_embedding_gemma2(model) {
        EmbeddingGemma2::load(model)
    } else {
        Err(INVALID_MODEL.to_string())
    };
    let loaded = match loaded {
        Ok(loaded) => loaded,
        Err(error) => {
            eprintln!("Error enabling EmbeddingGemma 2 service: {error}");
            return Err(1);
        }
    };
    let options = EmbeddingServiceOptions {
        model_id,
        model_aliases,
        prompts,
        default_prompt_name: default_prompt_name.to_owned(),
    };
    let service = EmbeddingService::new(Box::new(loaded), options);
    if !service.ready() {
        eprintln!("Error enabling EmbeddingGemma 2 service: {}", service.initialization_error());
        return Err(1);
    }
    load_log
        .complete(&format!("model={} context_tokens={MAX_INPUT_TOKENS}", service.model_id()), true);
    Ok(service)
}

/// The reranking models built in (`RerankProvider`s): Qwen3-Reranker.
const RERANK_PROVIDERS: &[RerankProvider] = &[RerankProvider {
    id: "qwen3-reranker",
    probe: gufo_qwen3_reranker::probe,
    resolve: gufo_qwen3_reranker::resolve,
    create: |root| Qwen3Reranker::load(root).map(|model| Box::new(model) as Box<dyn RerankModel>),
}];

/// The rerank service of `--model` (`LaunchRerankServer`), or the exit status
/// after printing why it cannot serve.
fn load_rerank(model: &Path, names: &[String]) -> std::result::Result<RerankService, u8> {
    let (model_id, model_aliases) = served_ids(names);
    let mut load_log = ModelLoadLog::new("rerank", model);
    let service = RerankService::open(
        RERANK_PROVIDERS,
        RerankServiceOptions { model_root: model.to_path_buf(), model_id, model_aliases },
    );
    if !service.ready() {
        eprintln!("Error enabling rerank service: {}", service.initialization_error());
        return Err(1);
    }
    load_log.complete(&format!("model={}", service.model_id()), true);
    Ok(service)
}

fn load_image(
    model: &Path,
    names: &[String],
    loras: ImageLoraOptions,
    steps_default: i32,
) -> std::result::Result<ImageService, u8> {
    let (model_id, model_aliases) = served_ids(names);
    let mut load_log = ModelLoadLog::new("qwen_image_21", model);
    let options = ImageServiceOptions { model_id, model_aliases, loras, steps_default };
    let service =
        QwenImage::load(model).and_then(|loaded| ImageService::new(Box::new(loaded), options));
    match service {
        Ok(service) => {
            let mut loaded =
                format!("model={} weights=mapped upload=on_demand", service.model_id());
            if !service.loras().files.is_empty() {
                loaded += &format!(" loras={}", service.loras().files.len());
            }
            load_log.complete(&loaded, true);
            Ok(service)
        }
        Err(error) => {
            eprintln!("Error loading Qwen-Image-2.1: {}", error.message());
            Err(1)
        }
    }
}

/// The video job service of `--model` (`LaunchVideoServer`): MiniMax H3,
/// resolved against the source manifest before the server starts and
/// loaded per job, or the exit status after printing why it cannot serve.
fn load_video(options: VideoOptions) -> std::result::Result<VideoJobService, u8> {
    let mut load_log = ModelLoadLog::new("video_inventory", &options.model);
    let options = VideoJobServiceOptions {
        model_root: options.model.clone(),
        source_manifest: options.manifest,
        storage_root: options.root,
        queue_capacity: 1,
        artifact_ttl: std::time::Duration::from_secs(options.ttl_seconds),
        // The canonical names select presets, so every supplied name is an
        // accepted alias of the root `minimax-h3` (Gufo #957).
        model_aliases: options.served_model_names,
        validate_model_inventory: true,
        id_factory: None,
        now: None,
        model: Some(Arc::new(MinimaxH3::new(options.model))),
        resolve: Some(Box::new(|root: &Path, manifest: Option<&Path>| {
            gufo_minimax_h3::video_model::resolve(root, manifest)
        })),
    };
    // A model that panics while restart recovery checks a stored job stops
    // the start; report it like any other startup failure.
    let service = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        VideoJobService::new(options)
    })) {
        Ok(service) => service,
        Err(panic) => {
            let message = panic
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("the video model failed");
            eprintln!("Error enabling MiniMax H3 video service: {message}");
            return Err(1);
        }
    };
    if !service.ready() {
        eprintln!("Error enabling MiniMax H3 video service: {}", service.initialization_error());
        return Err(1);
    }
    load_log.complete("model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy", false);
    Ok(service)
}

fn load_tts(
    options: &SpeechOptions,
    playback: Option<Arc<PlaybackBuffer>>,
) -> std::result::Result<TtsService, u8> {
    let mut load_log = ModelLoadLog::new("tts", &options.model);
    let voice_presets = match serve_cli::build_voice_presets(options) {
        Ok(presets) => presets,
        Err(error) => {
            eprintln!("Error: {error}");
            return Err(2);
        }
    };
    let (model_id, model_aliases) = served_ids(&options.served_model_names);
    fn boxed(model: impl TtsModel + 'static) -> Box<dyn TtsModel> {
        Box::new(model)
    }
    let root = options.model.as_path();
    // OmniVoice is a directory, VoxCPM2 a directory or an audio.cpp GGUF
    // file; anything else is a Qwen3-TTS checkpoint or refused by it.
    let model = if gufo_omnivoice::probe::probe_omnivoice(root) {
        OmniVoiceTts::load(root).map(boxed)
    } else if gufo_voxcpm::probe::probe_voxcpm2(root) {
        VoxCpmTts::load(root).map(boxed)
    } else {
        Qwen3Tts::load(root, options.context).map(boxed)
    };
    let service_options = TtsServiceOptions { model_id, model_aliases, voice_presets, playback };
    let service = match model.and_then(|model| TtsService::new(model, service_options)) {
        Ok(service) => service,
        Err(error) => {
            eprintln!("Error enabling TTS service: {error}");
            return Err(1);
        }
    };
    load_log.complete(
        &format!("model={} sessions=1 context_tokens={}", service.model_id(), options.context),
        true,
    );
    Ok(service)
}

fn load_asr(options: &SpeechOptions) -> std::result::Result<AsrService, u8> {
    let mut load_log = ModelLoadLog::new("asr", &options.model);
    let root = options.model.as_path();
    let (model_id, model_aliases) = served_ids(&options.served_model_names);
    let nemotron = gufo_nemotron_asr::probe::probe(root);
    let model = if nemotron {
        NemotronAsr::load(root).map(boxed_asr)
    } else if gufo_qwen3_asr::asr::probe(root) {
        Qwen3Asr::load(root, options.context).map(boxed_asr)
    } else {
        Err(unrecognized_model(&model_id))
    };
    let model = match model {
        Ok(model) => model,
        Err(error) => {
            let name = if nemotron { "Nemotron ASR" } else { "Qwen3-ASR" };
            eprintln!("Error enabling {name} service: {error}");
            return Err(1);
        }
    };
    let service = AsrService::new(model, AsrServiceOptions { model_id, model_aliases });
    let service = service.and_then(|service| match options.live_delay {
        Some(delay) => service.with_live_delay(delay),
        None => Ok(service),
    });
    let service = match service.and_then(|service| {
        if options.diarization_model.as_os_str().is_empty() {
            return Ok(service);
        }
        let diarizer = Box::new(NemotronDiarizer::load(&options.diarization_model)?);
        let prints = (!options.speaker_model.as_os_str().is_empty())
            .then(|| load_prints(&options.speaker_model))
            .transpose()?;
        service.with_speaker_models(SpeakerModels { diarizer, prints })
    }) {
        Ok(service) => service,
        Err(error) => {
            let name = if nemotron { "Nemotron ASR" } else { "Qwen3-ASR" };
            eprintln!("Error enabling {name} service: {error}");
            return Err(1);
        }
    };
    load_log.complete(
        &format!("model={} sessions=1 context_tokens={}", service.model_id(), options.context),
        true,
    );
    Ok(service)
}

/// The model of `--speaker-model`: TitaNet Large where the directory has its
/// archive, else ReDimNet2+.
fn load_prints(root: &Path) -> Result<Box<dyn SpeakerPrints>, String> {
    Ok(if root.join(gufo_titanet::model::WEIGHTS).is_file() {
        Box::new(TitanetPrints::load(root)?)
    } else {
        Box::new(Redimnet2Prints::load(root)?)
    })
}

fn boxed_asr(model: impl AsrModel + 'static) -> Box<dyn AsrModel> {
    Box::new(model)
}

/// Records the architecture of the device the text caches key their
/// identity on (Gufo #1854): HIP's `gcnArchName` of device 0, the device
/// every engine runs on, or nothing when the query fails, which the cache
/// records as `unknown`.
pub(crate) fn record_device_arch() {
    let arch = gufo_hip::device_properties(0).map(|device| device.arch_name).unwrap_or_default();
    gufo_serve::device_identity::set_device_arch(&arch);
}

/// The backend over `runner` with the request policy of `options`.
fn start_backend<R: TextModelRunner>(
    runner: R,
    disk_cache: Option<TextRunnerDiskCacheOptions>,
    options: &LlmOptions,
    session_count: usize,
) -> Result<ScheduledBackend<R>> {
    report_load_stage(0.9, "Preparing sessions and cache");
    record_device_arch();
    // Functional checks accept drafts in a drafterless mode only from a
    // runner that verifies grammar forced tokens (tests/functional/run.py).
    if runner.descriptor().capabilities.constrained_multi_token_decode {
        logging::info("loader", "event=runner_capability constrained_multi_token_decode=on");
    }
    // The adapters register before the pool reads the runner's claim
    // (`InferenceBackend::load`); a runner without them refuses them.
    let registry = TextLoraRegistry::for_sessions(&runner, &options.lora, session_count)?;
    let pool = TextRunnerPool::with_ram_cache(
        Arc::new(runner),
        session_count,
        disk_cache,
        options.cache_ram,
    )?;
    let mut backend = ScheduledBackend::new(Arc::new(pool), options.scheduler.clone())?;
    if let Some(registry) = registry {
        backend = backend.with_text_lora(registry);
    }
    backend.set_model_ids(options.served_model_names.clone());
    // As `gufo --version` prints it.
    backend.set_served_artifact(
        &options.model,
        &format!("{} ({})", crate::RELEASE_VERSION, crate::REVISION),
    );
    backend.set_sampling_preset(text_preset_of(Path::new(&options.model)));
    backend.set_sampling_defaults(
        options.max_tokens,
        &options.sampling,
        options.sampling_supplied,
    )?;
    backend.set_reasoning_defaults(options.reasoning);
    Ok(backend)
}

/// Starts the runner of the text model at `options.model`: Gemma 4,
/// Flash-Next, DeepSeek V4 Flash, Nemotron 3.5 Bolt, Inkling 2 Mini,
/// NemoChonk Nano (Mistral 5), Qwen3.6 35B-A3B
/// (`qwen35moe`), or else dense Qwen (`qwen35`, with the 27B's vision
/// sidecar), autoregressive or with DFlash2, whose loader reports any other
/// artifact.
fn start_text(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    // Under a cgroup limit, the first sample is the baseline from which the
    // host budget tells whether this kernel charges GTT to the cgroup; take
    // it before weights and session state allocate (Gufo #2066).
    let _ = gufo_core::text::sample_host_memory();
    report_load_stage(0.05, "Loading weights");
    let model = Path::new(&options.model);
    if gufo_loom::probe(model) {
        return start_loom(options, session_count);
    }
    // A directory is a model only when a model claims it (Gufo #1303).
    if model.is_dir() {
        return Err(Error::invalid("No text provider found for model architecture"));
    }
    if gufo_gemma4::runner::supports(model) {
        return start_gemma4(options, session_count);
    }
    if let Some(flag) = options.gemma4.first_given() {
        return Err(Error::invalid(format!("{flag} applies only to Gemma 4")));
    }
    if options.speculative == serve_cli::SpeculativeBackend::Mtp && !options.draft_policy.is_empty()
    {
        return Err(Error::invalid("--draft-policy applies to DFlash2 and Gemma 4 MTP"));
    }
    if gufo_qwen38_flash_next::runner::supports(model) {
        return start_flash_next(options, session_count);
    }
    if gufo_qwen4_35b_a3b::runner::supports(model) {
        return start_qwen4(options, session_count);
    }
    if options.enable_yarn {
        return Err(Error::invalid(
            "--enable-yarn applies only to Qwen3.8-Flash-Next and Qwen4-35B-A3B",
        ));
    }
    if gufo_deepseek_v4_flash::runner::supports(model) {
        return start_deepseek(options, session_count);
    }
    if gufo_nemotron::runner::supports(model) {
        return start_nemotron(options, session_count);
    }
    if gufo_inkling2::runner::supports(model) {
        return start_inkling2(options, session_count);
    }
    if gufo_nemochonk_nano::runner::supports(model) {
        return start_nemochonk(options, session_count);
    }
    if gufo_qwen35moe::runner::is_qwen35moe(model) {
        return start_qwen35moe(options, session_count);
    }
    let disk_cache = !options.cache_disk_directory.as_os_str().is_empty();
    let runner = dense_qwen_runner(
        &DenseQwen {
            model: &options.model,
            max_context: options.max_context,
            speculative: options.speculative,
            draft_model_path: &options.draft_model_path,
            max_draft_tokens: options.max_draft_tokens,
            min_draft_tokens: options.min_draft_tokens,
            vision_model: &options.vision_model,
        },
        session_count,
        disk_cache,
    )?;
    let disk_cache = disk_cache.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// What the dense Qwen runner loads with.
pub(crate) struct DenseQwen<'a> {
    pub model: &'a str,
    pub max_context: u32,
    pub speculative: serve_cli::SpeculativeBackend,
    pub draft_model_path: &'a str,
    pub max_draft_tokens: u32,
    pub min_draft_tokens: u32,
    /// Empty: the 27B's sidecar beside the model, if any.
    pub vision_model: &'a str,
}

/// The dense Qwen runner of `options` (`qwen35`: the 27B with its vision
/// sidecar, dense Qwen3.5), with the refusals of the C++
/// `InferenceBackend::load` (its `QwenGpuModel` overload); its loader
/// reports any other artifact. `persistence` fingerprints the artifacts for
/// a disk cache.
pub(crate) fn dense_qwen_runner(
    options: &DenseQwen<'_>,
    session_count: usize,
    persistence: bool,
) -> Result<gufo_qwen35::runner::QwenRunner> {
    let model = Path::new(options.model);
    let dflash = match options.speculative {
        serve_cli::SpeculativeBackend::Disabled => None,
        serve_cli::SpeculativeBackend::DFlash => Some(QwenDFlashOptions {
            model_path: options.draft_model_path.into(),
            max_draft_tokens: options.max_draft_tokens,
            min_draft_tokens: options.min_draft_tokens,
            policy: DENSE_QWEN_DRAFT_POLICY,
        }),
        serve_cli::SpeculativeBackend::DSpark => {
            return Err(Error::invalid("DSpark HTTP decoding requires a DeepSeek model"));
        }
        serve_cli::SpeculativeBackend::Mtp => {
            return Err(Error::invalid(
                "MTP HTTP decoding requires a Qwen Flash-Next or Gemma 4 model",
            ));
        }
    };
    let runner = gufo_qwen35::runner::load(&QwenRunnerOptions {
        model_path: model.into(),
        max_context: options.max_context,
        persistence,
        dflash,
        sessions: session_count,
        vision_model_path: (!options.vision_model.is_empty()).then(|| options.vision_model.into()),
    })?;
    prepare_vision(runner.engine().vision_encoder())?;
    Ok(runner)
}

/// Qwen3.6 35B-A3B (`qwen35moe`) text serving, autoregressive, with DFlash2
/// or with its MTP head, with the checks of the extension's
/// `CreateQwenTextRunner`; the extension's `--kv-cache q8_0` is not offered.
fn start_qwen35moe(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    use gufo_qwen35moe::dflash::draft::Draft;
    use gufo_qwen35moe::dflash::policy::DraftPolicy;
    use gufo_qwen35moe::mtp::MtpBackend;
    use gufo_qwen35moe::runner::{DFlashOptions, MtpOptions, RunnerOptions, ServeDraft};
    let (dflash, mtp) = match options.speculative {
        serve_cli::SpeculativeBackend::Disabled => (None, None),
        serve_cli::SpeculativeBackend::DFlash => (
            Some(DFlashOptions {
                model_path: options.draft_model_path.clone().into(),
                max_draft_tokens: options.max_draft_tokens,
                min_draft_tokens: options.min_draft_tokens,
                policy: DraftPolicy::Adaptive,
            }),
            None,
        ),
        serve_cli::SpeculativeBackend::Mtp => (
            None,
            Some(MtpOptions {
                model_path: options.draft_model_path.clone().into(),
                max_draft_tokens: options.max_draft_tokens,
                min_draft_tokens: options.min_draft_tokens,
            }),
        ),
        serve_cli::SpeculativeBackend::DSpark => {
            return Err(Error::invalid("DSpark HTTP decoding requires a DeepSeek model"));
        }
    };
    let disk_cache = !options.cache_disk_directory.as_os_str().is_empty();
    let runner_options = RunnerOptions {
        model_path: options.model.clone().into(),
        max_context: options.max_context,
        persistence: disk_cache,
        dflash,
        sessions: session_count,
        vision_model_path: (!options.vision_model.is_empty())
            .then(|| options.vision_model.clone().into()),
        mtp,
    };
    // One runner type per draft kind.
    fn start<D: ServeDraft>(
        runner_options: &RunnerOptions,
        options: &LlmOptions,
        session_count: usize,
    ) -> Result<Arc<dyn TextGenerationBackend>> {
        let runner = gufo_qwen35moe::runner::load::<D>(runner_options)?;
        prepare_vision(runner.engine().vision_encoder())?;
        let disk_cache = runner_options.persistence.then(|| options.disk_cache());
        Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
    }
    if runner_options.mtp.is_some() {
        start::<MtpBackend>(&runner_options, options, session_count)
    } else {
        start::<Draft>(&runner_options, options, session_count)
    }
}

/// Hashes the vision sidecar and uploads its weights while the model loads,
/// before the pool claims state capacity and the RAM cache is sized
/// (upstream `PrepareVision`): otherwise the first image request
/// hashes the whole sidecar in its queue time and uploads the weights in its
/// prefill, after admission and the cache were sized without them.
fn prepare_vision(encoder: Option<&gufo_qwen::vision::Encoder>) -> Result<()> {
    let Some(encoder) = encoder else {
        return Ok(());
    };
    let started = std::time::Instant::now();
    let _ = encoder.identity();
    let hashed = std::time::Instant::now();
    encoder.prepare().map_err(|error| {
        Error::runtime(format!("could not upload the Qwen vision sidecar: {}", error.message()))
    })?;
    let uploaded = std::time::Instant::now();
    let heap_free = gufo_hip::device_memory().map_or(0, |(free, _)| free);
    logging::info(
        "loader",
        &format!(
            "event=vision_prepared resident_bytes={} identity_ms={:.6} upload_ms={:.6} \
             device_heap_free_bytes={heap_free} {}",
            encoder.resident_bytes(),
            (hashed - started).as_secs_f64() * 1e3,
            (uploaded - hashed).as_secs_f64() * 1e3,
            logging::memory_status()
        ),
    );
    Ok(())
}

/// What a `qwen4exp` model's runner (Flash-Next, Qwen4-35B-A3B) loads
/// with.
pub(crate) struct Qwen4expLoad<'a> {
    pub model: &'a str,
    /// The resolved context.
    pub max_context: u32,
    pub speculative: serve_cli::SpeculativeBackend,
    pub draft_model_path: &'a str,
    pub max_draft_tokens: u32,
    pub min_draft_tokens: u32,
    pub vision_model: &'a str,
    pub enable_yarn: bool,
}

impl<'a> Qwen4expLoad<'a> {
    fn of(options: &'a LlmOptions) -> Self {
        Self {
            model: &options.model,
            max_context: options.max_context,
            speculative: options.speculative,
            draft_model_path: &options.draft_model_path,
            max_draft_tokens: options.max_draft_tokens,
            min_draft_tokens: options.min_draft_tokens,
            vision_model: &options.vision_model,
            enable_yarn: options.enable_yarn,
        }
    }
}

/// Qwen3.8-Flash-Next text serving, with the checks the C++
/// `InferenceBackend::load` makes for a `qwen4exp` model.
fn start_flash_next(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    let disk_cache = !options.cache_disk_directory.as_os_str().is_empty();
    let runner = flash_next_runner(&Qwen4expLoad::of(options), session_count, disk_cache)?;
    let disk_cache = disk_cache.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// The Flash-Next runner of `options` with its load lines; `persistence`
/// fingerprints the artifacts for a disk cache.
pub(crate) fn flash_next_runner(
    options: &Qwen4expLoad<'_>,
    session_count: usize,
    persistence: bool,
) -> Result<impl TextModelRunner + use<>> {
    use gufo_qwen38_flash_next::runner::{MtpOptions, RunnerOptions};
    let mtp = match options.speculative {
        serve_cli::SpeculativeBackend::Disabled => None,
        serve_cli::SpeculativeBackend::Mtp => {
            if options.draft_model_path.is_empty() {
                return Err(Error::invalid(
                    "Qwen3.8-Flash-Next MTP HTTP decoding requires --mtp-model",
                ));
            }
            if options.max_draft_tokens == 0 || options.min_draft_tokens != 1 {
                return Err(Error::invalid(
                    "Flash-Next MTP requires a positive draft limit and --min-draft-tokens 1",
                ));
            }
            Some(MtpOptions {
                model_path: Some(options.draft_model_path.into()),
                max_draft_tokens: options.max_draft_tokens,
            })
        }
        serve_cli::SpeculativeBackend::DFlash => None,
        _ => {
            return Err(Error::invalid(
                "Qwen3.8-Flash-Next HTTP models support MTP and DFlash2 speculative decoding",
            ));
        }
    };
    let dflash_model_path = match options.speculative {
        serve_cli::SpeculativeBackend::DFlash if options.draft_model_path.is_empty() => {
            return Err(Error::invalid(
                "Qwen3.8-Flash-Next DFlash2 decoding requires --dflash-model",
            ));
        }
        serve_cli::SpeculativeBackend::DFlash => Some(options.draft_model_path.into()),
        _ => None,
    };
    let runner = gufo_qwen38_flash_next::llm_engine::new(&RunnerOptions {
        model_path: options.model.into(),
        max_context: options.max_context,
        persistence,
        mtp,
        dflash_model_path,
        sessions: session_count,
        vision_model_path: (!options.vision_model.is_empty()).then(|| options.vision_model.into()),
        enable_yarn: options.enable_yarn,
    })?;
    if let Some(line) = runner.engine().dflash2_load_line() {
        logging::info("gufo.dflash2", line);
    }
    match runner.engine().ngram_table_line() {
        Some((true, line)) => logging::warn("loader", line),
        Some((false, line)) => logging::info("loader", line),
        None => {}
    }
    let expanded = runner.engine().expanded_q8_0_tensors();
    if expanded != 0 {
        logging::warn(
            "loader",
            &format!(
                "event=q8_0_expanded tensors={expanded} \
                 reason=hc_inject_and_ssm_alpha_beta_are_q8_0 (the official GGUF keeps them \
                 F32; expanded to F32 at load, re-quantize them as F32)"
            ),
        );
    }
    if options.enable_yarn {
        let native = gufo_qwen38_flash_next::runner::native_context(Path::new(options.model));
        if let Some(scaling) = gufo_qwen38_flash_next::rope_scaling::rope_scaling_for_context(
            options.max_context,
            native,
        ) {
            logging::info(
                "loader",
                &format!(
                    "event=yarn factor={} original_context={native} context={}",
                    scaling.factor, options.max_context
                ),
            );
        }
    }
    prepare_vision(runner.engine().vision_encoder())?;
    Ok(runner)
}

/// Qwen4-35B-A3B text serving (`CreateQwen4TextRunner`): Flash-Next's
/// serving at this model's geometry. MTP drafts with `--mtp-model` or the
/// model file's own MTP block; DFlash2 with RadixArk's drafter
/// (`--dflash-model`).
fn start_qwen4(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    let disk_cache = !options.cache_disk_directory.as_os_str().is_empty();
    let runner = qwen4_runner(&Qwen4expLoad::of(options), session_count, disk_cache)?;
    let disk_cache = disk_cache.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// The Qwen4-35B-A3B runner of `options` with its load lines, as
/// [`flash_next_runner`].
pub(crate) fn qwen4_runner(
    options: &Qwen4expLoad<'_>,
    session_count: usize,
    persistence: bool,
) -> Result<impl TextModelRunner + use<>> {
    use gufo_qwen4_35b_a3b::runner::{MtpOptions, RunnerOptions};
    let mtp = match options.speculative {
        serve_cli::SpeculativeBackend::Disabled => None,
        serve_cli::SpeculativeBackend::Mtp => {
            if options.max_draft_tokens == 0 || options.min_draft_tokens != 1 {
                return Err(Error::invalid(
                    "Flash-Next MTP requires a positive draft limit and --min-draft-tokens 1",
                ));
            }
            Some(MtpOptions {
                // The runner falls back to the model file's own MTP block.
                model_path: (!options.draft_model_path.is_empty())
                    .then(|| options.draft_model_path.into()),
                max_draft_tokens: options.max_draft_tokens,
            })
        }
        serve_cli::SpeculativeBackend::DFlash => None,
        _ => {
            return Err(Error::invalid(
                "Qwen4-35B-A3B HTTP models support MTP and DFlash2 speculative decoding",
            ));
        }
    };
    let dflash_model_path = match options.speculative {
        serve_cli::SpeculativeBackend::DFlash if options.draft_model_path.is_empty() => {
            return Err(Error::invalid("Qwen4-35B-A3B DFlash2 decoding requires --dflash-model"));
        }
        serve_cli::SpeculativeBackend::DFlash => Some(options.draft_model_path.into()),
        _ => None,
    };
    let runner = gufo_qwen4_35b_a3b::llm_engine::new(&RunnerOptions {
        model_path: options.model.into(),
        max_context: options.max_context,
        persistence,
        mtp,
        dflash_model_path,
        sessions: session_count,
        vision_model_path: (!options.vision_model.is_empty()).then(|| options.vision_model.into()),
        enable_yarn: options.enable_yarn,
    })?;
    if let Some(line) = runner.engine().dflash2_load_line() {
        logging::info("gufo.dflash2", line);
    }
    match runner.engine().ngram_table_line() {
        Some((true, line)) => logging::warn("loader", line),
        Some((false, line)) => logging::info("loader", line),
        None => {}
    }
    let expanded = runner.engine().expanded_q8_0_tensors();
    if expanded != 0 {
        logging::warn(
            "loader",
            &format!(
                "event=q8_0_expanded tensors={expanded} \
                 reason=hc_inject_and_ssm_alpha_beta_are_q8_0 (the official GGUF keeps them \
                 F32; expanded to F32 at load, re-quantize them as F32)"
            ),
        );
    }
    if options.enable_yarn {
        let native = gufo_qwen4_35b_a3b::runner::native_context(Path::new(options.model));
        if let Some(scaling) =
            gufo_qwen4_35b_a3b::rope_scaling::rope_scaling_for_context(options.max_context, native)
        {
            logging::info(
                "loader",
                &format!(
                    "event=yarn factor={} original_context={native} context={}",
                    scaling.factor, options.max_context
                ),
            );
        }
    }
    prepare_vision(runner.engine().vision_encoder())?;
    Ok(runner)
}

/// DeepSeek V4 Flash text serving, autoregressive or with DSpark, with the
/// checks of the C++ `InferenceBackend::load`; the draft limits are checked
/// before the model loads. The host's runner drives the model's engine.
fn start_deepseek(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    use gufo_deepseek_v4_flash::runner::RunnerOptions;
    if !options.vision_model.is_empty() {
        return Err(Error::invalid("DeepSeek does not support --mmproj"));
    }
    let use_dspark = match options.speculative {
        serve_cli::SpeculativeBackend::Disabled => false,
        serve_cli::SpeculativeBackend::DSpark => true,
        _ => {
            return Err(Error::invalid(
                "DeepSeek HTTP models support only DSpark speculative decoding",
            ));
        }
    };
    if use_dspark && options.draft_model_path.is_empty() {
        return Err(Error::invalid("DeepSeek DSpark HTTP decoding requires --dspark-model"));
    }
    if use_dspark
        && (options.max_draft_tokens == 0
            || options.min_draft_tokens == 0
            || options.min_draft_tokens > options.max_draft_tokens)
    {
        return Err(Error::invalid("DeepSeek DSpark draft limits are invalid"));
    }
    if use_dspark && options.min_draft_tokens != 1 {
        return Err(Error::invalid(
            "DSpark uses model-owned adaptive drafting; custom draft floors are unsupported",
        ));
    }
    let disk_cache = !options.cache_disk_directory.as_os_str().is_empty();
    if disk_cache && options.cache_disk_bytes == 0 {
        return Err(Error::invalid("DeepSeek persistent disk cache configuration is invalid"));
    }
    let runner = gufo_deepseek_v4_flash::runner::load(&RunnerOptions {
        model_path: options.model.clone().into(),
        max_context: options.max_context,
        persistence: disk_cache,
        dspark_model_path: use_dspark.then(|| options.draft_model_path.clone().into()),
        max_draft_tokens: options.max_draft_tokens,
        sessions: session_count,
    })?;
    let disk_cache = disk_cache.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// Nemotron 3.5 Bolt text serving, autoregressive or with NVIDIA's LiLiCorr
/// drafter, and with its vision projector for images (the C++ extension's
/// `CreateNemotronTextRunner` checks). Continuations go through the
/// component cache, with its disk tier when a directory is given.
fn start_nemotron(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    use gufo_nemotron::runner::RunnerOptions;
    let drafting = match options.speculative {
        serve_cli::SpeculativeBackend::Disabled => false,
        serve_cli::SpeculativeBackend::DFlash => true,
        _ => {
            return Err(Error::invalid(
                "Nemotron drafts with NVIDIA's LiLiCorr drafter only: \
                 --speculative dflash2 --dflash-model DRAFTER.gguf",
            ));
        }
    };
    let disk_cache = !options.cache_disk_directory.as_os_str().is_empty();
    let runner = gufo_nemotron::runner::load(&RunnerOptions {
        model_path: options.model.clone().into(),
        max_context: options.max_context,
        draft_model_path: drafting.then(|| options.draft_model_path.clone().into()),
        max_draft_tokens: options.max_draft_tokens,
        vision_model_path: (!options.vision_model.is_empty())
            .then(|| options.vision_model.clone().into()),
        persistence: disk_cache,
    })?;
    // The runner prepared the projector's matrix products while loading.
    if let Some(encoder) = runner.engine().vision_encoder() {
        let heap_free = gufo_hip::device_memory().map_or(0, |(free, _)| free);
        logging::info(
            "loader",
            &format!(
                "event=vision_prepared resident_bytes={} device_heap_free_bytes={heap_free} {}",
                encoder.resident_bytes(),
                logging::memory_status()
            ),
        );
    }
    let disk_cache = disk_cache.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// Inkling 2 Mini text serving, autoregressive or with its DFlash2 drafter,
/// and with `--mmproj` image input, with the checks of the extension's
/// `CreateInkling2TextRunner`.
fn start_inkling2(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    let persistence = !options.cache_disk_directory.as_os_str().is_empty();
    let runner = gufo_inkling2::runner::new(&inkling2_options(
        &options.model,
        options.max_context,
        persistence,
        options.speculative,
        &options.draft_model_path,
        options.max_draft_tokens,
        &options.vision_model,
    )?)?;
    let disk_cache = persistence.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// The runner options of Inkling 2 Mini (`CreateInkling2TextRunner`'s
/// checks): DFlash2 (`--speculative dflash2 --dflash-model`) drafting,
/// nothing else (the DSpark drafter was removed: Gufo #1573); and the
/// vision projector of `--mmproj`.
pub(crate) fn inkling2_options(
    model: &str,
    max_context: u32,
    persistence: bool,
    speculative: serve_cli::SpeculativeBackend,
    draft_model: &str,
    max_draft_tokens: u32,
    vision_model: &str,
) -> Result<gufo_inkling2::runner::RunnerOptions> {
    use gufo_inkling2::runner::{Drafting, RunnerOptions};
    let drafting = match speculative {
        serve_cli::SpeculativeBackend::Disabled => Drafting::None,
        serve_cli::SpeculativeBackend::DFlash => Drafting::Dflash2,
        serve_cli::SpeculativeBackend::DSpark => {
            return Err(Error::invalid(
                "inkling2: the DSpark drafter was removed; use DFlash2 (--dflash-model \
                 Inkling-2-Mini-DFlash2-Q4_K_M.gguf)",
            ));
        }
        serve_cli::SpeculativeBackend::Mtp => {
            return Err(Error::invalid("inkling2: the speculative backend is dflash2"));
        }
    };
    Ok(RunnerOptions {
        model_path: model.into(),
        max_context,
        persistence,
        drafting,
        draft_model_path: if drafting == Drafting::None {
            Default::default()
        } else {
            draft_model.into()
        },
        max_draft_tokens,
        vision_model_path: vision_model.into(),
    })
}

/// NemoChonk Nano (Mistral 5) text serving, autoregressive or with its MTP
/// head, and with `--mmproj` image input, with the checks of the extension's
/// `CreateNemoChonkTextRunner`.
fn start_nemochonk(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    let persistence = !options.cache_disk_directory.as_os_str().is_empty();
    let runner = gufo_nemochonk_nano::runner::load(&nemochonk_options(
        &options.model,
        options.max_context,
        persistence,
        options.speculative,
        &options.draft_model_path,
        options.max_draft_tokens,
        &options.vision_model,
    )?)?;
    let disk_cache = persistence.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// The runner options of NemoChonk Nano (`CreateNemoChonkTextRunner`'s
/// checks): the MTP head (`--speculative mtp --mtp-model`) drafting, nothing
/// else; and the vision projector of `--mmproj`.
pub(crate) fn nemochonk_options(
    model: &str,
    max_context: u32,
    persistence: bool,
    speculative: serve_cli::SpeculativeBackend,
    draft_model: &str,
    max_draft_tokens: u32,
    vision_model: &str,
) -> Result<gufo_nemochonk_nano::runner::RunnerOptions> {
    let mtp_model_path = match speculative {
        serve_cli::SpeculativeBackend::Disabled => None,
        serve_cli::SpeculativeBackend::Mtp if draft_model.is_empty() => {
            return Err(Error::invalid("nemochonk: MTP needs the sidecar GGUF (--mtp-model)"));
        }
        serve_cli::SpeculativeBackend::Mtp => Some(draft_model.into()),
        _ => return Err(Error::invalid("nemochonk: the speculative backend is mtp")),
    };
    Ok(gufo_nemochonk_nano::runner::RunnerOptions {
        model_path: model.into(),
        max_context,
        persistence,
        mtp_model_path,
        vision_model_path: (!vision_model.is_empty()).then(|| vision_model.into()),
        max_draft_tokens,
    })
}

/// The dense Qwen provider's draft policy (`qwen27-q4`'s speculative
/// defaults): the 27B adapts its DFlash2 blocks.
const DENSE_QWEN_DRAFT_POLICY: DraftPolicy = DraftPolicy::Adaptive;

/// The draft policy the loaded backend reports on its load line, as Gufo's
/// provider defaults give one (`ResolveSpeculativeSettings`): only the dense
/// Qwen runner's DFlash2 declares one.
fn draft_policy(options: &LlmOptions) -> Option<&'static str> {
    (options.speculative == serve_cli::SpeculativeBackend::DFlash
        && gufo_qwen35::runner::supports(Path::new(&options.model)))
    .then_some(DENSE_QWEN_DRAFT_POLICY.name())
}

/// The draft limit the loaded backend uses: Gemma 4 defaults to its own.
fn draft_limit(options: &LlmOptions) -> u32 {
    if !options.draft_tokens_supplied && gufo_gemma4::runner::supports(Path::new(&options.model)) {
        gufo_gemma4::engine::DEFAULT_DRAFT_TOKENS
    } else {
        options.max_draft_tokens
    }
}

/// Gemma 4 text serving, autoregressive or with its `gemma4-assistant` MTP
/// drafter, with the BF16 vision sidecar for images and the RAM and disk
/// caches (the extension's `CreateGemma4TextRunner` checks).
fn start_gemma4(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    use gufo_gemma4::draft_policy::{DraftCalibrationScope, DraftPolicy};
    use gufo_gemma4::engine::DEFAULT_DRAFT_TOKENS;
    use gufo_gemma4::provider_options::{PrefillWeights, image_tokens};
    use gufo_gemma4::runner::RunnerOptions;
    let mtp = match options.speculative {
        serve_cli::SpeculativeBackend::Disabled => false,
        serve_cli::SpeculativeBackend::Mtp => true,
        _ => {
            return Err(Error::invalid(
                "Gemma 4 HTTP models support only MTP speculative decoding \
                 (--speculative mtp --mtp-model)",
            ));
        }
    };
    let draft_tokens =
        if options.draft_tokens_supplied { options.max_draft_tokens } else { DEFAULT_DRAFT_TOKENS };
    if mtp && (options.draft_model_path.is_empty() || draft_tokens == 0) {
        return Err(Error::invalid("Gemma 4 MTP requires --mtp-model and a positive draft limit"));
    }
    let gemma4 = &options.gemma4;
    let persistence = !options.cache_disk_directory.as_os_str().is_empty();
    if persistence && options.cache_disk_bytes == 0 {
        return Err(Error::invalid("Gemma 4 persistent disk cache configuration is invalid"));
    }
    let runner = gufo_gemma4::runner::load(&RunnerOptions {
        model_path: options.model.clone().into(),
        max_context: options.max_context,
        mtp_model_path: mtp.then(|| options.draft_model_path.clone().into()),
        draft_tokens,
        min_draft_tokens: options.min_draft_tokens,
        draft_policy: DraftPolicy::parse(&options.draft_policy).map_err(Error::invalid)?,
        draft_calibration: DraftCalibrationScope::parse(&gemma4.draft_calibration)
            .map_err(Error::invalid)?,
        draft_trace_path: (!gemma4.draft_trace.is_empty())
            .then(|| gemma4.draft_trace.clone().into()),
        prefill_weights: PrefillWeights::parse(&gemma4.prefill_weights).map_err(Error::invalid)?,
        vision_model_path: (!options.vision_model.is_empty())
            .then(|| options.vision_model.clone().into()),
        image_tokens: image_tokens(gemma4.image_tokens).map_err(Error::invalid)?,
        persistence,
    })?;
    // The runner hashed and uploaded the sidecar while loading.
    if let Some(encoder) = runner.engine().vision_encoder() {
        let heap_free = gufo_hip::device_memory().map_or(0, |(free, _)| free);
        logging::info(
            "loader",
            &format!(
                "event=vision_prepared resident_bytes={} device_heap_free_bytes={heap_free} {}",
                encoder.resident_bytes(),
                logging::memory_status()
            ),
        );
    }
    let disk_cache = persistence.then(|| options.disk_cache());
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// A Loom package (a model directory with a Loom card), served on Loom's
/// kernels through libloom_text_embed (`CreateLoomRunner`): `--sessions`
/// rows, each able to reach `--context` (the package's own when zero), and
/// `--mmproj` or the draft model in place of the card's vision or draft
/// file; `--speculative` needs the package's drafter. It makes no HIP call.
fn start_loom(
    options: &LlmOptions,
    session_count: usize,
) -> Result<Arc<dyn TextGenerationBackend>> {
    let runner = gufo_loom::load(&gufo_loom::LoomOptions {
        model_path: options.model.clone(),
        sessions: session_count,
        max_context: options.max_context,
        disk_cache: !options.cache_disk_directory.as_os_str().is_empty(),
        ram_cache_bytes: if options.cache_ram.enabled {
            options.cache_ram.capacity_bytes
        } else {
            0
        },
        vision_model_path: (!options.vision_model.is_empty())
            .then(|| options.vision_model.clone().into()),
        speculative: crate::speculative::loom_backend(options.speculative),
        speculative_off: options.speculative_off,
        draft_model: (!options.draft_model_path.is_empty())
            .then(|| options.draft_model_path.clone().into()),
    })?;
    let disk_cache =
        (!options.cache_disk_directory.as_os_str().is_empty()).then(|| options.disk_cache());
    report_load_stage(0.9, "Preparing sessions and cache");
    Ok(Arc::new(start_backend(runner, disk_cache, options, session_count)?))
}

/// `--context 0`: the native context of the GGUF metadata
/// (`<architecture>.context_length`), per session.
fn resolve_context(options: &LlmOptions) -> Result<u32> {
    context_of(&options.model, options.max_context)
}

/// `max_context`, or for zero the GGUF's native context.
pub(crate) fn context_of(model: &str, max_context: u32) -> Result<u32> {
    if max_context != 0 {
        return Ok(max_context);
    }
    // An unreadable file fails in the loader, with its message.
    let Ok(file) = gufo_hip::MappedFile::open(Path::new(model)) else {
        return Ok(0);
    };
    let Ok(gguf) = gufo_core::gguf::Gguf::parse(file.bytes()) else {
        return Ok(0);
    };
    let architecture =
        String::from_utf8_lossy(gguf.string("general.architecture").unwrap_or_default());
    gguf.u64(&format!("{architecture}.context_length"))
        .filter(|&native| native >= 2)
        .and_then(|native| u32::try_from(native).ok())
        .ok_or_else(|| Error::invalid("GGUF has no valid native context length; specify --context"))
}

std::thread_local! {
    /// Where `load_text` reports its stages on this thread: the loading
    /// responder's reply (`InferenceBackend::LoadProgress`).
    static LOAD_STAGE: std::cell::RefCell<Option<LoadStage>> =
        const { std::cell::RefCell::new(None) };
}

/// Reports a load stage as it starts: the share of a typical load that
/// precedes it and a short description. Without a `load_text` on this
/// thread, nothing.
fn report_load_stage(progress: f64, message: &str) {
    LOAD_STAGE.with(|stage| {
        if let Some(stage) = &*stage.borrow() {
            stage.set(progress, message);
        }
    });
}

/// Loads the text model, reporting the stages to `stage`: `Opening model`
/// (0), `Loading weights` (0.05) and `Preparing sessions and cache` (0.9),
/// which includes the disk-tier walk; rough shares of a typical load.
fn load_text(
    options: &LlmOptions,
    session_count: usize,
    stage: LoadStage,
) -> std::result::Result<Arc<dyn TextGenerationBackend>, u8> {
    stage.set(0.0, "Opening model");
    LOAD_STAGE.with(|current| *current.borrow_mut() = Some(stage));
    let loaded = load_text_stages(options, session_count);
    LOAD_STAGE.with(|current| *current.borrow_mut() = None);
    loaded
}

fn load_text_stages(
    options: &LlmOptions,
    session_count: usize,
) -> std::result::Result<Arc<dyn TextGenerationBackend>, u8> {
    let mut load_log = ModelLoadLog::new("text", Path::new(&options.model));
    // A Loom package drives the GPU through Loom's own driver, which cannot
    // share the device with HIP in one process: the server then makes no
    // HIP call at all (Gufo's `serving.hip: false`).
    let loom = gufo_loom::probe(Path::new(&options.model));
    load_log.hip = !loom;
    let context = if loom { Ok(options.max_context) } else { resolve_context(options) };
    let options = &match context {
        Ok(max_context) => LlmOptions { max_context, ..options.clone() },
        Err(error) => {
            eprintln!("Error loading model '{}': {}", options.model, error.message());
            return Err(1);
        }
    };
    // Only dense Qwen's, Inkling 2 Mini's, Flash-Next's and Qwen4's runners
    // register text adapters (Gufo #1536, #1537, #1538, #1681): the others
    // are refused before their weights load.
    if let Some(message) = crate::text_lora::refusal(&options.model, &options.lora) {
        eprintln!("{message}");
        return Err(1);
    }
    let backend = match start_text(options, session_count) {
        Ok(backend) => backend,
        Err(error) => {
            eprintln!("Error loading model '{}': {}", options.model, error.message());
            return Err(1);
        }
    };
    let ids = backend.model_ids();
    let served_names =
        if ids.len() > 1 { format!(" served_names={}", ids.join(",")) } else { String::new() };
    load_log.complete(
        &format!(
            "model={} sessions={session_count} context_tokens={} speculative={} \
             draft_limit={}{} disk_cache={}{served_names}",
            backend.model_id(),
            if loom { backend.max_context() } else { options.max_context },
            options.speculative.name(),
            draft_limit(options),
            draft_policy(options)
                .map(|policy| format!(" draft_policy={policy}"))
                .unwrap_or_default(),
            if options.cache_disk_directory.as_os_str().is_empty() { "off" } else { "enabled" }
        ),
        !loom,
    );
    log_sampling_defaults(&*backend, options);
    Ok(backend)
}

/// The effective server defaults for the default thinking mode; requests
/// may override each setting.
fn log_sampling_defaults(backend: &dyn TextGenerationBackend, options: &LlmOptions) {
    use gufo_serve::backend::InitialOutputState;
    use gufo_serve::metrics::format_general;
    let sampling = backend.sampling_defaults().resolve(options.reasoning.enabled);
    let request = ChatRequest { reasoning: options.reasoning, ..ChatRequest::default() };
    let thinking = match backend.initial_output_state(&request) {
        InitialOutputState::Reasoning => "on",
        initial if initial.is_content() => "off",
        _ => "auto",
    };
    let float = |value: f32| format_general(f64::from(value));
    logging::info(
        "sampling",
        &format!(
            "event=defaults thinking={thinking} temperature={} top_k={} top_p={} min_p={} \
             min_keep={} seed={} repeat_penalty={} repeat_last_n={} frequency_penalty={} \
             presence_penalty={}",
            float(sampling.temperature),
            sampling.top_k,
            float(sampling.top_p),
            float(sampling.min_p),
            sampling.min_keep,
            sampling.seed,
            float(sampling.repeat_penalty),
            sampling.repeat_last_n,
            float(sampling.frequency_penalty),
            float(sampling.presence_penalty),
        ),
    );
}
