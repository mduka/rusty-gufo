//! The MiniMax H3 video job service of `gufo serve video`. Gufo v0.41.0's
//! `gufo-video-jobs` (`src/serving/vision/video_jobs`, Gufo #1598) runs the
//! bounded queue, the worker, the job directories with `job.json` (schema
//! `gufo.video-job.v2`, v1 read back) and staged keyframes, expiry after the
//! artifact TTL and the recovery of completed jobs at startup. This module is
//! its host, as Gufo's C++ service (`cpp/video_jobs.cpp`) is: it keeps the
//! model (a [`VideoModel`]: Gufo's provider and runner, whose presets,
//! durations, checks, reports and generation it asks), each job's prompt and
//! parameters, the clock, job IDs and model aliases, and checks the model
//! root before the service admits requests (the `resolve` hook, as Gufo's
//! provider resolves it). Prompts are never persisted and are wiped once
//! generation took them, or when their job goes.
//!
//! A panic of the model or the clock in a callback the service makes during
//! a call into it is what an exception of a provider hook is in Gufo: the
//! service sees the host fail and changes nothing, and once it has returned
//! the call resumes the first such panic (Gufo's `CallScope`). On the worker
//! the service handles the failure alone (Gufo's worker callbacks swallow
//! their exceptions). Generation polls the job's cancellation through the
//! host's check where Gufo's runner reads a token that a watcher thread sets.

use std::any::Any;
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use gufo_ext_video::{VideoModel, VideoParameters, VideoRequest};
use gufo_video_jobs::{
    Generation, Host, HostFailed, Options, Output, Parameters, Refusal, Refused, Request, Service,
    Signals, Telemetry,
};
use sha2::{Digest, Sha256};

use crate::logging;

pub use gufo_video_jobs::{Snapshot as VideoJobSnapshot, Status as VideoJobStatus};

/// `provider->resolve`: checks the model root against the source manifest
/// (`None`: the model's own) before the service admits requests.
pub type VideoModelResolve =
    Box<dyn Fn(&Path, Option<&Path>) -> gufo_core::text::Result<()> + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoJobResult {
    Ok,
    Invalid,
    QueueFull,
    NotFound,
    NotReady,
    /// Kept as Gufo keeps it; the service never reports it.
    Expired,
    IoError,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoJobRequest {
    pub model: String,
    pub prompt: String,
    pub size: String,
    pub seconds: String,
    pub output_format: String,
    pub parameters: VideoParameters,
    pub seed: u64,
    /// Uploaded keyframe bytes for conditioning (Gufo issue #177), already
    /// decoded and validated at admission. Empty selects no anchor.
    /// [`VideoJobService::create`] stages each non-empty one as
    /// `first_frame.img`/`last_frame.img` inside the job directory, so
    /// cancellation, deletion and expiry reclaim the uploaded imagery
    /// together with the generated output.
    pub first_frame_bytes: Vec<u8>,
    pub last_frame_bytes: Vec<u8>,
}

impl Default for VideoJobRequest {
    fn default() -> Self {
        Self {
            model: "minimax-h3".into(),
            prompt: String::new(),
            size: "512x512".into(),
            seconds: "1".into(),
            output_format: "mp4".into(),
            parameters: VideoParameters::default(),
            seed: 42,
            first_frame_bytes: Vec::new(),
            last_frame_bytes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoJobContent {
    pub path: PathBuf,
    pub media_type: String,
    pub bytes: u64,
}

pub struct VideoJobServiceOptions {
    pub model_root: PathBuf,
    /// The source manifest the model checks the root against; `None`
    /// selects the model's own, where Gufo passes its installed copy.
    pub source_manifest: Option<PathBuf>,
    pub storage_root: PathBuf,
    pub queue_capacity: usize,
    pub artifact_ttl: Duration,
    /// Additional IDs accepted from requests. They behave as the root
    /// `minimax-h3` name; the preset-selecting variants stay fixed (Gufo
    /// #957).
    pub model_aliases: Vec<String>,
    /// Resolves the model root before admitting requests (`resolve`).
    pub validate_model_inventory: bool,
    pub id_factory: Option<Box<dyn Fn() -> String + Send + Sync>>,
    /// Unix seconds.
    pub now: Option<Box<dyn Fn() -> i64 + Send + Sync>>,
    /// The loaded model: Gufo's provider and runner.
    pub model: Option<Arc<dyn VideoModel>>,
    /// The provider's `resolve`; `None` accepts every root, as a provider
    /// without one does.
    pub resolve: Option<VideoModelResolve>,
}

impl Default for VideoJobServiceOptions {
    fn default() -> Self {
        Self {
            model_root: PathBuf::new(),
            source_manifest: None,
            storage_root: PathBuf::new(),
            queue_capacity: 1,
            artifact_ttl: Duration::from_secs(3600),
            model_aliases: Vec::new(),
            validate_model_inventory: true,
            id_factory: None,
            now: None,
            model: None,
            resolve: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoJobCreateResult {
    pub result: VideoJobResult,
    pub job: Option<VideoJobSnapshot>,
    pub error: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoJobLookupResult {
    pub result: VideoJobResult,
    pub job: Option<VideoJobSnapshot>,
    pub error: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoJobContentResult {
    pub result: VideoJobResult,
    pub content: Option<VideoJobContent>,
    pub error: String,
}

/// Overwrites and clears a prompt (`WipeString`).
fn wipe(value: &mut String) {
    let mut bytes = std::mem::take(value).into_bytes();
    bytes.fill(0);
    std::hint::black_box(&bytes);
}

/// 64 unpredictable bits from the standard library's randomly keyed hasher.
fn random_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
    );
    hasher.finish()
}

/// `video_` plus 24 random lowercase hex digits (`RandomVideoId`).
fn random_video_id() -> String {
    let (a, b) = (random_u64(), random_u64());
    format!("video_{a:016x}{:08x}", b & 0xffff_ffff)
}

/// `UnixNow`.
fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// Lowercase hex SHA-256 (`crypto::Sha256Hex`).
fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// `ValidateGenerationParameters` through the model; false without one.
fn validate_generation_parameters(
    model: Option<&dyn VideoModel>,
    parameters: &VideoParameters,
) -> bool {
    model.is_some_and(|model| model.validate_parameters(parameters).is_ok())
}

/// The message a panic carries, when it is text.
fn panic_message(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
}

/// The first panic of a host callback in a call into the service, once it
/// panicked.
type CallFailure = Option<Box<dyn Any + Send>>;

thread_local! {
    /// The panic of a call into the service on this thread (Gufo's
    /// `call_failure`); `None` outside such a call.
    static CALL_FAILURE: RefCell<Option<CallFailure>> = const { RefCell::new(None) };
}

/// A host callback (`Guarded`): a panic is the host's failure. During a call
/// into the service the first one is kept for [`within_call`] to resume.
fn guarded<T>(call: impl FnOnce() -> T) -> Result<T, HostFailed> {
    catch_unwind(AssertUnwindSafe(call)).map_err(|payload| {
        CALL_FAILURE.with(|failure| {
            if let Some(first) = failure.borrow_mut().as_mut() {
                first.get_or_insert(payload);
            }
        });
        HostFailed
    })
}

/// A call into the service (`CallScope`): once the service has returned,
/// resumes the first panic of a host callback it made.
fn within_call<T>(call: impl FnOnce() -> T) -> T {
    /// Restores the enclosing scope, also when `call` unwinds.
    struct Scope(Option<CallFailure>);
    impl Drop for Scope {
        fn drop(&mut self) {
            let previous = self.0.take();
            CALL_FAILURE.with(|failure| *failure.borrow_mut() = previous);
        }
    }
    let scope = Scope(CALL_FAILURE.with(|failure| failure.replace(Some(None))));
    let result = call();
    let first = CALL_FAILURE.with(|failure| failure.borrow_mut().take()).flatten();
    drop(scope);
    if let Some(payload) = first {
        resume_unwind(payload);
    }
    result
}

/// A job's prompt and parameters, which the service holds until the worker
/// takes them (`Payload`); dropping it wipes the prompt (`Release`).
struct Payload {
    request: VideoJobRequest,
}

impl Drop for Payload {
    fn drop(&mut self) {
        wipe(&mut self.request.prompt);
    }
}

/// What the service asks of the server (the callbacks of Gufo's
/// `VideoJobService::Impl`).
struct JobHost {
    model_root: PathBuf,
    source_manifest: Option<PathBuf>,
    model: Option<Arc<dyn VideoModel>>,
    id_factory: Box<dyn Fn() -> String + Send + Sync>,
    now: Box<dyn Fn() -> i64 + Send + Sync>,
}

impl Host for JobHost {
    type Payload = Payload;

    fn now(&self) -> Result<i64, HostFailed> {
        guarded(|| (self.now)())
    }

    fn new_id(&self) -> Result<Vec<u8>, HostFailed> {
        guarded(|| (self.id_factory)().into_bytes())
    }

    /// `DurationFrames`: `ResolveDurationFrames` through the model; unknown
    /// without one.
    fn duration_frames(&self, seconds: &str) -> Result<Option<i32>, HostFailed> {
        guarded(|| self.model.as_deref()?.resolve_duration_frames(seconds).ok())
    }

    /// `ParametersJson`: the model's report with the prompt's SHA-256, `{}`
    /// without a model.
    fn parameters_json(&self, payload: &Payload) -> Result<Vec<u8>, HostFailed> {
        guarded(|| {
            let request = &payload.request;
            let prompt_hash = sha256_hex(request.prompt.as_bytes());
            let report = self.model.as_deref().map_or_else(
                || "{}".to_owned(),
                |model| model.parameters_json(&request.parameters, request.seed, &prompt_hash),
            );
            report.into_bytes()
        })
    }

    /// `Generate`: the job's request with the service's paths; the prompt
    /// moves into it and is wiped after the generation.
    fn generate(
        &self,
        payload: &mut Payload,
        generation: &Generation<'_>,
        signals: &dyn Signals,
    ) -> Result<Telemetry, String> {
        let job = &mut payload.request;
        let mut request = VideoRequest {
            model_root: Some(self.model_root.clone()),
            source_manifest: self.source_manifest.clone(),
            output_path: Some(generation.output_path.to_path_buf()),
            frames_directory: generation.frames_directory.map(Path::to_path_buf),
            latents_directory: None,
            prompt: std::mem::take(&mut job.prompt),
            seed: job.seed,
            parameters: job.parameters.clone(),
            first_frame_path: generation.first_frame_path.map(Path::to_path_buf),
            last_frame_path: generation.last_frame_path.map(Path::to_path_buf),
        };
        wipe(&mut job.prompt);
        let Some(model) = self.model.as_deref() else {
            wipe(&mut request.prompt);
            return Err("video generation backend is unavailable".to_owned());
        };
        let mut progress =
            |phase: &str, completed: i32, total: i32| signals.progress(phase, completed, total);
        let is_cancelled = || signals.cancelled();
        let generated = catch_unwind(AssertUnwindSafe(|| {
            model.generate(&request, &is_cancelled, &mut progress)
        }))
        .map_err(|_| "video generation backend failed unexpectedly".to_owned())
        .and_then(|outcome| outcome.map_err(|error| error.message().to_owned()));
        wipe(&mut request.prompt);
        let telemetry = generated?;
        // Telemetry that cannot be made is not written: the service then
        // fails the job as if it could not store it, and the log says why.
        Ok(match catch_unwind(AssertUnwindSafe(|| model.telemetry_json(&telemetry))) {
            Ok(report) => Telemetry::Report(report.into_bytes()),
            Err(payload) => {
                let detail = panic_message(payload.as_ref())
                    .map_or_else(String::new, |message| format!(" detail={message}"));
                logging::error("video", &format!("event=telemetry_failed{detail}"));
                Telemetry::Unavailable
            }
        })
    }

    /// `Log`: the memory status is made only for a line that is written.
    fn log(&self, level: gufo_video_jobs::LogLevel, text: &str, memory: bool) {
        let level = match level {
            gufo_video_jobs::LogLevel::Info => logging::LogLevel::Info,
            gufo_video_jobs::LogLevel::Error => logging::LogLevel::Error,
        };
        if !logging::enabled(level) {
            return;
        }
        if memory {
            logging::log(level, "video", &format!("{text} {}", logging::memory_status()));
        } else {
            logging::log(level, "video", text);
        }
    }
}

/// `ResultOf`: the host's failure reads as an I/O error.
fn result_of(kind: Refusal) -> VideoJobResult {
    match kind {
        Refusal::Invalid => VideoJobResult::Invalid,
        Refusal::QueueFull => VideoJobResult::QueueFull,
        Refusal::NotFound => VideoJobResult::NotFound,
        Refusal::NotReady => VideoJobResult::NotReady,
        Refusal::IoError | Refusal::Internal => VideoJobResult::IoError,
    }
}

/// `ErrorOf`.
fn error_of(refused: Refused) -> String {
    if refused.kind == Refusal::Internal && refused.message.is_empty() {
        return "video job service failed".to_owned();
    }
    refused.message
}

fn not_found() -> VideoJobLookupResult {
    VideoJobLookupResult {
        result: VideoJobResult::NotFound,
        job: None,
        error: "video job not found".into(),
    }
}

fn lookup(found: Result<VideoJobSnapshot, Refused>) -> VideoJobLookupResult {
    match found {
        Ok(job) => VideoJobLookupResult {
            result: VideoJobResult::Ok,
            job: Some(job),
            error: String::new(),
        },
        Err(refused) => VideoJobLookupResult {
            result: result_of(refused.kind),
            job: None,
            error: error_of(refused),
        },
    }
}

pub struct VideoJobService {
    model: Option<Arc<dyn VideoModel>>,
    model_aliases: Vec<String>,
    /// `None` when the service did not start.
    jobs: Option<Service<JobHost>>,
    initialization_error: String,
}

impl VideoJobService {
    pub fn new(options: VideoJobServiceOptions) -> Self {
        let VideoJobServiceOptions {
            model_root,
            source_manifest,
            storage_root,
            queue_capacity,
            artifact_ttl,
            model_aliases,
            validate_model_inventory,
            id_factory,
            now,
            model,
            resolve,
        } = options;
        let mut service = Self {
            model: model.clone(),
            model_aliases,
            jobs: None,
            initialization_error: String::new(),
        };
        if model_root.as_os_str().is_empty()
            || storage_root.as_os_str().is_empty()
            || queue_capacity == 0
            || artifact_ttl.as_secs() == 0
        {
            service.initialization_error = "invalid MiniMax H3 video job configuration".into();
            return service;
        }
        if validate_model_inventory {
            let resolved = match (&model, &resolve) {
                (None, _) => Err(String::new()),
                (Some(_), None) => Ok(()),
                (Some(_), Some(resolve)) => resolve(&model_root, source_manifest.as_deref())
                    .map_err(|error| error.message().to_owned()),
            };
            if let Err(error) = resolved {
                service.initialization_error =
                    if error.is_empty() { "MiniMax H3 model not resolved".into() } else { error };
                return service;
            }
        }
        let host = JobHost {
            model_root,
            source_manifest,
            model,
            id_factory: id_factory.unwrap_or_else(|| Box::new(random_video_id)),
            now: now.unwrap_or_else(|| Box::new(unix_now)),
        };
        let options = Options {
            storage_root,
            queue_capacity,
            artifact_ttl: i64::try_from(artifact_ttl.as_secs()).unwrap_or(i64::MAX),
        };
        match within_call(|| Service::new(options, host)) {
            Ok(jobs) => service.jobs = Some(jobs),
            Err(error) if error.is_empty() => {
                service.initialization_error = "video job service failed to start".into();
            }
            Err(error) => service.initialization_error = error,
        }
        service
    }

    pub fn ready(&self) -> bool {
        self.jobs.is_some()
    }

    pub fn initialization_error(&self) -> String {
        self.initialization_error.clone()
    }

    /// The model the service generates with, whose presets, durations and
    /// checks the API applies before admission.
    pub fn model(&self) -> Option<&dyn VideoModel> {
        self.model.as_deref()
    }

    /// True for a canonical `minimax-h3` name or a configured alias (Gufo
    /// #957).
    pub fn serves_model(&self, name: &str) -> bool {
        gufo_video_jobs::is_h3_model(name) || self.model_aliases.iter().any(|alias| alias == name)
    }

    /// The request's name as a canonical model: aliases map to the root
    /// `minimax-h3`, unknown names are returned unchanged for rejection.
    pub fn normalize_model(&self, name: &str) -> String {
        if gufo_video_jobs::is_h3_model(name) {
            return name.to_owned();
        }
        if self.serves_model(name) { "minimax-h3".to_owned() } else { name.to_owned() }
    }

    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    /// Admits a job (`Create`): the service owns its prompt and parameters
    /// from here on; the keyframe bytes are staged during the call and not
    /// kept.
    pub fn create(&self, request: &VideoJobRequest) -> VideoJobCreateResult {
        let Some(jobs) = &self.jobs else {
            return VideoJobCreateResult {
                result: VideoJobResult::IoError,
                job: None,
                error: self.initialization_error.clone(),
            };
        };
        let accepted = !request.prompt.is_empty()
            && !request.prompt.contains('\0')
            && validate_generation_parameters(self.model(), &request.parameters);
        let p = &request.parameters;
        let output = Output {
            model: request.model.clone(),
            size: request.size.clone(),
            seconds: request.seconds.clone(),
            output_format: request.output_format.clone(),
            parameters: Parameters {
                preset: p.preset.clone(),
                frames: p.frames,
                evaluations: p.evaluations,
                internal_width: p.internal_width,
                internal_height: p.internal_height,
                output_width: p.output_width,
                output_height: p.output_height,
                mux: p.mux,
                decode_audio: p.decode_audio,
                selected_frames: p.selected_frames.len(),
                first_selected_frame: p.selected_frames.first().copied().unwrap_or(0),
            },
            seed: request.seed,
        };
        let payload = Payload {
            request: VideoJobRequest {
                model: request.model.clone(),
                prompt: request.prompt.clone(),
                size: request.size.clone(),
                seconds: request.seconds.clone(),
                output_format: request.output_format.clone(),
                parameters: request.parameters.clone(),
                seed: request.seed,
                first_frame_bytes: Vec::new(),
                last_frame_bytes: Vec::new(),
            },
        };
        let created = within_call(|| {
            jobs.create(Request {
                output,
                first_frame: &request.first_frame_bytes,
                last_frame: &request.last_frame_bytes,
                accepted,
                payload,
            })
        });
        match created {
            Ok(job) => VideoJobCreateResult {
                result: VideoJobResult::Ok,
                job: Some(job),
                error: String::new(),
            },
            Err(refused) => VideoJobCreateResult {
                result: result_of(refused.kind),
                job: None,
                error: error_of(refused),
            },
        }
    }

    pub fn get(&self, id: &str) -> VideoJobLookupResult {
        // A service that did not start has no jobs.
        let Some(jobs) = &self.jobs else { return not_found() };
        lookup(within_call(|| jobs.get(id.as_bytes())))
    }

    pub fn content(&self, id: &str) -> VideoJobContentResult {
        let Some(jobs) = &self.jobs else {
            return VideoJobContentResult {
                result: VideoJobResult::NotFound,
                content: None,
                error: "video job not found".into(),
            };
        };
        match within_call(|| jobs.content(id.as_bytes())) {
            Ok(content) => VideoJobContentResult {
                result: VideoJobResult::Ok,
                content: Some(VideoJobContent {
                    path: content.path,
                    media_type: content.media_type.to_owned(),
                    bytes: content.bytes,
                }),
                error: String::new(),
            },
            Err(refused) => VideoJobContentResult {
                result: result_of(refused.kind),
                content: None,
                error: error_of(refused),
            },
        }
    }

    /// Deletes a job: a queued one leaves the queue, a running one is
    /// cancelled and its directory goes when the worker is done with it.
    pub fn delete(&self, id: &str) -> VideoJobLookupResult {
        let Some(jobs) = &self.jobs else { return not_found() };
        lookup(within_call(|| jobs.delete(id.as_bytes())))
    }
}
