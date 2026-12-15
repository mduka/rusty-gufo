//! Port of Gufo v0.41.0's `tests/serving/vision/video_jobs_test.cpp`, which
//! runs the service (`gufo-video-jobs`) through its host, with the model a
//! fake `VideoModel` (`fake_video`, Gufo's MiniMax H3 provider entries and
//! the test's generation) where Gufo registers the real provider and passes
//! a runner, and panics where Gufo's provider hooks throw. The cases after
//! `provider_failures` are ours: they cover what Gufo's API tests reach only
//! through HTTP (keyframe staging with its SHA-256, `job.json` v2 and its
//! recovery, model aliases) and the `resolve` hook that stands for the
//! provider's `resolve`.

mod fake_video;

use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gufo_core::text::Error;
use gufo_ext_video::{
    CancellationCheck, VideoError, VideoInfo, VideoModel, VideoParameters, VideoProgress,
    VideoRequest, VideoTelemetry,
};
use gufo_serve::video_jobs::{
    VideoJobRequest, VideoJobResult, VideoJobService, VideoJobServiceOptions, VideoJobStatus,
};
use sha2::{Digest, Sha256};

use fake_video::{FakeVideoModel, Generate, resolve_generation_preset};

type Outcome = Result<VideoTelemetry, VideoError>;

fn failure(message: impl Into<String>) -> VideoError {
    VideoError::Failed(Error::runtime(message))
}

#[derive(Default)]
struct RunnerState {
    calls: usize,
    release: bool,
    requests: Vec<VideoRequest>,
}

#[derive(Default)]
struct FakeRunner {
    state: Mutex<RunnerState>,
    condition: Condvar,
}

impl FakeRunner {
    fn released() -> Arc<Self> {
        let runner = Self::default();
        runner.state.lock().expect("runner").release = true;
        Arc::new(runner)
    }

    fn run(
        &self,
        request: &VideoRequest,
        cancellation: CancellationCheck<'_>,
        progress: VideoProgress<'_>,
    ) -> Outcome {
        {
            let mut state = self.state.lock().expect("runner");
            state.calls += 1;
            state.requests.push(request.clone());
        }
        self.condition.notify_all();
        progress("inventory", 1, 1);
        progress("prompt", 1, 1);
        progress("denoiser", 2, 4);
        progress("video_vae", 1, 1);
        {
            let mut state = self.state.lock().expect("runner");
            while !state.release && !cancellation() {
                state =
                    self.condition.wait_timeout(state, Duration::from_millis(5)).expect("runner").0;
            }
        }
        if cancellation() {
            return Err(failure("cancelled"));
        }
        if request.parameters.mux {
            let output = request.output_path.as_ref().expect("output path");
            fs::create_dir_all(output.parent().expect("parent"))
                .map_err(|e| failure(e.to_string()))?;
            fs::write(output, "fake-mp4-content").map_err(|e| failure(e.to_string()))?;
        } else {
            let frames = request.frames_directory.as_ref().expect("frames directory");
            fs::create_dir_all(frames).map_err(|e| failure(e.to_string()))?;
            let frame = request.parameters.selected_frames[0];
            fs::write(frames.join(format!("frame-{frame:04}.ppm")), "P6\n1 1\n255\nabc")
                .map_err(|e| failure(e.to_string()))?;
        }
        Ok(VideoTelemetry {
            prompt_tokens: 6,
            extra_json: r#"{"schema":"gufo.minimax-h3-generation-telemetry.v1","denoiser":{"forward_ms":[1.0, 2.0]}}"#
                .into(),
            ..VideoTelemetry::default()
        })
    }

    fn wait_for_calls(&self, expected: usize) {
        let state = self.state.lock().expect("runner");
        let (_state, timeout) = self
            .condition
            .wait_timeout_while(state, Duration::from_secs(5), |s| s.calls < expected)
            .expect("runner");
        assert!(!timeout.timed_out(), "timed out waiting for fake video runner");
    }

    fn release(&self) {
        self.state.lock().expect("runner").release = true;
        self.condition.notify_all();
    }

    fn model(self: &Arc<Self>) -> Arc<dyn VideoModel> {
        let runner = self.clone();
        FakeVideoModel::new(Box::new(move |request, cancellation, progress| {
            runner.run(request, cancellation, progress)
        }))
    }
}

fn model(generate: Generate) -> Arc<dyn VideoModel> {
    FakeVideoModel::new(generate)
}

fn failing_model() -> Arc<dyn VideoModel> {
    model(Box::new(|_, _, _| Err(failure(""))))
}

fn next_id() -> String {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    format!("video_{:024x}", COUNTER.fetch_add(1, Ordering::Relaxed) + 1)
}

fn mp4_request(prompt: &str) -> VideoJobRequest {
    VideoJobRequest {
        model: "minimax-h3".into(),
        prompt: prompt.into(),
        size: "512x512".into(),
        seconds: "1".into(),
        output_format: "mp4".into(),
        parameters: resolve_generation_preset("fast").expect("fast preset resolves"),
        seed: 42,
        ..VideoJobRequest::default()
    }
}

fn wait_until(mut predicate: impl FnMut() -> bool, message: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if predicate() {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("{message}");
}

fn status_is(service: &VideoJobService, id: &str, status: VideoJobStatus) -> bool {
    service.get(id).job.is_some_and(|job| job.status == status)
}

fn completed_job_json(schema: &str, id: &str, format: &str, extra: &str) -> String {
    format!(
        "{{\"schema\":\"{schema}\",\"id\":\"{id}\",\"status\":\"completed\",\"progress\":100,\
         \"created_at\":3000,\"completed_at\":3001,\"expires_at\":4000,\"model\":\"minimax-h3\",\
         \"size\":\"{}\",\"seconds\":\"1\",\"output_format\":\"{format}\",\"error\":null{extra}}}\n",
        if format == "mp4" { "512x512" } else { "256x256" }
    )
}

fn write_completed_job(directory: &Path, id: &str, format: &str) {
    fs::create_dir_all(directory).expect("directory");
    fs::write(directory.join("job.json"), completed_job_json("gufo.video-job.v1", id, format, ""))
        .expect("metadata");
}

fn options(root: &Path, now: i64, model: Arc<dyn VideoModel>) -> VideoJobServiceOptions {
    VideoJobServiceOptions {
        model_root: "/models/h3".into(),
        source_manifest: Some("/manifest.json".into()),
        storage_root: root.to_path_buf(),
        queue_capacity: 1,
        artifact_ttl: Duration::from_secs(3600),
        validate_model_inventory: false,
        id_factory: Some(Box::new(next_id)),
        now: Some(Box::new(move || now)),
        model: Some(model),
        ..VideoJobServiceOptions::default()
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn queue_lifecycle_and_recovery() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("lifecycle");
    let runner = Arc::new(FakeRunner::default());
    let now = Arc::new(AtomicI64::new(1000));
    let make_options = || {
        let now = now.clone();
        VideoJobServiceOptions {
            model_root: "/private/models/MiniMax-H3".into(),
            source_manifest: Some("/private/manifest.json".into()),
            storage_root: root.clone(),
            queue_capacity: 1,
            artifact_ttl: Duration::from_secs(60),
            validate_model_inventory: false,
            id_factory: Some(Box::new(next_id)),
            now: Some(Box::new(move || now.load(Ordering::Relaxed))),
            model: Some(runner.model()),
            ..VideoJobServiceOptions::default()
        }
    };
    let completed_id;
    {
        let service = VideoJobService::new(make_options());
        assert!(service.ready(), "{}", service.initialization_error());
        let first = service.create(&mp4_request("private prompt one"));
        assert!(
            first.result == VideoJobResult::Ok && first.job.is_some(),
            "first video job is admitted"
        );
        let first_id = first.job.expect("job").id;
        runner.wait_for_calls(1);
        wait_until(
            || {
                service.get(&first_id).job.is_some_and(|job| {
                    job.status == VideoJobStatus::InProgress && job.progress >= 80
                })
            },
            "first job did not publish expected progress",
        );
        let running = service.get(&first_id).job.expect("job");
        assert_eq!(running.status, VideoJobStatus::InProgress, "first job enters in_progress");
        assert!(
            running.progress >= 80 && running.progress < 100,
            "progress is monotonic and bounded before completion"
        );

        let mut longer = mp4_request("private prompt two");
        longer.seconds = "14.375".into();
        longer.parameters.frames = 345;
        let second = service.create(&longer);
        assert!(
            second.result == VideoJobResult::Ok && second.job.is_some(),
            "one queued video job is admitted"
        );
        completed_id = second.job.expect("job").id;
        assert_eq!(
            service.create(&mp4_request("third prompt")).result,
            VideoJobResult::QueueFull,
            "bounded queue rejects saturation"
        );
        assert_eq!(
            service.delete(&first_id).result,
            VideoJobResult::Ok,
            "active job deletion requests cancellation"
        );
        assert_eq!(
            service.get(&first_id).result,
            VideoJobResult::NotFound,
            "deleted active job disappears immediately"
        );
        runner.wait_for_calls(2);
        runner.release();
        wait_until(
            || status_is(&service, &completed_id, VideoJobStatus::Completed),
            "queued job did not complete",
        );
        assert_eq!(
            service.get(&completed_id).job.expect("job").progress,
            100,
            "completed progress reaches 100"
        );
        let content = service.content(&completed_id);
        assert!(
            content.result == VideoJobResult::Ok
                && content
                    .content
                    .as_ref()
                    .is_some_and(|c| c.media_type == "video/mp4"
                        && c.bytes == "fake-mp4-content".len() as u64),
            "completed MP4 content is retrievable"
        );
        {
            let state = runner.state.lock().expect("runner");
            assert_eq!(state.requests.len(), 2, "runner request count");
            let request = state.requests.last().expect("request");
            let p = &request.parameters;
            assert!(
                p.internal_width == 384
                    && p.output_width == 512
                    && p.evaluations == 19
                    && p.active_blocks == 45
                    && p.reuse_interval == 2
                    && p.frames == 345
                    && request.seed == 42,
                "server request matches direct fast CLI parameters"
            );
        }
        let directory = root.canonicalize().expect("root").join(&completed_id);
        let metadata = fs::read_to_string(directory.join("job.json")).expect("metadata");
        let parameters = fs::read_to_string(directory.join("parameters.json")).expect("parameters");
        let telemetry = fs::read_to_string(directory.join("telemetry.json")).expect("telemetry");
        assert!(
            metadata.contains("\"status\":\"completed\"")
                && telemetry.contains("gufo.minimax-h3-generation-telemetry.v1"),
            "completed state is published with telemetry"
        );
        assert!(
            !metadata.contains("private prompt")
                && !metadata.contains("/private/")
                && !parameters.contains("private prompt")
                && !parameters.contains("/private/"),
            "persisted job data excludes prompts and private paths"
        );
        fs::write(directory.join("job.json.gufo-partial-injected"), "incomplete").expect("partial");
    }
    {
        let recovered = VideoJobService::new(make_options());
        assert!(recovered.ready(), "{}", recovered.initialization_error());
        let directory = root.canonicalize().expect("root").join(&completed_id);
        assert!(
            !directory.join("job.json.gufo-partial-injected").exists(),
            "restart removes partial metadata files"
        );
        assert!(
            status_is(&recovered, &completed_id, VideoJobStatus::Completed),
            "completed job survives service restart"
        );
        assert_eq!(
            recovered.content(&completed_id).result,
            VideoJobResult::Ok,
            "recovered content remains retrievable"
        );
        assert_eq!(
            recovered.delete(&completed_id).result,
            VideoJobResult::Ok,
            "recovered job can be deleted"
        );
        assert!(!directory.exists(), "delete reclaims completed artifacts");
    }
}

#[test]
fn ppm_and_expiry() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("ppm");
    let runner = FakeRunner::released();
    let now = Arc::new(AtomicI64::new(2000));
    let clock = now.clone();
    let service = VideoJobService::new(VideoJobServiceOptions {
        artifact_ttl: Duration::from_secs(5),
        now: Some(Box::new(move || clock.load(Ordering::Relaxed))),
        ..options(&root, 0, runner.model())
    });
    let mut parameters = resolve_generation_preset("dev").expect("development preset resolves");
    parameters.selected_frames = vec![11];
    let created = service.create(&VideoJobRequest {
        model: "minimax-h3".into(),
        prompt: "diagnostic".into(),
        size: "256x256".into(),
        seconds: "1".into(),
        output_format: "ppm".into(),
        parameters,
        seed: 7,
        ..VideoJobRequest::default()
    });
    let id = created.job.expect("single-frame PPM job admitted").id;
    wait_until(|| status_is(&service, &id, VideoJobStatus::Completed), "PPM job did not complete");
    let content = service.content(&id);
    assert!(
        content.content.is_some_and(|c| c.media_type == "image/x-portable-pixmap"),
        "diagnostic PPM content type"
    );
    now.fetch_add(6, Ordering::Relaxed);
    assert_eq!(
        service.get(&id).result,
        VideoJobResult::NotFound,
        "expired job is no longer visible"
    );
    assert!(
        !root.canonicalize().expect("root").join(&id).exists(),
        "expired artifacts are reclaimed"
    );
}

#[test]
fn validation() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("validation");
    // Gufo resolves the missing checkpoint through the registered provider;
    // here no model is loaded, which fails the same check.
    let unavailable = VideoJobService::new(VideoJobServiceOptions {
        model_root: root.join("missing-model"),
        source_manifest: Some(root.join("missing-manifest.json")),
        storage_root: root.join("unavailable"),
        queue_capacity: 1,
        artifact_ttl: Duration::from_secs(3600),
        validate_model_inventory: true,
        ..VideoJobServiceOptions::default()
    });
    assert!(!unavailable.ready(), "invalid checkpoint fails before video request admission");

    let service = VideoJobService::new(VideoJobServiceOptions {
        now: None,
        ..options(&root, 0, failing_model())
    });
    assert_eq!(
        service.create(&mp4_request("")).result,
        VideoJobResult::Invalid,
        "empty prompt is rejected"
    );
    assert_eq!(
        service.create(&mp4_request("A\0B")).result,
        VideoJobResult::Invalid,
        "embedded NUL in prompt is rejected"
    );
    let mut invalid = mp4_request("A red fox");
    invalid.seconds = "10".into();
    assert_eq!(
        service.create(&invalid).result,
        VideoJobResult::Invalid,
        "job admission rejects seconds/frame mismatch independently of HTTP"
    );
    invalid.parameters.frames = 362;
    invalid.seconds = "15".into();
    assert_eq!(
        service.create(&invalid).result,
        VideoJobResult::Invalid,
        "job admission rejects alignment beyond the released limit"
    );
    let mut invalid = mp4_request("A red fox");
    invalid.model = "../escape".into();
    assert_eq!(
        service.create(&invalid).result,
        VideoJobResult::Invalid,
        "invalid model and traversal-like value rejected"
    );
    let mut invalid = mp4_request("A red fox");
    invalid.model = "minimax-h3-exact".into();
    assert_eq!(
        service.create(&invalid).result,
        VideoJobResult::Invalid,
        "model alias cannot disagree with the frozen preset"
    );
    let mut development = resolve_generation_preset("dev").expect("development preset resolves");
    development.selected_frames = vec![11];
    let wrong_ppm_size = VideoJobRequest {
        model: "minimax-h3-dev".into(),
        prompt: "diagnostic".into(),
        size: "512x512".into(),
        seconds: "1".into(),
        output_format: "ppm".into(),
        parameters: development,
        seed: 42,
        ..VideoJobRequest::default()
    };
    assert_eq!(
        service.create(&wrong_ppm_size).result,
        VideoJobResult::Invalid,
        "direct PPM jobs enforce development output geometry"
    );

    let collision_id = "video_0000000000000000000000d1";
    let collision_root = root.join("collision");
    let collision_service = VideoJobService::new(VideoJobServiceOptions {
        id_factory: Some(Box::new(move || collision_id.to_owned())),
        now: None,
        ..options(&collision_root, 0, failing_model())
    });
    assert!(collision_service.ready(), "{}", collision_service.initialization_error());
    fs::create_dir_all(collision_root.join(collision_id)).expect("collision");
    fs::write(collision_root.join(collision_id).join("sentinel"), "preserve").expect("sentinel");
    assert_eq!(
        collision_service.create(&mp4_request("A red fox")).result,
        VideoJobResult::Invalid,
        "pre-existing job destinations are never reused"
    );
    assert!(
        collision_root.join(collision_id).join("sentinel").is_file(),
        "destination collision preserves existing data"
    );
}

#[test]
fn recovery_hardening() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("recovery-hardening");
    let directory_id = "video_0000000000000000000000a1";
    let claimed_id = "video_0000000000000000000000a2";
    let mismatched = root.join(directory_id);
    write_completed_job(&mismatched, claimed_id, "mp4");
    fs::write(mismatched.join("output.mp4"), "wrong-id").expect("output");

    let linked_content_id = "video_0000000000000000000000b1";
    let linked_content = root.join(linked_content_id);
    write_completed_job(&linked_content, linked_content_id, "mp4");
    let secret = root.join("outside-secret.mp4");
    fs::write(&secret, "must-not-be-served").expect("secret");
    std::os::unix::fs::symlink(&secret, linked_content.join("output.mp4"))
        .expect("content symlink fixture created");

    let linked_directory_id = "video_0000000000000000000000c1";
    let external = root.join("external-job");
    write_completed_job(&external, linked_directory_id, "mp4");
    fs::write(external.join("output.mp4"), "outside-directory").expect("external");
    std::os::unix::fs::symlink(&external, root.join(linked_directory_id))
        .expect("directory symlink fixture created");

    let service = VideoJobService::new(options(&root, 3100, failing_model()));
    assert!(service.ready(), "{}", service.initialization_error());
    assert_eq!(
        service.get(claimed_id).result,
        VideoJobResult::NotFound,
        "recovery rejects metadata/directory ID mismatch"
    );
    assert_eq!(
        service.get(linked_content_id).result,
        VideoJobResult::NotFound,
        "recovery rejects symlinked content"
    );
    assert_eq!(
        service.get(linked_directory_id).result,
        VideoJobResult::NotFound,
        "recovery rejects symlinked job directory"
    );
    assert!(secret.is_file(), "recovery preserves the symlink target");
    assert!(
        external.join("output.mp4").is_file(),
        "recovery does not traverse the directory symlink"
    );
}

#[test]
fn runner_exception_recovery() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("runner-exception");
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    // Gufo's runner throws; a Rust model panics.
    let generating = model(Box::new(move |request, _, _| {
        if counter.fetch_add(1, Ordering::SeqCst) == 0 {
            panic!("injected backend exception");
        }
        let output = request.output_path.as_ref().expect("output path");
        fs::create_dir_all(output.parent().expect("parent")).map_err(|e| failure(e.to_string()))?;
        fs::write(output, "recovered-worker-output").map_err(|e| failure(e.to_string()))?;
        Ok(VideoTelemetry::default())
    }));
    let service = VideoJobService::new(options(&root, 5000, generating));
    assert!(service.ready(), "{}", service.initialization_error());
    let first = service.create(&mp4_request("throwing request"));
    let first_id = first.job.expect("throwing backend request admitted").id;
    wait_until(
        || status_is(&service, &first_id, VideoJobStatus::Failed),
        "throwing backend did not become a failed job",
    );
    let second = service.create(&mp4_request("recovery request"));
    let second_id = second.job.expect("post-exception request admitted").id;
    wait_until(
        || status_is(&service, &second_id, VideoJobStatus::Completed),
        "worker did not recover after backend exception",
    );
    assert_eq!(
        service.content(&second_id).result,
        VideoJobResult::Ok,
        "post-exception worker publishes content"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn runner_output_boundary() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("runner-output-boundary");
    let external: PathBuf = base.path().join("runner-output-secret.mp4");
    fs::write(&external, "must-not-be-published").expect("external");
    let target = external.clone();
    let generating = model(Box::new(move |request, _, _| {
        let output = request.output_path.as_ref().expect("output path");
        fs::create_dir_all(output.parent().expect("parent")).map_err(|e| failure(e.to_string()))?;
        std::os::unix::fs::symlink(&target, output).map_err(|e| failure(e.to_string()))?;
        Ok(VideoTelemetry::default())
    }));
    let service = VideoJobService::new(options(&root, 6000, generating));
    assert!(service.ready(), "{}", service.initialization_error());
    let created = service.create(&mp4_request("boundary request"));
    let id = created.job.expect("output-boundary request admitted").id;
    wait_until(
        || status_is(&service, &id, VideoJobStatus::Failed),
        "symlinked runner output did not fail",
    );
    assert_eq!(
        service.content(&id).result,
        VideoJobResult::NotReady,
        "symlinked runner output is not published"
    );
    assert_eq!(
        fs::read_to_string(&external).expect("external"),
        "must-not-be-published",
        "runner output rejection preserves the external target"
    );
}

/// The MiniMax H3 model with hooks that panic while their switch is set,
/// where Gufo registers a provider whose hooks throw.
struct Faulty {
    inner: Arc<dyn VideoModel>,
    duration_panics: AtomicBool,
    report_panics: AtomicBool,
    telemetry_panics: AtomicBool,
}

impl VideoModel for Faulty {
    fn info(&self) -> &VideoInfo {
        self.inner.info()
    }

    fn resolve_preset(&self, name: &str) -> gufo_core::text::Result<VideoParameters> {
        self.inner.resolve_preset(name)
    }

    fn resolve_duration_frames(&self, seconds: &str) -> gufo_core::text::Result<i32> {
        assert!(!self.duration_panics.load(Ordering::SeqCst), "duration failed");
        self.inner.resolve_duration_frames(seconds)
    }

    fn validate_parameters(&self, parameters: &VideoParameters) -> gufo_core::text::Result<()> {
        self.inner.validate_parameters(parameters)
    }

    fn parameters_json(
        &self,
        parameters: &VideoParameters,
        seed: u64,
        prompt_sha256: &str,
    ) -> String {
        assert!(!self.report_panics.load(Ordering::SeqCst), "report failed");
        self.inner.parameters_json(parameters, seed, prompt_sha256)
    }

    fn telemetry_json(&self, telemetry: &VideoTelemetry) -> String {
        assert!(!self.telemetry_panics.load(Ordering::SeqCst), "telemetry failed");
        self.inner.telemetry_json(telemetry)
    }

    fn generate(
        &self,
        request: &VideoRequest,
        is_cancelled: CancellationCheck<'_>,
        progress: VideoProgress<'_>,
    ) -> Outcome {
        self.inner.generate(request, is_cancelled, progress)
    }
}

/// Provider hooks that panic: a report or telemetry fails its job, a
/// duration fails the create that needs it, which resumes the panic, and at
/// a restart it stops recovery with every job directory kept.
#[test]
fn provider_failures() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("provider-failures");
    let runner = Arc::new(FakeRunner::default());
    let faulty = Arc::new(Faulty {
        inner: runner.model(),
        duration_panics: AtomicBool::new(false),
        report_panics: AtomicBool::new(false),
        telemetry_panics: AtomicBool::new(false),
    });
    let make_options = || options(&root, 7000, faulty.clone());
    let finished = |service: &VideoJobService, id: &str| {
        wait_until(
            || {
                service.get(id).job.is_some_and(|job| {
                    !matches!(job.status, VideoJobStatus::Queued | VideoJobStatus::InProgress)
                })
            },
            "job did not finish",
        );
        service.get(id).job.expect("job")
    };
    let entries = || fs::read_dir(&root).expect("root").count();
    let kept;
    {
        let service = VideoJobService::new(make_options());
        assert!(service.ready(), "{}", service.initialization_error());
        faulty.report_panics.store(true, Ordering::SeqCst);
        let created = service.create(&mp4_request("report"));
        let id = created.job.expect("job with a failing report admitted").id;
        let job = finished(&service, &id);
        faulty.report_panics.store(false, Ordering::SeqCst);
        assert!(
            job.status == VideoJobStatus::Failed
                && job.error_message == "cannot persist video job parameters",
            "a report the provider cannot make fails the job"
        );
        assert_eq!(
            runner.state.lock().expect("runner").calls,
            0,
            "a job without a report does not run"
        );
        faulty.telemetry_panics.store(true, Ordering::SeqCst);
        let created = service.create(&mp4_request("telemetry"));
        runner.wait_for_calls(1);
        runner.release();
        let job = finished(&service, &created.job.expect("job").id);
        faulty.telemetry_panics.store(false, Ordering::SeqCst);
        assert!(
            job.status == VideoJobStatus::Failed
                && job.error_message == "cannot persist video job telemetry",
            "telemetry the provider cannot make fails the job"
        );
        faulty.duration_panics.store(true, Ordering::SeqCst);
        let threw =
            catch_unwind(AssertUnwindSafe(|| service.create(&mp4_request("duration")))).is_err();
        faulty.duration_panics.store(false, Ordering::SeqCst);
        assert!(threw, "create resumes the provider's panic");
        let created = service.create(&mp4_request("kept"));
        kept = created.job.expect("job after the failures admitted").id;
        assert_eq!(
            finished(&service, &kept).status,
            VideoJobStatus::Completed,
            "job after the failures completes"
        );
    }
    let stored = entries();
    faulty.duration_panics.store(true, Ordering::SeqCst);
    let threw = catch_unwind(AssertUnwindSafe(|| VideoJobService::new(make_options()))).is_err();
    faulty.duration_panics.store(false, Ordering::SeqCst);
    assert!(threw, "a restart resumes the provider's panic");
    assert_eq!(entries(), stored, "a failing provider removes no job directory");
    let restarted = VideoJobService::new(make_options());
    assert!(restarted.ready(), "{}", restarted.initialization_error());
    assert!(
        restarted.get(&kept).job.is_some_and(|job| job.status == VideoJobStatus::Completed),
        "the completed job is recovered once the provider works"
    );
}

// Ours from here on.

/// The model receives the job's paths: the configured root and manifest,
/// the MP4 inside the job directory, frames only for PPM, no latents.
#[test]
fn generation_requests_name_the_job_paths() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("paths");
    let runner = FakeRunner::released();
    let service = VideoJobService::new(VideoJobServiceOptions {
        source_manifest: None,
        ..options(&root, 7000, runner.model())
    });
    assert!(service.ready(), "{}", service.initialization_error());
    let id = service.create(&mp4_request("paths")).job.expect("admitted").id;
    wait_until(|| status_is(&service, &id, VideoJobStatus::Completed), "job did not complete");
    let state = runner.state.lock().expect("runner");
    let request = state.requests.last().expect("request");
    let directory = root.canonicalize().expect("root").join(&id);
    assert_eq!(request.model_root.as_deref(), Some(Path::new("/models/h3")));
    assert_eq!(request.source_manifest, None, "the model's own manifest");
    assert_eq!(request.output_path, Some(directory.join("output.mp4")));
    assert_eq!(request.frames_directory, None);
    assert_eq!(request.latents_directory, None);
    assert!(request.prompt == "paths" && !request.has_keyframes());
}

/// Keyframe anchors are staged in the job directory before `job.json`
/// (schema v2) records their SHA-256; the model gets their paths, recovery
/// keeps the provenance, and `parameters.json` ends with it as `keyframes`
/// (Gufo #1944).
#[test]
fn keyframes_are_staged_with_their_sha256() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("keyframes");
    let runner = FakeRunner::released();
    let first_bytes = b"\x89PNG first anchor".to_vec();
    let last_bytes = b"RIFF last anchor".to_vec();
    let mut request = mp4_request("anchored");
    request.first_frame_bytes = first_bytes.clone();
    request.last_frame_bytes = last_bytes.clone();
    let id;
    {
        let service = VideoJobService::new(options(&root, 3000, runner.model()));
        assert!(service.ready(), "{}", service.initialization_error());
        let created = service.create(&request);
        assert_eq!(created.result, VideoJobResult::Ok, "{}", created.error);
        let snapshot = created.job.expect("job");
        assert_eq!(snapshot.first_frame_sha256, sha256_hex(&first_bytes));
        assert_eq!(snapshot.last_frame_sha256, sha256_hex(&last_bytes));
        id = snapshot.id;
        wait_until(|| status_is(&service, &id, VideoJobStatus::Completed), "job did not complete");
        let directory = root.canonicalize().expect("root").join(&id);
        assert_eq!(fs::read(directory.join("first_frame.img")).expect("first"), first_bytes);
        assert_eq!(fs::read(directory.join("last_frame.img")).expect("last"), last_bytes);
        {
            let state = runner.state.lock().expect("runner");
            let generated = state.requests.last().expect("request");
            assert_eq!(generated.first_frame_path, Some(directory.join("first_frame.img")));
            assert_eq!(generated.last_frame_path, Some(directory.join("last_frame.img")));
        }
        let metadata = fs::read_to_string(directory.join("job.json")).expect("metadata");
        let value = gufo_core::json::parse(metadata.as_bytes()).expect("job.json");
        assert_eq!(value.member_str("schema", ""), "gufo.video-job.v2");
        let keyframes = value.find("keyframes").expect("keyframes");
        let first = keyframes.find("first_frame").expect("first_frame");
        assert_eq!(first.member_str("file", ""), "first_frame.img");
        assert_eq!(first.member_str("sha256", ""), sha256_hex(&first_bytes));
        let last = keyframes.find("last_frame").expect("last_frame");
        assert_eq!(last.member_str("file", ""), "last_frame.img");
        assert_eq!(last.member_str("sha256", ""), sha256_hex(&last_bytes));
        let parameters = fs::read_to_string(directory.join("parameters.json")).expect("params");
        let report = gufo_core::json::parse(parameters.as_bytes()).expect("parameters.json");
        assert_eq!(report.find("keyframes"), value.find("keyframes"), "{parameters}");
    }
    let recovered = VideoJobService::new(options(&root, 3100, failing_model()));
    assert!(recovered.ready(), "{}", recovered.initialization_error());
    let snapshot = recovered.get(&id).job.expect("recovered job");
    assert_eq!(snapshot.status, VideoJobStatus::Completed);
    assert_eq!(snapshot.first_frame_sha256, sha256_hex(&first_bytes));
    assert_eq!(snapshot.last_frame_sha256, sha256_hex(&last_bytes));
    assert_eq!(recovered.delete(&id).result, VideoJobResult::Ok);
    assert!(!root.canonicalize().expect("root").join(&id).exists(), "delete reclaims anchors");
}

/// A text-only job writes no `keyframes` member; one anchor writes only its
/// own entry.
#[test]
fn keyframe_provenance_names_only_staged_anchors() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("provenance");
    let runner = Arc::new(FakeRunner::default());
    let service = VideoJobService::new(VideoJobServiceOptions {
        queue_capacity: 2,
        ..options(&root, 3000, runner.model())
    });
    let plain = service.create(&mp4_request("plain")).job.expect("plain").id;
    let mut anchored = mp4_request("last only");
    anchored.last_frame_bytes = b"last".to_vec();
    let last_only = service.create(&anchored).job.expect("anchored").id;
    let directory = root.canonicalize().expect("root");
    let plain_json = fs::read_to_string(directory.join(&plain).join("job.json")).expect("plain");
    assert!(plain_json.contains("gufo.video-job.v2") && !plain_json.contains("keyframes"));
    assert!(!directory.join(&plain).join("first_frame.img").exists());
    let value = gufo_core::json::parse(
        &fs::read(directory.join(&last_only).join("job.json")).expect("anchored"),
    )
    .expect("job.json");
    let keyframes = value.find("keyframes").expect("keyframes");
    assert!(keyframes.find("first_frame").is_none() && keyframes.find("last_frame").is_some());
    assert!(!directory.join(&last_only).join("first_frame.img").exists());
    runner.release();
}

/// Recovery reads v1 (before keyframes) and v2 snapshots, v2 with its
/// provenance, and drops other schemas.
#[test]
fn recovery_reads_both_schemas() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("schemas");
    let v1 = "video_0000000000000000000000e1";
    let v2 = "video_0000000000000000000000e2";
    let v3 = "video_0000000000000000000000e3";
    write_completed_job(&root.join(v1), v1, "mp4");
    fs::write(root.join(v1).join("output.mp4"), "v1").expect("output");
    let provenance = r#","keyframes":{"first_frame":{"file":"first_frame.img","sha256":"ab"},"last_frame":{"file":"last_frame.img","sha256":"cd"}}"#;
    fs::create_dir_all(root.join(v2)).expect("v2");
    fs::write(
        root.join(v2).join("job.json"),
        completed_job_json("gufo.video-job.v2", v2, "ppm", provenance),
    )
    .expect("metadata");
    fs::write(root.join(v2).join("output.ppm"), "P6\n1 1\n255\nabc").expect("output");
    fs::create_dir_all(root.join(v3)).expect("v3");
    fs::write(
        root.join(v3).join("job.json"),
        completed_job_json("gufo.video-job.v3", v3, "mp4", ""),
    )
    .expect("metadata");
    fs::write(root.join(v3).join("output.mp4"), "v3").expect("output");

    let service = VideoJobService::new(options(&root, 3100, failing_model()));
    assert!(service.ready(), "{}", service.initialization_error());
    let first = service.get(v1).job.expect("v1 recovered");
    assert!(first.first_frame_sha256.is_empty() && first.last_frame_sha256.is_empty());
    let second = service.get(v2).job.expect("v2 recovered");
    assert_eq!(
        (second.first_frame_sha256.as_str(), second.last_frame_sha256.as_str()),
        ("ab", "cd")
    );
    assert_eq!(service.content(v2).content.expect("ppm").media_type, "image/x-portable-pixmap");
    assert_eq!(service.get(v3).result, VideoJobResult::NotFound, "unknown schema");
    assert!(!root.join(v3).exists(), "unknown schema is reclaimed");
}

/// A keyframe that cannot be staged fails admission and leaves no job
/// directory.
#[test]
fn unstageable_keyframes_fail_admission() {
    use std::os::unix::fs::PermissionsExt;
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("unstageable");
    let service = VideoJobService::new(options(&root, 3000, failing_model()));
    assert!(service.ready(), "{}", service.initialization_error());
    fs::set_permissions(&root, fs::Permissions::from_mode(0o555)).expect("read-only");
    // A user who may write anyway (root) cannot provoke the failure.
    let writable = fs::create_dir(root.join("probe")).is_ok();
    if !writable {
        let mut request = mp4_request("anchored");
        request.first_frame_bytes = b"first".to_vec();
        let created = service.create(&request);
        assert_eq!(created.result, VideoJobResult::IoError);
        assert_eq!(created.error, "cannot stage keyframe anchors");
        assert_eq!(fs::read_dir(&root).expect("root").count(), 0, "no job directory");
    }
    fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).expect("writable");
}

/// Aliases behave as the root model; the preset-selecting names stay; other
/// names stay for rejection, also before the service is ready.
#[test]
fn model_aliases() {
    let service = VideoJobService::new(VideoJobServiceOptions {
        model_aliases: vec!["sora-2".into(), "video".into()],
        validate_model_inventory: false,
        ..VideoJobServiceOptions::default()
    });
    assert!(!service.ready());
    assert_eq!(service.model_aliases(), ["sora-2", "video"]);
    for name in ["minimax-h3", "minimax-h3-fast", "minimax-h3-fullres", "sora-2", "video"] {
        assert!(service.serves_model(name), "{name}");
    }
    assert!(!service.serves_model("MiniMax-H3") && !service.serves_model("sora-2-pro"));
    assert_eq!(service.normalize_model("sora-2"), "minimax-h3");
    assert_eq!(service.normalize_model("video"), "minimax-h3");
    assert_eq!(service.normalize_model("minimax-h3-dev"), "minimax-h3-dev");
    assert_eq!(service.normalize_model("minimax-h3"), "minimax-h3");
    assert_eq!(service.normalize_model("unknown"), "unknown");
}

/// The provider's `resolve` runs before admission: its message is the
/// initialization error, "MiniMax H3 model not resolved" without one or
/// without a model; the root and manifest reach it.
#[test]
fn resolve_failures_name_the_model() {
    let base = tempfile::tempdir().expect("tempdir");
    let seen = Arc::new(Mutex::new(Vec::new()));
    let resolve_options = |message: &'static str| {
        let seen = seen.clone();
        VideoJobServiceOptions {
            validate_model_inventory: true,
            source_manifest: None,
            resolve: Some(Box::new(move |root: &Path, manifest: Option<&Path>| {
                seen.lock()
                    .expect("seen")
                    .push((root.to_path_buf(), manifest.map(Path::to_path_buf)));
                if message == "ok" { Ok(()) } else { Err(Error::invalid(message)) }
            })),
            ..options(&base.path().join(message.replace(' ', "-")), 0, failing_model())
        }
    };
    let refused = VideoJobService::new(resolve_options("missing tensor"));
    assert!(!refused.ready());
    assert_eq!(refused.initialization_error(), "missing tensor");
    let silent = VideoJobService::new(resolve_options(""));
    assert_eq!(silent.initialization_error(), "MiniMax H3 model not resolved");
    let resolved = VideoJobService::new(resolve_options("ok"));
    assert!(resolved.ready(), "{}", resolved.initialization_error());
    assert!(
        seen.lock()
            .expect("seen")
            .iter()
            .all(|(root, manifest)| root == Path::new("/models/h3") && manifest.is_none())
    );
    let without_model = VideoJobService::new(VideoJobServiceOptions {
        model: None,
        validate_model_inventory: true,
        ..options(&base.path().join("none"), 0, failing_model())
    });
    assert_eq!(without_model.initialization_error(), "MiniMax H3 model not resolved");
    // Without the check no model is needed to start; generation then fails.
    let unchecked = VideoJobService::new(VideoJobServiceOptions {
        model: None,
        ..options(&base.path().join("unchecked"), 0, failing_model())
    });
    assert!(unchecked.ready(), "{}", unchecked.initialization_error());
    assert_eq!(
        unchecked.create(&mp4_request("no model")).result,
        VideoJobResult::Invalid,
        "without a model no parameters validate"
    );
}

/// A configuration without a model root, storage, queue or TTL is refused.
#[test]
fn invalid_configuration() {
    let base = tempfile::tempdir().expect("tempdir");
    let root = base.path().join("configuration");
    for broken in [
        VideoJobServiceOptions { model_root: PathBuf::new(), ..options(&root, 0, failing_model()) },
        VideoJobServiceOptions {
            storage_root: PathBuf::new(),
            ..options(&root, 0, failing_model())
        },
        VideoJobServiceOptions { queue_capacity: 0, ..options(&root, 0, failing_model()) },
        VideoJobServiceOptions {
            artifact_ttl: Duration::ZERO,
            ..options(&root, 0, failing_model())
        },
    ] {
        let service = VideoJobService::new(broken);
        assert_eq!(service.initialization_error(), "invalid MiniMax H3 video job configuration");
        let created = service.create(&mp4_request("refused"));
        assert_eq!(created.result, VideoJobResult::IoError);
        assert_eq!(created.error, "invalid MiniMax H3 video job configuration");
    }
}
