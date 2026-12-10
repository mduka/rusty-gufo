//! The extension API's video generation contract (Gufo v0.40.0's
//! `src/ext/video.hpp`): a loaded model resolves presets, durations and
//! parameters, reports its parameters and telemetry as JSON and generates one
//! video per call, which the host can cancel and which reports its progress
//! ([`VideoModel`]). The host keeps the rest: the public model ID and aliases,
//! request decoding, the job queue, staging of keyframe anchors and the HTTP
//! API.
//!
//! A crate of its own, apart from the model: it needs no HIP, so the serving
//! layer stays without it.
//!
//! Gufo's `VideoProvider` (a table of function pointers with `probe`,
//! `resolve` and `create`) becomes the trait: a model crate offers its own
//! `probe` and `resolve` and returns a loaded [`VideoModel`], whose methods
//! are the provider's remaining entries and the runner's `Generate`. Errors
//! are `Result`s instead of `std::string*` out-parameters; cancellation is
//! the host's check itself, which the model polls, instead of a token that a
//! watcher thread sets.

#![forbid(unsafe_code)]

use std::fmt;
use std::path::PathBuf;

use gufo_core::text::{Error, Result};

/// What one generation runs (`ext::VideoParameters`): the preset it came
/// from and the values the preset and the request's overrides resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoParameters {
    pub preset: String,
    /// The canvas the denoiser generates.
    pub internal_width: i32,
    pub internal_height: i32,
    /// The size of the delivered frames (the MP4 scales to it).
    pub output_width: i32,
    pub output_height: i32,
    pub frames: i32,
    /// Denoiser evaluations (Euler steps that run the model).
    pub evaluations: i32,
    /// DiT blocks that run, out of the model's 50.
    pub active_blocks: i32,
    /// Evaluations between reused velocities; 1 reuses none.
    pub reuse_interval: i32,
    pub row_parallel_attention: bool,
    pub decode_audio: bool,
    pub mux: bool,
    /// Output frames the VisualVAE decodes; empty decodes all.
    pub selected_frames: Vec<i32>,
}

impl Default for VideoParameters {
    fn default() -> Self {
        Self {
            preset: String::new(),
            internal_width: 0,
            internal_height: 0,
            output_width: 0,
            output_height: 0,
            frames: 0,
            evaluations: 0,
            active_blocks: 0,
            reuse_interval: 0,
            row_parallel_attention: true,
            decode_audio: true,
            mux: true,
            selected_frames: Vec::new(),
        }
    }
}

/// One generation (`ext::VideoRequest`). Gufo's empty paths are `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoRequest {
    /// `None` selects the root the model was resolved and loaded from.
    pub model_root: Option<PathBuf>,
    /// The source manifest the inventory checks the root against; `None`
    /// selects the model's own (an embedded copy where Gufo installs it as
    /// data).
    pub source_manifest: Option<PathBuf>,
    /// The MP4 (with [`VideoParameters::mux`]).
    pub output_path: Option<PathBuf>,
    /// Diagnostic PPM frames.
    pub frames_directory: Option<PathBuf>,
    /// Diagnostic final latents.
    pub latents_directory: Option<PathBuf>,
    pub prompt: String,
    pub seed: u64,
    pub parameters: VideoParameters,
    /// Optional keyframe conditioning anchors (Gufo issue #177). `None`
    /// selects the text-only path, which stays bit-identical. A set path
    /// names a PNG, JPEG or WebP image in display orientation, staged by the
    /// caller where it lives as long as the request (server jobs stage it in
    /// the job directory, so expiry sweeps reclaim it). `first_frame_path`
    /// anchors the first generated frame, `last_frame_path` the final one;
    /// both may be given. With an anchor the geometry of
    /// [`VideoRequest::parameters`] is a size budget: the model may generate
    /// at the anchor's aspect ratio within it and reports the canvas it
    /// generated in its telemetry. A model without keyframe conditioning
    /// refuses anchors instead of ignoring them.
    pub first_frame_path: Option<PathBuf>,
    pub last_frame_path: Option<PathBuf>,
}

impl VideoRequest {
    /// Whether the request carries a keyframe anchor.
    pub fn has_keyframes(&self) -> bool {
        self.first_frame_path.is_some() || self.last_frame_path.is_some()
    }
}

/// Phase timings of one generation (`ext::VideoTelemetry`), in
/// milliseconds, and the model's full report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoTelemetry {
    pub inventory_ms: f64,
    pub tokenizer_ms: f64,
    pub prompt_ms: f64,
    pub denoise_ms: f64,
    pub video_vae_ms: f64,
    pub first_preview_ms: f64,
    pub audio_vae_ms: f64,
    pub media_ms: f64,
    pub total_ms: f64,
    pub prompt_tokens: usize,
    /// The model's telemetry as a JSON object (Gufo's
    /// `GenerationTelemetryJson`), which [`VideoModel::telemetry_json`]
    /// reports.
    pub extra_json: String,
}

/// Why a generation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VideoError {
    /// Gufo's error string of a failed generation; invalid-argument errors
    /// are the request's fault, every other kind the model's.
    Failed(Error),
    /// The request does not fit into the memory free now; it may fit later.
    /// Gufo has no such error for video (its runner reports a string); the
    /// host keeps serving after it, as after an image model's
    /// `ImageError::Resource`.
    Resource(String),
}

impl VideoError {
    pub fn message(&self) -> &str {
        match self {
            Self::Failed(error) => error.message(),
            Self::Resource(message) => message,
        }
    }
}

impl From<Error> for VideoError {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for VideoError {}

/// What a loaded model serves (`VideoProvider::id` and the host's model
/// names).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VideoInfo {
    /// The public model ID when the operator names none.
    pub model_id: String,
    /// Further names requests may give the model; accepted, but not listed.
    pub aliases: Vec<String>,
}

/// The host's cancellation check (`ext::CancellationCheck`): true once the
/// request should stop. The model polls it where Gufo's pipeline reads its
/// token, from the generating thread and from helper threads it scopes.
pub type CancellationCheck<'a> = &'a (dyn Fn() -> bool + Sync);

/// Receives the progress of a generation (`ext::VideoProgress`): the phase
/// (`"prompt"`, `"denoiser"`, ...), its completed and total steps. Called on
/// the generating thread.
pub type VideoProgress<'a> = &'a mut dyn FnMut(&str, i32, i32);

/// A loaded video generation model (`VideoProvider` with its
/// `VideoRunner`). The host admits one generation at a time.
pub trait VideoModel: Send + Sync {
    fn info(&self) -> &VideoInfo;

    /// The parameters of a preset by name (`resolve_preset`); an unknown name
    /// is an invalid-argument error.
    fn resolve_preset(&self, name: &str) -> Result<VideoParameters>;

    /// The frame count of a duration in seconds as the HTTP API gives it
    /// (`resolve_duration_frames`); a duration out of range is an
    /// invalid-argument error.
    fn resolve_duration_frames(&self, seconds: &str) -> Result<i32>;

    /// Checks resolved parameters before a request is queued
    /// (`validate_parameters`); invalid ones are an invalid-argument error.
    fn validate_parameters(&self, parameters: &VideoParameters) -> Result<()>;

    /// The parameters report of a request (`parameters_json`), a JSON
    /// object.
    fn parameters_json(
        &self,
        parameters: &VideoParameters,
        seed: u64,
        prompt_sha256: &str,
    ) -> String;

    /// The telemetry report of a finished generation (`telemetry_json`), a
    /// JSON object.
    fn telemetry_json(&self, telemetry: &VideoTelemetry) -> String;

    /// Generates the video of `request` (`VideoRunner::Generate`), whose
    /// parameters passed [`VideoModel::validate_parameters`]. Writes the
    /// outputs the request names and returns the phase timings.
    fn generate(
        &self,
        request: &VideoRequest,
        is_cancelled: CancellationCheck<'_>,
        progress: VideoProgress<'_>,
    ) -> std::result::Result<VideoTelemetry, VideoError>;
}

#[cfg(test)]
mod tests {
    use gufo_core::text::ErrorKind;

    use super::*;

    #[test]
    fn parameters_default_to_gufos_flags() {
        let parameters = VideoParameters::default();
        assert!(parameters.row_parallel_attention && parameters.decode_audio && parameters.mux);
        assert_eq!(parameters.frames, 0);
        assert!(parameters.preset.is_empty() && parameters.selected_frames.is_empty());
    }

    #[test]
    fn keyframes_are_any_anchor() {
        let mut request = VideoRequest::default();
        assert!(!request.has_keyframes());
        request.last_frame_path = Some(PathBuf::from("last_frame.img"));
        assert!(request.has_keyframes());
        request.last_frame_path = None;
        request.first_frame_path = Some(PathBuf::from("first_frame.img"));
        assert!(request.has_keyframes());
    }

    #[test]
    fn errors_keep_their_message_and_kind() {
        let error = VideoError::from(Error::invalid("frames must be at least 1"));
        assert_eq!(error.message(), "frames must be at least 1");
        assert_eq!(error.to_string(), "frames must be at least 1");
        assert!(
            matches!(&error, VideoError::Failed(inner) if inner.kind() == ErrorKind::InvalidArgument)
        );
        let resource = VideoError::Resource("out of device memory".to_owned());
        assert_eq!(resource.to_string(), "out of device memory");
    }

    /// The trait stays object safe: the host keeps a `dyn VideoModel`.
    #[test]
    fn the_model_is_object_safe() {
        struct Fixed(VideoInfo);
        impl VideoModel for Fixed {
            fn info(&self) -> &VideoInfo {
                &self.0
            }
            fn resolve_preset(&self, name: &str) -> Result<VideoParameters> {
                Ok(VideoParameters { preset: name.to_owned(), ..VideoParameters::default() })
            }
            fn resolve_duration_frames(&self, _seconds: &str) -> Result<i32> {
                Ok(121)
            }
            fn validate_parameters(&self, _parameters: &VideoParameters) -> Result<()> {
                Err(Error::invalid("refused"))
            }
            fn parameters_json(
                &self,
                parameters: &VideoParameters,
                seed: u64,
                _prompt_sha256: &str,
            ) -> String {
                format!("{{\"preset\":\"{}\",\"seed\":{seed}}}", parameters.preset)
            }
            fn telemetry_json(&self, telemetry: &VideoTelemetry) -> String {
                telemetry.extra_json.clone()
            }
            fn generate(
                &self,
                request: &VideoRequest,
                is_cancelled: CancellationCheck<'_>,
                progress: VideoProgress<'_>,
            ) -> std::result::Result<VideoTelemetry, VideoError> {
                progress("denoiser", 0, request.parameters.evaluations);
                if is_cancelled() {
                    return Err(Error::runtime("cancelled").into());
                }
                Ok(VideoTelemetry { prompt_tokens: 6, ..VideoTelemetry::default() })
            }
        }
        let model: Box<dyn VideoModel> = Box::new(Fixed(VideoInfo {
            model_id: "minimax-h3".to_owned(),
            aliases: vec!["minimax".to_owned()],
        }));
        assert_eq!(model.info().model_id, "minimax-h3");
        let parameters = model.resolve_preset("dev").unwrap();
        assert_eq!(model.parameters_json(&parameters, 42, ""), r#"{"preset":"dev","seed":42}"#);
        assert!(model.validate_parameters(&parameters).is_err());
        let mut phases = Vec::new();
        let request = VideoRequest { parameters, ..VideoRequest::default() };
        let telemetry =
            model.generate(&request, &|| false, &mut |phase, _, _| phases.push(phase.to_owned()));
        assert_eq!(telemetry.unwrap().prompt_tokens, 6);
        let cancelled = model.generate(&request, &|| true, &mut |_, _, _| {});
        assert_eq!(cancelled.unwrap_err().message(), "cancelled");
        assert_eq!(phases, ["denoiser"]);
    }
}
