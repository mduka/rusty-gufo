//! The model of `gufo video` and `gufo serve video` (`MinimaxH3`): the
//! `gufo_ext_video::VideoModel` implementation with `probe` and `resolve`
//! (the model root and the source manifest), whose `generate` runs
//! [`crate::generation`] with the host's cancellation check and progress.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/provider.cpp`,
//! `extension.cpp` and `probe.hpp`; `extension.json`'s catalog entry is
//! `models.json`. Gufo's provider bridges the host's check into a
//! cancellation token with a thread that polls it every 10 ms; here the
//! pipeline polls the host's check itself.

use std::path::{Path, PathBuf};

use gufo_core::text::{Error, Result};
use gufo_ext_video::{
    CancellationCheck, VideoError, VideoInfo, VideoModel, VideoParameters, VideoProgress,
    VideoRequest, VideoTelemetry,
};

use crate::generation::{GenerationRequest, GenerationTelemetry, generate_text_video};
use crate::presets;
use crate::runtime::{CancelCheck, InspectionOptions, ModelInventory};

/// The provider's ID, the model ID when the operator names none.
pub const PROVIDER_ID: &str = "minimax-h3";

/// `ProbeMinimaxH3`: whether `model_root` looks like an FL2VA checkpoint:
/// a directory with `FL2VA/transformer/config.json`,
/// `FL2VA/model_index.json` or `model_index.json`.
pub fn probe(model_root: &Path) -> bool {
    model_root.is_dir()
        && ["FL2VA/transformer/config.json", "FL2VA/model_index.json", "model_index.json"]
            .iter()
            .any(|file| model_root.join(file).exists())
}

/// `ResolveMinimaxH3Artifacts`: checks the root against the source manifest
/// before a model is created. The manifest is `source_manifest`, else
/// `GUFO_H3_SOURCE_MANIFEST` when set; a named manifest that is not a file
/// skips the check, as in Gufo. Without either, the embedded manifest is
/// the one Gufo installs beside the binary.
pub fn resolve(model_root: &Path, source_manifest: Option<&Path>) -> Result<()> {
    if !probe(model_root) {
        return Err(Error::invalid(format!(
            "not a valid MiniMax H3 model directory: {}",
            model_root.display()
        )));
    }
    let manifest = source_manifest.map(Path::to_path_buf).or_else(|| {
        std::env::var_os("GUFO_H3_SOURCE_MANIFEST")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    });
    if manifest.as_deref().is_some_and(|path| !path.is_file()) {
        return Ok(());
    }
    ModelInventory::inspect(model_root, manifest.as_deref(), &InspectionOptions::default())
        .map(|_| ())
}

/// The model (`CreateMinimaxH3Runner`): generations read their weights from
/// `model_root` unless a request names another root.
pub struct MinimaxH3 {
    info: VideoInfo,
    model_root: PathBuf,
}

impl MinimaxH3 {
    pub fn new(model_root: PathBuf) -> Self {
        Self {
            info: VideoInfo { model_id: PROVIDER_ID.to_owned(), aliases: Vec::new() },
            model_root,
        }
    }

    /// The model with the host's public model ID and aliases (`--served-model-name`).
    pub fn with_info(model_root: PathBuf, info: VideoInfo) -> Self {
        Self { info, model_root }
    }
}

impl VideoModel for MinimaxH3 {
    fn info(&self) -> &VideoInfo {
        &self.info
    }

    fn resolve_preset(&self, name: &str) -> Result<VideoParameters> {
        presets::resolve_generation_preset(name)
    }

    fn resolve_duration_frames(&self, seconds: &str) -> Result<i32> {
        presets::resolve_duration_frames(seconds)
    }

    fn validate_parameters(&self, parameters: &VideoParameters) -> Result<()> {
        presets::validate_generation_parameters(parameters)
    }

    fn parameters_json(
        &self,
        parameters: &VideoParameters,
        seed: u64,
        prompt_sha256: &str,
    ) -> String {
        presets::generation_parameters_json(parameters, seed, prompt_sha256)
    }

    fn telemetry_json(&self, telemetry: &VideoTelemetry) -> String {
        if telemetry.extra_json.is_empty() { "{}".to_owned() } else { telemetry.extra_json.clone() }
    }

    fn generate(
        &self,
        request: &VideoRequest,
        is_cancelled: CancellationCheck<'_>,
        progress: VideoProgress<'_>,
    ) -> std::result::Result<VideoTelemetry, VideoError> {
        let generation = GenerationRequest {
            model_root: request.model_root.clone().unwrap_or_else(|| self.model_root.clone()),
            source_manifest: request.source_manifest.clone(),
            output_path: request.output_path.clone(),
            frames_directory: request.frames_directory.clone(),
            latents_directory: request.latents_directory.clone(),
            prompt: request.prompt.clone(),
            seed: request.seed,
            parameters: request.parameters.clone(),
            first_frame_path: request.first_frame_path.clone(),
            last_frame_path: request.last_frame_path.clone(),
        };
        let mut telemetry = GenerationTelemetry::default();
        generate_text_video(&generation, CancelCheck::new(is_cancelled), progress, &mut telemetry)?;
        Ok(video_telemetry(&telemetry))
    }
}

/// The contract's telemetry of a generation, with the full report as its
/// `extra_json`.
pub fn video_telemetry(telemetry: &GenerationTelemetry) -> VideoTelemetry {
    VideoTelemetry {
        inventory_ms: telemetry.inventory_ms,
        tokenizer_ms: telemetry.tokenizer_ms,
        prompt_ms: telemetry.prompt_ms,
        denoise_ms: telemetry.denoiser_ms,
        video_vae_ms: telemetry.video_vae_ms,
        first_preview_ms: telemetry.first_preview_ms,
        audio_vae_ms: telemetry.audio_vae_ms,
        media_ms: telemetry.media_ms,
        total_ms: telemetry.total_ms,
        prompt_tokens: telemetry.prompt_tokens,
        extra_json: presets::generation_telemetry_json(telemetry),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_needs_an_fl2va_marker() {
        let root = tempfile::tempdir().unwrap();
        assert!(!probe(root.path()));
        assert!(!probe(&root.path().join("missing")));
        std::fs::create_dir_all(root.path().join("FL2VA/transformer")).unwrap();
        assert!(!probe(root.path()));
        std::fs::write(root.path().join("FL2VA/transformer/config.json"), "{}").unwrap();
        assert!(probe(root.path()));
        let flat = tempfile::tempdir().unwrap();
        std::fs::write(flat.path().join("model_index.json"), "{}").unwrap();
        assert!(probe(flat.path()));
        assert!(!probe(&flat.path().join("model_index.json")));
    }

    #[test]
    fn resolve_refuses_other_directories_and_skips_missing_manifests() {
        let root = tempfile::tempdir().unwrap();
        let error = resolve(root.path(), None).unwrap_err();
        assert_eq!(
            error.message(),
            format!("not a valid MiniMax H3 model directory: {}", root.path().display())
        );
        std::fs::write(root.path().join("model_index.json"), "{}").unwrap();
        assert!(resolve(root.path(), Some(&root.path().join("absent.json"))).is_ok());
    }

    #[test]
    fn the_model_reports_its_name_and_json() {
        let model = MinimaxH3::new(PathBuf::from("/models/h3"));
        assert_eq!(model.info().model_id, PROVIDER_ID);
        assert_eq!(model.telemetry_json(&VideoTelemetry::default()), "{}");
        let telemetry =
            VideoTelemetry { extra_json: "{\"x\": 1}".to_owned(), ..Default::default() };
        assert_eq!(model.telemetry_json(&telemetry), "{\"x\": 1}");
        let fast = model.resolve_preset("fast").unwrap();
        assert_eq!((fast.preset.as_str(), fast.reuse_interval), ("fast-384", 2));
        let json = model.parameters_json(&fast, 42, "abc");
        assert!(json.contains("\"preset\": \"fast-384\"") && json.contains("\"seed\": 42"));
        let report = video_telemetry(&GenerationTelemetry::default());
        assert!(report.extra_json.contains("\"media_child_status\": -1"));
    }
}
