//! Diagnostic outputs of a generation: PPM frames (`--frames-dir`) and the
//! final F32 video and audio latents with their `manifest.json`
//! (`--latents-dir`), each published by renaming a complete sibling staging
//! directory; existing output is never replaced.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/generation.cpp` (frame
//! and latent dumps: `WriteAtomic`, `WriteFramesAtomic`,
//! `WriteLatentsAtomic`, `QuantizeRgb`).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest as _, Sha256};

use crate::denoiser::{AUDIO_LATENT_CHANNELS, AUDIO_TRACKS, VIDEO_LATENT_CHANNELS};
use crate::presets::escape_json;
use crate::presets::{GenerationParameters, MODEL_REVISION, REFERENCE_REVISION, attention_kernel};
use crate::runtime::{CancelCheck, Error, Result};
use crate::sampling::GenerationGeometry;
use crate::video_vae::VideoFrames;

/// `NextOutputNonce`: a per-process sequence for staging names.
fn next_output_nonce() -> u64 {
    static NONCE: AtomicU64 = AtomicU64::new(0);
    NONCE.fetch_add(1, Ordering::Relaxed)
}

/// `<path>.gufo-partial-<pid>-<n>`.
fn staging_path(path: &Path) -> PathBuf {
    let mut name = OsString::from(path.as_os_str());
    name.push(format!(".gufo-partial-{}-{}", std::process::id(), next_output_nonce()));
    PathBuf::from(name)
}

/// An I/O error's message as `std::error_code::message()` reads (without
/// Rust's `(os error N)` suffix).
pub(crate) fn describe_io(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.rfind(" (os error ") {
        Some(end) => text[..end].to_owned(),
        None => text,
    }
}

/// Lowercase hex SHA-256 (`crypto::Sha256Hex`).
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `QuantizeRgb`: `[0, 1]` (non-finite as 0, clamped) to 8 bits, rounding
/// half to even.
pub(crate) fn quantize_rgb(source: f32) -> u8 {
    let value = if source.is_finite() { source } else { 0.0 }.clamp(0.0, 1.0);
    let scaled = value * 255.0;
    let lower = scaled.floor();
    let fraction = scaled - lower;
    let round_up = fraction > 0.5 || (fraction == 0.5 && !(lower as u32).is_multiple_of(2));
    (lower + if round_up { 1.0 } else { 0.0 }) as u8
}

/// `WriteAtomic`: `contents` into a staging sibling of `path`, renamed over
/// it once complete; creates the parent directories.
pub(crate) fn write_atomic(path: &Path, contents: &[u8]) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Err(Error::invalid("MiniMax H3 output path is empty"));
    }
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|error| {
            Error::runtime(format!(
                "cannot create MiniMax H3 output directory: {}",
                describe_io(&error)
            ))
        })?;
    }
    let partial = staging_path(path);
    if std::fs::write(&partial, contents).is_err() {
        let _ = std::fs::remove_file(&partial);
        return Err(Error::runtime("cannot write MiniMax H3 output file"));
    }
    if let Err(error) = std::fs::rename(&partial, path) {
        let _ = std::fs::remove_file(&partial);
        return Err(Error::runtime(format!(
            "cannot publish MiniMax H3 output file: {}",
            describe_io(&error)
        )));
    }
    Ok(())
}

/// The staging directory beside `directory` after the checks Gufo makes
/// first: `directory` must not exist, its parent is created. `what` names
/// the output in the messages (`frame`, `latent`).
fn stage_directory(directory: &Path, what: &str) -> Result<PathBuf> {
    match directory.try_exists() {
        Err(error) => {
            return Err(Error::runtime(format!(
                "cannot inspect MiniMax H3 {what} directory: {}",
                describe_io(&error)
            )));
        }
        Ok(true) => {
            return Err(Error::invalid(format!(
                "MiniMax H3 {what} directory already exists; refusing to replace it"
            )));
        }
        Ok(false) => {}
    }
    let parent = match directory.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(parent).map_err(|error| {
        Error::runtime(format!(
            "cannot create MiniMax H3 {what} parent directory: {}",
            describe_io(&error)
        ))
    })?;
    let mut name = directory.file_name().map(OsString::from).unwrap_or_default();
    name.push(format!(".gufo-partial-{}-{}", std::process::id(), next_output_nonce()));
    let partial = parent.join(name);
    let _ = std::fs::remove_dir_all(&partial);
    std::fs::create_dir_all(&partial).map_err(|error| {
        Error::runtime(format!(
            "cannot create MiniMax H3 partial {what} directory: {}",
            describe_io(&error)
        ))
    })?;
    Ok(partial)
}

/// Renames the complete staging directory to `directory`.
fn publish_directory(partial: &Path, directory: &Path, what: &str) -> Result<()> {
    if let Err(error) = std::fs::rename(partial, directory) {
        let _ = std::fs::remove_dir_all(partial);
        return Err(Error::runtime(format!(
            "cannot publish MiniMax H3 {what} directory: {}",
            describe_io(&error)
        )));
    }
    Ok(())
}

/// `WriteDiagnosticFrames`: publishes a complete PPM frame set by renaming
/// one sibling staging directory; existing output is kept, never replaced.
/// Frame `i` of `frames.frame_indices` becomes `frame-<index:04>.ppm`.
pub fn write_diagnostic_frames(
    directory: &Path,
    frames: &VideoFrames,
    cancel: CancelCheck<'_>,
) -> Result<()> {
    if directory.as_os_str().is_empty()
        || frames.width < 1
        || frames.height < 1
        || frames.frame_indices.is_empty()
    {
        return Err(Error::invalid("invalid MiniMax H3 frame output"));
    }
    let frame_elements = frames.width as usize * frames.height as usize * 3;
    if frames.rgb.len() != frame_elements * frames.frame_indices.len() {
        return Err(Error::invalid("MiniMax H3 frame output geometry differs"));
    }
    let partial = stage_directory(directory, "frame")?;
    let cancelled = || {
        let _ = std::fs::remove_dir_all(&partial);
        Error::runtime("MiniMax H3 frame publication cancelled")
    };
    for (frame, source) in frames.frame_indices.iter().zip(frames.rgb.chunks_exact(frame_elements))
    {
        if cancel.is_cancelled() {
            return Err(cancelled());
        }
        let mut ppm = format!("P6\n{} {}\n255\n", frames.width, frames.height).into_bytes();
        ppm.extend(source.iter().map(|&value| quantize_rgb(value)));
        if let Err(error) = write_atomic(&partial.join(format!("frame-{frame:04}.ppm")), &ppm) {
            let _ = std::fs::remove_dir_all(&partial);
            return Err(error);
        }
    }
    if cancel.is_cancelled() {
        return Err(cancelled());
    }
    publish_directory(&partial, directory, "frame")
}

/// What the latents' manifest records beside the tensors
/// (`LatentManifestContext`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LatentManifestContext<'a> {
    pub parameters: &'a GenerationParameters,
    pub seed: u64,
    pub prompt_sha256: &'a str,
    pub conditioning_sha256: &'a str,
}

/// Little-endian bytes of `values`, as Gufo writes the floats' memory.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// `WriteLatentsAtomic`.
pub(crate) fn write_latents(
    directory: &Path,
    geometry: &GenerationGeometry,
    video: &[f32],
    audio: &[f32],
    context: Option<&LatentManifestContext<'_>>,
    cancel: CancelCheck<'_>,
) -> Result<()> {
    let temporal = &geometry.temporal;
    let expected_video = VIDEO_LATENT_CHANNELS
        * temporal.video_latent_frames.max(0) as usize
        * geometry.latent_height.max(0) as usize
        * geometry.latent_width.max(0) as usize;
    let expected_audio =
        AUDIO_LATENT_CHANNELS * AUDIO_TRACKS * temporal.audio_latent_frames.max(0) as usize;
    if directory.as_os_str().is_empty()
        || video.len() != expected_video
        || audio.len() != expected_audio
    {
        return Err(Error::invalid("invalid MiniMax H3 latent output"));
    }
    let partial = stage_directory(directory, "latent")?;
    let fail = |error: Error| {
        let _ = std::fs::remove_dir_all(&partial);
        error
    };
    let cancelled = || Error::runtime("MiniMax H3 latent publication cancelled");
    let video_bytes = f32_bytes(video);
    let audio_bytes = f32_bytes(audio);
    for (name, bytes) in [("video_final.f32", &video_bytes), ("audio_final.f32", &audio_bytes)] {
        if cancel.is_cancelled() {
            return Err(fail(cancelled()));
        }
        write_atomic(&partial.join(name), bytes).map_err(fail)?;
    }
    let mut manifest = format!(
        "{{\n  \"schema\": \"gufo.minimax-h3-final-latents.v1\",\n  \"video\": {{\"dtype\": \
         \"F32\", \"shape\": [{VIDEO_LATENT_CHANNELS}, {}, {}, {}], \"bytes\": {}, \"sha256\": \
         \"{}\"}},\n  \"audio\": {{\"dtype\": \"F32\", \"shape\": [{AUDIO_LATENT_CHANNELS}, \
         {AUDIO_TRACKS}, {}], \"bytes\": {}, \"sha256\": \"{}\"}}",
        temporal.video_latent_frames,
        geometry.latent_height,
        geometry.latent_width,
        video_bytes.len(),
        sha256_hex(&video_bytes),
        temporal.audio_latent_frames,
        audio_bytes.len(),
        sha256_hex(&audio_bytes),
    );
    if let Some(context) = context {
        let parameters = context.parameters;
        manifest.push_str(&format!(
            ",\n  \"model_revision\": \"{MODEL_REVISION}\",\n  \"reference_revision\": \
             \"{REFERENCE_REVISION}\",\n  \"seed\": {},\n  \"noise_mode\": \"seeded\",\n  \
             \"prompt_sha256\": \"{}\",\n  \"conditioning_sha256\": \"{}\",\n  \"geometry\": \
             {{\"width\": {}, \"height\": {}, \"frames\": {}}},\n  \"steps\": {},\n  \"blocks\": \
             {},\n  \"reuse_interval\": {},\n  \"attention_kernel\": \"{}\"",
            context.seed,
            escape_json(context.prompt_sha256),
            escape_json(context.conditioning_sha256),
            geometry.width,
            geometry.height,
            temporal.frames,
            parameters.evaluations,
            parameters.active_blocks,
            parameters.reuse_interval,
            attention_kernel(parameters.row_parallel_attention),
        ));
    }
    manifest.push_str("\n}\n");
    if cancel.is_cancelled() {
        return Err(fail(cancelled()));
    }
    write_atomic(&partial.join("manifest.json"), manifest.as_bytes())
        .map_err(|error| fail(if cancel.is_cancelled() { cancelled() } else { error }))?;
    publish_directory(&partial, directory, "latent")
}

/// `WriteDiagnosticLatents`: the final video and audio latents and their
/// `manifest.json`.
pub fn write_diagnostic_latents(
    directory: &Path,
    geometry: &GenerationGeometry,
    video: &[f32],
    audio: &[f32],
    cancel: CancelCheck<'_>,
) -> Result<()> {
    write_latents(directory, geometry, video, audio, None, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_rounds_half_to_even() {
        assert_eq!(quantize_rgb(0.5 / 255.0), 0);
        assert_eq!(quantize_rgb(1.5 / 255.0), 2);
        assert_eq!(quantize_rgb(2.5 / 255.0), 2);
        assert_eq!(quantize_rgb(f32::NAN), 0);
        assert_eq!(quantize_rgb(f32::INFINITY), 0);
        assert_eq!(quantize_rgb(2.0), 255);
        assert_eq!(quantize_rgb(-1.0), 0);
    }

    #[test]
    fn digests_are_lowercase_hex() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
