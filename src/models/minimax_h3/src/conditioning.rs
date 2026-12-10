//! FL2VA keyframe conditioning: keyframes fitted onto the target canvas,
//! VisualVAE-encoded with the reference posterior sampling, rounded through
//! F16, channel-normalized, noised at 0.999 and patchified into leading video
//! rows of the packed sequence.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/conditioning.cpp` and
//! `conditioning.hpp`.
//!
//! Owner: WP5 (VAEs and conditioning); S1 adds the shared types and
//! signatures.

use std::path::Path;

use gufo_core::image::{Image, MAX_ENCODED_IMAGE_BYTES, decode_image, read_image_file};
use gufo_hip::F16;
use gufo_json::{Limits, Value, parse_value};

use crate::image_processor::{self, KeyframeFit};
use crate::runtime::{CancelCheck, Error, ModelInventory, Result};
use crate::sampling::{KEYFRAME_CONDITION_TIMESTEP, NormalRng};
use crate::video_vae::{LATENT_CHANNELS, SPATIAL_RATIO, VideoVaeTelemetry};
use crate::video_vae_encoder::VideoVaeEncoder;

/// The posterior's seed (diffusers' `keyframe_encode_seed`): a fresh
/// generator per keyframe, independent of the request's seed, so a keyframe
/// always encodes to the same anchor.
pub const KEYFRAME_POSTERIOR_SEED: u64 = 42;

// Reference pixel contract: uint8 -> f32 / 255 -> ImageNet normalize
// (FL2VA/video_vae/normalize.py; encoders.py:129 keeps the two eager steps).
const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The largest `FL2VA/video_vae/config.json` read (`json::ParseFile`'s
/// limit).
const CONFIG_BYTES: usize = 1 << 20;

/// A keyframe on the canvas (`PreparedKeyframe`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PreparedKeyframe {
    /// Canvas-sized RGB8 in display orientation.
    pub rgb: Vec<u8>,
    pub width: i32,
    pub height: i32,
    /// The normalized anchor latent, `24 · (height / 16) · (width / 16)` f32
    /// channel-major; filled by [`encode_keyframe_latent`].
    pub latent: Vec<f32>,
}

/// `KeyframeLatentNormalization`: one value per latent channel.
pub type KeyframeLatentNormalization = [f32; LATENT_CHANNELS as usize];

/// `DecodeKeyframe`: reads and decodes a keyframe file to RGB8 in display
/// orientation, within the shared encoded-image limit.
pub fn decode_keyframe(path: &Path) -> Result<Image> {
    let encoded_bytes = std::fs::metadata(path).map(|metadata| metadata.len());
    if !matches!(encoded_bytes, Ok(bytes) if bytes != 0 && bytes <= MAX_ENCODED_IMAGE_BYTES as u64)
    {
        return Err(Error::invalid(
            "MiniMax H3 keyframe file is empty, unreadable, or over the encoded image limit",
        ));
    }
    let decoded =
        read_image_file(path).and_then(|bytes| decode_image(&bytes)).map_err(|error| {
            Error::invalid(format!("MiniMax H3 keyframe decode failed: {}", error.message()))
        })?;
    if decoded.width == 0
        || decoded.height == 0
        || decoded.pixels.len() as u64 != u64::from(decoded.width) * u64::from(decoded.height) * 3
    {
        return Err(Error::invalid("MiniMax H3 keyframe decoded to an invalid RGB image"));
    }
    Ok(decoded)
}

/// `PrepareKeyframe`: resampling only. `follower` selects the aspect-cover
/// crop; the geometry anchor (first in packed order) is stretched. A canvas
/// match passes through.
pub fn prepare_keyframe(
    decoded: &Image,
    canvas_width: i32,
    canvas_height: i32,
    follower: bool,
) -> Result<PreparedKeyframe> {
    if canvas_width < SPATIAL_RATIO
        || canvas_height < SPATIAL_RATIO
        || canvas_width % SPATIAL_RATIO != 0
        || canvas_height % SPATIAL_RATIO != 0
    {
        return Err(Error::invalid("invalid MiniMax H3 keyframe preparation request"));
    }
    let fit = if follower { KeyframeFit::CoverCrop } else { KeyframeFit::Stretch };
    let rgb = image_processor::prepare_keyframe(decoded, canvas_width, canvas_height, fit)?;
    Ok(PreparedKeyframe { rgb, width: canvas_width, height: canvas_height, latent: Vec::new() })
}

fn config_failed(reason: &str) -> Error {
    Error::runtime(format!("MiniMax H3 keyframe config failed: {reason}"))
}

/// The `f32` of a normalization entry, as Gufo's `AsDouble` and
/// `static_cast<float>` give it.
fn normalization_value(value: &Value) -> Result<f32> {
    value
        .as_number()
        .map(|number| number.value() as f32)
        .ok_or_else(|| config_failed("latent normalization contains invalid values"))
}

/// `ReadKeyframeNormalization`: `latents_mean` and `latents_std` of
/// `FL2VA/video_vae/config.json`, the constants the decoder inverts.
pub fn read_keyframe_normalization(
    inventory: &ModelInventory,
) -> Result<(KeyframeLatentNormalization, KeyframeLatentNormalization)> {
    let path = inventory.model_root().join("FL2VA/video_vae/config.json");
    let text = std::fs::read(&path)
        .map_err(|error| config_failed(&format!("cannot read {}: {error}", path.display())))?;
    let config = parse_value(&text, Limits { bytes: CONFIG_BYTES, values: usize::MAX })
        .map_err(|error| config_failed(&format!("{error:?}")))?;
    let channels = LATENT_CHANNELS as usize;
    let (Some(mean_values), Some(deviation_values)) = (
        config.get("latents_mean").and_then(Value::as_array),
        config.get("latents_std").and_then(Value::as_array),
    ) else {
        return Err(config_failed("latent normalization shape differs"));
    };
    if mean_values.len() != channels || deviation_values.len() != channels {
        return Err(config_failed("latent normalization shape differs"));
    }
    let mut mean = [0.0f32; LATENT_CHANNELS as usize];
    let mut deviation = [0.0f32; LATENT_CHANNELS as usize];
    for index in 0..channels {
        mean[index] = normalization_value(&mean_values[index])?;
        deviation[index] = normalization_value(&deviation_values[index])?;
        if !mean[index].is_finite() || !deviation[index].is_finite() || deviation[index] <= 0.0 {
            return Err(config_failed("latent normalization contains invalid values"));
        }
    }
    Ok((mean, deviation))
}

/// `EncodeKeyframeLatent`: VisualVAE encode, the posterior sample from the
/// fixed-seed stream (fresh per keyframe), F16 rounding and per-channel
/// normalization into `keyframe.latent`.
pub fn encode_keyframe_latent(
    inventory: &ModelInventory,
    keyframe: &mut PreparedKeyframe,
    cancel: CancelCheck<'_>,
    telemetry: &mut VideoVaeTelemetry,
) -> Result<()> {
    let latent_height = keyframe.height / SPATIAL_RATIO;
    let latent_width = keyframe.width / SPATIAL_RATIO;
    if keyframe.width % SPATIAL_RATIO != 0
        || keyframe.height % SPATIAL_RATIO != 0
        || latent_height < 2
        || latent_width < 2
        || keyframe.rgb.len() as u64 != keyframe.width as u64 * keyframe.height as u64 * 3
    {
        return Err(Error::invalid("MiniMax H3 keyframe canvas is not VAE-aligned"));
    }
    let (mean, deviation) = read_keyframe_normalization(inventory)?;
    let mut encoder = VideoVaeEncoder::create(inventory, cancel, telemetry)?;
    let pixels = imagenet_planes(&keyframe.rgb, keyframe.width as usize * keyframe.height as usize);
    // Gufo encodes through the overload without trace, progress or
    // telemetry: the tiles' times stay out of the caller's report.
    let mut unreported = VideoVaeTelemetry::default();
    let moments = encoder.encode_keyframe_moments(
        &pixels,
        keyframe.height,
        keyframe.width,
        cancel,
        None,
        &mut |_, _| {},
        &mut unreported,
    )?;
    let spatial = latent_height as usize * latent_width as usize;
    if moments.len() != LATENT_CHANNELS as usize * spatial * 2 {
        return Err(Error::runtime(
            "MiniMax H3 keyframe encoder returned an unexpected moment count",
        ));
    }
    keyframe.latent = posterior_latent(&moments, spatial, &mean, &deviation);
    Ok(())
}

/// The encoder's input: `rgb` (`plane` packed RGB8 pixels) as planar f32,
/// `u8 / 255` mapped to ImageNet's range.
fn imagenet_planes(rgb: &[u8], plane: usize) -> Vec<f32> {
    let mut pixels = vec![0.0f32; 3 * plane];
    for index in 0..plane {
        for channel in 0..3 {
            let scaled = f32::from(rgb[index * 3 + channel]) / 255.0;
            pixels[channel * plane + index] = (scaled - PIXEL_MEAN[channel]) / PIXEL_STD[channel];
        }
    }
    pixels
}

/// The normalized anchor of 48-channel `moments` with `spatial` positions
/// per channel.
fn posterior_latent(
    moments: &[f32],
    spatial: usize,
    mean: &KeyframeLatentNormalization,
    deviation: &KeyframeLatentNormalization,
) -> Vec<f32> {
    let latent_elements = moments.len() / 2;
    // Posterior sample (DiagonalGaussianDistribution.sample in fp32):
    // z = mean + exp(0.5 * clamp(logvar, -30, 20)) * epsilon. A fresh fixed-
    // seed stream per keyframe reproduces the reference contract that anchors
    // depend only on pixels (diffusers: Generator().manual_seed(42),
    // encoders.py:131; identical shapes draw identical epsilon, as upstream).
    let mut posterior = NormalRng::new(KEYFRAME_POSTERIOR_SEED);
    let mut latent = vec![0.0f32; latent_elements];
    for (element, value) in latent.iter_mut().enumerate() {
        let logvar = moments[latent_elements + element].clamp(-30.0, 20.0);
        let sigma = (0.5 * logvar).exp();
        // Elements run channel-major over (1, lh, lw); torch.chunk(dim=1)
        // puts mean in channels 0..23 and logvar in 24..47 of the same
        // layout, so the logvar of `element` sits exactly latent_elements
        // positions later.
        *value = moments[element] + sigma * posterior.next_normal();
    }
    // Explicit fp16 round-trip before normalization (encoders.py:132).
    for (element, value) in latent.iter_mut().enumerate() {
        let rounded = F16::from_f32(*value).to_f32();
        let channel = element / spatial;
        *value = (rounded - mean[channel]) / deviation[channel];
    }
    latent
}

/// `MixKeyframeNoise`: `t · latent + (1 - t) · augmentation` in f32 with
/// separate multiply and add roundings (no fused contraction), `t` =
/// [`crate::sampling::KEYFRAME_CONDITION_TIMESTEP`]; `augmentation` covers
/// the latent.
pub fn mix_keyframe_noise(keyframe: &PreparedKeyframe, augmentation: &[f32]) -> Result<Vec<f32>> {
    if keyframe.latent.is_empty() || augmentation.len() != keyframe.latent.len() {
        return Err(Error::invalid("invalid MiniMax H3 keyframe noise mix"));
    }
    // Reference scale_noise with the t=0.999 fp32 tensor: (1 - t) is
    // evaluated in float32 and the products keep eager float32 rounding
    // boundaries (scheduling_minimax_h3.py; before_denoise.py:958-959).
    // Contraction into FMA would shift ~1e-8 of the anchor and is amplified
    // downstream; Rust never contracts.
    let clean = KEYFRAME_CONDITION_TIMESTEP;
    let noisy = 1.0 - KEYFRAME_CONDITION_TIMESTEP;
    Ok(keyframe
        .latent
        .iter()
        .zip(augmentation)
        .map(|(&latent, &noise)| clean * latent + noisy * noise)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imagenet_planes_are_planar_and_mapped_per_channel() {
        let pixels = imagenet_planes(&[0, 128, 255, 255, 0, 64], 2);
        let expected = |value: u8, channel: usize| {
            (f32::from(value) / 255.0 - PIXEL_MEAN[channel]) / PIXEL_STD[channel]
        };
        assert_eq!(
            pixels,
            [
                expected(0, 0),
                expected(255, 0),
                expected(128, 1),
                expected(0, 1),
                expected(255, 2),
                expected(64, 2)
            ]
        );
    }

    #[test]
    fn mixing_needs_a_latent_and_covering_noise() {
        let keyframe = PreparedKeyframe { latent: vec![1.0, 2.0], ..Default::default() };
        assert!(mix_keyframe_noise(&keyframe, &[0.0]).is_err());
        assert!(mix_keyframe_noise(&PreparedKeyframe::default(), &[]).is_err());
        let mixed = mix_keyframe_noise(&keyframe, &[0.5, -0.5]).unwrap();
        let noisy = 1.0f32 - 0.999;
        assert_eq!(mixed, [0.999f32 * 1.0 + noisy * 0.5, 0.999f32 * 2.0 + noisy * -0.5]);
    }

    #[test]
    fn preparation_refuses_canvases_off_the_latent_grid() {
        let image = Image::new(1, 1, vec![0, 0, 0]).unwrap();
        assert!(prepare_keyframe(&image, 8, 32, false).is_err());
        assert!(prepare_keyframe(&image, 40, 32, true).is_err());
    }
}
