//! Images in and out (`image.cpp`): RGBA decoding, PNG encoding, Pillow's
//! RGBA Lanczos resize, request validation and the flow schedules (base and
//! Turbo).
//!
//! Decoding and encoding are core's (`gufo_core::image`, Gufo 0.38.1's
//! `core::DecodeImageRgba` and `core::EncodePngRgba`): PNG reads as libpng's
//! simplified API does with `PNG_FORMAT_RGBA` (gufo-png), JPEG and WebP
//! through core's decoders, made opaque.

use gufo_core::image::{MAX_ENCODED_IMAGE_BYTES, MAX_IMAGE_PIXELS};

use crate::host::fill_rows;
use gufo_core::text::{Error, Result};

/// Unpremultiplied RGBA8 (`Image`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Image {
    pub width: i32,
    pub height: i32,
    pub rgba: Vec<u8>,
}

/// One byte per pixel, row-major: 255 repaints the pixel, 0 keeps it
/// (`Mask`, `ext::ImageMask`); [`token_mask`] thresholds values in between.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Mask {
    pub width: i32,
    pub height: i32,
    pub values: Vec<u8>,
}

/// A LoRA adapter registered with [`crate::Model::add_lora`], selected by
/// name (`ImageLora`); the scale multiplies the adapter's own alpha/rank.
#[derive(Debug, Clone, PartialEq)]
pub struct Lora {
    pub name: String,
    pub scale: f32,
}

/// A registered adapter (`ImageLoraInfo`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoraInfo {
    /// Layout name with features, e.g. `kohya+alpha+gate_up`.
    pub format: String,
    /// Base weights the adapter patches.
    pub targets: usize,
    pub min_rank: usize,
    pub max_rank: usize,
}

/// `Request`.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub prompt: String,
    pub images: Vec<Image>,
    pub width: i32,
    pub height: i32,
    /// Zero selects the checkpoint's default (40 base, 8 Turbo); other
    /// counts the checkpoint does not support are refused.
    pub steps: i32,
    pub seed: u64,
    /// Applied in order; scale 0 entries are ignored.
    pub loras: Vec<Lora>,
    /// Classifier-free guidance: text the result should move away from, and
    /// the scale in [0, 100]. `None` selects the default ([`resolve_guidance`]);
    /// a scale of at most 1 keeps a single unguided pass.
    pub negative_prompt: String,
    pub guidance_scale: Option<f32>,
    /// Image to image: the start image and the share of the schedule that
    /// denoises it, in [0.01, 1], as Diffusers' img2img `strength` (the last
    /// `steps * strength` steps run). 1 starts from pure noise.
    pub init_image: Option<Image>,
    pub strength: f64,
    /// Inpainting: the region of `init_image` to repaint, at its size. The
    /// rest of the start image is kept, at any `strength`; at 1 the region
    /// starts from pure noise.
    pub mask: Option<Mask>,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            images: Vec::new(),
            width: 1024,
            height: 1024,
            steps: 0,
            seed: 0,
            loras: Vec::new(),
            negative_prompt: String::new(),
            guidance_scale: None,
            init_image: None,
            strength: 1.0,
            mask: None,
        }
    }
}

/// The seed of a request's initial noise (`InitialNoiseSeed`). An edit's
/// noise is bound to its ordered, resized RGBA references, so editing a
/// generated image at its own size and seed never replays the noise that
/// made it, and editing an edit draws anew; generation keeps its seed. Image
/// to image additionally binds the start image (already resized to the
/// output size), so its noise never replays the noise that generated it.
pub fn initial_noise_seed(seed: u64, images: &[Image], init_image: Option<&Image>) -> Result<u64> {
    // The C++ domains are NUL-terminated byte arrays, hashed whole.
    if let Some(init_image) = init_image {
        return hash_seed(
            b"Qwen-Image-2.1 img2img noise v1\0",
            initial_noise_seed(seed, images, None)?,
            std::slice::from_ref(init_image),
        );
    }
    if images.is_empty() {
        return Ok(seed);
    }
    hash_seed(b"Qwen-Image-2.1 edit noise v1\0", seed, images)
}

/// `HashSeed`: the low 8 bytes of SHA-256 over the domain, the seed, the
/// image count and each image's size and RGBA.
fn hash_seed(domain: &[u8], seed: u64, images: &[Image]) -> Result<u64> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(seed.to_le_bytes());
    hash.update((images.len() as u64).to_le_bytes());
    for image in images {
        check_image(image)?;
        hash.update(u64::from(image.width.unsigned_abs()).to_le_bytes());
        hash.update(u64::from(image.height.unsigned_abs()).to_le_bytes());
        hash.update(&image.rgba);
    }
    let digest = hash.finalize();
    let mut low = [0u8; 8];
    low.copy_from_slice(&digest[..8]);
    Ok(u64::from_le_bytes(low))
}

/// `CheckImage`.
fn check_image(image: &Image) -> Result<()> {
    check_rgba(image.width, image.height, &image.rgba)
}

fn check_rgba(width: i32, height: i32, rgba: &[u8]) -> Result<()> {
    let pixels = i64::from(width) * i64::from(height);
    if width <= 0
        || height <= 0
        || pixels as u64 > MAX_IMAGE_PIXELS as u64
        || rgba.len() as u64 != pixels as u64 * 4
    {
        return Err(Error::invalid("invalid RGBA image dimensions"));
    }
    Ok(())
}

/// `ValidateRequest`.
pub fn validate_request(request: &Request) -> Result<()> {
    if request.prompt.len() > 64 << 10 {
        return Err(Error::invalid("image prompt exceeds 64 KiB"));
    }
    // 4.5 MiP admits every Qwen-Image-2.1 recommended size; the largest,
    // 2400 x 1792, is 4.1 MiP (#1324).
    if request.width < 32
        || request.height < 32
        || request.width % 32 != 0
        || request.height % 32 != 0
        || request.width > 4096
        || request.height > 4096
        || i64::from(request.width) * i64::from(request.height) > 4_718_592
    {
        return Err(Error::invalid(
            "image size must be multiples of 32, at most 4096 per side and 4.5 megapixels",
        ));
    }
    if request.steps != 0 && !(2..=100).contains(&request.steps) {
        return Err(Error::invalid("image steps must be between 2 and 100"));
    }
    if request.images.len() > 10 {
        return Err(Error::invalid("Qwen-Image supports at most 10 reference images"));
    }
    let mut pixels = 0usize;
    for image in &request.images {
        check_image(image)?;
        pixels += image.width as usize * image.height as usize;
    }
    if pixels > MAX_IMAGE_PIXELS {
        return Err(Error::invalid("reference images exceed 32 megapixels combined"));
    }
    validate_loras(&request.loras)?;
    if request.negative_prompt.len() > 64 << 10 {
        return Err(Error::invalid("negative prompt exceeds 64 KiB"));
    }
    if request.guidance_scale.is_some_and(|scale| !(0.0..=100.0).contains(&scale)) {
        return Err(Error::invalid("guidance_scale must be between 0 and 100"));
    }
    if !(0.01..=1.0).contains(&request.strength) {
        return Err(Error::invalid("strength must be between 0.01 and 1"));
    }
    if request.strength < 1.0 && request.init_image.is_none() {
        return Err(Error::invalid("strength below 1 requires an input image"));
    }
    if let Some(image) = &request.init_image {
        check_image(image)?;
    }
    if let Some(mask) = &request.mask {
        let Some(init) = &request.init_image else {
            return Err(Error::invalid("mask requires a start image"));
        };
        if mask.width != init.width
            || mask.height != init.height
            || mask.values.len() != mask.width as usize * mask.height as usize
        {
            return Err(Error::invalid("mask must have the start image's size"));
        }
        token_mask(mask, request.width, request.height)?;
    }
    Ok(())
}

/// `TokenMask`: the inpainting mask on the latent token grid of a `width` x
/// `height` output, one value per 16 x 16 pixel token, row-major: 1 repaints
/// the token, 0 keeps it. The mask is resized to the output size as the
/// start image is, then a token repaints when any of its pixels is at least
/// 128 (max-pooled, so edges stay inside the repainted region). An
/// invalid-argument error when no token repaints.
pub fn token_mask(mask: &Mask, width: i32, height: i32) -> Result<Vec<f32>> {
    if width % 16 != 0 || height % 16 != 0 || width <= 0 || height <= 0 {
        return Err(Error::invalid("invalid inpainting output size"));
    }
    // Resize as the start image (Pillow Lanczos), through a gray RGBA copy.
    let mut gray =
        Image { width: mask.width, height: mask.height, rgba: vec![255; mask.values.len() * 4] };
    for (pixel, &value) in gray.rgba.as_chunks_mut::<4>().0.iter_mut().zip(&mask.values) {
        pixel[..3].fill(value);
    }
    let resized = resize_image(&gray, width, height)?;
    // A token repaints when any of its pixels is at least half selected, the
    // threshold of Diffusers' binarized mask.
    let (width, height) = (width as usize, height as usize);
    let columns = width / 16;
    let mut tokens = vec![0.0f32; columns * (height / 16)];
    let mut any = false;
    for (y, row) in resized.rgba.chunks_exact(width * 4).enumerate() {
        for (x, pixel) in row.as_chunks::<4>().0.iter().enumerate() {
            if pixel[0] >= 128 {
                tokens[y / 16 * columns + x / 16] = 1.0;
                any = true;
            }
        }
    }
    if !any {
        return Err(Error::invalid(
            "mask repaints no 16 x 16 block: resized to the output size, no mask pixel is at \
             least half selected",
        ));
    }
    Ok(tokens)
}

/// `ResolveGuidance`: true CFG (`negative + scale * (positive - negative)`,
/// Diffusers `true_cfg_scale`) runs above 1. An omitted scale is 1
/// (unguided), as the Qwen-Image-2.1 pipeline's default: a negative prompt
/// alone has no effect.
pub fn resolve_guidance(request: &Request) -> f32 {
    request.guidance_scale.unwrap_or(1.0)
}

/// The adapter selection of `ValidateRequest`: at most 16 distinct,
/// non-empty names with finite scales of magnitude at most 10.
pub fn validate_loras(loras: &[Lora]) -> Result<()> {
    if loras.len() > 16 {
        return Err(Error::invalid("image requests apply at most 16 LoRAs"));
    }
    for (i, lora) in loras.iter().enumerate() {
        if lora.name.is_empty() {
            return Err(Error::invalid("LoRA name must not be empty"));
        }
        if loras[..i].iter().any(|other| other.name == lora.name) {
            return Err(Error::invalid(format!("duplicate LoRA {}", lora.name)));
        }
        if !lora.scale.is_finite() || lora.scale.abs() > 10.0 {
            return Err(Error::invalid("LoRA scale must be finite and at most 10 in magnitude"));
        }
    }
    Ok(())
}

/// `FlowSigmas`: the dynamically shifted, terminal-stretched flow-matching
/// schedule of `steps` steps followed by 0.
pub fn flow_sigmas(steps: i32, image_tokens: i32) -> Result<Vec<f32>> {
    if !(2..=100).contains(&steps) || image_tokens < 1 {
        return Err(Error::invalid("invalid image flow schedule"));
    }
    let mu = 0.5 + f64::from(image_tokens - 256) * (0.9 - 0.5) / f64::from(8192 - 256);
    let shift = mu.exp() as f32;
    let steps = steps as usize;
    let mut sigmas = vec![0.0f32; steps + 1];
    for (i, sigma) in sigmas.iter_mut().take(steps).enumerate() {
        let t = (1.0 - i as f64 / steps as f64) as f32;
        *sigma = shift / (shift + (1.0 / t - 1.0));
    }
    let scale = (1.0 - sigmas[steps - 1]) / (1.0 - 0.02f32);
    for sigma in sigmas.iter_mut().take(steps) {
        *sigma = 1.0 - (1.0 - *sigma) / scale;
    }
    sigmas[steps] = 0.0;
    Ok(sigmas)
}

/// `StrengthTail`: image to image as Diffusers' img2img `strength`, the tail
/// of a full schedule that runs its last `steps * strength` steps (at least
/// one). Strength 1 returns the schedule unchanged.
pub fn strength_tail(mut sigmas: Vec<f32>, strength: f64) -> Result<Vec<f32>> {
    if !(strength > 0.0 && strength <= 1.0) || sigmas.is_empty() {
        return Err(Error::invalid("invalid image denoise strength"));
    }
    // Diffusers' get_timesteps, in the same double arithmetic.
    let steps = (sigmas.len() - 1) as f64;
    let start = (steps - (steps * strength).min(steps)).max(0.0) as usize;
    sigmas.drain(..start);
    Ok(sigmas)
}

/// `SamplingConfig`: base flow matching, or the qualified
/// checkpoint-supplied Turbo schedule (`sample_sigmas` of
/// `model_index.json`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingConfig {
    pub sample_sigmas: Vec<f32>,
}

impl SamplingConfig {
    pub fn is_turbo(&self) -> bool {
        !self.sample_sigmas.is_empty()
    }

    pub fn default_steps(&self) -> i32 {
        if self.is_turbo() { 8 } else { 40 }
    }

    /// `ResolveSteps`: zero selects the default; Turbo runs its eight steps
    /// only.
    pub fn resolve_steps(&self, requested: i32) -> Result<i32> {
        let steps = if requested == 0 { self.default_steps() } else { requested };
        if self.is_turbo() && steps != 8 {
            return Err(Error::invalid(
                "Qwen-Image-2.1-Turbo requires its fixed eight-step schedule",
            ));
        }
        if !(2..=100).contains(&steps) {
            return Err(Error::invalid("image steps must be between 2 and 100"));
        }
        Ok(steps)
    }

    /// `Sigmas`: the schedule of the resolved steps followed by 0.
    pub fn sigmas(&self, requested: i32, image_tokens: i32) -> Result<Vec<f32>> {
        let steps = self.resolve_steps(requested)?;
        if !self.is_turbo() {
            return flow_sigmas(steps, image_tokens);
        }
        let mut result = self.sample_sigmas.clone();
        result.push(0.0);
        Ok(result)
    }

    /// `DenoiseSigmas`: [`Self::sigmas`] truncated by [`strength_tail`], for
    /// both the flow and the fixed Turbo schedule.
    pub fn denoise_sigmas(
        &self,
        requested: i32,
        strength: f64,
        image_tokens: i32,
    ) -> Result<Vec<f32>> {
        strength_tail(self.sigmas(requested, image_tokens)?, strength)
    }
}

// ---- Decoding ----

/// `DecodeImage`: core's RGBA decoding (`core::DecodeImageRgba`): PNG as
/// libpng's simplified API reads it, anything else made opaque.
pub fn decode_image(bytes: &[u8]) -> Result<Image> {
    if bytes.len() > MAX_ENCODED_IMAGE_BYTES || bytes.len() < 8 {
        return Err(Error::invalid("invalid or oversized input image"));
    }
    let image = gufo_core::image::decode_image_rgba(bytes)?;
    Ok(Image { width: image.width as i32, height: image.height as i32, rgba: image.rgba })
}

// ---- Encoding ----

/// `EncodePng`: core's PNG encoding (`core::EncodePngRgba`): RGBA8 with an
/// sRGB chunk, adaptive filtering and fast deflate.
pub fn encode_png(image: &Image) -> Result<Vec<u8>> {
    encode_rgba_png(image.width, image.height, &image.rgba)
}

/// [`encode_png`] over borrowed RGBA8 rows.
pub fn encode_rgba_png(width: i32, height: i32, rgba: &[u8]) -> Result<Vec<u8>> {
    check_rgba(width, height, rgba)?;
    gufo_core::image::encode_png_rgba(width as u32, height as u32, rgba)
}

// ---- Resizing ----

/// One output pixel's 22-bit fixed-point Lanczos taps (`Filter`).
struct Filter {
    begin: usize,
    weights: Vec<i32>,
}

/// `LanczosFilters`: Pillow's Lanczos-3 coefficients, normalised and
/// rounded to 22 fractional bits.
fn lanczos_filters(input: usize, output: usize) -> Vec<Filter> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale * 3.0;
    let sinc = |z: f64| {
        if z == 0.0 { 1.0 } else { (z * std::f64::consts::PI).sin() / (z * std::f64::consts::PI) }
    };
    (0..output)
        .map(|dst| {
            let center = (dst as f64 + 0.5) * scale;
            let start = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let mut values = Vec::with_capacity(end.saturating_sub(start));
            let mut sum = 0.0;
            for i in start..end {
                let x = (i as f64 - center + 0.5) / filter_scale;
                let w = if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
                values.push(w);
                sum += w;
            }
            let weights = values
                .iter()
                .map(|&value| {
                    (value / sum * f64::from(1 << 22) + if value < 0.0 { -0.5 } else { 0.5 }) as i32
                })
                .collect();
            Filter { begin: start, weights }
        })
        .collect()
}

/// `ResizeImage`: Pillow's RGBA Lanczos resize in premultiplied space, with
/// each pass rounded to 8 bits as Pillow does, alpha included.
pub fn resize_image(image: &Image, width: i32, height: i32) -> Result<Image> {
    check_image(image)?;
    if width <= 0 || height <= 0 || i64::from(width) * i64::from(height) > MAX_IMAGE_PIXELS as i64 {
        return Err(Error::invalid("invalid resized image dimensions"));
    }
    if width == image.width && height == image.height {
        return Ok(image.clone());
    }
    let (in_width, in_height) = (image.width as usize, image.height as usize);
    let (out_width, out_height) = (width as usize, height as usize);
    let mut source = image.rgba.clone();
    for pixel in source.as_chunks_mut::<4>().0 {
        let alpha = i32::from(pixel[3]);
        for channel in &mut pixel[..3] {
            let v = i32::from(*channel) * alpha + 128;
            *channel = ((v + (v >> 8)) >> 8) as u8;
        }
    }
    let horizontal = lanczos_filters(in_width, out_width);
    let vertical = lanczos_filters(in_height, out_height);
    let clamp = |sum: i64| (sum >> 22).clamp(0, 255) as u8;
    // Both passes are integer sums, so rows split across threads and taps
    // accumulate in any order with the serial result.
    let mut temp = vec![0u8; out_width * in_height * 4];
    fill_rows(&mut temp, out_width * 4, |first, rows| {
        for (y, row) in rows.chunks_exact_mut(out_width * 4).enumerate() {
            let source = &source[(first + y) * in_width * 4..(first + y + 1) * in_width * 4];
            for (f, pixel) in horizontal.iter().zip(row.as_chunks_mut::<4>().0) {
                let taps = &source[f.begin * 4..(f.begin + f.weights.len()) * 4];
                let mut sum = [1i64 << 21; 4];
                for (&weight, tap) in f.weights.iter().zip(taps.as_chunks::<4>().0) {
                    for c in 0..4 {
                        sum[c] += i64::from(weight) * i64::from(tap[c]);
                    }
                }
                *pixel = sum.map(clamp);
            }
        }
    });
    let mut output = vec![0u8; out_width * out_height * 4];
    let stride = out_width * 4;
    fill_rows(&mut output, stride, |first, rows| {
        let mut sums = vec![0i64; stride];
        for (y, row) in rows.chunks_exact_mut(stride).enumerate() {
            let f = &vertical[first + y];
            sums.fill(1 << 21);
            for (k, &weight) in f.weights.iter().enumerate() {
                let line = &temp[(f.begin + k) * stride..(f.begin + k + 1) * stride];
                for (sum, &value) in sums.iter_mut().zip(line) {
                    *sum += i64::from(weight) * i64::from(value);
                }
            }
            for (out, &sum) in row.iter_mut().zip(&sums) {
                *out = clamp(sum);
            }
        }
    });
    for pixel in output.as_chunks_mut::<4>().0 {
        let alpha = u32::from(pixel[3]);
        if alpha != 0 && alpha != 255 {
            for channel in &mut pixel[..3] {
                *channel = (u32::from(*channel) * 255 / alpha).min(255) as u8;
            }
        }
    }
    Ok(Image { width, height, rgba: output })
}
