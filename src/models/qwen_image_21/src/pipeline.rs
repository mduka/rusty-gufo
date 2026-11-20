//! The generation (`hip/pipeline.cpp`): the Qwen3-VL text encoder with its
//! vision tower and DeepStack taps, the reference images' VAE latents, the
//! single-stream DiT with block-causal conditioning whose condition K/V is
//! cached after the first step, the flow-matching Euler steps (base or
//! Turbo schedule) and the VAE decoder, with LoRA adapters merged into the
//! transformer weights per request. True classifier-free guidance runs a
//! second, negative pass that shares the reference rows' K/V; image to image
//! starts from the noised latent of a start image on the tail of the
//! schedule; requests with many condition rows release the text encoder and
//! fill their condition caches chunk by chunk before the first step. Every
//! operation and host computation follows the C++ order, so the device
//! plans, allocations and results are the C++ ones.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use gufo_core::text::{Error, Result};

use crate::host::fill_rows;
use crate::image::{
    Image, Lora, LoraInfo, Request, SamplingConfig, initial_noise_seed, resize_image,
    resolve_guidance, validate_request,
};
use crate::lora::{Adapter, Term};
use crate::memory::{DeviceMemory, MemoryEvent};
use crate::random::{Mt19937_64, Normal};
use crate::runtime::{Activation, HeadKeys, MAX_CACHED_BYTES, Matrix, Norm, Observer, Runtime};
use crate::tokenizer::Tokenizer;
use crate::weights::Weights;

/// `<|image_pad|>`.
const IMAGE_PAD: u32 = 151_655;
/// The pipeline's system prompt; its tokens are dropped from the encoder
/// output.
const SYSTEM: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// `Metrics`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Metrics {
    pub prompt_ms: f64,
    pub denoise_ms: f64,
    pub vae_ms: f64,
    /// Includes `lora_ms`.
    pub total_ms: f64,
    pub resident_weight_bytes: usize,
    /// Denoising steps executed after resolving the default.
    pub steps: i32,
    /// Adapter switch, before prompt encoding.
    pub lora_ms: f64,
    /// Classifier-free guidance scale applied after resolving the default
    /// (at most 1 is unguided).
    pub guidance_scale: f32,
    /// The `event=memory_check` of a large request (Gufo's engine logs it
    /// before the condition caches fill).
    pub memory_check: Option<MemoryEvent>,
}

/// `Model::generate`'s failure.
#[derive(Debug, Clone, PartialEq)]
pub enum GenerateError {
    /// Any failure but the one below, with the kind of the C++ exception.
    Failed(Error),
    /// `InsufficientMemory` (`ext::ImageResourceError`): the request does not
    /// fit into the GPU memory free now (checked before the condition caches
    /// fill, and per step for large requests); it may fit later or with
    /// fewer inputs. The model stays usable; a server answers 503. `events`
    /// are the request's memory log lines, in order.
    InsufficientMemory {
        message: String,
        events: Vec<MemoryEvent>,
    },
}

impl GenerateError {
    pub fn message(&self) -> &str {
        match self {
            Self::Failed(error) => error.message(),
            Self::InsufficientMemory { message, .. } => message,
        }
    }
}

impl From<Error> for GenerateError {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for GenerateError {}

/// `Result`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Generation {
    pub image: Image,
    pub metrics: Metrics,
}

/// Host BF16 rounding (`Bf16` in `pipeline.cpp`), for finite values.
fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// `std::nearbyint` (ties to even) of `x` in `[0, 255]`, as a byte: adding
/// 2^23 rounds to an integer under the default rounding mode, and
/// subtracting it again is exact.
fn round_byte(x: f32) -> u8 {
    const SHIFT: f32 = 8_388_608.0;
    ((x + SHIFT) - SHIFT) as u8
}

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

/// The state of one request.
struct Context<'a, 'o> {
    rt: &'a mut Runtime,
    weights: &'a Weights,
    cancelled: Option<&'a dyn Fn() -> bool>,
    observer: Option<&'a mut (dyn Observer + 'o)>,
    /// Observation names of a second pass (`Prefixed`: the negative prompt,
    /// the start image) start with this.
    prefix: &'static str,
}

impl Context<'_, '_> {
    fn cancel(&self) -> Result<()> {
        if self.cancelled.is_some_and(|cancelled| cancelled()) {
            return Err(Error::runtime("image request cancelled"));
        }
        Ok(())
    }

    fn observe(&mut self, name: &str, matrix: &Matrix) -> Result<()> {
        let observer: Option<&mut dyn Observer> = match &mut self.observer {
            Some(observer) => Some(&mut **observer),
            None => None,
        };
        if self.prefix.is_empty() || observer.is_none() {
            return self.rt.observe(observer, name, matrix);
        }
        self.rt
            .observe(observer, &format!("{}{name}", self.prefix), matrix)
    }

    fn linear(&mut self, x: &Matrix, name: &str) -> Result<Matrix> {
        self.rt.linear(self.weights, x, name)
    }

    fn normalize(&mut self, x: &Matrix, kind: Norm, weight: &str) -> Result<Matrix> {
        self.rt
            .normalize(self.weights, x, kind, Some(weight), 1e-6, false)
    }

    /// The VAE's channel RMSNorm followed by SiLU.
    fn normalize_silu(&mut self, x: &Matrix, weight: &str) -> Result<Matrix> {
        self.rt
            .normalize(self.weights, x, Norm::Vae, Some(weight), 1e-6, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        x: &Matrix,
        height: usize,
        width: usize,
        name: &str,
        stride: usize,
        padding: i32,
        upscale: usize,
    ) -> Result<Matrix> {
        self.rt.conv(
            self.weights,
            x,
            height,
            width,
            name,
            stride,
            padding,
            upscale,
        )
    }
}

// ---- Vision ----

struct Visual {
    embedded: Matrix,
    deep: [Option<Matrix>; 3],
}

/// `VisionMerge`: 2x2 patch merger.
fn vision_merge(
    cx: &mut Context<'_, '_>,
    x: &Matrix,
    name: &str,
    postshuffle: bool,
) -> Result<Matrix> {
    let input = if postshuffle {
        x.reshape(x.rows / 4, x.cols * 4)?
    } else {
        x.clone()
    };
    let norm = cx.normalize(&input, Norm::Layer, &format!("{name}.norm"))?;
    let flat = norm.reshape(x.rows / 4, x.cols * 4)?;
    let hidden = cx.linear(&flat, &format!("{name}.linear_fc1"))?;
    let hidden = cx.rt.activate(&hidden, Activation::Gelu)?;
    cx.linear(&hidden, &format!("{name}.linear_fc2"))
}

/// `EncodeVision`: the Qwen3-VL vision tower over a 32-pixel aligned
/// image, in the trained 2x2 merge order.
fn encode_vision(cx: &mut Context<'_, '_>, image: &Image) -> Result<Visual> {
    let height = (image.height / 16) as usize;
    let width = (image.width / 16) as usize;
    if height < 2 || width < 2 || !height.is_multiple_of(2) || !width.is_multiple_of(2) {
        return Err(Error::invalid("vision input must be aligned to 32 pixels"));
    }
    const PATCH: usize = 3 * 2 * 16 * 16;
    let tokens = height * width;
    let image_width = image.width as usize;
    // The trained 2x2 merge order of the patches.
    let position = |token: usize| {
        let py = (token / 4 / (width / 2)) * 2 + (token / 2) % 2;
        let px = ((token / 4) % (width / 2)) * 2 + token % 2;
        (py, px)
    };
    let mut patches = vec![0.0f32; tokens * PATCH];
    fill_rows(&mut patches, PATCH, |first, rows| {
        for (index, patch) in rows.as_chunks_mut::<PATCH>().0.iter_mut().enumerate() {
            let (py, px) = position(first + index);
            for c in 0..3 {
                for t in 0..2 {
                    for y in 0..16 {
                        for x in 0..16 {
                            let pixel = ((py * 16 + y) * image_width + px * 16 + x) * 4;
                            let alpha = i32::from(image.rgba[pixel + 3]);
                            // PIL's paste over white: DIV255 with integer rounding.
                            let product = i32::from(image.rgba[pixel + c]) * alpha
                                + 255 * (255 - alpha)
                                + 128;
                            let color = (product + (product >> 8)) >> 8;
                            patch[((c * 2 + t) * 16 + y) * 16 + x] =
                                (color as f32 / 255.0 - 0.5) / 0.5;
                        }
                    }
                }
            }
        }
    });
    // `std::pow` depends on the pair only: computed once per pair, the
    // same values as per cell.
    let divisors: [f32; 18] = std::array::from_fn(|pair| 10000.0f32.powf(pair as f32 / 18.0));
    let mut frequencies = vec![0.0f32; tokens * 72];
    fill_rows(&mut frequencies, 72, |first, rows| {
        for (index, row) in rows.as_chunks_mut::<72>().0.iter_mut().enumerate() {
            let (py, px) = position(first + index);
            for pair in 0..36 {
                let position = if pair < 18 { py } else { px };
                let angle = position as f32 / divisors[pair % 18];
                row[pair * 2] = angle.cos();
                row[pair * 2 + 1] = angle.sin();
            }
        }
    });
    // Temporaries of a C++ full expression die at its end: each block
    // below frees them before the next statement allocates, so the pool
    // holds the C++ tensors at every allocation.
    let prefix = "text_encoder.model.visual.";
    let mut x = {
        let uploaded = cx.rt.upload(&patches, tokens, PATCH)?;
        cx.linear(&uploaded, &format!("{prefix}patch_embed.proj"))?
    };
    x = cx.rt.vision_position(cx.weights, &x, height, width)?;
    cx.observe("vision.embedding", &x)?;
    let rope = cx.rt.upload_float(&frequencies, tokens, 72)?;
    let mut deep: [Option<Matrix>; 3] = [None, None, None];
    for layer in 0..27 {
        cx.cancel()?;
        let p = format!("{prefix}blocks.{layer}");
        let norm = cx.normalize(&x, Norm::Layer, &format!("{p}.norm1"))?;
        let qkv = cx.linear(&norm, &format!("{p}.attn.qkv"))?;
        let q = {
            let columns = cx.rt.columns(&qkv, 0, 1152)?;
            cx.rt.rope(&columns, 16, 72, &rope, 1)?
        };
        let k = {
            let columns = cx.rt.columns(&qkv, 1152, 1152)?;
            cx.rt.rope(&columns, 16, 72, &rope, 1)?
        };
        let v = cx.rt.columns(&qkv, 2304, 1152)?;
        {
            let attention = cx.rt.attention(&q, &k, &v, 16, 16, 72, &[])?;
            let projected = cx.linear(&attention, &format!("{p}.attn.proj"))?;
            x = cx.rt.add(&x, &projected)?;
        }
        {
            let norm = cx.normalize(&x, Norm::Layer, &format!("{p}.norm2"))?;
            let hidden = cx.linear(&norm, &format!("{p}.mlp.linear_fc1"))?;
            let activated = cx.rt.activate(&hidden, Activation::GeluTanh)?;
            let mlp = cx.linear(&activated, &format!("{p}.mlp.linear_fc2"))?;
            x = cx.rt.add(&x, &mlp)?;
        }
        cx.observe(&format!("vision.block.{layer}"), &x)?;
        if layer == 8 || layer == 16 || layer == 24 {
            let index = layer / 8 - 1;
            deep[index] = Some(vision_merge(
                cx,
                &x,
                &format!("{prefix}deepstack_merger_list.{index}"),
                true,
            )?);
        }
    }
    let embedded = vision_merge(cx, &x, &format!("{prefix}merger"), false)?;
    cx.observe("vision.output", &embedded)?;
    Ok(Visual { embedded, deep })
}

// ---- Prompt ----

struct EncodedPrompt {
    hidden: Matrix,
    ids: Vec<u32>,
    images: Vec<Image>,
    drop: usize,
}

/// `EncodePrompt`: the chat prompt with one image placeholder per
/// reference, through the text encoder; the hidden states before the final
/// norm, without the system prompt.
fn encode_prompt(
    cx: &mut Context<'_, '_>,
    tokenizer: &Tokenizer,
    request: &Request,
) -> Result<EncodedPrompt> {
    let mut images = Vec::with_capacity(request.images.len());
    let mut text = String::from(SYSTEM);
    text.push_str("<|im_start|>user\n");
    for (i, image) in request.images.iter().enumerate() {
        if i > 0 {
            text.push(' ');
        }
        text.push_str(&format!(
            "<image{}><|vision_start|><|image_pad|><|vision_end|>",
            i + 1
        ));
        let ratio = f64::from(image.width) / f64::from(image.height);
        let width = (1024.0 * 1024.0 * ratio).sqrt();
        let height = width / ratio;
        let rw = (width / 32.0).round_ties_even() as i32 * 32;
        let rh = (height / 32.0).round_ties_even() as i32 * 32;
        if !(32..=8192).contains(&rw) || !(32..=8192).contains(&rh) {
            return Err(Error::invalid(
                "reference image aspect ratio exceeds limits",
            ));
        }
        images.push(resize_image(image, rw, rh)?);
    }
    text.push_str(if request.prompt.is_empty() {
        " "
    } else {
        &request.prompt
    });
    text.push_str("<|im_end|>\n<|im_start|>assistant\n");
    let raw_ids = tokenizer.encode(&text);
    let mut ids = Vec::with_capacity(raw_ids.len());
    let mut image_positions = Vec::new();
    let mut positions: Vec<[i32; 3]> = Vec::new();
    let mut visuals = Vec::new();
    let mut image_index = 0;
    let mut position = 0i32;
    for id in raw_ids {
        if id != IMAGE_PAD {
            ids.push(id);
            positions.push([position; 3]);
            position += 1;
            continue;
        }
        let image = images
            .get(image_index)
            .ok_or_else(|| Error::invalid("prompt contains an unmatched image token"))?;
        image_index += 1;
        let (h, w) = (image.height / 32, image.width / 32);
        for y in 0..h {
            for x in 0..w {
                image_positions.push(ids.len());
                ids.push(IMAGE_PAD);
                positions.push([position, position + y, position + x]);
            }
        }
        position += h.max(w);
        visuals.push(encode_vision(cx, image)?);
    }
    if image_index != images.len() {
        return Err(Error::logic("image prompt layout mismatch"));
    }
    if ids.len() > 16384 {
        return Err(Error::invalid("image prompt exceeds 16384 encoder tokens"));
    }
    let drop = tokenizer.encode(SYSTEM).len();
    let prefix = "text_encoder.model.language_model.";
    let mut x = {
        let table = cx
            .rt
            .weight(cx.weights, &format!("{prefix}embed_tokens.weight"))?;
        cx.rt.embed(&table, &ids)?
    };
    let mut deep: Vec<Matrix> = Vec::new();
    if !visuals.is_empty() {
        let embeds: Vec<&Matrix> = visuals.iter().map(|v| &v.embedded).collect();
        {
            let values = cx.rt.concat(&embeds)?;
            x = cx.rt.replace_rows(&x, &values, &image_positions, false)?;
        }
        for i in 0..3 {
            let embeds = visuals
                .iter()
                .map(|v| {
                    v.deep[i]
                        .as_ref()
                        .ok_or_else(|| Error::logic("missing DeepStack tap"))
                })
                .collect::<Result<Vec<_>>>()?;
            deep.push(cx.rt.concat(&embeds)?);
        }
    }
    let rows = ids.len();
    let divisors: [f32; 64] = std::array::from_fn(|pair| 5_000_000.0f32.powf(pair as f32 / 64.0));
    let mut frequencies = vec![0.0f32; rows * 128];
    fill_rows(&mut frequencies, 128, |first, table| {
        for (row, position) in table
            .as_chunks_mut::<128>()
            .0
            .iter_mut()
            .zip(&positions[first..])
        {
            for pair in 0..64 {
                let axis = if pair < 60 { pair % 3 } else { 0 };
                let angle = position[axis] as f32 / divisors[pair];
                row[pair * 2] = angle.cos();
                row[pair * 2 + 1] = angle.sin();
            }
        }
    });
    let rope = cx.rt.upload_float(&frequencies, x.rows, 128)?;
    let limits: Vec<i32> = (1..=x.rows as i32).collect();
    cx.observe("text.embedding", &x)?;
    for layer in 0..36 {
        cx.cancel()?;
        let p = format!("{prefix}layers.{layer}");
        let norm = cx.normalize(&x, Norm::Rms, &format!("{p}.input_layernorm"))?;
        let rows = x.rows;
        let q = {
            let projected = cx.linear(&norm, &format!("{p}.self_attn.q_proj"))?;
            let normed = cx.normalize(
                &projected.reshape(rows * 32, 128)?,
                Norm::Rms,
                &format!("{p}.self_attn.q_norm"),
            )?;
            cx.rt
                .rope(&normed.reshape(rows, 4096)?, 32, 128, &rope, 2)?
        };
        let k = {
            let projected = cx.linear(&norm, &format!("{p}.self_attn.k_proj"))?;
            let normed = cx.normalize(
                &projected.reshape(rows * 8, 128)?,
                Norm::Rms,
                &format!("{p}.self_attn.k_norm"),
            )?;
            cx.rt.rope(&normed.reshape(rows, 1024)?, 8, 128, &rope, 2)?
        };
        let v = cx.linear(&norm, &format!("{p}.self_attn.v_proj"))?;
        {
            let attention = cx.rt.attention(&q, &k, &v, 32, 8, 128, &limits)?;
            let projected = cx.linear(&attention, &format!("{p}.self_attn.o_proj"))?;
            x = cx.rt.add(&x, &projected)?;
        }
        let norm2 = cx.normalize(&x, Norm::Rms, &format!("{p}.post_attention_layernorm"))?;
        {
            // GCC evaluates the C++ call's arguments right to left.
            let up = cx.linear(&norm2, &format!("{p}.mlp.up_proj"))?;
            let gate = cx.linear(&norm2, &format!("{p}.mlp.gate_proj"))?;
            let hidden = cx.rt.swiglu(&gate, &up)?;
            let mlp = cx.linear(&hidden, &format!("{p}.mlp.down_proj"))?;
            x = cx.rt.add(&x, &mlp)?;
        }
        // The DeepStack taps (three, with reference images) join the
        // first layers.
        if let Some(tap) = deep.get(layer) {
            x = cx.rt.replace_rows(&x, tap, &image_positions, true)?;
        }
        cx.observe(&format!("text.block.{layer}"), &x)?;
    }
    // The diffusion checkpoint expects pre-final-norm hidden states.
    let hidden = x.slice(drop, x.rows - drop)?;
    cx.observe("text.output", &hidden)?;
    Ok(EncodedPrompt {
        hidden,
        ids,
        images,
        drop,
    })
}

// ---- VAE ----

/// `VaeResidual`.
fn vae_residual(
    cx: &mut Context<'_, '_>,
    x: &Matrix,
    height: usize,
    width: usize,
    name: &str,
) -> Result<Matrix> {
    let shortcut = if cx.weights.contains(&format!("{name}.conv_shortcut.weight")) {
        cx.conv(x, height, width, &format!("{name}.conv_shortcut"), 1, 0, 1)?
    } else {
        x.clone()
    };
    let mut h = {
        let norm = cx.normalize_silu(x, &format!("{name}.norm1"))?;
        cx.conv(&norm, height, width, &format!("{name}.conv1"), 1, 1, 1)?
    };
    {
        let norm = cx.normalize_silu(&h, &format!("{name}.norm2"))?;
        h = cx.conv(&norm, height, width, &format!("{name}.conv2"), 1, 1, 1)?;
    }
    cx.rt.add(&h, &shortcut)
}

/// `VaeMid`: residual, single-head spatial attention, residual.
fn vae_mid(
    cx: &mut Context<'_, '_>,
    x: &Matrix,
    height: usize,
    width: usize,
    p: &str,
) -> Result<Matrix> {
    let mut h = vae_residual(cx, x, height, width, &format!("{p}.resnets.0"))?;
    let channels = h.cols;
    let qkv = {
        let norm = cx.rt.normalize(
            cx.weights,
            &h,
            Norm::Vae,
            Some(&format!("{p}.attentions.0.norm")),
            1e-6,
            false,
        )?;
        cx.conv(
            &norm,
            height,
            width,
            &format!("{p}.attentions.0.to_qkv"),
            1,
            0,
            1,
        )?
    };
    let attention = {
        // GCC evaluates the C++ call's arguments right to left.
        let v = cx.rt.columns(&qkv, channels * 2, channels)?;
        let k = cx.rt.columns(&qkv, channels, channels)?;
        let q = cx.rt.columns(&qkv, 0, channels)?;
        cx.rt.attention(&q, &k, &v, 1, 1, channels, &[])?
    };
    {
        let projected = cx.conv(
            &attention,
            height,
            width,
            &format!("{p}.attentions.0.proj"),
            1,
            0,
            1,
        )?;
        h = cx.rt.add(&h, &projected)?;
    }
    vae_residual(cx, &h, height, width, &format!("{p}.resnets.1"))
}

/// `VaeConstants`.
fn vae_constants(weights: &Weights, key: &str) -> Vec<f32> {
    weights
        .vae_config()
        .find(key)
        .map(|values| {
            values
                .items()
                .iter()
                .map(|v| v.as_double(0.0) as f32)
                .collect()
        })
        .unwrap_or_default()
}

/// `EncodeVae`: a reference image's normalised posterior mean.
fn encode_vae(cx: &mut Context<'_, '_>, image: &Image) -> Result<Matrix> {
    let input: Vec<f32> = image
        .rgba
        .iter()
        .map(|&v| f32::from(v) / 255.0 * 2.0 - 1.0)
        .collect();
    let (mut height, mut width) = (image.height as usize, image.width as usize);
    let mut x = {
        let uploaded = cx.rt.upload(&input, height * width, 4)?;
        cx.conv(&uploaded, height, width, "vae.encoder.conv_in", 1, 1, 1)?
    };
    cx.observe("vae.encoder.input", &x)?;
    const CHANNELS: [usize; 5] = [96, 192, 384, 768, 768];
    for (block, &channels) in CHANNELS.iter().enumerate() {
        cx.cancel()?;
        let p = format!("vae.encoder.down_blocks.{block}");
        let temporal = if block > 0 && block < 4 { 2 } else { 1 };
        let spatial = if block < 4 { 2 } else { 1 };
        let skip = cx
            .rt
            .down_shortcut(&x, height, width, channels, temporal, spatial)?;
        for layer in 0..2 {
            x = vae_residual(cx, &x, height, width, &format!("{p}.resnets.{layer}"))?;
        }
        if block < 4 {
            // ZeroPad2d((0, 1, 0, 1)) and a valid stride-2 convolution: the
            // output is exactly half the size.
            x = cx.conv(
                &x,
                height,
                width,
                &format!("{p}.downsampler.resample.1"),
                2,
                -1,
                1,
            )?;
            height /= 2;
            width /= 2;
        }
        x = cx.rt.add(&x, &skip)?;
        cx.observe(&format!("vae.encoder.block.{block}"), &x)?;
    }
    x = vae_mid(cx, &x, height, width, "vae.encoder.mid_block")?;
    {
        let norm = cx.normalize_silu(&x, "vae.encoder.norm_out")?;
        x = cx.conv(&norm, height, width, "vae.encoder.conv_out", 1, 1, 1)?;
    }
    x = cx.conv(&x, height, width, "vae.quant_conv", 1, 0, 1)?;
    x = cx.rt.columns(&x, 0, 64)?;
    let mean = vae_constants(cx.weights, "latents_mean");
    let deviation = vae_constants(cx.weights, "latents_std");
    x = cx.rt.latent_scale(&x, &mean, &deviation, true)?;
    cx.observe("vae.encoded", &x)?;
    Ok(x)
}

/// `DecodeVae`: latents to RGBA8, rounded as Diffusers does in BF16.
fn decode_vae(
    cx: &mut Context<'_, '_>,
    latent: &Matrix,
    mut height: usize,
    mut width: usize,
) -> Result<Image> {
    let mean = vae_constants(cx.weights, "latents_mean");
    let deviation = vae_constants(cx.weights, "latents_std");
    let mut x = cx.rt.latent_scale(latent, &mean, &deviation, false)?;
    x = cx.conv(&x, height, width, "vae.post_quant_conv", 1, 0, 1)?;
    x = cx.conv(&x, height, width, "vae.decoder.conv_in", 1, 1, 1)?;
    x = vae_mid(cx, &x, height, width, "vae.decoder.mid_block")?;
    cx.observe("vae.decoder.mid", &x)?;
    const CHANNELS: [usize; 5] = [1152, 1152, 576, 288, 144];
    for (block, &channels) in CHANNELS.iter().enumerate() {
        cx.cancel()?;
        let p = format!("vae.decoder.up_blocks.{block}");
        let skip = if block < 4 {
            Some(
                cx.rt
                    .up_shortcut(&x, height, width, channels, if block < 3 { 2 } else { 1 })?,
            )
        } else {
            None
        };
        for layer in 0..3 {
            x = vae_residual(cx, &x, height, width, &format!("{p}.resnets.{layer}"))?;
        }
        if let Some(skip) = skip {
            // The first and only image frame skips all temporal convolutions.
            x = cx.conv(
                &x,
                height,
                width,
                &format!("{p}.upsampler.resample.1"),
                1,
                1,
                2,
            )?;
            height *= 2;
            width *= 2;
            x = cx.rt.add(&x, &skip)?;
        }
        cx.observe(&format!("vae.decoder.block.{block}"), &x)?;
    }
    {
        let norm = cx.normalize_silu(&x, "vae.decoder.norm_out")?;
        x = cx.conv(&norm, height, width, "vae.decoder.conv_out", 1, 1, 1)?;
    }
    cx.observe("vae.decoded", &x)?;
    if x.cols != 4 {
        return Err(Error::runtime("expected RGBA VAE output"));
    }
    let pixels = cx.rt.download(&x)?;
    if !pixels.iter().all(|pixel| pixel.is_finite()) {
        return Err(Error::runtime("nonfinite image output"));
    }
    // Diffusers divides and adds in the VAE dtype before FP32. A branch-free
    // loop the compiler vectorises: `round_ties_even` would call libm per
    // pixel on baseline x86-64.
    let rgba = pixels
        .iter()
        .map(|&pixel| {
            let v = bf16(bf16(pixel.clamp(-1.0, 1.0) / 2.0) + 0.5);
            round_byte(v * 255.0)
        })
        .collect();
    Ok(Image {
        width: width as i32,
        height: height as i32,
        rgba,
    })
}

// ---- Diffusion ----

struct DiffusionContext {
    prefix: Matrix,
    rope: Matrix,
    limits: Vec<i32>,
    keys: Vec<Option<Matrix>>,
    values: Vec<Option<Matrix>>,
    /// Leading condition rows taken from a base context's caches instead of
    /// `prefix`. Block-causal rows never see later tokens, so a prefix that
    /// is identical in both prompts (the reference images before the prompt
    /// text) has identical K/V for the negative pass. `rope` and `limits`
    /// cover only the own rows; limits count keys in the full sequence. The
    /// base is passed to [`prefill`] and [`denoise`] alongside.
    shared_rows: usize,
    /// [`prefill`] already filled keys/values (head-major); every step then
    /// runs target rows.
    prefilled: bool,
}

/// `SharedConditionTokens`: the leading encoder tokens shared by two
/// prompts with the same references, ending after the last shared reference
/// image; 0 without one. The remaining tail is never empty.
fn shared_condition_tokens(a: &EncodedPrompt, b: &EncodedPrompt) -> usize {
    let length = (a.ids.len() - a.drop).min(b.ids.len() - b.drop);
    let mut common = 0;
    while common + 1 < length && a.ids[a.drop + common] == b.ids[b.drop + common] {
        common += 1;
    }
    let mut shared = 0;
    for i in 0..common {
        if a.ids[a.drop + i] == IMAGE_PAD && (i + 1 == common || a.ids[a.drop + i + 1] != IMAGE_PAD)
        {
            shared = i + 1;
        }
    }
    shared
}

/// `PrepareDiffusion`: the condition rows (projected text and reference
/// latents), the 3-axis rotary table of every row and the block-causal key
/// limits. With `shared_tokens`, the leading encoder tokens come from
/// `base`'s caches: their rows are neither encoded nor kept here.
fn prepare_diffusion(
    cx: &mut Context<'_, '_>,
    prompt: &EncodedPrompt,
    height: usize,
    width: usize,
    base: Option<&DiffusionContext>,
    shared_tokens: usize,
) -> Result<DiffusionContext> {
    let text = {
        let norm = cx.rt.normalize(
            cx.weights,
            &prompt.hidden,
            Norm::ZeroRms,
            Some("transformer.txt_in.text_norm"),
            1e-6,
            false,
        )?;
        let projected = cx.linear(&norm, "transformer.txt_in.in_layer")?;
        let activated = cx.rt.activate(&projected, Activation::GeluTanh)?;
        cx.linear(&activated, "transformer.txt_in.out_layer")?
    };
    let mut parts = Vec::new();
    let mut positions: Vec<[i32; 3]> = Vec::new();
    let mut limits = Vec::new();
    let mut position = 0i32;
    let mut cursor = 0;
    let mut image_index = 0;
    let mut shared_rows = 0;
    let length = text.rows;
    while cursor < length {
        if cursor == shared_tokens {
            shared_rows = positions.len();
        }
        let shared = cursor < shared_tokens;
        if prompt.ids[prompt.drop + cursor] == IMAGE_PAD {
            let image = prompt
                .images
                .get(image_index)
                .ok_or_else(|| Error::logic("image prompt layout mismatch"))?;
            image_index += 1;
            let slots = (image.height / 32) as usize * (image.width / 32) as usize;
            let (h, w) = (image.height / 16, image.width / 16);
            if shared && cursor + slots > shared_tokens {
                return Err(Error::logic("shared condition ends inside an image"));
            }
            if !shared {
                let latent = encode_vae(cx, image)?;
                let projected = cx.linear(&latent, "transformer.img_in")?;
                parts.push(projected);
            }
            let end = (positions.len() + (h * w) as usize) as i32;
            for y in 0..h {
                for x in 0..w {
                    positions.push([position, y - (h - h / 2), x - (w - w / 2)]);
                    limits.push(end);
                }
            }
            position += h.max(w);
            cursor += slots;
        } else {
            let start = cursor;
            let stop = if shared { shared_tokens } else { length };
            while cursor < stop && prompt.ids[prompt.drop + cursor] != IMAGE_PAD {
                positions.push([position; 3]);
                limits.push(positions.len() as i32);
                position += 1;
                cursor += 1;
            }
            if !shared {
                parts.push(text.slice(start, cursor - start)?);
            }
        }
    }
    if shared_tokens > 0
        && (shared_tokens >= length || base.is_none_or(|base| shared_rows > base.prefix.rows))
    {
        return Err(Error::logic("invalid shared condition prefix"));
    }
    let prefix = cx.rt.concat(&parts.iter().collect::<Vec<_>>())?;
    let (h, w) = (height as i32, width as i32);
    let end = (positions.len() + height * width) as i32;
    for y in 0..h {
        for x in 0..w {
            positions.push([position, y - (h - h / 2), x - (w - w / 2)]);
            limits.push(end);
        }
    }
    positions.drain(..shared_rows);
    limits.drain(..shared_rows);
    let axis = |pair: usize| {
        if pair < 8 {
            0
        } else if pair < 36 {
            1
        } else {
            2
        }
    };
    // `std::pow` depends on the pair only.
    let divisors: [f32; 64] = std::array::from_fn(|pair| {
        let first = [0, 8, 36][axis(pair)];
        let count = if axis(pair) == 0 { 8 } else { 28 };
        10000.0f32.powf((pair - first) as f32 / count as f32)
    });
    let mut rope = vec![0.0f32; positions.len() * 128];
    fill_rows(&mut rope, 128, |first, table| {
        for (row, position) in table
            .as_chunks_mut::<128>()
            .0
            .iter_mut()
            .zip(&positions[first..])
        {
            for pair in 0..64 {
                let angle = position[axis(pair)] as f32 / divisors[pair];
                row[pair * 2] = angle.cos();
                row[pair * 2 + 1] = angle.sin();
            }
        }
    });
    let rope = cx.rt.upload_float(&rope, positions.len(), 128)?;
    Ok(DiffusionContext {
        prefix,
        rope,
        limits,
        keys: vec![None; 32],
        values: vec![None; 32],
        shared_rows,
        prefilled: false,
    })
}

/// `ConditionRows`: the DiT condition rows of a prompt, text tokens plus 4
/// rows per image token.
fn condition_rows(prompt: &EncodedPrompt) -> usize {
    let mut rows = prompt.ids.len() - prompt.drop;
    for image in &prompt.images {
        rows += 3 * (image.height / 32) as usize * (image.width / 32) as usize;
    }
    rows
}

/// About one 1 MP reference (`kReleaseEncoderRows`): 0-1 references keep
/// every weight resident.
const RELEASE_ENCODER_ROWS: usize = 6144;
/// `kMinimumFreeBytes`: a large request's steps stop below this.
const MINIMUM_FREE_BYTES: u64 = 512 << 20;
/// `kLargeRequestCacheBytes`: the pool bound while a large request runs.
const LARGE_REQUEST_CACHE_BYTES: usize = 2 << 30;

/// `RowsOf`: the DiT rows of encoder tokens `begin..end`, 4 per image token
/// and 1 otherwise.
fn rows_of(prompt: &EncodedPrompt, begin: usize, end: usize) -> usize {
    prompt.ids[prompt.drop + begin..prompt.drop + end]
        .iter()
        .map(|&id| if id == IMAGE_PAD { 4 } else { 1 })
        .sum()
}

/// `LargeRequestBytes`: the GPU memory a large request still needs after
/// the text encoder left: missing DiT/VAE weights, both condition caches,
/// the larger of the prefill and per-step working sets, the bounded pool
/// cache and a margin.
fn large_request_bytes(
    rt: &Runtime,
    weights: &Weights,
    prompt: &EncodedPrompt,
    negative: Option<&EncodedPrompt>,
    target_rows: usize,
) -> u64 {
    const CACHE_ROW: u64 = 32 * 2 * 4096 * 2;
    // Activations of one row through a DiT block (about 19 row-sized
    // 4096-wide BF16 tensors including the 12288-wide MLP).
    const WORK_ROW: u64 = 19 * 4096 * 2;
    let rows = condition_rows(prompt) as u64;
    let mut cache = rows;
    if let Some(negative) = negative {
        let shared = shared_condition_tokens(prompt, negative);
        cache += rows_of(negative, shared, negative.ids.len() - negative.drop) as u64;
    }
    let prefill = 3 * rows * 4096 * 2 + 4096 * WORK_ROW;
    let step = target_rows as u64 * WORK_ROW;
    (rt.missing_bytes(weights, "transformer.") + rt.missing_bytes(weights, "vae.")) as u64
        + cache * CACHE_ROW
        + prefill.max(step)
        + (2 << 30)
        + (1 << 30)
}

/// The timestep embedding of `sigma` (both modulation rows), as the first
/// operations of every DiT pass.
fn time_embedding(cx: &mut Context<'_, '_>, sigma: f32) -> Result<Matrix> {
    let timestep = bf16(bf16(sigma * 1000.0) / 1000.0);
    // `std::log(10000.0F)` is folded at compile time in C++: the correctly
    // rounded value.
    let log_period = 10000.0f64.ln() as f32;
    let mut time = vec![0.0f32; 512];
    for row in 0..2 {
        for i in 0..128 {
            let angle = if row == 0 { timestep * 1000.0 } else { 0.0 }
                * (-log_period * i as f32 / 128.0).exp();
            time[row * 256 + i] = angle.cos();
            time[row * 256 + 128 + i] = angle.sin();
        }
    }
    let uploaded = cx.rt.upload(&time, 2, 256)?;
    let projected = cx.linear(
        &uploaded,
        "transformer.time_text_embed.timestep_embedder.linear_1",
    )?;
    let activated = cx.rt.activate(&projected, Activation::Silu)?;
    cx.linear(
        &activated,
        "transformer.time_text_embed.timestep_embedder.linear_2",
    )
}

/// `Prefill`: the condition K/V caches before the first step, without the
/// target rows. Block-causal condition rows never attend to the target and
/// use the timestep-zero modulation, so this matches the joint first step;
/// 4096-row chunks bound the temporaries of multi-reference prompts (a
/// joint first step over 38k rows holds about 6 GB). Cached blocks of the
/// growing key spans are returned after every layer.
fn prefill(
    cx: &mut Context<'_, '_>,
    context: &mut DiffusionContext,
    base: Option<&DiffusionContext>,
    sigma: f32,
) -> Result<()> {
    const CHUNK: usize = 4096;
    let rows = context.prefix.rows;
    let mut chunks: Vec<(usize, usize)> = (0..rows)
        .step_by(CHUNK)
        .map(|start| (start, CHUNK.min(rows - start)))
        .collect();
    // The fused attention kernel needs at least 128 query rows.
    if chunks.len() > 1 && chunks[chunks.len() - 1].1 < 128 {
        let (_, last) = chunks.pop().unwrap_or_default();
        let count = chunks.len();
        chunks[count - 1].1 += last;
    }
    let shared = context.shared_rows;
    let base = base.filter(|_| shared > 0);
    if rows < 1 || (shared > 0 && !base.is_some_and(|base| base.prefilled)) {
        return Err(Error::logic("invalid condition prefill"));
    }
    let temb = time_embedding(cx, sigma)?;
    let factors = {
        let activated = cx.rt.activate(&temb, Activation::Silu)?;
        let modulation = cx.linear(&activated, "transformer.modulation.1")?;
        cx.rt.modulation_factors(&modulation, true)?
    };
    let missing = || Error::logic("missing condition K/V");
    let mut x = cx.rt.concat(&[&context.prefix])?;
    for layer in 0..32 {
        cx.cancel()?;
        let p = format!("transformer.transformer_blocks.{layer}");
        // Image rows attend to their whole image block, which can extend
        // past a chunk: first project every chunk, then attend.
        let mut queries = cx.rt.new_matrix(rows, 4096)?;
        let mut keys = cx.rt.new_matrix(rows, 4096)?;
        let mut values = cx.rt.new_matrix(rows, 4096)?;
        for &(start, count) in &chunks {
            let rope = context.rope.slice(start, count)?;
            // Every row is a condition row: modulation part with timestep
            // zero.
            let norm = cx
                .rt
                .normalize_modulate(&x.slice(start, count)?, &factors, 0, count)?;
            let q = {
                let projected = cx.linear(&norm, &format!("{p}.attn.to_q"))?;
                cx.rt.normalize_rope(
                    cx.weights,
                    &projected,
                    &format!("{p}.attn.norm_q"),
                    32,
                    &rope,
                )?
            };
            cx.rt.copy_rows(&mut queries, start, &q)?;
            let k = {
                let projected = cx.linear(&norm, &format!("{p}.attn.to_k"))?;
                cx.rt.normalize_rope(
                    cx.weights,
                    &projected,
                    &format!("{p}.attn.norm_k"),
                    32,
                    &rope,
                )?
            };
            cx.rt.copy_rows(&mut keys, start, &k)?;
            let v = cx.linear(&norm, &format!("{p}.attn.to_v"))?;
            cx.rt.copy_rows(&mut values, start, &v)?;
        }
        // The caches stay in the attention kernel's head-major layout, so
        // later steps read them in place (no per-step concatenation or
        // reordering).
        let head_keys = cx.rt.head_layout(&keys)?;
        let head_values = cx.rt.head_layout(&values)?;
        drop(keys);
        drop(values);
        // The last layer's condition outputs are never read.
        let attended: &[(usize, usize)] = if layer == 31 { &[] } else { &chunks };
        for &(start, count) in attended {
            let limits = &context.limits[start..start + count];
            let span = limits.iter().copied().max().unwrap_or(0) as usize - shared;
            let mut segments = Vec::with_capacity(2);
            if let Some(base) = base {
                segments.push(HeadKeys {
                    keys: base.keys[layer].as_ref().ok_or_else(missing)?,
                    values: base.values[layer].as_ref().ok_or_else(missing)?,
                    rows: shared,
                });
            }
            segments.push(HeadKeys {
                keys: &head_keys,
                values: &head_values,
                rows: span,
            });
            let attention = {
                let attended =
                    cx.rt
                        .segmented_attention(&queries.slice(start, count)?, &segments, limits)?;
                cx.linear(&attended, &format!("{p}.attn.to_out.0"))?
            };
            let out = {
                let chunk = x.slice(start, count)?;
                let out = cx
                    .rt
                    .modulate(&attention, &factors, 1, count, Some(&chunk))?;
                let norm2 = cx.rt.normalize_modulate(&out, &factors, 2, count)?;
                let mlp = {
                    let gated = cx.rt.gated_linear(
                        cx.weights,
                        &norm2,
                        &format!("{p}.img_mlp.gate_layer"),
                        &format!("{p}.img_mlp.proj"),
                    )?;
                    cx.linear(&gated, &format!("{p}.img_mlp.out"))?
                };
                cx.rt.modulate(&mlp, &factors, 3, count, Some(&out))?
            };
            cx.rt.copy_rows(&mut x, start, &out)?;
        }
        context.keys[layer] = Some(head_keys);
        context.values[layer] = Some(head_values);
        cx.rt.trim()?;
    }
    context.prefilled = true;
    Ok(())
}

/// `Denoise`: one DiT velocity. The first step runs the condition rows too
/// and keeps their K/V; later steps attend to the cached rows. A prefilled
/// context runs target rows only. `base` holds the rows a context shares.
fn denoise(
    cx: &mut Context<'_, '_>,
    context: &mut DiffusionContext,
    base: Option<&DiffusionContext>,
    latent: &Matrix,
    sigma: f32,
    step: usize,
) -> Result<Matrix> {
    let shared = context.shared_rows;
    let base = match base {
        Some(base) if shared > 0 => Some(base),
        None if shared > 0 => return Err(Error::logic("missing shared condition rows")),
        _ => None,
    };
    let prefix = if step == 0 && !context.prefilled {
        context.prefix.rows
    } else {
        0
    };
    let mut x = cx.linear(latent, "transformer.img_in")?;
    if prefix > 0 {
        x = cx.rt.concat(&[&context.prefix, &x])?;
    }
    let rope = if prefix > 0 {
        context.rope.clone()
    } else {
        context.rope.slice(context.prefix.rows, latent.rows)?
    };
    let temb = time_embedding(cx, sigma)?;
    let activated = cx.rt.activate(&temb, Activation::Silu)?;
    let modulation = cx.linear(&activated, "transformer.modulation.1")?;
    cx.observe(&format!("dit.{step}.input"), &x)?;
    cx.observe(&format!("dit.{step}.modulation"), &modulation)?;
    let factors = cx.rt.modulation_factors(&modulation, true)?;
    for layer in 0..32 {
        cx.cancel()?;
        let p = format!("transformer.transformer_blocks.{layer}");
        let norm = cx.rt.normalize_modulate(&x, &factors, 0, prefix)?;
        let q = {
            let projected = cx.linear(&norm, &format!("{p}.attn.to_q"))?;
            cx.rt.normalize_rope(
                cx.weights,
                &projected,
                &format!("{p}.attn.norm_q"),
                32,
                &rope,
            )?
        };
        let mut k = {
            let projected = cx.linear(&norm, &format!("{p}.attn.to_k"))?;
            cx.rt.normalize_rope(
                cx.weights,
                &projected,
                &format!("{p}.attn.norm_k"),
                32,
                &rope,
            )?
        };
        let mut v = cx.linear(&norm, &format!("{p}.attn.to_v"))?;
        let missing = || Error::logic("missing condition K/V");
        let cached = |caches: &[Option<Matrix>]| caches[layer].clone().ok_or_else(missing);
        let shared_slice =
            |caches: &[Option<Matrix>]| -> Result<Matrix> { cached(caches)?.slice(0, shared) };
        let attended = if context.prefilled {
            // Head-major caches read in place: shared reference rows, own
            // condition rows, then this step's target rows.
            let (own_keys, own_values) = (cached(&context.keys)?, cached(&context.values)?);
            let (base_keys, base_values) = match base {
                Some(base) => (Some(cached(&base.keys)?), Some(cached(&base.values)?)),
                None => (None, None),
            };
            let (step_keys, step_values) = (cx.rt.head_layout(&k)?, cx.rt.head_layout(&v)?);
            let mut segments = Vec::with_capacity(3);
            if let (Some(keys), Some(values)) = (&base_keys, &base_values) {
                segments.push(HeadKeys {
                    keys,
                    values,
                    rows: shared,
                });
            }
            segments.push(HeadKeys {
                keys: &own_keys,
                values: &own_values,
                rows: context.prefix.rows,
            });
            segments.push(HeadKeys {
                keys: &step_keys,
                values: &step_values,
                rows: latent.rows,
            });
            cx.rt.segmented_attention(&q, &segments, &[])?
        } else {
            if prefix > 0 {
                // Copy only the prefix rows: a view would keep the full K/V
                // of every layer alive.
                context.keys[layer] = Some(cx.rt.concat(&[&k.slice(0, prefix)?])?);
                context.values[layer] = Some(cx.rt.concat(&[&v.slice(0, prefix)?])?);
                if let Some(base) = base {
                    k = cx.rt.concat(&[&shared_slice(&base.keys)?, &k])?;
                    v = cx.rt.concat(&[&shared_slice(&base.values)?, &v])?;
                }
            } else if let Some(base) = base {
                k = cx
                    .rt
                    .concat(&[&shared_slice(&base.keys)?, &cached(&context.keys)?, &k])?;
                v = cx
                    .rt
                    .concat(&[&shared_slice(&base.values)?, &cached(&context.values)?, &v])?;
            } else {
                k = cx.rt.concat(&[&cached(&context.keys)?, &k])?;
                v = cx.rt.concat(&[&cached(&context.values)?, &v])?;
            }
            let limits: &[i32] = if prefix > 0 { &context.limits } else { &[] };
            cx.rt.attention(&q, &k, &v, 32, 32, 128, limits)?
        };
        let attention = cx.linear(&attended, &format!("{p}.attn.to_out.0"))?;
        x = cx.rt.modulate(&attention, &factors, 1, prefix, Some(&x))?;
        let norm2 = cx.rt.normalize_modulate(&x, &factors, 2, prefix)?;
        let mlp = {
            let gated = cx.rt.gated_linear(
                cx.weights,
                &norm2,
                &format!("{p}.img_mlp.gate_layer"),
                &format!("{p}.img_mlp.proj"),
            )?;
            cx.linear(&gated, &format!("{p}.img_mlp.out"))?
        };
        x = cx.rt.modulate(&mlp, &factors, 3, prefix, Some(&x))?;
        cx.observe(&format!("dit.{step}.block.{layer}"), &x)?;
    }
    let scale = cx.linear(&activated, "transformer.norm_out.linear")?;
    cx.observe(&format!("dit.{step}.output_scale"), &scale)?;
    {
        // The C++ call evaluates the factors before the slice.
        let scale_factors = cx.rt.modulation_factors(&scale, false)?;
        let tail = x.slice(prefix, latent.rows)?;
        x = cx.rt.normalize_modulate(&tail, &scale_factors, 0, 0)?;
    }
    cx.observe(&format!("dit.{step}.output_norm"), &x)?;
    x = cx.linear(&x, "transformer.proj_out")?;
    cx.observe(&format!("dit.{step}.output"), &x)?;
    Ok(x)
}

/// `Model`: the checkpoint, its tokenizer and the device runtime; one
/// generation at a time.
/// The adapter state under the runtime's lock (`Model::Impl`).
struct State {
    runtime: Runtime,
    /// Registered adapters; the runtime's terms point into their patches.
    loras: BTreeMap<String, Arc<Adapter>>,
    /// The set whose weights the runtime has built; `None` while a switch
    /// is unfinished, so the next request completes it.
    installed: Option<Vec<Lora>>,
}

pub struct Model {
    weights: Weights,
    tokenizer: Tokenizer,
    state: Mutex<State>,
    /// Published by a completed switch.
    active: Mutex<Vec<Lora>>,
    lost: AtomicBool,
}

impl Model {
    pub fn load(root: &Path) -> Result<Self> {
        let weights = Weights::load(root)?;
        let tokenizer = Tokenizer::load(root)?;
        let runtime = Runtime::new()?;
        Ok(Self {
            weights,
            tokenizer,
            state: Mutex::new(State {
                runtime,
                loras: BTreeMap::new(),
                installed: Some(Vec::new()),
            }),
            active: Mutex::new(Vec::new()),
            lost: AtomicBool::new(false),
        })
    }

    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    /// The checkpoint's denoising schedule (`Model::sampling`).
    pub fn sampling(&self) -> &SamplingConfig {
        self.weights.sampling()
    }

    /// `Model::AddLora`: validates an adapter file against the transformer
    /// and registers it before serving; requests select it by name.
    pub fn add_lora(&self, name: &str, path: &Path) -> Result<LoraInfo> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.loras.contains_key(name) {
            return Err(Error::invalid(format!("duplicate LoRA adapter {name}")));
        }
        let weights = &self.weights;
        let adapter = crate::lora::load_adapter(path, |tensor| {
            weights
                .get(tensor)
                .map(|weight| weight.shape.clone())
                .unwrap_or_default()
        })?;
        let info = LoraInfo {
            format: adapter.format().to_owned(),
            targets: adapter.patches().len(),
            min_rank: adapter.min_rank(),
            max_rank: adapter.max_rank(),
        };
        state.loras.insert(name.to_owned(), Arc::new(adapter));
        Ok(info)
    }

    /// `Model::ActiveLoras`: the adapters merged into the transformer
    /// weights now (does not wait for a generation); empty while a switch
    /// is in progress or after one failed.
    pub fn active_loras(&self) -> Vec<Lora> {
        self.active
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// `Model::Generate`. Requests have independent noise and caches.
    pub fn generate(
        &self,
        request: &Request,
        cancelled: Option<&dyn Fn() -> bool>,
        observer: Option<&mut (dyn Observer + '_)>,
    ) -> std::result::Result<Generation, GenerateError> {
        validate_request(request)?;
        let steps = self.sampling().resolve_steps(request.steps)?;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if self.device_lost() {
            return Err(Error::runtime("Qwen-Image GPU context lost; restart the server").into());
        }
        let state = &mut *state;
        let mut cx = Context {
            rt: &mut state.runtime,
            weights: &self.weights,
            cancelled,
            observer,
            prefix: "",
        };
        cx.cancel()?;
        let total_start = Instant::now();
        let lora_ms = select_loras(
            &mut cx,
            &state.loras,
            &mut state.installed,
            &self.active,
            &request.loras,
        )?;
        let result = generate(
            &mut cx,
            &self.tokenizer,
            self.sampling(),
            request,
            steps,
            total_start,
        );
        // Every launch of the request must finish before its buffers return
        // to the pool and the next request starts.
        let finished = cx.rt.finish_request();
        cx.rt.set_cache_limit(MAX_CACHED_BYTES);
        // A failed HIP or hipBLAS(Lt) call leaves this process unable to run
        // later requests (they fail with "unspecified launch failure").
        let failed_on_device = |error: &GenerateError| {
            let message = error.message();
            message.starts_with("Qwen-Image HIP") || message.starts_with("Qwen-Image hipBLAS")
        };
        if finished.is_err() || result.as_ref().is_err_and(failed_on_device) {
            self.lost.store(true, Ordering::Release);
        }
        let mut generation = result?;
        finished?;
        generation.metrics.lora_ms = lora_ms;
        Ok(generation)
    }

    /// `Model::DeviceLost`: true after a failed request left the HIP context
    /// unusable (a sticky launch failure or a failed library call); only a
    /// new process recovers.
    pub fn device_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
}

/// `Model::Impl::SelectLoras`, under the runtime's lock. Switched weights
/// rebuild from the checkpoint originals, so returning to an earlier set
/// reproduces its weights exactly. Every target whose terms change is built
/// here, so the merge cost is in `lora_ms` and not in denoising. Weights
/// left unbuilt by a failed switch rebuild with the current terms on next
/// use.
fn select_loras(
    cx: &mut Context<'_, '_>,
    loras: &BTreeMap<String, Arc<Adapter>>,
    installed: &mut Option<Vec<Lora>>,
    active: &Mutex<Vec<Lora>>,
    requested: &[Lora],
) -> Result<f64> {
    let selected: Vec<Lora> = requested
        .iter()
        .filter(|lora| lora.scale != 0.0)
        .cloned()
        .collect();
    if installed.as_ref() == Some(&selected) {
        return Ok(0.0);
    }
    let start = Instant::now();
    let mut terms: BTreeMap<String, Vec<Term>> = BTreeMap::new();
    for lora in &selected {
        let adapter = loras
            .get(&lora.name)
            .ok_or_else(|| Error::invalid(format!("unknown LoRA adapter {}", lora.name)))?;
        for (index, patch) in adapter.patches().iter().enumerate() {
            terms.entry(patch.target.clone()).or_default().push(Term {
                adapter: Arc::clone(adapter),
                patch: index,
                strength: lora.scale,
            });
        }
    }
    active
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clear();
    *installed = None;
    let switched = (|| -> Result<()> {
        let rebuild = cx.rt.set_loras(terms);
        // Stream the dropped weights from the files in bounded batches, as
        // on first load: rebuilding them through the mapping would fault
        // every page into the process. Every adapter target is a
        // transformer weight; the loop below then finds them resident and
        // only falls back to the mapping when the files cannot be
        // streamed.
        if !rebuild.is_empty() {
            cx.cancel()?;
            cx.rt.upload_missing(cx.weights, "transformer.")?;
        }
        for name in &rebuild {
            cx.cancel()?;
            cx.rt.weight(cx.weights, name)?;
        }
        cx.rt.synchronize()
    })();
    if let Err(error) = switched {
        let _ = cx.rt.synchronize();
        return Err(error);
    }
    *installed = Some(selected.clone());
    *active.lock().unwrap_or_else(PoisonError::into_inner) = selected;
    Ok(milliseconds(start))
}

fn generate(
    cx: &mut Context<'_, '_>,
    tokenizer: &Tokenizer,
    sampling: &SamplingConfig,
    request: &Request,
    steps: i32,
    total_start: Instant,
) -> std::result::Result<Generation, GenerateError> {
    let start = Instant::now();
    let mut metrics = Metrics::default();
    let prompt = encode_prompt(cx, tokenizer, request)?;
    let height = (request.height / 16) as usize;
    let width = (request.width / 16) as usize;
    // True CFG: a second prompt; its boundaries are observed under
    // "negative.".
    let guidance = resolve_guidance(request);
    let guided = guidance > 1.0;
    let mut negative = None;
    if guided {
        let text = Request {
            prompt: request.negative_prompt.clone(),
            images: request.images.clone(),
            ..Request::default()
        };
        cx.prefix = "negative.";
        negative = Some(encode_prompt(cx, tokenizer, &text)?);
        cx.prefix = "";
    }
    // Every DiT condition row keeps 32 layers of K and V (512 KiB per row).
    // With several references these caches outgrow the memory beside all
    // weights, so the text encoder (16 GB) leaves until the next request.
    let rows = condition_rows(&prompt);
    let large = rows > RELEASE_ENCODER_ROWS;
    if large {
        cx.rt.evict("text_encoder.model.language_model.")?;
        cx.rt.evict("text_encoder.model.visual.")?;
        // Freed temporaries stay cached up to this bound (8 GB otherwise).
        cx.rt.set_cache_limit(LARGE_REQUEST_CACHE_BYTES);
        // Refuse before the caches fill instead of failing inside a kernel:
        // an exhausted shared segment ends in a launch failure or a driver
        // reset, not in an allocation error.
        let need = large_request_bytes(
            cx.rt,
            cx.weights,
            &prompt,
            negative.as_ref(),
            height * width,
        );
        let memory = DeviceMemory::query();
        let available = memory.available();
        let check = MemoryEvent::Check {
            need,
            available,
            memory,
        };
        if need > available {
            return Err(GenerateError::InsufficientMemory {
                message: format!(
                    "Qwen-Image needs about {} GiB of GPU memory for {rows} condition rows, but \
                     only {} GiB are free; use fewer or smaller reference images",
                    need >> 30,
                    available >> 30
                ),
                events: vec![check],
            });
        }
        metrics.memory_check = Some(check);
    }
    let mut context = prepare_diffusion(cx, &prompt, height, width, None, 0)?;
    let mut negative_context = None;
    if let Some(negative) = negative.take() {
        // The references before the prompt text share their K/V with the
        // positive pass; only the negative text rows get their own cache.
        let shared = shared_condition_tokens(&prompt, &negative);
        cx.prefix = "negative.";
        negative_context = Some(prepare_diffusion(
            cx,
            &negative,
            height,
            width,
            Some(&context),
            shared,
        )?);
        cx.prefix = "";
    }
    let mut init_image = None;
    let mut init_latent = None;
    if let Some(image) = request
        .init_image
        .as_ref()
        .filter(|_| request.strength < 1.0)
    {
        let resized = resize_image(image, request.width, request.height)?;
        cx.prefix = "init.";
        init_latent = Some(encode_vae(cx, &resized)?);
        cx.prefix = "";
        init_image = Some(resized);
    }
    // Drop cached encoder and VAE-encoder temporaries before the caches
    // fill.
    cx.rt.trim()?;
    metrics.prompt_ms = milliseconds(start);
    // Independent full-precision normal draws: seed replay never depends on
    // admission order, wall time or another request. An edit's references
    // and an image to image start image join the seed, so a generated
    // source is never edited with its own noise.
    let mut rng = Mt19937_64::new(initial_noise_seed(
        request.seed,
        &prompt.images,
        init_image.as_ref(),
    )?);
    let mut normal = Normal::default();
    let noise: Vec<f32> = (0..height * width * 64)
        .map(|_| normal.sample(&mut rng))
        .collect();
    let mut latent = cx.rt.upload(&noise, height * width, 64)?;
    cx.observe("noise", &latent)?;
    let denoise_start = Instant::now();
    let sigmas = sampling.denoise_sigmas(steps, request.strength, (height * width) as i32)?;
    if let Some(observer) = cx.observer.as_deref_mut()
        && observer.wants("sigmas")
    {
        observer.write("sigmas", &sigmas, 1, sigmas.len());
    }
    // Image to image runs the tail of the schedule (Diffusers strength).
    let run_steps = sigmas.len() - 1;
    if let Some(init_latent) = &init_latent {
        latent = cx.rt.noise_mix(&latent, init_latent, sigmas[0])?;
        cx.observe("init.latent", &latent)?;
    }
    if large {
        // Condition caches in head-major layout, filled chunk by chunk.
        prefill(cx, &mut context, None, sigmas[0])?;
        if let Some(negative) = negative_context.as_mut() {
            prefill(cx, negative, Some(&context), sigmas[0])?;
        }
    }
    for step in 0..run_steps {
        if large {
            // Large requests stop cleanly when the shared segment runs out
            // anyway.
            let memory = DeviceMemory::query();
            if memory.available() < MINIMUM_FREE_BYTES {
                return Err(GenerateError::InsufficientMemory {
                    message: format!(
                        "Qwen-Image ran out of GPU memory at step {step}; use fewer or smaller \
                         reference images"
                    ),
                    events: metrics
                        .memory_check
                        .into_iter()
                        .chain([MemoryEvent::Exhausted { step, memory }])
                        .collect(),
                });
            }
        }
        let mut velocity = denoise(cx, &mut context, None, &latent, sigmas[step], step)?;
        if let Some(negative_context) = negative_context.as_mut() {
            cx.prefix = "negative.";
            let negative = denoise(
                cx,
                negative_context,
                Some(&context),
                &latent,
                sigmas[step],
                step,
            )?;
            cx.prefix = "";
            velocity = cx.rt.guidance(&velocity, &negative, guidance)?;
            cx.observe(&format!("dit.{step}.guided"), &velocity)?;
        }
        latent = cx
            .rt
            .euler(&latent, &velocity, sigmas[step + 1] - sigmas[step])?;
        cx.rt.synchronize()?;
        cx.observe(&format!("latent.{step}"), &latent)?;
    }
    cx.rt.synchronize()?;
    metrics.denoise_ms = milliseconds(denoise_start);
    // The condition caches and DiT temporaries are done; give the VAE
    // decoder their memory.
    drop(negative_context);
    drop(context);
    cx.rt.trim()?;
    let vae_start = Instant::now();
    let image = decode_vae(cx, &latent, height, width)?;
    metrics.vae_ms = milliseconds(vae_start);
    metrics.total_ms = milliseconds(total_start);
    metrics.resident_weight_bytes = cx.rt.weight_bytes();
    metrics.steps = run_steps as i32;
    metrics.guidance_scale = guidance;
    Ok(Generation { image, metrics })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_rounding_matches_nearbyint() {
        // Every float in [0, 255] at quarter steps and around each half.
        let mut x = 0.0f32;
        while x <= 255.0 {
            for value in [
                x,
                f32::from_bits(x.to_bits().saturating_sub(1)),
                f32::from_bits(x.to_bits() + 1),
            ] {
                if (0.0..=255.0).contains(&value) {
                    assert_eq!(round_byte(value), value.round_ties_even() as u8, "{value}");
                }
            }
            x += 0.25;
        }
    }
}
