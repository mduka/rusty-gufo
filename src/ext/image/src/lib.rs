//! The extension API's image generation contract (Gufo's
//! `src/ext/image.hpp`): a loaded model declares what it serves
//! ([`ImageInfo`]) and generates one image per call ([`ImageModel`]); it also
//! registers the operator's LoRA adapters, reports a lost device and decodes
//! and encodes the images of requests and results. The host keeps the rest:
//! the public model ID and aliases, request decoding and bounds, the
//! capability checks, the adapter selection, admission, the generation loop
//! and the HTTP APIs.
//!
//! A crate of its own, apart from `gufo-ext-llm`'s engine: it needs no HIP,
//! so the serving layer stays without it.

#![forbid(unsafe_code)]

use std::fmt;
use std::path::Path;

use gufo_core::text::{Error, Result};

/// Unpremultiplied RGBA8 (`ext::ImageBuffer`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Image {
    pub width: i32,
    pub height: i32,
    pub rgba: Vec<u8>,
}

/// One byte per pixel, row-major: 255 repaints the pixel, 0 keeps it
/// (`ext::ImageMask`). Models may threshold values in between.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageMask {
    pub width: i32,
    pub height: i32,
    pub values: Vec<u8>,
}

/// A LoRA adapter registered at startup, selected by name (`ImageLora`);
/// the scale multiplies the adapter's own alpha/rank.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageLora {
    pub name: String,
    pub scale: f32,
}

/// A registered adapter (`ImageLoraInfo`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageLoraInfo {
    pub format: String,
    /// Base weights the adapter patches.
    pub targets: usize,
    pub min_rank: usize,
    pub max_rank: usize,
}

/// `ext::ImageRequest`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageRequest {
    pub prompt: String,
    pub images: Vec<Image>,
    pub width: i32,
    pub height: i32,
    /// Zero selects the checkpoint's default; the model refuses counts its
    /// checkpoint does not support.
    pub steps: i32,
    pub seed: u64,
    /// Applied in order; scale 0 entries are ignored.
    pub loras: Vec<ImageLora>,
    /// Classifier-free guidance: text the result should move away from,
    /// and the scale in [0, 100]. `None` selects the model's default for
    /// the given `negative_prompt`; a scale of at most 1 keeps a single
    /// unguided pass. Requires [`ImageCapabilities::guidance`] when
    /// `negative_prompt` is non-empty or the scale is above 1.
    pub negative_prompt: String,
    pub guidance_scale: Option<f32>,
    /// Image to image: the start image and the share of the `steps`
    /// schedule that denoises it, in [0.01, 1], as Diffusers' img2img
    /// `strength` (the last `steps * strength` steps run). 1 starts from
    /// pure noise (the start image only sets the canvas of a size "auto"
    /// request). Below 1 requires `init_image` and
    /// [`ImageCapabilities::image_to_image`].
    pub init_image: Option<Image>,
    pub strength: f64,
    /// Inpainting: the region of `init_image` to repaint, at its size, with
    /// at least one nonzero value. The rest of the start image is kept.
    /// Applies at any `strength`; at 1 the region starts from pure noise.
    /// Requires `init_image` and [`ImageCapabilities::inpainting`].
    pub mask: Option<ImageMask>,
}

impl Default for ImageRequest {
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

/// `ext::ImageMetrics`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ImageMetrics {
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
    /// (at most 1 is unguided); `None` when the model does not report it.
    pub guidance_scale: Option<f32>,
}

/// `ext::ImageResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageResult {
    pub image: Image,
    pub metrics: ImageMetrics,
}

/// Request features a model accepts beyond text-to-image generation and
/// edits (`ext::ImageCapabilities` without Gufo's `edits` and
/// `transparent_background`, which every model here accepts). The host
/// refuses unsupported requests with HTTP 400 before inference; a model that
/// declares none accepts neither, as a legacy runner in Gufo.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageCapabilities {
    /// Accepts `negative_prompt` and `guidance_scale` (classifier-free
    /// guidance).
    pub guidance: bool,
    /// Accepts `init_image` with `strength` below 1.
    pub image_to_image: bool,
    /// Accepts `mask` with `init_image`, at any `strength`.
    pub inpainting: bool,
}

/// Why a generation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageError {
    /// Invalid-argument errors become 400 responses, every other kind a
    /// 500.
    Failed(Error),
    /// The request does not fit into the device memory free now; it may
    /// fit later or with fewer inputs (`ext::ImageResourceError`). The
    /// APIs answer 503 and keep serving.
    Resource(String),
}

impl ImageError {
    pub fn message(&self) -> &str {
        match self {
            Self::Failed(error) => error.message(),
            Self::Resource(message) => message,
        }
    }
}

impl From<Error> for ImageError {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

/// Receives the log lines of a request (the text after the component, such
/// as `event=memory_check ...`), which the host writes at info level under
/// `image`, where Gufo's engine logs them itself.
pub type LogSink<'a> = &'a mut dyn FnMut(&str);

/// What a loaded model serves.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageInfo {
    /// The public model ID when the operator names none.
    pub model_id: String,
    /// Further names requests may give the model, such as its family's name;
    /// accepted, but not listed.
    pub aliases: Vec<String>,
    /// The model admits requests itself, so they run in it at once.
    /// Otherwise the host admits one generation at a time.
    pub concurrent: bool,
    /// `ImageRunner::Capabilities`.
    pub capabilities: ImageCapabilities,
}

/// A loaded image generation model (`ImageRunner`). Requests may come from
/// several threads; [`ImageInfo::concurrent`] says whether the host lets
/// them in together.
pub trait ImageModel: Send + Sync {
    fn info(&self) -> &ImageInfo;

    /// Generates the image of `request` (`Generate`), which passed the
    /// host's bounds and capability checks. `is_cancelled` is polled during
    /// the work; `log` takes the request's log lines.
    fn generate(
        &self,
        request: &ImageRequest,
        is_cancelled: Option<&dyn Fn() -> bool>,
        log: LogSink<'_>,
    ) -> std::result::Result<ImageResult, ImageError>;

    /// Model-specific request validation (`ValidateRequest`), after the
    /// host's bounds and capability checks and before the request queues;
    /// an invalid-argument error rejects it with HTTP 400.
    fn validate_request(&self, request: &ImageRequest) -> Result<()> {
        let _ = request;
        Ok(())
    }

    /// Validates and registers an adapter file before serving (`AddLora`).
    fn add_lora(&self, name: &str, path: &Path) -> Result<ImageLoraInfo>;

    /// The adapters applied to the weights now; empty while a switch is
    /// unfinished (`ActiveLoras`).
    fn active_loras(&self) -> Vec<ImageLora>;

    /// True after a failed request left the device context unusable
    /// (`DeviceLost`); the host then reports the device as lost, so the
    /// process can be restarted.
    fn device_lost(&self) -> bool {
        false
    }

    /// Decodes an uploaded or inline PNG or JPEG to RGBA (`DecodeImage`);
    /// invalid input is an invalid-argument error.
    fn decode_image(&self, bytes: &[u8]) -> Result<Image>;

    /// Encodes a result as PNG (`EncodePng`).
    fn encode_png(&self, image: &Image) -> Result<Vec<u8>>;
}
