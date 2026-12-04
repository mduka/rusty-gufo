//! Image serving shared by the HTTP API layers (the OpenAI
//! [`crate::image_api`] and the A1111 [`crate::sdapi`]): request decoding
//! ([`decode_image_request`] over gufo-image-request, which reads either
//! API's body), adapters, request bounds, capabilities, the generation gate
//! and the generation loop (`src/serving/vision/image_service.cpp`). The API
//! layers own their responses and never share them.
//!
//! Generation ([`ImageRunner`]), adapter registration ([`ImageLoras`]) and
//! the PNG/JPEG codec ([`ImageCodec`]: `qwen_image_21::DecodeImage` and
//! `EncodePng`) are injected; `gufo-qwen-image-21` implements them.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use gufo_core::text::{CancellationCheck, Error, Result};
use gufo_image_request::{Api, Failure, GufoImageLora, GufoImageOptions, Loras, Outcome, Source};

use crate::http::HttpRequest;
use crate::image_url::{ImageReadBudget, read_image_url};
use crate::logging;
use crate::metrics::format_general;

/// `core::kMaxEncodedImageBytes`.
pub const MAX_ENCODED_IMAGE_BYTES: usize = 20 * 1024 * 1024;
/// `core::kMaxImagePixels`.
pub const MAX_IMAGE_PIXELS: usize = 32 * 1024 * 1024;
/// Seeds are exact in a JSON double: [0, 2^53) (`kMaxImageSeed`).
pub const MAX_IMAGE_SEED: u64 = (1 << 53) - 1;
const GATE_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Unpremultiplied RGBA8 (`ext::ImageBuffer`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Image {
    pub width: i32,
    pub height: i32,
    pub rgba: Vec<u8>,
}

/// A LoRA adapter registered at startup, selected by name (`ImageLora`);
/// the scale multiplies the adapter's own alpha/rank.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageLora {
    pub name: String,
    pub scale: f32,
}

/// A registered adapter (`ImageLoraInfo`); empty for runners that read no
/// files.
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
    /// Zero selects the checkpoint's default; the runner refuses counts its
    /// checkpoint does not support.
    pub steps: i32,
    pub seed: u64,
    /// Applied in order; scale 0 entries are ignored.
    pub loras: Vec<ImageLora>,
    /// Classifier-free guidance: text the result should move away from,
    /// and the scale in [0, 100]. `None` selects the runner's default for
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
    /// (at most 1 is unguided); `None` when the runner does not report it.
    pub guidance_scale: Option<f32>,
}

/// `ext::ImageResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageResult {
    pub image: Image,
    pub metrics: ImageMetrics,
}

/// Request features a runner accepts beyond text-to-image generation and
/// edits (`ext::ImageCapabilities` without Gufo's `edits` and
/// `transparent_background`, which every runner here accepts). The service
/// refuses unsupported requests with HTTP 400 before inference; without
/// [`ImageService::with_capabilities`] neither is accepted, as for a
/// legacy runner in Gufo.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageCapabilities {
    /// Accepts `negative_prompt` and `guidance_scale` (classifier-free
    /// guidance).
    pub guidance: bool,
    /// Accepts `init_image` with `strength` below 1.
    pub image_to_image: bool,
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

/// `ImageRunner::Generate` (`qwen_image_21::Model::Generate`).
pub type ImageRunner = Box<
    dyn Fn(
            &ImageRequest,
            Option<&CancellationCheck>,
        ) -> std::result::Result<ImageResult, ImageError>
        + Send
        + Sync,
>;

/// `ImageRunner::DeviceLost`: true after a failed request left the device
/// context unusable.
pub type DeviceLostProbe = Box<dyn Fn() -> bool + Send + Sync>;

/// PNG/JPEG decoding to RGBA and PNG encoding (`qwen_image_21::DecodeImage`
/// and `EncodePng`); invalid input is an invalid-argument error.
pub trait ImageCodec: Send + Sync {
    fn decode(&self, bytes: &[u8]) -> Result<Image>;
    fn encode_png(&self, image: &Image) -> Result<Vec<u8>>;
}

/// Adapter support of a loaded image model (`ImageRunner::AddLora`,
/// `ActiveLoras`).
pub trait ImageLoras: Send + Sync {
    /// Validates and registers an adapter file before serving.
    fn add_lora(&self, name: &str, path: &Path) -> Result<ImageLoraInfo>;
    /// The adapters applied to the weights now; empty while a switch is
    /// unfinished.
    fn active_loras(&self) -> Vec<ImageLora>;
}

/// Adapters registered at startup and the set applied when a request omits
/// its adapter list (`ImageLoraOptions`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageLoraOptions {
    pub files: Vec<(String, PathBuf)>,
    pub defaults: Vec<ImageLora>,
}

/// `ValidateLoraOptions`: adapter names and defaults, without opening any
/// file; failures are invalid-argument errors.
pub fn validate_lora_options(loras: &ImageLoraOptions) -> Result<()> {
    let mut names = std::collections::BTreeSet::new();
    for (name, _) in &loras.files {
        if name.is_empty()
            || name.len() > 64
            || !name.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        {
            return Err(Error::invalid(format!(
                "LoRA name '{name}' must be 1-64 of [A-Za-z0-9._-]"
            )));
        }
        if !names.insert(name.as_str()) {
            return Err(Error::invalid(format!("duplicate --lora name '{name}'")));
        }
    }
    for lora in &loras.defaults {
        if !names.contains(lora.name.as_str()) {
            return Err(Error::invalid(format!(
                "--lora-default names unknown adapter '{}'",
                lora.name
            )));
        }
    }
    validate_loras(&loras.defaults)
}

/// How `GET /sdapi/v1/loras` lists a registered adapter
/// (`ImageLoraListing`), as in stable-diffusion.cpp: `path` is a unique
/// selection ID (the file name, or `NAME/file name` when several adapters
/// share it) and `display_path` the file name (the full path when shared).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageLoraListing {
    pub path: String,
    pub display_path: String,
}

/// `CheckImage`.
fn check_image(image: &Image) -> Result<()> {
    let pixels = i64::from(image.width) * i64::from(image.height);
    if image.width <= 0
        || image.height <= 0
        || pixels as u64 > MAX_IMAGE_PIXELS as u64
        || image.rgba.len() as u64 != pixels as u64 * 4
    {
        return Err(Error::invalid("invalid RGBA image dimensions"));
    }
    Ok(())
}

/// `ValidateImageRequest`: the host bounds every API applies before the
/// service's capability checks and the runner's own validation.
pub fn validate_image_request(request: &ImageRequest) -> Result<()> {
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
        return Err(Error::invalid("image edits accept at most 10 reference images"));
    }
    let mut pixels = 0usize;
    for image in &request.images {
        check_image(image)?;
        pixels += image.width as usize * image.height as usize;
    }
    if pixels > MAX_IMAGE_PIXELS {
        return Err(Error::invalid("reference images exceed 32 megapixels combined"));
    }
    if request.negative_prompt.len() > 64 << 10 {
        return Err(Error::invalid("negative_prompt exceeds 64 KiB"));
    }
    if request.guidance_scale.is_some_and(|scale| !(0.0..=100.0).contains(&scale)) {
        return Err(Error::invalid("guidance_scale must be from 0 to 100"));
    }
    if !(0.01..=1.0).contains(&request.strength) {
        return Err(Error::invalid("strength must be from 0.01 to 1"));
    }
    if request.strength < 1.0 && request.init_image.is_none() {
        return Err(Error::invalid("strength below 1 requires an input image"));
    }
    if let Some(init) = &request.init_image {
        check_image(init)?;
    }
    validate_loras(&request.loras)
}

/// The adapter selection of `ValidateImageRequest`.
fn validate_loras(loras: &[ImageLora]) -> Result<()> {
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

pub struct ImageService {
    model_id: String,
    model_aliases: Vec<String>,
    runner: ImageRunner,
    codec: Arc<dyn ImageCodec>,
    capabilities: ImageCapabilities,
    device_lost: Option<DeviceLostProbe>,
    loras: ImageLoraOptions,
    lora_info: BTreeMap<String, ImageLoraInfo>,
    adapters: Option<Arc<dyn ImageLoras>>,
    busy: Mutex<bool>,
    released: Condvar,
    pending: AtomicUsize,
}

struct GateGuard<'a>(&'a ImageService);

impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.released.notify_one();
    }
}

/// Counts one `generate` call from entry to return.
struct PendingGuard<'a>(&'a AtomicUsize);

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl ImageService {
    pub fn new(
        model_id: impl Into<String>,
        runner: ImageRunner,
        codec: Arc<dyn ImageCodec>,
    ) -> Result<Self> {
        let model_id = model_id.into();
        if model_id.is_empty() {
            return Err(Error::invalid("image model ID must not be empty"));
        }
        Ok(Self {
            model_id,
            model_aliases: Vec::new(),
            runner,
            codec,
            capabilities: ImageCapabilities::default(),
            device_lost: None,
            loras: ImageLoraOptions::default(),
            lora_info: BTreeMap::new(),
            adapters: None,
            busy: Mutex::new(false),
            released: Condvar::new(),
            pending: AtomicUsize::new(0),
        })
    }

    /// The request features the runner accepts (`ImageRunner::Capabilities`).
    pub fn with_capabilities(mut self, capabilities: ImageCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    pub fn capabilities(&self) -> ImageCapabilities {
        self.capabilities
    }

    /// The runner's lost-device report (`ImageRunner::DeviceLost`).
    pub fn with_device_lost(mut self, probe: DeviceLostProbe) -> Self {
        self.device_lost = Some(probe);
        self
    }

    /// The model's GPU context failed; the server must restart.
    pub fn device_lost(&self) -> bool {
        self.device_lost.as_ref().is_some_and(|probe| probe())
    }

    /// Registers the startup adapters with the model (`adapters`), which
    /// validates each file; without a model every adapter is accepted
    /// unread, like a callback runner. Names and defaults are checked
    /// first ([`validate_lora_options`]).
    pub fn with_loras(
        mut self,
        loras: ImageLoraOptions,
        adapters: Option<Arc<dyn ImageLoras>>,
    ) -> Result<Self> {
        validate_lora_options(&loras)?;
        for (name, path) in &loras.files {
            let info = match &adapters {
                Some(adapters) => adapters.add_lora(name, path)?,
                None => ImageLoraInfo::default(),
            };
            logging::info(
                "image",
                &format!(
                    "event=lora_registered name={name} file={} format={} targets={} rank={}-{}",
                    file_name(path),
                    info.format,
                    info.targets,
                    info.min_rank,
                    info.max_rank
                ),
            );
            self.lora_info.insert(name.clone(), info);
        }
        self.loras = loras;
        self.adapters = adapters;
        Ok(self)
    }

    /// The registered adapters and defaults.
    pub fn loras(&self) -> &ImageLoraOptions {
        &self.loras
    }

    /// `LoraListings`, parallel to `loras().files`.
    pub fn lora_listings(&self) -> Vec<ImageLoraListing> {
        let mut shared: BTreeMap<String, usize> = BTreeMap::new();
        for (_, path) in &self.loras.files {
            *shared.entry(file_name(path)).or_default() += 1;
        }
        self.loras
            .files
            .iter()
            .map(|(name, path)| {
                let file = file_name(path);
                if shared[&file] == 1 {
                    ImageLoraListing { path: file.clone(), display_path: file }
                } else {
                    ImageLoraListing {
                        path: format!("{name}/{file}"),
                        display_path: path.to_string_lossy().into_owned(),
                    }
                }
            })
            .collect()
    }

    pub fn has_lora(&self, name: &str) -> bool {
        self.lora_info.contains_key(name)
    }

    /// Empty for a service without a model (no files are read).
    pub fn lora_info(&self, name: &str) -> Option<&ImageLoraInfo> {
        self.lora_info.get(name)
    }

    /// The adapters the model applies now; none without a model.
    pub fn active_loras(&self) -> Vec<ImageLora> {
        self.adapters.as_ref().map(|adapters| adapters.active_loras()).unwrap_or_default()
    }

    /// Further IDs requests may name; the model ID stays primary in
    /// listings and responses.
    pub fn with_model_aliases(mut self, aliases: Vec<String>) -> Self {
        self.model_aliases = aliases;
        self
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Whether requests may name `name`: the primary ID or a configured
    /// alias.
    pub fn serves_model(&self, name: &str) -> bool {
        name == self.model_id || self.model_aliases.iter().any(|alias| alias == name)
    }

    /// The configured aliases after the primary ID.
    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    pub fn codec(&self) -> &Arc<dyn ImageCodec> {
        &self.codec
    }

    /// `ImageService::Validate`: the capability checks; failures are
    /// invalid-argument errors. A non-empty negative prompt counts as
    /// guidance even without a scale.
    pub fn validate(&self, request: &ImageRequest) -> Result<()> {
        if (!request.negative_prompt.is_empty() || request.guidance_scale.unwrap_or(1.0) > 1.0)
            && !self.capabilities.guidance
        {
            return Err(Error::invalid(format!(
                "model {} does not support negative_prompt or guidance_scale",
                self.model_id
            )));
        }
        if request.strength < 1.0 && !self.capabilities.image_to_image {
            return Err(Error::invalid(format!(
                "model {} does not support image to image (strength)",
                self.model_id
            )));
        }
        Ok(())
    }

    /// `generate` calls waiting for or holding the model.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Relaxed)
    }

    /// One generation at a time; waiting polls `cancelled` every 20 ms.
    pub fn generate(
        &self,
        request: &ImageRequest,
        cancelled: Option<&CancellationCheck>,
    ) -> std::result::Result<ImageResult, ImageError> {
        self.pending.fetch_add(1, Ordering::Relaxed);
        let _pending = PendingGuard(&self.pending);
        let is_cancelled = || cancelled.is_some_and(|c| c());
        let cancellation = || ImageError::Failed(Error::runtime("image request cancelled"));
        let _guard = {
            let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
            while *busy {
                let (guard, timeout) = self
                    .released
                    .wait_timeout(busy, GATE_POLL_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner());
                busy = guard;
                if *busy && timeout.timed_out() && is_cancelled() {
                    return Err(cancellation());
                }
            }
            *busy = true;
            GateGuard(self)
        };
        if is_cancelled() {
            return Err(cancellation());
        }
        (self.runner)(request, cancelled)
    }
}

/// `RandomImageSeed`: 53 random bits.
pub fn random_image_seed() -> u64 {
    ((entropy() << 21) ^ entropy()) & MAX_IMAGE_SEED
}

/// 32 random bits (`std::random_device`).
fn entropy() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
    );
    hasher.finish() & 0xffff_ffff
}

/// One generated image (`GeneratedImage`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GeneratedImage {
    pub png: Vec<u8>,
    pub seed: u64,
    pub metrics: ImageMetrics,
}

/// `GenerateImages`: runs `count` generations of `request`, the seed
/// advancing by one per image, and logs each one under `request_id` with
/// `mode`. With `opaque`, remaining alpha is composited over white before
/// encoding. The request must already have passed
/// [`validate_image_request`] and [`ImageService::validate`].
pub fn generate_images(
    service: &ImageService,
    mut request: ImageRequest,
    count: usize,
    request_id: &str,
    mode: &str,
    cancelled: Option<&CancellationCheck>,
    opaque: bool,
) -> std::result::Result<Vec<GeneratedImage>, ImageError> {
    let mut images = Vec::with_capacity(count);
    for _ in 0..count {
        let mut result = service.generate(&request, cancelled)?;
        if opaque {
            for pixel in result.image.rgba.as_chunks_mut::<4>().0 {
                let a = u32::from(pixel[3]);
                for channel in &mut pixel[..3] {
                    *channel = ((u32::from(*channel) * a + 255 * (255 - a) + 127) / 255) as u8;
                }
                pixel[3] = 255;
            }
        }
        images.push(GeneratedImage {
            png: service.codec().encode_png(&result.image)?,
            seed: request.seed,
            metrics: result.metrics,
        });
        let m = &result.metrics;
        let mut details = format!(
            "request={request_id} event=generated mode={mode} seed={} size={}x{} references={} \
             steps={}",
            request.seed,
            request.width,
            request.height,
            request.images.len(),
            m.steps
        );
        if let Some(init) = &request.init_image {
            let _ = write!(
                details,
                " init_image={}x{} strength={}",
                init.width,
                init.height,
                format_general(request.strength)
            );
        }
        if let Some(scale) = request.guidance_scale.or(m.guidance_scale) {
            let _ = write!(details, " guidance_scale={}", shortest_f32(scale));
        }
        if !service.loras().files.is_empty() {
            let _ = write!(
                details,
                " loras={} lora_ms={}",
                lora_list(&request.loras),
                format_general(m.lora_ms)
            );
        }
        let _ = write!(
            details,
            " prompt_ms={} denoise_ms={} vae_ms={} total_ms={} resident_weight_mib={}",
            format_general(m.prompt_ms),
            format_general(m.denoise_ms),
            format_general(m.vae_ms),
            format_general(m.total_ms),
            m.resident_weight_bytes / (1024 * 1024)
        );
        logging::info("image", &details);
        request.seed = (request.seed + 1) & MAX_IMAGE_SEED;
    }
    Ok(images)
}

/// `LoraList`: the applied adapters as `name:scale,...`, or `none`.
fn lora_list(loras: &[ImageLora]) -> String {
    let list: Vec<String> = loras
        .iter()
        .filter(|lora| lora.scale != 0.0)
        .map(|lora| format!("{}:{}", lora.name, format_general(f64::from(lora.scale))))
        .collect();
    if list.is_empty() { "none".to_owned() } else { list.join(",") }
}

/// The background a request asks for (`ext::ImageBackground`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ImageBackground {
    #[default]
    Auto,
    /// Remaining alpha is composited over white before encoding.
    Opaque,
    /// The prompt asks Qwen-Image for an RGBA image with a transparent
    /// background.
    Transparent,
}

/// `DecodedImageRequest`: an accepted request with the service's defaults
/// applied, the number of images it asks for and its background.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedImageRequest {
    pub request: ImageRequest,
    pub count: usize,
    pub background: ImageBackground,
}

/// `ImageRequestRejection`: a request the decoder refused, a 400 or a 404
/// for a model the service does not serve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRequestRejection {
    pub status: u16,
    pub message: String,
}

/// What the image request decoder asks and reports (`ImageDecoder`).
struct ImageDecoder<'s> {
    service: &'s ImageService,
    request: ImageRequest,
    loras: Vec<GufoImageLora>,
    /// Why a callback failed; returned in place of the decoder's status.
    failure: Option<Error>,
}

impl ImageDecoder<'_> {
    /// `LoadImage`: an upload's bytes, or base64 or a data URL inline; URLs
    /// are never fetched. `None` for inline text that is not base64.
    fn load(&self, source: Source, bytes: &[u8]) -> Result<Option<Image>> {
        let codec = self.service.codec();
        if source == Source::Upload {
            return codec.decode(bytes).map(Some);
        }
        if bytes.starts_with(b"data:") {
            // Inline images are JSON strings, so UTF-8.
            let url = String::from_utf8_lossy(bytes);
            let mut budget = ImageReadBudget::default();
            return codec.decode(&read_image_url(&url, &mut budget)?).map(Some);
        }
        match gufo_base64::decode_to_vec(bytes, true, MAX_ENCODED_IMAGE_BYTES) {
            Ok(decoded) => codec.decode(&decoded).map(Some),
            Err(_) => Ok(None),
        }
    }
}

impl gufo_image_request::Host for ImageDecoder<'_> {
    fn serves_model(&mut self, name: &[u8]) -> Outcome<bool> {
        // Model IDs are UTF-8; other bytes name no model.
        Ok(std::str::from_utf8(name).is_ok_and(|name| self.service.serves_model(name)))
    }

    fn load_image(&mut self, source: Source, bytes: &[u8]) -> Outcome<Option<(i32, i32)>> {
        let image = match self.load(source, bytes) {
            Ok(Some(image)) => image,
            Ok(None) => return Ok(None),
            Err(error) => {
                self.failure = Some(error);
                return Err(Failure::Stopped);
            }
        };
        let size = (image.width, image.height);
        match source {
            Source::Upload => self.request.images.push(image),
            Source::Inline => self.request.init_image = Some(image),
        }
        Ok(Some(size))
    }

    fn accept(&mut self, prompt: &[u8], negative: &[u8], loras: &[GufoImageLora]) -> Outcome<()> {
        // Prompts are text here; bytes that are not UTF-8 (form fields)
        // become U+FFFD, as the handlers before the decoder read them.
        self.request.prompt = String::from_utf8_lossy(prompt).into_owned();
        self.request.negative_prompt = String::from_utf8_lossy(negative).into_owned();
        self.loras = loras.to_vec();
        Ok(())
    }
}

/// `DecodeImageRequest`: reads `request`'s body for `api` with
/// gufo-image-request, which checks it as the API handlers did and loads
/// its images through the service's codec. Image decoding errors keep
/// their kind, so each handler maps them as before.
pub fn decode_image_request(
    api: Api,
    request: &HttpRequest,
    service: &ImageService,
) -> Result<std::result::Result<DecodedImageRequest, ImageRequestRejection>> {
    // sdapi selects adapters by listing path, OpenAI by name.
    let files = &service.loras().files;
    let sdapi = matches!(api, Api::Txt2img | Api::Img2img);
    let listings = if sdapi { service.lora_listings() } else { Vec::new() };
    let names: Vec<&[u8]> = files.iter().map(|(name, _)| name.as_bytes()).collect();
    let paths: Vec<&[u8]> = listings.iter().map(|listing| listing.path.as_bytes()).collect();
    let content_type = request.header("content-type");
    // The request defaults go in; the decoded values come out.
    let mut decoder = ImageDecoder {
        service,
        request: ImageRequest::default(),
        loras: Vec::new(),
        failure: None,
    };
    let mut options = GufoImageOptions {
        width: decoder.request.width,
        height: decoder.request.height,
        strength: decoder.request.strength,
        ..GufoImageOptions::default()
    };
    let loras = Loras { names: &names, paths: &paths };
    // A panic is an internal failure, as Gufo's C boundary (`gufo_ffi::guard`)
    // reports it: with overflow checks, an sdapi side derived from an extreme
    // aspect ratio overflows `i32` in `size::other`, which release builds
    // wrap, as the C++ handler's `int` arithmetic did. The decoder's state is
    // discarded.
    let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let body = &request.body;
        gufo_image_request::decode(
            api,
            content_type.as_bytes(),
            body,
            &loras,
            &mut options,
            &mut decoder,
        )
    }))
    .unwrap_or(Err(Failure::Internal));
    if let Some(error) = decoder.failure {
        return Err(error);
    }
    match status {
        Ok(()) => {}
        Err(Failure::Rejected(status @ (400 | 404), message)) => {
            let message = String::from_utf8_lossy(&message).into_owned();
            return Ok(Err(ImageRequestRejection { status: status as u16, message }));
        }
        Err(Failure::Rejected(..)) => {
            return Err(Error::logic("image decoder rejected with a status it does not answer"));
        }
        // libstdc++'s `std::bad_alloc::what()`.
        Err(Failure::NoMemory) => return Err(Error::runtime("std::bad_alloc")),
        Err(Failure::MultipartInternal) => {
            return Err(Error::runtime("Rust multipart parser failed internally"));
        }
        Err(Failure::Stopped | Failure::Internal) => {
            return Err(Error::logic("image request decoder failed"));
        }
    }
    let mut generation = decoder.request;
    generation.width = options.width;
    generation.height = options.height;
    generation.steps = options.steps;
    generation.strength = options.strength;
    if options.has_guidance != 0 {
        generation.guidance_scale = Some(options.guidance_scale as f32);
    }
    generation.seed = if options.random_seed != 0 { random_image_seed() } else { options.seed };
    if options.default_loras != 0 {
        generation.loras = service.loras().defaults.clone();
    }
    for lora in &decoder.loras {
        let Some((name, _)) = files.get(lora.index) else {
            return Err(Error::logic("image decoder chose a missing adapter"));
        };
        // The decoder bounds every scale to 10 in magnitude, a float's
        // range.
        generation.loras.push(ImageLora { name: name.clone(), scale: lora.scale as f32 });
    }
    if options.init_from_upload != 0 {
        // Below full strength, the first upload is the start image; any
        // further images stay references.
        if generation.images.is_empty() {
            return Err(Error::logic("image decoder chose a missing upload"));
        }
        generation.init_image = Some(generation.images.remove(0));
    }
    let background = match options.background {
        gufo_image_request::BACKGROUND_AUTO => ImageBackground::Auto,
        gufo_image_request::BACKGROUND_OPAQUE => ImageBackground::Opaque,
        gufo_image_request::BACKGROUND_TRANSPARENT => ImageBackground::Transparent,
        _ => return Err(Error::logic("image decoder returned an unknown background")),
    };
    Ok(Ok(DecodedImageRequest { request: generation, count: options.count, background }))
}

/// `path.filename().string()`.
fn file_name(path: &Path) -> String {
    path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default()
}

/// `Decimal(float)`: the double its shortest text spells, so 0.8f reads
/// 0.8.
pub(crate) fn decimal(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// `Shortest(float)`: `std::to_chars` of a float without a format. The
/// shortest float digits name the same double ([`decimal`]), whose
/// shortest text has those digits.
pub(crate) fn shortest_f32(value: f32) -> String {
    gufo_core::json::format_number(decimal(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_core::text::ErrorKind;

    #[test]
    fn shortest_float_text() {
        for (value, expected) in [
            (1.0f32, "1"),
            (2.5, "2.5"),
            (0.8, "0.8"),
            (7.0, "7"),
            (0.1, "0.1"),
            (1e-5, "1e-05"),
            (1e20, "1e+20"),
            (123456.79, "123456.79"),
        ] {
            assert_eq!(shortest_f32(value), expected, "{value}");
        }
        assert_eq!(decimal(0.8), 0.8);
    }

    #[test]
    fn validate_image_request_bounds() {
        assert!(
            validate_image_request(&ImageRequest {
                prompt: "a red cube".into(),
                ..ImageRequest::default()
            })
            .is_ok()
        );
        let start = Image { width: 1, height: 1, rgba: vec![0; 4] };
        assert!(
            validate_image_request(&ImageRequest {
                init_image: Some(start.clone()),
                strength: 0.5,
                ..ImageRequest::default()
            })
            .is_ok()
        );
        for (invalid, message) in [
            (
                ImageRequest { width: 31, ..ImageRequest::default() },
                "image size must be multiples of 32",
            ),
            (
                ImageRequest { steps: 1, ..ImageRequest::default() },
                "image steps must be between 2 and 100",
            ),
            (
                ImageRequest {
                    loras: vec![ImageLora { name: "style".into(), scale: 10.5 }],
                    ..ImageRequest::default()
                },
                "LoRA scale must be finite",
            ),
            (
                ImageRequest { height: 8192, ..ImageRequest::default() },
                "image size must be multiples of 32",
            ),
            (
                ImageRequest {
                    negative_prompt: "x".repeat((64 << 10) + 1),
                    ..ImageRequest::default()
                },
                "negative_prompt exceeds 64 KiB",
            ),
            (
                ImageRequest { guidance_scale: Some(101.0), ..ImageRequest::default() },
                "guidance_scale must be from 0 to 100",
            ),
            (
                ImageRequest { guidance_scale: Some(f32::NAN), ..ImageRequest::default() },
                "guidance_scale must be from 0 to 100",
            ),
            (
                ImageRequest {
                    strength: 0.0,
                    init_image: Some(start.clone()),
                    ..ImageRequest::default()
                },
                "strength must be from 0.01 to 1",
            ),
            (
                ImageRequest { strength: 0.5, ..ImageRequest::default() },
                "strength below 1 requires an input image",
            ),
            (
                ImageRequest {
                    init_image: Some(Image { width: 2, ..start }),
                    ..ImageRequest::default()
                },
                "invalid RGBA image dimensions",
            ),
        ] {
            let error = validate_image_request(&invalid).expect_err(message);
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert!(error.message().starts_with(message), "{}", error.message());
        }
    }
}
