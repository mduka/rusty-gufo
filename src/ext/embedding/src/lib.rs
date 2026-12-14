//! The extension API's embedding contract (Gufo's `src/ext/embeddings.hpp`):
//! a loaded model declares what it serves ([`EmbeddingInfo`]) and embeds
//! one request's inputs per call ([`EmbeddingModel`]), reading their media
//! through the host ([`MediaReader`]). The host keeps the rest: the public
//! model ID and aliases, the checkpoint's named prompts, request decoding,
//! media downloads, admission, the result checks, metrics and the HTTP APIs.
//!
//! A crate of its own, apart from `gufo-ext-llm`'s engine: it needs no HIP,
//! so the serving layer stays without it.

#![forbid(unsafe_code)]

use std::sync::Arc;

/// Longest accepted input in tokens, including the surrounding markers: the
/// model's context window (`kMaxInputTokens`).
pub const MAX_INPUT_TOKENS: usize = 8192;
/// Most images of one request (`kMaxImages`).
pub const MAX_IMAGES: usize = 32;
/// Most audio clips of one request (`kMaxAudio`).
pub const MAX_AUDIO: usize = 32;
/// Most videos of one request (`kMaxVideos`).
pub const MAX_VIDEOS: usize = 32;
/// Most sampled frames over every video of one request (`kMaxVideoFrames`).
pub const MAX_VIDEO_FRAMES: usize = 64;
/// The pinned video processor's per-frame `max_soft_tokens`; frames accept
/// the image budgets (`kDefaultVideoSoftTokens`).
pub const DEFAULT_VIDEO_SOFT_TOKENS: u32 = 140;
/// Video soft tokens per request: 64 frames at the default budget, so a
/// larger budget accepts proportionally fewer frames
/// (`kMaxVideoSoftTokens`).
pub const MAX_VIDEO_SOFT_TOKENS: usize = MAX_VIDEO_FRAMES * DEFAULT_VIDEO_SOFT_TOKENS as usize;

/// The `max_soft_tokens` values an image or video frame budget may take
/// (`Gemma4ImageProcessor`'s, `image_processor.hpp`), the checkpoint's
/// default (`kDefaultImageSoftTokens`) and the largest
/// (`kMaxImageSoftTokens`).
pub const IMAGE_SOFT_TOKEN_BUDGETS: [u32; 5] = [70, 140, 280, 560, 1120];
pub const DEFAULT_IMAGE_SOFT_TOKENS: u32 = 280;
pub const MAX_IMAGE_SOFT_TOKENS: u32 = 1120;

/// A cancellation poll that the model may hand to other threads, such as
/// the batch of another request it shares a device pass with.
pub type CancellationCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Embeddings for one request, in input order (`EmbeddingBatch`). Each
/// vector is the model's full-width, L2-normalised output. The caller
/// applies any Matryoshka truncation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EmbeddingBatch {
    pub embeddings: Vec<Vec<f32>>,
    /// Tokens per input including the beginning and end markers, after any
    /// truncation.
    pub token_counts: Vec<usize>,
    /// Index of the offending input, set only with
    /// [`EmbeddingStatus::InputTooLong`].
    pub failed_index: usize,
    /// Total time the request spent blocked behind other requests, summed
    /// over every wait in the model, such as each batch of a split request.
    /// Time spent in a batch with other requests is not a wait. `None` when
    /// the model does not report it; set with every status where the model
    /// measured it.
    pub queue_ms: Option<f64>,
}

/// `EmbeddingPart::Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingPartType {
    Text,
    /// An image URL: a data URL or HTTPS.
    Image,
    /// An audio URL, or raw base64.
    Audio,
    /// A video URL, or raw base64.
    Video,
}

/// `EmbeddingPart`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingPart {
    pub kind: EmbeddingPartType,
    pub value: String,
}

impl EmbeddingPart {
    pub fn text(value: impl Into<String>) -> Self {
        Self { kind: EmbeddingPartType::Text, value: value.into() }
    }
}

/// One input: text, image, video and audio parts in order
/// (`EmbeddingInput`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbeddingInput {
    pub content: Vec<EmbeddingPart>,
}

/// The video processor controls of one request (`EmbeddingVideoOptions`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbeddingVideoOptions {
    pub fps: f64,
    pub max_frames: usize,
    pub timestamps: bool,
    pub truncate_overflow: bool,
    /// Per-frame vision budget, one of [`IMAGE_SOFT_TOKEN_BUDGETS`].
    pub max_soft_tokens: u32,
}

impl Default for EmbeddingVideoOptions {
    fn default() -> Self {
        Self {
            fps: 1.0,
            max_frames: 32,
            timestamps: false,
            truncate_overflow: false,
            max_soft_tokens: DEFAULT_VIDEO_SOFT_TOKENS,
        }
    }
}

/// Per-request choices that change how inputs are encoded
/// (`EmbeddingRequestOptions`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbeddingRequestOptions {
    /// Cut an input longer than [`MAX_INPUT_TOKENS`] to its first tokens,
    /// keeping the end marker, instead of refusing it. An input whose images
    /// would not fit whole is still refused.
    pub truncate: bool,
    /// `Gemma4ImageProcessor` `max_soft_tokens` for every image of the
    /// request, one of [`IMAGE_SOFT_TOKEN_BUDGETS`].
    pub image_soft_tokens: u32,
    pub video: EmbeddingVideoOptions,
}

impl Default for EmbeddingRequestOptions {
    fn default() -> Self {
        Self {
            truncate: false,
            image_soft_tokens: DEFAULT_IMAGE_SOFT_TOKENS,
            video: EmbeddingVideoOptions::default(),
        }
    }
}

/// How a call ended (`EmbeddingStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingStatus {
    Ok,
    Cancelled,
    InputTooLong,
    InvalidInput,
    InvalidAudioInput,
    InvalidVideoInput,
    Failed,
    /// The device failed a probe after an error. The service stays lost.
    DeviceLost,
}

/// The host's reading of the media parts of one request (`ReadImageUrl`,
/// `ReadAudioUrl`, `ReadVideoUrl`): a data URL, a download from a public
/// HTTPS address or, for audio and video, raw base64, all within one size
/// and time budget. The host reads, so its address policy holds for every
/// model; an error is a human-readable message about the client's input.
pub trait MediaReader {
    fn read_image(&mut self, url: &str) -> Result<Vec<u8>, String>;
    fn read_audio(&mut self, url: &str) -> Result<Vec<u8>, String>;
    fn read_video(&mut self, url: &str) -> Result<Vec<u8>, String>;
}

/// What a loaded model serves.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbeddingInfo {
    /// The public model ID when the operator names none.
    pub model_id: String,
    /// Further names requests may give the model, such as its family's name;
    /// accepted, but not listed.
    pub aliases: Vec<String>,
    /// The model admits requests itself, so they run in it at once:
    /// EmbeddingGemma 2 prepares each request's inputs on its caller's thread
    /// and shares device batches between them. Otherwise the host admits one
    /// request at a time.
    pub concurrent: bool,
}

/// A loaded embedding model (`EmbeddingRunner`). Requests may come from
/// several threads; [`EmbeddingInfo::concurrent`] says whether the host lets
/// them in together.
pub trait EmbeddingModel: Send + Sync {
    fn info(&self) -> &EmbeddingInfo;

    /// Embeds `inputs` as one request into `batch`, which the host resets
    /// first (`EmbedInputs`). Any other status than
    /// [`EmbeddingStatus::Ok`] says why not, with `error` a human-readable
    /// message and, for [`EmbeddingStatus::InputTooLong`],
    /// `batch.failed_index` the input. `media` reads the inputs' image, video
    /// and audio parts; `is_cancelled` is polled during the work.
    fn embed(
        &self,
        inputs: &[EmbeddingInput],
        request: &EmbeddingRequestOptions,
        media: &mut dyn MediaReader,
        is_cancelled: Option<&CancellationCheck>,
        batch: &mut EmbeddingBatch,
        error: &mut String,
    ) -> EmbeddingStatus;
}
