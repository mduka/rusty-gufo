//! EmbeddingGemma 2 as an embedding model of `gufo serve embedding` (Gufo's
//! `EmbeddingGemma2Runner`, `provider.cpp`): each request's inputs are
//! read, preprocessed, framed and tokenized on its caller's thread, checked
//! against the context window, and then join the encoder's shared device
//! batches, so the host lets requests in together.

use std::path::Path;

use gufo_core::image::decode_image;
use gufo_ext_embedding::{
    CancellationCheck, EmbeddingBatch, EmbeddingInfo, EmbeddingInput, EmbeddingModel,
    EmbeddingPartType, EmbeddingRequestOptions, EmbeddingStatus, EmbeddingVideoOptions, MAX_AUDIO,
    MAX_IMAGES, MAX_INPUT_TOKENS, MAX_VIDEO_FRAMES, MAX_VIDEO_SOFT_TOKENS, MAX_VIDEOS, MediaReader,
};

use crate::audio_decoder::decode_audio;
use crate::audio_processor::{
    AudioFeatures, AudioProcessError, SequenceAudio, process_audio, validate_audio_processor,
};
use crate::batch_scheduler::{EncoderSequence, SequenceImage};
use crate::config::{
    AUDIO_TOKEN, AUDIO_TOKEN_ID, BEGIN_AUDIO_TOKEN, BEGIN_IMAGE_TOKEN, END_AUDIO_TOKEN,
    END_IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID,
};
use crate::encoder::{EncoderRuntime, MAX_SEQUENCE_TOKENS};
use crate::image_processor::{self, ImagePatches, validate_image_processor};
use crate::tokenizer::Tokenizer;
use crate::video_processor::{
    self, VideoError, VideoOptions, frame_video, process_video, validate_video_processor,
};

// The contract's input limit is the model's context window, and its soft
// token budgets are the image and video processors'.
const _: () = assert!(MAX_INPUT_TOKENS == MAX_SEQUENCE_TOKENS);
const _: () = {
    use gufo_ext_embedding as ext;
    assert!(ext::DEFAULT_IMAGE_SOFT_TOKENS == image_processor::DEFAULT_IMAGE_SOFT_TOKENS);
    assert!(ext::MAX_IMAGE_SOFT_TOKENS == image_processor::MAX_IMAGE_SOFT_TOKENS);
    assert!(ext::DEFAULT_VIDEO_SOFT_TOKENS == video_processor::DEFAULT_VIDEO_SOFT_TOKENS);
    let (contract, model) =
        (ext::IMAGE_SOFT_TOKEN_BUDGETS, image_processor::IMAGE_SOFT_TOKEN_BUDGETS);
    assert!(contract.len() == model.len());
    let mut i = 0;
    while i < model.len() {
        assert!(contract[i] == model[i]);
        i += 1;
    }
};

/// The model ID requests name by default.
pub const MODEL_ID: &str = "embeddinggemma-2";

/// What the model serves: its ID. Requests prepare their inputs on their
/// own threads and share the encoder's device batches, so the host lets
/// them in together.
pub fn info() -> EmbeddingInfo {
    EmbeddingInfo { model_id: MODEL_ID.into(), aliases: Vec::new(), concurrent: true }
}

/// EmbeddingGemma 2 loaded for serving.
pub struct EmbeddingGemma2 {
    info: EmbeddingInfo,
    native: Native,
}

impl EmbeddingGemma2 {
    /// Loads the tokenizer, then uploads and tunes the encoder. Media
    /// processor settings the model does not support refuse only the inputs
    /// that need them.
    pub fn load(model_root: &Path) -> Result<Self, String> {
        let tokenizer = Tokenizer::load(model_root)
            .map_err(|error| format!("embedding tokenizer failed to load: {error}"))?;
        let image_processor_error = validate_image_processor(model_root).err().unwrap_or_default();
        let audio_processor_error = validate_audio_processor(model_root).err().unwrap_or_default();
        let video_processor_error = validate_video_processor(model_root).err().unwrap_or_default();
        let encoder = EncoderRuntime::create(model_root)
            .map_err(|error| format!("embedding encoder failed to load: {error}"))?;
        let native = Native {
            tokenizer,
            encoder,
            image_processor_error,
            audio_processor_error,
            video_processor_error,
        };
        Ok(Self { info: info(), native })
    }
}

impl EmbeddingModel for EmbeddingGemma2 {
    fn info(&self) -> &EmbeddingInfo {
        &self.info
    }

    fn embed(
        &self,
        inputs: &[EmbeddingInput],
        request: &EmbeddingRequestOptions,
        media: &mut dyn MediaReader,
        is_cancelled: Option<&CancellationCheck>,
        batch: &mut EmbeddingBatch,
        error: &mut String,
    ) -> EmbeddingStatus {
        embed_inputs(&self.native, inputs, request, media, is_cancelled, batch, error)
    }
}

/// The tokenizer, media preprocessing and encoder as [`embed_inputs`] uses
/// them: the model's, or a fake one in the tests, which run without a
/// device.
trait Engine {
    /// Longest vocabulary entry in bytes of normalised text.
    fn max_token_bytes(&self) -> usize;
    /// Token IDs of `text` with the `<bos>` and `<eos>` markers.
    fn encode(&self, text: &str) -> Vec<u32>;
    /// Like `encode`, cut to `max_tokens` before the `<eos>`.
    fn encode_truncated(&self, text: &str, max_tokens: usize) -> Vec<u32>;
    fn supports_vision(&self) -> bool;
    fn supports_video(&self) -> bool;
    fn supports_audio(&self) -> bool;
    /// Why the checkpoint's image processor settings are unsupported; empty
    /// when they are supported.
    fn image_processor_error(&self) -> &str;
    /// Why the checkpoint's audio feature extractor is unsupported; empty
    /// when it is supported.
    fn audio_processor_error(&self) -> &str;
    /// Why the checkpoint's video processor settings are unsupported; empty
    /// when they are supported.
    fn video_processor_error(&self) -> &str;
    /// Decodes and preprocesses an encoded image at a soft-token budget of
    /// the image processor's.
    fn process_image(&self, bytes: &[u8], max_soft_tokens: u32) -> Result<ImagePatches, String>;
    /// Decodes an encoded video and preprocesses at most `frame_budget`
    /// sampled frames holding at most `soft_token_budget` soft tokens,
    /// repeats included: the text that frames them (`FrameVideo`) and their
    /// patches.
    fn process_video(
        &self,
        bytes: &[u8],
        options: &EmbeddingVideoOptions,
        is_cancelled: Option<&CancellationCheck>,
        frame_budget: usize,
        soft_token_budget: usize,
    ) -> Result<(String, Vec<ImagePatches>), VideoError>;
    /// Decodes and preprocesses an encoded audio clip; features without soft
    /// tokens for a clip too short to embed.
    fn process_audio(
        &self,
        bytes: &[u8],
        is_cancelled: Option<&CancellationCheck>,
    ) -> Result<AudioFeatures, String>;
    /// One embedding per sequence; `is_cancelled` is polled before each
    /// device batch. A call that reaches the batch scheduler sets
    /// `queue_ms` to its time queued behind other calls, whatever the
    /// outcome.
    fn embed(
        &self,
        sequences: Vec<EncoderSequence>,
        is_cancelled: Option<CancellationCheck>,
        queue_ms: &mut Option<f64>,
    ) -> Result<Vec<Vec<f32>>, String>;
    /// True once a device failure was confirmed by a probe.
    fn device_lost(&self) -> bool;
}

/// The tokenizer, the media processors' settings and the GPU encoder, which
/// shares device batches between concurrent requests itself.
struct Native {
    tokenizer: Tokenizer,
    encoder: EncoderRuntime,
    image_processor_error: String,
    audio_processor_error: String,
    video_processor_error: String,
}

impl Engine for Native {
    fn max_token_bytes(&self) -> usize {
        self.tokenizer.max_token_bytes()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text.as_bytes(), true)
    }

    fn encode_truncated(&self, text: &str, max_tokens: usize) -> Vec<u32> {
        self.tokenizer.encode_truncated(text.as_bytes(), max_tokens)
    }

    fn supports_vision(&self) -> bool {
        self.encoder.config().supported_vision
    }

    fn supports_video(&self) -> bool {
        self.encoder.config().supported_video
    }

    fn supports_audio(&self) -> bool {
        self.encoder.config().supported_audio
    }

    fn image_processor_error(&self) -> &str {
        &self.image_processor_error
    }

    fn audio_processor_error(&self) -> &str {
        &self.audio_processor_error
    }

    fn video_processor_error(&self) -> &str {
        &self.video_processor_error
    }

    fn process_image(&self, bytes: &[u8], max_soft_tokens: u32) -> Result<ImagePatches, String> {
        let image = decode_image(bytes).map_err(|e| e.message().to_owned())?;
        image_processor::process_image(&image, max_soft_tokens)
    }

    fn process_video(
        &self,
        bytes: &[u8],
        options: &EmbeddingVideoOptions,
        is_cancelled: Option<&CancellationCheck>,
        frame_budget: usize,
        soft_token_budget: usize,
    ) -> Result<(String, Vec<ImagePatches>), VideoError> {
        let options = VideoOptions {
            fps: options.fps,
            max_frames: options.max_frames,
            timestamps: options.timestamps,
            truncate_overflow: options.truncate_overflow,
            max_soft_tokens: options.max_soft_tokens,
        };
        let cancelled = is_cancelled.map(|check| move || check());
        let poll = cancelled.as_ref().map(|c| c as &dyn Fn() -> bool);
        let frames = process_video(bytes, &options, poll, frame_budget, soft_token_budget)?;
        let text = frame_video(&frames, &options);
        Ok((text, frames.into_iter().map(|frame| frame.patches).collect()))
    }

    fn process_audio(
        &self,
        bytes: &[u8],
        is_cancelled: Option<&CancellationCheck>,
    ) -> Result<AudioFeatures, String> {
        let cancelled = is_cancelled.map(|check| move || check());
        let poll = cancelled.as_ref().map(|c| c as &dyn Fn() -> bool);
        let waveform = decode_audio(bytes, poll).map_err(|e| e.to_string())?;
        process_audio(&waveform, 0, poll).map_err(|e| match e {
            AudioProcessError::Invalid(message) => message,
            AudioProcessError::Cancelled => e.to_string(),
        })
    }

    fn embed(
        &self,
        sequences: Vec<EncoderSequence>,
        is_cancelled: Option<CancellationCheck>,
        queue_ms: &mut Option<f64>,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.encoder.embed_multimodal(sequences, is_cancelled, queue_ms)
    }

    fn device_lost(&self) -> bool {
        self.encoder.device_lost()
    }
}

/// `EmbedInputs`: tokenizes before joining the encoder's queue, so a large
/// request does not block other requests that are ready to run.
fn embed_inputs(
    engine: &impl Engine,
    inputs: &[EmbeddingInput],
    request: &EmbeddingRequestOptions,
    media: &mut dyn MediaReader,
    is_cancelled: Option<&CancellationCheck>,
    batch: &mut EmbeddingBatch,
    error: &mut String,
) -> EmbeddingStatus {
    let cancelled = || is_cancelled.is_some_and(|cancelled| cancelled());
    let mut sequences = Vec::with_capacity(inputs.len());
    let byte_limit = MAX_INPUT_TOKENS.saturating_mul(engine.max_token_bytes());
    let mut image_count = 0;
    let mut audio_count = 0;
    let mut video_count = 0;
    let mut video_frames = 0;
    let mut video_soft_tokens = 0;
    for (index, input) in inputs.iter().enumerate() {
        if cancelled() {
            return EmbeddingStatus::Cancelled;
        }
        let mut sequence =
            EncoderSequence { is_cancelled: is_cancelled.cloned(), ..EncoderSequence::default() };
        let mut text = String::new();
        // Use the tokenizer once for the complete input, preserving BPE
        // merges across adjacent text parts and the reference BOS/EOS
        // framing.
        for part in &input.content {
            if cancelled() {
                return EmbeddingStatus::Cancelled;
            }
            match part.kind {
                EmbeddingPartType::Text => text.push_str(&part.value),
                EmbeddingPartType::Video => {
                    let processor_error = engine.video_processor_error();
                    if !engine.supports_video() || !processor_error.is_empty() {
                        *error = if processor_error.is_empty() {
                            "unsupported embedding vision configuration".into()
                        } else {
                            processor_error.to_owned()
                        };
                        return EmbeddingStatus::InvalidVideoInput;
                    }
                    let processed = (|| {
                        video_count += 1;
                        if video_count > MAX_VIDEOS {
                            return Err(VideoError::Invalid(
                                "embedding requests accept at most 32 videos".into(),
                            ));
                        }
                        let bytes = media.read_video(&part.value).map_err(VideoError::Invalid)?;
                        let (framing, frames) = engine.process_video(
                            &bytes,
                            &request.video,
                            is_cancelled,
                            MAX_VIDEO_FRAMES - video_frames,
                            MAX_VIDEO_SOFT_TOKENS - video_soft_tokens,
                        )?;
                        video_frames += frames.len();
                        if video_frames > MAX_VIDEO_FRAMES {
                            return Err(VideoError::Invalid(
                                "embedding requests accept at most 64 sampled video frames".into(),
                            ));
                        }
                        video_soft_tokens +=
                            frames.iter().map(ImagePatches::soft_tokens).sum::<usize>();
                        Ok((framing, frames))
                    })();
                    match processed {
                        Ok((framing, frames)) => {
                            text.push_str(&framing);
                            sequence.images.extend(frames.into_iter().map(|patches| {
                                SequenceImage { offset: 0, patches, token_id: VIDEO_TOKEN_ID }
                            }));
                        }
                        Err(VideoError::Library(failure)) => {
                            *error = failure;
                            return EmbeddingStatus::Failed;
                        }
                        Err(VideoError::Invalid(failure)) => {
                            if cancelled() {
                                return EmbeddingStatus::Cancelled;
                            }
                            *error = failure;
                            return EmbeddingStatus::InvalidVideoInput;
                        }
                    }
                }
                EmbeddingPartType::Audio => {
                    let processor_error = engine.audio_processor_error();
                    if !engine.supports_audio() || !processor_error.is_empty() {
                        *error = if processor_error.is_empty() {
                            "unsupported embedding audio configuration".into()
                        } else {
                            processor_error.to_owned()
                        };
                        return EmbeddingStatus::InvalidAudioInput;
                    }
                    audio_count += 1;
                    if audio_count > MAX_AUDIO {
                        *error = "embedding requests accept at most 32 audio clips".into();
                        return EmbeddingStatus::InvalidAudioInput;
                    }
                    let processed = media
                        .read_audio(&part.value)
                        .and_then(|bytes| engine.process_audio(&bytes, is_cancelled));
                    let features = match processed {
                        Ok(features) => features,
                        Err(failure) => {
                            if cancelled() {
                                return EmbeddingStatus::Cancelled;
                            }
                            *error = failure;
                            return EmbeddingStatus::InvalidAudioInput;
                        }
                    };
                    let soft_tokens = features.soft_tokens();
                    if soft_tokens == 0 {
                        *error = "embedding audio needs at least 161 samples at 16 kHz".into();
                        return EmbeddingStatus::InvalidAudioInput;
                    }
                    text.push_str(BEGIN_AUDIO_TOKEN);
                    for _ in 0..soft_tokens {
                        text.push_str(AUDIO_TOKEN);
                    }
                    text.push_str(END_AUDIO_TOKEN);
                    sequence.audio.push(SequenceAudio { offset: 0, features });
                }
                EmbeddingPartType::Image => {
                    if !engine.supports_vision() {
                        *error = "unsupported embedding vision configuration".into();
                        return EmbeddingStatus::InvalidInput;
                    }
                    let processor_error = engine.image_processor_error();
                    if !processor_error.is_empty() {
                        *error = processor_error.to_owned();
                        return EmbeddingStatus::InvalidInput;
                    }
                    image_count += 1;
                    if image_count > MAX_IMAGES {
                        *error = "embedding requests accept at most 32 images".into();
                        return EmbeddingStatus::InvalidInput;
                    }
                    let processed = media
                        .read_image(&part.value)
                        .and_then(|bytes| engine.process_image(&bytes, request.image_soft_tokens));
                    let patches = match processed {
                        Ok(patches) => patches,
                        Err(failure) => {
                            *error = failure;
                            return EmbeddingStatus::InvalidInput;
                        }
                    };
                    text.push_str(BEGIN_IMAGE_TOKEN);
                    for _ in 0..patches.soft_tokens() {
                        text.push_str(IMAGE_TOKEN);
                    }
                    text.push_str(END_IMAGE_TOKEN);
                    sequence.images.push(SequenceImage {
                        offset: 0,
                        patches,
                        token_id: IMAGE_TOKEN_ID,
                    });
                }
            }
            if !request.truncate && text.len() > byte_limit {
                batch.failed_index = index;
                return EmbeddingStatus::InputTooLong;
            }
        }
        let has_media = !sequence.images.is_empty() || !sequence.audio.is_empty();
        // A text-only input reads just the bytes its kept tokens can span.
        // An input with images keeps every placeholder: one ending past the
        // bytes the kept tokens can span cannot fit, and text after the last
        // image is bounded like a text-only input.
        if request.truncate && has_media && text.len() / 2 > byte_limit {
            let end = [text.rfind(END_IMAGE_TOKEN), text.rfind(END_AUDIO_TOKEN)]
                .into_iter()
                .flatten()
                .max();
            if end.is_none_or(|end| end + END_IMAGE_TOKEN.len() > byte_limit) {
                batch.failed_index = index;
                return EmbeddingStatus::InputTooLong;
            }
            truncate_bytes(&mut text, 2 * byte_limit);
        }
        sequence.tokens = if request.truncate && !has_media {
            engine.encode_truncated(&text, MAX_INPUT_TOKENS)
        } else {
            engine.encode(&text)
        };
        // Validate after joining and tokenizing: a literal placeholder may
        // straddle adjacent text parts. It must never capture another image's
        // features or leave an unfilled image token in the text backbone.
        let count = |token: u32| sequence.tokens.iter().filter(|&&t| t == token).count();
        if !sequence.images.is_empty() {
            for token in [IMAGE_TOKEN_ID, VIDEO_TOKEN_ID] {
                let expected: usize = sequence
                    .images
                    .iter()
                    .filter(|image| image.token_id == token)
                    .map(|image| image.patches.soft_tokens())
                    .sum();
                if count(token) != expected {
                    *error = "text must not contain image/video placeholders when vision inputs \
                              are supplied"
                        .into();
                    return if token == VIDEO_TOKEN_ID {
                        EmbeddingStatus::InvalidVideoInput
                    } else {
                        EmbeddingStatus::InvalidInput
                    };
                }
            }
        }
        if !sequence.audio.is_empty()
            && count(AUDIO_TOKEN_ID)
                != sequence.audio.iter().map(|clip| clip.features.soft_tokens()).sum::<usize>()
        {
            *error = "text must not contain audio placeholders when audio is supplied".into();
            return EmbeddingStatus::InvalidAudioInput;
        }
        if request.truncate && sequence.tokens.len() > MAX_INPUT_TOKENS {
            let last_video = sequence.tokens.iter().rposition(|&t| t == VIDEO_TOKEN_ID);
            if last_video.is_some_and(|last| last + 2 > MAX_INPUT_TOKENS - 1) {
                batch.failed_index = index;
                return EmbeddingStatus::InputTooLong;
            }
            let last_audio = sequence.tokens.iter().rposition(|&t| t == AUDIO_TOKEN_ID);
            if !sequence.audio.is_empty()
                && last_audio.is_some_and(|last| last + 2 > MAX_INPUT_TOKENS - 1)
            {
                batch.failed_index = index;
                return EmbeddingStatus::InputTooLong;
            }
            let placeholder =
                if sequence.images.is_empty() { AUDIO_TOKEN_ID } else { IMAGE_TOKEN_ID };
            let _ = truncate_keeping_images(&mut sequence.tokens, MAX_INPUT_TOKENS, placeholder);
        }
        if sequence.tokens.len() > MAX_INPUT_TOKENS {
            batch.failed_index = index;
            return EmbeddingStatus::InputTooLong;
        }
        let mut cursor = 0;
        for image in &mut sequence.images {
            while cursor < sequence.tokens.len() && sequence.tokens[cursor] != image.token_id {
                cursor += 1;
            }
            image.offset = cursor;
            cursor += image.patches.soft_tokens();
        }
        cursor = 0;
        for clip in &mut sequence.audio {
            while cursor < sequence.tokens.len() && sequence.tokens[cursor] != AUDIO_TOKEN_ID {
                cursor += 1;
            }
            clip.offset = cursor;
            cursor += clip.features.soft_tokens();
        }
        batch.token_counts.push(sequence.tokens.len());
        sequences.push(sequence);
    }
    match engine.embed(sequences, is_cancelled.cloned(), &mut batch.queue_ms) {
        Ok(embeddings) => {
            batch.embeddings = embeddings;
            EmbeddingStatus::Ok
        }
        Err(message) => {
            *error = message;
            if engine.device_lost() {
                EmbeddingStatus::DeviceLost
            } else if cancelled() {
                EmbeddingStatus::Cancelled
            } else {
                EmbeddingStatus::Failed
            }
        }
    }
}

/// `TruncateKeepingImages`: cuts `tokens` (an encoding that ends in one
/// `<eos>`) to `max_tokens` by dropping content tokens before the `<eos>`.
/// Returns false, leaving `tokens` unchanged, when the cut would drop an
/// `image_token` or the end-of-image marker right after the last one.
fn truncate_keeping_images(tokens: &mut Vec<u32>, max_tokens: usize, image_token: u32) -> bool {
    if tokens.len() <= max_tokens {
        return true;
    }
    if max_tokens < 2 {
        return false;
    }
    // Keep the first tokens and the final <eos>. The last image placeholder
    // and the end-of-image marker after it must both stay.
    let keep = max_tokens - 1;
    let image_end =
        tokens.iter().rposition(|&token| token == image_token).map_or(0, |last| last + 2);
    if image_end > keep {
        return false;
    }
    let end = tokens.len() - 1;
    tokens.drain(keep..end);
    true
}

/// `std::string::resize` to fewer bytes, which may cut inside a character;
/// the cut stays far from the kept tokens, so its replacement characters are
/// never encoded into them.
fn truncate_bytes(text: &mut String, len: usize) {
    let mut bytes = std::mem::take(text).into_bytes();
    bytes.truncate(len);
    *text = String::from_utf8_lossy(&bytes).into_owned();
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use gufo_ext_embedding::EmbeddingPart;

    use super::*;

    /// Tokenizing before the device, the byte and token limits, and the
    /// status a failed encode maps to.
    struct FakeEngine {
        lost: AtomicBool,
        fail: bool,
        sequences: Mutex<Vec<Vec<u32>>>,
        /// What `process_video` reports; `None` without video support.
        video: Option<VideoError>,
    }

    fn engine(fail: bool, video: Option<VideoError>) -> FakeEngine {
        FakeEngine { lost: AtomicBool::new(false), fail, sequences: Mutex::default(), video }
    }

    impl Engine for FakeEngine {
        fn max_token_bytes(&self) -> usize {
            4
        }

        fn encode(&self, text: &str) -> Vec<u32> {
            // One token per word between the markers.
            let mut ids = vec![2];
            ids.extend(text.split(' ').map(|word| word.len() as u32));
            ids.push(1);
            ids
        }

        fn encode_truncated(&self, text: &str, max_tokens: usize) -> Vec<u32> {
            let mut ids = self.encode(text);
            if ids.len() > max_tokens && max_tokens >= 2 {
                let end = ids.len() - 1;
                ids.drain(max_tokens - 1..end);
            }
            ids
        }

        fn supports_vision(&self) -> bool {
            false
        }

        fn supports_video(&self) -> bool {
            self.video.is_some()
        }

        fn supports_audio(&self) -> bool {
            false
        }

        fn image_processor_error(&self) -> &str {
            ""
        }

        fn audio_processor_error(&self) -> &str {
            ""
        }

        fn video_processor_error(&self) -> &str {
            ""
        }

        fn process_image(&self, _: &[u8], _: u32) -> Result<ImagePatches, String> {
            Err("no images".into())
        }

        fn process_video(
            &self,
            _: &[u8],
            _: &EmbeddingVideoOptions,
            _: Option<&CancellationCheck>,
            _: usize,
            _: usize,
        ) -> Result<(String, Vec<ImagePatches>), VideoError> {
            Err(self.video.clone().unwrap_or_else(|| VideoError::Invalid("no video".into())))
        }

        fn process_audio(
            &self,
            _: &[u8],
            _: Option<&CancellationCheck>,
        ) -> Result<AudioFeatures, String> {
            Err("no audio".into())
        }

        fn embed(
            &self,
            sequences: Vec<EncoderSequence>,
            is_cancelled: Option<CancellationCheck>,
            _: &mut Option<f64>,
        ) -> Result<Vec<Vec<f32>>, String> {
            *self.sequences.lock().unwrap() = sequences.iter().map(|s| s.tokens.clone()).collect();
            if is_cancelled.is_some_and(|cancelled| cancelled()) {
                return Err("embedding_gemma2: request cancelled".into());
            }
            if self.fail {
                self.lost.store(true, Ordering::SeqCst);
                return Err("embedding_gemma2: GPU device lost: reset".into());
            }
            Ok(sequences.iter().map(|_| vec![1.0, 0.0]).collect())
        }

        fn device_lost(&self) -> bool {
            self.lost.load(Ordering::SeqCst)
        }
    }

    /// Media the host reads: every URL is three zero bytes, except those
    /// starting with `bad:`, which the host refuses with the rest.
    struct Media;

    impl Media {
        fn read(url: &str) -> Result<Vec<u8>, String> {
            match url.strip_prefix("bad:") {
                Some(message) => Err(message.to_owned()),
                None => Ok(vec![0; 3]),
            }
        }
    }

    impl MediaReader for Media {
        fn read_image(&mut self, url: &str) -> Result<Vec<u8>, String> {
            Self::read(url)
        }

        fn read_audio(&mut self, url: &str) -> Result<Vec<u8>, String> {
            Self::read(url)
        }

        fn read_video(&mut self, url: &str) -> Result<Vec<u8>, String> {
            Self::read(url)
        }
    }

    struct Outcome {
        status: EmbeddingStatus,
        batch: EmbeddingBatch,
        error: String,
    }

    fn run(
        engine: &FakeEngine,
        inputs: &[EmbeddingInput],
        is_cancelled: Option<&CancellationCheck>,
    ) -> Outcome {
        let mut batch = EmbeddingBatch::default();
        let mut error = String::new();
        let request = EmbeddingRequestOptions::default();
        let status = embed_inputs(
            engine,
            inputs,
            &request,
            &mut Media,
            is_cancelled,
            &mut batch,
            &mut error,
        );
        Outcome { status, batch, error }
    }

    fn texts(texts: &[&str]) -> Vec<EmbeddingInput> {
        texts
            .iter()
            .map(|text| EmbeddingInput { content: vec![EmbeddingPart::text(*text)] })
            .collect()
    }

    fn video(url: &str) -> Vec<EmbeddingInput> {
        let part = EmbeddingPart { kind: EmbeddingPartType::Video, value: url.into() };
        vec![EmbeddingInput { content: vec![part] }]
    }

    #[test]
    fn inputs_are_tokenized_and_bounded_before_the_device() {
        let engine = engine(false, None);
        let outcome = run(&engine, &texts(&["a bb", "ccc"]), None);
        assert_eq!(outcome.status, EmbeddingStatus::Ok);
        assert_eq!(
            *engine.sequences.lock().unwrap(),
            vec![vec![2, 1, 2, 1], vec![2, 3, 1]],
            "texts are tokenized with their markers"
        );
        assert_eq!(outcome.batch.token_counts, [4, 3]);
        assert_eq!(outcome.batch.embeddings.len(), 2);

        // Longer than 8,192 tokens of at most four bytes: refused
        // untokenized.
        let engine = self::engine(false, None);
        let oversized = "x".repeat(8192 * 4 + 1);
        let outcome = run(&engine, &texts(&["ok", &oversized]), None);
        assert_eq!(
            (outcome.status, outcome.batch.failed_index),
            (EmbeddingStatus::InputTooLong, 1)
        );
        assert!(engine.sequences.lock().unwrap().is_empty(), "nothing reached the device");
        // 8,191 words and the markers: one token too many.
        let words = vec!["y"; 8191].join(" ");
        let outcome = run(&engine, &texts(&[&words]), None);
        assert_eq!(
            (outcome.status, outcome.batch.failed_index),
            (EmbeddingStatus::InputTooLong, 0)
        );
        let words = vec!["y"; 8190].join(" ");
        assert_eq!(run(&engine, &texts(&[&words]), None).status, EmbeddingStatus::Ok);
    }

    #[test]
    fn cancellation_and_a_lost_device_end_the_request() {
        let engine = engine(false, None);
        let always: CancellationCheck = Arc::new(|| true);
        let outcome = run(&engine, &texts(&["x"]), Some(&always));
        assert_eq!(outcome.status, EmbeddingStatus::Cancelled);
        assert!(engine.sequences.lock().unwrap().is_empty(), "cancelled before the device");

        let lost = self::engine(true, None);
        let outcome = run(&lost, &texts(&["x"]), None);
        assert_eq!(outcome.status, EmbeddingStatus::DeviceLost);
        assert_eq!(outcome.error, "embedding_gemma2: GPU device lost: reset");
    }

    /// Video without the model's support is refused; a video it cannot read
    /// or decode is the client's error, missing video libraries the
    /// server's.
    #[test]
    fn video_failures() {
        let outcome = run(&engine(false, None), &video("AAAA"), None);
        assert_eq!(outcome.status, EmbeddingStatus::InvalidVideoInput);
        assert_eq!(outcome.error, "unsupported embedding vision configuration");

        let invalid =
            engine(false, Some(VideoError::Invalid("embedding video has no video stream".into())));
        let outcome = run(&invalid, &video("AAAA"), None);
        assert_eq!(outcome.status, EmbeddingStatus::InvalidVideoInput);
        assert_eq!(outcome.error, "embedding video has no video stream");
        let outcome = run(&invalid, &video("bad:unsupported video media type"), None);
        assert_eq!(outcome.status, EmbeddingStatus::InvalidVideoInput);
        assert_eq!(outcome.error, "unsupported video media type");

        let missing = engine(
            false,
            Some(VideoError::Library(
                "cannot load runtime library libavformat.so.62: not found".into(),
            )),
        );
        let outcome = run(&missing, &video("AAAA"), None);
        assert_eq!(outcome.status, EmbeddingStatus::Failed);
        assert_eq!(outcome.error, "cannot load runtime library libavformat.so.62: not found");
    }

    /// The cut for inputs with images: 2 = <bos>, 1 = <eos>, 9 = image
    /// placeholder, 8 = end-of-image marker, 5 = text.
    #[test]
    fn truncation_keeps_images_whole() {
        let mut text = vec![2, 5, 5, 5, 5, 5, 1];
        assert!(truncate_keeping_images(&mut text, 4, 9) && text == [2, 5, 5, 1]);
        let mut image = vec![2, 5, 9, 9, 8, 5, 5, 5, 1];
        assert!(truncate_keeping_images(&mut image, 6, 9) && image == [2, 5, 9, 9, 8, 1]);
        let mut marker = vec![2, 5, 9, 9, 8, 5, 5, 5, 1];
        assert!(
            !truncate_keeping_images(&mut marker, 5, 9) && marker == [2, 5, 9, 9, 8, 5, 5, 5, 1]
        );
        let mut inside = vec![2, 9, 9, 9, 8, 5, 1];
        assert!(!truncate_keeping_images(&mut inside, 3, 9));
        let mut fits = vec![2, 9, 8, 1];
        assert!(truncate_keeping_images(&mut fits, 4, 9) && fits == [2, 9, 8, 1]);
    }
}
