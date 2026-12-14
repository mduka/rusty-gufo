//! Qwen3-ASR as a speech recognition model of `gufo serve asr` and `gufo
//! transcribe` (Gufo's `TranscriptionHipRuntime`): the transcriber admits
//! requests per audio chunk itself, so the host lets them in together.

use std::path::Path;

use gufo_ext_asr::{
    AsrInfo, AsrModel, TextSink, TranscriptionError, TranscriptionRequest, TranscriptionResult,
    TranscriptionTimings,
};

use crate::config::ModelConfig;
use crate::transcriber::{Audio, Request, Transcriber};

/// The model ID requests name by default.
pub const MODEL_ID: &str = "qwen3-asr-1.7b";
/// The family's name, which Gufo accepts for every Qwen3-ASR server.
pub const FAMILY: &str = "qwen3-asr";

/// What the model serves: its ID, which requests may also give when the
/// operator names another, and the family's name. The transcriber admits
/// requests per audio chunk itself.
pub fn info() -> AsrInfo {
    AsrInfo {
        model_id: MODEL_ID.into(),
        aliases: vec![FAMILY.into(), MODEL_ID.into()],
        concurrent: true,
    }
}

/// Whether `model_root` holds the supported 1.7B checkpoint
/// (`LoadModelConfigFromPath` + `IsSupportedModelConfig`).
pub fn probe(model_root: &Path) -> bool {
    ModelConfig::load(model_root).is_ok_and(|config| config.is_supported())
}

pub struct Qwen3Asr {
    info: AsrInfo,
    transcriber: Transcriber,
}

impl Qwen3Asr {
    /// Loads the checkpoint for prompts plus generated tokens of up to
    /// `context` tokens per chunk.
    pub fn load(model_root: &Path, context: usize) -> Result<Self, String> {
        let transcriber = Transcriber::load(model_root, context)?;
        Ok(Self { info: info(), transcriber })
    }
}

impl AsrModel for Qwen3Asr {
    fn info(&self) -> &AsrInfo {
        &self.info
    }

    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        // The APIs never send both or neither; C++ checks this after
        // admission, with this message.
        let audio = match (request.wav.is_empty(), request.pcm16k.is_empty()) {
            (false, true) => Audio::Wav(&request.wav),
            (true, false) => Audio::Pcm16k(&request.pcm16k),
            _ => return Err("Qwen3-ASR requires exactly one audio source".into()),
        };
        let transcription = self
            .transcriber
            .transcribe(
                &Request {
                    audio,
                    context: &request.context,
                    language: request.language.as_deref(),
                    max_new_tokens: request.max_new_tokens,
                },
                is_cancelled,
                on_text,
            )
            .map_err(|error| TranscriptionError {
                message: error.message,
                invalid_audio: error.invalid_audio,
                queue_ms: error.queue_ms,
            })?;
        let timings = transcription.timings;
        Ok(TranscriptionResult {
            language: transcription.language,
            text: transcription.text,
            decoded: String::from_utf8_lossy(&transcription.decoded).into_owned(),
            generated_ids: transcription.generated_ids,
            sample_rate: transcription.sample_rate,
            audio_samples: transcription.audio_samples,
            mel_frames: transcription.mel_frames,
            audio_tokens: transcription.audio_tokens,
            prompt_tokens: transcription.prompt_tokens,
            chunks: transcription.chunks,
            timings: TranscriptionTimings {
                decode_audio_ms: timings.decode_audio_ms,
                feature_extraction_ms: timings.feature_extraction_ms,
                audio_encoder_ms: timings.audio_encoder_ms,
                text_decoder_ms: timings.text_decoder_ms,
                total_ms: timings.total_ms,
                queue_ms: Some(timings.queue_ms),
            },
        })
    }
}
