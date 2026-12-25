//! Nemotron 3.5 ASR Streaming 0.6B as a speech recognition model of `gufo
//! serve asr` and `gufo transcribe` (`runner.cpp` of the Nemotron ASR
//! extension): uploads and PCM requests transcribed in cache-aware streaming
//! passes, and live transcriptions. Requests and live transcriptions share
//! the model, and their encoder passes take turns on the GPU in arrival
//! order, so the host lets requests in together.
//!
//! Serve decodes uploads itself and passes 16 kHz PCM, as Gufo 0.39.0 does
//! (#1419). The files `gufo transcribe` passes go through Gufo 0.34.0's
//! audio decoder and resampler, as the extension decodes them
//! (`core::DecodeAudio` with all formats, mixed to mono, then
//! `core::Resample` to 16 kHz): WAV, FLAC, MP3, Ogg and WebM Vorbis and
//! Opus (through libopus) and MP4/M4A AAC, ALAC and Opus at any rate with up
//! to 8 channels decode to the extension's samples. Realtime sessions
//! with the language unset or English and no prompt are transcribed live,
//! while audio arrives ([`Live`]); the others after the commit, as in Gufo.

use std::path::Path;
use std::time::Instant;

use gufo_audio_decode::{AudioLimits, Formats, decode_audio, resample};
use gufo_ext_asr::{
    AsrInfo, AsrModel, LiveTranscriber, LiveTranscription, LiveTranscriptionOptions, TextDelta,
    TextSink, TranscriptionError, TranscriptionRequest, TranscriptionResult, TranscriptionSegment,
    TranscriptionTimestampSource, TranscriptionTimings, TranscriptionWord,
};

use crate::config::Config;
use crate::language::{language_name, resolve_language};
use crate::live::{Live, SHORT_PASS_FRAMES};
use crate::model::{Error, MAX_PASS_FRAMES, Model, Utterance};
use crate::times::{frame_seconds, timed_rows};
use crate::tokenizer::TextDecoder;

/// The model ID requests may name (`ModelId`).
pub const MODEL_ID: &str = "nemotron-3.5-asr-streaming-0.6b";

const RATE: u32 = 16_000;
/// Uploads longer than this are refused; the streaming encoder itself has
/// no length limit (`kMaxSeconds`).
const MAX_SECONDS: u64 = 4 * 3600;
/// Samples of an upload fed to the utterance at a time (30 s), so that the
/// features never hold the whole recording (`kUploadBlock`).
const UPLOAD_BLOCK: usize = 30 * RATE as usize;

fn since(begin: Instant) -> f64 {
    begin.elapsed().as_secs_f64() * 1000.0
}

/// The language a transcription reports: the model's last language tag,
/// else the requested locale (`Name`).
fn reported_language(text: &TextDecoder, config: &Config, prompt: usize) -> String {
    if let Some(locale) = text.language() {
        return language_name(locale);
    }
    config
        .prompt_dictionary
        .iter()
        .find(|(key, index)| *index == prompt && key != "auto" && key.contains('-'))
        .map(|(key, _)| language_name(key))
        .unwrap_or_default()
}

/// Mono samples and their rate (`core::DecodeAudio` with `kAll` and
/// `downmix_mono`); a rejected upload fails with the decoder's description
/// (`AudioError::what`).
fn decode_upload(bytes: &[u8], cancelled: &dyn Fn() -> bool) -> Result<(Vec<f32>, u32), String> {
    let limits = AudioLimits {
        formats: Formats::All,
        max_seconds: MAX_SECONDS,
        downmix_mono: true,
        ..AudioLimits::default()
    };
    let audio = decode_audio(bytes, &limits, &mut || cancelled()).map_err(|e| e.to_string())?;
    Ok((audio.samples, audio.sample_rate))
}

fn message(error: Error) -> String {
    error.to_string()
}

/// One request (`Runner::Transcribe`).
fn transcribe(
    model: &Model,
    request: &TranscriptionRequest,
    on_text: Option<TextSink<'_>>,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<TranscriptionResult, String> {
    let total = Instant::now();
    let config = model.config();
    let prompt = resolve_language(config, request.language.as_deref())?;
    if request.wav.is_empty() == request.pcm16k.is_empty() {
        return Err("Nemotron ASR needs exactly one audio source".into());
    }

    let decode = Instant::now();
    let (mut samples, rate) = if request.wav.is_empty() {
        (request.pcm16k.clone(), RATE)
    } else {
        decode_upload(&request.wav, is_cancelled)?
    };
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err("audio samples must be finite".into());
    }
    if rate != RATE {
        samples = resample(&samples, rate, RATE)
            .map_err(|_| "Resample: a rate is 0 or more than 64 times the other".to_string())?;
    }
    let decode_audio_ms = since(decode);

    // Whole uploads take the widest lookahead, the most accurate. Text that
    // streams arrives pass by pass, in short passes; otherwise full passes,
    // the rest split evenly at the end, are fastest.
    let streamed = on_text.is_some();
    let pass_frames = if streamed { SHORT_PASS_FRAMES } else { MAX_PASS_FRAMES };
    let mut utterance =
        Utterance::new(model, model.max_lookahead(), prompt, pass_frames).map_err(message)?;
    utterance.set_cancellation(Box::new(is_cancelled));
    if let Some(on_text) = on_text {
        utterance.set_text_callback(Box::new(move |text: &TextDecoder| on_text(&text.text())));
    }
    for block in samples.chunks(UPLOAD_BLOCK) {
        utterance.push(block, streamed).map_err(message)?;
    }
    utterance.finish().map_err(message)?;

    let text = utterance.text();
    let duration = samples.len() as f64 / f64::from(RATE);
    let (words, segments) = timed_rows(text, frame_seconds(config), duration);
    Ok(TranscriptionResult {
        language: reported_language(text, config, prompt),
        text: text.text(),
        decoded: text.raw().to_string(),
        generated_ids: text.ids().to_vec(),
        sample_rate: RATE,
        audio_samples: samples.len(),
        mel_frames: utterance.mel_frames(),
        audio_tokens: utterance.encoder_frames(),
        prompt_tokens: 0,
        chunks: utterance.chunks(),
        timings: TranscriptionTimings {
            decode_audio_ms,
            feature_extraction_ms: utterance.feature_ms(),
            audio_encoder_ms: utterance.encoder_ms(),
            text_decoder_ms: utterance.decoder_ms(),
            diarization_ms: 0.0,
            total_ms: since(total),
            queue_ms: None,
        },
        word_timestamp_source: (!words.is_empty()).then_some(TranscriptionTimestampSource::Native),
        segment_timestamp_source: (!segments.is_empty())
            .then_some(TranscriptionTimestampSource::Native),
        words,
        segments,
        ..TranscriptionResult::default()
    })
}

pub struct NemotronAsr {
    info: AsrInfo,
    model: Model,
}

impl NemotronAsr {
    /// Loads the model (`CreateNemotronAsrRunner`).
    pub fn load(model_root: &Path) -> Result<Self, String> {
        let model = Model::load(model_root)?;
        let info = AsrInfo {
            model_id: MODEL_ID.into(),
            aliases: Vec::new(),
            concurrent: true,
            times_words: true,
            live_delays: true,
        };
        Ok(Self { info, model })
    }
}

impl AsrModel for NemotronAsr {
    fn info(&self) -> &AsrInfo {
        &self.info
    }

    /// One request (`Runner::Transcribe`). The extension reports no failure
    /// as invalid audio: its decode errors stay server errors.
    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        transcribe(&self.model, request, on_text, is_cancelled).map_err(Into::into)
    }

    /// Live transcriptions at any input rate (`CreateLiveTranscription`).
    fn live(&self) -> Option<&dyn LiveTranscriber> {
        Some(self)
    }
}

impl LiveTranscriber for NemotronAsr {
    /// Gufo's default overload: the stream takes the options' rate, and here
    /// their delay, and transcribes as it would without their language,
    /// context, token budget and cancellation.
    fn create<'a>(
        &'a self,
        options: LiveTranscriptionOptions<'a>,
    ) -> Result<Box<dyn LiveTranscription + 'a>, String> {
        let live = Live::new(&self.model, options.rate, options.delay).map_err(message)?;
        Ok(Box::new(LiveSession(live)))
    }
}

/// One live transcription (`Live`).
struct LiveSession<'m>(Live<'m>);

impl LiveTranscription for LiveSession<'_> {
    fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, String> {
        self.0.push(samples, on_text).map_err(message)
    }

    fn finish(&mut self, on_text: TextDelta<'_>) -> Result<bool, String> {
        self.0.finish(on_text).map_err(message)
    }

    fn text(&self) -> &str {
        self.0.text()
    }

    fn timed(&self) -> (Vec<TranscriptionWord>, Vec<TranscriptionSegment>) {
        self.0.timed()
    }
}
