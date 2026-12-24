//! Speech recognition models for the service tests: a transcription
//! function, admitted one request at a time unless declared concurrent, and
//! optionally live transcriptions. They answer to the names Qwen3-ASR
//! declares (`gufo_qwen3_asr::asr::info`, which needs HIP and so stays out of
//! these tests) unless they declare their own.

#![allow(dead_code)]

use gufo_ext_asr::{
    AsrInfo, AsrModel, Diarizer, LiveDiarization, LiveTranscriber, LiveTranscription,
    LiveTranscriptionOptions, SpeakerActivity, TextSink, TranscriptionError, TranscriptionRequest,
    TranscriptionResult,
};

type Live = Box<
    dyn Fn(LiveTranscriptionOptions<'_>) -> Result<Box<dyn LiveTranscription>, String>
        + Send
        + Sync,
>;

struct Fake<F> {
    info: AsrInfo,
    transcribe: F,
    live: Option<Live>,
}

impl<F> AsrModel for Fake<F>
where
    F: Fn(
            &TranscriptionRequest,
            Option<TextSink<'_>>,
            &dyn Fn() -> bool,
        ) -> Result<TranscriptionResult, TranscriptionError>
        + Send
        + Sync,
{
    fn info(&self) -> &AsrInfo {
        &self.info
    }

    fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        (self.transcribe)(request, on_text, is_cancelled)
    }

    fn live(&self) -> Option<&dyn LiveTranscriber> {
        self.live.as_ref().map(|live| live as &dyn LiveTranscriber)
    }
}

struct FakeDiarizer<F>(F);

impl<F> Diarizer for FakeDiarizer<F>
where
    F: Fn(&[f32], &dyn Fn() -> bool) -> Result<SpeakerActivity, String> + Send + Sync,
{
    fn model_id(&self) -> &str {
        "fake-diarization"
    }

    fn diarize(
        &self,
        pcm16k: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String> {
        (self.0)(pcm16k, is_cancelled)
    }

    fn live(&self, rate: u32) -> Result<Box<dyn LiveDiarization + '_>, String> {
        Ok(Box::new(FakeActivity { diarize: &self.0, rate, samples: Vec::new(), decided: 0 }))
    }
}

/// The activity of all samples so far, a frame decided once the audio goes on
/// for [`LATER`] seconds.
struct FakeActivity<'a, F> {
    diarize: &'a F,
    rate: u32,
    samples: Vec<f32>,
    /// Probabilities decided.
    decided: usize,
}

/// Audio a live diarization model hears after a frame before it decides it.
pub const LATER: f64 = 1.0;

impl<F> LiveDiarization for FakeActivity<'_, F>
where
    F: Fn(&[f32], &dyn Fn() -> bool) -> Result<SpeakerActivity, String> + Send + Sync,
{
    fn push(
        &mut self,
        samples: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String> {
        self.samples.extend_from_slice(samples);
        let mut rest = self.rest(is_cancelled)?;
        let seconds = self.samples.len() as f64 / f64::from(self.rate) - LATER;
        let frames = (seconds.max(0.0) / rest.frame_seconds) as usize;
        rest.probabilities.truncate((frames * rest.speakers).saturating_sub(self.decided));
        self.decided += rest.probabilities.len();
        Ok(rest)
    }

    fn rest(&self, is_cancelled: &dyn Fn() -> bool) -> Result<SpeakerActivity, String> {
        let mut activity = (self.diarize)(&self.samples, is_cancelled)?;
        activity.probabilities.drain(..self.decided);
        Ok(activity)
    }
}

/// A diarization model that answers with `diarize`.
pub fn diarizer(
    diarize: impl Fn(&[f32], &dyn Fn() -> bool) -> Result<SpeakerActivity, String>
    + Send
    + Sync
    + 'static,
) -> Box<dyn Diarizer> {
    Box::new(FakeDiarizer(diarize))
}

/// The names Qwen3-ASR declares.
pub fn qwen() -> AsrInfo {
    AsrInfo {
        model_id: "qwen3-asr-1.7b".into(),
        aliases: vec!["qwen3-asr".into(), "qwen3-asr-1.7b".into()],
        concurrent: false,
        times_words: false,
    }
}

fn fake(
    info: AsrInfo,
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
    live: Option<Live>,
) -> Box<dyn AsrModel> {
    Box::new(Fake { info, transcribe, live })
}

/// A model with Qwen3-ASR's names, admitted one request at a time.
pub fn model(
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(qwen(), transcribe, None)
}

/// A model that admits its requests itself, as Qwen3-ASR and Nemotron ASR
/// do.
pub fn concurrent(
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(AsrInfo { concurrent: true, ..qwen() }, transcribe, None)
}

/// A model with live transcriptions from `live`.
pub fn with_live(
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
    live: impl Fn(LiveTranscriptionOptions<'_>) -> Result<Box<dyn LiveTranscription>, String>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(qwen(), transcribe, Some(Box::new(live)))
}

/// A model that declares `info`.
pub fn declared(
    info: AsrInfo,
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(info, transcribe, None)
}

/// A model that declares `info` and has live transcriptions from `live`.
pub fn declared_live(
    info: AsrInfo,
    transcribe: impl Fn(
        &TranscriptionRequest,
        Option<TextSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError>
    + Send
    + Sync
    + 'static,
    live: impl Fn(LiveTranscriptionOptions<'_>) -> Result<Box<dyn LiveTranscription>, String>
    + Send
    + Sync
    + 'static,
) -> Box<dyn AsrModel> {
    fake(info, transcribe, Some(Box::new(live)))
}
