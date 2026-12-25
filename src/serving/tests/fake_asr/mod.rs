//! Speech recognition models for the service tests: a transcription
//! function, admitted one request at a time unless declared concurrent, and
//! optionally live transcriptions. They answer to the names Qwen3-ASR
//! declares (`gufo_qwen3_asr::asr::info`, which needs HIP and so stays out of
//! these tests) unless they declare their own.

#![allow(dead_code)]

use std::sync::Arc;

use gufo_ext_asr::{
    AUDIO_SAMPLE_RATE, AsrInfo, AsrModel, Diarizer, HeardSpeakers, LiveDiarization,
    LiveTranscriber, LiveTranscription, LiveTranscriptionOptions, SpeakerActivity, SpeakerPrints,
    TextSink, TranscriptionError, TranscriptionRequest, TranscriptionResult,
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

/// Answers with the activity of samples at a rate. What it heard is the
/// audio itself, which then goes before what it hears next.
struct FakeDiarizer<F>(F);

/// The audio of `known` speakers at `rate` Hz.
fn heard_before(known: Option<&HeardSpeakers>, rate: u32) -> Vec<f32> {
    let samples = known.map(|known| known.downcast_ref::<Vec<f32>>().expect("heard by the fake"));
    let samples = samples.map_or(&[][..], |samples| samples);
    let count = samples.len() * rate as usize / AUDIO_SAMPLE_RATE as usize;
    (0..count).map(|at| samples[at * AUDIO_SAMPLE_RATE as usize / rate as usize]).collect()
}

impl<F> Diarizer for FakeDiarizer<F>
where
    F: Fn(&[f32], u32) -> Result<SpeakerActivity, String> + Send + Sync,
{
    fn model_id(&self) -> &str {
        "fake-diarization"
    }

    fn diarize(
        &self,
        pcm16k: &[f32],
        known: Option<&HeardSpeakers>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String> {
        let mut stream = FakeActivity::new(&self.0, AUDIO_SAMPLE_RATE, known)?;
        stream.samples.extend_from_slice(pcm16k);
        stream.rest(is_cancelled)
    }

    fn hear(
        &self,
        pcm16k: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<(SpeakerActivity, HeardSpeakers), String> {
        Ok((self.diarize(pcm16k, None, is_cancelled)?, Arc::new(pcm16k.to_vec())))
    }

    fn live(
        &self,
        rate: u32,
        known: Option<&HeardSpeakers>,
    ) -> Result<Box<dyn LiveDiarization + '_>, String> {
        Ok(Box::new(FakeActivity::new(&self.0, rate, known)?))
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

impl<'a, F> FakeActivity<'a, F>
where
    F: Fn(&[f32], u32) -> Result<SpeakerActivity, String>,
{
    fn new(diarize: &'a F, rate: u32, known: Option<&HeardSpeakers>) -> Result<Self, String> {
        let samples = heard_before(known, rate);
        let decided =
            if known.is_some() { diarize(&samples, rate)?.probabilities.len() } else { 0 };
        Ok(Self { diarize, rate, samples, decided })
    }
}

/// Audio a live diarization model hears after a frame before it decides it.
pub const LATER: f64 = 1.0;

impl<F> LiveDiarization for FakeActivity<'_, F>
where
    F: Fn(&[f32], u32) -> Result<SpeakerActivity, String>,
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

    fn rest(&self, _: &dyn Fn() -> bool) -> Result<SpeakerActivity, String> {
        let mut activity = (self.diarize)(&self.samples, self.rate)?;
        activity.probabilities.drain(..self.decided);
        Ok(activity)
    }
}

/// A diarization model that answers with `diarize`, given samples and their
/// rate.
pub fn diarizer(
    diarize: impl Fn(&[f32], u32) -> Result<SpeakerActivity, String> + Send + Sync + 'static,
) -> Box<dyn Diarizer> {
    Box::new(FakeDiarizer(diarize))
}

/// A model of speaker prints for voices that are the amplitudes of their
/// samples, a dimension for each tenth.
pub struct FakePrints;

impl SpeakerPrints for FakePrints {
    fn model_id(&self) -> &str {
        "fake-prints"
    }

    fn same_voice(&self) -> f32 {
        0.4
    }

    fn print(&self, pcm16k: &[f32], _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let voice = (pcm16k[pcm16k.len() / 2] * 10.0).round() as i32 + 10;
        Ok((0..=20).map(|dimension| if dimension == voice { 1.0 } else { 0.0 }).collect())
    }
}

/// Four frames a second of a model that tells apart three speakers, whose
/// voices are the amplitudes of their samples, in the order they first talk;
/// it takes any further one for the first.
pub fn by_arrival(samples: &[f32], rate: u32) -> SpeakerActivity {
    const SPEAKERS: usize = 3;
    let mut voices: Vec<i32> = Vec::new();
    let mut probabilities = Vec::new();
    for frame in samples.chunks_exact(rate as usize / 4) {
        let voice = (frame[frame.len() / 2] * 10.0).round() as i32;
        let place = voices.iter().position(|&known| known == voice);
        let speaker = (voice != 0).then(|| {
            place.unwrap_or_else(|| {
                voices.push(voice);
                (voices.len() - 1) % SPEAKERS
            }) % SPEAKERS
        });
        let talks = |other| if speaker == Some(other) { 0.95 } else { 0.02 };
        probabilities.extend((0..SPEAKERS).map(talks));
    }
    SpeakerActivity { frame_seconds: 0.25, speakers: SPEAKERS, probabilities }
}

/// The names Qwen3-ASR declares.
pub fn qwen() -> AsrInfo {
    AsrInfo {
        model_id: "qwen3-asr-1.7b".into(),
        aliases: vec!["qwen3-asr".into(), "qwen3-asr-1.7b".into()],
        concurrent: false,
        times_words: false,
        live_delays: false,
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
