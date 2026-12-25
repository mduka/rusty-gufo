//! The bounded ASR service over a loaded model
//! (`src/serving/audio/asr_service.cpp`).

use std::sync::Arc;

use gufo_core::cancellable_gate::CancellableGate;
use gufo_ext_asr::{
    AUDIO_SAMPLE_RATE, AsrModel, LiveDelay, LiveTranscription, LiveTranscriptionOptions, TextSink,
    TranscriptionError, TranscriptionRequest, TranscriptionResult,
};

use crate::asr_metrics::{AsrMetrics, AsrRequestScope, MeteredLiveTranscription};
use crate::known_speakers::{KnownSpeakerSets, KnownSpeakers};
use crate::speakers::{self, LiveSpeakers, SpeakerModels};

/// The public ID when neither the operator nor the model names one.
const DEFAULT_MODEL_ID: &str = "qwen3-asr-1.7b";

/// The service's refusal of a model directory no ASR model probes as its
/// own (`validate_model`, Gufo #2123): it names the requested public ID,
/// the operator's `model_id` or else Gufo's default.
pub fn unrecognized_model(model_id: &str) -> String {
    let requested = if model_id.is_empty() { DEFAULT_MODEL_ID } else { model_id };
    format!("no ASR provider recognized the model for {requested}")
}

/// What the operator sets.
#[derive(Debug, Clone, Default)]
pub struct AsrServiceOptions {
    /// The public ID; empty takes the model's.
    pub model_id: String,
    /// Further IDs requests may name; `model_id` stays primary in listings
    /// and responses.
    pub model_aliases: Vec<String>,
}

pub struct AsrService {
    model: Box<dyn AsrModel>,
    speaker_models: Option<SpeakerModels>,
    known_speakers: KnownSpeakerSets,
    live_delay: Option<LiveDelay>,
    model_id: String,
    model_aliases: Vec<String>,
    transcription_gate: CancellableGate,
    metrics: Arc<AsrMetrics>,
}

impl AsrService {
    /// The service of a loaded model; refuses a model whose declared limits
    /// are out of range (Gufo #1869).
    pub fn new(model: Box<dyn AsrModel>, options: AsrServiceOptions) -> Result<Self, String> {
        if model.maximum_audio_seconds() == 0 {
            return Err("ASR provider maximum audio duration must be positive".into());
        }
        if model.default_new_tokens() == 0
            || model.default_new_tokens() > model.maximum_new_tokens()
        {
            return Err(format!(
                "ASR provider default new tokens must be between 1 and its maximum of {}",
                model.maximum_new_tokens()
            ));
        }
        if !(8000..=192_000).contains(&model.input_sample_rate()) {
            return Err("ASR provider input sample rate must be between 8000 and 192000 Hz".into());
        }
        let AsrServiceOptions { mut model_id, model_aliases } = options;
        if model_id.is_empty() {
            model_id.clone_from(&model.info().model_id);
        }
        if model_id.is_empty() {
            model_id = DEFAULT_MODEL_ID.into();
        }
        Ok(Self {
            model,
            speaker_models: None,
            known_speakers: KnownSpeakerSets::default(),
            live_delay: None,
            model_id,
            model_aliases,
            transcription_gate: CancellableGate::default(),
            metrics: Arc::default(),
        })
    }

    /// Labels the speakers of [`Self::transcribe_speakers`] and of realtime
    /// sessions ([`Self::live_speakers`]) with `models`; refuses a speech
    /// recognition model whose words have no times (only in rusty-gufo).
    pub fn with_speaker_models(mut self, models: SpeakerModels) -> Result<Self, String> {
        if !self.model.info().times_words || self.model.input_sample_rate() != AUDIO_SAMPLE_RATE {
            return Err(format!(
                "{} does not time words, which speaker labels need",
                self.model.info().model_id
            ));
        }
        self.speaker_models = Some(models);
        Ok(self)
    }

    /// Gives live transcriptions this delay when they ask for none; refuses
    /// a model that has no delays to choose from (only in rusty-gufo).
    pub fn with_live_delay(mut self, delay: LiveDelay) -> Result<Self, String> {
        if !self.takes_live_delay() {
            return Err(format!(
                "{} has no delay of live transcriptions to choose",
                self.model.info().model_id
            ));
        }
        self.live_delay = Some(delay);
        Ok(self)
    }

    pub fn takes_live_delay(&self) -> bool {
        self.model.info().live_delays
    }

    pub fn speaker_models(&self) -> Option<&SpeakerModels> {
        self.speaker_models.as_ref()
    }

    /// The sets of known speakers clients created.
    pub fn known_speakers(&self) -> &KnownSpeakerSets {
        &self.known_speakers
    }

    pub fn model_id(&self) -> String {
        self.model_id.clone()
    }

    /// Whether requests may name `name`: the primary ID, a configured alias
    /// or a name the model declares.
    pub fn serves_model(&self, name: &str) -> bool {
        name == self.model_id
            || self.model_aliases.iter().any(|alias| alias == name)
            || self.model.info().aliases.iter().any(|alias| alias == name)
    }

    /// The configured aliases after the primary ID.
    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    /// The backend the model reports.
    pub fn backend_name(&self) -> String {
        self.model.backend_name()
    }

    /// The model's budget of a request that names none.
    pub fn default_new_tokens(&self) -> usize {
        self.model.default_new_tokens()
    }

    /// The largest `max_tokens` a request may ask for.
    pub fn maximum_new_tokens(&self) -> usize {
        self.model.maximum_new_tokens()
    }

    /// The longest upload, in seconds.
    pub fn maximum_audio_seconds(&self) -> u64 {
        self.model.maximum_audio_seconds()
    }

    /// The rate the model takes its audio at (Gufo #1870).
    pub fn input_sample_rate(&self) -> u32 {
        self.model.input_sample_rate()
    }

    /// The service's `/metrics` text (`RenderMetrics`).
    pub fn render_metrics(&self) -> String {
        self.metrics.registry.render()
    }

    /// Transcribes after FIFO admission (cancellable while queued), unless
    /// the model admits requests itself. `on_text` receives the cumulative
    /// transcript. Every call counts in the service's metrics.
    pub fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        self.metered(|| self.transcribe_admitted(request, on_text, is_cancelled), is_cancelled)
    }

    /// [`Self::transcribe`], then speaker labels from the diarization model
    /// when there is one, with the names of the `known` speakers; without it
    /// those the ASR model gives, if any.
    pub fn transcribe_speakers(
        &self,
        request: &TranscriptionRequest,
        known: Option<&KnownSpeakers>,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        let labelled = || {
            let mut result = self.transcribe_admitted(request, on_text, is_cancelled)?;
            if let Some(models) = &self.speaker_models {
                let pcm16k = &request.pcm16k;
                speakers::diarize(models, pcm16k, known, &mut result, is_cancelled)?;
            }
            Ok(result)
        };
        self.metered(labelled, is_cancelled)
    }

    /// Speaker labels for a realtime session whose audio arrives at `rate`
    /// Hz, when there is a diarization model; `known` speakers have their
    /// names.
    pub fn live_speakers(
        &self,
        rate: u32,
        known: Option<&KnownSpeakers>,
    ) -> Option<Result<LiveSpeakers<'_>, String>> {
        self.speaker_models.as_ref().map(|models| LiveSpeakers::new(models, rate, known))
    }

    fn metered(
        &self,
        work: impl FnOnce() -> Result<TranscriptionResult, TranscriptionError>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        let mut scope = AsrRequestScope::new(&self.metrics);
        let outcome = work();
        scope.reported(match &outcome {
            Ok(result) => result.timings.queue_ms,
            Err(error) => error.queue_ms,
        });
        match &outcome {
            Ok(result) => scope.succeeded(result),
            Err(_) if is_cancelled() => scope.cancelled(),
            Err(error) if error.invalid_audio || error.invalid_request => scope.invalid_input(),
            Err(_) => {}
        }
        outcome
    }

    fn transcribe_admitted(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        // A model that admits per chunk lets other requests' frontend work
        // proceed while the GPU is busy.
        if self.model.info().concurrent {
            return self.model.transcribe(request, on_text, is_cancelled);
        }
        let _lease = self.transcription_gate.acquire(is_cancelled)?;
        self.model.transcribe(request, on_text, is_cancelled)
    }

    /// Live transcription while audio arrives, when the model supports it.
    pub fn supports_live(&self) -> bool {
        self.model.live().is_some()
    }

    /// A live transcription of a stream at `options.rate` Hz, with the
    /// options' language, context, token budget, delay and cancellation.
    pub fn create_live_transcription<'a>(
        &'a self,
        mut options: LiveTranscriptionOptions<'a>,
    ) -> Result<Box<dyn LiveTranscription + 'a>, String> {
        options.delay = options.delay.or(self.live_delay);
        match self.model.live() {
            Some(live) => {
                let rate = options.rate;
                let live = live.create(options)?;
                Ok(Box::new(MeteredLiveTranscription::new(live, self.metrics.clone(), rate)))
            }
            None => Err("live transcription is not supported by this model".into()),
        }
    }
}
