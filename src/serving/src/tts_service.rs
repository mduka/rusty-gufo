//! The bounded TTS service (`src/serving/audio/tts_service.cpp`): the
//! public model identity, voices and voice presets over a loaded model's
//! declaration (its conditioning capabilities and output sample rate, Gufo
//! #984, #983), and FIFO admission of synthesis to the model, which a model
//! that admits concurrent requests itself bypasses (Gufo #1808).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use gufo_core::cancellable_gate::CancellableGate;
use gufo_ext_tts::{
    AudioBuffer, AudioSink, ConditioningCapabilities, ConditioningMode, SynthesisRequest,
    SynthesisResult, TtsModel,
};

use crate::arbiter::PlaybackBuffer;

/// The exact error of [`TtsService::synthesize`] when it rejects the
/// model's output, a result whose sample rate is not the rate the model
/// declared (`kInvalidSynthesisResultError`). HTTP handlers map it to
/// `invalid_audio`.
pub const INVALID_SYNTHESIS_RESULT_ERROR: &str =
    "TTS provider returned an invalid synthesis result";

const MAXIMUM_SAMPLE_RATE: u32 = 192_000;

/// An operator-registered named voice: reference audio the server holds for
/// clients, so a Base checkpoint can be driven by voice name alone.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TtsVoicePreset {
    pub reference_audio: AudioBuffer,
    pub reference_text: String,
    pub speaker_embedding_only: bool,
    /// The language this voice speaks; the request default when set, an
    /// explicit request `language` still wins. Empty means the global
    /// default.
    pub language: String,
}

/// What the operator configures over the model.
#[derive(Default)]
pub struct TtsServiceOptions {
    /// The public model ID; empty takes the model's.
    pub model_id: String,
    /// Further IDs requests may name; `model_id` stays primary in listings
    /// and responses.
    pub model_aliases: Vec<String>,
    pub voice_presets: BTreeMap<String, TtsVoicePreset>,
    /// Streamed syntheses report to it (`--arbiter`), each stream with a
    /// buffer of its own.
    pub playback: Option<Arc<PlaybackBuffer>>,
}

pub struct TtsService {
    model: Box<dyn TtsModel>,
    conditioning: ConditioningCapabilities,
    sample_rate: u32,
    model_id: String,
    model_aliases: Vec<String>,
    voices: Vec<String>,
    voice_presets: BTreeMap<String, TtsVoicePreset>,
    /// The model admits concurrent requests itself: no gate.
    concurrent: bool,
    generation_gate: CancellableGate,
    playback: Option<Arc<PlaybackBuffer>>,
}

impl TtsService {
    /// Serves the loaded `model`, or says why its declaration or the
    /// options cannot be served (Gufo checks them once the runtime exists,
    /// as here).
    pub fn new(model: Box<dyn TtsModel>, options: TtsServiceOptions) -> Result<Self, String> {
        let TtsServiceOptions { mut model_id, model_aliases, voice_presets, playback } = options;
        let info = model.info();
        let (sample_rate, conditioning) = (info.sample_rate, info.conditioning.clone());
        if !(1..=MAXIMUM_SAMPLE_RATE).contains(&sample_rate) {
            return Err("invalid TTS output sample rate".into());
        }
        if !conditioning.unconditioned
            && conditioning.reference_audio == ConditioningMode::Unsupported
            && !conditioning.reference_presets
        {
            return Err("TTS provider does not support any synthesis conditioning mode".into());
        }
        if conditioning.unconditioned && conditioning.reference_audio == ConditioningMode::Required
        {
            return Err("TTS provider cannot require reference audio when unconditioned \
                        synthesis is enabled"
                .into());
        }
        if model_id.is_empty() {
            model_id = info.model_id.clone();
        }
        let mut voices = info.voices.clone();
        if voices.is_empty() {
            if !conditioning.default_voice.is_empty() {
                voices.push(conditioning.default_voice.clone());
            } else if conditioning.instructions == ConditioningMode::Required {
                voices.push("voice-design".into());
            } else if conditioning.reference_audio != ConditioningMode::Unsupported {
                voices.push("voice-clone".into());
            }
        }
        if !voice_presets.is_empty() && !conditioning.reference_presets {
            return Err("voice presets require a TTS model that supports reference presets".into());
        }
        for name in voice_presets.keys() {
            if !voices.contains(name) {
                voices.push(name.clone());
            }
        }
        voices.sort();
        let concurrent = model.concurrent();
        Ok(Self {
            model,
            conditioning,
            sample_rate,
            model_id,
            model_aliases,
            voices,
            voice_presets,
            concurrent,
            generation_gate: CancellableGate::default(),
            playback,
        })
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

    pub fn backend_name(&self) -> String {
        "native-hip".into()
    }

    pub fn voices(&self) -> Vec<String> {
        self.voices.clone()
    }

    /// The registered preset for `name`, if `name` is one.
    pub fn voice_preset(&self, name: &str) -> Option<&TtsVoicePreset> {
        self.voice_presets.get(name)
    }

    /// What the model supports.
    pub fn conditioning(&self) -> &ConditioningCapabilities {
        &self.conditioning
    }

    /// The model's output sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether requests skip the gate because the model admits concurrent
    /// requests itself.
    pub fn concurrent(&self) -> bool {
        self.concurrent
    }

    /// Waits for the model in FIFO order (cancellable while queued) unless
    /// it admits concurrent requests itself, then synthesizes. `on_audio`
    /// receives streamed mono audio at [`TtsService::sample_rate`]; a
    /// result at another rate fails with [`INVALID_SYNTHESIS_RESULT_ERROR`].
    pub fn synthesize(
        &self,
        request: &SynthesisRequest,
        on_audio: Option<AudioSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String> {
        let _lease =
            if self.concurrent { None } else { Some(self.generation_gate.acquire(is_cancelled)?) };
        let result = match (&self.playback, on_audio) {
            (Some(playback), Some(on_audio)) => {
                // A stream of its own, which ends when this one does.
                let stream = playback.begin();
                let mut report = |chunk: &[f32]| {
                    let sent = on_audio(chunk);
                    if sent {
                        stream
                            .add(chunk.len() as f64 / f64::from(self.sample_rate), Instant::now());
                    }
                    sent
                };
                self.model.synthesize(request, Some(&mut report), is_cancelled)
            }
            (_, on_audio) => self.model.synthesize(request, on_audio, is_cancelled),
        }?;
        if result.sample_rate != self.sample_rate {
            return Err(INVALID_SYNTHESIS_RESULT_ERROR.into());
        }
        Ok(result)
    }
}
