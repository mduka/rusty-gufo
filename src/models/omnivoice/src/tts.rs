//! OmniVoice as a speech model of `gufo serve tts` (the C++ extension's
//! `runner.cpp`): an automatic voice, voice design from `instructions` and
//! cloning from a reference or a preset. Requests run one at a time.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use gufo_ext_tts::{
    AudioSink, ConditioningCapabilities, ConditioningMode, ReferenceVoices, SynthesisRequest,
    SynthesisResult, TtsInfo, TtsModel,
};

use crate::synthesis::{ReferenceVoice, SynthesisOptions, Synthesizer};

pub const MODEL_ID: &str = "omnivoice";
pub const AUTO_VOICE: &str = "auto";
pub const DESIGN_VOICE: &str = "voice-design";
/// Prepared reference voices kept for repeated requests (presets reuse
/// theirs).
const CACHED_VOICES: usize = 8;
/// Streamed audio arrives in pieces of this many seconds.
const STREAM_PIECE_SECONDS: f64 = 0.5;

struct State {
    synthesizer: Synthesizer,
    references: ReferenceVoices<ReferenceVoice>,
}

pub struct OmniVoiceTts {
    info: TtsInfo,
    state: Mutex<State>,
}

impl OmniVoiceTts {
    /// Loads an OmniVoice directory; its audio tokenizer sets the output
    /// sample rate.
    pub fn load(model_root: &Path) -> Result<Self, String> {
        crate::probe::resolve_omnivoice_artifacts(model_root)?;
        let synthesizer = Synthesizer::load(model_root)?;
        // One checkpoint serves an automatic voice, voice design from
        // instructions and cloning from a reference or a preset.
        let info = TtsInfo {
            model_id: MODEL_ID.into(),
            sample_rate: synthesizer.sample_rate(),
            conditioning: ConditioningCapabilities {
                unconditioned: true,
                require_voice: false,
                default_voice: AUTO_VOICE.into(),
                reference_audio: ConditioningMode::Optional,
                reference_presets: true,
                instructions: ConditioningMode::Optional,
            },
            voices: vec![AUTO_VOICE.into(), DESIGN_VOICE.into()],
            aliases: Vec::new(),
        };
        let references = ReferenceVoices::new(CACHED_VOICES);
        Ok(Self { info, state: Mutex::new(State { synthesizer, references }) })
    }
}

impl TtsModel for OmniVoiceTts {
    fn info(&self) -> &TtsInfo {
        &self.info
    }

    fn synthesize(
        &self,
        request: &SynthesisRequest,
        on_audio: Option<AudioSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let State { synthesizer, references } = &mut *state;
        if request.speaker_embedding_only {
            return Err("OmniVoice clones a voice from its recording and transcript; \
                        send reference_text instead of speaker_embedding_only"
                .into());
        }
        let audio = &request.reference_audio;
        let reference = if audio.samples.is_empty() {
            None
        } else {
            // Encoded once per recording and transcript.
            Some(references.get_or_prepare(audio, &request.reference_text, || {
                synthesizer.clone_voice(
                    &audio.samples,
                    audio.channels,
                    audio.sample_rate,
                    &request.reference_text,
                )
            })?)
        };
        let mut options = SynthesisOptions {
            text: request.text.clone(),
            language: request.language.clone(),
            instruct: request.instruct.clone(),
            reference: reference.as_deref(),
            max_frames: request.max_new_tokens,
            seed: u64::from(request.sampling.seed),
            ..SynthesisOptions::default()
        };
        if !request.sampling.sample {
            options.decoding.position_temperature = 0.0;
        }
        let rate = synthesizer.sample_rate();
        // The post-processed audio always opens with 0.1 s of padding.
        // Streams send it before generating, so audio starts at once and a
        // client that leaves is noticed while the model still works.
        let padding = (0.1 * f64::from(rate)) as usize;
        let mut on_audio = on_audio;
        if let Some(sink) = on_audio.as_mut()
            && (!sink(&vec![0.0f32; padding]) || is_cancelled())
        {
            return Err("cancelled".into());
        }
        let synthesis = synthesizer.synthesize(&options, is_cancelled)?;
        let mut audio = synthesis.audio;
        // An utterance that is silence throughout still keeps its padding.
        if audio.len() < padding {
            audio = vec![0.0; padding];
        }
        let mut result = SynthesisResult {
            sample_rate: rate,
            code_groups: synthesizer.config().audio_codebooks as u32,
            samples: Vec::new(),
            codes: synthesis.codes,
            sample_count: audio.len(),
        };
        let Some(sink) = on_audio else {
            result.samples = audio;
            return Ok(result);
        };
        let piece = (STREAM_PIECE_SECONDS * f64::from(rate)) as usize;
        for chunk in audio[padding..].chunks(piece.max(1)) {
            if is_cancelled() || !sink(chunk) {
                return Err("cancelled".into());
            }
        }
        Ok(result)
    }
}
