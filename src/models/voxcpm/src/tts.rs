//! VoxCPM2 as a speech model of `gufo serve tts` (the C++ extension's
//! `runner.cpp`): an automatic voice, voice design and style from
//! `instructions`, and cloning from a reference or a preset, with or without
//! its transcript. The model is the Hugging Face directory or one audio.cpp
//! GGUF file. Requests run one at a time.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use gufo_ext_tts::{
    AudioSink, ConditioningCapabilities, ConditioningMode, ReferenceVoices, SynthesisRequest,
    SynthesisResult, TtsInfo, TtsModel,
};

use crate::synthesis::{ReferenceVoice, SynthesisOptions, Synthesizer};

pub const MODEL_ID: &str = "voxcpm2";
pub const AUTO_VOICE: &str = "auto";
pub const DESIGN_VOICE: &str = "voice-design";
/// Encoded reference voices kept for repeated requests (presets reuse
/// theirs).
const CACHED_VOICES: usize = 8;

struct State {
    synthesizer: Synthesizer,
    references: ReferenceVoices<ReferenceVoice>,
}

pub struct VoxCpmTts {
    info: TtsInfo,
    state: Mutex<State>,
}

impl VoxCpmTts {
    /// Loads either layout; AudioVAE sets the output sample rate (48 kHz
    /// for VoxCPM2).
    pub fn load(model_root: &Path) -> Result<Self, String> {
        crate::probe::resolve_voxcpm2_artifacts(model_root)?;
        let synthesizer = Synthesizer::load(model_root)?;
        let rate = synthesizer.config().vae.out_sample_rate;
        let sample_rate = u32::try_from(rate)
            .map_err(|_| format!("VoxCPM2 output sample rate {rate} is out of range"))?;
        // One checkpoint serves an automatic voice, voice design from
        // instructions and cloning from a recording or a preset, with or
        // without its transcript.
        let info = TtsInfo {
            model_id: MODEL_ID.into(),
            sample_rate,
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

impl TtsModel for VoxCpmTts {
    fn info(&self) -> &TtsInfo {
        &self.info
    }

    /// Streams receive every 160 ms patch as soon as AudioVAE has decoded
    /// it; a buffered result that ran into the text-length cap is generated
    /// again with the next seed (up to three attempts), as the reference
    /// retries it.
    fn synthesize(
        &self,
        request: &SynthesisRequest,
        on_audio: Option<AudioSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let State { synthesizer, references } = &mut *state;
        let audio = &request.reference_audio;
        let voice = if audio.samples.is_empty() {
            None
        } else {
            // Encoded once per recording and transcript.
            // `voice_clone_mode: speaker_embedding_only` (and a preset
            // without a transcript) conditions on the recording in
            // isolation, as the extension's driver does without
            // `--reference-text`; the extension's runner rejects it, since
            // Gufo's API asks for a transcript otherwise.
            let transcript =
                if request.speaker_embedding_only { "" } else { request.reference_text.as_str() };
            Some(references.get_or_prepare(audio, transcript, || {
                synthesizer.clone_voice(
                    &audio.samples,
                    audio.channels,
                    audio.sample_rate,
                    transcript,
                )
            })?)
        };
        // `language`, `greedy` and the sampling fields don't apply: VoxCPM2
        // reads the language from the text, and its decoding parameters are
        // the reference's defaults.
        let options = SynthesisOptions {
            text: request.text.clone(),
            instruct: request.instruct.clone(),
            voice: voice.as_deref(),
            max_patches: request.max_new_tokens,
            seed: u64::from(request.sampling.seed),
            ..SynthesisOptions::default()
        };
        let rate = synthesizer.sample_rate();
        let mut result =
            SynthesisResult { sample_rate: rate, code_groups: 0, ..SynthesisResult::default() };
        match on_audio {
            Some(sink) => {
                let mut streamed = 0usize;
                let mut forward = |samples: &[f32]| {
                    streamed += samples.len();
                    sink(samples)
                };
                synthesizer.synthesize(&options, Some(is_cancelled), Some(&mut forward), None)?;
                result.sample_count = streamed;
            }
            None => {
                let mut audio = Vec::new();
                synthesizer.synthesize(&options, Some(is_cancelled), None, Some(&mut audio))?;
                result.sample_count = audio.len();
                result.samples = audio;
            }
        }
        Ok(result)
    }
}
