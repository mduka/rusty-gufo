//! The extension API's speech synthesis contract (Gufo's
//! `src/ext/tts.hpp`): a loaded model declares what it serves ([`TtsInfo`])
//! and synthesizes one request per call ([`TtsModel`]). The host keeps the
//! rest: the public model ID and aliases, voices and presets, request
//! validation, admission, streaming and the arbiter's playback buffer.
//!
//! A crate of its own, apart from `gufo-ext-llm`'s engine: it needs no HIP,
//! so the serving layer stays without it.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::sync::Arc;

/// How a model takes one kind of conditioning (`TtsConditioningMode`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ConditioningMode {
    #[default]
    Unsupported,
    Optional,
    Required,
}

/// Conditioning modes and voice selection semantics a model supports
/// (`TtsConditioningCapabilities`, Gufo #984).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConditioningCapabilities {
    /// Synthesis without reference audio or a reference preset.
    pub unconditioned: bool,
    /// Whether requests must supply `voice`; requests without it are
    /// rejected regardless of the other modes.
    pub require_voice: bool,
    /// The `voice` used when a request names none and `!require_voice`;
    /// empty falls back to the first registered voice.
    pub default_voice: String,
    /// Per-request `reference_audio` / `reference_text` /
    /// `voice_clone_mode`.
    pub reference_audio: ConditioningMode,
    /// Operator-registered `--voice` reference presets.
    pub reference_presets: bool,
    /// The `instructions` field (an optional style hint or a required
    /// VoiceDesign prompt).
    pub instructions: ConditioningMode,
}

/// Interleaved float audio.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: Vec<f32>,
}

/// The sampling controls of a request (`TtsSamplingOptions`); a model
/// applies those its decoding has.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingOptions {
    pub sample: bool,
    pub seed: u32,
    pub top_k: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub predictor_sample: bool,
    pub predictor_top_k: usize,
    pub predictor_temperature: f32,
    pub predictor_top_p: f32,
    pub repetition_penalty: f32,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            sample: true,
            seed: 42,
            top_k: 50,
            temperature: 0.9,
            top_p: 1.0,
            predictor_sample: true,
            predictor_top_k: 50,
            predictor_temperature: 0.9,
            predictor_top_p: 1.0,
            repetition_penalty: 1.05,
        }
    }
}

impl SamplingOptions {
    /// `ValidSamplingOptions`: finite positive temperatures and repetition
    /// penalty, top-p in (0, 1].
    pub fn is_valid(&self) -> bool {
        let temperature = |v: f32| v.is_finite() && v > 0.0;
        let top_p = |v: f32| v.is_finite() && v > 0.0 && v <= 1.0;
        temperature(self.temperature)
            && temperature(self.predictor_temperature)
            && temperature(self.repetition_penalty)
            && top_p(self.top_p)
            && top_p(self.predictor_top_p)
    }
}

/// `SynthesisRequest`. The C++ `on_audio` callback is an argument of
/// [`TtsModel::synthesize`], so the request stays plain data.
#[derive(Debug, Clone, PartialEq)]
pub struct SynthesisRequest {
    pub text: String,
    pub speaker: String,
    pub language: String,
    pub instruct: String,
    pub reference_audio: AudioBuffer,
    pub reference_text: String,
    pub speaker_embedding_only: bool,
    pub max_new_tokens: usize,
    pub sampling: SamplingOptions,
}

impl Default for SynthesisRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            speaker: "vivian".into(),
            language: "english".into(),
            instruct: String::new(),
            reference_audio: AudioBuffer::default(),
            reference_text: String::new(),
            speaker_embedding_only: false,
            max_new_tokens: 3000,
            sampling: SamplingOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SynthesisResult {
    /// The model's [`TtsInfo::sample_rate`].
    pub sample_rate: u32,
    pub code_groups: u32,
    /// Empty when streamed.
    pub samples: Vec<f32>,
    /// Frame-major `[frames, code_groups]`.
    pub codes: Vec<i32>,
    pub sample_count: usize,
}

/// Receives newly generated mono audio at the model's sample rate;
/// returning false cancels.
pub type AudioSink<'a> = &'a mut dyn FnMut(&[f32]) -> bool;

/// What a loaded model serves (`TtsRunner`'s `ModelId`, `SampleRate`,
/// `Conditioning` and `Voices`).
#[derive(Debug, Clone, PartialEq)]
pub struct TtsInfo {
    /// The public model ID when the operator names none.
    pub model_id: String,
    /// The output rate of buffered and streamed audio, in [1, 192000].
    pub sample_rate: u32,
    pub conditioning: ConditioningCapabilities,
    /// The voices requests may name besides the operator's presets; empty
    /// takes the one the conditioning implies.
    pub voices: Vec<String>,
    /// Further names requests may give the model, such as its family's name;
    /// accepted, but not listed.
    pub aliases: Vec<String>,
}

/// A loaded speech synthesis model. The host admits one call at a time
/// unless the model admits concurrent calls itself ([`TtsModel::concurrent`]).
pub trait TtsModel: Send + Sync {
    fn info(&self) -> &TtsInfo;

    /// Synthesizes `request`: buffered, or with `on_audio` streamed as it
    /// is generated (the result then holds no samples). `is_cancelled` is
    /// polled during generation, on the calling thread. The error is a
    /// human-readable message.
    fn synthesize(
        &self,
        request: &SynthesisRequest,
        on_audio: Option<AudioSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String>;

    /// The model admits concurrent [`TtsModel::synthesize`] calls itself
    /// (for example by batching them), so the host does not serialize
    /// requests (`Concurrent`).
    fn concurrent(&self) -> bool {
        false
    }
}

/// Reference voices a model prepared from recent requests' recordings and
/// transcripts, most recent first, so repeated requests and presets encode
/// theirs once.
pub struct ReferenceVoices<V> {
    capacity: usize,
    entries: VecDeque<(u64, Arc<V>)>,
}

impl<V> ReferenceVoices<V> {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, entries: VecDeque::new() }
    }

    /// The voice of `audio` and `transcript`, prepared by `prepare` unless
    /// it is held.
    pub fn get_or_prepare(
        &mut self,
        audio: &AudioBuffer,
        transcript: &str,
        prepare: impl FnOnce() -> Result<V, String>,
    ) -> Result<Arc<V>, String> {
        let key = fingerprint(audio, transcript);
        let held = self.entries.iter().position(|(k, _)| *k == key);
        let voice = match held.and_then(|index| self.entries.remove(index)) {
            Some((_, voice)) => voice,
            None => Arc::new(prepare()?),
        };
        self.entries.push_front((key, voice.clone()));
        self.entries.truncate(self.capacity);
        Ok(voice)
    }
}

/// FNV-1a over a recording and its transcript.
fn fingerprint(audio: &AudioBuffer, transcript: &str) -> u64 {
    let mut hash = 1_469_598_103_934_665_603u64;
    let mut mix = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(1_099_511_628_211);
        }
    };
    mix(&audio.sample_rate.to_ne_bytes());
    mix(&audio.channels.to_ne_bytes());
    for sample in &audio.samples {
        mix(&sample.to_ne_bytes());
    }
    mix(transcript.as_bytes());
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The voice of `s` and `text`, counting preparations in `prepared`.
    fn voice(voices: &mut ReferenceVoices<f32>, prepared: &mut usize, s: f32, text: &str) -> f32 {
        let audio = AudioBuffer { sample_rate: 24000, channels: 1, samples: vec![s] };
        let voice = voices.get_or_prepare(&audio, text, || {
            *prepared += 1;
            Ok(s)
        });
        *voice.unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn reference_voices_are_prepared_once_and_the_oldest_leaves() {
        let (mut voices, mut prepared) = (ReferenceVoices::new(2), 0);
        assert_eq!(voice(&mut voices, &mut prepared, 1.0, "a"), 1.0);
        assert_eq!(voice(&mut voices, &mut prepared, 1.0, "b"), 1.0);
        assert_eq!(voice(&mut voices, &mut prepared, 1.0, "a"), 1.0);
        assert_eq!(prepared, 2, "a held voice is not prepared again");
        voice(&mut voices, &mut prepared, 2.0, "a");
        voice(&mut voices, &mut prepared, 1.0, "a");
        assert_eq!(prepared, 3, "the most recently used voices stay");
        voice(&mut voices, &mut prepared, 1.0, "b");
        assert_eq!(prepared, 4, "the least recently used voice left");
        let audio = AudioBuffer { sample_rate: 24000, channels: 1, samples: vec![3.0] };
        assert!(voices.get_or_prepare(&audio, "", || Err("no".into())).is_err());
        assert_eq!(voices.entries.len(), 2, "a failed preparation holds nothing");
    }

    #[test]
    fn sampling_options_need_positive_temperatures_and_top_p_up_to_one() {
        assert!(SamplingOptions::default().is_valid());
        for options in [
            SamplingOptions { temperature: 0.0, ..SamplingOptions::default() },
            SamplingOptions { predictor_temperature: f32::NAN, ..SamplingOptions::default() },
            SamplingOptions { repetition_penalty: -1.0, ..SamplingOptions::default() },
            SamplingOptions { top_p: 1.5, ..SamplingOptions::default() },
            SamplingOptions { predictor_top_p: 0.0, ..SamplingOptions::default() },
        ] {
            assert!(!options.is_valid(), "{options:?}");
        }
    }
}
