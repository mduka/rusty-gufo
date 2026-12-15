//! Qwen3-TTS as a speech model of `gufo serve tts` (`provider.cpp`): a
//! supported checkpoint's synthesizer with the declaration its variant
//! implies. Concurrent requests share the GPU frame by frame through the
//! batch worker (Gufo #1808), so the model admits them itself.

use std::path::Path;
use std::sync::Arc;

use gufo_ext_tts::{
    AudioSink, ConditioningCapabilities, ConditioningMode, SynthesisRequest, SynthesisResult,
    TtsInfo, TtsModel,
};

use crate::config::{ModelConfig, ModelVariant};
use crate::synthesis::{CANCELLED, Synthesizer, tokenize};
use crate::tokenizer::Tokenizer;
use crate::worker::Worker;

/// Why a directory is not a checkpoint this build serves.
pub const UNSUPPORTED: &str = "Qwen3-TTS service requires a supported 1.7B model";

/// The conditioning a variant implies (`DefaultTtsConditioningCapabilities`).
pub fn conditioning(variant: ModelVariant) -> ConditioningCapabilities {
    match variant {
        ModelVariant::Base => ConditioningCapabilities {
            unconditioned: false,
            require_voice: false,
            default_voice: "voice-clone".into(),
            reference_audio: ConditioningMode::Required,
            reference_presets: true,
            instructions: ConditioningMode::Optional,
        },
        ModelVariant::VoiceDesign => ConditioningCapabilities {
            unconditioned: true,
            require_voice: false,
            default_voice: "voice-design".into(),
            reference_audio: ConditioningMode::Unsupported,
            reference_presets: false,
            instructions: ConditioningMode::Required,
        },
        ModelVariant::CustomVoice => ConditioningCapabilities {
            unconditioned: true,
            require_voice: true,
            default_voice: String::new(),
            reference_audio: ConditioningMode::Unsupported,
            reference_presets: false,
            instructions: ConditioningMode::Optional,
        },
        ModelVariant::Unsupported => ConditioningCapabilities {
            unconditioned: false,
            require_voice: false,
            default_voice: String::new(),
            reference_audio: ConditioningMode::Unsupported,
            reference_presets: false,
            instructions: ConditioningMode::Unsupported,
        },
    }
}

/// What a checkpoint serves: its variant's model ID and conditioning at
/// 24 kHz, a CustomVoice checkpoint's speakers by name, and the family's
/// name `qwen3-tts`, which Gufo accepts for every Qwen3-TTS server.
pub fn info(config: &ModelConfig) -> TtsInfo {
    let model_id = match config.variant {
        ModelVariant::Base => "qwen3-tts-12hz-1.7b-base",
        ModelVariant::VoiceDesign => "qwen3-tts-12hz-1.7b-voice-design",
        ModelVariant::CustomVoice => "qwen3-tts-12hz-1.7b-customvoice",
        ModelVariant::Unsupported => "",
    };
    let voices = match config.variant {
        ModelVariant::CustomVoice => config.talker.spk_id.keys().cloned().collect(),
        _ => Vec::new(),
    };
    TtsInfo {
        model_id: model_id.into(),
        sample_rate: 24_000,
        conditioning: conditioning(config.variant),
        voices,
        aliases: vec![FAMILY.into()],
    }
}

/// The name every variant also answers to.
pub const FAMILY: &str = "qwen3-tts";

pub struct Qwen3Tts {
    info: TtsInfo,
    /// Requests tokenize on their own threads.
    tokenizer: Arc<Tokenizer>,
    worker: Worker,
}

impl Qwen3Tts {
    /// Loads a supported checkpoint with room for `context_tokens`
    /// (`CreateQwen3TtsRunner`) and starts its batch worker.
    pub fn load(model_root: &Path, context_tokens: usize) -> Result<Self, String> {
        let config = ModelConfig::load(model_root)
            .filter(ModelConfig::is_supported)
            .ok_or_else(|| UNSUPPORTED.to_owned())?;
        let synthesizer = Synthesizer::new(model_root, context_tokens, config.variant)?;
        let tokenizer = synthesizer.shared_tokenizer();
        Ok(Self { info: info(&config), tokenizer, worker: Worker::start(synthesizer)? })
    }
}

impl TtsModel for Qwen3Tts {
    fn info(&self) -> &TtsInfo {
        &self.info
    }

    /// `SynthesisHipRuntime::Generate` on the GPU: tokenized here, then
    /// queued for the batch worker.
    fn synthesize(
        &self,
        request: &SynthesisRequest,
        on_audio: Option<AudioSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String> {
        if is_cancelled() {
            return Err(CANCELLED.into());
        }
        let tokens = tokenize(&self.tokenizer, request)?;
        self.worker.synthesize(request, tokens, on_audio, is_cancelled)
    }

    /// The batch worker admits concurrent requests (`Concurrent`).
    fn concurrent(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(variant: &str, speakers: &str) -> ModelConfig {
        ModelConfig::parse(&format!(
            r#"{{"model_type":"qwen3_tts","tokenizer_type":"qwen3_tts_tokenizer_12hz",
                "tts_model_size":"1b7","tts_model_type":"{variant}",
                "talker_config":{{"spk_id":{{{speakers}}}}}}}"#
        ))
        .expect("config")
    }

    #[test]
    fn a_checkpoint_declares_its_variant() {
        let custom = info(&config("custom_voice", r#""vivian":3,"ryan":"x","aiden":1"#));
        assert_eq!(custom.model_id, "qwen3-tts-12hz-1.7b-customvoice");
        assert_eq!(custom.aliases, ["qwen3-tts"], "the family's name");
        assert_eq!(custom.voices, ["aiden", "vivian"], "numbered speakers, sorted");
        assert!(custom.conditioning.require_voice && custom.conditioning.unconditioned);
        let design = info(&config("voice_design", r#""vivian":3"#));
        assert_eq!(design.model_id, "qwen3-tts-12hz-1.7b-voice-design");
        assert!(design.voices.is_empty(), "the conditioning names VoiceDesign's voice");
        assert_eq!(design.conditioning.default_voice, "voice-design");
        assert_eq!(design.conditioning.instructions, ConditioningMode::Required);
        let base = info(&config("base", ""));
        assert_eq!(base.model_id, "qwen3-tts-12hz-1.7b-base");
        assert_eq!(base.conditioning.reference_audio, ConditioningMode::Required);
        assert!(base.conditioning.reference_presets && !base.conditioning.unconditioned);
        assert_eq!(base.sample_rate, 24_000);
    }

    #[test]
    fn an_unsupported_directory_is_refused_before_loading() {
        let error = Qwen3Tts::load(Path::new("/nonexistent/qwen3-tts"), 4096).err();
        assert_eq!(error.as_deref(), Some(UNSUPPORTED));
    }
}
