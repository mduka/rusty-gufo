//! Speech models for the service tests: a declaration with a synthesis
//! function, and the declarations Qwen3-TTS's variants make (those of
//! `gufo_qwen3_tts::tts`, which needs HIP and so stays out of these tests).

#![allow(dead_code)]

use gufo_ext_tts::{
    AudioSink, ConditioningCapabilities, ConditioningMode, SynthesisRequest, SynthesisResult,
    TtsInfo, TtsModel,
};

struct Fake<F> {
    info: TtsInfo,
    synthesize: F,
    concurrent: bool,
}

impl<F> TtsModel for Fake<F>
where
    F: Fn(
            &SynthesisRequest,
            Option<AudioSink<'_>>,
            &dyn Fn() -> bool,
        ) -> Result<SynthesisResult, String>
        + Send
        + Sync,
{
    fn info(&self) -> &TtsInfo {
        &self.info
    }

    fn synthesize(
        &self,
        request: &SynthesisRequest,
        on_audio: Option<AudioSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String> {
        (self.synthesize)(request, on_audio, is_cancelled)
    }

    fn concurrent(&self) -> bool {
        self.concurrent
    }
}

/// A model that declares `info` and synthesizes with `synthesize`.
pub fn model(
    info: TtsInfo,
    synthesize: impl Fn(
        &SynthesisRequest,
        Option<AudioSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String>
    + Send
    + Sync
    + 'static,
) -> Box<dyn TtsModel> {
    Box::new(Fake { info, synthesize, concurrent: false })
}

/// [`model`] that admits concurrent requests itself, as a batching model
/// does.
pub fn concurrent_model(
    info: TtsInfo,
    synthesize: impl Fn(
        &SynthesisRequest,
        Option<AudioSink<'_>>,
        &dyn Fn() -> bool,
    ) -> Result<SynthesisResult, String>
    + Send
    + Sync
    + 'static,
) -> Box<dyn TtsModel> {
    Box::new(Fake { info, synthesize, concurrent: true })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Base,
    VoiceDesign,
    CustomVoice,
}

/// The conditioning a Qwen3-TTS variant declares.
pub fn conditioning(variant: Variant) -> ConditioningCapabilities {
    match variant {
        Variant::Base => ConditioningCapabilities {
            unconditioned: false,
            require_voice: false,
            default_voice: "voice-clone".into(),
            reference_audio: ConditioningMode::Required,
            reference_presets: true,
            instructions: ConditioningMode::Optional,
        },
        Variant::VoiceDesign => ConditioningCapabilities {
            unconditioned: true,
            require_voice: false,
            default_voice: "voice-design".into(),
            reference_audio: ConditioningMode::Unsupported,
            reference_presets: false,
            instructions: ConditioningMode::Required,
        },
        Variant::CustomVoice => ConditioningCapabilities {
            unconditioned: true,
            require_voice: true,
            default_voice: String::new(),
            reference_audio: ConditioningMode::Unsupported,
            reference_presets: false,
            instructions: ConditioningMode::Optional,
        },
    }
}

/// A Qwen3-TTS variant's declaration at 24 kHz, without speakers.
pub fn qwen(variant: Variant) -> TtsInfo {
    let model_id = match variant {
        Variant::Base => "qwen3-tts-12hz-1.7b-base",
        Variant::VoiceDesign => "qwen3-tts-12hz-1.7b-voice-design",
        Variant::CustomVoice => "qwen3-tts-12hz-1.7b-customvoice",
    };
    TtsInfo {
        model_id: model_id.into(),
        sample_rate: 24_000,
        conditioning: conditioning(variant),
        voices: Vec::new(),
        aliases: vec!["qwen3-tts".into()],
    }
}

/// CustomVoice with these speakers.
pub fn custom_voice(voices: &[&str]) -> TtsInfo {
    TtsInfo {
        voices: voices.iter().map(|voice| (*voice).to_owned()).collect(),
        ..qwen(Variant::CustomVoice)
    }
}
