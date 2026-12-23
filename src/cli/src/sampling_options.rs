//! The model-independent sampling options gufo-cli parses, as Gufo's host
//! sets them, and the model presets that fill the options left unset.

use std::path::Path;

use gufo_core::gguf::Gguf;
use gufo_core::sampling::{SamplingConfig, SamplingOverrides, TextModelPreset, text_preset};

/// The sampling of `base` with the options gufo-cli parsed set over it, and
/// which were set (`SetSampling` of Gufo's `src/cli/cli_host.cpp`).
pub fn sampling_of(
    base: SamplingConfig,
    sampling: &gufo_cli::sampling::Sampling,
) -> (SamplingConfig, SamplingOverrides) {
    // The parser bounded `--top-k` to 32 bits.
    let top_k = sampling.top_k.map(|k| i32::try_from(k).unwrap_or(i32::MAX));
    let size = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
    let config = SamplingConfig {
        temperature: sampling.temperature.unwrap_or(base.temperature),
        top_k: top_k.unwrap_or(base.top_k),
        top_p: sampling.top_p.unwrap_or(base.top_p),
        min_p: sampling.min_p.unwrap_or(base.min_p),
        min_keep: sampling.min_keep.map_or(base.min_keep, size),
        seed: sampling.seed.unwrap_or(base.seed),
        repeat_penalty: sampling.repeat_penalty.unwrap_or(base.repeat_penalty),
        repeat_last_n: sampling.repeat_last_n.map_or(base.repeat_last_n, size),
        frequency_penalty: sampling.frequency_penalty.unwrap_or(base.frequency_penalty),
        presence_penalty: sampling.presence_penalty.unwrap_or(base.presence_penalty),
        ..base
    };
    let supplied = SamplingOverrides {
        temperature: sampling.temperature.is_some(),
        top_k: sampling.top_k.is_some(),
        top_p: sampling.top_p.is_some(),
        min_p: sampling.min_p.is_some(),
        min_keep: sampling.min_keep.is_some(),
        seed: sampling.seed.is_some(),
        repeat_penalty: sampling.repeat_penalty.is_some(),
        repeat_last_n: sampling.repeat_last_n.is_some(),
        frequency_penalty: sampling.frequency_penalty.is_some(),
        presence_penalty: sampling.presence_penalty.is_some(),
    };
    (config, supplied)
}

/// The preset of the text model artifact at `path` (`TextPreset` of the
/// header `prompt` and `serve` map, as `GgufReader::OpenFile` does); an
/// unreadable file has none.
pub fn text_preset_of(path: &Path) -> TextModelPreset {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return TextModelPreset::default();
    };
    Gguf::parse(file.bytes()).map(|gguf| text_preset(&gguf)).unwrap_or_default()
}

/// The sampling defaults of the text provider that claims the model at
/// `path` (`TextProvider::sampling_defaults`), which `prompt` and `chat`
/// resolve on a model's own driver and with text adapters
/// (`ResolvePromptSampling`): the model's preset, but none for Inkling 2
/// Mini and NemoChonk Nano. Their providers register no defaults; their
/// runners', the presets, reach only `serve`'s requests, so their `prompt`
/// and `chat` keep the command line's sampling, greedy unless
/// `--temperature` is given.
pub fn provider_preset_of(path: &Path) -> TextModelPreset {
    match text_preset_of(path) {
        TextModelPreset::Inkling2 | TextModelPreset::NemoChonk => TextModelPreset::Unspecified,
        preset => preset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_control_sets_the_config() {
        let sampling = gufo_cli::sampling::Sampling {
            temperature: Some(0.7),
            top_k: Some(40),
            top_p: Some(0.9),
            min_p: Some(0.05),
            min_keep: Some(2),
            seed: Some(-5),
            repeat_penalty: Some(1.1),
            repeat_last_n: Some(32),
            frequency_penalty: Some(0.2),
            presence_penalty: Some(0.3),
        };
        let (config, supplied) = sampling_of(SamplingConfig::default(), &sampling);
        assert_eq!(
            config,
            SamplingConfig {
                logprobs: None,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.9,
                min_p: 0.05,
                min_keep: 2,
                seed: -5,
                repeat_penalty: 1.1,
                repeat_last_n: 32,
                frequency_penalty: 0.2,
                presence_penalty: 0.3,
                constraint: None,
                reasoning_budget: None,
            }
        );
        assert!(supplied.temperature && supplied.seed && supplied.presence_penalty);
        // Unset options keep the base and are not reported.
        let base = SamplingConfig { seed: 0, ..SamplingConfig::default() };
        let (config, supplied) = sampling_of(
            base.clone(),
            &gufo_cli::sampling::Sampling { top_k: Some(5), ..Default::default() },
        );
        assert_eq!(config, SamplingConfig { top_k: 5, ..base });
        assert_eq!(supplied, SamplingOverrides { top_k: true, ..SamplingOverrides::default() });
    }
}
