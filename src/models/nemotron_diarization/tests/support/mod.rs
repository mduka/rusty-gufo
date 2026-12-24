//! Helpers the tests share: fixtures, golden values and the test audio.

#![allow(dead_code, clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_nemotron_asr::safetensors::SafetensorsFile;

/// A file of `tests/fixtures`.
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

/// `GUFO_NEMOTRON_DIARIZATION_MODEL`, the Hugging Face directory: the model
/// tests fail (rather than skip) without it, since a missing model is not a
/// pass.
pub fn model_root() -> PathBuf {
    std::env::var_os("GUFO_NEMOTRON_DIARIZATION_MODEL")
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!("GUFO_NEMOTRON_DIARIZATION_MODEL must name the Nemotron 3 Diarization directory")
        })
}

/// The values of an F32 tensor of `golden.safetensors`.
pub fn floats(golden: &SafetensorsFile, name: &str) -> Vec<f32> {
    let tensor = golden.find(name).unwrap_or_else(|| panic!("golden lacks {name}"));
    tensor.f32_values().unwrap()
}

/// The Nemotron ASR tests' English and German clips, each twice in turn, with
/// 0.3 s of silence after each, and each clip's first and last sample.
pub fn conversation() -> (Vec<f32>, Vec<(usize, usize)>) {
    let clips = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../nemotron_asr/tests/fixtures");
    let (mut samples, mut parts) = (Vec::new(), Vec::new());
    for name in ["english.wav", "german.wav", "english.wav", "german.wav"] {
        // 16 kHz mono PCM16 behind a 44-byte header.
        let bytes = std::fs::read(clips.join(name)).unwrap();
        let begin = samples.len();
        samples.extend(
            bytes[44..]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0),
        );
        parts.push((begin, samples.len()));
        samples.resize(samples.len() + 4800, 0.0);
    }
    (samples, parts)
}
