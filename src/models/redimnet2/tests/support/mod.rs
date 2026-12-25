//! Helpers the tests share: fixtures, golden values and the test audio.

#![allow(dead_code, clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_nemotron_asr::safetensors::SafetensorsFile;

/// A file of `tests/fixtures`.
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

/// `GUFO_REDIMNET2_MODEL`, the Hugging Face directory: the model tests fail
/// (rather than skip) without it, since a missing model is not a pass.
pub fn model_root() -> PathBuf {
    std::env::var_os("GUFO_REDIMNET2_MODEL")
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("GUFO_REDIMNET2_MODEL must name the ReDimNet2+ directory"))
}

/// The values of a tensor of `golden.safetensors`.
pub fn golden(name: &str) -> Vec<f32> {
    let golden = SafetensorsFile::open(&fixture("golden.safetensors")).unwrap();
    golden.find(name).unwrap_or_else(|| panic!("golden lacks {name}")).f32_values().unwrap()
}

/// A 16 kHz clip of the Nemotron ASR tests, as `golden.py` reads it: at most
/// ten seconds, and `short` the first 2.5 s of the English one.
pub fn clip(name: &str) -> Vec<f32> {
    let (file, len) = if name == "short" { ("english", 40_000) } else { (name, 160_000) };
    let clips = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../nemotron_asr/tests/fixtures");
    // Mono PCM16 behind a 44-byte header.
    let bytes = std::fs::read(clips.join(format!("{file}.wav"))).unwrap();
    let samples = bytes[44..].as_chunks::<2>().0.iter();
    samples.map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0).take(len).collect()
}
