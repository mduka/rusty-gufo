//! Bit equality with Gufo v0.42.0's `core::DecodeAudio` and `core::Resample`
//! on every fixture codec: the status, or the rate, channels, sample count
//! and the SHA-256 of the samples, as `reference/cpp_audio_decode.cpp`
//! recorded them from the C++ release build in `fixtures/audio_decode_cpp.json`.
//!
//! cargo test -p gufo-audio-decode --test cpp_parity

#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_audio_decode::{AudioLimits, Error, Formats, decode_audio, resample};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

/// The bytes of `input`; `a+b` concatenates two files.
fn input(input: &str) -> Vec<u8> {
    input.split('+').flat_map(|name| std::fs::read(fixture(name)).unwrap()).collect()
}

fn status(error: Error) -> &'static str {
    match error {
        Error::Unrecognized => "unrecognized",
        Error::MalformedHeader => "malformed_header",
        Error::UnsupportedCodec => "unsupported_codec",
        Error::UnsupportedLayout => "unsupported_layout",
        Error::OutOfBounds => "out_of_bounds",
        Error::NoAudio => "no_audio",
        Error::TooLong => "too_long",
        Error::Truncated => "truncated",
        Error::NonFinite => "non_finite",
        Error::Stopped => "stopped",
    }
}

/// The recorder's modes.
fn limits(mode: &str) -> AudioLimits {
    let mut limits = AudioLimits::default();
    if mode.starts_with("all") {
        limits.formats = Formats::All;
        limits.max_seconds = 4 * 3600;
        limits.downmix_mono = mode != "all";
    } else if mode == "pcm_wav_32" {
        limits.max_pcm_bits = 32;
        limits.max_seconds = 30 * 60;
    }
    limits
}

fn record(bytes: &[u8], mode: &str) -> Value {
    match decode_audio(bytes, &limits(mode), &mut || false) {
        Ok(mut audio) => {
            if mode == "all_16k" && audio.sample_rate != 16_000 {
                audio.samples = resample(&audio.samples, audio.sample_rate, 16_000).unwrap();
                audio.sample_rate = 16_000;
            }
            let bytes: Vec<u8> = audio.samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            let hash: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
            serde_json::json!({
                "status": "ok",
                "sample_rate": audio.sample_rate,
                "channels": audio.channels,
                "samples": audio.samples.len(),
                "sha256": hash,
            })
        }
        Err(error) => serde_json::json!({ "status": status(error) }),
    }
}

#[test]
fn every_fixture_decodes_as_gufo_does() {
    let text = std::fs::read_to_string(fixture("audio_decode_cpp.json")).unwrap();
    let recorded: Value = serde_json::from_str(&text).unwrap();
    let cases = recorded["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 23 * 5);
    let mut failures = Vec::new();
    for case in cases {
        let (name, mode) = (case["input"].as_str().unwrap(), case["mode"].as_str().unwrap());
        let actual = record(&input(name), mode);
        let mut expected = case.clone();
        let expected = expected.as_object_mut().unwrap();
        expected.remove("input");
        expected.remove("mode");
        let expected = Value::Object(expected.clone());
        if actual != expected {
            failures.push(format!("{name} {mode}: {actual}, C++ {expected}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
