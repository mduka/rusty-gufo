//! Upload decoding (`decode_test.cpp`): PCM and float WAV keep the strict
//! reader, other WAV widths, MP3 and Ogg Vorbis go to the shared decoder:
//! cargo test -p gufo-qwen3-asr --test decode

#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use gufo_qwen3_asr::audio::{AudioBuffer, decode_recording, resample_mono_16k};

fn append_le(bytes: &mut Vec<u8>, value: u32, width: usize) {
    bytes.extend_from_slice(&value.to_le_bytes()[..width]);
}

/// A RIFF WAV with one 16-byte fmt chunk and one data chunk.
fn wav(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let block = u32::from(channels) * u32::from(bits) / 8;
    let mut bytes = b"RIFF".to_vec();
    append_le(&mut bytes, 4 + 24 + 8 + data.len() as u32, 4);
    bytes.extend_from_slice(b"WAVEfmt ");
    append_le(&mut bytes, 16, 4);
    append_le(&mut bytes, u32::from(format), 2);
    append_le(&mut bytes, u32::from(channels), 2);
    append_le(&mut bytes, rate, 4);
    append_le(&mut bytes, rate * block, 4);
    append_le(&mut bytes, block, 2);
    append_le(&mut bytes, u32::from(bits), 2);
    bytes.extend_from_slice(b"data");
    append_le(&mut bytes, data.len() as u32, 4);
    bytes.extend_from_slice(data);
    bytes
}

fn rejection(bytes: &[u8]) -> String {
    decode_recording(bytes).expect_err("input was accepted")
}

fn decode(bytes: &[u8]) -> AudioBuffer {
    decode_recording(bytes).unwrap_or_else(|error| panic!("{error}"))
}

/// The workspace root, three levels above this package.
fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn read(path: PathBuf) -> Vec<u8> {
    std::fs::read(&path).unwrap_or_else(|error| panic!("cannot open {}: {error}", path.display()))
}

/// PCM and float WAV keep the strict reader: exact integer scaling, floats
/// clamped to [-1, 1], channels kept for `resample_mono_16k` to mix.
#[test]
fn wav_is_unchanged() {
    let mut pcm = Vec::new();
    for value in [-32768i16, -1, 0, 1, 12345, 32767] {
        for _ in 0..2 {
            pcm.extend_from_slice(&value.to_le_bytes());
        }
    }
    let audio = decode(&wav(1, 2, 16_000, 16, &pcm));
    assert!(
        audio.sample_rate == 16_000 && audio.channels == 2 && audio.samples.len() == 12,
        "PCM16 stereo layout"
    );
    assert!(
        audio.samples[0] == -1.0
            && audio.samples[8] == 12345.0 / 32768.0
            && audio.samples[10] == 32767.0 / 32768.0,
        "PCM16 scaling"
    );

    let floats: Vec<u8> = [1.5f32, -2.0, 0.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        decode(&wav(3, 1, 48_000, 32, &floats)).samples,
        [1.0, -1.0, 0.25],
        "float32 WAV is clamped as before"
    );

    // A PCM WAV the strict reader rejects stays rejected with its reason.
    let mut cut = wav(1, 1, 16_000, 16, &[0; 64]);
    cut.truncate(cut.len() - 10);
    assert_eq!(rejection(&cut), "Qwen3-ASR audio is truncated");
    assert_eq!(
        rejection(&wav(1, 9, 16_000, 16, &[0; 18])),
        "Qwen3-ASR audio must have 1 to 8 channels and at most 192 kHz"
    );
    assert_eq!(
        rejection(&wav(1, 1, 8_000, 16, &vec![0; 8_000 * 2 * (30 * 60 + 1)])),
        "Qwen3-ASR audio must be at most 30 minutes"
    );
}

/// Sample widths the strict reader refuses go to the shared decoder, which
/// mixes them to mono.
#[test]
fn other_wav_widths_decode_to_mono() {
    let audio = decode(&wav(1, 2, 22_050, 8, &[0, 128, 255, 64]));
    assert!(
        audio.sample_rate == 22_050 && audio.channels == 1 && audio.samples.len() == 2,
        "PCM8 stereo decodes to mono"
    );
    assert_eq!(audio.samples[0], -0.5, "PCM8 downmix");
}

#[test]
fn encoded_uploads_decode() {
    let speech = workspace().join("tests/functional/fixtures/audio");
    let reference =
        resample_mono_16k(&decode(&read(speech.join("clear-english-voice.wav")))).unwrap();

    let mp3 = decode(&read(speech.join("clear-english-voice.mp3")));
    assert!(mp3.sample_rate == 16_000 && mp3.channels == 1, "MP3 layout");
    let decoded = resample_mono_16k(&mp3).unwrap();
    // The encoder pads the stream by under a frame; the clip is 10 s.
    assert!(
        decoded.len() >= reference.len() && decoded.len() < reference.len() + 2304,
        "MP3 length"
    );
    // MP3 delays the signal by a fixed number of samples: the best lag must
    // line the clip up with the WAV almost perfectly.
    let mut best = 0.0f64;
    for lag in 0..2304 {
        let (mut dot, mut left, mut right) = (0.0f64, 0.0f64, 0.0f64);
        for (index, &a) in reference.iter().enumerate() {
            let a = f64::from(a);
            let b = decoded.get(index + lag).map_or(0.0, |&b| f64::from(b));
            dot += a * b;
            left += a * a;
            right += b * b;
        }
        best = best.max(dot / (left * right).sqrt());
    }
    assert!(best > 0.99, "MP3 waveform matches the WAV: {best}");

    let vorbis = decode(&read(
        workspace().join("src/formats/audio_decode/tests/fixtures/vorbis-first.ogg"),
    ));
    assert!(
        vorbis.sample_rate == 48_000 && vorbis.channels == 1 && vorbis.samples.len() > 48_000 * 2,
        "Ogg Vorbis layout"
    );

    assert_eq!(
        rejection(b"not audio at all, just some bytes"),
        "Qwen3-ASR input must be WAV, FLAC, MP3 or Ogg Vorbis",
        "unknown input"
    );
}
