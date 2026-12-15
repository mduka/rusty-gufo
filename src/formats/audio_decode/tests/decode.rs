//! `decode_audio`, `downmix_mono` and `resample` on generated audio, as
//! Gufo 0.34.0's `tests/core/audio_decode_test.cpp` checks them: libsndfile's
//! float values for each WAV encoding, the strict PCM WAV path, the channel
//! mean, also while decoding, the resampler's response and output length,
//! and the status of each rejection. The Ogg Opus, WebM and MP3 inputs were
//! made with FFmpeg 8 (libopus, LAME 3.101) and -fflags +bitexact; the MP4
//! and ADTS files with FFmpeg 9.
//!
//! cargo test -p gufo-audio-decode --test decode

#![allow(clippy::unwrap_used)]

use std::f64::consts::PI;
use std::path::PathBuf;

use gufo_audio_decode::{
    AudioLimits, DecodedAudio, Error, Formats, decode_audio, downmix_mono, resample,
};

/// EmbeddingGemma 2's limits.
const ALL: AudioLimits = AudioLimits {
    formats: Formats::All,
    max_channels: 8,
    min_sample_rate: 8000,
    max_sample_rate: 192_000,
    max_seconds: 30,
    max_pcm_bits: 16,
    downmix_mono: false,
};

const PCM: u16 = 1;
const FLOAT: u16 = 3;
const ALAW: u16 = 6;
const MULAW: u16 = 7;
const GSM: u16 = 0x31;

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn hex(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap()).collect()
}

/// 20 ms of a 440 Hz sine at 48 kHz in Ogg Opus (the test's `kOpus`).
fn ogg_opus() -> Vec<u8> {
    hex(concat!(
        "4f67675300020000000000000000b1fbc83900000000a879f1d601134f707573",
        "486561640101380180bb00000000004f67675300000000000000000000b1fbc8",
        "390100000065cb9a1601344f707573546167730c0000004c61766636322e332e",
        "3130300100000014000000656e636f6465723d4c617663206c69626f7075734f",
        "6767530004f804000000000000b1fbc8390200000095000f2e020d0c08836d82",
        "d01cfdea49fe013fc008066ed53019317066b99418",
    ))
}

fn put(bytes: &mut Vec<u8>, value: u64, size: usize) {
    bytes.extend_from_slice(&value.to_le_bytes()[..size]);
}

/// A RIFF WAV with one `fmt ` chunk (with `cbSize` for non-PCM formats) and
/// one `data` chunk that declares `data_size` bytes, by default those of
/// `data`.
fn wav_sized(
    format: u16,
    channels: u16,
    rate: u32,
    bits: u16,
    data: &[u8],
    size: usize,
) -> Vec<u8> {
    let extended = format != PCM;
    let align = channels * bits / 8;
    let mut wav = b"RIFF".to_vec();
    put(&mut wav, (4 + 8 + if extended { 18 } else { 16 } + 8 + data.len()) as u64, 4);
    wav.extend_from_slice(b"WAVEfmt ");
    put(&mut wav, if extended { 18 } else { 16 }, 4);
    put(&mut wav, u64::from(format), 2);
    put(&mut wav, u64::from(channels), 2);
    put(&mut wav, u64::from(rate), 4);
    put(&mut wav, u64::from(rate) * u64::from(align), 4);
    put(&mut wav, u64::from(align), 2);
    put(&mut wav, u64::from(bits), 2);
    if extended {
        put(&mut wav, 0, 2);
    }
    wav.extend_from_slice(b"data");
    put(&mut wav, size as u64, 4);
    wav.extend_from_slice(data);
    wav
}

fn wav(format: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    wav_sized(format, channels, rate, bits, data, data.len())
}

/// A `WAVE_FORMAT_EXTENSIBLE` WAV whose samples have `valid` of `bits` bits.
fn wav_extensible(subformat: u16, channels: u16, bits: u16, valid: u16, data: &[u8]) -> Vec<u8> {
    let rate = 16_000u64;
    let align = u64::from(channels * bits / 8);
    let mut wav = b"RIFF".to_vec();
    put(&mut wav, (4 + 8 + 40 + 8 + data.len()) as u64, 4);
    wav.extend_from_slice(b"WAVEfmt ");
    put(&mut wav, 40, 4);
    put(&mut wav, 0xfffe, 2);
    put(&mut wav, u64::from(channels), 2);
    put(&mut wav, rate, 4);
    put(&mut wav, rate * align, 4);
    put(&mut wav, align, 2);
    put(&mut wav, u64::from(bits), 2);
    put(&mut wav, 22, 2);
    put(&mut wav, u64::from(valid), 2);
    put(&mut wav, 0, 4); // channel mask
    put(&mut wav, u64::from(subformat), 2);
    wav.extend_from_slice(&[
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71,
    ]);
    wav.extend_from_slice(b"data");
    put(&mut wav, data.len() as u64, 4);
    wav.extend_from_slice(data);
    wav
}

/// G.711 to 16-bit linear PCM, as libsndfile's tables hold it.
fn alaw(byte: u8) -> i16 {
    let value = i32::from(byte ^ 0x55);
    let exponent = (value >> 4) & 7;
    let mantissa = value & 0x0f;
    let magnitude =
        if exponent == 0 { mantissa * 16 + 8 } else { (mantissa * 16 + 0x108) << (exponent - 1) };
    (if value & 0x80 != 0 { magnitude } else { -magnitude }) as i16
}

fn mulaw(byte: u8) -> i16 {
    let value = i32::from(!byte);
    let exponent = (value >> 4) & 7;
    let mantissa = value & 0x0f;
    let magnitude = ((mantissa * 8 + 0x84) << exponent) - 0x84;
    (if value & 0x80 != 0 { -magnitude } else { magnitude }) as i16
}

fn float32(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn decode(bytes: &[u8], limits: &AudioLimits) -> Result<DecodedAudio, Error> {
    decode_audio(bytes, limits, &mut || false)
}

fn expect_equal(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{name}: sample {i} is {a}, expected {e}");
    }
}

fn expect_samples(name: &str, wav: &[u8], expected: &[f32], limits: &AudioLimits) {
    expect_equal(name, &decode(wav, limits).unwrap().samples, expected);
}

fn expect_status(name: &str, result: Result<DecodedAudio, Error>, status: Error) {
    match result {
        Ok(_) => panic!("{name}: decoded, expected {status:?}"),
        Err(error) => {
            assert_eq!(error, status, "{name}: {error}");
            assert!(!error.to_string().is_empty(), "{name}: empty message");
        }
    }
}

/// libsndfile's float view of each WAV encoding: integers over a power of
/// two, the G.711 tables for A-law and mu-law.
#[test]
fn encodings() {
    let mut pcm16 = Vec::new();
    for v in [0i16, 1, -1, 32767, -32768, 12345] {
        put(&mut pcm16, u64::from(v as u16), 2);
    }
    let pcm16_expected =
        [0.0f32, 1.0 / 32768.0, -1.0 / 32768.0, 32767.0 / 32768.0, -1.0, 12345.0 / 32768.0];
    expect_samples("PCM16", &wav(PCM, 1, 16000, 16, &pcm16), &pcm16_expected, &ALL);
    expect_samples(
        "PCM8",
        &wav(PCM, 1, 16000, 8, &[128, 0, 255, 129]),
        &[0.0, -1.0, 127.0 / 128.0, 1.0 / 128.0],
        &ALL,
    );
    let mut pcm24 = Vec::new();
    for v in [1i32, 8388607, -8388608, -2] {
        put(&mut pcm24, u64::from(v as u32), 3);
    }
    let pcm24_expected = [1.0f32 / 8388608.0, 8388607.0 / 8388608.0, -1.0, -2.0 / 8388608.0];
    expect_samples("PCM24", &wav(PCM, 1, 16000, 24, &pcm24), &pcm24_expected, &ALL);
    let mut pcm32 = Vec::new();
    let mut pcm32_expected = Vec::new();
    for v in [1i32, i32::MAX, i32::MIN] {
        put(&mut pcm32, u64::from(v as u32), 4);
        pcm32_expected.push(v as f32 / 2147483648.0);
    }
    expect_samples("PCM32", &wav(PCM, 1, 16000, 32, &pcm32), &pcm32_expected, &ALL);
    let floats = float32(&[0.5, -0.25, 1.5]);
    expect_samples("float32", &wav(FLOAT, 1, 16000, 32, &floats), &[0.5, -0.25, 1.5], &ALL);
    let float64: Vec<u8> = [0.1f64, -0.7].iter().flat_map(|v| v.to_le_bytes()).collect();
    expect_samples(
        "float64",
        &wav(FLOAT, 1, 16000, 64, &float64),
        &[0.1f64 as f32, -0.7f64 as f32],
        &ALL,
    );
    expect_samples(
        "mu-law",
        &wav(MULAW, 1, 16000, 8, &[0x00, 0x80, 0x7f, 0xff]),
        &[-32124.0 / 32768.0, 32124.0 / 32768.0, 0.0, 0.0],
        &ALL,
    );
    expect_samples(
        "A-law",
        &wav(ALAW, 1, 16000, 8, &[0x55, 0xd5, 0x2a, 0xaa]),
        &[-8.0 / 32768.0, 8.0 / 32768.0, -32256.0 / 32768.0, 32256.0 / 32768.0],
        &ALL,
    );

    // Every 16-bit, A-law and mu-law value, over several packets.
    let mut every_pcm16 = Vec::new();
    let mut every_pcm16_expected = Vec::new();
    for v in i16::MIN..=i16::MAX {
        put(&mut every_pcm16, u64::from(v as u16), 2);
        every_pcm16_expected.push(f32::from(v) / 32768.0);
    }
    expect_samples(
        "every PCM16 value",
        &wav(PCM, 1, 16000, 16, &every_pcm16),
        &every_pcm16_expected,
        &ALL,
    );
    let every_byte: Vec<u8> = (0..=u8::MAX).collect();
    let alaw_expected: Vec<f32> =
        every_byte.iter().map(|&b| f32::from(alaw(b)) / 32768.0).collect();
    let mulaw_expected: Vec<f32> =
        every_byte.iter().map(|&b| f32::from(mulaw(b)) / 32768.0).collect();
    expect_samples("every A-law value", &wav(ALAW, 1, 16000, 8, &every_byte), &alaw_expected, &ALL);
    expect_samples(
        "every mu-law value",
        &wav(MULAW, 1, 16000, 8, &every_byte),
        &mulaw_expected,
        &ALL,
    );

    // WAVE_FORMAT_EXTENSIBLE scales by the written width, whatever the valid
    // bits say, and leaves floats unclamped.
    expect_samples(
        "extensible PCM24, 20 valid bits",
        &wav_extensible(PCM, 1, 24, 20, &pcm24),
        &pcm24_expected,
        &ALL,
    );
    expect_samples(
        "extensible PCM16, 12 valid bits",
        &wav_extensible(PCM, 1, 16, 12, &pcm16),
        &pcm16_expected,
        &ALL,
    );
    expect_samples(
        "extensible float32",
        &wav_extensible(FLOAT, 1, 32, 32, &floats),
        &[0.5, -0.25, 1.5],
        &ALL,
    );

    // The strict path decodes the same integers, clamps floats to [-1, 1] and
    // takes PCM24 only when max_pcm_bits allows it.
    let pcm_wav = AudioLimits::default();
    expect_samples("strict PCM16", &wav(PCM, 1, 16000, 16, &pcm16), &pcm16_expected, &pcm_wav);
    let pcm_wav_24 = AudioLimits { max_pcm_bits: 24, ..pcm_wav };
    expect_samples("strict PCM24", &wav(PCM, 1, 16000, 24, &pcm24), &pcm24_expected, &pcm_wav_24);
    expect_samples(
        "strict float32",
        &wav(FLOAT, 1, 16000, 32, &floats),
        &[0.5, -0.25, 1.0],
        &pcm_wav,
    );
}

/// `decode_audio` keeps the channels interleaved; `downmix_mono` takes their
/// float sum in order and divides by their count.
#[test]
fn channels() {
    let mut stereo = Vec::new();
    for v in [1000i16, -200, -3, 7] {
        put(&mut stereo, u64::from(v as u16), 2);
    }
    for limits in [ALL, AudioLimits::default()] {
        let audio = decode(&wav(PCM, 2, 16000, 16, &stereo), &limits).unwrap();
        assert!(audio.sample_rate == 16000 && audio.channels == 2, "stereo info");
        expect_equal(
            "stereo",
            &audio.samples,
            &[1000.0 / 32768.0, -200.0 / 32768.0, -3.0 / 32768.0, 7.0 / 32768.0],
        );
        expect_equal(
            "stereo mean",
            &downmix_mono(&audio.samples, 2).unwrap(),
            &[
                (1000.0f32 / 32768.0 + -200.0 / 32768.0) / 2.0,
                (-3.0f32 / 32768.0 + 7.0 / 32768.0) / 2.0,
            ],
        );
    }
    expect_equal(
        "three channels",
        &downmix_mono(&[0.1, 0.2, 0.4], 3).unwrap(),
        &[(0.1f32 + 0.2 + 0.4) / 3.0],
    );
    assert!(downmix_mono(&[0.1], 0).is_err(), "no channels");
    assert!(downmix_mono(&[0.1, 0.2, 0.3], 2).is_err(), "partial frame");
}

/// `downmix_mono` limits give `downmix_mono`'s samples, block by block while
/// decoding, on both paths.
#[test]
fn downmix_while_decoding() {
    let mut data = Vec::new();
    for n in 0..3000u64 * 3 {
        put(&mut data, (n * 37) & 0xffff, 2);
    }
    // 3,000 frames span packets of symphonia's 1,152 frames; the strict path
    // reads blocks of 16,384 frames.
    let three = wav(PCM, 3, 16000, 16, &data);
    let mut long_data = Vec::new();
    for n in 0..40000u64 * 2 {
        put(&mut long_data, (n * 101) & 0xffff, 2);
    }
    let long_stereo = wav(PCM, 2, 16000, 16, &long_data);
    let pcm_wav = AudioLimits::default();
    for (name, bytes, limits) in [
        ("three channels", three.clone(), ALL),
        ("MP3", fixture("mono-8k.mp3"), ALL),
        ("strict three channels", three, pcm_wav),
        ("strict long stereo", long_stereo, pcm_wav),
    ] {
        let whole = decode(&bytes, &limits).unwrap();
        let mono_limits = AudioLimits { downmix_mono: true, ..limits };
        let mono = decode(&bytes, &mono_limits).unwrap();
        assert!(mono.sample_rate == whole.sample_rate && mono.channels == 1, "{name}: mono info");
        expect_equal(
            &format!("{name}: mono"),
            &mono.samples,
            &downmix_mono(&whole.samples, whole.channels).unwrap(),
        );
    }
}

fn sine(rate: u32, frequency: f64, seconds: f64) -> Vec<f32> {
    let count = (f64::from(rate) * seconds) as usize;
    (0..count).map(|n| (2.0 * PI * frequency * n as f64 / f64::from(rate)).sin() as f32).collect()
}

/// Sines through the resampler: flat and in phase up to 0.85 of the lower
/// Nyquist frequency, gone above it. The first and last eighth see the
/// zeros around the input and are left out.
#[test]
fn resampler() {
    for rate in [8000u32, 11025, 22050, 24000, 32000, 44100, 48000, 96000, 192000] {
        for out_rate in [16000u32, 48000] {
            if rate == out_rate {
                continue;
            }
            let edge = f64::from(rate.min(out_rate)) / 2.0;
            for frequency in [1000.0, 0.85 * edge] {
                let input = sine(rate, frequency, 0.25);
                let output = resample(&input, rate, out_rate).unwrap();
                let name = format!("{rate} Hz to {out_rate} Hz, {frequency} Hz");
                // soxr_oneshot's length: rounded half up.
                let expected_length =
                    (input.len() as f64 / (f64::from(rate) / f64::from(out_rate)) + 0.5) as usize;
                assert_eq!(output.len(), expected_length, "{name}: length");
                let margin = output.len() / 8;
                let worst = (margin..output.len() - margin)
                    .map(|n| {
                        let ideal = (2.0 * PI * frequency * n as f64 / f64::from(out_rate)).sin();
                        (f64::from(output[n]) - ideal).abs()
                    })
                    .fold(0.0f64, f64::max);
                assert!(worst < 1e-4, "{name}: passband error {worst}");
            }
            if rate <= out_rate {
                continue;
            }
            for frequency in [1.02 * f64::from(out_rate) / 2.0, 0.98 * f64::from(rate) / 2.0] {
                let output = resample(&sine(rate, frequency, 0.25), rate, out_rate).unwrap();
                let margin = output.len() / 8;
                let energy: f64 = output[margin..output.len() - margin]
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum();
                let rms = (energy / (output.len() - 2 * margin) as f64).sqrt();
                assert!(
                    rms < 1e-5,
                    "{rate} Hz to {out_rate} Hz, {frequency} Hz: stopband rms {rms}"
                );
            }
        }
    }
    let few = [0.25f32, -0.5, 0.75];
    expect_equal("equal rates copy", &resample(&few, 16000, 16000).unwrap(), &few);
    assert!(resample(&[], 44100, 16000).unwrap().is_empty(), "empty input");
    assert!(resample(&few, 0, 16000).is_err(), "rate 0");
    assert!(resample(&few, 16000 * 65, 16000).is_err(), "ratio above 64");
}

/// 1.66 s of a 440 Hz sine at 8 kHz, mono MP3 at 8 kbit/s without a
/// Xing/Info header (the test's `kMp3`).
#[test]
fn mp3() {
    let mp3 = fixture("mono-8k.mp3");
    let audio = decode(&mp3, &ALL).unwrap();
    assert!(
        audio.sample_rate == 8000 && audio.channels == 1 && audio.samples.len() > 12000,
        "MP3 decodes every frame"
    );
    assert_eq!(
        resample(&audio.samples, 8000, 16000).unwrap().len(),
        2 * audio.samples.len(),
        "MP3 doubles to 16 kHz"
    );
    let limits = AudioLimits { max_seconds: 1, ..ALL };
    expect_status("MP3 past max_seconds", decode(&mp3, &limits), Error::TooLong);
}

/// Ogg Opus decodes at the rate its header asks for (48 kHz here), as long
/// as the last granule position less the pre-skip: 1272 - 312 samples.
#[test]
fn opus() {
    let audio = decode(&ogg_opus(), &ALL).unwrap();
    assert!(
        audio.sample_rate == 48000 && audio.channels == 1 && audio.samples.len() == 960,
        "Opus: 20 ms at 48 kHz, {} samples",
        audio.samples.len()
    );
    let energy: f64 = audio.samples.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    assert!(energy > 1.0, "Opus: energy {energy}");
    expect_status(
        "Opus on the strict path",
        decode(&ogg_opus(), &AudioLimits::default()),
        Error::Unrecognized,
    );
}

/// WebM Opus trims the pre-skip as Ogg Opus does, so the same packets give
/// the same samples. Symphonia does not read the last block's
/// DiscardPadding, so the encoder's end padding stays: 648 of the 1920
/// decoded samples here. MediaRecorder writes none. `opus.webm` is the
/// test's `kWebm`, `kOpus`'s packets remuxed.
#[test]
fn webm() {
    let webm = decode(&fixture("opus.webm"), &ALL).unwrap();
    let ogg = decode(&ogg_opus(), &ALL).unwrap();
    assert!(
        webm.sample_rate == ogg.sample_rate
            && webm.channels == ogg.channels
            && webm.samples.len() == ogg.samples.len() + 648,
        "WebM Opus: {} samples at {} Hz",
        webm.samples.len(),
        webm.sample_rate
    );
    expect_equal("WebM Opus", &webm.samples[..ogg.samples.len()], &ogg.samples);
    expect_status(
        "WebM on the strict path",
        decode(&fixture("opus.webm"), &AudioLimits::default()),
        Error::Unrecognized,
    );
}

fn rms(samples: &[f32]) -> f64 {
    let energy: f64 = samples.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (energy / samples.len() as f64).sqrt()
}

/// MP4 plays its edit list, as FFmpeg does: aac-lc.m4a drops the 1024
/// frames of AAC priming and the end padding of the same packets ADTS
/// carries, and the fragmented copy, with no edit, plays every decoded
/// frame. ALAC is lossless, and Opus in MP4 gives the same samples as its
/// Ogg source.
#[test]
fn mp4() {
    let m4a = decode(&fixture("aac-lc.m4a"), &ALL).unwrap();
    let adts = decode(&fixture("aac-lc.aac"), &ALL).unwrap();
    assert!(
        m4a.sample_rate == 16000 && m4a.channels == 1 && m4a.samples.len() == 8000,
        "AAC in MP4: {} samples at {} Hz",
        m4a.samples.len(),
        m4a.sample_rate
    );
    assert!(
        adts.sample_rate == 16000 && adts.channels == 1 && adts.samples.len() == 9 * 1024,
        "ADTS: every decoded frame"
    );
    expect_equal(
        "AAC in MP4: ADTS samples after the priming",
        &m4a.samples,
        &adts.samples[1024..1024 + 8000],
    );
    expect_equal(
        "fragmented MP4",
        &decode(&fixture("aac-lc-fragmented.mp4"), &ALL).unwrap().samples,
        &adts.samples,
    );
    // The source is a 440 Hz sine of amplitude 1/8: RMS 0.0884.
    let aac_rms = rms(&m4a.samples);
    assert!((aac_rms - 0.0884).abs() < 0.005, "AAC RMS {aac_rms}");

    // HE-AAC, signalled explicitly (object type 5), decodes its AAC-LC core:
    // 16 kHz under SBR's 32 kHz, 11 packets of 1024 frames.
    let he = decode(&fixture("he-aac.m4a"), &ALL).unwrap();
    assert!(
        he.sample_rate == 16000 && he.channels == 1 && he.samples.len() == 11 * 1024,
        "HE-AAC core: {} samples at {} Hz",
        he.samples.len(),
        he.sample_rate
    );
    let he_rms = rms(&he.samples);
    assert!(he_rms > 0.06 && he_rms < 0.095, "HE-AAC RMS {he_rms}");

    expect_equal(
        "ALAC",
        &decode(&fixture("alac.m4a"), &ALL).unwrap().samples,
        &decode(&fixture("sine-16k.wav"), &ALL).unwrap().samples,
    );
    let opus = decode(&fixture("opus.mp4"), &ALL).unwrap();
    assert_eq!(opus.sample_rate, 48000, "Opus in MP4: 48 kHz");
    expect_equal("Opus in MP4", &opus.samples, &decode(&ogg_opus(), &ALL).unwrap().samples);

    expect_status(
        "MP4 on the strict path",
        decode(&fixture("aac-lc.m4a"), &AudioLimits::default()),
        Error::Unrecognized,
    );
    expect_status(
        "MP4 past max_seconds",
        decode(&fixture("aac-lc.m4a"), &AudioLimits { max_seconds: 0, ..ALL }),
        Error::TooLong,
    );

    // Fragments that leave the file are malformed. Symphonia's demuxer loops
    // once per sample a track run declares, for seconds at 2^32 - 1, and
    // panicked on a run whose data offset points before the file.
    let fragmented = fixture("aac-lc-fragmented.mp4");
    let trun = fragmented.windows(4).position(|kind| kind == b"trun").unwrap();
    assert!(trun + 16 <= fragmented.len(), "fragmented MP4 has a track run");
    let mut bytes = fragmented.clone();
    // Flags: only data-offset-present; then the sample count.
    bytes[trun + 4..trun + 12].copy_from_slice(&[0, 0, 0, 1, 0xff, 0xff, 0xff, 0xff]);
    expect_status("MP4 run of 2^32 - 1 samples", decode(&bytes, &ALL), Error::MalformedHeader);
    let mut bytes = fragmented;
    bytes[trun + 12..trun + 16].copy_from_slice(&[0x80, 0, 0, 1]);
    expect_status("MP4 run before the file", decode(&bytes, &ALL), Error::MalformedHeader);
}

/// libsndfile returns only the first physical stream of a chained Ogg file.
/// Symphonia signals the next stream with ResetRequired, rather than EOF.
#[test]
fn chained_vorbis() {
    let first = fixture("vorbis-first.ogg");
    let second = fixture("vorbis-second.ogg");
    let expected = decode(&first, &ALL).unwrap();
    assert!(
        expected.sample_rate == 48000 && expected.channels == 1 && expected.samples.len() == 105600,
        "first Vorbis stream: 2.2 seconds at 48 kHz"
    );
    assert_eq!(
        decode(&second, &ALL).unwrap().samples.len(),
        9600,
        "second Vorbis stream: 0.2 seconds at 48 kHz"
    );
    let mut chained = first.clone();
    chained.extend_from_slice(&second);
    let actual = decode(&chained, &ALL).unwrap();
    assert!(
        actual.sample_rate == expected.sample_rate && actual.channels == expected.channels,
        "chained Vorbis: first stream info"
    );
    expect_equal("chained Vorbis: first stream samples", &actual.samples, &expected.samples);

    // Damage the middle audio page while retaining its final EOS page and
    // declared frame count. A subsequent valid stream must not hide the loss.
    chained[first.len() * 3 / 4] ^= 1;
    expect_status("damaged first Vorbis stream", decode(&chained, &ALL), Error::Truncated);
}

#[test]
fn rejections() {
    let pcm16 = vec![0u8; 320];
    expect_status("empty", decode(&[], &ALL), Error::Unrecognized);
    expect_status("text", decode(&[b'x'; 400], &ALL), Error::Unrecognized);
    // symphonia's WAV reader rejects a format tag it has no codec for.
    expect_status(
        "GSM 6.10",
        decode(&wav(GSM, 1, 8000, 0, &[0; 65 * 4]), &ALL),
        Error::Unrecognized,
    );
    expect_status(
        "nine channels",
        decode(&wav(PCM, 9, 16000, 16, &[0; 9 * 2 * 10]), &ALL),
        Error::OutOfBounds,
    );
    expect_status("7999 Hz", decode(&wav(PCM, 1, 7999, 16, &pcm16), &ALL), Error::OutOfBounds);
    expect_status("192001 Hz", decode(&wav(PCM, 1, 192001, 16, &pcm16), &ALL), Error::OutOfBounds);
    expect_status(
        "31 seconds",
        decode(&wav(PCM, 1, 8000, 16, &vec![0; 8000 * 31 * 2]), &ALL),
        Error::TooLong,
    );
    expect_status(
        "NaN",
        decode(&wav(FLOAT, 1, 16000, 32, &float32(&[0.0, f32::NAN])), &ALL),
        Error::NonFinite,
    );
    let mut cut = wav(PCM, 1, 16000, 16, &pcm16);
    cut.truncate(cut.len() - 100);
    expect_status("cut off", decode(&cut, &ALL), Error::Truncated);
    expect_status(
        "data chunk past the RIFF chunk",
        decode(&wav_sized(PCM, 1, 16000, 16, &pcm16, 2 * pcm16.len()), &ALL),
        Error::Unrecognized,
    );
    expect_status(
        "stopped before decoding",
        decode_audio(&wav(PCM, 1, 16000, 16, &pcm16), &ALL, &mut || true),
        Error::Stopped,
    );
    let mut calls = 0;
    expect_status(
        "stopped while decoding",
        decode_audio(&fixture("mono-8k.mp3"), &ALL, &mut || {
            calls += 1;
            calls > 3
        }),
        Error::Stopped,
    );
}

/// The strict path's own rejections, with the statuses serve, Qwen3-ASR and
/// Qwen3-TTS map to their messages.
#[test]
fn pcm_wav_rejections() {
    let pcm16 = vec![0u8; 320];
    let limits = AudioLimits::default();
    let mut not_riff = wav(PCM, 1, 16000, 16, &pcm16);
    not_riff[0] = b'f';
    expect_status("strict: not RIFF", decode(&not_riff, &limits), Error::Unrecognized);
    expect_status(
        "strict: mu-law",
        decode(&wav(MULAW, 1, 16000, 8, &pcm16), &limits),
        Error::UnsupportedCodec,
    );
    expect_status(
        "strict: PCM24 above max_pcm_bits",
        decode(&wav(PCM, 1, 16000, 24, &[0; 300]), &limits),
        Error::UnsupportedLayout,
    );
    expect_status(
        "strict: nine channels",
        decode(&wav(PCM, 9, 16000, 16, &[0; 9 * 2 * 10]), &limits),
        Error::OutOfBounds,
    );
    let min_8000 = AudioLimits { min_sample_rate: 8000, ..limits };
    expect_status(
        "strict: below min_sample_rate",
        decode(&wav(PCM, 1, 7999, 16, &pcm16), &min_8000),
        Error::OutOfBounds,
    );
    expect_status("strict: no data", decode(&wav(PCM, 1, 16000, 16, &[]), &limits), Error::NoAudio);
    let mut short_fmt = wav(PCM, 1, 16000, 16, &pcm16);
    short_fmt[16] = 14; // fmt chunk size
    expect_status("strict: short fmt chunk", decode(&short_fmt, &limits), Error::MalformedHeader);
    expect_status(
        "strict: 31 seconds",
        decode(&wav(PCM, 1, 8000, 16, &vec![0; 8000 * 31 * 2]), &limits),
        Error::TooLong,
    );
    // Blocks of 16,384 frames: a stop on the second poll ends a longer WAV.
    let mut calls = 0;
    expect_status(
        "strict: stopped while decoding",
        decode_audio(&wav(PCM, 1, 16000, 16, &[0; 20000 * 2]), &limits, &mut || {
            calls += 1;
            calls > 2
        }),
        Error::Stopped,
    );
}
