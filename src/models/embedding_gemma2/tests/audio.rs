//! Host audio preprocessing: the features of 16-kHz samples bit for bit
//! against the C++ extractor, and the decoder bit for bit against the C++
//! decoder and within Gufo's bounds against librosa
//! (`audio_processor_test.cpp`, `audio_decoder_test.cpp`):
//! cargo test -p gufo-embedding-gemma2 --test audio

#![allow(clippy::unwrap_used)]

use gufo_core::json::{self, Value};
use gufo_embedding_gemma2::audio_decoder::{AudioDecodeError, decode_audio};
use gufo_embedding_gemma2::audio_processor::{AudioProcessError, MAX_AUDIO_SAMPLES, process_audio};
use sha2::{Digest, Sha256};

fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    json::parse(&std::fs::read(&path).unwrap()).unwrap()
}

/// The waveforms of `audio_processor_test.cpp`.
fn waveform(count: usize, kind: &str) -> Vec<f32> {
    (0..count)
        .map(|i| match kind {
            "triangle" => {
                let phase = (i % 80) as i32;
                (phase.min(80 - phase) - 20) as f32 / 64.0
            }
            "noise" => ((((i * 73 + i * i * 19) % 1024) as i32) - 512) as f32 / 1024.0,
            _ => 0.0,
        })
        .collect()
}

/// Recorded with tests/reference/cpp_audio_features.cpp from the C++
/// release build: the features match bit for bit.
#[test]
fn features_match_the_cpp_extractor_bit_for_bit() {
    let cases = fixture("audio_features_cpp.json");
    let cases = cases.find("cases").unwrap().items();
    assert_eq!(cases.len(), 15);
    for case in cases {
        let name = case.member_str("name", "");
        let features = process_audio(
            &waveform(case.member_size("samples", 0), &case.member_str("kind", "")),
            case.member_size("padding_samples", 0),
            None,
        )
        .unwrap();
        assert_eq!(
            features.mask.len(),
            case.member_size("frames", 0),
            "{name} frames"
        );
        assert_eq!(
            features.soft_tokens(),
            case.member_size("soft_tokens", 0),
            "{name} tokens"
        );
        let mask: Vec<u8> = case
            .find("mask")
            .unwrap()
            .items()
            .iter()
            .map(|v| v.as_size(0) as u8)
            .collect();
        assert_eq!(features.mask, mask, "{name} mask");
        let bytes: Vec<u8> = features
            .values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let hash: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            hash,
            case.member_str("features_sha256", ""),
            "{name} features"
        );
    }
}

#[test]
fn invalid_waveforms_and_cancellation_are_refused() {
    for samples in [
        Vec::new(),
        vec![0.0; MAX_AUDIO_SAMPLES + 1],
        vec![f32::NAN],
        vec![f32::INFINITY],
    ] {
        assert!(matches!(
            process_audio(&samples, 0, None),
            Err(AudioProcessError::Invalid(_))
        ));
    }
    let cancelled = || true;
    assert_eq!(
        process_audio(&vec![0.0; 16000], 0, Some(&cancelled)),
        Err(AudioProcessError::Cancelled)
    );
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn sha256(samples: &[f32]) -> String {
    let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// librosa's waveforms (libsndfile, the channel mean, SOXR_HQ), with the
/// bounds of the C++ test: the decoders reproduce libsndfile's samples. The
/// resampler has SOXR_HQ's response but not its filter taps: it differs in
/// the transition band (0.913 to 1.0 of 8 kHz), where these full-band probes
/// have energy. Its first output sample differs more: soxr's two-stage plans
/// (22.05 and 44.1 kHz) start the stream differently from a zero-padded
/// filter, which shows when a probe starts abruptly.
#[test]
fn decoded_waveforms_match_librosa() {
    let cases = fixture("audio_decoder_golden.json");
    for case in cases.find("cases").unwrap().items() {
        let name = case.member_str("name", "");
        let bytes = hex(&case.member_str("encoded_hex", ""));
        let expected: Vec<f64> = case
            .find("waveform")
            .unwrap()
            .items()
            .iter()
            .map(|v| v.as_double(0.0))
            .collect();
        let actual = decode_audio(&bytes, None).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(actual.len(), expected.len(), "{name} decoded length");
        let resampled = case
            .find("resampled")
            .filter(|field| field.is_bool())
            .unwrap_or_else(|| panic!("{name} needs a boolean resampled field"))
            .as_bool(false);
        let mut first_error = 0.0f64;
        let mut rest_worst = 0.0f64;
        let mut error_energy = 0.0f64;
        let mut energy = 0.0f64;
        for (i, (&a, &reference)) in actual.iter().zip(&expected).enumerate() {
            assert!(a.is_finite(), "{name} decoded a nonfinite sample");
            let error = (f64::from(a) - reference).abs();
            if i == 0 {
                first_error = error;
                continue;
            }
            rest_worst = rest_worst.max(error);
            error_energy += error * error;
            energy += reference * reference;
        }
        if resampled {
            let relative_db = 10.0 * (error_energy / energy).log10();
            println!(
                "{name}: first sample {first_error}, then at most {rest_worst} and {relative_db} dB"
            );
            assert!(
                first_error < 0.02 && rest_worst < 1e-3 && relative_db < -55.0,
                "{name} resampled waveform differs: first sample {first_error}, then at most \
                 {rest_worst} and {relative_db} dB"
            );
        } else {
            let worst = first_error.max(rest_worst);
            println!("{name}: at most {worst}");
            assert!(worst < 2e-6, "{name} decoded waveform mismatch: {worst}");
        }
        // A truncated container fails, and so does a cancelled decode.
        assert!(
            matches!(
                decode_audio(&bytes[..20], None),
                Err(AudioDecodeError::Invalid(_))
            ),
            "{name} truncated"
        );
        let cancelled = || true;
        assert_eq!(
            decode_audio(&bytes, Some(&cancelled)),
            Err(AudioDecodeError::Failed(
                "embedding audio decoding cancelled or timed out".into()
            )),
            "{name} cancelled"
        );
        assert_eq!(
            decode_audio(&bytes, None).unwrap().len(),
            actual.len(),
            "{name} recovers"
        );
    }
}

/// The C++ decoder's samples bit for bit, as tests/reference/cpp_audio_decoder.cpp
/// recorded them from the Gufo v0.34.0 release build: every golden case and
/// the MP3 without a Xing header.
#[test]
fn decoded_waveforms_match_the_cpp_decoder_bit_for_bit() {
    let golden = fixture("audio_decoder_golden.json");
    let mut inputs: Vec<(String, Vec<u8>)> = golden
        .find("cases")
        .unwrap()
        .items()
        .iter()
        .map(|case| {
            (
                case.member_str("name", ""),
                hex(&case.member_str("encoded_hex", "")),
            )
        })
        .collect();
    inputs.push(("id3-cbr-without-xing.mp3".into(), mp3_without_xing()));
    let recorded = fixture("audio_decoder_cpp.json");
    let cases = recorded.find("cases").unwrap().items();
    assert_eq!(cases.len(), inputs.len());
    for (case, (name, bytes)) in cases.iter().zip(&inputs) {
        assert_eq!(&case.member_str("name", ""), name);
        let samples = decode_audio(bytes, None).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            samples.len(),
            case.member_size("samples", 0),
            "{name} length"
        );
        assert_eq!(
            sha256(&samples),
            case.member_str("sha256", ""),
            "{name} samples"
        );
    }
}

/// 16-bit PCM WAV at 16 kHz is the exact path: integer samples scaled by
/// 2^-15, stereo averaged in f32 like libsndfile.
#[test]
fn pcm_wav_at_16_khz_decodes_exactly() {
    let frames = 1000u32;
    let mut bytes = b"RIFF".to_vec();
    bytes.extend((36 + frames * 4).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes()); // PCM
    bytes.extend(2u16.to_le_bytes()); // channels
    bytes.extend(16_000u32.to_le_bytes());
    bytes.extend(64_000u32.to_le_bytes());
    bytes.extend(4u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend((frames * 4).to_le_bytes());
    for i in 0..frames as i32 {
        bytes.extend(((i * 37 % 65536 - 32768) as i16).to_le_bytes());
        bytes.extend(((i * 91 % 65536 - 32768) as i16).to_le_bytes());
    }
    let decoded = decode_audio(&bytes, None).unwrap();
    assert_eq!(decoded.len(), 1000);
    for (i, &sample) in decoded.iter().enumerate() {
        let i = i as i32;
        let left = f32::from((i * 37 % 65536 - 32768) as i16) * (1.0 / 32768.0);
        let right = f32::from((i * 91 % 65536 - 32768) as i16) * (1.0 / 32768.0);
        assert_eq!(sample.to_bits(), ((left + right) / 2.0).to_bits());
    }
    assert_eq!(
        decode_audio(b"not audio at all", None),
        Err(AudioDecodeError::Invalid(
            "embedding audio could not be decoded".into()
        ))
    );
    assert!(decode_audio(&[], None).is_err());
}

/// Ogg Opus, which Gufo decodes with libopus, is refused.
#[test]
fn ogg_opus_is_refused() {
    // 20 ms of a 440 Hz sine at 48 kHz in Ogg Opus (`audio_decode_test.cpp`).
    let opus = hex(concat!(
        "4f67675300020000000000000000b1fbc83900000000a879f1d601134f707573",
        "486561640101380180bb00000000004f67675300000000000000000000b1fbc8",
        "390100000065cb9a1601344f707573546167730c0000004c61766636322e332e",
        "3130300100000014000000656e636f6465723d4c617663206c69626f7075734f",
        "6767530004f804000000000000b1fbc8390200000095000f2e020d0c08836d82",
        "d01cfdea49fe013fc008066ed53019317066b99418",
    ));
    assert_eq!(
        decode_audio(&opus, None),
        Err(AudioDecodeError::Invalid(
            "embedding audio supports WAV, FLAC, Ogg and MP3".into()
        ))
    );
}

/// A CBR MP3 with an ID3v2 tag and no Xing/Info header (Gufo #828).
fn mp3_without_xing() -> Vec<u8> {
    let path = format!(
        "{}/tests/fixtures/id3-cbr-without-xing.mp3",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(path).unwrap()
}

/// libsndfile estimates 9456 frames from the file size, but 9216 decode.
/// soundfile 0.14.0 (libsndfile 1.2.2), which librosa reads through, returns
/// 9216.
#[test]
fn an_mp3_without_a_xing_header_keeps_its_decoded_samples() {
    let decoded = decode_audio(&mp3_without_xing(), None).unwrap();
    assert_eq!(
        decoded.len(),
        9216,
        "estimated MP3 length keeps decoded samples"
    );
    let energy: f64 = decoded.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    assert!(
        (energy - 56.380433648018936).abs() < 1e-4,
        "energy {energy}"
    );
    for (index, value) in [
        (0, 0.0),
        (1500, -0.09022247046232224),
        (4600, 0.0770723968744278),
        (9215, -0.0002711241249926388),
    ] {
        assert!(
            (f64::from(decoded[index]) - value).abs() < 2e-6,
            "sample {index}"
        );
    }
}
