//! The GPU model (`tests/model_test.cpp`), against two references:
//!
//! - transformers in float32 (`golden.safetensors`, `golden.json`, from
//!   `tools/reference/golden.py`) within the C++ test's tolerances: the
//!   subsampling, encoder and projection outputs of the first three chunks,
//!   the prediction network's start state and the joint's logits, and the
//!   token IDs of every golden run with the audio pushed in random pieces;
//! - the C++ extension bit for bit (`cxx_reference.safetensors`, from
//!   `tools/reference/pack_cxx_reference.py`): the same encoder outputs, and
//!   the token IDs and the prediction network's final output of every
//!   golden run with each clip pushed at once.
//!
//! Live sessions are checked as the C++ runner test checks them, and their
//! text deltas against those of Gufo 0.34.0's realtime WebSocket with the
//! extension (`live_reference.json`).
//!
//! cargo test --profile gpu-test -p gufo-nemotron-asr --features gpu,models --test model

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod support;

use std::sync::OnceLock;

use gufo_core::json;
use gufo_ext_asr::LiveDelay;
use gufo_nemotron_asr::language::resolve_language;
use gufo_nemotron_asr::live::{LIVE_LOOKAHEAD, Live};
use gufo_nemotron_asr::model::{EncoderTrace, MAX_PASS_FRAMES, Model, Utterance};
use gufo_nemotron_asr::resampler::Resampler;
use gufo_nemotron_asr::safetensors::{DType, SafetensorsFile};

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        Model::load(&support::model_root()).unwrap_or_else(|error| panic!("{error}"))
    })
}

fn cxx() -> &'static SafetensorsFile {
    static CXX: OnceLock<SafetensorsFile> = OnceLock::new();
    CXX.get_or_init(|| {
        SafetensorsFile::open(&support::fixture("cxx_reference.safetensors")).unwrap()
    })
}

fn cxx_ids(name: &str) -> Vec<u32> {
    let tensor = cxx().find(name).unwrap_or_else(|| panic!("cxx_reference lacks {name}"));
    assert_eq!(tensor.dtype, DType::I32);
    tensor.data().as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b) as u32).collect()
}

/// Bit equality with the C++ output `name`.
fn assert_bits(name: &str, actual: &[f32]) {
    let expected = support::floats(cxx(), name);
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let first = actual.iter().zip(&expected).position(|(a, e)| a.to_bits() != e.to_bits());
    if let Some(index) = first {
        let d = support::compare(actual, &expected);
        panic!(
            "{name} differs from C++ at {index}: {} against {} (max abs {} of {})",
            actual[index], expected[index], d.max_abs, d.max_ref
        );
    }
}

fn language(clip: &str) -> &'static str {
    if clip == "english" { "en-US" } else { "de-DE" }
}

#[test]
fn encoder_matches_transformers_and_cxx() {
    let model = model();
    let golden = SafetensorsFile::open(&support::fixture("golden.safetensors")).unwrap();
    let bins = model.config().encoder.mel_bins;
    for clip in ["english", "german"] {
        let prompt = resolve_language(model.config(), Some(language(clip))).unwrap();
        let features = support::floats(&golden, &format!("{clip}.features"));
        let mut utterance = Utterance::new(model, 13, prompt, MAX_PASS_FRAMES).unwrap();
        // The prediction network's matrices are float16 (float32 sums).
        let start = utterance.decoder_output().unwrap();
        support::assert_close(
            &format!("{clip} decoder start"),
            &start,
            &support::floats(&golden, &format!("{clip}.decoder.start")),
            5e-4,
        );
        assert_bits(&format!("{clip}.decoder.start"), &start);
        let mut at = 0;
        for chunk in 0..3 {
            let frames = if chunk == 0 { 105 } else { 112 };
            let mut trace = EncoderTrace::default();
            utterance
                .encode_features(
                    &features[at * bins..(at + frames) * bins],
                    Some(&mut trace),
                    false,
                )
                .unwrap();
            at += frames;
            // Matrices and the subsampling's activations are float16 (float32
            // sums); single projected values move by up to 0.5 % of the
            // range, the joint's logits much less.
            for (part, values, tolerance) in [
                ("subsampled", &trace.subsampled, 2e-3),
                ("encoder", &trace.hidden, 2e-3),
                ("projected", &trace.projected, 1e-2),
            ] {
                let name = format!("{clip}.{part}.{chunk}");
                support::assert_close(&name, values, &support::floats(&golden, &name), tolerance);
                assert_bits(&name, values);
            }
            if chunk == 0 {
                let logits = utterance.joint_logits(0).unwrap();
                let name = format!("{clip}.joint.start");
                support::assert_close(&name, &logits, &support::floats(&golden, &name), 2e-3);
                assert_bits(&name, &logits);
            }
        }
    }
}

/// Every golden run with the audio pushed in random pieces (eagerly): the
/// token IDs, transcript and counts of transformers' offline transcription.
#[test]
fn transcriptions_match_transformers_in_any_split() {
    let model = model();
    let golden = support::golden_json();
    let mut seed = 1;
    for (clip, entry) in golden.find("clips").unwrap().members() {
        let (audio, _) = support::read_wav(&format!("{clip}.wav"));
        for run in entry.find("runs").unwrap().items() {
            let lookahead = run.member_size("lookahead", 0);
            let prompt = run.member_size("prompt", 0);
            let mut utterance = Utterance::new(model, lookahead, prompt, MAX_PASS_FRAMES).unwrap();
            let mut splits = support::Splits::new(seed);
            seed += 1;
            let mut at = 0;
            while at < audio.len() {
                let n = (audio.len() - at).min(splits.next(9000));
                utterance.push(&audio[at..at + n], true).unwrap();
                at += n;
            }
            utterance.finish().unwrap();
            let label = format!("{clip} {} lookahead {lookahead}", run.member_str("language", ""));
            assert_eq!(utterance.chunks(), run.member_size("chunks", 0), "{label}: chunk count");
            assert_eq!(
                utterance.encoder_frames(),
                run.member_size("encoder_frames", 0),
                "{label}: encoder frames"
            );
            assert_eq!(
                utterance.text().ids(),
                support::ids(run.find("ids").unwrap()),
                "{label}: token IDs"
            );
            assert_eq!(utterance.text().text(), run.member_str("text", ""), "{label}: transcript");
            println!(
                "{label}: {} (encoder {:.1} ms, decoder {:.1} ms)",
                utterance.text().text(),
                utterance.encoder_ms(),
                utterance.decoder_ms()
            );
        }
    }
}

/// Every golden run with the clip pushed at once and finished, as the C++
/// dump ran it: token IDs and the prediction network's final output equal
/// C++ bit for bit.
#[test]
fn transcriptions_match_cxx_bit_for_bit() {
    let model = model();
    let golden = support::golden_json();
    for (clip, entry) in golden.find("clips").unwrap().members() {
        let (audio, _) = support::read_wav(&format!("{clip}.wav"));
        for run in entry.find("runs").unwrap().items() {
            let lookahead = run.member_size("lookahead", 0);
            let prompt = run.member_size("prompt", 0);
            let mut utterance = Utterance::new(model, lookahead, prompt, MAX_PASS_FRAMES).unwrap();
            utterance.push(&audio, false).unwrap();
            utterance.finish().unwrap();
            let name = format!("{clip}.{}.{lookahead}", run.member_str("language", ""));
            assert_eq!(
                utterance.text().ids(),
                cxx_ids(&format!("{name}.ids")),
                "{name}: token IDs"
            );
            assert_bits(&format!("{name}.decoder.end"), &utterance.decoder_output().unwrap());
        }
    }
}

/// The text a golden run of `clip` transcribed.
fn golden_text(clip: &str, language: &str, lookahead: usize) -> String {
    let golden = support::golden_json();
    let runs = golden.find("clips").unwrap().find(clip).unwrap().find("runs").unwrap();
    runs.items()
        .iter()
        .find(|run| {
            run.member_str("language", "") == language
                && run.member_size("lookahead", 0) == lookahead
        })
        .unwrap_or_else(|| panic!("no reference run {clip} {language} {lookahead}"))
        .member_str("text", "")
}

/// `clip` at 24 kHz as a realtime client sends it: upsampled by the live
/// resampler, then 16-bit PCM (`EncodePcm16`) read back as floats.
fn pcm24(clip: &str) -> Vec<f32> {
    let (audio, _) = support::read_wav(clip);
    let mut resampler = Resampler::new(16000, 24000).unwrap();
    let mut up = Vec::new();
    resampler.push(&audio, &mut up).unwrap();
    resampler.finish(&mut up);
    up.iter()
        .map(|&sample| f32::from((sample.clamp(-1.0, 1.0) * 32767.0) as i16) / 32768.0)
        .collect()
}

/// The live part of the C++ runner test: at 16 kHz and at 24 kHz (the clip
/// upsampled by the resampler), pushed in random pieces, the deltas add up
/// to the transcript; at 16 kHz it is the reference's lookahead-6
/// automatic run.
#[test]
fn live_sessions_add_up_to_the_reference() {
    let model = model();
    let (english, _) = support::read_wav("english.wav");
    for rate in [16000u32, 24000] {
        let audio = if rate == 16000 {
            english.clone()
        } else {
            let mut up = Resampler::new(16000, rate).unwrap();
            let mut out = Vec::new();
            up.push(&english, &mut out).unwrap();
            up.finish(&mut out);
            out
        };
        let mut live = Live::new(model, rate, None).unwrap();
        assert_eq!(live.utterance().lookahead(), LIVE_LOOKAHEAD);
        let mut deltas = String::new();
        let mut collect = |delta: &str| {
            deltas.push_str(delta);
            true
        };
        let mut splits = support::Splits::new(rate);
        let mut at = 0;
        while at < audio.len() {
            let n = (audio.len() - at).min(splits.next(4800));
            assert!(live.push(&audio[at..at + n], &mut collect).unwrap());
            at += n;
        }
        assert!(live.finish(&mut collect).unwrap());
        assert_eq!(deltas, live.text(), "deltas add up to the transcript");
        println!("live {rate} Hz: {}", live.text());
        if rate == 16000 {
            assert_eq!(live.text(), golden_text("english", "auto", 6), "live text");
        }
    }
    // A stopping callback ends the push; a bad rate fails.
    let mut live = Live::new(model, 16000, None).unwrap();
    let mut stop = |_: &str| false;
    let mut stopped = false;
    for piece in english.chunks(16000) {
        if !live.push(piece, &mut stop).unwrap() {
            stopped = true;
            break;
        }
    }
    assert!(stopped, "on_text stops the session");
    assert!(Live::new(model, 0, None).is_err(), "zero rate");
}

/// Every delay transcribes as the reference does at its lookahead. Its first
/// text is only printed: with more audio ahead the decoder may be sure of the
/// first word sooner, so a longer delay can report it first.
#[test]
fn live_delays_choose_the_lookahead() {
    let model = model();
    for clip in ["english", "german"] {
        let (audio, _) = support::read_wav(&format!("{clip}.wav"));
        for (delay, lookahead) in [
            (LiveDelay::Minimal, 0),
            (LiveDelay::Low, 3),
            (LiveDelay::Medium, LIVE_LOOKAHEAD),
            (LiveDelay::High, 13),
            (LiveDelay::XHigh, 13),
        ] {
            let mut live = Live::new(model, 16000, Some(delay)).unwrap();
            assert_eq!(live.utterance().lookahead(), lookahead);
            let mut heard = None;
            // 20 ms at a time.
            for (index, piece) in audio.chunks(320).enumerate() {
                let mut collect = |_: &str| {
                    heard.get_or_insert(index);
                    true
                };
                assert!(live.push(piece, &mut collect).unwrap());
            }
            let finish = std::time::Instant::now();
            assert!(live.finish(&mut |_| true).unwrap());
            let finish = finish.elapsed().as_secs_f64() * 1000.0;
            let heard = heard.unwrap();
            println!(
                "{clip} {}: first text after {:.2} s, finish {finish:.1} ms: {}",
                delay.name(),
                (heard + 1) as f64 * 0.02,
                live.text()
            );
            assert_eq!(live.text(), golden_text(clip, "auto", lookahead), "{clip} {delay:?}");
        }
    }
}

/// The text deltas of Gufo 0.34.0's `/v1/realtime` with the C++ extension
/// for the same 24 kHz PCM16 pushed in the same pieces (each append message
/// one push; the reference marks after each append which push sent a
/// delta), and the transcript of each run.
#[test]
fn live_deltas_match_cxx() {
    let model = model();
    let bytes = std::fs::read(support::fixture("live_reference.json")).unwrap();
    let reference = json::parse(&bytes).unwrap();
    for run in reference.find("runs").unwrap().items() {
        let clip = run.member_str("clip", "");
        let piece = run.member_size("piece_samples", 0);
        let audio = pcm24(&clip);
        let mut live = Live::new(model, 24000, None).unwrap();
        // (push, delta) with the finish as push -1.
        let mut deltas: Vec<(i64, String)> = Vec::new();
        for (index, samples) in audio.chunks(piece).enumerate() {
            let mut collect = |delta: &str| {
                deltas.push((index as i64, delta.to_owned()));
                true
            };
            assert!(live.push(samples, &mut collect).unwrap());
        }
        let mut collect = |delta: &str| {
            deltas.push((-1, delta.to_owned()));
            true
        };
        assert!(live.finish(&mut collect).unwrap());
        let expected: Vec<(i64, String)> = run
            .find("deltas")
            .unwrap()
            .items()
            .iter()
            .map(|pair| {
                let pair = pair.items();
                (pair[0].as_double(0.0) as i64, pair[1].str().to_owned())
            })
            .collect();
        let label = format!("{clip} in pieces of {piece} samples");
        assert_eq!(deltas, expected, "{label}: deltas by push");
        assert_eq!(live.text(), run.member_str("transcript", ""), "{label}: transcript");
    }
}
