//! The GPU model against transformers in float32 (`golden.safetensors`, from
//! `tools/reference/golden.py`):
//!
//! cargo test --profile gpu-test -p gufo-nemotron-diarization --features gpu,models --test model

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod support;

use std::sync::OnceLock;

use gufo_nemotron_asr::safetensors::SafetensorsFile;
use gufo_nemotron_diarization::model::{Error, Model, Session};
use gufo_nemotron_diarization::turns::{THRESHOLD, Turn, turns};

const SPEAKERS: usize = 8;

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        Model::load(&support::model_root()).unwrap_or_else(|error| panic!("{error}"))
    })
}

fn golden(name: &str) -> Vec<f32> {
    let golden = SafetensorsFile::open(&support::fixture("golden.safetensors")).unwrap();
    let logits = support::floats(&golden, name);
    logits.iter().map(|logit| 1.0 / (1.0 + (-logit).exp())).collect()
}

/// The largest and the mean difference of two runs' probabilities.
fn differences(actual: &[f32], expected: &[f32]) -> (f32, f32) {
    assert_eq!(actual.len(), expected.len());
    let all = || actual.iter().zip(expected).map(|(a, e)| (a - e).abs());
    (all().fold(0.0, f32::max), all().sum::<f32>() / actual.len() as f32)
}

/// Frames in which a speaker is active in one run only.
fn decisions(actual: &[f32], expected: &[f32]) -> usize {
    actual.iter().zip(expected).filter(|(a, e)| (**a > THRESHOLD) != (**e > THRESHOLD)).count()
}

fn never() -> bool {
    false
}

#[test]
fn a_recording_matches_transformers_and_names_the_speakers() {
    let (samples, parts) = support::conversation();
    let actual = model().diarize(&samples, &never).unwrap();
    let expected = golden("offline");
    let (max, mean) = differences(&actual, &expected);
    let decided = decisions(&actual, &expected);
    println!("offline: max {max:.4}, mean {mean:.6}, {decided} decisions differ");
    assert!(mean < 1e-3, "mean difference {mean}");
    assert!(max < 0.1, "largest difference {max}");
    assert!(decided <= 4, "{decided} decisions differ");

    // Whoever talks in a clip is the first speaker in the English clips and
    // the second in the German ones, and nobody else ever talks.
    let turns = turns(&actual, SPEAKERS, THRESHOLD);
    assert!(turns.iter().all(|turn| turn.speaker < 2), "{turns:?}");
    for (clip, &(begin, end)) in parts.iter().enumerate() {
        let inside = |turn: &&Turn| turn.first * 160 < end && turn.end * 160 > begin;
        let spoken: usize = turns.iter().filter(inside).map(|turn| turn.end - turn.first).sum();
        assert!(turns.iter().filter(inside).all(|turn| turn.speaker == clip % 2), "{turns:?}");
        assert!(spoken * 160 > (end - begin) / 2, "clip {clip}: {spoken} frames");
    }
}

#[test]
fn a_stream_matches_transformers_in_any_split() {
    let (samples, _) = support::conversation();
    let windows = model().config().streaming_mode("low_latency").unwrap();
    let run = |size: usize| {
        let mut session = Session::new(model(), windows).unwrap();
        for block in samples.chunks(size) {
            session.push(block, &never).unwrap();
        }
        session.finish(&never).unwrap();
        session.finish(&never).unwrap();
        assert!(session.push(&samples, &never).is_err());
        session.take_probabilities()
    };
    let actual = run(777);
    let expected = golden("low_latency");
    let (max, mean) = differences(&actual, &expected);
    let decided = decisions(&actual, &expected);
    println!("low latency: max {max:.4}, mean {mean:.6}, {decided} decisions differ");
    assert!(mean < 1e-3, "mean difference {mean}");
    assert!(max < 0.1, "largest difference {max}");
    assert!(decided <= 4, "{decided} decisions differ");
    assert_eq!(run(samples.len()), actual);
}

#[test]
fn short_audio_and_cancellation() {
    // Less than a frame, one frame, and one more than a stacked frame.
    for (samples, frames) in [(0, 0), (159, 0), (160, 1), (9 * 160, 9)] {
        let probabilities = model().diarize(&vec![0.0; samples], &never).unwrap();
        assert_eq!(probabilities.len(), frames * SPEAKERS);
        assert!(probabilities.iter().all(|&p| p < THRESHOLD), "silence has no speaker");
    }
    let (samples, _) = support::conversation();
    assert_eq!(model().diarize(&samples, &|| true).unwrap_err(), Error::Cancelled);
    assert_eq!(model().diarize(&samples[..16_000], &never).unwrap().len(), 100 * SPEAKERS);
}
