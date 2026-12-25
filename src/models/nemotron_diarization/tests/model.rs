//! The GPU model against transformers in float32 (`golden.safetensors`, from
//! `tools/reference/golden.py`):
//!
//! cargo test --profile gpu-test -p gufo-nemotron-diarization --features gpu,models --test model

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod support;

use std::sync::OnceLock;

use gufo_ext_asr::Diarizer;
use gufo_nemotron_asr::safetensors::SafetensorsFile;
use gufo_nemotron_diarization::diarizer::NemotronDiarizer;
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

/// The seconds each speaker talks in `probabilities`.
fn spoken(probabilities: &[f32]) -> Vec<f32> {
    let mut seconds = vec![0.0; SPEAKERS];
    for turn in turns(probabilities, SPEAKERS, THRESHOLD) {
        seconds[turn.speaker] += (turn.end - turn.first) as f32 / 100.0;
    }
    seconds
}

/// Known voices keep their places in every session started from them, in
/// whatever order they talk there.
#[test]
fn sessions_start_from_the_speakers_of_another() {
    let (samples, parts) = support::conversation();
    let clip = |index: usize| &samples[parts[index].0..parts[index].1];
    let config = model().config();
    for windows in [config.offline, config.streaming_mode("low_latency").unwrap()] {
        let mut known = Session::new(model(), windows).unwrap();
        known.push(clip(0), &never).unwrap();
        known.push(clip(1), &never).unwrap();
        known.finish(&never).unwrap();
        let speakers = known.speakers();
        let run = |mut session: Session<'static>, clip: &[f32]| {
            session.push(clip, &never).unwrap();
            session.finish(&never).unwrap();
            session.take_probabilities()
        };
        let from = || Session::with_speakers(model(), windows, &speakers).unwrap();
        // The German voice is the second known one, and the first of a
        // session that knows nobody.
        let german = run(from(), clip(3));
        let seconds = spoken(&german);
        assert!(seconds[1] > 3.0 && seconds[0] < 0.2, "{seconds:?}");
        let alone = spoken(&run(Session::new(model(), windows).unwrap(), clip(3)));
        assert!(alone[0] > 3.0 && alone[1] < 0.2, "{alone:?}");
        let english = spoken(&run(from(), clip(2)));
        assert!(english[0] > 3.0 && english[1] < 0.2, "{english:?}");
        // The state is as before: the same audio gives the same bits.
        assert_eq!(run(from(), clip(3)), german);
        println!("{windows:?}: german {seconds:?}, english {english:?}");
    }
}

/// Voices heard as a whole recording are known to live streams and to other
/// recordings, each of which starts from them anew.
#[test]
fn heard_speakers_are_known_live_and_in_recordings() {
    let (samples, parts) = support::conversation();
    let clip = |index: usize| &samples[parts[index].0..parts[index].1];
    let diarizer = NemotronDiarizer::load(&support::model_root()).unwrap();
    let recordings = [clip(0), clip(1)].concat();
    let (activity, heard) = diarizer.hear(&recordings, &never).unwrap();
    assert_eq!(
        activity.probabilities,
        diarizer.diarize(&recordings, None, &never).unwrap().probabilities
    );
    let live = |clip: &[f32]| {
        let mut live = diarizer.live(16_000, Some(&heard)).unwrap();
        let mut heard = live.push(clip, &never).unwrap().probabilities;
        heard.extend(live.rest(&never).unwrap().probabilities);
        heard
    };
    let recorded =
        |clip: &[f32]| diarizer.diarize(clip, Some(&heard), &never).unwrap().probabilities;
    for (name, judge) in [("live", &live as &dyn Fn(&[f32]) -> Vec<f32>), ("recorded", &recorded)] {
        // The German voice first, which is the second known one; then a
        // second of each.
        for (clip, speaker) in
            [(clip(3), 1), (clip(2), 0), (&clip(3)[..16_000], 1), (&clip(2)[..16_000], 0)]
        {
            let seconds = spoken(&judge(clip));
            println!("{name}, {:.1} s: {seconds:?}", clip.len() as f32 / 16_000.0);
            let others = seconds.iter().sum::<f32>() - seconds[speaker];
            assert!(seconds[speaker] > 0.3 && others < 0.2, "{name}: {seconds:?}");
        }
        assert_eq!(judge(clip(3)), judge(clip(3)));
    }
    let foreign: gufo_ext_asr::HeardSpeakers = std::sync::Arc::new(());
    assert!(diarizer.live(16_000, Some(&foreign)).is_err());
}

/// A copy of a session ends or goes on without the session noticing.
#[test]
fn a_live_stream_goes_on_after_its_rest() {
    let (samples, parts) = support::conversation();
    // The last stacked frame is not whole.
    let samples = &samples[..samples.len() - 3 * 160];
    let diarizer = NemotronDiarizer::load(&support::model_root()).unwrap();
    let whole = {
        let windows = model().config().streaming_mode("low_latency").unwrap();
        let mut session = Session::new(model(), windows).unwrap();
        session.push(samples, &never).unwrap();
        session.finish(&never).unwrap();
        session.take_probabilities()
    };
    let mut live = diarizer.live(16_000, None).unwrap();
    let mut decided = Vec::new();
    for block in samples.chunks(1600) {
        decided.extend(live.push(block, &never).unwrap().probabilities);
        if decided.len() % 7 == 0 {
            live.rest(&never).unwrap();
        }
    }
    let rest = live.rest(&never).unwrap();
    assert_eq!((rest.frame_seconds, rest.speakers), (0.01, SPEAKERS));
    assert!(rest.probabilities.len() < 200 * SPEAKERS, "{}", rest.probabilities.len());
    assert_eq!([decided, rest.probabilities].concat(), whole);

    // At a realtime session's rate, up to the end of the first turn: the
    // rest holds the turn's last second.
    let mut live = diarizer.live(24_000, None).unwrap();
    let turn = &samples[parts[0].0..parts[0].1];
    let resampled: Vec<f32> = (0..turn.len() * 3 / 2)
        .map(|index| {
            let at = index as f32 / 1.5;
            let (low, part) = (at as usize, at.fract());
            turn[low] * (1.0 - part) + turn.get(low + 1).unwrap_or(&0.0) * part
        })
        .collect();
    let mut heard = live.push(&resampled, &never).unwrap().probabilities;
    heard.extend(live.rest(&never).unwrap().probabilities);
    assert_eq!(heard.len(), turn.len() / 160 * SPEAKERS);
    let seconds = spoken(&heard);
    assert!(seconds[0] * 16_000.0 > turn.len() as f32 / 2.0, "{seconds:?}");
    assert!(seconds[1..].iter().all(|&seconds| seconds == 0.0), "{seconds:?}");
}
