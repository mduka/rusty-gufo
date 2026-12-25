//! The GPU model against the authors' network in float32
//! (`golden.safetensors`, from `tools/reference/golden.py`):
//!
//! cargo test --profile gpu-test -p gufo-redimnet2 --features gpu,models --test model

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod support;

use std::sync::OnceLock;

use gufo_redimnet2::model::{Error, Model};

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        Model::load(&support::model_root()).unwrap_or_else(|error| panic!("{error}"))
    })
}

fn never() -> bool {
    false
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

#[test]
fn prints_match_the_reference() {
    // From short to long, so that the buffers grow, and back.
    for name in ["short", "german", "english", "short"] {
        let samples = support::clip(name);
        let actual = model().part(&samples, &never).unwrap();
        let expected = support::golden(&format!("{name}.print"));
        let largest = actual.iter().zip(&expected).map(|(a, e)| (a - e).abs()).fold(0.0, f32::max);
        let cosine = cosine(&actual, &expected);
        println!("{name}: cosine {cosine:.7}, largest difference {largest:.4}");
        assert_eq!(actual.len(), expected.len());
        assert!(cosine > 0.99999, "{name}: cosine {cosine}");
        assert!(largest < 0.02, "{name}: largest difference {largest}");
    }
}

#[test]
fn prints_tell_the_voices_apart() {
    let print = |samples: &[f32]| model().print(samples, &never).unwrap();
    let (english, german) = (support::clip("english"), support::clip("german"));
    let (first, second) = (print(&english[..80_000]), print(&english[80_000..]));
    let other = print(&german);
    let (same, different) = (cosine(&first, &second), cosine(&first, &other));
    println!("same voice {same:.3}, other voice {different:.3}");
    assert!(same > 0.5 && different < 0.3, "{same} {different}");
    // A print has length 1, whatever the clip's length.
    let long: Vec<f32> = english.iter().chain(&english).copied().collect();
    for (samples, least) in [(&english[16_000..24_000], 0.3), (&long[..], 0.8)] {
        let print = print(samples);
        let length: f32 = print.iter().map(|value| value * value).sum();
        assert!((length - 1.0).abs() < 1e-4, "{length}");
        let same = cosine(&print, &first);
        println!("{:.1} s: {same:.3}", samples.len() as f32 / 16_000.0);
        assert!(same > least, "{same}");
    }
}

/// The same samples give the same bits, also beside other callers.
#[test]
fn prints_repeat_from_several_threads() {
    let clips = ["short", "german", "english"].map(support::clip);
    let alone = clips.each_ref().map(|samples| model().print(samples, &never).unwrap());
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                for (samples, expected) in clips.iter().zip(&alone) {
                    assert_eq!(&model().print(samples, &never).unwrap(), expected);
                }
            });
        }
    });
}

#[test]
fn requests_end_with_an_error() {
    assert!(matches!(model().print(&[], &never), Err(Error::Failed(_))));
    let samples = support::clip("short");
    assert!(matches!(model().print(&samples, &|| true), Err(Error::Cancelled)));
    assert!(model().part(&[0.0; 200], &never).is_err());
    assert!(model().part(&vec![0.0; 200_000], &never).is_err());
    // Silence has a print too, if a meaningless one.
    assert_eq!(model().print(&[0.0; 16_000], &never).unwrap().len(), 192);
}

/// What a print takes:
/// cargo test … --test model -- --ignored --nocapture
#[test]
#[ignore = "a measurement"]
fn the_time_of_a_print() {
    let samples = support::clip("english");
    for seconds in [1, 2, 3, 6, 10] {
        let samples = &samples[..seconds * 16_000];
        let mut times: Vec<f64> = (0..20)
            .map(|_| {
                let begin = std::time::Instant::now();
                model().print(samples, &never).unwrap();
                begin.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!("{seconds} s: {:.2} ms, {:.2} to {:.2}", times[10], times[0], times[19]);
    }
}
