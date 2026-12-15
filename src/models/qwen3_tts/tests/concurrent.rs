//! Continuous batching on the CustomVoice model (Gufo #1808's
//! `synthesis_hip_test.cpp`): two, four and eight concurrent requests with
//! mixed texts, seeds and frame limits, buffered and streamed, arriving
//! staggered beside a stream its client cancels, each equal bit for bit to
//! the same request alone; a request queued behind eight busy slots ends at
//! once when cancelled, its check run only on its own thread; and a slot
//! above 0 grows its cache across its first capacity mid-decode and still
//! equals the request alone.
//! cargo test --profile gpu-test -p gufo-qwen3-tts --features gpu,models --test concurrent

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use gufo_ext_tts::{SynthesisRequest, TtsModel};
use gufo_qwen3_tts::config::ModelVariant;
use gufo_qwen3_tts::tts::Qwen3Tts;

/// Gufo's test context: up to eight slots.
const CONTEXT: usize = 1024;

const TEXT: &str = "When the first light reaches the harbor, speak gently, with quiet \
                    confidence and a warm, resonant tone. The boats are still resting beside \
                    the old wooden pier, and the town is slowly waking to another bright \
                    morning. We will walk along the shore together and listen to the waves.";

/// Gufo's request: 64 frames with an instruction and sampling everywhere.
fn base_request() -> SynthesisRequest {
    let mut request = SynthesisRequest {
        text: TEXT.into(),
        language: "english".into(),
        instruct: "A warm adult voice with clear diction and calm confidence.".into(),
        max_new_tokens: 64,
        ..SynthesisRequest::default()
    };
    request.sampling.top_k = 20;
    request.sampling.top_p = 0.85;
    request.sampling.temperature = 0.7;
    request.sampling.predictor_top_k = 30;
    request.sampling.predictor_top_p = 0.9;
    request.sampling.predictor_temperature = 0.8;
    request
}

/// Gufo's eight diverse requests; 2 and 6 stream.
fn requests() -> Vec<(SynthesisRequest, bool)> {
    let variations: [(&str, u32, usize); 8] = [
        ("", 42, 24),
        ("Good morning from the valley, your service window is confirmed.", 101, 18),
        ("Let me check our schedule right away for Friday afternoon.", 202, 28),
        ("Thanks for calling, we will see you soon.", 303, 14),
        ("The boats are still resting beside the old wooden pier.", 404, 20),
        ("Speak gently, with quiet confidence and a warm tone.", 505, 16),
        ("The town is slowly waking to another bright morning.", 606, 22),
        ("We will walk along the shore and listen to the waves.", 707, 15),
    ];
    variations
        .iter()
        .enumerate()
        .map(|(index, &(text, seed, frames))| {
            let mut request = base_request();
            if !text.is_empty() {
                request.text = text.into();
            }
            request.sampling.seed = seed;
            request.max_new_tokens = frames;
            (request, index == 2 || index == 6)
        })
        .collect()
}

/// The codes and the PCM bits of one run, buffered or streamed.
#[derive(Debug, PartialEq)]
struct Outcome {
    codes: Vec<i32>,
    pcm: Vec<u32>,
}

fn synthesize(model: &Qwen3Tts, request: &SynthesisRequest, streamed: bool) -> Outcome {
    if streamed {
        let mut pcm = Vec::new();
        let mut sink = |samples: &[f32]| {
            pcm.extend(samples.iter().map(|s| s.to_bits()));
            true
        };
        let result = model.synthesize(request, Some(&mut sink), &|| false).unwrap();
        assert!(result.samples.is_empty() && result.sample_count == pcm.len());
        Outcome { codes: result.codes, pcm }
    } else {
        let result = model.synthesize(request, None, &|| false).unwrap();
        Outcome { codes: result.codes, pcm: result.samples.iter().map(|s| s.to_bits()).collect() }
    }
}

#[test]
fn concurrent_requests_equal_their_solo_runs() {
    let model = Qwen3Tts::load(&common::model_root(ModelVariant::CustomVoice), CONTEXT).unwrap();
    let requests = requests();
    let solo: Vec<Outcome> =
        requests.iter().map(|(request, streamed)| synthesize(&model, request, *streamed)).collect();
    for outcome in &solo {
        assert!(!outcome.codes.is_empty() && !outcome.pcm.is_empty());
    }
    let mut cancelled = base_request();
    cancelled.sampling.seed = 808;
    cancelled.max_new_tokens = 48;
    for concurrency in [2usize, 4, 8] {
        std::thread::scope(|scope| {
            let model = &model;
            let calls: Vec<_> = requests[..concurrency]
                .iter()
                .enumerate()
                .map(|(index, (request, streamed))| {
                    scope.spawn(move || {
                        // The later half arrives while the first half runs.
                        if index >= concurrency / 2 {
                            std::thread::sleep(Duration::from_millis(60));
                        }
                        synthesize(model, request, *streamed)
                    })
                })
                .collect();
            // A stream whose client goes away at once ends alone.
            let refused = scope.spawn(|| {
                let mut sink = |_: &[f32]| false;
                model.synthesize(&cancelled, Some(&mut sink), &|| false)
            });
            for (index, call) in calls.into_iter().enumerate() {
                let outcome = call.join().unwrap();
                assert_eq!(
                    outcome.codes, solo[index].codes,
                    "C={concurrency} request {index}: codes"
                );
                assert!(
                    outcome.pcm == solo[index].pcm,
                    "C={concurrency} request {index}: PCM bits"
                );
            }
            assert!(refused.join().unwrap().is_err(), "the refused stream fails");
        });
    }
}

#[test]
fn a_request_queued_behind_busy_slots_cancels_at_once() {
    let model = Qwen3Tts::load(&common::model_root(ModelVariant::CustomVoice), CONTEXT).unwrap();
    let busy_done = AtomicUsize::new(0);
    let cancel = AtomicBool::new(false);
    let checked_elsewhere = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (model, busy_done) = (&model, &busy_done);
        let busy: Vec<_> = requests()
            .into_iter()
            .map(|(mut request, _)| {
                request.max_new_tokens = 48;
                scope.spawn(move || {
                    let _ = model.synthesize(&request, None, &|| false);
                    busy_done.fetch_add(1, Ordering::SeqCst);
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(200));
        let queued = scope.spawn(|| {
            let owner = std::thread::current().id();
            model.synthesize(&base_request(), None, &|| {
                if std::thread::current().id() != owner {
                    checked_elsewhere.store(true, Ordering::SeqCst);
                }
                cancel.load(Ordering::SeqCst)
            })
        });
        std::thread::sleep(Duration::from_millis(50));
        cancel.store(true, Ordering::SeqCst);
        let outcome = queued.join().unwrap();
        let finished_first = busy_done.load(Ordering::SeqCst);
        assert!(outcome.is_err(), "the queued request is cancelled");
        assert_eq!(finished_first, 0, "the queued cancel waited for busy requests");
        for call in busy {
            call.join().unwrap();
        }
    });
    assert!(!checked_elsewhere.load(Ordering::SeqCst), "the check ran on another thread");
}

#[test]
fn a_slot_grows_its_cache_and_still_equals_its_solo_run() {
    let model = Qwen3Tts::load(&common::model_root(ModelVariant::CustomVoice), CONTEXT).unwrap();
    let mut request = base_request();
    request.max_new_tokens = 192;
    let solo = synthesize(&model, &request, false);
    // Slot 1 starts at the power of two from 128 that holds the prompt and
    // 32 positions; a prompt of 224 tokens or fewer outgrows it within 192
    // frames, which the request reaches here.
    assert_eq!(solo.codes.len() / 16, 192, "the request runs to its limit");
    std::thread::scope(|scope| {
        let (model, request) = (&model, &request);
        let calls: Vec<_> =
            (0..2).map(|_| scope.spawn(move || synthesize(model, request, false))).collect();
        for call in calls {
            assert!(call.join().unwrap() == solo, "a grown slot equals the request alone");
        }
    });
}
