//! End-to-end transcription on the device:
//! cargo test -p gufo-qwen3-asr --features gpu --test transcription
//!
//! The parity gate: the generated token IDs equal the reference fixture, and every
//! parity boundary is bit-identical to the C++ engine (hashes of its traces).

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use gufo_ext_asr::{LiveTranscription, LiveTranscriptionOptions};
use gufo_qwen3_asr::{Audio, MAX_LIVE_SESSIONS, Request, Transcriber, audio, prompt};
use serde_json::Value;

/// One loaded model for the tests of this binary, one test at a time, so
/// the cancellation test can count its polls.
fn transcriber() -> std::sync::MutexGuard<'static, Transcriber> {
    static MODEL: OnceLock<Mutex<Transcriber>> = OnceLock::new();
    MODEL
        .get_or_init(|| Mutex::new(Transcriber::load(&common::model_root(), 1024).unwrap()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/qwen3-asr-en.json")).unwrap()
}

fn request(wav: &[u8]) -> Request<'_> {
    Request { audio: Audio::Wav(wav), context: "", language: None, max_new_tokens: 256 }
}

fn live_options(language: Option<&str>) -> LiveTranscriptionOptions<'static> {
    LiveTranscriptionOptions {
        rate: audio::SAMPLE_RATE,
        language: language.map(str::to_string),
        ..LiveTranscriptionOptions::default()
    }
}

/// Streams `samples` to a live session in pushes of `step` samples; the
/// deltas it sent, which must concatenate to its text.
fn stream(model: &Transcriber, samples: &[f32], step: usize, language: Option<&str>) -> String {
    let mut session = model.live(live_options(language)).unwrap();
    let mut deltas = String::new();
    let mut append = |delta: &str| {
        deltas.push_str(delta);
        true
    };
    for piece in samples.chunks(step) {
        assert!(session.push(piece, &mut append).unwrap());
    }
    assert!(session.finish(&mut append).unwrap());
    assert_eq!(session.text(), deltas, "live deltas concatenate to the text");
    deltas
}

#[test]
fn transcript_and_token_ids_match_the_reference() {
    let expected = fixture();
    let wav = common::fixture_wav();
    let model = transcriber();
    let result = model.transcribe(&request(&wav), &|| false, None).unwrap();
    let ids: Vec<u32> = expected["generated_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(result.generated_ids, ids);
    assert_eq!(result.text, expected["text"].as_str().unwrap());
    assert_eq!(result.language, expected["language"].as_str().unwrap());
    for (field, value) in [
        ("audio_samples", result.audio_samples),
        ("mel_frames", result.mel_frames),
        ("audio_tokens", result.audio_tokens),
        ("prompt_tokens", result.prompt_tokens),
    ] {
        assert_eq!(value as u64, expected[field].as_u64().unwrap(), "{field}");
    }
    assert_eq!((result.chunks, result.sample_rate), (1, 16_000));

    // A second request on the same state reproduces the first.
    let again = model.transcribe(&request(&wav), &|| false, None).unwrap();
    assert_eq!(again.generated_ids, result.generated_ids);
}

#[test]
fn parity_boundaries_are_bit_identical_to_the_cpp_engine() {
    let wav = common::fixture_wav();
    let waveform = audio::resample_mono_16k(&audio::decode_recording(&wav).unwrap()).unwrap();
    let features = audio::log_mel_features(&waveform).unwrap();
    let model = transcriber();
    let tokens = audio::audio_embedding_token_count(features.frames).unwrap();
    let ids = prompt::build_prompt(model.tokenizer(), "", None, tokens).unwrap();
    let (encoder, decoder) = model.trace(&features, &ids).unwrap();
    assert_eq!(common::fnv_f32(&encoder.frontend), 0x0e1d_ebd9_7885_d2b3);
    assert_eq!(common::fnv_f32(&encoder.layer0), 0x4f95_1983_5b07_917f);
    assert_eq!(common::fnv_f32(&encoder.output), 0x2836_edf2_1ec8_4b48);
    assert_eq!(common::fnv_f32(&decoder.layer0), 0x999d_de79_1e42_a1a3);
    assert_eq!(common::fnv_f32(&decoder.logits), 0xc6bb_f198_5780_34cf);
}

#[test]
fn partial_transcripts_stream_and_cancellation_stops_the_request() {
    let wav = common::fixture_wav();
    let model = transcriber();
    let mut updates = Vec::new();
    let mut record = |text: &str| {
        updates.push(text.to_string());
        true
    };
    let result = model.transcribe(&request(&wav), &|| false, Some(&mut record)).unwrap();
    assert!(updates.len() > 10, "{updates:?}");
    assert!(updates.windows(2).all(|w| w[1].starts_with(&w[0])), "{updates:?}");
    assert_eq!(updates.last().unwrap(), &result.text);

    let mut seen = 0;
    let mut stop_after_three = |_: &str| {
        seen += 1;
        seen < 3
    };
    let error =
        model.transcribe(&request(&wav), &|| false, Some(&mut stop_after_three)).unwrap_err();
    assert!(error.message.contains("cancelled"), "{error}");

    // Six checks (two frontend admissions among them) precede the wait for
    // the worker; the seventh stops the piece the worker took.
    let polls = Cell::new(0);
    let cancel_in_encoder = || {
        polls.set(polls.get() + 1);
        polls.get() > 6
    };
    let error = model.transcribe(&request(&wav), &cancel_in_encoder, None).unwrap_err();
    assert!(error.message.contains("cancelled"), "{error}");

    // The model recovers from both cancellations.
    let recovered = model.transcribe(&request(&wav), &|| false, None).unwrap();
    assert_eq!(recovered.generated_ids, result.generated_ids);

    // Only undecodable audio is reported as invalid audio.
    let rejected = model.transcribe(&request(&[b'x'; 9]), &|| false, None).unwrap_err();
    assert!(rejected.invalid_audio, "{rejected}");
    let failed = model
        .transcribe(&Request { max_new_tokens: 0, ..request(&wav) }, &|| false, None)
        .unwrap_err();
    assert!(!failed.invalid_audio, "{failed}");
}

#[test]
fn a_forced_language_and_context_change_the_prompt_only() {
    let wav = common::fixture_wav();
    let model = transcriber();
    let forced = Request { language: Some("en"), context: "Podcast about music.", ..request(&wav) };
    let result = model.transcribe(&forced, &|| false, None).unwrap();
    assert_eq!(result.language, "English");
    assert!(result.text.starts_with("Uh huh."), "{}", result.text);
    assert!(result.prompt_tokens > 211);
    let error = model
        .transcribe(&Request { language: Some("xx"), ..request(&wav) }, &|| false, None)
        .unwrap_err();
    assert!(error.message.contains("unsupported"), "{error}");
}

#[test]
fn long_audio_is_split_into_chunks_within_the_context() {
    let wav = common::fixture_wav();
    let waveform = audio::resample_mono_16k(&audio::decode_recording(&wav).unwrap()).unwrap();
    // Four copies (60 s) with a 512-token capacity and 128 tokens per piece
    // need several chunks (Gufo's `transcription_hip_test.cpp`).
    let long: Vec<f32> = waveform.iter().copied().cycle().take(waveform.len() * 4).collect();
    let small = Request { audio: Audio::Pcm16k(&long), max_new_tokens: 128, ..request(&wav) };
    let model = Transcriber::load(&common::model_root(), 512).unwrap();
    let mut streamed = String::new();
    let mut append = |text: &str| {
        assert!(text.starts_with(&streamed), "streamed transcript only appends");
        streamed = text.to_string();
        true
    };
    let result = model.transcribe(&small, &|| false, Some(&mut append)).unwrap();
    assert!(result.chunks > 1, "{} chunks", result.chunks);
    assert_eq!(result.audio_samples, long.len());
    assert_eq!(streamed, result.text);
    assert!(result.text.contains("Oh yeah"), "{}", result.text);

    // The pieces decode together, each with the tokens it has alone
    // (Gufo's "long recording equals isolated chunk inference and merge").
    let overhead = prompt::build_prompt(model.tokenizer(), "", None, 1).unwrap().len() - 1;
    let budget = 512 - overhead - 128;
    let pieces = audio::split_audio(&long, audio::audio_samples_for_token_budget(budget)).unwrap();
    assert_eq!(pieces.len(), result.chunks);
    let mut text = String::new();
    let mut ids = Vec::new();
    for piece in &pieces {
        let samples = &long[piece.offset..piece.offset + piece.samples];
        let alone = Request { audio: Audio::Pcm16k(samples), ..small };
        let part = model.transcribe(&alone, &|| false, None).unwrap();
        text += &part.text;
        ids.extend(part.generated_ids);
    }
    assert_eq!(result.generated_ids, ids);
    assert_eq!(result.text, text);

    // A shorter request that arrives while the long one runs decodes beside
    // its pieces, and both transcripts equal the serial ones.
    let short = Request { max_new_tokens: 128, ..request(&wav) };
    let alone = model.transcribe(&short, &|| false, None).unwrap();
    assert!(alone.chunks < result.chunks);
    let started = AtomicBool::new(false);
    let (long_result, short_result) = std::thread::scope(|scope| {
        let long = scope.spawn(|| {
            let mut first = |_: &str| {
                started.store(true, Ordering::Release);
                true
            };
            model.transcribe(&small, &|| false, Some(&mut first))
        });
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let transcript = model.transcribe(&short, &|| false, None);
        (long.join().unwrap().unwrap(), transcript.unwrap())
    });
    assert_eq!(long_result.generated_ids, result.generated_ids);
    assert_eq!(short_result.generated_ids, alone.generated_ids);
    assert_eq!(short_result.text, alone.text);
    assert!(model.peak_decode_batch() > 1, "the pieces decode together");

    // A live stream ends with the text of a recording of the same audio:
    // pieces are cut where the recording is cut, also when one push holds
    // several pieces.
    let recording =
        model.transcribe(&Request { max_new_tokens: 256, ..small }, &|| false, None).unwrap();
    assert!(recording.chunks > 1, "the long recording spans pieces");
    let step = audio::SAMPLE_RATE as usize / 10;
    assert_eq!(stream(&model, &long, step, None), recording.text);
    assert_eq!(stream(&model, &long, long.len(), None), recording.text);
}

#[test]
fn live_streams_send_text_while_the_audio_arrives() {
    let wav = common::fixture_wav();
    let mono = audio::resample_mono_16k(&audio::decode_recording(&wav).unwrap()).unwrap();
    let guard = transcriber();
    let model: &Transcriber = &guard;
    let result = model.transcribe(&request(&wav), &|| false, None).unwrap();

    // Pushes of 100 ms send deltas that concatenate to the stream's text.
    let mut live = model.live(live_options(None)).unwrap();
    let mut concatenated = String::new();
    let mut append = |delta: &str| {
        concatenated.push_str(delta);
        true
    };
    for piece in mono.chunks(audio::SAMPLE_RATE as usize / 10) {
        assert!(live.push(piece, &mut append).unwrap());
    }
    // Two passes agreed on text before the stream ended.
    assert!(!live.text().is_empty(), "text is sent while the audio arrives");
    assert!(live.finish(&mut append).unwrap());
    assert_eq!(live.text(), concatenated);

    // A forced language reaches the stream: decoding German instead of the
    // speech's English changes the text. Greedy ties in the translation may
    // resolve differently than in a recording, so only the language counts.
    let german = Request { language: Some("German"), ..request(&wav) };
    assert_ne!(model.transcribe(&german, &|| false, None).unwrap().text, result.text);
    assert_ne!(stream(model, &mono, mono.len(), Some("de")), result.text);

    // The token budget bounds each piece's text.
    let mut capped =
        model.live(LiveTranscriptionOptions { max_new_tokens: 8, ..live_options(None) }).unwrap();
    assert!(capped.push(&mono, &mut |_| true).unwrap());
    assert!(capped.finish(&mut |_| true).unwrap());
    assert!(!capped.text().is_empty() && capped.text().len() < result.text.len());

    // Cancellation stops a stream at once and leaves the model healthy.
    let mut cancelled = model
        .live(LiveTranscriptionOptions {
            is_cancelled: Some(Box::new(|| true)),
            ..live_options(None)
        })
        .unwrap();
    let error = cancelled.push(&mono, &mut |_| true).unwrap_err();
    assert!(error.contains("cancelled"), "{error}");
    let recovered = model.transcribe(&request(&wav), &|| false, None).unwrap();
    assert_eq!(recovered.generated_ids, result.generated_ids);

    // Open streams are bounded and a closed one frees its place.
    drop((live, capped, cancelled));
    let mut sessions: Vec<_> =
        (0..MAX_LIVE_SESSIONS).map(|_| model.live(live_options(None)).unwrap()).collect();
    let refused = model.live(live_options(None)).err().unwrap();
    assert!(refused.contains("session limit"), "{refused}");
    sessions.pop();
    assert!(model.live(live_options(None)).is_ok(), "a closed stream frees its place");
}

#[test]
fn concurrent_requests_decode_together_with_the_tokens_of_one() {
    let wav = common::fixture_wav();
    let guard = transcriber();
    let model: &Transcriber = &guard;
    let plain = request(&wav);
    let named = Request { context: "Names: Gufo.", ..request(&wav) };
    let expected = [
        model.transcribe(&plain, &|| false, None).unwrap().generated_ids,
        model.transcribe(&named, &|| false, None).unwrap().generated_ids,
    ];
    for concurrency in 1..=8 {
        let results: Vec<_> = std::thread::scope(|scope| {
            let requests: Vec<_> = (0..concurrency)
                .map(|i| {
                    let request = if i % 2 == 0 { &plain } else { &named };
                    scope.spawn(move || model.transcribe(request, &|| false, None))
                })
                .collect();
            requests.into_iter().map(|request| request.join().unwrap().unwrap()).collect()
        });
        for (i, result) in results.iter().enumerate() {
            assert_eq!(
                result.generated_ids,
                expected[i % 2],
                "request {i} of {concurrency} concurrent requests"
            );
            assert!(result.timings.queue_ms >= 0.0);
            assert!(result.timings.queue_ms <= result.timings.total_ms);
        }
    }
    assert!(model.peak_decode_batch() > 1, "concurrent requests decode in batched steps");

    // Once the worker idles it frees the extra slots; two requests then
    // start a 256-token extra slot (211 prompt tokens) that grows to 512
    // while it decodes, and keep the tokens of one.
    std::thread::sleep(std::time::Duration::from_millis(50));
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(|| model.transcribe(&plain, &|| false, None));
        let second = model.transcribe(&plain, &|| false, None);
        (first.join().unwrap().unwrap(), second.unwrap())
    });
    assert_eq!(first.generated_ids, expected[0]);
    assert_eq!(second.generated_ids, expected[0]);
}
