//! `gufo transcribe` as a process: cargo test -p gufo [--features gpu]

#![allow(clippy::unwrap_used)]

#[cfg(feature = "gpu")]
use std::path::PathBuf;
use std::process::{Command, Output};

fn gufo(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gufo")).args(args).output().unwrap()
}

#[test]
fn usage_errors_exit_with_two() {
    for args in [
        &["transcribe"][..],
        &["transcribe", "--model", "m"],
        &["transcribe", "--model", "m", "a.wav", "b.wav"],
        &["transcribe", "--model", "m", "a.wav", "--max-tokens", "0"],
        &["transcribe", "--model", "m", "a.wav", "--format", "yaml"],
    ] {
        let output = gufo(args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&output.stderr).starts_with("Error:"), "{args:?}");
    }
    // clap reports an unknown option with its usage.
    let unknown = gufo(&["transcribe", "--model", "m", "a.wav", "--bogus", "1"]);
    assert_eq!(unknown.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&unknown.stderr).into_owned();
    assert!(stderr.starts_with("error: unexpected argument '--bogus' found"), "{stderr}");
    let help = gufo(&["transcribe", "--help"]);
    assert!(help.status.success());
    // Gufo 0.43.0's help text, as clap renders it.
    let text = String::from_utf8_lossy(&help.stdout).into_owned();
    assert!(text.contains("\nUsage: gufo transcribe [OPTIONS] [AUDIO] [OPTIONS] [AUDIO]...\n"));
    assert!(text.contains("-n, --max-tokens <N>"), "{text}");
    assert!(text.starts_with("Transcribe a recording with native speech recognition.\n"), "{text}");
    let missing = gufo(&["transcribe", "--model", "m", "/nonexistent.wav"]);
    assert_eq!(missing.status.code(), Some(1));
}

/// `gufo` alone prints help, and `serve` reports a model it cannot open.
#[test]
fn top_level_help_and_serve_without_a_model() {
    let help = gufo(&[]);
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("\nUsage: "));
    let serve = gufo(&["serve", "--model", "/nonexistent.gguf"]);
    assert_eq!(serve.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&serve.stderr);
    assert!(
        stderr.contains("Error loading model '/nonexistent.gguf': /nonexistent.gguf: No such file"),
        "{stderr}"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn json_report_matches_the_reference_transcript_without_token_ids() {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let model = std::env::var_os("QWEN3_ASR_MODEL_ROOT").map_or_else(
        || {
            home.join(
                ".cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/\
                 7278e1e70fe206f11671096ffdd38061171dd6e5",
            )
        },
        PathBuf::from,
    );
    let audio = home.join(".cache/gufo/fixtures/qwen3-asr-en.wav");
    let output = gufo(&[
        "transcribe",
        "--model",
        model.to_str().unwrap(),
        "--audio",
        audio.to_str().unwrap(),
        "--repeat",
        "2",
        "--format",
        "json",
    ]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../models/qwen3_asr/tests/fixtures/qwen3-asr-en.json"
    ))
    .unwrap();
    assert_eq!(report["schema"], "gufo.transcription.v1");
    assert_eq!(report["backend"], "native-hip");
    // Gufo's report carries the count, not the token IDs.
    assert!(report.get("generated_ids").is_none(), "{report}");
    assert_eq!(report["text"], fixture["text"]);
    assert_eq!(report["generated_tokens"], 49);
    assert_eq!(report["runs"].as_array().unwrap().len(), 2);
    assert!(report["timings"]["load_ms"].as_f64().unwrap() > 0.0);
    assert_eq!(report["runs"][0]["load_ms"], 0.0);
    let keys: Vec<&str> = report.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(&keys[..4], ["schema", "backend", "language", "text"], "C++ key order");
    // Qwen3-ASR reports no times (Gufo #1869): the serializer's fields close
    // the report.
    assert_eq!(&keys[keys.len() - 2..], ["duration", "segments"]);
    assert_eq!(report["segments"], serde_json::json!([]));
    assert!(report.get("words").is_none() && report.get("incomplete").is_none());
    assert!(report.get("raw_model_text").is_none());
}

/// Nemotron 3.5 ASR (`GUFO_NEMOTRON_ASR_MODEL`) through `gufo transcribe`,
/// against Gufo 0.34.0 with the extension: the offline report's text and
/// counts, and `--live` (100 ms pieces at the recording's rate) as text and
/// as the `gufo.live-transcription.v1` report.
#[cfg(feature = "gpu")]
#[test]
fn nemotron_asr_offline_and_live() {
    let Some(model) = std::env::var_os("GUFO_NEMOTRON_ASR_MODEL") else {
        eprintln!("GUFO_NEMOTRON_ASR_MODEL is not set; skipping");
        return;
    };
    let model = PathBuf::from(model);
    let model = model.to_str().unwrap();
    let audio =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../models/nemotron_asr/tests/fixtures/english.wav");
    let text = "The quick brown fox jumps over the lazy dog. Speech recognition turns spoken \
                words into written text one sentence at a time.";
    let output = gufo(&["transcribe", "--model", model, "--format", "json", audio]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["schema"], "gufo.transcription.v1");
    assert_eq!(report["text"], text);
    assert_eq!(report["language"], "English");
    assert_eq!(report["generated_tokens"], 66);
    assert_eq!(report["audio_tokens"], 127);
    assert_eq!(report["mel_frames"], 1008);
    assert_eq!(report["chunks"], 10);

    let live = gufo(&["transcribe", "--model", model, "--live", audio]);
    assert!(live.status.success(), "{}", String::from_utf8_lossy(&live.stderr));
    assert_eq!(String::from_utf8_lossy(&live.stdout), format!("{text}\n"));
    let live = gufo(&["transcribe", "--model", model, "--live", "--format", "json", audio]);
    assert!(live.status.success());
    let report: serde_json::Value = serde_json::from_slice(&live.stdout).unwrap();
    assert_eq!(report["schema"], "gufo.live-transcription.v1");
    assert_eq!(report["text"], text);
    assert_eq!(report["audio_seconds"], 10.08);
    let keys: Vec<&str> =
        report["timings"].as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["slowest_piece_ms", "finish_ms", "total_ms"]);
}
