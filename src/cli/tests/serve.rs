//! `gufo serve` startup as a process: cargo test -p gufo --test serve

#![allow(clippy::unwrap_used)]

use std::process::Command;

/// The stderr of a `serve llm` that fails at its missing model, after
/// everything the log level shapes was logged.
fn failed_load(extra: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_gufo"))
        .args(["serve", "llm", "--model", "/nonexistent.gguf"])
        .args(extra)
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{extra:?}");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn log_level_changes_startup_output() {
    assert!(!failed_load(&[]).contains("event=options"));
    for spelling in [&["-v"][..], &["--verbose"], &["--log-level", "debug"]] {
        let stderr = failed_load(spelling);
        assert!(
            stderr.contains("[DEBUG] [server] event=options") && stderr.contains("log_level=debug"),
            "{spelling:?}: {stderr}"
        );
    }
    for level in ["info", "warn", "error"] {
        assert!(!failed_load(&["--log-level", level]).contains("event=options"), "{level}");
    }
    // The queue budget is the first startup line, logged after the level is
    // armed, so the quiet tiers drop it with the rest of the boot sequence.
    for (extra, shown) in [
        (&[][..], true),
        (&["--log-level", "info"], true),
        (&["--log-level", "debug"], true),
        (&["--log-level", "warn"], false),
        (&["--log-level", "error"], false),
    ] {
        assert_eq!(failed_load(extra).contains("event=queue_budget kind=llm"), shown, "{extra:?}");
    }
    // Debug lines report the API key as set without leaking it.
    let keyed = failed_load(&["-v", "--api-key", "super-secret-value"]);
    assert!(keyed.contains("api_key=set"), "{keyed}");
    assert!(!keyed.contains("super-secret-value"), "{keyed}");
    // The load error itself is an error at every tier.
    assert!(failed_load(&["--log-level", "error"]).contains("Error loading model"));
}

/// `serve rerank` on a directory no reranking model claims stops before any
/// weights load, with Gufo's message and exit status 1, after the rerank
/// queue budget and load log lines.
#[test]
fn rerank_refuses_a_directory_no_model_claims() {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_gufo"))
        .args(["serve", "rerank", "--model"])
        .arg(dir.path())
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let expected = format!(
        "Error enabling rerank service: rerank provider not available for model: {}",
        dir.path().display()
    );
    assert!(stderr.contains(&expected), "{stderr}");
    assert!(stderr.contains("event=queue_budget kind=rerank"), "{stderr}");
    assert!(stderr.contains("event=load_started kind=rerank"), "{stderr}");
    assert!(stderr.contains("event=load_failed kind=rerank"), "{stderr}");
}

/// `serve asr` on a directory no speech recognition model claims names the
/// requested model ID, the first `--served-model-name` or else Gufo's
/// default, with exit status 1 (Gufo #2123).
#[test]
fn asr_refuses_a_directory_no_model_claims() {
    let dir = tempfile::tempdir().unwrap();
    for (names, id) in
        [(&[][..], "qwen3-asr-1.7b"), (&["--served-model-name", "dictation"], "dictation")]
    {
        let output = Command::new(env!("CARGO_BIN_EXE_gufo"))
            .args(["serve", "asr", "--model"])
            .arg(dir.path())
            .args(names)
            .env("NO_COLOR", "1")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        let expected = format!(
            "Error enabling Qwen3-ASR service: no ASR provider recognized the model for {id}\n"
        );
        assert!(stderr.contains(&expected), "{stderr}");
    }
}

/// `serve llm --lora` with a model whose runner has no text adapters fails
/// to load as Gufo's adapter registry fails it, naming the first adapter,
/// exit 1, before any weights load (Gufo #1536).
#[test]
fn text_adapters_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("m.gguf");
    std::fs::write(&model, b"").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_gufo"))
        .args(["serve", "llm", "--lora-scaled", "a.gguf:0.5,b.gguf:1", "--model"])
        .arg(&model)
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let expected = format!(
        "Error loading model '{}': a.gguf: runner does not support text LoRA\n",
        model.display()
    );
    assert!(stderr.contains(&expected), "{stderr}");
}
