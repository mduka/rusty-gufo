//! `prompt`, `chat` and `bench` without a draft model, as a process
//! (upstream's `text_cli_dispatch_test.cpp`, `CheckMissingDraftModel`): a
//! model's own driver reads the draft model from the command line, so the
//! command refuses a backend without one before anything loads.
//! cargo test -p gufo --test text_cli_dispatch

#![allow(clippy::unwrap_used)]

use std::process::Command;

/// A GGUF with no tensors and no metadata: it opens, and no model claims
/// it before the draft check.
fn empty_gguf(dir: &std::path::Path) -> String {
    let path = dir.join("model.gguf");
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn drivers_refuse_a_backend_without_its_draft_model() {
    let dir = tempfile::tempdir().unwrap();
    let model = empty_gguf(dir.path());
    for command in ["prompt", "chat", "bench"] {
        for (backend, message) in [
            (
                "mtp",
                "Error: MTP requires --mtp-model PATH. For Qwen4-35B-A3B with embedded MTP \
                 weights, use the same GGUF as --model (the first shard if split). For other \
                 models, use the separate MTP draft GGUF.\n",
            ),
            ("dflash2", "Error: DFlash2 requires --dflash-model\n"),
            ("dspark", "Error: DSpark requires --dspark-model\n"),
        ] {
            let mut args = vec![command, "--model", &model, "--speculative", backend];
            if command == "prompt" {
                args.push("Hello");
            }
            let output = Command::new(env!("CARGO_BIN_EXE_gufo")).args(&args).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
            assert!(
                stderr.starts_with(message)
                    && stderr[message.len()..].starts_with("[Model Load]: ")
                    && stderr.ends_with(" s (failed)\n"),
                "{args:?}: {stderr}"
            );
            assert!(output.stdout.is_empty(), "{args:?}");
        }
    }
}

/// A model's own driver sizes its context and refuses a non-zero
/// `--context` before it loads, as Gufo's own-driver models do (Gufo #1690);
/// a GGUF no other model claims goes to dense Qwen's driver. `--context 0`
/// keeps the native context and passes.
#[test]
fn drivers_refuse_a_context() {
    let dir = tempfile::tempdir().unwrap();
    let model = empty_gguf(dir.path());
    let message = "Error: --context is not supported for qwen27-q4 models in prompt or chat\n";
    for command in ["prompt", "chat"] {
        for context in ["-c", "--context"] {
            let mut args = vec![command, "--model", &model, context, "8192"];
            if command == "prompt" {
                args.push("Hello");
            }
            let output = Command::new(env!("CARGO_BIN_EXE_gufo")).args(&args).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
            assert!(
                stderr.starts_with(message)
                    && stderr[message.len()..].starts_with("[Model Load]: ")
                    && stderr.ends_with(" s (failed)\n"),
                "{args:?}: {stderr}"
            );
            assert!(output.stdout.is_empty(), "{args:?}");
        }
    }
    // A missing draft model is reported first, as Gufo checks it first.
    let output = Command::new(env!("CARGO_BIN_EXE_gufo"))
        .args(["prompt", "--model", &model, "-c", "8192", "--speculative", "dflash2", "Hello"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.starts_with("Error: DFlash2 requires --dflash-model\n"), "{stderr}");
}

/// A raw prompt takes no images (Gufo #1639): a usage error, exit 2, before
/// anything loads.
#[test]
fn raw_prompts_refuse_images() {
    let output = Command::new(env!("CARGO_BIN_EXE_gufo"))
        .args(["prompt", "--model", "m.gguf", "--raw", "--image", "a.png", "Compare"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.starts_with("Error: --raw cannot be used with --image\n"), "{stderr}");
}
