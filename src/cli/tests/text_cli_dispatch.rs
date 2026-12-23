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
                "Error: MTP requires --mtp-model PATH: this GGUF carries no MTP block of its \
                 own. Pass the model's separate MTP draft GGUF.\n",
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

/// A GGUF of architecture `test-text` with two blocks, the last an MTP
/// block, and, with `head`, that block's `nextn.eh_proj` tensor (upstream's
/// `CheckBuiltInMtpHead` fixture).
fn mtp_gguf(dir: &std::path::Path, head: bool) -> String {
    let string = |bytes: &mut Vec<u8>, text: &str| {
        bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
        bytes.extend_from_slice(text.as_bytes());
    };
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&u64::from(head).to_le_bytes());
    bytes.extend_from_slice(&3u64.to_le_bytes());
    string(&mut bytes, "general.architecture");
    bytes.extend_from_slice(&8u32.to_le_bytes());
    string(&mut bytes, "test-text");
    for (key, value) in [("test-text.block_count", 2u32), ("test-text.nextn_predict_layers", 1)] {
        string(&mut bytes, key);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    if head {
        string(&mut bytes, "blk.1.nextn.eh_proj.weight");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&32u64.to_le_bytes());
        bytes.extend_from_slice(&16u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 32 * 16 * 4, 0);
    }
    let path = dir.join(if head { "head.gguf" } else { "plain.gguf" });
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
}

/// `--speculative mtp` without `--mtp-model` drafts from a GGUF that carries
/// its own MTP block (Gufo #1853), so the driver's next check, `--context`,
/// refuses the command line; a GGUF that declares the block without its
/// tensors still needs `--mtp-model` (upstream's `CheckBuiltInMtpHead`).
#[test]
fn drivers_draft_from_the_models_own_mtp_block() {
    let dir = tempfile::tempdir().unwrap();
    for (head, message) in [
        (true, "Error: --context is not supported for qwen27-q4 models in prompt or chat\n"),
        (false, "Error: MTP requires --mtp-model PATH: "),
    ] {
        let model = mtp_gguf(dir.path(), head);
        for command in ["prompt", "chat"] {
            let mut args = vec![command, "--model", &model, "--speculative", "mtp", "-c", "8"];
            if command == "prompt" {
                args.push("Hello");
            }
            let output = Command::new(env!("CARGO_BIN_EXE_gufo")).args(&args).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
            assert!(stderr.starts_with(message), "{args:?}: {stderr}");
        }
    }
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

/// Text adapters (Gufo #1536, #1978): only dense Qwen's runner registers
/// them, so for another model `--lora`, `--lora-scaled` and the steering
/// options fail to load as Gufo's registry fails a runner without the
/// capability, naming the first file by its kind, exit 1, before anything
/// loads. The apply flag alone registers nothing and keeps the driver,
/// whose `--context` refusal follows.
#[test]
fn text_adapters_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let model = mtp_gguf(dir.path(), true);
    let refusal = |what: &str| format!("Error loading model '{model}': {what}\n");
    for command in ["prompt", "chat", "bench"] {
        for (adapters, what) in [
            (&["--lora", "a.gguf,b.gguf"][..], "a.gguf: runner does not support text LoRA"),
            (&["--lora-scaled", "a.gguf:0.5"], "a.gguf: runner does not support text LoRA"),
            (
                &["--steering-addition", "s.gguf:0.5", "--lora", "a.gguf"],
                "s.gguf: runner does not support steering vectors",
            ),
        ] {
            let mut args = vec![command, "--model", &model];
            args.extend(adapters);
            if command == "prompt" {
                args.push("Hello");
            }
            let output = Command::new(env!("CARGO_BIN_EXE_gufo")).args(&args).output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
            assert!(stderr.ends_with(&refusal(what)), "{args:?}: {stderr}");
        }
    }
    for command in ["prompt", "chat"] {
        let mut args = vec![command, "--model", &model, "--lora-init-without-apply", "-c", "8"];
        if command == "prompt" {
            args.push("Hello");
        }
        let output = Command::new(env!("CARGO_BIN_EXE_gufo")).args(&args).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(stderr.starts_with("Error: --context is not supported"), "{args:?}: {stderr}");
    }
}

/// `bench --concurrency` above 1 reaches only a driver that measures
/// simultaneous requests (DeepSeek V4 Flash's): another driver refuses it
/// with its provider's ID and the failed load time once the GGUF opens, a
/// file that does not open is left to the load error, and a Loom package
/// refuses it before loading, all with exit status 2 (upstream's
/// `CheckBenchConcurrency`, Gufo #2224).
#[test]
fn bench_refuses_concurrency_it_does_not_measure() {
    let dir = tempfile::tempdir().unwrap();
    let refusal = |id: &str| {
        format!(
            "Error: {id} bench supports --concurrency 1 only; use the serving benchmark for \
             concurrent requests\n"
        )
    };
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_gufo")).args(args).output().unwrap();
        assert!(output.stdout.is_empty(), "{args:?}");
        (output.status.code(), String::from_utf8_lossy(&output.stderr).into_owned())
    };
    let model = empty_gguf(dir.path());
    for concurrency in ["1,2", "4"] {
        let (code, stderr) = run(&["bench", "--model", &model, "--concurrency", concurrency]);
        let message = refusal("qwen27-q4");
        assert_eq!(code, Some(2), "{stderr}");
        assert!(
            stderr.starts_with(&message)
                && stderr[message.len()..].starts_with("[Model Load]: ")
                && stderr.ends_with(" s (failed)\n"),
            "{stderr}"
        );
    }
    let missing = dir.path().join("missing.gguf").to_string_lossy().into_owned();
    let (code, stderr) = run(&["bench", "--model", &missing, "-c", "2"]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.starts_with(&format!("Error loading GGUF model '{missing}': ")), "{stderr}");

    let package = dir.path().join("package");
    std::fs::create_dir(&package).unwrap();
    std::fs::write(
        package.join("model.json"),
        r#"{"schema_version": 1, "programs": {}, "services": {"chat": {"kind": "text"}}}"#,
    )
    .unwrap();
    let package = package.to_string_lossy().into_owned();
    assert_eq!(
        run(&["bench", "--model", &package, "--concurrency", "1,2"]),
        (Some(2), refusal("loom-text"))
    );
}
