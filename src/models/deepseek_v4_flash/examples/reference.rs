//! The reference measurements of `tools/ds4/reference.py`, a port of
//! `tests/models/deepseek_v4_flash/official_reference.cpp` with its output
//! files. `--official OUT.json` scores the 105 official 0731 continuations
//! (`tests/models/deepseek_v4_flash/fixtures/official-0731.json`) by forced
//! decoding: per step the target, the greedy token and the target's log
//! probability. `--reference-frontiers OUT-DIR [--prefill-only] [--narrow]`
//! writes the full logits before (and after 128 forced tokens) of chat
//! prompts of 16, 4K, 8K, 12K and 16K tokens prefilled in 2K and 4K calls
//! (`--narrow`: 4K and 12K in 32-token calls), with their prompts, tokens and
//! a manifest for the upstream run. The model is
//! `GUFO_DEEPSEEK_V4_FLASH_MODEL`:
//! cargo run --release -p gufo-deepseek-v4-flash --example reference -- --official OUT.json

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gufo_core::json::Value;
use gufo_deepseek_v4_flash::chat_template::{ChatMessage, ChatTemplateOptions, render_chat};
use gufo_deepseek_v4_flash::engine::Engine;
use sha2::{Digest, Sha256};

// Only the report half of the scorer runs here.
#[allow(dead_code)]
#[path = "../tests/common/official.rs"]
mod official;

use official::{
    Result, finite_logits, first_max_and_logprob, hex, require, score_json,
    score_official_continuations, tokenize,
};

/// `ScoreOfficialReference`: the official continuation report in `output`.
fn score_official(engine: &mut Engine, output: &Path) -> Result<()> {
    let report = score_official_continuations(engine)?;
    std::fs::write(output, score_json(&report)?)
        .map_err(|e| format!("cannot write official score output: {e}"))
}

fn write(path: &Path, bytes: impl AsRef<[u8]>, what: &str) -> Result<()> {
    std::fs::write(path, bytes).map_err(|e| format!("cannot write {what}: {e}"))
}

fn lines(tokens: &[i32]) -> String {
    tokens.iter().map(|t| format!("{t}\n")).collect()
}

/// `DumpReferenceFrontiers`.
fn dump_frontiers(
    engine: &mut Engine,
    directory: &Path,
    prefill_only: bool,
    narrow: bool,
) -> Result<()> {
    require(
        !directory.exists(),
        "frontier output directory already exists",
    )?;
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    let mut continuation = String::new();
    let mut targets = Vec::new();
    while targets.len() < 128 {
        continuation.push_str(
            " Virtual memory maps pages to physical memory. \
             The operating system tracks permissions and page faults.",
        );
        targets = tokenize(engine, &continuation);
    }
    targets.truncate(128);
    write(
        &directory.join("targets.txt"),
        lines(&targets),
        "frontier target tokens",
    )?;

    let messages = |body: String| {
        vec![ChatMessage {
            role: "user".into(),
            content: body,
            ..ChatMessage::default()
        }]
    };
    let options = ChatTemplateOptions::default();
    require(
        tokenize(engine, "x").len() == 1 && tokenize(engine, " x").len() == 1,
        "frontier prefix requires single-token words",
    )?;
    let overhead = engine
        .encode_chat_messages(&messages("x".into()), &[], &options)
        .len()
        - 1;
    let decode_tokens = if prefill_only { 0 } else { targets.len() };
    let vocabulary = engine.vocab.len();
    let mut points = Vec::new();
    let mut manifest = String::new();
    // Narrow MMQ tiles were invisible to the original 2K/4K call grid. Keep
    // the two known regression points available without a full model sweep.
    let (depths, prefill_steps): (&[usize], &[usize]) = if narrow {
        (&[4096, 12288], &[32])
    } else {
        (&[0, 4096, 8192, 12288, 16384], &[2048, 4096])
    };
    for &depth in depths {
        let prefix = if depth == 0 { 16 } else { depth };
        require(
            prefix > overhead,
            "frontier prefix is shorter than chat framing",
        )?;
        let mut body = String::from("x");
        for _ in 1..prefix - overhead {
            body.push_str(" x");
        }
        let chat = messages(body);
        let prompt = engine.encode_chat_messages(&chat, &[], &options);
        require(prompt.len() == prefix, "frontier prefix depth changed")?;
        let stem = depth.to_string();
        write(
            &directory.join(format!("{stem}.tokens.txt")),
            lines(&prompt),
            "frontier prompt tokens",
        )?;
        let prompt_path = directory.join(format!("{stem}.prompt.txt"));
        write(
            &prompt_path,
            render_chat(&chat, &[], &options),
            "frontier prompt",
        )?;
        let absolute = std::path::absolute(&prompt_path).map_err(|e| e.to_string())?;
        for &prefill_step in prefill_steps {
            let mut session = engine
                .create_session(20480, false)
                .map_err(|e| e.to_string())?;
            let _ = writeln!(
                manifest,
                "{prefill_step}\t{depth}\t{prefix}\t{}\t{}",
                session.prefill_capacity(),
                absolute.display()
            );
            let mut end = 0;
            while end < prompt.len() {
                end = prompt.len().min(end + prefill_step);
                session
                    .sync(engine, &prompt[..end])
                    .map_err(|e| e.to_string())?;
            }
            let dump = |suffix: &str, logits: &[f32]| -> Result<String> {
                let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                let path = directory.join(format!("{prefill_step}-{stem}{suffix}.f32"));
                write(&path, &bytes, "frontier logits")?;
                Ok(hex(&Sha256::digest(&bytes)))
            };
            let mut point = Value::object()
                .with("depth", depth as f64)
                .with("prefill_step", prefill_step as f64)
                .with("prefill_capacity", f64::from(session.prefill_capacity()))
                .with("prompt_tokens", prefix as f64);
            let (mut greedy_tokens, mut logprobs) = (Vec::new(), Vec::new());
            let (mut before, mut after) = (None, None);
            for step in 0..=targets.len() {
                let logits = finite_logits(&session, vocabulary, "invalid frontier logits")?;
                let greedy = session.argmax();
                let target = targets.get(step).copied().unwrap_or(0);
                let (best, logprob) = first_max_and_logprob(&logits, target);
                require(
                    greedy == best as i32,
                    "frontier argmax differs from its full logits",
                )?;
                if step == 0 {
                    before = Some(dump("-before", &logits)?);
                }
                if step == decode_tokens {
                    if !prefill_only {
                        after = Some(dump("-after", &logits)?);
                    }
                    break;
                }
                require(logprob.is_finite(), "invalid frontier target likelihood")?;
                greedy_tokens.push(Value::from(f64::from(greedy)));
                logprobs.push(Value::from(logprob));
                session.eval(engine, target).map_err(|e| e.to_string())?;
            }
            point = point
                .with("greedy", Value::Array(greedy_tokens))
                .with("target_logprobs", Value::Array(logprobs));
            if let Some(before) = before {
                point = point.with("before_sha256", before);
            }
            if let Some(after) = after {
                point = point.with("after_sha256", after);
            }
            points.push(point);
            eprintln!(
                "AR frontier prefill={prefill_step} depth={depth} tokens={decode_tokens} complete"
            );
        }
    }
    write(
        &directory.join("manifest.tsv"),
        manifest,
        "frontier manifest",
    )?;
    let report = Value::object()
        .with("vocab", vocabulary as f64)
        .with("dtype", "float32-le")
        .with(
            "prefill_policy",
            if narrow {
                "explicit 32-token calls"
            } else {
                "explicit 2048/4096-token calls"
            },
        )
        .with("narrow", narrow)
        .with("context_capacity", 20480.0)
        .with(
            "prefix",
            "repeated x words inside the native no-thinking chat template",
        )
        .with("decode_tokens", decode_tokens as f64)
        .with("points", Value::Array(points));
    write(
        &directory.join("summary.json"),
        score_json(&report)?,
        "frontier summary",
    )
}

fn main() -> std::result::Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = std::env::var_os("GUFO_DEEPSEEK_V4_FLASH_MODEL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .ok_or("GUFO_DEEPSEEK_V4_FLASH_MODEL is not set")?;
    let usage = "usage: reference --official OUT.json | \
                 --reference-frontiers OUT-DIR [--prefill-only] [--narrow]";
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (mut prefill_only, mut narrow) = (false, false);
    if let ["--reference-frontiers", _, options @ ..] = args.as_slice() {
        for &option in options {
            match option {
                "--prefill-only" if !prefill_only => prefill_only = true,
                "--narrow" if !narrow => narrow = true,
                _ => return Err(format!("unknown or repeated frontier option: {option}")),
            }
        }
    }
    let mut engine = Engine::open(&model, None)?;
    match args.as_slice() {
        ["--official", output] => score_official(&mut engine, Path::new(output)),
        ["--reference-frontiers", directory, ..] => {
            dump_frontiers(&mut engine, Path::new(directory), prefill_only, narrow)
        }
        _ => Err(usage.into()),
    }
}
