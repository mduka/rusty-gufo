//! Gemma 4 served through the component cache behind the scheduled backend:
//!
//! GUFO_GEMMA4_MODEL=... GUFO_GEMMA4_MTP_MODEL=... cargo test --profile \
//!   gpu-test -p gufo-gemma4 --features gpu,models --test serving -- --nocapture
//!
//! A conversation whose system prompt is longer than the sliding ring
//! continues its second turn from the first turn's checkpoint (the live
//! session ends in the generation prompt, which the history renders
//! differently) in one step that captures its own checkpoint in place and
//! evaluates the generation prompt as lookahead; then from that RAM
//! checkpoint after another conversation took the only session, and from
//! the disk cache in a new process's backend over the same directory. Each
//! continuation from a checkpoint emits the tokens and log probabilities of
//! the first run of the same request. With GUFO_GEMMA4_MTP_MODEL the drafter's backend does the
//! same, and its greedy tokens equal the autoregressive ones.
//!
//! One model at a time: each backend is dropped before the next loads.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{ChatMessage, ChatRequest, ChatRole};
use gufo_gemma4::draft_policy::{DraftCalibrationScope, DraftPolicy};
use gufo_gemma4::engine::DEFAULT_DRAFT_TOKENS;
use gufo_gemma4::provider_options::PrefillWeights;
use gufo_gemma4::runner::{Gemma4Runner, RunnerOptions};
use gufo_serve::backend::{GenerationResult, TextGenerationBackend};
use gufo_serve::pool::{TextRunnerDiskCacheOptions, TextRunnerPool};
use gufo_serve::scheduled_backend::ScheduledBackend;
use gufo_serve::scheduler::{TextPrefillPolicy, TextSchedulerPolicy};

const CONTEXT: u32 = 8192;
const DECODED: usize = 24;

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// A backend with one session, so a second conversation takes the first
/// one's slot, and a disk cache that keeps every checkpoint; and its pool.
fn backend(
    model: &Path,
    mtp: Option<&Path>,
    disk: &Path,
) -> (
    ScheduledBackend<Gemma4Runner>,
    Arc<TextRunnerPool<Gemma4Runner>>,
) {
    let runner = Gemma4Runner::load(&RunnerOptions {
        model_path: model.to_path_buf(),
        max_context: CONTEXT,
        mtp_model_path: mtp.map(Path::to_path_buf),
        draft_tokens: DEFAULT_DRAFT_TOKENS,
        min_draft_tokens: 1,
        draft_policy: DraftPolicy::Calibrated,
        draft_calibration: DraftCalibrationScope::Shared,
        draft_trace_path: None,
        prefill_weights: PrefillWeights::Off,
        vision_model_path: None,
        image_tokens: 280,
        persistence: true,
    })
    .unwrap();
    let disk = TextRunnerDiskCacheOptions {
        directory: disk.to_path_buf(),
        capacity_bytes: 16 << 30,
        min_checkpoint_step_tokens: 0,
        ..TextRunnerDiskCacheOptions::default()
    };
    let pool = Arc::new(TextRunnerPool::new(Arc::new(runner), 1, Some(disk)).unwrap());
    let backend = ScheduledBackend::new(
        Arc::clone(&pool),
        TextPrefillPolicy::default(),
        TextSchedulerPolicy::default(),
    )
    .unwrap();
    (backend, pool)
}

fn greedy() -> SamplingConfig {
    SamplingConfig {
        temperature: 0.0,
        logprobs: Some(3),
        ..SamplingConfig::default()
    }
}

/// Harbour notes, long enough to wrap the sliding ring of the default
/// prefill chunk.
fn notes(lines: usize) -> String {
    let mut text = String::from("You keep the harbour office's notes.");
    for line in 0..lines {
        text += &format!(
            " Ship {} left berth {} at {}:{:02} carrying {} crates.",
            line * 37 % 1000,
            line % 17,
            line % 24,
            line * 7 % 60,
            line * 13 % 500
        );
    }
    text
}

fn chat(backend: &ScheduledBackend<Gemma4Runner>, messages: &[ChatMessage]) -> GenerationResult {
    let request = ChatRequest::new(messages.to_vec());
    backend
        .chat(&request, DECODED, &greedy(), None, None)
        .unwrap()
}

fn same(name: &str, expected: &GenerationResult, actual: &GenerationResult) {
    assert_eq!(expected.tokens, actual.tokens, "{name}: tokens");
    assert_eq!(
        expected.logprobs, actual.logprobs,
        "{name}: log probabilities"
    );
}

fn reuse(result: &GenerationResult) -> &'static str {
    result.component_cache.as_ref().map_or("none", |c| c.reuse)
}

/// The first two turns of the conversation, the second continuing from the
/// first's checkpoint; a RAM continuation of the second after another
/// conversation took the session; then a new backend's continuation of it
/// from disk. Returns both turns' first runs.
fn conversation(
    model: &Path,
    mtp: Option<&Path>,
    disk: &Path,
) -> (GenerationResult, GenerationResult) {
    let mut messages = vec![
        ChatMessage::new(ChatRole::System, notes(260)),
        ChatMessage::new(ChatRole::User, "Which ship left berth 3 last?"),
    ];
    let (one, two, again) = {
        let (backend, pool) = backend(model, mtp, disk);
        let one = chat(&backend, &messages);
        assert!(
            one.prompt_tokens > 4096,
            "the prompt ({} tokens) does not wrap the ring",
            one.prompt_tokens
        );
        messages.push(ChatMessage::new(
            ChatRole::Assistant,
            String::from_utf8_lossy(&one.text).into_owned(),
        ));
        messages.push(ChatMessage::new(
            ChatRole::User,
            "And which one carried the most crates?",
        ));
        let two = chat(&backend, &messages);
        println!(
            "turn 2: {} of {} prompt tokens cached ({}), {} prefill steps",
            two.cached_prompt_tokens,
            two.prompt_tokens,
            reuse(&two),
            two.prefill_chunks
        );
        assert!(two.cached_prompt_tokens > 0, "turn 2 reused nothing");
        // Its checkpoint before the generation prompt is captured inside the
        // step's one forward, which evaluates the generation prompt as
        // lookahead.
        assert_eq!(
            two.prefill_chunks, 1,
            "turn 2 split its step at the checkpoint"
        );
        let other = chat(
            &backend,
            &[ChatMessage::new(ChatRole::User, "Name three colours.")],
        );
        assert_eq!(other.cached_prompt_tokens, 0);
        let again = chat(&backend, &messages);
        println!(
            "turn 2 from RAM: {} cached, {} bytes restored ({})",
            again.cached_prompt_tokens,
            again.cache_restore_bytes,
            reuse(&again)
        );
        assert_eq!(reuse(&again), "ram", "turn 2 did not continue from RAM");
        // The continuation evaluates the generation prompt in a forward of
        // its own and still emits the first run's tokens and log
        // probabilities.
        same("RAM continuation", &two, &again);
        pool.flush_disk();
        (one, two, again)
    };
    let (backend, _pool) = backend(model, mtp, disk);
    let restored = chat(&backend, &messages);
    println!(
        "turn 2 from disk: {} cached, {} bytes restored ({})",
        restored.cached_prompt_tokens,
        restored.cache_restore_bytes,
        reuse(&restored)
    );
    assert_eq!(
        reuse(&restored),
        "disk",
        "turn 2 did not continue from disk"
    );
    assert_eq!(
        restored.cached_prompt_tokens, again.cached_prompt_tokens,
        "the disk checkpoint is not the RAM one"
    );
    same("disk continuation", &two, &restored);
    (one, two)
}

#[test]
fn conversations_continue_from_every_tier() {
    let Some(model) = env_path("GUFO_GEMMA4_MODEL") else {
        eprintln!("SKIP: GUFO_GEMMA4_MODEL is not set");
        return;
    };
    let directory = tempfile::tempdir().unwrap();
    let (one, two) = conversation(&model, None, &directory.path().join("ar"));
    let Some(mtp) = env_path("GUFO_GEMMA4_MTP_MODEL") else {
        println!("note: GUFO_GEMMA4_MTP_MODEL not set; MTP serving unchecked");
        return;
    };
    let (mtp_one, mtp_two) = conversation(&model, Some(&mtp), &directory.path().join("mtp"));
    // Greedy decoding with the drafter emits the tokens of decoding without
    // it. The log probabilities of the two loads differ in their last bits,
    // from the prompt's logits on.
    assert_eq!(one.tokens, mtp_one.tokens, "MTP turn 1: tokens");
    assert_eq!(two.tokens, mtp_two.tokens, "MTP turn 2: tokens");
    println!("serving: RAM and disk continuations equal the first runs, AR and MTP");
}
