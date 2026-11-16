//! The component cache's disk tier through the serving pool: a request's
//! checkpoints go to disk, a pool started anew on the same directory (a
//! server restart) restores the prompt from disk, and the continuation has
//! the tokens and log probabilities of the first run. With NVIDIA's LiLiCorr
//! drafter beside the trunk (or `GUFO_NEMOTRON_BOLT_DRAFTER`), so the
//! drafter's rings go through the disk too.
//!
//! GUFO_NEMOTRON_BOLT_GGUF=... cargo test --profile gpu-test -p gufo-nemotron \
//!   --features gpu,models --test disk_cache -- --nocapture

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_core::sampling::{SamplingConfig, TokenLogprobs};
use gufo_core::text::{TextModelRunner, Token};
use gufo_nemotron::engine::{Model, ModelOptions};
use gufo_nemotron::runner::NemotronRunner;
use gufo_serve::pool::{AcquireOptions, TextRunnerDiskCacheOptions, TextRunnerPool};

const CONTEXT: u32 = 8192;
const DECODED: usize = 24;

type Output = Vec<(Token, Option<TokenLogprobs>)>;

fn pool(runner: &Arc<NemotronRunner>, directory: &Path) -> TextRunnerPool<NemotronRunner> {
    TextRunnerPool::new(
        runner.clone(),
        1,
        Some(TextRunnerDiskCacheOptions {
            directory: directory.to_path_buf(),
            capacity_bytes: 8 << 30,
            ..TextRunnerDiskCacheOptions::default()
        }),
    )
    .unwrap()
}

/// Prefills and decodes [`DECODED`] tokens greedily; whether the prompt
/// came from disk and how many of its tokens.
fn run(pool: &TextRunnerPool<NemotronRunner>, prompt: &[Token]) -> (Output, bool, usize) {
    let mut request = pool
        .acquire_with(
            prompt.to_vec(),
            AcquireOptions {
                sampling: SamplingConfig {
                    temperature: 0.0,
                    logprobs: Some(5),
                    ..SamplingConfig::default()
                },
                stop_at_eos: false,
                ..AcquireOptions::default()
            },
        )
        .unwrap();
    let restored = (request.cache_disk_hit(), request.cached_prompt_tokens());
    while !request.prefill_complete() {
        request.prefill(2048).unwrap();
    }
    let mut output = Output::new();
    while output.len() < DECODED {
        let step = request.decode_step(DECODED - output.len()).unwrap();
        output.extend(step.selections.into_iter().map(|s| (s.token, s.logprobs)));
        assert!(!step.stop, "greedy decoding stopped early");
    }
    request.commit().unwrap();
    (output, restored.0, restored.1)
}

fn drafter_path(trunk: &Path) -> PathBuf {
    std::env::var_os("GUFO_NEMOTRON_BOLT_DRAFTER")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let stem = trunk.file_stem().unwrap().to_string_lossy().into_owned();
            trunk.with_file_name(format!("{stem}-LiLiCorr.gguf"))
        })
}

#[test]
fn disk_checkpoints_survive_a_restart() {
    let trunk = common::trunk_path();
    let mut model = Model::load(
        &trunk,
        ModelOptions {
            max_context: CONTEXT,
        },
    )
    .unwrap();
    model.load_drafter(&drafter_path(&trunk)).unwrap();
    let mut runner = NemotronRunner::new(Arc::new(model), CONTEXT, 7, None).unwrap();
    // Fingerprints stand for the files' digests: the identity only has to
    // stay the same across the restart.
    runner
        .set_persistent_identity(&"c".repeat(64), Some(&"d".repeat(64)))
        .unwrap();
    let runner = Arc::new(runner);
    let mut text = String::from("Inventory ledger.\n");
    for i in 0..200 {
        text += &format!(
            "Entry {i} holds {} units of part {}.\n",
            i * 7919 % 1009,
            i * 31 % 97
        );
    }
    text += "Which part does entry 42 hold? Answer briefly, then list the next three entries.";
    let prompt = runner.tokenize(&text).unwrap();
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("nemotron-disk-cache");
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();

    let first = {
        let pool = pool(&runner, &directory);
        let (output, disk, cached) = run(&pool, &prompt);
        assert!(!disk && cached == 0, "a fresh directory restored a prompt");
        pool.flush_disk();
        output
    };
    let files = std::fs::read_dir(&directory).unwrap().count();
    let (second, disk, cached) = run(&pool(&runner, &directory), &prompt);
    println!(
        "prompt of {} tokens: {files} files on disk, restored {cached} tokens from disk: {disk}",
        prompt.len()
    );
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        disk && cached > 0,
        "the restarted pool did not restore from disk"
    );
    assert_eq!(
        first.iter().map(|o| o.0).collect::<Vec<_>>(),
        second.iter().map(|o| o.0).collect::<Vec<_>>(),
        "tokens after a disk restore"
    );
    assert_eq!(first, second, "log probabilities after a disk restore");
}
