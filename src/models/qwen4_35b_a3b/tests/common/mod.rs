//! Artifacts and sampling cases shared by the Qwen4-35B-A3B model tests.

#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;

use gufo_cache::{ComponentId, MutationGuard, ResourceLedger, ResourceLimits, Rows};
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::TextModelRunner;
use gufo_engine_runner::{EngineRunner, EngineSlot};
use gufo_qwen4_35b_a3b::llm_engine::Qwen4expEngine;

/// The context of the C++ QUALITY checks.
pub const CONTEXT: u32 = 6145;

/// The pinned snapshot of `unsloth/Qwen4-35B-A3B-GGUF` (`models.lock.json`)
/// in the Hugging Face cache.
const SNAPSHOT: &str = ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/\
                        400b9113d44de8dfb8541a690aebbeaf8f597d3b";

/// The artifact `variable` names (docs/development/TESTING.md), else `file`
/// of the pinned snapshot in the Hugging Face cache under `$HOME`.
pub fn artifact(variable: &str, file: &str) -> PathBuf {
    std::env::var_os(variable).filter(|path| !path.is_empty()).map_or_else(
        || {
            let home = std::env::var_os("HOME").unwrap_or_default();
            PathBuf::from(home).join(SNAPSHOT).join(file)
        },
        PathBuf::from,
    )
}

/// The first shard of the UD-Q4_K_XL trunk (`GUFO_QWEN4_MODEL`).
pub fn trunk_path() -> PathBuf {
    artifact("GUFO_QWEN4_MODEL", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
}

/// The Q8_0 MTP sidecar (`GUFO_QWEN4_MTP_MODEL`).
pub fn mtp_path() -> PathBuf {
    artifact("GUFO_QWEN4_MTP_MODEL", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")
}

/// RadixArk's DFlash2 drafter, converted and quantized to Q4_K_M
/// (`GUFO_QWEN4_DFLASH_MODEL`, else the pinned snapshot of
/// `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` in the Hugging Face cache).
pub fn dflash_path() -> PathBuf {
    std::env::var_os("GUFO_QWEN4_DFLASH_MODEL").filter(|path| !path.is_empty()).map_or_else(
        || {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(
                ".cache/huggingface/hub/models--gufo-org--Qwen4-35B-A3B-DFlash2-GGUF/\
                 snapshots/66d7eb473e4a26ce6331e7cf78a2551b439e341a/\
                 Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
            )
        },
        PathBuf::from,
    )
}

/// The vision sidecar (`GUFO_QWEN4_MMPROJ`).
pub fn vision_sidecar() -> PathBuf {
    artifact("GUFO_QWEN4_MMPROJ", "mmproj-BF16.gguf")
}

/// `QwenSamplingCases()` (`tests/models/qwen27b/sampling_cases.hpp`).
pub fn sampling_cases() -> Vec<(&'static str, SamplingConfig)> {
    let t = |temperature| SamplingConfig { temperature, ..SamplingConfig::default() };
    let hot = t(0.8);
    let mut cases = vec![
        SamplingConfig::default(),
        t(0.05),
        t(1.0),
        t(2.0),
        SamplingConfig { top_k: 1, ..hot.clone() },
        SamplingConfig { top_k: 3, ..hot.clone() },
        SamplingConfig { top_p: 0.7, ..hot.clone() },
        SamplingConfig { top_p: 0.0, ..hot.clone() },
        SamplingConfig { top_p: 0.0, min_keep: 3, ..hot.clone() },
        SamplingConfig { min_p: 0.3, ..hot.clone() },
        SamplingConfig { min_p: 1.0, ..hot.clone() },
        SamplingConfig { top_k: 1, min_keep: 3, ..hot.clone() },
        SamplingConfig { top_p: 0.01, min_keep: 3, ..hot.clone() },
        SamplingConfig { min_p: 1.0, min_keep: 3, ..hot.clone() },
        SamplingConfig { repeat_penalty: 1.5, ..hot.clone() },
        SamplingConfig { repeat_penalty: 0.7, ..hot.clone() },
        SamplingConfig { frequency_penalty: 0.4, ..hot.clone() },
        SamplingConfig { frequency_penalty: -0.4, ..hot.clone() },
        SamplingConfig { presence_penalty: 0.4, ..hot.clone() },
        SamplingConfig { presence_penalty: -0.4, ..hot.clone() },
        SamplingConfig { repeat_penalty: 1.5, repeat_last_n: 1, ..hot.clone() },
        SamplingConfig {
            repeat_penalty: 1.5,
            repeat_last_n: 0,
            frequency_penalty: 0.4,
            presence_penalty: 0.4,
            ..hot.clone()
        },
        SamplingConfig {
            repeat_penalty: 1.5,
            repeat_last_n: 3,
            frequency_penalty: 0.4,
            presence_penalty: -0.4,
            ..SamplingConfig::default()
        },
        SamplingConfig {
            top_k: 4,
            top_p: 0.7,
            min_p: 0.3,
            min_keep: 2,
            repeat_penalty: 1.2,
            repeat_last_n: 3,
            frequency_penalty: 0.2,
            presence_penalty: -0.1,
            ..hot.clone()
        },
        SamplingConfig { top_k: 1, top_p: 0.01, min_p: 1.0, min_keep: 3, ..hot.clone() },
    ];
    for case in &mut cases {
        case.seed = 73;
    }
    cases[2].seed = 0;
    cases[3].seed = 808;
    NAMES.into_iter().zip(cases).collect()
}

const NAMES: [&str; 25] = [
    "greedy",
    "temperature-cold",
    "temperature",
    "temperature-hot",
    "top-k-one",
    "top-k",
    "top-p",
    "top-p-zero",
    "top-p-zero-floor",
    "min-p",
    "min-p-one",
    "top-k-floor",
    "top-p-floor",
    "min-p-floor",
    "repeat-penalty",
    "repeat-reward",
    "frequency-penalty",
    "frequency-reward",
    "presence-penalty",
    "presence-reward",
    "history-one",
    "history-disabled",
    "greedy-penalties",
    "all-filters",
    "all-floors",
];

/// The guard of a slot no checkpoint borrows from: its writes need no
/// preservation.
pub struct NoGuard;

/// The host's runner over the engine.
pub type Runner = EngineRunner<Qwen4expEngine>;

/// A state of the host's runner: a cache slot.
pub type State = EngineSlot<Qwen4expEngine>;

impl MutationGuard<State> for NoGuard {
    fn before_overwrite(
        &self,
        _slot: &State,
        _id: ComponentId,
        _first: Rows,
        _end: Rows,
    ) -> gufo_cache::Result<()> {
        Ok(())
    }

    fn before_release(&self, _slot: &State, _id: ComponentId, _first: Rows, _end: Rows) {}
}

/// A state of `runner` outside a cache: a slot its adapter creates, as the
/// cache creates every serving state.
pub fn state(runner: &Runner) -> State {
    let ledger = ResourceLedger::new(ResourceLimits::UNLIMITED);
    let resources = runner.create_cache_resources(&ledger, 0).unwrap();
    resources.adapter.create_slot(Arc::new(NoGuard)).unwrap()
}
