//! What Inkling 2 Mini's checkpoints mean: the state ABI, the compatibility
//! identity (runner.cpp, `BuildIdentity`), the block their metadata names,
//! and the in-pass checkpoints a prefill step reached.
//!
//! A checkpoint is the 64-byte metadata, the frontier logits and the 48
//! visits' convolution histories (private state), and per visit slot its K
//! and V rows: append rows for the eight full-attention slots, window rows
//! (the last 1,024) for the sliding-window rings (`state_layout`). With a
//! drafter attached, the drafter's Markov vector (private) and its context
//! layers' K and V rows (components of "visits" `48 + l`) follow, and the
//! metadata holds the drafter context's bounds; a restore keeps the drafter
//! context only when it reaches the frontier. The engine's inventory names
//! these components (`runner::llm_engine`); the host's runner copies them.
//!
//! An in-pass checkpoint (`PrefillThrough`) is exposed after the runner's
//! prefill step instead of inside it: a step is one ubatch, so the session's
//! rows are those the C++ consumer reads, and the step keeps the interior
//! checkpoints' convolution histories, Markov vectors, drafter contexts and
//! logits until the cache captured them ([`Engine::forward_through`]).

use std::sync::{Mutex, MutexGuard, PoisonError};

use gufo_cache::Identity;
use sha2::{Digest, Sha256};

use crate::config::Inkling2Config;
use crate::engine::{CheckpointStorage, Engine};
use crate::state_layout::{Block, ROWS_PER_CHUNK};
use crate::text::gguf_meta::TokenizerData;

/// The state ABI the checkpoints and the identity name (`kStateAbi`).
pub const STATE_ABI: &str = "inkling2-hip-m2-v2";

/// One in-pass checkpoint a runner step reached (`PrefillCheckpoint` and its
/// block): the cache reads it after the step while the runner exposes it.
#[derive(Debug)]
pub(crate) struct Reached {
    /// The boundary's index in the step's request.
    pub index: usize,
    pub position: usize,
    /// Rows the pass wrote: a window ring holds rows from `valid_end - ring`.
    pub valid_end: usize,
    /// Its histories' place in the step's checkpoint storage.
    pub slot: Option<usize>,
    pub logits: Vec<f32>,
    pub block: Block,
}

/// A prefill step that reached in-pass checkpoints: they are exposed one by
/// one, then the step ends with what it consumed.
pub(crate) struct InPassStep {
    pub reached: Vec<Reached>,
    /// The checkpoints' histories, Markov vectors and drafter contexts by
    /// slot, the engine's until the step ends.
    pub storage: Option<CheckpointStorage>,
    pub consumed: usize,
    pub decode_ready: bool,
}

pub(crate) fn lock(engine: &Mutex<Engine>) -> MutexGuard<'_, Engine> {
    engine.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The block a checkpoint's metadata names, when valid.
pub(crate) fn block_of(value: u32) -> Option<Block> {
    Some(match value {
        0 => Block::Idle,
        1 => Block::AfterHeader,
        2 => Block::Text,
        3 => Block::Thinking,
        4 => Block::Tool,
        5 => Block::ToolBody,
        _ => return None,
    })
}

/// `std::ostream << double` (`%g`, six significant digits), as the C++
/// identity prints its floats.
fn general(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: &str| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if (-4..6).contains(&exponent) {
        let decimals = (5 - exponent).max(0) as usize;
        trim(&format!("{value:.decimals$}"))
    } else {
        format!(
            "{}e{}{:02}",
            trim(mantissa),
            if exponent < 0 { '-' } else { '+' },
            exponent.unsigned_abs()
        )
    }
}

/// The canonical compatibility identity of the checkpoints (runner.cpp,
/// `BuildIdentity`; the text layout follows Gufo's
/// `src/models/qwen/continuation_identity.cpp`): everything that changes
/// what a restored checkpoint means. With the artifact's fingerprint (a disk
/// cache) it is stable across processes; otherwise `process` names this
/// process's engine, so a RAM-only cache never leaks across loads.
/// `drafter` is the attached drafter (a drafter's context rows are part of
/// the checkpoints): its kind (`dflash2`, the only one) and its GGUF's
/// fingerprint (`None`: this process's). `generic_loop_messages`: a looped
/// core layer before the last takes the generic expert kernels
/// ([`Engine::uses_generic_loop_messages`]), beside which later passes mix
/// the next layer's messages, as checkpoints of earlier builds did not.
#[allow(clippy::too_many_arguments)]
pub fn compatibility_identity(
    tokenizer: &TokenizerData<'_>,
    c: &Inkling2Config,
    ring_rows: u32,
    ubatch: u32,
    generic_loop_messages: bool,
    fingerprint: Option<&str>,
    process: &str,
    drafter: Option<(&str, Option<&str>)>,
) -> Identity {
    let mut hasher = Sha256::new();
    let mut feed = |text: &[u8]| {
        hasher.update((text.len() as u64).to_le_bytes());
        hasher.update(text);
    };
    feed(tokenizer.model);
    feed(tokenizer.pre);
    for t in &tokenizer.tokens {
        feed(t);
    }
    for t in &tokenizer.token_types {
        feed(t.to_string().as_bytes());
    }
    for m in &tokenizer.merges {
        feed(m);
    }
    feed(tokenizer.chat_template);
    let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let artifact = match fingerprint {
        Some(fingerprint) => format!("{}:{fingerprint}", gufo_core::gguf_identity::SCHEME),
        None => format!("process:{process}"),
    };
    let speculative = match drafter {
        Some((kind, fingerprint)) => format!("{kind}:{}", fingerprint.unwrap_or("process")),
        None => "none".to_owned(),
    };
    let generic = if generic_loop_messages { "generic_loop_messages=2\n" } else { "" };
    let text = format!(
        "schema=inkling2-component-cache-v1\n\
         artifact_id={artifact}\n\
         tokenizer_template_sha256={digest}\n\
         template_impl=inkling2-cpp-renderer-v1\n\
         state_abi={STATE_ABI}\n\
         kv_dtype=f16\nconv_dtype=f32\nlogits_dtype=f32\nlogits_vocab={}\n\
         loop=phys:{} visits:{} core:{}-{} passes:{} swa_window:{} ring_rows:{ring_rows} \
         chunk_rows:{ROWS_PER_CHUNK}\n\
         numerics=ubatch:{ubatch} softcap:{} log_scale:{}/{} rms_eps:{}\n\
         {generic}\
         adapters=none\n\
         speculative={speculative}\n",
        c.n_vocab_text,
        c.n_phys,
        c.n_visits,
        c.core_start,
        c.core_end,
        c.n_passes,
        c.n_swa,
        general(f64::from(c.logit_softcap)),
        c.log_scale_floor,
        general(f64::from(c.log_scale_alpha)),
        general(f64::from(c.rms_eps)),
    );
    text.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_loop_messages_come_before_the_adapters() {
        let data = TokenizerData::default();
        let c = Inkling2Config::default();
        let text = |generic| {
            let id = compatibility_identity(&data, &c, 1536, 512, generic, Some("f"), "p", None);
            String::from_utf8(id).unwrap()
        };
        let (fast, generic) = (text(false), text(true));
        assert!(!fast.contains("generic_loop"));
        assert_eq!(
            generic,
            fast.replace("\nadapters=none\n", "\ngeneric_loop_messages=2\nadapters=none\n")
        );
        assert_ne!(generic, fast);
    }

    #[test]
    fn floats_print_as_ostream() {
        assert_eq!(general(30.0), "30");
        assert_eq!(general(f64::from(0.1f32)), "0.1");
        assert_eq!(general(f64::from(1e-6f32)), "1e-06");
        assert_eq!(general(1234567.0), "1.23457e+06");
    }
}
