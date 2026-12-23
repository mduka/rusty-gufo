//! Qwen4-35B-A3B's [`ModelTraits`] (`traits.cpp`, Gufo #1628): what this
//! model changes from the `qwen4exp` engine's defaults.

use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_qwen::chat_template::{Dialect, OFFICIAL_QWEN4_TEMPLATE_SHA256};
use gufo_qwen4exp::config::{Geometry, QWEN4_35B_A3B_GEOMETRY};
use gufo_qwen4exp::model_traits::{
    ContinuationTags, Dflash2PolicyTable, DraftExtensionTokens, LoraSites, ModelTraits,
    MtpCostTable,
};
use gufo_qwen4exp::policy::FLASH_NEXT_MTP_COSTS;
use gufo_qwen4exp::script_extension::script_draft_extension;

/// Qwen4's one-row step over Flash-Next's (17.52 / 31.6 ms), which scales
/// Flash-Next's batched DFlash2 costs to Qwen4 (`kFromFlashNext`).
const FROM_FLASH_NEXT: f64 = 17.52 / 31.6;

/// RadixArk's DFlash2 drafter (Q4_K_M), gfx1151, UD-Q4_K_XL target
/// (`kDflash2Policy` of Gufo's `traits.cpp`). Costs measured 2026-12-05
/// with HTTP decode at short context: 6 prompts x 256 tokens at fixed
/// widths 0..7, each twice (0..7, then 7..0), the client's decode window
/// over the verification steps: 19.32, 22.26, 25.17, 27.90, 30.54, 32.99,
/// 35.91 and 39.79 ms for 1..8 rows, against 17.52 ms per AR token: the
/// drafter's pass takes 1.80 ms and each further row about 2.9 ms. Several
/// sessions' passes were not measured on Qwen4: Flash-Next's, scaled by the
/// one-row ratio (the drafter's by the drafter's). Priors measured with
/// every draft verified: 12 prompts (English and Korean chat, code, math,
/// translation) x 384 tokens, thinking off, greedy (3,909 drafts), smoothed
/// to rise with the bin; bins without data interpolated. The sampled prior
/// is measured at the default sampling (temperature 1, top-k 20, top-p
/// 0.95; 2026-12-09, Gufo #1833): 12 other prompts, 512 tokens thinking on
/// and 384 off (10,027 observed drafts, the kept ones and the first
/// rejected), pooled where a later bin fell below an earlier one. The former
/// prior, measured at temperature 0.7 and top-p 0.8, was 0.34 where 0.50-0.72
/// are kept and 0.79 in the last bin (91% kept), so sampled widths stayed
/// too short. The long-run rate rule replayed traces of every position's
/// acceptance (6 prompts, greedy) at 95.7 -> 96.8 tokens/s; measured, 95.5
/// -> 96.7 greedy and 94.4 -> 95.9 sampled (5 seeds).
#[rustfmt::skip]
static DFLASH2_POLICY: Dflash2PolicyTable = Dflash2PolicyTable {
    one: [0.0, 17.52, 20.46, 23.37, 26.10, 28.74, 31.19, 34.11, 37.99],
    base: [
        0.0,
        31.6 * FROM_FLASH_NEXT, 46.8 * FROM_FLASH_NEXT, 53.4 * FROM_FLASH_NEXT,
        65.0 * FROM_FLASH_NEXT, 76.7 * FROM_FLASH_NEXT, 85.6 * FROM_FLASH_NEXT,
        94.5 * FROM_FLASH_NEXT, 95.5 * FROM_FLASH_NEXT,
    ],
    slope: [4.8 * FROM_FLASH_NEXT, 4.5 * FROM_FLASH_NEXT, 4.15 * FROM_FLASH_NEXT],
    draft: 1.80,
    draft_per_session: 0.49,
    greedy_prior: [
        0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66, 0.80, 0.84, 0.92, 0.97, 0.994,
    ],
    sampled_prior: [
        0.20, 0.20, 0.20, 0.30, 0.33, 0.41, 0.46, 0.50, 0.61, 0.72, 0.81, 0.81, 0.86, 0.91,
    ],
    long_run_rate: true,
};

/// Qwen4-35B-A3B's traits, which [`crate::model_options`] passes to the
/// engine.
pub static TRAITS: Qwen4Traits = Qwen4Traits;

#[derive(Debug)]
pub struct Qwen4Traits;

impl ModelTraits for Qwen4Traits {
    fn geometry(&self) -> &'static Geometry {
        &QWEN4_35B_A3B_GEOMETRY
    }

    fn display_name(&self) -> &'static str {
        "Qwen4-35B-A3B"
    }

    fn state_abi(&self) -> &'static str {
        "qwen4-35b-a3b-rocm-session-v1"
    }

    /// Qwen4's own model kind and compiled chat template.
    fn continuation_tags(&self) -> ContinuationTags {
        ContinuationTags {
            model_kind: "qwen4-35b-a3b",
            chat_template: "qwen4-reasoning-compiled-v1",
            chat_template_reference_sha256: OFFICIAL_QWEN4_TEMPLATE_SHA256,
        }
    }

    /// Qwen4 weights speak Qwen4's chat protocol.
    fn chat_dialect(&self) -> Dialect {
        Dialect::Qwen4
    }

    /// Flash-Next's table, which this engine has priced drafts with since
    /// it shipped (Gufo #1614). Qwen4's own audit (Gufo's
    /// `qwen4_35b_a3b_gpu_probe --cost-audit 0`, and `--cost-audit 1
    /// --sampled-head`) measures costs 1.9-2.5x lower, but pricing with those
    /// rows changed no C1 decision: the head-confidence gate ends the chain
    /// before this curve picks a width, and bench C1 moved 0.02 % at depth
    /// 0, 0.09 % at 8192 and 0.23 % at 32768 with identical token traces. At
    /// C>1 the batch controller replaces the prior with live timings after
    /// two samples per width; there the measured C4 row changed one planned
    /// width and cost 1.7 % per user. So the shipped rows stand until the
    /// width path changes (Gufo #1677; EXPERIMENTS.md). Gufo's Qwen4 traits
    /// spell the table out; its values are Flash-Next's.
    fn mtp_costs(&self) -> &'static MtpCostTable {
        &FLASH_NEXT_MTP_COSTS
    }

    /// A request's MTP draft table takes the tokens of each script it
    /// writes (Gufo #1872: greedy non-English decode +8.2 %, seeded
    /// sampling +3.3 %, English and code unchanged). The 148,649 rows are
    /// held once on the device in Q4_K, about 163 MiB: the Q6_K head is
    /// re-encoded to Q8_0 at load, whose draft rows are requantized as the
    /// prefix's are.
    fn draft_extension(
        &self,
        tokenizer: &QwenTokenizer,
        prefix: u32,
        vocab: u32,
    ) -> DraftExtensionTokens {
        script_draft_extension(tokenizer, prefix, vocab)
    }

    /// Such a final proposal was accepted too rarely to pay for its
    /// verification row and proposal (gate sweep at C1: English +1.4 %, code
    /// +1.6 %, Czech +2.5 % tokens/s; same greedy text).
    fn mtp_alone_drop_probability(&self) -> f32 {
        0.3
    }

    /// RadixArk's drafter's costs and priors, with the long-run-rate width
    /// rule (Gufo #1660).
    fn dflash2_policy(&self) -> &'static Dflash2PolicyTable {
        &DFLASH2_POLICY
    }

    /// 2026-12-07: prefill +2.0 % at 8K and 32K; against llama.cpp 1.1.1 on
    /// the CPU (10,230 rows) mean KL 0.016435 -> 0.016269 (paired 95 %
    /// interval [-0.00071, +0.00039]), NLL -0.0003 [-0.0036, +0.0030].
    fn bf16_prefill_residual(&self) -> bool {
        true
    }

    /// Qualified with MTP and DFlash2 in `tests/text_lora.rs` (Gufo #1681,
    /// #2039, #2040, #2213).
    fn text_lora_sites(&self) -> LoraSites {
        LoraSites {
            mixer_in: true,
            mixer_out: true,
            shared_gate_up: true,
            shared_down: true,
            routed_down: true,
            output: true,
        }
    }
}
