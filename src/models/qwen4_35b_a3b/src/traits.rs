//! Qwen4-35B-A3B's [`ModelTraits`] (`traits.cpp`, Gufo #1628): what this
//! model changes from the `qwen4exp` engine's defaults.

use gufo_qwen::chat_template::{Dialect, OFFICIAL_QWEN4_TEMPLATE_SHA256};
use gufo_qwen4exp::config::{Geometry, QWEN4_35B_A3B_GEOMETRY};
use gufo_qwen4exp::model_traits::{ContinuationTags, ModelTraits, MtpCostTable};
use gufo_qwen4exp::policy::FLASH_NEXT_MTP_COSTS;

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

    /// Such a final proposal was accepted too rarely to pay for its
    /// verification row and proposal (gate sweep at C1: English +1.4 %, code
    /// +1.6 %, Czech +2.5 % tokens/s; same greedy text).
    fn mtp_alone_drop_probability(&self) -> f32 {
        0.3
    }

    /// 2026-12-07: prefill +2.0 % at 8K and 32K; against llama.cpp 1.1.1 on
    /// the CPU (10,230 rows) mean KL 0.016435 -> 0.016269 (paired 95 %
    /// interval [-0.00071, +0.00039]), NLL -0.0003 [-0.0036, +0.0030].
    fn bf16_prefill_residual(&self) -> bool {
        true
    }
}
