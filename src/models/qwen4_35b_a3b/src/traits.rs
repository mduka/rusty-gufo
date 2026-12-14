//! Qwen4-35B-A3B's [`ModelTraits`] (`traits.cpp`, Gufo #1628): what this
//! model changes from the `qwen4exp` engine's defaults.

use gufo_qwen::chat_template::{Dialect, OFFICIAL_TEMPLATE_SHA256};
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

    /// Flash-Next's, as Gufo v0.40.0's Qwen4 package names its checkpoints;
    /// the artifact identity tells the models apart.
    fn state_abi(&self) -> &'static str {
        "qwen38-flash-next-rocm-session-v1"
    }

    /// Gufo v0.40.0's identity: Flash-Next's model kind, chat template and
    /// template digest.
    fn continuation_tags(&self) -> ContinuationTags {
        ContinuationTags {
            model_kind: "qwen38-flash-next",
            chat_template: "qwen38-reasoning-compiled-v3",
            chat_template_reference_sha256: OFFICIAL_TEMPLATE_SHA256,
        }
    }

    /// Qwen4 weights speak Qwen4's chat protocol.
    fn chat_dialect(&self) -> Dialect {
        Dialect::Qwen4
    }

    /// Flash-Next's table, which this engine has priced drafts with since
    /// it shipped (Gufo #1614).
    fn mtp_costs(&self) -> &'static MtpCostTable {
        &FLASH_NEXT_MTP_COSTS
    }

    /// Gufo v0.40.0's copies, capped at the committed history.
    fn copies_past_history(&self) -> bool {
        false
    }
}
