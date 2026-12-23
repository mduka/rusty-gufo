//! Qwen3.8-Flash-Next's [`ModelTraits`] (`traits.cpp`, Gufo #1628): what
//! this model changes from the `qwen4exp` engine's defaults.

use gufo_qwen::chat_template::{Dialect, OFFICIAL_TEMPLATE_SHA256};
use gufo_qwen4exp::config::{FLASH_NEXT_GEOMETRY, Geometry};
use gufo_qwen4exp::dflash2_policy::FLASH_NEXT_DFLASH2_POLICY;
use gufo_qwen4exp::model_traits::{
    ContinuationTags, Dflash2PolicyTable, LoraSites, ModelTraits, MtpCostTable,
};
use gufo_qwen4exp::policy::FLASH_NEXT_MTP_COSTS;

/// Qwen3.8-Flash-Next's traits, which [`crate::model_options`] passes to
/// the engine.
pub static TRAITS: FlashNextTraits = FlashNextTraits;

#[derive(Debug)]
pub struct FlashNextTraits;

impl ModelTraits for FlashNextTraits {
    fn geometry(&self) -> &'static Geometry {
        &FLASH_NEXT_GEOMETRY
    }

    fn display_name(&self) -> &'static str {
        "Qwen3.8-Flash-Next"
    }

    fn state_abi(&self) -> &'static str {
        "qwen38-flash-next-rocm-session-v1"
    }

    fn continuation_tags(&self) -> ContinuationTags {
        ContinuationTags {
            model_kind: "qwen38-flash-next",
            chat_template: "qwen38-reasoning-compiled-v3",
            chat_template_reference_sha256: OFFICIAL_TEMPLATE_SHA256,
        }
    }

    fn chat_dialect(&self) -> Dialect {
        Dialect::Qwen38
    }

    fn mtp_costs(&self) -> &'static MtpCostTable {
        &FLASH_NEXT_MTP_COSTS
    }

    /// incoai's drafter: the table its policy shipped with (Gufo #1550).
    fn dflash2_policy(&self) -> &'static Dflash2PolicyTable {
        &FLASH_NEXT_DFLASH2_POLICY
    }

    /// Qualified with MTP and DFlash2 in `tests/text_lora.rs` (Gufo #1538,
    /// #2039, #2040, #2213).
    fn text_lora_sites(&self) -> LoraSites {
        LoraSites {
            mixer_in: true,
            mixer_out: true,
            shared_gate_up: true,
            shared_down: true,
            routed_down: false,
            output: true,
        }
    }
}
