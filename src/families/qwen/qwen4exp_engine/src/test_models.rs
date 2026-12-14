//! The models of the library's own GPU checks: traits with the geometry,
//! names and identity of each model's crate (which depends on this one, so
//! its traits cannot serve here) and its kernel crate's operator table.

use std::path::PathBuf;

use gufo_qwen::chat_template::{Dialect, OFFICIAL_QWEN4_TEMPLATE_SHA256, OFFICIAL_TEMPLATE_SHA256};
use gufo_qwen4exp_kernels::Qwen4expOps;

use crate::config::{FLASH_NEXT_GEOMETRY, Geometry, QWEN4_35B_A3B_GEOMETRY};
use crate::engine::ModelOptions;
use crate::model_traits::{ContinuationTags, Dflash2PolicyTable, ModelTraits, MtpCostTable};
use crate::policy::FLASH_NEXT_MTP_COSTS;

/// A model of the checks.
#[derive(Debug)]
pub(crate) struct TestModel {
    geometry: &'static Geometry,
    name: &'static str,
    dialect: Dialect,
    state_abi: &'static str,
    tags: ContinuationTags,
    pub ops: &'static Qwen4expOps,
    /// The variable naming the model's trunk GGUF.
    pub variable: &'static str,
}

impl ModelTraits for TestModel {
    fn geometry(&self) -> &'static Geometry {
        self.geometry
    }

    fn display_name(&self) -> &'static str {
        self.name
    }

    fn state_abi(&self) -> &'static str {
        self.state_abi
    }

    fn continuation_tags(&self) -> ContinuationTags {
        self.tags
    }

    fn chat_dialect(&self) -> Dialect {
        self.dialect
    }

    fn mtp_costs(&self) -> &'static MtpCostTable {
        &FLASH_NEXT_MTP_COSTS
    }

    fn dflash2_policy(&self) -> &'static Dflash2PolicyTable {
        &crate::dflash2_policy::FLASH_NEXT_DFLASH2_POLICY
    }
}

/// Qwen3.8-Flash-Next: its UD-Q4_K_XL trunk (`GUFO_FLASH_NEXT_MODEL`).
pub(crate) static FLASH_NEXT: TestModel = TestModel {
    geometry: &FLASH_NEXT_GEOMETRY,
    name: "Qwen3.8-Flash-Next",
    dialect: Dialect::Qwen38,
    state_abi: "qwen38-flash-next-rocm-session-v1",
    tags: ContinuationTags {
        model_kind: "qwen38-flash-next",
        chat_template: "qwen38-reasoning-compiled-v3",
        chat_template_reference_sha256: OFFICIAL_TEMPLATE_SHA256,
    },
    ops: &gufo_qwen38_flash_next_kernels::OPS,
    variable: "GUFO_FLASH_NEXT_MODEL",
};

/// Qwen4-35B-A3B: its UD-Q4_K_XL trunk (`GUFO_QWEN4_MODEL`).
pub(crate) static QWEN4: TestModel = TestModel {
    geometry: &QWEN4_35B_A3B_GEOMETRY,
    name: "Qwen4-35B-A3B",
    dialect: Dialect::Qwen4,
    state_abi: "qwen4-35b-a3b-rocm-session-v1",
    tags: ContinuationTags {
        model_kind: "qwen4-35b-a3b",
        chat_template: "qwen4-reasoning-compiled-v1",
        chat_template_reference_sha256: OFFICIAL_QWEN4_TEMPLATE_SHA256,
    },
    ops: &gufo_qwen4_35b_a3b_kernels::OPS,
    variable: "GUFO_QWEN4_MODEL",
};

impl TestModel {
    /// A model file from the environment; unset, the variable itself, so
    /// the failure says what to set.
    pub fn path_of(variable: &str) -> PathBuf {
        std::env::var_os(variable)
            .filter(|path| !path.is_empty())
            .map_or_else(|| PathBuf::from(format!("${variable}")), PathBuf::from)
    }

    /// The model's trunk ([`TestModel::variable`]).
    pub fn trunk_path(&self) -> PathBuf {
        Self::path_of(self.variable)
    }

    /// Model options with the model's traits and operator table.
    pub fn options(&'static self) -> ModelOptions {
        ModelOptions { traits: Some(self), ops: Some(self.ops), ..ModelOptions::default() }
    }
}
