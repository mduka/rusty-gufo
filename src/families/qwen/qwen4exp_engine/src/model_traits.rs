//! What distinguishes one `qwen4exp` model from another at runtime
//! (`model_traits.hpp`, Gufo #1628). The engine is the shared default; each
//! model's crate (`gufo-qwen38-flash-next`, `gufo-qwen4-35b-a3b`) implements
//! [`ModelTraits`] once, overrides only what it must, and passes it to the
//! engine ([`crate::engine::ModelOptions::traits`]) with its operator table
//! ([`gufo_qwen4exp_kernels::Qwen4expOps`]). Called at load, per request or
//! per cache capture, never per token or per launch: per-launch differences
//! are the kernels' geometry instantiations in the operator table.

use std::fmt::Debug;
use std::path::{Path, PathBuf};

use gufo_qwen::chat_template::Dialect;
use gufo_qwen::draft_vocab::DRAFT_VOCAB_PREFIX;

use crate::config::{Config, Geometry};
use crate::weights::{GgufFiles, ModelTensors, MtpTensors};

/// Measured MTP cycle costs on gfx1151, in milliseconds per cohort
/// (catch-up, recursive proposals and target verification; `MtpCostTable`):
/// `cycle[d][c][w - 1]` is context 0, 4096 and 32768 (d), the cohorts C1,
/// C2, C4, C6 and C8 (c) and width w = 1..=8; `sampled_subset[d][w - 1]` is
/// the C1 cycle of a sampled request drafting through the small head.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpCostTable {
    pub cycle: [[[f32; 8]; 5]; 3],
    pub sampled_subset: [[f32; 8]; 3],
}

/// The tags a model's disk-cache identity carries (`ContinuationTags`); part
/// of the stored key, so a change invalidates the model's stored states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContinuationTags {
    pub model_kind: &'static str,
    pub chat_template: &'static str,
    /// The digest of the official template of the model's dialect, which
    /// Gufo derives from it (`OfficialQwen4TemplateSha256` for Qwen4,
    /// `OfficialTemplateSha256` otherwise).
    pub chat_template_reference_sha256: &'static str,
}

/// A `qwen4exp` model as the engine runs it (`ModelTraits`).
pub trait ModelTraits: Debug + Send + Sync {
    /// The kernel geometry this model runs (a
    /// [`crate::config::KNOWN_GEOMETRIES`] entry).
    fn geometry(&self) -> &'static Geometry;
    /// Display name for messages and for an artifact without
    /// `general.name`.
    fn display_name(&self) -> &'static str;
    /// Version tag of the session state the continuation cache stores.
    fn state_abi(&self) -> &'static str;
    /// The model kind and chat template tags of the disk-cache identity.
    fn continuation_tags(&self) -> ContinuationTags;
    /// The chat template dialect of the model's official template.
    fn chat_dialect(&self) -> Dialect;
    /// This model's measured MTP cycle costs, which the draft policy prices
    /// drafts with ([`crate::policy`]).
    fn mtp_costs(&self) -> &'static MtpCostTable;

    /// Whether wide prefill passes keep the hyper-connection residual as
    /// BF16 between their combines (half the combine traffic; Loom's
    /// layout), a choice qualified per model against an independent
    /// reference (`bf16_prefill_residual`, Gufo #1754). Default: F32.
    fn bf16_prefill_residual(&self) -> bool {
        false
    }

    /// Accepts a validated trunk or draft config (`AcceptsConfig`). Default:
    /// its geometry is [`ModelTraits::geometry`]. Binding admits every known
    /// geometry; this is where a model refuses another model's artifact.
    fn accepts_config(&self, config: &Config) -> Result<(), String> {
        if config.match_geometry().as_ref() == Some(self.geometry()) {
            Ok(())
        } else {
            Err(format!("unsupported {} kernel geometry", self.display_name()))
        }
    }

    /// Accepts the bound trunk and, when present, the MTP block
    /// (`AcceptsWeights`). Default: every format binding accepts, which the
    /// upload runs or re-encodes.
    fn accepts_weights(
        &self,
        _trunk: &ModelTensors,
        _mtp: Option<&MtpTensors>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// The MTP block to load (`ResolveMtpPath`). Default: `requested` (a
    /// sidecar) when set, else the model file itself when it carries its
    /// `nextn` block (`blk.<trunk>.nextn.*`), else none.
    fn resolve_mtp_path(&self, model_path: &Path, requested: Option<&Path>) -> Option<PathBuf> {
        if let Some(requested) = requested {
            return Some(requested.to_path_buf());
        }
        let files = GgufFiles::open(model_path).ok()?;
        let shards = files.parse().ok()?;
        let first = shards.first()?;
        let blocks = first.u32("qwen4exp.block_count")?;
        let nextn = first.u32("qwen4exp.nextn_predict_layers").unwrap_or(0);
        if nextn != 1 || blocks == 0 {
            return None;
        }
        let name = format!("blk.{}.nextn.eh_proj.weight", blocks - 1);
        shards.iter().any(|gguf| gguf.tensor(&name).is_some()).then(|| model_path.to_path_buf())
    }

    /// Leading output rows the speculative draft heads score
    /// (`DraftVocabPrefix`). Default: the Qwen draft-vocabulary prefix.
    fn draft_vocab_prefix(&self) -> u32 {
        DRAFT_VOCAB_PREFIX
    }

    /// A greedy request decoding alone does not verify the final proposal
    /// of its chain (the one below its gate) when the head's probability
    /// for it is below this and an earlier proposal remains
    /// (`MtpAloneDropProbability`, Gufo #1695). Default 0: every chain keeps
    /// its final proposal.
    fn mtp_alone_drop_probability(&self) -> f32 {
        0.0
    }
}
