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

use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_qwen::chat_template::Dialect;
use gufo_qwen::draft_vocab::DRAFT_VOCAB_PREFIX;

use crate::config::{Config, Geometry};
use crate::weights::{GgufFiles, ModelTensors, MtpTensors};

/// A group of tokens above the draft prefix that a request's MTP draft
/// table takes on demand, in whole (`DraftExtensionGroup`, Gufo #1872; see
/// [`gufo_qwen::draft_vocab::DraftExtension`]): `ids` ascending above the
/// prefix, and the `triggers`, anywhere in the vocabulary and ascending,
/// whose first commit adds the group to the request's table. Groups are
/// disjoint and at most [`gufo_qwen::draft_vocab::DRAFT_EXTENSION_GROUPS`].
/// Only proposals change: the target verifies every drafted token over the
/// full vocabulary, so greedy output does not.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DraftExtensionGroup {
    pub ids: Vec<i32>,
    pub triggers: Vec<i32>,
}

/// A model's draft table extension groups (`DraftExtensionTokens`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DraftExtensionTokens {
    pub groups: Vec<DraftExtensionGroup>,
}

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

/// A model's DFlash2 cycle costs on gfx1151, in milliseconds, and its
/// drafter's acceptance priors (`Dflash2PolicyTable`;
/// [`crate::dflash2_policy`] chooses verification widths with them).
/// Fixed, never request timings: a seeded sampled request replays the same
/// widths.
#[derive(Debug, Clone, PartialEq)]
pub struct Dflash2PolicyTable {
    /// One session's verification pass over 1..=8 rows (`[0]` unused).
    pub one: [f64; 9],
    /// Passes of several sessions: `s` sessions of one row each (`[s]`,
    /// s = 1..=8; `[0]` unused), then each further row at up to 3, 4 and
    /// more sessions.
    pub base: [f64; 9],
    pub slope: [f64; 3],
    /// The drafter's pass over one session's block, and each further
    /// session's.
    pub draft: f64,
    pub draft_per_session: f64,
    /// P(accepted | the drafter's top probability) per calibration bin
    /// (tenths below 0.9, then up to 0.95, 0.98, 0.99, 0.998 and above),
    /// measured with every draft verified: greedy, and at the model's
    /// sampling defaults.
    pub greedy_prior: [f64; 14],
    pub sampled_prior: [f64; 14],
    /// A session's width maximises its long-run rate
    /// ([`crate::dflash2_policy::choose_width_at_rate`]) rather than each
    /// cycle's emitted tokens per cost
    /// ([`crate::dflash2_policy::choose_width`]).
    pub long_run_rate: bool,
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

/// The projections request adapters may target (`LoraSites`, Gufo #1538,
/// #1681, #2039, #2040, #2213).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoraSites {
    /// Attention Q/K/V or the Gated DeltaNet QKV and gate.
    pub mixer_in: bool,
    /// `attn_output.weight` or `ssm_out.weight`.
    pub mixer_out: bool,
    /// `ffn_gate_shexp.weight` and `ffn_up_shexp.weight`.
    pub shared_gate_up: bool,
    /// `ffn_down_shexp.weight`.
    pub shared_down: bool,
    /// `ffn_down_exps.weight`, every routed expert.
    pub routed_down: bool,
    /// A separate `output.weight`, once per model.
    pub output: bool,
}

impl LoraSites {
    pub fn any(&self) -> bool {
        self.mixer_in
            || self.mixer_out
            || self.shared_gate_up
            || self.shared_down
            || self.routed_down
            || self.output
    }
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
    /// This model's DFlash2 costs and priors ([`crate::dflash2_policy`]),
    /// used when a drafter is attached (`dflash2_policy`).
    fn dflash2_policy(&self) -> &'static Dflash2PolicyTable;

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

    /// The MTP draft table's on-demand extensions over output rows
    /// `[prefix, vocab)` (`DraftExtension`, Gufo #1872). Default: none, so
    /// every table keeps its fixed rows.
    fn draft_extension(
        &self,
        _tokenizer: &QwenTokenizer,
        _prefix: u32,
        _vocab: u32,
    ) -> DraftExtensionTokens {
        DraftExtensionTokens::default()
    }

    /// A greedy request decoding alone does not verify the final proposal
    /// of its chain (the one below its gate) when the head's probability
    /// for it is below this and an earlier proposal remains
    /// (`MtpAloneDropProbability`, Gufo #1695). Default 0: every chain keeps
    /// its final proposal.
    fn mtp_alone_drop_probability(&self) -> f32 {
        0.0
    }

    /// The projections request adapters may target (`TextLoraSites`).
    /// Default: none; a model opts in once its routes are qualified with
    /// adapters.
    fn text_lora_sites(&self) -> LoraSites {
        LoraSites::default()
    }
}
