//! The serving options of a `qwen4exp` model and its load, with the checks
//! `CreateQwen4expTextRunner` (`runner.cpp`, Gufo #1628) makes first; the
//! host's runner serves the model as an LLM engine ([`crate::llm_engine`]).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf::{Gguf, open_error};
use gufo_core::gguf_identity;
use gufo_core::text::{Error, Result};
use gufo_qwen::chat_template::{ChatTemplate, is_qwen38_named};
use gufo_qwen4exp_kernels::Qwen4expOps;
use sha2::{Digest, Sha256};

use crate::continuation;
use crate::engine::{Model, ModelOptions};
use crate::model_traits::ModelTraits;
use crate::rope_scaling::{resolve_rope_scaling, rope_position_policy};
use crate::weights::GgufFiles;

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

pub struct RunnerOptions {
    pub model_path: PathBuf,
    pub max_context: u32,
    /// A disk cache: the component identity fingerprints the artifacts.
    pub persistence: bool,
    pub mtp: Option<MtpOptions>,
    /// `--speculative dflash2 --dflash-model`: DFlash2 speculation with the
    /// drafter at this path, exclusive with `mtp` (`TextSpeculativeConfig`
    /// with the DFlash backend).
    pub dflash_model_path: Option<PathBuf>,
    /// Serving sessions, the cost model's fixed concurrency (1..=8).
    pub sessions: usize,
    /// `--mmproj`: the vision sidecar; without it the canonical one next to
    /// the model serves images when present.
    pub vision_model_path: Option<PathBuf>,
    /// `--enable-yarn`: YaRN, required for (and only accepted with) a
    /// `max_context` above the native one; each session scales only past the
    /// native context.
    pub enable_yarn: bool,
}

/// The native context of the `qwen4exp` artifact at `path`, read from its
/// header before any weights load; 0 when unknown.
pub fn native_context(path: &Path) -> u32 {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return 0;
    };
    Gguf::parse(file.bytes()).ok().and_then(|gguf| gguf.u32("qwen4exp.context_length")).unwrap_or(0)
}

/// MTP speculation (`TextSpeculativeConfig` with the MTP backend).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpOptions {
    /// `--mtp-model`: the MTP sidecar; without it the model file's own
    /// `nextn` block when it carries one
    /// ([`ModelTraits::resolve_mtp_path`]).
    pub model_path: Option<PathBuf>,
    pub max_draft_tokens: u32,
}

fn engine(message: String) -> Error {
    Error::runtime(message)
}

/// Beside decoders, prompts keep the 4,096-row pass and split it into layer
/// groups: one pass takes about 2.1 s, a decode step about 34 ms.
pub(crate) const MAX_PREFILL_LAYER_GROUPS: usize = 8;
/// Every batched plan between layer groups stays below the rows a stopped
/// pass parks, so each round decodes all decoders at once rather than one
/// in turn.
pub(crate) const MAX_BATCH_WIDTH: usize = 8;

/// A model loaded for serving, with what the engine ([`crate::llm_engine`])
/// derives from the options.
pub(crate) struct Loaded {
    pub(crate) model: Model,
    pub(crate) use_mtp: bool,
    /// The component cache's model identity (`component_identity_`): the
    /// artifacts' for a disk tier, this process's otherwise.
    pub(crate) component_identity: Vec<u8>,
}

/// The draft identity of the model file's own MTP block: the SHA-256 hex
/// of its artifact identity and `:mtp`.
fn own_draft_identity(artifact: &str) -> String {
    Sha256::digest(format!("{artifact}:mtp").as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Loads the model of `traits` and `ops` from `options` with the checks
/// the C++ `CreateQwen4expTextRunner` makes first: the session count, the
/// architecture and chat template, the MTP draft limit and block, and the
/// YaRN context, all before any weights load.
pub(crate) fn load_model(
    traits: &'static dyn ModelTraits,
    ops: &'static Qwen4expOps,
    options: &RunnerOptions,
) -> Result<Loaded> {
    let name = traits.display_name();
    if options.sessions == 0 {
        return Err(Error::invalid("HTTP session count must be at least one"));
    }
    {
        let path = &options.model_path;
        let file = gufo_hip::MappedFile::open(path).map_err(|e| engine(open_error(path, &e)))?;
        let gguf = Gguf::parse(file.bytes()).map_err(engine)?;
        if gguf.string("general.architecture") != Some(b"qwen4exp") {
            return Err(Error::invalid(format!("{name} requires architecture qwen4exp")));
        }
        ChatTemplate::validate_gguf(&gguf, is_qwen38_named(&gguf))
            .map_err(|e| Error::invalid(format!("Unsupported {name} chat template: {e}")))?;
    }
    if let Some(mtp) = &options.mtp
        && mtp.max_draft_tokens == 0
    {
        return Err(Error::invalid(format!(
            "{name} MTP requires a positive draft limit and --min-draft-tokens 1"
        )));
    }
    let mtp_path = match &options.mtp {
        Some(mtp) => {
            let path = traits.resolve_mtp_path(&options.model_path, mtp.model_path.as_deref());
            Some(path.ok_or_else(|| {
                Error::invalid(format!(
                    "{name} MTP decoding requires --mtp-model or a GGUF with its MTP block"
                ))
            })?)
        }
        None => None,
    };
    let decode_concurrency = options.sessions.clamp(1, 8) as u32;
    // YaRN changes sessions that grow past the native context, so a
    // context above it needs --enable-yarn; checked before any weights
    // load.
    let native = native_context(&options.model_path);
    let rope_scaling = resolve_rope_scaling(options.max_context, native, options.enable_yarn)
        .map_err(Error::invalid)?;
    let model = Model::load(
        &options.model_path,
        ModelOptions {
            rope_scaling,
            max_context: options.max_context,
            mtp_model_path: mtp_path.clone(),
            dflash_model_path: options.dflash_model_path.clone(),
            max_draft_tokens: options
                .mtp
                .as_ref()
                .map_or(crate::policy::MAX_DRAFT_TOKENS, |m| m.max_draft_tokens),
            decode_concurrency,
            vision_model_path: options.vision_model_path.clone(),
            traits: Some(traits),
            ops: Some(ops),
        },
    )
    .map_err(|e| engine(format!("Failed to load {name} model: {e}")))?;
    let use_mtp = options.mtp.is_some();
    let max_draft_tokens = options.mtp.as_ref().map_or(0, |m| m.max_draft_tokens);
    let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
    // The model's identity for the component cache: its artifacts' for
    // a disk tier, this process's otherwise.
    let mut component_identity = continuation::process_identity(
        id,
        options.max_context,
        use_mtp,
        max_draft_tokens,
        decode_concurrency,
    );
    if options.persistence {
        // A split artifact is identified by all its shards, in order.
        let artifact = GgufFiles::open(&options.model_path)
            .and_then(|files| gguf_identity::identity_hex(&files.paths))
            .map_err(|e| engine(format!("{name} disk cache fingerprinting failed: {e}")))?;
        let draft =
            match &mtp_path {
                // The model file's own MTP block.
                Some(path) if *path == options.model_path => Some(own_draft_identity(&artifact)),
                Some(path) => {
                    let files = GgufFiles::open(path)
                        .map_err(|e| engine(format!("Failed to open MTP model: {e}")))?;
                    Some(gguf_identity::identity_hex(&files.paths).map_err(|e| {
                        engine(format!("MTP disk cache fingerprinting failed: {e}"))
                    })?)
                }
                None => None,
            };
        // Cached states hold the drafter's context window, which its
        // weights encode: a DFlash2 disk cache is keyed by the drafter
        // artifact too (Gufo #1660), at the draft length it runs with.
        let (dflash2, max_draft_tokens) = match &options.dflash_model_path {
            Some(path) if !use_mtp => {
                let id = GgufFiles::open(path)
                    .and_then(|files| gguf_identity::identity_hex(&files.paths))
                    .map_err(|e| {
                        engine(format!("{name} DFlash2 disk cache fingerprinting failed: {e}"))
                    })?;
                (id, crate::policy::MAX_DRAFT_TOKENS)
            }
            _ => (String::new(), max_draft_tokens),
        };
        component_identity = continuation::compatibility_identity(
            traits,
            &artifact,
            draft.as_deref().unwrap_or_default(),
            use_mtp,
            options.max_context,
            max_draft_tokens,
            decode_concurrency,
            &rope_position_policy(&model.config().rope_scaling),
            &dflash2,
        )
        .map_err(Error::invalid)?;
    }
    Ok(Loaded { model, use_mtp, component_identity })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The digest of the model file's own MTP block, as Gufo's
    /// `crypto::Sha256Hex(artifact + ":mtp")` spells it.
    #[test]
    fn own_draft_identity_hashes_the_artifact_identity() {
        // SHA-256 of "abc:mtp".
        assert_eq!(
            own_draft_identity("abc"),
            "3e24707d428f1c5e1a95205aab5584039abddadd24b65b93b4f480fb7383ddae"
        );
    }
}
