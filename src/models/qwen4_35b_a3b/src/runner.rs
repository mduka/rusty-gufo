//! The serving options of Qwen4-35B-A3B and its model load, with the
//! checks `CreateQwen4TextRunner` (`runner.cpp`) makes first; the host's
//! runner serves the model as an LLM engine ([`crate::llm_engine`]).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf::{Gguf, open_error};
use gufo_core::gguf_identity;
use gufo_core::text::{Error, Result};
use gufo_formats::GgmlType;
use gufo_qwen::chat_template::{ChatTemplate, is_qwen38_named};
use sha2::{Digest, Sha256};

use crate::continuation;
use crate::engine::{Model, ModelOptions};
use crate::rope_scaling::{resolve_rope_scaling, rope_position_policy};
use crate::weights::GgufFiles;

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

/// The stream width of Qwen4-35B-A3B; Qwen3.8-Flash-Next shares the
/// `qwen4exp` architecture at 2,560.
const HIDDEN_SIZE: u32 = 2048;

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
    /// `nextn` block when it carries one ([`resolve_mtp_path`]).
    pub model_path: Option<PathBuf>,
    pub max_draft_tokens: u32,
}

/// The routed expert formats the trunk may carry (`ProbeQwen4Gguf`).
const EXPERT_FORMATS: [GgmlType; 5] =
    [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q5_1, GgmlType::Q8_0];

/// Whether the parsed shards of a GGUF are a Qwen4-35B-A3B `qwen4exp`
/// artifact (a 2048-wide stream) whose trunk experts this engine loads
/// (`ProbeQwen4Gguf`); its chat template is checked when the model loads.
fn probe(shards: &[Gguf<'_>]) -> bool {
    let Some(first) = shards.first() else {
        return false;
    };
    // Qwen3.8 Flash-Next shares the `qwen4exp` architecture at a 2560-wide
    // stream; this engine runs only Qwen4-35B-A3B's 2048-wide one.
    if first.string("general.architecture") != Some(b"qwen4exp")
        || first.u32("qwen4exp.embedding_length") != Some(HIDDEN_SIZE)
    {
        return false;
    }
    let Some(block_count) = first.u32("qwen4exp.block_count") else {
        return false;
    };
    let nextn_layers = first.u32("qwen4exp.nextn_predict_layers").unwrap_or(0);
    if nextn_layers >= block_count {
        return false;
    }
    let trunk_layers = block_count - nextn_layers;
    // Only the canonical weights the trunk binds: appended MTP layers and
    // unrelated tensors are not loaded as part of it.
    shards.iter().flat_map(|gguf| gguf.tensors()).all(|tensor| {
        let Some(rest) = tensor.name.strip_prefix("blk.") else {
            return true;
        };
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let (number, name) = rest.split_at(digits);
        let Ok(layer) = number.parse::<u32>() else {
            return true;
        };
        if layer >= trunk_layers || (number.len() > 1 && number.starts_with('0')) {
            return true;
        }
        if !matches!(
            name,
            ".ffn_gate_exps.weight" | ".ffn_up_exps.weight" | ".ffn_down_exps.weight"
        ) {
            return true;
        }
        EXPERT_FORMATS.contains(&tensor.ty)
    })
}

/// Whether the model at `path` (all its shards) is a Qwen4-35B-A3B artifact
/// this engine runs (`ProbeQwen4`).
pub fn supports(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    GgufFiles::open(path).is_ok_and(|files| files.parse().is_ok_and(|shards| probe(&shards)))
}

/// The MTP block to load (`ResolveMtpPath`): `requested` (a sidecar) when
/// set, else the model file itself when it carries its `nextn` block
/// (`blk.<trunk>.nextn.*`), else none.
pub fn resolve_mtp_path(model_path: &Path, requested: Option<&Path>) -> Option<PathBuf> {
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

/// Loads the model of `options` with the checks the C++
/// `CreateQwen4TextRunner` makes first: the session count, the chat
/// template, the MTP draft limit and block, and the YaRN context, all
/// before any weights load.
pub(crate) fn load_model(options: &RunnerOptions) -> Result<Loaded> {
    if options.sessions == 0 {
        return Err(Error::invalid("HTTP session count must be at least one"));
    }
    {
        let path = &options.model_path;
        let file = gufo_hip::MappedFile::open(path).map_err(|e| engine(open_error(path, &e)))?;
        let gguf = Gguf::parse(file.bytes()).map_err(engine)?;
        if gguf.string("general.architecture") != Some(b"qwen4exp") {
            return Err(Error::invalid("Flash-Next requires architecture qwen4exp"));
        }
        ChatTemplate::validate_gguf(&gguf, is_qwen38_named(&gguf))
            .map_err(|e| Error::invalid(format!("Unsupported Qwen4-35B-A3B chat template: {e}")))?;
    }
    if let Some(mtp) = &options.mtp
        && mtp.max_draft_tokens == 0
    {
        return Err(Error::invalid(
            "Flash-Next MTP requires a positive draft limit and --min-draft-tokens 1",
        ));
    }
    let mtp_path = match &options.mtp {
        Some(mtp) => {
            let path = resolve_mtp_path(&options.model_path, mtp.model_path.as_deref());
            Some(path.ok_or_else(|| {
                Error::invalid(
                    "Qwen4-35B-A3B MTP decoding requires --mtp-model or a GGUF with its MTP \
                     block",
                )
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
        },
    )
    .map_err(|e| engine(format!("Failed to load Flash-Next model: {e}")))?;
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
            .map_err(|e| engine(format!("Flash-Next disk cache fingerprinting failed: {e}")))?;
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
        component_identity = continuation::compatibility_identity(
            &artifact,
            draft.as_deref().unwrap_or_default(),
            use_mtp,
            options.max_context,
            max_draft_tokens,
            decode_concurrency,
            &rope_position_policy(&model.config().rope_scaling),
        )
        .map_err(Error::invalid)?;
    }
    Ok(Loaded { model, use_mtp, component_identity })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A metadata-only fixture plus one trunk expert tensor of `ty`
    /// (`tests/probe_test.cpp`).
    fn fixture(width: u32, ty: GgmlType, architecture: &str) -> Vec<u8> {
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        text(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        text(&mut b, architecture);
        for (key, value) in [
            ("qwen4exp.block_count", 41u32),
            ("qwen4exp.nextn_predict_layers", 1),
            ("qwen4exp.embedding_length", width),
        ] {
            text(&mut b, key);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&value.to_le_bytes());
        }
        text(&mut b, "blk.39.ffn_down_exps.weight");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&256u64.to_le_bytes());
        b.extend_from_slice(&ty.id().to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 2048, 0);
        b
    }

    fn claims(width: u32, ty: GgmlType, architecture: &str) -> bool {
        let bytes = fixture(width, ty, architecture);
        probe(&[Gguf::parse(&bytes).unwrap()])
    }

    /// The provider claims only its own `qwen4exp` geometry: a 2560-wide
    /// Qwen3.8 Flash-Next GGUF of the same architecture stays with that
    /// model's engine (`probe_test.cpp`).
    #[test]
    fn only_the_2048_wide_geometry_is_claimed() {
        for ty in [GgmlType::Q5K, GgmlType::Q6K] {
            assert!(claims(2048, ty, "qwen4exp"), "the 2048-wide geometry is claimed");
            assert!(!claims(2560, ty, "qwen4exp"), "Flash-Next's geometry is left to its engine");
        }
        assert!(!claims(2048, GgmlType::Iq4Xs, "qwen4exp"), "an expert format it cannot load");
        assert!(!claims(2048, GgmlType::Q5K, "qwen35"), "another architecture");
        if let Some(path) = std::env::var_os("GUFO_QWEN4_GGUF") {
            assert!(supports(Path::new(&path)), "the Qwen4-35B-A3B GGUF is claimed");
        }
    }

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
