//! The serving options of Qwen3.8-Flash-Next and its model load, with the
//! checks `QwenFlashNextTextRunner` (`src/cli/serve/inference_backend.cpp`)
//! makes first; the host's runner serves the model as an LLM engine
//! ([`crate::llm_engine`]).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf::{Gguf, open_error};
use gufo_core::gguf_identity;
use gufo_core::text::{Error, Result};
use gufo_qwen::chat_template::{ChatTemplate, is_qwen38_named};

use crate::continuation;
use crate::engine::{Model, ModelOptions};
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

/// The native context of the Flash-Next artifact at `path`, read from its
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
    pub model_path: PathBuf,
    pub max_draft_tokens: u32,
}

/// Whether the model at `path` is a Flash-Next (`qwen4exp`) artifact; its
/// chat template is checked when the model loads. Qwen4-35B-A3B shares the
/// architecture at a 2048-wide stream and has its own engine
/// (`gufo-qwen4-35b-a3b`): only this model's width is claimed
/// (`ProbeFlashNextGguf`).
pub fn supports(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    Gguf::parse(file.bytes()).is_ok_and(|gguf| {
        gguf.string("general.architecture") == Some(b"qwen4exp")
            && gguf.u32("qwen4exp.embedding_length").is_none_or(|width| width == 2560)
    })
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

/// Loads the model of `options` with the checks the C++
/// `QwenFlashNextTextRunner` makes first: the session count, the chat
/// template, the MTP draft limit and the YaRN context, all before any weights
/// load.
pub(crate) fn load_model(options: &RunnerOptions) -> Result<Loaded> {
    if options.sessions == 0 {
        return Err(Error::invalid("HTTP session count must be at least one"));
    }
    {
        let path = &options.model_path;
        let file = gufo_hip::MappedFile::open(path).map_err(|e| engine(open_error(path, &e)))?;
        let gguf = Gguf::parse(file.bytes()).map_err(engine)?;
        ChatTemplate::validate_gguf(&gguf, is_qwen38_named(&gguf)).map_err(|e| {
            Error::invalid(format!("Unsupported Qwen3.8-Flash-Next chat template: {e}"))
        })?;
    }
    if let Some(mtp) = &options.mtp
        && mtp.max_draft_tokens == 0
    {
        return Err(Error::invalid(
            "Flash-Next MTP requires a positive draft limit and --min-draft-tokens 1",
        ));
    }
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
            mtp_model_path: options.mtp.as_ref().map(|m| m.model_path.clone()),
            dflash_model_path: options.dflash_model_path.clone(),
            max_draft_tokens: options
                .mtp
                .as_ref()
                .map_or(crate::policy::MAX_DRAFT_TOKENS, |m| m.max_draft_tokens),
            decode_concurrency,
            vision_model_path: options.vision_model_path.clone(),
        },
    )
    .map_err(|e| engine(format!("Failed to create Qwen3.8-Flash-Next model: {e}")))?;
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
        let fingerprint = |label: &str, path: &Path| {
            GgufFiles::open(path)
                .and_then(|files| gguf_identity::identity_hex(&files.paths))
                .map_err(|e| engine(format!("Failed to fingerprint {label} GGUF: {e}")))
        };
        let artifact = fingerprint("Qwen3.8-Flash-Next", &options.model_path)?;
        let draft = match &options.mtp {
            Some(mtp) => Some(fingerprint("Qwen3.8-Flash-Next MTP", &mtp.model_path)?),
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
