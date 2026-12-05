//! The serving runner of DeepSeek V4 Flash: the host's runner
//! (`gufo-engine-runner`) over [`DeepSeekEngine`], loaded as the C++
//! `InferenceBackend::load` loads `DeepSeekTextRunner` (upstream
//! `src/cli/serve/inference_backend.cpp`): the template check, the engine
//! with its optional support model, the sessions' claim and the artifact
//! fingerprints a disk cache keys on.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf::{Gguf, open_error};
use gufo_core::gguf_identity;
use gufo_core::text::{Error, Result};
use gufo_engine_runner::{EngineRunner, EngineSlot, InventoryAdapter};

use crate::chat_template::{self, CHAT_TEMPLATE_ID, ENCODER_REFERENCE_SHA256};
use crate::engine::Engine;
use crate::llm_engine::DeepSeekEngine;

/// The runner the serving layer drives.
pub type DeepSeekRunner = EngineRunner<DeepSeekEngine>;
/// A runner state: the engine's session inside its cache slot.
pub type DeepSeekState = EngineSlot<DeepSeekEngine>;
/// The component-cache adapter the host derives from the inventory.
pub type DeepSeekAdapter = InventoryAdapter<DeepSeekEngine>;

/// `kDeepSeekStateAbi`.
pub const STATE_ABI: &str = "deepseek-v4-flash-gfx1151-state-v4";

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

pub struct RunnerOptions {
    pub model_path: PathBuf,
    /// Tokens per session; 0 serves the GGUF's native context.
    pub max_context: u32,
    /// A disk cache: the component identity fingerprints the artifacts.
    pub persistence: bool,
    /// The DSpark support model; `None` decodes autoregressively.
    pub dspark_model_path: Option<PathBuf>,
    /// At most this many support tokens per DSpark cycle; also part of the
    /// durable identity without DSpark, as in the C++ runner.
    pub max_draft_tokens: u32,
    /// Sessions the server creates (`--sessions`): whether they fit at full
    /// context decides how they keep their compressed rows.
    pub sessions: usize,
}

/// Whether the model at `path` is a DeepSeek V4 Flash (`deepseek4`)
/// artifact; its chat template is checked when the runner loads.
pub fn supports(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    Gguf::parse(file.bytes())
        .is_ok_and(|gguf| gguf.string("general.architecture") == Some(b"deepseek4"))
}

/// The context a runner serves without `--context`: the GGUF's
/// `deepseek4.context_length`, which must lie in [2, `u32::MAX`].
fn native_context(path: &Path) -> Result<u32> {
    const INVALID: &str = "GGUF has no valid native context length; specify --context";
    let failed = |e: String| Error::invalid(format!("Failed to open GGUF: {e}"));
    let file = gufo_hip::MappedFile::open(path).map_err(|e| failed(open_error(path, &e)))?;
    let gguf = Gguf::parse(file.bytes()).map_err(failed)?;
    let native = gguf.u64("deepseek4.context_length").unwrap_or(0);
    match u32::try_from(native) {
        Ok(context) if context >= 2 => Ok(context),
        _ => Err(Error::invalid(INVALID)),
    }
}

/// `IsSha256Hex`: 64 lowercase hex digits.
fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// `DeepSeekCompatibilityIdentity`: what a persisted continuation depends
/// on, byte for byte as the C++ runner writes it. Only the artifact
/// fingerprint is checked; the support's may be empty, as C++ accepts it.
fn compatibility_identity(
    artifact: &str,
    support: &str,
    max_context: u32,
    max_draft_tokens: u32,
) -> Result<Vec<u8>> {
    if !is_sha256_hex(artifact) {
        return Err(Error::invalid("DeepSeek disk cache requires an artifact fingerprint"));
    }
    let scheme = gguf_identity::SCHEME;
    Ok(format!(
        "schema=gufo-text-continuation-v2\n\
         model_kind=deepseek4\n\
         artifact_id={scheme}:{artifact}\n\
         tokenizer=joyai-byte-bpe-v1\n\
         chat_template={CHAT_TEMPLATE_ID}\n\
         chat_template_reference_sha256={ENCODER_REFERENCE_SHA256}\n\
         state_abi={STATE_ABI}\n\
         payload_layout=ds4-rocm-v4-window128-continuation\n\
         numerics=ds4-scalar-verifier-v1\n\
         context_tokens={max_context}\n\
         position_policy=absolute-v1\n\
         rope_window_policy=deepseek4-compiled-v1\n\
         adapters=none\n\
         support_id={scheme}:{support}\n\
         max_draft_tokens={max_draft_tokens}\n\
         draft_policy=dspark-cost-v5-window128\n"
    )
    .into_bytes())
}

/// `DeepSeekProcessIdentity`: component checkpoints of a server without a
/// disk cache, valid in this process only.
fn process_identity(
    runner: u64,
    max_context: u32,
    use_dspark: bool,
    max_draft_tokens: u32,
) -> Vec<u8> {
    format!(
        "schema=gufo-process-text-continuation-v1\nmodel_instance={runner}\n\
         context_tokens={max_context}\ndspark={}\ndraft_max_tokens={max_draft_tokens}\n",
        u8::from(use_dspark)
    )
    .into_bytes()
}

/// What a session claims: its whole allocations and its demand-mapped rows
/// at full context, and the demand-mapped part of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionClaim {
    pub session_bytes: usize,
    pub demand_mapped_bytes: usize,
}

/// Where state is demand-mapped, measures what a session allocates whole
/// and keeps the compressed rows in regions charged to each session, so the
/// host can share those rows when not all `sessions` sessions fit at full
/// context (Gufo #715, `CreateDeepSeekTextRunner`); returns what each then
/// claims. Configurations that do not fit even sharing their rows keep them
/// as before demand-mapped state, on the managed-memory policy, and claim
/// nothing (`event=state_unclaimed`).
fn fit_session_state(
    engine: &mut Engine,
    speculative: bool,
    context: u32,
    sessions: usize,
) -> Result<Option<SessionClaim>> {
    let demand = engine.demand_mapped_bytes(context);
    if demand == 0 {
        return Ok(None);
    }
    engine
        .measure_session_state(speculative, context)
        .map_err(|e| engine_error(format!("DeepSeek V4 Flash session: {e}")))?;
    let (Some(session), Ok(demand)) = (
        engine.session_bytes(context).and_then(|bytes| usize::try_from(bytes).ok()),
        usize::try_from(demand),
    ) else {
        return Ok(None);
    };
    let claim = SessionClaim { session_bytes: session, demand_mapped_bytes: demand };
    let Ok((free, _)) = gufo_hip::device_memory() else {
        return Ok(Some(claim));
    };
    if gufo_mem::fit_sessions(sessions, session, demand, free).kind != gufo_mem::FitKind::Refused {
        return Ok(Some(claim));
    }
    engine.disable_state_regions();
    eprintln!(
        "ds4: event=state_unclaimed sessions={sessions} context={context} \
         session_bytes={session} capacity_bytes={free}: the sessions do not fit even sharing \
         their compressed rows; they use the managed-memory policy and claim nothing, and long \
         requests may exhaust memory"
    );
    Ok(None)
}

fn engine_error(message: String) -> Error {
    Error::runtime(message)
}

/// The checks of the C++ `InferenceBackend::load` on `max_context` (0
/// serving the native one) and the draft limit.
fn checked_context(model_path: &Path, max_context: u32) -> Result<u32> {
    let max_context = match max_context {
        0 => native_context(model_path)?,
        context => context,
    };
    if max_context < 2 {
        return Err(Error::invalid("DeepSeek V4 Flash context must be at least 2"));
    }
    if max_context > i32::MAX as u32 {
        return Err(Error::invalid("DeepSeek V4 Flash context exceeds engine limits"));
    }
    Ok(max_context)
}

/// The engine of `model_path` with its optional support model, its chat
/// template checked.
fn open(model_path: &Path, dspark_model_path: Option<&Path>) -> Result<Engine> {
    let engine = Engine::open(model_path, dspark_model_path).map_err(|_| {
        engine_error(
            "Failed to create DeepSeek model: failed to load DeepSeek V4 Flash GGUF".into(),
        )
    })?;
    chat_template::validate_gguf_template(&engine.model)
        .map_err(|e| Error::invalid(format!("Unsupported DeepSeek chat template: {e}")))?;
    Ok(engine)
}

/// The DeepSeek branch of `InferenceBackend::load`: the template check,
/// the engine with its optional support model, the sessions' claim, and the
/// artifact fingerprints a disk cache keys on.
pub fn load(options: &RunnerOptions) -> Result<DeepSeekRunner> {
    let max_context = checked_context(&options.model_path, options.max_context)?;
    let mut engine = open(&options.model_path, options.dspark_model_path.as_deref())?;
    let use_dspark = options.dspark_model_path.is_some();
    let max_draft_tokens = options.max_draft_tokens.max(1);
    let sessions = options.sessions.max(1);
    let claim = fit_session_state(&mut engine, use_dspark, max_context, sessions)?;
    let identity = if options.persistence {
        let fingerprint = |label: &str, path: &Path| {
            gguf_identity::identity_hex(&[path.to_path_buf()])
                .map_err(|e| engine_error(format!("Failed to fingerprint {label} GGUF: {e}")))
        };
        let artifact = fingerprint("DeepSeek", &options.model_path)?;
        let support = match &options.dspark_model_path {
            Some(path) => fingerprint("DSpark", path)?,
            None => String::new(),
        };
        if use_dspark && !is_sha256_hex(&support) {
            return Err(Error::invalid("DSpark disk cache requires a support SHA-256 fingerprint"));
        }
        Some(compatibility_identity(&artifact, &support, max_context, max_draft_tokens)?)
    } else {
        None
    };
    build(engine, max_context, max_draft_tokens, sessions, claim, identity)
}

/// A runner over an opened engine (with its support model when it drafts)
/// for `sessions` sessions of `max_context` tokens. Without a disk cache
/// the checkpoints stay in this process.
pub fn new(
    mut engine: Engine,
    max_context: u32,
    max_draft_tokens: u32,
    sessions: usize,
) -> Result<DeepSeekRunner> {
    if max_context < 2 || max_context > i32::MAX as u32 {
        return Err(Error::invalid("DeepSeek V4 Flash context is outside the engine's limits"));
    }
    let max_draft_tokens = max_draft_tokens.max(1);
    let sessions = sessions.max(1);
    let use_dspark = engine.dspark.is_some();
    let claim = fit_session_state(&mut engine, use_dspark, max_context, sessions)?;
    build(engine, max_context, max_draft_tokens, sessions, claim, None)
}

fn build(
    engine: Engine,
    max_context: u32,
    max_draft_tokens: u32,
    sessions: usize,
    claim: Option<SessionClaim>,
    identity: Option<Vec<u8>>,
) -> Result<DeepSeekRunner> {
    let identity = identity.unwrap_or_else(|| {
        process_identity(
            NEXT_RUNNER.fetch_add(1, Ordering::Relaxed),
            max_context,
            engine.dspark.is_some(),
            max_draft_tokens,
        )
    });
    let engine =
        DeepSeekEngine::new(engine, max_context, max_draft_tokens, sessions, claim, identity)?;
    Ok(EngineRunner::new(engine))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{compatibility_identity, native_context};

    /// A GGUF header with no tensors and `deepseek4.context_length` as the
    /// given GGUF value type (4: u32, 10: u64) and value, or without it.
    fn header(context: Option<(u32, u64)>) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&u64::from(context.is_some()).to_le_bytes());
        if let Some((ty, value)) = context {
            let key = b"deepseek4.context_length";
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key);
            out.extend_from_slice(&ty.to_le_bytes());
            let bytes = if ty == 4 { 4 } else { 8 };
            out.extend_from_slice(&value.to_le_bytes()[..bytes]);
        }
        while out.len() < 32 || !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out
    }

    /// `continuation_identity_test.cpp`: the identities of a disk cache
    /// shared with C++, byte for byte, and the fingerprint check.
    #[test]
    fn compatibility_identities_match_the_cpp_goldens() {
        let fixture = |name: &str| {
            std::fs::read(format!(
                "{}/../../../tests/models/deepseek_v4_flash/fixtures/continuation_identity/{name}.txt",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap()
        };
        let artifact = "a".repeat(64);
        let draft = "b".repeat(64);
        for (name, artifact, support, context, limit) in [
            ("dspark", &artifact, draft.as_str(), 4096, 4),
            ("target-only", &artifact, "", 4096, 4),
            ("target-only-minimum", &artifact, "", 4096, 1),
            ("no-draft", &artifact, draft.as_str(), 4096, 0),
            ("context", &artifact, draft.as_str(), 131072, 4),
            ("draft-limit", &artifact, draft.as_str(), 4096, 7),
            ("artifact", &draft, artifact.as_str(), 4096, 4),
            ("empty-support", &artifact, "", 4096, 0),
        ] {
            assert_eq!(
                compatibility_identity(artifact, support, context, limit).unwrap(),
                fixture(name),
                "{name}"
            );
        }
        for bad in [String::new(), "a".repeat(63), "A".repeat(64), "g".repeat(64), "a".repeat(65)] {
            let error = compatibility_identity(&bad, &draft, 4096, 4).unwrap_err();
            assert!(
                error.to_string().contains("DeepSeek disk cache requires an artifact fingerprint"),
                "{bad}"
            );
        }
    }

    /// #946: without `--context` a runner serves the native context, and a
    /// GGUF without a usable one asks for `--context`.
    #[test]
    fn native_context_comes_from_the_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let context = |value| {
            std::fs::write(&path, header(value)).unwrap();
            native_context(&path).map_err(|e| e.to_string())
        };
        assert_eq!(context(Some((4, 1_048_576))), Ok(1_048_576));
        assert_eq!(context(Some((10, 2))), Ok(2));
        assert_eq!(context(Some((10, u64::from(u32::MAX)))), Ok(u32::MAX));
        for invalid in [None, Some((4, 0)), Some((4, 1)), Some((10, 1 << 32))] {
            let error = context(invalid).unwrap_err();
            assert!(
                error.contains("GGUF has no valid native context length; specify --context"),
                "{invalid:?}: {error}"
            );
        }
    }
}
