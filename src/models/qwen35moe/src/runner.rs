//! The Qwen3.6 35B-A3B serving runner, a port of the extension's
//! `QwenTextRunner` and `QwenTextRunnerState` (`q35/model/runner.cpp`),
//! autoregressive or with DFlash2 or MTP speculation: the host's runner over
//! the engine ([`QwenEngine`]) with a [`ServeDraft`], the DFlash2 [`Draft`]
//! (also the autoregressive runner) or the [`MtpBackend`], and the loader's
//! checks, the artifacts' compatibility identity and the session-count fit
//! of DFlash2's wide copies.
//!
//! It is the dense runner (`gufo-qwen35`) with the extension's differences:
//! the concurrent draft cap of a routed-expert target ([`concurrent_draft_cap`]),
//! seeded sampled requests capped for the configured sessions, DFlash2 wide
//! copies of up to 64 rows narrowed until the sessions fit, which cannot be
//! rewound, and no sampling preset for this shape.
//!
//! Prompts follow the model's own chat template when it is the pinned
//! Qwen3.6 one ([`Dialect::Qwen36`]), a deliberate deviation from the
//! extension, which renders it with the Qwen3.8 template.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf::Gguf;
use gufo_core::gguf_identity;
use gufo_core::text::{Error, Result};
use gufo_engine_runner::{EngineRunner, EngineSlot, InventoryAdapter};
use gufo_hip::Stream;

use crate::config::ModelConfig;
use crate::dflash::draft::{Draft, DraftConfig, DraftContext};
use crate::dflash::executor::{DraftScratch, DraftSession};
use crate::dflash::model::DFlashModel;
use crate::dflash::policy::DraftPolicy;
use crate::engine::{MAX_WIDE_VERIFY_ROWS, Model, SSM_REPLAY_CAPACITY, Session, ssm_replay_bytes};
use crate::llm_engine::Core;
pub use crate::llm_engine::{QwenEngine, QwenSequence};
use crate::mtp::draft::MtpDraft;
use crate::mtp::{DEFAULT_PRIME_CHUNK, MtpBackend, MtpDraftConfig, MtpExec, MtpModel};
use crate::verifier::{DraftBackend, SpecExec, Verifier};
use gufo_qwen::chat_template::{ChatTemplate, Dialect};
use gufo_qwen::vision::{Encoder, projection_width};

/// `QwenStateAbi` for the production policy (FP16 KV, FP32 recurrent state).
const STATE_ABI: &str = "qwen-gfx1151-state-v2-fp16-kv";
const DFLASH_STATE_ABI: &str = "qwen-gfx1151-dflash-state-v3-fp16-kv";
const MTP_STATE_ABI: &str = "qwen-gfx1151-mtp-state-v1-fp16-kv";
/// The serving `SpeculativeOptions` the identity records.
const ROLLING_WINDOW: u32 = 16;
const TARGET_ACCEPTANCE: f32 = 0.70;
/// From this context decode attention splits (`kSplitKDecodeAttentionMinContext`)
/// into at most this many parts (`kSplitKDecodeAttentionMaxSplits`).
const SPLIT_K_MIN_CONTEXT: u32 = 128;
const SPLIT_K_MAX_SPLITS: u32 = 32;

fn engine(message: String) -> Error {
    Error::runtime(message)
}

/// `QwenCompatibilityIdentity`: what a persisted component checkpoint
/// depends on, byte for byte as the C++ runner writes it (the state ABI's
/// `-component-v2` suffix and the `qwen-component-v2` payload layout).
fn compatibility_identity(
    artifact_fingerprint: &str,
    max_context: u32,
    dialect: Dialect,
    state_abi: &str,
    draft: Option<String>,
) -> Vec<u8> {
    let state_abi = format!("{state_abi}-component-v2");
    let payload_layout = "qwen-component-v2";
    let mut identity = format!(
        "schema=gufo-text-continuation-v2\n\
         model_kind=qwen3.8\n\
         artifact_id={}:{artifact_fingerprint}\n\
         tokenizer=embedded-in-artifact\n\
         chat_template={}\n\
         chat_template_reference_sha256={}\n\
         state_abi={state_abi}\n\
         payload_layout={payload_layout}\n\
         checkpoint_frontier=complete-prefix-v1\n\
         numerics=qwen-bf16-fp32-prefill-v1\n\
         rmsnorm=fused-square-sum-v1\n\
         prefill_attention=visible-causal-tail-v1\n\
         attention_split_min_context={SPLIT_K_MIN_CONTEXT}\n\
         attention_split_count={SPLIT_K_MAX_SPLITS}\n\
         kv_storage=fp16\n\
         recurrent_storage=fp32\n\
         context_tokens={max_context}\n\
         position_policy=absolute-v1\n\
         rope_window_policy=qwen-gguf-config-v1\n\
         adapters=none\n",
        gguf_identity::SCHEME,
        dialect.id(),
        dialect.reference_sha256(),
    );
    if let Some(draft) = draft {
        identity.push_str(&draft);
    }
    identity.into_bytes()
}

/// `QwenProcessIdentity`: component checkpoints of a server without a disk
/// cache, valid in this process only.
fn process_identity(runner: u64, draft: bool, mtp: bool, max_context: u32) -> Vec<u8> {
    let mut identity = format!(
        "schema=gufo-process-qwen-component-v2\nmodel_instance={runner}\n\
         draft_instance={}\n",
        if draft { runner } else { 0 }
    );
    if mtp {
        identity.push_str(&format!("mtp_instance={runner}\n"));
    }
    identity.push_str(&format!("context_tokens={max_context}\n"));
    identity.into_bytes()
}

/// The identity lines of a DFlash2 draft.
fn dflash_identity(fingerprint: &str, options: &DFlashOptions) -> String {
    let policy = match options.policy {
        DraftPolicy::Fixed => "fixed",
        DraftPolicy::Adaptive => "adaptive",
    };
    format!(
        "draft_backend=dflash2-gfx1151-v1\n\
         draft_artifact_id={}:{fingerprint}\n\
         draft_state_layout=dflash-window-kv-and-frontier-v4\n\
         draft_policy={policy}-v3\n\
         draft_max_tokens={}\n\
         draft_min_tokens={}\n\
         draft_initial_tokens={}\n\
         draft_rolling_window={ROLLING_WINDOW}\n\
         draft_target_acceptance={}\n\
         draft_adaptive=false\n\
         draft_batched_verification=true\n\
         draft_target_verification=decode-equivalent-v1\n",
        gguf_identity::SCHEME,
        options.max_draft_tokens,
        options.min_draft_tokens,
        options.max_draft_tokens,
        max_digits10(TARGET_ACCEPTANCE),
    )
}

/// The identity lines of the MTP head (`QwenCompatibilityIdentity` with
/// `kMtp`): its full-context cache and greedy chain must not cross-reuse
/// DFlash2 entries.
fn mtp_identity(fingerprint: &str, options: &MtpOptions) -> String {
    format!(
        "draft_backend=qwen-mtp-gfx1151-v1\n\
         draft_artifact_id={}:{fingerprint}\n\
         draft_state_layout=qwen-mtp-full-kv-and-hidden-row-v1\n\
         draft_propose=mtp-chain-greedy-v1\n\
         draft_max_tokens={}\n\
         draft_min_tokens={}\n\
         draft_initial_tokens={}\n\
         draft_rolling_window={ROLLING_WINDOW}\n\
         draft_target_acceptance={}\n\
         draft_adaptive=true\n\
         draft_batched_verification=true\n\
         draft_target_verification=decode-equivalent-v1\n",
        gguf_identity::SCHEME,
        options.max_draft_tokens,
        options.min_draft_tokens,
        options.max_draft_tokens,
        max_digits10(TARGET_ACCEPTANCE),
    )
}

/// `value` as `std::ostream` prints it at `max_digits10` (nine significant
/// digits, `%g` style).
fn max_digits10(value: f32) -> String {
    let value = f64::from(value);
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-5..9).contains(&exponent) {
        let decimals = (8 - exponent).max(0) as usize;
        let text = format!("{value:.decimals$}");
        let text = if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.')
        } else {
            &text
        };
        return text.to_string();
    }
    let text = format!("{value:.8e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
    let exponent: i32 = exponent.parse().unwrap_or(0);
    format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
}

pub struct RunnerOptions {
    pub model_path: PathBuf,
    pub max_context: u32,
    /// A disk cache: the component identity fingerprints the artifacts.
    pub persistence: bool,
    pub dflash: Option<DFlashOptions>,
    /// `--speculative mtp`: the embedded MTP head; only the
    /// [`MtpBackend`] runner takes it.
    pub mtp: Option<MtpOptions>,
    /// `--sessions`: a seeded sampled request drafts as if all of them
    /// decoded ([`QwenRunner::draft_cap`]).
    pub sessions: usize,
    /// `--mmproj`: the BF16 vision sidecar of the 35B-A3B; without it
    /// `mmproj-BF16.gguf` beside the model serves images when present.
    pub vision_model_path: Option<PathBuf>,
}

/// DFlash2 speculation (`TextSpeculativeConfig`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashOptions {
    pub model_path: PathBuf,
    pub max_draft_tokens: u32,
    pub min_draft_tokens: u32,
    pub policy: DraftPolicy,
}

/// MTP speculation (`TextSpeculativeConfig` with `kMtp`): the GGUF holding
/// the `nextn` block, the target itself for Qwen3.6 35B-A3B.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpOptions {
    pub model_path: PathBuf,
    pub max_draft_tokens: u32,
    pub min_draft_tokens: u32,
}

/// Whether `path` is a `qwen35moe` artifact (`ProbeQwenGguf`), which this
/// runner claims; its loader reports what it cannot run.
pub fn is_qwen35moe(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    Gguf::parse(file.bytes())
        .is_ok_and(|gguf| gguf.string("general.architecture") == Some(b"qwen35moe"))
}

/// Whether the runner takes the model at `path`: a `qwen35moe` artifact of
/// a shape and formats the Rust kernels carry, with a valid template.
pub fn supports(path: &Path) -> bool {
    let Ok(file) = gufo_hip::MappedFile::open(path) else {
        return false;
    };
    let Ok(gguf) = Gguf::parse(file.bytes()) else {
        return false;
    };
    let architecture = gguf.string("general.architecture");
    let Ok(config) = ModelConfig::from_gguf(&gguf) else {
        return false;
    };
    architecture == Some(b"qwen35moe")
        && crate::engine::shape_supported(&config).is_ok()
        && crate::weights::formats_supported(&gguf, config.num_layers)
        && ChatTemplate::validate_gguf(&gguf, crate::config::is_qwen38_artifact(&gguf)).is_ok()
}

/// The draft ceiling of a speculative step shared by `active` sessions
/// (`ConcurrentDraftCap`); `u32::MAX` leaves the draft uncapped. On a
/// routed-expert target each stacked verification row reads mostly other
/// experts, so batched verification grows with the rows and concurrent
/// sessions draft less: DFlash2 two tokens at two sessions and one from
/// three, MTP one at two and none from three. Dense targets keep the full
/// draft. The extension measured it on Qwen3.6-35B-A3B (gfx1151).
pub fn concurrent_draft_cap(active: usize, moe_target: bool, mtp_draft: bool) -> u32 {
    if active <= 1 || !moe_target {
        return u32::MAX;
    }
    match (active, mtp_draft) {
        (2, true) => 1,
        (2, false) => 2,
        (_, true) => 0,
        (_, false) => 1,
    }
}

/// Extra device bytes of a session whose wide copies verify up to `rows`
/// rows: its SSM replay ring grows from [`SSM_REPLAY_CAPACITY`] slots to
/// `rows.next_power_of_two()` (`QwenGpuArena::EnsureSsmReplayCapacity`).
fn wide_copy_bytes(config: &ModelConfig, rows: u32) -> usize {
    let ring = (rows as usize).next_power_of_two();
    if ring <= SSM_REPLAY_CAPACITY {
        return 0;
    }
    ssm_replay_bytes(config, ring) - ssm_replay_bytes(config, SSM_REPLAY_CAPACITY)
}

/// The widest copy the configured sessions fit (`LimitCopyRows` in
/// `CreateQwenTextRunner`): from [`MAX_WIDE_VERIFY_ROWS`] it halves while
/// `sessions` states with the larger ring exceed the free device memory,
/// down to an ordinary verification's rows. Without a free figure the
/// width stays.
fn copy_rows_for(
    config: &ModelConfig,
    sessions: usize,
    state_bytes: usize,
    free: Option<usize>,
) -> u32 {
    let mut rows = MAX_WIDE_VERIFY_ROWS as u32;
    while let Some(free) = free
        && rows as usize > SSM_REPLAY_CAPACITY
        && sessions.saturating_mul(state_bytes + wide_copy_bytes(config, rows)) > free
    {
        rows /= 2;
    }
    rows
}

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

/// What runs under the model lock: the target and the drafts' shared
/// resources. Shared with the component cache's adapter.
pub(crate) struct Exec<D: ServeDraft> {
    pub(crate) model: Model,
    pub(crate) draft: Option<D::Locked>,
}

/// The draft scratch and the stream it and every draft session live on,
/// apart from the target's: a proposal overlaps the target's replay.
pub struct DraftExec {
    pub(crate) stream: Stream,
    scratch: DraftScratch,
}

/// The draft side of a DFlash2 runner. The model is immutable after load,
/// so captures read it without the lock.
pub struct DFlash {
    pub(crate) model: DFlashModel,
    pub(crate) config: DraftConfig,
    options: DFlashOptions,
    min_draft_tokens: u32,
    pub(crate) max_draft_tokens: u32,
    /// Rows a lookup copy of a request decoding alone may verify
    /// (`copy_rows_`, [`DraftConfig::max_copy_rows`]); the ring it needs is
    /// claimed per session.
    copy_rows: u32,
}

/// The draft side of an MTP runner: the packed `nextn` block of the target
/// GGUF, on the target's stream.
pub struct Mtp {
    pub(crate) model: MtpModel,
    pub(crate) config: MtpDraftConfig,
    options: MtpOptions,
}

/// A draft the serving runner verifies with (`QwenDraftKind`): the DFlash2
/// [`Draft`], whose runner also serves without a draft, or the
/// [`MtpBackend`]. One runner serves one kind.
pub trait ServeDraft:
    DraftBackend<Snapshot: Send + Sync + 'static, Model: Send + Sync + 'static> + Send + 'static
{
    /// The draft's model and configuration, read without the model lock.
    type Shared: Send + Sync + 'static;
    /// What every session's draft shares under the model lock.
    type Locked: Send + 'static;
    /// The MTP head (`QwenDraftKind::kMtp`): its concurrent draft cap.
    const MTP: bool;
    /// `QwenStateAbi` of a runner with this draft.
    const STATE_ABI: &'static str;

    /// Checks `options`' draft before the target loads.
    fn check(options: &RunnerOptions) -> Result<()>;
    /// Loads the draft of `options`, `None` without one.
    fn load(model: &Model, options: &RunnerOptions)
    -> Result<Option<(Self::Shared, Self::Locked)>>;
    /// The draft GGUF a persistent cache fingerprints.
    fn artifact(shared: &Self::Shared) -> &Path;
    /// The identity lines of the draft with its artifact `fingerprint`.
    fn identity(shared: &Self::Shared, fingerprint: &str) -> String;
    /// Device bytes of one session's draft state.
    fn state_bytes(shared: &Self::Shared, max_context: u32) -> usize;
    /// Extra device bytes a session may grow to (the wide-copy ring).
    fn scratch_bytes(_shared: &Self::Shared, _config: &ModelConfig) -> usize {
        0
    }
    /// Sizes what depends on the configured sessions and the free memory
    /// once the per-session state is known.
    fn fit(
        _shared: &mut Self::Shared,
        _config: &ModelConfig,
        _sessions: usize,
        _state_bytes: usize,
    ) {
    }
    /// The calls' context.
    fn exec<'a>(
        model: &'a mut Model,
        shared: &'a Self::Shared,
        locked: &'a mut Self::Locked,
    ) -> Self::Exec<'a>;
    /// A new session's verifier.
    fn verifier(
        model: &Model,
        shared: &Self::Shared,
        locked: &mut Self::Locked,
    ) -> std::result::Result<Verifier<Self>, String>;
    /// `DiscardPendingTargetContext` of a cancelled verification.
    fn discard_pending(
        verifier: &mut Verifier<Self>,
        position: u32,
    ) -> std::result::Result<(), String>;

    // The component cache's view of the draft (`ContinuationAdapter`'s
    // optional DFlash2 and MTP backends).

    /// The DFlash2 draft and its shared side, `None` for another kind.
    fn dflash(_verifier: &Verifier<Self>) -> Option<&Draft> {
        None
    }
    fn dflash_mut(_verifier: &mut Verifier<Self>) -> Option<&mut Draft> {
        None
    }
    fn dflash_shared(_shared: &Self::Shared) -> Option<&DFlash> {
        None
    }
    /// The stream of the DFlash2 sessions.
    fn draft_stream(_locked: &Self::Locked) -> Option<&Stream> {
        None
    }
    /// The MTP draft and its shared side, `None` for another kind.
    fn mtp(_verifier: &Verifier<Self>) -> Option<&MtpDraft> {
        None
    }
    fn mtp_mut(_verifier: &mut Verifier<Self>) -> Option<&mut MtpDraft> {
        None
    }
    fn mtp_shared(_shared: &Self::Shared) -> Option<&Mtp> {
        None
    }
    /// After a component restore set `st`'s image layout up: a draft that
    /// keeps its own copy of it follows.
    fn follow_session(
        _verifier: &mut Verifier<Self>,
        _stream: &Stream,
        _st: &Session,
    ) -> std::result::Result<(), String> {
        Ok(())
    }
}

impl ServeDraft for Draft {
    type Shared = DFlash;
    type Locked = DraftExec;
    const MTP: bool = false;
    const STATE_ABI: &'static str = DFLASH_STATE_ABI;

    fn check(options: &RunnerOptions) -> Result<()> {
        if options.mtp.is_some() {
            return Err(Error::logic("the DFlash2 runner does not draft with MTP"));
        }
        let Some(dflash) = &options.dflash else {
            return Ok(());
        };
        if dflash.max_draft_tokens == 0
            || dflash.min_draft_tokens == 0
            || dflash.min_draft_tokens > dflash.max_draft_tokens
        {
            return Err(Error::invalid("HTTP speculative draft limits are invalid"));
        }
        if dflash.min_draft_tokens != 1 {
            return Err(Error::invalid(
                "DFlash2 requires --min-draft-tokens 1; bound blocks with --draft-tokens",
            ));
        }
        if dflash.model_path.as_os_str().is_empty() {
            return Err(Error::invalid("DFlash HTTP decoding requires --dflash-model"));
        }
        Ok(())
    }

    fn load(model: &Model, options: &RunnerOptions) -> Result<Option<(DFlash, DraftExec)>> {
        let Some(dflash) = &options.dflash else {
            return Ok(None);
        };
        let draft_model = DFlashModel::load(model.stream(), &dflash.model_path, model.weights())
            .map_err(|e| Error::runtime(format!("Failed to create DFlash model: {e}")))?;
        let draft_config = DraftConfig::for_model(
            &draft_model,
            options.max_context,
            dflash.max_draft_tokens,
            dflash.policy,
        )
        .map_err(|e| Error::runtime(format!("Failed to create DFlash session: {e}")))?;
        let stream = Stream::new().map_err(|e| engine(format!("HIP stream: {e}")))?;
        let scratch = DraftScratch::new(&stream, &draft_model, options.max_context)
            .map_err(|e| Error::runtime(format!("Failed to create DFlash session: {e}")))?;
        let max_draft_tokens = dflash.max_draft_tokens.max(1);
        Ok(Some((
            DFlash {
                model: draft_model,
                config: draft_config,
                options: dflash.clone(),
                min_draft_tokens: dflash.min_draft_tokens.clamp(1, max_draft_tokens),
                max_draft_tokens,
                copy_rows: 0,
            },
            DraftExec { stream, scratch },
        )))
    }

    fn artifact(shared: &DFlash) -> &Path {
        &shared.options.model_path
    }

    fn identity(shared: &DFlash, fingerprint: &str) -> String {
        dflash_identity(fingerprint, &shared.options)
    }

    /// The draft's window rings and draft table
    /// (`QwenDFlashGpuExecutor::EstimateMemoryUsage`).
    fn state_bytes(shared: &DFlash, max_context: u32) -> usize {
        DraftSession::device_bytes(&shared.model, max_context)
    }

    /// A wide copy grows the session's SSM replay ring to every one of its
    /// rows (`ResourceClaim`).
    fn scratch_bytes(shared: &DFlash, config: &ModelConfig) -> usize {
        wide_copy_bytes(config, shared.copy_rows)
    }

    /// Each session's wide copies need a larger SSM replay ring. Narrow the
    /// width until the configured sessions fit, rather than refusing a
    /// session count the ordinary verification width fits.
    fn fit(shared: &mut DFlash, config: &ModelConfig, sessions: usize, state_bytes: usize) {
        let free = gufo_hip::device_memory().ok().map(|(free, _)| free);
        shared.copy_rows = copy_rows_for(config, sessions, state_bytes, free);
        shared.config = shared.config.with_max_copy_rows(shared.copy_rows);
    }

    fn exec<'a>(
        model: &'a mut Model,
        shared: &'a DFlash,
        locked: &'a mut DraftExec,
    ) -> SpecExec<'a> {
        SpecExec {
            model,
            draft_model: &shared.model,
            draft_scratch: &mut locked.scratch,
            draft_stream: &locked.stream,
        }
    }

    /// The verifier admits a wide lookup copy; the draft keeps neural blocks
    /// and batched copies at `--draft-tokens` (`BindComponentState`).
    fn verifier(
        _model: &Model,
        shared: &DFlash,
        locked: &mut DraftExec,
    ) -> std::result::Result<Verifier<Draft>, String> {
        let ctx = DraftContext {
            stream: &locked.stream,
            model: &shared.model,
            scratch: &mut locked.scratch,
        };
        let max_draft_tokens = if shared.copy_rows > shared.max_draft_tokens + 1 {
            shared.copy_rows - 1
        } else {
            shared.max_draft_tokens
        };
        Verifier::new(&ctx, shared.config, shared.min_draft_tokens, max_draft_tokens)
            .map_err(|e| format!("Failed to create DFlash session: {e}"))
    }

    fn discard_pending(
        verifier: &mut Verifier<Draft>,
        position: u32,
    ) -> std::result::Result<(), String> {
        verifier.draft_mut().discard_pending(position)
    }

    fn dflash(verifier: &Verifier<Draft>) -> Option<&Draft> {
        Some(verifier.draft())
    }

    fn dflash_mut(verifier: &mut Verifier<Draft>) -> Option<&mut Draft> {
        Some(verifier.draft_mut())
    }

    fn dflash_shared(shared: &DFlash) -> Option<&DFlash> {
        Some(shared)
    }

    fn draft_stream(locked: &DraftExec) -> Option<&Stream> {
        Some(&locked.stream)
    }
}

impl ServeDraft for MtpBackend {
    type Shared = Mtp;
    type Locked = ();
    const MTP: bool = true;
    const STATE_ABI: &'static str = MTP_STATE_ABI;

    fn check(options: &RunnerOptions) -> Result<()> {
        if options.dflash.is_some() {
            return Err(Error::logic("the MTP runner does not draft with DFlash2"));
        }
        let Some(mtp) = &options.mtp else {
            return Err(Error::logic("the MTP runner needs --speculative mtp"));
        };
        if mtp.max_draft_tokens == 0 {
            return Err(Error::invalid("HTTP speculative draft limits are invalid"));
        }
        if mtp.min_draft_tokens != 1 {
            return Err(Error::invalid(
                "MTP drafts a fixed proposal chain; --min-draft-tokens must be 1",
            ));
        }
        if mtp.model_path.as_os_str().is_empty() {
            return Err(Error::invalid("MTP HTTP decoding requires --mtp-model"));
        }
        Ok(())
    }

    fn load(model: &Model, options: &RunnerOptions) -> Result<Option<(Mtp, ())>> {
        let Some(mtp) = &options.mtp else {
            return Ok(None);
        };
        let mtp_model = MtpModel::load(model.stream(), &mtp.model_path, model.weights())
            .map_err(|e| Error::runtime(format!("Failed to create MTP model: {e}")))?;
        Ok(Some((
            Mtp {
                model: mtp_model,
                config: MtpDraftConfig {
                    max_context: options.max_context,
                    max_draft_tokens: mtp.max_draft_tokens,
                    prime_chunk: DEFAULT_PRIME_CHUNK,
                },
                options: mtp.clone(),
            },
            (),
        )))
    }

    fn artifact(shared: &Mtp) -> &Path {
        &shared.options.model_path
    }

    fn identity(shared: &Mtp, fingerprint: &str) -> String {
        mtp_identity(fingerprint, &shared.options)
    }

    /// The head's FP32 KV cache over the context, its prime chunk and step
    /// scratch (`QwenMtpGpuExecutor::EstimateMemoryUsage`, the dominant
    /// terms).
    fn state_bytes(shared: &Mtp, max_context: u32) -> usize {
        let c = &shared.model.config;
        let (hidden, kv) = (c.hidden_size as usize, c.kv_size() as usize);
        let prime = shared.config.prime_chunk.min(max_context) as usize;
        2 * kv * max_context as usize * 4
            + prime * (7 * hidden + 2 * kv) * 4
            + 3 * c.vocab_size as usize * 4
    }

    fn exec<'a>(model: &'a mut Model, shared: &'a Mtp, _locked: &'a mut ()) -> MtpExec<'a> {
        MtpExec { model, mtp: &shared.model }
    }

    /// Adaptive draft length and batched verification, as
    /// `CreateQwenTextRunner` mirrors `gufo prompt --speculative mtp`.
    fn verifier(
        model: &Model,
        shared: &Mtp,
        _locked: &mut (),
    ) -> std::result::Result<Verifier<MtpBackend>, String> {
        let backend = MtpBackend::new(model.stream(), &shared.model, shared.config)
            .map_err(|e| format!("Failed to create MTP session: {e}"))?;
        Ok(Verifier::with_draft(
            backend,
            shared.options.min_draft_tokens,
            shared.options.max_draft_tokens,
            true,
        ))
    }

    fn discard_pending(
        verifier: &mut Verifier<MtpBackend>,
        position: u32,
    ) -> std::result::Result<(), String> {
        verifier.draft_mut().draft_mut().discard_pending(position)
    }

    fn mtp(verifier: &Verifier<MtpBackend>) -> Option<&MtpDraft> {
        Some(verifier.draft().draft())
    }

    fn mtp_mut(verifier: &mut Verifier<MtpBackend>) -> Option<&mut MtpDraft> {
        Some(verifier.draft_mut().draft_mut())
    }

    fn mtp_shared(shared: &Mtp) -> Option<&Mtp> {
        Some(shared)
    }

    fn follow_session(
        verifier: &mut Verifier<MtpBackend>,
        stream: &Stream,
        st: &Session,
    ) -> std::result::Result<(), String> {
        verifier.draft_mut().follow(stream, st)
    }
}

/// The serving runner over the engine; `D` is its draft's kind, [`Draft`]
/// also without a draft.
pub type QwenRunner<D = Draft> = EngineRunner<QwenEngine<D>>;
/// A request's state in the host's slot (`QwenTextRunnerState`).
pub type QwenState<D = Draft> = EngineSlot<QwenEngine<D>>;
/// The component cache's adapter of the engine's inventory.
pub type QwenAdapter<D = Draft> = InventoryAdapter<QwenEngine<D>>;

/// Loads the target, its vision sidecar and the draft of `options` as the
/// host's runner (`CreateQwenTextRunner`).
pub fn load<D: ServeDraft>(options: &RunnerOptions) -> Result<QwenRunner<D>> {
    D::check(options)?;
    let dialect = gufo_hip::MappedFile::open(&options.model_path)
        .ok()
        .and_then(|file| Gguf::parse(file.bytes()).ok().map(|gguf| Dialect::of_gguf(&gguf)))
        .unwrap_or_default();
    let model = Model::load(&options.model_path, options.max_context).map_err(engine)?;
    let config = model.config().clone();
    // `CreateQwenTextRunner`: the trunk's width selects the projector;
    // without `--mmproj`, `mmproj-BF16.gguf` beside the model (or one
    // directory up) serves images when present.
    let vision = match projection_width(&config.architecture, config.hidden_size) {
        Some(width) => {
            let sidecar = options.vision_model_path.clone().unwrap_or_default();
            Encoder::open(&options.model_path, &sidecar, width)?
        }
        None if options.vision_model_path.is_some() => {
            return Err(Error::invalid(
                "image input supports Qwen3.8-27B, Qwen3.6-35B-A3B and Flash-Next",
            ));
        }
        None => None,
    };
    let (draft, locked) = match D::load(&model, options)? {
        Some((shared, locked)) => (Some(shared), Some(locked)),
        None => (None, None),
    };
    let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
    let mut component_identity = process_identity(
        id,
        draft.is_some() && !D::MTP,
        draft.is_some() && D::MTP,
        options.max_context,
    );
    if options.persistence {
        let fingerprint = gguf_identity::identity_hex(std::slice::from_ref(&options.model_path))
            .map_err(|e| Error::runtime(format!("Failed to fingerprint Qwen GGUF: {e}")))?;
        let draft_identity = match &draft {
            Some(shared) => {
                let path = D::artifact(shared).to_path_buf();
                let fingerprint = gguf_identity::identity_hex(std::slice::from_ref(&path))
                    .map_err(|e| {
                        Error::runtime(format!("Failed to fingerprint draft GGUF: {e}"))
                    })?;
                Some(D::identity(shared, &fingerprint))
            }
            None => None,
        };
        let state_abi = if draft.is_some() { D::STATE_ABI } else { STATE_ABI };
        component_identity = compatibility_identity(
            &fingerprint,
            options.max_context,
            dialect,
            state_abi,
            draft_identity,
        );
    }
    let tokenizer = model.weights().tokenizer.clone();
    let (layers, kv) = (config.full_attention_layer_count() as usize, config.kv_size() as usize);
    let ssm = config.ssm_layer_count() as usize;
    let recurrent = ssm * config.ssm_qkv_size() as usize * config.ssm_conv_kernel as usize * 4
        + ssm
            * config.ssm_time_step_rank as usize
            * config.ssm_state_size as usize
            * config.ssm_value_size() as usize
            * 4;
    let state_bytes = 2 * layers * kv * options.max_context as usize * 2
        // Both buffers of the rollback pair: the second is
        // `RecurrentStateBytes` in `ResourceClaim`.
        + 2 * recurrent
        + config.vocab_size as usize * 4
        + crate::MAX_TARGET_TAPS * config.hidden_size as usize * 4
        + draft.as_ref().map_or(0, |shared| D::state_bytes(shared, options.max_context));
    let mut draft = draft;
    if let Some(shared) = draft.as_mut() {
        D::fit(shared, &config, options.sessions.max(1), state_bytes);
    }
    let scratch_bytes = draft.as_ref().map_or(0, |shared| D::scratch_bytes(shared, &config));
    let state_abi =
        format!("{}-component-v2", if draft.is_some() { D::STATE_ABI } else { STATE_ABI });
    let stops = tokenizer.stop_tokens();
    let core = Core {
        max_prompt_batch: model.max_prompt_batch() as usize,
        exec: Mutex::new(Exec { model, draft: locked }),
        draft,
        config,
        stops,
        max_context: options.max_context,
        sessions: options.sessions.max(1),
        state_bytes,
        vision,
    };
    let engine =
        QwenEngine::new(core, tokenizer, dialect, state_abi, component_identity, scratch_bytes)?;
    Ok(EngineRunner::new(engine))
}

/// The target and the draft's resources of a speculative step.
pub(crate) fn spec_parts<'a, D: ServeDraft>(
    draft: Option<&'a D::Shared>,
    exec: &'a mut Exec<D>,
) -> Result<D::Exec<'a>> {
    let Exec { model, draft: locked } = exec;
    match (draft, locked.as_mut()) {
        (Some(shared), Some(locked)) => Ok(D::exec(model, shared, locked)),
        _ => Err(Error::logic("Qwen state has no speculative verifier")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The extension's `ConcurrentDraftCap` table.
    #[test]
    fn concurrent_draft_caps_match_the_extension() {
        for mtp in [false, true] {
            assert_eq!(concurrent_draft_cap(0, true, mtp), u32::MAX);
            assert_eq!(concurrent_draft_cap(1, true, mtp), u32::MAX);
            for active in 2..=8 {
                assert_eq!(concurrent_draft_cap(active, false, mtp), u32::MAX);
            }
        }
        assert_eq!(concurrent_draft_cap(2, true, false), 2);
        assert_eq!(concurrent_draft_cap(2, true, true), 1);
        for active in 3..=8 {
            assert_eq!(concurrent_draft_cap(active, true, false), 1);
            assert_eq!(concurrent_draft_cap(active, true, true), 0);
        }
    }

    /// Wide copies narrow by halves until the sessions fit, never below an
    /// ordinary verification's rows; without a free figure they stay.
    #[test]
    fn copy_rows_narrow_until_sessions_fit() {
        let config = ModelConfig { num_layers: 40, ..ModelConfig::default() };
        assert_eq!(wide_copy_bytes(&config, SSM_REPLAY_CAPACITY as u32), 0);
        let wide = wide_copy_bytes(&config, 64);
        assert!(wide > wide_copy_bytes(&config, 32));
        assert_eq!(copy_rows_for(&config, 4, 1000, None), 64);
        assert_eq!(copy_rows_for(&config, 4, 1000, Some(4 * (1000 + wide))), 64);
        assert_eq!(copy_rows_for(&config, 4, 1000, Some(4 * (1000 + wide) - 1)), 32);
        assert_eq!(copy_rows_for(&config, 4, 1000, Some(0)), SSM_REPLAY_CAPACITY as u32);
    }
}
