//! The Qwen3.8 serving runner for dense Qwen (`CreateQwenTextRunner` of
//! `src/cli/serve/inference_backend.cpp`), with the 27B's vision sidecar,
//! autoregressive or with DFlash2 speculation: the host's runner over the
//! engine ([`QwenEngine`]), with the loader's checks, the artifacts'
//! compatibility identity and the session-count fit of DFlash2's wide
//! copies.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use gufo_core::gguf::Gguf;
use gufo_core::gguf_identity;
use gufo_core::text::{Error, Result};
use gufo_engine_runner::{EngineRunner, EngineSlot, InventoryAdapter};
use gufo_hip::Stream;

use crate::config::ModelConfig;
use crate::dflash::draft::DraftConfig;
use crate::dflash::executor::{DraftScratch, DraftSession};
use crate::dflash::model::DFlashModel;
use crate::dflash::policy::DraftPolicy;
use crate::engine::{MAX_WIDE_VERIFY_ROWS, Model, SSM_REPLAY_CAPACITY, ssm_replay_bytes};
use crate::llm_engine::Core;
pub use crate::llm_engine::{QwenEngine, QwenSequence};
use crate::verifier::SpecExec;
use gufo_qwen::chat_template::{ChatTemplate, OFFICIAL_TEMPLATE_SHA256};
use gufo_qwen::vision::Encoder;

/// `QwenStateAbi` for the production policy (FP16 KV, FP32 recurrent state).
const STATE_ABI: &str = "qwen-gfx1151-state-v2-fp16-kv";
const DFLASH_STATE_ABI: &str = "qwen-gfx1151-dflash-state-v3-fp16-kv";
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

/// The DFlash2 draft as the compatibility identity records it: its artifact,
/// policy and `SpeculativeOptions`.
struct DraftIdentity<'a> {
    fingerprint: &'a str,
    policy: DraftPolicy,
    max_draft_tokens: u32,
    min_draft_tokens: u32,
    initial_draft_tokens: u32,
    rolling_window: u32,
    target_acceptance: f32,
    adaptive: bool,
    batched_verification: bool,
}

impl<'a> DraftIdentity<'a> {
    /// The serving runner's options (`CreateQwenTextRunner`): blocks of
    /// `--draft-tokens` from the start, batched verification and no adaptive
    /// draft length.
    fn serving(fingerprint: &'a str, options: &DFlashOptions) -> Self {
        Self {
            fingerprint,
            policy: options.policy,
            max_draft_tokens: options.max_draft_tokens,
            min_draft_tokens: options.min_draft_tokens,
            initial_draft_tokens: options.max_draft_tokens,
            rolling_window: ROLLING_WINDOW,
            target_acceptance: TARGET_ACCEPTANCE,
            adaptive: false,
            batched_verification: true,
        }
    }
}

/// `QwenCompatibilityIdentity`: what a persisted component checkpoint
/// depends on, byte for byte as the C++ runner writes it (the state ABI's
/// `-component-v2` suffix and the `qwen-component-v2` payload layout), under
/// the production policy: FP16 K/V, whose decode and verification attention
/// runs on the matrix cores, and FP32 recurrent state.
fn compatibility_identity(
    artifact_fingerprint: &str,
    max_context: u32,
    draft: Option<&DraftIdentity<'_>>,
) -> Vec<u8> {
    let state_abi = if draft.is_some() { DFLASH_STATE_ABI } else { STATE_ABI };
    let state_abi = format!("{state_abi}-component-v2");
    let payload_layout = "qwen-component-v2";
    let mut identity = format!(
        "schema=gufo-text-continuation-v2\n\
         model_kind=qwen3.8\n\
         artifact_id={}:{artifact_fingerprint}\n\
         tokenizer=embedded-in-artifact\n\
         chat_template=qwen38-reasoning-compiled-v3\n\
         chat_template_reference_sha256={OFFICIAL_TEMPLATE_SHA256}\n\
         state_abi={state_abi}\n\
         payload_layout={payload_layout}\n\
         checkpoint_frontier=complete-prefix-v1\n\
         numerics=qwen-bf16-fp32-prefill-v1\n\
         rmsnorm=fused-square-sum-v1\n\
         prefill_attention=visible-causal-tail-v1\n\
         attention_split_min_context={SPLIT_K_MIN_CONTEXT}\n\
         attention_split_count={SPLIT_K_MAX_SPLITS}\n\
         kv_storage=fp16\n\
         decode_attention=wmma-fp16-partition256-v1\n\
         recurrent_storage=fp32\n\
         context_tokens={max_context}\n\
         position_policy=absolute-v1\n\
         rope_window_policy=qwen-gguf-config-v1\n\
         adapters=none\n",
        gguf_identity::SCHEME
    );
    if let Some(draft) = draft {
        let policy = match draft.policy {
            DraftPolicy::Fixed => "fixed",
            DraftPolicy::Adaptive => "adaptive",
        };
        identity.push_str(&format!(
            "draft_backend=dflash2-gfx1151-v1\n\
             draft_artifact_id={}:{}\n\
             draft_state_layout=dflash-window-kv-and-frontier-v4\n\
             draft_policy={policy}-v3\n\
             draft_max_tokens={}\n\
             draft_min_tokens={}\n\
             draft_initial_tokens={}\n\
             draft_rolling_window={}\n\
             draft_target_acceptance={}\n\
             draft_adaptive={}\n\
             draft_batched_verification={}\n\
             draft_target_verification=decode-equivalent-v1\n",
            gguf_identity::SCHEME,
            draft.fingerprint,
            draft.max_draft_tokens,
            draft.min_draft_tokens,
            draft.initial_draft_tokens,
            draft.rolling_window,
            max_digits10(draft.target_acceptance),
            draft.adaptive,
            draft.batched_verification,
        ));
    }
    identity.into_bytes()
}

/// `QwenProcessIdentity`: component checkpoints of a server without a disk
/// cache, valid in this process only.
fn process_identity(runner: u64, speculative: bool, max_context: u32) -> Vec<u8> {
    format!(
        "schema=gufo-process-qwen-component-v2\nmodel_instance={runner}\n\
         draft_instance={}\ncontext_tokens={max_context}\n",
        if speculative { runner } else { 0 }
    )
    .into_bytes()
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
    /// `--sessions`: DFlash2 wide copies narrow until this many sessions fit.
    pub sessions: usize,
    /// `--mmproj`: the vision sidecar of the 27B; without it the canonical
    /// one next to the model serves images when present.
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

/// Whether the dense Qwen runner takes the model at `path`: a `qwen35`
/// artifact of a shape and formats the Rust kernels carry, with a pinned
/// template.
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
    architecture == Some(b"qwen35")
        && crate::engine::shape_supported(&config).is_ok()
        && crate::weights::formats_supported(&gguf, config.num_layers)
        && ChatTemplate::validate_gguf(&gguf, crate::config::is_qwen38_artifact(&gguf)).is_ok()
}

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

/// The runner: the host's runner over the engine.
pub type QwenRunner = EngineRunner<QwenEngine>;
/// A runner state: the engine's sequence in its cache slot.
pub type QwenState = EngineSlot<QwenEngine>;
/// The component-cache adapter the engine's inventory gives.
pub type QwenAdapter = InventoryAdapter<QwenEngine>;

/// What runs under the model lock: the target and the shared draft.
pub(crate) struct Exec {
    pub(crate) model: Model,
    pub(crate) draft: Option<DraftExec>,
}

/// The draft scratch and the stream it and every draft session live on,
/// apart from the target's: a proposal overlaps the target's replay.
pub(crate) struct DraftExec {
    pub(crate) stream: Stream,
    pub(crate) scratch: DraftScratch,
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

/// A copy width's session fit, and whether it shares from `full_sessions`
/// alone: `full_sessions * session_bytes - sessions * fixed >= demand`,
/// without dipping into the remainder beyond them (`VerifierRowFit`, Gufo
/// #2114).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VerifierRowFit {
    fit: gufo_mem::SessionFit,
    from_held: bool,
}

/// [`gufo_mem::fit_sessions`] of one copy width (`FitVerifierRowWidth`).
fn fit_verifier_row_width(
    sessions: usize,
    session_bytes: usize,
    demand_bytes: usize,
    capacity: usize,
) -> VerifierRowFit {
    let fit = gufo_mem::fit_sessions(sessions, session_bytes, demand_bytes, capacity);
    let mut from_held = false;
    if fit.kind == gufo_mem::FitKind::Shared {
        let demand = demand_bytes.min(session_bytes);
        let fixed = session_bytes - demand;
        let held = fit.full_sessions * session_bytes;
        let fixed_all = sessions * fixed;
        from_held = held >= fixed_all && held - fixed_all >= demand;
    }
    VerifierRowFit { fit, from_held }
}

/// The widest halving width from `widest` down to `min_rows` that fits
/// every session at full context, else the widest width that shares from
/// `full_sessions` alone (`from_held`), else the widest width that shares
/// one full context by dipping into the remainder; `None` when every width
/// is refused (`SelectVerifierRows`, Gufo #2114).
fn select_verifier_rows(
    widest: u32,
    min_rows: u32,
    fit: impl Fn(u32) -> VerifierRowFit,
) -> Option<u32> {
    let (mut shared_held, mut shared_fallback) = (None, None);
    let mut rows = widest;
    while rows >= min_rows && rows > 0 {
        let result = fit(rows);
        match result.fit.kind {
            gufo_mem::FitKind::Fits => return Some(rows),
            gufo_mem::FitKind::Shared if result.from_held => {
                shared_held.get_or_insert(rows);
            }
            gufo_mem::FitKind::Shared => {
                shared_fallback.get_or_insert(rows);
            }
            gufo_mem::FitKind::Refused => {}
        }
        rows /= 2;
    }
    shared_held.or(shared_fallback)
}

/// The widest copy the configured sessions fit (`LimitCopyRows` in
/// `CreateQwenTextRunner`, `FitVerifierRows`): from
/// [`MAX_WIDE_VERIFY_ROWS`] it halves down to an ordinary verification's
/// rows until `sessions` states of `state_bytes` and `scratch_bytes`, the
/// larger ring added, fit the free device memory at full context. When no
/// width does, the sessions share their K/V ([`gufo_mem::fit_sessions`]):
/// the widest width that shares from the sessions that fit at full context
/// alone, else the widest that shares one full context; an ordinary
/// verification's rows when every width is refused. Without a free figure
/// the width stays.
fn copy_rows_for(
    config: &ModelConfig,
    sessions: usize,
    state_bytes: usize,
    scratch_bytes: usize,
    demand_bytes: usize,
    free: Option<usize>,
) -> u32 {
    let widest = MAX_WIDE_VERIFY_ROWS as u32;
    let Some(free) = free else {
        return widest;
    };
    select_verifier_rows(widest, SSM_REPLAY_CAPACITY as u32, |rows| {
        fit_verifier_row_width(
            sessions,
            state_bytes + scratch_bytes + wide_copy_bytes(config, rows),
            demand_bytes,
            free,
        )
    })
    .unwrap_or(SSM_REPLAY_CAPACITY as u32)
}

/// The draft side of a DFlash2 runner. The model is immutable after load,
/// so captures read it without the lock.
pub(crate) struct DFlash {
    pub(crate) model: DFlashModel,
    /// The draft's configuration before the copy width
    /// ([`DFlash::config`] applies it).
    config: DraftConfig,
    pub(crate) min_draft_tokens: u32,
    pub(crate) max_draft_tokens: u32,
    history_capacity: u32,
    /// Rows a lookup copy of a request decoding alone may verify
    /// (`copy_rows_`, [`DraftConfig::max_copy_rows`]); the ring it needs is
    /// part of the resource claim. Fit at load and again after adapter
    /// registrations, before any state exists (`FinalizeRegistration`).
    copy_rows: AtomicU32,
}

impl DFlash {
    /// Per-session scratch beyond the state: the draft table
    /// (`DraftTableBytes`) and the wider replay ring of wide copies
    /// (`ResourceClaim`).
    pub(crate) fn scratch_bytes(&self, config: &ModelConfig) -> usize {
        DraftSession::table_bytes(&self.model) + wide_copy_bytes(config, self.copy_rows())
    }

    pub(crate) fn copy_rows(&self) -> u32 {
        self.copy_rows.load(Ordering::Relaxed)
    }

    /// The draft's configuration at the fitted copy width.
    pub(crate) fn config(&self) -> DraftConfig {
        self.config.with_max_copy_rows(self.copy_rows())
    }

    /// Fits the copy width to `sessions` states of `state_bytes` in the
    /// device memory free now (`FitVerifierRows`).
    pub(crate) fn fit_copy_rows(
        &self,
        config: &ModelConfig,
        sessions: usize,
        state_bytes: usize,
        demand_mapped_bytes: usize,
    ) {
        let free = gufo_hip::device_memory().ok().map(|(free, _)| free);
        let rows = copy_rows_for(
            config,
            sessions.max(1),
            state_bytes,
            DraftSession::table_bytes(&self.model),
            demand_mapped_bytes,
            free,
        );
        self.copy_rows.store(rows, Ordering::Relaxed);
    }
}

/// The target, draft and draft scratch of a speculative step.
pub(crate) fn spec_parts<'a>(
    dflash: Option<&'a DFlash>,
    exec: &'a mut Exec,
) -> Result<SpecExec<'a>> {
    let Exec { model, draft } = exec;
    match (dflash, draft.as_mut()) {
        (Some(dflash), Some(draft)) => Ok(SpecExec {
            model,
            draft_model: &dflash.model,
            draft_scratch: &mut draft.scratch,
            draft_stream: &draft.stream,
        }),
        _ => Err(Error::logic("Qwen state has no speculative verifier")),
    }
}

/// The provider's factory (`CreateQwenTextRunner`): loads the target, the
/// DFlash2 draft and the 27B's vision sidecar and, for the disk cache,
/// fingerprints the artifacts.
pub fn load(options: &RunnerOptions) -> Result<QwenRunner> {
    if let Some(dflash) = &options.dflash {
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
    }
    let model = Model::load(&options.model_path, options.max_context).map_err(engine)?;
    let config = model.config().clone();
    let vision = if config.hidden_size == 5120 {
        let sidecar = options.vision_model_path.clone().unwrap_or_default();
        Encoder::open(&options.model_path, &sidecar, 5120)?
    } else if options.vision_model_path.is_some() {
        return Err(Error::invalid("image input supports Qwen3.8-27B and Flash-Next"));
    } else {
        None
    };
    let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
    let mut component_identity =
        process_identity(id, options.dflash.is_some(), options.max_context);
    if options.persistence {
        let fingerprint = gguf_identity::identity_hex(std::slice::from_ref(&options.model_path))
            .map_err(|e| Error::runtime(format!("Failed to fingerprint Qwen GGUF: {e}")))?;
        let draft_fingerprint = match &options.dflash {
            Some(dflash) => Some(
                gguf_identity::identity_hex(std::slice::from_ref(&dflash.model_path)).map_err(
                    |e| Error::runtime(format!("Failed to fingerprint DFlash GGUF: {e}")),
                )?,
            ),
            None => None,
        };
        let draft = draft_fingerprint
            .as_deref()
            .zip(options.dflash.as_ref())
            .map(|(fingerprint, dflash)| DraftIdentity::serving(fingerprint, dflash));
        component_identity =
            compatibility_identity(&fingerprint, options.max_context, draft.as_ref());
    }
    let (dflash, draft) = match &options.dflash {
        Some(dflash) => {
            let draft_model =
                DFlashModel::load(model.stream(), &dflash.model_path, model.weights())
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
            let history_capacity = options.max_context.min(draft_model.config.sliding_window);
            let max_draft_tokens = dflash.max_draft_tokens.max(1);
            (
                Some(DFlash {
                    model: draft_model,
                    config: draft_config,
                    min_draft_tokens: dflash.min_draft_tokens.clamp(1, max_draft_tokens),
                    max_draft_tokens,
                    history_capacity,
                    copy_rows: AtomicU32::new(MAX_WIDE_VERIFY_ROWS as u32),
                }),
                Some(DraftExec { stream, scratch }),
            )
        }
        None => (None, None),
    };
    let tokenizer = model.weights().tokenizer.clone();
    // The declared K/V (`KvBytes`), whole: what a session holds at full
    // context, mapped as its rows are written.
    let kv = crate::arena::kv_bytes(&config, options.max_context).map_err(Error::runtime)?;
    let ssm = config.ssm_layer_count() as usize;
    let recurrent = ssm * config.ssm_qkv_size() as usize * config.ssm_conv_kernel as usize * 4
        + ssm
            * config.ssm_time_step_rank as usize
            * config.ssm_state_size as usize
            * config.ssm_value_size() as usize
            * 4;
    let state_bytes = kv
        // Both buffers of the rollback pair: the second is
        // `RecurrentStateBytes` in `ResourceClaim`.
        + 2 * recurrent
        + config.vocab_size as usize * 4
        + crate::MAX_TARGET_TAPS * config.hidden_size as usize * 4
        // The draft's window rings (`QwenDFlashGpuExecutor::EstimateMemoryUsage`).
        + dflash.as_ref().map_or(0, |d| {
            2 * d.model.config.num_layers as usize
                * d.history_capacity as usize
                * d.model.config.kv_size()
                * 4
        });
    // Sessions take K/V pages only as they write rows: the part of a
    // session the host may share when not all fit at full context.
    let demand_mapped_bytes = if gufo_hip::vmm::demand_mapped() { kv } else { 0 };
    // Each session's wide copies need a larger SSM replay ring. Narrow the
    // width until the configured sessions fit, rather than refusing a
    // session count the ordinary verification width fits.
    if let Some(d) = dflash.as_ref() {
        d.fit_copy_rows(&config, options.sessions, state_bytes, demand_mapped_bytes);
    }
    let state_abi =
        format!("{}-component-v2", if dflash.is_some() { DFLASH_STATE_ABI } else { STATE_ABI });
    // `--draft-tokens` as configured, before the draft's block clamp
    // (`QwenDFlashGpuDraftConfig::max_draft_tokens`).
    let max_draft_tokens = dflash.as_ref().map_or(0, |d| d.max_draft_tokens);
    let core = Core {
        max_prompt_batch: model.max_prompt_batch() as usize,
        exec: Mutex::new(Exec { model, draft }),
        dflash,
        stops: tokenizer.stop_tokens(),
        config,
        max_context: options.max_context,
        state_bytes,
        demand_mapped_bytes,
        vision,
    };
    let engine = QwenEngine::new(core, tokenizer, state_abi, component_identity, max_draft_tokens)?;
    Ok(EngineRunner::new(engine))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Qwen3.8 27B shapes.
    fn config() -> ModelConfig {
        ModelConfig {
            architecture: "qwen35".into(),
            model_name: String::new(),
            num_layers: 64,
            hidden_size: 5120,
            intermediate_size: 17408,
            num_attention_heads: 24,
            num_key_value_heads: 4,
            head_dim: 256,
            vocab_size: 248_320,
            context_length: 262_144,
            full_attention_interval: 4,
            mtp_num_layers: 0,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 48,
            ssm_inner_size: 6144,
            rotary_dim: 64,
            rope_theta: 1e7,
        }
    }
    /// A wide copy claims only the slots its ring adds (about 91 MiB per
    /// 27B session at 64 rows), and the copy width narrows by halves until
    /// the sessions fit, never below an ordinary verification's rows;
    /// without a free figure it stays.
    #[test]
    fn copy_rows_narrow_until_sessions_fit() {
        let config = config();
        assert_eq!(wide_copy_bytes(&config, SSM_REPLAY_CAPACITY as u32), 0);
        assert_eq!(wide_copy_bytes(&config, 9), wide_copy_bytes(&config, 16));
        let wide = wide_copy_bytes(&config, 64);
        assert_eq!(wide, 48 * 48 * (10240 + 96) * 4);
        assert!(wide > wide_copy_bytes(&config, 32));
        assert_eq!(copy_rows_for(&config, 4, 1000, 24, 0, None), 64);
        assert_eq!(copy_rows_for(&config, 4, 1000, 24, 0, Some(4 * (1024 + wide))), 64);
        assert_eq!(copy_rows_for(&config, 4, 1000, 24, 0, Some(4 * (1024 + wide) - 1)), 32);
        assert_eq!(copy_rows_for(&config, 4, 1000, 24, 0, Some(0)), SSM_REPLAY_CAPACITY as u32);
    }

    /// `continuation_identity_test.cpp`: the identities of a disk cache
    /// shared with C++, byte for byte (C++'s goldens in
    /// `tests/fixtures/continuation_identity`), for the production policy,
    /// the only one the engine runs: FP16 K/V and FP32 recurrent state.
    #[test]
    fn compatibility_identities_match_the_cpp_goldens() {
        let golden = |name: &str| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/continuation_identity")
                .join(format!("{name}.txt"));
            std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        };
        let check = |name: &str, identity: Vec<u8>| {
            assert!(
                identity == golden(name),
                "{name}: identity bytes differ:\n{}",
                String::from_utf8_lossy(&identity)
            );
        };
        let artifact = "a".repeat(64);
        let draft = "b".repeat(64);
        // C++'s default `SpeculativeOptions` under the adaptive policy.
        let options = |fingerprint| DraftIdentity {
            fingerprint,
            policy: DraftPolicy::Adaptive,
            max_draft_tokens: 4,
            min_draft_tokens: 1,
            initial_draft_tokens: 3,
            rolling_window: 16,
            target_acceptance: 0.70,
            adaptive: true,
            batched_verification: false,
        };
        check("storage-10-draft-0", compatibility_identity(&artifact, 4096, None));
        check(
            "storage-10-draft-1",
            compatibility_identity(&artifact, 4096, Some(&options(&draft))),
        );
        check("context", compatibility_identity(&artifact, 131_072, Some(&options(&draft))));
        check("artifact", compatibility_identity(&draft, 4096, Some(&options(&artifact))));
        for variant in 0..10 {
            let mut o = options(&draft);
            match variant {
                0 => o.policy = DraftPolicy::Fixed,
                1 => o.max_draft_tokens = 7,
                2 => o.min_draft_tokens = 2,
                3 => o.initial_draft_tokens = 2,
                4 => o.rolling_window = 32,
                5 => o.target_acceptance = 0.812_345_7,
                6 => o.adaptive = false,
                7 => o.batched_verification = true,
                // Retained frontier logits (8) and the unfused QK norm (9)
                // do not enter the identity.
                _ => {}
            }
            check(&format!("option-{variant}"), compatibility_identity(&artifact, 4096, Some(&o)));
        }
        // The goldens of FP32 K/V or BF16 recurrent state, which the engine
        // does not run, differ in their storage lines.
        for storage in ["00", "01", "11"] {
            for spec in 0..2 {
                let text =
                    String::from_utf8(golden(&format!("storage-{storage}-draft-{spec}"))).unwrap();
                assert!(
                    text.contains("kv_storage=fp32\n") || text.contains("recurrent_storage=bf16\n")
                );
            }
        }
        // The serving runner's draft options.
        let serving = DFlashOptions {
            model_path: PathBuf::new(),
            max_draft_tokens: 7,
            min_draft_tokens: 1,
            policy: DraftPolicy::Adaptive,
        };
        let identity = compatibility_identity(
            &artifact,
            4096,
            Some(&DraftIdentity::serving(&draft, &serving)),
        );
        let text = String::from_utf8(identity).unwrap();
        for line in [
            "draft_initial_tokens=7\n",
            "draft_adaptive=false\n",
            "draft_batched_verification=true\n",
        ] {
            assert!(text.contains(line), "{line}");
        }
    }

    /// When no width fits every session at full context but the sessions
    /// may share their K/V, the widest width that allows sharing stays
    /// (`CreateQwenTextRunner`).
    #[test]
    fn copy_rows_keep_the_widest_width_that_shares() {
        let config = config();
        let wide = wide_copy_bytes(&config, 64);
        // Two sessions fit at full context at the widest width; four share.
        let free = Some(2 * (11 * wide + 24));
        assert_eq!(copy_rows_for(&config, 4, 10 * wide, 24, 9 * wide, free), 64);
        // Without demand-mapped K/V nothing is shared: the narrowest width.
        assert_eq!(copy_rows_for(&config, 4, 10 * wide, 24, 0, free), SSM_REPLAY_CAPACITY as u32);
    }

    /// The fit before Gufo #2114, which refused a shared fit that dips into
    /// the remainder beyond the sessions that fit at full context.
    fn previous_fit_kind(
        sessions: usize,
        session_bytes: usize,
        demand_bytes: usize,
        capacity: usize,
    ) -> gufo_mem::FitKind {
        use gufo_mem::FitKind;
        if session_bytes == 0 || sessions == 0 {
            return FitKind::Fits;
        }
        let full = capacity / session_bytes;
        if sessions <= full {
            return FitKind::Fits;
        }
        let demand = demand_bytes.min(session_bytes);
        let fixed = session_bytes - demand;
        if demand == 0 || full == 0 || (fixed != 0 && sessions > capacity / fixed) {
            return FitKind::Refused;
        }
        let held = full * session_bytes;
        let fixed_all = sessions * fixed;
        if held < fixed_all || held - fixed_all < demand {
            return FitKind::Refused;
        }
        FitKind::Shared
    }

    /// A width that shares one full context only by dipping into the
    /// remainder loses to a narrower one that shares from the sessions at
    /// full context, and everything the previous fit admitted keeps its
    /// width (`TestSelectVerifierRows`, Gufo #2114).
    #[test]
    fn verifier_rows_prefer_sharing_from_full_sessions() {
        use gufo_mem::{FitKind, SessionFit};
        const MIB: usize = 1 << 20;
        const GIB: usize = 1 << 30;
        const WIDEST: u32 = 64;
        const MIN_ROWS: u32 = 16;
        const BASE_STATE: usize = 10 * GIB;
        const DEMAND: usize = 8 * GIB;
        // A representative per-session replay ring above 16 rows.
        let extra_replay =
            |rows: u32| if rows > MIN_ROWS { (rows - MIN_ROWS) as usize * 2 * MIB } else { 0 };
        let fit_at = |sessions: usize, capacity: usize| {
            select_verifier_rows(WIDEST, MIN_ROWS, |rows| {
                fit_verifier_row_width(sessions, BASE_STATE + extra_replay(rows), DEMAND, capacity)
            })
        };

        // A full fit takes the widest fitting width.
        assert_eq!(fit_at(2, 2 * (BASE_STATE + extra_replay(64))), Some(64));
        assert_eq!(fit_at(2, 2 * (BASE_STATE + extra_replay(32))), Some(32));
        // Four sessions: two fit at full context at 32 rows (from_held), only
        // one at 64 rows; narrow to 32, not to 16.
        assert_eq!(fit_at(4, 2 * (BASE_STATE + extra_replay(32)) + MIB), Some(32));
        // When only 16 rows shares from the full sessions, narrow to 16.
        assert_eq!(fit_at(4, 2 * BASE_STATE + MIB), Some(MIN_ROWS));
        // When the widest width already shares from the full sessions, keep it.
        let keep = select_verifier_rows(WIDEST, MIN_ROWS, |rows| {
            fit_verifier_row_width(
                4,
                8 * GIB + 512 * MIB + extra_replay(rows),
                DEMAND,
                25 * GIB + 512 * MIB + MIB,
            )
        });
        assert_eq!(keep, Some(64));
        // Two sessions sharing one full context at every width keep 64.
        assert_eq!(fit_at(2, 14 * GIB), Some(64));
        // Below all fixed state plus one full context, every width refuses.
        assert_eq!(fit_at(2, 11 * GIB), None);

        // Refused, then shared, then fitting: the fitting width.
        let kind = |kind| VerifierRowFit {
            fit: SessionFit { kind, ..SessionFit::default() },
            from_held: false,
        };
        assert_eq!(
            select_verifier_rows(WIDEST, MIN_ROWS, |rows| match rows {
                64 => kind(FitKind::Refused),
                32 => VerifierRowFit {
                    fit: SessionFit { kind: FitKind::Shared, full_sessions: 1, cap_bytes: DEMAND },
                    from_held: false,
                },
                _ => kind(FitKind::Fits),
            }),
            Some(16)
        );
        // Termination: min_rows 0, widest 0 and widest below min_rows.
        assert_eq!(
            select_verifier_rows(8, 0, |rows| kind(if rows == 1 {
                FitKind::Fits
            } else {
                FitKind::Refused
            })),
            Some(1)
        );
        assert_eq!(select_verifier_rows(8, 0, |_| kind(FitKind::Refused)), None);
        assert_eq!(select_verifier_rows(0, 16, |_| kind(FitKind::Fits)), None);
        assert_eq!(select_verifier_rows(8, 16, |_| kind(FitKind::Fits)), None);

        // Exhaustively against the previous fit on small geometries.
        for sessions in [1usize, 2, 3, 4, 6] {
            for demand in [0usize, 4, 8, 12] {
                for fixed in [0usize, 1, 2, 4] {
                    let base = demand + fixed;
                    if base == 0 {
                        continue;
                    }
                    let extra = |rows: u32| match rows {
                        64 => 3,
                        32 => 1,
                        _ => 0,
                    };
                    for capacity in 0..=sessions * (base + 3) + 4 {
                        let (mut previous_fits, mut previous_shared, mut new_shared) =
                            (None, None, None);
                        let mut rows = 64u32;
                        while rows >= 16 {
                            let bytes = base + extra(rows);
                            match previous_fit_kind(sessions, bytes, demand, capacity) {
                                FitKind::Fits => {
                                    previous_fits.get_or_insert(rows);
                                }
                                FitKind::Shared => {
                                    previous_shared.get_or_insert(rows);
                                }
                                FitKind::Refused => {}
                            }
                            if gufo_mem::fit_sessions(sessions, bytes, demand, capacity).kind
                                == FitKind::Shared
                            {
                                new_shared.get_or_insert(rows);
                            }
                            rows /= 2;
                        }
                        let actual = select_verifier_rows(64, 16, |rows| {
                            fit_verifier_row_width(sessions, base + extra(rows), demand, capacity)
                        });
                        let expected = previous_fits.or(previous_shared).or(new_shared);
                        assert_eq!(
                            actual, expected,
                            "sessions={sessions} demand={demand} fixed={fixed} capacity={capacity}"
                        );
                    }
                }
            }
        }
    }
}
