//! The component-cache adapter of the Flash-Next runner (Gufo v0.34.0
//! `src/models/qwen38_flash_next/continuation_{layout,adapter,identity}`).
//!
//! A checkpoint is: the prompt tokens as append rows, the frontier logits, a
//! 160-byte metadata block, every linear layer's convolution history and
//! recurrent state, every attention layer's K, V and pooled indexer rows
//! (append rows, 256 per chunk) and the raw indexer rows past its last
//! complete block, the PLE history, and with MTP the draft block's K, V,
//! pooled and raw rows, its residual and the kept trunk rows. Component
//! order, sizes, byte layouts and the compatibility identity are C++'s, so
//! Rust and C++ share a disk cache directory.
//!
//! The adapter's slot is the runner's [`FlashNextState`]. Rows a checkpoint
//! borrows stay in the session until the slot's guard preserves them: the
//! runner guards the rows a step may write before it runs (C++ calls the
//! guard at each write; here the step's lowest written rows are known before
//! it starts), and restores, resets and drops guard every row.
//!
//! A slot the cache reads or loads is idle and its runner calls end
//! synchronized, so its transfers are settled copies on the cache's stream,
//! as C++ copies on independent streams; pending transfers keep the slot
//! from executing. Two kinds order on the model's stream instead, under the
//! model lock: keys converted to the native rotation (a kernel on that
//! stream writes them) and rows lent by another slot. The runner never
//! guards while it holds the model lock.

use std::cell::Cell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::{
    Adapter, BackingClass, Capabilities, CaptureScope, Completion, CompletionSignal,
    ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Error as CacheError,
    Identity, Region, RestoreSource, RestoredRows, Result as CacheResult, Rows, SlotGuard,
    Stream as CacheStream, TransferResult,
};
use gufo_hip::cache_backing::{DeviceRows, Settled, TransferStream, device_rows_address};
use gufo_hip::vmm;
use gufo_hip::{DeviceSlice, DeviceSliceMut, F16};
use gufo_mem::{PAGE_BYTES, RestorePlan};

use crate::checkpoint::PrefillCheckpoint;
use crate::config::Config;
use crate::engine::{Frontier, Model, SNAPSHOT_PAYLOAD_VERSION};
use crate::executor::SessionMode;
use crate::lookup::LookupState;
use crate::ngram::NgramHistory;
use crate::policy::LengthState;
use crate::runner::FlashNextState;
use crate::state;

/// `kContinuationMetadataBytes`.
pub const METADATA_BYTES: usize = 160;
/// The metadata's `version`.
const METADATA_VERSION: u32 = 2;
/// The image identity a metadata block carries.
const IMAGE_BYTES: usize = 32;
/// Rows per append-row chunk.
const ROWS_PER_CHUNK: Rows = 256;

/// What a component holds (`ContinuationPart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Tokens,
    Logits,
    Metadata,
    Convolution,
    Recurrent,
    PleHistory,
    Key,
    Value,
    PooledKeys,
    RawKeys,
    DraftKey,
    DraftValue,
    DraftPooledKeys,
    DraftRawKeys,
    DraftResidual,
    KeptHidden,
}

impl Part {
    fn draft(self) -> bool {
        matches!(
            self,
            Part::DraftKey
                | Part::DraftValue
                | Part::DraftPooledKeys
                | Part::DraftRawKeys
                | Part::DraftResidual
        )
    }

    /// Rows per pooled indexer block rather than per token.
    fn pool(self) -> bool {
        matches!(self, Part::PooledKeys | Part::DraftPooledKeys)
    }

    /// Keys a dynamic YaRN factor rotates.
    fn rotated_keys(self) -> bool {
        matches!(
            self,
            Part::Key | Part::PooledKeys | Part::DraftKey | Part::DraftPooledKeys
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub descriptor: ComponentDescriptor,
    pub part: Part,
    pub layer: u32,
}

/// The components of a session (`ContinuationLayout`). IDs name this
/// representation, never an allocation or a serving slot.
#[derive(Debug, Clone)]
pub struct Layout {
    context: u32,
    ratio: u32,
    raw_capacity: u32,
    mtp: bool,
    components: Vec<Component>,
}

impl Layout {
    /// `kept_rows`: the trunk rows the draft block keeps (MTP only).
    pub fn new(c: &Config, mtp: bool, context: u32, kept_rows: u32) -> Result<Self, String> {
        if context == 0
            || context > c.max_context_length()
            || c.compress_ratio == 0
            || c.full_attention_interval == 0
            || c.num_layers == 0
            || c.attention_kv_dim() == 0
            || c.indexer_head_dim == 0
            || c.indexer_top_k == 0
            || c.ssm_conv_kernel == 0
            || c.ssm_head_dim == 0
            || c.ssm_num_v_heads == 0
            || c.hc_dim() == 0
            || c.vocab_size == 0
            || (mtp && kept_rows == 0)
        {
            return Err("invalid Flash-Next continuation geometry".into());
        }
        let ratio = c.compress_ratio;
        let raw_capacity = context.min(c.indexer_top_k.max(ratio - 1));
        let mut components = Vec::new();
        let mut add = |part: Part, row: usize, state: usize, layer: u32| {
            let id = components.len() as u32 + 1;
            let descriptor = if row != 0 {
                ComponentDescriptor::append(id, 1, row, ROWS_PER_CHUNK)
            } else {
                ComponentDescriptor::private(id, 1, state)
            };
            components.push(Component {
                descriptor,
                part,
                layer,
            });
        };
        let kv_row = c.attention_kv_dim() as usize * 2;
        let pool_row = c.indexer_head_dim as usize * 2;
        let raw = raw_capacity as usize * c.indexer_head_dim as usize * 4;
        add(Part::Tokens, 4, 0, 0);
        add(Part::Logits, 0, c.vocab_size as usize * 4, 0);
        add(Part::Metadata, 0, METADATA_BYTES, 0);
        for layer in 0..c.num_layers {
            if c.is_linear_layer(layer) {
                add(
                    Part::Convolution,
                    0,
                    (c.ssm_conv_kernel - 1) as usize * c.ssm_conv_channels() as usize * 4,
                    layer,
                );
                add(
                    Part::Recurrent,
                    0,
                    c.ssm_num_v_heads as usize * (c.ssm_head_dim as usize).pow(2) * 4,
                    layer,
                );
            } else {
                add(Part::Key, kv_row, 0, layer);
                add(Part::Value, kv_row, 0, layer);
                add(Part::PooledKeys, pool_row, 0, layer);
                add(Part::RawKeys, 0, raw, layer);
            }
        }
        if c.ple_layer.is_some() {
            add(
                Part::PleHistory,
                0,
                c.ple_conv_history() as usize * c.hc_dim() as usize * 4,
                0,
            );
        }
        if mtp {
            add(Part::DraftKey, kv_row, 0, 0);
            add(Part::DraftValue, kv_row, 0, 0);
            add(Part::DraftPooledKeys, pool_row, 0, 0);
            add(Part::DraftRawKeys, 0, raw, 0);
            add(Part::DraftResidual, 0, c.hc_dim() as usize * 4, 0);
            add(
                Part::KeptHidden,
                0,
                kept_rows as usize * c.hc_dim() as usize * 4,
                0,
            );
        }
        Ok(Self {
            context,
            ratio,
            raw_capacity,
            mtp,
            components,
        })
    }

    pub fn components(&self) -> &[Component] {
        &self.components
    }

    pub fn context(&self) -> u32 {
        self.context
    }

    /// Raw indexer rows a frontier keeps past its last complete block at
    /// most.
    pub fn raw_capacity(&self) -> u32 {
        self.raw_capacity
    }

    /// The component positions of a frontier of `target` trunk and `draft`
    /// draft rows with `blocks` and `draft_blocks` complete pooled blocks.
    /// Private state, the lagging draft's residual and raw rows included,
    /// belongs to the target checkpoint.
    pub fn positions(
        &self,
        target: u32,
        draft: u32,
        blocks: u32,
        draft_blocks: u32,
    ) -> Result<Vec<ComponentPosition>, String> {
        if target > self.context
            || draft > target
            || blocks > target / self.ratio
            || draft_blocks > draft / self.ratio
            || target - blocks * self.ratio > self.raw_capacity
            || draft - draft_blocks * self.ratio > self.raw_capacity
            || (!self.mtp && (draft != 0 || draft_blocks != 0))
        {
            return Err("invalid Flash-Next continuation frontier".into());
        }
        Ok(self
            .components
            .iter()
            .map(|c| {
                let rows = if c.descriptor.kind == ComponentKind::PrivateState {
                    target
                } else if c.part.pool() {
                    if c.part.draft() { draft_blocks } else { blocks }
                } else if c.part.draft() {
                    draft
                } else {
                    target
                };
                ComponentPosition {
                    id: c.descriptor.id,
                    valid_rows: Rows::from(rows),
                }
            })
            .collect())
    }

    /// Bytes of all private components.
    pub fn private_bytes(&self) -> usize {
        self.components
            .iter()
            .map(|c| c.descriptor.state_bytes)
            .sum()
    }

    /// Row bytes at a frontier: completed pools count one indexer row per
    /// block, not per token.
    pub fn row_bytes(
        &self,
        target: u32,
        draft: u32,
        blocks: u32,
        draft_blocks: u32,
    ) -> Result<usize, String> {
        let positions = self.positions(target, draft, blocks, draft_blocks)?;
        Ok(self
            .components
            .iter()
            .zip(&positions)
            .map(|(c, p)| c.descriptor.row_bytes * p.valid_rows as usize)
            .sum())
    }

    /// One class of 64 KiB pages over 90% of the RAM budget beyond 4 MiB:
    /// private frontiers, rows and tails share them, and contiguous page
    /// groups keep one payload owner (`BackingPlan`).
    pub fn backing_plan(&self, ram: usize, concurrency: u32) -> Result<Vec<BackingClass>, String> {
        const PAGE: usize = 65536;
        const PER_BLOCK: usize = 1024;
        const HEADER: usize = 4096;
        if !(1..=8).contains(&concurrency) {
            return Err("invalid continuation backing concurrency".into());
        }
        let budget = if ram > 4 << 20 {
            (ram - (4 << 20)) / 10 * 9
        } else {
            0
        };
        if budget <= HEADER {
            return Ok(Vec::new());
        }
        let blocks = (budget - HEADER) / (PAGE + PER_BLOCK);
        if blocks == 0 {
            return Ok(Vec::new());
        }
        Ok(vec![BackingClass {
            block_bytes: PAGE,
            blocks,
            metadata_bytes: HEADER + blocks * PER_BLOCK,
        }])
    }
}

/// The runner's state ABI (`kQwenFlashNextStateAbi`).
pub const STATE_ABI: &str = "qwen38-flash-next-rocm-session-v1";

/// A lowercase SHA-256 hex digest (`IsSha256Hex`).
fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// `QwenFlashNextCompatibilityIdentity`: what a persisted continuation
/// depends on, byte for byte as the C++ runner writes it. The fingerprints
/// are the artifacts' GGUF identities (`mtp_fingerprint` only with MTP).
pub fn compatibility_identity(
    artifact_fingerprint: &str,
    mtp_fingerprint: &str,
    has_mtp: bool,
    max_context: u32,
    max_draft_tokens: u32,
    decode_concurrency: u32,
    position_policy: &str,
) -> Result<Identity, String> {
    if !is_sha256_hex(artifact_fingerprint) {
        return Err("Qwen3.8-Flash-Next disk cache requires an artifact fingerprint".into());
    }
    if has_mtp && !is_sha256_hex(mtp_fingerprint) {
        return Err(
            "Qwen3.8-Flash-Next MTP disk cache requires a draft artifact fingerprint".into(),
        );
    }
    let scheme = gufo_core::gguf_identity::SCHEME;
    let template = gufo_qwen::chat_template::OFFICIAL_TEMPLATE_SHA256;
    let mut identity = format!(
        "schema=gufo-text-continuation-v2\n\
         model_kind=qwen38-flash-next\n\
         artifact_id={scheme}:{artifact_fingerprint}\n\
         tokenizer=embedded-in-artifact\n\
         chat_template=qwen38-reasoning-compiled-v3\n\
         chat_template_reference_sha256={template}\n\
         state_abi={STATE_ABI}\n\
         payload_layout=qfn-rocm-session-snapshot-v{SNAPSHOT_PAYLOAD_VERSION}\n\
         context_tokens={max_context}\n\
         position_policy={position_policy}\n\
         adapters=none\n"
    );
    if has_mtp {
        identity.push_str(&format!(
            "draft_backend=qfn-mtp-v1\n\
             draft_artifact_id={scheme}:{mtp_fingerprint}\n\
             draft_max_tokens={max_draft_tokens}\n\
             draft_cost_concurrency={decode_concurrency}\n"
        ));
    }
    Ok(identity.into_bytes())
}

/// `QwenFlashNextProcessIdentity`: an identity that holds for this process's
/// model only, for a cache without a disk tier.
pub fn process_identity(
    runner: u64,
    max_context: u32,
    use_mtp: bool,
    max_draft_tokens: u32,
    decode_concurrency: u32,
) -> Identity {
    format!(
        "schema=gufo-process-text-continuation-v1\n\
         model_instance={runner}\n\
         context_tokens={max_context}\n\
         mtp={}\n\
         draft_max_tokens={max_draft_tokens}\n\
         draft_cost_concurrency={decode_concurrency}\n",
        u8::from(use_mtp)
    )
    .into_bytes()
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

/// The metadata block (`Metadata`, C++'s struct bytes): eight words, the
/// n-gram window, the length policy, the prompt-lookup state and the image
/// identity, zero padded.
const NGRAM_AT: usize = 32;
const POLICY_AT: usize = NGRAM_AT + 8;
const LOOKUP_AT: usize = POLICY_AT + LengthState::BYTES;
const IMAGE_AT: usize = LOOKUP_AT + LookupState::BYTES;
const _: () = assert!(IMAGE_AT + IMAGE_BYTES <= METADATA_BYTES);

pub(crate) fn encode_metadata(f: &Frontier, image: &[u8]) -> Result<[u8; METADATA_BYTES], String> {
    if !image.is_empty() && image.len() != IMAGE_BYTES {
        return Err("invalid Flash-Next image identity".into());
    }
    let mut bytes = [0; METADATA_BYTES];
    for (i, value) in [
        METADATA_VERSION,
        f.target,
        f.draft,
        f.blocks,
        f.draft_blocks,
        f.hidden_base,
        u32::from(f.residual_valid),
        image.len() as u32,
    ]
    .into_iter()
    .enumerate()
    {
        put_u32(&mut bytes, 4 * i, value);
    }
    for (i, &token) in f.ngram.prev.iter().enumerate() {
        put_u32(&mut bytes, NGRAM_AT + 4 * i, token as u32);
    }
    f.policy
        .write(&mut bytes[POLICY_AT..POLICY_AT + LengthState::BYTES]);
    f.lookup
        .write(&mut bytes[LOOKUP_AT..LOOKUP_AT + LookupState::BYTES]);
    bytes[IMAGE_AT..IMAGE_AT + image.len()].copy_from_slice(image);
    Ok(bytes)
}

/// The frontier and image identity of a metadata block; `None` for a block
/// of another version or out-of-range flags.
pub(crate) fn decode_metadata(bytes: &[u8]) -> Option<(Frontier, Vec<u8>)> {
    if bytes.len() != METADATA_BYTES || get_u32(bytes, 0) != METADATA_VERSION {
        return None;
    }
    let (residual, image_bytes) = (get_u32(bytes, 24), get_u32(bytes, 28) as usize);
    if residual > 1 || (image_bytes != 0 && image_bytes != IMAGE_BYTES) {
        return None;
    }
    let mut ngram = NgramHistory::default();
    for (i, token) in ngram.prev.iter_mut().enumerate() {
        *token = get_u32(bytes, NGRAM_AT + 4 * i) as i32;
    }
    let frontier = Frontier {
        target: get_u32(bytes, 4),
        draft: get_u32(bytes, 8),
        blocks: get_u32(bytes, 12),
        draft_blocks: get_u32(bytes, 16),
        hidden_base: get_u32(bytes, 20),
        residual_valid: residual == 1,
        ngram,
        policy: LengthState::read(&bytes[POLICY_AT..POLICY_AT + LengthState::BYTES]),
        lookup: LookupState::read(&bytes[LOOKUP_AT..LOOKUP_AT + LookupState::BYTES]),
    };
    Some((frontier, bytes[IMAGE_AT..IMAGE_AT + image_bytes].to_vec()))
}

/// The lowest rows a step writes: trunk rows and pooled blocks, draft rows
/// and draft blocks (the `first` and `first_block` of C++'s `BeforeWrite`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WriteFloor {
    pub target: u32,
    pub blocks: u32,
    pub draft: u32,
    pub draft_blocks: u32,
}

impl WriteFloor {
    /// Every row: a reset, a restore or a release.
    pub const ALL: Self = Self {
        target: 0,
        blocks: 0,
        draft: 0,
        draft_blocks: 0,
    };

    /// The session's frontier: a step that only appends.
    pub fn frontier(native: &state::Session) -> Self {
        let (draft, draft_blocks) = native
            .mtp
            .as_ref()
            .map_or((0, 0), |m| (m.position, m.blocks));
        Self {
            target: native.position,
            blocks: native.blocks,
            draft,
            draft_blocks,
        }
    }
}

/// Outstanding transfers of a slot and whether a load failed
/// (`State::pending`, `State::failed`).
#[derive(Debug, Default)]
struct Tracking {
    pending: AtomicUsize,
    failed: AtomicBool,
}

/// One submitted transfer, shared by its completion and the slot, which
/// waits for it before a boundary's storage is reused and before the slot's
/// memory goes (`State::Job`).
struct Job {
    tracking: Arc<Tracking>,
    load: bool,
    state: Mutex<JobState>,
}

struct JobState {
    completion: Option<Completion>,
    result: Option<TransferResult>,
}

impl Job {
    fn lock(&self) -> MutexGuard<'_, JobState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn settled(&self) -> bool {
        self.lock().result.is_some()
    }

    fn ready(&self) -> bool {
        let state = self.lock();
        state.result.is_some() || state.completion.as_ref().is_some_and(Completion::ready)
    }

    fn wait(&self) -> TransferResult {
        let mut state = self.lock();
        if let Some(result) = state.result {
            return result;
        }
        let result = state
            .completion
            .take()
            .map_or(TransferResult::Failed, |mut c| c.wait());
        state.result = Some(result);
        if self.load && result == TransferResult::Failed {
            self.tracking.failed.store(true, Ordering::Release);
        }
        self.tracking.pending.fetch_sub(1, Ordering::AcqRel);
        result
    }
}

/// The completion the cache holds; dropping it settles the transfer, so a
/// discarded completion still releases the slot.
struct Signal(Arc<Job>);

impl CompletionSignal for Signal {
    fn ready(&self) -> bool {
        self.0.ready()
    }

    fn wait(&mut self) -> TransferResult {
        self.0.wait()
    }
}

impl Drop for Signal {
    fn drop(&mut self) {
        let _ = self.0.wait();
    }
}

/// A restore in progress (`State::{restoring, expected, coverage,
/// metadata}`); the logits wait for validation.
#[derive(Debug)]
struct Restore {
    expected: Vec<ComponentPosition>,
    coverage: Vec<Vec<(usize, usize)>>,
    metadata: Vec<u8>,
    logits: Vec<u8>,
}

/// The slot's guard, with the append components it covers.
#[derive(Clone)]
pub(crate) struct SlotGuardHandle {
    guard: SlotGuard<FlashNextState>,
    /// Append components: ID, draft, pooled.
    rows: Arc<[(ComponentId, bool, bool)]>,
    context: u32,
    /// Pooled blocks of a full context.
    blocks: u32,
}

/// The component side of a [`FlashNextState`].
#[derive(Default)]
pub(crate) struct ComponentSlot {
    guard: Option<SlotGuardHandle>,
    /// The model that resets the slot when the cache or the request
    /// invalidates it.
    model: Option<Arc<Mutex<Model>>>,
    tracking: Arc<Tracking>,
    jobs: Mutex<Vec<Arc<Job>>>,
    restore: Option<Restore>,
    /// A restore or an invalidation failed; cleared by invalidation.
    failed: bool,
    /// A guard copies rows out: they stay readable while the session's
    /// validity flag is cleared by a failed step.
    guarding: Cell<bool>,
    /// The boundary of the paused prefill step the cache captures (an index
    /// among the step's reached boundaries; `at_boundary`).
    boundary: Option<usize>,
    /// While a capture holds the slot ([`Adapter::begin_capture`]): the
    /// proof that the model stream finished the slot's work, which the rows
    /// it lends need.
    capture: Arc<Mutex<Option<Settled>>>,
}

/// Ends a capture's lending when the cache drops its scope.
struct CaptureEnd(Arc<Mutex<Option<Settled>>>);

impl Drop for CaptureEnd {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

impl std::fmt::Debug for ComponentSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ComponentSlot")
            .field("guarded", &self.guard.is_some())
            .field("restoring", &self.restore.is_some())
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl ComponentSlot {
    /// The cache owns this slot: the runner guards its writes.
    pub(crate) fn is_guarded(&self) -> bool {
        self.guard.is_some()
    }

    /// A transfer of the slot has not settled.
    pub(crate) fn pending(&self) -> bool {
        self.tracking.pending.load(Ordering::Acquire) != 0
    }

    /// The reached boundary captures read.
    pub(crate) fn boundary(&self) -> Option<usize> {
        self.boundary
    }

    /// Exposes reached boundary `index` of the paused step to captures, or
    /// ends the exposure after waiting for every transfer that reads it
    /// (`BoundaryScope`).
    pub(crate) fn set_boundary(&mut self, index: Option<usize>) {
        if index.is_none() {
            self.settle();
        }
        self.boundary = index;
    }

    fn failed(&self) -> bool {
        self.failed || self.tracking.failed.load(Ordering::Acquire)
    }

    /// Waits for every submitted transfer.
    pub(crate) fn settle(&self) {
        let jobs = std::mem::take(&mut *self.jobs.lock().unwrap_or_else(PoisonError::into_inner));
        for job in jobs {
            let _ = job.wait();
        }
    }
}

/// Keeps the slot readable for the guard while it copies rows out
/// (`CaptureDuringGuard`).
struct Guarding<'a> {
    flag: &'a Cell<bool>,
    previous: bool,
}

impl<'a> Guarding<'a> {
    fn new(flag: &'a Cell<bool>) -> Self {
        Self {
            previous: flag.replace(true),
            flag,
        }
    }
}

impl Drop for Guarding<'_> {
    fn drop(&mut self) {
        self.flag.set(self.previous);
    }
}

/// Guards the rows a step of `state` writes from `floor` on, before the step
/// runs (`BeforeWrite`); a state without a guard has nothing to preserve.
pub(crate) fn guard_writes(
    state: &FlashNextState,
    floor: WriteFloor,
) -> gufo_core::text::Result<()> {
    let slot = &state.component;
    let Some(handle) = slot.guard.clone() else {
        return Ok(());
    };
    if slot.restore.is_some() || slot.failed() || slot.pending() || slot.boundary.is_some() {
        return Err(gufo_core::text::Error::logic(
            "Flash-Next slot is not ready for mutation",
        ));
    }
    let _guarding = Guarding::new(&slot.guarding);
    for &(id, draft, pool) in handle.rows.iter() {
        let first = match (draft, pool) {
            (false, false) => floor.target,
            (false, true) => floor.blocks,
            (true, false) => floor.draft,
            (true, true) => floor.draft_blocks,
        };
        let end = if pool { handle.blocks } else { handle.context };
        if first < end {
            handle
                .guard
                .before_overwrite(state, id, Rows::from(first), Rows::from(end))?;
        }
    }
    Ok(())
}

/// Guards every row before a reset or restore replaces them (`GuardAll`).
pub(crate) fn guard_all(state: &FlashNextState) -> gufo_core::text::Result<()> {
    guard_writes(state, WriteFloor::ALL)
}

/// Preserves or retires every borrower before the rows go
/// (`BeforeRelease`); cannot refuse.
pub(crate) fn release_rows(state: &FlashNextState) {
    let Some(handle) = state.component.guard.clone() else {
        return;
    };
    let _guarding = Guarding::new(&state.component.guarding);
    for &(id, _, pool) in handle.rows.iter() {
        let end = if pool { handle.blocks } else { handle.context };
        handle.guard.before_release(state, id, 0, Rows::from(end));
    }
}

impl Drop for FlashNextState {
    fn drop(&mut self) {
        self.component.settle();
        release_rows(self);
    }
}

fn lock(model: &Mutex<Model>) -> MutexGuard<'_, Model> {
    model.lock().unwrap_or_else(PoisonError::into_inner)
}

fn hip(error: gufo_hip::HipError) -> CacheError {
    CacheError::Runtime(error.to_string())
}

fn runtime(error: String) -> CacheError {
    CacheError::Runtime(error)
}

fn transfer(stream: &mut dyn CacheStream) -> CacheResult<&mut TransferStream> {
    stream
        .downcast_mut::<TransferStream>()
        .ok_or(CacheError::InvalidArgument(
            "Flash-Next components need a HIP transfer stream",
        ))
}

/// Covered when the sorted ranges reach `end` without a gap (`Covered`).
fn covered(mut ranges: Vec<(usize, usize)>, end: usize) -> bool {
    ranges.sort_unstable();
    let mut frontier = 0;
    for (first, last) in ranges {
        if first > frontier {
            return false;
        }
        frontier = frontier.max(last);
    }
    frontier == end
}

/// The intersection of `[first, end)` with `[at, at + len)`.
fn overlap(first: usize, end: usize, at: usize, len: usize) -> Option<(usize, usize)> {
    let (a, b) = (first.max(at), end.min(at + len));
    (a < b).then_some((a, b))
}

/// Disjoint byte ranges of `buffer`, ascending, as separate slices.
fn split_ranges<'a>(
    mut buffer: DeviceSliceMut<'a, u8>,
    ranges: &[Range<usize>],
) -> Vec<DeviceSliceMut<'a, u8>> {
    let mut slices = Vec::with_capacity(ranges.len());
    let mut base = 0;
    for range in ranges {
        let (_, rest) = buffer.split_at(range.start - base);
        let (piece, rest) = rest.split_at(range.end - range.start);
        slices.push(piece);
        buffer = rest;
        base = range.end;
    }
    slices
}

/// Where a private component lives in a session.
#[derive(Debug, Clone, Copy)]
enum Buffer {
    Convolution(usize),
    Recurrent(usize),
    Ple,
    Residual,
    Hidden,
    Raw(usize),
    DraftRaw,
}

impl Buffer {
    /// The buffer a capture of `view` reads: an in-pass checkpoint's
    /// mutable state is in executor storage.
    fn of_view<'a>(self, view: &View<'a>, model: &'a Model) -> Option<DeviceSlice<'a, u8>> {
        let Some(checkpoint) = view.checkpoint else {
            return self.of(view.native);
        };
        let storage = model.checkpoint_storage(checkpoint.slot).ok()?;
        let f32s = match self {
            Buffer::Convolution(layer) => storage.linear(layer)?.0,
            Buffer::Recurrent(layer) => storage.linear(layer)?.1,
            Buffer::Ple => storage.ple()?,
            Buffer::Hidden => storage.hidden(),
            _ => return self.of(view.native),
        };
        f32s.cast::<u8>()
    }

    fn of<'a>(self, native: &'a state::Session) -> Option<DeviceSlice<'a, u8>> {
        let f32s = match self {
            Buffer::Convolution(layer) => native.linear.get(layer)?.as_ref()?.conv_state.as_slice(),
            Buffer::Recurrent(layer) => native.linear.get(layer)?.as_ref()?.state.as_slice(),
            Buffer::Ple => native.ple_history.as_ref()?.as_slice(),
            Buffer::Residual => native.mtp.as_ref()?.h.as_slice(),
            Buffer::Hidden => native.mtp.as_ref()?.target_hidden.as_slice(),
            Buffer::Raw(layer) => native.attention.get(layer)?.as_ref()?.index_k.as_slice(),
            Buffer::DraftRaw => native.mtp.as_ref()?.attention.index_k.as_slice(),
        };
        f32s.cast::<u8>()
    }

    fn of_mut<'a>(self, native: &'a mut state::Session) -> Option<DeviceSliceMut<'a, u8>> {
        let f32s = match self {
            Buffer::Convolution(layer) => native
                .linear
                .get_mut(layer)?
                .as_mut()?
                .conv_state
                .as_mut_slice(),
            Buffer::Recurrent(layer) => {
                native.linear.get_mut(layer)?.as_mut()?.state.as_mut_slice()
            }
            Buffer::Ple => native.ple_history.as_mut()?.as_mut_slice(),
            Buffer::Residual => native.mtp.as_mut()?.h.as_mut_slice(),
            Buffer::Hidden => native.mtp.as_mut()?.target_hidden.as_mut_slice(),
            Buffer::Raw(layer) => native
                .attention
                .get_mut(layer)?
                .as_mut()?
                .index_k
                .as_mut_slice(),
            Buffer::DraftRaw => native.mtp.as_mut()?.attention.index_k.as_mut_slice(),
        };
        f32s.cast::<u8>()
    }
}

/// A private component's bytes in a session (`Region`): device pieces, each
/// at a component offset; bytes no piece covers serialize as zeros.
struct Private {
    buffer: Buffer,
    /// Component offset and buffer byte range, ascending in the buffer.
    pieces: Vec<(usize, Range<usize>)>,
}

/// The frontier a capture reads (`CaptureState`): the live session, or an
/// in-pass checkpoint a paused prefill step reached, whose private state is
/// in executor storage and whose rows stay in the live session, which the
/// rest of the pass only appends to.
struct View<'a> {
    native: &'a state::Session,
    checkpoint: Option<&'a PrefillCheckpoint>,
    /// Kept trunk rows below the frontier.
    hidden_rows: u32,
}

impl View<'_> {
    fn floor(&self) -> WriteFloor {
        match self.checkpoint {
            None => WriteFloor::frontier(self.native),
            Some(c) => {
                let (draft, draft_blocks) = c.frontier.mtp.unwrap_or((0, 0));
                WriteFloor {
                    target: c.frontier.position,
                    blocks: c.frontier.blocks,
                    draft,
                    draft_blocks,
                }
            }
        }
    }

    /// An in-pass checkpoint's draft block holds no residual.
    fn residual_valid(&self) -> bool {
        self.checkpoint.is_none() && self.native.mtp.as_ref().is_some_and(|m| m.residual_valid)
    }

    fn rotated(&self) -> bool {
        self.native.yarn_factor != 1.0
    }
}

/// The Flash-Next adapter: the runner's model, the component inventory and
/// the identity.
pub struct FlashNextAdapter {
    model: Arc<Mutex<Model>>,
    config: Config,
    mode: SessionMode,
    context: u32,
    vocab: usize,
    /// The pass widths prompt captures are planned around: the widest
    /// passes (`PlannedChunk`, `PlannedThrough`).
    planned_chunk: usize,
    planned_through: usize,
    decode_concurrency: u32,
    layout: Layout,
    descriptors: Vec<ComponentDescriptor>,
    rows: Arc<[(ComponentId, bool, bool)]>,
    identity: Identity,
    /// Where the cache keeps the session pages it shares; `None` where it
    /// copies (Gufo #1308).
    park: Option<Arc<vmm::StatePark>>,
}

impl FlashNextAdapter {
    /// `identity` is the runner's model identity (the persistent
    /// compatibility identity, or a process identity without a disk cache);
    /// the adapter appends its state ABI, context and execution policy as
    /// C++ does.
    pub fn new(
        model: Arc<Mutex<Model>>,
        mtp: bool,
        context: u32,
        mut identity: Identity,
    ) -> Result<Self, String> {
        let m = lock(&model);
        if identity.is_empty() || context > m.max_context() || (mtp && !m.has_mtp()) {
            return Err("invalid Flash-Next adapter configuration".into());
        }
        let config = m.config().clone();
        let max_speculative = m.max_speculative();
        let layout = Layout::new(&config, mtp, context, max_speculative)?;
        let mut put = |value: u32| identity.extend_from_slice(&value.to_le_bytes());
        // Private components attest the target checkpoint boundary.
        put(2);
        put(SNAPSHOT_PAYLOAD_VERSION);
        put(context);
        put(u32::from(mtp));
        put(max_speculative);
        put(m.prefill_capacity());
        put(m.decode_concurrency());
        let descriptors = layout.components().iter().map(|c| c.descriptor).collect();
        let rows = layout
            .components()
            .iter()
            .filter(|c| c.descriptor.kind == ComponentKind::AppendRows)
            .map(|c| (c.descriptor.id, c.part.draft(), c.part.pool()))
            .collect();
        let adapter = Self {
            vocab: m.vocab_size() as usize,
            planned_chunk: m.planned_chunk(),
            planned_through: m.planned_through(),
            decode_concurrency: m.decode_concurrency(),
            config,
            mode: if mtp {
                SessionMode::Speculative
            } else {
                SessionMode::Autoregressive
            },
            context,
            layout,
            descriptors,
            rows,
            identity,
            model: model.clone(),
            park: vmm::state_park(),
        };
        drop(m);
        Ok(adapter)
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The slot's session for steps run on the engine directly
    /// (`GetSession`), when the slot may execute. The runner guards the rows
    /// its steps write; these steps are not guarded, so the slot must lend
    /// no rows meanwhile.
    pub fn unguarded_session<'a>(
        &self,
        state: &'a mut FlashNextState,
    ) -> CacheResult<&'a mut crate::engine::Session> {
        self.ready(state)?;
        Ok(&mut state.session)
    }

    fn component(&self, id: ComponentId) -> CacheResult<&Component> {
        match id.0 {
            0 => Err(CacheError::InvalidArgument(
                "invalid Flash-Next component ID",
            )),
            value => {
                self.layout
                    .components()
                    .get(value as usize - 1)
                    .ok_or(CacheError::InvalidArgument(
                        "invalid Flash-Next component ID",
                    ))
            }
        }
    }

    /// The frontier a capture of `state` reads.
    fn view<'a>(&self, state: &'a FlashNextState) -> View<'a> {
        let native = state.session.native();
        match state.boundary().and_then(|b| b.checkpoint()) {
            Some(checkpoint) => View {
                native,
                checkpoint: Some(checkpoint),
                hidden_rows: checkpoint.frontier.hidden_rows,
            },
            None => View {
                native,
                checkpoint: None,
                hidden_rows: state.session.kept_rows(),
            },
        }
    }

    fn view_positions(&self, view: &View<'_>) -> Vec<ComponentPosition> {
        let f = view.floor();
        self.layout
            .positions(f.target, f.draft, f.blocks, f.draft_blocks)
            .unwrap_or_default()
    }

    /// A frontier that execution may continue: no pass or verification in
    /// progress, no transfer or restore pending (`BeforeExecution`).
    fn ready(&self, state: &FlashNextState) -> CacheResult<()> {
        if !self.is_valid(state) || state.component.pending() || state.paused_pass() {
            return Err(CacheError::Logic(
                "Flash-Next slot is not ready for execution",
            ));
        }
        Ok(())
    }

    /// Tracks a transfer already counted in the slot's pending transfers;
    /// a failed submission of a load latches the slot's failure.
    fn track(
        &self,
        state: &FlashNextState,
        load: bool,
        submitted: Result<Completion, gufo_hip::HipError>,
    ) -> CacheResult<Completion> {
        let slot = &state.component;
        let tracking = slot.tracking.clone();
        let completion = match submitted {
            Ok(completion) => completion,
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                if load {
                    tracking.failed.store(true, Ordering::Release);
                }
                return Err(hip(error));
            }
        };
        let job = Arc::new(Job {
            tracking,
            load,
            state: Mutex::new(JobState {
                completion: Some(completion),
                result: None,
            }),
        });
        {
            let mut jobs = slot.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            jobs.retain(|job| !job.settled());
            jobs.push(job.clone());
        }
        Ok(Completion::new(Box::new(Signal(job))))
    }

    /// Where `component` lives at the frontier `positions` (`PrivateRegion`);
    /// `None` for a host component. `hidden_rows`: the kept trunk rows a
    /// capture copies; a load fills the whole component.
    fn private(
        &self,
        native: &state::Session,
        component: &Component,
        positions: &[ComponentPosition],
        capture: Option<&View<'_>>,
    ) -> CacheResult<Option<Private>> {
        let hidden_rows = capture.map(|view| view.hidden_rows);
        let bytes = component.descriptor.state_bytes;
        let layer = component.layer as usize;
        let whole = |buffer| {
            Ok(Some(Private {
                buffer,
                pieces: vec![(0, 0..bytes)],
            }))
        };
        match component.part {
            Part::Logits | Part::Metadata => Ok(None),
            Part::Convolution => whole(Buffer::Convolution(layer)),
            Part::Recurrent => whole(Buffer::Recurrent(layer)),
            Part::PleHistory => whole(Buffer::Ple),
            Part::DraftResidual => {
                if capture.is_none_or(View::residual_valid) {
                    whole(Buffer::Residual)
                } else {
                    Ok(Some(Private {
                        buffer: Buffer::Residual,
                        pieces: Vec::new(),
                    }))
                }
            }
            Part::KeptHidden => {
                let len = hidden_rows.map_or(bytes, |rows| {
                    rows as usize * self.config.hc_dim() as usize * 4
                });
                if len > bytes {
                    return Err(CacheError::Logic(
                        "Flash-Next kept rows exceed component capacity",
                    ));
                }
                Ok(Some(Private {
                    buffer: Buffer::Hidden,
                    pieces: if len == 0 {
                        Vec::new()
                    } else {
                        vec![(0, 0..len)]
                    },
                }))
            }
            Part::RawKeys | Part::DraftRawKeys => {
                let draft = component.part.draft();
                let mut position = 0;
                let mut blocks = 0;
                for (c, p) in self.layout.components().iter().zip(positions) {
                    if c.part == (if draft { Part::DraftKey } else { Part::Tokens }) {
                        position = p.valid_rows as usize;
                    }
                    if c.part
                        == (if draft {
                            Part::DraftPooledKeys
                        } else {
                            Part::PooledKeys
                        })
                    {
                        blocks = p.valid_rows as usize;
                    }
                }
                let capacity = native.index_capacity as usize;
                let begin = blocks * self.config.compress_ratio as usize;
                if position < begin || position - begin > capacity {
                    return Err(CacheError::Logic("invalid Flash-Next raw indexer rows"));
                }
                let rows = position - begin;
                let physical = begin & (capacity - 1);
                let tail = rows.min(capacity - physical);
                let width = self.config.indexer_head_dim as usize * 4;
                let mut pieces = Vec::with_capacity(2);
                // The wrapped part first in the buffer, then the ring's end.
                if rows > tail {
                    pieces.push((tail * width, 0..(rows - tail) * width));
                }
                if tail != 0 {
                    pieces.push((0, physical * width..(physical + tail) * width));
                }
                Ok(Some(Private {
                    buffer: if draft {
                        Buffer::DraftRaw
                    } else {
                        Buffer::Raw(layer)
                    },
                    pieces,
                }))
            }
            _ => Err(CacheError::InvalidArgument(
                "component is not private state",
            )),
        }
    }

    /// The host bytes of a host component at a capture.
    fn host_component(&self, state: &FlashNextState, part: Part) -> CacheResult<Vec<u8>> {
        match part {
            Part::Logits => {
                let view = self.view(state);
                let logits = view
                    .checkpoint
                    .map_or(state.session.frontier_logits(), |c| &c.logits[..]);
                let mut bytes = vec![0; self.vocab * 4];
                if logits.len() == self.vocab {
                    for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(logits) {
                        *chunk = value.to_le_bytes();
                    }
                }
                Ok(bytes)
            }
            Part::Metadata => {
                let view = self.view(state);
                let session = &state.session;
                let mut frontier = session.frontier(view.native, view.hidden_rows);
                if let Some(c) = view.checkpoint {
                    let f = view.floor();
                    frontier.target = f.target;
                    frontier.draft = f.draft;
                    frontier.blocks = f.blocks;
                    frontier.draft_blocks = f.draft_blocks;
                    frontier.hidden_base = f.target - view.hidden_rows;
                    frontier.residual_valid = false;
                    frontier.ngram = c.ngram;
                }
                let image = session.image_identity_of(frontier.target as usize);
                Ok(encode_metadata(&frontier, image).map_err(runtime)?.to_vec())
            }
            _ => Err(CacheError::InvalidArgument("component is not host state")),
        }
    }

    /// The rows a capture of `component` may read.
    fn valid_rows(&self, view: &View<'_>, part: Part) -> u32 {
        let f = view.floor();
        match (part.draft(), part.pool()) {
            (false, false) => f.target,
            (false, true) => f.blocks,
            (true, false) => f.draft,
            (true, true) => f.draft_blocks,
        }
    }

    /// A component's append rows in the session from row 0, as F16.
    fn rows_f16<'a>(
        &self,
        native: &'a state::Session,
        component: &Component,
    ) -> CacheResult<DeviceSlice<'a, F16>> {
        let attention = if component.part.draft() {
            native.mtp.as_ref().map(|m| &m.attention)
        } else {
            native
                .attention
                .get(component.layer as usize)
                .and_then(Option::as_ref)
        }
        .ok_or(CacheError::InvalidArgument("component has no append rows"))?;
        Ok(match component.part {
            Part::Key | Part::DraftKey => attention.k_cache.as_slice(),
            Part::PooledKeys | Part::DraftPooledKeys => attention.block_k.as_slice(),
            _ => return Err(CacheError::InvalidArgument("component holds no keys")),
        })
    }

    /// The demand-mapped region that holds a K/V component's rows
    /// (`KvRegion`), or `None`: trunk and predictor keys and values, and
    /// their pooled keys.
    fn kv_region(
        &self,
        native: &state::Session,
        component: &Component,
    ) -> Option<Arc<vmm::StateRegion>> {
        let attention = if component.part.draft() {
            native.mtp.as_ref().map(|m| &m.attention)
        } else {
            native
                .attention
                .get(component.layer as usize)
                .and_then(Option::as_ref)
        }?;
        let buffer = match component.part {
            Part::Key | Part::DraftKey => &attention.k_cache,
            Part::Value | Part::DraftValue => &attention.v_cache,
            Part::PooledKeys | Part::DraftPooledKeys => &attention.block_k,
            _ => return None,
        };
        buffer.state_region().cloned()
    }

    /// A component's append rows `first..end` in the session's device
    /// memory.
    fn rows<'a>(
        &self,
        native: &'a state::Session,
        component: &Component,
        first: Rows,
        end: Rows,
    ) -> CacheResult<DeviceSlice<'a, u8>> {
        let attention = if component.part.draft() {
            native.mtp.as_ref().map(|m| &m.attention)
        } else {
            native
                .attention
                .get(component.layer as usize)
                .and_then(Option::as_ref)
        }
        .ok_or(CacheError::InvalidArgument("component has no append rows"))?;
        let buffer = match component.part {
            Part::Key | Part::DraftKey => &attention.k_cache,
            Part::Value | Part::DraftValue => &attention.v_cache,
            Part::PooledKeys | Part::DraftPooledKeys => &attention.block_k,
            _ => return Err(CacheError::InvalidArgument("component has no append rows")),
        };
        let row = component.descriptor.row_bytes;
        let backed = crate::state::backed_len(buffer) * size_of::<F16>();
        let bytes = buffer.as_slice().cast::<u8>().ok_or(CacheError::Logic(
            "Flash-Next rows are not byte addressable",
        ))?;
        if end as usize * row > backed {
            return Err(CacheError::InvalidArgument(
                "Flash-Next rows exceed the session",
            ));
        }
        Ok(bytes.range(first as usize * row..end as usize * row))
    }

    fn rows_mut<'a>(
        &self,
        native: &'a mut state::Session,
        component: &Component,
        first: Rows,
        end: Rows,
    ) -> CacheResult<DeviceSliceMut<'a, u8>> {
        let attention = if component.part.draft() {
            native.mtp.as_mut().map(|m| &mut m.attention)
        } else {
            native
                .attention
                .get_mut(component.layer as usize)
                .and_then(Option::as_mut)
        }
        .ok_or(CacheError::InvalidArgument("component has no append rows"))?;
        let buffer = match component.part {
            Part::Key | Part::DraftKey => &mut attention.k_cache,
            Part::Value | Part::DraftValue => &mut attention.v_cache,
            Part::PooledKeys | Part::DraftPooledKeys => &mut attention.block_k,
            _ => return Err(CacheError::InvalidArgument("component has no append rows")),
        };
        let row = component.descriptor.row_bytes;
        let backed = crate::state::backed_len(buffer) * size_of::<F16>();
        let bytes = buffer.as_mut_slice().cast::<u8>().ok_or(CacheError::Logic(
            "Flash-Next rows are not byte addressable",
        ))?;
        if end as usize * row > backed {
            return Err(CacheError::InvalidArgument(
                "Flash-Next rows exceed the session",
            ));
        }
        Ok(bytes.range(first as usize * row..end as usize * row))
    }

    fn load_piece(
        &self,
        state: &mut FlashNextState,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let component = *self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = source.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument(
                "invalid Flash-Next private piece",
            ));
        }
        let Some(restore) = state.component.restore.as_mut() else {
            return Err(CacheError::Logic(
                "Flash-Next load requires an unfailed restore",
            ));
        };
        restore.coverage[id.0 as usize - 1].push((offset, offset + len));
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        match component.part {
            Part::Logits => {
                source.copy_to(&mut restore.logits[offset..offset + len])?;
                return Ok(Completion::succeeded());
            }
            Part::Metadata => {
                source.copy_to(&mut restore.metadata[offset..offset + len])?;
                return Ok(Completion::succeeded());
            }
            _ => {}
        }
        let expected = restore.expected.clone();
        let private = self
            .private(state.session.native(), &component, &expected, None)?
            .ok_or(CacheError::InvalidArgument(
                "invalid Flash-Next private piece",
            ))?;
        let mut sources = Vec::new();
        let mut ranges = Vec::new();
        for (at, range) in &private.pieces {
            if let Some((a, b)) = overlap(offset, offset + len, *at, range.len()) {
                sources.push(source.sub(a - offset, b - a)?);
                ranges.push(range.start + a - at..range.start + b - at);
            }
        }
        if sources.is_empty() {
            return Ok(Completion::succeeded());
        }
        let transfer = transfer(stream)?;
        let tracking = state.component.tracking.clone();
        let buffer = private
            .buffer
            .of_mut(state.session.native_mut())
            .ok_or(CacheError::Logic(
                "Flash-Next session lacks a component buffer",
            ))?;
        let pieces = sources
            .into_iter()
            .zip(split_ranges(buffer, &ranges))
            .collect::<Vec<_>>();
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.upload_settled(pieces);
        self.track(state, true, submitted)
    }
}

impl Adapter for FlashNextAdapter {
    type Slot = FlashNextState;

    fn is_valid(&self, state: &FlashNextState) -> bool {
        let slot = &state.component;
        slot.restore.is_none()
            && !slot.failed()
            && (slot.guarding.get() || slot.boundary.is_some() || state.session.is_valid())
    }

    fn backing_plan(&self, ram_bytes: usize) -> Vec<BackingClass> {
        self.layout
            .backing_plan(ram_bytes, self.decode_concurrency)
            .unwrap_or_default()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            continuation: true,
            persistent_encoding: true,
            shared_restore: self.park.is_some(),
        }
    }

    /// A fixed least-squares fit of the retained gfx1151 depth sweep (Gufo's
    /// BENCHMARKS.md of this model); the restore rates are shared measured
    /// hardware controls. Diagnostic only (`event=cost_estimate`).
    fn cost(&self) -> Option<gufo_cache::CostEstimate> {
        let (d, e) = if self.mode == SessionMode::Speculative {
            (0.000591766466, 0.000067029640)
        } else {
            (0.000573457239, 0.000058015348)
        };
        Some(gufo_cache::CostEstimate {
            d,
            e,
            ram_bytes_per_second: 96e9,
            disk_bytes_per_second: 3.3e9,
        })
    }

    fn components(&self) -> &[ComponentDescriptor] {
        &self.descriptors
    }

    fn compatibility_identity(&self) -> Identity {
        self.identity.clone()
    }

    fn create_slot(&self, guard: SlotGuard<FlashNextState>) -> CacheResult<FlashNextState> {
        let session = lock(&self.model)
            .create_session(self.mode, self.context)
            .map_err(runtime)?;
        let mut state = FlashNextState::new(session);
        state.component.model = Some(self.model.clone());
        state.component.guard = Some(SlotGuardHandle {
            guard,
            rows: self.rows.clone(),
            context: self.context,
            blocks: self.context / self.config.compress_ratio + 1,
        });
        Ok(state)
    }

    fn positions(&self, state: &FlashNextState) -> Vec<ComponentPosition> {
        if !self.is_valid(state) {
            return Vec::new();
        }
        self.view_positions(&self.view(state))
    }

    fn plan_prefill(&self, state: &FlashNextState, first: Rows, end: Rows) -> Vec<Rows> {
        if !self.is_valid(state) || first > end || end > Rows::from(self.context) {
            return Vec::new();
        }
        let mut first = first;
        let mut result = Vec::new();
        while first < end {
            let remaining = end - first;
            let capacity = if remaining <= self.planned_through as Rows {
                self.planned_through
            } else {
                self.planned_chunk
            };
            first += remaining.min(capacity as Rows);
            result.push(first);
        }
        result
    }

    fn prefill_checkpoint_positions(
        &self,
        state: &FlashNextState,
        boundary: Rows,
    ) -> Vec<ComponentPosition> {
        if self.ready(state).is_err()
            || boundary <= Rows::from(state.session.position())
            || boundary > Rows::from(self.context)
        {
            return Vec::new();
        }
        let boundary = boundary as u32;
        if lock(&self.model).prefill_checkpoint_bytes(&state.session, boundary) == 0 {
            return Vec::new();
        }
        let native = state.session.native();
        let c = &self.config;
        let draft = if self.mode == SessionMode::Speculative {
            boundary - 1
        } else {
            0
        };
        let blocks = if boundary > c.indexer_top_k {
            boundary / c.compress_ratio
        } else {
            native.blocks
        };
        let draft_blocks = if draft > c.indexer_top_k {
            draft / c.compress_ratio
        } else {
            native.mtp.as_ref().map_or(0, |m| m.blocks)
        };
        self.layout
            .positions(boundary, draft, blocks, draft_blocks)
            .unwrap_or_default()
    }

    fn begin_restore(
        &self,
        state: &mut FlashNextState,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        self.begin_shared_restore(state, positions, &[]).map(|_| ())
    }

    /// K/V rows whose pages the cache shares are restored by mapping those
    /// pages into the session: whole pages only, the rest is loaded
    /// (`BeginSharedRestore`, Gufo #1308).
    fn begin_shared_restore(
        &self,
        state: &mut FlashNextState,
        positions: &[ComponentPosition],
        sources: &[RestoreSource],
    ) -> CacheResult<Vec<RestoredRows>> {
        self.ready(state)?;
        if positions.len() != self.descriptors.len() {
            return Err(CacheError::InvalidArgument(
                "incomplete Flash-Next restore positions",
            ));
        }
        let mut ordered = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let mut matching = positions.iter().filter(|p| p.id == d.id);
            match (matching.next(), matching.next()) {
                (Some(p), None) => ordered.push(*p),
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "missing or duplicate Flash-Next frontier",
                    ));
                }
            }
        }
        let frontier = |part: Part| -> CacheResult<u32> {
            match self
                .layout
                .components()
                .iter()
                .zip(&ordered)
                .find(|(c, _)| c.part == part)
            {
                Some((_, p)) if p.valid_rows > Rows::from(self.context) => Err(
                    CacheError::InvalidArgument("Flash-Next frontier exceeds context"),
                ),
                Some((_, p)) => Ok(p.valid_rows as u32),
                None => Ok(0),
            }
        };
        let target = frontier(Part::Tokens)?;
        let draft = frontier(Part::DraftKey)?;
        let expected = self
            .layout
            .positions(
                target,
                draft,
                frontier(Part::PooledKeys)?,
                frontier(Part::DraftPooledKeys)?,
            )
            .map_err(|_| {
                CacheError::InvalidArgument("inconsistent Flash-Next component frontiers")
            })?;
        if ordered != expected {
            return Err(CacheError::InvalidArgument(
                "inconsistent Flash-Next component frontiers",
            ));
        }
        // Preserve borrowers while the old rows are still readable.
        guard_all(state).map_err(|e| CacheError::Runtime(e.to_string()))?;
        lock(&self.model)
            .begin_component_restore(&mut state.session, target)
            .map_err(runtime)?;
        // Pages the checkpoint's rows already live in are mapped into the
        // session as they are; pages others share that the restore rewrites
        // are released. Every K/V region goes through this, sources or not:
        // a load must never write a page a checkpoint still reads.
        let mut coverage = vec![Vec::new(); self.descriptors.len()];
        let mut taken: Vec<RestoredRows> = Vec::new();
        {
            let native = state.session.native();
            let plans: Vec<(Arc<vmm::StateRegion>, &Component, usize)> = self
                .layout
                .components()
                .iter()
                .zip(&ordered)
                .filter_map(|(component, position)| {
                    let region = self.kv_region(native, component)?;
                    region.demand_mapped().then_some((
                        region,
                        component,
                        position.valid_rows as usize,
                    ))
                })
                .collect();
            for (region, component, rows) in &plans {
                let (id, row_bytes) = (component.descriptor.id, component.descriptor.row_bytes);
                let mut pages = RestorePlan::new(region, self.park.as_deref());
                if row_bytes != 0 && PAGE_BYTES.is_multiple_of(row_bytes) {
                    for source in sources.iter().filter(|source| source.component == id) {
                        if let Some(address) = device_rows_address(&source.bytes) {
                            pages.add(
                                source.first as usize * row_bytes,
                                address,
                                source.bytes.len(),
                            );
                        }
                    }
                }
                let adopted = pages.apply(*rows);
                let page_rows = PAGE_BYTES / row_bytes.max(1);
                for (p, _) in adopted.iter().enumerate().filter(|(_, adopted)| **adopted) {
                    let (first, end) = ((p * page_rows) as Rows, ((p + 1) * page_rows) as Rows);
                    match taken.last_mut() {
                        Some(last) if last.component == id && last.end == first => last.end = end,
                        _ => taken.push(RestoredRows {
                            component: id,
                            first,
                            end,
                        }),
                    }
                    coverage[id.0 as usize - 1].push((p * PAGE_BYTES, (p + 1) * PAGE_BYTES));
                }
            }
            // The pages mapped above reach the device only after the remap
            // barrier: once for all buffers, before any load or read.
            if let Some((region, _, _)) = plans.first() {
                region.settle_remaps().map_err(|e| {
                    CacheError::Runtime(format!("Flash-Next state page map failed: {e}"))
                })?;
            }
            // Restores write K/V rows without a forward pass. A session that
            // gave its pages to a checkpoint needs new ones for every row a
            // load brings, and making a page takes 50-80 us: the page pool's
            // thread backs the rows instead while the loads read their files;
            // each load backs what it writes if the pool is not there yet
            // (`copy_rows_in`), and validation backs the rest.
            native.map_kv_ahead(target, draft);
        }
        state.component.restore = Some(Restore {
            expected: ordered,
            coverage,
            metadata: vec![0; METADATA_BYTES],
            logits: vec![0; self.vocab * 4],
        });
        Ok(taken)
    }

    /// One synchronization of the model stream, under the model lock once,
    /// proves the capture's lent rows settled; the copies are settled
    /// already (the runner's calls end synchronized). The cache holds the
    /// slot until it drops the scope, so no work for it is queued meanwhile.
    fn begin_capture(&self, state: &FlashNextState) -> CacheResult<CaptureScope> {
        let settled = Settled::new(lock(&self.model).stream()).map_err(hip)?;
        *state
            .component
            .capture
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(settled);
        Ok(CaptureScope::new(CaptureEnd(
            state.component.capture.clone(),
        )))
    }

    fn capture_private(
        &self,
        state: &FlashNextState,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if destination.len() != self.component(id)?.descriptor.state_bytes {
            return Err(CacheError::InvalidArgument(
                "incorrect Flash-Next private buffer size",
            ));
        }
        self.capture_private_piece(state, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        state: &FlashNextState,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let view = self.view(state);
        if !self.is_valid(state)
            || view.native.spec_tokens != 0
            || (state.paused_pass() && state.component.boundary.is_none())
        {
            return Err(CacheError::Logic(
                "cannot capture an invalid or speculative Flash-Next frontier",
            ));
        }
        let component = *self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = destination.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument(
                "invalid Flash-Next private piece",
            ));
        }
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        let positions = self.view_positions(&view);
        let Some(private) = self.private(view.native, &component, &positions, Some(&view))? else {
            let bytes = self.host_component(state, component.part)?;
            destination.copy_from(&bytes[offset..offset + len])?;
            return Ok(Completion::succeeded());
        };
        // Pieces overwrite their ranges; only uncovered bytes are cleared,
        // which serialize as zeros.
        let mut copies = Vec::new();
        let mut covered = Vec::new();
        for (at, range) in &private.pieces {
            if let Some((a, b)) = overlap(offset, offset + len, *at, range.len()) {
                copies.push((range.start + a - at..range.start + b - at, a - offset));
                covered.push((a - offset, b - offset));
            }
        }
        covered.sort_unstable();
        let mut cleared = 0;
        for &(first, end) in covered.iter().chain([&(len, len)]) {
            if first > cleared {
                destination
                    .sub(cleared, first - cleared)?
                    .write(&mut |bytes| bytes.fill(0))?;
            }
            cleared = cleared.max(end);
        }
        if copies.is_empty() {
            return Ok(Completion::succeeded());
        }
        let transfer = transfer(stream)?;
        let tracking = state.component.tracking.clone();
        let mut send = |buffer: DeviceSlice<'_, u8>| -> CacheResult<_> {
            let mut pieces = Vec::with_capacity(copies.len());
            for (range, at) in &copies {
                pieces.push((
                    buffer.range(range.clone()),
                    destination.sub(*at, range.len())?,
                ));
            }
            tracking.pending.fetch_add(1, Ordering::AcqRel);
            Ok(transfer.download_settled(&pieces))
        };
        let missing = CacheError::Logic("Flash-Next session lacks a component buffer");
        let submitted = if view.checkpoint.is_some() {
            // An in-pass checkpoint's state is in executor storage.
            let model = lock(&self.model);
            send(private.buffer.of_view(&view, &model).ok_or(missing)?)?
        } else {
            send(private.buffer.of(view.native).ok_or(missing)?)?
        };
        self.track(state, false, submitted)
    }

    fn copy_rows_out(
        &self,
        state: &FlashNextState,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if !self.is_valid(state) {
            return Err(CacheError::Logic("cannot read an invalid Flash-Next slot"));
        }
        let component = *self.component(id)?;
        let view = self.view(state);
        let row = component.descriptor.row_bytes;
        let rows = Rows::from(self.valid_rows(&view, component.part));
        if row == 0
            || first > end
            || end > rows
            || destination.len() != (end - first) as usize * row
        {
            return Err(CacheError::InvalidArgument(
                "invalid Flash-Next row capture",
            ));
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        if component.part == Part::Tokens {
            let tokens = state
                .session
                .history()
                .get(first as usize..end as usize)
                .ok_or(CacheError::Logic(
                    "Flash-Next token history is shorter than its rows",
                ))?;
            let mut bytes = vec![0; tokens.len() * 4];
            for (chunk, token) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
                *chunk = token.to_le_bytes();
            }
            destination.copy_from(&bytes)?;
            return Ok(Completion::succeeded());
        }
        let transfer = transfer(stream)?;
        if component.part.rotated_keys() && view.rotated() {
            // Cached keys hold the session's rotation; a checkpoint holds
            // the native one.
            let rows = self.rows_f16(view.native, &component)?;
            let tracking = state.component.tracking.clone();
            let submitted = {
                let model = lock(&self.model);
                let staged = (|| {
                    let mut staging = model
                        .stream()
                        .alloc::<F16>(destination.len() / 2)
                        .map_err(hip)?;
                    model
                        .copy_native_keys(
                            view.native,
                            rows,
                            first as u32,
                            (end - first) as u32,
                            component.part.pool(),
                            staging.as_mut_slice(),
                        )
                        .map_err(runtime)?;
                    Ok::<_, CacheError>(staging)
                })()?;
                let bytes = staged.as_slice().cast::<u8>().ok_or(CacheError::Logic(
                    "Flash-Next keys are not byte addressable",
                ))?;
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                // Gufo synchronizes the model stream and converts on the
                // transfer stream; here the conversion ran on the model
                // stream, which is settled before the copy.
                model
                    .stream()
                    .synchronize()
                    .and_then(|()| transfer.download_settled(&[(bytes, destination.clone())]))
            };
            return self.track(state, false, submitted);
        }
        let source = self.rows(view.native, &component, first, end)?;
        state
            .component
            .tracking
            .pending
            .fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.download_settled(&[(source, destination.clone())]);
        self.track(state, false, submitted)
    }

    fn borrow_rows_view(
        &self,
        state: &FlashNextState,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Option<Region> {
        let component = self.component(id).ok()?;
        // The host token vector moves when execution appends; device rows
        // stay allocated for the session and are guarded before mutation.
        if component.part == Part::Tokens
            || !self.is_valid(state)
            || component.descriptor.kind != ComponentKind::AppendRows
        {
            return None;
        }
        let view = self.view(state);
        // Cached keys hold the session's rotation: copies convert them.
        if first >= end
            || end > Rows::from(self.valid_rows(&view, component.part))
            || (component.part.rotated_keys() && view.rotated())
        {
            return None;
        }
        let rows = self.rows(view.native, component, first, end).ok()?;
        // Lent rows are settled: inside a capture by its proof, otherwise
        // by a synchronization of the model stream for this borrow.
        let capture = state
            .component
            .capture
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(settled) = capture.as_ref() {
            return DeviceRows::lend(rows, settled).ok();
        }
        drop(capture);
        let model = lock(&self.model);
        let settled = Settled::new(model.stream()).ok()?;
        DeviceRows::lend(rows, &settled).ok()
    }

    fn copy_rows_in(
        &self,
        state: &mut FlashNextState,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed() {
            return Err(CacheError::Logic(
                "Flash-Next load requires an unfailed restore",
            ));
        }
        let result = (|| {
            let component = *self.component(id)?;
            let row = component.descriptor.row_bytes;
            let expected = state
                .component
                .restore
                .as_ref()
                .map_or(0, |r| r.expected[id.0 as usize - 1].valid_rows);
            if row == 0
                || first > end
                || end > expected
                || source.len() != (end - first) as usize * row
            {
                return Err(CacheError::InvalidArgument(
                    "invalid Flash-Next row restore",
                ));
            }
            if let Some(restore) = state.component.restore.as_mut() {
                restore.coverage[id.0 as usize - 1]
                    .push((first as usize * row, end as usize * row));
            }
            if first == end {
                return Ok(Completion::succeeded());
            }
            if component.part == Part::Tokens {
                let mut bytes = vec![0; source.len()];
                source.copy_to(&mut bytes)?;
                let tokens = &mut state.session.tokens_mut()[first as usize..end as usize];
                for (token, chunk) in tokens.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *token = i32::from_le_bytes(*chunk);
                }
                return Ok(Completion::succeeded());
            }
            // Back the rows this load writes; lock-free once they are (the
            // restore no longer backs every row up front, Gufo #1308).
            if let Some(region) = self.kv_region(state.session.native(), &component) {
                region
                    .ensure(end as usize)
                    .map_err(|e| CacheError::Runtime(format!("Flash-Next restore rows: {e}")))?;
            }
            let transfer = transfer(stream)?;
            let tracking = state.component.tracking.clone();
            let destination = self.rows_mut(state.session.native_mut(), &component, first, end)?;
            tracking.pending.fetch_add(1, Ordering::AcqRel);
            // Beside decode (a lease on the copy engine), rows another slot
            // lends copy settled too: they were settled when lent, and
            // `begin_restore` drained the destination's stream.
            let submitted = if source.is_host() || transfer.on_engine() {
                transfer.upload_settled(vec![(source.clone(), destination)])
            } else {
                // Rows another slot lends were settled when lent; the copy
                // follows the destination's work on the model stream.
                let model = lock(&self.model);
                transfer.upload(source, destination, model.stream())
            };
            self.track(state, true, submitted)
        })();
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn load_private(
        &self,
        state: &mut FlashNextState,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed() {
            return Err(CacheError::Logic(
                "Flash-Next load requires an unfailed restore",
            ));
        }
        if source.len() != self.component(id)?.descriptor.state_bytes {
            state.component.failed = true;
            return Err(CacheError::InvalidArgument(
                "incorrect Flash-Next private buffer size",
            ));
        }
        self.load_private_piece(state, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        state: &mut FlashNextState,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed() {
            return Err(CacheError::Logic(
                "Flash-Next load requires an unfailed restore",
            ));
        }
        let result = self.load_piece(state, id, offset, source, stream);
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn validate(
        &self,
        state: &mut FlashNextState,
        positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        let Some(restore) = state.component.restore.take() else {
            return Err(CacheError::Logic(
                "Flash-Next validation requires an active restore",
            ));
        };
        let refuse = |state: &mut FlashNextState, restore: Restore| {
            state.component.restore = Some(restore);
            state.component.failed = true;
            Ok(false)
        };
        if state.component.failed()
            || state.component.pending()
            || positions.len() != restore.expected.len()
        {
            return refuse(state, restore);
        }
        for (i, expected) in restore.expected.iter().enumerate() {
            if positions.iter().filter(|p| *p == expected).count() != 1 {
                return refuse(state, restore);
            }
            let d = &self.descriptors[i];
            let total = if d.row_bytes != 0 {
                expected.valid_rows as usize * d.row_bytes
            } else {
                d.state_bytes
            };
            if !covered(restore.coverage[i].clone(), total) {
                return refuse(state, restore);
            }
        }
        let Some((frontier, image)) = decode_metadata(&restore.metadata) else {
            return refuse(state, restore);
        };
        match self.layout.positions(
            frontier.target,
            frontier.draft,
            frontier.blocks,
            frontier.draft_blocks,
        ) {
            Ok(p) if p == restore.expected => {}
            _ => return refuse(state, restore),
        }
        // Every row and the tile past the frontier that attention reads.
        if state
            .session
            .native()
            .ensure_kv(frontier.target, frontier.draft)
            .is_err()
        {
            return refuse(state, restore);
        }
        let applied =
            lock(&self.model).finish_component_restore(&mut state.session, &frontier, &image);
        if !matches!(applied, Ok(true)) {
            return refuse(state, restore);
        }
        let logits = state.session.logits_mut();
        for (value, chunk) in logits.iter_mut().zip(restore.logits.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*chunk);
        }
        Ok(true)
    }

    fn invalidate(&self, state: &mut FlashNextState) -> bool {
        invalidate_slot(state)
    }
}

/// Empties a cache slot (`Invalidate`): releases its borrowers, resets the
/// session (a healthy one keeps its MTP graphs, a failed one releases all
/// scratch) and clears failures and restore state. False without change
/// while a transfer is pending, or when the reset failed.
pub(crate) fn invalidate_slot(state: &mut FlashNextState) -> bool {
    let Some(model) = state.component.model.clone() else {
        return false;
    };
    if state.component.pending() || state.component.boundary.is_some() {
        return false;
    }
    release_rows(state);
    let reuse = !state.component.failed() && state.session.is_valid();
    let reset = lock(&model).reset_component(&mut state.session, reuse);
    state.clear_for_reuse();
    if reset.is_err() {
        state.component.failed = true;
        return false;
    }
    state.component.failed = false;
    state
        .component
        .tracking
        .failed
        .store(false, Ordering::Release);
    state.component.restore = None;
    if let Some(handle) = &state.component.guard {
        handle.guard.after_reset();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests_support::flash_next;

    #[test]
    fn metadata_round_trips_in_cpp_layout() {
        let frontier = Frontier {
            target: 100,
            draft: 99,
            blocks: 25,
            draft_blocks: 24,
            hidden_base: 97,
            residual_valid: true,
            ngram: NgramHistory { prev: [7, -1] },
            policy: LengthState::read(&[0; LengthState::BYTES]),
            lookup: LookupState::read(&[0xff; LookupState::BYTES]),
        };
        let image = [9u8; IMAGE_BYTES];
        let bytes = encode_metadata(&frontier, &image).unwrap();
        // C++'s struct: eight words, the n-gram window, the 76-byte policy,
        // the lookup state and the identity at 124, 156 bytes in all.
        assert_eq!(get_u32(&bytes, 0), 2);
        assert_eq!(get_u32(&bytes, 28), 32);
        assert_eq!(get_u32(&bytes, 36), u32::MAX);
        assert_eq!((POLICY_AT, LOOKUP_AT, IMAGE_AT), (40, 116, 124));
        assert!(bytes[IMAGE_AT + IMAGE_BYTES..].iter().all(|&b| b == 0));
        let (decoded, decoded_image) = decode_metadata(&bytes).unwrap();
        assert_eq!(decoded, frontier);
        assert_eq!(decoded_image, image);
        let mut other = bytes;
        put_u32(&mut other, 0, 1);
        assert!(decode_metadata(&other).is_none());
        let mut other = bytes;
        put_u32(&mut other, 24, 2);
        assert!(decode_metadata(&other).is_none());
        assert!(encode_metadata(&frontier, &[1; 31]).is_err());
    }

    #[test]
    fn layout_orders_components_and_frontiers_as_cpp() {
        let mut c = flash_next();
        c.num_layers = 4;
        let layout = Layout::new(&c, true, 4096, 7).unwrap();
        let parts: Vec<Part> = layout.components().iter().map(|c| c.part).collect();
        assert_eq!(
            parts,
            [
                Part::Tokens,
                Part::Logits,
                Part::Metadata,
                Part::Convolution,
                Part::Recurrent,
                Part::Convolution,
                Part::Recurrent,
                Part::Convolution,
                Part::Recurrent,
                Part::Key,
                Part::Value,
                Part::PooledKeys,
                Part::RawKeys,
                Part::PleHistory,
                Part::DraftKey,
                Part::DraftValue,
                Part::DraftPooledKeys,
                Part::DraftRawKeys,
                Part::DraftResidual,
                Part::KeptHidden,
            ]
        );
        let ids: Vec<u32> = layout
            .components()
            .iter()
            .map(|c| c.descriptor.id.0)
            .collect();
        assert_eq!(ids, (1..=20).collect::<Vec<_>>());
        let tokens = layout.components()[0].descriptor;
        assert_eq!(
            (tokens.kind, tokens.row_bytes, tokens.rows_per_chunk),
            (ComponentKind::AppendRows, 4, 256)
        );
        assert_eq!(
            layout.components()[12].descriptor.state_bytes,
            2048 * 128 * 4
        );
        assert_eq!(
            layout.components()[19].descriptor.state_bytes,
            7 * 4 * 2560 * 4
        );
        assert_eq!(layout.raw_capacity(), 2048);
        let positions = layout.positions(40, 39, 10, 9).unwrap();
        let rows: Vec<Rows> = positions.iter().map(|p| p.valid_rows).collect();
        assert_eq!(
            rows,
            [
                40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 10, 40, 40, 39, 39, 9, 40, 40, 40
            ]
        );
        // Raw rows past the last complete block exceed the ring tail.
        assert!(layout.positions(3000, 2999, 0, 0).is_err());
        assert!(layout.positions(40, 41, 10, 9).is_err());
        assert!(layout.positions(40, 39, 11, 9).is_err());
        let text = Layout::new(&c, false, 4096, 0).unwrap();
        assert_eq!(text.components().len(), 14);
        assert!(text.positions(4, 3, 1, 0).is_err());
        assert!(Layout::new(&c, true, 4096, 0).is_err());
        assert!(Layout::new(&c, false, 0, 0).is_err());
        let kv = 2 * 256 * 2;
        assert_eq!(
            layout.row_bytes(40, 39, 10, 9).unwrap(),
            40 * 4 + 2 * 40 * kv + 10 * 256 + 2 * 39 * kv + 9 * 256
        );
        let plan = layout.backing_plan(64 << 20, 4).unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].block_bytes, 65536);
        assert_eq!(plan[0].metadata_bytes, 4096 + plan[0].blocks * 1024);
        assert!(layout.backing_plan(64 << 20, 9).is_err());
        assert!(layout.backing_plan(4 << 20, 1).unwrap().is_empty());
    }

    /// `continuation_layout_test.cpp`'s geometry checks.
    fn check_geometry(mtp: bool) {
        let c = flash_next();
        let layout = Layout::new(&c, mtp, 100_000, 8).unwrap();
        assert_eq!(layout.components().len(), if mtp { 130 } else { 124 });
        assert_eq!(
            layout.private_bytes(),
            if mtp { 133_032_096 } else { 131_614_880 }
        );
        assert_eq!(layout.raw_capacity(), 2048);
        for target in [32768u32, 100_000] {
            let draft = if mtp { target - 1 } else { 0 };
            let positions = layout
                .positions(target, draft, target / 4, draft / 4)
                .unwrap();
            // Twelve target attention layers, thirteen with the predictor:
            // two 512-element f16 KV rows each, one 128-element f16 pool per
            // four tokens, four bytes of token history per target token.
            let expected = target as usize * 25348
                + if mtp {
                    draft as usize * 2048 + (draft / 4) as usize * 256
                } else {
                    0
                };
            assert_eq!(
                layout
                    .row_bytes(target, draft, target / 4, draft / 4)
                    .unwrap(),
                expected
            );
            for (i, (component, position)) in layout.components().iter().zip(&positions).enumerate()
            {
                assert_eq!(component.descriptor.id.0 as usize, i + 1);
                if component.descriptor.kind == ComponentKind::PrivateState {
                    assert_eq!(position.valid_rows, Rows::from(target));
                }
                if component.part == Part::DraftKey {
                    assert_eq!(position.valid_rows, Rows::from(draft));
                }
                if component.part == Part::DraftPooledKeys {
                    assert_eq!(position.valid_rows, Rows::from(draft / 4));
                }
            }
        }
        // Before sparse attention every raw row is private; afterwards a
        // checkpoint holds an unfinished pool and a lagging predictor.
        layout
            .positions(2048, if mtp { 2047 } else { 0 }, 0, 0)
            .unwrap();
        layout
            .positions(
                2051,
                if mtp { 2049 } else { 0 },
                512,
                if mtp { 512 } else { 0 },
            )
            .unwrap();
        assert!(layout.positions(2049, 0, 0, 0).is_err());
        assert!(layout.positions(100_001, 0, 25000, 0).is_err());
        assert!(layout.positions(10, 11, 2, 2).is_err());
        assert!(layout.positions(10, 0, 3, 0).is_err());
        assert!(layout.positions(10, if mtp { 9 } else { 0 }, 2, 3).is_err());
        if !mtp {
            assert!(layout.positions(10, 1, 2, 0).is_err());
        }
        assert_eq!(Layout::new(&c, mtp, 1000, 8).unwrap().raw_capacity(), 1000);
        let mut no_ple = c.clone();
        no_ple.ple_layer = None;
        let no_ple = Layout::new(&no_ple, mtp, 100_000, 8).unwrap();
        assert_eq!(layout.private_bytes() - no_ple.private_bytes(), 368_640);
    }

    fn check_extended_context(mtp: bool) {
        let native = flash_next();
        assert!(Layout::new(&native, mtp, native.context_length + 1, 8).is_err());
        for context in [409_600u32, 655_360] {
            let mut scaled = native.clone();
            scaled.rope_scaling.factor = if context == 409_600 { 1.5625 } else { 2.5 };
            scaled.rope_scaling.original_context = 262_144;
            let layout = Layout::new(&scaled, mtp, context, 8).unwrap();
            assert_eq!(scaled.context_length, 262_144);
            assert_eq!(layout.components().len(), if mtp { 130 } else { 124 });
            assert_eq!(layout.raw_capacity(), 2048);
            for target in [262_145u32, context] {
                let draft = if mtp { target - 1 } else { 0 };
                // Twelve layers of 2048 KV bytes per token and 256 pooled
                // bytes per complete block, four history bytes per token.
                let expected = target as usize * 24580
                    + (target / 4) as usize * 3072
                    + if mtp {
                        draft as usize * 2048 + (draft / 4) as usize * 256
                    } else {
                        0
                    };
                assert_eq!(
                    layout
                        .row_bytes(target, draft, target / 4, draft / 4)
                        .unwrap(),
                    expected
                );
            }
            assert!(Layout::new(&scaled, mtp, context + 1, 8).is_err());
            assert!(layout.positions(context + 1, 0, context / 4, 0).is_err());
        }
    }

    fn check_backing(
        mtp: bool,
        context: u32,
        concurrency: u32,
        ram: usize,
        checkpoints: usize,
        independent_rows: usize,
    ) {
        let c = flash_next();
        let layout = Layout::new(&c, mtp, context, 8).unwrap();
        let (mut available, mut required, mut bytes) = (0, 0, 0);
        for class in layout.backing_plan(ram, concurrency).unwrap() {
            assert!(class.block_bytes % 4096 == 0 && class.blocks != 0);
            assert!(class.metadata_bytes >= 4096 + class.blocks * 1024);
            assert_eq!(class.block_bytes, 65536);
            available += class.blocks;
            bytes += class.block_bytes * class.blocks + class.metadata_bytes;
        }
        assert!(bytes <= (ram - (4 << 20)) / 10 * 9);
        for component in layout.components() {
            let d = &component.descriptor;
            let payload = if d.kind == ComponentKind::PrivateState {
                d.state_bytes
            } else {
                d.rows_per_chunk as usize * d.row_bytes
            };
            let pages = payload.div_ceil(65536);
            if d.kind == ComponentKind::PrivateState {
                required += pages * checkpoints;
            } else {
                let rows = if component.part.pool() {
                    independent_rows / c.compress_ratio as usize
                } else {
                    independent_rows
                };
                required += pages * (rows.div_ceil(d.rows_per_chunk as usize) + checkpoints);
            }
        }
        // Independent physical demands, a partial tail per checkpoint
        // included, fit the committed pages.
        assert!(available >= required);
        assert!(
            layout
                .backing_plan(1 << 20, concurrency)
                .unwrap()
                .is_empty()
        );
        assert!(layout.backing_plan(ram, 0).is_err());
        assert!(layout.backing_plan(ram, 9).is_err());
    }

    #[test]
    fn continuation_geometry_matches_cpp() {
        check_geometry(false);
        check_geometry(true);
        for mtp in [false, true] {
            check_extended_context(mtp);
            check_backing(mtp, 32768, 2, 8 << 30, 32, 2 * 32768);
            check_backing(mtp, 32768, 2, 2 << 30, 8, 2 * 4096);
            check_backing(mtp, 4096, 8, 8 << 30, 8, 8 * 4096);
            check_backing(mtp, 133_760, 1, 8 << 30, 8, 2 * 100_000);
        }
        let c = flash_next();
        assert!(Layout::new(&c, false, 0, 8).is_err());
        assert!(Layout::new(&c, true, 100_000, 0).is_err());
        let mut bad = c;
        bad.compress_ratio = 0;
        assert!(Layout::new(&bad, false, 100_000, 8).is_err());
    }

    #[test]
    fn overlaps_and_coverage() {
        assert_eq!(overlap(0, 10, 4, 4), Some((4, 8)));
        assert_eq!(overlap(6, 10, 4, 4), Some((6, 8)));
        assert_eq!(overlap(8, 10, 4, 4), None);
        assert!(covered(vec![(4, 8), (0, 4)], 8));
        assert!(!covered(vec![(0, 3), (4, 8)], 8));
        assert!(!covered(vec![(0, 4)], 8));
    }
}
