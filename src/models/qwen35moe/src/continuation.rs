//! The component-cache adapter of the Qwen3.6 35B-A3B runner (the
//! extension's `q35/model/continuation_{layout,adapter}.{hpp,cpp}`).
//!
//! A checkpoint is: a 64-byte metadata block, the last logits, every
//! attention layer's K and V rows as append rows (256 rows per chunk, the
//! canonical token/head/channel FP16 order of the KV cache), every recurrent
//! layer's convolution and DeltaNet state, the frontier (token, pending
//! tokens and logits), then the draft's state: with DFlash2 its metadata,
//! its K and V window rings and its pending target features; with MTP its
//! metadata (primed, cache rows), the last committed target row and its FP32
//! K and V cache as append rows, which trail the target by one row. Component
//! order, sizes, byte layouts and the compatibility identity are the
//! extension's, so Rust and C++ share a disk cache directory.
//!
//! The adapter's slot is the runner's [`QwenState`]. Rows a checkpoint
//! borrows stay in the state's KV cache until the state's guard preserves
//! them: the runner calls it before every pass that writes rows, and
//! restores, resets and drops guard every row. MTP rows are never lent (the
//! head's planes are head-major); a pass guards them from the head's cursor,
//! below which no MTP write reaches.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::{
    Adapter, BackingClass, Capabilities, CaptureScope, Completion, CompletionSignal,
    ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Error as CacheError,
    Identity, Region, Result as CacheResult, Rows, SlotGuard, Stream as CacheStream,
    TransferResult,
};
use gufo_core::prompt_lookup::LookupState;
use gufo_hip::cache_backing::{DeviceRows, Settled, TransferStream};
use gufo_hip::{DeviceSlice, DeviceSliceMut, Stream, StreamFence};

use crate::config::ModelConfig;
use crate::dflash::draft::DraftComponentState;
use crate::runner::{Exec, QwenState, ServeDraft, new_state};

/// `kContinuationMetadataBytes`.
pub const METADATA_BYTES: usize = 64;
/// `kContinuationFrontierMetadataBytes`.
pub const FRONTIER_METADATA_BYTES: usize = 96;
/// `kContinuationPendingTokens`.
pub const PENDING_TOKENS: usize = 9;
/// `kQwenComponentPayloadVersion`.
pub const COMPONENT_PAYLOAD_VERSION: u64 = 2;
/// Rows per append-row chunk.
const ROWS_PER_CHUNK: Rows = 256;
/// `QwenExecutionPolicy::Production().Fingerprint()`: fused QK-norm/RoPE/KV
/// (bit 0), FP16 attention KV (bit 8), FP32 recurrent state (bit 9 clear),
/// no 8-bit KV (bit 10 clear).
const PRODUCTION_POLICY_FINGERPRINT: u64 = 1 | (1 << 8);
/// The identity word that opens the MTP part (`"MTP"`).
const MTP_IDENTITY_TAG: u64 = 0x4d5450;

/// What a component holds (`ContinuationPart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Metadata,
    Logits,
    Frontier,
    Key,
    Value,
    Convolution,
    Recurrent,
    DraftMetadata,
    DraftKey,
    DraftValue,
    DraftFeatures,
    MtpMetadata,
    MtpHidden,
    MtpKey,
    MtpValue,
}

impl Part {
    /// The MTP head's cache rows (`IsMtpRows`).
    fn is_mtp_rows(self) -> bool {
        matches!(self, Part::MtpKey | Part::MtpValue)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub descriptor: ComponentDescriptor,
    pub part: Part,
    pub layer: u32,
}

/// The target's components (`ContinuationLayout`), for the production
/// policy: FP16 KV rows (layout version 1), FP32 recurrent state (version 1).
#[derive(Debug, Clone)]
pub struct Layout {
    context: u32,
    components: Vec<Component>,
}

impl Layout {
    pub fn new(c: &ModelConfig, context: u32) -> Result<Self, String> {
        if context == 0 || context > c.context_length || c.full_attention_interval == 0 {
            return Err("invalid Qwen continuation geometry or policy".into());
        }
        let mut components = Vec::new();
        let mut add = |part: Part, row: usize, state: usize, layer: u32| {
            let id = components.len() as u32 + 1;
            components.push(Component {
                descriptor: ComponentDescriptor {
                    id: ComponentId(id),
                    layout_version: 1,
                    kind: if row != 0 {
                        ComponentKind::AppendRows
                    } else {
                        ComponentKind::PrivateState
                    },
                    row_bytes: row,
                    rows_per_chunk: if row != 0 { ROWS_PER_CHUNK } else { 0 },
                    state_bytes: state,
                    window_rows: 0,
                },
                part,
                layer,
            });
        };
        let vocab = c.vocab_size as usize * 4;
        add(Part::Metadata, 0, METADATA_BYTES, 0);
        add(Part::Logits, 0, vocab, 0);
        let kv_row = c.num_key_value_heads as usize * c.head_dim as usize * 2;
        let qkv =
            2 * c.ssm_group_count as usize * c.ssm_state_size as usize + c.ssm_inner_size as usize;
        let conv = qkv * c.ssm_conv_kernel as usize * 4;
        let recurrent = c.ssm_time_step_rank as usize
            * c.ssm_state_size as usize
            * c.ssm_value_size() as usize
            * 4;
        for layer in 0..c.num_layers {
            if (layer + 1) % c.full_attention_interval == 0 {
                add(Part::Key, kv_row, 0, layer);
                add(Part::Value, kv_row, 0, layer);
            } else {
                add(Part::Convolution, 0, conv, layer);
                add(Part::Recurrent, 0, recurrent, layer);
            }
        }
        add(Part::Frontier, 0, FRONTIER_METADATA_BYTES + vocab, 0);
        Ok(Self {
            context,
            components,
        })
    }

    pub fn components(&self) -> &[Component] {
        &self.components
    }

    /// Shared 64 KiB pages for rows and private frontiers, so no component's
    /// reservation strands another under pressure (`BackingPlan`).
    pub fn backing_plan(&self, ram: usize) -> Vec<BackingClass> {
        const PAGE: usize = 65536;
        const PER_BLOCK: usize = 1024;
        const HEADER: usize = 4096;
        let budget = if ram > 4 << 20 {
            (ram - (4 << 20)) / 10 * 9
        } else {
            0
        };
        if budget <= HEADER {
            return Vec::new();
        }
        let blocks = (budget - HEADER) / (PAGE + PER_BLOCK);
        if blocks == 0 {
            return Vec::new();
        }
        vec![BackingClass {
            block_bytes: PAGE,
            blocks,
            metadata_bytes: HEADER + blocks * PER_BLOCK,
        }]
    }

    pub fn context(&self) -> u32 {
        self.context
    }
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(word)
}

/// `Metadata`: version 1, position, logits valid, has next, next, image
/// bytes, then a 32-byte image identity; zeros to 64 bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Metadata {
    pub(crate) version: u32,
    pub(crate) position: u32,
    pub(crate) logits_valid: u32,
    pub(crate) has_next: u32,
    pub(crate) next: u32,
    pub(crate) image_bytes: u32,
    pub(crate) image: [u8; 32],
}

impl Metadata {
    pub(crate) fn encode(&self) -> [u8; METADATA_BYTES] {
        let mut bytes = [0; METADATA_BYTES];
        for (i, value) in [
            self.version,
            self.position,
            self.logits_valid,
            self.has_next,
            self.next,
            self.image_bytes,
        ]
        .into_iter()
        .enumerate()
        {
            put_u32(&mut bytes, i * 4, value);
        }
        bytes[24..56].copy_from_slice(&self.image);
        bytes
    }

    pub(crate) fn decode(bytes: &[u8]) -> Self {
        let mut image = [0; 32];
        image.copy_from_slice(&bytes[24..56]);
        Self {
            version: get_u32(bytes, 0),
            position: get_u32(bytes, 4),
            logits_valid: get_u32(bytes, 8),
            has_next: get_u32(bytes, 12),
            next: get_u32(bytes, 16),
            image_bytes: get_u32(bytes, 20),
            image,
        }
    }
}

/// `DraftMetadata` v2: version, injected rows, pending rows, primed, the
/// controller's mean (f32 bits) and last full width, then the prompt
/// lookup's resume point and request start; zeros to 64 bytes.
pub(crate) fn encode_draft_metadata(state: &DraftComponentState) -> [u8; METADATA_BYTES] {
    let mut bytes = [0; METADATA_BYTES];
    put_u32(&mut bytes, 0, 2);
    put_u32(&mut bytes, 4, state.injected);
    put_u32(&mut bytes, 8, state.pending_rows);
    put_u32(&mut bytes, 12, u32::from(state.primed));
    put_u32(&mut bytes, 16, state.controller.0.to_bits());
    put_u32(&mut bytes, 20, state.controller.1);
    put_u32(&mut bytes, 24, state.lookup.resume);
    put_u32(&mut bytes, 28, state.lookup.request_start);
    bytes
}

/// The draft metadata's version and fields; version 1 has no lookup state.
pub(crate) fn decode_draft_metadata(bytes: &[u8]) -> (u32, u32, DraftComponentState) {
    let version = get_u32(bytes, 0);
    let lookup = if version == 1 {
        LookupState::default()
    } else {
        LookupState {
            resume: get_u32(bytes, 24),
            request_start: get_u32(bytes, 28),
        }
    };
    (
        version,
        get_u32(bytes, 12),
        DraftComponentState {
            injected: get_u32(bytes, 4),
            pending_rows: get_u32(bytes, 8),
            primed: get_u32(bytes, 12) != 0,
            controller: (f32::from_bits(get_u32(bytes, 16)), get_u32(bytes, 20)),
            lookup,
        },
    )
}

/// `MtpMetadata`: version 1, primed, cache rows; zeros to 64 bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MtpMetadata {
    pub(crate) version: u32,
    pub(crate) primed: u32,
    pub(crate) rows: u32,
}

impl MtpMetadata {
    pub(crate) fn encode(&self) -> [u8; METADATA_BYTES] {
        let mut bytes = [0; METADATA_BYTES];
        put_u32(&mut bytes, 0, self.version);
        put_u32(&mut bytes, 4, self.primed);
        put_u32(&mut bytes, 8, self.rows);
        bytes
    }

    pub(crate) fn decode(bytes: &[u8]) -> Self {
        Self {
            version: get_u32(bytes, 0),
            primed: get_u32(bytes, 4),
            rows: get_u32(bytes, 8),
        }
    }
}

/// The frontier of a state at a checkpoint (`ContinuationFrontier`).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Frontier {
    pub(crate) token: Option<u32>,
    pub(crate) published: bool,
    pub(crate) pending: Vec<u32>,
    pub(crate) logits: Vec<f32>,
}

/// `FrontierMetadata` (version, has token, token, published, logits count,
/// pending count, two reserved words, nine pending tokens) padded to 96
/// bytes, then the logits.
pub(crate) fn encode_frontier(frontier: &Frontier, total: usize) -> Result<Vec<u8>, String> {
    if frontier.pending.len() > PENDING_TOKENS
        || FRONTIER_METADATA_BYTES + frontier.logits.len() * 4 > total
    {
        return Err("Qwen frontier exceeds component capacity".into());
    }
    let mut bytes = vec![0; total];
    put_u32(&mut bytes, 0, 1);
    put_u32(&mut bytes, 4, u32::from(frontier.token.is_some()));
    put_u32(&mut bytes, 8, frontier.token.unwrap_or(0));
    put_u32(&mut bytes, 12, u32::from(frontier.published));
    put_u32(&mut bytes, 16, frontier.logits.len() as u32);
    put_u32(&mut bytes, 20, frontier.pending.len() as u32);
    for (i, &token) in frontier.pending.iter().enumerate() {
        put_u32(&mut bytes, 32 + 4 * i, token);
    }
    for (i, &value) in frontier.logits.iter().enumerate() {
        let at = FRONTIER_METADATA_BYTES + 4 * i;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

/// Decodes and checks a frontier component against the vocabulary.
pub(crate) fn decode_frontier(bytes: &[u8], vocab: u32) -> Option<Frontier> {
    let (version, has_token, token, published, logits, pending) = (
        get_u32(bytes, 0),
        get_u32(bytes, 4),
        get_u32(bytes, 8),
        get_u32(bytes, 12),
        get_u32(bytes, 16),
        get_u32(bytes, 20),
    );
    if version != 1
        || has_token > 1
        || published > 1
        || pending as usize > PENDING_TOKENS
        || (logits != 0 && logits != vocab)
        || (has_token != 0 && token >= vocab)
        || FRONTIER_METADATA_BYTES + logits as usize * 4 > bytes.len()
    {
        return None;
    }
    let pending: Vec<u32> = (0..pending as usize)
        .map(|i| get_u32(bytes, 32 + 4 * i))
        .collect();
    if pending.iter().any(|&t| t >= vocab) {
        return None;
    }
    let logits = (0..logits as usize)
        .map(|i| f32::from_le_bytes(bytes_at(bytes, FRONTIER_METADATA_BYTES + 4 * i)))
        .collect();
    Some(Frontier {
        token: (has_token != 0).then_some(token),
        published: published != 0,
        pending,
        logits,
    })
}

fn bytes_at(bytes: &[u8], at: usize) -> [u8; 4] {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    word
}

/// Outstanding transfers of a slot and whether a load failed
/// (`State::pending`, `State::failed`).
#[derive(Debug, Default)]
pub(crate) struct Tracking {
    pub(crate) pending: AtomicUsize,
    pub(crate) failed: AtomicBool,
}

/// A transfer counted in its slot's tracking until it settles; a failed load
/// latches the slot's failure even when the completion is only dropped.
struct Tracked {
    inner: Completion,
    tracking: Arc<Tracking>,
    load: bool,
    settled: bool,
}

impl Tracked {
    fn settle(&mut self) -> TransferResult {
        let result = self.inner.wait();
        if !self.settled {
            self.settled = true;
            if self.load && result == TransferResult::Failed {
                self.tracking.failed.store(true, Ordering::Release);
            }
            self.tracking.pending.fetch_sub(1, Ordering::AcqRel);
        }
        result
    }
}

impl CompletionSignal for Tracked {
    fn ready(&self) -> bool {
        self.inner.ready()
    }

    fn wait(&mut self) -> TransferResult {
        self.settle()
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        let _ = self.settle();
    }
}

/// Bookkeeping of a restore in progress (`State::{restoring, expected,
/// coverage, metadata, frontier_bytes, draft_metadata, draft_features,
/// mtp_metadata, mtp_hidden}`).
#[derive(Debug, Default)]
pub(crate) struct Restore {
    pub(crate) expected: Vec<ComponentPosition>,
    pub(crate) coverage: Vec<Vec<(usize, usize)>>,
    pub(crate) metadata: Vec<u8>,
    pub(crate) frontier: Vec<u8>,
    pub(crate) draft_metadata: Vec<u8>,
    pub(crate) draft_features: Vec<u8>,
    pub(crate) mtp_metadata: Vec<u8>,
    pub(crate) mtp_hidden: Vec<u8>,
    /// The streams finished this state's work before the restore's first
    /// copy on the copy engine ([`QwenAdapter::settle_restore`]).
    pub(crate) settled: bool,
}

/// The component side of a [`QwenState`].
pub(crate) struct ComponentSlot<D: ServeDraft> {
    pub(crate) guard: Option<SlotGuardHandle<D>>,
    pub(crate) tracking: Arc<Tracking>,
    pub(crate) restore: Option<Restore>,
    /// A restore or execution failed; cleared by invalidation.
    pub(crate) failed: bool,
    /// While a capture holds the state ([`Adapter::begin_capture`]): the
    /// proof that the model stream (and the draft's) finished the state's
    /// work, taken once for the whole capture.
    pub(crate) capture: CaptureCell,
    /// This state's work on the shared streams, fenced at the end of its
    /// last runner call (`QwenRunner::fenced`).
    pub(crate) fence: CaptureFence,
    /// This state's work on the shared streams up to its restore, fenced at
    /// the end of `begin_restore`: copies on the copy engine are ordered
    /// after no stream, so the first one waits for it.
    pub(crate) restore_fence: CaptureFence,
}

impl<D: ServeDraft> Default for ComponentSlot<D> {
    fn default() -> Self {
        Self {
            guard: None,
            tracking: Arc::default(),
            restore: None,
            failed: false,
            capture: CaptureCell::default(),
            fence: CaptureFence::default(),
            restore_fence: CaptureFence::default(),
        }
    }
}

/// Fences recorded on the model's stream and the draft's at the end of
/// every runner call on a state, and cleared at its start and by every
/// adapter call that writes the state: while they hold, the streams
/// finished all of this state's work once they pass them. A capture then
/// waits for them instead of for every session's work behind the runner's
/// lock, as the C++ extension's captures wait only for their own session
/// (the Qwen 27B adapter's `CaptureFence`).
#[derive(Debug, Default)]
pub(crate) struct CaptureFence {
    model: Option<StreamFence>,
    draft: Option<StreamFence>,
}

impl CaptureFence {
    pub(crate) fn clear(&mut self) {
        for fence in [&mut self.model, &mut self.draft].into_iter().flatten() {
            fence.clear();
        }
    }

    /// Fences the work queued on `exec`'s streams so far: the draft's
    /// first, so a holding model fence implies a holding draft fence for a
    /// runner with a draft stream (an MTP head runs on the model's).
    pub(crate) fn record<D: ServeDraft>(
        &mut self,
        exec: &Exec<D>,
    ) -> Result<(), gufo_hip::HipError> {
        self.clear();
        if let Some(draft) = exec.draft.as_ref().and_then(D::draft_stream) {
            let fence = match &mut self.draft {
                Some(fence) => fence,
                None => self.draft.insert(StreamFence::new()?),
            };
            fence.record(draft)?;
        }
        let fence = match &mut self.model {
            Some(fence) => fence,
            None => self.model.insert(StreamFence::new()?),
        };
        fence.record(exec.model.stream())
    }

    /// Waits for the fenced work and proves the model stream settled for
    /// it; `None` while the fences do not hold.
    fn settle(&self) -> Option<Result<Settled, gufo_hip::HipError>> {
        let model = self
            .model
            .as_ref()
            .filter(|fence| fence.stream().is_some())?;
        let draft = self.draft.as_ref().filter(|fence| fence.stream().is_some());
        Some((|| {
            if let Some(draft) = draft {
                draft.synchronize()?;
            }
            Settled::after(model)
        })())
    }
}

/// The settled streams of the capture in progress, if any.
pub(crate) type CaptureCell = Arc<Mutex<Option<Settled>>>;

/// Ends a capture's settled reads when the cache drops its scope.
struct CaptureEnd(CaptureCell);

impl Drop for CaptureEnd {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// The slot's guard, with the row component IDs it covers.
pub(crate) struct SlotGuardHandle<D: ServeDraft> {
    pub(crate) guard: SlotGuard<QwenState<D>>,
    /// The target's KV rows.
    pub(crate) rows: Arc<[ComponentId]>,
    /// The MTP head's cache rows.
    pub(crate) mtp_rows: Arc<[ComponentId]>,
    pub(crate) context: u32,
}

impl<D: ServeDraft> Clone for SlotGuardHandle<D> {
    fn clone(&self) -> Self {
        Self {
            guard: self.guard.clone(),
            rows: self.rows.clone(),
            mtp_rows: self.mtp_rows.clone(),
            context: self.context,
        }
    }
}

impl<D: ServeDraft> ComponentSlot<D> {
    pub(crate) fn is_valid(&self) -> bool {
        self.restore.is_none() && !self.failed && !self.tracking.failed.load(Ordering::Acquire)
    }

    pub(crate) fn pending(&self) -> bool {
        self.tracking.pending.load(Ordering::Acquire) != 0
    }

    /// A capture holds the state and settled its streams.
    fn capture_settled(&self) -> bool {
        self.capture
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }
}

/// The MTP head's cursor of `state`, `None` without an MTP draft.
fn mtp_cursor<D: ServeDraft>(state: &QwenState<D>) -> Option<u32> {
    state
        .verifier_ref()
        .and_then(|verifier| D::mtp(verifier))
        .map(|mtp| mtp.cursor())
}

/// Calls `state`'s guard before rows `first..end` of every target KV
/// component are written (`BeforeWrite`), and before the MTP head's rows
/// from `first` or its cursor, whichever is lower, to the end of the context
/// (`BeforeDraftWrite`: a pass writes the head's rows from its cursor, a
/// prime from the prompt's start). A state without a guard has nothing to
/// preserve.
pub(crate) fn guard_writes<D: ServeDraft>(
    state: &QwenState<D>,
    first: usize,
    end: usize,
) -> gufo_core::text::Result<()> {
    let Some(handle) = state.component.guard.clone() else {
        return Ok(());
    };
    if state.component.pending() {
        return Err(gufo_core::text::Error::logic(
            "Qwen slot is not ready for execution",
        ));
    }
    let context = handle.context as usize;
    let end = end.min(context);
    if first < end {
        for &id in handle.rows.iter() {
            handle
                .guard
                .before_overwrite(state, id, first as Rows, end as Rows)?;
        }
    }
    if let Some(cursor) = mtp_cursor(state) {
        let from = first.min(cursor as usize);
        if from < context {
            for &id in handle.mtp_rows.iter() {
                handle
                    .guard
                    .before_overwrite(state, id, from as Rows, context as Rows)?;
            }
        }
    }
    Ok(())
}

/// Guards every row before a restore or reset replaces them (`GuardAll`).
pub(crate) fn guard_all<D: ServeDraft>(state: &QwenState<D>) -> gufo_core::text::Result<()> {
    let context = match &state.component.guard {
        Some(handle) => handle.context as usize,
        None => return Ok(()),
    };
    guard_writes(state, 0, context)
}

/// Preserves or retires every borrower before rows are released
/// (`BeforeRelease`); cannot refuse.
pub(crate) fn release_rows<D: ServeDraft>(state: &QwenState<D>) {
    let Some(handle) = state.component.guard.clone() else {
        return;
    };
    for &id in handle.rows.iter().chain(handle.mtp_rows.iter()) {
        handle
            .guard
            .before_release(state, id, 0, Rows::from(handle.context));
    }
}

fn lock<D: ServeDraft>(exec: &Mutex<Exec<D>>) -> MutexGuard<'_, Exec<D>> {
    exec.lock().unwrap_or_else(PoisonError::into_inner)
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
            "Qwen components need a HIP transfer stream",
        ))
}

/// A capture's copy in Gufo's order: the slot's stream is synchronized on
/// the host first (`hipStreamSynchronize(arena.stream)` in Gufo's
/// `CopyRowsOut`/`CapturePrivatePiece`), then the copy runs on the transfer
/// stream with nothing ordered behind it. The slot's guard keeps later
/// writes behind the completion (`guard_writes` refuses while it is
/// pending). Joining `home` after each copy instead would chain a
/// capture's copies one after another through `home`.
fn settled_download(
    transfer: &mut TransferStream,
    source: gufo_hip::DeviceSlice<'_, u8>,
    home: &gufo_hip::Stream,
    destination: &Region,
) -> Result<Completion, gufo_hip::HipError> {
    home.synchronize()?;
    transfer.download_settled(&[(source, destination.clone())])
}

/// A restore's transfer: Gufo's `Transfer(load)` binds it to the
/// destination's execution stream (`BindTo`). A lease on the copy engine (a
/// restore beside decode) stays unbound: its copies take
/// [`TransferStream::upload_settled`], ordered after no stream, once
/// [`QwenAdapter::settle_restore`] waited for the state's own work.
fn load_transfer(stream: &mut dyn CacheStream) -> CacheResult<&mut TransferStream> {
    let transfer = transfer(stream)?;
    if !transfer.on_engine() {
        transfer.bind().map_err(hip)?;
    }
    Ok(transfer)
}

/// A restore copy into `destination`: in `home`'s order on a bound lease,
/// or, without `home`, on the copy engine after the state settled
/// ([`QwenAdapter::settle_restore`]).
fn restore_upload(
    transfer: &mut TransferStream,
    source: &Region,
    destination: DeviceSliceMut<'_, u8>,
    home: Option<&Stream>,
) -> Result<Completion, gufo_hip::HipError> {
    match home {
        Some(home) => transfer.upload(source, destination, home),
        None => transfer.upload_settled(vec![(source.clone(), destination)]),
    }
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

/// The geometry of the MTP head's FP32 cache planes,
/// `[kv head][max_context][head_dim]`.
#[derive(Debug, Clone, Copy)]
struct MtpPlanes {
    heads: usize,
    head_dim: usize,
    max_context: usize,
}

impl MtpPlanes {
    /// Floats of one token row across heads (token/head/channel order).
    fn row(&self) -> usize {
        self.heads * self.head_dim
    }
}

/// The Qwen adapter: the runner's model and draft, the component inventory
/// and the identity.
pub struct QwenAdapter<D: ServeDraft> {
    exec: Arc<Mutex<Exec<D>>>,
    draft: Option<Arc<D::Shared>>,
    state_bytes: usize,
    config: ModelConfig,
    max_prompt_batch: usize,
    layout: Layout,
    components: Vec<Component>,
    descriptors: Vec<ComponentDescriptor>,
    rows: Arc<[ComponentId]>,
    mtp_rows: Arc<[ComponentId]>,
    mtp_planes: Option<MtpPlanes>,
    identity: Identity,
}

impl<D: ServeDraft> QwenAdapter<D> {
    /// `identity` is the caller's model identity (the persistent
    /// compatibility identity, or a process identity without a disk cache);
    /// the adapter appends its geometry as C++ does.
    pub(crate) fn new(
        exec: Arc<Mutex<Exec<D>>>,
        draft: Option<Arc<D::Shared>>,
        state_bytes: usize,
        config: ModelConfig,
        context: u32,
        max_prompt_batch: usize,
        identity: Identity,
    ) -> Result<Self, String> {
        if identity.is_empty() {
            return Err("invalid Qwen adapter configuration".into());
        }
        let layout = Layout::new(&config, context)?;
        let mut identity = identity;
        let mut put = |value: u64| identity.extend_from_slice(&value.to_le_bytes());
        put(COMPONENT_PAYLOAD_VERSION);
        put(u64::from(context));
        put(PRODUCTION_POLICY_FINGERPRINT);
        for value in [
            config.num_layers,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.vocab_size,
            config.full_attention_interval,
            config.ssm_conv_kernel,
            config.ssm_state_size,
            config.ssm_group_count,
            config.ssm_time_step_rank,
            config.ssm_inner_size,
        ] {
            put(u64::from(value));
        }
        let mut components = layout.components().to_vec();
        let mut mtp_planes = None;
        let shared = draft.as_deref();
        if let Some(dflash) = shared.and_then(D::dflash_shared) {
            if dflash.config.max_context != context {
                return Err("draft context differs from target context".into());
            }
            let d = &dflash.model.config;
            let mut add = |part: Part, bytes: usize, layer: u32| {
                let id = components.len() as u32 + 1;
                components.push(Component {
                    descriptor: ComponentDescriptor::private(id, 1, bytes),
                    part,
                    layer,
                });
            };
            add(Part::DraftMetadata, METADATA_BYTES, 0);
            let ring = context.min(d.sliding_window) as usize * d.kv_size() * 4;
            for layer in 0..d.num_layers {
                add(Part::DraftKey, ring, layer);
                add(Part::DraftValue, ring, layer);
            }
            add(
                Part::DraftFeatures,
                8 * d.target_layer_ids.len() * d.hidden_size as usize * 4,
                0,
            );
            // `--draft-tokens` as configured, before the draft's block clamp
            // (`QwenDFlashGpuDraftConfig::max_draft_tokens`).
            put(u64::from(dflash.max_draft_tokens));
            put(dflash.config.policy as u64);
            put(u64::from(d.sliding_window));
            put(u64::from(d.num_layers));
            for &layer in &d.target_layer_ids {
                put(u64::from(layer));
            }
        }
        if let Some(mtp) = shared.and_then(D::mtp_shared) {
            if mtp.config.max_context != context {
                return Err("invalid Qwen MTP adapter configuration".into());
            }
            let m = mtp.model.config();
            // The FP32 cache planes are authoritative; rows are
            // token/head/channel.
            let row = m.num_key_value_heads as usize * m.head_dim as usize * 4;
            let mut add = |part: Part, row: usize, state: usize| {
                let id = components.len() as u32 + 1;
                components.push(Component {
                    descriptor: ComponentDescriptor {
                        id: ComponentId(id),
                        layout_version: 1,
                        kind: if row != 0 {
                            ComponentKind::AppendRows
                        } else {
                            ComponentKind::PrivateState
                        },
                        row_bytes: row,
                        rows_per_chunk: if row != 0 { ROWS_PER_CHUNK } else { 0 },
                        state_bytes: state,
                        window_rows: 0,
                    },
                    part,
                    layer: 0,
                });
            };
            add(Part::MtpMetadata, 0, METADATA_BYTES);
            add(Part::MtpHidden, 0, m.hidden_size as usize * 4);
            add(Part::MtpKey, row, 0);
            add(Part::MtpValue, row, 0);
            put(MTP_IDENTITY_TAG);
            put(u64::from(mtp.config.max_draft_tokens));
            put(u64::from(mtp.config.prime_chunk));
            put(u64::from(m.num_key_value_heads));
            put(u64::from(m.head_dim));
            put(u64::from(m.hidden_size));
            mtp_planes = Some(MtpPlanes {
                heads: m.num_key_value_heads as usize,
                head_dim: m.head_dim as usize,
                max_context: context as usize,
            });
        }
        let descriptors = components.iter().map(|c| c.descriptor).collect();
        let rows: Arc<[ComponentId]> = components
            .iter()
            .filter(|c| matches!(c.part, Part::Key | Part::Value))
            .map(|c| c.descriptor.id)
            .collect();
        let mtp_rows: Arc<[ComponentId]> = components
            .iter()
            .filter(|c| c.part.is_mtp_rows())
            .map(|c| c.descriptor.id)
            .collect();
        Ok(Self {
            exec,
            draft,
            state_bytes,
            config,
            max_prompt_batch,
            layout,
            components,
            descriptors,
            rows,
            mtp_rows,
            mtp_planes,
            identity,
        })
    }

    fn component(&self, id: ComponentId) -> CacheResult<&Component> {
        match id.0 {
            0 => Err(CacheError::InvalidArgument("invalid Qwen component ID")),
            value => self
                .components
                .get(value as usize - 1)
                .ok_or(CacheError::InvalidArgument("invalid Qwen component ID")),
        }
    }

    /// Index of an attention layer among the attention layers.
    fn attention_index(&self, layer: u32) -> usize {
        (layer / self.config.full_attention_interval) as usize
    }

    /// No proposal of the state's draft is waiting for feedback.
    fn proposing(state: &QwenState<D>) -> bool {
        state.verifier_ref().is_some_and(|verifier| {
            D::dflash(verifier).is_some_and(|draft| draft.proposal_active())
                || D::mtp(verifier).is_some_and(|mtp| mtp.proposal_active())
        })
    }

    /// No verification or proposal in progress (`Stable`).
    fn stable(&self, state: &QwenState<D>) -> CacheResult<()> {
        if !self.is_valid(state) || Self::proposing(state) {
            return Err(CacheError::Logic("Qwen capture requires a stable frontier"));
        }
        Ok(())
    }

    fn track(&self, state: &QwenState<D>, load: bool, completion: Completion) -> Completion {
        Completion::new(Box::new(Tracked {
            inner: completion,
            tracking: state.component.tracking.clone(),
            load,
            settled: false,
        }))
    }

    /// Counts a transfer about to be submitted; [`Self::track`] settles it.
    fn begin_transfer(&self, state: &QwenState<D>) {
        state
            .component
            .tracking
            .pending
            .fetch_add(1, Ordering::AcqRel);
    }

    fn abort_transfer(&self, state: &QwenState<D>, load: bool) {
        state
            .component
            .tracking
            .pending
            .fetch_sub(1, Ordering::AcqRel);
        if load {
            state
                .component
                .tracking
                .failed
                .store(true, Ordering::Release);
        }
    }

    /// Writes `bytes[offset..offset + destination.len()]` (host data) into
    /// `destination`.
    fn host_piece(bytes: &[u8], offset: usize, destination: &Region) -> CacheResult<Completion> {
        let end = offset
            .checked_add(destination.len())
            .filter(|&end| end <= bytes.len())
            .ok_or(CacheError::InvalidArgument("invalid Qwen private piece"))?;
        destination.copy_from(&bytes[offset..end])?;
        Ok(Completion::succeeded())
    }

    /// The host bytes of a host-side private component at a capture.
    fn host_component(
        &self,
        state: &QwenState<D>,
        part: Part,
        total: usize,
    ) -> CacheResult<Option<Vec<u8>>> {
        let no_draft = CacheError::Logic("Qwen state has no draft");
        Ok(match part {
            Part::Metadata => {
                let mut metadata = Metadata {
                    version: 1,
                    position: state.position_u32(),
                    logits_valid: u32::from(state.logits_valid()),
                    ..Metadata::default()
                };
                if let Some(next) = state.session_ref().next_token() {
                    metadata.has_next = 1;
                    metadata.next = next;
                }
                if let Some(prompt) = state.session_ref().vision_prompt() {
                    let identity = prompt.identity_for_prefix(state.position());
                    if !identity.is_empty() {
                        if identity.len() != 32 {
                            return Err(CacheError::Logic("invalid Qwen image identity"));
                        }
                        metadata.image_bytes = 32;
                        metadata.image.copy_from_slice(identity);
                    }
                }
                Some(metadata.encode().to_vec())
            }
            Part::Frontier => {
                let frontier = state.frontier_view();
                if !frontier.logits.is_empty()
                    && frontier.logits.len() != self.config.vocab_size as usize
                {
                    return Err(CacheError::Logic(
                        "Qwen frontier exceeds component capacity",
                    ));
                }
                Some(encode_frontier(&frontier, total).map_err(runtime)?)
            }
            Part::DraftMetadata => {
                let draft = state
                    .verifier_ref()
                    .and_then(|verifier| D::dflash(verifier))
                    .ok_or(no_draft)?;
                Some(encode_draft_metadata(&draft.component_state()).to_vec())
            }
            Part::DraftFeatures => {
                let draft = state
                    .verifier_ref()
                    .and_then(|verifier| D::dflash(verifier))
                    .ok_or(no_draft)?;
                let pending = draft.pending_features();
                if pending.len() * 4 > total {
                    return Err(CacheError::Logic(
                        "Qwen draft pending features exceed component capacity",
                    ));
                }
                let mut bytes = vec![0; total];
                for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(pending) {
                    *chunk = value.to_le_bytes();
                }
                Some(bytes)
            }
            Part::MtpMetadata => {
                let mtp = state
                    .verifier_ref()
                    .and_then(|verifier| D::mtp(verifier))
                    .ok_or(no_draft)?;
                Some(
                    MtpMetadata {
                        version: 1,
                        primed: u32::from(mtp.is_primed()),
                        rows: mtp.cursor(),
                    }
                    .encode()
                    .to_vec(),
                )
            }
            Part::MtpHidden => {
                let mtp = state
                    .verifier_ref()
                    .and_then(|verifier| D::mtp(verifier))
                    .ok_or(no_draft)?;
                if mtp.target_row().len() * 4 != total {
                    return Err(CacheError::Logic(
                        "Qwen MTP hidden row has an invalid width",
                    ));
                }
                // A reset draft's row is zero (`Reset` clears it in C++).
                (!mtp.is_primed()).then(|| vec![0; total])
            }
            _ => None,
        })
    }

    /// Copies MTP rows `first..end` of one plane between the head's
    /// head-major cache and token-major rows through a device staging buffer
    /// on the head's stream (the target's): the C++ adapter's per-head 2D
    /// copies, as one transfer.
    fn mtp_gather(
        &self,
        stream: &Stream,
        plane: DeviceSlice<'_, f32>,
        first: usize,
        end: usize,
    ) -> CacheResult<gufo_hip::DeviceBuffer<f32>> {
        let planes = self
            .mtp_planes
            .ok_or(CacheError::Logic("Qwen adapter has no MTP head"))?;
        let rows = end - first;
        let mut staging = stream.alloc::<f32>(rows * planes.row()).map_err(hip)?;
        for head in 0..planes.heads {
            let base = (head * planes.max_context + first) * planes.head_dim;
            stream
                .copy_2d(
                    plane.range(base..base + rows * planes.head_dim),
                    planes.head_dim,
                    staging.slice_mut(head * planes.head_dim..rows * planes.row()),
                    planes.row(),
                    planes.head_dim,
                    rows,
                )
                .map_err(hip)?;
        }
        Ok(staging)
    }
}

/// The stream whose work writes a captured buffer.
#[derive(Debug, Clone, Copy)]
enum Home {
    Model,
    Draft,
}

impl<D: ServeDraft> QwenAdapter<D> {
    /// A capture's copy of `source` into `destination`: settled already
    /// inside a capture ([`Adapter::begin_capture`]); otherwise in Gufo's
    /// order under the model lock ([`settled_download`]).
    fn download(
        &self,
        state: &QwenState<D>,
        transfer: &mut TransferStream,
        source: DeviceSlice<'_, u8>,
        home: Home,
        destination: &Region,
    ) -> CacheResult<Completion> {
        self.begin_transfer(state);
        let submitted = if state.component.capture_settled() {
            transfer
                .download_settled(&[(source, destination.clone())])
                .map_err(hip)
        } else {
            let exec = lock(&self.exec);
            match home {
                Home::Model => settled_download(transfer, source, exec.model.stream(), destination)
                    .map_err(hip),
                Home::Draft => match exec.draft.as_ref().and_then(D::draft_stream) {
                    Some(stream) => {
                        settled_download(transfer, source, stream, destination).map_err(hip)
                    }
                    None => Err(CacheError::Logic("Qwen runner has no draft stream")),
                },
            }
        };
        match submitted {
            Ok(completion) => Ok(self.track(state, false, completion)),
            Err(error) => {
                self.abort_transfer(state, false);
                Err(error)
            }
        }
    }
}

impl<D: ServeDraft> Adapter for QwenAdapter<D> {
    type Slot = QwenState<D>;

    fn is_valid(&self, state: &QwenState<D>) -> bool {
        state.component.is_valid()
    }

    fn backing_plan(&self, ram_bytes: usize) -> Vec<BackingClass> {
        self.layout.backing_plan(ram_bytes)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            continuation: true,
            persistent_encoding: true,
            shared_restore: false,
        }
    }

    fn components(&self) -> &[ComponentDescriptor] {
        &self.descriptors
    }

    fn compatibility_identity(&self) -> Identity {
        self.identity.clone()
    }

    fn create_slot(&self, guard: SlotGuard<QwenState<D>>) -> CacheResult<QwenState<D>> {
        let mut state = new_state(&self.exec, self.draft.as_deref(), self.state_bytes)
            .map_err(|e| CacheError::Runtime(e.to_string()))?;
        state.component.guard = Some(SlotGuardHandle {
            guard,
            rows: self.rows.clone(),
            mtp_rows: self.mtp_rows.clone(),
            context: self.layout.context(),
        });
        Ok(state)
    }

    fn positions(&self, state: &QwenState<D>) -> Vec<ComponentPosition> {
        let position = state.position() as Rows;
        // MTP rows count their own positions.
        let mtp = mtp_cursor(state).map_or(0, Rows::from);
        self.components
            .iter()
            .map(|c| ComponentPosition {
                id: c.descriptor.id,
                valid_rows: if c.part.is_mtp_rows() { mtp } else { position },
            })
            .collect()
    }

    fn plan_prefill(&self, _state: &QwenState<D>, first: Rows, end: Rows) -> Vec<Rows> {
        let mut first = first.min(end);
        let mut result = Vec::new();
        while first < end {
            first += (end - first).min(self.max_prompt_batch as Rows);
            result.push(first);
        }
        result
    }

    fn begin_restore(
        &self,
        state: &mut QwenState<D>,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        state.component.fence.clear();
        if !self.is_valid(state) || state.component.pending() {
            return Err(CacheError::Logic("Qwen slot is not ready for execution"));
        }
        if positions.len() != self.descriptors.len() {
            return Err(CacheError::InvalidArgument("incomplete Qwen frontiers"));
        }
        let mut ordered = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let mut matching = positions.iter().filter(|p| p.id == d.id);
            match (matching.next(), matching.next()) {
                (Some(p), None) => ordered.push(*p),
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "duplicate or missing Qwen frontier",
                    ));
                }
            }
        }
        let target = ordered[0].valid_rows;
        if target > Rows::from(self.layout.context())
            || self
                .components
                .iter()
                .zip(&ordered)
                .any(|(c, p)| match c.part.is_mtp_rows() {
                    true => p.valid_rows > target,
                    false => p.valid_rows != target,
                })
        {
            return Err(CacheError::InvalidArgument("inconsistent Qwen frontiers"));
        }
        // Preserve borrowers while the old rows are still readable.
        guard_all(state).map_err(|e| CacheError::Runtime(e.to_string()))?;
        {
            let exec = lock(&self.exec);
            exec.model
                .begin_component_restore(state.session_mut())
                .map_err(runtime)?;
            // The model stream is drained; the draft's may still run this
            // state's work. A fence that cannot be recorded stays clear, so
            // engine copies wait behind the lock instead.
            if state.component.restore_fence.record(&exec).is_err() {
                state.component.restore_fence.clear();
            }
        }
        state.begin_component_restore();
        let bytes = |part: Part| {
            self.components
                .iter()
                .find(|c| c.part == part)
                .map_or(0, |c| c.descriptor.state_bytes)
        };
        state.component.restore = Some(Restore {
            expected: ordered,
            coverage: vec![Vec::new(); self.descriptors.len()],
            metadata: vec![0; METADATA_BYTES],
            frontier: vec![0; bytes(Part::Frontier)],
            draft_metadata: vec![0; METADATA_BYTES],
            draft_features: vec![0; bytes(Part::DraftFeatures)],
            mtp_metadata: vec![0; METADATA_BYTES],
            mtp_hidden: vec![0; bytes(Part::MtpHidden)],
            settled: false,
        });
        Ok(())
    }

    /// Settles the model stream (and the draft's) once for the whole
    /// capture, under the model lock once: the capture's copies and borrowed
    /// rows then read the state without the lock and without waiting behind
    /// another session's work on the shared stream. The cache holds the
    /// state until it drops the scope, so no work for it is queued meanwhile.
    fn begin_capture(&self, state: &QwenState<D>) -> CacheResult<CaptureScope> {
        // The state's own work, fenced after its last runner call; other
        // sessions may run meanwhile. Without the fences, everything queued
        // on the shared streams, behind the runner's lock.
        let settled = match state.component.fence.settle() {
            Some(settled) => settled.map_err(hip)?,
            None => {
                let exec = lock(&self.exec);
                if let Some(draft) = exec.draft.as_ref().and_then(D::draft_stream) {
                    draft.synchronize().map_err(hip)?;
                }
                Settled::new(exec.model.stream()).map_err(hip)?
            }
        };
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
        state: &QwenState<D>,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if destination.len() != self.component(id)?.descriptor.state_bytes {
            return Err(CacheError::InvalidArgument("incorrect Qwen private buffer"));
        }
        self.capture_private_piece(state, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        state: &QwenState<D>,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        self.stable(state)?;
        let component = *self.component(id)?;
        let total = component.descriptor.state_bytes;
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || destination.len() > total - offset
        {
            return Err(CacheError::InvalidArgument("invalid Qwen private piece"));
        }
        if destination.is_empty() {
            return Ok(Completion::succeeded());
        }
        if let Some(bytes) = self.host_component(state, component.part, total)? {
            return Self::host_piece(&bytes, offset, destination);
        }
        let len = destination.len();
        let transfer = transfer(stream)?;
        let (source, home) = match component.part {
            Part::Logits => {
                if !state.logits_valid() {
                    destination.write(&mut |bytes| bytes.fill(0))?;
                    return Ok(Completion::succeeded());
                }
                (
                    state
                        .session_ref()
                        .logits_bytes(self.config.vocab_size as usize)
                        .map_err(runtime)?,
                    Home::Model,
                )
            }
            Part::Convolution | Part::Recurrent => (
                state
                    .session_ref()
                    .recurrent_layer(
                        component.part == Part::Recurrent,
                        self.config.ssm_layer_index(component.layer) as usize,
                    )
                    .map_err(runtime)?,
                Home::Model,
            ),
            Part::MtpHidden => (
                state
                    .verifier_ref()
                    .and_then(|verifier| D::mtp(verifier))
                    .ok_or(CacheError::Logic("Qwen state has no draft"))?
                    .target_row()
                    .cast::<u8>()
                    .ok_or(CacheError::Logic("MTP row is not byte addressable"))?,
                Home::Model,
            ),
            Part::DraftKey | Part::DraftValue => {
                let draft = state
                    .verifier_ref()
                    .and_then(|verifier| D::dflash(verifier))
                    .ok_or(CacheError::Logic("Qwen state has no draft"))?;
                let session = draft.session();
                let ring = session
                    .ring(component.part == Part::DraftValue, component.layer as usize)
                    .ok_or(CacheError::InvalidArgument("invalid Qwen draft ring"))?
                    .cast::<u8>()
                    .ok_or(CacheError::Logic("draft ring is not byte addressable"))?;
                let capacity = session.history_capacity().max(1) as usize;
                let valid = total / capacity
                    * (session.injected().min(session.history_capacity()) as usize);
                // The copy overwrites valid ring bytes; only the unused tail
                // needs canonical zeros, also in a piece across the boundary.
                let copied = if offset < valid {
                    len.min(valid - offset)
                } else {
                    0
                };
                if copied < len {
                    destination
                        .sub(copied, len - copied)?
                        .write(&mut |b| b.fill(0))?;
                }
                if copied == 0 {
                    return Ok(Completion::succeeded());
                }
                if offset + copied > ring.len() {
                    return Err(CacheError::InvalidArgument("invalid Qwen private piece"));
                }
                return self.download(
                    state,
                    transfer,
                    ring.range(offset..offset + copied),
                    Home::Draft,
                    &destination.sub(0, copied)?,
                );
            }
            _ => return Err(CacheError::InvalidArgument("invalid Qwen private piece")),
        };
        if offset + len > source.len() {
            return Err(CacheError::InvalidArgument("invalid Qwen private piece"));
        }
        self.download(
            state,
            transfer,
            source.range(offset..offset + len),
            home,
            destination,
        )
    }

    fn copy_rows_out(
        &self,
        state: &QwenState<D>,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if !self.is_valid(state) {
            return Err(CacheError::Logic("cannot read an invalid Qwen slot"));
        }
        let component = *self.component(id)?;
        let row = component.descriptor.row_bytes;
        let mtp = component.part.is_mtp_rows();
        // A reset or rewind lowers the MTP cursor before the rows above it
        // are rewritten, and each rewrite is guarded first. Preservation may
        // therefore read any allocated row; capture positions still come
        // from `positions`.
        let valid = if mtp {
            Rows::from(self.layout.context())
        } else {
            state.position() as Rows
        };
        if row == 0
            || first > end
            || end > valid
            || destination.len() != (end - first) as usize * row
        {
            return Err(CacheError::InvalidArgument("invalid Qwen row capture"));
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        let transfer = transfer(stream)?;
        if mtp && state.component.capture_settled() {
            // Inside a capture the head's planes are settled: one strided
            // copy per head into the token-major rows, without the model
            // stream or its lock (Gufo's per-head 2D copies).
            let plane = state
                .verifier_ref()
                .and_then(|verifier| D::mtp(verifier))
                .ok_or(CacheError::Logic("Qwen state has no draft"))?
                .head()
                .kv_plane(component.part == Part::MtpValue);
            let (ranges, width) = self.mtp_head_ranges(first as usize, end as usize)?;
            let planes = ranges
                .into_iter()
                .map(|range| {
                    (range.end <= plane.len())
                        .then(|| plane.range(range).cast::<u8>())
                        .flatten()
                        .ok_or(CacheError::Logic("MTP rows exceed the head's plane"))
                })
                .collect::<CacheResult<Vec<_>>>()?;
            self.begin_transfer(state);
            return match transfer.download_interleaved_settled(&planes, destination, width) {
                Ok(completion) => Ok(self.track(state, false, completion)),
                Err(error) => {
                    self.abort_transfer(state, false);
                    Err(hip(error))
                }
            };
        }
        if mtp {
            // The gather queues work on the model stream: under the model
            // lock, then settled on the host.
            let exec = lock(&self.exec);
            let plane = state
                .verifier_ref()
                .and_then(|verifier| D::mtp(verifier))
                .ok_or(CacheError::Logic("Qwen state has no draft"))?
                .head()
                .kv_plane(component.part == Part::MtpValue);
            let home = exec.model.stream();
            let staging = self.mtp_gather(home, plane, first as usize, end as usize)?;
            self.begin_transfer(state);
            let bytes = staging
                .as_slice()
                .cast::<u8>()
                .ok_or(CacheError::Logic("MTP staging is not byte addressable"))?;
            let submitted = settled_download(transfer, bytes, home, destination);
            drop(staging);
            drop(exec);
            return match submitted {
                Ok(completion) => Ok(self.track(state, false, completion)),
                Err(error) => {
                    self.abort_transfer(state, false);
                    Err(hip(error))
                }
            };
        }
        let source = state
            .session_ref()
            .kv_rows(
                component.part == Part::Value,
                self.attention_index(component.layer),
                first as usize,
                end as usize,
            )
            .map_err(runtime)?;
        self.download(state, transfer, source, Home::Model, destination)
    }

    fn borrow_rows_view(
        &self,
        state: &QwenState<D>,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Option<Region> {
        let component = self.component(id).ok()?;
        // The MTP planes are head-major FP32, so a token range is not
        // contiguous.
        if !self.is_valid(state)
            || component.descriptor.kind != ComponentKind::AppendRows
            || component.part.is_mtp_rows()
            || first >= end
            || end > state.position() as Rows
        {
            return None;
        }
        let rows = state
            .session_ref()
            .kv_rows(
                component.part == Part::Value,
                self.attention_index(component.layer),
                first as usize,
                end as usize,
            )
            .ok()?;
        // Gufo's `BorrowRowsView`: settled rows. Inside a capture the
        // capture's proof covers them; otherwise the model stream is
        // synchronized for this borrow, as C++ synchronizes the slot's
        // stream.
        let capture = state
            .component
            .capture
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(settled) = capture.as_ref() {
            return DeviceRows::lend(rows, settled).ok();
        }
        drop(capture);
        let exec = lock(&self.exec);
        let settled = Settled::new(exec.model.stream()).ok()?;
        DeviceRows::lend(rows, &settled).ok()
    }

    fn copy_rows_in(
        &self,
        state: &mut QwenState<D>,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        state.component.fence.clear();
        let Some(restore) = state.component.restore.as_ref() else {
            return Err(CacheError::Logic("Qwen load requires an unfailed restore"));
        };
        if state.component.failed {
            return Err(CacheError::Logic("Qwen load requires an unfailed restore"));
        }
        let result = (|| {
            let component = *self.component(id)?;
            let row = component.descriptor.row_bytes;
            let expected = restore.expected[id.0 as usize - 1].valid_rows;
            if row == 0
                || first > end
                || end > expected
                || source.len() != (end - first) as usize * row
            {
                return Err(CacheError::InvalidArgument("invalid Qwen row restore"));
            }
            Ok(component)
        })();
        let component = match result {
            Ok(component) => component,
            Err(error) => {
                state.component.failed = true;
                return Err(error);
            }
        };
        let row = component.descriptor.row_bytes;
        if let Some(restore) = state.component.restore.as_mut() {
            restore.coverage[id.0 as usize - 1].push((first as usize * row, end as usize * row));
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        let transfer = match load_transfer(stream) {
            Ok(transfer) => transfer,
            Err(error) => {
                state.component.failed = true;
                return Err(error);
            }
        };
        let submitted = if component.part.is_mtp_rows() {
            self.mtp_rows_in(state, component.part, first, end, source, transfer)
        } else {
            self.kv_rows_in(state, component, first, end, source, transfer)
        };
        match submitted {
            Ok(completion) => Ok(completion),
            Err(error) => {
                state.component.failed = true;
                Err(error)
            }
        }
    }

    fn load_private(
        &self,
        state: &mut QwenState<D>,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        state.component.fence.clear();
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic("Qwen load requires an unfailed restore"));
        }
        if source.len() != self.component(id)?.descriptor.state_bytes {
            state.component.failed = true;
            return Err(CacheError::InvalidArgument("incorrect Qwen private buffer"));
        }
        self.load_private_piece(state, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        state: &mut QwenState<D>,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        state.component.fence.clear();
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic("Qwen load requires an unfailed restore"));
        }
        let result = self.load_piece(state, id, offset, source, stream);
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn validate(
        &self,
        state: &mut QwenState<D>,
        positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        state.component.fence.clear();
        let Some(restore) = state.component.restore.take() else {
            return Err(CacheError::Logic(
                "Qwen validation requires an active restore",
            ));
        };
        let refused = |state: &mut QwenState<D>, restore: Restore| {
            state.component.restore = Some(restore);
            state.component.failed = true;
            Ok(false)
        };
        if state.component.failed
            || state.component.pending()
            || state.component.tracking.failed.load(Ordering::Acquire)
            || positions.len() != restore.expected.len()
        {
            return refused(state, restore);
        }
        for (i, expected) in restore.expected.iter().enumerate() {
            let d = &self.descriptors[i];
            let end = if d.row_bytes != 0 {
                expected.valid_rows as usize * d.row_bytes
            } else {
                d.state_bytes
            };
            if positions.iter().filter(|p| *p == expected).count() != 1
                || !covered(restore.coverage[i].clone(), end)
            {
                return refused(state, restore);
            }
        }
        let metadata = Metadata::decode(&restore.metadata);
        let vocab = self.config.vocab_size;
        let position = restore.expected[0].valid_rows;
        if metadata.version != 1
            || Rows::from(metadata.position) != position
            || metadata.logits_valid > 1
            || metadata.has_next > 1
            || (metadata.has_next != 0 && metadata.next >= vocab)
            || (metadata.image_bytes != 0 && metadata.image_bytes != 32)
        {
            return refused(state, restore);
        }
        let Some(frontier) = decode_frontier(&restore.frontier, vocab) else {
            return refused(state, restore);
        };
        let shared = self.draft.as_deref();
        let mut draft = None;
        if shared.and_then(D::dflash_shared).is_some() {
            let (version, primed, draft_state) = decode_draft_metadata(&restore.draft_metadata);
            let width = state
                .verifier_ref()
                .and_then(|verifier| D::dflash(verifier))
                .map_or(0, |draft| draft.feature_width());
            if (version != 1 && version != 2)
                || primed > 1
                || draft_state.injected > metadata.position
                || draft_state.pending_rows > 8
                || draft_state.pending_rows != metadata.position - draft_state.injected
                || (!draft_state.primed && metadata.position != 0)
                || !draft_state.lookup.valid(metadata.position as usize)
            {
                return refused(state, restore);
            }
            let pending: Vec<f32> = restore.draft_features
                [..draft_state.pending_rows as usize * width * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            draft = Some((draft_state, pending));
        }
        let mut mtp = None;
        if shared.and_then(D::mtp_shared).is_some() {
            let mtp_metadata = MtpMetadata::decode(&restore.mtp_metadata);
            let rows_match = self
                .components
                .iter()
                .zip(&restore.expected)
                .filter(|(c, _)| c.part.is_mtp_rows())
                .all(|(_, p)| p.valid_rows == Rows::from(mtp_metadata.rows));
            if !rows_match
                || mtp_metadata.version != 1
                || mtp_metadata.primed > 1
                || mtp_metadata.rows > metadata.position
                || (mtp_metadata.primed == 0 && mtp_metadata.rows != 0)
            {
                return refused(state, restore);
            }
            mtp = Some(mtp_metadata);
        }
        // The image layout of the restored prefix: the attached prompt's,
        // whose identity must match a checkpoint that consumed images.
        let prompt = state.session_ref().vision_prompt().cloned();
        let layout = match &prompt {
            Some(prompt) => {
                let identity = prompt.identity_for_prefix(metadata.position as usize);
                if metadata.image_bytes != 0 {
                    if identity.len() != 32 || identity != metadata.image {
                        return refused(state, restore);
                    }
                    Some(prompt.rope.clone())
                } else if identity.is_empty() {
                    // A text checkpoint before the request's first image:
                    // the suffix's embeddings and positions stay.
                    Some(prompt.rope.clone())
                } else {
                    None
                }
            }
            None if metadata.image_bytes != 0 => return refused(state, restore),
            None => None,
        };
        let finished = (|| -> Result<(), String> {
            let mut exec = lock(&self.exec);
            if let Some((draft_state, pending)) = draft {
                let (_, verifier) = state.parts_mut();
                D::dflash_mut(verifier.ok_or("Qwen state has no draft")?)
                    .ok_or("Qwen state has no DFlash2 draft")?
                    .restore_component(draft_state, pending)?;
                if let Some(stream) = exec.draft.as_ref().and_then(D::draft_stream) {
                    stream
                        .synchronize()
                        .map_err(|e| format!("Qwen draft restore: {e}"))?;
                }
            }
            if let Some(mtp_metadata) = mtp {
                let stream = exec.model.stream();
                let (_, verifier) = state.parts_mut();
                let draft = D::mtp_mut(verifier.ok_or("Qwen state has no draft")?)
                    .ok_or("Qwen state has no MTP draft")?;
                let hidden: Vec<f32> = restore
                    .mtp_hidden
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                if hidden.len() != draft.target_row().len() {
                    return Err("Qwen MTP hidden row has an invalid width".into());
                }
                stream
                    .upload(&hidden, draft.target_row_mut())
                    .map_err(|e| format!("Qwen MTP restore: {e}"))?;
                draft.restore_component(mtp_metadata.rows, mtp_metadata.primed != 0)?;
            }
            exec.model.finish_component_restore(
                state.session_mut(),
                (metadata.has_next != 0).then_some(metadata.next),
                layout.as_ref(),
            )?;
            // The target captures the draft's rows again, as a verifier
            // restore sets up (`RestoreSnapshot`), and a draft that keeps
            // the image positions follows the restored ones.
            if let (Some(shared), true) = (shared, state.verifier_ref().is_some()) {
                let Exec { model, draft } = &mut *exec;
                let stream_id = model.stream().id();
                let locked = draft.as_mut().ok_or("Qwen runner has no draft")?;
                let mut spec = D::exec(model, shared, locked);
                let (session, verifier) = state.parts_mut();
                D::capture(&mut spec, session)?;
                drop(spec);
                let _ = stream_id;
                if let Some(verifier) = verifier {
                    D::follow_session(verifier, exec.model.stream(), session)?;
                }
            }
            Ok(())
        })();
        if finished.is_err() {
            return refused(state, restore);
        }
        state.finish_component_restore(
            metadata.position as usize,
            metadata.logits_valid != 0,
            frontier,
        );
        Ok(true)
    }

    fn invalidate(&self, state: &mut QwenState<D>) -> bool {
        state.component.fence.clear();
        if state.component.pending() {
            return false;
        }
        release_rows(state);
        {
            let exec = lock(&self.exec);
            if exec.model.reset(state.session_mut()).is_err() {
                state.component.failed = true;
                return false;
            }
        }
        state.reset_for_component();
        state.component.restore = None;
        state.component.failed = false;
        state
            .component
            .tracking
            .failed
            .store(false, Ordering::Release);
        if let Some(handle) = state.component.guard.clone() {
            handle.guard.after_reset();
        }
        true
    }
}

impl<D: ServeDraft> QwenAdapter<D> {
    /// Loads target KV rows `first..end` straight into the cache.
    fn kv_rows_in(
        &self,
        state: &mut QwenState<D>,
        component: Component,
        first: Rows,
        end: Rows,
        source: &Region,
        transfer: &mut TransferStream,
    ) -> CacheResult<Completion> {
        let tracking = state.component.tracking.clone();
        let engine = transfer.on_engine();
        if engine {
            self.settle_restore(state)?;
        }
        let exec = (!engine).then(|| lock(&self.exec));
        let destination = state
            .session_mut()
            .kv_rows_mut(
                component.part == Part::Value,
                self.attention_index(component.layer),
                first as usize,
                end as usize,
            )
            .map_err(runtime)?;
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = restore_upload(
            transfer,
            source,
            destination,
            exec.as_ref().map(|exec| exec.model.stream()),
        )
        .map_err(|e| {
            tracking.pending.fetch_sub(1, Ordering::AcqRel);
            hip(e)
        });
        drop(exec);
        submitted.map(|completion| self.track(state, true, completion))
    }

    /// Loads MTP rows `first..end` into a staging buffer on the head's
    /// stream, which then scatters them into the head-major planes in that
    /// stream's order.
    fn mtp_rows_in(
        &self,
        state: &mut QwenState<D>,
        part: Part,
        first: Rows,
        end: Rows,
        source: &Region,
        transfer: &mut TransferStream,
    ) -> CacheResult<Completion> {
        if transfer.on_engine() {
            return self.mtp_rows_in_settled(state, part, first, end, source, transfer);
        }
        let planes = self
            .mtp_planes
            .ok_or(CacheError::Logic("Qwen adapter has no MTP head"))?;
        let rows = (end - first) as usize;
        let tracking = state.component.tracking.clone();
        let exec = lock(&self.exec);
        let home = exec.model.stream();
        let mut staging = home.alloc::<f32>(rows * planes.row()).map_err(hip)?;
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = staging
            .slice_mut(0..rows * planes.row())
            .cast::<u8>()
            .ok_or(CacheError::Logic("MTP staging is not byte addressable"))
            .and_then(|bytes| transfer.upload(source, bytes, home).map_err(hip));
        let completion = match submitted {
            Ok(completion) => completion,
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                return Err(error);
            }
        };
        let completion = self.track(state, true, completion);
        let (_, verifier) = state.parts_mut();
        let plane = verifier
            .and_then(|verifier| D::mtp_mut(verifier))
            .ok_or(CacheError::Logic("Qwen state has no draft"))?
            .head_mut()
            .kv_plane_mut(part == Part::MtpValue);
        let mut plane = plane;
        for head in 0..planes.heads {
            let base = (head * planes.max_context + first as usize) * planes.head_dim;
            home.copy_2d(
                staging.slice(head * planes.head_dim..rows * planes.row()),
                planes.row(),
                plane.reborrow().range(base..base + rows * planes.head_dim),
                planes.head_dim,
                planes.head_dim,
                rows,
            )
            .map_err(hip)?;
        }
        drop(exec);
        Ok(completion)
    }

    /// [`mtp_rows_in`](Self::mtp_rows_in) beside decode: once the state
    /// settled, one strided copy per head from the token-major rows into the
    /// head-major planes on the lease's stream, without the model stream or
    /// its lock (Gufo's per-head 2D copies).
    fn mtp_rows_in_settled(
        &self,
        state: &mut QwenState<D>,
        part: Part,
        first: Rows,
        end: Rows,
        source: &Region,
        transfer: &mut TransferStream,
    ) -> CacheResult<Completion> {
        self.settle_restore(state)?;
        let (ranges, width) = self.mtp_head_ranges(first as usize, end as usize)?;
        let tracking = state.component.tracking.clone();
        let (_, verifier) = state.parts_mut();
        let mut plane = verifier
            .and_then(|verifier| D::mtp_mut(verifier))
            .ok_or(CacheError::Logic("Qwen state has no draft"))?
            .head_mut()
            .kv_plane_mut(part == Part::MtpValue);
        // Disjoint, ascending ranges: split the plane once per head.
        let mut planes = Vec::with_capacity(ranges.len());
        let mut base = 0;
        for range in ranges {
            if range.start < base || range.end - base > plane.len() {
                return Err(CacheError::Logic("MTP rows exceed the head's plane"));
            }
            let (_, rest) = plane.split_at(range.start - base);
            let (piece, rest) = rest.split_at(range.end - range.start);
            planes.push(
                piece
                    .cast::<u8>()
                    .ok_or(CacheError::Logic("MTP plane is not byte addressable"))?,
            );
            plane = rest;
            base = range.end;
        }
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        match transfer.upload_interleaved_settled(source, planes, width) {
            Ok(completion) => Ok(self.track(state, true, completion)),
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                Err(hip(error))
            }
        }
    }

    /// The element ranges of rows `first..end` of each head of an MTP plane
    /// (head-major: one contiguous range per head, ascending), and the bytes
    /// of one head's row.
    fn mtp_head_ranges(
        &self,
        first: usize,
        end: usize,
    ) -> CacheResult<(Vec<std::ops::Range<usize>>, usize)> {
        let planes = self
            .mtp_planes
            .ok_or(CacheError::Logic("Qwen adapter has no MTP head"))?;
        if first > end || end > planes.max_context {
            return Err(CacheError::InvalidArgument("invalid Qwen MTP rows"));
        }
        let ranges = (0..planes.heads)
            .map(|head| {
                let base = (head * planes.max_context + first) * planes.head_dim;
                base..base + (end - first) * planes.head_dim
            })
            .collect();
        Ok((ranges, planes.head_dim * size_of::<f32>()))
    }

    fn load_piece(
        &self,
        state: &mut QwenState<D>,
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
            return Err(CacheError::InvalidArgument("invalid Qwen private piece"));
        }
        {
            let restore = state
                .component
                .restore
                .as_mut()
                .ok_or(CacheError::Logic("Qwen load requires an unfailed restore"))?;
            restore.coverage[id.0 as usize - 1].push((offset, offset + len));
            let host = match component.part {
                Part::Metadata => Some(&mut restore.metadata),
                Part::Frontier => Some(&mut restore.frontier),
                Part::DraftMetadata => Some(&mut restore.draft_metadata),
                Part::DraftFeatures => Some(&mut restore.draft_features),
                Part::MtpMetadata => Some(&mut restore.mtp_metadata),
                Part::MtpHidden => Some(&mut restore.mtp_hidden),
                _ => None,
            };
            if let Some(host) = host {
                if len != 0 {
                    source.copy_to(&mut host[offset..offset + len])?;
                }
                return Ok(Completion::succeeded());
            }
        }
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        let transfer = load_transfer(stream)?;
        let tracking = state.component.tracking.clone();
        let engine = transfer.on_engine();
        if engine {
            self.settle_restore(state)?;
        }
        let exec = (!engine).then(|| lock(&self.exec));
        let model = exec.as_ref().map(|exec| exec.model.stream());
        let vocab = self.config.vocab_size as usize;
        let submitted = match component.part {
            Part::Logits => {
                let target = state
                    .session_mut()
                    .logits_bytes_mut(vocab)
                    .map_err(runtime)?;
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                restore_upload(transfer, source, target.range(offset..offset + len), model)
            }
            Part::Convolution | Part::Recurrent => {
                let index = self.config.ssm_layer_index(component.layer) as usize;
                let target = state
                    .session_mut()
                    .recurrent_layer_mut(component.part == Part::Recurrent, index)
                    .map_err(runtime)?;
                // The component is the layer's whole slice: a covered
                // restore writes every byte the zero fill would have
                // (`Model::begin_component_restore`).
                if target.len() != total {
                    return Err(CacheError::Logic(
                        "Qwen recurrent layer differs from its component",
                    ));
                }
                if offset + len > target.len() {
                    return Err(CacheError::InvalidArgument("invalid Qwen private piece"));
                }
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                restore_upload(transfer, source, target.range(offset..offset + len), model)
            }
            Part::DraftKey | Part::DraftValue => {
                let home = match &exec {
                    Some(exec) => Some(
                        exec.draft
                            .as_ref()
                            .and_then(D::draft_stream)
                            .ok_or(CacheError::Logic("Qwen runner has no draft stream"))?,
                    ),
                    None => None,
                };
                let (_, verifier) = state.parts_mut();
                let ring = verifier
                    .and_then(|verifier| D::dflash_mut(verifier))
                    .ok_or(CacheError::Logic("Qwen state has no draft"))?
                    .session_mut()
                    .ring_mut(component.part == Part::DraftValue, component.layer as usize)
                    .ok_or(CacheError::InvalidArgument("invalid Qwen draft ring"))?
                    .cast::<u8>()
                    .ok_or(CacheError::Logic("draft ring is not byte addressable"))?;
                if offset + len > ring.len() {
                    return Err(CacheError::InvalidArgument("invalid Qwen private piece"));
                }
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                restore_upload(transfer, source, ring.range(offset..offset + len), home)
            }
            _ => return Err(CacheError::InvalidArgument("invalid Qwen private piece")),
        };
        drop(exec);
        match submitted {
            Ok(completion) => Ok(self.track(state, true, completion)),
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                Err(hip(error))
            }
        }
    }

    /// Before a restore's first copy on the copy engine, which no stream
    /// orders: waits on the host until the streams finished this state's
    /// work, fenced at the end of `begin_restore` (Gufo's engine lease drains
    /// its bound execution stream once). Other sessions may decode
    /// meanwhile. Without the fence, everything queued on the shared
    /// streams, behind the runner's lock.
    fn settle_restore(&self, state: &mut QwenState<D>) -> CacheResult<()> {
        let component = &mut state.component;
        let restore = component
            .restore
            .as_mut()
            .ok_or(CacheError::Logic("Qwen load requires an unfailed restore"))?;
        if restore.settled {
            return Ok(());
        }
        match component.restore_fence.settle() {
            Some(settled) => {
                settled.map_err(hip)?;
            }
            None => {
                let exec = lock(&self.exec);
                if let Some(draft) = exec.draft.as_ref().and_then(D::draft_stream) {
                    draft.synchronize().map_err(hip)?;
                }
                exec.model.stream().synchronize().map_err(hip)?;
            }
        }
        component.restore_fence.clear();
        restore.settled = true;
        Ok(())
    }
}
