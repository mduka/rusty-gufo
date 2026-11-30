//! The component-cache adapter of the Nemotron runner (the extension's
//! `continuation_{layout,adapter}.{hpp,cpp}`).
//!
//! A checkpoint is: the frontier's logits, a 16-byte metadata block, every
//! Mamba block's convolution and SSM state, every attention block's K and V
//! rows as append rows (256 rows per chunk, FP16 in token order) and, with
//! the LiLiCorr drafter, the drafter context's rings and anchor rows as one
//! private component. Component order, sizes, byte layouts and the
//! compatibility identity are the extension's, so Rust and C++ share a disk
//! cache directory.
//!
//! The adapter's slot is the runner's [`NemotronState`]. Like the
//! extension's adapter it lends no rows: captures copy them. The runner still
//! calls the slot's guard before every pass that writes rows, and restores,
//! resets and drops guard or release every row (`ContinuationHooks`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gufo_cache::{
    Adapter, BackingClass, Capabilities, Completion, CompletionSignal, ComponentDescriptor,
    ComponentId, ComponentKind, ComponentPosition, Error as CacheError, Identity, Region,
    Result as CacheResult, Rows, SlotGuard, Stream as CacheStream, TransferResult,
};
use gufo_core::text;
use gufo_hip::cache_backing::{TransferStream, cache_error};

use crate::config::{BlockType, Config};
use crate::drafter::DraftContext;
use crate::engine::{Model, PREFILL_CHUNK};
use crate::runner::NemotronState;

/// `kContinuationMetadataBytes`.
pub const METADATA_BYTES: usize = 16;
/// Rows per append-row chunk.
const ROWS_PER_CHUNK: Rows = 256;
/// `Metadata::version`.
const METADATA_VERSION: u32 = 1;

/// What a component holds (`ContinuationPart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Logits,
    Metadata,
    Conv,
    Ssm,
    /// Attention rows are final once written.
    Key,
    Value,
    /// The drafter's rings and anchor rows. Rings overwrite their slots, so
    /// they cannot be shared between checkpoints and are copied whole.
    Draft,
}

#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub descriptor: ComponentDescriptor,
    pub part: Part,
    pub layer: u32,
}

/// The state inventory shared by the adapter and its checks
/// (`ContinuationLayout`). IDs refer to this representation, never to an
/// allocation or serving slot.
#[derive(Debug, Clone)]
pub struct Layout {
    context: u32,
    components: Vec<Component>,
}

impl Layout {
    /// `draft_bytes` is the drafter context's state when sessions draft.
    pub fn new(c: &Config, context: u32, draft_bytes: Option<usize>) -> Result<Self, String> {
        if context == 0
            || c.blocks.len() != c.num_layers as usize
            || c.vocab_size == 0
            || c.attention_kv_dim() == 0
            || c.ssm_conv_kernel < 2
        {
            return Err("invalid Nemotron continuation geometry".into());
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
        add(Part::Logits, 0, c.vocab_size as usize * 4, 0);
        add(Part::Metadata, 0, METADATA_BYTES, 0);
        // FP16 rows.
        let kv_row = c.attention_kv_dim() as usize * 2;
        for (il, &block) in c.blocks.iter().enumerate() {
            let layer = il as u32;
            match block {
                BlockType::Mamba => {
                    add(
                        Part::Conv,
                        0,
                        (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize * 4,
                        layer,
                    );
                    add(
                        Part::Ssm,
                        0,
                        c.ssm_heads as usize
                            * c.ssm_head_dim() as usize
                            * c.ssm_state_size as usize
                            * 4,
                        layer,
                    );
                }
                BlockType::Attention => {
                    add(Part::Key, kv_row, 0, layer);
                    add(Part::Value, kv_row, 0, layer);
                }
                BlockType::Moe => {}
            }
        }
        if let Some(bytes) = draft_bytes {
            add(Part::Draft, 0, bytes, 0);
        }
        Ok(Self {
            context,
            components,
        })
    }

    pub fn components(&self) -> &[Component] {
        &self.components
    }

    pub fn context(&self) -> u32 {
        self.context
    }

    /// Every component at `position` rows.
    pub fn positions(&self, position: Rows) -> Vec<ComponentPosition> {
        self.components
            .iter()
            .map(|c| ComponentPosition {
                id: c.descriptor.id,
                valid_rows: position,
            })
            .collect()
    }

    pub fn private_bytes(&self) -> usize {
        self.components
            .iter()
            .map(|c| c.descriptor.state_bytes)
            .sum()
    }

    /// Exact row bytes at a frontier; a checkpoint adds
    /// [`private_bytes`](Self::private_bytes) to them.
    pub fn row_bytes(&self, position: Rows) -> usize {
        self.components
            .iter()
            .map(|c| c.descriptor.row_bytes * position as usize)
            .sum()
    }

    /// Rows and private state share the same committed pages
    /// (`BackingPlan`): contiguous page groups keep one payload owner and
    /// charge all slack.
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
}

/// `Metadata`: version, then the frontier's position; zeros to 16 bytes.
fn encode_metadata(position: u32) -> [u8; METADATA_BYTES] {
    let mut bytes = [0; METADATA_BYTES];
    bytes[0..4].copy_from_slice(&METADATA_VERSION.to_le_bytes());
    bytes[4..8].copy_from_slice(&position.to_le_bytes());
    bytes
}

fn decode_metadata(bytes: &[u8]) -> (u32, u32) {
    let word = |at: usize| {
        let mut word = [0; 4];
        word.copy_from_slice(&bytes[at..at + 4]);
        u32::from_le_bytes(word)
    };
    (word(0), word(4))
}

/// Outstanding transfers of a slot and whether a load failed
/// (`State::pending`, `State::failed`).
#[derive(Debug, Default)]
pub(crate) struct Tracking {
    pending: AtomicUsize,
    failed: AtomicBool,
}

/// A transfer counted in its slot's tracking until it settles; a failed load
/// latches the slot's failure even when the completion is only dropped
/// (`State::Job`).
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
/// coverage, metadata}`).
#[derive(Debug)]
pub(crate) struct Restore {
    expected: Vec<ComponentPosition>,
    coverage: Vec<Vec<(usize, usize)>>,
    metadata: [u8; METADATA_BYTES],
    /// The model's stream finished this state's work before the restore's
    /// first copy on the copy engine ([`NemotronAdapter::settle_restore`]).
    settled: bool,
}

/// The component side of a [`NemotronState`].
#[derive(Default)]
pub(crate) struct ComponentSlot {
    /// The slot's guard, with the attention components it covers; `None`
    /// until the adapter makes the state a slot.
    guard: Option<SlotGuardHandle>,
    tracking: Arc<Tracking>,
    restore: Option<Restore>,
    /// A restore or a load failed before submission; cleared by
    /// invalidation.
    failed: bool,
}

#[derive(Clone)]
struct SlotGuardHandle {
    guard: SlotGuard<NemotronState>,
    rows: Arc<[ComponentId]>,
    context: u32,
}

impl ComponentSlot {
    fn pending(&self) -> bool {
        self.tracking.pending.load(Ordering::Acquire) != 0
    }

    fn failed(&self) -> bool {
        self.failed || self.tracking.failed.load(Ordering::Acquire)
    }

    /// Restoring, failed or with a transfer in flight (`RequireIdle`).
    fn busy(&self) -> bool {
        self.restoring_or_failed() || self.pending()
    }

    /// Between `begin_restore` and its validation, or failed until
    /// invalidated.
    pub(crate) fn restoring_or_failed(&self) -> bool {
        self.restore.is_some() || self.failed()
    }

    /// Whether the cache owns this state (`SetContinuationHooks`).
    pub(crate) fn guarded(&self) -> bool {
        self.guard.is_some()
    }
}

fn not_ready() -> text::Error {
    text::Error::logic("Nemotron slot is not ready for execution")
}

fn guard_rows(state: &NemotronState, first: Rows, end: Rows) -> CacheResult<()> {
    let Some(handle) = state.component.guard.clone() else {
        return Ok(());
    };
    let end = end.min(Rows::from(handle.context));
    if first >= end {
        return Ok(());
    }
    for &id in handle.rows.iter() {
        handle.guard.before_overwrite(state, id, first, end)?;
    }
    Ok(())
}

/// Called before a pass writes attention rows `first..end` of `state`
/// (`BeforeWrite`); a session awaiting its reset guards every row first
/// (`BeforeReset`). A state the adapter did not create has nothing to
/// guard.
pub(crate) fn guard_writes(state: &NemotronState, first: usize, end: usize) -> text::Result<()> {
    let Some(handle) = &state.component.guard else {
        return Ok(());
    };
    if state.component.busy() {
        return Err(not_ready());
    }
    let (first, end) = if state.session().needs_reset() {
        (0, handle.context as usize)
    } else {
        (first, end)
    };
    guard_rows(state, first as Rows, end as Rows).map_err(text::Error::from)
}

/// Preserves or retires every borrower before the rows are released
/// (`Release`); cannot refuse.
pub(crate) fn release_rows(state: &NemotronState) {
    let Some(handle) = state.component.guard.clone() else {
        return;
    };
    for &id in handle.rows.iter() {
        handle
            .guard
            .before_release(state, id, 0, Rows::from(handle.context));
    }
}

/// `Invalidate`: false without changing the state while a transfer is
/// pending; otherwise the rows are released, the session reset to an empty
/// frontier and the guard told.
pub(crate) fn invalidate_slot(state: &mut NemotronState) -> bool {
    if state.component.pending() {
        return false;
    }
    release_rows(state);
    if state.session_mut().reset().is_err() {
        return false;
    }
    state.clear_frontier();
    state.component.failed = false;
    state.component.restore = None;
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

/// A capture's copy in Gufo's order: the session's stream is synchronized
/// on the host first, then the copy runs on the transfer stream with nothing
/// ordered behind it. The slot's guard keeps later writes behind the
/// completion (`guard_writes` refuses while it is pending). Joining `home`
/// after each copy instead would chain a capture's copies one after another
/// through `home`.
fn settled_download(
    transfer: &mut TransferStream,
    source: gufo_hip::DeviceSlice<'_, u8>,
    home: &gufo_hip::Stream,
    destination: &Region,
) -> Result<Completion, gufo_hip::HipError> {
    home.synchronize()?;
    transfer.download_settled(&[(source, destination.clone())])
}

fn transfer(stream: &mut dyn CacheStream) -> CacheResult<&mut TransferStream> {
    stream
        .downcast_mut::<TransferStream>()
        .ok_or(CacheError::InvalidArgument(
            "Nemotron components need a HIP transfer stream",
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

/// The Nemotron adapter (`ContinuationAdapter`): the runner's model, the
/// component inventory and the identity. The caller supplies the complete
/// artifact, tokenizer and template identity; the adapter adds its layout,
/// context and drafter presence.
pub struct NemotronAdapter {
    model: Arc<Model>,
    layout: Layout,
    descriptors: Vec<ComponentDescriptor>,
    rows: Arc<[ComponentId]>,
    identity: Identity,
}

impl NemotronAdapter {
    pub fn new(model: Arc<Model>, context: u32, identity: Identity) -> Result<Self, String> {
        let draft_bytes = model
            .drafter()
            .map(|drafter| DraftContext::state_bytes_for(drafter.config()));
        let layout = Layout::new(model.config(), context, draft_bytes)?;
        if identity.is_empty() {
            return Err("invalid Nemotron adapter configuration".into());
        }
        let mut identity = identity;
        let mut put = |value: u32| identity.extend_from_slice(&value.to_le_bytes());
        // Component layout version: F16 K/V rows, F32 Mamba states.
        put(1);
        put(context);
        // Drafter rings present.
        put(u32::from(model.drafter().is_some()));
        let descriptors = layout.components().iter().map(|c| c.descriptor).collect();
        let rows = layout
            .components()
            .iter()
            .filter(|c| c.descriptor.kind == ComponentKind::AppendRows)
            .map(|c| c.descriptor.id)
            .collect();
        Ok(Self {
            model,
            layout,
            descriptors,
            rows,
            identity,
        })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    fn component(&self, id: ComponentId) -> CacheResult<Component> {
        match id.0 {
            0 => Err(CacheError::InvalidArgument("invalid Nemotron component ID")),
            value => self
                .layout
                .components()
                .get(value as usize - 1)
                .copied()
                .ok_or(CacheError::InvalidArgument("invalid Nemotron component ID")),
        }
    }

    /// Submits a copy on the model's stream, under its lock, counted in
    /// `tracking` until it settles.
    fn submit(
        &self,
        tracking: &Arc<Tracking>,
        load: bool,
        copy: impl FnOnce(&gufo_hip::Stream) -> Result<Completion, gufo_hip::HipError>,
    ) -> CacheResult<Completion> {
        self.submit_with(tracking, load, || self.model.with_stream(copy))
    }

    /// Submits `copy`, counted in `tracking` until it settles.
    fn submit_with(
        &self,
        tracking: &Arc<Tracking>,
        load: bool,
        copy: impl FnOnce() -> Result<Completion, gufo_hip::HipError>,
    ) -> CacheResult<Completion> {
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        match copy() {
            Ok(completion) => Ok(Completion::new(Box::new(Tracked {
                inner: completion,
                tracking: tracking.clone(),
                load,
                settled: false,
            }))),
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                if load {
                    tracking.failed.store(true, Ordering::Release);
                }
                Err(cache_error(error))
            }
        }
    }

    /// The slot may be captured: valid, with no pass or encoding paused.
    fn stable(&self, state: &NemotronState) -> CacheResult<()> {
        if !self.is_valid(state) || state.paused_prefill() {
            return Err(CacheError::Logic(
                "cannot capture an invalid Nemotron frontier",
            ));
        }
        Ok(())
    }

    fn load_piece(
        &self,
        state: &mut NemotronState,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let component = self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = source.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument(
                "invalid Nemotron private piece",
            ));
        }
        let restore = state.component.restore.as_mut().ok_or(CacheError::Logic(
            "Nemotron load requires an unfailed restore",
        ))?;
        restore.coverage[id.0 as usize - 1].push((offset, offset + len));
        if component.part == Part::Metadata {
            if len != 0 {
                source.copy_to(&mut restore.metadata[offset..offset + len])?;
            }
            return Ok(Completion::succeeded());
        }
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        let transfer = transfer(stream)?;
        // Beside decode (a lease on the copy engine): settled copies without
        // the model's lock; otherwise in the model stream's order.
        let engine = transfer.on_engine();
        if engine {
            self.settle_restore(state)?;
        }
        let tracking = state.component.tracking.clone();
        let session = state.session_mut();
        let target = match component.part {
            Part::Logits => session.logits_bytes_mut(),
            Part::Conv | Part::Ssm => {
                session.recurrent_bytes_mut(component.part == Part::Ssm, component.layer as usize)
            }
            Part::Draft => session.draft_state_mut(),
            _ => None,
        }
        .filter(|target| target.len() == total)
        .ok_or(CacheError::Logic(
            "Nemotron session lacks a private component",
        ))?;
        if engine {
            return self.submit_with(&tracking, true, || {
                transfer.upload_settled(vec![(source.clone(), target.range(offset..offset + len))])
            });
        }
        self.submit(&tracking, true, |home| {
            transfer.upload(source, target.range(offset..offset + len), home)
        })
    }

    /// Before a restore's first copy on the copy engine, which no stream
    /// orders: waits on the host, once per restore, until the model's
    /// stream finished the work queued so far, this state's included. Other
    /// sessions decode meanwhile; later copies take no lock.
    fn settle_restore(&self, state: &mut NemotronState) -> CacheResult<()> {
        let restore = state.component.restore.as_mut().ok_or(CacheError::Logic(
            "Nemotron load requires an unfailed restore",
        ))?;
        if !restore.settled {
            self.model
                .with_stream(gufo_hip::Stream::synchronize)
                .map_err(cache_error)?;
            restore.settled = true;
        }
        Ok(())
    }
}

impl Adapter for NemotronAdapter {
    type Slot = NemotronState;

    fn is_valid(&self, state: &NemotronState) -> bool {
        state.component.restore.is_none()
            && !state.component.failed()
            && !state.session().needs_reset()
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

    fn create_slot(&self, guard: SlotGuard<NemotronState>) -> CacheResult<NemotronState> {
        let mut state = NemotronState::create(&self.model, self.layout.context())
            .map_err(|e| CacheError::Runtime(e.message().to_string()))?;
        state.component.guard = Some(SlotGuardHandle {
            guard,
            rows: self.rows.clone(),
            context: self.layout.context(),
        });
        Ok(state)
    }

    fn positions(&self, state: &NemotronState) -> Vec<ComponentPosition> {
        self.layout
            .positions(Rows::from(state.session().position()))
    }

    fn plan_prefill(&self, _state: &NemotronState, first: Rows, end: Rows) -> Vec<Rows> {
        let end = end.min(Rows::from(self.layout.context()));
        let mut first = first.min(end);
        let mut result = Vec::new();
        while first < end {
            first += (end - first).min(PREFILL_CHUNK as Rows);
            result.push(first);
        }
        result
    }

    fn begin_restore(
        &self,
        state: &mut NemotronState,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        if state.component.busy() {
            return Err(CacheError::Logic(
                "Nemotron slot is not ready for execution",
            ));
        }
        if positions.len() != self.descriptors.len() {
            return Err(CacheError::InvalidArgument(
                "incomplete Nemotron restore positions",
            ));
        }
        let mut ordered = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let mut matching = positions.iter().filter(|p| p.id == d.id);
            match (matching.next(), matching.next()) {
                (Some(p), None) => ordered.push(*p),
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "missing or duplicate Nemotron frontier",
                    ));
                }
            }
        }
        let target = ordered[0].valid_rows;
        if target > Rows::from(self.layout.context()) {
            return Err(CacheError::InvalidArgument(
                "Nemotron frontier exceeds context",
            ));
        }
        if ordered != self.layout.positions(target) {
            return Err(CacheError::InvalidArgument(
                "inconsistent Nemotron component frontiers",
            ));
        }
        // Guard all ranges while the original state is still readable; a
        // refusal leaves execution valid.
        guard_rows(state, 0, Rows::from(self.layout.context()))?;
        state.begin_component_restore();
        state.component.restore = Some(Restore {
            expected: ordered,
            coverage: vec![Vec::new(); self.descriptors.len()],
            metadata: [0; METADATA_BYTES],
            settled: false,
        });
        Ok(())
    }

    fn capture_private(
        &self,
        state: &NemotronState,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if destination.len() != self.component(id)?.descriptor.state_bytes {
            return Err(CacheError::InvalidArgument(
                "incorrect Nemotron private buffer size",
            ));
        }
        self.capture_private_piece(state, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        state: &NemotronState,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        self.stable(state)?;
        let component = self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = destination.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument(
                "invalid Nemotron private piece",
            ));
        }
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        let session = state.session();
        let source = match component.part {
            Part::Metadata => {
                let metadata = encode_metadata(session.position());
                destination.copy_from(&metadata[offset..offset + len])?;
                return Ok(Completion::succeeded());
            }
            // Every operation leaves the frontier's logits on the device.
            Part::Logits => session.logits_bytes(),
            Part::Conv | Part::Ssm => {
                session.recurrent_bytes(component.part == Part::Ssm, component.layer as usize)
            }
            Part::Draft => session.draft_state(),
            Part::Key | Part::Value => None,
        }
        .filter(|source| source.len() == total)
        .ok_or(CacheError::Logic(
            "Nemotron session lacks a private component",
        ))?;
        let transfer = transfer(stream)?;
        let completion = self.submit(&state.component.tracking, false, |home| {
            settled_download(
                transfer,
                source.range(offset..offset + len),
                home,
                destination,
            )
        })?;
        Ok(completion)
    }

    fn copy_rows_out(
        &self,
        state: &NemotronState,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if !self.is_valid(state) {
            return Err(CacheError::Logic("cannot read an invalid Nemotron slot"));
        }
        let component = self.component(id)?;
        let row = component.descriptor.row_bytes;
        if row == 0
            || first > end
            || end > Rows::from(state.session().position())
            || destination.len() != (end - first) as usize * row
        {
            return Err(CacheError::InvalidArgument("invalid Nemotron row capture"));
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        let source = state
            .session()
            .kv_rows(
                component.part == Part::Value,
                component.layer as usize,
                first as usize,
                end as usize,
            )
            .ok_or(CacheError::Logic("Nemotron session lacks attention rows"))?;
        let transfer = transfer(stream)?;
        self.submit(&state.component.tracking, false, |home| {
            settled_download(transfer, source, home, destination)
        })
    }

    fn copy_rows_in(
        &self,
        state: &mut NemotronState,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let Some(restore) = state.component.restore.as_mut() else {
            return Err(CacheError::Logic(
                "Nemotron load requires an unfailed restore",
            ));
        };
        if state.component.failed {
            return Err(CacheError::Logic(
                "Nemotron load requires an unfailed restore",
            ));
        }
        let checked = (|| {
            let component = self.component(id)?;
            let row = component.descriptor.row_bytes;
            if row == 0
                || first > end
                || end > restore.expected[id.0 as usize - 1].valid_rows
                || source.len() != (end - first) as usize * row
            {
                return Err(CacheError::InvalidArgument("invalid Nemotron row restore"));
            }
            restore.coverage[id.0 as usize - 1].push((first as usize * row, end as usize * row));
            Ok(component)
        })();
        let component = match checked {
            Ok(component) => component,
            Err(error) => {
                state.component.failed = true;
                return Err(error);
            }
        };
        if first == end {
            return Ok(Completion::succeeded());
        }
        let result = (|| {
            let transfer = transfer(stream)?;
            // Beside decode (a lease on the copy engine): settled copies
            // without the model's lock; otherwise in the model stream's order.
            let engine = transfer.on_engine();
            if engine {
                self.settle_restore(state)?;
            }
            let tracking = state.component.tracking.clone();
            let destination = state
                .session_mut()
                .kv_rows_mut(
                    component.part == Part::Value,
                    component.layer as usize,
                    first as usize,
                    end as usize,
                )
                .ok_or(CacheError::Logic("Nemotron session lacks attention rows"))?;
            if engine {
                return self.submit_with(&tracking, true, || {
                    transfer.upload_settled(vec![(source.clone(), destination)])
                });
            }
            self.submit(&tracking, true, |home| {
                transfer.upload(source, destination, home)
            })
        })();
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn load_private(
        &self,
        state: &mut NemotronState,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic(
                "Nemotron load requires an unfailed restore",
            ));
        }
        let size = self.component(id).map(|c| c.descriptor.state_bytes);
        if size.ok() != Some(source.len()) {
            state.component.failed = true;
            return Err(CacheError::InvalidArgument(
                "incorrect Nemotron private buffer size",
            ));
        }
        self.load_private_piece(state, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        state: &mut NemotronState,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic(
                "Nemotron load requires an unfailed restore",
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
        state: &mut NemotronState,
        positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        let Some(restore) = state.component.restore.take() else {
            return Err(CacheError::Logic(
                "Nemotron validation requires an active restore",
            ));
        };
        let refused = |state: &mut NemotronState, restore: Restore| {
            state.component.restore = Some(restore);
            state.component.failed = true;
            Ok(false)
        };
        if state.component.failed()
            || state.component.pending()
            || positions.len() != restore.expected.len()
        {
            return refused(state, restore);
        }
        for (i, expected) in restore.expected.iter().enumerate() {
            let d = &self.descriptors[i];
            let total = if d.row_bytes != 0 {
                expected.valid_rows as usize * d.row_bytes
            } else {
                d.state_bytes
            };
            if positions.iter().filter(|p| *p == expected).count() != 1
                || !covered(restore.coverage[i].clone(), total)
            {
                return refused(state, restore);
            }
        }
        let (version, position) = decode_metadata(&restore.metadata);
        if version != METADATA_VERSION || Rows::from(position) != restore.expected[0].valid_rows {
            return refused(state, restore);
        }
        state.session_mut().finish_component_restore(position);
        Ok(true)
    }

    fn invalidate(&self, state: &mut NemotronState) -> bool {
        invalidate_slot(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_round_trips() {
        let bytes = encode_metadata(1031);
        assert_eq!(bytes[..8], [1, 0, 0, 0, 7, 4, 0, 0]);
        assert!(bytes[8..].iter().all(|&b| b == 0));
        assert_eq!(decode_metadata(&bytes), (1, 1031));
    }

    #[test]
    fn coverage_needs_every_byte() {
        assert!(covered(vec![(4, 8), (0, 4)], 8));
        assert!(covered(vec![(0, 6), (2, 8)], 8));
        assert!(!covered(vec![(0, 3), (4, 8)], 8));
        assert!(!covered(vec![(0, 7)], 8));
        assert!(covered(Vec::new(), 0));
    }
}
