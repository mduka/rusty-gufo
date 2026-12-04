//! The component-cache adapter of Inkling 2 Mini (`cache_adapter.{hpp,cpp}`,
//! `state_layout.cpp`'s `SessionStateAccess`) and the compatibility
//! identity of its checkpoints (runner.cpp, `BuildIdentity`).
//!
//! A checkpoint is the 64-byte metadata, the frontier logits and the 48
//! visits' convolution histories (private state), and per visit slot its K
//! and V rows: append rows for the eight full-attention slots, window rows
//! (the last 1,024) for the sliding-window rings (`state_layout`). With a
//! drafter attached before the adapter is made, the drafter's Markov vector
//! (private) and its context layers' K and V rows (components of "visits"
//! `48 + l`) follow, and the metadata holds the drafter context's bounds; a
//! restore keeps the drafter context only when it reaches the frontier.
//!
//! The adapter's slot is the runner's [`Inkling2State`]. Where the C++ slot
//! installs itself as the session's hooks and guards each ubatch's rows from
//! inside `Engine::Forward`, the runner guards the rows a step writes before
//! it takes the engine (the cache copies rows out of the slot from inside
//! the guard), and restores, resets and drops guard every row. The C++
//! copies synchronously on the engine's default stream; here every engine
//! call ends synchronized, so the copies are settled transfers on the
//! cache's stream, and pending transfers keep the slot from executing.
//!
//! An in-pass checkpoint (`PrefillThrough`) is exposed after the runner's
//! prefill step instead of inside it: a step is one ubatch, so the session's
//! rows are those the C++ consumer reads, and the step keeps the interior
//! checkpoints' convolution histories, Markov vectors, drafter contexts and
//! logits until the cache captured them ([`Engine::forward_through`]).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::{
    Adapter, BackingClass, Capabilities, CaptureScope, Completion, CompletionSignal,
    ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Error as CacheError,
    Identity, Region, Result as CacheResult, Rows, SlotGuard, Stream as CacheStream,
    TransferResult,
};
use gufo_hip::cache_backing::{DeviceRows, Settled, TransferStream};
use gufo_hip::{DeviceBuffer, DeviceSlice, DeviceSliceMut};
use sha2::{Digest, Sha256};

use crate::config::Inkling2Config;
use crate::engine::{CheckpointStorage, Engine, FrontierLogits, Session};
use crate::runner::Inkling2State;
use crate::state_layout::{
    Block, CONV_BYTES_PER_VISIT, DraftShape, KV_ROW_BYTES, META_BYTES, Part, ROWS_PER_CHUNK,
    StateComponent, StateLayout, StateMeta, VISITS,
};
use crate::text::gguf_meta::TokenizerData;

/// The state ABI the checkpoints and the identity name (`kStateAbi`).
pub const STATE_ABI: &str = "inkling2-hip-m2-v2";

/// One in-pass checkpoint a runner step reached (`PrefillCheckpoint` and its
/// block): the cache reads it after the step while the runner exposes it.
#[derive(Debug)]
pub(crate) struct Reached {
    /// The boundary's index in the step's request.
    pub index: usize,
    pub position: usize,
    /// Rows the pass wrote: a window ring holds rows from `valid_end - ring`.
    pub valid_end: usize,
    /// Its histories' place in the step's checkpoint storage.
    pub slot: Option<usize>,
    pub logits: Vec<f32>,
    pub block: Block,
}

/// A prefill step that reached in-pass checkpoints: they are exposed one by
/// one, then the step ends with what it consumed.
pub(crate) struct InPassStep {
    pub reached: Vec<Reached>,
    /// The checkpoints' histories, Markov vectors and drafter contexts by
    /// slot, the engine's until the step ends.
    pub storage: Option<CheckpointStorage>,
    pub consumed: usize,
    pub decode_ready: bool,
}

/// Outstanding transfers of a slot and whether a load failed.
#[derive(Debug, Default)]
struct Tracking {
    pending: AtomicUsize,
    failed: AtomicBool,
}

/// One submitted transfer, shared by its completion and the slot, which
/// waits for it before the slot's memory changes.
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
        let result = state.completion.take().map_or(TransferResult::Failed, |mut c| c.wait());
        state.result = Some(result);
        if self.load && result == TransferResult::Failed {
            self.tracking.failed.store(true, Ordering::Release);
        }
        self.tracking.pending.fetch_sub(1, Ordering::AcqRel);
        result
    }
}

/// The completion the cache holds; dropping it settles the transfer.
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

/// A restore in progress (`restoring`, `expected`, `coverage`, `meta`,
/// `logits`): rows count rows, private components bytes.
#[derive(Debug)]
struct Restore {
    expected: Vec<ComponentPosition>,
    coverage: Vec<Vec<(Rows, Rows)>>,
    meta: [u8; META_BYTES],
    logits: Vec<u8>,
}

/// The slot's guard with the row components it covers.
#[derive(Clone)]
struct SlotGuardHandle {
    guard: SlotGuard<Inkling2State>,
    /// Row components: ID, and whether it keeps every position.
    rows: Arc<[(ComponentId, bool)]>,
    context: u32,
    ring: u32,
}

/// The component side of an [`Inkling2State`] (`Inkling2Slot`).
#[derive(Default)]
pub(crate) struct ComponentSlot {
    guard: Option<SlotGuardHandle>,
    /// The engine that resets the slot when it is invalidated.
    engine: Option<Arc<Mutex<Engine>>>,
    tracking: Arc<Tracking>,
    jobs: Mutex<Vec<Arc<Job>>>,
    restore: Option<Restore>,
    /// A restore or an invalidation failed; cleared by invalidation.
    failed: bool,
    /// The reached checkpoint captures read (an index into the running
    /// step's [`InPassStep::reached`]).
    boundary: Option<usize>,
    /// While a capture holds the slot: the proof that the engine stream
    /// finished the slot's work, which the rows it lends need.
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
    /// A transfer of the slot has not settled.
    pub(crate) fn pending(&self) -> bool {
        self.tracking.pending.load(Ordering::Acquire) != 0
    }

    /// The reached checkpoint captures read.
    pub(crate) fn boundary(&self) -> Option<usize> {
        self.boundary
    }

    /// Exposes reached checkpoint `index` to captures, or ends the exposure
    /// after waiting for every transfer that reads it (`BoundaryView`'s
    /// scope).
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

/// Guards rows `[first, end)` a step of `state` writes, before the step
/// takes the engine (`BeforeWrite`): every row component's, and a window
/// ring's rows the new ones evict (`r - ring` for each new row `r`). A state
/// without a guard has nothing to preserve.
pub(crate) fn guard_writes(
    state: &Inkling2State,
    first: usize,
    end: usize,
) -> gufo_core::text::Result<()> {
    let slot = &state.component;
    let Some(handle) = slot.guard.clone() else {
        return Ok(());
    };
    if slot.restore.is_some()
        || slot.failed()
        || slot.pending()
        || slot.boundary.is_some()
        || state.paused.is_some()
    {
        return Err(gufo_core::text::Error::logic("inkling2 slot is not ready for execution"));
    }
    let (first, end, ring) = (first as Rows, end as Rows, Rows::from(handle.ring));
    for &(id, global) in handle.rows.iter() {
        if first < end {
            handle.guard.before_overwrite(state, id, first, end)?;
        }
        if !global && end > ring {
            let (a, b) = (first.max(ring) - ring, end - ring);
            if a < b {
                handle.guard.before_overwrite(state, id, a, b)?;
            }
        }
    }
    Ok(())
}

/// Guards every row before a restore replaces them (`GuardAll`).
pub(crate) fn guard_all(state: &Inkling2State) -> gufo_core::text::Result<()> {
    let slot = &state.component;
    let Some(handle) = slot.guard.clone() else {
        return Ok(());
    };
    let end = Rows::from(handle.context);
    for &(id, _) in handle.rows.iter() {
        handle.guard.before_overwrite(state, id, 0, end)?;
    }
    Ok(())
}

/// Preserves or retires every borrower before the rows go (`ReleaseAll`);
/// cannot refuse.
pub(crate) fn release_rows(state: &Inkling2State) {
    let Some(handle) = state.component.guard.clone() else {
        return;
    };
    let end = Rows::from(handle.context);
    for &(id, _) in handle.rows.iter() {
        handle.guard.before_release(state, id, 0, end);
    }
}

impl Drop for Inkling2State {
    fn drop(&mut self) {
        self.component.settle();
        // A step's checkpoint storage, and a paused pass's storage and spill
        // areas, go back to the engine; the rows the release preserves are
        // the live session's.
        if let Some(engine) = &self.component.engine {
            if let Some(storage) = self.pass.take().and_then(|pass| pass.storage) {
                lock(engine).return_checkpoint_storage(storage);
            }
            if self.session.paused() {
                lock(engine).release_pass(&mut self.session);
            }
        }
        release_rows(self);
    }
}

pub(crate) fn lock(engine: &Mutex<Engine>) -> MutexGuard<'_, Engine> {
    engine.lock().unwrap_or_else(PoisonError::into_inner)
}

fn hip(error: gufo_hip::HipError) -> CacheError {
    CacheError::Runtime(error.to_string())
}

fn transfer(stream: &mut dyn CacheStream) -> CacheResult<&mut TransferStream> {
    stream
        .downcast_mut::<TransferStream>()
        .ok_or(CacheError::InvalidArgument("Inkling 2 components need a HIP transfer stream"))
}

/// The ranges cover `[first, end)` without a gap (`Covered`).
fn covered(mut ranges: Vec<(Rows, Rows)>, first: Rows, end: Rows) -> bool {
    ranges.sort_unstable();
    let mut frontier = first;
    for (a, b) in ranges {
        if a > frontier {
            return false;
        }
        frontier = frontier.max(b);
    }
    frontier >= end
}

/// Bytes `[offset, offset + len)` of `values` as little-endian F32.
fn f32_bytes(values: &[f32], offset: usize, len: usize) -> Vec<u8> {
    let (first, last) = (offset / 4, (offset + len).div_ceil(4));
    let mut bytes = Vec::with_capacity((last - first) * 4);
    for value in &values[first..last] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let skip = offset - first * 4;
    bytes[skip..skip + len].to_vec()
}

/// The block a checkpoint's metadata names, when valid.
fn block_of(value: u32) -> Option<Block> {
    Some(match value {
        0 => Block::Idle,
        1 => Block::AfterHeader,
        2 => Block::Text,
        3 => Block::Thinking,
        4 => Block::Tool,
        5 => Block::ToolBody,
        _ => return None,
    })
}

/// The frontier a capture reads (`BoundaryView`): the live session, or an
/// in-pass checkpoint of the running step, whose rows are the session's and
/// whose histories and logits the step kept.
struct View<'a> {
    session: &'a Session,
    reached: Option<&'a Reached>,
    storage: Option<&'a CheckpointStorage>,
    block: Block,
}

impl View<'_> {
    fn position(&self) -> usize {
        self.reached.map_or(self.session.position(), |r| r.position)
    }

    /// Rows the session's rings hold up to.
    fn written(&self) -> usize {
        self.reached.map_or(self.session.position(), |r| r.valid_end)
    }
}

/// The Inkling 2 adapter (`Inkling2CacheAdapter`): the runner's engine, the
/// component layout and the identity.
pub struct Inkling2Adapter {
    engine: Arc<Mutex<Engine>>,
    layout: StateLayout,
    descriptors: Vec<ComponentDescriptor>,
    rows: Arc<[(ComponentId, bool)]>,
    identity: Identity,
    durable: bool,
    plan_step: usize,
    context: u32,
    ring: u32,
}

impl Inkling2Adapter {
    /// `identity`: canonical bytes covering weights, tokenizer and template,
    /// state ABI, KV dtype and the loop's hyper-parameters
    /// ([`compatibility_identity`]). `durable`: the identity is stable across
    /// processes (the artifact's fingerprint), so checkpoints may be
    /// persisted. `plan_step`: tokens of a planned prefill pass.
    pub fn new(
        engine: Arc<Mutex<Engine>>,
        identity: Identity,
        durable: bool,
        plan_step: usize,
    ) -> Result<Self, String> {
        if identity.is_empty() {
            return Err("inkling2 cache identity must not be empty".into());
        }
        if plan_step == 0 {
            return Err("inkling2 prefill plan step must be positive".into());
        }
        let (layout, context, ring) = {
            let e = lock(&engine);
            let layout = StateLayout::new(e.config(), e.ring_rows(), DraftShape::of(e.drafter()))?;
            (layout, e.max_context(), e.ring_rows())
        };
        let descriptors: Vec<_> = layout.components().iter().map(|c| c.descriptor).collect();
        let rows = layout
            .components()
            .iter()
            .filter(|c| c.descriptor.kind.has_rows())
            .map(|c| (c.descriptor.id, c.global))
            .collect();
        Ok(Self { engine, layout, descriptors, rows, identity, durable, plan_step, context, ring })
    }

    pub fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// The engine the adapter shares with its runner (`engine_for_test`).
    pub fn engine(&self) -> &Arc<Mutex<Engine>> {
        &self.engine
    }

    /// The slot's session for work run on the engine directly
    /// (`GetSession`), when the slot may execute. Such work is not guarded:
    /// the slot must lend no rows meanwhile.
    pub fn unguarded_session<'a>(
        &self,
        state: &'a mut Inkling2State,
    ) -> CacheResult<&'a mut Session> {
        self.ready(state)?;
        Ok(&mut state.session)
    }

    fn component(&self, id: ComponentId) -> CacheResult<&StateComponent> {
        self.layout
            .component(id)
            .map_err(|_| CacheError::InvalidArgument("invalid Inkling 2 component ID"))
    }

    /// A slot execution may continue: no restore, failure, transfer or
    /// prefill step in progress.
    fn ready(&self, state: &Inkling2State) -> CacheResult<()> {
        if !self.is_valid(state)
            || state.component.pending()
            || state.pass.is_some()
            || state.paused.is_some()
            || state.session.paused()
        {
            return Err(CacheError::Logic("inkling2 slot is not ready for execution"));
        }
        Ok(())
    }

    /// The frontier a capture of `state` reads; refuses a step in progress
    /// that exposes no checkpoint, and a verification not committed.
    fn view<'a>(&self, state: &'a Inkling2State) -> CacheResult<View<'a>> {
        if !self.is_valid(state) || state.session.verifying() {
            return Err(CacheError::Logic("cannot read an invalid Inkling 2 slot"));
        }
        // A paused pass wrote part of the session's rows.
        if state.paused.is_some() || state.session.paused() {
            return Err(CacheError::Logic("cannot read an Inkling 2 slot inside a prefill step"));
        }
        let session = &state.session;
        match (&state.pass, state.component.boundary) {
            (None, None) => {
                Ok(View { session, reached: None, storage: None, block: state.turn.block })
            }
            (Some(pass), Some(index)) => {
                let reached = pass
                    .reached
                    .get(index)
                    .ok_or(CacheError::Logic("inkling2 boundary outside the step"))?;
                Ok(View {
                    session,
                    reached: Some(reached),
                    storage: pass.storage.as_ref(),
                    block: reached.block,
                })
            }
            _ => Err(CacheError::Logic("cannot read an Inkling 2 slot inside a prefill step")),
        }
    }

    /// Tracks a transfer already counted in the slot's pending transfers;
    /// a failed submission of a load latches the slot's failure.
    fn track(
        &self,
        state: &Inkling2State,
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
            state: Mutex::new(JobState { completion: Some(completion), result: None }),
        });
        {
            let mut jobs = slot.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            jobs.retain(|job| !job.settled());
            jobs.push(job.clone());
        }
        Ok(Completion::new(Box::new(Signal(job))))
    }

    /// The device bytes of rows `[first, end)` of a K or V component, with
    /// each piece's byte offset in the component's buffer of those rows: a
    /// window ring wraps (`RowStream` and the ring arithmetic of `RowsOut`).
    fn row_ranges(
        &self,
        session: &Session,
        c: &StateComponent,
        first: Rows,
        end: Rows,
    ) -> CacheResult<Vec<(std::ops::Range<usize>, usize)>> {
        let rows = row_capacity(session, c)?;
        let (mut first, end) = (first, end);
        let mut out = Vec::new();
        if c.global {
            if end > rows {
                return Err(CacheError::InvalidArgument("inkling2: row range beyond capacity"));
            }
            if first < end {
                out.push((first as usize * KV_ROW_BYTES..end as usize * KV_ROW_BYTES, 0));
            }
            return Ok(out);
        }
        let mut at = 0;
        while first < end {
            let slot_row = first % rows;
            let n = (end - first).min(rows - slot_row);
            let bytes = n as usize * KV_ROW_BYTES;
            let start = slot_row as usize * KV_ROW_BYTES;
            out.push((start..start + bytes, at));
            at += bytes;
            first += n;
        }
        Ok(out)
    }

    fn rows_buffer<'a>(
        &self,
        session: &'a Session,
        c: &StateComponent,
    ) -> CacheResult<DeviceSlice<'a, u8>> {
        let slot = c.visit as usize;
        let value = c.part == Part::Value;
        let buffer = if slot < VISITS {
            let table = session.table();
            if value { table.v(slot).as_slice() } else { table.k(slot).as_slice() }
        } else {
            let (k, v) = draft_layer(session, slot)?;
            if value { v.as_slice() } else { k.as_slice() }
        };
        buffer.cast::<u8>().ok_or(CacheError::Logic("inkling2 rows are not byte addressable"))
    }

    /// The metadata of the frontier `view` reads (`Part::Meta`); with a
    /// drafter, the drafter context of the live session or of the reached
    /// checkpoint (`DraftOut`, the checkpoint's `draft_*`).
    fn meta_of(&self, view: &View<'_>) -> StateMeta {
        let mut m = StateMeta { ring_rows: self.ring, ..StateMeta::default() };
        let draft = match view.reached {
            Some(r) => {
                m.position = r.position as u64;
                m.block = r.block as u32;
                m.logits_valid = 1;
                r.slot.zip(view.storage).and_then(|(slot, storage)| storage.draft(slot))
            }
            None => {
                m.position = view.session.position() as u64;
                m.block = view.block as u32;
                m.logits_valid = u32::from(view.session.has_logits());
                view.session.draft_context()
            }
        };
        if self.layout.drafter()
            && let Some(d) = draft
        {
            m.draft_first = d.first as u64;
            m.draft_valid = d.valid as u64;
            m.draft_f_pos = d.f_pos.map_or(u64::MAX, |p| p as u64);
        }
        m
    }

    fn load_piece(
        &self,
        state: &mut Inkling2State,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let c = *self.component(id)?;
        let total = c.descriptor.state_bytes;
        let len = source.len();
        if c.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument("invalid Inkling 2 private piece"));
        }
        let Some(restore) = state.component.restore.as_mut() else {
            return Err(CacheError::Logic("Inkling 2 load requires an unfailed restore"));
        };
        if len != 0 {
            restore.coverage[id.0 as usize - 1].push((offset as Rows, (offset + len) as Rows));
        }
        match c.part {
            Part::Meta => {
                source.copy_to(&mut restore.meta[offset..offset + len])?;
                return Ok(Completion::succeeded());
            }
            Part::Logits => {
                source.copy_to(&mut restore.logits[offset..offset + len])?;
                return Ok(Completion::succeeded());
            }
            Part::Conv | Part::DraftF => {}
            _ => return Err(CacheError::InvalidArgument("component is not private state")),
        }
        // The drafter context is dropped until the restore validates
        // (`ConvVisitIn`, `DraftFIn`).
        state.session.drop_draft_context();
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        if c.part == Part::DraftF {
            let transfer = transfer(stream)?;
            let destination = state
                .session
                .draft_mut()
                .ok_or(CacheError::InvalidArgument("inkling2: no drafter state to restore"))?
                .f
                .as_mut_slice()
                .cast::<u8>()
                .ok_or(CacheError::Logic("inkling2 drafter state is not byte addressable"))?
                .range(offset..offset + len);
            state.component.tracking.pending.fetch_add(1, Ordering::AcqRel);
            let submitted = transfer.upload_settled(vec![(source.sub(0, len)?, destination)]);
            return self.track(state, true, submitted);
        }
        // The piece's part of each visit's history (`ConvVisitIn`), one
        // submission: the lease seals with its completion.
        let transfer = transfer(stream)?;
        let mut histories: Vec<Option<_>> =
            state.session.table_mut().histories_mut().into_iter().map(Some).collect();
        let mut pieces = Vec::new();
        let mut done = 0;
        while done < len {
            let at = offset + done;
            let (visit, inner) = (at / CONV_BYTES_PER_VISIT, at % CONV_BYTES_PER_VISIT);
            let n = (len - done).min(CONV_BYTES_PER_VISIT - inner);
            let destination = histories
                .get_mut(visit)
                .and_then(Option::take)
                .ok_or(CacheError::Logic("inkling2 history piece outside the visits"))?
                .cast::<u8>()
                .ok_or(CacheError::Logic("inkling2 histories are not byte addressable"))?
                .range(inner..inner + n);
            pieces.push((source.sub(done, n)?, destination));
            done += n;
        }
        state.component.tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.upload_settled(pieces);
        self.track(state, true, submitted)
    }
}

impl Adapter for Inkling2Adapter {
    type Slot = Inkling2State;

    fn is_valid(&self, state: &Inkling2State) -> bool {
        state.component.restore.is_none() && !state.component.failed()
    }

    fn backing_plan(&self, ram_bytes: usize) -> Vec<BackingClass> {
        self.layout.backing_plan(ram_bytes)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            continuation: true,
            persistent_encoding: self.durable,
            shared_restore: false,
        }
    }

    fn components(&self) -> &[ComponentDescriptor] {
        &self.descriptors
    }

    fn compatibility_identity(&self) -> Identity {
        self.identity.clone()
    }

    fn create_slot(&self, guard: SlotGuard<Inkling2State>) -> CacheResult<Inkling2State> {
        let session =
            lock(&self.engine).new_session().map_err(|e| CacheError::Runtime(e.to_string()))?;
        let mut state = Inkling2State::new(session);
        state.component.engine = Some(self.engine.clone());
        state.component.guard = Some(SlotGuardHandle {
            guard,
            rows: self.rows.clone(),
            context: self.context,
            ring: self.ring,
        });
        Ok(state)
    }

    fn positions(&self, state: &Inkling2State) -> Vec<ComponentPosition> {
        match self.view(state) {
            Ok(view) => self.layout.positions(view.position() as Rows),
            Err(_) => Vec::new(),
        }
    }

    fn plan_prefill(&self, state: &Inkling2State, first: Rows, end: Rows) -> Vec<Rows> {
        if !self.is_valid(state) || first > end || end > Rows::from(self.context) {
            return Vec::new();
        }
        let mut first = first;
        let mut plan = Vec::new();
        while first < end {
            first += (end - first).min(self.plan_step as Rows);
            plan.push(first);
        }
        plan
    }

    fn prefill_checkpoint_positions(
        &self,
        state: &Inkling2State,
        boundary: Rows,
    ) -> Vec<ComponentPosition> {
        if self.ready(state).is_err()
            || boundary <= state.session.position() as Rows
            || boundary > Rows::from(self.context)
        {
            return Vec::new();
        }
        self.layout.positions(boundary)
    }

    fn begin_restore(
        &self,
        state: &mut Inkling2State,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        if state.component.restore.is_some()
            || state.component.failed()
            || state.component.pending()
            || state.pass.is_some()
            || state.paused.is_some()
            || state.session.paused()
        {
            return Err(CacheError::Logic("Inkling 2 slot is not ready for a restore"));
        }
        if positions.len() != self.descriptors.len() {
            return Err(CacheError::InvalidArgument("incomplete Inkling 2 restore positions"));
        }
        let mut ordered = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let mut matching = positions.iter().filter(|p| p.id == d.id);
            match (matching.next(), matching.next()) {
                (Some(p), None) => ordered.push(*p),
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "missing or duplicate Inkling 2 frontier",
                    ));
                }
            }
        }
        let target = ordered[0].valid_rows;
        if target > Rows::from(self.context) {
            return Err(CacheError::InvalidArgument("Inkling 2 frontier exceeds the context"));
        }
        if ordered != self.layout.positions(target) {
            return Err(CacheError::InvalidArgument("inconsistent Inkling 2 component frontiers"));
        }
        // Guard every range that will be replaced while the old state is
        // still readable.
        guard_all(state).map_err(|e| CacheError::Runtime(e.to_string()))?;
        state
            .session
            .prepare_restore(target as usize)
            .map_err(|e| CacheError::Runtime(e.to_string()))?;
        state.component.restore = Some(Restore {
            expected: ordered,
            coverage: vec![Vec::new(); self.descriptors.len()],
            meta: [0; META_BYTES],
            logits: vec![0; self.layout.logits_bytes()],
        });
        Ok(())
    }

    /// One synchronization of the engine stream proves the capture's lent
    /// rows settled; the copies are settled already (the runner's calls end
    /// synchronized). The cache holds the slot until it drops the scope.
    fn begin_capture(&self, state: &mut Inkling2State) -> CacheResult<CaptureScope> {
        let settled = Settled::new(lock(&self.engine).stream()).map_err(hip)?;
        *state.component.capture.lock().unwrap_or_else(PoisonError::into_inner) = Some(settled);
        Ok(CaptureScope::new(CaptureEnd(state.component.capture.clone())))
    }

    fn capture_private(
        &self,
        state: &Inkling2State,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let c = self.component(id)?;
        if c.descriptor.kind != ComponentKind::PrivateState
            || destination.len() != c.descriptor.state_bytes
        {
            return Err(CacheError::InvalidArgument("incorrect Inkling 2 private buffer"));
        }
        self.capture_private_piece(state, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        state: &Inkling2State,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let view = self.view(state)?;
        let c = *self.component(id)?;
        let total = c.descriptor.state_bytes;
        let len = destination.len();
        if c.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument("invalid Inkling 2 private capture range"));
        }
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        let device: DeviceSlice<'_, u8> = match c.part {
            Part::Meta => {
                destination.copy_from(&self.meta_of(&view).to_bytes()[offset..offset + len])?;
                return Ok(Completion::succeeded());
            }
            Part::Logits => {
                let host = match (view.reached, view.session.frontier_logits()) {
                    (Some(r), _) => Some(&r.logits[..]),
                    (None, FrontierLogits::Host(logits)) => Some(logits),
                    (None, FrontierLogits::None) => None,
                    (None, FrontierLogits::Device(logits)) => {
                        let bytes = logits
                            .cast::<u8>()
                            .ok_or(CacheError::Logic("inkling2 logits are not byte addressable"))?;
                        if bytes.len() != total {
                            None
                        } else {
                            let transfer = transfer(stream)?;
                            state.component.tracking.pending.fetch_add(1, Ordering::AcqRel);
                            let submitted = transfer.download_settled(&[(
                                bytes.range(offset..offset + len),
                                destination.clone(),
                            )]);
                            return self.track(state, false, submitted);
                        }
                    }
                };
                // Logits of another size serialize as zeros (`LogitsOut`).
                match host {
                    Some(logits) if logits.len() * 4 == total => {
                        destination.copy_from(&f32_bytes(logits, offset, len))?;
                    }
                    _ => destination.write(&mut |bytes| bytes.fill(0))?,
                }
                return Ok(Completion::succeeded());
            }
            Part::Conv => match (view.reached, view.storage) {
                (Some(r), Some(storage)) => {
                    let slot =
                        r.slot.ok_or(CacheError::Logic("inkling2 boundary has no histories"))?;
                    storage
                        .conv(slot)
                        .ok_or(CacheError::Logic("inkling2 boundary lost its histories"))?
                        .cast::<u8>()
                        .ok_or(CacheError::Logic("inkling2 histories are not byte addressable"))?
                        .range(offset..offset + len)
                }
                (Some(_), None) => {
                    return Err(CacheError::Logic("inkling2 boundary lost its histories"));
                }
                (None, _) => {
                    // Only the visits the piece touches (`ConvVisitOut`).
                    let table = view.session.table();
                    let mut pieces = Vec::new();
                    let mut done = 0;
                    while done < len {
                        let at = offset + done;
                        let (visit, inner) = (at / CONV_BYTES_PER_VISIT, at % CONV_BYTES_PER_VISIT);
                        let n = (len - done).min(CONV_BYTES_PER_VISIT - inner);
                        let history = table.history(visit).as_slice().cast::<u8>().ok_or(
                            CacheError::Logic("inkling2 histories are not byte addressable"),
                        )?;
                        pieces.push((history.range(inner..inner + n), destination.sub(done, n)?));
                        done += n;
                    }
                    let transfer = transfer(stream)?;
                    state.component.tracking.pending.fetch_add(1, Ordering::AcqRel);
                    let submitted = transfer.download_settled(&pieces);
                    return self.track(state, false, submitted);
                }
            },
            // An interior checkpoint's Markov vector, else the session's.
            Part::DraftF => {
                let kept = view
                    .reached
                    .and_then(|r| r.slot)
                    .zip(view.storage)
                    .and_then(|(slot, storage)| storage.draft_f(slot));
                let f = match kept {
                    Some(f) => f,
                    None => view
                        .session
                        .draft()
                        .ok_or(CacheError::InvalidArgument(
                            "inkling2: no drafter state to capture",
                        ))?
                        .f
                        .as_slice(),
                };
                f.cast::<u8>()
                    .ok_or(CacheError::Logic("inkling2 drafter state is not byte addressable"))?
                    .range(offset..offset + len)
            }
            _ => return Err(CacheError::InvalidArgument("component is not private state")),
        };
        let transfer = transfer(stream)?;
        state.component.tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.download_settled(&[(device, destination.clone())]);
        self.track(state, false, submitted)
    }

    fn copy_rows_out(
        &self,
        state: &Inkling2State,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let view = self.view(state)?;
        let c = *self.component(id)?;
        if !c.descriptor.kind.has_rows() {
            return Err(CacheError::InvalidArgument("component has no rows"));
        }
        let pos = view.position() as Rows;
        let written = view.written() as Rows;
        let ring = Rows::from(self.ring);
        let oldest = if c.global || written <= ring { 0 } else { written - ring };
        if first > end
            || end > pos
            || (first < end && first < oldest)
            || destination.len() != (end - first) as usize * KV_ROW_BYTES
        {
            return Err(CacheError::InvalidArgument("invalid Inkling 2 row capture"));
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        let buffer = self.rows_buffer(view.session, &c)?;
        let mut pieces = Vec::new();
        for (range, at) in self.row_ranges(view.session, &c, first, end)? {
            let n = range.len();
            pieces.push((buffer.range(range), destination.sub(at, n)?));
        }
        let transfer = transfer(stream)?;
        state.component.tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.download_settled(&pieces);
        self.track(state, false, submitted)
    }

    /// Global visits keep their rows at fixed addresses (demand-mapped
    /// regions): a checkpoint may keep their pages. Window rings wrap and
    /// are copied.
    fn borrow_rows_view(
        &self,
        state: &Inkling2State,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Option<Region> {
        let c = *self.component(id).ok()?;
        if !c.global || !c.descriptor.kind.has_rows() {
            return None;
        }
        let view = self.view(state).ok()?;
        if first >= end || end > view.position() as Rows {
            return None;
        }
        let rows = self
            .rows_buffer(view.session, &c)
            .ok()?
            .range(first as usize * KV_ROW_BYTES..end as usize * KV_ROW_BYTES);
        // Lent rows are settled: inside a capture by its proof, otherwise by
        // a synchronization of the engine stream for this borrow.
        let capture = state.component.capture.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(settled) = capture.as_ref() {
            return DeviceRows::lend(rows, settled).ok();
        }
        drop(capture);
        let settled = Settled::new(lock(&self.engine).stream()).ok()?;
        DeviceRows::lend(rows, &settled).ok()
    }

    fn copy_rows_in(
        &self,
        state: &mut Inkling2State,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed() {
            return Err(CacheError::Logic("Inkling 2 load requires an unfailed restore"));
        }
        // The drafter context is dropped until the restore validates
        // (`RowsIn`).
        state.session.drop_draft_context();
        let result = (|| {
            let c = *self.component(id)?;
            if !c.descriptor.kind.has_rows() {
                return Err(CacheError::InvalidArgument("component has no rows"));
            }
            let valid = state
                .component
                .restore
                .as_ref()
                .map_or(0, |r| r.expected[id.0 as usize - 1].valid_rows);
            let (lo, hi) = StateLayout::restore_range(&c.descriptor, valid);
            if first > end
                || end > hi
                || (first < end && first < lo)
                || source.len() != (end - first) as usize * KV_ROW_BYTES
            {
                return Err(CacheError::InvalidArgument("invalid Inkling 2 row restore"));
            }
            if first == end {
                return Ok(Completion::succeeded());
            }
            if c.global {
                // `BeginRestore` made the pages private.
                state
                    .session
                    .ensure_rows(end as usize)
                    .map_err(|e| CacheError::Runtime(e.to_string()))?;
            }
            let mut ranges = self.row_ranges(&state.session, &c, first, end)?;
            if let Some(restore) = state.component.restore.as_mut() {
                restore.coverage[id.0 as usize - 1].push((first, end));
            }
            let transfer = transfer(stream)?;
            let tracking = state.component.tracking.clone();
            // Destination pieces in buffer order.
            ranges.sort_unstable_by_key(|(range, _)| range.start);
            let mut sources = Vec::with_capacity(ranges.len());
            for (range, at) in &ranges {
                sources.push(source.sub(*at, range.len())?);
            }
            let lent = !source.is_host() && !transfer.on_engine();
            if lent && ranges.len() != 1 {
                return Err(CacheError::InvalidArgument("inkling2 lent rows of a window ring"));
            }
            let slot = c.visit as usize;
            let value = c.part == Part::Value;
            let buffer = if slot < VISITS {
                let views = state.session.table_mut().slot_mut(slot);
                if value { views.v } else { views.k }
            } else {
                let (k, v) = draft_layer_mut(&mut state.session, slot)?;
                if value { v.as_mut_slice() } else { k.as_mut_slice() }
            };
            let buffer = buffer
                .cast::<u8>()
                .ok_or(CacheError::Logic("inkling2 rows are not byte addressable"))?;
            let destinations = split_ranges(buffer, &ranges);
            tracking.pending.fetch_add(1, Ordering::AcqRel);
            let submitted = if lent {
                // Rows another slot lends were settled when lent; the copy
                // follows the destination's work on the engine stream.
                let engine = lock(&self.engine);
                let destination = destinations
                    .into_iter()
                    .next()
                    .ok_or(CacheError::Logic("inkling2 restore has no destination"))?;
                transfer.upload(source, destination, engine.stream())
            } else {
                transfer.upload_settled(sources.into_iter().zip(destinations).collect())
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
        state: &mut Inkling2State,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed() {
            return Err(CacheError::Logic("Inkling 2 load requires an unfailed restore"));
        }
        if source.len() != self.component(id)?.descriptor.state_bytes {
            state.component.failed = true;
            return Err(CacheError::InvalidArgument("incorrect Inkling 2 private buffer size"));
        }
        self.load_private_piece(state, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        state: &mut Inkling2State,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed() {
            return Err(CacheError::Logic("Inkling 2 load requires an unfailed restore"));
        }
        let result = self.load_piece(state, id, offset, source, stream);
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn validate(
        &self,
        state: &mut Inkling2State,
        positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        let Some(restore) = state.component.restore.take() else {
            return Err(CacheError::Logic("Inkling 2 validation requires an active restore"));
        };
        let refuse = |state: &mut Inkling2State, restore: Restore| {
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
            let (lo, hi) = StateLayout::restore_range(&self.descriptors[i], expected.valid_rows);
            if lo < hi && !covered(restore.coverage[i].clone(), lo, hi) {
                return refuse(state, restore);
            }
        }
        let target = restore.expected[0].valid_rows;
        let meta = StateMeta::from_bytes(&restore.meta);
        let block = block_of(meta.block);
        if meta.version != StateMeta::VERSION
            || meta.position != target
            || meta.ring_rows != self.ring
            || block.is_none()
            || meta.logits_valid > 1
            || (meta.logits_valid == 0 && target != 0)
        {
            return refuse(state, restore);
        }
        let logits = (meta.logits_valid == 1).then(|| {
            restore.logits.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
        });
        state.session.set_frontier(target as usize, logits);
        if self.layout.drafter() {
            state.session.draft_in(meta.draft_first, meta.draft_valid, meta.draft_f_pos);
        }
        state.turn.block = block.unwrap_or(Block::Idle);
        Ok(true)
    }

    fn invalidate(&self, state: &mut Inkling2State) -> bool {
        invalidate_slot(state)
    }
}

/// The K and V buffers of drafter layer `slot - VISITS`
/// (`SessionStateAccess::RowStream`).
fn draft_layer(
    session: &Session,
    slot: usize,
) -> CacheResult<(&DeviceBuffer<gufo_hip::F16>, &DeviceBuffer<gufo_hip::F16>)> {
    let l = slot - VISITS;
    let d = session
        .draft()
        .ok_or(CacheError::InvalidArgument("inkling2: no drafter layer for the visit"))?;
    match (d.k.get(l), d.v.get(l)) {
        (Some(k), Some(v)) => Ok((k, v)),
        _ => Err(CacheError::InvalidArgument("inkling2: no drafter layer for the visit")),
    }
}

fn draft_layer_mut(
    session: &mut Session,
    slot: usize,
) -> CacheResult<(&mut DeviceBuffer<gufo_hip::F16>, &mut DeviceBuffer<gufo_hip::F16>)> {
    let l = slot - VISITS;
    let d = session
        .draft_mut()
        .ok_or(CacheError::InvalidArgument("inkling2: no drafter layer for the visit"))?;
    match (d.k.get_mut(l), d.v.get_mut(l)) {
        (Some(k), Some(v)) => Ok((k, v)),
        _ => Err(CacheError::InvalidArgument("inkling2: no drafter layer for the visit")),
    }
}

/// Rows a K or V component's buffer holds: the context, or the ring's rows.
fn row_capacity(session: &Session, c: &StateComponent) -> CacheResult<Rows> {
    let slot = c.visit as usize;
    if slot < VISITS {
        return Ok(Rows::from(session.table().rows(slot)));
    }
    let d = session
        .draft()
        .ok_or(CacheError::InvalidArgument("inkling2: no drafter layer for the visit"))?;
    d.cap
        .get(slot - VISITS)
        .map(|&rows| rows as Rows)
        .ok_or(CacheError::InvalidArgument("inkling2: no drafter layer for the visit"))
}

/// Disjoint ascending byte ranges of `buffer` as separate slices.
fn split_ranges<'a>(
    mut buffer: DeviceSliceMut<'a, u8>,
    ranges: &[(std::ops::Range<usize>, usize)],
) -> Vec<DeviceSliceMut<'a, u8>> {
    let mut slices = Vec::with_capacity(ranges.len());
    let mut base = 0;
    for (range, _) in ranges {
        let (_, rest) = buffer.split_at(range.start - base);
        let (piece, rest) = rest.split_at(range.end - range.start);
        slices.push(piece);
        buffer = rest;
        base = range.end;
    }
    slices
}

/// Empties a cache slot (`Invalidate`): releases its borrowers, resets the
/// session and clears failures and restore state. False without change
/// while a transfer is pending or a checkpoint is exposed, or when the reset
/// failed.
pub(crate) fn invalidate_slot(state: &mut Inkling2State) -> bool {
    let Some(engine) = state.component.engine.clone() else {
        return false;
    };
    if state.component.pending() || state.component.boundary.is_some() {
        return false;
    }
    // A step's checkpoint storage goes back to the engine; the rows the
    // release preserves are the live session's.
    if let Some(storage) = state.pass.take().and_then(|pass| pass.storage) {
        lock(&engine).return_checkpoint_storage(storage);
    }
    // A paused pass's storage too; the reset releases the pass.
    state.paused = None;
    release_rows(state);
    let reset = lock(&engine).reset(&mut state.session);
    state.turn.block = Block::Idle;
    if reset.is_err() {
        state.component.failed = true;
        return false;
    }
    state.component.failed = false;
    state.component.tracking.failed.store(false, Ordering::Release);
    state.component.restore = None;
    if let Some(handle) = &state.component.guard {
        handle.guard.after_reset();
    }
    true
}

/// `std::ostream << double` (`%g`, six significant digits), as the C++
/// identity prints its floats.
fn general(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let scientific = format!("{value:.5e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: &str| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if (-4..6).contains(&exponent) {
        let decimals = (5 - exponent).max(0) as usize;
        trim(&format!("{value:.decimals$}"))
    } else {
        format!(
            "{}e{}{:02}",
            trim(mantissa),
            if exponent < 0 { '-' } else { '+' },
            exponent.unsigned_abs()
        )
    }
}

/// The canonical compatibility identity of the checkpoints (runner.cpp,
/// `BuildIdentity`; the text layout follows Gufo's
/// `src/models/qwen/continuation_identity.cpp`): everything that changes
/// what a restored checkpoint means. With the artifact's fingerprint (a disk
/// cache) it is stable across processes; otherwise `process` names this
/// process's engine, so a RAM-only cache never leaks across loads.
/// `drafter` is the attached drafter (a drafter's context rows are part of
/// the checkpoints): `dspark` or `dflash2` and its GGUF's fingerprint
/// (`None`: this process's).
pub fn compatibility_identity(
    tokenizer: &TokenizerData<'_>,
    c: &Inkling2Config,
    ring_rows: u32,
    ubatch: u32,
    fingerprint: Option<&str>,
    process: &str,
    drafter: Option<(&str, Option<&str>)>,
) -> Identity {
    let mut hasher = Sha256::new();
    let mut feed = |text: &[u8]| {
        hasher.update((text.len() as u64).to_le_bytes());
        hasher.update(text);
    };
    feed(tokenizer.model);
    feed(tokenizer.pre);
    for t in &tokenizer.tokens {
        feed(t);
    }
    for t in &tokenizer.token_types {
        feed(t.to_string().as_bytes());
    }
    for m in &tokenizer.merges {
        feed(m);
    }
    feed(tokenizer.chat_template);
    let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let artifact = match fingerprint {
        Some(fingerprint) => format!("{}:{fingerprint}", gufo_core::gguf_identity::SCHEME),
        None => format!("process:{process}"),
    };
    let speculative = match drafter {
        Some((kind, fingerprint)) => format!("{kind}:{}", fingerprint.unwrap_or("process")),
        None => "none".to_owned(),
    };
    let text = format!(
        "schema=inkling2-component-cache-v1\n\
         artifact_id={artifact}\n\
         tokenizer_template_sha256={digest}\n\
         template_impl=inkling2-cpp-renderer-v1\n\
         state_abi={STATE_ABI}\n\
         kv_dtype=f16\nconv_dtype=f32\nlogits_dtype=f32\nlogits_vocab={}\n\
         loop=phys:{} visits:{} core:{}-{} passes:{} swa_window:{} ring_rows:{ring_rows} \
         chunk_rows:{ROWS_PER_CHUNK}\n\
         numerics=ubatch:{ubatch} softcap:{} log_scale:{}/{} rms_eps:{}\n\
         adapters=none\n\
         speculative={speculative}\n",
        c.n_vocab_text,
        c.n_phys,
        c.n_visits,
        c.core_start,
        c.core_end,
        c.n_passes,
        c.n_swa,
        general(f64::from(c.logit_softcap)),
        c.log_scale_floor,
        general(f64::from(c.log_scale_alpha)),
        general(f64::from(c.rms_eps)),
    );
    text.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_ostream() {
        assert_eq!(general(30.0), "30");
        assert_eq!(general(f64::from(0.1f32)), "0.1");
        assert_eq!(general(f64::from(1e-6f32)), "1e-06");
        assert_eq!(general(1234567.0), "1.23457e+06");
    }

    #[test]
    fn coverage_needs_every_row() {
        assert!(covered(vec![(256, 512), (0, 256)], 0, 512));
        assert!(!covered(vec![(0, 255), (256, 512)], 0, 512));
        assert!(covered(vec![(300, 512)], 300, 512));
        assert_eq!(f32_bytes(&[1.0, 2.0], 2, 4), [0x80, 0x3f, 0x00, 0x00]);
    }
}
