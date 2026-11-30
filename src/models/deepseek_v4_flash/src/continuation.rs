//! The component-cache adapter of DeepSeek V4 Flash (Gufo v0.34.0
//! `src/models/deepseek_v4_flash/continuation_{layout,adapter}.{hpp,cpp}`).
//!
//! A checkpoint is: the tokens as append rows, the last logits, a
//! 192-byte metadata block (position, DSpark coverage and the request's
//! controller state), per layer the sliding window and the compressor
//! frontiers, per compressed layer the compressed attention rows and, at
//! ratio 4, the indexer rows as append rows (one per `ratio` tokens), and
//! with DSpark every stage's window. Rows are final once emitted, so a
//! checkpoint inherits its parent's chunks; windows and frontiers change
//! every token and stay private. Component order, sizes, byte layouts and
//! the compatibility identity are C++'s, so Rust and C++ share a disk
//! cache directory.
//!
//! The adapter's slot is the runner's [`DeepSeekState`]. Rows a checkpoint
//! borrows stay in the session until its guard preserves them: the runner
//! calls it before every step that writes rows, and restores, resets and
//! drops guard every row (C++ `ContinuationHooks`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::{
    Adapter, BackingClass, Capabilities, Completion, CompletionSignal, ComponentDescriptor,
    ComponentId, ComponentKind, ComponentPosition, Error as CacheError, Identity, Region,
    Result as CacheResult, Rows, SlotGuard, Stream as CacheStream, TransferResult,
};
use gufo_hip::DeviceSlice;
use gufo_hip::cache_backing::TransferStream;

use crate::dspark_policy::RequestState;
use crate::engine::Engine;
use crate::graph::{ContinuationTensor, TensorRange, ratio};
use crate::runner::DeepSeekState;
use crate::shape::{N_HEAD_DIM, N_INDEXER_HEAD_DIM, N_LAYER, N_SWA, N_VOCAB};

/// `kContinuationMetadataBytes`.
pub const METADATA_BYTES: usize = 192;
/// A chunk should fill a backing page. Sparse layers compress 32x harder,
/// so their chunks cover a longer prefix than dense layers.
const DENSE_CHUNK_ROWS: Rows = 256;
const SPARSE_CHUNK_ROWS: Rows = 32;
const OVERLAPPED_RATIO: u32 = 4;

/// What a component holds (`ContinuationPart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Tokens,
    Logits,
    Metadata,
    /// Sliding window plus the compressor frontiers. Ring slots are
    /// overwritten and frontiers change every token, so neither can be
    /// shared between checkpoints.
    LayerState,
    /// Compressed rows are final once emitted, one per `ratio` tokens.
    AttentionRows,
    IndexerRows,
    DraftWindow,
}

/// One component and the layer, or DSpark stage, it belongs to
/// (`ContinuationComponent`).
#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub descriptor: ComponentDescriptor,
    pub part: Part,
    pub index: u32,
}

/// The model geometry a layout follows (`ContinuationGeometry`).
#[derive(Debug, Clone)]
pub struct Geometry {
    /// Per layer; zero has no compressor.
    pub ratios: Vec<u32>,
    pub head_dim: u32,
    pub indexer_head_dim: u32,
    pub window: u32,
    pub vocabulary: u32,
    pub draft_stages: u32,
}

impl Geometry {
    /// DeepSeek V4 Flash with `draft_stages` DSpark stages
    /// (`ModelGeometry`).
    pub fn model(draft_stages: u32) -> Self {
        Self {
            ratios: (0..N_LAYER).map(ratio).collect(),
            head_dim: N_HEAD_DIM,
            indexer_head_dim: N_INDEXER_HEAD_DIM,
            window: N_SWA,
            vocabulary: N_VOCAB,
            draft_stages,
        }
    }
}

/// Bytes of one compressor frontier tensor, values or scores
/// (`CompressorStateBytes`): overlapped compressors keep two windows of
/// twice the width.
pub fn compressor_state_bytes(ratio: u32, width: u32) -> usize {
    let overlap = if ratio == OVERLAPPED_RATIO { 2 } else { 1 };
    overlap * width as usize * overlap * ratio as usize * 4
}

/// The component inventory (`ContinuationLayout`). IDs refer to this
/// representation, never to an allocation or serving slot.
#[derive(Debug, Clone)]
pub struct Layout {
    geometry: Geometry,
    context: u32,
    components: Vec<Component>,
}

impl Layout {
    pub fn new(geometry: Geometry, context: u32) -> Result<Self, String> {
        let g = &geometry;
        if context == 0
            || g.ratios.is_empty()
            || g.head_dim == 0
            || g.indexer_head_dim == 0
            || g.window == 0
            || g.vocabulary == 0
        {
            return Err("invalid DeepSeek continuation geometry".into());
        }
        let mut components = Vec::new();
        let mut add = |part: Part, row: usize, chunk: Rows, state: usize, index: u32| {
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
                    rows_per_chunk: chunk,
                    state_bytes: state,
                    window_rows: 0,
                },
                part,
                index,
            });
        };
        let head_row = g.head_dim as usize * 4;
        let indexer_row = g.indexer_head_dim as usize * 4;
        add(Part::Tokens, 4, DENSE_CHUNK_ROWS, 0, 0);
        add(Part::Logits, 0, 0, g.vocabulary as usize * 4, 0);
        add(Part::Metadata, 0, 0, METADATA_BYTES, 0);
        for (layer, &r) in (0u32..).zip(&g.ratios) {
            let mut state = g.window as usize * head_row;
            if r != 0 {
                state += 2 * compressor_state_bytes(r, g.head_dim);
            }
            if r == OVERLAPPED_RATIO {
                state += 2 * compressor_state_bytes(r, g.indexer_head_dim);
            }
            add(Part::LayerState, 0, 0, state, layer);
            if r != 0 {
                let chunk = if r == OVERLAPPED_RATIO {
                    DENSE_CHUNK_ROWS
                } else {
                    SPARSE_CHUNK_ROWS
                };
                add(Part::AttentionRows, head_row, chunk, 0, layer);
            }
            if r == OVERLAPPED_RATIO {
                add(Part::IndexerRows, indexer_row, DENSE_CHUNK_ROWS, 0, layer);
            }
        }
        for stage in 0..g.draft_stages {
            add(Part::DraftWindow, 0, 0, g.window as usize * head_row, stage);
        }
        Ok(Self {
            geometry,
            context,
            components,
        })
    }

    pub fn components(&self) -> &[Component] {
        &self.components
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    pub fn context(&self) -> u32 {
        self.context
    }

    /// The rows a component's position counts: compressed rows count one
    /// per `ratio` tokens.
    fn ratio_of(&self, component: &Component) -> u32 {
        match component.part {
            Part::AttentionRows | Part::IndexerRows => {
                self.geometry.ratios[component.index as usize]
            }
            _ => 1,
        }
    }

    /// Every component at a frontier of `position` tokens (`Positions`).
    pub fn positions(&self, position: u32) -> Result<Vec<ComponentPosition>, String> {
        if position > self.context {
            return Err("invalid DeepSeek continuation frontier".into());
        }
        Ok(self
            .components
            .iter()
            .map(|c| ComponentPosition {
                id: c.descriptor.id,
                valid_rows: Rows::from(position / self.ratio_of(c)),
            })
            .collect())
    }

    pub fn private_bytes(&self) -> usize {
        self.components
            .iter()
            .map(|c| c.descriptor.state_bytes)
            .sum()
    }

    /// Exact row bytes at a frontier; a checkpoint adds
    /// [`Self::private_bytes`] to them (`RowBytes`).
    pub fn row_bytes(&self, position: u32) -> Result<usize, String> {
        Ok(self
            .positions(position)?
            .iter()
            .zip(&self.components)
            .map(|(p, c)| c.descriptor.row_bytes * p.valid_rows as usize)
            .sum())
    }

    /// Rows, tails and private frontiers share the same committed 64 KiB
    /// pages (`BackingPlan`).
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

/// The metadata component (C++ `Metadata`, byte for byte: four `u32`, then
/// `ds4_dspark_request_state` with its padding, zeros to 192 bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct Metadata {
    pub version: u32,
    pub position: u32,
    pub draft_tokens: u32,
    pub draft_capture: u32,
    pub request: RequestState,
}

impl Metadata {
    pub fn encode(&self) -> [u8; METADATA_BYTES] {
        let mut out = [0u8; METADATA_BYTES];
        let r = &self.request;
        let mut at = 0;
        let mut put = |bytes: &[u8]| {
            out[at..at + bytes.len()].copy_from_slice(bytes);
            at += bytes.len();
        };
        for value in [
            self.version,
            self.position,
            self.draft_tokens,
            self.draft_capture,
        ] {
            put(&value.to_le_bytes());
        }
        for value in [
            r.drafted,
            r.accepted,
            r.support_drafted,
            r.support_accepted,
            r.positional_accepted,
            r.anchors,
            r.full_blocks,
            r.steps,
            r.skipped,
            r.policy_start_drafted,
            r.policy_start_accepted,
            r.policy_start_steps,
        ] {
            put(&value.to_le_bytes());
        }
        for value in [
            r.skip_remaining,
            r.concurrent_width,
            r.policy_concurrency,
            r.probe_cycles,
            r.probe_emitted,
            r.probe_cost,
        ] {
            put(&value.to_le_bytes());
        }
        put(&[
            u8::from(r.plain_only),
            u8::from(r.force_plain_request),
            0,
            0,
        ]);
        put(&r.pending_anchor.to_le_bytes());
        out
    }

    /// The fields of `bytes`; `None` when a flag is not a C++ `bool`.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 144 {
            return None;
        }
        let u32_at =
            |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap_or_default());
        let u64_at =
            |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap_or_default());
        let flag = |at: usize| match bytes[at] {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        };
        let counter = |i: usize| u64_at(16 + 8 * i);
        let word = |i: usize| u32_at(112 + 4 * i);
        let request = RequestState {
            drafted: counter(0),
            accepted: counter(1),
            support_drafted: counter(2),
            support_accepted: counter(3),
            positional_accepted: counter(4),
            anchors: counter(5),
            full_blocks: counter(6),
            steps: counter(7),
            skipped: counter(8),
            policy_start_drafted: counter(9),
            policy_start_accepted: counter(10),
            policy_start_steps: counter(11),
            skip_remaining: word(0),
            concurrent_width: word(1),
            policy_concurrency: word(2),
            probe_cycles: word(3),
            probe_emitted: word(4),
            probe_cost: word(5),
            plain_only: flag(136)?,
            force_plain_request: flag(137)?,
            pending_anchor: u32_at(140) as i32,
        };
        Some(Self {
            version: u32_at(0),
            position: u32_at(4),
            draft_tokens: u32_at(8),
            draft_capture: u32_at(12),
            request,
        })
    }
}

/// Outstanding transfers of a slot and whether a load failed
/// (`State::pending`, `State::failed`).
#[derive(Debug, Default)]
pub(crate) struct Tracking {
    pending: AtomicUsize,
    failed: AtomicBool,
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
/// coverage, metadata}`).
#[derive(Debug)]
pub(crate) struct Restore {
    expected: Vec<ComponentPosition>,
    coverage: Vec<Vec<(usize, usize)>>,
    metadata: Vec<u8>,
}

/// An append-rows component and the tokens one of its rows covers.
#[derive(Debug, Clone, Copy)]
struct RowComponent {
    id: ComponentId,
    ratio: u32,
}

/// The slot's guard, with the row components it covers.
#[derive(Clone)]
pub(crate) struct SlotGuardHandle {
    guard: SlotGuard<DeepSeekState>,
    rows: Arc<[RowComponent]>,
    context: u32,
}

impl std::fmt::Debug for SlotGuardHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotGuardHandle")
            .field("rows", &self.rows.len())
            .finish_non_exhaustive()
    }
}

/// The component side of a [`DeepSeekState`].
#[derive(Debug, Default)]
pub(crate) struct ComponentSlot {
    guard: Option<SlotGuardHandle>,
    tracking: Arc<Tracking>,
    restore: Option<Restore>,
    /// A restore failed; cleared by invalidation.
    failed: bool,
}

impl ComponentSlot {
    fn is_valid(&self) -> bool {
        self.restore.is_none() && !self.failed && !self.tracking.failed.load(Ordering::Acquire)
    }

    fn pending(&self) -> bool {
        self.tracking.pending.load(Ordering::Acquire) != 0
    }

    /// Execution may write: no restore, failure or transfer (`RequireIdle`).
    fn require_idle(&self) -> gufo_core::text::Result<()> {
        if self.restore.is_some() || self.failed || self.pending() {
            return Err(gufo_core::text::Error::logic(
                "DeepSeek slot is not ready for execution",
            ));
        }
        Ok(())
    }

    /// Forgets a restore and its failure after the session was cleared.
    fn reset(&mut self) {
        self.restore = None;
        self.failed = false;
        self.tracking.failed.store(false, Ordering::Release);
    }
}

/// Calls `state`'s guard before target tokens `first..end` are written,
/// including rows a speculative verification may later roll back
/// (`BeforeWrite`); a state without a guard has nothing to preserve.
pub(crate) fn guard_writes(
    state: &DeepSeekState,
    first: usize,
    end: usize,
) -> gufo_core::text::Result<()> {
    let Some(handle) = state.component.guard.clone() else {
        return Ok(());
    };
    state.component.require_idle()?;
    let end = end.min(handle.context as usize);
    for row in handle.rows.iter() {
        let ratio = row.ratio as usize;
        let (first, end) = (first / ratio, end / ratio);
        if first < end {
            handle
                .guard
                .before_overwrite(state, row.id, first as Rows, end as Rows)?;
        }
    }
    Ok(())
}

/// Guards every row before a reset or restore replaces them (`BeforeReset`,
/// `GuardAll`).
pub(crate) fn guard_all(state: &DeepSeekState) -> gufo_core::text::Result<()> {
    let Some(handle) = state.component.guard.clone() else {
        return Ok(());
    };
    state.component.require_idle()?;
    for row in handle.rows.iter() {
        handle
            .guard
            .before_overwrite(state, row.id, 0, Rows::from(handle.context / row.ratio))?;
    }
    Ok(())
}

/// Preserves or retires every borrower before rows are released
/// (`Release`); cannot refuse.
pub(crate) fn release_rows(state: &DeepSeekState) {
    let Some(handle) = state.component.guard.clone() else {
        return;
    };
    for row in handle.rows.iter() {
        handle
            .guard
            .before_release(state, row.id, 0, Rows::from(handle.context / row.ratio));
    }
}

/// The adapter's reset of a state (`Invalidate`): rows released, the
/// session cleared, the guard told; false while a transfer is pending.
pub(crate) fn invalidate(state: &mut DeepSeekState) -> bool {
    if state.component.pending() {
        return false;
    }
    release_rows(state);
    state.reset_for_component();
    state.component.reset();
    if let Some(handle) = state.component.guard.clone() {
        handle.guard.after_reset();
    }
    true
}

fn lock(exec: &Mutex<Engine>) -> MutexGuard<'_, Engine> {
    exec.lock().unwrap_or_else(PoisonError::into_inner)
}

fn runtime(error: impl std::fmt::Display) -> CacheError {
    CacheError::Runtime(error.to_string())
}

fn transfer(stream: &mut dyn CacheStream) -> CacheResult<&mut TransferStream> {
    stream
        .downcast_mut::<TransferStream>()
        .ok_or(CacheError::InvalidArgument(
            "DeepSeek components need a HIP transfer stream",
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

/// Where one piece of a private component's bytes lives.
#[derive(Debug, Clone, Copy)]
enum Source {
    /// Device bytes of a tensor from an offset.
    Device(ContinuationTensor, u64),
    /// The session's logits.
    Logits,
    /// The metadata block.
    Metadata,
}

/// A piece of a private component's logical bytes (`Region::Piece`).
#[derive(Debug, Clone, Copy)]
struct Piece {
    source: Source,
    offset: usize,
    bytes: usize,
}

/// The overlap of `piece` with `offset..offset + len`, as an offset into
/// the piece and into the request, and a length.
fn overlap(piece: &Piece, offset: usize, len: usize) -> Option<(usize, usize, usize)> {
    let first = offset.max(piece.offset);
    let end = (offset + len).min(piece.offset + piece.bytes);
    (first < end).then(|| (first - piece.offset, first - offset, end - first))
}

/// The DeepSeek adapter: the runner's engine, the component inventory and
/// the identity.
pub struct DeepSeekAdapter {
    exec: Arc<Mutex<Engine>>,
    speculative: bool,
    layout: Layout,
    descriptors: Vec<ComponentDescriptor>,
    rows: Arc<[RowComponent]>,
    identity: Identity,
    /// The sessions the cache creates at load, and how many it created: once
    /// every one exists, the engine builds its F16 weight copies.
    sessions: usize,
    created: AtomicUsize,
}

impl DeepSeekAdapter {
    /// `identity` is the caller's model identity (the persistent
    /// compatibility identity, or a process identity without a disk cache);
    /// the adapter appends its layout version, context and mode as C++ does.
    pub(crate) fn new(
        exec: Arc<Mutex<Engine>>,
        speculative: bool,
        context: u32,
        identity: Identity,
        sessions: usize,
    ) -> Result<Self, String> {
        let stages = {
            let engine = lock(&exec);
            match (&engine.dspark, speculative) {
                (Some(dspark), true) => dspark.stages.len() as u32,
                (None, true) => return Err("invalid DeepSeek adapter configuration".into()),
                _ => 0,
            }
        };
        if identity.is_empty() {
            return Err("invalid DeepSeek adapter configuration".into());
        }
        let layout = Layout::new(Geometry::model(stages), context)?;
        let mut identity = identity;
        for value in [1, context, u32::from(speculative)] {
            identity.extend_from_slice(&value.to_le_bytes());
        }
        let descriptors = layout.components().iter().map(|c| c.descriptor).collect();
        let rows = layout
            .components()
            .iter()
            .filter(|c| c.descriptor.kind == ComponentKind::AppendRows)
            .map(|c| RowComponent {
                id: c.descriptor.id,
                ratio: layout.ratio_of(c),
            })
            .collect();
        Ok(Self {
            exec,
            speculative,
            layout,
            descriptors,
            rows,
            identity,
            sessions: sessions.max(1),
            created: AtomicUsize::new(0),
        })
    }

    fn component(&self, id: ComponentId) -> CacheResult<Component> {
        match id.0 {
            0 => Err(CacheError::InvalidArgument("invalid DeepSeek component ID")),
            value => self
                .layout
                .components()
                .get(value as usize - 1)
                .copied()
                .ok_or(CacheError::InvalidArgument("invalid DeepSeek component ID")),
        }
    }

    fn track(&self, state: &DeepSeekState, load: bool, completion: Completion) -> Completion {
        Completion::new(Box::new(Tracked {
            inner: completion,
            tracking: state.component.tracking.clone(),
            load,
            settled: false,
        }))
    }

    /// The logical byte layout of a private device component at a frontier
    /// of `position` tokens (`PrivateRegion`). A load may arrive before the
    /// metadata, so rings are placed from the frontier alone.
    fn device_pieces(
        &self,
        state: &DeepSeekState,
        component: &Component,
        position: u32,
    ) -> CacheResult<Vec<Piece>> {
        let graph = &state.session().graph;
        let head_row = self.layout.geometry().head_dim as usize * 4;
        let mut pieces = Vec::new();
        let mut offset = 0;
        let mut add = |source: Source, bytes: usize, offset: &mut usize| {
            if bytes != 0 {
                pieces.push(Piece {
                    source,
                    offset: *offset,
                    bytes,
                });
            }
            *offset += bytes;
        };
        let ring = |tensor: ContinuationTensor,
                    capacity: u32,
                    live: u32,
                    offset: &mut usize,
                    add: &mut dyn FnMut(Source, usize, &mut usize)|
         -> CacheResult<()> {
            if live > capacity || (capacity == 0 && live != 0) {
                return Err(CacheError::Logic("DeepSeek ring exceeds its capacity"));
            }
            if live == 0 {
                return Ok(());
            }
            let first = (position - live) % capacity;
            let tail = live.min(capacity - first);
            add(
                Source::Device(tensor, u64::from(first) * head_row as u64),
                tail as usize * head_row,
                offset,
            );
            add(
                Source::Device(tensor, 0),
                (live - tail) as usize * head_row,
                offset,
            );
            Ok(())
        };
        match component.part {
            Part::DraftWindow => {
                let r = graph.draft_ring(position);
                ring(
                    ContinuationTensor::DraftWindow,
                    r.capacity,
                    r.live,
                    &mut offset,
                    &mut add,
                )?;
            }
            Part::LayerState => {
                let r = graph.raw_ring(position);
                if r.live > self.layout.geometry().window {
                    return Err(CacheError::Logic(
                        "DeepSeek raw window exceeds its component",
                    ));
                }
                ring(
                    ContinuationTensor::Raw,
                    r.capacity,
                    r.live,
                    &mut offset,
                    &mut add,
                )?;
                offset = self.layout.geometry().window as usize * head_row;
                let ratio = self.layout.geometry().ratios[component.index as usize];
                if ratio != 0 {
                    let attention = compressor_state_bytes(ratio, self.layout.geometry().head_dim);
                    add(
                        Source::Device(ContinuationTensor::AttentionValues, 0),
                        attention,
                        &mut offset,
                    );
                    add(
                        Source::Device(ContinuationTensor::AttentionScores, 0),
                        attention,
                        &mut offset,
                    );
                }
                if ratio == OVERLAPPED_RATIO {
                    let indexer =
                        compressor_state_bytes(ratio, self.layout.geometry().indexer_head_dim);
                    add(
                        Source::Device(ContinuationTensor::IndexerValues, 0),
                        indexer,
                        &mut offset,
                    );
                    add(
                        Source::Device(ContinuationTensor::IndexerScores, 0),
                        indexer,
                        &mut offset,
                    );
                }
            }
            Part::Logits => add(
                Source::Logits,
                component.descriptor.state_bytes,
                &mut offset,
            ),
            Part::Metadata => add(Source::Metadata, METADATA_BYTES, &mut offset),
            _ => {
                return Err(CacheError::InvalidArgument(
                    "component is not private state",
                ));
            }
        }
        Ok(pieces)
    }

    /// The metadata of a capture at `position`.
    fn capture_metadata(
        &self,
        state: &DeepSeekState,
        position: u32,
    ) -> CacheResult<[u8; METADATA_BYTES]> {
        let session = state.session();
        let capture = session.draft_capture();
        let draft_tokens = session.draft_tokens();
        if capture && draft_tokens != position {
            return Err(CacheError::Runtime(
                "DSpark prefix lacks complete support state".into(),
            ));
        }
        Ok(Metadata {
            version: 1,
            position,
            draft_tokens,
            draft_capture: u32::from(capture),
            request: *session.dspark_state(),
        }
        .encode())
    }

    /// The tensor range of a device row component.
    fn row_range(
        component: &Component,
        first: Rows,
        end: Rows,
    ) -> CacheResult<(ContinuationTensor, u64, u64)> {
        let tensor = match component.part {
            Part::AttentionRows => ContinuationTensor::AttentionRows,
            Part::IndexerRows => ContinuationTensor::IndexerRows,
            _ => return Err(CacheError::InvalidArgument("component has no append rows")),
        };
        let row = component.descriptor.row_bytes as u64;
        Ok((tensor, first * row, (end - first) * row))
    }
}

impl Adapter for DeepSeekAdapter {
    type Slot = DeepSeekState;

    /// No restore or failure, and a coherent frontier that no paused
    /// prompt pass is changing (`IsValid`).
    fn is_valid(&self, state: &DeepSeekState) -> bool {
        state.component.is_valid() && state.session().coherent() && !state.session().paused()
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

    /// A fixed least-squares fit of the retained gfx1151 depth sweep (Gufo's
    /// BENCHMARKS.md of this model); the restore rates are shared measured
    /// hardware controls. Diagnostic only (`event=cost_estimate`).
    fn cost(&self) -> Option<gufo_cache::CostEstimate> {
        let (d, e) = if self.speculative {
            (0.002291861115, 0.000866333072)
        } else {
            (0.002276678925, 0.000892284196)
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

    fn create_slot(&self, guard: SlotGuard<DeepSeekState>) -> CacheResult<DeepSeekState> {
        let mut engine = lock(&self.exec);
        let session = engine
            .create_session(self.layout.context(), self.speculative)
            .map_err(runtime)?;
        // Every session exists once the last one is created: build the
        // weight copies now, at load, not inside the first request
        // (`BindComponentState`).
        if self.created.fetch_add(1, Ordering::AcqRel) + 1 == self.sessions {
            engine.build_weight_copies();
        }
        drop(engine);
        let mut state = DeepSeekState::new(session);
        state.component.guard = Some(SlotGuardHandle {
            guard,
            rows: self.rows.clone(),
            context: self.layout.context(),
        });
        Ok(state)
    }

    fn positions(&self, state: &DeepSeekState) -> Vec<ComponentPosition> {
        let position = state.session().position() as u32;
        self.layout
            .positions(position.min(self.layout.context()))
            .unwrap_or_default()
    }

    fn plan_prefill(&self, state: &DeepSeekState, first: Rows, end: Rows) -> Vec<Rows> {
        let capacity = Rows::from(state.session().prefill_capacity().max(1));
        let mut first = first.min(end);
        let mut result = Vec::new();
        while first < end {
            first += (end - first).min(capacity);
            result.push(first);
        }
        result
    }

    fn begin_restore(
        &self,
        state: &mut DeepSeekState,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        state.component.require_idle().map_err(runtime)?;
        if positions.len() != self.descriptors.len() {
            return Err(CacheError::InvalidArgument(
                "incomplete DeepSeek restore positions",
            ));
        }
        let mut ordered = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let mut matching = positions.iter().filter(|p| p.id == d.id);
            match (matching.next(), matching.next()) {
                (Some(p), None) => ordered.push(*p),
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "missing or duplicate DeepSeek frontier",
                    ));
                }
            }
        }
        let target = ordered[0].valid_rows;
        if target > Rows::from(self.layout.context()) {
            return Err(CacheError::InvalidArgument(
                "DeepSeek frontier exceeds context",
            ));
        }
        let target = target as u32;
        if self.layout.positions(target).ok().as_deref() != Some(&ordered[..]) {
            return Err(CacheError::InvalidArgument(
                "inconsistent DeepSeek component frontiers",
            ));
        }
        // Reserve first; any refusal leaves execution valid. Guard all
        // ranges while the original state is still readable.
        guard_all(state).map_err(runtime)?;
        {
            let engine = lock(&self.exec);
            state
                .session_mut()
                .begin_component_restore(&engine, target)
                .map_err(runtime)?;
        }
        state.begin_component_restore();
        state.component.restore = Some(Restore {
            expected: ordered,
            coverage: vec![Vec::new(); self.descriptors.len()],
            metadata: vec![0; METADATA_BYTES],
        });
        Ok(())
    }

    fn capture_private(
        &self,
        state: &DeepSeekState,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if destination.len() != self.component(id)?.descriptor.state_bytes {
            return Err(CacheError::InvalidArgument(
                "incorrect DeepSeek private buffer size",
            ));
        }
        self.capture_private_piece(state, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        state: &DeepSeekState,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if !self.is_valid(state) {
            return Err(CacheError::Logic(
                "cannot capture an invalid DeepSeek frontier",
            ));
        }
        let component = self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = destination.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument(
                "invalid DeepSeek private piece",
            ));
        }
        let session = state.session();
        let position = session.position() as u32;
        if !session.graph.rows_at(position) {
            return Err(CacheError::Logic(
                "DeepSeek rows disagree with the frontier",
            ));
        }
        let metadata = match component.part {
            Part::Metadata => Some(self.capture_metadata(state, position)?),
            _ => None,
        };
        // Rows the session does not cover serialize as zeros.
        let pieces = if component.part == Part::DraftWindow && session.draft_tokens() == 0 {
            Vec::new()
        } else {
            self.device_pieces(state, &component, position)?
        };
        // Pieces overwrite their ranges; clear only uncovered bytes.
        let mut spans: Vec<(usize, usize)> = pieces
            .iter()
            .filter_map(|p| overlap(p, offset, len).map(|(_, at, bytes)| (at, at + bytes)))
            .collect();
        spans.sort_unstable();
        let mut cleared = 0;
        for &(first, end) in spans.iter().chain([(len, len)].iter()) {
            if first > cleared {
                destination
                    .sub(cleared, first - cleared)?
                    .write(&mut |bytes| bytes.fill(0))?;
            }
            cleared = cleared.max(end);
        }
        let mut device: Vec<(DeviceSlice<'_, u8>, Region)> = Vec::new();
        for piece in &pieces {
            let Some((inside, at, bytes)) = overlap(piece, offset, len) else {
                continue;
            };
            let target = destination.sub(at, bytes)?;
            match piece.source {
                Source::Metadata => {
                    let metadata = metadata
                        .as_ref()
                        .ok_or(CacheError::Logic("DeepSeek metadata missing"))?;
                    target.copy_from(&metadata[inside..inside + bytes])?;
                }
                Source::Logits => {
                    let floats =
                        &session.frontier_logits()[inside / 4..(inside + bytes).div_ceil(4)];
                    let encoded: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let skip = inside % 4;
                    target.copy_from(&encoded[skip..skip + bytes])?;
                }
                Source::Device(tensor, tensor_offset) => {
                    let slice = session
                        .graph
                        .continuation_bytes(
                            tensor,
                            component.index,
                            tensor_offset + inside as u64,
                            bytes as u64,
                        )
                        .map_err(runtime)?;
                    device.push((slice, target));
                }
            }
        }
        if device.is_empty() {
            return Ok(Completion::succeeded());
        }
        // The frontier is settled: every runner call ends synchronized.
        let transfer = transfer(stream)?;
        state
            .component
            .tracking
            .pending
            .fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.download_settled(&device);
        match submitted {
            Ok(completion) => Ok(self.track(state, false, completion)),
            Err(error) => {
                state
                    .component
                    .tracking
                    .pending
                    .fetch_sub(1, Ordering::AcqRel);
                Err(runtime(error))
            }
        }
    }

    /// Rows are copied rather than borrowed: compressed caches grow by
    /// reallocation, so their device address does not outlive the next
    /// execution.
    fn copy_rows_out(
        &self,
        state: &DeepSeekState,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if !self.is_valid(state) {
            return Err(CacheError::Logic("cannot read an invalid DeepSeek slot"));
        }
        let component = self.component(id)?;
        let row = component.descriptor.row_bytes;
        let valid = self
            .positions(state)
            .get(id.0 as usize - 1)
            .map_or(0, |p| p.valid_rows);
        if row == 0
            || first > end
            || end > valid
            || destination.len() != (end - first) as usize * row
        {
            return Err(CacheError::InvalidArgument("invalid DeepSeek row capture"));
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        let session = state.session();
        if component.part == Part::Tokens {
            let tokens = &session.checkpoint()[first as usize..end as usize];
            destination.write(&mut |out| {
                for (chunk, token) in out.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
                    *chunk = token.to_le_bytes();
                }
            })?;
            return Ok(Completion::succeeded());
        }
        let (tensor, offset, bytes) = Self::row_range(&component, first, end)?;
        let source = session
            .graph
            .continuation_bytes(tensor, component.index, offset, bytes)
            .map_err(runtime)?;
        let transfer = transfer(stream)?;
        state
            .component
            .tracking
            .pending
            .fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.download_settled(&[(source, destination.clone())]);
        match submitted {
            Ok(completion) => Ok(self.track(state, false, completion)),
            Err(error) => {
                state
                    .component
                    .tracking
                    .pending
                    .fetch_sub(1, Ordering::AcqRel);
                Err(runtime(error))
            }
        }
    }

    fn copy_rows_in(
        &self,
        state: &mut DeepSeekState,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let result = self.rows_in(state, id, first, end, source, stream);
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn load_private(
        &self,
        state: &mut DeepSeekState,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic(
                "DeepSeek load requires an unfailed restore",
            ));
        }
        if source.len() != self.component(id)?.descriptor.state_bytes {
            state.component.failed = true;
            return Err(CacheError::InvalidArgument(
                "incorrect DeepSeek private buffer size",
            ));
        }
        self.load_private_piece(state, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        state: &mut DeepSeekState,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic(
                "DeepSeek load requires an unfailed restore",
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
        state: &mut DeepSeekState,
        positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        let Some(restore) = state.component.restore.take() else {
            return Err(CacheError::Logic(
                "DeepSeek validation requires an active restore",
            ));
        };
        let refused = |state: &mut DeepSeekState, restore: Restore| {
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
        let Some(metadata) = Metadata::decode(&restore.metadata) else {
            return refused(state, restore);
        };
        let target = restore.expected[0].valid_rows;
        let capture = metadata.draft_capture != 0;
        if metadata.version != 1
            || Rows::from(metadata.position) != target
            || metadata.draft_capture > 1
            || (capture && !self.speculative)
            || metadata.draft_tokens != if capture { metadata.position } else { 0 }
            || (self.speculative && metadata.request.force_plain_request == capture)
        {
            return refused(state, restore);
        }
        let finished = {
            let engine = lock(&self.exec);
            state.session_mut().finish_component_restore(
                &engine,
                metadata.position,
                metadata.draft_tokens,
                capture,
                metadata.request,
            )
        };
        if finished.is_err() {
            return refused(state, restore);
        }
        Ok(true)
    }

    fn invalidate(&self, state: &mut DeepSeekState) -> bool {
        invalidate(state)
    }
}

impl DeepSeekAdapter {
    fn rows_in(
        &self,
        state: &mut DeepSeekState,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let Some(restore) = state.component.restore.as_mut() else {
            return Err(CacheError::Logic(
                "DeepSeek load requires an unfailed restore",
            ));
        };
        if state.component.failed {
            return Err(CacheError::Logic(
                "DeepSeek load requires an unfailed restore",
            ));
        }
        let component = self.component(id)?;
        let row = component.descriptor.row_bytes;
        let expected = restore.expected[id.0 as usize - 1].valid_rows;
        if row == 0 || first > end || end > expected || source.len() != (end - first) as usize * row
        {
            return Err(CacheError::InvalidArgument("invalid DeepSeek row restore"));
        }
        restore.coverage[id.0 as usize - 1].push((first as usize * row, end as usize * row));
        if first == end {
            return Ok(Completion::succeeded());
        }
        if component.part == Part::Tokens {
            let mut bytes = vec![0u8; source.len()];
            source.copy_to(&mut bytes)?;
            let tokens = &mut state.session_mut().tokens_mut()[first as usize..end as usize];
            for (token, chunk) in tokens.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *token = i32::from_le_bytes(*chunk);
            }
            return Ok(Completion::succeeded());
        }
        let (tensor, offset, bytes) = Self::row_range(&component, first, end)?;
        // Validation waits for every load before the session runs again.
        let transfer = transfer(stream)?;
        let tracking = state.component.tracking.clone();
        let mut destinations = state
            .session_mut()
            .graph
            .continuation_bytes_mut(&[(tensor, component.index, offset, bytes)])
            .map_err(runtime)?;
        let destination = destinations
            .pop()
            .ok_or(CacheError::Logic("DeepSeek row restore has no destination"))?;
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.upload_settled(vec![(source.clone(), destination)]);
        match submitted {
            Ok(completion) => Ok(self.track(state, true, completion)),
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                Err(runtime(error))
            }
        }
    }

    fn load_piece(
        &self,
        state: &mut DeepSeekState,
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
                "invalid DeepSeek private piece",
            ));
        }
        let position = {
            let restore = state.component.restore.as_mut().ok_or(CacheError::Logic(
                "DeepSeek load requires an unfailed restore",
            ))?;
            restore.coverage[id.0 as usize - 1].push((offset, offset + len));
            if component.part == Part::Metadata {
                if len != 0 {
                    source.copy_to(&mut restore.metadata[offset..offset + len])?;
                }
                return Ok(Completion::succeeded());
            }
            restore.expected[0].valid_rows as u32
        };
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        if component.part == Part::Logits {
            // Whole floats around the piece, so a piece may end mid-float.
            let logits = state.session_mut().frontier_logits_mut();
            let (first, end) = (offset / 4, (offset + len).div_ceil(4));
            let mut encoded: Vec<u8> = logits[first..end]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let skip = offset % 4;
            source.copy_to(&mut encoded[skip..skip + len])?;
            for (value, chunk) in logits[first..end]
                .iter_mut()
                .zip(encoded.as_chunks::<4>().0)
            {
                *value = f32::from_le_bytes(*chunk);
            }
            return Ok(Completion::succeeded());
        }
        let pieces = self.device_pieces(state, &component, position)?;
        let mut ranges: Vec<TensorRange> = Vec::new();
        let mut sources = Vec::new();
        for piece in &pieces {
            let (Source::Device(tensor, tensor_offset), Some((inside, at, bytes))) =
                (piece.source, overlap(piece, offset, len))
            else {
                continue;
            };
            ranges.push((
                tensor,
                component.index,
                tensor_offset + inside as u64,
                bytes as u64,
            ));
            sources.push(source.sub(at, bytes)?);
        }
        if ranges.is_empty() {
            return Ok(Completion::succeeded());
        }
        let transfer = transfer(stream)?;
        let tracking = state.component.tracking.clone();
        let destinations = state
            .session_mut()
            .graph
            .continuation_bytes_mut(&ranges)
            .map_err(runtime)?;
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = transfer.upload_settled(sources.into_iter().zip(destinations).collect());
        match submitted {
            Ok(completion) => Ok(self.track(state, true, completion)),
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                Err(runtime(error))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    /// The production shape of `continuation_layout_test.cpp`: two
    /// window-only layers, then alternating overlapped and sparse layers.
    fn production(stages: u32) -> Geometry {
        let mut ratios = vec![0, 0];
        ratios.extend((2..43).map(|layer| if layer % 2 != 0 { 128 } else { 4 }));
        Geometry {
            ratios,
            head_dim: 512,
            indexer_head_dim: 128,
            window: 128,
            vocabulary: 129280,
            draft_stages: stages,
        }
    }

    fn count(layout: &Layout, part: Part) -> usize {
        layout
            .components()
            .iter()
            .filter(|c| c.part == part)
            .count()
    }

    /// `TestInventory`.
    #[test]
    fn inventory() {
        let layout = Layout::new(production(0), 131072).unwrap();
        assert_eq!(
            count(&layout, Part::LayerState),
            43,
            "every layer keeps a sliding window"
        );
        assert_eq!(
            count(&layout, Part::AttentionRows),
            41,
            "only compressed layers append attention rows"
        );
        assert_eq!(
            count(&layout, Part::IndexerRows),
            21,
            "only overlapped layers append indexer rows"
        );
        assert_eq!(
            count(&layout, Part::DraftWindow),
            0,
            "autoregressive sessions carry no draft window"
        );
        for (i, component) in layout.components().iter().enumerate() {
            assert_eq!(
                component.descriptor.id.0 as usize,
                i + 1,
                "IDs are dense from one"
            );
        }
        let speculative = Layout::new(production(3), 131072).unwrap();
        assert_eq!(
            count(&speculative, Part::DraftWindow),
            3,
            "each DSpark stage has a draft window"
        );
        assert_eq!(
            speculative.private_bytes(),
            layout.private_bytes() + 3 * 128 * 512 * 4,
            "a draft window holds the sliding window of one stage"
        );
        // The model's own geometry is the production shape.
        assert_eq!(Geometry::model(0).ratios, production(0).ratios);
    }

    /// `TestPrivateBytes`.
    #[test]
    fn private_bytes() {
        assert_eq!(compressor_state_bytes(4, 512), 2 * 512 * 2 * 4 * 4);
        assert_eq!(compressor_state_bytes(128, 512), 512 * 128 * 4);
        let shape = |ratios: Vec<u32>| Geometry {
            ratios,
            ..production(0)
        };
        let bytes = |ratios| Layout::new(shape(ratios), 4096).unwrap().private_bytes();
        let base = bytes(vec![0]);
        assert_eq!(
            bytes(vec![128]) - base,
            2 * compressor_state_bytes(128, 512),
            "sparse layers add two attention frontiers"
        );
        assert_eq!(
            bytes(vec![4]) - base,
            2 * compressor_state_bytes(4, 512) + 2 * compressor_state_bytes(4, 128),
            "overlapped layers add attention and indexer frontiers"
        );
    }

    /// `TestPositions`.
    #[test]
    fn positions() {
        let layout = Layout::new(production(1), 4096).unwrap();
        let positions = layout.positions(1031).unwrap();
        assert_eq!(positions.len(), layout.components().len());
        for (component, position) in layout.components().iter().zip(&positions) {
            let r = layout.geometry().ratios[component.index as usize];
            let expected = match component.part {
                Part::AttentionRows | Part::IndexerRows => 1031 / r,
                _ => 1031,
            };
            assert_eq!(position.valid_rows, Rows::from(expected));
        }
        assert!(
            layout.positions(4097).is_err(),
            "a frontier beyond context is rejected"
        );
    }

    /// `TestRowBytes`.
    #[test]
    fn row_bytes() {
        let layout = Layout::new(production(0), 131072).unwrap();
        let tokens = 8192;
        let expected =
            tokens * 4 + 21 * (tokens / 4) * (512 + 128) * 4 + 20 * (tokens / 128) * 512 * 4;
        assert_eq!(layout.row_bytes(tokens as u32).unwrap(), expected);
    }

    /// `TestChunks`.
    #[test]
    fn chunks() {
        let layout = Layout::new(production(0), 131072).unwrap();
        for component in layout.components() {
            let d = &component.descriptor;
            if d.kind != ComponentKind::AppendRows {
                assert!(
                    d.rows_per_chunk == 0 && d.row_bytes == 0,
                    "private state has no rows"
                );
            } else if component.part != Part::Tokens {
                assert!(
                    d.rows_per_chunk as usize * d.row_bytes >= 65536,
                    "a device-row chunk fills a backing page"
                );
            }
        }
    }

    /// `TestBacking`.
    #[test]
    fn backing() {
        let layout = Layout::new(production(0), 4096).unwrap();
        assert!(
            layout.backing_plan(1 << 20).is_empty(),
            "tiny budgets commit nothing"
        );
        let plan = layout.backing_plan(1 << 30);
        assert!(plan.len() == 1 && plan[0].block_bytes == 65536);
        assert!(plan[0].blocks * plan[0].block_bytes + plan[0].metadata_bytes <= 1 << 30);
    }

    #[test]
    fn metadata_keeps_the_cpp_struct_layout() {
        let request = RequestState {
            drafted: 7,
            steps: 3,
            anchors: 3,
            concurrent_width: 3,
            plain_only: true,
            pending_anchor: -1,
            ..RequestState::default()
        };
        let metadata = Metadata {
            version: 1,
            position: 97,
            draft_tokens: 97,
            draft_capture: 1,
            request,
        };
        let bytes = metadata.encode();
        assert_eq!(&bytes[0..4], &1u32.to_le_bytes());
        assert_eq!(&bytes[16..24], &7u64.to_le_bytes());
        assert_eq!(&bytes[16 + 7 * 8..16 + 8 * 8], &3u64.to_le_bytes());
        assert_eq!(&bytes[116..120], &3u32.to_le_bytes());
        assert_eq!((bytes[136], bytes[137]), (1, 0));
        assert_eq!(&bytes[140..144], &(-1i32).to_le_bytes());
        assert!(bytes[144..].iter().all(|&b| b == 0));
        assert_eq!(Metadata::decode(&bytes).unwrap(), metadata);
        let mut bad = bytes;
        bad[137] = 2;
        assert!(Metadata::decode(&bad).is_none());
    }
}

/// The adapter on real weights (`continuation_adapter_test.cpp`,
/// `ds4.continuation_adapter`): checkpoints captured and loaded in pieces
/// that straddle every tensor, ring and row boundary restore the session
/// byte for byte, in a fresh slot and over a longer unrelated frontier, and
/// decode on exactly; refusals and a missing byte latch failure until
/// invalidation. Slots run through the runner, whose write guard is the
/// C++ session hook. Needs the model, the support model and a gfx1151:
/// cargo test --profile gpu-test -p gufo-deepseek-v4-flash --features gpu,models \
///   --lib continuation::gpu -- --nocapture --test-threads 1
#[cfg(all(test, feature = "gpu", feature = "models"))]
mod gpu {
    #![allow(clippy::unwrap_used)]

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};

    use gufo_cache::{
        Adapter, ComponentId, ComponentPosition, MutationGuard, Region, Result as CacheResult, Rows,
    };
    use gufo_core::sampling::{SamplerState, SamplingConfig};
    use gufo_core::text::{TextModelRunner, TextRunnerState, Token};
    use gufo_hip::cache_backing::{PinnedPages, TransferPool};

    use super::DeepSeekAdapter;
    use crate::runner::{DeepSeekRunner, DeepSeekState, RunnerOptions};

    /// One model on the device at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    const CONTEXT: u32 = 8192;
    /// Odd sizes make every tensor and ring boundary cross a piece boundary.
    const PIECE: usize = (1 << 18) + 13;
    const ROW_PIECE: Rows = 97;

    #[derive(Default)]
    struct Guard {
        overwrites: AtomicUsize,
        resets: AtomicUsize,
    }

    impl MutationGuard<DeepSeekState> for Guard {
        fn before_overwrite(
            &self,
            _: &DeepSeekState,
            _: ComponentId,
            first: Rows,
            end: Rows,
        ) -> CacheResult<()> {
            self.overwrites
                .fetch_add(usize::from(first < end), Ordering::Relaxed);
            Ok(())
        }

        fn before_release(&self, _: &DeepSeekState, _: ComponentId, _: Rows, _: Rows) {}

        fn after_reset(&self) {
            self.resets.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct Checkpoint {
        positions: Vec<ComponentPosition>,
        bytes: Vec<Vec<u8>>,
    }

    struct Harness {
        runner: DeepSeekRunner,
        adapter: DeepSeekAdapter,
        streams: TransferPool,
        speculative: bool,
    }

    fn artifact(variable: &str) -> PathBuf {
        PathBuf::from(std::env::var_os(variable).unwrap())
    }

    fn pinned(len: usize) -> Region {
        Region::new(PinnedPages::commit(len.max(1), true).unwrap())
            .prefix(len)
            .unwrap()
    }

    impl Harness {
        fn new(speculative: bool) -> Self {
            let runner = DeepSeekRunner::load(&RunnerOptions {
                model_path: artifact("GUFO_DEEPSEEK_V4_FLASH_MODEL"),
                max_context: CONTEXT,
                persistence: false,
                dspark_model_path: speculative
                    .then(|| artifact("GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL")),
                max_draft_tokens: 7,
                sessions: 1,
            })
            .unwrap();
            let adapter =
                DeepSeekAdapter::new(runner.engine(), speculative, CONTEXT, vec![1, 2, 3], 1)
                    .unwrap();
            Self {
                runner,
                adapter,
                streams: TransferPool::new(2).unwrap(),
                speculative,
            }
        }

        fn slot(&self, guard: &Arc<Guard>) -> DeepSeekState {
            self.adapter.create_slot(guard.clone()).unwrap()
        }

        fn stream(&self) -> gufo_hip::cache_backing::TransferStream {
            self.streams.try_acquire().expect("a free transfer stream")
        }

        /// Prefills `prompt` from the state's position through the runner.
        fn prefill(&self, state: &mut DeepSeekState, prompt: &[Token]) {
            let mut position = self.runner.checkpoint_position(state).unwrap();
            while position < prompt.len() {
                let step = self.runner.prefill(state, prompt, position, 4096).unwrap();
                position += step.consumed_tokens;
            }
        }

        fn capture(&self, state: &DeepSeekState) -> Checkpoint {
            let positions = self.adapter.positions(state);
            let mut bytes = Vec::new();
            for d in self.adapter.components() {
                let rows = positions[d.id.0 as usize - 1].valid_rows;
                let len = if d.row_bytes != 0 {
                    rows as usize * d.row_bytes
                } else {
                    d.state_bytes
                };
                let region = pinned(len);
                if d.row_bytes != 0 {
                    let mut first = 0;
                    while first < rows {
                        let end = rows.min(first + ROW_PIECE);
                        let piece = region
                            .sub(
                                first as usize * d.row_bytes,
                                (end - first) as usize * d.row_bytes,
                            )
                            .unwrap();
                        let mut stream = self.stream();
                        assert!(
                            self.adapter
                                .copy_rows_out(state, d.id, first, end, &piece, &mut stream)
                                .unwrap()
                                .succeeded_after_wait()
                        );
                        first = end;
                    }
                } else {
                    let mut offset = 0;
                    while offset < len {
                        let count = PIECE.min(len - offset);
                        let piece = region.sub(offset, count).unwrap();
                        let mut stream = self.stream();
                        assert!(
                            self.adapter
                                .capture_private_piece(state, d.id, offset, &piece, &mut stream)
                                .unwrap()
                                .succeeded_after_wait()
                        );
                        offset += count;
                    }
                }
                let mut host = vec![0; len];
                region.copy_to(&mut host).unwrap();
                bytes.push(host);
            }
            Checkpoint { positions, bytes }
        }

        /// Loads in reverse order: metadata arrives after the device
        /// regions, and the first piece of each tensor arrives last.
        fn load(&self, state: &mut DeepSeekState, checkpoint: &Checkpoint, omit_last: bool) {
            self.adapter
                .begin_restore(state, &checkpoint.positions)
                .unwrap();
            assert!(
                !self.adapter.is_valid(state),
                "BeginRestore exposed executable state"
            );
            let descriptors = self.adapter.components().to_vec();
            for (i, d) in descriptors.iter().enumerate().rev() {
                let bytes = &checkpoint.bytes[i];
                let source = pinned(bytes.len());
                source.copy_from(bytes).unwrap();
                if d.row_bytes != 0 {
                    let mut end = checkpoint.positions[i].valid_rows;
                    while end != 0 {
                        let first = end.saturating_sub(ROW_PIECE);
                        let piece = source
                            .sub(
                                first as usize * d.row_bytes,
                                (end - first) as usize * d.row_bytes,
                            )
                            .unwrap();
                        let mut stream = self.stream();
                        assert!(
                            self.adapter
                                .copy_rows_in(state, d.id, first, end, &piece, &mut stream)
                                .unwrap()
                                .succeeded_after_wait()
                        );
                        end = first;
                    }
                } else {
                    let mut end = bytes.len();
                    while end != 0 {
                        let first = end.saturating_sub(PIECE);
                        let mut count = end - first;
                        if omit_last && d.id.0 == 2 && first == 0 {
                            count -= 1;
                        }
                        let piece = source.sub(first, count).unwrap();
                        let mut stream = self.stream();
                        assert!(
                            self.adapter
                                .load_private_piece(state, d.id, first, &piece, &mut stream)
                                .unwrap()
                                .succeeded_after_wait()
                        );
                        end = first;
                    }
                }
            }
        }

        /// The session's whole state as a snapshot payload.
        fn bytes(&self, state: &DeepSeekState) -> Vec<u8> {
            let engine = self.runner.engine();
            let engine = engine.lock().unwrap_or_else(PoisonError::into_inner);
            state.session().save_snapshot(&engine).unwrap()
        }

        /// Generates through the mode's own decode path.
        fn decode(&self, state: &mut DeepSeekState, count: usize) -> Vec<Token> {
            let mut sampler = SamplerState::new(
                SamplingConfig {
                    temperature: 0.0,
                    ..SamplingConfig::default()
                },
                &[],
            )
            .unwrap();
            let mut emitted = Vec::new();
            while emitted.len() < count {
                if self.speculative {
                    let step = self
                        .runner
                        .decode_step(state, count - emitted.len(), &mut sampler)
                        .unwrap();
                    emitted.extend(step.selections.iter().map(|s| s.token));
                } else {
                    let selection = self.runner.select_next(state, &mut sampler).unwrap();
                    emitted.push(selection.token);
                    self.runner.advance(state, selection.token).unwrap();
                }
            }
            emitted
        }

        /// Validates a complete restore and reconciles its position.
        fn finish(&self, state: &mut DeepSeekState, checkpoint: &Checkpoint) {
            assert!(
                self.adapter.validate(state, &checkpoint.positions).unwrap(),
                "complete restore failed validation"
            );
            self.runner
                .reconcile_state(state, checkpoint.positions[0].valid_rows as usize)
                .unwrap();
        }
    }

    /// `Prompt`: deterministic tokens.
    fn prompt(tokens: usize) -> Vec<Token> {
        let mut state = 0x9e37_79b9u32;
        (0..tokens)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                1000 + (state >> 8) % 60000
            })
            .collect()
    }

    /// `CheckRoundTrip`: prompt lengths below one compressor window, a
    /// partial sliding window, a wrapped ring, and whole sparse rows with a
    /// partial frontier.
    fn round_trip(h: &Harness, tokens: usize) {
        let (source_guard, target_guard) = (Arc::new(Guard::default()), Arc::new(Guard::default()));
        let mut source = h.slot(&source_guard);
        let mut target = h.slot(&target_guard);
        h.prefill(&mut source, &prompt(tokens));
        assert!(
            source_guard.overwrites.load(Ordering::Relaxed) > 0,
            "prefill bypassed the write guard"
        );
        // A longer unrelated frontier must be fully replaced by a shorter
        // restore.
        let other = prompt(tokens + 300);
        h.prefill(&mut target, &other[7..7 + tokens + 200]);
        let checkpoint = h.capture(&source);
        let expected = h.bytes(&source);
        h.load(&mut target, &checkpoint, false);
        h.finish(&mut target, &checkpoint);
        assert!(
            h.adapter
                .validate(&mut target, &checkpoint.positions)
                .is_err()
        );
        assert!(
            h.bytes(&target) == expected,
            "{tokens}: restored state differs"
        );
        assert!(
            target.session().frontier_logits() == source.session().frontier_logits(),
            "{tokens}: restored logits differ"
        );
        assert_eq!(
            h.decode(&mut target, 24),
            h.decode(&mut source, 24),
            "{tokens}: restored decode diverged"
        );
        assert!(
            h.bytes(&target) == h.bytes(&source),
            "{tokens}: state diverged after decoding"
        );
        // A frontier after decoding is itself a valid checkpoint.
        let later = h.capture(&source);
        assert!(h.adapter.invalidate(&mut target));
        assert_eq!(target_guard.resets.load(Ordering::Relaxed), 1);
        assert_eq!(h.adapter.positions(&target)[0].valid_rows, 0);
        h.load(&mut target, &later, false);
        h.finish(&mut target, &later);
        assert!(
            h.bytes(&target) == h.bytes(&source),
            "{tokens}: later restore differs"
        );
    }

    /// `CheckRefusals` (a legacy snapshot restore has no runner path left
    /// to refuse).
    fn refusals(h: &Harness) {
        let guard = Arc::new(Guard::default());
        let mut slot = h.slot(&guard);
        let tokens = prompt(300);
        h.prefill(&mut slot, &tokens);
        let checkpoint = h.capture(&slot);
        let mut inconsistent = checkpoint.positions.clone();
        inconsistent.last_mut().unwrap().valid_rows += 1;
        assert!(h.adapter.begin_restore(&mut slot, &inconsistent).is_err());
        assert!(
            h.adapter.positions(&slot) == checkpoint.positions,
            "a refused restore changed the slot"
        );
        // A missing byte latches failure until the slot is invalidated.
        h.load(&mut slot, &checkpoint, true);
        assert!(
            !h.adapter
                .validate(&mut slot, &checkpoint.positions)
                .unwrap()
        );
        assert!(
            !h.adapter.is_valid(&slot),
            "a failed restore left an executable slot"
        );
        assert!(
            !h.adapter
                .validate(&mut slot, &checkpoint.positions)
                .unwrap()
        );
        assert!(h.adapter.invalidate(&mut slot));
        assert!(
            h.adapter.is_valid(&slot),
            "invalidate must leave a usable empty slot"
        );
        // A cold prefill after the failure reproduces the original state.
        TextRunnerState::invalidate(&mut slot);
        h.prefill(&mut slot, &tokens);
        assert!(h.adapter.positions(&slot) == checkpoint.positions);
    }

    fn check_mode(speculative: bool) {
        let h = Harness::new(speculative);
        assert!(h.adapter.capabilities().persistent_encoding);
        refusals(&h);
        for tokens in [3, 100, 131, 1031, 2500] {
            round_trip(&h, tokens);
        }
        println!(
            "{} continuation checks passed",
            if speculative {
                "DSpark"
            } else {
                "autoregressive"
            }
        );
    }

    #[test]
    fn autoregressive_checkpoints_restore_exactly() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        check_mode(false);
    }

    #[test]
    fn dspark_checkpoints_restore_exactly() {
        let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        check_mode(true);
    }
}
