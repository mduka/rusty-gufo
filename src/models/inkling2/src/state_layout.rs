//! The state of one Inkling 2 Mini session: what the core allocates for it
//! (`Engine::DeclareState`, `Engine::NewSession`) and the component layout
//! of its checkpoints in Gufo's component cache (`state_layout.{hpp,cpp}`).
//!
//! A session holds, per visit slot (48 of them), a K and a V row stream
//! (F16, 8 heads x 128 = 1,024 values = 2 KiB per row) and a
//! short-convolution history. The 8 full-attention slots keep every
//! position: 16 demand-mapped context regions charged to the session's
//! account, 32 KiB per token in all. The 40 sliding-window slots keep rings
//! of window + one ubatch rows (80 fixed buffers). The 48 histories lie in
//! one buffer in slot order, the checkpoints' convolution component, which a
//! capture or restore copies whole. A device table of the 48 slots and the
//! last token's logits complete it; with a drafter its context
//! rows (DFlash2: five window layers of 2,048 rows) join them, with the
//! unused Markov vector of the removed DSpark drafter, which keeps the
//! component ids.
//!
//! For the cache, the full-attention slots are append rows, the
//! sliding-window slots window rows (the last 1,024, or the drafter's 2,048),
//! and everything else (convolution history, logits, position and block
//! framing) private state valid only at its exact boundary.
//!
//! Slots are not visits: slot `i < 24` is the first application of
//! physical layer `i` (prelude, the core's first pass, postlude), slots
//! 24..48 the core's second and third passes ([`slot_phys`],
//! [`slot_of_visit`]). The cache layout marks a component global by
//! [`Inkling2Config::phys_of_visit`] of its slot index, as the C++ does;
//! both give the global slots 5, 11, 17, 23, 29, 35, 41 and 47.
//!
//! Host arithmetic and the typed buffers of a created session; the copies
//! in and out of a session (`SessionStateAccess`) belong to the engine.

use gufo_cache::{
    ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Rows, first_chunk_row,
};
use gufo_hip::vmm::SessionState;
use gufo_hip::{DeviceBuffer, F16};
use gufo_mem::{RegionShape, StateBufferId, StateBytes, StateDeclaration};

use crate::config::Inkling2Config;

/// Visit slots of a session (`kVisits`).
pub const VISITS: usize = 48;
/// K or V width: 8 heads x 128 (`kKV`).
pub const KV: usize = 1024;
/// One K or V row, F16 (`kKvRowBytes`).
pub const KV_ROW_BYTES: usize = KV * 2;
/// Convolution channels of one visit: K, V, attention output and FFN output
/// (`kConvChannels`).
pub const CONV_CHANNELS: usize = 1024 + 1024 + 2304 + 2304;
/// One visit's convolution history, F32 `[6656][3]` (`kConvBytesPerVisit`).
pub const CONV_BYTES_PER_VISIT: usize = CONV_CHANNELS * 3 * 4;
/// `kConvBytes`.
pub const CONV_BYTES: usize = VISITS * CONV_BYTES_PER_VISIT;
/// Rows per cache chunk (`kRowsPerChunk`).
pub const ROWS_PER_CHUNK: Rows = 256;
/// Rows a sliding-window layer reads (`kWindowRows`).
pub const WINDOW_ROWS: Rows = 1024;
/// The private metadata component (`kMetaBytes`).
pub const META_BYTES: usize = 64;
/// Drafter layers after the 48 target slots: slot `VISITS + l`
/// (`kMaxDraftLayers`, `Drafter::kMaxLayers`).
pub const MAX_DRAFT_LAYERS: usize = 5;
/// The removed DSpark drafter's Markov vector, F32 `[2304]`: unused, it
/// keeps the component ids (`kDraftFBytes`).
pub const DRAFT_F_BYTES: usize = 2304 * 4;
/// Most tokens of one prefill pass (`Engine::kUbatch`): the window rings
/// hold one more pass than their window.
pub const UBATCH: u32 = 6144;
/// Tokens of a pass that is not the last (`Engine::kPassStride`): a
/// remainder of up to a ubatch runs as one pass instead of a full pass and a
/// short one.
pub const PASS_STRIDE: u32 = 4096;
/// K/V rows backed past a frontier, one prefill key tile
/// (`Session::kKvMarginRows`): the margin of the session's account.
pub const KV_MARGIN_ROWS: usize = 64;
/// One entry of the device slot table: K, V and convolution pointers, the
/// row capacity and padding (`fast::SlotEntry`).
pub const SLOT_ENTRY_BYTES: usize = 32;

/// The physical layer of visit slot `slot` (`NewSession`'s `phys`).
pub fn slot_phys(slot: usize) -> usize {
    if slot < 24 { slot } else { 6 + (slot - 24) % 12 }
}

/// The slot of visit `v`: the first pass of every layer keeps its own index,
/// the core's later passes take slots 24..48 (`DLayer`'s `slot`).
pub fn slot_of_visit(v: usize) -> usize {
    match v {
        0..18 => v,
        18..42 => v + 6,
        _ => v - 24,
    }
}

/// The context layers a drafter adds to a session (`DraftShape`); none:
/// `layers == 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftShape {
    pub layers: u32,
    /// Rows a window layer keeps.
    pub window: Rows,
    /// Layers that keep every position (none of the DFlash2 drafter's).
    pub global: [bool; MAX_DRAFT_LAYERS],
}

impl Default for DraftShape {
    fn default() -> Self {
        Self { layers: 0, window: WINDOW_ROWS, global: [false; MAX_DRAFT_LAYERS] }
    }
}

impl DraftShape {
    /// No drafter.
    pub fn none() -> Self {
        Self::default()
    }

    /// The DFlash2 drafter: five layers (`Drafter::kLayers`), every one
    /// keeping a window of 2,048 rows (`Drafter::kWindow`).
    pub fn dflash2() -> Self {
        Self {
            layers: crate::drafter::LAYERS as u32,
            window: crate::drafter::WINDOW as Rows,
            global: [false; MAX_DRAFT_LAYERS],
        }
    }

    /// The shape of `drafter` (none: no drafter; `DraftShape::Of`).
    pub fn of(drafter: Option<&crate::drafter::Drafter>) -> Self {
        if drafter.is_some() { Self::dflash2() } else { Self::none() }
    }

    /// Rows of the window rings with this drafter attached: the longer of
    /// the target's and the drafter's windows (`ring_window_`).
    pub fn ring_window(&self) -> u32 {
        self.window.max(WINDOW_ROWS) as u32
    }

    /// Rows of one sliding-window ring: the window and one pass of `ubatch`
    /// tokens (`Engine::ring_rows`).
    pub fn ring_rows(&self, ubatch: u32) -> u32 {
        self.ring_window() + ubatch
    }
}

/// Tokens of the next prefill pass when `remaining` tokens are left and a
/// pass takes at most `ubatch` (`Engine::NextPass`): all of them up to a
/// ubatch, else [`PASS_STRIDE`].
pub fn next_pass(remaining: usize, ubatch: u32) -> usize {
    let ubatch = ubatch as usize;
    if remaining <= ubatch { remaining } else { ubatch.min(PASS_STRIDE as usize) }
}

/// Whether a checkpoint at `boundary` can be captured inside the prefill
/// that consumes `consumed` tokens from `offset` in the passes of
/// [`next_pass`] (`Engine::CanCaptureInPass`): a boundary that ends its pass
/// always can; one inside a pass only while the window rows it needs, from
/// the first chunk of the longest window on, survive the rest of that pass
/// in the rings.
pub fn can_capture_in_pass(
    offset: usize,
    consumed: usize,
    boundary: usize,
    ubatch: u32,
    ring_window: u32,
) -> bool {
    if consumed == 0 || boundary <= offset || boundary >= offset + consumed {
        return false;
    }
    // The pass holding `boundary`.
    let mut u_end = offset + next_pass(consumed, ubatch);
    while u_end < boundary {
        u_end += next_pass(offset + consumed - u_end, ubatch);
    }
    let ubatch = ubatch as usize;
    if boundary == u_end {
        return true;
    }
    let chunk = ROWS_PER_CHUNK as usize;
    let window = ring_window as usize;
    let first_chunk = if boundary <= window { 0 } else { (boundary - window) / chunk * chunk };
    u_end - first_chunk <= window + ubatch
}

/// The buffers of one session as the core allocates them (`Engine::StateLayout`).
#[derive(Debug, Clone)]
pub struct SessionStateLayout {
    pub declaration: StateDeclaration,
    /// Per slot: K and V (global slots grow with the context, window slots
    /// are rings).
    pub k: Vec<StateBufferId>,
    pub v: Vec<StateBufferId>,
    /// Every slot's convolution history, in slot order.
    pub conv: StateBufferId,
    /// The device table of the 48 slots.
    pub table: StateBufferId,
    /// The logits of the last token, F32 `[n_vocab_text]`.
    pub logits: StateBufferId,
    /// Per drafter layer, with a drafter.
    pub draft_k: Vec<StateBufferId>,
    pub draft_v: Vec<StateBufferId>,
    /// The drafter's Markov vector.
    pub draft_f: Option<StateBufferId>,
}

/// Declares a session's state (`Engine::DeclareState`): per slot K and V,
/// then the convolution histories in one buffer (the C++ declares one per
/// slot after its K and V), the slot table, the logits and the drafter's
/// buffers. `ring_rows` is [`DraftShape::ring_rows`].
pub fn declare_session_state(
    config: &Inkling2Config,
    max_context: u32,
    ring_rows: u32,
    drafter: &DraftShape,
) -> Result<SessionStateLayout, String> {
    let error = |e: gufo_mem::ShapeError| format!("inkling2: session state: {e}");
    let mut state = StateDeclaration::new(KV_MARGIN_ROWS);
    let ring = ring_rows as usize;
    let context = RegionShape::new(KV_ROW_BYTES, max_context as usize);
    let (mut k, mut v) = (Vec::new(), Vec::new());
    for slot in 0..VISITS {
        if config.global_layer[slot_phys(slot)] {
            // Global slots keep every position: rows backed as they are written.
            k.push(state.context(context, 1).map_err(error)?);
            v.push(state.context(context, 1).map_err(error)?);
        } else {
            // Window slots keep a ring of window + one ubatch rows.
            k.push(state.fixed(KV_ROW_BYTES * ring));
            v.push(state.fixed(KV_ROW_BYTES * ring));
        }
    }
    let conv = state.fixed(CONV_BYTES);
    let table = state.fixed(VISITS * SLOT_ENTRY_BYTES);
    let logits = state.fixed(config.n_vocab_text as usize * 4);
    let (mut draft_k, mut draft_v, mut draft_f) = (Vec::new(), Vec::new(), None);
    if drafter.layers > 0 {
        for l in 0..drafter.layers as usize {
            if drafter.global[l] {
                draft_k.push(state.context(context, 1).map_err(error)?);
                draft_v.push(state.context(context, 1).map_err(error)?);
            } else {
                draft_k.push(state.fixed(KV_ROW_BYTES * ring));
                draft_v.push(state.fixed(KV_ROW_BYTES * ring));
            }
        }
        draft_f = Some(state.fixed(DRAFT_F_BYTES));
    }
    Ok(SessionStateLayout {
        declaration: state,
        k,
        v,
        conv,
        table,
        logits,
        draft_k,
        draft_v,
        draft_f,
    })
}

impl SessionStateLayout {
    /// Device bytes of one session, counted as `count`
    /// (`Engine::session_bytes`: pages where state is demand-mapped, sizes
    /// otherwise).
    pub fn session_bytes(&self, count: StateBytes) -> usize {
        self.declaration.bytes(count)
    }

    /// The part of [`SessionStateLayout::session_bytes`] in demand-mapped
    /// regions (`Engine::demand_mapped_bytes` counts their pages).
    pub fn context_bytes(&self, count: StateBytes) -> usize {
        self.declaration.context_bytes(count)
    }
}

/// The typed buffers of a created session (`Engine::NewSession`), taken
/// once from its [`SessionState`]. The global slots' buffers are regions:
/// rows are backed through [`DeviceBuffer::state_region`] before a launch
/// writes or reads them.
pub struct SessionBuffers {
    /// F16 `[rows][1024]` per slot: the context, or the ring's rows.
    pub k: Vec<DeviceBuffer<F16>>,
    pub v: Vec<DeviceBuffer<F16>>,
    /// F32 `[48][6656][3]`, slot after slot.
    pub conv: DeviceBuffer<f32>,
    /// The device slot table, [`SLOT_ENTRY_BYTES`] per slot; the engine
    /// writes it.
    pub table: DeviceBuffer<u8>,
    pub logits: DeviceBuffer<f32>,
    pub draft_k: Vec<DeviceBuffer<F16>>,
    pub draft_v: Vec<DeviceBuffer<F16>>,
    pub draft_f: Option<DeviceBuffer<f32>>,
}

impl SessionBuffers {
    /// Takes every buffer of `layout` from `state`, created from
    /// `layout.declaration`.
    pub fn take(state: &mut SessionState, layout: &SessionStateLayout) -> Result<Self, String> {
        fn each<T: gufo_hip::DeviceCopy>(
            state: &mut SessionState,
            ids: &[StateBufferId],
        ) -> Result<Vec<DeviceBuffer<T>>, String> {
            ids.iter().map(|&id| state.take(id).map_err(|e| e.to_string())).collect()
        }
        Ok(Self {
            k: each(state, &layout.k)?,
            v: each(state, &layout.v)?,
            conv: state.take(layout.conv).map_err(|e| e.to_string())?,
            table: state.take(layout.table).map_err(|e| e.to_string())?,
            logits: state.take(layout.logits).map_err(|e| e.to_string())?,
            draft_k: each(state, &layout.draft_k)?,
            draft_v: each(state, &layout.draft_v)?,
            draft_f: layout
                .draft_f
                .map(|id| state.take(id))
                .transpose()
                .map_err(|e| e.to_string())?,
        })
    }
}

/// What a component holds (`Part`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Meta,
    Logits,
    Conv,
    Key,
    Value,
    DraftF,
}

/// One component of the cache layout (`StateComponent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateComponent {
    pub descriptor: ComponentDescriptor,
    pub part: Part,
    /// The slot of a [`Part::Key`] or [`Part::Value`] row stream; `VISITS + l`
    /// for drafter layer `l`.
    pub visit: u32,
    pub global: bool,
}

/// Where the text stands inside the model's block structure, kept beside
/// the device state of a slot (`Block`; runner.cpp `Piece()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Block {
    Idle = 0,
    AfterHeader = 1,
    Text = 2,
    Thinking = 3,
    Tool = 4,
    ToolBody = 5,
}

/// The 64-byte private metadata component (`StateMeta`): a fixed
/// little-endian layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateMeta {
    pub version: u32,
    pub block: u32,
    pub position: u64,
    pub logits_valid: u32,
    pub ring_rows: u32,
    /// The drafter context: rows `[draft_first, draft_valid)` and the Markov
    /// vector of `draft_f_pos` (all zero without a drafter).
    pub draft_first: u64,
    pub draft_valid: u64,
    pub draft_f_pos: u64,
    pub reserved: [u8; 16],
}

impl Default for StateMeta {
    fn default() -> Self {
        Self {
            version: Self::VERSION,
            block: 0,
            position: 0,
            logits_valid: 0,
            ring_rows: 0,
            draft_first: 0,
            draft_valid: 0,
            draft_f_pos: 0,
            reserved: [0; 16],
        }
    }
}

impl StateMeta {
    /// `kVersion`.
    pub const VERSION: u32 = 2;

    /// The component's bytes, as the C++ struct lies in memory.
    pub fn to_bytes(&self) -> [u8; META_BYTES] {
        let mut out = [0u8; META_BYTES];
        out[0..4].copy_from_slice(&self.version.to_le_bytes());
        out[4..8].copy_from_slice(&self.block.to_le_bytes());
        out[8..16].copy_from_slice(&self.position.to_le_bytes());
        out[16..20].copy_from_slice(&self.logits_valid.to_le_bytes());
        out[20..24].copy_from_slice(&self.ring_rows.to_le_bytes());
        out[24..32].copy_from_slice(&self.draft_first.to_le_bytes());
        out[32..40].copy_from_slice(&self.draft_valid.to_le_bytes());
        out[40..48].copy_from_slice(&self.draft_f_pos.to_le_bytes());
        out[48..64].copy_from_slice(&self.reserved);
        out
    }

    pub fn from_bytes(bytes: &[u8; META_BYTES]) -> Self {
        let u32_at =
            |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let u64_at = |i: usize| u64::from(u32_at(i)) | (u64::from(u32_at(i + 4)) << 32);
        let mut reserved = [0u8; 16];
        reserved.copy_from_slice(&bytes[48..64]);
        Self {
            version: u32_at(0),
            block: u32_at(4),
            position: u64_at(8),
            logits_valid: u32_at(16),
            ring_rows: u32_at(20),
            draft_first: u64_at(24),
            draft_valid: u64_at(32),
            draft_f_pos: u64_at(40),
            reserved,
        }
    }
}

/// The component layout of a session's checkpoints (`StateLayout`).
#[derive(Debug, Clone)]
pub struct StateLayout {
    components: Vec<StateComponent>,
    ring_rows: u32,
    logits_bytes: usize,
    vocab: usize,
    drafter: bool,
}

impl StateLayout {
    /// `ring_rows`: rows of one sliding-window ring, at least the longest
    /// window + a chunk - 1 (the drafter's windows included). `drafter`: the
    /// drafter context the session also holds.
    pub fn new(c: &Inkling2Config, ring_rows: u32, drafter: DraftShape) -> Result<Self, String> {
        if Rows::from(ring_rows) < WINDOW_ROWS.max(drafter.window) + ROWS_PER_CHUNK - 1
            || drafter.layers as usize > MAX_DRAFT_LAYERS
        {
            return Err("inkling2: sliding-window ring smaller than a checkpoint keeps".into());
        }
        let mut components = Vec::new();
        let mut window = WINDOW_ROWS;
        let mut add = |part: Part,
                       kind: ComponentKind,
                       row: usize,
                       state: usize,
                       visit: u32,
                       global: bool,
                       window: Rows| {
            let id = components.len() as u32 + 1;
            components.push(StateComponent {
                descriptor: ComponentDescriptor {
                    id: ComponentId(id),
                    layout_version: 1,
                    kind,
                    row_bytes: row,
                    rows_per_chunk: if row != 0 { ROWS_PER_CHUNK } else { 0 },
                    state_bytes: state,
                    window_rows: if kind == ComponentKind::WindowRows { window } else { 0 },
                },
                part,
                visit,
                global,
            });
        };
        let rows_kind = |global: bool| {
            if global { ComponentKind::AppendRows } else { ComponentKind::WindowRows }
        };
        let logits_bytes = c.n_vocab_text as usize * 4;
        add(Part::Meta, ComponentKind::PrivateState, 0, META_BYTES, 0, false, window);
        add(Part::Logits, ComponentKind::PrivateState, 0, logits_bytes, 0, false, window);
        add(Part::Conv, ComponentKind::PrivateState, 0, CONV_BYTES, 0, false, window);
        for visit in 0..VISITS as u32 {
            let global = c.global_layer[c.phys_of_visit(visit) as usize];
            add(Part::Key, rows_kind(global), KV_ROW_BYTES, 0, visit, global, window);
            add(Part::Value, rows_kind(global), KV_ROW_BYTES, 0, visit, global, window);
        }
        if drafter.layers > 0 {
            add(Part::DraftF, ComponentKind::PrivateState, 0, DRAFT_F_BYTES, 0, false, window);
            window = drafter.window;
            for l in 0..drafter.layers {
                let global = drafter.global[l as usize];
                let visit = VISITS as u32 + l;
                add(Part::Key, rows_kind(global), KV_ROW_BYTES, 0, visit, global, window);
                add(Part::Value, rows_kind(global), KV_ROW_BYTES, 0, visit, global, window);
            }
        }
        Ok(Self {
            components,
            ring_rows,
            logits_bytes,
            vocab: c.n_vocab_text as usize,
            drafter: drafter.layers > 0,
        })
    }

    pub fn components(&self) -> &[StateComponent] {
        &self.components
    }

    /// The component `id` (`Component`).
    pub fn component(&self, id: ComponentId) -> Result<&StateComponent, String> {
        (id.0 as usize)
            .checked_sub(1)
            .and_then(|i| self.components.get(i))
            .ok_or_else(|| "invalid Inkling 2 component id".to_string())
    }

    pub fn ring_rows(&self) -> u32 {
        self.ring_rows
    }

    pub fn logits_bytes(&self) -> usize {
        self.logits_bytes
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn drafter(&self) -> bool {
        self.drafter
    }

    /// The frontier of every component of a session at `position` tokens
    /// (`Positions`).
    pub fn positions(&self, position: Rows) -> Vec<ComponentPosition> {
        self.components
            .iter()
            .map(|c| ComponentPosition { id: c.descriptor.id, valid_rows: position })
            .collect()
    }

    /// The rows (or private bytes) a restore to `position` writes into a
    /// component (`RestoreRange`): of window rows only those a continuation
    /// reads, `[first_chunk_row, position)`.
    pub fn restore_range(d: &ComponentDescriptor, position: Rows) -> (Rows, Rows) {
        if d.kind == ComponentKind::PrivateState {
            return (0, d.state_bytes as Rows);
        }
        (first_chunk_row(d, position), position)
    }

    /// The private bytes of a checkpoint (`PrivateBytes`).
    pub fn private_bytes(&self) -> usize {
        self.components.iter().map(|c| c.descriptor.state_bytes).sum()
    }

    /// Device bytes of a session's rows and convolution histories for
    /// `context` tokens (`SessionBytes`): global row streams take `context`
    /// rows, window streams `ring_rows`. Unlike
    /// [`SessionStateLayout::session_bytes`], it leaves out the slot table
    /// and the logits.
    pub fn session_bytes(&self, context: u32) -> usize {
        let mut bytes = CONV_BYTES + if self.drafter { DRAFT_F_BYTES } else { 0 };
        for c in &self.components {
            if c.descriptor.kind.has_rows() {
                let rows = if c.global { context } else { self.ring_rows };
                bytes += c.descriptor.row_bytes * rows as usize;
            }
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn config() -> Inkling2Config {
        let mut c = Inkling2Config::default();
        for il in 0..c.n_phys as usize {
            c.global_layer[il] = il % 6 == 5;
        }
        c
    }

    const GLOBAL_SLOTS: [usize; 8] = [5, 11, 17, 23, 29, 35, 41, 47];

    #[test]
    fn slots_and_visits() {
        let c = config();
        for v in 0..VISITS {
            assert_eq!(
                slot_phys(slot_of_visit(v)),
                c.phys_of_visit(v as u32) as usize,
                "visit {v}"
            );
        }
        let mut slots: Vec<usize> = (0..VISITS).map(slot_of_visit).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..VISITS).collect::<Vec<_>>());
        // The drafter's features: the inputs of visits 5, 23 and 41.
        assert_eq!([5, 23, 41].map(slot_of_visit), [5, 29, 47]);
        // Global by slot (the engine) and by visit index (the cache layout)
        // agree.
        let by_slot: Vec<usize> = (0..VISITS).filter(|&s| c.global_layer[slot_phys(s)]).collect();
        let by_visit: Vec<usize> =
            (0..VISITS).filter(|&s| c.global_layer[c.phys_of_visit(s as u32) as usize]).collect();
        assert_eq!(by_slot, GLOBAL_SLOTS);
        assert_eq!(by_visit, GLOBAL_SLOTS);
    }

    #[test]
    fn ring_rows_are_window_plus_one_pass() {
        assert_eq!(DraftShape::none().ring_rows(UBATCH), 1024 + 6144);
        assert_eq!(DraftShape::dflash2().ring_rows(UBATCH), 2048 + 6144);
        assert_eq!(DraftShape::none().ring_rows(2048), 3072);
    }

    #[test]
    fn declared_state_sizes_equal_the_cpp() {
        let c = config();
        let ring = DraftShape::none().ring_rows(UBATCH) as usize;
        for context in [1u32, 4096, 65_536, 1_048_576] {
            let layout =
                declare_session_state(&c, context, ring as u32, &DraftShape::none()).unwrap();
            let d = &layout.declaration;
            assert_eq!(d.margin_tokens(), 64);
            assert_eq!(d.buffers().len(), 48 * 2 + 3);
            // 16 context regions of the 8 global slots: 32 KiB per token.
            assert_eq!(layout.context_bytes(StateBytes::Size), 32 * 1024 * context as usize);
            assert_eq!(
                d.buffers().iter().filter(|b| b.kind == gufo_mem::StateKind::Context).count(),
                16
            );
            // 80 rings of 7,168 rows: 1,120 MiB.
            let rings = 80 * 2048 * ring;
            assert_eq!(rings, 1120 << 20);
            let fixed = rings + 48 * 79_872 + 48 * 32 + 200_058 * 4;
            assert_eq!(
                layout.session_bytes(StateBytes::Size),
                32 * 1024 * context as usize + fixed
            );
            // Pages: every region rounds up to whole 2 MiB pages.
            let pages = (context as usize * 2048).div_ceil(2 << 20) * (2 << 20);
            assert_eq!(layout.context_bytes(StateBytes::Pages), 16 * pages);
            // Fixed buffers count at their size either way.
            assert_eq!(layout.session_bytes(StateBytes::Pages), 16 * pages + fixed);
        }
        // The buffer order: K and V per slot, then the histories, the table
        // and the logits.
        let layout = declare_session_state(&c, 4096, ring as u32, &DraftShape::none()).unwrap();
        let d = &layout.declaration;
        assert_eq!(d.buffer_bytes(layout.k[0], StateBytes::Size), Some(2048 * 7168));
        assert_eq!(d.buffer_bytes(layout.v[5], StateBytes::Size), Some(2048 * 4096));
        assert_eq!(d.buffer_bytes(layout.conv, StateBytes::Size), Some(48 * 79_872));
        assert_eq!(d.buffer_bytes(layout.table, StateBytes::Size), Some(1536));
        assert_eq!(d.buffer_bytes(layout.logits, StateBytes::Size), Some(800_232));
        assert_eq!([layout.k[1], layout.v[1], layout.conv].map(StateBufferId::index), [2, 3, 96]);
        assert_eq!(layout.logits.index(), 98);
        assert!(layout.draft_f.is_none() && layout.draft_k.is_empty());
        assert!(declare_session_state(&c, 0, ring as u32, &DraftShape::none()).is_err());
    }

    #[test]
    fn drafter_state() {
        let c = config();
        let context = 32_000u32;
        // Five rings per K and V, then the (unused) Markov vector.
        let dflash2 = DraftShape::dflash2();
        let ring = dflash2.ring_rows(UBATCH);
        let plain = declare_session_state(&c, context, ring, &DraftShape::none()).unwrap();
        let layout = declare_session_state(&c, context, ring, &dflash2).unwrap();
        assert_eq!(
            layout.session_bytes(StateBytes::Size) - plain.session_bytes(StateBytes::Size),
            10 * 2048 * 8192 + 9216
        );
        assert_eq!(layout.context_bytes(StateBytes::Size), plain.context_bytes(StateBytes::Size));
        assert_eq!(layout.draft_k.len(), 5);
        assert_eq!(layout.draft_f.map(StateBufferId::index), Some(99 + 10));
    }

    #[test]
    fn cache_components() {
        let c = config();
        let ring = UBATCH + 1024;
        let layout = StateLayout::new(&c, ring, DraftShape::none()).unwrap();
        let comps = layout.components();
        assert_eq!(comps.len(), 3 + 96);
        assert_eq!(
            comps[..3].iter().map(|x| (x.part, x.descriptor.state_bytes)).collect::<Vec<_>>(),
            [(Part::Meta, 64), (Part::Logits, 800_232), (Part::Conv, 3_833_856)]
        );
        for (i, comp) in comps.iter().enumerate() {
            assert_eq!(comp.descriptor.id, ComponentId(i as u32 + 1));
            assert_eq!(layout.component(comp.descriptor.id).unwrap(), comp);
            assert_eq!(comp.descriptor.layout_version, 1);
        }
        for (slot, pair) in comps[3..].chunks(2).enumerate() {
            let global = GLOBAL_SLOTS.contains(&slot);
            for (comp, part) in pair.iter().zip([Part::Key, Part::Value]) {
                let d = &comp.descriptor;
                assert_eq!((comp.part, comp.visit, comp.global), (part, slot as u32, global));
                assert_eq!((d.row_bytes, d.rows_per_chunk, d.state_bytes), (2048, 256, 0));
                let (kind, window) = if global {
                    (ComponentKind::AppendRows, 0)
                } else {
                    (ComponentKind::WindowRows, 1024)
                };
                assert_eq!((d.kind, d.window_rows), (kind, window));
            }
        }
        assert!(layout.component(ComponentId(0)).is_err());
        assert!(layout.component(ComponentId(100)).is_err());
        assert_eq!(layout.private_bytes(), 64 + 800_232 + 3_833_856);
        assert_eq!(layout.positions(77).len(), 99);
        assert!(layout.positions(77).iter().all(|p| p.valid_rows == 77));
        assert!(!layout.drafter());
        assert_eq!(
            (layout.vocab(), layout.logits_bytes(), layout.ring_rows()),
            (200_058, 800_232, 7168)
        );
        // Rows and histories of a session: 8 x 2 global streams, 40 x 2 rings.
        assert_eq!(layout.session_bytes(1000), 3_833_856 + 16 * 2048 * 1000 + 80 * 2048 * 7168);
    }

    #[test]
    fn drafter_components() {
        let c = config();
        // Five window layers of 2,048 rows after the (unused) Markov vector;
        // the target's windows stay 1,024.
        let layout = StateLayout::new(&c, 2048 + 4096, DraftShape::dflash2()).unwrap();
        let comps = layout.components();
        assert_eq!(comps.len(), 99 + 11);
        assert_eq!((comps[99].part, comps[99].descriptor.state_bytes), (Part::DraftF, 9216));
        assert_eq!(comps[3].descriptor.window_rows, 1024);
        let rows: Vec<_> = comps[100..]
            .iter()
            .map(|x| (x.part, x.visit, x.global, x.descriptor.kind, x.descriptor.window_rows))
            .collect();
        let want: Vec<_> = (48..53)
            .flat_map(|v| {
                [Part::Key, Part::Value].map(|p| (p, v, false, ComponentKind::WindowRows, 2048))
            })
            .collect();
        assert_eq!(rows, want);
        assert_eq!(
            layout.session_bytes(10),
            3_833_856 + 9216 + 16 * 2048 * 10 + 90 * 2048 * (2048 + 4096)
        );
        // A ring must hold the longest window and a chunk.
        assert!(StateLayout::new(&c, 2048 + 254, DraftShape::dflash2()).is_err());
        assert!(StateLayout::new(&c, 2048 + 255, DraftShape::dflash2()).is_ok());
        assert!(StateLayout::new(&c, 1024 + 254, DraftShape::none()).is_err());
        let six = DraftShape { layers: 6, ..DraftShape::dflash2() };
        assert!(StateLayout::new(&c, 8192, six).is_err());
    }

    #[test]
    fn restore_ranges() {
        let window = ComponentDescriptor::window(1, 1, 2048, 256, 1024);
        assert_eq!(StateLayout::restore_range(&window, 1000), (0, 1000));
        assert_eq!(StateLayout::restore_range(&window, 1300), (256, 1300));
        assert_eq!(StateLayout::restore_range(&window, 5000), (3840, 5000));
        let append = ComponentDescriptor::append(2, 1, 2048, 256);
        assert_eq!(StateLayout::restore_range(&append, 5000), (0, 5000));
        let private = ComponentDescriptor::private(3, 1, 64);
        assert_eq!(StateLayout::restore_range(&private, 5000), (0, 64));
    }

    #[test]
    fn meta_bytes_round_trip() {
        let meta = StateMeta {
            block: Block::Thinking as u32,
            position: 0x0102_0304_0506_0708,
            logits_valid: 1,
            ring_rows: 5120,
            draft_first: 3,
            draft_valid: 4,
            draft_f_pos: 5,
            ..StateMeta::default()
        };
        let bytes = meta.to_bytes();
        assert_eq!(bytes[..4], 2u32.to_le_bytes());
        assert_eq!(bytes[4..8], 3u32.to_le_bytes());
        assert_eq!(bytes[8..16], 0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(bytes[20..24], 5120u32.to_le_bytes());
        assert_eq!(bytes[40..48], 5u64.to_le_bytes());
        assert_eq!(StateMeta::from_bytes(&bytes), meta);
    }

    #[test]
    fn passes() {
        // A remainder of up to a ubatch is one pass; longer prefills go in
        // strides.
        assert_eq!(next_pass(100, UBATCH), 100);
        assert_eq!(next_pass(6144, UBATCH), 6144);
        assert_eq!(next_pass(6145, UBATCH), 4096);
        assert_eq!(next_pass(20_000, UBATCH), 4096);
        // A ubatch below the stride is the stride.
        assert_eq!(next_pass(5000, 2048), 2048);
    }

    #[test]
    fn in_pass_checkpoints() {
        let (u, w) = (UBATCH, 1024);
        // The end of a pass, and outside the pass.
        assert!(can_capture_in_pass(0, 8192, 4096, u, w));
        assert!(!can_capture_in_pass(0, 8192, 0, u, w));
        assert!(!can_capture_in_pass(0, 8192, 8192, u, w));
        assert!(!can_capture_in_pass(0, 0, 10, u, w));
        // Inside the first pass the rows from the boundary's first chunk
        // survive the pass's end while they fit the ring.
        assert!(can_capture_in_pass(0, 8192, 100, u, w));
        assert!(can_capture_in_pass(0, 8192, 1024, u, w));
        // A short last pass.
        assert!(can_capture_in_pass(4096, 1000, 4500, u, w));
        // Every interior boundary of two strides fits: the ring is window +
        // ubatch.
        assert!((1..8192).all(|b| can_capture_in_pass(0, 8192, b, u, w)));
        // A stride and a remainder of a whole ubatch from off a chunk
        // boundary can lose them: the rows from 3,072 on span 7,268 rows at
        // the end of the second pass at 10,340.
        assert!(can_capture_in_pass(100, 10_240, 4196, u, w));
        assert!(!can_capture_in_pass(100, 10_240, 4197, u, w));
        assert!(!can_capture_in_pass(100, 10_240, 4351, u, w));
        assert!(can_capture_in_pass(100, 10_240, 4352, u, w));
    }
}
