//! The checkpoint layout of DeepSeek V4 Flash (Gufo v0.34.0
//! `src/models/deepseek_v4_flash/continuation_layout.{hpp,cpp}`) and the
//! engine's inventory of it.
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
//! The engine's [`inventory`] declares exactly these components: the
//! compressed rows follow a count of their own, one per compression ratio
//! ([`Geometry::counter_ratios`]), and the layer states and DSpark windows
//! are assembled from their tensors' device pieces ([`device_pieces`]), as
//! C++'s adapter assembles them.
use gufo_cache::{
    ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, CostEstimate, Rows,
};
use gufo_ext_llm::Inventory;

use crate::dspark_policy::RequestState;
use crate::graph::{ContinuationTensor, Graph, ratio};
use crate::shape::{N_HEAD_DIM, N_INDEXER_HEAD_DIM, N_LAYER, N_SWA, N_VOCAB};

/// `kContinuationMetadataBytes`.
pub const METADATA_BYTES: usize = 192;
/// The layout version every component carries, which the identity repeats.
const LAYOUT_VERSION: u32 = 1;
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

    /// The compression ratios in the order of the inventory's counters:
    /// counter `c` (from one) counts the compressed rows of ratio
    /// `counter_ratios()[c - 1]`, one per that many tokens.
    pub fn counter_ratios(&self) -> Vec<u32> {
        let mut ratios: Vec<u32> = self.ratios.iter().copied().filter(|&r| r != 0).collect();
        ratios.sort_unstable();
        ratios.dedup();
        ratios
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
                    layout_version: LAYOUT_VERSION,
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
                let chunk =
                    if r == OVERLAPPED_RATIO { DENSE_CHUNK_ROWS } else { SPARSE_CHUNK_ROWS };
                add(Part::AttentionRows, head_row, chunk, 0, layer);
            }
            if r == OVERLAPPED_RATIO {
                add(Part::IndexerRows, indexer_row, DENSE_CHUNK_ROWS, 0, layer);
            }
        }
        for stage in 0..g.draft_stages {
            add(Part::DraftWindow, 0, 0, g.window as usize * head_row, stage);
        }
        Ok(Self { geometry, context, components })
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

    /// The tokens one of a component's rows covers: compressed rows count
    /// one per `ratio` tokens.
    pub fn ratio_of(&self, component: &Component) -> u32 {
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
        self.components.iter().map(|c| c.descriptor.state_bytes).sum()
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
        for value in [self.version, self.position, self.draft_tokens, self.draft_capture] {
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
        put(&[u8::from(r.plain_only), u8::from(r.force_plain_request), 0, 0]);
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

/// The parts the inventory names a state's components by; the layer, or
/// DSpark stage, is the component's index.
pub mod parts {
    pub const TOKENS: u32 = 1;
    pub const LOGITS: u32 = 2;
    pub const LAYER: u32 = 3;
    pub const ATTENTION_ROWS: u32 = 4;
    pub const INDEXER_ROWS: u32 = 5;
    pub const DRAFT_WINDOW: u32 = 6;
}

/// A fixed least-squares fit of the retained gfx1151 depth sweep (Gufo's
/// BENCHMARKS.md of this model); the restore rates are shared measured
/// hardware controls. Diagnostic only (`event=cost_estimate`).
pub fn cost(speculative: bool) -> CostEstimate {
    let (d, e) = if speculative {
        (0.002291861115, 0.000866333072)
    } else {
        (0.002276678925, 0.000892284196)
    };
    CostEstimate { d, e, ram_bytes_per_second: 96e9, disk_bytes_per_second: 3.3e9 }
}

/// The engine's inventory of `layout` (`speculative`: the states draft
/// with DSpark): C++'s components in C++'s order with C++'s descriptors,
/// the compressed rows counted by their ratio's counter. The identity adds
/// the layout version, the context and the mode, as C++'s adapter does.
pub fn inventory(layout: &Layout, speculative: bool) -> Inventory {
    let ratios = layout.geometry().counter_ratios();
    let counter = |ratio: u32| ratios.iter().position(|&r| r == ratio).map_or(0, |i| i as u32 + 1);
    let mut inventory = Inventory::new(layout.context(), LAYOUT_VERSION);
    for c in layout.components() {
        let d = &c.descriptor;
        match c.part {
            Part::Tokens => inventory.append_rows(parts::TOKENS, 0, d.row_bytes, d.rows_per_chunk),
            Part::Logits => inventory.private(parts::LOGITS, 0, d.state_bytes),
            Part::Metadata => inventory.engine_metadata(d.state_bytes),
            Part::LayerState => inventory.private_pieces(parts::LAYER, c.index, d.state_bytes),
            Part::AttentionRows => inventory.counted_append_rows(
                parts::ATTENTION_ROWS,
                c.index,
                d.row_bytes,
                d.rows_per_chunk,
                counter(layout.ratio_of(c)),
            ),
            Part::IndexerRows => inventory.counted_append_rows(
                parts::INDEXER_ROWS,
                c.index,
                d.row_bytes,
                d.rows_per_chunk,
                counter(layout.ratio_of(c)),
            ),
            Part::DraftWindow => {
                inventory.private_pieces(parts::DRAFT_WINDOW, c.index, d.state_bytes)
            }
        };
    }
    inventory
        .cost(cost(speculative))
        .identify(LAYOUT_VERSION)
        .identify(layout.context())
        .identify(u32::from(speculative));
    inventory
}

/// A piece of a private component's logical bytes (`Region::Piece`): the
/// device bytes of `tensor` from `tensor_offset`, at `offset` in the
/// component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub tensor: ContinuationTensor,
    pub tensor_offset: u64,
    pub offset: usize,
    pub bytes: usize,
}

/// The logical byte layout of a layer's state (`Part::LayerState`) or a
/// DSpark stage's window (`Part::DraftWindow`) at a frontier of `position`
/// tokens (`PrivateRegion`): the live ring rows oldest first, then a
/// layer's compressor frontiers. A load may arrive before the metadata, so
/// rings are placed from the frontier alone.
pub fn device_pieces(
    graph: &Graph,
    geometry: &Geometry,
    part: Part,
    index: u32,
    position: u32,
) -> Result<Vec<Piece>, &'static str> {
    let head_row = geometry.head_dim as usize * 4;
    let mut pieces = Vec::new();
    let mut offset = 0;
    let mut add = |tensor: ContinuationTensor, at: u64, bytes: usize, offset: &mut usize| {
        if bytes != 0 {
            pieces.push(Piece { tensor, tensor_offset: at, offset: *offset, bytes });
        }
        *offset += bytes;
    };
    let ring = |tensor: ContinuationTensor,
                capacity: u32,
                live: u32,
                offset: &mut usize,
                add: &mut dyn FnMut(ContinuationTensor, u64, usize, &mut usize)|
     -> Result<(), &'static str> {
        if live > capacity || (capacity == 0 && live != 0) {
            return Err("DeepSeek ring exceeds its capacity");
        }
        if live == 0 {
            return Ok(());
        }
        let first = (position - live) % capacity;
        let tail = live.min(capacity - first);
        add(tensor, u64::from(first) * head_row as u64, tail as usize * head_row, offset);
        add(tensor, 0, (live - tail) as usize * head_row, offset);
        Ok(())
    };
    match part {
        Part::DraftWindow => {
            let r = graph.draft_ring(position);
            ring(ContinuationTensor::DraftWindow, r.capacity, r.live, &mut offset, &mut add)?;
        }
        Part::LayerState => {
            let r = graph.raw_ring(position);
            if r.live > geometry.window {
                return Err("DeepSeek raw window exceeds its component");
            }
            ring(ContinuationTensor::Raw, r.capacity, r.live, &mut offset, &mut add)?;
            offset = geometry.window as usize * head_row;
            let ratio = geometry.ratios[index as usize];
            if ratio != 0 {
                let attention = compressor_state_bytes(ratio, geometry.head_dim);
                add(ContinuationTensor::AttentionValues, 0, attention, &mut offset);
                add(ContinuationTensor::AttentionScores, 0, attention, &mut offset);
            }
            if ratio == OVERLAPPED_RATIO {
                let indexer = compressor_state_bytes(ratio, geometry.indexer_head_dim);
                add(ContinuationTensor::IndexerValues, 0, indexer, &mut offset);
                add(ContinuationTensor::IndexerScores, 0, indexer, &mut offset);
            }
        }
        _ => return Err("component is not private device state"),
    }
    Ok(pieces)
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
        layout.components().iter().filter(|c| c.part == part).count()
    }

    /// `TestInventory`.
    #[test]
    fn inventory() {
        let layout = Layout::new(production(0), 131072).unwrap();
        assert_eq!(count(&layout, Part::LayerState), 43, "every layer keeps a sliding window");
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
            assert_eq!(component.descriptor.id.0 as usize, i + 1, "IDs are dense from one");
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
        let shape = |ratios: Vec<u32>| Geometry { ratios, ..production(0) };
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
        assert!(layout.positions(4097).is_err(), "a frontier beyond context is rejected");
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
                assert!(d.rows_per_chunk == 0 && d.row_bytes == 0, "private state has no rows");
            } else if component.part != Part::Tokens {
                assert!(
                    d.rows_per_chunk as usize * d.row_bytes >= 65536,
                    "a device-row chunk fills a backing page"
                );
            }
        }
    }

    /// The inventory declares the layout's components with C++'s
    /// descriptors; each compressed row component follows the counter of
    /// its ratio, which stands at the layout's positions.
    #[test]
    fn inventory_keeps_the_cpp_components() {
        use gufo_ext_llm::Storage;

        assert_eq!(production(0).counter_ratios(), [4, 128]);
        for speculative in [false, true] {
            let layout = Layout::new(production(u32::from(speculative) * 3), 8192).unwrap();
            // `inventory` is also the name of `TestInventory`'s port.
            let inventory = super::inventory(&layout, speculative);
            inventory.check().unwrap();
            assert_eq!(inventory.context(), 8192);
            assert_eq!(inventory.counters(), 3, "the position and one counter per ratio");
            assert_eq!(inventory.components().len(), layout.components().len());
            let tokens = 1031u32;
            let positions = layout.positions(tokens).unwrap();
            let ratios = layout.geometry().counter_ratios();
            for ((c, i), p) in
                layout.components().iter().zip(inventory.components()).zip(&positions)
            {
                assert_eq!(c.descriptor, i.descriptor, "{:?} keeps C++'s descriptor", c.part);
                let counted = match i.counter {
                    0 => tokens,
                    counter => tokens / ratios[counter as usize - 1],
                };
                assert_eq!(Rows::from(counted), p.valid_rows, "{:?} rows", c.part);
                let expected = match c.part {
                    Part::Metadata => Storage::Metadata,
                    Part::Tokens => Storage::State { part: parts::TOKENS, layer: 0 },
                    Part::Logits => Storage::State { part: parts::LOGITS, layer: 0 },
                    Part::LayerState => Storage::Pieces { part: parts::LAYER, layer: c.index },
                    Part::AttentionRows => {
                        Storage::State { part: parts::ATTENTION_ROWS, layer: c.index }
                    }
                    Part::IndexerRows => {
                        Storage::State { part: parts::INDEXER_ROWS, layer: c.index }
                    }
                    Part::DraftWindow => {
                        Storage::Pieces { part: parts::DRAFT_WINDOW, layer: c.index }
                    }
                };
                assert_eq!(i.storage, expected);
            }
            let mut identity = Vec::new();
            for value in [1u32, 8192, u32::from(speculative)] {
                identity.extend_from_slice(&value.to_le_bytes());
            }
            assert_eq!(inventory.identity(), identity, "C++'s adapter identity");
            assert_eq!(inventory.private_bytes(), layout.private_bytes());
            assert_eq!(inventory.cost_estimate(), Some(cost(speculative)));
        }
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
        let metadata =
            Metadata { version: 1, position: 97, draft_tokens: 97, draft_capture: 1, request };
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
