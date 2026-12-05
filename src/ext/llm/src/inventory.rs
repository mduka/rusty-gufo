//! The inventory of an engine's state: its components in the component
//! cache's terms, where each one's bytes live and how the host copies them.
//! The host derives the cache adapter from it: component positions,
//! captures and restores, write guards before a pass and the checks of a
//! restore.

use gufo_cache::{ComponentDescriptor, ComponentId, ComponentKind, CostEstimate, Rows};
use gufo_hip::cache_backing::PreparedRuns;
use gufo_hip::{DeviceSlice, DeviceSliceMut, Launch, LaunchError, Stream};

/// Where a component's bytes live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// The state's memory, which the engine names by `part` and `layer`:
    /// on the device ([`EngineState::device`](crate::EngineState::device))
    /// or, while the state keeps it there, on the host
    /// ([`EngineState::read_host`](crate::EngineState::read_host)).
    State { part: u32, layer: u32 },
    /// A private block the state assembles from device pieces
    /// ([`EngineState::pieces`](crate::EngineState::pieces)): bytes no
    /// piece covers read as zeros and are not loaded.
    Pieces { part: u32, layer: u32 },
    /// Append rows the state keeps striped across device planes
    /// ([`EngineState::planes`](crate::EngineState::planes)), such as a
    /// head-major KV cache: plane `i` holds bytes `i * width..(i + 1) *
    /// width` of every row, row after row from row zero, where `width` is
    /// the row's bytes over the planes. The host copies them with one
    /// strided copy per plane (Gufo's per-head 2D copies).
    Planes { part: u32, layer: u32 },
    /// The continuation metadata (`ContinuationMetadata`): `version`, then
    /// the frontier's position, as little-endian words, zeros to the
    /// component's size. The host writes it on capture and checks it on
    /// restore.
    Position { version: u32 },
    /// Metadata the engine encodes
    /// ([`EngineState::metadata`](crate::EngineState::metadata)) and checks
    /// on restore.
    Metadata,
}

#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub descriptor: ComponentDescriptor,
    pub storage: Storage,
    /// The state's count its rows follow
    /// ([`EngineState::rows`](crate::EngineState::rows)): zero for the
    /// position, which every component without rows of its own follows.
    pub counter: u32,
}

/// Bytes of a [`Storage::Pieces`] component at `offset` in it.
#[derive(Clone, Copy)]
pub struct Piece<'a> {
    pub offset: usize,
    pub bytes: DeviceSlice<'a, u8>,
}

/// A [`Piece`] a restore writes.
pub struct PieceMut<'a> {
    pub offset: usize,
    pub bytes: DeviceSliceMut<'a, u8>,
}

/// The gather kernel of [`Transfers::Gathered`]: every run of a checked
/// batch in one launch (`CopyRuns`).
pub type GatherLaunch = fn(&Stream, Option<&PreparedRuns<'_>>) -> Result<Launch, LaunchError>;

/// How the host copies a state's device components.
#[derive(Debug, Clone, Copy, Default)]
pub enum Transfers {
    /// Each copy on a transfer stream, after the engine's stream finished
    /// its work: a capture synchronizes the stream first; a restore orders
    /// its copies after it, or settles it once beside decoding.
    #[default]
    Settled,
    /// A slot's copies gather into launches of the engine's kernel on the
    /// engine's stream; a capture gathers on a copy stream behind a fence of
    /// the slot's own work, without the engine's lock; restores stay inline
    /// on the engine's stream. Copies the kernel cannot take use transfer
    /// streams ordered after the engine's.
    Gathered(GatherLaunch),
}

/// An engine's state inventory (`ContinuationLayout`): its components in
/// order, numbered from one, and the part of the compatibility identity the
/// layout contributes. IDs refer to this representation, never to an
/// allocation or a serving slot.
#[derive(Debug, Clone)]
pub struct Inventory {
    context: u32,
    layout_version: u32,
    ring: u32,
    transfers: Transfers,
    lends: bool,
    cost: Option<CostEstimate>,
    reassignment_batch: Option<usize>,
    components: Vec<Component>,
    identity: Vec<u8>,
}

impl Inventory {
    /// An empty inventory of states with `context` rows; components carry
    /// `layout_version`.
    pub fn new(context: u32, layout_version: u32) -> Self {
        Self {
            context,
            layout_version,
            ring: 0,
            transfers: Transfers::Settled,
            lends: false,
            cost: None,
            reassignment_batch: None,
            components: Vec::new(),
            identity: Vec::new(),
        }
    }

    fn add(&mut self, mut descriptor: ComponentDescriptor, storage: Storage) -> &mut Self {
        descriptor.id = ComponentId(self.components.len() as u32 + 1);
        descriptor.layout_version = self.layout_version;
        self.components.push(Component { descriptor, storage, counter: 0 });
        self
    }

    /// Rows that are final once written (`AppendRows`), `row_bytes` each,
    /// moving in chunks of `chunk_rows`.
    pub fn append_rows(
        &mut self,
        part: u32,
        layer: u32,
        row_bytes: usize,
        chunk_rows: Rows,
    ) -> &mut Self {
        self.add(
            ComponentDescriptor::append(0, 0, row_bytes, chunk_rows),
            Storage::State { part, layer },
        )
    }

    /// Append rows whose count is the state's `counter` (at least one)
    /// instead of its position: rows that stand for several tokens each, or
    /// trail the position by a few.
    pub fn counted_append_rows(
        &mut self,
        part: u32,
        layer: u32,
        row_bytes: usize,
        chunk_rows: Rows,
        counter: u32,
    ) -> &mut Self {
        self.append_rows(part, layer, row_bytes, chunk_rows);
        self.count_last(counter)
    }

    /// [`counted_append_rows`](Self::counted_append_rows) the state keeps
    /// striped across device planes ([`Storage::Planes`]).
    pub fn counted_append_planes(
        &mut self,
        part: u32,
        layer: u32,
        row_bytes: usize,
        chunk_rows: Rows,
        counter: u32,
    ) -> &mut Self {
        self.add(
            ComponentDescriptor::append(0, 0, row_bytes, chunk_rows),
            Storage::Planes { part, layer },
        );
        self.count_last(counter)
    }

    fn count_last(&mut self, counter: u32) -> &mut Self {
        assert!(counter > 0, "counter zero is the state's position");
        if let Some(component) = self.components.last_mut() {
            component.counter = counter;
        }
        self
    }

    /// Rows of which a continuation reads the last `window` (`WindowRows`),
    /// held in the state's ring of [`ring`](Self::ring) rows.
    pub fn window_rows(
        &mut self,
        part: u32,
        layer: u32,
        row_bytes: usize,
        chunk_rows: Rows,
        window: Rows,
    ) -> &mut Self {
        self.add(
            ComponentDescriptor::window(0, 0, row_bytes, chunk_rows, window),
            Storage::State { part, layer },
        )
    }

    /// A block of `bytes` copied whole (`PrivateState`).
    pub fn private(&mut self, part: u32, layer: u32, bytes: usize) -> &mut Self {
        self.add(ComponentDescriptor::private(0, 0, bytes), Storage::State { part, layer })
    }

    /// A block of `bytes` the state assembles from device pieces
    /// ([`Storage::Pieces`]).
    pub fn private_pieces(&mut self, part: u32, layer: u32, bytes: usize) -> &mut Self {
        self.add(ComponentDescriptor::private(0, 0, bytes), Storage::Pieces { part, layer })
    }

    /// The continuation metadata the host writes, `bytes` long (at least
    /// eight).
    pub fn metadata(&mut self, version: u32, bytes: usize) -> &mut Self {
        self.add(ComponentDescriptor::private(0, 0, bytes), Storage::Position { version })
    }

    /// Metadata of `bytes` the engine encodes.
    pub fn engine_metadata(&mut self, bytes: usize) -> &mut Self {
        self.add(ComponentDescriptor::private(0, 0, bytes), Storage::Metadata)
    }

    /// Window components hold position `p` in slot `p % rows` of a ring.
    pub fn ring(&mut self, rows: u32) -> &mut Self {
        self.ring = rows;
        self
    }

    pub fn transfers(&mut self, transfers: Transfers) -> &mut Self {
        self.transfers = transfers;
        self
    }

    /// The state's append rows stay at their device addresses until it
    /// writes past or over them, which the host guards: a checkpoint may
    /// borrow them instead of copying (`BorrowRowsView`), and a restore
    /// takes rows another state lends. With [`Transfers::Settled`] only.
    pub fn lend_append_rows(&mut self) -> &mut Self {
        self.lends = true;
        self
    }

    /// The calibration of the cache's choice between restoring and
    /// prefilling (`Cost`).
    pub fn cost(&mut self, cost: CostEstimate) -> &mut Self {
        self.cost = Some(cost);
        self
    }

    /// Slots the cache reassigns to requests in one batch
    /// (`ReassignmentBatchSize`) instead of its default.
    pub fn reassignment_batch(&mut self, slots: usize) -> &mut Self {
        self.reassignment_batch = Some(slots);
        self
    }

    /// Appends `value` to the layout's part of the compatibility identity.
    pub fn identify(&mut self, value: u32) -> &mut Self {
        self.identity.extend_from_slice(&value.to_le_bytes());
        self
    }

    pub fn context(&self) -> u32 {
        self.context
    }

    pub fn ring_rows(&self) -> u32 {
        self.ring
    }

    pub fn copies(&self) -> Transfers {
        self.transfers
    }

    pub fn lends_append_rows(&self) -> bool {
        self.lends
    }

    pub fn cost_estimate(&self) -> Option<CostEstimate> {
        self.cost
    }

    pub fn reassignment_batch_size(&self) -> Option<usize> {
        self.reassignment_batch
    }

    pub fn components(&self) -> &[Component] {
        &self.components
    }

    /// The counts the state reports: one more than the highest counter.
    pub fn counters(&self) -> usize {
        self.components.iter().map(|c| c.counter as usize + 1).max().unwrap_or(1)
    }

    /// Whether the components can be held by a host adapter: counted rows
    /// and planes are append rows, and pieces are private.
    pub fn check(&self) -> Result<(), &'static str> {
        for c in &self.components {
            if c.counter != 0 && c.descriptor.kind != ComponentKind::AppendRows {
                return Err("only append rows follow a counter of their own");
            }
            if matches!(c.storage, Storage::Pieces { .. })
                && c.descriptor.kind != ComponentKind::PrivateState
            {
                return Err("only private components are assembled from pieces");
            }
            if matches!(c.storage, Storage::Planes { .. })
                && c.descriptor.kind != ComponentKind::AppendRows
            {
                return Err("only append rows are striped across planes");
            }
        }
        Ok(())
    }

    pub fn component(&self, id: ComponentId) -> Option<&Component> {
        (id.0 as usize).checked_sub(1).and_then(|i| self.components.get(i))
    }

    /// The layout's part of the compatibility identity, which the host
    /// appends to the engine's [`cache_identity`](crate::Engine::cache_identity).
    pub fn identity(&self) -> &[u8] {
        &self.identity
    }

    /// The bytes of a checkpoint's private components.
    pub fn private_bytes(&self) -> usize {
        self.components.iter().map(|c| c.descriptor.state_bytes).sum()
    }

    /// Row bytes at a frontier, exact without counted rows, which count
    /// `position` rows at most; a checkpoint adds
    /// [`private_bytes`](Self::private_bytes) to them.
    pub fn row_bytes(&self, position: Rows) -> usize {
        self.components.iter().map(|c| c.descriptor.row_bytes * position as usize).sum()
    }
}
