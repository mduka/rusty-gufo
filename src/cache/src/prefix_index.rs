//! The prefix index (`src/cache/prefix_index.{hpp,cpp}`): a compressed token
//! tree per compatibility identity over resident checkpoints, live frontiers
//! and durable descriptions, which selects the deepest usable boundary of a
//! prompt without scanning every retained token list.
//!
//! The caller serializes all operations, including lookups. No device
//! operations, model or serving dependencies, or slot leases. Results pin
//! the checkpoints they name.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::checkpoint::{Checkpoint, CheckpointPurpose};
use crate::disk::{CompatibilityDigest, DiskDescription, DiskReadPin};
use crate::error::{Error, Result};
use crate::identity::{Identity, InputIdentity};
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger};
use crate::types::{
    BorrowedLocation, ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Rows,
    Token, first_chunk_row,
};

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(Error::Overflow("prefix index size overflow"))
}

fn bytes(rows: u64, size: usize) -> Result<usize> {
    usize::try_from(rows)
        .ok()
        .and_then(|rows| rows.checked_mul(size))
        .ok_or(Error::Overflow("prefix index transfer size overflow"))
}

fn same(a: &ComponentDescriptor, b: &ComponentDescriptor) -> bool {
    a.id == b.id
        && a.kind == b.kind
        && a.layout_version == b.layout_version
        && a.row_bytes == b.row_bytes
        && a.rows_per_chunk == b.rows_per_chunk
        && a.state_bytes == b.state_bytes
        && a.window_rows == b.window_rows
}

fn validate_availability(
    list: &[ComponentAvailability],
    descriptors: &[ComponentDescriptor],
) -> Result<()> {
    for (i, entry) in list.iter().enumerate() {
        if !descriptors.iter().any(|d| d.id == entry.id) {
            return Err(Error::InvalidArgument("unknown availability component"));
        }
        if list[..i].iter().any(|other| other.id == entry.id) {
            return Err(Error::InvalidArgument("duplicate availability component"));
        }
    }
    Ok(())
}

fn charge(ledger: &ResourceLedger, size: usize) -> Result<ResourceCharge> {
    ledger.reserve(ResourceCategory::Metadata, size)?.convert()
}

/// The dependency pin of a description; empty when it is unavailable.
fn description_pin(description: &DiskDescription) -> DiskReadPin {
    description.pin().unwrap_or_default()
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IndexEntryId(pub u64);

/// Where one component of a candidate can be restored from. Both may be
/// true; a missing entry means the component is unavailable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ComponentAvailability {
    pub id: ComponentId,
    pub resident: bool,
    pub durable: bool,
}

impl ComponentAvailability {
    pub const fn new(id: u32, resident: bool, durable: bool) -> Self {
        Self {
            id: ComponentId(id),
            resident,
            durable,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CandidateAvailability {
    pub metadata: ResourceCharge,
    pub components: Vec<ComponentAvailability>,
}

/// An execution slot's committed frontier, restorable in place.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveFrontier {
    pub location: BorrowedLocation,
    pub tokens: Vec<Token>,
    pub compatibility: Identity,
    pub input: Identity,
    pub positions: Vec<ComponentPosition>,
    pub available: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SelectionReason {
    ExactLiveContinuation,
    DeepestCheckpoint,
    DeepestDurableCheckpoint,
    DeepestMixedCheckpoint,
    Disabled,
    UnknownCompatibility,
    #[default]
    NoCompatibleBoundary,
    InputIdentity,
    MissingComponent,
    StablePrefixBoundary,
}

/// One usable boundary. A live candidate is exclusive; a checkpoint and a
/// durable description may coexist for mixed component restoration, the
/// availability choosing each component's source. Descriptions and the
/// publication-specific disk pin survive index eviction.
#[derive(Clone, Default)]
pub struct PrefixCandidate {
    pub entry: IndexEntryId,
    pub boundary: Rows,
    pub checkpoint: Option<Arc<Checkpoint>>,
    pub live: Option<BorrowedLocation>,
    pub transfer_bytes: usize,
    pub durable: Option<Arc<DiskDescription>>,
    pub disk_pin: DiskReadPin,
    pub availability: Option<Arc<CandidateAvailability>>,
}

impl std::fmt::Debug for PrefixCandidate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixCandidate")
            .field("entry", &self.entry)
            .field("boundary", &self.boundary)
            .field("checkpoint", &self.checkpoint.as_ref().map(|c| c.id()))
            .field("live", &self.live)
            .field("transfer_bytes", &self.transfer_bytes)
            .field(
                "durable",
                &self.durable.as_ref().map(|d| d.manifest().checkpoint),
            )
            .finish_non_exhaustive()
    }
}

impl PrefixCandidate {
    /// The component restores from disk.
    pub fn uses_disk(&self, id: ComponentId) -> bool {
        if self.durable.is_none() {
            return false;
        }
        if self.checkpoint.is_none() {
            return true;
        }
        self.availability
            .as_ref()
            .and_then(|a| a.components.iter().find(|c| c.id == id))
            .is_some_and(|c| !c.resident)
    }
}

#[derive(Debug, Clone, Default)]
pub struct PrefixQuery<'a> {
    pub compatibility: Identity,
    pub tokens: &'a [Token],
    pub input: InputIdentity,
    pub stable_prefix_tokens: Rows,
    pub reuse: bool,
}

impl<'a> PrefixQuery<'a> {
    /// A reusing query without a stable boundary, whose input identity is
    /// the complete `input`.
    pub fn new(compatibility: Identity, tokens: &'a [Token], input: Identity) -> Self {
        Self {
            compatibility,
            tokens,
            input: InputIdentity::plain(tokens.len() as Rows, input),
            stable_prefix_tokens: 0,
            reuse: true,
        }
    }
}

#[derive(Debug, Default)]
pub struct PrefixLookup {
    pub metadata: ResourceCharge,
    pub reason: SelectionReason,
    pub selected: Option<PrefixCandidate>,
    /// Deepest first, then live, resident, mixed and durable; then
    /// checkpoint ID or slot/generation ascending. Entry ID resolves
    /// otherwise identical ties.
    pub candidates: Vec<PrefixCandidate>,
}

type NodeId = usize;

struct Record {
    id: IndexEntryId,
    checkpoint: Option<Arc<Checkpoint>>,
    live: Option<LiveFrontier>,
    availability: Option<Arc<CandidateAvailability>>,
    durable: Option<Arc<DiskDescription>>,
    tree: usize,
    stable: Rows,
    bytes: usize,
    _metadata: ResourceCharge,
}

impl Record {
    fn boundary(&self) -> Rows {
        if let Some(checkpoint) = &self.checkpoint {
            return checkpoint.boundary();
        }
        if let Some(live) = &self.live {
            return live.tokens.len() as Rows;
        }
        self.durable
            .as_ref()
            .map_or(0, |durable| durable.manifest().tokens.len() as Rows)
    }

    fn input(&self) -> &[u8] {
        if let Some(checkpoint) = &self.checkpoint {
            return checkpoint.input();
        }
        if let Some(live) = &self.live {
            return &live.input;
        }
        self.durable
            .as_ref()
            .map_or(&[], |durable| &durable.manifest().input)
    }
}

struct Node {
    parent: Option<NodeId>,
    edge: Vec<Token>,
    children: BTreeMap<Token, NodeId>,
    records: BTreeMap<u64, Record>,
    bytes: usize,
    _metadata: ResourceCharge,
}

struct Tree {
    descriptors: Vec<ComponentDescriptor>,
    digest: Option<CompatibilityDigest>,
    root: NodeId,
    bytes: usize,
    _metadata: ResourceCharge,
}

/// The index. Trees are never removed; nodes live in an arena whose IDs
/// stay stable across edge splits and merges.
pub struct PrefixIndex {
    ledger: ResourceLedger,
    trees: Vec<Tree>,
    identities: BTreeMap<Identity, usize>,
    nodes: Vec<Option<Node>>,
    free: Vec<NodeId>,
    directory: BTreeMap<u64, NodeId>,
    next: u64,
    _metadata: ResourceCharge,
}

fn node_bytes(token_capacity: usize) -> Result<usize> {
    add(
        std::mem::size_of::<Node>() + std::mem::size_of::<(Token, NodeId)>(),
        bytes(token_capacity as u64, std::mem::size_of::<Token>())?,
    )
}

/// An exact-capacity copy of an edge.
fn edge(tokens: &[Token]) -> Result<Vec<Token>> {
    let edge = tokens.to_vec();
    if edge.capacity() != tokens.len() {
        return Err(Error::Logic("unexpected prefix edge capacity"));
    }
    Ok(edge)
}

fn mismatch(a: &[Token], b: &[Token]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl PrefixIndex {
    pub fn new(ledger: &ResourceLedger) -> Result<Self> {
        let metadata = charge(ledger, std::mem::size_of::<Self>())?;
        Ok(Self {
            ledger: ledger.clone(),
            trees: Vec::new(),
            identities: BTreeMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            directory: BTreeMap::new(),
            next: 1,
            _metadata: metadata,
        })
    }

    pub fn ledger(&self) -> &ResourceLedger {
        &self.ledger
    }

    fn node(&self, id: NodeId) -> &Node {
        self.nodes[id].as_ref().expect("live prefix index node")
    }

    fn node_mut(&mut self, id: NodeId) -> &mut Node {
        self.nodes[id].as_mut().expect("live prefix index node")
    }

    fn insert_node(&mut self, node: Node) -> NodeId {
        match self.free.pop() {
            Some(id) => {
                self.nodes[id] = Some(node);
                id
            }
            None => {
                self.nodes.push(Some(node));
                self.nodes.len() - 1
            }
        }
    }

    fn remove_node(&mut self, id: NodeId) -> Option<Node> {
        let node = self.nodes[id].take();
        self.free.push(id);
        node
    }

    /// A detached node; admitted before it exists.
    fn make_node(&self, tokens: &[Token], parent: Option<NodeId>) -> Result<Node> {
        let size = node_bytes(tokens.len())?;
        let mut reservation = self.ledger.reserve(ResourceCategory::Metadata, size)?;
        let edge = edge(tokens)?;
        Ok(Node {
            parent,
            edge,
            children: BTreeMap::new(),
            records: BTreeMap::new(),
            bytes: size,
            _metadata: reservation.convert()?,
        })
    }

    fn tree_of(&self, identity: &[u8]) -> Result<usize> {
        self.identities
            .get(identity)
            .copied()
            .ok_or(Error::InvalidArgument(
                "unregistered compatibility identity",
            ))
    }

    fn record(&self, id: IndexEntryId) -> Result<&Record> {
        let node = self
            .directory
            .get(&id.0)
            .ok_or(Error::InvalidArgument("unknown prefix index entry"))?;
        self.node(*node)
            .records
            .get(&id.0)
            .ok_or(Error::Logic("prefix index directory is stale"))
    }

    fn record_mut(&mut self, id: IndexEntryId) -> Result<&mut Record> {
        let node = *self
            .directory
            .get(&id.0)
            .ok_or(Error::InvalidArgument("unknown prefix index entry"))?;
        self.node_mut(node)
            .records
            .get_mut(&id.0)
            .ok_or(Error::Logic("prefix index directory is stale"))
    }

    /// The node of `tokens` in `tree`. Every admission happens before an
    /// existing edge changes.
    fn place(&mut self, tree: usize, tokens: &[Token]) -> Result<NodeId> {
        let mut node = self.trees[tree].root;
        let mut tokens = tokens;
        while let Some(&first) = tokens.first() {
            let Some(&old) = self.node(node).children.get(&first) else {
                let fresh = self.make_node(tokens, Some(node))?;
                let id = self.insert_node(fresh);
                self.node_mut(node).children.insert(first, id);
                return Ok(id);
            };
            let common = mismatch(&self.node(old).edge, tokens);
            if common == self.node(old).edge.len() {
                tokens = &tokens[common..];
                node = old;
                continue;
            }
            let split = self.make_node(&tokens[..common], Some(node))?;
            let remainder = self.node(old).edge[common..].to_vec();
            let narrowed_bytes = node_bytes(remainder.len())?;
            let mut narrowed = self
                .ledger
                .reserve(ResourceCategory::Metadata, narrowed_bytes)?;
            let suffix = edge(&remainder)?;
            let narrowed_charge = narrowed.convert()?;
            let fresh = if common < tokens.len() {
                Some(self.make_node(&tokens[common..], None)?)
            } else {
                None
            };
            // Every admission succeeded: link without failure.
            let split_id = self.insert_node(split);
            let mut result = split_id;
            if let Some(mut fresh) = fresh {
                fresh.parent = Some(split_id);
                let fresh_id = self.insert_node(fresh);
                self.node_mut(split_id)
                    .children
                    .insert(tokens[common], fresh_id);
                result = fresh_id;
            }
            let old_key = suffix[0];
            {
                // Release the former edge before its charge.
                let old_node = self.node_mut(old);
                old_node.edge = suffix;
                old_node._metadata = narrowed_charge;
                old_node.bytes = narrowed_bytes;
                old_node.parent = Some(split_id);
            }
            self.node_mut(split_id).children.insert(old_key, old);
            self.node_mut(node).children.insert(first, split_id);
            return Ok(result);
        }
        Ok(node)
    }

    /// Removes empty nodes up the path and compacts unary ones. Compaction
    /// is skipped when its temporary admission is refused; a later erasure
    /// retries it.
    fn prune(&mut self, mut node: NodeId) {
        loop {
            let (parent, empty_records, children, key) = {
                let n = self.node(node);
                (
                    n.parent,
                    n.records.is_empty(),
                    n.children.len(),
                    n.edge.first().copied(),
                )
            };
            let Some(parent) = parent else {
                return;
            };
            if !empty_records {
                return;
            }
            let Some(key) = key else {
                return;
            };
            if children == 0 {
                self.node_mut(parent).children.remove(&key);
                self.remove_node(node);
            } else if children == 1 {
                let child = *self.node(node).children.values().next().expect("one child");
                let count = match add(self.node(node).edge.len(), self.node(child).edge.len()) {
                    Ok(count) => count,
                    Err(_) => return,
                };
                let Ok(size) = node_bytes(count) else {
                    return;
                };
                let Ok(mut reservation) = self.ledger.reserve(ResourceCategory::Metadata, size)
                else {
                    return;
                };
                let mut merged = Vec::with_capacity(count);
                merged.extend_from_slice(&self.node(node).edge);
                merged.extend_from_slice(&self.node(child).edge);
                if merged.capacity() != count {
                    return;
                }
                let Ok(charge) = reservation.convert() else {
                    return;
                };
                {
                    let c = self.node_mut(child);
                    c.edge = merged;
                    c.bytes = size;
                    c._metadata = charge;
                    c.parent = Some(parent);
                }
                self.node_mut(parent).children.insert(key, child);
                self.remove_node(node);
            } else {
                return;
            }
            node = parent;
        }
    }

    fn publish(
        &mut self,
        tree: usize,
        tokens: &[Token],
        mut record: Record,
    ) -> Result<IndexEntryId> {
        if self.next == u64::MAX {
            return Err(Error::Overflow("prefix index identifiers exhausted"));
        }
        let id = self.next;
        record.id = IndexEntryId(id);
        let node = self.place(tree, tokens)?;
        self.node_mut(node).records.insert(id, record);
        self.directory.insert(id, node);
        self.next += 1;
        Ok(IndexEntryId(id))
    }

    fn record_bytes(record: &Record) -> Result<usize> {
        let mut size = std::mem::size_of::<(u64, NodeId)>() + std::mem::size_of::<(u64, Record)>();
        if let Some(live) = &record.live {
            size = add(
                size,
                bytes(live.tokens.capacity() as u64, std::mem::size_of::<Token>())?,
            )?;
            size = add(size, live.compatibility.capacity())?;
            size = add(size, live.input.capacity())?;
            size = add(
                size,
                bytes(
                    live.positions.capacity() as u64,
                    std::mem::size_of::<ComponentPosition>(),
                )?,
            )?;
        }
        Ok(size)
    }

    fn checkpoint_coherent(tree: &Tree, checkpoint: &Checkpoint) -> bool {
        if checkpoint.components().len() != tree.descriptors.len() {
            return false;
        }
        tree.descriptors.iter().all(|d| {
            checkpoint
                .components()
                .iter()
                .find(|c| same(d, &c.descriptor))
                .is_some_and(|c| {
                    d.kind != ComponentKind::PrivateState
                        || c.position.valid_rows == checkpoint.boundary()
                })
        })
    }

    fn checkpoint_resident(tree: &Tree, checkpoint: &Checkpoint) -> bool {
        checkpoint.is_valid() && Self::checkpoint_coherent(tree, checkpoint)
    }

    fn availability_size(count: usize) -> Result<usize> {
        add(
            std::mem::size_of::<CandidateAvailability>() + 64,
            bytes(count as u64, std::mem::size_of::<ComponentAvailability>())?,
        )
    }

    fn availability(
        &self,
        components: Vec<ComponentAvailability>,
    ) -> Result<Arc<CandidateAvailability>> {
        let mut reservation = self.ledger.reserve(
            ResourceCategory::Metadata,
            Self::availability_size(components.capacity())?,
        )?;
        let metadata = reservation.convert()?;
        Ok(Arc::new(CandidateAvailability {
            metadata,
            components,
        }))
    }

    fn durable_availability(
        &self,
        tree: &Tree,
        existing: Option<&CandidateAvailability>,
    ) -> Result<Arc<CandidateAvailability>> {
        let mut reservation = self.ledger.reserve(
            ResourceCategory::Metadata,
            Self::availability_size(tree.descriptors.len())?,
        )?;
        let mut components = Vec::with_capacity(tree.descriptors.len());
        if components.capacity() != tree.descriptors.len() {
            return Err(Error::Logic("unexpected availability capacity"));
        }
        for descriptor in &tree.descriptors {
            let resident = existing
                .and_then(|e| e.components.iter().find(|c| c.id == descriptor.id))
                .is_some_and(|c| c.resident);
            components.push(ComponentAvailability {
                id: descriptor.id,
                resident,
                durable: true,
            });
        }
        let metadata = reservation.convert()?;
        Ok(Arc::new(CandidateAvailability {
            metadata,
            components,
        }))
    }

    fn durable_coherent(tree: &Tree, description: &DiskDescription) -> bool {
        let manifest = description.manifest();
        if tree.digest != Some(manifest.compatibility)
            || tree.descriptors.len() != manifest.components.len()
        {
            return false;
        }
        tree.descriptors.iter().all(|descriptor| {
            manifest.components.iter().any(|component| {
                same(descriptor, &component.descriptor)
                    && (descriptor.kind != ComponentKind::PrivateState
                        || component.position.valid_rows == manifest.tokens.len() as Rows)
            })
        })
    }

    fn resident(tree: &Tree, r: &Record) -> bool {
        if let Some(live) = &r.live {
            if !live.available || live.positions.len() != tree.descriptors.len() {
                return false;
            }
            return tree.descriptors.iter().all(|d| {
                live.positions
                    .iter()
                    .find(|p| p.id == d.id)
                    .is_some_and(|p| {
                        d.kind != ComponentKind::PrivateState || p.valid_rows == r.boundary()
                    })
            });
        }
        let Some(checkpoint) = &r.checkpoint else {
            return false;
        };
        if !Self::checkpoint_resident(tree, checkpoint) {
            return false;
        }
        let Some(availability) = &r.availability else {
            return false;
        };
        tree.descriptors.iter().all(|d| {
            availability
                .components
                .iter()
                .find(|a| a.id == d.id)
                .is_some_and(|a| a.resident)
        })
    }

    fn candidate(&self, tree: &Tree, r: &Record) -> Result<Option<PrefixCandidate>> {
        let mut result = PrefixCandidate {
            entry: r.id,
            boundary: r.boundary(),
            ..PrefixCandidate::default()
        };
        if let Some(live) = &r.live {
            if !Self::resident(tree, r) {
                return Ok(None);
            }
            result.live = Some(live.location);
            return Ok(Some(result));
        }
        if r.durable.as_ref().is_some_and(|d| d.quarantined()) {
            return Ok(None);
        }
        let Some(availability) = &r.availability else {
            return Ok(None);
        };
        let ram_checkpoint = r
            .checkpoint
            .as_ref()
            .filter(|checkpoint| Self::checkpoint_coherent(tree, checkpoint));
        let (mut need_disk, mut use_ram, mut resolve_plan) = (false, false, false);
        for descriptor in &tree.descriptors {
            let Some(available) = availability
                .components
                .iter()
                .find(|a| a.id == descriptor.id)
            else {
                return Ok(None);
            };
            let component_valid = ram_checkpoint.is_some_and(|checkpoint| {
                checkpoint
                    .components()
                    .iter()
                    .find(|c| c.descriptor.id == descriptor.id)
                    .is_some_and(|c| c.is_valid())
            });
            if ram_checkpoint.is_some() && available.resident && component_valid {
                use_ram = true;
            } else if r.durable.is_some() && available.durable {
                need_disk = true;
                resolve_plan |= available.resident;
            } else {
                return Ok(None);
            }
        }
        if need_disk {
            let durable = r.durable.as_ref().ok_or(Error::Logic("durable record"))?;
            let pin = description_pin(durable);
            if !pin.is_active() {
                return Ok(None);
            }
            result.disk_pin = pin;
            result.durable = Some(durable.clone());
        }
        if use_ram {
            result.checkpoint = r.checkpoint.clone();
        }
        result.availability = Some(availability.clone());
        if resolve_plan && use_ram {
            let checkpoint = r
                .checkpoint
                .as_ref()
                .ok_or(Error::Logic("resident record"))?;
            let mut admission = self.ledger.reserve(
                ResourceCategory::Metadata,
                Self::availability_size(availability.components.len())?,
            )?;
            let metadata = admission.convert()?;
            let mut components = Vec::with_capacity(availability.components.len());
            for component in &availability.components {
                let mut component = *component;
                let valid = checkpoint
                    .components()
                    .iter()
                    .find(|c| c.descriptor.id == component.id)
                    .is_some_and(|c| c.is_valid());
                component.resident = component.resident && valid;
                components.push(component);
            }
            result.availability = Some(Arc::new(CandidateAvailability {
                metadata,
                components,
            }));
        }
        for descriptor in &tree.descriptors {
            let from_checkpoint = r.checkpoint.as_ref().and_then(|checkpoint| {
                checkpoint
                    .components()
                    .iter()
                    .find(|c| c.descriptor.id == descriptor.id)
                    .map(|c| c.position.valid_rows)
            });
            let rows = match from_checkpoint {
                Some(rows) => rows,
                None => r
                    .durable
                    .as_ref()
                    .and_then(|durable| {
                        durable
                            .manifest()
                            .components
                            .iter()
                            .find(|c| c.descriptor.id == descriptor.id)
                            .map(|c| c.position.valid_rows)
                    })
                    .unwrap_or(0),
            };
            let transfer = if descriptor.kind == ComponentKind::PrivateState {
                descriptor.state_bytes
            } else {
                bytes(
                    rows - first_chunk_row(descriptor, rows),
                    descriptor.row_bytes,
                )?
            };
            result.transfer_bytes = add(result.transfer_bytes, transfer)?;
        }
        Ok(Some(result))
    }

    /// Visits the nodes whose edges `tokens` completely matches, from the
    /// root down.
    fn path(
        &self,
        tree: &Tree,
        tokens: &[Token],
        mut visit: impl FnMut(&Node) -> Result<()>,
    ) -> Result<()> {
        let mut node = self.node(tree.root);
        visit(node)?;
        let mut tokens = tokens;
        while let Some(first) = tokens.first() {
            let Some(&child) = node.children.get(first) else {
                return Ok(());
            };
            node = self.node(child);
            if mismatch(&node.edge, tokens) != node.edge.len() {
                return Ok(());
            }
            tokens = &tokens[node.edge.len()..];
            visit(node)?;
        }
        Ok(())
    }

    /// One immutable adapter component inventory per compatibility identity.
    pub fn register(
        &mut self,
        identity: Identity,
        descriptors: &[ComponentDescriptor],
        digest: Option<CompatibilityDigest>,
    ) -> Result<()> {
        if descriptors.is_empty() {
            return Err(Error::InvalidArgument(
                "prefix index has no required components",
            ));
        }
        for (i, d) in descriptors.iter().enumerate() {
            let invalid = match d.kind {
                ComponentKind::AppendRows | ComponentKind::WindowRows => {
                    d.row_bytes == 0
                        || d.rows_per_chunk == 0
                        || d.state_bytes != 0
                        || (d.kind == ComponentKind::WindowRows) != (d.window_rows != 0)
                }
                ComponentKind::PrivateState => {
                    d.state_bytes == 0
                        || d.row_bytes != 0
                        || d.rows_per_chunk != 0
                        || d.window_rows != 0
                }
            };
            if invalid {
                return Err(Error::InvalidArgument(
                    "invalid prefix index component geometry",
                ));
            }
            if descriptors[..i].iter().any(|other| other.id == d.id) {
                return Err(Error::InvalidArgument("duplicate prefix index component"));
            }
        }
        if let Some(&tree) = self.identities.get(&identity) {
            let existing = &mut self.trees[tree];
            if descriptors.len() != existing.descriptors.len()
                || descriptors
                    .iter()
                    .any(|d| !existing.descriptors.iter().any(|other| same(d, other)))
            {
                return Err(Error::InvalidArgument("compatibility inventory changed"));
            }
            if let (Some(old), Some(new)) = (existing.digest, digest)
                && old != new
            {
                return Err(Error::InvalidArgument(
                    "persistent compatibility digest changed",
                ));
            }
            if digest.is_some() {
                existing.digest = digest;
            }
            return Ok(());
        }
        let size = add(
            std::mem::size_of::<(Identity, usize)>() + std::mem::size_of::<Tree>(),
            add(
                identity.capacity(),
                bytes(
                    descriptors.len() as u64,
                    std::mem::size_of::<ComponentDescriptor>(),
                )?,
            )?,
        )?;
        let mut reservation = self.ledger.reserve(ResourceCategory::Metadata, size)?;
        let descriptors = descriptors.to_vec();
        if descriptors.capacity() != descriptors.len() {
            return Err(Error::Logic("unexpected prefix inventory capacity"));
        }
        let root = self.make_node(&[], None)?;
        let metadata = reservation.convert()?;
        let root = self.insert_node(root);
        self.trees.push(Tree {
            descriptors,
            digest,
            root,
            bytes: size,
            _metadata: metadata,
        });
        self.identities.insert(identity, self.trees.len() - 1);
        Ok(())
    }

    /// Indexes a resident checkpoint. `established_stable_prefix` attests a
    /// fallback established before capture, even if it is no longer
    /// retained.
    pub fn insert_checkpoint(
        &mut self,
        checkpoint: Arc<Checkpoint>,
        availability: Vec<ComponentAvailability>,
        established_stable_prefix: Rows,
    ) -> Result<IndexEntryId> {
        if established_stable_prefix > checkpoint.boundary() {
            return Err(Error::InvalidArgument("invalid indexed checkpoint"));
        }
        let tree = self.tree_of(checkpoint.compatibility())?;
        validate_availability(&availability, &self.trees[tree].descriptors)?;
        let availability = self.availability(availability)?;
        let mut record = Record {
            id: IndexEntryId(0),
            checkpoint: Some(checkpoint),
            live: None,
            availability: Some(availability),
            durable: None,
            tree,
            stable: established_stable_prefix,
            bytes: 0,
            _metadata: ResourceCharge::default(),
        };
        record.bytes = Self::record_bytes(&record)?;
        record._metadata = charge(&self.ledger, record.bytes)?;
        let tokens = record
            .checkpoint
            .clone()
            .ok_or(Error::Logic("checkpoint record"))?;
        self.publish(tree, tokens.tokens(), record)
    }

    /// Indexes a live frontier. Live frontiers never attest a fallback.
    pub fn insert_live(&mut self, frontier: LiveFrontier) -> Result<IndexEntryId> {
        let tree = self.tree_of(&frontier.compatibility)?;
        let tokens = frontier.tokens.clone();
        let mut record = Record {
            id: IndexEntryId(0),
            checkpoint: None,
            live: Some(frontier),
            availability: None,
            durable: None,
            tree,
            stable: 0,
            bytes: 0,
            _metadata: ResourceCharge::default(),
        };
        record.bytes = Self::record_bytes(&record)?;
        record._metadata = charge(&self.ledger, record.bytes)?;
        self.publish(tree, &tokens, record)
    }

    /// Indexes a durable description without a resident copy.
    pub fn insert_durable(
        &mut self,
        compatibility: &[u8],
        durable: Arc<DiskDescription>,
        established_stable_prefix: Rows,
    ) -> Result<IndexEntryId> {
        let tree = self.tree_of(compatibility)?;
        if established_stable_prefix > durable.manifest().tokens.len() as Rows
            || !Self::durable_coherent(&self.trees[tree], &durable)
            || !description_pin(&durable).is_active()
        {
            return Err(Error::InvalidArgument(
                "invalid durable checkpoint description",
            ));
        }
        let availability = self.durable_availability(&self.trees[tree], None)?;
        let mut record = Record {
            id: IndexEntryId(0),
            checkpoint: None,
            live: None,
            availability: Some(availability),
            durable: Some(durable.clone()),
            tree,
            stable: established_stable_prefix,
            bytes: 0,
            _metadata: ResourceCharge::default(),
        };
        record.bytes = Self::record_bytes(&record)?;
        record._metadata = charge(&self.ledger, record.bytes)?;
        self.publish(tree, &durable.manifest().tokens, record)
    }

    /// Binds a durable publication to a resident checkpoint (same identity)
    /// or replaces the description of a durable record (same publication).
    pub fn attach_durable(
        &mut self,
        id: IndexEntryId,
        durable: Arc<DiskDescription>,
    ) -> Result<()> {
        let record = self.record(id)?;
        let tree = &self.trees[record.tree];
        if record.live.is_some()
            || !Self::durable_coherent(tree, &durable)
            || !description_pin(&durable).is_active()
        {
            return Err(Error::InvalidArgument(
                "invalid durable checkpoint attachment",
            ));
        }
        let manifest = durable.manifest();
        if let Some(checkpoint) = &record.checkpoint {
            if checkpoint.id() != manifest.checkpoint
                || checkpoint.lineage() != manifest.lineage
                || checkpoint.input()[..] != manifest.input[..]
                || checkpoint.tokens() != &manifest.tokens[..]
                || checkpoint.components().len() != manifest.components.len()
            {
                return Err(Error::InvalidArgument(
                    "durable checkpoint identity mismatch",
                ));
            }
            for component in checkpoint.components() {
                let other = manifest
                    .components
                    .iter()
                    .find(|c| same(&component.descriptor, &c.descriptor));
                if other.is_none_or(|other| other.position != component.position) {
                    return Err(Error::InvalidArgument(
                        "durable component position mismatch",
                    ));
                }
            }
        } else if record.durable.as_ref().is_none_or(|old| {
            old.epoch() != durable.epoch()
                || !old.same_store(&durable)
                || old.manifest().checkpoint != manifest.checkpoint
        }) {
            return Err(Error::InvalidArgument(
                "durable publication identity mismatch",
            ));
        }
        let admitted = self.durable_availability(tree, record.availability.as_deref())?;
        let record = self.record_mut(id)?;
        record.availability = Some(admitted);
        record.durable = Some(durable);
        Ok(())
    }

    /// Whether a record's complete published copy can still be pinned.
    fn record_durable(&self, record: &Record) -> bool {
        match (&record.durable, &record.availability) {
            (Some(durable), Some(availability)) => {
                description_pin(durable).is_active()
                    && self.trees[record.tree].descriptors.iter().all(|d| {
                        availability
                            .components
                            .iter()
                            .find(|a| a.id == d.id)
                            .is_some_and(|a| a.durable)
                    })
            }
            _ => false,
        }
    }

    /// True only while a complete published copy can still be pinned.
    pub fn is_durable(&self, id: IndexEntryId) -> bool {
        self.record(id)
            .is_ok_and(|record| self.record_durable(record))
    }

    /// Visits the usable generated frontiers of `compatibility` that carry
    /// no non-text input identity. The visitor must not reenter the index.
    pub fn visit_generated(&self, compatibility: &[u8], visit: &mut dyn FnMut(&[Token])) {
        let Ok(tree) = self.tree_of(compatibility) else {
            return;
        };
        for id in self.directory.keys() {
            let Ok(record) = self.record(IndexEntryId(*id)) else {
                continue;
            };
            if record.tree != tree || !record.input().is_empty() {
                continue;
            }
            if let Some(checkpoint) = record
                .checkpoint
                .as_ref()
                .filter(|c| c.is_valid() && c.purpose() == CheckpointPurpose::Generated)
            {
                visit(checkpoint.tokens());
            } else if let Some(durable) = record.durable.as_ref().filter(|d| {
                description_pin(d).is_active()
                    && d.manifest().purpose == CheckpointPurpose::Generated
            }) {
                visit(&durable.manifest().tokens);
            }
        }
    }

    /// RAM retention drops only its payload ownership when a usable durable
    /// copy exists; a checkpoint without one is erased instead.
    pub fn drop_resident(&mut self, id: IndexEntryId) {
        let Ok(record) = self.record(id) else {
            return;
        };
        if !self.record_durable(record) {
            self.erase(id);
            return;
        }
        if let Ok(record) = self.record_mut(id) {
            record.checkpoint = None;
        }
    }

    /// Applies to every entry bound to this publication. Corruption erases
    /// RAM candidates too; ordinary disk eviction keeps coherent RAM copies.
    pub fn remove_durable(&mut self, description: &DiskDescription, corrupt: bool) {
        let corrupt = corrupt || description.quarantined();
        let entries: Vec<u64> = self.directory.keys().copied().collect();
        for id in entries {
            let id = IndexEntryId(id);
            let Ok(record) = self.record(id) else {
                continue;
            };
            let bound = record.durable.as_ref().is_some_and(|durable| {
                durable.same_store(description)
                    && durable.epoch() == description.epoch()
                    && durable.manifest().checkpoint == description.manifest().checkpoint
            });
            if !bound {
                continue;
            }
            if corrupt || record.checkpoint.is_none() {
                self.erase(id);
            } else if let Ok(record) = self.record_mut(id) {
                record.durable = None;
            }
        }
    }

    /// Replaces the complete availability list of a checkpoint entry.
    pub fn set_availability(
        &mut self,
        id: IndexEntryId,
        availability: Vec<ComponentAvailability>,
    ) -> Result<()> {
        let record = self.record(id)?;
        if record.live.is_some() {
            return Err(Error::InvalidArgument(
                "live frontier has no checkpoint availability",
            ));
        }
        validate_availability(&availability, &self.trees[record.tree].descriptors)?;
        let availability = self.availability(availability)?;
        self.record_mut(id)?.availability = Some(availability);
        Ok(())
    }

    /// Updating a live frontier's position requires erasing and reinserting
    /// it after the owner changes its generation.
    pub fn set_live_available(&mut self, id: IndexEntryId, available: bool) -> Result<()> {
        let record = self.record_mut(id)?;
        let live = record
            .live
            .as_mut()
            .ok_or(Error::InvalidArgument("entry is not a live frontier"))?;
        live.available = available;
        Ok(())
    }

    pub fn erase(&mut self, id: IndexEntryId) {
        let Some(node) = self.directory.remove(&id.0) else {
            return;
        };
        let record = self.node_mut(node).records.remove(&id.0);
        drop(record);
        self.prune(node);
    }

    pub fn lookup(&self, query: &PrefixQuery<'_>) -> Result<PrefixLookup> {
        if query.stable_prefix_tokens > query.tokens.len() as Rows
            || query.input.token_count() != query.tokens.len() as Rows
        {
            return Err(Error::InvalidArgument("invalid prefix query boundaries"));
        }
        let mut result = PrefixLookup::default();
        if !query.reuse {
            result.reason = SelectionReason::Disabled;
            return Ok(result);
        }
        let Some(&tree) = self.identities.get(&query.compatibility) else {
            result.reason = SelectionReason::UnknownCompatibility;
            return Ok(result);
        };
        let tree = &self.trees[tree];
        let mut count = 0;
        self.path(tree, query.tokens, |node| {
            count = add(count, node.records.len())?;
            Ok(())
        })?;
        if count != 0 {
            let mut reservation = self.ledger.reserve(
                ResourceCategory::Metadata,
                bytes(count as u64, std::mem::size_of::<PrefixCandidate>())?,
            )?;
            let candidates = Vec::with_capacity(count);
            if candidates.capacity() != count {
                return Err(Error::Logic("unexpected prefix candidate capacity"));
            }
            result.metadata = reservation.convert()?;
            result.candidates = candidates;
        }
        let mut fallback = query.stable_prefix_tokens == 0;
        let (mut input_rejected, mut missing, mut stable_rejected) = (false, false, false);
        let mut candidates = std::mem::take(&mut result.candidates);
        self.path(tree, query.tokens, |node| {
            for r in node.records.values() {
                if r.input() != query.input.at(r.boundary())? {
                    input_rejected = true;
                    continue;
                }
                let Some(candidate) = self.candidate(tree, r)? else {
                    missing = true;
                    continue;
                };
                if r.live.is_none()
                    && (r.boundary() <= query.stable_prefix_tokens
                        || (r.stable != 0 && r.stable <= query.stable_prefix_tokens))
                {
                    fallback = true;
                }
                candidates.push(candidate);
            }
            Ok(())
        })?;
        candidates.retain(|c| {
            let rejected = !fallback && c.boundary > query.stable_prefix_tokens;
            stable_rejected |= rejected;
            !rejected
        });
        candidates.sort_by_key(|c| {
            let kind = if c.live.is_some() {
                0
            } else if c.durable.is_some() {
                if c.checkpoint.is_some() { 2 } else { 3 }
            } else {
                1
            };
            let id = if let Some(live) = c.live {
                live.slot.0
            } else if let Some(checkpoint) = &c.checkpoint {
                checkpoint.id().0
            } else {
                c.durable.as_ref().map_or(0, |d| d.manifest().checkpoint.0)
            };
            (
                Rows::MAX - c.boundary,
                kind,
                id,
                c.live.map_or(0, |live| live.generation),
                c.entry.0,
            )
        });
        result.candidates = candidates;
        let Some(selected) = result.candidates.first().cloned() else {
            result.reason = if stable_rejected {
                SelectionReason::StablePrefixBoundary
            } else if missing {
                SelectionReason::MissingComponent
            } else if input_rejected {
                SelectionReason::InputIdentity
            } else {
                SelectionReason::NoCompatibleBoundary
            };
            return Ok(result);
        };
        result.reason = if selected.live.is_some() {
            SelectionReason::ExactLiveContinuation
        } else if selected.durable.is_some() {
            if selected.checkpoint.is_some() {
                SelectionReason::DeepestMixedCheckpoint
            } else {
                SelectionReason::DeepestDurableCheckpoint
            }
        } else {
            SelectionReason::DeepestCheckpoint
        };
        result.selected = Some(selected);
        Ok(result)
    }

    /// Presence only: no live frontiers, candidate list or sorting. Ignores
    /// the query's stable-prefix rules and reuse flag. The complete
    /// checkpoint must be usable at or beyond `minimum_boundary`.
    pub fn has_checkpoint(&self, query: &PrefixQuery<'_>, minimum_boundary: Rows) -> Result<bool> {
        if query.input.token_count() != query.tokens.len() as Rows {
            return Err(Error::InvalidArgument("invalid checkpoint presence input"));
        }
        if minimum_boundary > query.tokens.len() as Rows {
            return Ok(false);
        }
        let Some(&tree) = self.identities.get(&query.compatibility) else {
            return Ok(false);
        };
        let tree = &self.trees[tree];
        let mut found = false;
        self.path(tree, query.tokens, |node| {
            if found {
                return Ok(());
            }
            for record in node.records.values() {
                if record.live.is_none()
                    && record.boundary() >= minimum_boundary
                    && record.input() == query.input.at(record.boundary())?
                    && self.candidate(tree, record)?.is_some()
                {
                    found = true;
                    break;
                }
            }
            Ok(())
        })?;
        Ok(found)
    }

    /// Validates an admission against the registered inventory and the exact
    /// private-state boundary, without publishing or allocating metadata.
    pub fn is_resident_coherent(&self, checkpoint: &Checkpoint) -> bool {
        self.identities
            .get(checkpoint.compatibility())
            .is_some_and(|&tree| Self::checkpoint_resident(&self.trees[tree], checkpoint))
    }

    /// The selected boundary ignoring stable-prefix rules and the reuse flag;
    /// leases nothing.
    pub fn cached_prefix_tokens(&self, query: &PrefixQuery<'_>) -> Result<Rows> {
        let mut copy = query.clone();
        copy.stable_prefix_tokens = 0;
        copy.reuse = true;
        Ok(self.lookup(&copy)?.selected.map_or(0, |c| c.boundary))
    }

    /// Conservative input-identity check at each stored record's full
    /// boundary, including records longer than the query and temporarily
    /// unavailable live frontiers.
    pub fn common_prefix_tokens(&self, query: &PrefixQuery<'_>) -> Result<Rows> {
        if query.input.token_count() != query.tokens.len() as Rows {
            return Err(Error::InvalidArgument("invalid prefix query boundaries"));
        }
        let Some(&tree) = self.identities.get(&query.compatibility) else {
            return Ok(0);
        };
        // Follow token agreement once, then inspect only the matching
        // subtree.
        let mut longest: Rows = 0;
        struct Pending {
            node: NodeId,
            depth: Rows,
            common: Rows,
            diverged: bool,
        }
        let mut pending = vec![Pending {
            node: self.trees[tree].root,
            depth: 0,
            common: 0,
            diverged: false,
        }];
        while let Some(current) = pending.pop() {
            let node = self.node(current.node);
            for r in node.records.values() {
                let input = if r.boundary() <= query.tokens.len() as Rows {
                    query.input.at(r.boundary())?
                } else {
                    query.input.complete()
                };
                if input == r.input() {
                    longest = longest.max(current.common);
                }
            }
            for &child in node.children.values() {
                let child_node = self.node(child);
                let mut common = current.common;
                let mut diverged = current.diverged;
                if !diverged {
                    let suffix = &query.tokens[current.depth as usize..];
                    let matched = mismatch(&child_node.edge, suffix) as Rows;
                    common += matched;
                    diverged = matched != child_node.edge.len() as Rows;
                }
                // Descendants cannot improve agreement after a divergence.
                if common > longest {
                    pending.push(Pending {
                        node: child,
                        depth: current.depth + child_node.edge.len() as Rows,
                        common,
                        diverged,
                    });
                }
            }
        }
        Ok(longest)
    }

    /// Charged object sizes and retained capacities, excluding allocator
    /// overhead and separately charged checkpoints and descriptions.
    pub fn metadata_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        let mut pending = Vec::new();
        for tree in &self.trees {
            total += tree.bytes;
            pending.push(tree.root);
        }
        while let Some(id) = pending.pop() {
            let node = self.node(id);
            total += node.bytes;
            for r in node.records.values() {
                total += r.bytes;
                if let Some(availability) = &r.availability {
                    total += availability.metadata.info().map_or(0, |info| info.bytes);
                }
            }
            pending.extend(node.children.values().copied());
        }
        total
    }
}
