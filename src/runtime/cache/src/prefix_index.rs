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
use crate::token_trie::{self, NodeId, TokenTrie, mismatch};
use crate::types::{
    BorrowedLocation, ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Rows,
    Token, first_chunk_row,
};

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow("prefix index size overflow"))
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
        Self { id: ComponentId(id), resident, durable }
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
            .field("durable", &self.durable.as_ref().map(|d| d.manifest().checkpoint))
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
        self.durable.as_ref().map_or(0, |durable| durable.token_count() as Rows)
    }

    fn input(&self) -> &[u8] {
        if let Some(checkpoint) = &self.checkpoint {
            return checkpoint.input();
        }
        if let Some(live) = &self.live {
            return &live.input;
        }
        self.durable.as_ref().map_or(&[], |durable| &durable.manifest().input)
    }
}

type Trie = TokenTrie<BTreeMap<u64, Record>>;
type Node = token_trie::Node<BTreeMap<u64, Record>>;

struct Tree {
    descriptors: Vec<ComponentDescriptor>,
    digest: Option<CompatibilityDigest>,
    /// The immutable all-durable plan the tree's disk-only records share,
    /// made once at the first durable attachment, so demotion under memory
    /// pressure allocates nothing and lookups keep their old plans.
    disk_availability: Option<Arc<CandidateAvailability>>,
    /// Records with a durable description; the shared disk plan goes with
    /// the last of them.
    durable_records: usize,
    root: NodeId,
    bytes: usize,
    _metadata: ResourceCharge,
}

/// The registered trees by slot. An unregistered tree's slot stays empty
/// until a later registration takes it, so every record keeps its tree's
/// slot.
#[derive(Default)]
struct Trees(Vec<Option<Tree>>);

impl std::ops::Index<usize> for Trees {
    type Output = Tree;

    fn index(&self, slot: usize) -> &Tree {
        self.0[slot].as_ref().expect("registered prefix index tree")
    }
}

impl std::ops::IndexMut<usize> for Trees {
    fn index_mut(&mut self, slot: usize) -> &mut Tree {
        self.0[slot].as_mut().expect("registered prefix index tree")
    }
}

impl Trees {
    /// Places `tree` in the first empty slot, or a new one.
    fn insert(&mut self, tree: Tree) -> usize {
        match self.0.iter().position(Option::is_none) {
            Some(slot) => {
                self.0[slot] = Some(tree);
                slot
            }
            None => {
                self.0.push(Some(tree));
                self.0.len() - 1
            }
        }
    }

    fn remove(&mut self, slot: usize) -> Option<Tree> {
        self.0.get_mut(slot)?.take()
    }

    fn iter(&self) -> impl Iterator<Item = &Tree> {
        self.0.iter().flatten()
    }
}

/// The index. A tree leaves only through [`PrefixIndex::unregister`] once it
/// holds no records; the roots share one token trie (Gufo #1474) whose node
/// IDs stay stable across edge splits and merges.
pub struct PrefixIndex {
    ledger: ResourceLedger,
    trees: Trees,
    identities: BTreeMap<Identity, usize>,
    trie: Trie,
    directory: BTreeMap<u64, NodeId>,
    next: u64,
    _metadata: ResourceCharge,
}

impl PrefixIndex {
    pub fn new(ledger: &ResourceLedger) -> Result<Self> {
        let metadata = charge(ledger, std::mem::size_of::<Self>())?;
        Ok(Self {
            ledger: ledger.clone(),
            trees: Trees::default(),
            identities: BTreeMap::new(),
            trie: Trie::new(),
            directory: BTreeMap::new(),
            next: 1,
            _metadata: metadata,
        })
    }

    pub fn ledger(&self) -> &ResourceLedger {
        &self.ledger
    }

    fn tree_of(&self, identity: &[u8]) -> Result<usize> {
        self.identities
            .get(identity)
            .copied()
            .ok_or(Error::InvalidArgument("unregistered compatibility identity"))
    }

    fn record(&self, id: IndexEntryId) -> Result<&Record> {
        let node = self
            .directory
            .get(&id.0)
            .ok_or(Error::InvalidArgument("unknown prefix index entry"))?;
        self.trie
            .node(*node)
            .records
            .get(&id.0)
            .ok_or(Error::Logic("prefix index directory is stale"))
    }

    fn record_mut(&mut self, id: IndexEntryId) -> Result<&mut Record> {
        let node = *self
            .directory
            .get(&id.0)
            .ok_or(Error::InvalidArgument("unknown prefix index entry"))?;
        self.trie
            .node_mut(node)
            .records
            .get_mut(&id.0)
            .ok_or(Error::Logic("prefix index directory is stale"))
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
        let node = self.trie.place(&self.ledger, self.trees[tree].root, tokens, None)?;
        self.trie.node_mut(node).records.insert(id, record);
        self.directory.insert(id, node);
        self.next += 1;
        Ok(IndexEntryId(id))
    }

    fn record_bytes(record: &Record) -> Result<usize> {
        let mut size = std::mem::size_of::<(u64, NodeId)>() + std::mem::size_of::<(u64, Record)>();
        if let Some(live) = &record.live {
            size = add(size, bytes(live.tokens.capacity() as u64, std::mem::size_of::<Token>())?)?;
            size = add(size, live.compatibility.capacity())?;
            size = add(size, live.input.capacity())?;
            size = add(
                size,
                bytes(live.positions.capacity() as u64, std::mem::size_of::<ComponentPosition>())?,
            )?;
        }
        Ok(size)
    }

    fn checkpoint_coherent(tree: &Tree, checkpoint: &Checkpoint) -> bool {
        if checkpoint.components().len() != tree.descriptors.len() {
            return false;
        }
        tree.descriptors.iter().all(|d| {
            checkpoint.components().iter().find(|c| same(d, &c.descriptor)).is_some_and(|c| {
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
        let mut reservation = self
            .ledger
            .reserve(ResourceCategory::Metadata, Self::availability_size(components.capacity())?)?;
        let metadata = reservation.convert()?;
        Ok(Arc::new(CandidateAvailability { metadata, components }))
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
            components.push(ComponentAvailability { id: descriptor.id, resident, durable: true });
        }
        let metadata = reservation.convert()?;
        Ok(Arc::new(CandidateAvailability { metadata, components }))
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
                        || component.position.valid_rows == description.token_count())
            })
        })
    }

    fn resident(tree: &Tree, r: &Record) -> bool {
        if let Some(live) = &r.live {
            if !live.available || live.positions.len() != tree.descriptors.len() {
                return false;
            }
            return tree.descriptors.iter().all(|d| {
                live.positions.iter().find(|p| p.id == d.id).is_some_and(|p| {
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
            availability.components.iter().find(|a| a.id == d.id).is_some_and(|a| a.resident)
        })
    }

    fn candidate(&self, tree: &Tree, r: &Record) -> Result<Option<PrefixCandidate>> {
        let mut result =
            PrefixCandidate { entry: r.id, boundary: r.boundary(), ..PrefixCandidate::default() };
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
        let ram_checkpoint =
            r.checkpoint.as_ref().filter(|checkpoint| Self::checkpoint_coherent(tree, checkpoint));
        let (mut need_disk, mut use_ram, mut resolve_plan) = (false, false, false);
        for descriptor in &tree.descriptors {
            let Some(available) = availability.components.iter().find(|a| a.id == descriptor.id)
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
        result.availability = match &tree.disk_availability {
            Some(disk) if need_disk && !use_ram => Some(disk.clone()),
            _ => Some(availability.clone()),
        };
        if resolve_plan && use_ram {
            let checkpoint = r.checkpoint.as_ref().ok_or(Error::Logic("resident record"))?;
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
            result.availability = Some(Arc::new(CandidateAvailability { metadata, components }));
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
                bytes(rows - first_chunk_row(descriptor, rows), descriptor.row_bytes)?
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
        let mut node = self.trie.node(tree.root);
        visit(node)?;
        let mut tokens = tokens;
        while let Some(first) = tokens.first() {
            let Some(&child) = node.children.get(first) else {
                return Ok(());
            };
            node = self.trie.node(child);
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
            return Err(Error::InvalidArgument("prefix index has no required components"));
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
                return Err(Error::InvalidArgument("invalid prefix index component geometry"));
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
                return Err(Error::InvalidArgument("persistent compatibility digest changed"));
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
                bytes(descriptors.len() as u64, std::mem::size_of::<ComponentDescriptor>())?,
            )?,
        )?;
        let mut reservation = self.ledger.reserve(ResourceCategory::Metadata, size)?;
        let descriptors = descriptors.to_vec();
        if descriptors.capacity() != descriptors.len() {
            return Err(Error::Logic("unexpected prefix inventory capacity"));
        }
        let root = Trie::make_node(&self.ledger, &[], None)?;
        let metadata = reservation.convert()?;
        let root = self.trie.insert_root(root);
        let slot = self.trees.insert(Tree {
            descriptors,
            digest,
            disk_availability: None,
            durable_records: 0,
            root,
            bytes: size,
            _metadata: metadata,
        });
        self.identities.insert(identity, slot);
        Ok(())
    }

    /// Forgets a compatibility identity's tree and inventory, with their
    /// charges, while it holds no records, so callers can register
    /// identities on demand without keeping every one (`Unregister`, Gufo
    /// #1536). Returns whether it did.
    pub fn unregister(&mut self, identity: &[u8]) -> bool {
        let Some(&slot) = self.identities.get(identity) else {
            return false;
        };
        // A tree without records keeps no nodes below its root (`prune`).
        let root = self.trie.node(self.trees[slot].root);
        if !root.records.is_empty() || !root.children.is_empty() {
            return false;
        }
        self.identities.remove(identity);
        if let Some(tree) = self.trees.remove(slot) {
            self.trie.remove_root(tree.root);
        }
        true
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
        let tokens = record.checkpoint.clone().ok_or(Error::Logic("checkpoint record"))?;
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

    /// Indexes a durable description without a resident copy, at its
    /// store's tokens, which must not be released yet
    /// ([`crate::disk::DiskStore::release_tokens`]).
    pub fn insert_durable(
        &mut self,
        compatibility: &[u8],
        durable: Arc<DiskDescription>,
        established_stable_prefix: Rows,
    ) -> Result<IndexEntryId> {
        let tokens = durable.tokens();
        if tokens.len() as u64 != durable.token_count() {
            return Err(Error::InvalidArgument("durable checkpoint tokens released"));
        }
        self.insert_durable_tokens(compatibility, durable, &tokens, established_stable_prefix)
    }

    /// [`Self::insert_durable`] at `tokens`, which the caller attests are the
    /// publication's, for one whose store no longer holds them; the token
    /// count must match (Gufo #1476).
    pub fn insert_durable_tokens(
        &mut self,
        compatibility: &[u8],
        durable: Arc<DiskDescription>,
        tokens: &[Token],
        established_stable_prefix: Rows,
    ) -> Result<IndexEntryId> {
        let tree = self.tree_of(compatibility)?;
        if tokens.len() as u64 != durable.token_count()
            || established_stable_prefix > durable.token_count()
            || !Self::durable_coherent(&self.trees[tree], &durable)
            || !description_pin(&durable).is_active()
        {
            return Err(Error::InvalidArgument("invalid durable checkpoint description"));
        }
        let disk_availability = match &self.trees[tree].disk_availability {
            Some(disk) => disk.clone(),
            None => self.durable_availability(&self.trees[tree], None)?,
        };
        let mut record = Record {
            id: IndexEntryId(0),
            checkpoint: None,
            live: None,
            availability: Some(disk_availability.clone()),
            durable: Some(durable.clone()),
            tree,
            stable: established_stable_prefix,
            bytes: 0,
            _metadata: ResourceCharge::default(),
        };
        record.bytes = Self::record_bytes(&record)?;
        record._metadata = charge(&self.ledger, record.bytes)?;
        let id = self.publish(tree, tokens, record)?;
        self.trees[tree].disk_availability = Some(disk_availability);
        self.trees[tree].durable_records += 1;
        Ok(id)
    }

    /// Binds a durable publication to a resident checkpoint (same identity)
    /// or replaces the description of a durable record (same publication).
    /// A resident checkpoint's record compares the store's tokens, so attach
    /// it before [`crate::disk::DiskStore::release_tokens`]; a durable record
    /// needs none.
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
            return Err(Error::InvalidArgument("invalid durable checkpoint attachment"));
        }
        let manifest = durable.manifest();
        if let Some(checkpoint) = &record.checkpoint {
            // A RAM checkpoint attaches before the store releases the tokens.
            let tokens = durable.tokens();
            if tokens.len() as u64 != durable.token_count() {
                return Err(Error::InvalidArgument("durable checkpoint tokens released"));
            }
            if checkpoint.id() != manifest.checkpoint
                || checkpoint.lineage() != manifest.lineage
                || checkpoint.input()[..] != manifest.input[..]
                || checkpoint.tokens() != &tokens[..]
                || checkpoint.components().len() != manifest.components.len()
            {
                return Err(Error::InvalidArgument("durable checkpoint identity mismatch"));
            }
            for component in checkpoint.components() {
                let other =
                    manifest.components.iter().find(|c| same(&component.descriptor, &c.descriptor));
                if other.is_none_or(|other| other.position != component.position) {
                    return Err(Error::InvalidArgument("durable component position mismatch"));
                }
            }
        } else if record.durable.as_ref().is_none_or(|old| {
            old.epoch() != durable.epoch()
                || !old.same_store(&durable)
                || old.manifest().checkpoint != manifest.checkpoint
        }) {
            return Err(Error::InvalidArgument("durable publication identity mismatch"));
        }
        let disk_availability = match &tree.disk_availability {
            Some(disk) => disk.clone(),
            None => self.durable_availability(tree, None)?,
        };
        let admitted = if record.checkpoint.is_some() {
            self.durable_availability(tree, record.availability.as_deref())?
        } else {
            disk_availability.clone()
        };
        let tree = record.tree;
        if record.durable.is_none() {
            self.trees[tree].durable_records += 1;
        }
        self.trees[tree].disk_availability = Some(disk_availability);
        let record = self.record_mut(id)?;
        record.availability = Some(admitted);
        record.durable = Some(durable);
        Ok(())
    }

    /// Whether a record's complete, unquarantined published copy can still
    /// be pinned.
    fn record_durable(&self, record: &Record) -> bool {
        match (&record.durable, &record.availability) {
            (Some(durable), Some(availability)) => {
                !durable.quarantined()
                    && description_pin(durable).is_active()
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
        self.record(id).is_ok_and(|record| self.record_durable(record))
    }

    /// The same for any record at the checkpoint's tokens, compatibility,
    /// input identity and purpose: its own entry or a disk-only one.
    /// Charges no metadata, so it can run while pressure finds the ledger
    /// full (Gufo #1479).
    pub fn has_durable_copy(&self, checkpoint: &Checkpoint) -> bool {
        let Ok(tree) = self.tree_of(checkpoint.compatibility()) else {
            return false;
        };
        let mut found = false;
        let _ = self.path(&self.trees[tree], checkpoint.tokens(), |node| {
            found = found
                || node.records.values().any(|record| {
                    record.live.is_none()
                        && record
                            .durable
                            .as_ref()
                            .is_some_and(|d| d.manifest().purpose == checkpoint.purpose())
                        && record.boundary() == checkpoint.boundary()
                        && record.input() == &checkpoint.input()[..]
                        && self.record_durable(record)
                });
            Ok(())
        });
        found
    }

    /// Visits the usable generated frontiers of `compatibility` with the
    /// input identity at their boundary, in entry order. The tokens are
    /// valid only during the callback; copy them to retain. Durable-only
    /// frontiers are rebuilt from the tree into a charged buffer and skipped
    /// when the ledger cannot admit it (Gufo #1476).
    pub fn visit_generated(&self, compatibility: &[u8], visit: &mut dyn FnMut(&[Token], &[u8])) {
        let Ok(tree) = self.tree_of(compatibility) else {
            return;
        };
        let resident = |record: &Record| {
            record
                .checkpoint
                .as_ref()
                .is_some_and(|c| c.is_valid() && c.purpose() == CheckpointPurpose::Generated)
        };
        let durable_only = |record: &Record| {
            !resident(record)
                && record.durable.as_ref().is_some_and(|d| {
                    d.manifest().purpose == CheckpointPurpose::Generated
                        && description_pin(d).is_active()
                })
        };
        // Durable-only records keep their tokens only in this tree: rebuild
        // each path into one local buffer, charged for the deepest one.
        // Alignment is best effort, so a full ledger skips them.
        let mut deepest = 0usize;
        let mut any = false;
        for &id in self.directory.keys() {
            let Ok(record) = self.record(IndexEntryId(id)) else {
                continue;
            };
            if record.tree == tree && durable_only(record) {
                any = true;
                deepest = deepest.max(record.boundary() as usize);
            }
        }
        // The buffer frees before its charge.
        let mut _charge = ResourceCharge::default();
        let mut scratch: Vec<Token> = Vec::new();
        if any && deepest != 0 {
            let admitted = bytes(deepest as u64, std::mem::size_of::<Token>())
                .and_then(|size| self.ledger.reserve(ResourceCategory::Metadata, size));
            match admitted {
                Ok(mut admission) => {
                    scratch.reserve_exact(deepest);
                    match admission.convert() {
                        Ok(charge) => _charge = charge,
                        Err(_) => any = false,
                    }
                }
                Err(_) => any = false,
            }
        }
        // RAM validity and pins can change on other threads between the
        // passes, so a record can turn durable-only here without having been
        // measured: skip any path deeper than the charged buffer rather than
        // grow it.
        for (&id, &node) in &self.directory {
            let Ok(record) = self.record(IndexEntryId(id)) else {
                continue;
            };
            if record.tree != tree {
                continue;
            }
            if let Some(checkpoint) = record.checkpoint.as_ref().filter(|_| resident(record)) {
                visit(checkpoint.tokens(), record.input());
            } else if any && record.boundary() as usize <= deepest && durable_only(record) {
                scratch.resize(record.boundary() as usize, 0);
                if self.trie.copy_path(node, &mut scratch).is_ok() {
                    visit(&scratch, record.input());
                }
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
        // Demotion runs under memory pressure. Reuse the immutable disk plan
        // retained at attachment so lookups can keep their old plans.
        let disk_availability = self.trees[record.tree].disk_availability.clone();
        if let Ok(record) = self.record_mut(id) {
            if disk_availability.is_some() {
                record.availability = disk_availability;
            }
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
            } else {
                let tree = record.tree;
                if let Ok(record) = self.record_mut(id) {
                    record.durable = None;
                }
                self.forget_durable(tree);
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
            return Err(Error::InvalidArgument("live frontier has no checkpoint availability"));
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
        let live =
            record.live.as_mut().ok_or(Error::InvalidArgument("entry is not a live frontier"))?;
        live.available = available;
        Ok(())
    }

    pub fn erase(&mut self, id: IndexEntryId) {
        let Some(node) = self.directory.remove(&id.0) else {
            return;
        };
        let record = self.trie.node_mut(node).records.remove(&id.0);
        if let Some(record) = &record
            && record.durable.is_some()
        {
            self.forget_durable(record.tree);
        }
        drop(record);
        self.trie.prune(&self.ledger, node, None);
    }

    /// One durable record of `tree` is gone; the shared disk plan goes with
    /// the last.
    fn forget_durable(&mut self, tree: usize) {
        let tree = &mut self.trees[tree];
        tree.durable_records = tree.durable_records.saturating_sub(1);
        if tree.durable_records == 0 {
            tree.disk_availability = None;
        }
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
            (Rows::MAX - c.boundary, kind, id, c.live.map_or(0, |live| live.generation), c.entry.0)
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
        let mut pending =
            vec![Pending { node: self.trees[tree].root, depth: 0, common: 0, diverged: false }];
        while let Some(current) = pending.pop() {
            let node = self.trie.node(current.node);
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
                let child_node = self.trie.node(child);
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
        for tree in self.trees.iter() {
            total += tree.bytes;
            if let Some(disk) = &tree.disk_availability {
                total += disk.metadata.info().map_or(0, |info| info.bytes);
            }
            pending.push(tree.root);
        }
        while let Some(id) = pending.pop() {
            let node = self.trie.node(id);
            total += node.bytes;
            for r in node.records.values() {
                total += r.bytes;
                // Records share their tree's disk plan: it counts once, above.
                if let Some(availability) = &r.availability
                    && !self.trees[r.tree]
                        .disk_availability
                        .as_ref()
                        .is_some_and(|disk| Arc::ptr_eq(disk, availability))
                {
                    total += availability.metadata.info().map_or(0, |info| info.bytes);
                }
            }
            pending.extend(node.children.values().copied());
        }
        total
    }
}
