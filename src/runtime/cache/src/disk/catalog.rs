//! One lineage-aware catalog per disk store
//! (`src/cache/disk_catalog.{hpp,cpp}`), including identities not currently
//! loaded.
//!
//! Construct at quiescence after startup discovery; track every successful
//! new publication before exposing it through lookup. Operations are caller
//! serialized and take the [`PrefixIndex`] they update. `touch` records a
//! successful use; startup ties and untouched publications order by
//! checkpoint ID. `track` lends a new publication the reuse its nearest
//! tracked prefix had when it was published: the publication continues the
//! restore that prefix took. A prefix another conversation extends lends
//! nothing (Gufo #1605). Eviction takes superseded generated history first,
//! then conversations not reused within one turnover of the disk budget,
//! least recently used first (recency includes descendants and the admission
//! of a prefix no other branch shares), keeping leaves, then shared forks;
//! ties free the most unique payload. Use history persists through the
//! store's advisory records.
//!
//! The metadata allowance bounds [`DiskCatalog::metadata_bytes`] by retiring
//! entries in [`DiskCatalog::evict_one`]'s order (Gufo #1471). Recovery
//! tracks every entry; call [`DiskCatalog::fit_metadata`] after it.
//!
//! The catalog keeps its own token trie per compatibility digest, apart from
//! the prefix index's: it tracks digests the index has not loaded, tracks
//! publications before they are indexed, and keeps records the index drops
//! (Gufo #1476). Tracking needs a checkpoint's tokens: construct over a store
//! whose tokens are not yet released (or with the [`DiskCatalogTokens`] its
//! recovery filled), and track a publication before
//! [`DiskStore::release_tokens`].
//!
//! `track` and `touch` also stamp the record with the catalog's wall clock
//! (the system clock unless [`DiskCatalog::open`] was given one);
//! `flush_uses` persists the stamp and recovery reads it back, for
//! [`DiskCatalog::retire_unused_for`] (Gufo #2061).

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::mem::size_of;
use std::ops::Bound;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::checkpoint::{CheckpointId, CheckpointPurpose};
use crate::error::{Error, Result};
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger};
use crate::prefix_index::PrefixIndex;
use crate::token_trie::{NodeId, TokenTrie, TrieRecords};
use crate::types::Token;

use super::{
    CompatibilityDigest, DiskComponent, DiskDescription, DiskFileId, DiskManifest, DiskPayload,
    DiskRetireResult, DiskStore, DiskTokens, DiskUseHistory, DurableEntry, WordHasher,
    disk_file_hash,
};

/// Per-node state of a catalog trie: the tracked records whose tokens end
/// at the node, and the depth-first interval `rank` numbers it with.
#[derive(Default)]
struct NodeRecords {
    count: usize,
    enter: u64,
    exit: u64,
}

impl TrieRecords for NodeRecords {
    fn is_empty(&self) -> bool {
        self.count == 0
    }
}

type Trie = TokenTrie<NodeRecords>;

struct CatalogTree {
    root: NodeId,
    _metadata: ResourceCharge,
}

const TREE_BYTES: usize = size_of::<(CompatibilityDigest, CatalogTree)>() + 64;

/// One token trie per compatibility digest, in one arena. Node bytes and
/// tree headers are counted in `bytes`, where the trie charges and releases
/// them.
struct CatalogTries {
    ledger: ResourceLedger,
    trie: Trie,
    trees: BTreeMap<CompatibilityDigest, CatalogTree>,
    bytes: usize,
}

impl CatalogTries {
    fn new(ledger: &ResourceLedger) -> Self {
        Self { ledger: ledger.clone(), trie: Trie::new(), trees: BTreeMap::new(), bytes: 0 }
    }

    /// Counts one more record ending at the returned node.
    fn place(&mut self, digest: &CompatibilityDigest, tokens: &[Token]) -> Result<NodeId> {
        let root = match self.trees.get(digest) {
            Some(tree) => tree.root,
            None => {
                let mut admission = self.ledger.reserve(ResourceCategory::Metadata, TREE_BYTES)?;
                let root = Trie::make_node(&self.ledger, &[], None)?;
                let root_bytes = root.bytes;
                let charge = admission.convert()?;
                let root = self.trie.insert_root(root);
                self.trees.insert(*digest, CatalogTree { root, _metadata: charge });
                self.bytes += TREE_BYTES + root_bytes;
                root
            }
        };
        let node = match self.trie.place(&self.ledger, root, tokens, Some(&mut self.bytes)) {
            Ok(node) => node,
            Err(error) => {
                self.drop_if_empty(digest);
                return Err(error);
            }
        };
        self.trie.node_mut(node).records.count += 1;
        Ok(node)
    }

    /// Drops one record ending at `node`, and what no record needs any more.
    fn release(&mut self, digest: &CompatibilityDigest, node: NodeId) {
        self.trie.node_mut(node).records.count -= 1;
        self.trie.prune(&self.ledger, node, Some(&mut self.bytes));
        self.drop_if_empty(digest);
    }

    fn drop_if_empty(&mut self, digest: &CompatibilityDigest) {
        let Some(tree) = self.trees.get(digest) else {
            return;
        };
        let root = self.trie.node(tree.root);
        if !root.children.is_empty() || !root.records.is_empty() {
            return;
        }
        self.bytes -= TREE_BYTES + root.bytes;
        // The root frees before the tree's charge.
        if let Some(tree) = self.trees.remove(digest) {
            self.trie.remove_root(tree.root);
        }
    }

    /// What [`Self::place`] of `tokens` would add to `bytes`, changing
    /// nothing.
    fn preview(&self, digest: &CompatibilityDigest, tokens: &[Token]) -> Result<usize> {
        match self.trees.get(digest) {
            Some(tree) => self.trie.preview(tree.root, tokens),
            None => Ok(TREE_BYTES
                + Trie::node_bytes(0)?
                + if tokens.is_empty() { 0 } else { Trie::node_bytes(tokens.len())? }),
        }
    }

    /// The child after `node` under its parent, in key order, or none.
    fn next_sibling(&self, node: NodeId) -> Option<NodeId> {
        let at = self.trie.node(node);
        let (parent, key) = (at.parent?, *at.edge.first()?);
        self.trie
            .node(parent)
            .children
            .range((Bound::Excluded(key), Bound::Unbounded))
            .next()
            .map(|(_, &child)| child)
    }

    /// Numbers every node of every tree depth first, with one clock, so a
    /// node is an ancestor of another exactly when its interval contains
    /// the other's, and nodes of different digests never are. No
    /// allocation.
    fn number(&mut self) {
        let mut clock = 0u64;
        for tree in self.trees.values() {
            let root = tree.root;
            let mut node = root;
            clock += 1;
            self.trie.node_mut(node).records.enter = clock;
            let mut descend = true;
            loop {
                if descend && let Some(&child) = self.trie.node(node).children.values().next() {
                    node = child;
                    clock += 1;
                    self.trie.node_mut(node).records.enter = clock;
                    continue;
                }
                self.trie.node_mut(node).records.exit = clock;
                if node == root {
                    break;
                }
                let Some(parent) = self.trie.node(node).parent else {
                    break;
                };
                match self.next_sibling(node) {
                    Some(next) => {
                        node = next;
                        clock += 1;
                        self.trie.node_mut(node).records.enter = clock;
                        descend = true;
                    }
                    None => {
                        node = parent;
                        descend = false;
                    }
                }
            }
        }
    }

    /// Initialized edge storage, walked without allocating.
    fn token_bytes(&self) -> usize {
        let mut tokens = 0;
        for tree in self.trees.values() {
            let mut node = tree.root;
            let mut descend = true;
            loop {
                if descend && let Some(&child) = self.trie.node(node).children.values().next() {
                    node = child;
                    tokens += self.trie.node(node).edge.len();
                    continue;
                }
                if node == tree.root {
                    break;
                }
                let Some(parent) = self.trie.node(node).parent else {
                    break;
                };
                match self.next_sibling(node) {
                    Some(next) => {
                        node = next;
                        tokens += self.trie.node(node).edge.len();
                        descend = true;
                    }
                    None => {
                        node = parent;
                        descend = false;
                    }
                }
            }
        }
        tokens * size_of::<Token>()
    }

    /// `a` is an ancestor of `b`, or `b` itself. Valid after
    /// [`Self::number`].
    fn ancestor(&self, a: NodeId, b: NodeId) -> bool {
        let (a, b) = (&self.trie.node(a).records, &self.trie.node(b).records);
        a.enter <= b.enter && b.exit <= a.exit
    }

    /// The first token below `record` on the path to its descendant `peer`:
    /// the key of the child whose interval contains `peer`. Children are in
    /// key order, which is numbering order.
    fn next_token(&self, record: NodeId, peer: NodeId) -> Result<Token> {
        let peer = &self.trie.node(peer).records;
        for (&token, &child) in &self.trie.node(record).children {
            let child = &self.trie.node(child).records;
            if child.enter > peer.enter {
                break;
            }
            if peer.enter <= child.exit {
                return Ok(token);
            }
        }
        Err(Error::Logic("disk catalog peer is not a descendant"))
    }
}

/// A recovered entry's place in the tries before its catalog record
/// exists. The entry's checkpoint, token count and digest let tracking
/// refuse tokens recovered from another store whose epoch happens to match.
struct PendingTokens {
    _metadata: ResourceCharge,
    node: NodeId,
    digest: CompatibilityDigest,
    checkpoint: u64,
    tokens: usize,
}

/// Keyed by store epoch, which no other entry of the store shares.
type Pending = BTreeMap<u64, PendingTokens>;

const PENDING_BYTES: usize = size_of::<(u64, PendingTokens)>() + 64;

/// Tokens a `Separate` [`DiskStore`] recovers, placed straight into the
/// catalog's tries as the store decodes each manifest, so startup never
/// holds every checkpoint's token list (Gufo #1476). Pass [`Self::sink`] to
/// [`DiskStore::open_with_token_storage`], then this object to
/// [`DiskCatalog::with_recovered_tokens`] over that store, which takes its
/// contents; tokens whose checkpoint, count or digest differ from the entry
/// of the same epoch fail. Charged to the ledger like the catalog's own
/// tries.
pub struct DiskCatalogTokens {
    tries: CatalogTries,
    pending: Pending,
}

impl DiskCatalogTokens {
    pub fn new(ledger: &ResourceLedger) -> Self {
        Self { tries: CatalogTries::new(ledger), pending: Pending::new() }
    }

    /// The recovery sink to open the store with.
    pub fn sink(&mut self) -> impl FnMut(&DurableEntry, &[Token]) -> Result<()> + '_ {
        move |entry, tokens| self.add(entry, tokens)
    }

    /// Initialized token storage the tries' edges hold, for startup
    /// accounting like [`DiskStore::owned_manifest_bytes`].
    pub fn token_bytes(&self) -> usize {
        self.tries.token_bytes()
    }

    fn add(&mut self, entry: &DurableEntry, tokens: &[Token]) -> Result<()> {
        if tokens.len() as u64 != entry.token_count() {
            return Err(Error::Logic("recovered disk tokens incomplete"));
        }
        let digest = entry.manifest().compatibility;
        let mut admission = self.tries.ledger.reserve(ResourceCategory::Metadata, PENDING_BYTES)?;
        let node = self.tries.place(&digest, tokens)?;
        match admission.convert() {
            Ok(metadata) => {
                self.pending.insert(
                    entry.epoch(),
                    PendingTokens {
                        _metadata: metadata,
                        node,
                        digest,
                        checkpoint: entry.manifest().checkpoint.0,
                        tokens: tokens.len(),
                    },
                );
                Ok(())
            }
            Err(error) => {
                self.tries.release(&digest, node);
                Err(error)
            }
        }
    }
}

type Key = (bool, DiskFileId);

/// A reverse-index key hashed with [`disk_file_hash`] (`KeyHash`, Gufo
/// #1551). Ranking asks the index whether one payload is still referenced,
/// once per payload of every record; the index is looked up by exact key
/// only and never iterated, so a hash map answers without the ordered
/// tree's key comparisons.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ReverseKey(Key);

impl Hash for ReverseKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (private_file, file) = &self.0;
        // The flag keeps a private payload and a chunk with the same id in
        // different buckets; equality still compares it.
        state.write_u64(
            disk_file_hash(file) ^ if *private_file { 0x9e37_79b9_7f4a_7c15 } else { 0 },
        );
    }
}

type ReverseIndex = HashMap<ReverseKey, Bucket, BuildHasherDefault<WordHasher>>;

/// Sees each entry a metadata pass retires; an error ends the pass
/// (`DiskEvictionVisitor`).
pub type DiskEvictionVisitor<'a> = dyn FnMut(&DiskEviction) -> Result<()> + 'a;

/// The wall clock that stamps each checkpoint's last store or restore
/// (`DiskWallClock`).
pub type DiskWallClock = Arc<dyn Fn() -> SystemTime + Send + Sync>;

/// The store's availability record is private to it; this bounds its charge.
const AVAILABILITY_BYTES: usize = 128;

/// RAM the store holds per durable entry: the decoded manifest its plan
/// charges, its pin and availability, and one description. A `Separate`
/// store's manifests have no tokens; theirs are counted in the tries.
fn store_bytes(manifest: &DiskManifest) -> usize {
    let mut bytes = manifest.input.len()
        + manifest.tokens.len() * size_of::<Token>()
        + manifest.components.len() * size_of::<DiskComponent>()
        + size_of::<ResourceCharge>()
        + AVAILABILITY_BYTES
        + size_of::<DiskDescription>()
        + 64;
    for component in &manifest.components {
        bytes += component.chunks.len() * size_of::<DiskPayload>();
    }
    bytes
}

/// The allowance for the RAM that tracked disk checkpoints' metadata holds
/// in a RAM cache budget of `ram_budget` bytes; 0 (RAM cache off, no
/// aggregate limit) gives no allowance (`usize::MAX`). The catalog holds
/// tracked checkpoints' tokens once per compatibility digest, in a token
/// trie, so they grow linearly with a conversation; what still grows with
/// each checkpoint is its chunk references (manifest chunks and the
/// dependency map), which without the allowance would fill the ledger until
/// RAM captures are refused (Gufo #1329, #1471, #1476).
///
/// Backing takes about 90% of the budget. The allowance takes 1/32 of it;
/// the rest of the metadata room covers RAM-tier metadata, index nodes and
/// the in-flight persistence manifests the allowance does not count: up to
/// 16 captures held for the persistence queue (twice its depth), each
/// holding its tokens twice, in its durable capture and its write job's copy
/// (32 MiB at 262144 tokens). A 16 MiB floor leaves small budgets to the
/// ledger's own refusals.
pub fn disk_metadata_allowance(ram_budget: usize) -> usize {
    if ram_budget == 0 {
        return usize::MAX;
    }
    (ram_budget / 32).max(16 << 20)
}

/// Visits each payload reference: whether it is private, its file and its
/// bytes.
fn dependencies(
    manifest: &DiskManifest,
    mut visit: impl FnMut(bool, DiskFileId, u64) -> Result<()>,
) -> Result<()> {
    for component in &manifest.components {
        for payload in &component.chunks {
            visit(false, payload.file, payload.bytes)?;
        }
        for payload in [&component.tail, &component.private_state].into_iter().flatten() {
            visit(true, payload.file, payload.bytes)?;
        }
    }
    Ok(())
}

struct Record {
    description: Arc<DiskDescription>,
    used: u64,
    /// The admitted bytes at the last reuse.
    reused_at: Option<u64>,
    invalid: bool,
    /// The use history changed since it was last written.
    use_dirty: bool,
    /// Kept with the record, so eviction needs no candidate table.
    eviction_order: [u64; 5],
    /// Valid peers on this record's branch: its prefixes, its descendants
    /// and checkpoints of the same tokens. `rank` counts them before
    /// ordering.
    branch: usize,
    /// Admission tick; startup discovery uses the persisted last use.
    published: u64,
    /// Share of `metadata_bytes`: the store's terms and this record's
    /// admission.
    footprint: usize,
    /// Payload bytes of the files this record references alone. Maintained
    /// by the bucket reference transitions in `add_dependency` and
    /// `remove_dependency`; equal to the full recomputation
    /// (`unique_bytes`) for every record (Gufo #1576).
    unique_bytes: u64,
    /// Where the checkpoint's tokens end in its digest's trie, and how many.
    node: Option<NodeId>,
    tokens: u64,
    /// `reused_at` came from the restore this publication continued
    /// ([`DiskCatalog::lend_reuse`]), not from reading this checkpoint.
    lent: bool,
    /// Wall-clock seconds of the last store or restore, for
    /// [`DiskCatalog::retire_unused_for`].
    used_at: i64,
    _metadata: ResourceCharge,
}

/// The entry one [`DiskCatalog::evict_one`] or a metadata pass retired, and
/// the eviction class that selected it.
pub struct DiskEviction {
    pub description: Arc<DiskDescription>,
    /// Superseded generated history.
    pub superseded: bool,
    /// Reused within one disk turnover.
    pub reused: bool,
}

/// One record's ranking inputs and results, for tests that check the
/// ranking against an independent model (Gufo #1474).
#[cfg(feature = "testing")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiskCatalogRankForTesting {
    pub id: u64,
    pub used: u64,
    pub published: u64,
    pub reused_at: Option<u64>,
    pub invalid: bool,
    pub branch: usize,
    pub order: [u64; 5],
    pub unique_bytes: u64,
}

struct Bucket {
    /// The referencing checkpoints, sorted. A flat array instead of a tree:
    /// the bucket is probed and changed once per reference during recovery,
    /// publication and every retirement, and a node per reference made each
    /// of those an allocation and a cache miss (Gufo #1840). Declared before
    /// `metadata`, so a dropped bucket frees its array before the charge
    /// releases.
    checkpoints: Vec<u64>,
    /// Payload bytes of the file, recorded with the first reference. The
    /// store's shared-geometry rule pins every reference's declared bytes
    /// across manifests, and recovery compares a declared size against the
    /// file, so the first value is true for every later sole owner.
    bytes: u64,
    /// One charge for the bucket and its array: [`bucket_bytes`] of its
    /// capacity (Gufo #1929). It follows the array's capacity, so the array
    /// grows only after its charge does and the charge shrinks only after
    /// the array frees.
    metadata: ResourceCharge,
}

impl Bucket {
    /// The position of `id` in the sorted references, or where it goes.
    fn find(&self, id: u64) -> std::result::Result<usize, usize> {
        self.checkpoints.binary_search(&id)
    }
}

pub struct DiskCatalog {
    ledger: ResourceLedger,
    store: Arc<DiskStore>,
    reverse: ReverseIndex,
    tries: CatalogTries,
    /// Recovered tokens awaiting their records while the catalog loads.
    pending: Pending,
    records: BTreeMap<u64, Record>,
    lru: BTreeMap<(u64, u64), u64>,
    clock: u64,
    /// Unique payload bytes tracked so far: the reuse clock.
    admitted_bytes: u64,
    turnover_bytes: u64,
    /// Records count their fixed terms; buckets and references are counted
    /// only where `add_dependency` and `remove_dependency` charge and
    /// release them, and the tries count their own.
    metadata_bytes: usize,
    metadata_allowance: usize,
    /// `None` reads the system clock.
    wall_clock: Option<DiskWallClock>,
    _metadata: ResourceCharge,
}

const RECORD_BYTES: usize = size_of::<(u64, Record)>() + size_of::<((u64, u64), u64)>() + 128;
const BUCKET_BYTES: usize = size_of::<(Key, Bucket)>() + 64;
/// One slot of a bucket's array. The bucket's own charge holds every slot,
/// so a reference costs no allocation or charge of its own (Gufo #1929).
const REFERENCE_BYTES: usize = size_of::<u64>();

/// A bucket's charge for an array of `capacity` slots (`BucketBytes`).
const fn bucket_bytes(capacity: usize) -> usize {
    BUCKET_BYTES + capacity * REFERENCE_BYTES
}

/// The capacity a full array of `capacity` slots grows to (`Grown`).
const fn grown(capacity: usize) -> usize {
    if capacity == 0 { 1 } else { capacity * 2 }
}

fn charge(ledger: &ResourceLedger, size: usize) -> Result<ResourceCharge> {
    ledger.reserve(ResourceCategory::Metadata, size)?.convert()
}

/// Admits a full bucket's doubled array, then allocates it (`Grow`), and
/// returns the bytes it added. A failed allocation returns the charge to
/// the array the bucket keeps.
fn grow(bucket: &mut Bucket) -> Result<usize> {
    let references = &mut bucket.checkpoints;
    let capacity = references.capacity();
    let grown = grown(capacity);
    bucket.metadata.resize(bucket_bytes(grown))?;
    if references.try_reserve_exact(grown - references.len()).is_err() {
        bucket.metadata.resize(bucket_bytes(capacity))?;
        return Err(Error::Alloc);
    }
    debug_assert_eq!(references.capacity(), grown);
    Ok((grown - capacity) * REFERENCE_BYTES)
}

/// Moves the references of a bucket that fills less than half its array
/// into one of their own size, then releases the slots it freed (`Shrink`),
/// and returns the bytes released. Removal must not fail: a bucket whose
/// smaller array cannot be allocated keeps its array and its charge.
fn shrink(bucket: &mut Bucket) -> usize {
    let references = &mut bucket.checkpoints;
    let capacity = references.capacity();
    if references.len() * 2 >= capacity {
        return 0;
    }
    let mut fitted = Vec::new();
    if fitted.try_reserve_exact(references.len()).is_err() {
        return 0;
    }
    fitted.extend_from_slice(references);
    *references = fitted;
    // Shrinking a converted metadata charge cannot fail.
    let _ = bucket.metadata.resize(bucket_bytes(references.capacity()));
    (capacity - references.capacity()) * REFERENCE_BYTES
}

impl DiskCatalog {
    /// Retirements one publication may spend on the metadata allowance. A
    /// pass ranks every record pairwise under the serving lock, so it ranks
    /// once and retires along that order down to an eighth of the allowance
    /// below it; later publications then fit without ranking. More than one
    /// also keeps a growing conversation converging: its new leaf outweighs
    /// the prefix retired.
    pub const METADATA_EVICTIONS: usize = 16;

    /// Tracks every durable entry the store discovered at startup with its
    /// recorded use history. A reuse counts as recent for `turnover_bytes`
    /// of admitted unique payload (C++ default: `u64::MAX`). Tracked
    /// metadata is held to `metadata_allowance_bytes` (C++ default:
    /// `usize::MAX`, no allowance; see [`disk_metadata_allowance`]); recovery
    /// tracks every entry regardless, [`Self::fit_metadata`] then fits them.
    pub fn new(
        ledger: &ResourceLedger,
        store: Arc<DiskStore>,
        index: &mut PrefixIndex,
        turnover_bytes: u64,
        metadata_allowance_bytes: usize,
    ) -> Result<Self> {
        Self::open(ledger, store, index, turnover_bytes, metadata_allowance_bytes, None, None)
    }

    /// As [`Self::new`], taking the tries `recovered` filled while the
    /// store opened instead of the store's tokens (Gufo #1476).
    pub fn with_recovered_tokens(
        ledger: &ResourceLedger,
        store: Arc<DiskStore>,
        index: &mut PrefixIndex,
        turnover_bytes: u64,
        metadata_allowance_bytes: usize,
        recovered: &mut DiskCatalogTokens,
    ) -> Result<Self> {
        Self::open(
            ledger,
            store,
            index,
            turnover_bytes,
            metadata_allowance_bytes,
            Some(recovered),
            None,
        )
    }

    /// As [`Self::new`], or [`Self::with_recovered_tokens`] when
    /// `recovered` is given, stamping each record's last store or restore
    /// with `wall_clock` in place of the system clock when one is given.
    pub fn open(
        ledger: &ResourceLedger,
        store: Arc<DiskStore>,
        index: &mut PrefixIndex,
        turnover_bytes: u64,
        metadata_allowance_bytes: usize,
        recovered: Option<&mut DiskCatalogTokens>,
        wall_clock: Option<DiskWallClock>,
    ) -> Result<Self> {
        let metadata = charge(ledger, size_of::<Self>())?;
        let mut catalog = Self {
            ledger: ledger.clone(),
            store,
            reverse: ReverseIndex::default(),
            tries: CatalogTries::new(ledger),
            pending: Pending::new(),
            records: BTreeMap::new(),
            lru: BTreeMap::new(),
            clock: 0,
            admitted_bytes: 0,
            turnover_bytes,
            metadata_bytes: 0,
            metadata_allowance: metadata_allowance_bytes,
            wall_clock,
            _metadata: metadata,
        };
        if let Some(recovered) = recovered {
            let ledger = recovered.tries.ledger.clone();
            catalog.tries = std::mem::replace(&mut recovered.tries, CatalogTries::new(&ledger));
            catalog.pending = std::mem::take(&mut recovered.pending);
        }
        let discovered: Vec<CheckpointId> = catalog
            .store
            .entries()
            .iter()
            .filter(|entry| entry.durable())
            .map(|entry| entry.manifest().checkpoint)
            .collect();
        for id in discovered {
            catalog.track_at(id, index, true, &mut |_| Ok(()))?;
        }
        catalog.release_pending();
        Ok(catalog)
    }

    /// Recovered tokens no record took: entries recovery rejected.
    fn release_pending(&mut self) {
        while let Some((_, pending)) = self.pending.pop_first() {
            self.tries.release(&pending.digest, pending.node);
        }
    }

    /// `metadata_bytes` and the tries' own.
    fn metadata(&self) -> usize {
        self.metadata_bytes + self.tries.bytes
    }

    /// `a`'s tokens are a strict prefix of `b`'s in the same digest, and
    /// they share their input or their lineage. A record's tokens end
    /// exactly at its node, so the prefix is the node's ancestry; separate
    /// digests are separate trees, whose numbering never nests. Valid after
    /// [`CatalogTries::number`].
    fn below(&self, a: &Record, b: &Record) -> bool {
        let (Some(x), Some(y)) = (a.node, b.node) else {
            return false;
        };
        if a.tokens >= b.tokens || !self.tries.ancestor(x, y) {
            return false;
        }
        let (x, y) = (a.description.manifest(), b.description.manifest());
        x.input == y.input || x.lineage == y.lineage
    }

    /// Persists dirty advisory use history; may do filesystem I/O. For
    /// quiescent maintenance and shutdown: `track` and `touch` only update
    /// the history in memory. Waits for startup orphan reclamation first.
    /// Returns how many dirty records could not be flushed (Gufo #1549).
    pub fn flush_uses(&mut self) -> usize {
        // Advisory use history must not fail serving or teardown if startup
        // orphan reclamation failed.
        let _ = self.store.wait_for_reclamation();
        let admitted_bytes = self.admitted_bytes;
        let mut skipped = 0;
        for record in self.records.values_mut() {
            if !record.use_dirty {
                continue;
            }
            if record.description.try_record_use(&DiskUseHistory {
                last_used: record.used,
                admitted_bytes,
                reused_at: record.reused_at,
                used_at_seconds: record.used_at,
            }) {
                record.use_dirty = false;
            } else {
                skipped += 1;
            }
        }
        skipped
    }

    /// Payload bytes only `manifest` references among the tracked records,
    /// recomputed in full. Ranking reads the cached `Record::unique_bytes`;
    /// [`Self::records_for_testing`] asserts the two agree.
    #[cfg(feature = "testing")]
    fn unique_bytes(&self, manifest: &DiskManifest) -> u64 {
        let mut bytes = 0;
        for component in &manifest.components {
            let payloads = component.chunks.iter().map(|p| (false, p)).chain(
                [&component.tail, &component.private_state]
                    .into_iter()
                    .flatten()
                    .map(|p| (true, p)),
            );
            for (private, payload) in payloads {
                if self
                    .reverse
                    .get(&ReverseKey((private, payload.file)))
                    .is_some_and(|bucket| bucket.checkpoints.len() == 1)
                {
                    bytes += payload.bytes;
                }
            }
        }
        bytes
    }

    /// A publication extending a restored checkpoint continues the
    /// conversation that restore resumed (Gufo #1599, #1605): a disk restore
    /// starts a new execution, so its frontier is never read before the
    /// conversation's next turn, while the restore point is. Without this,
    /// the conversation's newest checkpoint ranks as an unreused
    /// conversation and leaves before the covered restore point, and the
    /// next turn falls back to it. Record `id` takes the reuse of its
    /// nearest tracked prefix, which expires when that restore's does. A
    /// record published before the restore takes nothing: `touch` does not
    /// reach descendants, so a client that resumed at a prefix keeps no leaf
    /// it did not match. A prefix another conversation continues lends
    /// nothing: its restore may have resumed any branch, and a shared system
    /// prompt would otherwise lend every one-shot request the reuse of
    /// resumed conversations. Generated frontiers leaving the record's path
    /// are turns the client dropped, not other conversations.
    fn lend_reuse(&mut self, id: u64) {
        let trie = &self.tries.trie;
        let Some(record) = self.records.get(&id) else {
            return;
        };
        let Some(own) = record.node else {
            return;
        };
        let manifest = record.description.manifest();
        let mut nearest = trie.node(own).parent;
        while let Some(prefix) = nearest {
            if trie.node(prefix).records.is_empty() {
                nearest = trie.node(prefix).parent;
                continue;
            }
            // The nodes strictly between the record's node and the prefix.
            let on_path = |at: NodeId| {
                let mut path = trie.node(own).parent;
                while let Some(node) = path.filter(|&node| node != prefix) {
                    if node == at {
                        return true;
                    }
                    path = trie.node(node).parent;
                }
                false
            };
            for (&other_id, other) in &self.records {
                if other_id == id
                    || other.invalid
                    || other.description.manifest().purpose == CheckpointPurpose::Generated
                {
                    continue;
                }
                let Some(start) = other.node.filter(|&node| node != prefix) else {
                    continue;
                };
                // Walk up from the other record. Reaching the record's node
                // first means it extends the record; reaching the prefix, or
                // a node between the two, below its own node means it left
                // the record's path there. Never reaching the prefix means
                // it is not below it.
                let mut up = Some(start);
                while let Some(at) = up {
                    if at == own {
                        break;
                    }
                    if at == prefix || on_path(at) {
                        if at != start {
                            return;
                        }
                        break;
                    }
                    up = trie.node(at).parent;
                }
            }
            let mut reused_at = record.reused_at;
            let mut lent = false;
            for peer in self.records.values() {
                if peer.node != Some(prefix) || peer.invalid {
                    continue;
                }
                let Some(at) = peer.reused_at else {
                    continue;
                };
                let restored = peer.description.manifest();
                if (restored.input == manifest.input || restored.lineage == manifest.lineage)
                    && reused_at.is_none_or(|reused| reused < at)
                {
                    reused_at = Some(at);
                    lent = true;
                }
            }
            if lent && let Some(record) = self.records.get_mut(&id) {
                record.reused_at = reused_at;
                record.lent = true;
            }
            return;
        }
    }

    fn order(&self, record: &Record) -> Result<[u64; 5]> {
        let manifest = record.description.manifest();
        let fresh =
            |at: Option<u64>| at.is_some_and(|at| self.admitted_bytes - at < self.turnover_bytes);
        let mut recency = record.used;
        let mut reused = fresh(record.reused_at);
        let (mut covered, mut rooted) = (false, false);
        let mut fork = manifest.purpose == CheckpointPurpose::Learned;
        let mut next = None;
        let mut newer = 0;
        for peer in self.records.values() {
            if peer.invalid {
                continue;
            }
            let peer_manifest = peer.description.manifest();
            if self.below(peer, record) {
                rooted = true;
                // Every checkpoint on this record's branch is also on its
                // prefix's branch. Equal counts mean no other branch shares
                // the prefix, so it belongs to this conversation, and the
                // record takes its admission: a prefix published after its
                // leaf (spacing and write order decide that) then cannot
                // outlive the leaf, and the role order below retires the
                // covered prefix first. A restore lends nothing: a client
                // that resumed at the prefix did not match the leaf. Shared
                // prefixes and learned branch points lend nothing either, so
                // one conversation never keeps another's leaves.
                if peer_manifest.purpose != CheckpointPurpose::Learned
                    && peer.branch == record.branch
                {
                    recency = recency.max(peer.published);
                }
            }
            if !self.below(record, peer) {
                continue;
            }
            covered = true;
            recency = recency.max(peer.used);
            reused |= fresh(peer.reused_at);
            let (Some(node), Some(peer_node)) = (record.node, peer.node) else {
                return Err(Error::Logic("disk catalog record without a trie node"));
            };
            let token = self.tries.next_token(node, peer_node)?;
            fork |= next.is_some_and(|next| next != token);
            next = Some(token);
            newer += usize::from(
                peer_manifest.lineage == manifest.lineage
                    && peer_manifest.purpose == CheckpointPurpose::Generated,
            );
        }
        let superseded = manifest.purpose == CheckpointPurpose::Generated && !fork && newer >= 3;
        let shared = fork || (covered && !rooted);
        // Superseded intermediates leave before any conversation's last
        // frontier. Within a conversation its leaves stay, then learned or
        // shared forks. When recency and role tie, the retirement that frees
        // more unique payload goes first; shared chunks never count twice.
        Ok([
            if superseded {
                0
            } else if reused {
                2
            } else {
                1
            },
            if superseded { 0 } else { recency },
            if shared {
                2
            } else if covered {
                0
            } else {
                1
            },
            u64::MAX - record.unique_bytes,
            manifest.checkpoint.0,
        ])
    }

    /// The wall clock in seconds since the Unix epoch.
    fn now(&self) -> i64 {
        let now = self.wall_clock.as_ref().map_or_else(SystemTime::now, |clock| clock());
        match now.duration_since(UNIX_EPOCH) {
            Ok(since) => i64::try_from(since.as_secs()).unwrap_or(i64::MAX),
            Err(before) => i64::try_from(before.duration().as_secs()).map_or(i64::MIN, |s| -s),
        }
    }

    fn tick(&mut self) -> Result<u64> {
        if self.clock == u64::MAX {
            return Err(Error::Overflow("disk LRU clock exhausted"));
        }
        self.clock += 1;
        Ok(self.clock)
    }

    /// A new reference moves the file's unique bytes with the bucket's
    /// ownership: alone, the referencing record gains them; joining a sole
    /// owner takes them from it. The score feeds the eviction order, which
    /// otherwise re-derives the unique bytes of every record on every
    /// ranking (Gufo #1576).
    fn add_dependency(&mut self, key: Key, id: u64, payload_bytes: u64) -> Result<()> {
        let key = ReverseKey(key);
        if !self.reverse.contains_key(&key) {
            // A new bucket is admitted with the slot of its first reference.
            let metadata = charge(&self.ledger, bucket_bytes(1))?;
            let mut checkpoints = Vec::new();
            checkpoints.try_reserve_exact(1).map_err(|_| Error::Alloc)?;
            debug_assert_eq!(checkpoints.capacity(), 1);
            self.reverse.insert(key, Bucket { checkpoints, bytes: 0, metadata });
            self.metadata_bytes += bucket_bytes(1);
        }
        let bucket = self.reverse.get_mut(&key).ok_or(Error::Logic("dependency bucket"))?;
        let Err(at) = bucket.find(id) else {
            return Ok(());
        };
        // Admission stays per reference: a reference that finds its bucket
        // full grows it, and a failure leaves the references before it
        // admitted for the caller's erase to release. Within the capacity
        // the insertion neither allocates nor fails.
        if bucket.checkpoints.len() == bucket.checkpoints.capacity() {
            self.metadata_bytes += grow(bucket)?;
        }
        bucket.checkpoints.insert(at, id);
        match bucket.checkpoints.len() {
            1 => {
                bucket.bytes = payload_bytes;
                if let Some(record) = self.records.get_mut(&id) {
                    record.unique_bytes += payload_bytes;
                }
            }
            2 => {
                let first = bucket.checkpoints[0];
                let other = if first == id { bucket.checkpoints[1] } else { first };
                if let Some(record) = self.records.get_mut(&other) {
                    record.unique_bytes -= bucket.bytes;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// The reverse of [`Self::add_dependency`]: the departing sole owner
    /// loses the file's bytes, and the one owner left gains them. `erase`
    /// removes the record before its references, so a departing record is
    /// no longer there to update.
    fn remove_dependency(&mut self, key: Key, id: u64) {
        let key = ReverseKey(key);
        let Some(bucket) = self.reverse.get_mut(&key) else {
            return;
        };
        if let Ok(at) = bucket.find(id) {
            let was = bucket.checkpoints.len();
            bucket.checkpoints.remove(at);
            let owner = match was {
                1 => Some(id),
                2 => bucket.checkpoints.first().copied(),
                _ => None,
            };
            if let Some(record) = owner.and_then(|owner| self.records.get_mut(&owner)) {
                if was == 1 {
                    record.unique_bytes -= bucket.bytes;
                } else {
                    record.unique_bytes += bucket.bytes;
                }
            }
        }
        if bucket.checkpoints.is_empty() {
            self.metadata_bytes -= bucket_bytes(bucket.checkpoints.capacity());
            // The removed bucket frees its array before the charge releases.
            self.reverse.remove(&key);
        } else {
            self.metadata_bytes -= shrink(bucket);
        }
    }

    fn erase(&mut self, id: u64) {
        let Some(record) = self.records.remove(&id) else {
            return;
        };
        let _ = dependencies(record.description.manifest(), |private, file, _| {
            self.remove_dependency((private, file), id);
            Ok(())
        });
        self.lru.remove(&(record.used, id));
        self.metadata_bytes -= record.footprint;
        if let Some(node) = record.node {
            self.tries.release(&record.description.manifest().compatibility, node);
        }
    }

    /// What tracking this publication with these tokens adds to
    /// [`Self::metadata_bytes`]. Retirements in the same pass can prune trie
    /// nodes counted as shared, so the record can add up to its own token
    /// bytes more; the pass's slack absorbs that.
    fn incoming(&self, description: &DiskDescription, tokens: &[Token]) -> Result<usize> {
        let manifest = description.manifest();
        let mut bytes = store_bytes(manifest) + RECORD_BYTES;
        let _ = dependencies(manifest, |private, file, _| {
            match self.reverse.get(&ReverseKey((private, file))) {
                None => bytes += bucket_bytes(1),
                // A full bucket grows for the new reference.
                Some(bucket) => {
                    let capacity = bucket.checkpoints.capacity();
                    if bucket.checkpoints.len() == capacity {
                        bytes += (grown(capacity) - capacity) * REFERENCE_BYTES;
                    }
                }
            }
            Ok(())
        });
        Ok(bytes + self.tries.preview(&manifest.compatibility, tokens)?)
    }

    /// Tracks a successful new publication before lookup exposes it. When
    /// tracking it would exceed the metadata allowance, first retires up to
    /// [`Self::METADATA_EVICTIONS`] other entries until it fits with an
    /// eighth of the allowance to spare; `retired` sees each. The checkpoint
    /// being tracked is never a candidate. A failed retirement ends the
    /// pass, never the tracking; the next publication retries.
    pub fn track(
        &mut self,
        id: CheckpointId,
        index: &mut PrefixIndex,
        retired: &mut DiskEvictionVisitor<'_>,
    ) -> Result<()> {
        self.track_at(id, index, false, retired)
    }

    fn track_at(
        &mut self,
        id: CheckpointId,
        index: &mut PrefixIndex,
        loading: bool,
        retired: &mut DiskEvictionVisitor<'_>,
    ) -> Result<()> {
        let description = self
            .store
            .describe(id)?
            .ok_or(Error::InvalidArgument("cannot track missing disk checkpoint"))?;
        if let Some(existing) = self.records.get(&id.0) {
            if existing.description.epoch() == description.epoch() {
                return Ok(());
            }
            let corrupt = existing.invalid || existing.description.quarantined();
            let old = existing.description.clone();
            index.remove_durable(&old, corrupt);
            self.erase(id.0);
        }
        // The tokens come from the store, or from recovery's hand-off into
        // the tries. Check before the pass retires anything: released
        // tokens must fail loudly, never track an empty path.
        let digest = description.manifest().compatibility;
        let recovered = if loading { self.pending.get(&description.epoch()) } else { None };
        if let Some(pending) = recovered
            && (pending.digest != digest
                || pending.checkpoint != id.0
                || pending.tokens as u64 != description.token_count())
        {
            return Err(Error::Logic("recovered disk tokens of another checkpoint"));
        }
        let recovered = recovered.is_some();
        let tokens = if recovered {
            DiskTokens::default()
        } else {
            let tokens = description.tokens();
            if tokens.len() as u64 != description.token_count() {
                return Err(Error::Logic("disk checkpoint tokens released before tracking"));
            }
            tokens
        };
        // Makes room before admitting: the new record is not yet a
        // candidate, and its own reservations below then meet a ledger with
        // the room freed. The allowance is advisory; tracking the
        // publication is not, so a failed pass is ignored.
        if !loading && let Ok(incoming) = self.incoming(&description, &tokens) {
            let _ = self.fit(incoming, Self::METADATA_EVICTIONS, index, retired);
        }
        let history = if loading { self.store.use_history(id) } else { DiskUseHistory::default() };
        let used = if loading { history.last_used } else { self.tick()? };
        self.admitted_bytes = self.admitted_bytes.max(history.admitted_bytes);
        self.clock = self.clock.max(used);
        // A record without a readable stamp counts from now: never older
        // than it can show.
        let used_at = if loading && history.used_at_seconds != 0 {
            history.used_at_seconds
        } else {
            self.now()
        };
        let metadata = charge(&self.ledger, RECORD_BYTES)?;
        let held = description.clone();
        let manifest = held.manifest();
        let footprint = store_bytes(manifest) + RECORD_BYTES;
        self.records.insert(
            id.0,
            Record {
                description,
                used,
                reused_at: history.reused_at,
                invalid: false,
                use_dirty: false,
                eviction_order: [0; 5],
                branch: 0,
                published: used,
                footprint,
                unique_bytes: 0,
                node: None,
                tokens: held.token_count(),
                lent: false,
                used_at,
                _metadata: metadata,
            },
        );
        self.metadata_bytes += footprint;
        self.lru.insert((used, id.0), id.0);
        let placed = if recovered {
            // The record takes over the count recovery placed.
            self.pending
                .remove(&held.epoch())
                .map(|pending| pending.node)
                .ok_or(Error::Logic("recovered disk tokens vanished"))
        } else {
            self.tries.place(&digest, &tokens)
        };
        let added = placed
            .map(|node| {
                if let Some(record) = self.records.get_mut(&id.0) {
                    record.node = Some(node);
                }
            })
            .and_then(|()| {
                dependencies(manifest, |private, file, bytes| {
                    self.add_dependency((private, file), id.0, bytes)
                })
            })
            .and_then(|()| {
                if loading {
                    return Ok(());
                }
                let bytes = self.records.get(&id.0).map_or(0, |record| record.unique_bytes);
                self.admitted_bytes = self
                    .admitted_bytes
                    .checked_add(bytes)
                    .ok_or(Error::Overflow("disk admission clock exhausted"))?;
                self.lend_reuse(id.0);
                // Every surviving record carries the newest byte clock at flush;
                // otherwise retiring the newest admission could revive old reuse
                // on a clean restart.
                for record in self.records.values_mut() {
                    record.use_dirty = true;
                }
                Ok(())
            });
        if let Err(error) = added {
            self.erase(id.0);
            return Err(error);
        }
        Ok(())
    }

    /// The tracked, valid and pinnable description of `id`.
    pub fn find(&self, id: CheckpointId) -> Option<Arc<DiskDescription>> {
        let record = self.records.get(&id.0)?;
        if record.invalid || !record.description.pin().is_ok_and(|pin| pin.is_active()) {
            return None;
        }
        Some(record.description.clone())
    }

    /// True when the tracked publication `id` at `epoch` is a prefix of
    /// `tokens`, equal included. False when untracked, re-published or
    /// longer. Compares the trie path without allocating.
    pub fn is_prefix_of(&self, id: CheckpointId, epoch: u64, tokens: &[Token]) -> Result<bool> {
        let Some(record) = self.records.get(&id.0) else {
            return Ok(false);
        };
        let Some(node) = record.node.filter(|_| record.description.epoch() == epoch) else {
            return Ok(false);
        };
        self.tries.trie.path_is_prefix(node, record.tokens as usize, tokens)
    }

    /// Rebuilds a tracked checkpoint's tokens from its trie path into one
    /// charged buffer, valid only during `visit`. False, without calling
    /// `visit`, when the checkpoint is not tracked.
    pub fn visit_tokens(&self, id: CheckpointId, visit: &mut dyn FnMut(&[Token])) -> Result<bool> {
        let Some((node, count)) =
            self.records.get(&id.0).and_then(|record| Some((record.node?, record.tokens as usize)))
        else {
            return Ok(false);
        };
        // The buffer frees before its charge.
        let mut _charge = ResourceCharge::default();
        let mut tokens = Vec::new();
        if count != 0 {
            let bytes = count
                .checked_mul(size_of::<Token>())
                .ok_or(Error::Overflow("disk checkpoint token buffer overflow"))?;
            let mut admission = self.ledger.reserve(ResourceCategory::Metadata, bytes)?;
            tokens.resize(count, 0);
            _charge = admission.convert()?;
        }
        self.tries.trie.copy_path(node, &mut tokens)?;
        visit(&tokens);
        Ok(true)
    }

    pub fn touch(&mut self, id: CheckpointId) -> Result<()> {
        let Some(record) = self.records.get(&id.0) else {
            return Ok(());
        };
        if record.invalid {
            return Ok(());
        }
        let old = record.used;
        let used = self.tick()?;
        self.lru.remove(&(old, id.0));
        self.lru.insert((used, id.0), id.0);
        let admitted_bytes = self.admitted_bytes;
        let now = self.now();
        if let Some(record) = self.records.get_mut(&id.0) {
            record.used = used;
            record.used_at = now;
            record.reused_at = Some(admitted_bytes);
            record.lent = false;
            record.use_dirty = true;
        }
        Ok(())
    }

    /// Evicts an unpinned entry, superseded history before conversation
    /// frontiers. Waits once for startup orphan reclamation when it holds
    /// the store, then a still-busy store ends the attempt at once. Callers
    /// must not hold a lock a publisher's staging access or model-idle
    /// callback takes. The wait swallows a reclamation failure, which then
    /// counts as reported ([`DiskStore::reclaim_orphans`]); callers that log
    /// it wait first. Capacity is credited only after the store's durable
    /// retirement succeeds. With `incoming`, never-read non-superseded
    /// ancestors of it published within the last tick are skipped, so
    /// admission does not evict a checkpoint for a write that extends it
    /// (Gufo #1549); a reuse lent by a restored prefix is not a read (Gufo
    /// #1605). Returns the retired entry, or `None` when nothing was
    /// retired.
    pub fn evict_one(
        &mut self,
        index: &mut PrefixIndex,
        incoming: Option<&DiskManifest>,
    ) -> Result<Option<DiskEviction>> {
        self.rank(index)?;
        self.retire_ranked(index, incoming)
    }

    /// The store's retirement of `description`, after one wait for startup
    /// orphan reclamation when it holds the store (Gufo #1549).
    fn try_retire_waiting(&self, description: &DiskDescription) -> Result<DiskRetireResult> {
        let checkpoint = description.manifest().checkpoint;
        let result = self.store.try_retire(checkpoint, description.epoch())?;
        if result != DiskRetireResult::Busy {
            return Ok(result);
        }
        let _ = self.store.wait_for_reclamation();
        self.store.try_retire(checkpoint, description.epoch())
    }

    /// Ranks every record into its prepaid `eviction_order`.
    fn rank(&mut self, index: &mut PrefixIndex) -> Result<()> {
        self.reconcile(index);
        self.tries.number();
        // Counts each valid pair once: prefix and descendant, or the same
        // tokens in the same digest, which end at the same node.
        let mut branches = vec![0usize; self.records.len()];
        for (i, record) in self.records.values().enumerate() {
            if record.invalid {
                continue;
            }
            for (j, peer) in self.records.values().take(i).enumerate() {
                if peer.invalid {
                    continue;
                }
                let same_branch = match record.tokens.cmp(&peer.tokens) {
                    std::cmp::Ordering::Equal => record.node.is_some() && peer.node == record.node,
                    std::cmp::Ordering::Less => self.below(record, peer),
                    std::cmp::Ordering::Greater => self.below(peer, record),
                };
                if same_branch {
                    branches[i] += 1;
                    branches[j] += 1;
                }
            }
        }
        for (record, branch) in self.records.values_mut().zip(branches) {
            record.branch = branch;
        }
        let mut orders = Vec::with_capacity(self.records.len());
        for (&id, record) in &self.records {
            orders.push((id, self.order(record)?));
        }
        for (id, order) in orders {
            if let Some(record) = self.records.get_mut(&id) {
                record.eviction_order = order;
            }
        }
        Ok(())
    }

    /// Retires the best ranked untried record. Later calls continue along
    /// the same ranking, which retirements leave slightly stale.
    fn retire_ranked(
        &mut self,
        index: &mut PrefixIndex,
        incoming: Option<&DiskManifest>,
    ) -> Result<Option<DiskEviction>> {
        loop {
            let Some(id) = self
                .records
                .iter()
                .filter(|(_, record)| record.eviction_order[0] != u64::MAX)
                .min_by_key(|(_, record)| record.eviction_order)
                .map(|(&id, _)| id)
            else {
                return Ok(None);
            };
            let Some(record) = self.records.get_mut(&id) else {
                return Ok(None);
            };
            let tier = record.eviction_order[0];
            // Marks a reader-pinned or protected candidate as tried.
            record.eviction_order = [u64::MAX; 5];
            let description = record.description.clone();
            let protected = (!record.invalid
                && (record.reused_at.is_none() || record.lent)
                && tier != 0
                && self.clock.wrapping_sub(record.published) <= 1)
                .then_some((record.tokens, record.node));
            if let Some(incoming) = incoming
                && let Some((tokens, Some(node))) = protected
                && description.manifest().compatibility == incoming.compatibility
                && tokens <= incoming.tokens.len() as u64
                && self.tries.trie.path_is_prefix(node, tokens as usize, &incoming.tokens)?
            {
                continue;
            }
            let result = self.try_retire_waiting(&description)?;
            match result {
                DiskRetireResult::Busy => return Ok(None),
                DiskRetireResult::Pinned => continue,
                DiskRetireResult::Retired | DiskRetireResult::Missing => {
                    index.remove_durable(&description, false);
                    self.erase(id);
                    if result == DiskRetireResult::Retired {
                        return Ok(Some(DiskEviction {
                            description,
                            superseded: tier == 0,
                            reused: tier == 2,
                        }));
                    }
                }
            }
        }
    }

    /// Reverse dependency quarantine, immediate and without waiting for the
    /// store's I/O lock. Quarantined manifests retire at a later idle
    /// boundary, after reader pins settle.
    pub fn invalidate(&mut self, private_file: bool, file: DiskFileId, index: &mut PrefixIndex) {
        self.store.invalidate_dependency(private_file, file);
        let Some(bucket) = self.reverse.get(&ReverseKey((private_file, file))) else {
            return;
        };
        let ids = bucket.checkpoints.clone();
        for id in ids {
            let Some(record) = self.records.get_mut(&id) else {
                continue;
            };
            record.invalid = true;
            let description = record.description.clone();
            self.store.invalidate(description.manifest().checkpoint, description.epoch());
            index.remove_durable(&description, true);
        }
    }

    /// Reconciles quarantine a worker discovered, at a serialized caller
    /// boundary. Lookup already rejects quarantined descriptions.
    pub fn reconcile(&mut self, index: &mut PrefixIndex) {
        for record in self.records.values_mut() {
            if !record.invalid && record.description.quarantined() {
                record.invalid = true;
                index.remove_durable(&record.description, true);
            }
        }
    }

    /// Retires quarantined entries whose readers have settled; returns how
    /// many retired.
    pub fn reclaim_invalid(&mut self, index: &mut PrefixIndex) -> Result<usize> {
        self.reconcile(index);
        let mut retired = 0;
        let invalid: Vec<u64> =
            self.records.iter().filter(|(_, record)| record.invalid).map(|(&id, _)| id).collect();
        for id in invalid {
            let Some(record) = self.records.get(&id) else {
                continue;
            };
            let description = record.description.clone();
            let result = self.try_retire_waiting(&description)?;
            match result {
                DiskRetireResult::Busy => break,
                DiskRetireResult::Pinned => continue,
                DiskRetireResult::Retired | DiskRetireResult::Missing => {
                    retired += usize::from(result == DiskRetireResult::Retired);
                    self.erase(id);
                }
            }
        }
        Ok(retired)
    }

    /// Retires every unpinned checkpoint whose last store or restore is
    /// more than `max_age` before the wall clock; `retired` sees each.
    /// Pinned ones stay for a later call; a busy store ends the pass after
    /// one wait for reclamation. Returns the number retired. Same caller
    /// rules as [`Self::evict_one`] (`RetireUnusedFor`, Gufo #2061).
    pub fn retire_unused_for(
        &mut self,
        max_age: Duration,
        index: &mut PrefixIndex,
        retired: &mut DiskEvictionVisitor<'_>,
    ) -> Result<usize> {
        let now = self.now();
        let max_age = i64::try_from(max_age.as_secs()).unwrap_or(i64::MAX);
        if max_age <= 0 || now < max_age {
            return Ok(0);
        }
        let cutoff = now - max_age;
        // Quarantined records leave through `reclaim_invalid`.
        self.reconcile(index);
        let aged: Vec<u64> = self
            .records
            .iter()
            .filter(|(_, record)| !record.invalid && record.used_at < cutoff)
            .map(|(&id, _)| id)
            .collect();
        let mut count = 0;
        let mut waited = false;
        for id in aged {
            let Some(record) = self.records.get(&id) else {
                continue;
            };
            let description = record.description.clone();
            let reused = record.reused_at.is_some();
            let checkpoint = description.manifest().checkpoint;
            let mut result = self.store.try_retire(checkpoint, description.epoch())?;
            if result == DiskRetireResult::Busy && !waited {
                waited = true;
                let _ = self.store.wait_for_reclamation();
                result = self.store.try_retire(checkpoint, description.epoch())?;
            }
            match result {
                DiskRetireResult::Busy => break,
                DiskRetireResult::Pinned => continue,
                DiskRetireResult::Retired | DiskRetireResult::Missing => {
                    index.remove_durable(&description, false);
                    self.erase(id);
                    if result == DiskRetireResult::Retired {
                        count += 1;
                        retired(&DiskEviction { description, superseded: false, reused })?;
                    }
                }
            }
        }
        Ok(count)
    }

    fn fits(&self, incoming: usize) -> bool {
        let used = self.metadata();
        used <= self.metadata_allowance && incoming <= self.metadata_allowance - used
    }

    /// A pass starts when `incoming` does not fit. It ranks once and retires
    /// up to `limit` entries along that order until `incoming` fits an
    /// eighth of the allowance below it, so one ranking serves several later
    /// publications. Returns the number retired.
    fn fit(
        &mut self,
        incoming: usize,
        limit: usize,
        index: &mut PrefixIndex,
        retired: &mut DiskEvictionVisitor<'_>,
    ) -> Result<usize> {
        if limit == 0 || self.fits(incoming) {
            return Ok(0);
        }
        let target = incoming.saturating_add(self.metadata_allowance / 8);
        self.rank(index)?;
        let mut count = 0;
        while count < limit && !self.fits(target) {
            let Some(eviction) = self.retire_ranked(index, None)? else {
                break;
            };
            count += 1;
            retired(&eviction)?;
        }
        Ok(count)
    }

    /// When [`Self::metadata_bytes`] exceeds the allowance, retires entries
    /// in [`Self::evict_one`]'s order until it fits with an eighth of the
    /// allowance to spare or nothing more retires; `retired` sees each.
    /// Returns the number retired.
    pub fn fit_metadata(
        &mut self,
        index: &mut PrefixIndex,
        retired: &mut DiskEvictionVisitor<'_>,
    ) -> Result<usize> {
        let mut count = 0;
        // Each pass ranks once; a later pass reranks what pins and stale
        // ranks left until nothing more retires.
        loop {
            let pass = self.fit(0, usize::MAX, index, retired)?;
            if pass == 0 {
                return Ok(count);
            }
            count += pass;
        }
    }

    /// RAM held for tracked checkpoints: the store's decoded manifests and
    /// pins, catalog records, their descriptions and dependency maps, and
    /// the catalog's token tries. A `Manifest` store's manifests also count
    /// their tokens; tokens a `Separate` store holds until
    /// [`DiskStore::release_tokens`] do not count. It excludes the store's
    /// entry slots (a high-water vector), its verified-file cache, index
    /// records and nodes, and transient persistence. A session's description
    /// can hold a retired manifest's charge until the session publishes
    /// again.
    pub fn metadata_bytes(&self) -> usize {
        self.metadata()
    }

    pub fn metadata_allowance(&self) -> usize {
        self.metadata_allowance
    }

    pub fn size(&self) -> usize {
        self.records.len()
    }

    /// Ranks every record as [`Self::evict_one`] does and returns them in
    /// checkpoint order. Like `evict_one` it reconciles first: records the
    /// store quarantined become invalid and leave the index. It also
    /// replaces the ranking a retirement pass walks, which clears the marks
    /// of candidates that pass tried.
    #[cfg(feature = "testing")]
    pub fn rank_for_testing(
        &mut self,
        index: &mut PrefixIndex,
    ) -> Result<Vec<DiskCatalogRankForTesting>> {
        self.rank(index)?;
        Ok(self.records_for_testing())
    }

    /// The same records without ranking or reconciling: branch and order
    /// are what the last ranking left, and invalid holds only what the
    /// catalog has already seen.
    #[cfg(feature = "testing")]
    pub fn records_for_testing(&self) -> Vec<DiskCatalogRankForTesting> {
        // Each bucket's charge holds its array's capacity, and the ids are
        // sorted for the binary search. The catalog counts exactly what its
        // buckets and records charge.
        let mut counted = self.tries.bytes;
        for bucket in self.reverse.values() {
            let charged = bucket.metadata.info().expect("bucket charge");
            assert!(
                !bucket.checkpoints.is_empty()
                    && charged.category == ResourceCategory::Metadata
                    && !charged.reserved
                    && charged.bytes == bucket_bytes(bucket.checkpoints.capacity())
                    && bucket.checkpoints.windows(2).all(|pair| pair[0] < pair[1]),
                "catalog bucket diverged from its references"
            );
            counted += charged.bytes;
        }
        counted += self.records.values().map(|record| record.footprint).sum::<usize>();
        assert_eq!(counted, self.metadata(), "catalog metadata diverged from its charges");
        self.records
            .iter()
            .map(|(&id, record)| {
                // The cached score equals the full recomputation.
                let recomputed = self.unique_bytes(record.description.manifest());
                assert_eq!(
                    record.unique_bytes, recomputed,
                    "cached unique bytes diverged from recomputation"
                );
                DiskCatalogRankForTesting {
                    id,
                    used: record.used,
                    published: record.published,
                    reused_at: record.reused_at,
                    invalid: record.invalid,
                    branch: record.branch,
                    order: record.eviction_order,
                    unique_bytes: recomputed,
                }
            })
            .collect()
    }

    #[cfg(feature = "testing")]
    pub fn admitted_bytes_for_testing(&self) -> u64 {
        self.admitted_bytes
    }
}

impl Drop for DiskCatalog {
    fn drop(&mut self) {
        self.flush_uses();
    }
}
