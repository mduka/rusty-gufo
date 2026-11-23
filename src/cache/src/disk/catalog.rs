//! One lineage-aware catalog per disk store
//! (`src/cache/disk_catalog.{hpp,cpp}`), including identities not currently
//! loaded.
//!
//! Construct at quiescence after startup discovery; track every successful
//! new publication before exposing it through lookup. Operations are caller
//! serialized and take the [`PrefixIndex`] they update. `touch` records a
//! successful use; startup ties and untouched publications order by
//! checkpoint ID. Eviction takes superseded generated history first, then
//! conversations not reused within one turnover of the disk budget, least
//! recently used first (recency includes descendants and the admission of a
//! prefix no other branch shares), keeping leaves, then shared forks; ties
//! free the most unique payload. Use history persists through the store's
//! advisory records.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::checkpoint::{CheckpointId, CheckpointPurpose};
use crate::error::{Error, Result};
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger};
use crate::prefix_index::PrefixIndex;

use super::{
    DiskDescription, DiskFileId, DiskManifest, DiskRetireResult, DiskStore, DiskUseHistory,
};

type Key = (bool, DiskFileId);

fn dependencies(
    manifest: &DiskManifest,
    mut visit: impl FnMut(bool, DiskFileId) -> Result<()>,
) -> Result<()> {
    for component in &manifest.components {
        for payload in &component.chunks {
            visit(false, payload.file)?;
        }
        for payload in [&component.tail, &component.private_state]
            .into_iter()
            .flatten()
        {
            visit(true, payload.file)?;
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
    /// and checkpoints of the same tokens. `evict_one` counts them before
    /// ranking.
    branch: usize,
    /// Admission tick; startup discovery uses the persisted last use.
    published: u64,
    _metadata: ResourceCharge,
}

/// The entry one [`DiskCatalog::evict_one`] retired, and the eviction class
/// that selected it.
pub struct DiskEviction {
    pub description: Arc<DiskDescription>,
    /// Superseded generated history.
    pub superseded: bool,
    /// Reused within one disk turnover.
    pub reused: bool,
}

/// `a` is a strict prefix of `b` in one conversation.
fn below(a: &DiskManifest, b: &DiskManifest) -> bool {
    a.compatibility == b.compatibility
        && (a.input == b.input || a.lineage == b.lineage)
        && a.tokens.len() < b.tokens.len()
        && b.tokens[..a.tokens.len()] == a.tokens[..]
}

/// `a` and `b` lie on one branch: one is a prefix of the other, or both hold
/// the same tokens.
fn same_branch(a: &DiskManifest, b: &DiskManifest) -> bool {
    match a.tokens.len().cmp(&b.tokens.len()) {
        std::cmp::Ordering::Equal => a.compatibility == b.compatibility && a.tokens == b.tokens,
        std::cmp::Ordering::Less => below(a, b),
        std::cmp::Ordering::Greater => below(b, a),
    }
}

struct Bucket {
    checkpoints: BTreeMap<u64, ResourceCharge>,
    _metadata: ResourceCharge,
}

pub struct DiskCatalog {
    ledger: ResourceLedger,
    store: Arc<DiskStore>,
    records: BTreeMap<u64, Record>,
    lru: BTreeMap<(u64, u64), u64>,
    reverse: BTreeMap<Key, Bucket>,
    clock: u64,
    /// Unique payload bytes tracked so far: the reuse clock.
    admitted_bytes: u64,
    turnover_bytes: u64,
    _metadata: ResourceCharge,
}

fn charge(ledger: &ResourceLedger, size: usize) -> Result<ResourceCharge> {
    ledger.reserve(ResourceCategory::Metadata, size)?.convert()
}

impl DiskCatalog {
    /// Tracks every durable entry the store discovered at startup with its
    /// recorded use history. A reuse counts as recent for `turnover_bytes`
    /// of admitted unique payload (C++ default: `u64::MAX`).
    pub fn new(
        ledger: &ResourceLedger,
        store: Arc<DiskStore>,
        index: &mut PrefixIndex,
        turnover_bytes: u64,
    ) -> Result<Self> {
        let metadata = charge(ledger, std::mem::size_of::<Self>())?;
        let mut catalog = Self {
            ledger: ledger.clone(),
            store,
            records: BTreeMap::new(),
            lru: BTreeMap::new(),
            reverse: BTreeMap::new(),
            clock: 0,
            admitted_bytes: 0,
            turnover_bytes,
            _metadata: metadata,
        };
        let discovered: Vec<CheckpointId> = catalog
            .store
            .entries()
            .iter()
            .filter(|entry| entry.durable())
            .map(|entry| entry.manifest().checkpoint)
            .collect();
        for id in discovered {
            catalog.track_at(id, index, true)?;
        }
        Ok(catalog)
    }

    /// Persists dirty advisory use history; may do filesystem I/O. For
    /// quiescent maintenance and shutdown: `track` and `touch` only update
    /// the history in memory.
    pub fn flush_uses(&mut self) {
        let admitted_bytes = self.admitted_bytes;
        for (&id, record) in &mut self.records {
            if record.use_dirty
                && self.store.try_record_use_history(
                    CheckpointId(id),
                    &DiskUseHistory {
                        last_used: record.used,
                        admitted_bytes,
                        reused_at: record.reused_at,
                    },
                )
            {
                record.use_dirty = false;
            }
        }
    }

    /// Payload bytes only `manifest` references among the tracked records.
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
                    .get(&(private, payload.file))
                    .is_some_and(|bucket| bucket.checkpoints.len() == 1)
                {
                    bytes += payload.bytes;
                }
            }
        }
        bytes
    }

    fn order(&self, record: &Record) -> [u64; 5] {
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
            if below(peer_manifest, manifest) {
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
            if !below(manifest, peer_manifest) {
                continue;
            }
            covered = true;
            recency = recency.max(peer.used);
            reused |= fresh(peer.reused_at);
            let token = peer_manifest.tokens[manifest.tokens.len()];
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
        [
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
            u64::MAX - self.unique_bytes(manifest),
            manifest.checkpoint.0,
        ]
    }

    /// The valid peers on `record`'s branch; zero for an invalid record.
    fn branch(&self, record: &Record) -> usize {
        if record.invalid {
            return 0;
        }
        let manifest = record.description.manifest();
        self.records
            .values()
            .filter(|peer| {
                !peer.invalid
                    && !std::ptr::eq(*peer, record)
                    && same_branch(manifest, peer.description.manifest())
            })
            .count()
    }

    fn tick(&mut self) -> Result<u64> {
        if self.clock == u64::MAX {
            return Err(Error::Overflow("disk LRU clock exhausted"));
        }
        self.clock += 1;
        Ok(self.clock)
    }

    fn add_dependency(&mut self, key: Key, id: u64) -> Result<()> {
        if !self.reverse.contains_key(&key) {
            let metadata = charge(&self.ledger, std::mem::size_of::<(Key, Bucket)>() + 64)?;
            self.reverse.insert(
                key,
                Bucket {
                    checkpoints: BTreeMap::new(),
                    _metadata: metadata,
                },
            );
        }
        if self
            .reverse
            .get(&key)
            .is_some_and(|bucket| bucket.checkpoints.contains_key(&id))
        {
            return Ok(());
        }
        let reference = charge(
            &self.ledger,
            std::mem::size_of::<(u64, ResourceCharge)>() + 64,
        );
        let bucket = self
            .reverse
            .get_mut(&key)
            .ok_or(Error::Logic("dependency bucket"))?;
        match reference {
            Ok(reference) => {
                bucket.checkpoints.insert(id, reference);
                Ok(())
            }
            Err(error) => {
                if bucket.checkpoints.is_empty() {
                    self.reverse.remove(&key);
                }
                Err(error)
            }
        }
    }

    fn remove_dependency(&mut self, key: Key, id: u64) {
        let Some(bucket) = self.reverse.get_mut(&key) else {
            return;
        };
        bucket.checkpoints.remove(&id);
        if bucket.checkpoints.is_empty() {
            self.reverse.remove(&key);
        }
    }

    fn erase(&mut self, id: u64) {
        let Some(record) = self.records.remove(&id) else {
            return;
        };
        let _ = dependencies(record.description.manifest(), |private, file| {
            self.remove_dependency((private, file), id);
            Ok(())
        });
        self.lru.remove(&(record.used, id));
    }

    /// Tracks a successful new publication before lookup exposes it.
    pub fn track(&mut self, id: CheckpointId, index: &mut PrefixIndex) -> Result<()> {
        self.track_at(id, index, false)
    }

    fn track_at(&mut self, id: CheckpointId, index: &mut PrefixIndex, loading: bool) -> Result<()> {
        let description = self.store.describe(id)?.ok_or(Error::InvalidArgument(
            "cannot track missing disk checkpoint",
        ))?;
        if let Some(existing) = self.records.get(&id.0) {
            if existing.description.epoch() == description.epoch() {
                return Ok(());
            }
            let corrupt = existing.invalid || existing.description.quarantined();
            let old = existing.description.clone();
            index.remove_durable(&old, corrupt);
            self.erase(id.0);
        }
        let history = if loading {
            self.store.use_history(id)
        } else {
            DiskUseHistory::default()
        };
        let used = if loading {
            history.last_used
        } else {
            self.tick()?
        };
        self.admitted_bytes = self.admitted_bytes.max(history.admitted_bytes);
        self.clock = self.clock.max(used);
        let metadata = charge(
            &self.ledger,
            std::mem::size_of::<(u64, Record)>() + std::mem::size_of::<((u64, u64), u64)>() + 128,
        )?;
        let held = description.clone();
        let manifest = held.manifest();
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
                _metadata: metadata,
            },
        );
        self.lru.insert((used, id.0), id.0);
        let added = dependencies(manifest, |private, file| {
            self.add_dependency((private, file), id.0)
        })
        .and_then(|()| {
            if loading {
                return Ok(());
            }
            let bytes = self.unique_bytes(manifest);
            self.admitted_bytes = self
                .admitted_bytes
                .checked_add(bytes)
                .ok_or(Error::Overflow("disk admission clock exhausted"))?;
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
        if let Some(record) = self.records.get_mut(&id.0) {
            record.used = used;
            record.reused_at = Some(admitted_bytes);
            record.use_dirty = true;
        }
        Ok(())
    }

    /// Evicts an unpinned entry, superseded history before conversation
    /// frontiers. A busy writer ends the attempt at once; capacity is
    /// credited only after the store's durable retirement succeeds. Returns
    /// the retired entry, or `None` when nothing was retired.
    pub fn evict_one(&mut self, index: &mut PrefixIndex) -> Result<Option<DiskEviction>> {
        self.reconcile(index);
        let branches: Vec<usize> = self
            .records
            .values()
            .map(|record| self.branch(record))
            .collect();
        for (record, branch) in self.records.values_mut().zip(branches) {
            record.branch = branch;
        }
        let orders: Vec<(u64, [u64; 5])> = self
            .records
            .iter()
            .map(|(&id, record)| (id, self.order(record)))
            .collect();
        for (id, order) in orders {
            if let Some(record) = self.records.get_mut(&id) {
                record.eviction_order = order;
            }
        }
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
            // Marks a reader-pinned candidate as tried.
            record.eviction_order = [u64::MAX; 5];
            let description = record.description.clone();
            let result = self
                .store
                .try_retire(description.manifest().checkpoint, description.epoch())?;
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
        let Some(bucket) = self.reverse.get(&(private_file, file)) else {
            return;
        };
        let ids: Vec<u64> = bucket.checkpoints.keys().copied().collect();
        for id in ids {
            let Some(record) = self.records.get_mut(&id) else {
                continue;
            };
            record.invalid = true;
            let description = record.description.clone();
            self.store
                .invalidate(description.manifest().checkpoint, description.epoch());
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
        let invalid: Vec<u64> = self
            .records
            .iter()
            .filter(|(_, record)| record.invalid)
            .map(|(&id, _)| id)
            .collect();
        for id in invalid {
            let Some(record) = self.records.get(&id) else {
                continue;
            };
            let description = record.description.clone();
            let result = self
                .store
                .try_retire(description.manifest().checkpoint, description.epoch())?;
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

    pub fn size(&self) -> usize {
        self.records.len()
    }
}

impl Drop for DiskCatalog {
    fn drop(&mut self) {
        self.flush_uses();
    }
}
