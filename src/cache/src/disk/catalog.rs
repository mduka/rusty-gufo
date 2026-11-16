//! One global LRU catalog per disk store (`src/cache/disk_catalog.{hpp,cpp}`),
//! including identities not currently loaded.
//!
//! Construct at quiescence after startup discovery; track every successful
//! new publication before exposing it through lookup. Operations are caller
//! serialized and take the [`PrefixIndex`] they update. `touch` records a
//! successful use; startup ties and untouched publications order by
//! checkpoint ID.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::checkpoint::CheckpointId;
use crate::error::{Error, Result};
use crate::ledger::{ResourceCategory, ResourceCharge, ResourceLedger};
use crate::prefix_index::PrefixIndex;

use super::{DiskDescription, DiskFileId, DiskManifest, DiskRetireResult, DiskStore};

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
    invalid: bool,
    _metadata: ResourceCharge,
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
    _metadata: ResourceCharge,
}

fn charge(ledger: &ResourceLedger, size: usize) -> Result<ResourceCharge> {
    ledger.reserve(ResourceCategory::Metadata, size)?.convert()
}

impl DiskCatalog {
    /// Tracks every durable entry the store discovered at startup, at the
    /// oldest use.
    pub fn new(
        ledger: &ResourceLedger,
        store: Arc<DiskStore>,
        index: &mut PrefixIndex,
    ) -> Result<Self> {
        let metadata = charge(ledger, std::mem::size_of::<Self>())?;
        let mut catalog = Self {
            ledger: ledger.clone(),
            store,
            records: BTreeMap::new(),
            lru: BTreeMap::new(),
            reverse: BTreeMap::new(),
            clock: 0,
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
        let used = if loading { 0 } else { self.tick()? };
        let metadata = charge(
            &self.ledger,
            std::mem::size_of::<(u64, Record)>() + std::mem::size_of::<((u64, u64), u64)>() + 128,
        )?;
        let manifest = description.manifest().clone();
        self.records.insert(
            id.0,
            Record {
                description,
                used,
                invalid: false,
                _metadata: metadata,
            },
        );
        self.lru.insert((used, id.0), id.0);
        let added = dependencies(&manifest, |private, file| {
            self.add_dependency((private, file), id.0)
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
        if let Some(record) = self.records.get_mut(&id.0) {
            record.used = used;
        }
        Ok(())
    }

    /// Evicts the oldest unpinned entry. A busy writer ends the attempt at
    /// once; capacity is credited only after the store's durable retirement
    /// succeeds.
    pub fn evict_one(&mut self, index: &mut PrefixIndex) -> Result<bool> {
        self.reconcile(index);
        let order: Vec<u64> = self.lru.values().copied().collect();
        for id in order {
            let Some(record) = self.records.get(&id) else {
                continue;
            };
            let description = record.description.clone();
            let result = self
                .store
                .try_retire(description.manifest().checkpoint, description.epoch())?;
            match result {
                DiskRetireResult::Busy => return Ok(false),
                DiskRetireResult::Pinned => continue,
                DiskRetireResult::Retired | DiskRetireResult::Missing => {
                    index.remove_durable(&description, false);
                    self.erase(id);
                    if result == DiskRetireResult::Retired {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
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
