//! Port of `tests/cache/tiered_test.cpp` (with `tiered_fixture.hpp`): RAM
//! and disk tiers together, through the prefix index, retention, the disk
//! catalog and streamed restore.

mod index_fixture;
mod stream_fixture;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gufo_cache::disk::{
    CompatibilityDigest, DiskCatalog, DiskCatalogRankForTesting, DiskCatalogTokens, DiskComponent,
    DiskDescription, DiskEviction, DiskEvictionVisitor, DiskFileId, DiskManifest, DiskPayload,
    DiskPublicationStep, DiskRetireResult, DiskStore, DiskTokenStorage, DiskWallClock,
    DiskWriteBuffer, disk_checksum, disk_file_name, disk_metadata_allowance,
};
use gufo_cache::prefix_index::{
    ComponentAvailability, IndexEntryId, LiveFrontier, PrefixIndex, PrefixQuery, SelectionReason,
};
use gufo_cache::retention::{RetentionPolicy, RetentionPurpose, RetentionRequest};
use gufo_cache::streaming::{
    ModelYield, PersistenceJob, PersistenceQueue, PersistenceQueueConfig, StreamedStore,
    TransferTiming,
};
use gufo_cache::testing::{DRAFT, FakeAdapter, FakeSlot, FakeStream, TARGET};
use gufo_cache::{
    Adapter, AssignedBacking, BorrowedLocation, Checkpoint, CheckpointId, CheckpointPurpose,
    CheckpointRequest, ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Error,
    ExecutionHistory, HostMemory, Identity, InputIdentity, LeasedSlot, LedgerStep, LineageId,
    Payload, PayloadRequest, ResourceCategory, ResourceLedger, ResourceLimits, Rows, SlotId,
    StopToken, Token,
};
use stream_fixture::{Gate, allocate, corrupt, guard, lease, within};

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn tiered_file(tag: u8, id: u64, component: u8) -> DiskFileId {
    let mut file = [0; 16];
    file[0] = tag;
    file[1] = component;
    file[2..10].copy_from_slice(&id.to_le_bytes());
    file
}

struct Tiered {
    streams: Arc<StreamedStore>,
    catalog: Arc<Mutex<DiskCatalog>>,
    index: Arc<Mutex<PrefixIndex>>,
    disk: Arc<DiskStore>,
    history: ExecutionHistory,
    slot: FakeSlot,
    stream: FakeStream,
    adapter: Arc<FakeAdapter>,
    tokens: Vec<Token>,
    drafts: Vec<Token>,
    digest: CompatibilityDigest,
    ledger: ResourceLedger,
    directory: tempfile::TempDir,
}

impl Tiered {
    fn new() -> Self {
        Self::with_storage(DiskTokenStorage::Manifest)
    }

    fn with_storage(storage: DiskTokenStorage) -> Self {
        let ledger = ResourceLedger::new(ResourceLimits::new(1 << 25, 1 << 24, 16, 1 << 20));
        let directory = tempfile::Builder::new()
            .prefix("gufo-tiered-test-")
            .tempdir()
            .expect("temporary directory");
        let adapter = Arc::new(FakeAdapter::new(4));
        let slot = adapter.create_slot(guard()).expect("slot");
        let history =
            ExecutionHistory::cold(&ledger, adapter.components(), adapter.compatibility_identity())
                .expect("history");
        let mut digest = [0; 32];
        digest[0] = 42;
        let disk = Arc::new(
            DiskStore::open_with_token_storage(&ledger, directory.path(), 1 << 24, storage, None)
                .expect("disk store"),
        );
        let mut index = PrefixIndex::new(&ledger).expect("index");
        let catalog = DiskCatalog::new(&ledger, disk.clone(), &mut index, u64::MAX, usize::MAX)
            .expect("catalog");
        let streams = Arc::new(
            StreamedStore::new(&ledger, disk.clone(), 16, allocate(), lease()).expect("streams"),
        );
        index
            .register(adapter.compatibility_identity(), adapter.components(), Some(digest))
            .expect("register");
        Self {
            streams,
            catalog: Arc::new(Mutex::new(catalog)),
            index: Arc::new(Mutex::new(index)),
            disk,
            history,
            slot,
            stream: FakeStream::new(),
            adapter,
            tokens: Vec::new(),
            drafts: Vec::new(),
            digest,
            ledger,
            directory,
        }
    }

    fn index(&self) -> MutexGuard<'_, PrefixIndex> {
        lock(&self.index)
    }

    fn catalog(&self) -> MutexGuard<'_, DiskCatalog> {
        lock(&self.catalog)
    }

    fn compatibility(&self) -> Vec<u8> {
        self.adapter.compatibility_identity()
    }

    fn append(&mut self, target: usize, draft: usize) {
        let base = self.tokens.len() as Token + 7;
        let suffix: Vec<Token> = (base..base + target as Token).collect();
        self.adapter.append(&mut self.slot, &suffix, &suffix[..draft]).expect("append");
        self.tokens.extend_from_slice(&suffix);
        self.drafts.extend_from_slice(&suffix[..draft]);
    }

    fn capture(&mut self) -> Arc<Checkpoint> {
        self.capture_as(CheckpointPurpose::Prompt)
    }

    fn capture_as(&mut self, purpose: CheckpointPurpose) -> Arc<Checkpoint> {
        let tokens = self.tokens.clone();
        capture_checkpoint(
            &self.ledger,
            &self.adapter,
            &self.slot,
            &mut self.stream,
            &mut self.history,
            &tokens,
            purpose,
        )
    }

    /// `tokens` of the slot captured by a history of their own, an
    /// independent conversation.
    fn capture_cold(
        &mut self,
        tokens: &[Token],
        purpose: CheckpointPurpose,
    ) -> (ExecutionHistory, Arc<Checkpoint>) {
        let mut history = ExecutionHistory::cold(
            &self.ledger,
            self.adapter.components(),
            self.adapter.compatibility_identity(),
        )
        .expect("history");
        let checkpoint = capture_checkpoint(
            &self.ledger,
            &self.adapter,
            &self.slot,
            &mut self.stream,
            &mut history,
            tokens,
            purpose,
        );
        (history, checkpoint)
    }

    /// Publishes `checkpoint` from host buffers; borrowed rows are copied
    /// out of `borrowed_source`.
    fn publish(
        &mut self,
        checkpoint: &Checkpoint,
        track: bool,
        borrowed_source: Option<&FakeSlot>,
    ) -> Arc<DiskDescription> {
        let mut manifest = DiskManifest {
            checkpoint: checkpoint.id(),
            lineage: checkpoint.lineage(),
            purpose: checkpoint.purpose(),
            rank: checkpoint.rank(),
            compatibility: self.digest,
            input: checkpoint.input().clone(),
            tokens: checkpoint.tokens().to_vec(),
            ..DiskManifest::default()
        };
        let mut owned: Vec<(bool, DiskFileId, Vec<u8>)> = Vec::new();
        let mut stream = FakeStream::new();
        let adapter = self.adapter.clone();
        let mut add = |payload: &Payload,
                       private_file: bool,
                       file: DiskFileId,
                       component: ComponentId,
                       first: Rows,
                       end: Rows| {
            let bytes = if payload.borrowed_from().is_none() {
                payload.owner().expect("owner").expect("committed").to_vec().expect("host bytes")
            } else {
                let source = borrowed_source.expect("borrowed source slot");
                let pin = payload.pin_rows(&StopToken::none()).expect("pin");
                assert!(pin.location().is_some());
                let copy = HostMemory::region(payload.bytes());
                let mut completion = adapter
                    .copy_rows_out(source, component, first, end, &copy, &mut stream)
                    .expect("copy");
                assert!(completion.succeeded_after_wait());
                copy.to_vec().expect("host bytes")
            };
            let payload =
                DiskPayload { file, bytes: bytes.len() as u64, checksum: disk_checksum(&bytes, 0) };
            owned.push((private_file, file, bytes));
            payload
        };
        for c in checkpoint.components() {
            let mut component = DiskComponent {
                descriptor: c.descriptor,
                position: c.position,
                ..DiskComponent::default()
            };
            for chunk in &c.chunks {
                component.chunks.push(add(
                    chunk.storage(),
                    false,
                    tiered_file(1, chunk.id().0, 0),
                    c.descriptor.id,
                    chunk.first(),
                    chunk.end(),
                ));
            }
            if let Some(tail) = &c.tail {
                let rows = c.position.valid_rows;
                let full = rows / c.descriptor.rows_per_chunk * c.descriptor.rows_per_chunk;
                component.tail = Some(add(
                    tail,
                    true,
                    tiered_file(2, checkpoint.id().0, c.descriptor.id.0 as u8),
                    c.descriptor.id,
                    full,
                    rows,
                ));
            }
            if let Some(private_state) = &c.private_state {
                component.private_state = Some(add(
                    private_state,
                    true,
                    tiered_file(3, checkpoint.id().0, c.descriptor.id.0 as u8),
                    c.descriptor.id,
                    0,
                    0,
                ));
            }
            manifest.components.push(component);
        }
        let buffers: Vec<DiskWriteBuffer<'_>> = owned
            .iter()
            .map(|(private_file, file, bytes)| DiskWriteBuffer {
                private_file: *private_file,
                file: *file,
                bytes,
            })
            .collect();
        self.disk
            .publish(tiered_file(4, checkpoint.id().0, 0), &manifest, &buffers)
            .expect("publish");
        if track {
            let mut index = lock(&self.index);
            let mut catalog = lock(&self.catalog);
            catalog.track(checkpoint.id(), &mut index, &mut |_| Ok(())).expect("track");
            return catalog.find(checkpoint.id()).expect("tracked description");
        }
        self.disk.describe(checkpoint.id()).expect("describe").expect("description")
    }

    fn resident(&self) -> Vec<ComponentAvailability> {
        self.adapter
            .components()
            .iter()
            .map(|d| ComponentAvailability { id: d.id, resident: true, durable: false })
            .collect()
    }

    fn query(&self) -> PrefixQuery<'_> {
        PrefixQuery::new(self.compatibility(), &self.tokens, Vec::new())
    }

    fn chunk_path(&self, file: DiskFileId) -> PathBuf {
        self.directory.path().join("v2/chunks").join(disk_file_name(file))
    }

    fn restore(&self, id: CheckpointId, destination: &mut FakeSlot) -> bool {
        let mut timing = TransferTiming::default();
        self.streams
            .restore(
                id,
                self.digest,
                &*self.adapter,
                destination,
                &mut timing,
                &StopToken::none(),
                None,
                None,
            )
            .expect("restore settles")
    }

    fn open(&self, id: CheckpointId) -> bool {
        self.disk.open_snapshot(id).expect("open snapshot").is_some()
    }
}

fn capture_checkpoint(
    ledger: &ResourceLedger,
    adapter: &FakeAdapter,
    slot: &FakeSlot,
    stream: &mut FakeStream,
    history: &mut ExecutionHistory,
    tokens: &[Token],
    purpose: CheckpointPurpose,
) -> Arc<Checkpoint> {
    let request = CheckpointRequest {
        tokens,
        input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
        positions: adapter.positions(slot),
        purpose,
        rank: 1,
    };
    history
        .capture(
            &request,
            &mut |r: &PayloadRequest| {
                let pool = ledger.reserve(ResourceCategory::BackingFree, r.bytes)?.convert()?;
                let mut assigned = pool.reserve_backing(r.category)?;
                let bytes = HostMemory::region(r.bytes);
                let mut completion = if r.category == ResourceCategory::PrivateState {
                    adapter.capture_private(slot, r.component, &bytes, stream)?
                } else {
                    adapter.copy_rows_out(slot, r.component, r.first, r.end, &bytes, stream)?
                };
                assert!(completion.succeeded_after_wait());
                Payload::committed(assigned.convert()?, bytes)
            },
            None,
        )
        .expect("capture")
}

fn pinned(description: &DiskDescription) -> bool {
    description.pin().is_ok_and(|pin| pin.is_active())
}

fn same(a: &Option<Arc<DiskDescription>>, b: &Arc<DiskDescription>) -> bool {
    a.as_ref().is_some_and(|a| Arc::ptr_eq(a, b))
}

fn component_bytes(f: &Tiered, slot: &FakeSlot) -> Vec<Vec<u8>> {
    let positions = f.adapter.positions(&f.slot);
    let mut stream = FakeStream::new();
    f.adapter
        .components()
        .iter()
        .map(|d| {
            let rows = positions[d.id.0 as usize - 1].valid_rows;
            let bytes = if d.kind == ComponentKind::PrivateState {
                d.state_bytes
            } else {
                d.row_bytes * rows as usize
            };
            let buffer = HostMemory::region(bytes);
            let mut completion = if d.kind == ComponentKind::PrivateState {
                f.adapter.capture_private(slot, d.id, &buffer, &mut stream)
            } else {
                f.adapter.copy_rows_out(slot, d.id, 0, rows, &buffer, &mut stream)
            }
            .expect("capture");
            assert!(completion.succeeded_after_wait());
            buffer.to_vec().expect("host bytes")
        })
        .collect()
}

#[test]
fn deeper_disk_and_ram_eviction() {
    let mut f = Tiered::new();
    f.append(3, 0);
    let short = f.capture();
    let resident = f.resident();
    f.index().insert_checkpoint(short, resident, 0).expect("insert");
    f.append(37, 36);
    let deep = f.capture();
    let id = deep.id();
    let durable = f.publish(&deep, true, None);
    let durable_entry =
        f.index().insert_durable(&f.compatibility(), durable.clone(), 0).expect("insert durable");
    {
        let index = f.index();
        let lookup = index.lookup(&f.query()).expect("lookup");
        let selected = lookup.selected.as_ref().expect("selected");
        assert_eq!(selected.boundary, 40);
        assert_eq!(lookup.reason, SelectionReason::DeepestDurableCheckpoint);
        assert!(selected.disk_pin.is_active());
        assert!(index.has_checkpoint(&f.query(), 40).expect("query"));
        assert!(!index.has_checkpoint(&f.query(), 41).expect("query"));
        assert_eq!(
            f.disk.try_retire(id, durable.epoch()).expect("retire"),
            DiskRetireResult::Pinned
        );
    }
    f.index().erase(durable_entry);
    let index = std::mem::replace(&mut *f.index(), PrefixIndex::new(&f.ledger).expect("index"));
    let mut retention = RetentionPolicy::new(&f.ledger, index, None, RetentionPolicy::RECORD_LIMIT)
        .expect("retention");
    let request = RetentionRequest::new(&f.tokens, f.compatibility(), Vec::new());
    assert!(retention.admit(&request, &mut || Ok(deep.clone())));
    {
        let entry = {
            let lookup = retention.index().lookup(&f.query()).expect("lookup");
            lookup.selected.as_ref().expect("selected").entry
        };
        retention.index_mut().attach_durable(entry, durable.clone()).expect("attach");
    }
    let weak = Arc::downgrade(&deep);
    drop(deep);
    retention.remove(id).expect("remove");
    assert!(weak.upgrade().is_none());
    {
        let lookup = retention.index().lookup(&f.query()).expect("lookup");
        let selected = lookup.selected.as_ref().expect("selected");
        assert!(selected.boundary == 40 && selected.checkpoint.is_none());
        assert!(same(&selected.durable, &durable));
        assert!(retention.index().has_checkpoint(&f.query(), 40).expect("query"));
    }
    let mut destination = f.adapter.create_slot(guard()).expect("slot");
    assert!(f.restore(id, &mut destination));
    assert_eq!(f.adapter.positions(&destination), f.adapter.positions(&f.slot));
    assert_eq!(f.adapter.recurrent_hash(&destination), f.adapter.recurrent_hash(&f.slot));
    assert_eq!(component_bytes(&f, &destination), component_bytes(&f, &f.slot));
    let next = [88, 91];
    f.adapter.append(&mut destination, &next, &next).expect("append");
    let adapter = f.adapter.clone();
    adapter.append(&mut f.slot, &next, &next).expect("append");
    assert_eq!(f.adapter.recurrent_hash(&destination), f.adapter.recurrent_hash(&f.slot));
}

/// A tree's durable records share one disk plan: both lookups get the same
/// plan, the index counts it once, as the ledger charged it, and it goes
/// with the last durable record (Gufo #1490).
#[test]
fn shared_disk_plan_counts_once() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let shallow = f.capture();
    let shallow_durable = f.publish(&shallow, true, None);
    f.append(8, 4);
    let deep = f.capture();
    let deep_durable = f.publish(&deep, true, None);
    let compatibility = f.compatibility();
    let charged = |f: &Tiered| {
        (f.index().metadata_bytes(), f.ledger.snapshot().category(ResourceCategory::Metadata))
    };
    let before = charged(&f);
    let first = f.index().insert_durable(&compatibility, shallow_durable, 0).expect("insert");
    let second = f.index().insert_durable(&compatibility, deep_durable, 0).expect("insert");
    {
        let lookup = f.index().lookup(&f.query()).expect("lookup");
        let plans: Vec<_> =
            lookup.candidates.iter().filter_map(|c| c.availability.clone()).collect();
        assert_eq!(plans.len(), 2);
        assert!(Arc::ptr_eq(&plans[0], &plans[1]));
    }
    let after = charged(&f);
    assert_eq!(after.0 - before.0, after.1 - before.1);
    f.index().erase(first);
    f.index().erase(second);
    assert_eq!(charged(&f), before);
}

/// Demotion gives the record the tree's shared disk plan: it allocates
/// nothing under memory pressure, a disk lookup sees no stale resident
/// flags, and the plan an earlier lookup took stays as it was (Gufo #1449).
#[test]
fn demotion_keeps_independent_source_plans() {
    let mut f = Tiered::new();
    f.append(16, 12);
    let checkpoint = f.capture();
    let durable = f.publish(&checkpoint, true, None);
    let resident = f.resident();
    let entry = f.index().insert_checkpoint(checkpoint.clone(), resident, 0).expect("insert");
    f.index().attach_durable(entry, durable.clone()).expect("attach");
    let resident = f.index().lookup(&f.query()).expect("lookup");
    let selected = resident.selected.as_ref().expect("selected");
    assert!(selected.checkpoint.as_ref().is_some_and(|c| Arc::ptr_eq(c, &checkpoint)));

    // Reclaim must work even if the ledger refuses another plan allocation.
    f.ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
    f.index().drop_resident(entry);
    f.ledger.clear_faults();
    let disk = f.index().lookup(&f.query()).expect("lookup");
    let found = disk.selected.as_ref().expect("selected");
    assert_eq!(found.entry, entry);
    assert!(found.checkpoint.is_none());
    assert!(found.durable.as_ref().is_some_and(|d| Arc::ptr_eq(d, &durable)));
    assert!(found.disk_pin.is_active());
    let plan = found.availability.as_ref().expect("plan");
    for component in &plan.components {
        assert!(!component.resident && component.durable);
        assert!(found.uses_disk(component.id));
    }
    assert_eq!(plan.components.len(), f.adapter.components().len());
    for component in &selected.availability.as_ref().expect("plan").components {
        assert!(component.resident && !selected.uses_disk(component.id));
    }
}
#[test]
fn corruption_invalidates_all_dependents() {
    let mut f = Tiered::new();
    f.append(3, 0);
    let short = f.capture();
    let resident = f.resident();
    f.index().insert_checkpoint(short.clone(), resident.clone(), 0).expect("insert");
    f.append(37, 36);
    let middle = f.capture();
    let first = f.publish(&middle, true, None);
    f.index().insert_durable(&f.compatibility(), first.clone(), 0).expect("insert");
    f.append(8, 8);
    let deep = f.capture();
    let second = f.publish(&deep, true, None);
    let second_entry = f.index().insert_checkpoint(deep.clone(), resident, 0).expect("insert");
    f.index().attach_durable(second_entry, second.clone()).expect("attach");
    let chunk = first.manifest().components[0].chunks[0];
    assert_eq!(chunk, second.manifest().components[0].chunks[0]);
    let path = f.chunk_path(chunk.file);
    corrupt(&path, 0, 0xff);
    let mut destination = f.adapter.create_slot(guard()).expect("slot");
    let mut timing = TransferTiming::default();
    let mut fallback = false;
    let (index, catalog, adapter) = (f.index.clone(), f.catalog.clone(), f.adapter.clone());
    let tokens = f.tokens.clone();
    let compatibility = f.compatibility();
    let restored = f
        .streams
        .restore(
            deep.id(),
            f.digest,
            &*f.adapter,
            &mut destination,
            &mut timing,
            &StopToken::none(),
            Some(&mut |slot: &mut FakeSlot| {
                fallback = true;
                assert!(adapter.positions(slot).iter().all(|p| p.valid_rows == 0));
                let query = PrefixQuery::new(compatibility.clone(), &tokens, Vec::new());
                let lookup = lock(&index).lookup(&query).expect("lookup");
                let selected = lookup.selected.as_ref().expect("selected");
                assert!(selected.checkpoint.as_ref().is_some_and(|c| Arc::ptr_eq(c, &short)));
            }),
            Some(&mut |private_file, file| {
                lock(&catalog).invalidate(private_file, file, &mut lock(&index));
            }),
        )
        .expect("restore settles");
    assert!(!restored && fallback);
    assert!(!pinned(&first) && !pinned(&second));
    assert!(!f.open(middle.id()) && !f.open(deep.id()));
    let reclaimed = {
        let mut index = lock(&f.index);
        f.catalog().reclaim_invalid(&mut index).expect("reclaim")
    };
    assert_eq!(reclaimed, 2);
    assert!(!path.exists());
    assert_eq!(f.catalog().size(), 0);
}

fn eviction(f: &Tiered) -> Option<DiskEviction> {
    let mut index = lock(&f.index);
    f.catalog().evict_one(&mut index, None).expect("evict")
}

fn evict_one(f: &Tiered) -> bool {
    eviction(f).is_some()
}

/// The checkpoint one eviction retired.
fn evicted(f: &Tiered) -> CheckpointId {
    eviction(f).expect("an eviction").description.manifest().checkpoint
}

/// The catalog's records, ranked as eviction ranks them.
fn ranked(f: &Tiered) -> Vec<DiskCatalogRankForTesting> {
    let mut index = lock(&f.index);
    f.catalog().rank_for_testing(&mut index).expect("rank")
}

#[test]
fn global_lru_and_shared_files() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let first = f.capture();
    let a = f.publish(&first, true, None);
    f.index().insert_durable(&f.compatibility(), a.clone(), 0).expect("insert");
    f.append(8, 8);
    let second = f.capture();
    let b = f.publish(&second, true, None);
    f.index().insert_durable(&f.compatibility(), b.clone(), 0).expect("insert");
    let shared = a.manifest().components[0].chunks[0];
    let path = f.chunk_path(shared.file);
    assert_eq!(shared, b.manifest().components[0].chunks[0]);
    let pin = a.pin().expect("pin");
    // The pinned oldest is skipped.
    assert!(evict_one(&f));
    assert!(f.open(first.id()) && !f.open(second.id()));
    assert!(path.exists());
    drop(pin);
    // A retired ID can be republished, but its former description cannot
    // pin it.
    let replacement = f.publish(&second, true, None);
    f.index().insert_durable(&f.compatibility(), replacement.clone(), 0).expect("insert");
    assert!(replacement.epoch() != b.epoch() && !pinned(&b));
    f.catalog().touch(first.id()).expect("touch");
    assert!(evict_one(&f));
    assert!(f.open(first.id()) && !f.open(second.id()));
    assert!(path.exists());
    assert!(evict_one(&f));
    assert!(!path.exists() && f.disk.stats().managed_bytes == 0);
}

/// A record's eviction score is cached and moves with the shared chunks'
/// ownership (Gufo #1576).
#[test]
fn unique_bytes_follow_shared_ownership() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let first = f.capture();
    let a = f.publish(&first, true, None);
    f.append(8, 8);
    let second = f.capture();
    let b = f.publish(&second, true, None);
    let shared = a.manifest().components[0].chunks[0];
    assert_eq!(shared, b.manifest().components[0].chunks[0]);
    // The manifest's payload bytes outside a given file set: a record's
    // score is exactly this, its payloads that no other record also
    // references.
    let owned_outside = |m: &DiskManifest, others: &BTreeSet<DiskFileId>| -> u64 {
        let mut bytes = 0;
        for c in &m.components {
            for p in c.chunks.iter().chain(&c.tail).chain(&c.private_state) {
                if !others.contains(&p.file) {
                    bytes += p.bytes;
                }
            }
        }
        bytes
    };
    let files_of = |m: &DiskManifest| -> BTreeSet<DiskFileId> {
        m.components
            .iter()
            .flat_map(|c| c.chunks.iter().chain(&c.tail).chain(&c.private_state))
            .map(|p| p.file)
            .collect()
    };
    let (id_a, id_b) = (a.manifest().checkpoint.0, b.manifest().checkpoint.0);
    let (files_a, files_b) = (files_of(a.manifest()), files_of(b.manifest()));
    assert!(files_b.contains(&shared.file));
    // The second reference joins the chunk: both records hold it, so
    // neither counts it; ranking for testing asserts the cached score
    // against the full recomputation on every call.
    let ranks = ranked(&f);
    assert_eq!(ranks.len(), 2);
    for rank in &ranks {
        assert!(rank.id == id_a || rank.id == id_b);
        let expected = if rank.id == id_a {
            owned_outside(a.manifest(), &files_b)
        } else {
            owned_outside(b.manifest(), &files_a)
        };
        assert_eq!(rank.unique_bytes, expected);
    }
    // The leaf retires first; the prefix becomes the chunk's sole owner and
    // gains its bytes back.
    assert!(evict_one(&f));
    let ranks = ranked(&f);
    assert!(ranks.len() == 1 && ranks[0].id == id_a);
    assert_eq!(ranks[0].unique_bytes, owned_outside(a.manifest(), &BTreeSet::new()));
    // The last departure leaves no record to score.
    assert!(evict_one(&f));
    assert_eq!(f.catalog().size(), 0);
}

/// Moves the fixture's index (with its registration) into a retention
/// policy of `limit` records.
fn retention(f: &Tiered, limit: usize, log: Option<Arc<index_fixture::Log>>) -> RetentionPolicy {
    let index = std::mem::replace(&mut *f.index(), PrefixIndex::new(&f.ledger).expect("index"));
    let sink = log.map(|log| log as Arc<dyn gufo_cache::RetentionEventSink>);
    RetentionPolicy::new(&f.ledger, index, sink, limit).expect("retention")
}

#[test]
fn superseded_disk_turns_leave_before_another_conversation() {
    let mut f = Tiered::new();
    // An unrelated conversation is older than every active-run checkpoint.
    let idle_tokens = vec![99; 8];
    f.adapter.append(&mut f.slot, &idle_tokens, &idle_tokens).expect("append");
    let (_idle_history, idle) = f.capture_cold(&idle_tokens, CheckpointPurpose::Generated);
    f.publish(&idle, true, None);
    assert!(f.adapter.invalidate(&mut f.slot));
    let mut active = Vec::new();
    for _ in 0..4 {
        f.append(4, 4);
        let checkpoint = f.capture_as(CheckpointPurpose::Generated);
        active.push(checkpoint.id());
        f.publish(&checkpoint, true, None);
    }
    // The result names the retired entry and why it was chosen.
    let evicted = eviction(&f).expect("an eviction");
    assert!(evicted.superseded && !evicted.reused);
    assert_eq!(evicted.description.manifest().checkpoint, active[0]);
    assert!(!f.open(active[0]));
    assert!(f.open(idle.id()));
    for &id in &active[1..] {
        assert!(f.open(id));
    }
}

#[test]
fn prompt_anchor_outlives_covered_and_leaf_generated_frontiers() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let prompt = f.capture_as(CheckpointPurpose::Prompt);
    f.publish(&prompt, true, None);
    let mut active = Vec::new();
    for _ in 0..4 {
        f.append(4, 4);
        let checkpoint = f.capture_as(CheckpointPurpose::Generated);
        active.push(checkpoint.id());
        f.publish(&checkpoint, true, None);
    }
    // Turn 0 has three newer generated descendants: superseded.
    assert!(evict_one(&f));
    assert!(!f.open(active[0]));
    assert!(f.open(prompt.id()));
    // Turns 1 and 2 are covered intermediates. Turn 2 has a private tail
    // while turn 1 ends on a chunk boundary, so turn 2 frees more unique
    // bytes and leaves first.
    let covered = eviction(&f).expect("an eviction");
    assert!(!covered.superseded && !covered.reused);
    assert_eq!(covered.description.manifest().checkpoint, active[2]);
    assert!(!f.open(active[2]));
    assert!(f.open(active[1]) && f.open(active[3]) && f.open(prompt.id()));
    assert!(evict_one(&f));
    assert!(!f.open(active[1]));
    assert!(f.open(active[3]) && f.open(prompt.id()));
    // Turn 3 is the leaf.
    assert!(evict_one(&f));
    assert!(!f.open(active[3]));
    // The prompt anchor is the shared root and outlives all of them.
    assert!(f.open(prompt.id()));
    assert!(evict_one(&f));
    assert!(!f.open(prompt.id()));
    assert_eq!(f.catalog().size(), 0);
}

/// Appends `tokens` to the fixture slot, captures them as an independent
/// conversation and leaves the slot fresh again.
fn capture_cold_turn(f: &mut Tiered, tokens: &[Token]) -> (ExecutionHistory, Arc<Checkpoint>) {
    f.adapter.append(&mut f.slot, tokens, tokens).expect("append");
    let captured = f.capture_cold(tokens, CheckpointPurpose::Prompt);
    assert!(f.adapter.invalidate(&mut f.slot));
    captured
}

/// A prefix published after its leaf must not outlive it. The
/// conversation's covered prefix leaves first, then its leaf, then the root
/// anchor. Restoring the prefix instead means the client did not match the
/// leaf, so the restore keeps the prefix and lends the leaf nothing.
#[test]
fn leaf_outlives_its_later_prefix() {
    for restored in [false, true] {
        let mut f = Tiered::new();
        f.append(8, 4);
        let root = f.capture();
        f.append(4, 4);
        let prefix = f.capture();
        f.append(4, 4);
        let leaf = f.capture();
        f.publish(&root, true, None);
        if restored {
            f.publish(&prefix, true, None);
            f.publish(&leaf, true, None);
            f.catalog().touch(prefix.id()).expect("touch");
            assert_eq!(evicted(&f), leaf.id());
            assert_eq!(evicted(&f), prefix.id());
        } else {
            f.publish(&leaf, true, None);
            f.publish(&prefix, true, None);
            assert_eq!(evicted(&f), prefix.id());
            assert!(f.open(leaf.id()) && f.open(root.id()));
            assert_eq!(evicted(&f), leaf.id());
        }
        assert_eq!(evicted(&f), root.id());
    }
}

/// A prefix two branches share lends its admission to neither leaf:
/// publishing it after both keeps no older leaf ahead of a newer
/// conversation.
#[test]
fn shared_prefix_lends_nothing_to_its_branches() {
    let mut f = Tiered::new();
    let mut sibling_tokens: Vec<Token> = (7..15).chain(15..19).collect();
    sibling_tokens.extend([500, 501, 502, 503]);
    let (_other, sibling) = capture_cold_turn(&mut f, &sibling_tokens);
    let (_unrelated_history, unrelated) = capture_cold_turn(&mut f, &[99; 8]);
    f.append(8, 4);
    let root = f.capture();
    f.append(4, 4);
    let shared = f.capture();
    assert_eq!(f.tokens[..], sibling_tokens[..f.tokens.len()]);
    f.append(4, 4);
    let leaf = f.capture();
    for checkpoint in [&root, &leaf, &sibling, &unrelated, &shared] {
        f.publish(checkpoint, true, None);
    }
    assert_eq!(evicted(&f), leaf.id());
    // Without the leaf, the prefix belongs to the sibling's conversation
    // alone.
    assert_eq!(evicted(&f), unrelated.id());
    assert_eq!(evicted(&f), shared.id());
    assert_eq!(evicted(&f), sibling.id());
    assert_eq!(evicted(&f), root.id());
}

/// Gufo #1599: two disk-only conversations take turns. Each turn restores
/// the conversation's previous checkpoint and publishes a longer one from a
/// new execution, as a disk restore does. The new checkpoint continues the
/// restored conversation, so it is as reused as its restore point: the
/// covered restore point leaves first, then the leaf, then the
/// conversation's root anchor, and the older conversation before the newer
/// one. A checkpoint published before the restore gets nothing from it
/// (`leaf_outlives_its_later_prefix`).
#[test]
fn resumed_leaf_outlives_its_restored_prefix() {
    let mut f = Tiered::new();
    let conversation = |first: Token| -> Vec<Token> { (first..first + 12).collect() };
    let (a, b) = (conversation(7), conversation(500));
    let mut capture = |tokens: &[Token]| capture_cold_turn(&mut f, tokens).1;
    let (a_root, b_root) = (capture(&a[..4]), capture(&b[..4]));
    let (a_prefix, b_prefix) = (capture(&a[..8]), capture(&b[..8]));
    let (a_leaf, b_leaf) = (capture(&a[..12]), capture(&b[..12]));
    for checkpoint in [&a_root, &b_root, &a_prefix, &b_prefix] {
        f.publish(checkpoint, true, None);
    }
    f.catalog().touch(a_prefix.id()).expect("touch");
    f.publish(&a_leaf, true, None);
    f.catalog().touch(b_prefix.id()).expect("touch");
    f.publish(&b_leaf, true, None);
    // The lent reuse is not a read: admission still keeps the newest unread
    // checkpoint for the write that extends it (Gufo #1549).
    let mut incoming = f.catalog().find(b_leaf.id()).expect("tracked").manifest().clone();
    incoming.checkpoint = CheckpointId(b_leaf.id().0 + 100);
    incoming.tokens.push(999);
    let first = {
        let mut index = lock(&f.index);
        f.catalog().evict_one(&mut index, Some(&incoming)).expect("evict").expect("an eviction")
    };
    assert!(first.reused && !first.superseded);
    assert_eq!(first.description.manifest().checkpoint, a_prefix.id());
    assert!(f.catalog().find(a_leaf.id()).is_some() && f.catalog().find(b_leaf.id()).is_some());
    for checkpoint in [&a_leaf, &a_root, &b_prefix, &b_leaf, &b_root] {
        assert_eq!(evicted(&f), checkpoint.id());
    }
}

/// Gufo #1599: each turn also publishes its generated frontier, a dead
/// branch when the client does not send reasoning back. The next turn
/// restores the prompt checkpoint into a new execution. The unread frontier
/// leaves first; the restore point then no longer forks, and it leaves
/// before the prompt checkpoint that continues it.
#[test]
fn resumed_prompt_outlives_its_restore_point() {
    let mut f = Tiered::new();
    let prompt: Vec<Token> = (7..19).collect();
    let turn = |f: &mut Tiered, count: usize, dead: Token| {
        let mut history = ExecutionHistory::cold(
            &f.ledger,
            f.adapter.components(),
            f.adapter.compatibility_identity(),
        )
        .expect("history");
        let mut tokens = prompt[..count].to_vec();
        f.adapter.append(&mut f.slot, &tokens, &tokens).expect("append");
        let checkpoint = capture_checkpoint(
            &f.ledger,
            &f.adapter,
            &f.slot,
            &mut f.stream,
            &mut history,
            &tokens,
            CheckpointPurpose::Prompt,
        );
        let reasoning = [dead; 4];
        f.adapter.append(&mut f.slot, &reasoning, &reasoning).expect("append");
        tokens.extend_from_slice(&reasoning);
        let frontier = capture_checkpoint(
            &f.ledger,
            &f.adapter,
            &f.slot,
            &mut f.stream,
            &mut history,
            &tokens,
            CheckpointPurpose::Generated,
        );
        assert!(f.adapter.invalidate(&mut f.slot));
        (checkpoint, frontier)
    };
    let (_anchor_history, anchor) = capture_cold_turn(&mut f, &prompt[..4]);
    f.publish(&anchor, true, None);
    let (first, first_frontier) = turn(&mut f, 8, 900);
    f.publish(&first, true, None);
    f.publish(&first_frontier, true, None);
    f.catalog().touch(first.id()).expect("touch");
    let (second, second_frontier) = turn(&mut f, 12, 901);
    f.publish(&second, true, None);
    f.publish(&second_frontier, true, None);
    assert_eq!(evicted(&f), first_frontier.id());
    assert_eq!(evicted(&f), first.id());
    assert!(f.open(second.id()));
}

/// Gufo #1599: a restored prefix that another conversation continues lends
/// nothing. Conversation X resumes at its own checkpoint, then one-shot
/// requests each restore the shared system prompt and publish a leaf. The
/// one-shot leaves stay unreused and leave before X; X's covered restore
/// point then leaves before its leaf.
#[test]
fn shared_restore_lends_nothing() {
    let mut f = Tiered::new();
    let conversation = |first: Token| -> Vec<Token> { (7..11).chain(first..first + 8).collect() };
    let x = conversation(100);
    let system = capture_cold_turn(&mut f, &x[..4]).1;
    let restore = capture_cold_turn(&mut f, &x[..8]).1;
    let leaf = capture_cold_turn(&mut f, &x[..12]).1;
    f.publish(&system, true, None);
    f.publish(&restore, true, None);
    f.catalog().touch(restore.id()).expect("touch");
    f.publish(&leaf, true, None);
    let mut one_shots = Vec::new();
    for first in [200, 220, 240] {
        let one_shot = capture_cold_turn(&mut f, &conversation(first)).1;
        f.catalog().touch(system.id()).expect("touch");
        f.publish(&one_shot, true, None);
        one_shots.push(one_shot);
    }
    for checkpoint in &one_shots {
        assert_eq!(evicted(&f), checkpoint.id());
    }
    assert_eq!(evicted(&f), restore.id());
    assert_eq!(evicted(&f), leaf.id());
}

#[test]
fn disk_use_history_survives_catalog_restart() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let first = f.capture();
    f.publish(&first, true, None);
    f.append(4, 4);
    let second = f.capture();
    f.publish(&second, true, None);
    f.catalog().flush_uses();
    let before = f.disk.last_use(first.id());
    f.catalog().touch(first.id()).expect("touch");
    assert_eq!(f.disk.last_use(first.id()), before);
    f.catalog().flush_uses();
    assert!(f.disk.last_use(first.id()) > f.disk.last_use(second.id()));
    let mut recovered =
        DiskCatalog::new(&f.ledger, f.disk.clone(), &mut f.index(), u64::MAX, usize::MAX)
            .expect("catalog");
    assert!(recovered.evict_one(&mut f.index(), None).expect("evict").is_some());
    assert!(f.open(first.id()) && !f.open(second.id()));
    assert!(recovered.evict_one(&mut f.index(), None).expect("evict").is_some());
    assert_eq!(f.disk.stats().managed_bytes, 0);
}

/// `--cache-disk-max-age`: a checkpoint retires once its last store or
/// restore is older than the limit; the stamps survive a restart, and a
/// reader pin defers retirement (Gufo #2061).
#[test]
fn disk_max_age_retires_by_last_store_or_restore() {
    const HOUR: u64 = 60 * 60;
    let mut f = Tiered::new();
    let start = UNIX_EPOCH + Duration::from_secs(1_800_000_000);
    let now = Arc::new(Mutex::new(start));
    let set = |at: SystemTime| *lock(&now) = at;
    let clock: DiskWallClock = {
        let now = now.clone();
        Arc::new(move || *lock(&now))
    };
    let max_age = Duration::from_secs(24 * HOUR);
    let at = |offset: u64| 1_800_000_000 + offset as i64;
    let open = |f: &Tiered| {
        DiskCatalog::open(
            &f.ledger,
            f.disk.clone(),
            &mut f.index(),
            u64::MAX,
            usize::MAX,
            None,
            Some(clock.clone()),
        )
        .expect("catalog")
    };
    let (stale, restored, stored);
    {
        let mut catalog = open(&f);
        let publish = |f: &mut Tiered, catalog: &mut DiskCatalog, tokens: usize| {
            f.append(tokens, tokens / 2);
            let checkpoint = f.capture();
            f.publish(&checkpoint, false, None);
            catalog.track(checkpoint.id(), &mut f.index(), &mut |_| Ok(())).expect("track");
            checkpoint.id()
        };
        stale = publish(&mut f, &mut catalog, 8);
        restored = publish(&mut f, &mut catalog, 4);
        // An unflushed record dates from its manifest: the real
        // publication time.
        let real = SystemTime::now().duration_since(UNIX_EPOCH).expect("epoch").as_secs() as i64;
        let unflushed = f.disk.use_history(stale).used_at_seconds;
        assert!(unflushed > real - 60 && unflushed <= real + 1, "{unflushed} near {real}");
        set(start + Duration::from_secs(20 * HOUR));
        stored = publish(&mut f, &mut catalog, 4);
        catalog.touch(restored).expect("touch");
        assert_eq!(
            catalog.retire_unused_for(max_age, &mut f.index(), &mut |_| Ok(())).expect("retire"),
            0
        );
        set(start + Duration::from_secs(30 * HOUR));
        let mut retired = Vec::new();
        let count = catalog
            .retire_unused_for(max_age, &mut f.index(), &mut |eviction| {
                retired.push(eviction.description.manifest().checkpoint);
                Ok(())
            })
            .expect("retire");
        assert_eq!(count, 1);
        assert_eq!(retired, [stale]);
        assert!(!f.open(stale) && f.open(restored) && f.open(stored));
        // No limit retires nothing.
        assert_eq!(
            catalog
                .retire_unused_for(Duration::ZERO, &mut f.index(), &mut |_| Ok(()))
                .expect("retire"),
            0
        );
        assert_eq!(catalog.flush_uses(), 0);
        assert_eq!(f.disk.use_history(restored).used_at_seconds, at(20 * HOUR));
        assert_eq!(f.disk.use_history(stored).used_at_seconds, at(20 * HOUR));
    }
    // A restart reads the stamps back: exactly the limit stays, past it
    // goes, and a reader pin defers retirement to a later call.
    set(start + Duration::from_secs(44 * HOUR));
    let mut recovered = open(&f);
    assert_eq!(recovered.size(), 2);
    assert_eq!(
        recovered.retire_unused_for(max_age, &mut f.index(), &mut |_| Ok(())).expect("retire"),
        0
    );
    set(start + Duration::from_secs(44 * HOUR + 1));
    let pin = f.disk.pin(stored, 0);
    assert_eq!(
        recovered.retire_unused_for(max_age, &mut f.index(), &mut |_| Ok(())).expect("retire"),
        1
    );
    assert!(!f.open(restored) && f.open(stored));
    drop(pin);
    assert_eq!(
        recovered.retire_unused_for(max_age, &mut f.index(), &mut |_| Ok(())).expect("retire"),
        1
    );
    assert!(recovered.size() == 0 && f.disk.stats().managed_bytes == 0);
}

#[test]
fn disk_reuse_expires_after_a_byte_turnover_and_survives_restart() {
    for turnover in [1u64, 1 << 20] {
        let mut f = Tiered::new();
        let (first, second);
        {
            let mut catalog =
                DiskCatalog::new(&f.ledger, f.disk.clone(), &mut f.index(), turnover, usize::MAX)
                    .expect("catalog");
            f.append(8, 4);
            let a = f.capture();
            first = a.id();
            f.publish(&a, false, None);
            catalog.track(first, &mut f.index(), &mut |_| Ok(())).expect("track");
            catalog.touch(first).expect("touch");
            catalog.flush_uses();
            assert!(f.adapter.invalidate(&mut f.slot));
            f.tokens.clear();
            f.drafts.clear();
            f.append(8, 4);
            let tokens = f.tokens.clone();
            let (_other, b) = f.capture_cold(&tokens, CheckpointPurpose::Prompt);
            second = b.id();
            f.publish(&b, false, None);
            catalog.track(second, &mut f.index(), &mut |_| Ok(())).expect("track");
            catalog.flush_uses();
            let history = f.disk.use_history(first);
            assert!(history.reused_at.is_some_and(|at| history.admitted_bytes > at));
        }
        let mut recovered =
            DiskCatalog::new(&f.ledger, f.disk.clone(), &mut f.index(), turnover, usize::MAX)
                .expect("catalog");
        assert!(recovered.evict_one(&mut f.index(), None).expect("evict").is_some());
        // A recently reused conversation outlives newer untouched
        // admissions, but loses that protection after one budget of newly
        // admitted unique bytes.
        assert_eq!(f.open(first), turnover > 1);
        assert_eq!(f.open(second), turnover == 1);
    }
}

#[test]
fn a_used_frontier_is_not_an_optional_victim() {
    let mut f = Tiered::new();
    let mut policy = retention(&f, RetentionPolicy::RECORD_LIMIT, None);
    f.append(8, 8);
    let first = f.capture_as(CheckpointPurpose::Generated);
    let tokens = f.tokens.clone();
    let mut request = RetentionRequest::new(&tokens, f.compatibility(), Vec::new());
    assert!(policy.admit(&request, &mut || Ok(first.clone())));
    assert_eq!(policy.rank(first.id()).expect("rank"), 0);
    policy.touch(first.id()).expect("touch");
    assert_eq!(policy.rank(first.id()).expect("rank"), 3);
    request.optional_frontier = true;
    assert!(!policy.reclaim(&request));
    f.append(4, 4);
    let second = f.capture_as(CheckpointPurpose::Generated);
    let tokens = f.tokens.clone();
    let mut request = RetentionRequest::new(&tokens, f.compatibility(), Vec::new());
    request.optional_frontier = true;
    assert!(policy.admit(&request, &mut || Ok(second.clone())));
    assert_eq!(policy.rank(second.id()).expect("rank"), 0);
    assert!(policy.reclaim(&request));
    assert_eq!(policy.size(), 1);
    assert_eq!(policy.rank(first.id()).expect("rank"), 3);
}

#[test]
fn disk_eviction_needs_no_ledger_headroom() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let checkpoint = f.capture();
    f.publish(&checkpoint, true, None);
    let spare = f.ledger.limits().ram_bytes - f.ledger.snapshot().ram_bytes;
    let _occupied = f
        .ledger
        .reserve(ResourceCategory::Metadata, spare)
        .and_then(|mut r| r.convert())
        .expect("occupy");
    assert_eq!(f.ledger.snapshot().ram_bytes, f.ledger.limits().ram_bytes);
    assert!(evict_one(&f));
    assert_eq!(f.catalog().size(), 0);
    assert_eq!(f.disk.stats().managed_bytes, 0);
}

#[test]
fn record_pressure_drops_unused_frontier_before_retry() {
    let mut f = Tiered::new();
    let mut policy = retention(&f, 3, None);
    let compatibility = f.compatibility();
    let mut admit =
        |f: &mut Tiered, purpose: CheckpointPurpose, retention: RetentionPurpose, stable: Rows| {
            let checkpoint = f.capture_as(purpose);
            let tokens = f.tokens.clone();
            let mut request = RetentionRequest::new(&tokens, compatibility.clone(), Vec::new())
                .with_purpose(retention);
            request.stable = stable;
            assert!(policy.admit(&request, &mut || Ok(checkpoint.clone())));
            checkpoint
        };
    f.append(8, 4);
    admit(&mut f, CheckpointPurpose::Prompt, RetentionPurpose::Continuation, 0);
    f.append(4, 4);
    let retry = admit(&mut f, CheckpointPurpose::Prompt, RetentionPurpose::Retry, 8);
    f.append(4, 4);
    admit(&mut f, CheckpointPurpose::Generated, RetentionPurpose::Continuation, 8);
    f.append(4, 4);
    admit(&mut f, CheckpointPurpose::Prompt, RetentionPurpose::Retry, 8);
    assert_eq!(
        policy
            .index()
            .cached_prefix_tokens(&PrefixQuery::new(f.compatibility(), retry.tokens(), Vec::new()))
            .expect("cached"),
        retry.boundary()
    );
}

#[test]
fn durable_checkpoint_evicted_ahead_of_non_durable_under_pressure() {
    let mut f = Tiered::new();
    let log = Arc::new(index_fixture::Log::default());
    let mut retention = retention(&f, RetentionPolicy::RECORD_LIMIT, Some(log.clone()));
    let compatibility = f.compatibility();
    // The non-durable first conversation is older.
    f.append(16, 0);
    let non_durable_tokens = f.tokens.clone();
    let non_durable = f.capture();
    assert!(retention.admit(
        &RetentionRequest::new(&non_durable_tokens, compatibility.clone(), Vec::new()),
        &mut || Ok(non_durable.clone())
    ));
    let lookup = |retention: &RetentionPolicy, tokens: &[Token]| {
        retention
            .index()
            .lookup(&PrefixQuery::new(compatibility.clone(), tokens, Vec::new()))
            .expect("lookup")
            .selected
            .expect("selected")
    };
    let non_durable_entry = lookup(&retention, &non_durable_tokens).entry;
    assert!(!retention.index().is_durable(non_durable_entry));
    // An independent second conversation with distinct tokens.
    assert!(f.adapter.invalidate(&mut f.slot));
    let durable_tokens: Vec<Token> = (200..216).collect();
    f.adapter.append(&mut f.slot, &durable_tokens, &[]).expect("append");
    let (_history, durable) = f.capture_cold(&durable_tokens, CheckpointPurpose::Prompt);
    assert!(retention.admit(
        &RetentionRequest::new(&durable_tokens, compatibility.clone(), Vec::new()),
        &mut || Ok(durable.clone())
    ));
    let durable_entry = lookup(&retention, &durable_tokens).entry;
    let description = f.publish(&durable, true, None);
    retention.index_mut().attach_durable(durable_entry, description.clone()).expect("attach");
    assert!(retention.index().is_durable(durable_entry));
    // Pure LRU would remove the older non-durable checkpoint first; the
    // pressure order gives up RAM copies with a durable copy first.
    let incoming = [999];
    let reclaim = RetentionRequest::new(&incoming, compatibility.clone(), Vec::new());
    assert!(retention.reclaim(&reclaim));
    assert_eq!(log.last().checkpoint, durable.id());
    // The durable checkpoint left RAM but stays reachable from disk.
    let after = lookup(&retention, &durable_tokens);
    assert!(same(&after.durable, &description) && after.checkpoint.is_none());
    let resident = lookup(&retention, &non_durable_tokens);
    assert!(resident.entry == non_durable_entry && resident.checkpoint.is_some());
    assert!(retention.reclaim(&reclaim));
    assert_eq!(log.last().checkpoint, non_durable.id());
}

#[test]
fn mixed_sources_and_compatibility() {
    let mut f = Tiered::new();
    f.append(40, 36);
    let checkpoint = f.capture();
    let description = f.publish(&checkpoint, true, None);
    let resident = f.resident();
    let entry = f.index().insert_checkpoint(checkpoint.clone(), resident, 0).expect("insert");
    f.index().attach_durable(entry, description.clone()).expect("attach");
    f.index()
        .set_availability(
            entry,
            vec![
                ComponentAvailability::new(1, true, false),
                ComponentAvailability::new(2, false, true),
                ComponentAvailability::new(3, true, false),
            ],
        )
        .expect("availability");
    {
        let lookup = f.index().lookup(&f.query()).expect("lookup");
        assert_eq!(lookup.reason, SelectionReason::DeepestMixedCheckpoint);
        let selected = lookup.selected.as_ref().expect("selected");
        assert!(!selected.uses_disk(ComponentId(1)) && selected.uses_disk(ComponentId(2)));
        assert!(!selected.uses_disk(ComponentId(3)));
        assert!(selected.checkpoint.as_ref().is_some_and(|c| Arc::ptr_eq(c, &checkpoint)));
        assert!(same(&selected.durable, &description));
        assert!(f.index().has_checkpoint(&f.query(), checkpoint.boundary()).expect("query"));
        let resident = f.resident();
        f.index().set_availability(entry, resident).expect("availability");
        // The retained source plan survives a later availability change.
        assert!(selected.uses_disk(ComponentId(2)));
    }
    let mut digest = f.digest;
    digest[1] = 1;
    f.index().register(vec![99], f.adapter.components(), Some(digest)).expect("register");
    let rejected = f.index().insert_durable(&[99], description.clone(), 0);
    assert!(matches!(rejected, Err(Error::InvalidArgument(_))), "{:?}", rejected.err());
    let mut components = f.adapter.components().to_vec();
    components[1].layout_version += 1;
    f.index().register(vec![98], &components, Some(f.digest)).expect("register");
    let rejected = f.index().insert_durable(&[98], description.clone(), 0);
    assert!(matches!(rejected, Err(Error::InvalidArgument(_))), "{:?}", rejected.err());
}

fn small_queue(
    f: &Tiered,
    idle: impl Fn() -> bool + Send + Sync + 'static,
    yield_limit: Option<Duration>,
) -> PersistenceQueue {
    // The tests' models never turn idle on their own: nothing notifies.
    let mut config = PersistenceQueueConfig::new(1, 1, Arc::new(idle), Arc::default());
    if let Some(limit) = yield_limit {
        config.yield_limit = limit;
    }
    PersistenceQueue::new(&f.ledger, f.streams.clone(), config).expect("queue")
}

fn write_without_sources(
    f: &Tiered,
    file: DiskFileId,
    manifest: &DiskManifest,
) -> gufo_cache::Result<()> {
    let mut timing = TransferTiming::default();
    f.streams.write(file, manifest, &mut [], &mut timing, &StopToken::none(), None)
}

fn reclaim_invalid(f: &Tiered) -> usize {
    let mut index = lock(&f.index);
    f.catalog().reclaim_invalid(&mut index).expect("reclaim")
}

#[test]
fn publication_corruption_quarantines_immediately() {
    for queued in [false, true] {
        let mut f = Tiered::new();
        f.append(16, 12);
        let checkpoint = f.capture();
        let description = f.publish(&checkpoint, true, None);
        let resident = f.resident();
        let entry = f.index().insert_checkpoint(checkpoint.clone(), resident, 0).expect("insert");
        f.index().attach_durable(entry, description.clone()).expect("attach");
        f.append(8, 8);
        let second = f.capture();
        let other = f.publish(&second, true, None);
        f.index().insert_durable(&f.compatibility(), other.clone(), 0).expect("insert");
        let mut manifest = description.manifest().clone();
        manifest.checkpoint = CheckpointId(999);
        manifest.components.truncate(1);
        let chunk = manifest.components[0].chunks[0];
        let mut conflicting = manifest.clone();
        conflicting.components[0].chunks[0].checksum ^= 1;
        let rejected = write_without_sources(&f, tiered_file(4, 999, 0), &conflicting);
        assert!(matches!(rejected, Err(Error::InvalidArgument(_))), "{rejected:?}");
        assert!(!description.quarantined());
        assert!(
            pinned(&description)
                && f.index().lookup(&f.query()).expect("lookup").selected.is_some()
        );
        corrupt(&f.chunk_path(chunk.file), 0, 0xff);
        if queued {
            let queue = small_queue(&f, || true, None);
            assert!(
                queue.try_submit(
                    PersistenceJob::new(&f.ledger, tiered_file(4, 999, 0), &manifest, Vec::new())
                        .expect("job")
                )
            );
            queue.drain();
            assert_eq!(queue.stats().failed, 1);
        } else {
            let failed = write_without_sources(&f, tiered_file(4, 999, 0), &manifest);
            assert!(
                matches!(failed, Err(Error::DiskDependency { private_file: false, file }) if file == chunk.file),
                "{failed:?}"
            );
        }
        assert!(description.quarantined() && other.quarantined());
        assert!(!pinned(&description) && !pinned(&other));
        assert!(!f.open(checkpoint.id()) && !f.open(second.id()));
        assert!(f.catalog().find(checkpoint.id()).is_none());
        assert!(f.index().lookup(&f.query()).expect("lookup").selected.is_none());
        assert!(!f.index().has_checkpoint(&f.query(), 0).expect("query"));
        // No worker mutates the caller-serialized index or catalog; cleanup
        // reconciles retained descriptions after disk-layer invalidation.
        {
            let mut index = lock(&f.index);
            f.catalog().reconcile(&mut index);
        }
        assert_eq!(reclaim_invalid(&f), 2);
        assert_eq!(f.disk.stats().managed_bytes, 0);
        assert!(description.quarantined());
    }
}

#[test]
fn republished_quarantine_cannot_rehabilitate_old_ram() {
    for direct_removal in [false, true] {
        let mut f = Tiered::new();
        f.append(16, 12);
        let checkpoint = f.capture();
        let old = f.publish(&checkpoint, true, None);
        let resident = f.resident();
        let entry = f.index().insert_checkpoint(checkpoint.clone(), resident, 0).expect("insert");
        f.index().attach_durable(entry, old.clone()).expect("attach");
        let mut manifest = old.manifest().clone();
        manifest.checkpoint = CheckpointId(999);
        manifest.components.truncate(1);
        let chunk = manifest.components[0].chunks[0];
        corrupt(&f.chunk_path(chunk.file), 0, 0xff);
        let failed = write_without_sources(&f, tiered_file(4, 999, 0), &manifest);
        assert!(matches!(failed, Err(Error::DiskDependency { .. })), "{failed:?}");
        assert!(old.quarantined());
        assert!(f.index().lookup(&f.query()).expect("lookup").selected.is_none());
        // Direct retirement or republication may precede reconciliation.
        // Tracking erases the poisoned RAM record before dropping its marker.
        if direct_removal {
            f.index().remove_durable(&old, false);
            assert!(f.index().lookup(&f.query()).expect("lookup").selected.is_none());
        }
        assert!(f.disk.retire(checkpoint.id()).expect("retire"));
        let replacement = f.publish(&checkpoint, true, None);
        assert!(replacement.epoch() != old.epoch());
        assert!(!replacement.quarantined() && old.quarantined());
        assert!(f.index().lookup(&f.query()).expect("lookup").selected.is_none());
        {
            let mut index = lock(&f.index);
            f.catalog().reconcile(&mut index);
        }
        assert!(f.index().lookup(&f.query()).expect("lookup").selected.is_none());
        f.index().insert_durable(&f.compatibility(), replacement.clone(), 0).expect("insert");
        let lookup = f.index().lookup(&f.query()).expect("lookup");
        assert!(same(&lookup.selected.as_ref().expect("selected").durable, &replacement));
    }
}

#[test]
fn invalid_unused_ram_component_still_selects_mixed() {
    let mut f = Tiered::new();
    let local =
        LeasedSlot::new(&f.ledger, f.adapter.clone(), FakeStream::boxed(), SlotId(55), None)
            .expect("slot");
    let mut lease = local.acquire(None, &StopToken::none()).expect("lease");
    f.tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
    f.drafts = vec![1, 2, 3, 4];
    f.adapter.append(lease.execution().expect("execution"), &f.tokens, &f.drafts).expect("append");
    let tokens = f.tokens.clone();
    let request = CheckpointRequest {
        tokens: &tokens,
        input: InputIdentity::plain(tokens.len() as Rows, Vec::new()),
        positions: f.adapter.positions(lease.slot().expect("slot")),
        purpose: CheckpointPurpose::Prompt,
        rank: 1,
    };
    let checkpoint = {
        let (ledger, adapter, stream) = (&f.ledger, f.adapter.clone(), &mut f.stream);
        let lease = &mut lease;
        f.history
            .capture(
                &request,
                &mut |r: &PayloadRequest| {
                    let pool = ledger.reserve(ResourceCategory::BackingFree, r.bytes)?.convert()?;
                    let mut assigned = pool.reserve_backing(r.category)?;
                    let bytes = HostMemory::region(r.bytes);
                    if r.component == TARGET {
                        let rows = lease.borrow(
                            r.component,
                            r.first,
                            r.end,
                            AssignedBacking { reservation: assigned, owner: bytes.clone(), bytes },
                            None,
                        )?;
                        return Payload::borrowed(rows);
                    }
                    let slot = lease.slot()?;
                    let mut copy = if r.category == ResourceCategory::PrivateState {
                        adapter.capture_private(slot, r.component, &bytes, stream)?
                    } else {
                        adapter.copy_rows_out(slot, r.component, r.first, r.end, &bytes, stream)?
                    };
                    assert!(copy.succeeded_after_wait());
                    Payload::committed(assigned.convert()?, bytes)
                },
                None,
            )
            .expect("capture")
    };
    let description = f.publish(&checkpoint, true, Some(lease.slot().expect("slot")));
    let resident = f.resident();
    let entry = f.index().insert_checkpoint(checkpoint.clone(), resident, 0).expect("insert");
    f.index().attach_durable(entry, description).expect("attach");
    f.index()
        .set_availability(
            entry,
            vec![
                ComponentAvailability::new(1, false, true),
                ComponentAvailability::new(2, true, false),
                ComponentAvailability::new(3, true, false),
            ],
        )
        .expect("availability");
    assert!(f.index().lookup(&f.query()).expect("lookup").selected.is_some());
    f.adapter.fail_next_transfer();
    lease.reset().expect("reset");
    assert!(!checkpoint.is_valid());
    assert!(checkpoint.components()[1].is_valid());
    assert!(checkpoint.components()[2].is_valid());
    let lookup = f.index().lookup(&f.query()).expect("lookup");
    assert_eq!(lookup.reason, SelectionReason::DeepestMixedCheckpoint);
    let selected = lookup.selected.as_ref().expect("selected");
    assert!(selected.uses_disk(TARGET));
    assert!(!selected.uses_disk(DRAFT));
    assert!(!selected.uses_disk(ComponentId(3)));
    // A resident-preferred component resolves to disk when its RAM payload
    // alone becomes invalid; healthy resident components keep preference.
    f.index()
        .set_availability(
            entry,
            vec![
                ComponentAvailability::new(1, true, true),
                ComponentAvailability::new(2, true, false),
                ComponentAvailability::new(3, true, false),
            ],
        )
        .expect("availability");
    let fallback = f.index().lookup(&f.query()).expect("lookup");
    let selected = fallback.selected.as_ref().expect("selected");
    assert!(selected.uses_disk(TARGET));
    assert!(!selected.uses_disk(DRAFT));
}

/// Without C++'s counting `operator new` (a global allocator needs
/// `unsafe`), this checks that a refused admission leaves the ledger and the
/// index unchanged.
#[test]
fn durable_availability_admission_order() {
    for attach in [false, true] {
        for step in [LedgerStep::Reserve, LedgerStep::Convert] {
            let mut f = Tiered::new();
            f.append(16, 12);
            let checkpoint = f.capture();
            let description = f.publish(&checkpoint, true, None);
            let compatibility = f.compatibility();
            let resident = f.resident();
            let entry = if attach {
                f.index().insert_checkpoint(checkpoint.clone(), resident, 0).expect("insert")
            } else {
                IndexEntryId::default()
            };
            let mut index = lock(&f.index);
            let baseline = f.ledger.snapshot();
            f.ledger.fail_after(step, 0).expect("fault");
            let result = if attach {
                index.attach_durable(entry, description.clone())
            } else {
                index.insert_durable(&compatibility, description.clone(), 0).map(|_| ())
            };
            f.ledger.clear_faults();
            assert!(result.as_ref().is_err_and(Error::is_alloc), "{result:?}");
            if step == LedgerStep::Reserve {
                assert_eq!(f.ledger.snapshot(), baseline);
            } else {
                assert_eq!(f.ledger.snapshot().total_bytes, baseline.total_bytes);
            }
            let lookup = index.lookup(&f.query()).expect("lookup");
            if attach {
                let selected = lookup.selected.as_ref().expect("selected");
                assert!(selected.entry == entry && selected.durable.is_none());
            } else {
                assert!(lookup.selected.is_none());
            }
        }
    }
}

#[test]
fn catalog_admission_failures() {
    for step in [LedgerStep::Reserve, LedgerStep::Convert] {
        let mut f = Tiered::new();
        f.append(16, 12);
        let checkpoint = f.capture();
        let _description = f.publish(&checkpoint, false, None);
        let baseline = f.ledger.snapshot().total_bytes;
        let mut completed = false;
        let mut failure = 0;
        while failure < 80 && !completed {
            f.ledger.fail_after(step, failure).expect("fault");
            let tracked = {
                let mut index = lock(&f.index);
                f.catalog().track(checkpoint.id(), &mut index, &mut |_| Ok(()))
            };
            match tracked {
                Ok(()) => completed = true,
                Err(error) => assert!(error.is_alloc(), "{error}"),
            }
            f.ledger.clear_faults();
            if !completed {
                assert!(f.catalog().size() == 0 && f.catalog().metadata_bytes() == 0);
                assert_eq!(f.ledger.snapshot().total_bytes, baseline);
            }
            failure += 1;
        }
        assert!(completed && f.catalog().size() == 1);
        assert!(f.catalog().metadata_bytes() > 0);
        assert!(evict_one(&f));
        assert!(f.catalog().size() == 0 && f.catalog().metadata_bytes() == 0);
    }
}

/// A reference joining a file another record already holds grows that
/// file's array. A failure anywhere in tracking leaves the first record's
/// references as they were; the shared bucket may keep the slot it grew,
/// half full, and then the ledger holds exactly the slot the catalog counts
/// (`CatalogSharedReferenceAllocationFailures`, Gufo #1840, #1929). Gufo
/// fails allocations; Rust cannot inject those without a global allocator,
/// so this fails the ledger's admissions, the bucket growth's included.
#[test]
fn catalog_shared_reference_admission_failures() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let first = f.capture();
    let a = f.publish(&first, true, None);
    f.append(8, 8);
    let second = f.capture();
    let b = f.publish(&second, false, None);
    assert_eq!(a.manifest().components[0].chunks[0], b.manifest().components[0].chunks[0]);
    let baseline = f.ledger.snapshot().total_bytes;
    let metadata = f.catalog().metadata_bytes();
    // Each shared bucket holds one reference in one slot and grows to two.
    let shared: usize = a
        .manifest()
        .components
        .iter()
        .flat_map(|component| &component.chunks)
        .map(|chunk| {
            b.manifest()
                .components
                .iter()
                .flat_map(|other| &other.chunks)
                .filter(|other| other.file == chunk.file)
                .count()
        })
        .sum();
    assert!(shared > 0);
    let slot = shared * size_of::<u64>();
    let mut completed = false;
    let mut failure = 0;
    while failure < 512 && !completed {
        f.ledger.fail_after(LedgerStep::Reserve, failure).expect("fault");
        let tracked = {
            let mut index = lock(&f.index);
            f.catalog().track(second.id(), &mut index, &mut |_| Ok(()))
        };
        f.ledger.clear_faults();
        match tracked {
            Ok(()) => completed = true,
            Err(error) => {
                assert!(error.is_alloc(), "{error}");
                let catalog = f.catalog();
                let bytes = catalog.metadata_bytes();
                assert!(catalog.size() == 1 && bytes >= metadata && bytes <= metadata + slot);
                assert_eq!(f.ledger.snapshot().total_bytes - baseline, bytes - metadata);
                catalog.records_for_testing();
            }
        }
        failure += 1;
    }
    assert!(completed && f.catalog().size() == 2);
    f.catalog().records_for_testing();
    // Retiring the leaf frees its reference to the shared file; the bucket,
    // half full, keeps the slot and its charge.
    assert!(evict_one(&f));
    assert!(f.catalog().size() == 1 && f.catalog().metadata_bytes() == metadata + slot);
    f.catalog().records_for_testing();
}

/// One conversation's nested checkpoints share its first chunk files while
/// the earlier checkpoints stay alive: their buckets hold every checkpoint,
/// growing their arrays and charges by doubling, and shrink with
/// retirements (`PublishNested`). Returns the first checkpoint's
/// description.
fn publish_nested(
    f: &mut Tiered,
    history: &mut Vec<Arc<Checkpoint>>,
    checkpoints: usize,
    track: bool,
) -> Option<Arc<DiskDescription>> {
    let mut first = None;
    for _ in 0..checkpoints {
        f.append(8, 4);
        history.push(f.capture());
        let description = f.publish(history.last().expect("checkpoint"), track, None);
        first.get_or_insert(description);
    }
    first
}

/// The number of buckets a record's manifest references (`BucketsOf`).
fn buckets_of(manifest: &DiskManifest) -> usize {
    manifest
        .components
        .iter()
        .map(|component| {
            component.chunks.len()
                + usize::from(component.tail.is_some())
                + usize::from(component.private_state.is_some())
        })
        .sum()
}

/// A bucket is charged for its array's capacity, not its references: the
/// shared buckets of 17 references hold 32 slots, and retiring all but the
/// first checkpoint shrinks them back to one or two
/// (`CatalogBucketChargeFollowsCapacity`, Gufo #1929).
#[test]
fn catalog_bucket_charge_follows_capacity() {
    let slot = size_of::<u64>();
    let mut f = Tiered::new();
    let mut history = Vec::new();
    let first = publish_nested(&mut f, &mut history, 1, true).expect("first");
    let alone = f.catalog().metadata_bytes();
    publish_nested(&mut f, &mut history, 16, true);
    assert_eq!(f.catalog().size(), 17);
    f.catalog().records_for_testing();
    let _pin = first.pin().expect("pin");
    while f.catalog().size() > 1 {
        assert!(evict_one(&f));
    }
    f.catalog().records_for_testing();
    // Every bucket left holds the first checkpoint alone, in at most two
    // slots; a bucket that kept its peak array would hold 32.
    let buckets = buckets_of(first.manifest());
    let bytes = f.catalog().metadata_bytes();
    assert!(bytes >= alone && bytes <= alone + buckets * slot);
}

/// Recovery admits each bucket's growth where a reference finds it full. A
/// failure at any admission leaves the ledger as it was, and the catalog
/// that recovers counts what a catalog that tracked the same checkpoints
/// counts (`CatalogRecoveryAdmitsBucketGrowth`, Gufo #1929).
#[test]
fn catalog_recovery_admits_bucket_growth() {
    let mut f = Tiered::new();
    let mut history = Vec::new();
    publish_nested(&mut f, &mut history, 17, true);
    let tracked = f.catalog().metadata_bytes();
    let baseline = f.ledger.snapshot().total_bytes;
    let mut completed = false;
    let mut failures = 0;
    while failures < 4096 && !completed {
        {
            let mut index = PrefixIndex::new(&f.ledger).expect("index");
            f.ledger.fail_after(LedgerStep::Reserve, failures).expect("fault");
            let recovered =
                DiskCatalog::new(&f.ledger, f.disk.clone(), &mut index, u64::MAX, usize::MAX);
            f.ledger.clear_faults();
            match recovered {
                Ok(recovered) => {
                    completed = true;
                    assert!(recovered.size() == 17 && recovered.metadata_bytes() == tracked);
                    recovered.records_for_testing();
                }
                Err(error) => assert!(error.is_alloc(), "{error}"),
            }
        }
        assert_eq!(f.ledger.snapshot().total_bytes, baseline);
        failures += 1;
    }
    // 17 records, their buckets, and the growth of the shared buckets.
    assert!(completed && failures > 17);
}

/// The allowance pass counts the growth of full shared buckets in what a
/// publication adds. The third nested checkpoint doubles its shared buckets
/// from two slots to four; an allowance one byte short of the result fits
/// everything else that publication adds, so only that growth starts the
/// pass (`CatalogAllowanceCountsBucketGrowth`, Gufo #1929).
#[test]
fn catalog_allowance_counts_bucket_growth() {
    let mut history = Vec::new();
    let mut unbounded = Tiered::new();
    publish_nested(&mut unbounded, &mut history, 2, true);
    let before = unbounded.catalog().metadata_bytes();
    publish_nested(&mut unbounded, &mut history, 1, true);
    let after = unbounded.catalog().metadata_bytes();
    assert!(after > before);
    let mut f = Tiered::new();
    publish_nested(&mut f, &mut history, 2, false);
    let mut index = PrefixIndex::new(&f.ledger).expect("index");
    let mut catalog = DiskCatalog::new(&f.ledger, f.disk.clone(), &mut index, u64::MAX, after - 1)
        .expect("catalog");
    assert!(catalog.size() == 2 && catalog.metadata_bytes() == before);
    publish_nested(&mut f, &mut history, 1, false);
    let id = history.last().expect("checkpoint").id();
    let mut retired = 0;
    catalog
        .track(id, &mut index, &mut |_| {
            retired += 1;
            Ok(())
        })
        .expect("track");
    assert!(retired > 0 && catalog.find(id).is_some());
    assert!(catalog.metadata_bytes() <= catalog.metadata_allowance());
}

const METADATA_STATE: ComponentDescriptor = ComponentDescriptor::private(1, 1, 32);

/// Publishes a checkpoint that holds only its token list and one private
/// file of its own, `tiered_file(3, id, 0)`, so metadata dominates the way a
/// long conversation's does (Gufo #1329). Its compatibility digest starts
/// with `digest`.
fn publish_metadata(
    disk: &DiskStore,
    id: u64,
    tokens: &[Token],
    lineage: u64,
    digest: u8,
    purpose: CheckpointPurpose,
    input: &[u8],
) -> gufo_cache::Result<()> {
    let state = [0u8; 32];
    let file = tiered_file(3, id, 0);
    let mut compatibility: CompatibilityDigest = [0; 32];
    compatibility[0] = digest;
    let manifest = DiskManifest {
        checkpoint: CheckpointId(id),
        lineage: LineageId(lineage),
        compatibility,
        input: input.to_vec(),
        purpose,
        tokens: tokens.to_vec(),
        components: vec![DiskComponent {
            descriptor: METADATA_STATE,
            position: ComponentPosition::new(1, tokens.len() as Rows),
            private_state: Some(DiskPayload {
                file,
                bytes: state.len() as u64,
                checksum: disk_checksum(&state, 0),
            }),
            ..DiskComponent::default()
        }],
        ..DiskManifest::default()
    };
    let buffers = [DiskWriteBuffer { private_file: true, file, bytes: &state }];
    disk.publish(tiered_file(4, id, 0), &manifest, &buffers)
}

/// A store of [`publish_metadata`] checkpoints. Serving keeps a
/// checkpoint's tokens only in the catalog's and the index's tries:
/// `Separate`, released once tracked. `Manifest` keeps every token list in
/// the store, which grows quadratically with a conversation.
struct MetadataStore {
    ledger: ResourceLedger,
    disk: Arc<DiskStore>,
    index: PrefixIndex,
    _directory: tempfile::TempDir,
}

/// Tracks a publication and releases the store's tokens, as serving does.
fn track_released(
    catalog: &mut DiskCatalog,
    index: &mut PrefixIndex,
    disk: &DiskStore,
    id: u64,
    retired: &mut DiskEvictionVisitor<'_>,
) -> gufo_cache::Result<()> {
    catalog.track(CheckpointId(id), index, retired)?;
    disk.release_tokens(CheckpointId(id));
    Ok(())
}

impl MetadataStore {
    fn new(ram_bytes: usize) -> Self {
        Self::with_storage(ram_bytes, DiskTokenStorage::Separate)
    }

    fn with_storage(ram_bytes: usize, storage: DiskTokenStorage) -> Self {
        let ledger =
            ResourceLedger::new(ResourceLimits::new(ram_bytes * 2, ram_bytes, 16, 1 << 20));
        let directory = tempfile::Builder::new()
            .prefix("gufo-tiered-metadata-test-")
            .tempdir()
            .expect("temporary directory");
        let disk = Arc::new(
            DiskStore::open_with_token_storage(&ledger, directory.path(), 1 << 24, storage, None)
                .expect("disk store"),
        );
        let index = PrefixIndex::new(&ledger).expect("index");
        Self { ledger, disk, index, _directory: directory }
    }

    /// [`track_released`] in this store.
    fn track(
        &mut self,
        catalog: &mut DiskCatalog,
        id: u64,
        retired: &mut DiskEvictionVisitor<'_>,
    ) -> gufo_cache::Result<()> {
        track_released(catalog, &mut self.index, &self.disk, id, retired)
    }

    fn publish(&self, id: u64, tokens: &[Token], lineage: u64) -> gufo_cache::Result<()> {
        publish_metadata(&self.disk, id, tokens, lineage, 42, CheckpointPurpose::Prompt, &[])
    }

    fn metadata(&self) -> usize {
        self.ledger.snapshot().bytes[ResourceCategory::Metadata.index()]
    }

    /// A catalog of what the store recovered, under `allowance`.
    fn catalog(&mut self, allowance: usize) -> DiskCatalog {
        DiskCatalog::new(&self.ledger, self.disk.clone(), &mut self.index, u64::MAX, allowance)
            .expect("catalog")
    }

    fn open(&self, id: u64) -> bool {
        self.disk.open_snapshot(CheckpointId(id)).expect("open snapshot").is_some()
    }
}

/// Opens its gate when dropped.
struct OpenOnDrop(Gate);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// A visitor that records each retired checkpoint.
fn recorder(evicted: &mut Vec<u64>) -> impl FnMut(&DiskEviction) -> gufo_cache::Result<()> + '_ {
    |eviction| {
        evicted.push(eviction.description.manifest().checkpoint.0);
        Ok(())
    }
}

#[test]
fn disk_metadata_allowance_rule() {
    const MIB: usize = 1 << 20;
    assert_eq!(disk_metadata_allowance(0), usize::MAX);
    assert_eq!(disk_metadata_allowance(448 << 10), 16 * MIB);
    assert_eq!(disk_metadata_allowance(256 * MIB), 16 * MIB);
    assert_eq!(disk_metadata_allowance(1024 * MIB), 32 * MIB);
    assert_eq!(disk_metadata_allowance(2048 * MIB), 64 * MIB);
    assert_eq!(disk_metadata_allowance(32768 * MIB), 1024 * MIB);
}

#[test]
fn catalog_metadata_tracks_admission_and_retirement() {
    let mut s = MetadataStore::new(1 << 24);
    let tokens: Vec<Token> = (7..7 + 4096).collect();
    for id in 1..=4u64 {
        s.publish(id, &tokens[..id as usize * 512], 1).expect("publish");
    }
    let mut catalog = s.catalog(usize::MAX);
    s.disk.release_all_tokens();
    // The four nested token lists share one trie path: their unique tokens
    // count once, not 1 + 2 + 3 + 4 times.
    let unique = 4 * 512 * std::mem::size_of::<Token>();
    assert!(catalog.metadata_bytes() > unique);
    assert!(catalog.metadata_bytes() < unique + 4 * 2048 + 1024, "{}", catalog.metadata_bytes());
    // Retirement releases what the catalog counted for the entry, apart from
    // the store's entry slot, which stays as vector capacity, within the
    // bound the catalog assumes for the store's private availability record.
    // The ledger releases one more thing the catalog does not count: the
    // claim row of the entry's payload file, which this retirement was the
    // last owner of. CLAIM_ROW_BOUND bounds that row (`CLAIM_BYTES` in the
    // store) the way this test bounds every other store-side residue.
    const CLAIM_ROW_BOUND: usize = 1024;
    while catalog.size() != 0 {
        let counted = catalog.metadata_bytes();
        let charged = s.metadata();
        assert!(catalog.evict_one(&mut s.index, None).expect("evict").is_some());
        let released = charged - s.metadata();
        let uncounted = counted - catalog.metadata_bytes();
        let over = released.saturating_sub(uncounted);
        let under = uncounted.saturating_sub(released);
        assert!(over <= CLAIM_ROW_BOUND && under <= 128, "{released} {uncounted}");
    }
    assert_eq!(catalog.metadata_bytes(), 0);
}

#[test]
fn metadata_allowance_evicts_instead_of_filling_the_ledger() {
    // Checkpoint n holds n turns, each a prefix of the next; without the
    // allowance a store that keeps every token list (quadratic in the
    // conversation, as chunk references still are) outgrows the ledger's
    // metadata room.
    const TURN: usize = 2048;
    const TURNS: u64 = 8;
    const RAM: usize = 384 << 10;
    const ALLOWANCE: usize = 64 << 10;
    const CAPTURE: usize = 192 << 10;
    let conversation: Vec<Token> = (7..7 + (TURN * TURNS as usize) as Token).collect();
    for bounded in [false, true] {
        let mut s = MetadataStore::with_storage(RAM, DiskTokenStorage::Manifest);
        let mut catalog = s.catalog(if bounded { ALLOWANCE } else { usize::MAX });
        let mut evicted = Vec::new();
        let mut refused = false;
        for n in 1..=TURNS {
            if refused {
                break;
            }
            let tokens = &conversation[..n as usize * TURN];
            let admitted = (|| -> gufo_cache::Result<()> {
                s.publish(n, tokens, 1)?;
                catalog.track(CheckpointId(n), &mut s.index, &mut recorder(&mut evicted))?;
                // A RAM capture of fixed size must still be admitted.
                drop(s.ledger.reserve(ResourceCategory::Metadata, CAPTURE)?);
                Ok(())
            })();
            match admitted {
                Ok(()) => {}
                Err(error) if error.is_exhausted() => {
                    refused = true;
                    continue;
                }
                Err(error) => panic!("turn {n}: {error}"),
            }
            assert!(catalog.find(CheckpointId(n)).is_some());
            if bounded {
                assert!(
                    catalog.metadata_bytes() <= ALLOWANCE + std::mem::size_of_val(tokens) + 4096
                );
            }
        }
        if !bounded {
            assert!(refused && evicted.is_empty());
            continue;
        }
        assert!(!refused && !evicted.is_empty());
        // One conversation: covered intermediates retire oldest first. Its
        // first checkpoint has no prefix, so it ranks as a shared anchor and
        // outlives them; the leaf stays.
        let intermediates: Vec<u64> = evicted.iter().copied().filter(|&id| id != 1).collect();
        assert!(!intermediates.is_empty() && intermediates[0] == 2, "{evicted:?}");
        assert!(intermediates.is_sorted(), "{evicted:?}");
        assert!(evicted.windows(2).all(|pair| pair[0] != pair[1]), "{evicted:?}");
        assert!(
            evicted.iter().all(|&id| id < TURNS) && catalog.find(CheckpointId(TURNS)).is_some()
        );
        assert_eq!(catalog.size() + evicted.len(), TURNS as usize);
    }
}

/// The tokens of single-checkpoint conversation `id`: 1024 tokens that
/// start with `id`.
fn conversation(id: u64) -> Vec<Token> {
    let mut tokens: Vec<Token> = (7..7 + 1024).collect();
    tokens[0] = id as Token;
    tokens
}

fn publish_conversation(s: &MetadataStore, id: u64) {
    s.publish(id, &conversation(id), id).expect("publish");
}

/// Publishes `count` single-checkpoint conversations of 1024 tokens and
/// returns an allowance that holds them with 256 bytes to spare.
fn publish_conversations(s: &mut MetadataStore, count: u64) -> usize {
    for id in 1..=count {
        publish_conversation(s, id);
    }
    s.catalog(usize::MAX).metadata_bytes() + 256
}

#[test]
fn metadata_allowance_keeps_the_new_publication() {
    // Restored conversations rank above a fresh publication, so retiring
    // after tracking would delete the checkpoint just written.
    let mut s = MetadataStore::new(1 << 24);
    let allowance = publish_conversations(&mut s, 4);
    let mut catalog = s.catalog(allowance);
    s.disk.release_all_tokens();
    assert!(catalog.size() == 4 && catalog.metadata_bytes() <= allowance);
    for id in 1..=4 {
        catalog.touch(CheckpointId(id)).expect("touch");
    }
    let mut evicted = Vec::new();
    // The pass retires to an eighth of the allowance below it: two entries.
    publish_conversation(&s, 5);
    s.track(&mut catalog, 5, &mut |eviction| {
        assert!(eviction.reused);
        evicted.push(eviction.description.manifest().checkpoint.0);
        Ok(())
    })
    .expect("track");
    assert_eq!(evicted, [1, 2]);
    assert!(catalog.find(CheckpointId(5)).is_some() && s.open(5));
    assert!(catalog.metadata_bytes() <= allowance);
    // That slack admits the next publication without a pass.
    publish_conversation(&s, 6);
    s.track(&mut catalog, 6, &mut recorder(&mut evicted)).expect("track");
    assert!(evicted.len() == 2 && catalog.size() == 4);
    // Known limitation: conversations restored within one disk turnover rank
    // above every unrestored one, so the next pass retires the two fresh
    // conversations before the restored ones.
    publish_conversation(&s, 7);
    s.track(&mut catalog, 7, &mut recorder(&mut evicted)).expect("track");
    assert_eq!(evicted, [1, 2, 5, 6]);
    for id in [3, 4, 7] {
        assert!(catalog.find(CheckpointId(id)).is_some());
    }
}

#[test]
fn metadata_allowance_pass_failures() {
    let mut s = MetadataStore::new(1 << 24);
    let allowance = publish_conversations(&mut s, 4);
    let mut catalog = s.catalog(allowance);
    s.disk.release_all_tokens();
    let mut evicted = Vec::new();
    // A busy store ends the pass; the publication is still tracked.
    publish_conversation(&s, 5);
    {
        let (entered, release) = (Gate::new(), Gate::new());
        {
            let (entered, release) = (entered.clone(), release.clone());
            s.disk.set_crash_hook(Box::new(move |step| {
                if step == DiskPublicationStep::PayloadWritten {
                    entered.open();
                    release.wait();
                }
            }));
        }
        let disk = &s.disk;
        std::thread::scope(|scope| {
            let writer = scope.spawn(move || {
                publish_metadata(disk, 6, &conversation(6), 6, 42, CheckpointPurpose::Prompt, &[])
            });
            entered.wait();
            // Released on unwind too, so a failing track cannot leave the
            // scope waiting for the blocked writer.
            let released = OpenOnDrop(release);
            let tracked =
                track_released(&mut catalog, &mut s.index, disk, 5, &mut recorder(&mut evicted));
            drop(released);
            writer.join().expect("writer").expect("publish");
            tracked.expect("track");
        });
        s.disk.set_crash_hook(Box::new(|_| {}));
    }
    assert!(evicted.is_empty() && catalog.find(CheckpointId(5)).is_some() && catalog.size() == 5);
    assert!(catalog.metadata_bytes() > allowance);
    // A failure during the pass ends it; the publication is still tracked.
    let mut thrown = false;
    s.track(&mut catalog, 6, &mut |eviction| {
        evicted.push(eviction.description.manifest().checkpoint.0);
        thrown = true;
        Err(Error::Runtime("visitor failed".into()))
    })
    .expect("track");
    assert!(thrown && evicted == [1]);
    assert!(catalog.find(CheckpointId(6)).is_some() && catalog.size() == 5);
    // A reader-pinned candidate is skipped and the next one retires.
    {
        let pin = catalog.find(CheckpointId(2)).expect("description").pin().expect("pin");
        assert!(pin.is_active());
        assert_eq!(
            catalog.fit_metadata(&mut s.index, &mut recorder(&mut evicted)).expect("fit"),
            2
        );
    }
    assert_eq!(evicted, [1, 3, 4]);
    assert!(catalog.find(CheckpointId(2)).is_some() && catalog.metadata_bytes() <= allowance);
    // Accounting stayed consistent through every failure.
    while catalog.evict_one(&mut s.index, None).expect("evict").is_some() {}
    assert!(catalog.size() == 0 && catalog.metadata_bytes() == 0);
}

#[test]
fn startup_fits_recovered_metadata() {
    let mut s = MetadataStore::new(1 << 24);
    let allowance = (publish_conversations(&mut s, 4) - 256) / 2;
    let mut catalog = s.catalog(allowance);
    s.disk.release_all_tokens();
    assert!(catalog.size() == 4 && catalog.metadata_bytes() > allowance);
    let mut seen = 0;
    let retired = catalog
        .fit_metadata(&mut s.index, &mut |_| {
            seen += 1;
            Ok(())
        })
        .expect("fit");
    // Two entries fit the allowance; the slack below it retires a third.
    assert!(retired == 3 && seen == retired && catalog.size() == 1);
    assert!(catalog.metadata_bytes() <= allowance);
    assert_eq!(catalog.fit_metadata(&mut s.index, &mut |_| Ok(())).expect("fit"), 0);
}

/// Tracking released tokens fails loudly, before the allowance pass retires
/// anything, and leaves the catalog as it was (Gufo #1476).
#[test]
fn catalog_track_requires_tokens() {
    let mut s = MetadataStore::new(1 << 24);
    let mut tokens: Vec<Token> = (7..7 + 64).collect();
    s.publish(1, &tokens, 1).expect("publish");
    let allowance = s.catalog(usize::MAX).metadata_bytes();
    let mut catalog = s.catalog(allowance + 16);
    s.disk.release_all_tokens();
    tokens[0] = 99;
    s.publish(2, &tokens, 2).expect("publish");
    s.disk.release_tokens(CheckpointId(2));
    let before = catalog.metadata_bytes();
    let tracked = catalog.track(CheckpointId(2), &mut s.index, &mut |_| Ok(()));
    assert!(matches!(tracked, Err(Error::Logic(_))), "{tracked:?}");
    assert!(catalog.size() == 1 && catalog.find(CheckpointId(1)).is_some());
    assert_eq!(catalog.metadata_bytes(), before);
    // A catalog over released tokens cannot be built either.
    let reopened = DiskCatalog::new(&s.ledger, s.disk.clone(), &mut s.index, u64::MAX, usize::MAX);
    assert!(matches!(reopened, Err(Error::Logic(_))));
}

/// The trie answers prefix questions about tracked publications without the
/// store's tokens: equal and strict prefixes, never longer, diverged,
/// untracked, retired or re-published ones. Quarantine is the pin's business.
#[test]
fn catalog_is_prefix_of() {
    let mut s = MetadataStore::new(1 << 24);
    let b: Vec<Token> = (7..7 + 150).collect();
    let a = &b[..100];
    let mut c = b[..120].to_vec();
    c[60] = 1; // diverges inside a's range
    let mut d = b[..100].to_vec();
    d.push(2); // diverges right after a
    s.publish(1, a, 1).expect("publish");
    s.publish(2, &b, 1).expect("publish");
    s.publish(3, &c, 2).expect("publish");
    s.publish(4, &d, 3).expect("publish");
    let mut catalog = s.catalog(usize::MAX);
    s.disk.release_all_tokens();
    let epoch = |catalog: &DiskCatalog, id| catalog.find(CheckpointId(id)).expect("found").epoch();
    let prefix = |catalog: &DiskCatalog, id, epoch, tokens: &[Token]| {
        catalog.is_prefix_of(CheckpointId(id), epoch, tokens).expect("prefix")
    };
    let one = epoch(&catalog, 1);
    assert!(prefix(&catalog, 1, one, a));
    assert!(prefix(&catalog, 1, one, &b));
    assert!(prefix(&catalog, 1, one, &d));
    assert!(!prefix(&catalog, 1, one, &c));
    assert!(!prefix(&catalog, 2, epoch(&catalog, 2), a));
    assert!(!prefix(&catalog, 2, epoch(&catalog, 2), &c));
    assert!(!prefix(&catalog, 4, epoch(&catalog, 4), &b));
    assert!(prefix(&catalog, 3, epoch(&catalog, 3), &c));
    assert!(!prefix(&catalog, 1, one + 100, &b));
    assert!(!prefix(&catalog, 9, 1, &b));
    assert!(prefix(&catalog, 1, one, &b[..100]));
    assert!(!prefix(&catalog, 1, one, &b[..99]));
    // A quarantined record still answers; its pin fails instead.
    let quarantined = epoch(&catalog, 3);
    catalog.invalidate(true, tiered_file(3, 3, 0), &mut s.index);
    assert!(prefix(&catalog, 3, quarantined, &c) && catalog.find(CheckpointId(3)).is_none());
    // Re-published under the same ID: only the new epoch and tokens answer.
    assert!(s.disk.retire(CheckpointId(1)).expect("retire"));
    let other = vec![5; 80];
    s.publish(1, &other, 1).expect("publish");
    s.track(&mut catalog, 1, &mut |_| Ok(())).expect("track");
    assert!(epoch(&catalog, 1) != one && !prefix(&catalog, 1, one, &b));
    assert!(prefix(&catalog, 1, epoch(&catalog, 1), &other));
    assert!(!prefix(&catalog, 1, epoch(&catalog, 1), &b));
    // Retired: no longer tracked. Each record answers its own epoch and
    // tokens until it leaves, so only retirement can turn the answer.
    let own: [&[Token]; 4] = [&other, &b, &c, &d];
    let epochs = [epoch(&catalog, 1), epoch(&catalog, 2), quarantined, epoch(&catalog, 4)];
    for id in 1..=4 {
        assert!(prefix(&catalog, id, epochs[id as usize - 1], own[id as usize - 1]));
    }
    while catalog.size() > 1 {
        catalog.evict_one(&mut s.index, None).expect("evict");
    }
    let survivor = catalog.rank_for_testing(&mut s.index).expect("rank")[0].id;
    for id in 1..=4 {
        assert_eq!(
            prefix(&catalog, id, epochs[id as usize - 1], own[id as usize - 1]),
            id == survivor
        );
    }
}

/// Token lists live once per digest, so a conversation's disk metadata
/// grows linearly with its checkpoints. A store that keeps every list grows
/// quadratically, as metadata_allowance_evicts_instead_of_filling_the_ledger
/// shows.
#[test]
fn disk_metadata_grows_linearly_with_checkpoints() {
    const TURN: usize = 512;
    let mut digest: CompatibilityDigest = [0; 32];
    digest[0] = 42;
    let measure = |turns: usize| {
        let mut s = MetadataStore::with_storage(1 << 24, DiskTokenStorage::Separate);
        s.index.register(vec![9], &[METADATA_STATE], Some(digest)).expect("register");
        let mut catalog = s.catalog(usize::MAX);
        let conversation: Vec<Token> = (7..7 + (turns * TURN) as Token).collect();
        let before = s.metadata();
        let mut entries = Vec::new();
        for n in 1..=turns as u64 {
            s.publish(n, &conversation[..n as usize * TURN], 1).expect("publish");
            catalog.track(CheckpointId(n), &mut s.index, &mut |_| Ok(())).expect("track");
            let description = catalog.find(CheckpointId(n)).expect("tracked");
            entries.push(s.index.insert_durable(&[9], description, 0).expect("index"));
            s.disk.release_tokens(CheckpointId(n));
        }
        let grown = s.metadata() - before;
        assert!(
            catalog.metadata_bytes()
                <= turns * 2048 + conversation.len() * std::mem::size_of::<Token>()
        );
        for entry in entries {
            s.index.erase(entry);
        }
        grown
    };
    let (grown, grown_twice) = (measure(4), measure(8));
    assert!(grown_twice <= grown * 22 / 10 + 4096, "{grown} {grown_twice}");
}

fn recovery_ledger() -> ResourceLedger {
    ResourceLedger::new(ResourceLimits::new(1 << 25, 1 << 24, 16, 1 << 20))
}

/// A restart where the allowance bound at shutdown: recovery hands each
/// manifest's tokens to the catalog's tries as it decodes, so it rebuilds
/// the shutdown catalog while holding one path and one manifest's tokens
/// beside it, instead of every retained checkpoint's token list.
#[test]
fn recovery_hands_tokens_to_the_catalog() {
    const TURN: usize = 1024;
    const TURNS: u64 = 20;
    const ALLOWANCE: usize = 92 << 10;
    let mut digest: CompatibilityDigest = [0; 32];
    digest[0] = 42;
    let conversation: Vec<Token> = (7..7 + TURN as Token * TURNS as Token).collect();
    let directory = tempfile::Builder::new()
        .prefix("gufo-tiered-recovery-test-")
        .tempdir()
        .expect("temporary directory");
    let path = directory.path();
    let mut evicted = 0;
    let shutdown_bytes;
    {
        let ledger = recovery_ledger();
        let disk = Arc::new(
            DiskStore::open_with_token_storage(
                &ledger,
                path,
                1 << 24,
                DiskTokenStorage::Separate,
                None,
            )
            .expect("disk store"),
        );
        let mut index = PrefixIndex::new(&ledger).expect("index");
        let mut catalog = DiskCatalog::new(&ledger, disk.clone(), &mut index, u64::MAX, ALLOWANCE)
            .expect("catalog");
        for n in 1..=TURNS {
            let tokens = &conversation[..n as usize * TURN];
            publish_metadata(&disk, n, tokens, 1, 42, CheckpointPurpose::Prompt, &[])
                .expect("publish");
            catalog
                .track(CheckpointId(n), &mut index, &mut |_| {
                    evicted += 1;
                    Ok(())
                })
                .expect("track");
            disk.release_tokens(CheckpointId(n));
        }
        shutdown_bytes = catalog.metadata_bytes();
    }
    assert!(evicted > 0);
    let metadata_peak =
        |ledger: &ResourceLedger| ledger.snapshot().peak_bytes[ResourceCategory::Metadata.index()];
    let (mut retained, mut retained_tokens, mut deepest) = (0usize, 0usize, 0usize);
    let manifest_peak;
    {
        let ledger = recovery_ledger();
        let disk = Arc::new(DiskStore::open(&ledger, path, 1 << 24).expect("disk store"));
        for entry in disk.entries() {
            let bytes = entry.token_count() as usize * std::mem::size_of::<Token>();
            retained += 1;
            retained_tokens += bytes;
            deepest = deepest.max(bytes);
        }
        let mut index = PrefixIndex::new(&ledger).expect("index");
        let _catalog = DiskCatalog::new(&ledger, disk.clone(), &mut index, u64::MAX, ALLOWANCE)
            .expect("catalog");
        manifest_peak = metadata_peak(&ledger);
    }
    // The directory holds more than one checkpoint's token list.
    assert!(retained > 1 && manifest_peak > retained_tokens);
    let ledger = recovery_ledger();
    let mut recovered = DiskCatalogTokens::new(&ledger);
    let disk = Arc::new(
        DiskStore::open_with_token_storage(
            &ledger,
            path,
            1 << 24,
            DiskTokenStorage::Separate,
            Some(&mut recovered.sink()),
        )
        .expect("disk store"),
    );
    assert_eq!(recovered.token_bytes(), deepest);
    let mut index = PrefixIndex::new(&ledger).expect("index");
    index.register(vec![9], &[METADATA_STATE], Some(digest)).expect("register");
    let catalog = DiskCatalog::with_recovered_tokens(
        &ledger,
        disk.clone(),
        &mut index,
        u64::MAX,
        ALLOWANCE,
        &mut recovered,
    )
    .expect("catalog");
    assert_eq!(catalog.size(), retained);
    // Recovery rebuilds the shutdown catalog exactly.
    assert_eq!(catalog.metadata_bytes(), shutdown_bytes);
    // Peak: the rebuilt catalog, its shared path, one manifest being decoded
    // and the store's entry slots; below what manifests holding every list
    // need.
    let peak = metadata_peak(&ledger);
    assert!(peak <= shutdown_bytes + 2 * deepest + retained * 1024 + 8192, "{peak}");
    assert!(peak < manifest_peak, "{peak} {manifest_peak}");
    // The index rebuilds every recovered path from the trie.
    for entry in disk.entries() {
        let id = entry.manifest().checkpoint;
        assert!(disk.tokens(id, 0).is_empty());
        let visited = catalog
            .visit_tokens(id, &mut |tokens| {
                assert_eq!(tokens, &conversation[..entry.token_count() as usize]);
                let description = catalog.find(id).expect("tracked");
                index.insert_durable_tokens(&[9], description, tokens, 0).expect("index");
            })
            .expect("visit");
        assert!(visited);
    }
    let lookup =
        index.lookup(&PrefixQuery::new(vec![9], &conversation, Vec::new())).expect("lookup");
    assert!(
        lookup.selected.is_some_and(|selected| selected.boundary == conversation.len() as Rows)
    );
}

/// Recovered tokens attach by store epoch, which another store reuses: a
/// catalog over another store refuses them rather than track a wrong path.
#[test]
fn catalog_refuses_another_stores_tokens() {
    let tokens: Vec<Token> = (7..107).collect();
    let recovered_from = tempfile::Builder::new()
        .prefix("gufo-tiered-recovered-test-")
        .tempdir()
        .expect("temporary directory");
    let separate = |ledger: &ResourceLedger, path: &std::path::Path| {
        DiskStore::open_with_token_storage(ledger, path, 1 << 24, DiskTokenStorage::Separate, None)
            .expect("disk store")
    };
    {
        let ledger = recovery_ledger();
        let disk = separate(&ledger, recovered_from.path());
        publish_metadata(&disk, 1, &tokens, 1, 42, CheckpointPurpose::Prompt, &[])
            .expect("publish");
    }
    // The same epoch under another checkpoint, the same checkpoint with
    // other tokens, then the same checkpoint and tokens under another
    // digest.
    for (id, count, published_digest) in [(2u64, 100usize, 42u8), (1, 60, 42), (1, 100, 43)] {
        let ledger = recovery_ledger();
        let mut recovered = DiskCatalogTokens::new(&ledger);
        let source = DiskStore::open_with_token_storage(
            &ledger,
            recovered_from.path(),
            1 << 24,
            DiskTokenStorage::Separate,
            Some(&mut recovered.sink()),
        )
        .expect("disk store");
        let recovered_epoch = source.entries()[0].epoch();
        let other = tempfile::Builder::new()
            .prefix("gufo-tiered-other-test-")
            .tempdir()
            .expect("temporary directory");
        let disk = Arc::new(separate(&ledger, other.path()));
        publish_metadata(
            &disk,
            id,
            &tokens[..count],
            1,
            published_digest,
            CheckpointPurpose::Prompt,
            &[],
        )
        .expect("publish");
        assert_eq!(disk.entries()[0].epoch(), recovered_epoch);
        let mut index = PrefixIndex::new(&ledger).expect("index");
        let catalog = DiskCatalog::with_recovered_tokens(
            &ledger,
            disk.clone(),
            &mut index,
            u64::MAX,
            usize::MAX,
            &mut recovered,
        );
        assert!(matches!(catalog, Err(Error::Logic(_))), "{id} {count} {published_digest}");
    }
}

/// Durable-only generated frontiers keep their tokens only in the index
/// tree; the visit rebuilds them, in entry order, across edge splits and
/// merges.
#[test]
fn visit_generated_rebuilds_durable_only_paths() {
    let mut f = Tiered::with_storage(DiskTokenStorage::Separate);
    let identity = f.compatibility();
    let mut checkpoints = Vec::new();
    let mut entries = Vec::new();
    for _ in 0..2 {
        f.append(16, 12);
        let checkpoint = f.capture_as(CheckpointPurpose::Generated);
        let durable = f.publish(&checkpoint, true, None);
        let entry =
            f.index().insert_checkpoint(checkpoint.clone(), f.resident(), 0).expect("index");
        f.index().attach_durable(entry, durable).expect("attach");
        checkpoints.push(checkpoint);
        entries.push(entry);
    }
    f.disk.release_all_tokens();
    for &entry in &entries {
        f.index().drop_resident(entry);
    }
    let visit = |f: &Tiered| {
        let index = f.index();
        let mut seen: Vec<Vec<Token>> = Vec::new();
        index.visit_generated(&identity, &mut |tokens, _input| {
            // Reentrant lookups stay valid.
            let _ =
                index.cached_prefix_tokens(&PrefixQuery::new(identity.clone(), tokens, Vec::new()));
            seen.push(tokens.to_vec());
        });
        seen
    };
    let expected = vec![checkpoints[0].tokens().to_vec(), checkpoints[1].tokens().to_vec()];
    assert_eq!(visit(&f), expected);
    // A frontier diverging inside the first path splits its edge.
    let mut fork = checkpoints[0].tokens()[..10].to_vec();
    fork.push(1);
    let live = f
        .index()
        .insert_live(LiveFrontier {
            tokens: fork,
            compatibility: identity.clone(),
            available: true,
            ..LiveFrontier::default()
        })
        .expect("live frontier");
    assert_eq!(visit(&f), expected);
    // Erasing it merges the edge back.
    f.index().erase(live);
    assert_eq!(visit(&f), expected);
    // Alignment is best effort: a full ledger skips rebuilt paths.
    f.ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
    assert!(visit(&f).is_empty());
    f.ledger.clear_faults();
    assert_eq!(visit(&f), expected);
}

/// A RAM checkpoint attaches its durable copy by comparing tokens, so it
/// fails loudly once the store released them; a durable record needs none.
#[test]
fn attach_durable_rejects_released_tokens() {
    let mut f = Tiered::with_storage(DiskTokenStorage::Separate);
    let identity = f.compatibility();
    f.append(16, 12);
    let checkpoint = f.capture();
    let durable = f.publish(&checkpoint, true, None);
    let entry = f.index().insert_checkpoint(checkpoint.clone(), f.resident(), 0).expect("index");
    f.disk.release_all_tokens();
    let attached = f.index().attach_durable(entry, durable.clone());
    assert!(matches!(attached, Err(Error::InvalidArgument(_))), "{attached:?}");
    assert!(!f.index().is_durable(entry));
    let inserted = f.index().insert_durable(&identity, durable.clone(), 0);
    assert!(matches!(inserted, Err(Error::InvalidArgument(_))), "{inserted:?}");
    // With the tokens attested, the durable record indexes and re-attaches.
    let tokens = f.tokens.clone();
    let durable_entry =
        f.index().insert_durable_tokens(&identity, durable.clone(), &tokens, 0).expect("index");
    f.index().attach_durable(durable_entry, durable.clone()).expect("attach");
    assert!(f.index().is_durable(durable_entry));
    // Attested tokens must match the publication's count.
    let inserted = f.index().insert_durable_tokens(&identity, durable, &tokens[..3], 0);
    assert!(matches!(inserted, Err(Error::InvalidArgument(_))), "{inserted:?}");
}

/// What the token-list ranking reads from one checkpoint's manifest, and
/// whether the test quarantined it since the store last opened.
#[derive(Debug, Clone)]
struct OracleCheckpoint {
    tokens: Vec<Token>,
    lineage: u64,
    input: Identity,
    digest: u8,
    purpose: CheckpointPurpose,
    invalid: bool,
}

/// A valid checkpoint of `tokens` whose input identity is the single byte
/// `input`.
fn oracle_checkpoint(
    tokens: &[Token],
    lineage: u64,
    input: u8,
    digest: u8,
    purpose: CheckpointPurpose,
) -> OracleCheckpoint {
    OracleCheckpoint {
        tokens: tokens.to_vec(),
        lineage,
        input: vec![input],
        digest,
        purpose,
        invalid: false,
    }
}

type OracleModel = BTreeMap<u64, OracleCheckpoint>;

/// Verbatim copy of the disk catalog's token-list ranking (`below`, branch
/// counting and `order`) as Gufo #1471 left it, over the model. Clocks and
/// unique payload bytes come from the catalog's records; they read no
/// tokens.
fn oracle_below(a: &OracleCheckpoint, b: &OracleCheckpoint) -> bool {
    a.digest == b.digest
        && (a.input == b.input || a.lineage == b.lineage)
        && a.tokens.len() < b.tokens.len()
        && b.tokens[..a.tokens.len()] == a.tokens[..]
}

/// Returns the records with the model's validity and the oracle's branch
/// and order.
fn oracle_rank(
    mut ranks: Vec<DiskCatalogRankForTesting>,
    model: &OracleModel,
    admitted: u64,
    turnover: u64,
) -> Vec<DiskCatalogRankForTesting> {
    assert_eq!(ranks.len(), model.len());
    let checkpoints: Vec<&OracleCheckpoint> = ranks.iter().map(|rank| &model[&rank.id]).collect();
    for (rank, checkpoint) in ranks.iter_mut().zip(&checkpoints) {
        rank.invalid = checkpoint.invalid;
        rank.branch = 0;
    }
    for i in 0..ranks.len() {
        if ranks[i].invalid {
            continue;
        }
        let manifest = checkpoints[i];
        for j in 0..i {
            if ranks[j].invalid {
                continue;
            }
            let peer_manifest = checkpoints[j];
            let same_branch = match manifest.tokens.len().cmp(&peer_manifest.tokens.len()) {
                std::cmp::Ordering::Equal => {
                    peer_manifest.digest == manifest.digest
                        && peer_manifest.tokens == manifest.tokens
                }
                std::cmp::Ordering::Less => oracle_below(manifest, peer_manifest),
                std::cmp::Ordering::Greater => oracle_below(peer_manifest, manifest),
            };
            if same_branch {
                ranks[i].branch += 1;
                ranks[j].branch += 1;
            }
        }
    }
    let fresh = |at: Option<u64>| at.is_some_and(|at| admitted - at < turnover);
    let mut orders = Vec::new();
    for (record, manifest) in ranks.iter().zip(&checkpoints) {
        let mut recency = record.used;
        let mut reused = fresh(record.reused_at);
        let (mut covered, mut rooted) = (false, false);
        let mut fork = manifest.purpose == CheckpointPurpose::Learned;
        let mut next = None;
        let mut newer = 0;
        for (peer, peer_manifest) in ranks.iter().zip(&checkpoints) {
            if peer.invalid {
                continue;
            }
            if oracle_below(peer_manifest, manifest) {
                rooted = true;
                if peer_manifest.purpose != CheckpointPurpose::Learned
                    && peer.branch == record.branch
                {
                    recency = recency.max(peer.published);
                }
            }
            if !oracle_below(manifest, peer_manifest) {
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
        orders.push([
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
            record.id,
        ]);
    }
    for (rank, order) in ranks.iter_mut().zip(orders) {
        rank.order = order;
    }
    ranks
}

/// Ranked records, best candidate first.
fn sorted(ranks: &[DiskCatalogRankForTesting]) -> Vec<&DiskCatalogRankForTesting> {
    let mut sorted: Vec<_> = ranks.iter().collect();
    sorted.sort_by_key(|rank| rank.order);
    sorted
}

/// An index-only live frontier of the oracle store.
struct OracleLive {
    digest: u8,
    tokens: Vec<Token>,
    entry: IndexEntryId,
}

/// The layers a restart reopens, dropped in this order: the catalog flushes
/// use history first, and the store releases its directory last.
struct OracleLayers {
    catalog: DiskCatalog,
    index: PrefixIndex,
    disk: Arc<DiskStore>,
}

fn opened(layers: &mut Option<OracleLayers>) -> &mut OracleLayers {
    layers.as_mut().expect("open oracle store")
}

/// A restartable store of metadata checkpoints, each with a private file of
/// its own, and the token lists the catalog ranks them by. Its prefix index
/// holds what the server's would: every durable checkpoint, inserted on
/// publication and on startup, and index-only live frontiers that split and
/// extend the catalog's token paths.
struct OracleStore {
    layers: Option<OracleLayers>,
    ledger: ResourceLedger,
    directory: tempfile::TempDir,
    turnover: u64,
    allowance: usize,
    model: OracleModel,
    live: Vec<OracleLive>,
    index_baseline: usize,
    next_id: u64,
    /// Full-ledger retirements whose index record leaves a record-less
    /// unary node, which the index cannot merge without headroom.
    unmerged: usize,
    /// `Separate` runs as serving does: recovery hands its tokens to the
    /// catalog, and each publication releases the store's copy once
    /// indexed.
    storage: DiskTokenStorage,
}

impl OracleStore {
    fn new(turnover: u64, storage: DiskTokenStorage) -> Self {
        let directory = tempfile::Builder::new()
            .prefix("gufo-tiered-oracle-test-")
            .tempdir()
            .expect("temporary directory");
        let mut s = Self {
            layers: None,
            ledger: ResourceLedger::new(ResourceLimits::new(1 << 26, 1 << 25, 16, 1 << 20)),
            directory,
            turnover,
            allowance: usize::MAX,
            model: OracleModel::new(),
            live: Vec::new(),
            index_baseline: 0,
            next_id: 1,
            unmerged: 0,
            storage,
        };
        s.open();
        s
    }

    fn layers(&self) -> &OracleLayers {
        self.layers.as_ref().expect("open oracle store")
    }

    fn open(&mut self) {
        let mut recovered = (self.storage == DiskTokenStorage::Separate)
            .then(|| DiskCatalogTokens::new(&self.ledger));
        let path = self.directory.path();
        let disk = Arc::new(
            match recovered.as_mut() {
                Some(recovered) => DiskStore::open_with_token_storage(
                    &self.ledger,
                    path,
                    1 << 24,
                    self.storage,
                    Some(&mut recovered.sink()),
                ),
                None => DiskStore::open_with_token_storage(
                    &self.ledger,
                    path,
                    1 << 24,
                    self.storage,
                    None,
                ),
            }
            .expect("disk store"),
        );
        let mut index = PrefixIndex::new(&self.ledger).expect("index");
        for digest in [42u8, 43] {
            let mut compatibility: CompatibilityDigest = [0; 32];
            compatibility[0] = digest;
            index.register(vec![digest], &[METADATA_STATE], Some(compatibility)).expect("register");
        }
        self.index_baseline = index.metadata_bytes();
        let catalog = match recovered.as_mut() {
            Some(recovered) => DiskCatalog::with_recovered_tokens(
                &self.ledger,
                disk.clone(),
                &mut index,
                self.turnover,
                self.allowance,
                recovered,
            ),
            None => DiskCatalog::new(
                &self.ledger,
                disk.clone(),
                &mut index,
                self.turnover,
                self.allowance,
            ),
        }
        .expect("catalog");
        drop(recovered);
        self.layers = Some(OracleLayers { catalog, index, disk });
        // As the server starts: fit the allowance with one ranking, then
        // index what remains, from the catalog's trie once the store holds
        // no tokens.
        let ranks = self.check();
        let mut retired = Vec::new();
        let layers = opened(&mut self.layers);
        layers.catalog.fit_metadata(&mut layers.index, &mut recorder(&mut retired)).expect("fit");
        self.retired(&ranks, &retired);
        let layers = opened(&mut self.layers);
        for (&id, checkpoint) in &self.model {
            let identity = [checkpoint.digest];
            let id = CheckpointId(id);
            if self.storage == DiskTokenStorage::Manifest {
                let description = layers.catalog.find(id).expect("recovered");
                layers.index.insert_durable(&identity, description, 0).expect("index");
                continue;
            }
            let (catalog, index) = (&layers.catalog, &mut layers.index);
            let visited = catalog
                .visit_tokens(id, &mut |tokens| {
                    let description = catalog.find(id).expect("recovered");
                    index.insert_durable_tokens(&identity, description, tokens, 0).expect("index");
                })
                .expect("visit");
            assert!(visited);
        }
        self.check();
    }

    /// Flushes use history and reopens every layer over the same directory,
    /// under a new metadata allowance.
    fn restart(&mut self, metadata_allowance: usize) {
        self.layers = None;
        self.live.clear();
        for checkpoint in self.model.values_mut() {
            checkpoint.invalid = false;
        }
        self.allowance = metadata_allowance;
        self.open();
    }

    /// Ranks and reconciles, and checks every record against the oracle.
    fn check(&mut self) -> Vec<DiskCatalogRankForTesting> {
        let layers = opened(&mut self.layers);
        let ranks = layers.catalog.rank_for_testing(&mut layers.index).expect("rank");
        let expected = oracle_rank(
            ranks.clone(),
            &self.model,
            layers.catalog.admitted_bytes_for_testing(),
            self.turnover,
        );
        for (rank, expected) in ranks.iter().zip(&expected) {
            assert_eq!(rank.invalid, expected.invalid, "checkpoint {}", rank.id);
            assert_eq!(rank.branch, expected.branch, "checkpoint {}", rank.id);
            assert_eq!(rank.order, expected.order, "checkpoint {}", rank.id);
        }
        ranks
    }

    /// The oracle's ranking of the records as they stand, without ranking
    /// or reconciling them in the catalog first.
    fn predict(&self) -> Vec<DiskCatalogRankForTesting> {
        let catalog = &self.layers().catalog;
        oracle_rank(
            catalog.records_for_testing(),
            &self.model,
            catalog.admitted_bytes_for_testing(),
            self.turnover,
        )
    }

    /// A metadata pass ranks once, then retires along that ranking.
    fn retired(&mut self, ranks: &[DiskCatalogRankForTesting], retired: &[u64]) {
        let sorted = sorted(ranks);
        assert!(retired.len() <= sorted.len());
        for (&id, rank) in retired.iter().zip(&sorted) {
            assert_eq!(id, rank.id);
            self.model.remove(&id);
        }
    }

    fn publish(&mut self, checkpoint: OracleCheckpoint) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        publish_metadata(
            &self.layers().disk,
            id,
            &checkpoint.tokens,
            checkpoint.lineage,
            checkpoint.digest,
            checkpoint.purpose,
            &checkpoint.input,
        )
        .expect("publish");
        let ranks = self.check();
        let mut retired = Vec::new();
        let layers = opened(&mut self.layers);
        layers
            .catalog
            .track(CheckpointId(id), &mut layers.index, &mut recorder(&mut retired))
            .expect("track");
        self.retired(&ranks, &retired);
        // As the server does once a publication with no RAM copy completes.
        let layers = opened(&mut self.layers);
        let description = layers.catalog.find(CheckpointId(id)).expect("tracked");
        layers.index.insert_durable(&[checkpoint.digest], description, 0).expect("index");
        layers.disk.release_tokens(CheckpointId(id));
        self.model.insert(id, checkpoint);
        self.check();
        id
    }

    fn add_live(&mut self, digest: u8, tokens: Vec<Token>) {
        let count = tokens.len() as Rows;
        let entry = opened(&mut self.layers)
            .index
            .insert_live(LiveFrontier {
                location: BorrowedLocation {
                    slot: SlotId(self.live.len() as u64 + 1),
                    generation: 1,
                },
                tokens: tokens.clone(),
                compatibility: vec![digest],
                input: Identity::new(),
                positions: vec![ComponentPosition::new(1, count)],
                available: true,
            })
            .expect("live frontier");
        self.live.push(OracleLive { digest, tokens, entry });
    }

    fn touch(&mut self, id: u64) {
        opened(&mut self.layers).catalog.touch(CheckpointId(id)).expect("touch");
        self.check();
    }

    /// Quarantines through the catalog, or in the store alone, which the
    /// catalog learns of only when it next ranks.
    fn quarantine(&mut self, id: u64, store_only: bool) {
        let layers = opened(&mut self.layers);
        if store_only {
            let description =
                layers.disk.describe(CheckpointId(id)).expect("describe").expect("described");
            layers.disk.invalidate(CheckpointId(id), description.epoch());
        } else {
            layers.catalog.invalidate(true, tiered_file(3, id, 0), &mut layers.index);
        }
        self.model.get_mut(&id).expect("modelled").invalid = true;
    }

    /// Whether erasing `id`'s index record leaves a record-less node with a
    /// single child: the index's other records, at `id`'s tokens, continue
    /// with one next token and none ends there.
    fn leaves_unary_node(&self, id: u64) -> bool {
        let retired = &self.model[&id];
        if retired.invalid || retired.tokens.is_empty() {
            return false;
        }
        let mut next = BTreeSet::new();
        let mut ends = |digest: u8, tokens: &[Token]| {
            if digest != retired.digest
                || tokens.len() < retired.tokens.len()
                || tokens[..retired.tokens.len()] != retired.tokens[..]
            {
                return false;
            }
            if tokens.len() == retired.tokens.len() {
                return true;
            }
            next.insert(tokens[retired.tokens.len()]);
            false
        };
        for (&peer_id, peer) in &self.model {
            if peer_id != id && !peer.invalid && ends(peer.digest, &peer.tokens) {
                return false;
            }
        }
        for frontier in &self.live {
            if ends(frontier.digest, &frontier.tokens) {
                return false;
            }
        }
        next.len() == 1
    }

    /// Retires the oracle's best candidate, or the next one while a reader
    /// pins it. A full ledger must not change what retires. Unless
    /// `rank_first` checks the ranking first, the catalog's own retirement
    /// is the first to rank and reconcile.
    fn evict(&mut self, pin_first: bool, full_ledger: bool, rank_first: bool) {
        let ranks = if rank_first { self.check() } else { self.predict() };
        let sorted = sorted(&ranks);
        assert!(!sorted.is_empty());
        let mut pin = None;
        let mut expected = sorted[0];
        if pin_first {
            let pinned = sorted.iter().position(|rank| !rank.invalid).expect("a valid candidate");
            assert!(sorted.len() > 1);
            let held = self
                .layers()
                .catalog
                .find(CheckpointId(sorted[pinned].id))
                .expect("pinnable")
                .pin()
                .expect("pin");
            assert!(held.is_active());
            pin = Some(held);
            expected = if pinned == 0 { sorted[1] } else { sorted[0] };
        }
        let mut occupied = None;
        if full_ledger {
            self.unmerged += usize::from(self.leaves_unary_node(expected.id));
            let spare = self.ledger.limits().ram_bytes - self.ledger.snapshot().ram_bytes;
            occupied = Some(
                self.ledger
                    .reserve(ResourceCategory::Metadata, spare)
                    .and_then(|mut reservation| reservation.convert())
                    .expect("occupy"),
            );
        }
        let layers = opened(&mut self.layers);
        let eviction = layers.catalog.evict_one(&mut layers.index, None).expect("evict");
        drop(occupied);
        let eviction = eviction.expect("a retirement");
        assert_eq!(eviction.description.manifest().checkpoint.0, expected.id);
        assert_eq!(eviction.superseded, expected.order[0] == 0);
        assert_eq!(eviction.reused, expected.order[0] == 2);
        self.model.remove(&expected.id);
        self.check();
        drop(pin);
    }
}

/// `std::mt19937_64`, so seed 1329 draws the conversations Gufo's
/// `EvictionOrderMatchesTokenOracle` draws.
struct Mt19937_64 {
    state: [u64; 312],
    index: usize,
}

impl Mt19937_64 {
    fn new(seed: u64) -> Self {
        let mut state = [0u64; 312];
        state[0] = seed;
        for i in 1..312 {
            let previous = state[i - 1];
            state[i] = 6_364_136_223_846_793_005u64
                .wrapping_mul(previous ^ (previous >> 62))
                .wrapping_add(i as u64);
        }
        Self { state, index: 312 }
    }

    fn next(&mut self) -> u64 {
        if self.index == 312 {
            for i in 0..312 {
                let bits = (self.state[i] & 0xFFFF_FFFF_8000_0000)
                    | (self.state[(i + 1) % 312] & 0x7FFF_FFFF);
                let mut twisted = bits >> 1;
                if bits & 1 != 0 {
                    twisted ^= 0xB502_6F5A_A966_19E9;
                }
                self.state[i] = self.state[(i + 156) % 312] ^ twisted;
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^ (x >> 43)
    }

    /// `random() % n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// `prefix` and a turn of 8 to 31 random tokens.
fn oracle_turn(random: &mut Mt19937_64, prefix: &[Token]) -> Vec<Token> {
    let mut tokens = prefix.to_vec();
    let count = 8 + random.next() % 24;
    for _ in 0..count {
        tokens.push((random.next() % 50000) as Token);
    }
    tokens
}

fn oracle_purpose(random: &mut Mt19937_64) -> CheckpointPurpose {
    use CheckpointPurpose as P;
    [P::Prompt, P::Generated, P::Learned, P::Grid][random.below(4)]
}

/// Disk eviction ranks by token prefixes. Compare every record's branch
/// count and full order, and every retirement, with a token-list model
/// across forks, equal tokens under other ids, inputs, lineages and digests,
/// every purpose, quarantine in the catalog and in the store alone, reuse
/// within and past a turnover, pins, a full ledger, metadata passes along
/// one ranking and a restart over a reopened store, while the prefix index
/// holds the same checkpoints and live frontiers (Gufo #1474). Each store
/// mode runs it: `Separate` holds tokens only in the tries, as serving does
/// (Gufo #1476).
fn eviction_order_matches_token_oracle_in(storage: DiskTokenStorage) {
    use CheckpointPurpose as P;
    let mut check = Mt19937_64::new(5489);
    let tenth_thousand = (0..10_000).map(|_| check.next()).last();
    assert_eq!(tenth_thousand, Some(9_981_545_732_273_789_042), "std::mt19937_64");

    // Each checkpoint adds 32 unique payload bytes: reuse lasts six of them.
    let mut s = OracleStore::new(6 * 32, storage);
    let mut random = Mt19937_64::new(1329);
    let random = &mut random;
    let system = oracle_turn(random, &[]);
    // Conversation 1: a learned system prompt, then four generated turns,
    // so early turns are superseded, and a prompt leaf.
    let mut one = vec![system.clone()];
    let mut one_ids = vec![s.publish(oracle_checkpoint(&system, 1, 1, 42, P::Learned))];
    for i in 0..5 {
        let tokens = oracle_turn(random, &one[one.len() - 1]);
        let purpose = if i < 4 { P::Generated } else { P::Prompt };
        one_ids.push(s.publish(oracle_checkpoint(&tokens, 1, 1, 42, purpose)));
        one.push(tokens);
    }
    s.touch(one_ids[2]);
    // Conversation 2 forks conversation 1 after its second turn.
    let mut two = oracle_turn(random, &one[2]);
    let two_first = s.publish(oracle_checkpoint(&two, 2, 2, 42, P::Generated));
    two = oracle_turn(random, &two);
    s.publish(oracle_checkpoint(&two, 2, 2, 42, P::Prompt));
    // The same tokens under another digest are a separate conversation.
    s.publish(oracle_checkpoint(&one[1], 3, 1, 43, P::Prompt));
    s.publish(oracle_checkpoint(&one[2], 3, 1, 43, P::Generated));
    s.publish(oracle_checkpoint(&system, 3, 1, 43, P::Prompt));
    // Equal tokens under other ids: same input, same lineage, neither.
    s.publish(oracle_checkpoint(&one[3], 4, 1, 42, P::Generated));
    s.publish(oracle_checkpoint(&one[3], 1, 9, 42, P::Prompt));
    let unrelated = s.publish(oracle_checkpoint(&one[3], 5, 7, 42, P::Generated));
    // An empty checkpoint sits below every same-input or same-lineage one.
    s.publish(oracle_checkpoint(&[], 6, 1, 42, P::Prompt));
    s.touch(two_first);
    // Conversation 4 publishes its prefix after its leaf.
    let four_prefix = oracle_turn(random, &system);
    let four_leaf = oracle_turn(random, &four_prefix);
    s.publish(oracle_checkpoint(&four_leaf, 7, 3, 42, P::Prompt));
    s.publish(oracle_checkpoint(&four_prefix, 7, 3, 42, P::Prompt));
    // A learned prefix published after its leaf lends the leaf nothing.
    let five_prefix = oracle_turn(random, &system);
    s.publish(oracle_checkpoint(&oracle_turn(random, &five_prefix), 13, 5, 42, P::Prompt));
    s.publish(oracle_checkpoint(&five_prefix, 13, 5, 42, P::Learned));
    // A quarantined leaf, used last, neither covers nor renews its prefix.
    let six_prefix = oracle_turn(random, &system);
    s.publish(oracle_checkpoint(&six_prefix, 14, 6, 42, P::Prompt));
    let six_leaf =
        s.publish(oracle_checkpoint(&oracle_turn(random, &six_prefix), 14, 6, 42, P::Prompt));
    // Conversation 7 sits below a prefix quarantined later, published last.
    // A grid leaf on a branch of its own takes nothing from it; a prompt
    // whose only prefix it is stays a shared anchor, and outlasts three
    // generated turns without a fork, as a prompt; the first of those turns
    // has two valid generated successors and a quarantined one that forks
    // elsewhere, so it is neither superseded nor a fork.
    let seven_prefix = oracle_turn(random, &[]);
    let seven_prompt = oracle_turn(random, &seven_prefix);
    let seven_turn = oracle_turn(random, &seven_prompt);
    let seven_next = oracle_turn(random, &seven_turn);
    let seven_fork = oracle_turn(random, &seven_turn);
    assert_ne!(seven_next[seven_turn.len()], seven_fork[seven_turn.len()]);
    s.publish(oracle_checkpoint(&oracle_turn(random, &seven_prefix), 15, 8, 42, P::Grid));
    s.publish(oracle_checkpoint(&seven_prompt, 15, 8, 42, P::Prompt));
    s.publish(oracle_checkpoint(&seven_turn, 15, 8, 42, P::Generated));
    s.publish(oracle_checkpoint(&seven_next, 15, 8, 42, P::Generated));
    s.publish(oracle_checkpoint(&oracle_turn(random, &seven_next), 15, 8, 42, P::Generated));
    let seven_invalid = s.publish(oracle_checkpoint(&seven_fork, 15, 8, 42, P::Generated));
    let seven_root = s.publish(oracle_checkpoint(&seven_prefix, 15, 8, 42, P::Prompt));
    // Live frontiers inside a catalog edge, past a leaf and on the other
    // digest exist only in the index.
    s.add_live(42, seven_next[..seven_turn.len() + 3].to_vec());
    s.add_live(42, oracle_turn(random, &four_leaf));
    s.add_live(43, one[2][..one[2].len() - 2].to_vec());
    // Quarantine conversation 2's first checkpoint, conversation 6's leaf,
    // in reuse, and conversation 7's prefix and forked turn.
    s.touch(six_leaf);
    for id in [two_first, six_leaf, seven_root, seven_invalid] {
        s.quarantine(id, false);
    }
    s.check();
    // Random conversations over both digests, with forks of earlier ones.
    let mut heads = vec![system.clone(), one[1].clone(), two.clone(), four_prefix.clone()];
    for lineage in 8..10 {
        let mut tokens = heads[random.below(heads.len())].clone();
        let digest = if random.below(4) != 0 { 42 } else { 43 };
        let input = random.below(3) as u8;
        for _ in 0..3 {
            tokens = oracle_turn(random, &tokens);
            let purpose = oracle_purpose(random);
            s.publish(oracle_checkpoint(&tokens, lineage, input, digest, purpose));
        }
        heads.push(tokens);
        s.touch(one_ids[random.below(one_ids.len())]);
    }
    s.touch(unrelated);
    s.evict(false, false, true);
    s.evict(true, false, true);
    s.evict(false, true, true);
    // A store-side quarantine that changes the best candidate reaches the
    // catalog only through its own retirement's ranking.
    {
        let ranks = s.predict();
        let best = sorted(&ranks)[0].id;
        let catalog = &s.layers().catalog;
        let (records, admitted) =
            (catalog.records_for_testing(), catalog.admitted_bytes_for_testing());
        let changes = ranks
            .iter()
            .find(|rank| {
                if rank.invalid {
                    return false;
                }
                let mut model = s.model.clone();
                model.get_mut(&rank.id).expect("modelled").invalid = true;
                let other = oracle_rank(records.clone(), &model, admitted, s.turnover);
                sorted(&other)[0].id != best
            })
            .expect("a quarantine that changes the best candidate")
            .id;
        s.quarantine(changes, true);
    }
    s.evict(false, false, false);
    // A reopened store recovers the use history the catalog flushed; the
    // quarantine was in memory only. A smaller allowance retires several
    // checkpoints along one ranking at startup.
    assert!(s.check().iter().any(|rank| rank.invalid));
    let before = s.model.len();
    let allowance = s.layers().catalog.metadata_bytes() / 2;
    s.restart(allowance);
    assert!(before - s.model.len() >= 2);
    // The pass stops an eighth of the allowance below it.
    assert!(s.layers().catalog.metadata_bytes() <= s.allowance - s.allowance / 8);
    assert!(s.check().iter().all(|rank| !rank.invalid));
    for _ in 0..2 {
        let head = random.below(heads.len());
        let tokens = oracle_turn(random, &heads[head]);
        let purpose = oracle_purpose(random);
        s.publish(oracle_checkpoint(&tokens, 12, 0, 42, purpose));
    }
    let head = random.below(heads.len());
    s.add_live(42, oracle_turn(random, &heads[head]));
    let first = *s.model.keys().next().expect("a checkpoint");
    s.touch(first);
    let mut evictions = 0;
    while !s.model.is_empty() {
        s.evict(evictions == 3 && s.model.len() > 1, evictions % 2 == 1, true);
        evictions += 1;
    }
    assert!(s.layers().catalog.size() == 0 && s.layers().catalog.metadata_bytes() == 0);
    // Some full-ledger retirement left an unmerged node; later erasures and
    // the live frontiers' own leave the index as registration left it.
    assert!(s.unmerged > 0);
    let layers = opened(&mut s.layers);
    for frontier in &s.live {
        layers.index.erase(frontier.entry);
    }
    assert_eq!(layers.index.metadata_bytes(), s.index_baseline);
}

#[test]
fn eviction_order_matches_token_oracle() {
    eviction_order_matches_token_oracle_in(DiskTokenStorage::Manifest);
}

#[test]
fn eviction_order_matches_token_oracle_separate() {
    eviction_order_matches_token_oracle_in(DiskTokenStorage::Separate);
}

/// Retiring a covered intermediate when the ledger admits nothing cannot
/// fund the catalog trie's merge, which leaves a record-less unary node on
/// the path. The ranking must read through it exactly as the token lists
/// do.
#[test]
fn ranking_reads_through_an_unmerged_trie_node() {
    use CheckpointPurpose as P;
    let prefix: Vec<Token> = vec![3; 40];
    let mut middle = prefix.clone();
    middle.resize(80, 4);
    let mut leaf = middle.clone();
    leaf.resize(120, 5);
    let mut s = OracleStore::new(u64::MAX, DiskTokenStorage::Separate);
    // The learned prefix ranks as a shared fork and the leaf as the
    // frontier, so the covered middle retires first.
    s.publish(oracle_checkpoint(&prefix, 1, 1, 42, P::Learned));
    s.publish(oracle_checkpoint(&middle, 1, 1, 42, P::Prompt));
    s.publish(oracle_checkpoint(&leaf, 1, 1, 42, P::Prompt));
    // A retirement with headroom merges the middle node away.
    s.evict(false, false, true);
    assert!(!s.model.contains_key(&2));
    let merged = s.layers().catalog.metadata_bytes();
    // The middle again, retired when the ledger admits nothing. Drop the
    // index record first, so the refused admission is the catalog trie's
    // merge rather than the index's.
    let again = s.publish(oracle_checkpoint(&middle, 1, 1, 42, P::Prompt));
    {
        let layers = opened(&mut s.layers);
        let description = layers.catalog.find(CheckpointId(again)).expect("tracked");
        layers.index.remove_durable(&description, false);
        s.ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
        let eviction = layers.catalog.evict_one(&mut layers.index, None);
        s.ledger.clear_faults();
        let eviction = eviction.expect("evict").expect("a retirement");
        assert_eq!(eviction.description.manifest().checkpoint.0, again);
    }
    s.model.remove(&again);
    s.check();
    // The refused merge left the middle node and its header apart.
    assert!(s.layers().catalog.metadata_bytes() > merged);
    // A sibling forks the prefix through the unary node.
    let mut sibling = prefix.clone();
    sibling.resize(90, 6);
    s.publish(oracle_checkpoint(&sibling, 1, 1, 42, P::Prompt));
    while !s.model.is_empty() {
        s.evict(false, false, true);
    }
    assert_eq!(s.layers().catalog.metadata_bytes(), 0);
}

#[test]
fn eviction_does_not_wait_for_yielding_writer() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let checkpoint = f.capture();
    let description = f.publish(&checkpoint, true, None);
    let mut manifest = description.manifest().clone();
    manifest.checkpoint = CheckpointId(999);
    // Reuse the existing full chunks; private state requires a fresh
    // source, so this optional writer holds only its target component.
    manifest.components.truncate(1);
    let yielding = Gate::new();
    let queue = {
        let yielding = yielding.clone();
        small_queue(
            &f,
            move || {
                yielding.open();
                false
            },
            Some(Duration::from_secs(3600)),
        )
    };
    assert!(queue.try_submit(
        PersistenceJob::new(&f.ledger, tiered_file(4, 999, 0), &manifest, Vec::new()).expect("job")
    ));
    yielding.wait();
    let eviction = {
        let (index, catalog) = (f.index.clone(), f.catalog.clone());
        within(Duration::from_secs(2), move || {
            let mut index = lock(&index);
            lock(&catalog).evict_one(&mut index, None).expect("evict").is_some()
        })
    };
    assert_eq!(eviction, Some(false));
    queue.stop();
    assert!(evict_one(&f));
}

#[test]
fn quarantine_racing_publication() {
    for phase in [0, 1, 2] {
        let mut f = Tiered::new();
        f.append(8, 4);
        let checkpoint = f.capture();
        let description = f.publish(&checkpoint, true, None);
        let mut manifest = description.manifest().clone();
        manifest.checkpoint = CheckpointId(999);
        manifest.components.truncate(1);
        let file = manifest.components[0].chunks[0].file;
        let invalidated = Arc::new(AtomicBool::new(false));
        let invalidate = {
            let (index, catalog, invalidated) =
                (f.index.clone(), f.catalog.clone(), invalidated.clone());
            Arc::new(move || {
                let mut index = lock(&index);
                lock(&catalog).invalidate(false, file, &mut index);
                invalidated.store(true, Ordering::Relaxed);
            })
        };
        if phase != 0 {
            let invalidate = invalidate.clone();
            let at = if phase == 1 {
                DiskPublicationStep::DependenciesSynced
            } else {
                DiskPublicationStep::FinalTemporaryDirectorySynced
            };
            f.disk.set_crash_hook(Box::new(move |step| {
                if step == at {
                    invalidate();
                }
            }));
        }
        let idle = {
            let (invalidate, invalidated) = (invalidate.clone(), invalidated.clone());
            move || {
                if phase == 0 && !invalidated.load(Ordering::Relaxed) {
                    invalidate();
                }
                true
            }
        };
        let mut timing = TransferTiming::default();
        let changed = Arc::default();
        let written = f.streams.write(
            tiered_file(4, 999, 0),
            &manifest,
            &mut [],
            &mut timing,
            &StopToken::none(),
            Some(ModelYield { idle: &idle, changed: &changed, deadline: None }),
        );
        assert!(
            written.is_err() && invalidated.load(Ordering::Relaxed),
            "phase {phase}: {written:?}"
        );
        assert!(!f.open(CheckpointId(999)) && !pinned(&description));
        f.disk.set_crash_hook(Box::new(|_| {}));
        if phase == 2 {
            f.disk.reclaim_orphans().expect("reclaim");
            f.disk.wait_for_reclamation().expect("reclamation");
        }
        assert_eq!(reclaim_invalid(&f), 1);
        assert_eq!(f.disk.stats().managed_bytes, 0);
    }
}

/// What a disk-only capture's byte pressure takes, in order, when this
/// conversation's RAM records are on disk.
#[derive(Clone, Copy)]
struct SupersededCase {
    supersedes: bool,
    /// Another conversation also holds an unused generated copy.
    generated: bool,
    /// The shallow record is a branch point, or a fork another branch
    /// extends.
    branch: bool,
    fork: bool,
    /// The deeper record is one of this turn's edit boundaries.
    edit: bool,
    /// The capture has another input identity than the records.
    other_input: bool,
}

impl Default for SupersededCase {
    fn default() -> Self {
        Self {
            supersedes: true,
            generated: false,
            branch: false,
            fork: false,
            edit: false,
            other_input: false,
        }
    }
}

#[derive(Default)]
struct SupersededOrder {
    order: Vec<CheckpointId>,
    other: CheckpointId,
    generated: CheckpointId,
    shallow: CheckpointId,
    deeper: CheckpointId,
}

/// Each case keeps its own index, policy and slots; the fixture lends its
/// adapter, ledger and disk. Every case has the same tokens, so the first
/// one's disk copies serve the later ones, as disk-only twins. In the first
/// case only, the shallow copy is the record's own entry.
#[derive(Default)]
struct SupersededDisk {
    shallow: Option<Arc<DiskDescription>>,
    deeper: Option<Arc<DiskDescription>>,
}

/// One conversation of [`reclaim_for_disk_capture`]: its slot, history and
/// tokens.
struct Conversation {
    slot: FakeSlot,
    history: ExecutionHistory,
    tokens: Vec<Token>,
}

fn reclaim_for_disk_capture(
    f: &mut Tiered,
    disk: &mut SupersededDisk,
    c: SupersededCase,
) -> SupersededOrder {
    let log = Arc::new(index_fixture::Log::default());
    let compatibility = f.compatibility();
    let mut index = PrefixIndex::new(&f.ledger).expect("index");
    index
        .register(compatibility.clone(), f.adapter.components(), Some(f.digest))
        .expect("register");
    let mut policy = RetentionPolicy::new(
        &f.ledger,
        index,
        Some(log.clone() as Arc<dyn gufo_cache::RetentionEventSink>),
        RetentionPolicy::RECORD_LIMIT,
    )
    .expect("retention");
    let mut result = SupersededOrder::default();
    let admit = |policy: &mut RetentionPolicy,
                 checkpoint: &Arc<Checkpoint>,
                 purpose: RetentionPurpose| {
        let request = RetentionRequest::new(checkpoint.tokens(), compatibility.clone(), Vec::new())
            .with_purpose(purpose);
        assert!(policy.admit(&request, &mut || Ok(checkpoint.clone())));
        checkpoint.id()
    };
    let conversation = |f: &Tiered| Conversation {
        slot: f.adapter.create_slot(guard()).expect("slot"),
        history: ExecutionHistory::cold(&f.ledger, f.adapter.components(), f.compatibility())
            .expect("history"),
        tokens: Vec::new(),
    };
    let append = |f: &Tiered, to: &mut Conversation, first: Token, count: usize| {
        let suffix: Vec<Token> = (first..first + count as Token).collect();
        f.adapter.append(&mut to.slot, &suffix, &[]).expect("append");
        to.tokens.extend_from_slice(&suffix);
    };
    let capture = |f: &mut Tiered, from: &mut Conversation, purpose: CheckpointPurpose| {
        capture_checkpoint(
            &f.ledger,
            &f.adapter,
            &from.slot,
            &mut f.stream,
            &mut from.history,
            &from.tokens,
            purpose,
        )
    };
    // Another conversation, in RAM only.
    let mut other = conversation(f);
    append(f, &mut other, 500, 8);
    let checkpoint = capture(f, &mut other, CheckpointPurpose::Prompt);
    result.other = admit(&mut policy, &checkpoint, RetentionPurpose::Continuation);
    if c.generated {
        append(f, &mut other, 600, 4);
        let checkpoint = capture(f, &mut other, CheckpointPurpose::Generated);
        result.generated = admit(&mut policy, &checkpoint, RetentionPurpose::Continuation);
        assert_eq!(policy.rank(result.generated).expect("rank"), 0);
    }
    // This conversation: a shallow record with a disk copy (its own entry in
    // the first case, else a disk-only twin), a deeper one with a disk-only
    // twin, and the source in RAM only. A disk restore reused the first two,
    // so plain pressure keeps them longer.
    let mut own = conversation(f);
    append(f, &mut own, 7, 8);
    let shallow = capture(f, &mut own, CheckpointPurpose::Prompt);
    result.shallow = admit(
        &mut policy,
        &shallow,
        if c.branch { RetentionPurpose::BranchPoint } else { RetentionPurpose::Continuation },
    );
    match &disk.shallow {
        None => {
            let description = f.publish(&shallow, false, None);
            disk.shallow = Some(description.clone());
            let lookup = policy
                .index()
                .lookup(&PrefixQuery::new(compatibility.clone(), &own.tokens, Vec::new()))
                .expect("lookup");
            let entry = lookup.selected.expect("the shallow record").entry;
            policy.index_mut().attach_durable(entry, description).expect("attach");
        }
        Some(description) => {
            policy
                .index_mut()
                .insert_durable(&compatibility, description.clone(), 0)
                .expect("twin");
        }
    }
    if c.fork {
        // Another branch from the shallow boundary.
        let mut branch = conversation(f);
        branch.tokens = own.tokens.clone();
        f.adapter.append(&mut branch.slot, &branch.tokens, &[]).expect("append");
        append(f, &mut branch, 900, 4);
        let checkpoint = capture(f, &mut branch, CheckpointPurpose::Prompt);
        admit(&mut policy, &checkpoint, RetentionPurpose::Continuation);
    }
    append(f, &mut own, 15, 8);
    let deeper = capture(f, &mut own, CheckpointPurpose::Prompt);
    result.deeper = admit(&mut policy, &deeper, RetentionPurpose::Continuation);
    if disk.deeper.is_none() {
        disk.deeper = Some(f.publish(&deeper, false, None));
    }
    let deeper_disk = disk.deeper.clone().expect("deeper disk copy");
    policy.index_mut().insert_durable(&compatibility, deeper_disk, 0).expect("twin");
    assert!(policy.index().has_durable_copy(&shallow) && policy.index().has_durable_copy(&deeper));
    policy.touch(result.shallow).expect("touch");
    policy.touch(result.deeper).expect("touch");
    append(f, &mut own, 23, 8);
    let source = capture(f, &mut own, CheckpointPurpose::Prompt);
    let source_id = admit(&mut policy, &source, RetentionPurpose::Continuation);
    assert!(!policy.index().has_durable_copy(&source));
    append(f, &mut own, 31, 8);
    let input = if c.other_input { vec![5] } else { Vec::new() };
    let mut r = RetentionRequest::new(&own.tokens, compatibility.clone(), input);
    r.source = source_id;
    r.preserve_source = true;
    r.new_payload_bytes = 1;
    let mut protect = vec![source_id];
    if c.edit {
        protect.push(result.deeper);
    }
    r.protected_checkpoints = &protect;
    r.supersedes_prefixes = c.supersedes;
    while policy.reclaim(&r) {
        let event = log.last();
        assert_eq!(event.action, gufo_cache::RetentionAction::Removed);
        result.order.push(event.checkpoint);
    }
    assert!(!result.order.contains(&source_id));
    result
}

fn position_of(o: &SupersededOrder, id: CheckpointId) -> usize {
    o.order.iter().position(|&at| at == id).expect("taken")
}

/// A disk-only capture supersedes the RAM records its tokens extend that
/// have a disk copy, the record's own or a disk-only twin: the next turn
/// restores the deeper disk checkpoint. Byte pressure for that capture
/// takes them shallowest first, after unused generated copies, before
/// another conversation's records, which plain pressure takes first. It
/// keeps the source and this turn's edit boundaries, and does not take
/// branch points, forks, or a prefix with another input identity ahead of
/// the others (Gufo #1479).
#[test]
fn disk_capture_reclaims_superseded_prefixes_first() {
    let mut f = Tiered::new();
    let mut disk = SupersededDisk::default();
    // First, so the superseded order takes a record whose own entry is on
    // disk.
    let o = reclaim_for_disk_capture(
        &mut f,
        &mut disk,
        SupersededCase { generated: true, ..SupersededCase::default() },
    );
    assert_eq!(o.order, vec![o.generated, o.shallow, o.deeper, o.other]);
    let o = reclaim_for_disk_capture(
        &mut f,
        &mut disk,
        SupersededCase { supersedes: false, ..SupersededCase::default() },
    );
    assert_eq!(o.order[0], o.other);
    let o = reclaim_for_disk_capture(
        &mut f,
        &mut disk,
        SupersededCase { branch: true, edit: true, ..SupersededCase::default() },
    );
    assert_eq!(o.order[0], o.other);
    assert!(!o.order.contains(&o.deeper));
    let o = reclaim_for_disk_capture(
        &mut f,
        &mut disk,
        SupersededCase { fork: true, ..SupersededCase::default() },
    );
    assert_eq!(o.order[0], o.deeper);
    assert!(position_of(&o, o.other) < position_of(&o, o.shallow));
    let o = reclaim_for_disk_capture(
        &mut f,
        &mut disk,
        SupersededCase { other_input: true, ..SupersededCase::default() },
    );
    assert_eq!(o.order[0], o.other);
}

/// The durable-copy query runs under pressure on a full ledger: it needs no
/// ledger room. Without C++'s counting `operator new` (a global allocator
/// needs `unsafe`), this checks it on a ledger with no room left.
#[test]
fn durable_copy_query_needs_no_ledger_room() {
    let mut f = Tiered::new();
    f.append(8, 0);
    let checkpoint = f.capture();
    let description = f.publish(&checkpoint, true, None);
    let compatibility = f.compatibility();
    f.index().insert_durable(&compatibility, description, 0).expect("insert");
    // A generated copy of the same tokens is not a copy of the prompt one.
    let generated = f.capture_as(CheckpointPurpose::Generated);
    assert!(!f.index().has_durable_copy(&generated));
    let spare = f.ledger.limits().ram_bytes - f.ledger.snapshot().ram_bytes;
    let _occupied = f
        .ledger
        .reserve(ResourceCategory::Metadata, spare)
        .and_then(|mut admission| admission.convert())
        .expect("occupy the ledger");
    assert!(f.ledger.reserve(ResourceCategory::Metadata, 1).is_err());
    assert!(f.index().has_durable_copy(&checkpoint));
}

/// Admission for a write that extends a just-published, never-read
/// ancestor does not evict that ancestor; ordinary eviction still does
/// (Gufo #1549).
#[test]
fn admission_protects_recently_published_unread_ancestor() {
    let mut f = Tiered::new();
    f.append(8, 0);
    let ancestor = f.capture();
    let durable = f.publish(&ancestor, true, None);
    // An incoming manifest extending the just-published unread ancestor.
    let mut incoming = durable.manifest().clone();
    incoming.checkpoint = CheckpointId(ancestor.id().0 + 100);
    incoming.tokens.push(999);
    {
        let mut index = lock(&f.index);
        assert!(f.catalog().evict_one(&mut index, Some(&incoming)).expect("evict").is_none());
    }
    assert!(f.catalog().find(ancestor.id()).is_some());
    assert!(evict_one(&f));
    assert!(f.catalog().find(ancestor.id()).is_none());
}
