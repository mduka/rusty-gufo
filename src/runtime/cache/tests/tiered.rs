//! Port of `tests/cache/tiered_test.cpp` (with `tiered_fixture.hpp`): RAM
//! and disk tiers together, through the prefix index, retention, the disk
//! catalog and streamed restore.

mod index_fixture;
mod stream_fixture;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use gufo_cache::disk::{
    CompatibilityDigest, DiskCatalog, DiskComponent, DiskDescription, DiskEviction, DiskFileId,
    DiskManifest, DiskPayload, DiskPublicationStep, DiskRetireResult, DiskStore, DiskWriteBuffer,
    disk_checksum, disk_file_name,
};
use gufo_cache::prefix_index::{
    ComponentAvailability, IndexEntryId, PrefixIndex, PrefixQuery, SelectionReason,
};
use gufo_cache::retention::{RetentionPolicy, RetentionPurpose, RetentionRequest};
use gufo_cache::streaming::{
    PersistenceJob, PersistenceQueue, PersistenceQueueConfig, StreamedStore, TransferTiming,
};
use gufo_cache::testing::{DRAFT, FakeAdapter, FakeSlot, FakeStream, TARGET};
use gufo_cache::{
    Adapter, AssignedBacking, Checkpoint, CheckpointId, CheckpointPurpose, CheckpointRequest,
    ComponentId, ComponentKind, Error, ExecutionHistory, HostMemory, InputIdentity, LeasedSlot,
    LedgerStep, Payload, PayloadRequest, ResourceCategory, ResourceLedger, ResourceLimits, Rows,
    SlotId, StopToken, Token,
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
        let ledger = ResourceLedger::new(ResourceLimits::new(1 << 25, 1 << 24, 16, 1 << 20));
        let directory = tempfile::Builder::new()
            .prefix("gufo-tiered-test-")
            .tempdir()
            .expect("temporary directory");
        let adapter = Arc::new(FakeAdapter::new(4));
        let slot = adapter.create_slot(guard()).expect("slot");
        let history = ExecutionHistory::cold(
            &ledger,
            adapter.components(),
            adapter.compatibility_identity(),
        )
        .expect("history");
        let mut digest = [0; 32];
        digest[0] = 42;
        let disk =
            Arc::new(DiskStore::open(&ledger, directory.path(), 1 << 24).expect("disk store"));
        let mut index = PrefixIndex::new(&ledger).expect("index");
        let catalog =
            DiskCatalog::new(&ledger, disk.clone(), &mut index, u64::MAX).expect("catalog");
        let streams = Arc::new(
            StreamedStore::new(&ledger, disk.clone(), 16, allocate(), lease()).expect("streams"),
        );
        index
            .register(
                adapter.compatibility_identity(),
                adapter.components(),
                Some(digest),
            )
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
        self.adapter
            .append(&mut self.slot, &suffix, &suffix[..draft])
            .expect("append");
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
                payload
                    .owner()
                    .expect("owner")
                    .expect("committed")
                    .to_vec()
                    .expect("host bytes")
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
            let payload = DiskPayload {
                file,
                bytes: bytes.len() as u64,
                checksum: disk_checksum(&bytes, 0),
            };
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
            catalog.track(checkpoint.id(), &mut index).expect("track");
            return catalog.find(checkpoint.id()).expect("tracked description");
        }
        self.disk
            .describe(checkpoint.id())
            .expect("describe")
            .expect("description")
    }

    fn resident(&self) -> Vec<ComponentAvailability> {
        self.adapter
            .components()
            .iter()
            .map(|d| ComponentAvailability {
                id: d.id,
                resident: true,
                durable: false,
            })
            .collect()
    }

    fn query(&self) -> PrefixQuery<'_> {
        PrefixQuery::new(self.compatibility(), &self.tokens, Vec::new())
    }

    fn chunk_path(&self, file: DiskFileId) -> PathBuf {
        self.directory
            .path()
            .join("v2/chunks")
            .join(disk_file_name(file))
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
        self.disk
            .open_snapshot(id)
            .expect("open snapshot")
            .is_some()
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
                let pool = ledger
                    .reserve(ResourceCategory::BackingFree, r.bytes)?
                    .convert()?;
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
                f.adapter
                    .copy_rows_out(slot, d.id, 0, rows, &buffer, &mut stream)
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
    f.index()
        .insert_checkpoint(short, resident, 0)
        .expect("insert");
    f.append(37, 36);
    let deep = f.capture();
    let id = deep.id();
    let durable = f.publish(&deep, true, None);
    let durable_entry = f
        .index()
        .insert_durable(&f.compatibility(), durable.clone(), 0)
        .expect("insert durable");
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
        retention
            .index_mut()
            .attach_durable(entry, durable.clone())
            .expect("attach");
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
        assert!(
            retention
                .index()
                .has_checkpoint(&f.query(), 40)
                .expect("query")
        );
    }
    let mut destination = f.adapter.create_slot(guard()).expect("slot");
    assert!(f.restore(id, &mut destination));
    assert_eq!(
        f.adapter.positions(&destination),
        f.adapter.positions(&f.slot)
    );
    assert_eq!(
        f.adapter.recurrent_hash(&destination),
        f.adapter.recurrent_hash(&f.slot)
    );
    assert_eq!(
        component_bytes(&f, &destination),
        component_bytes(&f, &f.slot)
    );
    let next = [88, 91];
    f.adapter
        .append(&mut destination, &next, &next)
        .expect("append");
    let adapter = f.adapter.clone();
    adapter.append(&mut f.slot, &next, &next).expect("append");
    assert_eq!(
        f.adapter.recurrent_hash(&destination),
        f.adapter.recurrent_hash(&f.slot)
    );
}

#[test]
fn corruption_invalidates_all_dependents() {
    let mut f = Tiered::new();
    f.append(3, 0);
    let short = f.capture();
    let resident = f.resident();
    f.index()
        .insert_checkpoint(short.clone(), resident.clone(), 0)
        .expect("insert");
    f.append(37, 36);
    let middle = f.capture();
    let first = f.publish(&middle, true, None);
    f.index()
        .insert_durable(&f.compatibility(), first.clone(), 0)
        .expect("insert");
    f.append(8, 8);
    let deep = f.capture();
    let second = f.publish(&deep, true, None);
    let second_entry = f
        .index()
        .insert_checkpoint(deep.clone(), resident, 0)
        .expect("insert");
    f.index()
        .attach_durable(second_entry, second.clone())
        .expect("attach");
    let chunk = first.manifest().components[0].chunks[0];
    assert_eq!(chunk, second.manifest().components[0].chunks[0]);
    let path = f.chunk_path(chunk.file);
    corrupt(&path, 0xff);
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
                assert!(
                    selected
                        .checkpoint
                        .as_ref()
                        .is_some_and(|c| Arc::ptr_eq(c, &short))
                );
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
    f.catalog().evict_one(&mut index).expect("evict")
}

fn evict_one(f: &Tiered) -> bool {
    eviction(f).is_some()
}

/// The checkpoint one eviction retired.
fn evicted(f: &Tiered) -> CheckpointId {
    eviction(f)
        .expect("an eviction")
        .description
        .manifest()
        .checkpoint
}

#[test]
fn global_lru_and_shared_files() {
    let mut f = Tiered::new();
    f.append(8, 4);
    let first = f.capture();
    let a = f.publish(&first, true, None);
    f.index()
        .insert_durable(&f.compatibility(), a.clone(), 0)
        .expect("insert");
    f.append(8, 8);
    let second = f.capture();
    let b = f.publish(&second, true, None);
    f.index()
        .insert_durable(&f.compatibility(), b.clone(), 0)
        .expect("insert");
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
    f.index()
        .insert_durable(&f.compatibility(), replacement.clone(), 0)
        .expect("insert");
    assert!(replacement.epoch() != b.epoch() && !pinned(&b));
    f.catalog().touch(first.id()).expect("touch");
    assert!(evict_one(&f));
    assert!(f.open(first.id()) && !f.open(second.id()));
    assert!(path.exists());
    assert!(evict_one(&f));
    assert!(!path.exists() && f.disk.stats().managed_bytes == 0);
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
    f.adapter
        .append(&mut f.slot, &idle_tokens, &idle_tokens)
        .expect("append");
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
    f.adapter
        .append(&mut f.slot, tokens, tokens)
        .expect("append");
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
        DiskCatalog::new(&f.ledger, f.disk.clone(), &mut f.index(), u64::MAX).expect("catalog");
    assert!(
        recovered
            .evict_one(&mut f.index())
            .expect("evict")
            .is_some()
    );
    assert!(f.open(first.id()) && !f.open(second.id()));
    assert!(
        recovered
            .evict_one(&mut f.index())
            .expect("evict")
            .is_some()
    );
    assert_eq!(f.disk.stats().managed_bytes, 0);
}

#[test]
fn disk_reuse_expires_after_a_byte_turnover_and_survives_restart() {
    for turnover in [1u64, 1 << 20] {
        let mut f = Tiered::new();
        let (first, second);
        {
            let mut catalog = DiskCatalog::new(&f.ledger, f.disk.clone(), &mut f.index(), turnover)
                .expect("catalog");
            f.append(8, 4);
            let a = f.capture();
            first = a.id();
            f.publish(&a, false, None);
            catalog.track(first, &mut f.index()).expect("track");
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
            catalog.track(second, &mut f.index()).expect("track");
            catalog.flush_uses();
            let history = f.disk.use_history(first);
            assert!(
                history
                    .reused_at
                    .is_some_and(|at| history.admitted_bytes > at)
            );
        }
        let mut recovered =
            DiskCatalog::new(&f.ledger, f.disk.clone(), &mut f.index(), turnover).expect("catalog");
        assert!(
            recovered
                .evict_one(&mut f.index())
                .expect("evict")
                .is_some()
        );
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
    admit(
        &mut f,
        CheckpointPurpose::Prompt,
        RetentionPurpose::Continuation,
        0,
    );
    f.append(4, 4);
    let retry = admit(
        &mut f,
        CheckpointPurpose::Prompt,
        RetentionPurpose::Retry,
        8,
    );
    f.append(4, 4);
    admit(
        &mut f,
        CheckpointPurpose::Generated,
        RetentionPurpose::Continuation,
        8,
    );
    f.append(4, 4);
    admit(
        &mut f,
        CheckpointPurpose::Prompt,
        RetentionPurpose::Retry,
        8,
    );
    assert_eq!(
        policy
            .index()
            .cached_prefix_tokens(&PrefixQuery::new(
                f.compatibility(),
                retry.tokens(),
                Vec::new()
            ))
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
    f.adapter
        .append(&mut f.slot, &durable_tokens, &[])
        .expect("append");
    let (_history, durable) = f.capture_cold(&durable_tokens, CheckpointPurpose::Prompt);
    assert!(retention.admit(
        &RetentionRequest::new(&durable_tokens, compatibility.clone(), Vec::new()),
        &mut || Ok(durable.clone())
    ));
    let durable_entry = lookup(&retention, &durable_tokens).entry;
    let description = f.publish(&durable, true, None);
    retention
        .index_mut()
        .attach_durable(durable_entry, description.clone())
        .expect("attach");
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
    let entry = f
        .index()
        .insert_checkpoint(checkpoint.clone(), resident, 0)
        .expect("insert");
    f.index()
        .attach_durable(entry, description.clone())
        .expect("attach");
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
        assert!(
            selected
                .checkpoint
                .as_ref()
                .is_some_and(|c| Arc::ptr_eq(c, &checkpoint))
        );
        assert!(same(&selected.durable, &description));
        assert!(
            f.index()
                .has_checkpoint(&f.query(), checkpoint.boundary())
                .expect("query")
        );
        let resident = f.resident();
        f.index()
            .set_availability(entry, resident)
            .expect("availability");
        // The retained source plan survives a later availability change.
        assert!(selected.uses_disk(ComponentId(2)));
    }
    let mut digest = f.digest;
    digest[1] = 1;
    f.index()
        .register(vec![99], f.adapter.components(), Some(digest))
        .expect("register");
    let rejected = f.index().insert_durable(&[99], description.clone(), 0);
    assert!(
        matches!(rejected, Err(Error::InvalidArgument(_))),
        "{:?}",
        rejected.err()
    );
    let mut components = f.adapter.components().to_vec();
    components[1].layout_version += 1;
    f.index()
        .register(vec![98], &components, Some(f.digest))
        .expect("register");
    let rejected = f.index().insert_durable(&[98], description.clone(), 0);
    assert!(
        matches!(rejected, Err(Error::InvalidArgument(_))),
        "{:?}",
        rejected.err()
    );
}

fn small_queue(
    f: &Tiered,
    idle: impl Fn() -> bool + Send + Sync + 'static,
    yield_limit: Option<Duration>,
) -> PersistenceQueue {
    let mut config = PersistenceQueueConfig::new(1, 1, Arc::new(idle));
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
    f.streams.write(
        file,
        manifest,
        &mut [],
        &mut timing,
        &StopToken::none(),
        None,
    )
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
        let entry = f
            .index()
            .insert_checkpoint(checkpoint.clone(), resident, 0)
            .expect("insert");
        f.index()
            .attach_durable(entry, description.clone())
            .expect("attach");
        f.append(8, 8);
        let second = f.capture();
        let other = f.publish(&second, true, None);
        f.index()
            .insert_durable(&f.compatibility(), other.clone(), 0)
            .expect("insert");
        let mut manifest = description.manifest().clone();
        manifest.checkpoint = CheckpointId(999);
        manifest.components.truncate(1);
        let chunk = manifest.components[0].chunks[0];
        let mut conflicting = manifest.clone();
        conflicting.components[0].chunks[0].checksum ^= 1;
        let rejected = write_without_sources(&f, tiered_file(4, 999, 0), &conflicting);
        assert!(
            matches!(rejected, Err(Error::InvalidArgument(_))),
            "{rejected:?}"
        );
        assert!(!description.quarantined());
        assert!(
            pinned(&description)
                && f.index()
                    .lookup(&f.query())
                    .expect("lookup")
                    .selected
                    .is_some()
        );
        corrupt(&f.chunk_path(chunk.file), 0xff);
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
        assert!(
            f.index()
                .lookup(&f.query())
                .expect("lookup")
                .selected
                .is_none()
        );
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
        let entry = f
            .index()
            .insert_checkpoint(checkpoint.clone(), resident, 0)
            .expect("insert");
        f.index()
            .attach_durable(entry, old.clone())
            .expect("attach");
        let mut manifest = old.manifest().clone();
        manifest.checkpoint = CheckpointId(999);
        manifest.components.truncate(1);
        let chunk = manifest.components[0].chunks[0];
        corrupt(&f.chunk_path(chunk.file), 0xff);
        let failed = write_without_sources(&f, tiered_file(4, 999, 0), &manifest);
        assert!(
            matches!(failed, Err(Error::DiskDependency { .. })),
            "{failed:?}"
        );
        assert!(old.quarantined());
        assert!(
            f.index()
                .lookup(&f.query())
                .expect("lookup")
                .selected
                .is_none()
        );
        // Direct retirement or republication may precede reconciliation.
        // Tracking erases the poisoned RAM record before dropping its marker.
        if direct_removal {
            f.index().remove_durable(&old, false);
            assert!(
                f.index()
                    .lookup(&f.query())
                    .expect("lookup")
                    .selected
                    .is_none()
            );
        }
        assert!(f.disk.retire(checkpoint.id()).expect("retire"));
        let replacement = f.publish(&checkpoint, true, None);
        assert!(replacement.epoch() != old.epoch());
        assert!(!replacement.quarantined() && old.quarantined());
        assert!(
            f.index()
                .lookup(&f.query())
                .expect("lookup")
                .selected
                .is_none()
        );
        {
            let mut index = lock(&f.index);
            f.catalog().reconcile(&mut index);
        }
        assert!(
            f.index()
                .lookup(&f.query())
                .expect("lookup")
                .selected
                .is_none()
        );
        f.index()
            .insert_durable(&f.compatibility(), replacement.clone(), 0)
            .expect("insert");
        let lookup = f.index().lookup(&f.query()).expect("lookup");
        assert!(same(
            &lookup.selected.as_ref().expect("selected").durable,
            &replacement
        ));
    }
}

#[test]
fn invalid_unused_ram_component_still_selects_mixed() {
    let mut f = Tiered::new();
    let local = LeasedSlot::new(
        &f.ledger,
        f.adapter.clone(),
        FakeStream::boxed(),
        SlotId(55),
        None,
    )
    .expect("slot");
    let mut lease = local.acquire(None, &StopToken::none()).expect("lease");
    f.tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
    f.drafts = vec![1, 2, 3, 4];
    f.adapter
        .append(lease.execution().expect("execution"), &f.tokens, &f.drafts)
        .expect("append");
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
                    let pool = ledger
                        .reserve(ResourceCategory::BackingFree, r.bytes)?
                        .convert()?;
                    let mut assigned = pool.reserve_backing(r.category)?;
                    let bytes = HostMemory::region(r.bytes);
                    if r.component == TARGET {
                        let rows = lease.borrow(
                            r.component,
                            r.first,
                            r.end,
                            AssignedBacking {
                                reservation: assigned,
                                owner: bytes.clone(),
                                bytes,
                            },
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
    let entry = f
        .index()
        .insert_checkpoint(checkpoint.clone(), resident, 0)
        .expect("insert");
    f.index()
        .attach_durable(entry, description)
        .expect("attach");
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
    assert!(
        f.index()
            .lookup(&f.query())
            .expect("lookup")
            .selected
            .is_some()
    );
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
                f.index()
                    .insert_checkpoint(checkpoint.clone(), resident, 0)
                    .expect("insert")
            } else {
                IndexEntryId::default()
            };
            let mut index = lock(&f.index);
            let baseline = f.ledger.snapshot();
            f.ledger.fail_after(step, 0).expect("fault");
            let result = if attach {
                index.attach_durable(entry, description.clone())
            } else {
                index
                    .insert_durable(&compatibility, description.clone(), 0)
                    .map(|_| ())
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
                f.catalog().track(checkpoint.id(), &mut index)
            };
            match tracked {
                Ok(()) => completed = true,
                Err(error) => assert!(error.is_alloc(), "{error}"),
            }
            f.ledger.clear_faults();
            if !completed {
                assert_eq!(f.catalog().size(), 0);
                assert_eq!(f.ledger.snapshot().total_bytes, baseline);
            }
            failure += 1;
        }
        assert!(completed && f.catalog().size() == 1);
        assert!(evict_one(&f));
        assert_eq!(f.catalog().size(), 0);
    }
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
            lock(&catalog)
                .evict_one(&mut index)
                .expect("evict")
                .is_some()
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
        let written = f.streams.write(
            tiered_file(4, 999, 0),
            &manifest,
            &mut [],
            &mut timing,
            &StopToken::none(),
            Some(&idle),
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
