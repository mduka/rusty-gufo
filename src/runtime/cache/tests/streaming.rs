//! Port of `tests/cache/streaming_test.cpp`.

mod stream_fixture;

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Barrier, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use gufo_cache::disk::{
    DiskComponent, DiskFileId, DiskManifest, DiskPayload, DiskStore, disk_file_name,
};
use gufo_cache::streaming::{
    CopyRows, ModelYield, PersistenceDependency, PersistenceJob, PersistenceQueue,
    PersistenceQueueConfig, PersistenceSource, PrefetchCursor, StagingAllocator, StreamedStore,
    TransferTiming, Unpublished, minimum_staging_bytes,
};
use gufo_cache::testing::{FakeAdapter, FakeSlot, FakeStream, TARGET};
use gufo_cache::{
    Adapter, AssignedBacking, CheckpointId, CheckpointPurpose, ComponentDescriptor, ComponentKind,
    Error, HostMemory, IdleSpillConfig, LeasedSlot, LedgerStep, LineageId, Memory, Region,
    ResourceCategory, ResourceCharge, ResourceLedger, ResourceLimits, Rows, Signal, SlotId,
    StopSource, StopToken, Stream, StreamLease, Token, TransferResult,
};
use stream_fixture::{Gate, allocate, corrupt, directory, guard, id, lease, within};

type Hook = Option<Arc<dyn Fn() + Send + Sync>>;

/// The model's idleness as a test sets it: a store notifies the writer, as
/// the server notifies it whenever a slot stops being busy.
#[derive(Clone, Default)]
struct Idle {
    flag: Arc<AtomicBool>,
    changed: Arc<Signal>,
}

impl Idle {
    fn new(idle: bool) -> Self {
        Self { flag: Arc::new(AtomicBool::new(idle)), changed: Arc::default() }
    }

    fn store(&self, idle: bool, order: Ordering) {
        self.flag.store(idle, order);
        self.changed.notify();
    }

    fn load(&self, order: Ordering) -> bool {
        self.flag.load(order)
    }
}

struct Captured {
    charge: ResourceCharge,
    owner: Region,
    private_file: bool,
    file: DiskFileId,
    alignment: usize,
}

struct Fixture {
    buffers: Vec<Captured>,
    source: FakeSlot,
    adapter: Arc<FakeAdapter>,
    manifest: DiskManifest,
    hash: u64,
}

impl Fixture {
    fn new(ledger: &ResourceLedger) -> Self {
        Self::with(ledger, 1, 0, 40)
    }

    fn with(ledger: &ResourceLedger, checkpoint: u64, file_base: u32, target: usize) -> Self {
        let adapter = Arc::new(FakeAdapter::new(4));
        let mut source = adapter.create_slot(guard()).expect("slot");
        let tokens: Vec<Token> = (7..7 + target as Token).collect();
        adapter.append(&mut source, &tokens, &tokens[..target - 4]).expect("append");
        let hash = adapter.recurrent_hash(&source);
        let mut manifest = DiskManifest {
            checkpoint: CheckpointId(checkpoint),
            lineage: LineageId(1),
            tokens,
            ..DiskManifest::default()
        };
        manifest.compatibility[0] = 42;
        let positions = adapter.positions(&source);
        let mut stream = FakeStream::new();
        let mut next = file_base + 1;
        let mut buffers = Vec::new();
        for (i, descriptor) in adapter.components().iter().enumerate() {
            let mut component = DiskComponent {
                descriptor: *descriptor,
                position: positions[i],
                ..DiskComponent::default()
            };
            let mut capture = |first: Rows, end: Rows, private_state: bool, private_file: bool| {
                let bytes = if private_state {
                    descriptor.state_bytes
                } else {
                    (end - first) as usize * descriptor.row_bytes
                };
                let category = if private_state {
                    ResourceCategory::PrivateState
                } else if private_file {
                    ResourceCategory::PrivateTail
                } else {
                    ResourceCategory::BackingAssigned
                };
                let pool = ledger
                    .reserve(ResourceCategory::BackingFree, bytes)
                    .and_then(|mut r| r.convert())
                    .expect("pool");
                let mut admission = pool.reserve_backing(category).expect("assign");
                let owner = HostMemory::region(bytes);
                let mut completion = if private_state {
                    adapter.capture_private(&source, descriptor.id, &owner, &mut stream)
                } else {
                    adapter.copy_rows_out(&source, descriptor.id, first, end, &owner, &mut stream)
                }
                .expect("capture");
                assert!(completion.succeeded_after_wait());
                let file = id(next);
                next += 1;
                buffers.push(Captured {
                    charge: admission.convert().expect("convert"),
                    owner,
                    private_file: private_state || private_file,
                    file,
                    alignment: if private_state { 1 } else { descriptor.row_bytes },
                });
                // New streamed files compute their CRC while writing.
                DiskPayload { file, bytes: bytes as u64, checksum: 0 }
            };
            if descriptor.kind == ComponentKind::PrivateState {
                component.private_state = Some(capture(0, 0, true, false));
            } else {
                let rows = positions[i].valid_rows;
                let complete = rows / descriptor.rows_per_chunk * descriptor.rows_per_chunk;
                let mut first = 0;
                while first < complete {
                    component.chunks.push(capture(
                        first,
                        first + descriptor.rows_per_chunk,
                        false,
                        false,
                    ));
                    first += descriptor.rows_per_chunk;
                }
                if complete != rows {
                    component.tail = Some(capture(complete, rows, false, true));
                }
            }
            manifest.components.push(component);
        }
        Self { buffers, source, adapter, manifest, hash }
    }

    fn sources(&self) -> Vec<PersistenceSource> {
        self.sources_with(None, None, &[])
    }

    /// Sources of every buffer but those of `skip`'s files.
    fn sources_with(
        &self,
        on_copy: Hook,
        on_settle: Hook,
        skip: &[DiskFileId],
    ) -> Vec<PersistenceSource> {
        self.buffers
            .iter()
            .filter(|buffer| !skip.contains(&buffer.file))
            .map(|buffer| {
                let owner = buffer.owner.clone();
                let (on_copy, on_settle) = (on_copy.clone(), on_settle.clone());
                PersistenceSource::committed(
                    buffer.private_file,
                    buffer.file,
                    buffer.owner.len() as u64,
                    buffer.alignment,
                    buffer.charge.clone(),
                    buffer.owner.clone(),
                    Box::new(move |offset, destination: &Region, stream: &mut dyn Stream| {
                        if let Some(hook) = &on_copy {
                            hook();
                        }
                        let fake = stream
                            .downcast_mut::<FakeStream>()
                            .ok_or(Error::InvalidArgument("fake stream expected"))?;
                        let (owner, destination, on_settle) =
                            (owner.clone(), destination.clone(), on_settle.clone());
                        fake.submit(move || {
                            if let Some(hook) = &on_settle {
                                hook();
                            }
                            let copied = owner
                                .sub(offset as usize, destination.len())
                                .and_then(|piece| piece.to_vec())
                                .and_then(|bytes| destination.copy_from(&bytes));
                            if copied.is_ok() {
                                TransferResult::Succeeded
                            } else {
                                TransferResult::Failed
                            }
                        })
                    }),
                )
                .expect("committed source")
            })
            .collect()
    }

    /// Sources whose every copy fails (Gufo's throwing `on_copy`).
    fn failing_sources(&self) -> Vec<PersistenceSource> {
        self.buffers
            .iter()
            .map(|buffer| {
                PersistenceSource::committed(
                    buffer.private_file,
                    buffer.file,
                    buffer.owner.len() as u64,
                    buffer.alignment,
                    buffer.charge.clone(),
                    buffer.owner.clone(),
                    Box::new(|_, _: &Region, _: &mut dyn Stream| {
                        Err(Error::Runtime("copy failed".into()))
                    }),
                )
                .expect("committed source")
            })
            .collect()
    }

    fn create_slot(&self) -> FakeSlot {
        self.adapter.create_slot(guard()).expect("slot")
    }

    fn restore(
        &self,
        streams: &StreamedStore,
        checkpoint: u64,
        slot: &mut FakeSlot,
        timing: &mut TransferTiming,
    ) -> bool {
        streams
            .restore(
                CheckpointId(checkpoint),
                self.manifest.compatibility,
                &*self.adapter,
                slot,
                timing,
                &StopToken::none(),
                None,
                None,
            )
            .expect("restore settles")
    }
}

fn ledger(total: usize, ram: usize, staging: usize, pinned: usize) -> ResourceLedger {
    ResourceLedger::new(ResourceLimits::new(total, ram, staging, pinned))
}

fn disk(ledger: &ResourceLedger, path: &Path) -> Arc<DiskStore> {
    Arc::new(DiskStore::open(ledger, path, 1 << 20).expect("disk store"))
}

fn streams(ledger: &ResourceLedger, disk: &Arc<DiskStore>, staging: usize) -> Arc<StreamedStore> {
    Arc::new(
        StreamedStore::new(ledger, disk.clone(), staging, allocate(), lease()).expect("streams"),
    )
}

fn write(
    streams: &StreamedStore,
    file: u32,
    manifest: &DiskManifest,
    sources: &mut [PersistenceSource],
) -> gufo_cache::Result<TransferTiming> {
    let mut timing = TransferTiming::default();
    streams.write(id(file), manifest, sources, &mut timing, &StopToken::none(), None)?;
    Ok(timing)
}

fn queue(
    ledger: &ResourceLedger,
    streams: &Arc<StreamedStore>,
    depth: usize,
    bytes: usize,
    idle: impl Fn() -> bool + Send + Sync + 'static,
    changed: &Arc<Signal>,
    yield_limit: Option<Duration>,
) -> PersistenceQueue {
    let mut config = PersistenceQueueConfig::new(depth, bytes, Arc::new(idle), changed.clone());
    if let Some(limit) = yield_limit {
        config.yield_limit = limit;
    }
    PersistenceQueue::new(ledger, streams.clone(), config).expect("queue")
}

fn job(
    ledger: &ResourceLedger,
    file: u32,
    manifest: &DiskManifest,
    sources: Vec<PersistenceSource>,
) -> PersistenceJob {
    PersistenceJob::new(ledger, id(file), manifest, sources).expect("job")
}

fn open(disk: &DiskStore, checkpoint: CheckpointId) -> Option<gufo_cache::disk::DiskSnapshot> {
    disk.open_snapshot(checkpoint).expect("open snapshot")
}

fn staging_peak(ledger: &ResourceLedger) -> usize {
    ledger.snapshot().peak_bytes[ResourceCategory::TransferStaging.index()]
}

fn chunk_path(directory: &Path, file: DiskFileId) -> std::path::PathBuf {
    directory.join("v2/chunks").join(disk_file_name(file))
}

/// Reads all rows (or the private state) of `slot` through the fake.
fn component_bytes(
    adapter: &FakeAdapter,
    slot: &FakeSlot,
    descriptor: &ComponentDescriptor,
    rows: Rows,
) -> Vec<u8> {
    let bytes = if descriptor.kind == ComponentKind::PrivateState {
        descriptor.state_bytes
    } else {
        rows as usize * descriptor.row_bytes
    };
    let buffer = HostMemory::region(bytes);
    let mut oracle = FakeStream::new();
    let mut completion = if descriptor.kind == ComponentKind::PrivateState {
        adapter.capture_private(slot, descriptor.id, &buffer, &mut oracle)
    } else {
        adapter.copy_rows_out(slot, descriptor.id, 0, rows, &buffer, &mut oracle)
    }
    .expect("oracle capture");
    assert!(completion.succeeded_after_wait());
    buffer.to_vec().expect("host bytes")
}

fn copy_rows() -> CopyRows {
    Arc::new(|source: &Region, destination: &Region, stream: &mut dyn Stream| {
        let fake = stream
            .downcast_mut::<FakeStream>()
            .ok_or(Error::InvalidArgument("fake stream expected"))?;
        let (source, destination) = (source.clone(), destination.clone());
        fake.submit(move || match source.to_vec().and_then(|bytes| destination.copy_from(&bytes)) {
            Ok(()) => TransferResult::Succeeded,
            Err(_) => TransferResult::Failed,
        })
    })
}

#[test]
fn prefetch_reader_can_overtake_hint_workers() {
    let offsets = [0, 4, 8, 12, 16, 20, 24, 28, 32];
    let mut cursor = PrefetchCursor::default();
    assert!(cursor.ready(&offsets, 8));
    assert_eq!(cursor.take(), 0);
    assert!(cursor.ready(&offsets, 8));
    assert_eq!(cursor.take(), 1);
    assert!(!cursor.ready(&offsets, 8));
    // Helpers are still hinting the first files when the reader reaches file
    // 5. Their next work skips consumed files and continues at the reader.
    cursor.reading(5);
    assert!(cursor.ready(&offsets, 8));
    assert_eq!(cursor.take(), 5);
    assert!(cursor.ready(&offsets, 8));
    assert_eq!(cursor.take(), 6);
    assert!(!cursor.ready(&offsets, 8));
    cursor.reading(7);
    assert!(cursor.ready(&offsets, 8));
    assert_eq!(cursor.take(), 7);
    cursor.reading(8);
    assert!(!cursor.ready(&offsets, 8));
    let empty = PrefetchCursor::default();
    assert!(!empty.ready(&[0], 8));
}

#[test]
fn minimum_staging_holds_widest_row() {
    // Private state streams in pieces of any size; rows never split.
    let mixed = [
        ComponentDescriptor::append(1, 1, 4, 256),
        ComponentDescriptor::append(2, 1, 1024, 256),
        ComponentDescriptor::private(3, 1, 1 << 20),
    ];
    assert_eq!(minimum_staging_bytes(&mixed), 1024);
    assert_eq!(minimum_staging_bytes(&mixed[2..]), 1);
}

#[test]
fn prefetch_does_not_validate_or_admit_payload() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 35, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 35);
    let fixture = Fixture::new(&ledger);
    let mut sources = fixture.sources();
    write(&streams, 100, &fixture.manifest, &mut sources).expect("write");
    let snapshot = open(&disk, CheckpointId(1)).expect("snapshot");
    let payload = snapshot.manifest().components[0].chunks[0];
    let before = ledger.snapshot().total_bytes;
    let _ = disk.prefetch_payload(&snapshot, false, &payload, 1);
    let _ = disk.prefetch_payload(&snapshot, false, &payload, 0);
    assert_eq!(ledger.snapshot().total_bytes, before);
    let mut foreign = payload;
    foreign.file = id(999);
    assert!(disk.prefetch_payload(&snapshot, false, &foreign, foreign.bytes).is_err());
    let mut staging = [0u8; 16];
    let read = disk
        .read_payload(&snapshot, false, &payload, &mut staging, &mut |_, _| Ok(()), None)
        .expect("read");
    assert!(!read.verification_cached && read.bytes == payload.bytes);
    let _ = disk.prefetch_payload(&snapshot, false, &payload, payload.bytes);
    corrupt(&chunk_path(dir.path(), payload.file), 0, 0xff);
    let invalid =
        disk.read_payload(&snapshot, false, &payload, &mut staging, &mut |_, _| Ok(()), None);
    assert!(
        matches!(invalid, Err(Error::DiskDependency { private_file: false, file }) if file == payload.file),
        "{invalid:?}"
    );
}

#[test]
fn restore_groups_adjacent_files_within_staging() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 35, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 35);
    let mut fixture = Fixture::with(&ledger, 1, 0, 43);
    let mut sources = fixture.sources();
    write(&streams, 100, &fixture.manifest, &mut sources).expect("write");
    let mut destination = fixture.create_slot();
    let mut restored = TransferTiming::default();
    assert!(fixture.restore(&streams, 1, &mut destination, &mut restored));
    // 19 row chunks and two partial tails become eleven row-aligned
    // transfers, plus one private-state transfer, within 35 bytes.
    assert_eq!((restored.pieces, restored.bytes), (12, 360));
    assert_eq!(fixture.adapter.recurrent_hash(&destination), fixture.hash);
    let next = [88, 91];
    fixture.adapter.append(&mut destination, &next, &next).expect("append");
    fixture.adapter.append(&mut fixture.source, &next, &next).expect("append");
    assert_eq!(
        fixture.adapter.recurrent_hash(&destination),
        fixture.adapter.recurrent_hash(&fixture.source)
    );
    assert_eq!(staging_peak(&ledger), 35);
    // The second file of a group still validates independently; no partial
    // group may leave partially restored state.
    let file = fixture.manifest.components[0].chunks[3].file;
    corrupt(&chunk_path(dir.path(), file), 0, 0xff);
    let mut failed = TransferTiming::default();
    assert!(!fixture.restore(&streams, 1, &mut destination, &mut failed));
    assert!(fixture.adapter.positions(&destination).iter().all(|p| p.valid_rows == 0));
}

/// A restore that must fail: the reported dependency and an empty slot.
fn restore_fails_at(fixture: &Fixture, streams: &StreamedStore, file: DiskFileId) {
    let mut destination = fixture.create_slot();
    let mut failed = TransferTiming::default();
    let mut reported = None;
    let mut report = |private_file: bool, id: gufo_cache::disk::DiskFileId| {
        reported = Some((private_file, id));
    };
    assert!(
        !streams
            .restore(
                CheckpointId(1),
                fixture.manifest.compatibility,
                &*fixture.adapter,
                &mut destination,
                &mut failed,
                &StopToken::none(),
                None,
                Some(&mut report),
            )
            .expect("restore settles")
    );
    assert_eq!(reported, Some((false, file)));
    assert!(fixture.adapter.positions(&destination).iter().all(|p| p.valid_rows == 0));
}

/// Readers fill eight 35-byte pieces in parallel. The copies, their
/// grouping and the restored state equal those of one 35-byte piece; a
/// corrupt file fails the whole restore after every copy settles, and a
/// stop cancels it.
#[test]
fn restore_reads_groups_in_parallel() {
    const PIECE: usize = 35;
    const STAGING: usize = 9 * PIECE;
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, STAGING, 4096);
    let disk = disk(&ledger, dir.path());
    let stop = Arc::new(StopSource::new());
    let leases = Arc::new(AtomicU32::new(0));
    let stop_at = Arc::new(AtomicU32::new(0));
    let lease = {
        let (stop, leases, stop_at) = (stop.clone(), leases.clone(), stop_at.clone());
        Arc::new(move || {
            if leases.fetch_add(1, Ordering::SeqCst) + 1 == stop_at.load(Ordering::SeqCst) {
                stop.request_stop();
            }
            Some(Box::new(FakeStream::delayed()) as Box<dyn Stream>)
        })
    };
    let streams =
        StreamedStore::with_pieces(&ledger, disk.clone(), STAGING, PIECE, allocate(), lease)
            .expect("streams");
    let mut fixture = Fixture::with(&ledger, 1, 0, 43);
    let mut sources = fixture.sources();
    let written = write(&streams, 100, &fixture.manifest, &mut sources).expect("write");
    assert_ne!(written.pieces, 0);
    for _ in 0..20 {
        let mut destination = fixture.create_slot();
        let mut restored = TransferTiming::default();
        assert!(fixture.restore(&streams, 1, &mut destination, &mut restored));
        assert_eq!((restored.pieces, restored.bytes), (12, 360));
        assert_eq!(fixture.adapter.recurrent_hash(&destination), fixture.hash);
    }
    {
        let mut destination = fixture.create_slot();
        let mut restored = TransferTiming::default();
        assert!(fixture.restore(&streams, 1, &mut destination, &mut restored));
        let next = [88, 91];
        fixture.adapter.append(&mut destination, &next, &next).expect("append");
        fixture.adapter.append(&mut fixture.source, &next, &next).expect("append");
        assert_eq!(
            fixture.adapter.recurrent_hash(&destination),
            fixture.adapter.recurrent_hash(&fixture.source)
        );
    }
    assert_eq!(staging_peak(&ledger), STAGING);
    // Stopped after its third copy: nothing restored, no fallback.
    {
        leases.store(0, Ordering::SeqCst);
        stop_at.store(3, Ordering::SeqCst);
        let mut destination = fixture.create_slot();
        let mut cancelled = TransferTiming::default();
        let mut fallback = false;
        let mut fall_back = |_: &mut FakeSlot| fallback = true;
        assert!(
            !streams
                .restore(
                    CheckpointId(1),
                    fixture.manifest.compatibility,
                    &*fixture.adapter,
                    &mut destination,
                    &mut cancelled,
                    &stop.token(),
                    Some(&mut fall_back),
                    None,
                )
                .expect("restore settles")
        );
        assert!(!fallback && destination.is_valid());
        assert!(fixture.adapter.positions(&destination).iter().all(|p| p.valid_rows == 0));
        stop_at.store(0, Ordering::SeqCst);
    }
    // A corrupt file in a later group fails after earlier groups were
    // copied.
    let file = fixture.manifest.components[0].chunks[7].file;
    corrupt(&chunk_path(dir.path(), file), 0, 0xff);
    restore_fails_at(&fixture, &streams, file);
}

/// Pieces smaller than a file: readers read every chunk and the private
/// state piece by piece into successive pieces, which the restoring thread
/// copies.
#[test]
fn restore_reads_large_files_in_pieces() {
    const PIECE: usize = 8;
    const STAGING: usize = 8 * PIECE;
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, STAGING, 4096);
    let disk = disk(&ledger, dir.path());
    let streams =
        StreamedStore::with_pieces(&ledger, disk.clone(), STAGING, PIECE, allocate(), lease())
            .expect("streams");
    let fixture = Fixture::with(&ledger, 1, 0, 43);
    let mut sources = fixture.sources();
    write(&streams, 100, &fixture.manifest, &mut sources).expect("write");
    for _ in 0..20 {
        let mut destination = fixture.create_slot();
        let mut restored = TransferTiming::default();
        assert!(fixture.restore(&streams, 1, &mut destination, &mut restored));
        assert!(restored.bytes == 360 && restored.pieces > 12);
        assert_eq!(fixture.adapter.recurrent_hash(&destination), fixture.hash);
    }
    let file = fixture.manifest.components[0].chunks[5].file;
    corrupt(&chunk_path(dir.path(), file), 9, 0xff);
    restore_fails_at(&fixture, &streams, file);
}

#[test]
fn round_trip_and_failures() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 11, 4096);
    let disk = disk(&ledger, dir.path());
    let allocations = Arc::new(AtomicU32::new(0));
    let counted: StagingAllocator = {
        let allocations = allocations.clone();
        Arc::new(move |bytes| {
            allocations.fetch_add(1, Ordering::Relaxed);
            Ok(HostMemory::region(bytes))
        })
    };
    let streams = StreamedStore::new(&ledger, disk.clone(), 10, counted, lease()).expect("streams");
    let mut fixture = Fixture::new(&ledger);
    {
        let mut sources = fixture.sources();
        let timing = write(&streams, 100, &fixture.manifest, &mut sources).expect("write");
        assert!(timing.bytes == 336 && timing.bytes >= 10 * streams.staging_bytes() as u64);
        assert!(timing.pieces > fixture.buffers.len() as u64);
        assert!(timing.filesystem_ns != 0 && timing.fsync_ns != 0 && timing.stream_wait_ns != 0);
    }
    assert_eq!(allocations.load(Ordering::Relaxed), 1);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    {
        let snapshot = open(&disk, CheckpointId(1)).expect("snapshot");
        let mut reused = snapshot.manifest().clone();
        reused.checkpoint = CheckpointId(2);
        reused.tokens.truncate(4);
        reused.components.truncate(1);
        reused.components[0].position.valid_rows = 4;
        reused.components[0].chunks.truncate(1);
        let timing = write(&streams, 101, &reused, &mut []).expect("reuse");
        assert_eq!(timing.bytes, 0);
    }
    assert!(disk.retire(CheckpointId(2)).expect("retire"));
    {
        // Serving queues later checkpoints with the same immutable chunks
        // before their first publication supplied checksums.
        let mut reused = fixture.manifest.clone();
        reused.checkpoint = CheckpointId(3);
        reused.tokens.truncate(4);
        reused.components.truncate(1);
        reused.components[0].position.valid_rows = 4;
        reused.components[0].chunks.truncate(1);
        let mut sources = fixture.sources();
        let timing = write(&streams, 102, &reused, &mut sources[..1]).expect("write");
        assert_eq!(timing.bytes, 0);
        let original = open(&disk, CheckpointId(1)).expect("original");
        let published = open(&disk, CheckpointId(3)).expect("published");
        for i in 0..reused.components.len() {
            assert_eq!(
                published.manifest().components[i].chunks[0],
                original.manifest().components[i].chunks[0]
            );
        }
    }
    assert!(disk.retire(CheckpointId(3)).expect("retire"));
    {
        // Publishing {3} verified the shared chunks; private state has not
        // been read since it was written.
        let snapshot = open(&disk, CheckpointId(1)).expect("snapshot");
        let payload = snapshot
            .manifest()
            .components
            .iter()
            .find_map(|c| c.private_state)
            .expect("private state");
        let baseline = ledger.snapshot().total_bytes;
        let mut piece = [0u8; 5];
        for fault in [LedgerStep::Reserve, LedgerStep::Convert] {
            ledger.fail_after(fault, 0).expect("fault");
            let read = disk
                .read_payload(&snapshot, true, &payload, &mut piece, &mut |_, _| Ok(()), None)
                .expect("read");
            assert!(!read.verification_cached && read.bytes == payload.bytes);
            ledger.clear_faults();
            assert_eq!(ledger.snapshot().total_bytes, baseline);
        }
    }
    let mut destination = fixture.create_slot();
    let mut timing = TransferTiming::default();
    assert!(fixture.restore(&streams, 1, &mut destination, &mut timing));
    assert_eq!(fixture.adapter.positions(&destination), fixture.adapter.positions(&fixture.source));
    assert_eq!(fixture.adapter.recurrent_hash(&destination), fixture.hash);
    for descriptor in fixture.adapter.components() {
        let rows =
            fixture.adapter.positions(&fixture.source)[descriptor.id.0 as usize - 1].valid_rows;
        assert_eq!(
            component_bytes(&fixture.adapter, &destination, descriptor, rows),
            component_bytes(&fixture.adapter, &fixture.source, descriptor, rows)
        );
    }
    let next = [88, 91];
    fixture.adapter.append(&mut destination, &next, &next).expect("append");
    fixture.adapter.append(&mut fixture.source, &next, &next).expect("append");
    assert_eq!(
        fixture.adapter.recurrent_hash(&destination),
        fixture.adapter.recurrent_hash(&fixture.source)
    );
    assert_eq!(staging_peak(&ledger), 10);
    // Verification survives an identical identity and is discarded on a
    // changed inode, size, mtime or ctime. All bytes are read on a hit too.
    {
        let snapshot = open(&disk, CheckpointId(1)).expect("snapshot");
        let payload = snapshot.manifest().components[0].chunks[0];
        let mut staging = [0u8; 5];
        let stats = disk
            .read_payload(&snapshot, false, &payload, &mut staging, &mut |_, _| Ok(()), None)
            .expect("read");
        assert!(stats.verification_cached && stats.bytes == payload.bytes);
        assert!(!disk.retire(CheckpointId(1)).expect("retire"));
    }
    corrupt(&chunk_path(dir.path(), id(1)), 0, 99);
    {
        // Resolving an unspecified checksum still attests the existing file;
        // a new durable checkpoint cannot hide a corrupt shared chunk.
        let mut reused = fixture.manifest.clone();
        reused.checkpoint = CheckpointId(4);
        reused.tokens.truncate(4);
        reused.components.truncate(1);
        reused.components[0].position.valid_rows = 4;
        reused.components[0].chunks.truncate(1);
        let mut sources = fixture.sources();
        let rejected = write(&streams, 103, &reused, &mut sources[..1]);
        assert!(matches!(rejected, Err(Error::DiskDependency { .. })), "{rejected:?}");
        assert!(open(&disk, CheckpointId(4)).is_none());
    }
    let mut fallback = false;
    let adapter = fixture.adapter.clone();
    let restored = streams
        .restore(
            CheckpointId(1),
            fixture.manifest.compatibility,
            &*fixture.adapter,
            &mut destination,
            &mut timing,
            &StopToken::none(),
            Some(&mut |slot: &mut FakeSlot| {
                assert!(slot.is_valid());
                assert!(adapter.positions(slot).iter().all(|p| p.valid_rows == 0));
                fallback = true;
                adapter.append(slot, &next, &next).expect("append");
            }),
            None,
        )
        .expect("restore settles");
    assert!(!restored);
    assert!(fallback && fixture.adapter.positions(&destination)[0].valid_rows == 2);
    // No leaked read pin after failure.
    assert!(disk.retire(CheckpointId(1)).expect("retire"));
    {
        let mut sources = fixture.sources();
        write(&streams, 100, &fixture.manifest, &mut sources).expect("rewrite");
    }
    let stop = StopSource::new();
    let leases = Arc::new(AtomicU32::new(0));
    let cancelling: StreamLease = {
        let (stop, leases) = (stop.clone(), leases.clone());
        Arc::new(move || {
            if leases.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                stop.request_stop();
            }
            Some(Box::new(FakeStream::delayed()) as Box<dyn Stream>)
        })
    };
    let cancellable =
        StreamedStore::new(&ledger, disk.clone(), 1, allocate(), cancelling).expect("streams");
    // A row larger than staging fails before begin_restore and still cold
    // invalidates.
    assert!(!fixture.restore(&cancellable, 1, &mut destination, &mut timing));
}

#[test]
fn live_rows_stream_without_whole_history_backing() {
    for retire in [false, true] {
        let dir = directory();
        let ledger = ledger(1 << 22, 1 << 21, 8, 4096);
        let disk = disk(&ledger, dir.path());
        let streams = streams(&ledger, &disk, 8);
        let mut fixture = Fixture::new(&ledger);
        fixture.buffers.retain(|b| b.private_file);
        let slot =
            LeasedSlot::new(&ledger, fixture.adapter.clone(), FakeStream::boxed(), SlotId(1), None)
                .expect("slot");
        let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
        let tokens = fixture.manifest.tokens.clone();
        fixture
            .adapter
            .append(lease.execution().expect("execution"), &tokens, &tokens[..36])
            .expect("append");
        let mut sources = fixture.sources();
        let before = ledger.snapshot();
        for component in &fixture.manifest.components {
            let d = component.descriptor;
            if d.kind != ComponentKind::AppendRows {
                continue;
            }
            let view = fixture
                .adapter
                .borrow_rows_view(
                    lease.slot().expect("slot"),
                    d.id,
                    0,
                    component.position.valid_rows,
                )
                .expect("view");
            let rows =
                lease.observe(d.id, 0, component.position.valid_rows, view).expect("observe");
            let mut first = 0;
            for chunk in &component.chunks {
                sources.push(
                    PersistenceSource::observed(
                        false,
                        chunk.file,
                        chunk.bytes,
                        d.row_bytes,
                        rows.clone(),
                        first,
                        copy_rows(),
                    )
                    .expect("observed source"),
                );
                first += chunk.bytes as usize;
            }
        }
        let after = ledger.snapshot();
        // Observations cost metadata only, with no assignment or spill.
        for category in [
            ResourceCategory::BackingFree,
            ResourceCategory::BackingAssigned,
            ResourceCategory::BackingMaterialized,
        ] {
            assert_eq!(before.category(category), after.category(category));
        }
        if retire {
            fixture
                .adapter
                .guard_rows(lease.execution().expect("execution"), TARGET, 0, 40)
                .expect("guard");
            assert!(write(&streams, 100, &fixture.manifest, &mut sources).is_err());
            assert!(open(&disk, CheckpointId(1)).is_none());
        } else {
            write(&streams, 100, &fixture.manifest, &mut sources).expect("write");
            let mut restored = fixture.create_slot();
            let mut timing = TransferTiming::default();
            assert!(fixture.restore(&streams, 1, &mut restored, &mut timing));
            assert_eq!(fixture.adapter.recurrent_hash(&restored), fixture.hash);
        }
        drop(sources);
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    }
}

/// Borrows target rows [0, 4) of `lease` into fresh assigned backing.
fn borrow_first_chunk(
    ledger: &ResourceLedger,
    lease: &mut gufo_cache::SlotLease<FakeAdapter>,
    source: Option<Region>,
) -> (Arc<gufo_cache::BorrowedRows>, Region, ResourceCharge) {
    let allocation = HostMemory::region(16);
    let pool = ledger
        .reserve(ResourceCategory::BackingFree, 16)
        .and_then(|mut r| r.convert())
        .expect("pool");
    let reservation = pool.reserve_backing(ResourceCategory::BackingAssigned).expect("assign");
    let rows = lease
        .borrow(
            TARGET,
            0,
            4,
            AssignedBacking { reservation, owner: allocation.clone(), bytes: allocation.clone() },
            source,
        )
        .expect("borrow");
    (rows, allocation, pool)
}

#[test]
fn borrowed_sources_wait_without_blocking_foreground() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 11, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 10);
    let fixture = Fixture::new(&ledger);
    let slot =
        LeasedSlot::new(&ledger, fixture.adapter.clone(), FakeStream::boxed(), SlotId(1), None)
            .expect("slot");
    let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
    let tokens = fixture.manifest.tokens.clone();
    fixture
        .adapter
        .append(lease.execution().expect("execution"), &tokens, &tokens[..36])
        .expect("append");
    let (rows, allocation, _pool) = borrow_first_chunk(&ledger, &mut lease, None);
    let committed = fixture.sources();
    let mut sources = vec![
        PersistenceSource::borrowed(false, fixture.buffers[0].file, 16, 4, rows.clone(), None)
            .expect("source"),
    ];
    sources.extend(committed.into_iter().skip(1));
    {
        let queue = queue(&ledger, &streams, 2, 4096, || true, &Arc::default(), None);
        assert!(queue.try_submit(job(&ledger, 100, &fixture.manifest, sources)));
        // An assigned reservation is pinned before materialization, without
        // a second physical charge or a reader pin blocking mutation.
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, 336);
        assert!(rows.location().is_some());
        assert!(open(&disk, CheckpointId(1)).is_none());
        let foreground = Fixture::with(&ledger, 2, 100, 40);
        let mut foreground_sources = foreground.sources();
        write(&streams, 200, &foreground.manifest, &mut foreground_sources)
            .expect("foreground write");
        assert!(open(&disk, CheckpointId(2)).is_some());
        assert!(open(&disk, CheckpointId(1)).is_none());
        // Cold reassignment preserves before invalidation. The worker then
        // reads that immutable backing and publishes the original frontier.
        lease.commit().expect("commit");
        let _replacement = slot.acquire(None, &StopToken::none()).expect("replacement");
        assert!(rows.location().is_none());
        queue.drain();
        assert_eq!(queue.stats().completed, 1);
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
        let mut restored = fixture.create_slot();
        let mut timing = TransferTiming::default();
        assert!(fixture.restore(&streams, 1, &mut restored, &mut timing));
        assert_eq!(fixture.adapter.recurrent_hash(&restored), fixture.hash);
        let restored_rows = HostMemory::region(16);
        let mut capture = fixture
            .adapter
            .copy_rows_out(&restored, TARGET, 0, 4, &restored_rows, &mut FakeStream::new())
            .expect("capture");
        assert!(capture.succeeded_after_wait());
        assert_eq!(restored_rows.to_vec().expect("bytes"), allocation.to_vec().expect("bytes"));
    }
}

#[test]
fn live_borrowed_sources_publish_from_slot() {
    // With live reads, rows still in a leased slot are copied from there
    // under a reader pin: the job neither waits for preservation nor
    // materializes.
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 11, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 10);
    let fixture = Fixture::new(&ledger);
    let slot =
        LeasedSlot::new(&ledger, fixture.adapter.clone(), FakeStream::boxed(), SlotId(1), None)
            .expect("slot");
    let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
    let tokens = fixture.manifest.tokens.clone();
    fixture
        .adapter
        .append(lease.execution().expect("execution"), &tokens, &tokens[..36])
        .expect("append");
    let native = HostMemory::region(16);
    let mut read = fixture
        .adapter
        .copy_rows_out(lease.slot().expect("slot"), TARGET, 0, 4, &native, &mut FakeStream::new())
        .expect("read");
    assert!(read.succeeded_after_wait());
    let (rows, _allocation, _pool) = borrow_first_chunk(&ledger, &mut lease, Some(native.clone()));
    let live_reads = Arc::new(AtomicU32::new(0));
    let reader: CopyRows = {
        let live_reads = live_reads.clone();
        Arc::new(move |source: &Region, destination: &Region, _: &mut dyn Stream| {
            live_reads.fetch_add(1, Ordering::Relaxed);
            destination.copy_from(&source.to_vec()?)?;
            Ok(gufo_cache::Completion::succeeded())
        })
    };
    let committed = fixture.sources();
    let mut sources = vec![
        PersistenceSource::borrowed(
            false,
            fixture.buffers[0].file,
            16,
            4,
            rows.clone(),
            Some(reader),
        )
        .expect("source"),
    ];
    sources.extend(committed.into_iter().skip(1));
    let queue = queue(&ledger, &streams, 2, 4096, || true, &Arc::default(), None);
    assert!(queue.try_submit(job(&ledger, 100, &fixture.manifest, sources)));
    queue.drain();
    assert!(queue.stats().completed == 1 && live_reads.load(Ordering::Relaxed) != 0);
    assert!(rows.location().is_some());
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    let mut restored = fixture.create_slot();
    let mut timing = TransferTiming::default();
    assert!(fixture.restore(&streams, 1, &mut restored, &mut timing));
    assert_eq!(fixture.adapter.recurrent_hash(&restored), fixture.hash);
    let restored_rows = HostMemory::region(16);
    let mut capture = fixture
        .adapter
        .copy_rows_out(&restored, TARGET, 0, 4, &restored_rows, &mut FakeStream::new())
        .expect("capture");
    assert!(capture.succeeded_after_wait());
    assert_eq!(restored_rows.to_vec().expect("bytes"), native.to_vec().expect("bytes"));
    lease.commit().expect("commit");
}

fn stop_waiting_borrowed_publication(fail_idle: bool) {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 11, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 10);
    let fixture = Fixture::new(&ledger);
    let spill = IdleSpillConfig {
        piece_bytes: 16,
        acquire_stream: lease(),
        device_idle: Arc::new(move || fail_idle),
        reassignment_batch_size: 1,
    };
    let slot = LeasedSlot::new(
        &ledger,
        fixture.adapter.clone(),
        FakeStream::boxed(),
        SlotId(1),
        Some(spill),
    )
    .expect("slot");
    let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
    let tokens = fixture.manifest.tokens.clone();
    fixture
        .adapter
        .append(lease.execution().expect("execution"), &tokens, &tokens[..36])
        .expect("append");
    let (rows, _allocation, _pool) = borrow_first_chunk(&ledger, &mut lease, None);
    let committed = fixture.sources();
    let mut sources = vec![
        PersistenceSource::borrowed(false, fixture.buffers[0].file, 16, 4, rows.clone(), None)
            .expect("source"),
    ];
    sources.extend(committed.into_iter().skip(1));
    let queue = queue(&ledger, &streams, 2, 4096, || true, &Arc::default(), None);
    assert!(queue.try_submit(job(&ledger, 100, &fixture.manifest, sources)));
    let mut lease = Some(lease);
    if fail_idle {
        fixture.adapter.fail_next_transfer();
        lease.take().expect("lease").commit().expect("commit");
        queue.drain();
        assert_eq!(queue.stats().failed, 1);
        assert!(rows.preservation_failed());
    } else {
        queue.stop();
    }
    assert!(open(&disk, CheckpointId(1)).is_none());
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    // Cancellation does not retire retained source rows or consume their
    // reservation; the original live execution can still preserve them.
    assert!(rows.location().is_some());
    assert!(rows.is_valid());
    if let Some(lease) = lease {
        lease.commit().expect("commit");
    }
    let _replacement = slot.acquire(None, &StopToken::none()).expect("replacement");
    assert!(rows.location().is_none());
    assert!(!rows.preservation_failed());
}

#[test]
fn stop_waiting_borrowed_publication_cancelled() {
    stop_waiting_borrowed_publication(false);
}

#[test]
fn stop_waiting_borrowed_publication_failed_idle() {
    stop_waiting_borrowed_publication(true);
}

#[test]
fn cancel_restore() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let fixture = Fixture::new(&ledger);
    let stop = StopSource::new();
    let leases = Arc::new(AtomicU32::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let cancelling: StreamLease = {
        let (stop, leases, cancel) = (stop.clone(), leases.clone(), cancel.clone());
        Arc::new(move || {
            if cancel.load(Ordering::Relaxed) && leases.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                stop.request_stop();
            }
            Some(Box::new(FakeStream::delayed()) as Box<dyn Stream>)
        })
    };
    let streams =
        StreamedStore::new(&ledger, disk.clone(), 16, allocate(), cancelling).expect("streams");
    let mut sources = fixture.sources();
    write(&streams, 100, &fixture.manifest, &mut sources).expect("write");
    let mut destination = fixture.create_slot();
    cancel.store(true, Ordering::Relaxed);
    let mut fallback = false;
    let mut timing = TransferTiming::default();
    let restored = streams
        .restore(
            CheckpointId(1),
            fixture.manifest.compatibility,
            &*fixture.adapter,
            &mut destination,
            &mut timing,
            &stop.token(),
            Some(&mut |_: &mut FakeSlot| fallback = true),
            None,
        )
        .expect("restore settles");
    assert!(!restored);
    assert!(leases.load(Ordering::Relaxed) == 3 && !fallback && destination.is_valid());
    assert!(fixture.adapter.positions(&destination).iter().all(|p| p.valid_rows == 0));
    assert!(disk.retire(CheckpointId(1)).expect("retire"));
}

#[test]
fn queue_bounds_and_yield() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let first = Fixture::new(&ledger);
    let second = Fixture::with(&ledger, 2, 30, 40);
    let third = Fixture::with(&ledger, 3, 60, 40);
    let idle = Idle::new(false);
    let copied = Arc::new(AtomicBool::new(false));
    let queue = {
        let flag = idle.clone();
        queue(
            &ledger,
            &streams,
            2,
            672,
            move || flag.load(Ordering::Relaxed),
            &idle.changed,
            Some(Duration::from_secs(3600)),
        )
    };
    let on_copy: Hook = {
        let copied = copied.clone();
        Some(Arc::new(move || copied.store(true, Ordering::Relaxed)))
    };
    assert!(queue.try_submit(job(
        &ledger,
        100,
        &first.manifest,
        first.sources_with(on_copy, None, &[])
    )));
    assert!(!queue.try_submit(job(&ledger, 101, &first.manifest, first.sources())));
    assert!(queue.try_submit(job(&ledger, 102, &second.manifest, second.sources())));
    assert!(queue.try_submit(job(&ledger, 103, &third.manifest, third.sources())));
    let stats = queue.stats();
    assert!(stats.pending == 2 && stats.pinned_bytes == 672);
    assert!(stats.coalesced == 1 && stats.superseded == 1 && stats.skipped == 0);
    assert!(!copied.load(Ordering::Relaxed));
    assert_eq!(stats.accepted, 3);
    // While the writer yields, committed sources hold no live slot readers
    // and no disk metadata lock.
    let lookup = {
        let disk = disk.clone();
        within(Duration::from_secs(2), move || open(&disk, CheckpointId(99)).is_none())
    };
    assert_eq!(lookup, Some(true));
    let counters = {
        let disk = disk.clone();
        within(Duration::from_secs(2), move || {
            let _ = disk.stats();
        })
    };
    assert!(counters.is_some());
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    let stats = queue.stats();
    assert!(stats.completed == 2 && stats.failed == 0 && stats.pending == 0);
    assert!(stats.peak_pending == 2 && stats.peak_pinned_bytes == 672);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    assert_eq!(disk.entries().len(), 2);
    // The recent job survives a full optional queue.
    assert!(open(&disk, CheckpointId(3)).is_some());
    assert_eq!(ledger.snapshot().peak_persistence_pinned_bytes, 672);
    idle.store(false, Ordering::Relaxed);
    assert!(queue.try_submit(job(&ledger, 103, &third.manifest, third.sources())));
    queue.stop();
    assert!(queue.stats().pending == 0 && queue.stats().pinned_bytes == 0);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
}

#[test]
fn busy_model_yield_is_bounded() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let fixture = Fixture::new(&ledger);
    // A model that is never idle must not keep a job's pins forever.
    let queue = queue(
        &ledger,
        &streams,
        1,
        336,
        || false,
        &Arc::default(),
        Some(Duration::from_millis(20)),
    );
    assert!(queue.try_submit(job(&ledger, 100, &fixture.manifest, fixture.sources())));
    queue.drain();
    assert_eq!(queue.stats().completed, 1);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    assert!(open(&disk, CheckpointId(1)).is_some());
}

fn wait_started(started: &AtomicBool) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !started.load(Ordering::Relaxed) && Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(started.load(Ordering::Relaxed));
}

#[test]
fn newest_pending_frontier_survives() {
    for learned in [false, true] {
        for pin_failure in [false, true] {
            let dir = directory();
            let ledger = ledger(1 << 22, 1 << 21, 16, if pin_failure { 780 } else { 8192 });
            let disk = disk(&ledger, dir.path());
            let streams = streams(&ledger, &disk, 16);
            let active = Fixture::new(&ledger);
            let mut prior = Fixture::with(&ledger, 2, 30, 48);
            let next = Fixture::with(&ledger, 3, 60, 56);
            if learned {
                prior.manifest.purpose = CheckpointPurpose::Learned;
            }
            let idle = Idle::new(false);
            let started = Arc::new(AtomicBool::new(false));
            let discarded = Arc::new(AtomicBool::new(false));
            let query: Arc<OnceLock<Weak<PersistenceQueue>>> = Arc::new(OnceLock::new());
            let mut config = {
                let (idle, started, changed) =
                    (idle.clone(), started.clone(), idle.changed.clone());
                PersistenceQueueConfig::new(
                    2,
                    800,
                    Arc::new(move || {
                        started.store(true, Ordering::Relaxed);
                        idle.load(Ordering::Relaxed)
                    }),
                    changed,
                )
            };
            config.yield_limit = Duration::from_secs(3600);
            config.completed = {
                let (query, discarded) = (query.clone(), discarded.clone());
                Some(Arc::new(move |checkpoint: CheckpointId, outcome| {
                    if checkpoint == CheckpointId(2) && outcome.is_err() {
                        // Replacement callbacks may query the queue; neither
                        // runs under the queue lock.
                        let queue = query.get().and_then(Weak::upgrade).expect("queue");
                        assert!(queue.stats().pending <= 2);
                        discarded.store(true, Ordering::Relaxed);
                    }
                }))
            };
            let queue =
                Arc::new(PersistenceQueue::new(&ledger, streams.clone(), config).expect("queue"));
            let _ = query.set(Arc::downgrade(&queue));
            assert!(queue.try_submit(job(&ledger, 100, &active.manifest, active.sources())));
            wait_started(&started);
            assert!(queue.try_submit(job(&ledger, 101, &prior.manifest, prior.sources())));
            assert_eq!(
                queue.try_submit(job(&ledger, 102, &next.manifest, next.sources())),
                !learned && !pin_failure
            );
            assert_eq!(discarded.load(Ordering::Relaxed), !learned);
            let expected = if learned {
                736
            } else if pin_failure {
                336
            } else {
                800
            };
            assert_eq!(queue.stats().pinned_bytes, expected);
            assert!(
                ledger.snapshot().peak_persistence_pinned_bytes
                    <= if pin_failure { 780 } else { 800 }
            );
            idle.store(true, Ordering::Relaxed);
            queue.drain();
            assert!(open(&disk, CheckpointId(1)).is_some());
            assert_eq!(open(&disk, CheckpointId(2)).is_some(), learned);
            assert_eq!(open(&disk, CheckpointId(3)).is_some(), !learned && !pin_failure);
            assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
            if !learned && !pin_failure {
                let mut destination = next.create_slot();
                let mut timing = TransferTiming::default();
                assert!(next.restore(&streams, 3, &mut destination, &mut timing));
                assert_eq!(next.adapter.recurrent_hash(&destination), next.hash);
            }
        }
    }
}

#[test]
fn generated_jobs_yield_to_prompt_anchors() {
    for depth in [2usize, 3] {
        let dir = directory();
        let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
        let disk = disk(&ledger, dir.path());
        let streams = streams(&ledger, &disk, 16);
        let mut active = Fixture::with(&ledger, 1, 120, 40);
        let anchor = Fixture::with(&ledger, 2, 30, 40);
        let mut generated = Fixture::with(&ledger, 3, 60, 48);
        let latest = Fixture::with(&ledger, 4, 90, 56);
        active.manifest.compatibility[1] = 1;
        generated.manifest.purpose = CheckpointPurpose::Generated;
        let idle = Idle::new(false);
        let started = Arc::new(AtomicBool::new(false));
        let queue = {
            let (idle, started, changed) = (idle.clone(), started.clone(), idle.changed.clone());
            queue(
                &ledger,
                &streams,
                depth,
                8192,
                move || {
                    started.store(true, Ordering::Relaxed);
                    idle.load(Ordering::Relaxed)
                },
                &changed,
                Some(Duration::from_secs(3600)),
            )
        };
        assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
        wait_started(&started);
        assert!(queue.try_submit(job(&ledger, 1001, &anchor.manifest, anchor.sources())));
        let accepted =
            queue.try_submit(job(&ledger, 1002, &generated.manifest, generated.sources()));
        assert_eq!(accepted, depth == 3);
        if depth == 3 {
            assert!(queue.try_submit(job(&ledger, 1003, &latest.manifest, latest.sources())));
        }
        idle.store(true, Ordering::Relaxed);
        queue.drain();
        assert!(open(&disk, CheckpointId(1)).is_some());
        assert!(open(&disk, CheckpointId(2)).is_some());
        assert!(open(&disk, CheckpointId(3)).is_none());
        assert_eq!(open(&disk, CheckpointId(4)).is_some(), depth == 3);
    }
}

#[test]
fn coalescing_keeps_frontier_headroom() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let mut active = Fixture::with(&ledger, 1, 100, 40);
    let anchor = Fixture::with(&ledger, 2, 200, 32);
    let mut prior = Fixture::with(&ledger, 3, 300, 48);
    let mut next = Fixture::with(&ledger, 4, 400, 56);
    let mut latest = Fixture::with(&ledger, 5, 500, 64);
    active.manifest.compatibility[1] = 1;
    for fixture in [&mut prior, &mut next, &mut latest] {
        fixture.manifest.purpose = CheckpointPurpose::Generated;
    }
    let idle = Idle::new(false);
    let started = Arc::new(AtomicBool::new(false));
    let queue = {
        let (idle, started, changed) = (idle.clone(), started.clone(), idle.changed.clone());
        queue(
            &ledger,
            &streams,
            4,
            3000,
            move || {
                started.store(true, Ordering::Relaxed);
                idle.load(Ordering::Relaxed)
            },
            &changed,
            Some(Duration::from_secs(3600)),
        )
    };
    assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
    wait_started(&started);
    assert!(queue.try_submit(job(&ledger, 1001, &anchor.manifest, anchor.sources())));
    assert!(queue.try_submit(job(&ledger, 1002, &prior.manifest, prior.sources())));
    assert!(queue.try_submit(job(&ledger, 1003, &next.manifest, next.sources())));
    let before = queue.stats().pinned_bytes;
    assert!(before <= 1500);
    // Replacing the older generated job would stay below the byte bound but
    // cross the half-budget headroom generated writes must also obey.
    assert!(!queue.try_submit(job(&ledger, 1004, &latest.manifest, latest.sources())));
    assert_eq!(queue.stats().pinned_bytes, before);
    assert_eq!(queue.stats().superseded, 0);
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    for (checkpoint, present) in [(2, true), (3, true), (4, true), (5, false)] {
        assert_eq!(open(&disk, CheckpointId(checkpoint)).is_some(), present);
    }
}

#[test]
fn discard_pending_releases_pins_and_drain_waits_for_its_callback() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let active = Fixture::with(&ledger, 1, 100, 40);
    let pending = Fixture::with(&ledger, 2, 200, 40);
    let idle = Idle::new(false);
    let started = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let mut config = {
        let (idle, started, changed) = (idle.clone(), started.clone(), idle.changed.clone());
        PersistenceQueueConfig::new(
            2,
            8192,
            Arc::new(move || {
                started.store(true, Ordering::Relaxed);
                idle.load(Ordering::Relaxed)
            }),
            changed,
        )
    };
    config.yield_limit = Duration::from_secs(3600);
    config.completed = {
        let (entered, release) = (entered.clone(), release.clone());
        Some(Arc::new(move |checkpoint: CheckpointId, outcome| {
            if checkpoint == CheckpointId(2) {
                assert!(matches!(outcome, Err(Unpublished::Superseded)));
                entered.wait();
                release.wait();
            }
        }))
    };
    let queue = PersistenceQueue::new(&ledger, streams.clone(), config).expect("queue");
    assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
    wait_started(&started);
    assert!(!queue.discard_pending(CheckpointId(1), false));
    assert!(queue.try_submit(job(&ledger, 1001, &pending.manifest, pending.sources())));
    let drained = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let discarded = scope.spawn(|| queue.discard_pending(CheckpointId(2), false));
        entered.wait();
        idle.store(true, Ordering::Relaxed);
        let drain = scope.spawn(|| {
            queue.drain();
            drained.store(true, Ordering::SeqCst);
        });
        let settle = Instant::now() + Duration::from_secs(2);
        while queue.stats().pending != 0 && Instant::now() < settle {
            std::thread::yield_now();
        }
        assert_eq!(queue.stats().pending, 0);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!drained.load(Ordering::SeqCst), "drain ended before the discard callback");
        release.wait();
        assert!(discarded.join().expect("discard"));
        drain.join().expect("drain");
    });
    assert_eq!(queue.stats().superseded, 1);
    assert_eq!(queue.stats().pinned_bytes, 0);
    assert!(!queue.discard_pending(CheckpointId(2), false));
    assert!(open(&disk, CheckpointId(1)).is_some());
    assert!(open(&disk, CheckpointId(2)).is_none());
}

#[test]
fn first_pending_anchor_survives_coalescing() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let mut active = Fixture::with(&ledger, 1, 120, 40);
    let anchor = Fixture::with(&ledger, 2, 30, 40);
    let middle = Fixture::with(&ledger, 3, 60, 48);
    let latest = Fixture::with(&ledger, 4, 90, 56);
    active.manifest.compatibility[1] = 1;
    let idle = Idle::new(false);
    let started = Arc::new(AtomicBool::new(false));
    let queue = {
        let (idle, started, changed) = (idle.clone(), started.clone(), idle.changed.clone());
        queue(
            &ledger,
            &streams,
            3,
            1136,
            move || {
                started.store(true, Ordering::Relaxed);
                idle.load(Ordering::Relaxed)
            },
            &changed,
            Some(Duration::from_secs(3600)),
        )
    };
    assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
    wait_started(&started);
    assert!(queue.try_submit(job(&ledger, 1001, &anchor.manifest, anchor.sources())));
    assert!(queue.try_submit(job(&ledger, 1002, &middle.manifest, middle.sources())));
    assert_eq!(queue.stats().superseded, 0);
    assert!(queue.try_submit(job(&ledger, 1003, &latest.manifest, latest.sources())));
    assert!(queue.stats().superseded == 1 && queue.stats().coalesced == 1);
    assert!(queue.stats().pending == 3 && queue.stats().pinned_bytes == 1136);
    assert!(ledger.snapshot().peak_persistence_pinned_bytes <= 1136);
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    for (checkpoint, present) in [(1, true), (2, true), (3, false), (4, true)] {
        assert_eq!(open(&disk, CheckpointId(checkpoint)).is_some(), present);
    }
    let mut destination = latest.create_slot();
    let mut timing = TransferTiming::default();
    assert!(latest.restore(&streams, 4, &mut destination, &mut timing));
    assert_eq!(latest.adapter.recurrent_hash(&destination), latest.hash);
}

/// A prompt checkpoint is the disk spacing prior of its conversation: the
/// cache refused the checkpoints within one step above it while it was
/// queued. Only an earlier prompt checkpoint anchors it, so a learned branch
/// point or a generated turn end queued ahead must not let a deeper prompt
/// coalesce it (Gufo #2015: the first turn never reached disk).
#[test]
fn first_prompt_anchor_survives_behind_unspaced_checkpoint() {
    for purpose in [CheckpointPurpose::Learned, CheckpointPurpose::Generated] {
        let dir = directory();
        let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
        let disk = disk(&ledger, dir.path());
        let streams = streams(&ledger, &disk, 16);
        let mut active = Fixture::with(&ledger, 1, 120, 40);
        let mut unspaced = Fixture::with(&ledger, 2, 30, 40);
        let prompt = Fixture::with(&ledger, 3, 60, 48);
        let latest = Fixture::with(&ledger, 4, 90, 56);
        active.manifest.compatibility[1] = 1;
        unspaced.manifest.purpose = purpose;
        let idle = Idle::new(false);
        let started = Arc::new(AtomicBool::new(false));
        let queue = {
            let (idle, started, changed) = (idle.clone(), started.clone(), idle.changed.clone());
            queue(
                &ledger,
                &streams,
                4,
                4096,
                move || {
                    started.store(true, Ordering::Relaxed);
                    idle.load(Ordering::Relaxed)
                },
                &changed,
                Some(Duration::from_secs(3600)),
            )
        };
        assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
        wait_started(&started);
        assert!(queue.try_submit(job(&ledger, 1001, &unspaced.manifest, unspaced.sources())));
        assert!(queue.try_submit(job(&ledger, 1002, &prompt.manifest, prompt.sources())));
        assert!(queue.try_submit(job(&ledger, 1003, &latest.manifest, latest.sources())));
        assert!(
            queue.stats().superseded == 0 && queue.stats().coalesced == 0,
            "{purpose:?} ahead keeps the first prompt checkpoint queued"
        );
        idle.store(true, Ordering::Relaxed);
        queue.drain();
        for checkpoint in 1..=4 {
            assert!(open(&disk, CheckpointId(checkpoint)).is_some(), "{purpose:?} {checkpoint}");
        }
    }
}

/// A capture of a child that inherits a parent's chunk files while the
/// parent's write is still queued, as the component text cache's captures
/// do: its own sources cover the rest, and it depends on the parent's
/// shared sources.
struct Inheriting {
    manifest: DiskManifest,
    sources: Vec<PersistenceSource>,
    dependencies: Vec<PersistenceDependency>,
    /// The child's own chunk files the inherited ones replace.
    replaced: Vec<DiskFileId>,
}

fn inherit(
    child: &Fixture,
    parent: &Fixture,
    parent_sources: &mut [PersistenceSource],
) -> Inheriting {
    let mut manifest = child.manifest.clone();
    let (mut replaced, mut inherited) = (Vec::new(), Vec::new());
    for (component, from) in manifest.components.iter_mut().zip(&parent.manifest.components) {
        for (chunk, from) in component.chunks.iter_mut().zip(&from.chunks) {
            replaced.push(chunk.file);
            inherited.push(from.file);
            *chunk = DiskPayload { file: from.file, bytes: from.bytes, checksum: 0 };
        }
    }
    assert!(!inherited.is_empty());
    let dependencies: Vec<PersistenceDependency> = parent_sources
        .iter_mut()
        .map(PersistenceSource::dependency)
        .filter(|dependency| !dependency.is_empty() && inherited.contains(&dependency.file()))
        .collect();
    assert_eq!(dependencies.len(), inherited.len());
    let sources = child.sources_with(None, None, &replaced);
    Inheriting { manifest, sources, dependencies, replaced }
}

fn dependent_job(
    ledger: &ResourceLedger,
    file: u32,
    manifest: &DiskManifest,
    sources: Vec<PersistenceSource>,
    dependencies: &[PersistenceDependency],
) -> PersistenceJob {
    PersistenceJob::with_dependencies(ledger, id(file), manifest, sources, dependencies.to_vec())
        .expect("job")
}

/// Buffer bytes of `fixture`, only of `only`'s files unless empty.
fn fixture_bytes(fixture: &Fixture, only: &[DiskFileId]) -> usize {
    fixture
        .buffers
        .iter()
        .filter(|buffer| only.is_empty() || only.contains(&buffer.file))
        .map(|buffer| buffer.owner.len())
        .sum()
}

fn chunk_files(manifest: &DiskManifest) -> Vec<DiskFileId> {
    manifest.components.iter().flat_map(|c| c.chunks.iter().map(|chunk| chunk.file)).collect()
}

fn assert_restores(streams: &StreamedStore, fixture: &Fixture, checkpoint: u64) {
    let mut destination = fixture.create_slot();
    let mut timing = TransferTiming::default();
    assert!(fixture.restore(streams, checkpoint, &mut destination, &mut timing));
    assert_eq!(fixture.adapter.recurrent_hash(&destination), fixture.hash);
}

/// A queue of `depth` jobs and 1 MiB whose writer yields until `idle` is
/// set and which records every completion.
fn completion_queue(
    ledger: &ResourceLedger,
    streams: &Arc<StreamedStore>,
    depth: usize,
    idle: &Idle,
    started: &Arc<AtomicBool>,
    completions: &Arc<Mutex<Vec<(u64, String)>>>,
) -> PersistenceQueue {
    let mut config = {
        let (idle, started, changed) = (idle.clone(), started.clone(), idle.changed.clone());
        PersistenceQueueConfig::new(
            depth,
            1 << 20,
            Arc::new(move || {
                started.store(true, Ordering::Relaxed);
                idle.load(Ordering::Relaxed)
            }),
            changed,
        )
    };
    config.yield_limit = Duration::from_secs(3600);
    config.completed = {
        let completions = completions.clone();
        Some(Arc::new(move |checkpoint: CheckpointId, outcome| {
            let outcome = outcome.map_or_else(|reason| reason.to_string(), |()| "published".into());
            completions.lock().expect("completions").push((checkpoint.0, outcome));
        }))
    };
    PersistenceQueue::new(ledger, streams.clone(), config).expect("queue")
}

/// A job runs only after the writes it inherits chunks from, and restores
/// whole. A dependency no queued job holds is refused: it could only fail
/// (Gufo #1549).
#[test]
fn dependent_write_waits_for_its_ancestor() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let mut active = Fixture::with(&ledger, 1, 100, 40);
    let parent = Fixture::with(&ledger, 2, 200, 40);
    let child = Fixture::with(&ledger, 3, 300, 56);
    active.manifest.compatibility[1] = 1;
    let (idle, started) = (Idle::new(false), Arc::new(AtomicBool::new(false)));
    let completions = Arc::new(Mutex::new(Vec::new()));
    let queue = completion_queue(&ledger, &streams, 3, &idle, &started, &completions);
    assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
    wait_started(&started);
    let mut parent_sources = parent.sources();
    let early = inherit(&child, &parent, &mut parent_sources);
    assert!(!queue.try_submit(dependent_job(
        &ledger,
        1002,
        &early.manifest,
        early.sources,
        &early.dependencies
    )));
    let inheriting = inherit(&child, &parent, &mut parent_sources);
    let dependency = inheriting.dependencies[0].clone();
    assert!(queue.try_submit(job(&ledger, 1001, &parent.manifest, parent_sources)));
    assert!(queue.try_submit(dependent_job(
        &ledger,
        1002,
        &inheriting.manifest,
        inheriting.sources,
        &inheriting.dependencies
    )));
    assert_eq!(queue.writes_ahead(CheckpointId(1)), Some(0));
    assert_eq!(queue.writes_ahead(CheckpointId(2)), Some(1));
    assert_eq!(queue.writes_ahead(CheckpointId(3)), Some(2));
    assert_eq!(queue.writes_ahead(CheckpointId(9)), None);
    assert!(!dependency.written() && !dependency.lost());
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    let published = [1, 2, 3].map(|id| (id, "published".to_owned()));
    assert_eq!(*completions.lock().expect("completions"), published);
    assert!(dependency.written() && dependency.writer() == CheckpointId(2));
    assert!(open(&disk, CheckpointId(2)).is_some() && open(&disk, CheckpointId(3)).is_some());
    assert_restores(&streams, &child, 3);
}

/// An ancestor whose write fails takes its queued dependent with it
/// (whether handed the bad source or failed on the loss); later jobs that
/// depend on the lost file are refused (Gufo #1549).
#[test]
fn failed_ancestor_fails_its_dependents() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let mut active = Fixture::with(&ledger, 1, 100, 40);
    let parent = Fixture::with(&ledger, 2, 200, 40);
    let child = Fixture::with(&ledger, 3, 300, 56);
    let late = Fixture::with(&ledger, 4, 400, 64);
    active.manifest.compatibility[1] = 1;
    let (idle, started) = (Idle::new(false), Arc::new(AtomicBool::new(false)));
    let completions = Arc::new(Mutex::new(Vec::new()));
    let queue = completion_queue(&ledger, &streams, 3, &idle, &started, &completions);
    assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
    wait_started(&started);
    let mut parent_sources = parent.failing_sources();
    let inheriting = inherit(&child, &parent, &mut parent_sources);
    let late_inheriting = inherit(&late, &parent, &mut parent_sources);
    assert!(queue.try_submit(job(&ledger, 1001, &parent.manifest, parent_sources)));
    assert!(queue.try_submit(dependent_job(
        &ledger,
        1002,
        &inheriting.manifest,
        inheriting.sources,
        &inheriting.dependencies
    )));
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    assert!(inheriting.dependencies[0].lost());
    assert!(!queue.try_submit(dependent_job(
        &ledger,
        1003,
        &late_inheriting.manifest,
        late_inheriting.sources,
        &late_inheriting.dependencies
    )));
    let stats = queue.stats();
    assert!(stats.pending == 0 && stats.pinned_bytes == 0);
    assert!(stats.failed == 2 && stats.completed == 1);
    assert_eq!(
        *completions.lock().expect("completions"),
        [
            (1, "published".to_owned()),
            (2, "failed error=\"copy failed\"".to_owned()),
            // It took over the source that failed its parent.
            (3, "failed error=\"copy failed\"".to_owned()),
        ]
    );
    assert!(open(&disk, CheckpointId(1)).is_some());
    assert!(open(&disk, CheckpointId(2)).is_none() && open(&disk, CheckpointId(3)).is_none());
}

/// Discarding an ancestor hands the sources of the chunks a queued
/// dependent inherited to that dependent, which writes them itself (Gufo
/// #1549).
#[test]
fn discarded_ancestor_hands_sources_to_its_dependent() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let mut active = Fixture::with(&ledger, 1, 100, 40);
    let parent = Fixture::with(&ledger, 2, 200, 40);
    let child = Fixture::with(&ledger, 3, 300, 56);
    active.manifest.compatibility[1] = 1;
    let (idle, started) = (Idle::new(false), Arc::new(AtomicBool::new(false)));
    let completions = Arc::new(Mutex::new(Vec::new()));
    let queue = completion_queue(&ledger, &streams, 3, &idle, &started, &completions);
    assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
    wait_started(&started);
    let mut parent_sources = parent.sources();
    let inheriting = inherit(&child, &parent, &mut parent_sources);
    let inherited = chunk_files(&parent.manifest);
    assert!(queue.try_submit(job(&ledger, 1001, &parent.manifest, parent_sources)));
    assert!(queue.try_submit(dependent_job(
        &ledger,
        1002,
        &inheriting.manifest,
        inheriting.sources,
        &inheriting.dependencies
    )));
    let before = queue.stats().pinned_bytes;
    assert!(queue.discard_pending(CheckpointId(2), false));
    // Only the parent's own private payloads are released.
    assert_eq!(
        queue.stats().pinned_bytes,
        before - fixture_bytes(&parent, &[]) + fixture_bytes(&parent, &inherited)
    );
    assert_eq!(queue.writes_ahead(CheckpointId(3)), Some(1));
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    assert!(queue.stats().failed == 0 && queue.stats().pinned_bytes == 0);
    assert_eq!(inheriting.dependencies[0].writer(), CheckpointId(3));
    assert!(open(&disk, CheckpointId(1)).is_some() && open(&disk, CheckpointId(3)).is_some());
    assert!(open(&disk, CheckpointId(2)).is_none());
    assert_restores(&streams, &child, 3);
}

/// Coalescing an ancestor moves the sources of the chunks its descendants
/// inherited to the earliest one that requires them: the incoming job, or a
/// queued one (Gufo #1549).
#[test]
fn coalesced_ancestor_hands_sources_to_its_descendant() {
    for queued_heir in [false, true] {
        let dir = directory();
        let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
        let disk = disk(&ledger, dir.path());
        let streams = streams(&ledger, &disk, 16);
        let mut active = Fixture::with(&ledger, 1, 120, 40);
        let anchor = Fixture::with(&ledger, 2, 30, 40);
        let middle = Fixture::with(&ledger, 3, 60, 48);
        let mut latest = Fixture::with(&ledger, 4, 90, 56);
        let newest = Fixture::with(&ledger, 5, 150, 64);
        active.manifest.compatibility[1] = 1;
        let (idle, started) = (Idle::new(false), Arc::new(AtomicBool::new(false)));
        let completions = Arc::new(Mutex::new(Vec::new()));
        let queue = completion_queue(&ledger, &streams, 4, &idle, &started, &completions);
        assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
        wait_started(&started);
        assert!(queue.try_submit(job(&ledger, 1001, &anchor.manifest, anchor.sources())));
        // Queued behind the middle one without coalescing it, as a turn end.
        if queued_heir {
            latest.manifest.purpose = CheckpointPurpose::Generated;
        }
        let mut middle_sources = middle.sources();
        let inheriting = inherit(&latest, &middle, &mut middle_sources);
        let inherited = chunk_files(&middle.manifest);
        let latest_own = fixture_bytes(&latest, &[]) - fixture_bytes(&latest, &inheriting.replaced);
        assert!(queue.try_submit(job(&ledger, 1002, &middle.manifest, middle_sources)));
        let before = queue.stats().pinned_bytes;
        assert!(queue.try_submit(dependent_job(
            &ledger,
            1003,
            &inheriting.manifest,
            inheriting.sources,
            &inheriting.dependencies
        )));
        let kept = before - fixture_bytes(&middle, &[]) + fixture_bytes(&middle, &inherited);
        if queued_heir {
            // The newest extends the middle one and coalesces it; the
            // latest, still queued, requires the middle one's chunks and
            // takes them.
            assert!(queue.try_submit(job(&ledger, 1004, &newest.manifest, newest.sources())));
            assert_eq!(queue.stats().pinned_bytes, kept + latest_own + fixture_bytes(&newest, &[]));
        } else {
            // The latest coalesces the middle one and takes its chunks.
            assert_eq!(queue.stats().pinned_bytes, kept + latest_own);
        }
        let stats = queue.stats();
        assert!(stats.superseded == 1 && stats.coalesced == 1);
        // The heir holding them is kept from a discard that keeps heirs.
        assert!(!queue.discard_pending(CheckpointId(4), true));
        // Its own dependencies on them are gone: it is ready behind the
        // anchor.
        assert_eq!(queue.writes_ahead(CheckpointId(4)), Some(2));
        idle.store(true, Ordering::Relaxed);
        queue.drain();
        let stats = queue.stats();
        assert!(stats.pinned_bytes == 0 && stats.failed == 0);
        assert_eq!(inheriting.dependencies[0].writer(), CheckpointId(4));
        for (checkpoint, present) in [(1, true), (2, true), (3, false), (4, true)] {
            assert_eq!(open(&disk, CheckpointId(checkpoint)).is_some(), present);
        }
        assert_restores(&streams, &latest, 4);
        if queued_heir {
            assert_restores(&streams, &newest, 5);
        }
    }
}

/// A queue whose writer yields until `idle` is set and which records every
/// superseded checkpoint.
fn recording_queue(
    ledger: &ResourceLedger,
    streams: &Arc<StreamedStore>,
    depth: usize,
    idle: &Idle,
    started: &Arc<AtomicBool>,
    superseded: &Arc<Mutex<Vec<CheckpointId>>>,
) -> PersistenceQueue {
    let mut config = {
        let (idle, started, changed) = (idle.clone(), started.clone(), idle.changed.clone());
        PersistenceQueueConfig::new(
            depth,
            8192,
            Arc::new(move || {
                started.store(true, Ordering::Relaxed);
                idle.load(Ordering::Relaxed)
            }),
            changed,
        )
    };
    config.yield_limit = Duration::from_secs(3600);
    config.completed = {
        let superseded = superseded.clone();
        Some(Arc::new(move |checkpoint: CheckpointId, outcome| {
            if outcome.is_err() {
                superseded.lock().expect("superseded").push(checkpoint);
            }
        }))
    };
    PersistenceQueue::new(ledger, streams.clone(), config).expect("queue")
}

/// A slow writer must not decide which turn ends reach disk. Each generated
/// frontier is a branch point; it coalesces into newer turn ends only when
/// the queue has no room for the next one.
#[test]
fn turn_ends_survive_while_queue_has_room() {
    for full in [false, true] {
        let dir = directory();
        let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
        let disk = disk(&ledger, dir.path());
        let streams = streams(&ledger, &disk, 16);
        let mut fixtures = [
            Fixture::new(&ledger),
            Fixture::with(&ledger, 2, 100, 48),
            Fixture::with(&ledger, 3, 200, 56),
            Fixture::with(&ledger, 4, 300, 64),
        ];
        for fixture in &mut fixtures {
            fixture.manifest.purpose = CheckpointPurpose::Generated;
        }
        let idle = Idle::new(false);
        let started = Arc::new(AtomicBool::new(false));
        let superseded = Arc::new(Mutex::new(Vec::new()));
        let depth = if full { 3 } else { 4 };
        let queue = recording_queue(&ledger, &streams, depth, &idle, &started, &superseded);
        let active = &fixtures[0];
        assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
        wait_started(&started);
        for fixture in &fixtures[1..] {
            let file = 1000 + fixture.manifest.checkpoint.0 as u32;
            assert!(queue.try_submit(job(&ledger, file, &fixture.manifest, fixture.sources())));
        }
        let stats = queue.stats();
        assert_eq!(stats.superseded, u64::from(full));
        assert_eq!(stats.coalesced, u64::from(full));
        assert_eq!(stats.pending, depth);
        idle.store(true, Ordering::Relaxed);
        queue.drain();
        let superseded = superseded.lock().expect("superseded").clone();
        assert_eq!(superseded.len(), usize::from(full));
        if full {
            assert_eq!(superseded[0], CheckpointId(2));
        }
        for checkpoint in [1, 3, 4] {
            assert!(open(&disk, CheckpointId(checkpoint)).is_some());
        }
        assert_eq!(open(&disk, CheckpointId(2)).is_some(), !full);
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    }
}

/// One conversation's queued turn ends must not leave a full queue without
/// room for another conversation's newest turn end: the oldest one with two
/// newer queued turn ends coalesces instead.
#[test]
fn turn_end_backlog_leaves_room_for_other_conversations() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let mut fixtures = [
        Fixture::new(&ledger),
        Fixture::with(&ledger, 2, 100, 48),
        Fixture::with(&ledger, 3, 200, 56),
        Fixture::with(&ledger, 4, 300, 64),
        Fixture::with(&ledger, 5, 400, 48),
    ];
    for fixture in &mut fixtures {
        fixture.manifest.purpose = CheckpointPurpose::Generated;
    }
    fixtures[4].manifest.lineage = LineageId(2);
    fixtures[4].manifest.compatibility[0] = 43;
    let idle = Idle::new(false);
    let started = Arc::new(AtomicBool::new(false));
    let superseded = Arc::new(Mutex::new(Vec::new()));
    let queue = recording_queue(&ledger, &streams, 4, &idle, &started, &superseded);
    let active = &fixtures[0];
    assert!(queue.try_submit(job(&ledger, 1000, &active.manifest, active.sources())));
    wait_started(&started);
    for fixture in &fixtures[1..] {
        let file = 1000 + fixture.manifest.checkpoint.0 as u32;
        assert!(queue.try_submit(job(&ledger, file, &fixture.manifest, fixture.sources())));
    }
    let stats = queue.stats();
    assert!(stats.superseded == 1 && stats.coalesced == 1 && stats.pending == 4);
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    assert_eq!(*superseded.lock().expect("superseded"), [CheckpointId(2)]);
    for checkpoint in [1, 3, 4, 5] {
        assert!(open(&disk, CheckpointId(checkpoint)).is_some());
    }
    assert!(open(&disk, CheckpointId(2)).is_none());
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
}

/// Under pressure a larger, newer turn end may need more than one covered
/// turn end to coalesce before it fits the generated half of the pinned
/// budget. Coalescing only one would skip the newest turn end, the one the
/// next request continues from, while older ones stay queued.
#[test]
fn newest_turn_end_coalesces_enough_to_fit() {
    let dir = directory();
    let ledger = ledger(1 << 24, 1 << 23, 64, 1 << 16);
    let disk = Arc::new(DiskStore::open(&ledger, dir.path(), 1 << 22).expect("disk store"));
    let streams = streams(&ledger, &disk, 16);
    let turns: Vec<Fixture> = (0..9u32)
        .map(|i| {
            let mut turn =
                Fixture::with(&ledger, u64::from(i) + 1, 100 * (i + 1), 40 + 8 * i as usize);
            turn.manifest.purpose = CheckpointPurpose::Generated;
            turn
        })
        .collect();
    let idle = Idle::new(false);
    let started = Arc::new(AtomicBool::new(false));
    let superseded = Arc::new(Mutex::new(Vec::new()));
    let queue = recording_queue(&ledger, &streams, 8, &idle, &started, &superseded);
    for turn in &turns {
        let file = 5000 + turn.manifest.checkpoint.0 as u32;
        assert!(queue.try_submit(job(&ledger, file, &turn.manifest, turn.sources())));
        wait_started(&started);
    }
    // Turn 8 fits after coalescing turn 2; turn 9 needs turns 3 and 4.
    let stats = queue.stats();
    assert!(stats.skipped == 0 && stats.coalesced == 3 && stats.pending == 6);
    idle.store(true, Ordering::Relaxed);
    queue.drain();
    assert_eq!(
        *superseded.lock().expect("superseded"),
        [CheckpointId(2), CheckpointId(3), CheckpointId(4)]
    );
    for i in 1..=9 {
        assert_eq!(open(&disk, CheckpointId(i)).is_some(), i == 1 || i > 4, "checkpoint {i}");
    }
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
}

/// Staging whose release asserts that its admission is still charged:
/// physical storage drops before its accounting.
struct CheckedStaging {
    ledger: ResourceLedger,
    bytes: Arc<HostMemory>,
}

impl Memory for CheckedStaging {
    fn len(&self) -> usize {
        self.bytes.len()
    }

    fn is_host(&self) -> bool {
        true
    }

    fn read(&self, offset: usize, len: usize, f: &mut dyn FnMut(&[u8])) -> gufo_cache::Result<()> {
        self.bytes.read(offset, len, f)
    }

    fn write(
        &self,
        offset: usize,
        len: usize,
        f: &mut dyn FnMut(&mut [u8]),
    ) -> gufo_cache::Result<()> {
        self.bytes.write(offset, len, f)
    }
}

impl Drop for CheckedStaging {
    fn drop(&mut self) {
        assert_eq!(self.ledger.snapshot().category(ResourceCategory::TransferStaging), 16);
    }
}

#[test]
fn admission_failures() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let baseline = ledger.snapshot().total_bytes;
    for step in [LedgerStep::Reserve, LedgerStep::Convert] {
        let mut succeeded = false;
        let mut failure = 0;
        while failure < 8 && !succeeded {
            ledger.fail_after(step, failure).expect("fault");
            let checked: StagingAllocator = {
                let ledger = ledger.clone();
                Arc::new(move |bytes| {
                    Ok(Region::new(Arc::new(CheckedStaging {
                        ledger: ledger.clone(),
                        bytes: HostMemory::zeroed(bytes),
                    })))
                })
            };
            match StreamedStore::new(&ledger, disk.clone(), 16, checked, lease()) {
                Ok(_) => succeeded = true,
                Err(error) => assert!(error.is_alloc(), "{error}"),
            }
            ledger.clear_faults();
            assert_eq!(ledger.snapshot().total_bytes, baseline);
            failure += 1;
        }
        assert!(succeeded);
    }
    let fixture = Fixture::new(&ledger);
    let streams = streams(&ledger, &disk, 16);
    let queue = queue(&ledger, &streams, 1, 336, || false, &Arc::default(), None);
    for failure in 0..fixture.buffers.len() {
        ledger.fail_after(LedgerStep::Pin, failure).expect("fault");
        assert!(!queue.try_submit(job(&ledger, 100, &fixture.manifest, fixture.sources())));
        ledger.clear_faults();
        assert_eq!(queue.stats().pending, 0);
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    }
}

#[test]
fn failed_submission() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let leases = Arc::new(AtomicU32::new(0));
    let failing: StreamLease = {
        let leases = leases.clone();
        Arc::new(move || {
            let mut stream = FakeStream::delayed();
            if leases.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                stream.fail_next_submission();
            }
            Some(Box::new(stream) as Box<dyn Stream>)
        })
    };
    let streams =
        StreamedStore::new(&ledger, disk.clone(), 16, allocate(), failing).expect("streams");
    let fixture = Fixture::new(&ledger);
    let mut sources = fixture.sources();
    let mut costs = TransferTiming::default();
    let failed = streams.write(
        id(100),
        &fixture.manifest,
        &mut sources,
        &mut costs,
        &StopToken::none(),
        None,
    );
    assert!(failed.is_err() && disk.entries().is_empty());
    // Payloads sync in batches, so a failure while writing the first batch
    // records write costs before any sync.
    assert!(costs.filesystem_ns != 0 && costs.bytes == 32);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    disk.reclaim_orphans().expect("reclaim");
    disk.wait_for_reclamation().expect("reclamation");
    assert_eq!(disk.stats().managed_bytes, 0);
    streams
        .write(id(100), &fixture.manifest, &mut sources, &mut costs, &StopToken::none(), None)
        .expect("write");
    let mut destination = fixture.create_slot();
    fixture.adapter.fail_next_transfer();
    let mut fallback = false;
    let adapter = fixture.adapter.clone();
    let restored = streams
        .restore(
            CheckpointId(1),
            fixture.manifest.compatibility,
            &*fixture.adapter,
            &mut destination,
            &mut costs,
            &StopToken::none(),
            Some(&mut |slot: &mut FakeSlot| {
                assert!(adapter.positions(slot).iter().all(|p| p.valid_rows == 0));
                fallback = true;
            }),
            None,
        )
        .expect("restore settles");
    assert!(!restored);
    assert!(fallback && disk.retire(CheckpointId(1)).expect("retire"));
}

#[test]
fn restore_preempts_yield() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let first = Arc::new(Mutex::new(Fixture::new(&ledger)));
    let second = Fixture::with(&ledger, 2, 30, 40);
    {
        let first = first.lock().expect("fixture");
        let mut sources = first.sources();
        write(&streams, 100, &first.manifest, &mut sources).expect("write");
    }
    let yielding = Gate::new();
    let queue = {
        let yielding = yielding.clone();
        queue(
            &ledger,
            &streams,
            1,
            336,
            move || {
                yielding.open();
                false
            },
            &Arc::default(),
            Some(Duration::from_secs(3600)),
        )
    };
    assert!(queue.try_submit(job(&ledger, 101, &second.manifest, second.sources())));
    yielding.wait();
    let restored = {
        let (first, streams) = (first.clone(), streams.clone());
        within(Duration::from_secs(2), move || {
            let first = first.lock().expect("fixture");
            let mut destination = first.create_slot();
            let mut timing = TransferTiming::default();
            first.restore(&streams, 1, &mut destination, &mut timing)
                && first.adapter.recurrent_hash(&destination) == first.hash
        })
    };
    assert_eq!(restored, Some(true));
    queue.stop();
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
    assert!(disk.retire(CheckpointId(1)).expect("retire"));
}

#[test]
fn cancelled_staging_wait() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let first = Arc::new(Mutex::new(Fixture::new(&ledger)));
    let second = Fixture::with(&ledger, 2, 30, 40);
    {
        let first = first.lock().expect("fixture");
        let mut sources = first.sources();
        write(&streams, 100, &first.manifest, &mut sources).expect("write");
    }
    let holding = Gate::new();
    let release = Gate::new();
    let observed = Arc::new(AtomicBool::new(false));
    let on_copy: Hook = {
        let (holding, release, observed) = (holding.clone(), release.clone(), observed.clone());
        Some(Arc::new(move || {
            if !observed.swap(true, Ordering::Relaxed) {
                holding.open();
            }
            release.wait();
        }))
    };
    let mut second_sources = second.sources_with(on_copy, None, &[]);
    let manifest = second.manifest.clone();
    let writer = {
        let streams = streams.clone();
        std::thread::spawn(move || {
            let mut timing = TransferTiming::default();
            streams.write(
                id(101),
                &manifest,
                &mut second_sources,
                &mut timing,
                &StopToken::none(),
                None,
            )
        })
    };
    holding.wait();
    let stop = StopSource::new();
    let started = Gate::new();
    let restore = {
        let (first, streams, stop, started) =
            (first.clone(), streams.clone(), stop.token(), started.clone());
        std::thread::spawn(move || {
            let first = first.lock().expect("fixture");
            let mut destination = first.create_slot();
            let mut timing = TransferTiming::default();
            started.open();
            let restored = streams
                .restore(
                    CheckpointId(1),
                    first.manifest.compatibility,
                    &*first.adapter,
                    &mut destination,
                    &mut timing,
                    &stop,
                    None,
                    None,
                )
                .expect("restore settles");
            (restored, timing)
        })
    };
    started.wait();
    std::thread::sleep(Duration::from_millis(30));
    stop.request_stop();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !restore.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(restore.is_finished());
    let (restored, timing) = restore.join().expect("restore thread");
    assert!(!restored);
    assert!(timing.staging_wait_ns > 0);
    release.open();
    writer.join().expect("writer thread").expect("write");
    assert!(
        disk.retire(CheckpointId(1)).expect("retire")
            && disk.retire(CheckpointId(2)).expect("retire")
    );
}

#[test]
fn cancelled_publication_wait() {
    let dir = directory();
    let ledger = ResourceLedger::with_timing(ResourceLimits::new(1 << 22, 1 << 21, 16, 8192), true);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let first = Fixture::new(&ledger);
    let second = Fixture::with(&ledger, 2, 30, 40);
    let yielding = Gate::new();
    let blocked = {
        let yielding = yielding.clone();
        queue(
            &ledger,
            &streams,
            1,
            336,
            move || {
                yielding.open();
                false
            },
            &Arc::default(),
            None,
        )
    };
    let cancelled = Arc::new(queue(&ledger, &streams, 1, 336, || true, &Arc::default(), None));
    assert!(blocked.try_submit(job(&ledger, 100, &first.manifest, first.sources())));
    yielding.wait();
    let second_job = job(&ledger, 101, &second.manifest, second.sources());
    let reserves = ledger.lock_costs()[LedgerStep::Reserve as usize].calls;
    assert!(cancelled.try_submit(second_job));
    // Admission in write proves the second worker took its job. Stopping now
    // succeeds without resuming the first writer's yield.
    let deadline = Instant::now() + Duration::from_secs(2);
    while ledger.lock_costs()[LedgerStep::Reserve as usize].calls == reserves {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    let stopped = {
        let cancelled = cancelled.clone();
        within(Duration::from_secs(2), move || cancelled.stop())
    };
    assert!(stopped.is_some());
    assert_eq!(cancelled.stats().failed, 1);
    blocked.stop();
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
}

#[test]
fn concurrent_stop() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let fixture = Fixture::new(&ledger);
    let entered = Gate::new();
    let release = Gate::new();
    let observed = Arc::new(AtomicBool::new(false));
    let queue = Arc::new(queue(&ledger, &streams, 1, 336, || true, &Arc::default(), None));
    let on_settle: Hook = {
        let (entered, release, observed) = (entered.clone(), release.clone(), observed.clone());
        Some(Arc::new(move || {
            if !observed.swap(true, Ordering::Relaxed) {
                entered.open();
                release.wait();
            }
        }))
    };
    assert!(queue.try_submit(job(
        &ledger,
        100,
        &fixture.manifest,
        fixture.sources_with(None, on_settle, &[])
    )));
    entered.wait();
    let start = Arc::new(Barrier::new(3));
    let stopper = |queue: Arc<PersistenceQueue>, start: Arc<Barrier>| {
        std::thread::spawn(move || {
            start.wait();
            queue.stop();
        })
    };
    let one = stopper(queue.clone(), start.clone());
    let two = stopper(queue.clone(), start.clone());
    start.wait();
    std::thread::sleep(Duration::from_millis(30));
    release.open();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !(one.is_finished() && two.is_finished()) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(one.is_finished() && two.is_finished());
    one.join().expect("stop");
    two.join().expect("stop");
    assert_eq!(queue.stats().pending, 0);
    assert_eq!(ledger.snapshot().persistence_pinned_bytes, 0);
}

/// Long enough that only a lost wakeup reaches it.
const HANG: Duration = Duration::from_secs(10);

/// A write blocked in its first copy while it holds staging and the disk
/// store's I/O lock, until `release` opens. Returns once it holds both.
fn held_write(
    streams: &Arc<StreamedStore>,
    fixture: &Fixture,
    file: u32,
    release: &Gate,
) -> std::thread::JoinHandle<gufo_cache::Result<()>> {
    let holding = Gate::new();
    let on_copy: Hook = {
        let (holding, release) = (holding.clone(), release.clone());
        Some(Arc::new(move || {
            holding.open();
            release.wait();
        }))
    };
    let mut sources = fixture.sources_with(on_copy, None, &[]);
    let manifest = fixture.manifest.clone();
    let writer = {
        let streams = streams.clone();
        std::thread::spawn(move || {
            let mut timing = TransferTiming::default();
            streams.write(id(file), &manifest, &mut sources, &mut timing, &StopToken::none(), None)
        })
    };
    holding.wait();
    writer
}

/// A restore waiting for staging that a write holds takes it once the
/// write releases it, where Gufo polls every 2 ms.
#[test]
fn staging_wait_ends_when_released() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let first = Arc::new(Mutex::new(Fixture::new(&ledger)));
    let second = Fixture::with(&ledger, 2, 30, 40);
    {
        let first = first.lock().expect("fixture");
        let mut sources = first.sources();
        write(&streams, 100, &first.manifest, &mut sources).expect("write");
    }
    let release = Gate::new();
    let writer = held_write(&streams, &second, 101, &release);
    let (sender, restored) = std::sync::mpsc::channel();
    {
        let (first, streams) = (first.clone(), streams.clone());
        std::thread::spawn(move || {
            let first = first.lock().expect("fixture");
            let mut destination = first.create_slot();
            let mut timing = TransferTiming::default();
            let restored = first.restore(&streams, 1, &mut destination, &mut timing)
                && first.adapter.recurrent_hash(&destination) == first.hash;
            let _ = sender.send((restored, timing));
        });
    }
    std::thread::sleep(Duration::from_millis(30));
    assert!(restored.try_recv().is_err(), "the restore did not wait");
    release.open();
    let (restored, timing) = restored.recv_timeout(HANG).expect("the release ends the wait");
    assert!(restored);
    assert!(timing.staging_wait_ns >= 20_000_000, "{timing:?}");
    writer.join().expect("writer thread").expect("write");
    assert!(open(&disk, CheckpointId(2)).is_some());
}

/// A write waiting for the disk store's I/O lock takes it once its holder
/// releases it, where Gufo retries every 1 ms.
#[test]
fn publication_lock_wait_ends_when_released() {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 8192);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let first = Fixture::new(&ledger);
    let second = Fixture::with(&ledger, 2, 30, 40);
    let release = Gate::new();
    let holder = held_write(&streams, &first, 100, &release);
    let (sender, written) = std::sync::mpsc::channel();
    {
        let mut sources = second.sources();
        let manifest = second.manifest.clone();
        let streams = streams.clone();
        std::thread::spawn(move || {
            let mut timing = TransferTiming::default();
            let result = streams.write(
                id(101),
                &manifest,
                &mut sources,
                &mut timing,
                &StopSource::new().token(),
                None,
            );
            let _ = sender.send((result, timing));
        });
    }
    std::thread::sleep(Duration::from_millis(30));
    assert!(written.try_recv().is_err(), "the write did not wait");
    release.open();
    let (result, timing) = written.recv_timeout(HANG).expect("the release ends the wait");
    result.expect("write");
    assert!(timing.io_lock_ns >= 20_000_000, "{timing:?}");
    holder.join().expect("holder thread").expect("write");
    assert!(open(&disk, CheckpointId(1)).is_some() && open(&disk, CheckpointId(2)).is_some());
}

/// A write whose borrowed source still lives in its slot sleeps until the
/// rows are preserved, or until it is stopped, where Gufo polls every 1 ms.
fn direct_write_waits_for_preservation(stop: bool) {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 11, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 10);
    let fixture = Fixture::new(&ledger);
    let slot =
        LeasedSlot::new(&ledger, fixture.adapter.clone(), FakeStream::boxed(), SlotId(1), None)
            .expect("slot");
    let mut lease = slot.acquire(None, &StopToken::none()).expect("lease");
    let tokens = fixture.manifest.tokens.clone();
    fixture
        .adapter
        .append(lease.execution().expect("execution"), &tokens, &tokens[..36])
        .expect("append");
    let (rows, _allocation, _pool) = borrow_first_chunk(&ledger, &mut lease, None);
    let mut sources = vec![
        PersistenceSource::borrowed(false, fixture.buffers[0].file, 16, 4, rows.clone(), None)
            .expect("source"),
    ];
    sources.extend(fixture.sources().into_iter().skip(1));
    let source = StopSource::new();
    let (sender, written) = std::sync::mpsc::channel();
    {
        let (streams, manifest, token) =
            (streams.clone(), fixture.manifest.clone(), source.token());
        std::thread::spawn(move || {
            let mut timing = TransferTiming::default();
            let result = streams.write(id(100), &manifest, &mut sources, &mut timing, &token, None);
            let _ = sender.send((result, timing));
        });
    }
    std::thread::sleep(Duration::from_millis(30));
    assert!(written.try_recv().is_err(), "the write did not wait");
    assert!(rows.location().is_some());
    if stop {
        source.request_stop();
    } else {
        // Cold reassignment preserves the rows first.
        lease.commit().expect("commit");
        let _replacement = slot.acquire(None, &StopToken::none()).expect("replacement");
    }
    let (result, timing) = written.recv_timeout(HANG).expect("the wait ends");
    if stop {
        assert!(matches!(result, Err(Error::Cancelled(_))), "{result:?}");
        assert!(rows.location().is_some() && rows.is_valid());
        assert!(open(&disk, CheckpointId(1)).is_none());
    } else {
        result.expect("write");
        assert!(timing.yield_ns >= 20_000_000, "{timing:?}");
        assert!(open(&disk, CheckpointId(1)).is_some());
    }
}

#[test]
fn direct_write_waits_for_preservation_until_preserved() {
    direct_write_waits_for_preservation(false);
}

#[test]
fn direct_write_waits_for_preservation_until_stopped() {
    direct_write_waits_for_preservation(true);
}

/// A write yielding to a busy model sleeps until the model's idleness may
/// have changed, or until it is stopped; a 2 ms poll, as Gufo's, would ask
/// the model about 25 times here.
fn model_yield_sleeps(stop: bool) {
    let dir = directory();
    let ledger = ledger(1 << 22, 1 << 21, 16, 4096);
    let disk = disk(&ledger, dir.path());
    let streams = streams(&ledger, &disk, 16);
    let fixture = Fixture::new(&ledger);
    let idle = Arc::new(AtomicBool::new(false));
    let asked = Arc::new(AtomicU32::new(0));
    let changed = Arc::new(Signal::new());
    let source = StopSource::new();
    let (sender, written) = std::sync::mpsc::channel();
    {
        let mut sources = fixture.sources();
        let (streams, manifest, token) =
            (streams.clone(), fixture.manifest.clone(), source.token());
        let (idle, asked, changed) = (idle.clone(), asked.clone(), changed.clone());
        std::thread::spawn(move || {
            let model_idle = move || {
                asked.fetch_add(1, Ordering::SeqCst);
                idle.load(Ordering::SeqCst)
            };
            let model = ModelYield { idle: &model_idle, changed: &changed, deadline: None };
            let mut timing = TransferTiming::default();
            let result =
                streams.write(id(100), &manifest, &mut sources, &mut timing, &token, Some(model));
            let _ = sender.send(result);
        });
    }
    let deadline = Instant::now() + HANG;
    while asked.load(Ordering::SeqCst) == 0 {
        assert!(Instant::now() < deadline, "the write never asked the model");
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(50));
    let polls = asked.load(Ordering::SeqCst);
    assert!(polls <= 2, "asked the busy model {polls} times: the yield polls");
    assert!(written.try_recv().is_err(), "the write did not yield");
    if stop {
        source.request_stop();
    } else {
        idle.store(true, Ordering::SeqCst);
        changed.notify();
    }
    let result = written.recv_timeout(HANG).expect("the yield ends");
    if stop {
        assert!(matches!(result, Err(Error::Cancelled(_))), "{result:?}");
        assert!(open(&disk, CheckpointId(1)).is_none());
    } else {
        result.expect("write");
        assert!(open(&disk, CheckpointId(1)).is_some());
    }
}

#[test]
fn model_yield_sleeps_until_notified() {
    model_yield_sleeps(false);
}

#[test]
fn model_yield_sleeps_until_stopped() {
    model_yield_sleeps(true);
}
