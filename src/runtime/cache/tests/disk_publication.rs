//! Port of `tests/cache/disk_publication_test.cpp`: crash boundaries, I/O
//! ordering, failures and recovery barriers of disk publication.
//!
//! C++ forks a child that aborts at a publication step; here the crash hook
//! panics out of `publish` and the store is dropped without cleanup, which
//! leaves the directory as the abort would (no step's recovery touches the
//! filesystem). I/O faults come from the store's injected [`IoFaults`]
//! instead of link-time wrappers.

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use gufo_cache::disk::{
    DiskComponent, DiskFileId, DiskManifest, DiskPayload, DiskPublicationStep, DiskStore,
    DiskTokenStorage, DiskWriteBuffer, DiskWriteSource, IoFaults, disk_checksum, disk_file_name,
    encode_manifest,
};
use gufo_cache::{
    CheckpointId, ComponentDescriptor, ComponentPosition, Error, LedgerStep, LineageId,
    ResourceLedger, ResourceLimits, Rows, StopToken,
};
use rustix::io::Errno;

fn ledger() -> ResourceLedger {
    ResourceLedger::new(ResourceLimits::new(1 << 32, 1 << 32, 0, 0))
}

fn id(n: u32) -> DiskFileId {
    let mut id = DiskFileId::default();
    id[0] = n as u8;
    id[1] = (n >> 8) as u8;
    id
}

fn component(
    descriptor: ComponentDescriptor,
    rows: Rows,
    chunks: Vec<DiskPayload>,
    tail: Option<DiskPayload>,
    private_state: Option<DiskPayload>,
) -> DiskComponent {
    DiskComponent {
        descriptor,
        position: ComponentPosition { id: descriptor.id, valid_rows: rows },
        chunks,
        tail,
        private_state,
    }
}

struct Fixture {
    chunk: Vec<u8>,
    tail: Vec<u8>,
    state: Vec<u8>,
    manifest: DiskManifest,
    /// (private file, file, which buffer) of the publication's buffers.
    files: Vec<(bool, DiskFileId)>,
}

impl Fixture {
    fn new(n: u32) -> Self {
        let chunk = vec![42u8; 8];
        let tail = vec![17u8; 4];
        let state = vec![9u8; 16];
        let manifest = DiskManifest {
            checkpoint: CheckpointId(u64::from(n)),
            lineage: LineageId(1),
            tokens: vec![1, 2, 3],
            components: vec![
                component(
                    ComponentDescriptor::append(1, 1, 4, 2),
                    3,
                    vec![DiskPayload { file: id(1), bytes: 8, checksum: disk_checksum(&chunk, 0) }],
                    Some(DiskPayload {
                        file: id(10 + n),
                        bytes: 4,
                        checksum: disk_checksum(&tail, 0),
                    }),
                    None,
                ),
                component(
                    ComponentDescriptor::private(2, 1, 16),
                    3,
                    vec![],
                    None,
                    Some(DiskPayload {
                        file: id(20 + n),
                        bytes: 16,
                        checksum: disk_checksum(&state, 0),
                    }),
                ),
            ],
            ..DiskManifest::default()
        };
        Self {
            chunk,
            tail,
            state,
            manifest,
            files: vec![(false, id(1)), (true, id(10 + n)), (true, id(20 + n))],
        }
    }

    /// The write buffers, in fixture order.
    fn buffers(&self) -> Vec<DiskWriteBuffer<'_>> {
        let data = [&self.chunk, &self.tail, &self.state];
        self.files
            .iter()
            .zip(data)
            .map(|(&(private_file, file), bytes)| DiskWriteBuffer { private_file, file, bytes })
            .collect()
    }

    /// Renames the fixture's three files (chunk, tail, state).
    fn rename(&mut self, chunk: u32, tail: u32, state: u32) {
        self.manifest.components[0].chunks[0].file = id(chunk);
        self.manifest.components[0].tail.as_mut().expect("tail").file = id(tail);
        self.manifest.components[1].private_state.as_mut().expect("state").file = id(state);
        self.files = vec![(false, id(chunk)), (true, id(tail)), (true, id(state))];
    }
}

fn temp() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::Builder::new().prefix("gufo-publication-test-").tempdir().expect("tempdir");
    let path = dir.path().canonicalize().expect("canonical path");
    (dir, path)
}

fn open(ledger: &ResourceLedger, path: &Path, budget: u64, faults: &Arc<IoFaults>) -> DiskStore {
    DiskStore::open_with_faults(ledger, path, budget, faults.clone()).expect("open store")
}

/// Bytes of managed (`.bin`) files on disk.
fn managed(root: &Path) -> u64 {
    let mut bytes = 0;
    for name in ["chunks", "private", "manifests", "tmp"] {
        for entry in std::fs::read_dir(root.join("v2").join(name)).expect("read dir") {
            let entry = entry.expect("entry");
            if entry.path().extension().is_some_and(|e| e == "bin") {
                bytes += entry.metadata().expect("metadata").len();
            }
        }
    }
    bytes
}

fn check_published(store: &DiskStore, root: &Path) {
    for entry in store.entries() {
        assert!(entry.durable());
        for c in &entry.manifest().components {
            let check = |p: &DiskPayload, name: &str| {
                let bytes = std::fs::read(root.join("v2").join(name).join(disk_file_name(p.file)))
                    .expect("read payload");
                assert_eq!(bytes.len() as u64, p.bytes);
                assert_eq!(disk_checksum(&bytes, 0), p.checksum);
            };
            for p in &c.chunks {
                check(p, "chunks");
            }
            for p in [&c.tail, &c.private_state].into_iter().flatten() {
                check(p, "private");
            }
        }
    }
}

fn is_empty_dir(path: &Path) -> bool {
    std::fs::read_dir(path).expect("read dir").next().is_none()
}

const STEPS: [DiskPublicationStep; 12] = [
    DiskPublicationStep::PayloadWritten,
    DiskPublicationStep::PayloadSynced,
    DiskPublicationStep::PayloadRenamed,
    DiskPublicationStep::TemporaryDirectorySynced,
    DiskPublicationStep::ChunkDirectorySynced,
    DiskPublicationStep::DependenciesSynced,
    DiskPublicationStep::ManifestWritten,
    DiskPublicationStep::ManifestSynced,
    DiskPublicationStep::ManifestRenamed,
    DiskPublicationStep::ManifestDirectorySynced,
    DiskPublicationStep::FinalTemporaryDirectorySynced,
    DiskPublicationStep::Indexed,
];

#[test]
fn crashes() {
    let ledger = ledger();
    let faults = IoFaults::new();
    for (index, &step) in STEPS.iter().enumerate() {
        // Every repeated per-file hook is a separate crash boundary.
        for occurrence in 0..3 {
            let (_dir, path) = temp();
            let crashed = {
                let store = open(&ledger, &path, 100_000, &faults);
                let f = Fixture::new(1);
                let count = AtomicUsize::new(0);
                store.set_crash_hook(Box::new(move |s| {
                    if s == step && count.fetch_add(1, Ordering::SeqCst) == occurrence {
                        panic!("simulated crash at {s:?}");
                    }
                }));
                std::panic::catch_unwind(AssertUnwindSafe(|| {
                    store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
                }))
                .is_err()
            };
            let repeated = index <= 2;
            assert_eq!(crashed, repeated || occurrence == 0, "{step:?} {occurrence}");
            let reopened = open(&ledger, &path, 100_000, &faults);
            check_published(&reopened, &path);
            if index < 8 && (repeated || occurrence == 0) {
                assert!(reopened.entries().is_empty(), "{step:?} {occurrence}");
            } else {
                assert_eq!(reopened.entries().len(), 1, "{step:?} {occurrence}");
            }
            // Startup did not reclaim; the worker keeps complete indexed
            // checkpoints.
            assert_eq!(reopened.stats().managed_bytes, managed(&path));
            reopened.reclaim_orphans().expect("reclaim");
            reopened.wait_for_reclamation().expect("reclaimed");
            check_published(&reopened, &path);
            assert_eq!(reopened.stats().managed_bytes, managed(&path));
            if reopened.entries().is_empty() {
                assert_eq!(managed(&path), 0);
            }
            assert!(is_empty_dir(&path.join("v2/tmp")));
        }
    }
}

#[test]
fn sharing_and_pins() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let store = open(&ledger, &path, 100_000, &faults);
    let a = Fixture::new(1);
    let b = Fixture::new(2);
    store.publish(id(100), &a.manifest, &a.buffers()).expect("publish");
    let pin = store.pin(CheckpointId(1), 0);
    assert!(pin.is_active());
    std::thread::scope(|scope| {
        scope.spawn(|| assert!(!store.retire(CheckpointId(1)).expect("retire")));
    });
    store.publish(id(101), &b.manifest, &b.buffers()[1..]).expect("publish");
    drop(pin);
    assert!(store.retire(CheckpointId(1)).expect("retire"));
    assert!(path.join("v2/chunks").join(disk_file_name(id(1))).exists());
    assert!(!path.join("v2/private").join(disk_file_name(id(11))).exists());
    check_published(&store, &path);
    assert!(store.retire(CheckpointId(2)).expect("retire"));
    assert_eq!(managed(&path), 0);
}

#[test]
fn io_ordering_and_short_writes() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let f = Fixture::new(1);
    let store = open(&ledger, &path, 100_000, &faults);
    faults.short_writes.store(true, Ordering::SeqCst);
    faults.interrupt_sync.store(true, Ordering::SeqCst);
    faults.interrupt_syncfs.store(true, Ordering::SeqCst);
    faults.take_events();
    faults.record.store(true, Ordering::SeqCst);
    store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
    faults.record.store(false, Ordering::SeqCst);
    faults.short_writes.store(false, Ordering::SeqCst);
    // Independently observe the actual fsync descriptors. Crash tests alone
    // cannot model loss of the kernel page cache on a power failure.
    // Payloads synchronize in one filesystem barrier before the directories.
    let sync = |relative: &str| format!("sync:{}", path.join(relative).display());
    let mut expected = vec![format!("syncfs:{}", path.join("v2/tmp").display())];
    for name in ["tmp", "chunks", "private"] {
        expected.push(sync(&format!("v2/{name}")));
    }
    expected.push(sync(&format!("v2/tmp/{}", disk_file_name(id(100)))));
    expected.push(sync("v2/manifests"));
    expected.push(sync("v2/tmp"));
    let events = faults.take_events();
    assert_eq!(events, expected);
    check_published(&store, &path);
    faults.record.store(true, Ordering::SeqCst);
    assert!(store.retire(CheckpointId(1)).expect("retire"));
    faults.record.store(false, Ordering::SeqCst);
    let events = faults.take_events();
    assert_eq!(
        events[0],
        format!("unlink:{}/{}", path.join("v2/manifests").display(), disk_file_name(id(100)))
    );
    assert_eq!(events[1], sync("v2/manifests"));
    assert!(events[2].starts_with("unlink:"));
    // Partial writes are counted, and removed with a publication that fails
    // before its manifest: nothing refers to them.
    faults.short_writes.store(true, Ordering::SeqCst);
    faults.fail_write.store(1, Ordering::SeqCst);
    assert!(store.publish(id(100), &f.manifest, &f.buffers()).is_err());
    faults.short_writes.store(false, Ordering::SeqCst);
    faults.fail_write.store(-1, Ordering::SeqCst);
    assert_eq!(store.stats().managed_bytes, 0);
    assert_eq!(managed(&path), 0);
    // The same payloads then publish.
    store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
    check_published(&store, &path);
}

#[test]
fn rejected_startup_barrier() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let f = Fixture::new(1);
    drop(open(&ledger, &path, 100_000, &faults));
    // Seed a checksum-valid manifest with a missing chunk. Its private files
    // exist but cannot be adopted by the new publication.
    let mut rejected = f.manifest.clone();
    rejected.components[0].tail.as_mut().expect("tail").file = id(31);
    rejected.components[1].private_state.as_mut().expect("state").file = id(41);
    std::fs::write(
        path.join("v2/manifests").join(disk_file_name(id(100))),
        encode_manifest(&rejected).expect("encode"),
    )
    .expect("write");
    std::fs::write(path.join("v2/private").join(disk_file_name(id(31))), &f.tail).expect("write");
    std::fs::write(path.join("v2/private").join(disk_file_name(id(41))), &f.state).expect("write");
    {
        let store = open(&ledger, &path, 100_000, &faults);
        assert!(store.entries().is_empty());
        assert_eq!(store.stats().rejected_manifests, 1);
        assert!(store.publish(id(101), &f.manifest, &f.buffers()).is_err());
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclaimed");
        assert_eq!(managed(&path), 0);
        store.publish(id(101), &f.manifest, &f.buffers()).expect("publish");
    }
    let reopened = open(&ledger, &path, 100_000, &faults);
    assert_eq!(reopened.entries().len(), 1);
    assert_eq!(reopened.stats().rejected_manifests, 0);
    check_published(&reopened, &path);
}

#[test]
fn uncertain_manifest_barrier() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let a = Fixture::new(1);
    let b = Fixture::new(2);
    {
        let store = open(&ledger, &path, 100_000, &faults);
        store.publish(id(100), &a.manifest, &a.buffers()).expect("publish");
        // Two new private payloads (one syncfs barrier, not counted): fail
        // the final temporary-directory sync, after B's manifest rename has
        // become durable.
        faults.fail_sync.store(5, Ordering::SeqCst);
        assert!(store.publish(id(101), &b.manifest, &b.buffers()[1..]).is_err());
        faults.fail_sync.store(-1, Ordering::SeqCst);
        assert!(path.join("v2/manifests").join(disk_file_name(id(101))).exists());
        assert_eq!(store.entries().len(), 1);
        assert!(store.retire(CheckpointId(1)).is_err());
        assert!(path.join("v2/chunks").join(disk_file_name(id(1))).exists());
        let mut retry = Fixture::new(2);
        retry.rename(1, 32, 42);
        assert!(store.publish(id(102), &retry.manifest, &retry.buffers()).is_err());
        // A failed recovery barrier keeps publication and retirement blocked.
        faults.fail_sync.store(0, Ordering::SeqCst);
        store.reclaim_orphans().expect("reclaim");
        assert!(store.wait_for_reclamation().is_err());
        faults.fail_sync.store(-1, Ordering::SeqCst);
        assert!(store.retire(CheckpointId(1)).is_err());
        assert!(store.publish(id(102), &retry.manifest, &retry.buffers()).is_err());
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclaimed");
        store.publish(id(102), &retry.manifest, &retry.buffers()).expect("publish");
        assert!(store.retire(CheckpointId(1)).expect("retire"));
        assert_eq!(store.entries().len(), 1);
        check_published(&store, &path);
    }
    let reopened = open(&ledger, &path, 100_000, &faults);
    let entries = reopened.entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].manifest().checkpoint, CheckpointId(2));
    check_published(&reopened, &path);
}

/// A failure no wait reported is reported by the next `reclaim_orphans`,
/// which then schedules nothing; the one after schedules again (Gufo
/// #1549).
#[test]
fn unobserved_reclamation_failure() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let f = Fixture::new(1);
    let store = open(&ledger, &path, 100_000, &faults);
    store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
    faults.fail_sync.store(0, Ordering::SeqCst);
    assert!(store.retire(CheckpointId(1)).is_err());
    assert_eq!(managed(&path), 28);
    faults.fail_sync.store(0, Ordering::SeqCst);
    store.reclaim_orphans().expect("reclaim");
    assert!(store.reclaim_orphans().is_err());
    faults.fail_sync.store(-1, Ordering::SeqCst);
    store.wait_for_reclamation().expect("nothing scheduled");
    assert_eq!(managed(&path), 28);
    store.reclaim_orphans().expect("reclaim");
    store.wait_for_reclamation().expect("reclaimed");
    assert_eq!(managed(&path), 0);
}

#[test]
fn retirement_failure() {
    let ledger = ledger();
    let faults = IoFaults::new();
    for sync in [0, 1, 2] {
        let (_dir, path) = temp();
        let f = Fixture::new(1);
        let store = open(&ledger, &path, 100_000, &faults);
        store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
        faults.fail_sync.store(sync, Ordering::SeqCst);
        assert!(store.retire(CheckpointId(1)).is_err());
        faults.fail_sync.store(-1, Ordering::SeqCst);
        assert!(store.entries().is_empty());
        assert_eq!(managed(&path), if sync == 0 { 28 } else { 0 });
        assert_eq!(store.stats().managed_bytes, managed(&path));
        let mut retry = Fixture::new(1);
        retry.rename(51, 52, 53);
        assert!(store.publish(id(101), &retry.manifest, &retry.buffers()).is_err());
        faults.fail_sync.store(0, Ordering::SeqCst);
        store.reclaim_orphans().expect("reclaim");
        // Every waiter sees the failure.
        assert!(store.wait_for_reclamation().is_err());
        assert!(store.wait_for_reclamation().is_err());
        faults.fail_sync.store(-1, Ordering::SeqCst);
        assert!(store.publish(id(101), &retry.manifest, &retry.buffers()).is_err());
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclaimed");
        assert_eq!(managed(&path), 0);
        store.publish(id(101), &retry.manifest, &retry.buffers()).expect("publish");
        check_published(&store, &path);
    }
}

#[test]
fn retirement_unlink_failure() {
    let ledger = ledger();
    let faults = IoFaults::new();
    for applied in [true, false] {
        let (_dir, path) = temp();
        let a = Fixture::new(1);
        let b = Fixture::new(2);
        let store = open(&ledger, &path, 100_000, &faults);
        store.publish(id(100), &a.manifest, &a.buffers()).expect("publish");
        if applied {
            faults.unlink_effect_error.store(true, Ordering::SeqCst);
        } else {
            faults.fail_unlink.store(true, Ordering::SeqCst);
        }
        assert!(store.retire(CheckpointId(1)).is_err());
        assert!(store.entries().is_empty());
        assert!(!store.pin(CheckpointId(1), 0).is_active());
        assert!(store.publish(id(101), &b.manifest, &b.buffers()).is_err());
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclaimed");
        assert_eq!(managed(&path), 0);
        assert_eq!(store.stats().managed_bytes, 0);
        store.publish(id(101), &b.manifest, &b.buffers()).expect("publish");
        check_published(&store, &path);
    }
}

#[test]
fn reclamation_sync_failures() {
    let ledger = ledger();
    let faults = IoFaults::new();
    for sync in [0, 1, 2, 3] {
        let (_dir, path) = temp();
        let store = open(&ledger, &path, 100_000, &faults);
        let a = Fixture::new(1);
        let mut fresh = Fixture::new(2);
        faults.short_writes.store(true, Ordering::SeqCst);
        faults.fail_write.store(1, Ordering::SeqCst);
        assert!(store.publish(id(100), &a.manifest, &a.buffers()).is_err());
        faults.short_writes.store(false, Ordering::SeqCst);
        faults.fail_write.store(-1, Ordering::SeqCst);
        fresh.rename(51, 12, 22);
        faults.fail_sync.store(sync, Ordering::SeqCst);
        store.reclaim_orphans().expect("reclaim");
        assert!(store.wait_for_reclamation().is_err());
        faults.fail_sync.store(-1, Ordering::SeqCst);
        // Fresh IDs avoid incidental name collisions with the partial write.
        assert!(store.publish(id(101), &fresh.manifest, &fresh.buffers()).is_err());
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclaimed");
        assert_eq!(managed(&path), 0);
        assert_eq!(store.stats().managed_bytes, 0);
        store.publish(id(101), &fresh.manifest, &fresh.buffers()).expect("publish");
        check_published(&store, &path);
    }
}

#[test]
fn restart_deletion_credits() {
    let ledger = ledger();
    let faults = IoFaults::new();
    for retirement_sync in [0, 1, 2] {
        let (_dir, path) = temp();
        let f = Fixture::new(1);
        let budget = encode_manifest(&f.manifest).expect("encode").len() as u64 + 28;
        {
            let store = open(&ledger, &path, budget, &faults);
            store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
            faults.fail_sync.store(retirement_sync, Ordering::SeqCst);
            assert!(store.retire(CheckpointId(1)).is_err());
            faults.fail_sync.store(-1, Ordering::SeqCst);
        }
        faults.take_events();
        faults.record.store(true, Ordering::SeqCst);
        {
            let reopened = open(&ledger, &path, budget, &faults);
            assert!(reopened.entries().is_empty());
            assert_eq!(reopened.stats().managed_bytes, managed(&path));
        }
        faults.record.store(false, Ordering::SeqCst);
        let events = faults.take_events();
        let count = events.len();
        assert!(count >= 4);
        for (i, directory) in ["manifests", "chunks", "private", "tmp"].into_iter().enumerate() {
            assert_eq!(
                events[count - 4 + i],
                format!("sync:{}", path.join("v2").join(directory).display())
            );
        }
        // Failure to persist any namespace prevents a usable store, also after
        // the previous process reported deletion and released its budget.
        for step in count - 4..count {
            faults.fail_sync.store(step as i64, Ordering::SeqCst);
            assert!(DiskStore::open_with_faults(&ledger, &path, budget, faults.clone()).is_err());
            faults.fail_sync.store(-1, Ordering::SeqCst);
        }
        let reopened = open(&ledger, &path, budget, &faults);
        reopened.reclaim_orphans().expect("reclaim");
        reopened.wait_for_reclamation().expect("reclaimed");
        reopened.publish(id(101), &f.manifest, &f.buffers()).expect("publish");
        check_published(&reopened, &path);
    }
}

#[test]
fn recovery_and_unknowns() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let f = Fixture::new(1);
    {
        let store = open(&ledger, &path, 100_000, &faults);
        store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
    }
    let chunks = path.join("v2/chunks");
    std::fs::write(chunks.join("notes"), "unknown").expect("write");
    std::fs::create_dir(chunks.join(disk_file_name(id(200)))).expect("mkdir");
    std::os::unix::fs::symlink(chunks.join("notes"), chunks.join(disk_file_name(id(201))))
        .expect("symlink");
    std::fs::write(chunks.join(disk_file_name(id(202))), "hard link").expect("write");
    std::fs::hard_link(chunks.join(disk_file_name(id(202))), chunks.join("hard-link"))
        .expect("link");
    std::fs::write(path.join("v2/manifests").join(disk_file_name(id(203))), "invalid")
        .expect("write");
    std::fs::write(path.join("v2/tmp").join(disk_file_name(id(204))), "temporary").expect("write");
    let store = open(&ledger, &path, 100_000, &faults);
    let pin = store.pin(CheckpointId(1), 0);
    assert!(pin.is_active());
    store.reclaim_orphans().expect("reclaim");
    store.wait_for_reclamation().expect("reclaimed");
    store.check_claims_for_testing().expect("claims");
    check_published(&store, &path);
    assert!(chunks.join("notes").exists());
    assert!(chunks.join(disk_file_name(id(200))).is_dir());
    assert!(chunks.join(disk_file_name(id(201))).is_symlink());
    assert!(chunks.join(disk_file_name(id(202))).exists());
    assert!(!path.join("v2/manifests").join(disk_file_name(id(203))).exists());
    assert!(is_empty_dir(&path.join("v2/tmp")));
}

#[test]
fn ledger_failures() {
    let faults = IoFaults::new();
    for step in [LedgerStep::Reserve, LedgerStep::Convert] {
        let mut completed = false;
        for attempt in 0..20 {
            let (_dir, path) = temp();
            let local = ResourceLedger::new(ResourceLimits::new(1 << 32, 1 << 32, 0, 0));
            {
                let store = open(&local, &path, 100_000, &faults);
                let f = Fixture::new(1);
                local.fail_after(step, attempt).expect("fault");
                match store.publish(id(100), &f.manifest, &f.buffers()) {
                    Ok(()) => completed = true,
                    Err(error) => {
                        assert!(error.is_alloc(), "{error}");
                        assert!(store.entries().is_empty());
                        assert_eq!(managed(&path), 0);
                    }
                }
                local.clear_faults();
                // A publication that failed partway through claim
                // registration must leave no row behind: the cross-check
                // reads the table against the entries the store kept.
                store.check_claims_for_testing().expect("claims");
            }
            assert_eq!(local.snapshot().ram_bytes, 0);
            if completed {
                break;
            }
        }
        assert!(completed);
    }
}

/// A streamed publication validates its manifest and budgets its encoded
/// length before it reads a source, and encodes the manifest once the
/// payloads are written: a failed encoding leaves no entry, file, owned
/// metadata or reservation, and retries retain nothing more.
#[test]
fn streamed_manifest_admission_and_retry() {
    let f = Fixture::new(1);
    let encoded = encode_manifest(&f.manifest).expect("encode");
    let buffers = f.buffers();
    let total = encoded.len() as u64 + buffers.iter().map(|b| b.bytes.len() as u64).sum::<u64>();
    let faults = IoFaults::new();
    let reads = AtomicUsize::new(0);
    let fail_after_read = AtomicBool::new(false);
    let sources = || -> Vec<DiskWriteSource<'_>> {
        buffers
            .iter()
            .map(|b| DiskWriteSource {
                private_file: b.private_file,
                file: b.file,
                bytes: b.bytes.len() as u64,
                read: Box::new(|offset, destination: &mut [u8]| {
                    reads.fetch_add(1, Ordering::SeqCst);
                    let start = offset as usize;
                    destination.copy_from_slice(&b.bytes[start..start + destination.len()]);
                    faults
                        .fail_manifest_encode
                        .store(fail_after_read.load(Ordering::SeqCst), Ordering::SeqCst);
                    Ok(())
                }),
                alignment: 1,
            })
            .collect()
    };
    let mut staging = [0u8; 4];
    let publish = |store: &DiskStore, staging: &mut [u8]| {
        store.publish_stream(
            id(100),
            &f.manifest,
            &mut sources(),
            staging,
            None,
            None,
            &StopToken::none(),
        )
    };
    for mode in [DiskTokenStorage::Manifest, DiskTokenStorage::Separate] {
        let (_dir, path) = temp();
        let local = ResourceLedger::new(ResourceLimits::new(1 << 32, 1 << 32, 0, 0));
        let open = |budget: u64| {
            DiskStore::open_with_storage_and_faults(&local, &path, budget, mode, faults.clone())
                .expect("open store")
        };
        {
            let store = open(total - 1);
            reads.store(0, Ordering::SeqCst);
            assert!(matches!(publish(&store, &mut staging), Err(Error::DiskExhausted)));
            assert_eq!(reads.load(Ordering::SeqCst), 0);
            assert_eq!(managed(&path), 0);
        }
        let owned;
        {
            let store = open(total);
            // The first attempt grows the entry index. Its capacity stays
            // charged until close, but a second failure must retain no
            // additional storage.
            let mut after_failure = 0;
            for attempt in 0..2 {
                reads.store(0, Ordering::SeqCst);
                fail_after_read.store(true, Ordering::SeqCst);
                let result = publish(&store, &mut staging);
                faults.fail_manifest_encode.store(false, Ordering::SeqCst);
                fail_after_read.store(false, Ordering::SeqCst);
                assert!(matches!(result, Err(Error::Alloc)), "{result:?}");
                assert!(reads.load(Ordering::SeqCst) > 0 && store.entries().is_empty());
                assert_eq!(store.owned_manifest_bytes().expect("owned"), 0);
                assert_eq!(store.stats().managed_bytes, 0);
                assert_eq!(managed(&path), 0);
                let snapshot = local.snapshot();
                assert!(snapshot.reserved_bytes.iter().all(|&bytes| bytes == 0));
                if attempt > 0 {
                    assert_eq!(snapshot.ram_bytes, after_failure);
                }
                after_failure = snapshot.ram_bytes;
                store.check_claims_for_testing().expect("claims");
            }
            // A failure after the manifest rename can leave the whole budget
            // in orphans; if the next job's sweep fails, that job consumes
            // none of its inputs (Gufo #1973). The manifest directory's
            // barrier fails right after the rename.
            {
                let faults = faults.clone();
                store.set_crash_hook(Box::new(move |step| {
                    if step == DiskPublicationStep::ManifestRenamed {
                        faults.fail_sync.store(0, Ordering::SeqCst);
                    }
                }));
            }
            assert!(publish(&store, &mut staging).is_err());
            store.set_crash_hook(Box::new(|_| {}));
            assert!(store.entries().is_empty() && managed(&path) == total);
            reads.store(0, Ordering::SeqCst);
            faults.fail_sync.store(0, Ordering::SeqCst);
            assert!(publish(&store, &mut staging).is_err());
            faults.fail_sync.store(-1, Ordering::SeqCst);
            assert!(reads.load(Ordering::SeqCst) == 0 && store.entries().is_empty());
            publish(&store, &mut staging).expect("publish");
            assert!(reads.load(Ordering::SeqCst) > 0);
            assert_eq!(store.stats().managed_bytes, total);
            assert_eq!(managed(&path), total);
            let entries = store.entries();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].token_count(), f.manifest.tokens.len() as u64);
            owned = store.owned_manifest_bytes().expect("owned");
            store.check_claims_for_testing().expect("claims");
            check_published(&store, &path);
        }
        assert_eq!(local.snapshot().ram_bytes, 0);
        let reopened = open(total);
        let entries = reopened.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(reopened.owned_manifest_bytes().expect("owned"), owned);
        assert_eq!(entries[0].token_count(), f.manifest.tokens.len() as u64);
        reopened.check_claims_for_testing().expect("claims");
        check_published(&reopened, &path);
    }
}

#[test]
fn writer_eviction() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let store = open(&ledger, &path, 100_000, &faults);
    let a = Fixture::new(1);
    let b = Fixture::new(2);
    store.publish(id(100), &a.manifest, &a.buffers()).expect("publish");
    let reached = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let held = AtomicBool::new(false);
    {
        let (reached, release) = (reached.clone(), release.clone());
        store.set_crash_hook(Box::new(move |step| {
            if step == DiskPublicationStep::PayloadWritten && !held.swap(true, Ordering::SeqCst) {
                reached.wait();
                release.wait();
            }
        }));
    }
    let attempted = Barrier::new(2);
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| store.publish(id(101), &b.manifest, &b.buffers()[1..]));
        reached.wait();
        let eviction = scope.spawn(|| {
            attempted.wait();
            store.retire(CheckpointId(1))
        });
        attempted.wait();
        release.wait();
        writer.join().expect("writer").expect("publish");
        assert!(eviction.join().expect("eviction").expect("retire"));
    });
    let entries = store.entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].manifest().checkpoint, CheckpointId(2));
    check_published(&store, &path);
}

#[test]
fn failures() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let f = Fixture::new(1);
    let total = encode_manifest(&f.manifest).expect("encode").len() as u64 + 28;
    {
        let (_dir, path) = temp();
        let store = open(&ledger, &path, total - 1, &faults);
        assert!(store.publish(id(100), &f.manifest, &f.buffers()).is_err());
        assert_eq!(managed(&path), 0);
    }
    // Each fsync of a directory or the manifest; payloads share one syncfs.
    for sync in 0..6 {
        let (_dir, path) = temp();
        {
            let store = open(&ledger, &path, total, &faults);
            faults.fail_sync.store(sync, Ordering::SeqCst);
            assert!(store.publish(id(100), &f.manifest, &f.buffers()).is_err());
            faults.fail_sync.store(-1, Ordering::SeqCst);
            assert!(store.entries().is_empty());
            assert_eq!(store.stats().managed_bytes, managed(&path));
        }
        let store = open(&ledger, &path, total, &faults);
        check_published(&store, &path);
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclaimed");
        assert_eq!(store.stats().managed_bytes, managed(&path));
    }
    {
        // Exactly the six fsyncs above.
        let (_dir, path) = temp();
        let store = open(&ledger, &path, total, &faults);
        faults.fail_sync.store(6, Ordering::SeqCst);
        store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
        assert_eq!(faults.fail_sync.load(Ordering::SeqCst), 0);
        faults.fail_sync.store(-1, Ordering::SeqCst);
    }
    {
        // A filesystem whose syncfs may not flush (here FUSE) fsyncs each
        // payload instead.
        let (_dir, path) = temp();
        let store = open(&ledger, &path, total, &faults);
        faults.filesystem_type.store(0x6573_5546, Ordering::SeqCst);
        faults.fail_syncfs.store(0, Ordering::SeqCst);
        faults.fail_sync.store(100, Ordering::SeqCst);
        store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
        assert_eq!(faults.fail_syncfs.load(Ordering::SeqCst), 0);
        assert_eq!(faults.fail_sync.load(Ordering::SeqCst), 100 - 6 - f.buffers().len() as i64);
        faults.fail_sync.store(-1, Ordering::SeqCst);
        faults.fail_syncfs.store(-1, Ordering::SeqCst);
        faults.filesystem_type.store(0xEF53, Ordering::SeqCst);
        check_published(&store, &path);
    }
    {
        // A failed syncfs, which may report other files' errors, falls back
        // to fsyncing each payload: the publication fails only if one of
        // those does. An EIO may not recur; any other error disables syncfs
        // for the store.
        let payloads = f.buffers().len() as i64;
        let eio = Errno::IO.raw_os_error();
        for error in [eio, Errno::PERM.raw_os_error()] {
            let (_dir, path) = temp();
            let store = open(&ledger, &path, total * 2, &faults);
            faults.syncfs_errno.store(error, Ordering::SeqCst);
            faults.fail_syncfs.store(0, Ordering::SeqCst);
            faults.fail_sync.store(100, Ordering::SeqCst);
            store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
            assert!(faults.fail_syncfs.load(Ordering::SeqCst) < 0);
            assert_eq!(faults.fail_sync.load(Ordering::SeqCst), 100 - 6 - payloads);
            check_published(&store, &path);
            // Its two private payloads; the shared chunk is already
            // published.
            let next = Fixture::new(2);
            faults.fail_syncfs.store(5, Ordering::SeqCst);
            faults.fail_sync.store(100, Ordering::SeqCst);
            store.publish(id(101), &next.manifest, &next.buffers()).expect("publish");
            if error == eio {
                assert_eq!(faults.fail_syncfs.load(Ordering::SeqCst), 4);
                assert_eq!(faults.fail_sync.load(Ordering::SeqCst), 100 - 6);
            } else {
                assert_eq!(faults.fail_syncfs.load(Ordering::SeqCst), 5);
                assert_eq!(faults.fail_sync.load(Ordering::SeqCst), 100 - 6 - 2);
            }
            faults.fail_sync.store(-1, Ordering::SeqCst);
            faults.fail_syncfs.store(-1, Ordering::SeqCst);
            faults.syncfs_errno.store(eio, Ordering::SeqCst);
        }
        {
            // A payload write failing on the double-buffer helper fails the
            // streamed publication.
            const BYTES: usize = (192 << 10) + 64;
            let payload = vec![5u8; BYTES];
            let manifest = DiskManifest {
                checkpoint: CheckpointId(30),
                lineage: LineageId(1),
                compatibility: {
                    let mut c = [0u8; 32];
                    c[0] = 1;
                    c
                },
                tokens: vec![1, 2, 3, 4],
                components: vec![component(
                    ComponentDescriptor::append(1, 4, BYTES / 4, 4),
                    4,
                    vec![DiskPayload { file: id(300), bytes: BYTES as u64, checksum: 0 }],
                    None,
                    None,
                )],
                ..DiskManifest::default()
            };
            let sources = || {
                vec![DiskWriteSource {
                    private_file: false,
                    file: id(300),
                    bytes: BYTES as u64,
                    read: Box::new(|offset: u64, destination: &mut [u8]| {
                        let start = offset as usize;
                        destination.copy_from_slice(&payload[start..start + destination.len()]);
                        Ok(())
                    }),
                    alignment: 16,
                }]
            };
            let mut staging = vec![0u8; 128 << 10];
            let (_streamed_dir, streamed) = temp();
            let store = open(&ledger, &streamed, 1 << 20, &faults);
            faults.fail_write.store(1, Ordering::SeqCst);
            faults.helper_wrote.store(false, Ordering::SeqCst);
            assert!(
                store
                    .publish_stream(
                        id(301),
                        &manifest,
                        &mut sources(),
                        &mut staging,
                        None,
                        None,
                        &StopToken::none(),
                    )
                    .is_err()
            );
            faults.fail_write.store(-1, Ordering::SeqCst);
            assert!(faults.helper_wrote.load(Ordering::SeqCst));
            // Nothing refers to what it wrote: it is gone, manifest included.
            assert!(store.entries().is_empty());
            assert_eq!(store.stats().managed_bytes, 0);
            assert_eq!(managed(&streamed), 0);
            // Written by the helper, which publishes once nothing fails.
            let (_clean_dir, clean) = temp();
            let published = open(&ledger, &clean, 1 << 20, &faults);
            faults.helper_wrote.store(false, Ordering::SeqCst);
            published
                .publish_stream(
                    id(301),
                    &manifest,
                    &mut sources(),
                    &mut staging,
                    None,
                    None,
                    &StopToken::none(),
                )
                .expect("publish");
            assert!(faults.helper_wrote.load(Ordering::SeqCst));
            assert_eq!(published.entries().len(), 1);
        }
        let (_dir, path) = temp();
        let store = open(&ledger, &path, total, &faults);
        faults.fail_syncfs.store(0, Ordering::SeqCst);
        faults.fail_sync.store(0, Ordering::SeqCst);
        assert!(store.publish(id(100), &f.manifest, &f.buffers()).is_err());
        faults.fail_sync.store(-1, Ordering::SeqCst);
        faults.fail_syncfs.store(-1, Ordering::SeqCst);
        assert!(store.entries().is_empty());
    }
    let (_dir, path) = temp();
    let store = open(&ledger, &path, total * 4, &faults);
    let bad = vec![0u8; 8];
    let mut corrupt = f.buffers();
    corrupt[0].bytes = &bad;
    assert!(store.publish(id(100), &f.manifest, &corrupt).is_err());
    assert_eq!(managed(&path), 0);
    store.publish(id(100), &f.manifest, &f.buffers()).expect("publish");
    assert!(store.publish(id(100), &f.manifest, &f.buffers()).is_err());
    let mut conflict = Fixture::new(2);
    conflict.manifest.lineage = LineageId(2);
    assert!(store.publish(id(101), &conflict.manifest, &conflict.buffers()).is_err());
    assert_eq!(store.entries().len(), 1);
    check_published(&store, &path);
}

/// A publication whose claim on a stored file disagrees with the store's
/// attestation is refused before any I/O, and the file's owner stays
/// available: only a failure against the attested checksum quarantines
/// (Gufo #1448 checks every claim in one pass over the manifests).
#[test]
fn conflicting_claim_spares_the_owner() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    let store = open(&ledger, &path, u64::MAX, &faults);
    let owner = Fixture::new(1);
    store.publish(id(100), &owner.manifest, &owner.buffers()).expect("publish");
    let mut claim = Fixture::new(2);
    claim.manifest.components[0].chunks[0].checksum ^= 1;
    let buffers: Vec<_> = claim.buffers().into_iter().skip(1).collect();
    assert!(matches!(
        store.publish(id(101), &claim.manifest, &buffers),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(store.entries().len(), 1);
    assert!(store.pin(owner.manifest.checkpoint, 0).is_active());
    check_published(&store, &path);
}

/// More payloads than one concurrent sync batch.
struct ManyFixture {
    chunks: Vec<Vec<u8>>,
    tail: Vec<u8>,
    state: Vec<u8>,
    manifest: DiskManifest,
}

impl ManyFixture {
    const CHUNKS: u32 = 300;

    fn new() -> Self {
        let rows: Rows = 2 * Rows::from(Self::CHUNKS) + 1;
        let tail = vec![17u8; 4];
        let state = vec![9u8; 16];
        let chunks: Vec<Vec<u8>> = (0..Self::CHUNKS)
            .map(|i| {
                let mut chunk = vec![i as u8; 8];
                chunk[1] = (i >> 8) as u8;
                chunk
            })
            .collect();
        let manifest = DiskManifest {
            checkpoint: CheckpointId(1),
            lineage: LineageId(1),
            tokens: (1..=rows).map(|i| i as u32).collect(),
            components: vec![
                component(
                    ComponentDescriptor::append(1, 1, 4, 2),
                    rows,
                    chunks
                        .iter()
                        .enumerate()
                        .map(|(i, chunk)| DiskPayload {
                            file: id(1 + i as u32),
                            bytes: 8,
                            checksum: disk_checksum(chunk, 0),
                        })
                        .collect(),
                    Some(DiskPayload {
                        file: id(1000),
                        bytes: 4,
                        checksum: disk_checksum(&tail, 0),
                    }),
                    None,
                ),
                component(
                    ComponentDescriptor::private(2, 1, 16),
                    rows,
                    vec![],
                    None,
                    Some(DiskPayload {
                        file: id(1001),
                        bytes: 16,
                        checksum: disk_checksum(&state, 0),
                    }),
                ),
            ],
            ..DiskManifest::default()
        };
        Self { chunks, tail, state, manifest }
    }

    fn buffers(&self) -> Vec<DiskWriteBuffer<'_>> {
        let mut buffers: Vec<DiskWriteBuffer<'_>> = self
            .chunks
            .iter()
            .enumerate()
            .map(|(i, chunk)| DiskWriteBuffer {
                private_file: false,
                file: id(1 + i as u32),
                bytes: chunk,
            })
            .collect();
        buffers.push(DiskWriteBuffer { private_file: true, file: id(1000), bytes: &self.tail });
        buffers.push(DiskWriteBuffer { private_file: true, file: id(1001), bytes: &self.state });
        buffers
    }
}

#[test]
fn many_payloads() {
    let ledger = ledger();
    let faults = IoFaults::new();
    {
        let (_dir, path) = temp();
        let store = open(&ledger, &path, 100_000, &faults);
        let f = ManyFixture::new();
        faults.take_events();
        faults.record.store(true, Ordering::SeqCst);
        store.publish(id(2000), &f.manifest, &f.buffers()).expect("publish");
        faults.record.store(false, Ordering::SeqCst);
        check_published(&store, &path);
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.stats().managed_bytes, managed(&path));
        assert!(is_empty_dir(&path.join("v2/tmp")));
        // Batched filesystem syncs (128 payloads per batch), all before the
        // dependency directories.
        let events = faults.take_events();
        let payloads = ManyFixture::CHUNKS as usize + 2;
        let batches = payloads.div_ceil(128);
        assert_eq!(events.len(), batches + 6);
        let syncfs = format!("syncfs:{}", path.join("v2/tmp").display());
        assert!(events[..batches].iter().all(|e| *e == syncfs));
        assert_eq!(events[batches], format!("sync:{}", path.join("v2/tmp").display()));
    }
    // Crashes in a later batch leave only reclaimable orphans, including
    // payloads an earlier batch already renamed into place; a sync failure
    // before the manifest removes them instead.
    for (step, occurrence) in [
        (DiskPublicationStep::PayloadWritten, 200),
        (DiskPublicationStep::PayloadSynced, 150),
        (DiskPublicationStep::PayloadRenamed, 280),
    ] {
        let (_dir, path) = temp();
        let crashed = {
            let store = open(&ledger, &path, 100_000, &faults);
            let f = ManyFixture::new();
            let count = AtomicUsize::new(0);
            store.set_crash_hook(Box::new(move |s| {
                if s == step && count.fetch_add(1, Ordering::SeqCst) == occurrence {
                    panic!("simulated crash at {s:?}");
                }
            }));
            std::panic::catch_unwind(AssertUnwindSafe(|| {
                store.publish(id(2000), &f.manifest, &f.buffers()).expect("publish");
            }))
            .is_err()
        };
        assert!(crashed, "{step:?}");
        let reopened = open(&ledger, &path, 100_000, &faults);
        assert!(reopened.entries().is_empty(), "{step:?}");
        reopened.reclaim_orphans().expect("reclaim");
        reopened.wait_for_reclamation().expect("reclaimed");
        assert_eq!(managed(&path), 0, "{step:?}");
    }
    let (_dir, path) = temp();
    {
        let store = open(&ledger, &path, 100_000, &faults);
        let f = ManyFixture::new();
        // The second batch's syncfs fails, and so does its per-file
        // fallback.
        faults.fail_syncfs.store(1, Ordering::SeqCst);
        faults.fail_sync.store(0, Ordering::SeqCst);
        assert!(store.publish(id(2000), &f.manifest, &f.buffers()).is_err());
        faults.fail_sync.store(-1, Ordering::SeqCst);
        faults.fail_syncfs.store(-1, Ordering::SeqCst);
        assert!(store.entries().is_empty());
        assert_eq!(store.stats().managed_bytes, managed(&path));
    }
    {
        // After the first batch's syncfs fails, every later payload is
        // fsynced on its own: that failure may have consumed one of theirs.
        let (_other, other) = temp();
        let store = open(&ledger, &other, 100_000, &faults);
        let f = ManyFixture::new();
        faults.fail_syncfs.store(0, Ordering::SeqCst);
        faults.fail_sync.store(100_000, Ordering::SeqCst);
        store.publish(id(2000), &f.manifest, &f.buffers()).expect("publish");
        assert_eq!(faults.fail_syncfs.load(Ordering::SeqCst), -1);
        assert_eq!(
            faults.fail_sync.load(Ordering::SeqCst),
            100_000 - 6 - (ManyFixture::CHUNKS as i64 + 2)
        );
        faults.fail_sync.store(-1, Ordering::SeqCst);
    }
    let store = open(&ledger, &path, 100_000, &faults);
    assert!(store.entries().is_empty());
    store.reclaim_orphans().expect("reclaim");
    store.wait_for_reclamation().expect("reclaimed");
    assert_eq!(managed(&path), 0);
    let f = ManyFixture::new();
    store.publish(id(2000), &f.manifest, &f.buffers()).expect("publish");
    check_published(&store, &path);
}
