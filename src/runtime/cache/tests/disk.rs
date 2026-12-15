//! Port of `tests/cache/disk_test.cpp`: the manifest format, checksums,
//! directory ownership, startup discovery and the metadata index.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gufo_cache::disk::{
    DISK_FORMAT_VERSION, DISK_WINDOW_FORMAT_VERSION, DiskComponent, DiskDescription, DiskFileId,
    DiskManifest, DiskPayload, DiskPublicationStats, DiskPublicationStep, DiskRetireResult,
    DiskStagingAccess, DiskStore, DiskTokenStorage, DiskUseHistory, DiskWriteBuffer,
    DiskWriteSource, DurableEntry, IoFaults, MAX_MANIFEST_BYTES, decode_manifest, disk_checksum,
    disk_file_hash, disk_file_key, disk_file_name, encode_manifest,
};
use gufo_cache::{
    CheckpointId, ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Error,
    LedgerStep, LineageId, ResourceCategory, ResourceLedger, ResourceLimits, Rows, StopToken,
    Token,
};

fn ledger() -> ResourceLedger {
    ResourceLedger::new(ResourceLimits::new(1 << 32, 1 << 32, 0, 0))
}

fn id(n: u32) -> DiskFileId {
    let mut id = DiskFileId::default();
    id[0] = (n & 255) as u8;
    id[1] = ((n >> 8) & 255) as u8;
    id
}

fn payload(file: DiskFileId, bytes: u64, checksum: u64) -> DiskPayload {
    DiskPayload { file, bytes, checksum }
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

fn manifest() -> DiskManifest {
    DiskManifest {
        checkpoint: CheckpointId(7),
        lineage: LineageId(3),
        compatibility: [0x42; 32],
        input: vec![1, 2, 3],
        tokens: vec![17, 18, 19],
        components: vec![
            component(
                ComponentDescriptor::append(1, 4, 4, 2),
                3,
                vec![payload(id(1), 8, 99)],
                Some(payload(id(2), 4, 100)),
                None,
            ),
            component(
                ComponentDescriptor::private(2, 5, 16),
                3,
                vec![],
                None,
                Some(payload(id(3), 16, 101)),
            ),
        ],
        ..DiskManifest::default()
    }
}

/// The initialized storage of a decoded manifest's vectors.
fn manifest_storage(m: &DiskManifest) -> usize {
    m.input.len()
        + m.tokens.len() * std::mem::size_of::<Token>()
        + m.components.len() * std::mem::size_of::<DiskComponent>()
        + m.components
            .iter()
            .map(|c| c.chunks.len() * std::mem::size_of::<DiskPayload>())
            .sum::<usize>()
}

fn write(path: &Path, bytes: &[u8]) {
    std::fs::write(path, bytes).expect("write");
}

/// Overwrites one byte of a payload file in place. The store skips the
/// checksum of a file it verified while its inode, size, mtime and ctime are
/// unchanged, and Linux stamps those times from a coarse clock, so a write in
/// the same tick as the file's last change can leave them all equal. Moving
/// mtime forward makes the store check the file again.
fn corrupt(path: &Path, offset: u64) {
    use std::io::{Seek, SeekFrom, Write};
    let mut file =
        std::fs::OpenOptions::new().read(true).write(true).open(path).expect("open payload");
    file.seek(SeekFrom::Start(offset)).expect("seek");
    file.write_all(&[0xff]).expect("corrupt");
    let modified = file.metadata().and_then(|m| m.modified()).expect("mtime");
    file.set_modified(modified + std::time::Duration::from_secs(1)).expect("move mtime");
}

fn resize(path: &Path, bytes: u64) {
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .and_then(|file| file.set_len(bytes))
        .expect("resize");
}

/// Sparse dependency files of the declared sizes.
fn payloads(root: &Path, m: &DiskManifest) {
    for c in &m.components {
        for p in &c.chunks {
            let path = root.join("v2/chunks").join(disk_file_name(p.file));
            write(&path, &[]);
            resize(&path, p.bytes);
        }
        for p in [c.tail, c.private_state].into_iter().flatten() {
            let path = root.join("v2/private").join(disk_file_name(p.file));
            write(&path, &[]);
            resize(&path, p.bytes);
        }
    }
}

fn put(root: &Path, m: &DiskManifest, file: u32) {
    write(
        &root.join("v2/manifests").join(disk_file_name(id(file))),
        &encode_manifest(m).expect("encode"),
    );
}

fn temp() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::Builder::new().prefix("gufo-disk-test-").tempdir().expect("tempdir");
    let path = dir.path().to_path_buf();
    (dir, path)
}

fn open(ledger: &ResourceLedger, path: &Path, budget: u64) -> DiskStore {
    DiskStore::open(ledger, path, budget).expect("open store")
}

fn reseal(bytes: &mut [u8]) {
    let n = bytes.len();
    let checksum = disk_checksum(&bytes[..n - 8], 0);
    bytes[n - 8..].copy_from_slice(&checksum.to_le_bytes());
}

#[test]
fn format() {
    let check = b"123456789";
    assert_eq!(disk_checksum(check, 0), 0x6c40_df5f_0b49_7347);
    assert_eq!(disk_checksum(&check[4..], disk_checksum(&check[..4], 0)), disk_checksum(check, 0));
    let mut m = manifest();
    let encoded = encode_manifest(&m).expect("encode");
    let decoded = decode_manifest(&encoded).expect("decode");
    assert_eq!(decoded.tokens, m.tokens);
    assert_eq!(decoded.input, m.input);
    assert_eq!(decoded.compatibility, m.compatibility);
    assert_eq!(decoded.lineage, m.lineage);
    assert_eq!(decoded.components[0].chunks, m.components[0].chunks);
    assert_eq!(decoded.components[1].private_state, m.components[1].private_state);
    assert_eq!(encode_manifest(&decoded).expect("encode"), encoded);
    for i in 0..encoded.len() {
        assert!(decode_manifest(&encoded[..i]).is_err());
    }
    for i in 0..encoded.len() {
        let mut corrupt = encoded.clone();
        corrupt[i] ^= 1;
        assert!(decode_manifest(&corrupt).is_err());
    }
    let malformed = |offset: usize, value: u8| {
        let mut changed = encoded.clone();
        changed[offset] = value;
        reseal(&mut changed);
        assert!(decode_manifest(&changed).is_err(), "offset {offset}");
    };
    malformed(8, 3); // Unknown format with a valid checksum.
    malformed(60, 255); // Invalid purpose.
    malformed(68, 255); // Input length beyond the bounded remaining bytes.
    malformed(75, 255); // Token count beyond the remaining bytes.
    m.components[0].position.valid_rows = 4;
    assert!(encode_manifest(&m).is_err());
    m = manifest();
    m.components[1].position.valid_rows = 2;
    assert!(encode_manifest(&m).is_err());
    m = manifest();
    m.components[0].descriptor.row_bytes = usize::MAX;
    assert!(encode_manifest(&m).is_err());
    m = manifest();
    let rows = &mut m.components[0];
    rows.descriptor.row_bytes = 2;
    rows.descriptor.rows_per_chunk = 1 << 62;
    rows.position.valid_rows = 1 << 63;
    rows.chunks = vec![payload(id(1), 1 << 63, 99), payload(id(2), 1 << 63, 100)];
    rows.tail = None;
    // Each chunk size fits u64, but the complete component does not.
    assert!(encode_manifest(&m).is_err());
}

#[test]
fn checksum_reference() {
    let mut storage = vec![0u8; 65536 + 16];
    let mut random: u64 = 0x3fd5_2bb7_c418_6a95;
    for byte in &mut storage {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        *byte = random as u8;
    }
    let reference = |bytes: &[u8], mut crc: u64| {
        for &byte in bytes {
            crc ^= u64::from(byte) << 56;
            for _ in 0..8 {
                crc = (crc << 1) ^ if crc >> 63 != 0 { 0x42f0_e1eb_a9ea_3693 } else { 0 };
            }
        }
        crc
    };
    for offset in 0..16 {
        for length in [
            0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511,
            512, 513, 4095, 4096, 4097, 65536,
        ] {
            let bytes = &storage[offset..offset + length];
            for seed in [0, u64::MAX, 0x1a38_75eb_2cf0_49d6] {
                let expected = reference(bytes, seed);
                assert_eq!(disk_checksum(bytes, seed), expected);
                for split in [0, 1, 7, 8, 9, 63, 64, 65, 255, 256, 257] {
                    let first = length.min(split);
                    assert_eq!(
                        disk_checksum(&bytes[first..], disk_checksum(&bytes[..first], seed)),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn large_piece_read_and_corruption() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let faults = IoFaults::new();
    let disk = DiskStore::open_with_faults(&ledger, &path, 100_000, faults.clone()).expect("open");
    let mut manifest = manifest();
    let chunk = [1u8, 2, 3, 0, 0, 0, 0, 0];
    let tail = [4u8, 5, 6, 0];
    let state: Vec<u8> = (0..1025usize).map(|i| (i * 131) as u8).collect();
    manifest.components[0].chunks[0].checksum = disk_checksum(&chunk, 0);
    manifest.components[0].tail.as_mut().expect("tail").checksum = disk_checksum(&tail, 0);
    let component = &mut manifest.components[1];
    component.descriptor.state_bytes = state.len();
    component.private_state = Some(payload(id(3), state.len() as u64, disk_checksum(&state, 0)));
    let writes = [
        DiskWriteBuffer { private_file: false, file: id(1), bytes: &chunk },
        DiskWriteBuffer { private_file: true, file: id(2), bytes: &tail },
        DiskWriteBuffer { private_file: true, file: id(3), bytes: &state },
    ];
    disk.publish(id(7), &manifest, &writes).expect("publish");
    let snapshot = disk.open_snapshot(CheckpointId(7)).expect("open").expect("snapshot");
    let state_payload = snapshot.manifest().components[1].private_state.expect("state");
    let mut staging = [0u8; 513];
    let mut copied = 0usize;
    faults.interrupt_next_read.store(true, Ordering::SeqCst);
    faults.shorten_reads.store(true, Ordering::SeqCst);
    let read = disk
        .read_payload(
            &snapshot,
            true,
            &state_payload,
            &mut staging,
            &mut |offset, bytes| {
                assert_eq!(offset as usize, copied);
                assert_eq!(bytes, &state[offset as usize..offset as usize + bytes.len()]);
                copied += bytes.len();
                Ok(())
            },
            None,
        )
        .expect("read");
    faults.shorten_reads.store(false, Ordering::SeqCst);
    assert_eq!(copied, state.len());
    assert_eq!(read.bytes, state.len() as u64);
    assert!(!read.verification_cached);
    disk.prefetch_payload(&snapshot, true, &state_payload, state_payload.bytes).expect("prefetch");
    corrupt(&path.join("v2/private").join(disk_file_name(id(3))), 513);
    let result =
        disk.read_payload(&snapshot, true, &state_payload, &mut staging, &mut |_, _| Ok(()), None);
    assert!(matches!(
        result,
        Err(Error::DiskDependency { private_file: true, file }) if file == state_payload.file
    ));
}

#[test]
fn ownership() {
    let ledger = ledger();
    let (_dir, path) = temp();
    {
        let _first = open(&ledger, &path, 100_000);
        match DiskStore::open(&ledger, &path, 100_000) {
            Err(error) => assert!(error.to_string().contains(&path.display().to_string())),
            Ok(_) => panic!("a second store owned the directory"),
        }
        // `flock` locks belong to an open file description, so a second
        // store in this process stands in for another process (C++ forks
        // one; a child here would briefly inherit other tests' locks).
    }
    let _reopened = open(&ledger, &path, 100_000);
}

#[test]
fn index() {
    let ledger = ledger();
    let (_dir, path) = temp();
    {
        let init = open(&ledger, &path, u64::MAX);
        assert_eq!(init.owned_manifest_bytes().expect("owned"), 0);
    }
    let mut m = manifest();
    payloads(&path, &m);
    put(&path, &m, 7);
    let encoded_size = encode_manifest(&m).expect("encode").len() as u64;
    let faults = IoFaults::new();
    {
        let store =
            DiskStore::open_with_faults(&ledger, &path, u64::MAX, faults.clone()).expect("open");
        let entries = store.entries();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].durable() && !entries[0].payload_verified());
        assert_eq!(store.stats().manifest_bytes_read, encoded_size);
        assert_eq!(store.stats().dependency_references, 3);
        assert_eq!(store.stats().distinct_dependency_files, 3);
        assert_eq!(store.stats().dependency_stats, 3);
        assert_eq!(faults.manifest_bytes.load(Ordering::SeqCst), encoded_size);
        assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(store.stats().managed_bytes, encoded_size + 28);
        assert_eq!(store.owned_manifest_bytes().expect("owned"), manifest_storage(&m));
        // Logical estimates and pending allocations do not establish owned
        // bytes.
        let _pending = ledger.reserve(ResourceCategory::Metadata, 8192).expect("reserve");
        let _estimated = ledger
            .reserve(ResourceCategory::Metadata, 16384)
            .and_then(|mut r| r.convert())
            .expect("estimate");
        assert_eq!(store.owned_manifest_bytes().expect("owned"), manifest_storage(&m));
    }
    // Sparse files scale declared payload by 1 GiB, without increasing
    // metadata or startup reads. Their contents fail the declared CRCs.
    m.components[1].descriptor.state_bytes = 1 << 30;
    m.components[1].private_state.as_mut().expect("state").bytes = 1 << 30;
    payloads(&path, &m);
    put(&path, &m, 7);
    {
        let store =
            DiskStore::open_with_faults(&ledger, &path, u64::MAX, faults.clone()).expect("open");
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.stats().manifest_bytes_read, encoded_size);
    }
    assert_eq!(faults.manifest_bytes.load(Ordering::SeqCst), encoded_size * 2);
    assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
    resize(&path.join("v2/chunks").join(disk_file_name(id(1))), 7);
    {
        let store = open(&ledger, &path, u64::MAX);
        assert!(store.entries().is_empty());
        assert_eq!(store.stats().rejected_manifests, 1);
        // The retained entry-table capacity and its charge are not manifest
        // data.
        assert_ne!(ledger.snapshot().ram_bytes, 0);
        assert_eq!(store.owned_manifest_bytes().expect("owned"), 0);
    }
    payloads(&path, &m);
    let dependency = path.join("v2/private").join(disk_file_name(id(3)));
    std::fs::remove_file(&dependency).expect("remove");
    std::os::unix::fs::symlink("/dev/zero", &dependency).expect("symlink");
    {
        let store = open(&ledger, &path, u64::MAX);
        assert!(store.entries().is_empty());
    }
    std::fs::remove_file(&dependency).expect("remove");
    payloads(&path, &m);
    let mut corrupt = encode_manifest(&m).expect("encode");
    corrupt[8] = 255;
    write(&path.join("v2/manifests").join(disk_file_name(id(8))), &corrupt);
    let oversized = path.join("v2/manifests").join(disk_file_name(id(9)));
    write(&oversized, &[]);
    resize(&oversized, MAX_MANIFEST_BYTES as u64 + 1);
    {
        let store = open(&ledger, &path, u64::MAX);
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.stats().rejected_manifests, 2);
        assert_eq!(store.stats().manifest_bytes_read, encoded_size * 2);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

/// Descriptions and snapshots share the entry's manifest and its charge, so
/// a checkpoint's manifest is stored and charged once however many hold it.
#[test]
fn manifest_charged_once() {
    let ledger = ledger();
    let (_dir, path) = temp();
    {
        let _layout = open(&ledger, &path, u64::MAX);
    }
    let m = manifest();
    payloads(&path, &m);
    put(&path, &m, 7);
    let metadata = || ledger.snapshot().bytes[ResourceCategory::Metadata.index()];
    let baseline = metadata();
    let description_bytes = std::mem::size_of::<DiskDescription>() + 64;
    let description;
    {
        let store = open(&ledger, &path, u64::MAX);
        let entry = store.entries().remove(0);
        let indexed = metadata();
        description = store.describe(CheckpointId(7)).expect("describe").expect("description");
        assert!(std::ptr::eq(description.manifest(), entry.manifest()));
        assert_eq!(metadata(), indexed + description_bytes);
        {
            let snapshot = store.open_snapshot(CheckpointId(7)).expect("open").expect("snapshot");
            assert!(std::ptr::eq(snapshot.manifest(), entry.manifest()));
            assert_eq!(metadata(), indexed + description_bytes);
        }
        assert_eq!(
            store.try_retire(CheckpointId(7), entry.epoch()).expect("retire"),
            DiskRetireResult::Retired
        );
        assert!(store.entries().is_empty());
    }
    // The description keeps the retired manifest, and its charge, alive.
    assert_eq!(description.manifest().tokens, m.tokens);
    assert_eq!(description.token_count(), m.tokens.len() as u64);
    assert!(metadata() >= manifest_storage(&m) + description_bytes);
    drop(description);
    // The last holder releases the shared charge.
    assert_eq!(metadata(), baseline);
}

#[test]
fn conflicts() {
    let ledger = ledger();
    let (_dir, path) = temp();
    drop(open(&ledger, &path, u64::MAX));
    let a = manifest();
    let mut b = a.clone();
    b.checkpoint = CheckpointId(8);
    b.components[0].tail.as_mut().expect("tail").file = id(12);
    b.components[1].private_state.as_mut().expect("state").file = id(13);
    payloads(&path, &a);
    payloads(&path, &b);
    put(&path, &a, 7);
    put(&path, &b, 8);
    assert_eq!(open(&ledger, &path, u64::MAX).entries().len(), 2);
    b.components[0].chunks[0].checksum += 1;
    put(&path, &b, 8);
    {
        let store = open(&ledger, &path, u64::MAX);
        assert!(store.entries().is_empty());
        assert_eq!(store.stats().rejected_manifests, 2);
    }
    b = a.clone();
    b.checkpoint = CheckpointId(8);
    put(&path, &b, 8);
    assert!(open(&ledger, &path, u64::MAX).entries().is_empty());
    std::fs::remove_file(path.join("v2/manifests").join(disk_file_name(id(8)))).expect("remove");
    put(&path, &a, 9);
    assert!(open(&ledger, &path, u64::MAX).entries().is_empty());
}

/// The next permutation in lexicographic order (`std::next_permutation`).
fn next_permutation(order: &mut [usize]) -> bool {
    let Some(i) = (1..order.len()).rev().find(|&i| order[i - 1] < order[i]) else {
        order.reverse();
        return false;
    };
    let j = (i..order.len()).rev().find(|&j| order[j] > order[i - 1]).expect("a larger element");
    order.swap(i - 1, j);
    order[i..].reverse();
    true
}

#[test]
fn all_conflict_owners() {
    // Three owners share a claim, including two agreeing owners and an
    // outlier. Every side must be rejected, even if the outlier is visited
    // first or last.
    let ledger = ledger();
    let faults = IoFaults::new();
    for conflict in 0..4u32 {
        let (_dir, path) = temp();
        drop(open(&ledger, &path, u64::MAX));
        let mut manifests: Vec<DiskManifest> = (0..4u32)
            .map(|i| {
                let mut m = manifest();
                m.checkpoint = CheckpointId(u64::from(7 + i));
                m.components[0].tail.as_mut().expect("tail").file = id(20 + i);
                m.components[1].private_state.as_mut().expect("state").file = id(30 + i);
                if i == 3 || conflict >= 2 {
                    m.components[0].chunks[0].file = id(40 + i);
                }
                m
            })
            .collect();
        match conflict {
            0 => manifests[2].components[0].chunks[0].checksum += 1,
            1 => manifests[2].compatibility[0] += 1,
            2 => {
                for m in &mut manifests[..3] {
                    m.components[1].private_state.as_mut().expect("state").file = id(30);
                }
            }
            _ => {
                for m in &mut manifests[..3] {
                    m.checkpoint = CheckpointId(7);
                }
            }
        }
        for m in &manifests {
            payloads(&path, m);
        }
        let mut order = [0usize, 1, 2, 3];
        loop {
            // Reassign contents to file names, exercising every enumeration
            // order without relying on the filesystem's directory order.
            for (i, &m) in order.iter().enumerate() {
                put(&path, &manifests[m], 100 + i as u32);
            }
            faults.manifest_bytes.store(0, Ordering::SeqCst);
            faults.payload_bytes.store(0, Ordering::SeqCst);
            {
                let store = DiskStore::open_with_faults(&ledger, &path, u64::MAX, faults.clone())
                    .expect("open");
                let entries = store.entries();
                assert_eq!(entries.len(), 1, "conflict {conflict} order {order:?}");
                assert_eq!(entries[0].manifest().checkpoint, CheckpointId(10));
                assert_eq!(store.stats().rejected_manifests, 3);
                assert_ne!(faults.manifest_bytes.load(Ordering::SeqCst), 0);
                assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
            }
            assert_eq!(ledger.snapshot().total_bytes, 0);
            if !next_permutation(&mut order) {
                break;
            }
        }
    }
}

#[test]
fn missing_dependencies_and_restart() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let m = manifest();
    drop(open(&ledger, &path, u64::MAX));
    put(&path, &m, 7);
    for failure in 0..3 {
        payloads(&path, &m);
        match failure {
            0 => std::fs::remove_file(path.join("v2/chunks").join(disk_file_name(id(1))))
                .expect("remove"),
            1 => std::fs::remove_file(path.join("v2/private").join(disk_file_name(id(3))))
                .expect("remove"),
            _ => resize(&path.join("v2/private").join(disk_file_name(id(3))), 15),
        }
        {
            let rejected = open(&ledger, &path, u64::MAX);
            assert!(rejected.entries().is_empty());
            assert_eq!(rejected.stats().rejected_manifests, 1);
        }
        payloads(&path, &m);
        assert_eq!(open(&ledger, &path, u64::MAX).entries().len(), 1);
    }
}

#[test]
fn shared_dependency_recovery() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let (_dir, path) = temp();
    drop(open(&ledger, &path, u64::MAX));
    let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let owners: Vec<DiskManifest> = (0..3u32)
        .map(|i| {
            let mut m = manifest();
            m.checkpoint = CheckpointId(u64::from(7 + i));
            m.components[0].chunks[0].checksum = disk_checksum(&bytes, 0);
            m.components[0].tail.as_mut().expect("tail").file = id(10 + i);
            // Equal IDs in the two namespaces name different dependencies,
            // whose sizes also differ: a file-name-only observation cache
            // would be wrong.
            m.components[1].private_state.as_mut().expect("state").file =
                id(if i == 0 { 1 } else { 20 + i });
            payloads(&path, &m);
            put(&path, &m, 100 + i);
            m
        })
        .collect();
    let shared = path.join("v2/chunks").join(disk_file_name(id(1)));
    let alias = path.join("alias");
    write(&shared, &bytes);
    let counts = |store: &DiskStore| {
        let stats = store.stats();
        assert_eq!(stats.dependency_references, 9);
        assert_eq!(stats.distinct_dependency_files, 7);
        assert_eq!(stats.dependency_stats, 7);
    };
    let reset = || {
        faults.manifest_bytes.store(0, Ordering::SeqCst);
        faults.payload_bytes.store(0, Ordering::SeqCst);
    };
    for failure in 0..5 {
        // Each recovery gets fresh metadata; observations do not persist
        // across stores. Every owner of the unavailable shared dependency is
        // rejected.
        match failure {
            0 => std::fs::remove_file(&shared).expect("remove"),
            1 => resize(&shared, bytes.len() as u64 - 1),
            2 => {
                std::fs::remove_file(&shared).expect("remove");
                write(&alias, &bytes);
                std::os::unix::fs::symlink(&alias, &shared).expect("symlink");
            }
            3 => std::fs::hard_link(&shared, &alias).expect("hard link"),
            _ => {
                std::fs::remove_file(&shared).expect("remove");
                std::fs::create_dir(&shared).expect("directory");
            }
        }
        reset();
        {
            let rejected = DiskStore::open_with_faults(&ledger, &path, u64::MAX, faults.clone())
                .expect("open");
            counts(&rejected);
            assert!(rejected.entries().is_empty(), "failure {failure}");
            assert_eq!(rejected.stats().rejected_manifests, owners.len() as u64);
            assert_ne!(faults.manifest_bytes.load(Ordering::SeqCst), 0);
            assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
        }
        // Absent paths are fine, as for `fs::remove`.
        if shared.is_dir() {
            std::fs::remove_dir(&shared).expect("remove");
        } else {
            let _ = std::fs::remove_file(&shared);
        }
        let _ = std::fs::remove_file(&alias);
        write(&shared, &bytes);
        reset();
        {
            let restored = DiskStore::open_with_faults(&ledger, &path, u64::MAX, faults.clone())
                .expect("open");
            counts(&restored);
            assert_eq!(restored.entries().len(), owners.len());
            assert_eq!(restored.stats().rejected_manifests, 0);
            assert_ne!(faults.manifest_bytes.load(Ordering::SeqCst), 0);
            assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
            let snapshot =
                restored.open_snapshot(CheckpointId(7)).expect("open").expect("snapshot");
            let mut staging = [0u8; 3];
            let mut copied = 0usize;
            let read = restored
                .read_payload(
                    &snapshot,
                    false,
                    &owners[0].components[0].chunks[0],
                    &mut staging,
                    &mut |offset, piece| {
                        assert_eq!(offset as usize, copied);
                        assert_eq!(piece, &bytes[offset as usize..offset as usize + piece.len()]);
                        copied += piece.len();
                        Ok(())
                    },
                    None,
                )
                .expect("read");
            assert_eq!(copied, bytes.len());
            assert_eq!(read.bytes, bytes.len() as u64);
            assert!(!read.verification_cached);
        }
        assert_eq!(ledger.snapshot().total_bytes, 0);
    }
    // Startup metadata reuse never attests payload contents: a same-size
    // change after recovery still fails the first restore checksum.
    {
        let store = open(&ledger, &path, u64::MAX);
        let snapshot = store.open_snapshot(CheckpointId(7)).expect("open").expect("snapshot");
        let mut corrupt = bytes;
        corrupt[0] ^= 1;
        write(&shared, &corrupt);
        let mut staging = [0u8; 3];
        let read = store.read_payload(
            &snapshot,
            false,
            &owners[0].components[0].chunks[0],
            &mut staging,
            &mut |_, _| Ok(()),
            None,
        );
        assert!(
            matches!(read, Err(Error::DiskDependency { private_file: false, file }) if file == id(1))
        );
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn unavailable_owners_do_not_conflict() {
    // Availability filtering precedes both the canonical-reference checks
    // and duplicate checkpoint IDs: an unavailable owner's claims cannot
    // poison a compatible available owner, in any enumeration order.
    let ledger = ledger();
    let faults = IoFaults::new();
    for failure in 0..2 {
        let (_dir, path) = temp();
        drop(open(&ledger, &path, u64::MAX));
        let good = manifest();
        let mut bad = good.clone();
        bad.components[0].tail.as_mut().expect("tail").file = id(12);
        bad.components[1].private_state.as_mut().expect("state").file = id(13);
        bad.components[0].chunks[0].checksum += 1;
        if failure == 0 {
            // Both references are well formed, but only the good owner's
            // size matches the file: the actual size is cached, not the
            // outcome of the first reference checked.
            bad.components[0].descriptor.row_bytes *= 2;
            bad.components[0].chunks[0].bytes *= 2;
            bad.components[0].tail.as_mut().expect("tail").bytes *= 2;
        }
        payloads(&path, &bad);
        payloads(&path, &good);
        if failure == 1 {
            std::fs::remove_file(path.join("v2/private").join(disk_file_name(id(13))))
                .expect("remove");
        }
        for reverse in [false, true] {
            put(&path, if reverse { &bad } else { &good }, 100);
            put(&path, if reverse { &good } else { &bad }, 101);
            faults.manifest_bytes.store(0, Ordering::SeqCst);
            faults.payload_bytes.store(0, Ordering::SeqCst);
            {
                let store = DiskStore::open_with_faults(&ledger, &path, u64::MAX, faults.clone())
                    .expect("open");
                let stats = store.stats();
                assert_eq!(stats.dependency_references, 6);
                assert_eq!(stats.distinct_dependency_files, 5);
                assert_eq!(stats.dependency_stats, 5);
                assert_eq!(stats.rejected_manifests, 1);
                let entries = store.entries();
                assert_eq!(entries.len(), 1);
                assert_eq!(
                    encode_manifest(entries[0].manifest()).expect("encode"),
                    encode_manifest(&good).expect("encode")
                );
                assert_ne!(faults.manifest_bytes.load(Ordering::SeqCst), 0);
                assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
            }
            assert_eq!(ledger.snapshot().total_bytes, 0);
        }
    }
}

#[test]
fn managed_usage_requires_payload_metadata() {
    let ledger = ledger();
    let faults = IoFaults::new();
    let chunk = [1u8, 2, 3, 4, 0, 0, 0, 0];
    let tail = [5u8, 6, 0, 0];
    let mut state = [0u8; 16];
    state[..3].copy_from_slice(&[7, 8, 9]);
    let mut first = manifest();
    first.components[0].chunks[0].checksum = disk_checksum(&chunk, 0);
    first.components[0].tail.as_mut().expect("tail").checksum = disk_checksum(&tail, 0);
    first.components[1].private_state.as_mut().expect("state").checksum = disk_checksum(&state, 0);
    let initial = [
        DiskWriteBuffer { private_file: false, file: id(1), bytes: &chunk },
        DiskWriteBuffer { private_file: true, file: id(2), bytes: &tail },
        DiskWriteBuffer { private_file: true, file: id(3), bytes: &state },
    ];
    let encoded = |m: &DiskManifest| encode_manifest(m).expect("encode").len() as u64;
    let first_bytes = encoded(&first) + (chunk.len() + tail.len() + state.len()) as u64;
    {
        let (_dir, path) = temp();
        let mut next = first.clone();
        next.checkpoint = CheckpointId(8);
        next.components[0].tail.as_mut().expect("tail").file = id(12);
        next.components[1].private_state.as_mut().expect("state").file = id(13);
        let additional = [
            DiskWriteBuffer { private_file: true, file: id(12), bytes: &tail },
            DiskWriteBuffer { private_file: true, file: id(13), bytes: &state },
        ];
        // Exactly enough for both manifests and their distinct referenced
        // files. A manifest-only sum cannot account for unrelated orphan or
        // temporary storage.
        let budget = first_bytes + encoded(&next) + (tail.len() + state.len()) as u64;
        {
            let store = open(&ledger, &path, budget);
            store.publish(id(7), &first, &initial).expect("publish");
            assert_eq!(store.stats().managed_bytes, first_bytes);
        }
        const ORPHAN_BYTES: u64 = 64 << 10;
        const TEMPORARY_BYTES: u64 = 17;
        let orphan = path.join("v2/chunks").join(disk_file_name(id(90)));
        let temporary = path.join("v2/tmp").join(disk_file_name(id(91)));
        write(&orphan, &[]);
        resize(&orphan, ORPHAN_BYTES);
        write(&temporary, &[]);
        resize(&temporary, TEMPORARY_BYTES);
        faults.manifest_bytes.store(0, Ordering::SeqCst);
        faults.payload_bytes.store(0, Ordering::SeqCst);
        {
            let store =
                DiskStore::open_with_faults(&ledger, &path, budget, faults.clone()).expect("open");
            assert_eq!(store.entries().len(), 1);
            assert_eq!(store.stats().managed_bytes, first_bytes + ORPHAN_BYTES + TEMPORARY_BYTES);
            assert_eq!(store.stats().dependency_stats, 3);
            assert_eq!(faults.manifest_bytes.load(Ordering::SeqCst), encoded(&first));
            assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
            assert!(matches!(store.publish(id(8), &next, &additional), Err(Error::DiskExhausted)));
            assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
            assert_eq!(store.entries().len(), 1);
            assert!(store.open_snapshot(CheckpointId(8)).expect("open").is_none());
            store.reclaim_orphans().expect("reclaim");
            store.wait_for_reclamation().expect("reclaimed");
            assert!(!orphan.exists() && !temporary.exists());
            assert_eq!(store.stats().managed_bytes, first_bytes);
            store.publish(id(8), &next, &additional).expect("publish");
            assert_eq!(store.stats().managed_bytes, budget);
            assert_eq!(store.entries().len(), 2);
        }
        let reopened = open(&ledger, &path, budget);
        assert_eq!(reopened.stats().managed_bytes, budget);
        assert_eq!(reopened.entries().len(), 2);
        let snapshot = reopened.open_snapshot(next.checkpoint).expect("open").expect("snapshot");
        let read = |private_file: bool, payload: &DiskPayload, expected: &[u8]| {
            let mut staging = [0u8; 5];
            let mut copied = 0usize;
            let result = reopened
                .read_payload(
                    &snapshot,
                    private_file,
                    payload,
                    &mut staging,
                    &mut |offset, bytes| {
                        assert_eq!(offset as usize, copied);
                        assert_eq!(
                            bytes,
                            &expected[offset as usize..offset as usize + bytes.len()]
                        );
                        copied += bytes.len();
                        Ok(())
                    },
                    None,
                )
                .expect("read");
            assert_eq!(copied, expected.len());
            assert_eq!(result.bytes, expected.len() as u64);
        };
        read(false, &next.components[0].chunks[0], &chunk);
        read(true, &next.components[0].tail.expect("tail"), &tail);
        read(true, &next.components[1].private_state.expect("state"), &state);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    {
        let (_dir, path) = temp();
        open(&ledger, &path, u64::MAX).publish(id(7), &first, &initial).expect("publish");
        // No namespace change: neither a directory timestamp nor a sum of
        // manifest sizes attests the managed bytes of an existing payload.
        const GROWN_BYTES: u64 = 64 << 10;
        resize(&path.join("v2/chunks").join(disk_file_name(id(1))), GROWN_BYTES);
        faults.manifest_bytes.store(0, Ordering::SeqCst);
        faults.payload_bytes.store(0, Ordering::SeqCst);
        let recovered =
            DiskStore::open_with_faults(&ledger, &path, u64::MAX, faults.clone()).expect("open");
        assert_eq!(recovered.stats().managed_bytes, first_bytes - chunk.len() as u64 + GROWN_BYTES);
        assert_eq!(recovered.stats().dependency_stats, 3);
        assert_eq!(recovered.stats().rejected_manifests, 1);
        assert!(recovered.entries().is_empty());
        assert!(recovered.open_snapshot(first.checkpoint).expect("open").is_none());
        assert_eq!(faults.manifest_bytes.load(Ordering::SeqCst), encoded(&first));
        assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn root_symlinks() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let (_target, target) = temp();
    write(&target.join("file"), &[1, 2, 3, 4]);
    let link = path.join("alias");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");
    for suffix in ["", "/", "/.", "/./"] {
        let configured = PathBuf::from(format!("{}{suffix}", link.display()));
        assert!(DiskStore::open(&ledger, &configured, 0).is_err(), "suffix {suffix:?}");
        assert!(target.join("file").exists());
        assert!(!target.join("LOCK").exists());
    }
}

#[test]
fn parent_path_resolution() {
    let ledger = ledger();
    let (_base, base) = temp();
    let (_target, target) = temp();
    std::fs::create_dir(target.join("sub")).expect("mkdir");
    std::os::unix::fs::symlink(target.join("sub"), base.join("alias")).expect("symlink");
    {
        let _store = open(&ledger, &base.join("alias/.."), 0);
        assert!(target.join("LOCK").exists());
        assert!(!base.join("LOCK").exists());
    }
}

#[test]
fn metadata_admission() {
    let ledger = ledger();
    let (_dir, path) = temp();
    drop(open(&ledger, &path, u64::MAX));
    let m = manifest();
    payloads(&path, &m);
    put(&path, &m, 7);
    let (mut peak, retained);
    {
        let _store = open(&ledger, &path, u64::MAX);
        let snapshot = ledger.snapshot();
        peak = snapshot.peak_ram_bytes;
        retained = snapshot.ram_bytes;
        assert!(retained >= m.tokens.len() * std::mem::size_of::<Token>());
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    let exact = ResourceLedger::new(ResourceLimits::new(peak, peak, 0, 0));
    {
        let store = open(&exact, &path, u64::MAX);
        assert_eq!(store.entries().len(), 1);
    }
    assert_eq!(exact.snapshot().total_bytes, 0);
    // Discover the exact peak for this fixture rather than an earlier test.
    peak = exact.snapshot().peak_ram_bytes;
    let short_budget = ResourceLedger::new(ResourceLimits::new(peak - 1, peak - 1, 0, 0));
    assert!(DiskStore::open(&short_budget, &path, u64::MAX).is_err());
    assert_eq!(short_budget.snapshot().total_bytes, 0);
    for step in [LedgerStep::Reserve, LedgerStep::Convert] {
        let mut succeeded = false;
        for n in 0..32 {
            let faults = ResourceLedger::new(ResourceLimits::new(1 << 20, 1 << 20, 0, 0));
            faults.fail_after(step, n).expect("fault");
            match DiskStore::open(&faults, &path, u64::MAX) {
                Ok(store) => {
                    assert_eq!(store.entries().len(), 1);
                    succeeded = true;
                }
                Err(error) => assert!(error.is_alloc(), "{error}"),
            }
            assert_eq!(faults.snapshot().total_bytes, 0);
            // Failed constructors also relinquish ownership.
            drop(open(&ledger, &path, u64::MAX));
            if succeeded {
                break;
            }
        }
        assert!(succeeded);
    }
    // Structurally rejected entries retain no decoded-vector charge.
    resize(&path.join("v2/chunks").join(disk_file_name(id(1))), 7);
    {
        let rejected = open(&ledger, &path, u64::MAX);
        assert!(rejected.entries().is_empty());
        assert!(ledger.snapshot().ram_bytes < retained);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn budget_and_directories() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let (_unrelated, unrelated) = temp();
    drop(open(&ledger, &path, 1000));
    let m = manifest();
    payloads(&path, &m);
    put(&path, &m, 7);
    let size = encode_manifest(&m).expect("encode").len() as u64 + 28;
    assert_eq!(open(&ledger, &path, size).entries().len(), 1);
    {
        // A lowered budget still opens the directory. Nothing publishes until
        // retirement brings it back within the budget.
        let store = open(&ledger, &path, size - 1);
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.stats().managed_bytes, size);
        let mut next = m.clone();
        next.checkpoint = CheckpointId(8);
        next.tokens = vec![17, 18];
        next.components[0].position.valid_rows = 2;
        next.components[1].position.valid_rows = 2;
        let mut chunk = [0u8; 8];
        chunk[0] = 1;
        let mut state = [0u8; 16];
        state[0] = 2;
        next.components[0].chunks[0] = payload(id(11), 8, disk_checksum(&chunk, 0));
        next.components[0].tail = None;
        next.components[1].private_state = Some(payload(id(13), 16, disk_checksum(&state, 0)));
        let writes = [
            DiskWriteBuffer { private_file: false, file: id(11), bytes: &chunk },
            DiskWriteBuffer { private_file: true, file: id(13), bytes: &state },
        ];
        assert!(matches!(store.publish(id(18), &next, &writes), Err(Error::DiskExhausted)));
        assert!(store.retire(CheckpointId(7)).expect("retire"));
        assert_eq!(store.stats().managed_bytes, 0);
        store.publish(id(18), &next, &writes).expect("publish");
        assert_eq!(store.entries().len(), 1);
        assert!(store.stats().managed_bytes < size);
    }
    std::fs::remove_dir_all(path.join("v2/private")).expect("remove");
    std::os::unix::fs::symlink(&unrelated, path.join("v2/private")).expect("symlink");
    assert!(DiskStore::open(&ledger, &path, u64::MAX).is_err());
    assert!(std::fs::read_dir(&unrelated).expect("read").next().is_none());
}

#[test]
fn capacity_before_payload_reads() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let mut first = manifest();
    first.tokens.truncate(2);
    let rows = &mut first.components[0];
    rows.descriptor.row_bytes = 128 << 10;
    rows.position.valid_rows = 2;
    rows.tail = None;
    let mut chunk = vec![42u8; 256 << 10];
    let mut state = [0u8; 16];
    state[0] = 9;
    rows.chunks[0] = payload(id(1), chunk.len() as u64, disk_checksum(&chunk, 0));
    first.components[1].position.valid_rows = 2;
    first.components[1].private_state = Some(payload(id(3), 16, disk_checksum(&state, 0)));
    let capacity = encode_manifest(&first).expect("encode").len() as u64 + chunk.len() as u64 + 16;
    let mut next = first.clone();
    next.checkpoint = CheckpointId(8);
    // Streamed jobs resolve shared checksums from the store's attestation.
    next.components[0].chunks[0].checksum = 0;
    let state_payload = next.components[1].private_state.as_mut().expect("state");
    state_payload.file = id(13);
    state_payload.checksum = 0;
    let next_size = encode_manifest(&next).expect("encode").len() as u64;
    let copied = std::cell::Cell::new(0usize);
    let faults = IoFaults::new();
    let mut staging = [0u8; 4096];
    let publish_next =
        |store: &DiskStore, staging: &mut [u8], chunk: &[u8], next: &DiskManifest| {
            let mut sources = [
                DiskWriteSource {
                    private_file: false,
                    file: id(1),
                    bytes: chunk.len() as u64,
                    read: Box::new(|offset, destination: &mut [u8]| {
                        destination.copy_from_slice(
                            &chunk[offset as usize..offset as usize + destination.len()],
                        );
                        copied.set(copied.get() + destination.len());
                        Ok(())
                    }),
                    alignment: 1,
                },
                DiskWriteSource {
                    private_file: true,
                    file: id(13),
                    bytes: 16,
                    read: Box::new(|offset, destination: &mut [u8]| {
                        destination.copy_from_slice(
                            &state[offset as usize..offset as usize + destination.len()],
                        );
                        copied.set(copied.get() + destination.len());
                        Ok(())
                    }),
                    alignment: 1,
                },
            ];
            store.publish_stream(id(8), next, &mut sources, staging, None, None, &StopToken::none())
        };
    for limit in [capacity, capacity + next_size] {
        let store =
            DiskStore::open_with_faults(&ledger, &path, limit, faults.clone()).expect("open");
        if store.entries().is_empty() {
            let buffers = [
                DiskWriteBuffer { private_file: false, file: id(1), bytes: &chunk },
                DiskWriteBuffer { private_file: true, file: id(3), bytes: &state },
            ];
            store.publish(id(7), &first, &buffers).expect("publish");
        }
        faults.payload_bytes.store(0, Ordering::SeqCst);
        // Eviction can retry the same checkpoint several times. None of those
        // refusals reads shared files or copies new payloads.
        for _ in 0..3 {
            let result = publish_next(&store, &mut staging, &chunk, &next);
            assert!(matches!(result, Err(Error::DiskExhausted)), "{result:?}");
            assert_eq!(store.stats().managed_bytes, capacity);
        }
        assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(copied.get(), 0);
    }
    {
        // The whole payload would exceed this budget; its shared chunk
        // exists, so only the new manifest and private state need admission.
        let store =
            DiskStore::open_with_faults(&ledger, &path, capacity + next_size + 16, faults.clone())
                .expect("open");
        faults.payload_bytes.store(0, Ordering::SeqCst);
        publish_next(&store, &mut staging, &chunk, &next).expect("publish stream");
        assert!(store.open_snapshot(CheckpointId(7)).expect("open").is_some());
        assert!(store.open_snapshot(CheckpointId(8)).expect("open").is_some());
        assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), chunk.len() as u64);
        assert_eq!(copied.get(), 16);
    }
    {
        let store = open(&ledger, &path, 2 * capacity);
        // Admitting the write still verifies every reused byte, including
        // corruption in a file several checkpoints reference.
        chunk[0] ^= 1;
        write(&path.join("v2/chunks").join(disk_file_name(id(1))), &chunk);
        let mut corrupted = next.clone();
        corrupted.checkpoint = CheckpointId(9);
        let mut sources = [
            DiskWriteSource {
                private_file: false,
                file: id(1),
                bytes: chunk.len() as u64,
                read: Box::new(|_, _| Ok(())),
                alignment: 1,
            },
            DiskWriteSource {
                private_file: true,
                file: id(13),
                bytes: 16,
                read: Box::new(|_, _| Ok(())),
                alignment: 1,
            },
        ];
        let result = store.publish_stream(
            id(9),
            &corrupted,
            &mut sources,
            &mut staging,
            None,
            None,
            &StopToken::none(),
        );
        assert!(matches!(result, Err(Error::DiskDependency { .. })), "{result:?}");
        assert!(store.open_snapshot(CheckpointId(7)).expect("open").is_none());
        assert!(store.open_snapshot(CheckpointId(8)).expect("open").is_none());
    }
}

#[test]
fn verified_dependencies() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let faults = IoFaults::new();
    let store = DiskStore::open_with_faults(&ledger, &path, 1 << 30, faults.clone()).expect("open");
    let mut chunk = vec![42u8; 8];
    let mut shared = 1;
    let publish = |store: &DiskStore, checkpoint: u32, shared: u32, chunk: &[u8]| {
        let mut m = manifest();
        m.checkpoint = CheckpointId(u64::from(checkpoint));
        m.tokens.truncate(2);
        m.components[0].chunks[0] =
            payload(id(shared), chunk.len() as u64, disk_checksum(chunk, 0));
        m.components[0].tail = None;
        m.components[0].position.valid_rows = 2;
        m.components[1].position.valid_rows = 2;
        let mut state = [0u8; 16];
        state[0] = checkpoint as u8;
        m.components[1].private_state =
            Some(payload(id(checkpoint + 100), 16, disk_checksum(&state, 0)));
        let buffers = [
            DiskWriteBuffer { private_file: false, file: id(shared), bytes: chunk },
            DiskWriteBuffer { private_file: true, file: id(checkpoint + 100), bytes: &state },
        ];
        faults.payload_bytes.store(0, Ordering::SeqCst);
        let skip = usize::from(!store.entries().is_empty());
        store.publish(id(checkpoint), &m, &buffers[skip..])?;
        Ok::<_, Error>(faults.payload_bytes.load(Ordering::SeqCst))
    };
    let retire = |store: &DiskStore| {
        for checkpoint in [7, 8, 9] {
            let _ = store.retire(CheckpointId(checkpoint));
        }
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclaimed");
        assert!(store.entries().is_empty());
        ledger.snapshot().total_bytes
    };
    // Inherited chunks are read once after they were written, then their
    // unchanged identity is trusted by later publications.
    assert_eq!(publish(&store, 7, shared, &chunk).expect("publish"), 0);
    assert_eq!(publish(&store, 8, shared, &chunk).expect("publish"), chunk.len() as u64);
    assert_eq!(publish(&store, 9, shared, &chunk).expect("publish"), 0);
    let settled = retire(&store);
    // Removing a file releases its verification record.
    shared = 2;
    assert_eq!(publish(&store, 7, shared, &chunk).expect("publish"), 0);
    assert_eq!(publish(&store, 8, shared, &chunk).expect("publish"), chunk.len() as u64);
    // A rewritten file changes identity and is verified again.
    chunk[0] ^= 1;
    write(&path.join("v2/chunks").join(disk_file_name(id(shared))), &chunk);
    chunk[0] ^= 1;
    assert!(matches!(publish(&store, 9, shared, &chunk), Err(Error::DiskDependency { .. })));
    assert_eq!(retire(&store), settled);
}

/// A descendant inherits its ancestor's chunk id, so one payload file has
/// two owners. Retiring either owner must keep the file, and retiring the
/// last must remove it (Gufo #1472). A description records use history at
/// its entry's new position after a retirement moved it, and never for a
/// retired publication or a new one with the same ID (Gufo #1886).
#[test]
fn retire_keeps_inherited_payload() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let store = open(&ledger, &path, 1 << 30);
    let chunk = vec![42u8; 8];
    let publish = |checkpoint: u32, write_chunk: bool| {
        let mut m = manifest();
        m.checkpoint = CheckpointId(u64::from(checkpoint));
        m.tokens.resize(2, 0);
        m.components[0].chunks[0] = payload(id(20), chunk.len() as u64, disk_checksum(&chunk, 0));
        m.components[0].tail = None;
        m.components[0].position.valid_rows = 2;
        m.components[1].position.valid_rows = 2;
        let mut state = [0u8; 16];
        state[0] = checkpoint as u8;
        m.components[1].private_state =
            Some(payload(id(checkpoint + 100), 16, disk_checksum(&state, 0)));
        let buffers = [
            DiskWriteBuffer { private_file: false, file: id(20), bytes: &chunk },
            DiskWriteBuffer { private_file: true, file: id(checkpoint + 100), bytes: &state },
        ];
        let skip = usize::from(!write_chunk);
        store.publish(id(checkpoint), &m, &buffers[skip..]).expect("publish");
    };
    let chunk_path = path.join("v2/chunks").join(disk_file_name(id(20)));
    let private_path =
        |checkpoint: u32| path.join("v2/private").join(disk_file_name(id(checkpoint + 100)));
    let used = |last_used| DiskUseHistory { last_used, ..DiskUseHistory::default() };
    publish(7, true);
    publish(8, false);
    let seven = store.describe(CheckpointId(7)).expect("describe").expect("seven");
    let eight = store.describe(CheckpointId(8)).expect("describe").expect("eight");
    assert_eq!(store.try_retire(CheckpointId(7), 0).expect("retire"), DiskRetireResult::Retired);
    // Retirement shifted its position.
    assert!(eight.try_record_use(&used(42)));
    assert_eq!(store.use_history(CheckpointId(8)).last_used, 42);
    assert!(!seven.try_record_use(&used(43)));
    assert!(chunk_path.exists() && private_path(8).exists());
    assert!(!private_path(7).exists());
    assert_eq!(store.try_retire(CheckpointId(8), 0).expect("retire"), DiskRetireResult::Retired);
    assert!(!chunk_path.exists() && !private_path(8).exists());
    publish(7, true);
    // Same ID, new publication.
    assert!(!seven.try_record_use(&used(44)));
    assert_eq!(store.try_retire(CheckpointId(7), 0).expect("retire"), DiskRetireResult::Retired);
    store.check_claims_for_testing().expect("claims");
    assert_eq!(store.stats().managed_bytes, 0);
}

/// The first sweep after opening removes the orphans the startup listing
/// found and does not list the cache again; anything that may have changed
/// what is referenced sends it back to the full sweep
/// (`FirstSweepUsesTheOpenListing`, Gufo #1934).
#[test]
fn first_sweep_uses_the_open_listing() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let chunk = vec![0x33u8; 8];
    let mut private = [0u8; 16];
    private[0] = 7;
    let publish = |store: &DiskStore, checkpoint: u32| {
        let mut m = manifest();
        m.checkpoint = CheckpointId(u64::from(checkpoint));
        m.tokens.resize(2, 0);
        m.components[0].chunks[0] =
            payload(id(checkpoint + 1), chunk.len() as u64, disk_checksum(&chunk, 0));
        m.components[0].tail = None;
        m.components[0].position.valid_rows = 2;
        m.components[1].position.valid_rows = 2;
        m.components[1].private_state =
            Some(payload(id(checkpoint + 2), private.len() as u64, disk_checksum(&private, 0)));
        let buffers = [
            DiskWriteBuffer { private_file: false, file: id(checkpoint + 1), bytes: &chunk },
            DiskWriteBuffer { private_file: true, file: id(checkpoint + 2), bytes: &private },
        ];
        store.publish(id(checkpoint), &m, &buffers).expect("publish");
    };
    let file = |name: &str, n: u32| path.join("v2").join(name).join(disk_file_name(id(n)));
    let orphan = |name: &str, n: u32, bytes: usize| write(&file(name, n), &vec![b'x'; bytes]);
    let live_bytes = {
        let store = open(&ledger, &path, 1 << 30);
        publish(&store, 400);
        store.stats().managed_bytes
    };
    // One orphan per managed directory; the manifest does not decode.
    orphan("manifests", 500, 64);
    orphan("chunks", 501, 10);
    orphan("private", 502, 11);
    orphan("uses", 503, 12);
    orphan("tmp", 504, 13);
    let orphan_bytes = 64 + 10 + 11 + 12 + 13;
    let live_bytes = {
        let store = open(&ledger, &path, 1 << 30);
        assert_eq!(store.entries().len(), 1);
        assert_eq!(store.stats().rejected_manifests, 1);
        assert_eq!(store.stats().managed_bytes, live_bytes + orphan_bytes);
        // Not in the listing: only a sweep that lists the cache can see it.
        orphan("chunks", 505, 14);
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclamation");
        for (name, n) in
            [("manifests", 500), ("chunks", 501), ("private", 502), ("uses", 503), ("tmp", 504)]
        {
            assert!(!file(name, n).exists(), "{name} {n}");
        }
        assert!(file("chunks", 505).exists());
        assert!(
            file("manifests", 400).exists()
                && file("chunks", 401).exists()
                && file("private", 402).exists()
        );
        assert_eq!(store.stats().managed_bytes, live_bytes);
        // Recovery is complete: the rejected manifest no longer gates
        // writes.
        publish(&store, 410);
        let two = store.stats().managed_bytes;
        // Every later sweep lists the cache.
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclamation");
        assert!(!file("chunks", 505).exists());
        assert_eq!(store.stats().managed_bytes, two);
        assert_eq!(store.entries().len(), 2);
        two
    };
    // A retirement before the first sweep drops the listing: what it
    // retired is gone, and the sweep sees files the listing never did.
    orphan("chunks", 506, 15);
    {
        let store = open(&ledger, &path, 1 << 30);
        assert_eq!(store.stats().managed_bytes, live_bytes + 15);
        assert!(store.retire(CheckpointId(410)).expect("retire"));
        orphan("private", 507, 16);
        store.reclaim_orphans().expect("reclaim");
        store.wait_for_reclamation().expect("reclamation");
        assert!(!file("chunks", 506).exists() && !file("private", 507).exists());
        assert!(file("chunks", 401).exists() && !file("chunks", 411).exists());
        assert_eq!(store.entries().len(), 1);
        let _ = store.retire(CheckpointId(400));
        assert_eq!(store.stats().managed_bytes, 0);
    }
}

/// Checkpoint `checkpoint` over chunk 20 (`chunk`) and private state
/// `checkpoint + 100`: `state` with its first byte set to the checkpoint.
fn claimed(checkpoint: u32, chunk: &[u8], state: &mut [u8; 16]) -> DiskManifest {
    let mut m = manifest();
    m.checkpoint = CheckpointId(u64::from(checkpoint));
    m.tokens.resize(2, 0);
    m.components[0].chunks[0] = payload(id(20), chunk.len() as u64, disk_checksum(chunk, 0));
    m.components[0].tail = None;
    m.components[0].position.valid_rows = 2;
    m.components[1].position.valid_rows = 2;
    state[0] = checkpoint as u8;
    m.components[1].private_state =
        Some(payload(id(checkpoint + 100), state.len() as u64, disk_checksum(state, 0)));
    m
}

/// The claim index must agree with the tier across publication, retirement
/// and recovery: a shared chunk counts both owners, retiring one gives back
/// the private file and keeps the chunk, and a reopened store rebuilds the
/// same counts. The claims give their ledger bytes back (Gufo #1593).
#[test]
fn claim_index_tracks_owners() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let chunk = vec![42u8; 8];
    let mut state = [0u8; 16];
    let mut publish = |store: &DiskStore, checkpoint: u32| {
        let m = claimed(checkpoint, &chunk, &mut state);
        let buffers = [
            DiskWriteBuffer { private_file: false, file: id(20), bytes: &chunk },
            DiskWriteBuffer { private_file: true, file: id(checkpoint + 100), bytes: &state },
        ];
        let skip = usize::from(checkpoint == 8);
        store.publish(id(checkpoint), &m, &buffers[skip..]).expect("publish");
    };
    {
        let store = open(&ledger, &path, 1 << 30);
        publish(&store, 7);
        store.check_claims_for_testing().expect("claims");
        publish(&store, 8);
        store.check_claims_for_testing().expect("claims");
        assert_eq!(
            store.try_retire(CheckpointId(7), 0).expect("retire"),
            DiskRetireResult::Retired
        );
        store.check_claims_for_testing().expect("claims");
    }
    let reopened = open(&ledger, &path, 1 << 30);
    reopened.check_claims_for_testing().expect("claims");
    assert_eq!(reopened.try_retire(CheckpointId(8), 0).expect("retire"), DiskRetireResult::Retired);
    reopened.check_claims_for_testing().expect("claims");
    assert_eq!(reopened.stats().managed_bytes, 0);
    drop(reopened);
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

/// The rules keep their exact edges: a manifest that references one file
/// twice is refused (each reference claims its own row range, so the two
/// cannot agree on a geometry), and a private payload hit is an alias even
/// when its bytes match a chunk the manifest shares (Gufo #1593).
#[test]
fn claim_rules_reject_repeated_and_aliased_refs() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let chunk = vec![42u8; 8];
    let mut state = [0u8; 16];
    let empty_state = [0u8; 16];
    let store = open(&ledger, &path, 1 << 30);
    {
        let m = claimed(7, &chunk, &mut state);
        let buffers = [
            DiskWriteBuffer { private_file: false, file: id(20), bytes: &chunk },
            DiskWriteBuffer { private_file: true, file: id(107), bytes: &state },
        ];
        store.publish(id(700), &m, &buffers).expect("publish");
    }
    store.check_claims_for_testing().expect("claims");
    {
        let mut aliased = claimed(8, &chunk, &mut state);
        aliased.components[1].private_state = Some(aliased.components[0].chunks[0]);
        let buffers = [
            DiskWriteBuffer { private_file: false, file: id(20), bytes: &chunk },
            DiskWriteBuffer { private_file: true, file: id(108), bytes: &empty_state },
        ];
        assert!(matches!(
            store.publish(id(800), &aliased, &buffers),
            Err(Error::InvalidArgument(_))
        ));
        store.check_claims_for_testing().expect("claims");
    }
    {
        let mut doubled = claimed(8, &chunk, &mut state);
        let first = doubled.components[0].chunks[0];
        doubled.components[0].chunks.push(first);
        let buffers = [
            DiskWriteBuffer { private_file: false, file: id(20), bytes: &chunk },
            DiskWriteBuffer { private_file: true, file: id(108), bytes: &state },
        ];
        assert!(matches!(
            store.publish(id(800), &doubled, &buffers),
            Err(Error::InvalidArgument(_))
        ));
        store.check_claims_for_testing().expect("claims");
    }
    store.check_claims_for_testing().expect("claims");
    let chunk_path = path.join("v2/chunks").join(disk_file_name(id(20)));
    assert_eq!(store.try_retire(CheckpointId(7), 0).expect("retire"), DiskRetireResult::Retired);
    store.check_claims_for_testing().expect("claims");
    assert!(!chunk_path.exists());
    drop(store);
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

/// A window manifest lists the chunks from its window's first row, uses the
/// window format version and size, and shares chunk files with other
/// manifests at different list positions. Window 3 rows, chunks of 2.
fn windowed(rows: Rows, chunks: &[u32], tail: u32, checkpoint: u32) -> DiskManifest {
    let window = ComponentDescriptor {
        id: ComponentId(1),
        layout_version: 4,
        kind: ComponentKind::WindowRows,
        row_bytes: 4,
        rows_per_chunk: 2,
        state_bytes: 0,
        window_rows: 3,
    };
    DiskManifest {
        checkpoint: CheckpointId(u64::from(checkpoint)),
        lineage: LineageId(3),
        compatibility: [0x42; 32],
        tokens: vec![17; rows as usize],
        components: vec![
            component(
                window,
                rows,
                chunks.iter().map(|&c| payload(id(c), 8, 90 + u64::from(c))).collect(),
                (tail != 0).then(|| payload(id(tail), 4, 90 + u64::from(tail))),
                None,
            ),
            component(
                ComponentDescriptor::private(2, 5, 16),
                rows,
                vec![],
                None,
                Some(payload(id(100 + checkpoint), 16, 101)),
            ),
        ],
        ..DiskManifest::default()
    }
}

#[test]
fn window_format() {
    let ledger = ledger();
    let eight = windowed(8, &[1, 2], 0, 7); // Chunks [4, 6) and [6, 8).
    let encoded = encode_manifest(&eight).expect("encode");
    assert_eq!(u32::from(encoded[8]), DISK_WINDOW_FORMAT_VERSION);
    let decoded = decode_manifest(&encoded).expect("decode");
    assert_eq!(decoded.components[0].descriptor.window_rows, 3);
    assert_eq!(decoded.components[0].chunks, eight.components[0].chunks);
    assert_eq!(encode_manifest(&decoded).expect("encode"), encoded);
    for i in 0..encoded.len() {
        assert!(decode_manifest(&encoded[..i]).is_err());
    }
    // Window components need the window format version.
    let mut old = encoded.clone();
    old[8] = DISK_FORMAT_VERSION as u8;
    reseal(&mut old);
    assert!(decode_manifest(&old).is_err());
    // Chunks start at the window's first chunk, never at row 0.
    assert!(encode_manifest(&windowed(8, &[1], 0, 7)).is_err());
    assert!(encode_manifest(&windowed(8, &[9, 1, 2], 0, 7)).is_err());
    let mut unsized_window = eight.clone();
    unsized_window.components[0].descriptor.window_rows = 0;
    assert!(encode_manifest(&unsized_window).is_err());
    // Chunk [6, 8) is second in one manifest and first in the other.
    let (_dir, path) = temp();
    drop(open(&ledger, &path, u64::MAX));
    let nine = windowed(9, &[2], 3, 8); // Chunk [6, 8) and row 8.
    for m in [&eight, &nine] {
        payloads(&path, m);
    }
    put(&path, &eight, 7);
    put(&path, &nine, 8);
    let store = open(&ledger, &path, u64::MAX);
    assert_eq!(store.entries().len(), 2);
    assert_eq!(store.stats().rejected_manifests, 0);
}

/// Publication validates its candidate against stored checkpoints without
/// RAM-ledger headroom proportional to every reference on disk: the RAM
/// cache fills the same ledger, and a refusal there stopped all disk
/// publication once the tier had grown (#1030, #1121).
#[test]
fn validation_independent_of_stored_references() {
    let (_dir, path) = temp();
    let ledger = ledger();
    drop(open(&ledger, &path, u64::MAX));
    const STORED: u32 = 2;
    const ROWS: u32 = 16384;
    let byte = [0u8; 1];
    let checksum = disk_checksum(&byte, 0);
    let file = |manifest: u32, row: u32| {
        let mut file = id(row);
        file[2] = (manifest + 1) as u8;
        file
    };
    let rows = |manifest: u32, count: u32| DiskManifest {
        checkpoint: CheckpointId(100 + u64::from(manifest)),
        lineage: LineageId(3),
        compatibility: [0x42; 32],
        tokens: vec![17, 18, 19],
        components: vec![component(
            ComponentDescriptor::append(1, 4, 1, 1),
            u64::from(count),
            (0..count).map(|row| payload(file(manifest, row), 1, checksum)).collect(),
            None,
            None,
        )],
        ..DiskManifest::default()
    };
    for i in 0..STORED {
        let m = rows(i, ROWS);
        payloads(&path, &m);
        put(&path, &m, 1000 + i);
    }
    // Ample for one small checkpoint, far below a catalog of every stored
    // reference.
    const HEADROOM: usize = 1 << 20;
    let full = ResourceLedger::new(ResourceLimits::new(1 << 32, 1 << 32, 0, 0));
    {
        let store = open(&full, &path, u64::MAX);
        assert_eq!(store.entries().len(), STORED as usize);
        let used = full.snapshot().ram_bytes;
        // Stand-in for a RAM cache that occupies the rest of the budget.
        let _cache = full
            .reserve(ResourceCategory::Metadata, (1usize << 32) - used - HEADROOM)
            .expect("cache");
        let candidate = rows(STORED, 1);
        let buffers =
            [DiskWriteBuffer { private_file: false, file: file(STORED, 0), bytes: &byte }];
        store.publish(id(2000), &candidate, &buffers).expect("publish");
        assert!(store.open_snapshot(candidate.checkpoint).expect("open").is_some());
        // The candidate is still checked against every stored checkpoint.
        let mut conflict = rows(STORED + 1, 1);
        // Same bytes, so verification passes; another lineage cannot share.
        conflict.lineage = LineageId(4);
        conflict.components[0].chunks[0].file = file(0, 0);
        let result = store.publish(id(2001), &conflict, &[]);
        assert!(matches!(result, Err(Error::InvalidArgument(_))), "{result:?}");
        assert!(store.open_snapshot(conflict.checkpoint).expect("open").is_none());
        let mut duplicate = rows(STORED + 2, 1);
        duplicate.checkpoint = CheckpointId(100);
        duplicate.components[0].chunks[0].file = file(0, 0);
        let result = store.publish(id(2002), &duplicate, &[]);
        assert!(matches!(result, Err(Error::InvalidArgument(_))), "{result:?}");
    }
    assert_eq!(full.snapshot().total_bytes, 0);
}

/// The private state of [`token_manifest`] checkpoints.
const TOKEN_STATE: [u8; 16] = [5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// A checkpoint of `count` tokens whose only payload is its own private
/// state.
fn token_manifest(checkpoint: u64, count: usize) -> DiskManifest {
    DiskManifest {
        checkpoint: CheckpointId(checkpoint),
        lineage: LineageId(3),
        compatibility: [0x42; 32],
        tokens: (0..count as Token).map(|i| checkpoint as Token * 1000 + i).collect(),
        components: vec![component(
            ComponentDescriptor::private(2, 5, TOKEN_STATE.len()),
            count as Rows,
            vec![],
            None,
            Some(payload(
                id(100 + checkpoint as u32),
                TOKEN_STATE.len() as u64,
                disk_checksum(&TOKEN_STATE, 0),
            )),
        )],
        ..DiskManifest::default()
    }
}

/// Publishes through host buffers, or streamed with a checksum the store
/// computes and re-encodes into the final manifest.
fn publish_tokens(store: &DiskStore, m: &DiskManifest, stream: bool) {
    let file = m.components[0].private_state.expect("private state").file;
    let name = id(m.checkpoint.0 as u32);
    if !stream {
        let buffers = [DiskWriteBuffer { private_file: true, file, bytes: &TOKEN_STATE }];
        store.publish(name, m, &buffers).expect("publish");
        return;
    }
    let mut streamed = m.clone();
    if let Some(state) = streamed.components[0].private_state.as_mut() {
        state.checksum = 0;
    }
    let mut sources = [DiskWriteSource {
        private_file: true,
        file,
        bytes: TOKEN_STATE.len() as u64,
        read: Box::new(|offset, destination: &mut [u8]| {
            let offset = offset as usize;
            destination.copy_from_slice(&TOKEN_STATE[offset..offset + destination.len()]);
            Ok(())
        }),
        alignment: 1,
    }];
    let mut staging = [0u8; 4096];
    store
        .publish_stream(name, &streamed, &mut sources, &mut staging, None, None, &StopToken::none())
        .expect("publish");
}

fn manifest_file(root: &Path, checkpoint: u32) -> Vec<u8> {
    std::fs::read(root.join("v2/manifests").join(disk_file_name(id(checkpoint))))
        .unwrap_or_default()
}

fn open_separate(ledger: &ResourceLedger, path: &Path) -> DiskStore {
    DiskStore::open_with_token_storage(ledger, path, u64::MAX, DiskTokenStorage::Separate, None)
        .expect("open store")
}

/// Separate token storage changes what RAM holds, never what is written:
/// both modes write byte-identical manifests, buffered or streamed, and each
/// reads the other's directory (Gufo #1476).
#[test]
fn separate_token_storage_round_trip() {
    let ledger = ledger();
    let m = token_manifest(7, 300);
    let seven = CheckpointId(7);
    for stream in [false, true] {
        let (_manifest_dir, manifest_path) = temp();
        let (_separate_dir, separate_path) = temp();
        {
            let manifest_store = open(&ledger, &manifest_path, u64::MAX);
            let separate = open_separate(&ledger, &separate_path);
            publish_tokens(&manifest_store, &m, stream);
            publish_tokens(&separate, &m, stream);
            assert_eq!(separate.token_storage(), DiskTokenStorage::Separate);
            let entry = separate.entries().remove(0);
            assert!(entry.manifest().tokens.is_empty() && entry.token_count() == 300);
            assert_eq!(&separate.tokens(seven, 0)[..], &m.tokens[..]);
            let description = separate.describe(seven).expect("describe").expect("description");
            assert_eq!(&description.tokens()[..], &m.tokens[..]);
            let snapshot = separate.open_snapshot(seven).expect("open").expect("snapshot");
            assert!(snapshot.manifest().tokens.is_empty() && snapshot.token_count() == 300);
        }
        let bytes = manifest_file(&manifest_path, 7);
        assert!(!bytes.is_empty() && bytes == manifest_file(&separate_path, 7));
        assert_eq!(decode_manifest(&bytes).expect("decode").tokens, m.tokens);
        // Each directory reopens in the other mode.
        {
            let separate = open_separate(&ledger, &manifest_path);
            assert!(separate.entries()[0].manifest().tokens.is_empty());
            assert_eq!(separate.entries()[0].token_count(), 300);
            assert_eq!(&separate.tokens(seven, 0)[..], &m.tokens[..]);
            let manifest_store = open(&ledger, &separate_path, u64::MAX);
            assert_eq!(manifest_store.entries()[0].manifest().tokens, m.tokens);
            assert_eq!(manifest_store.entries()[0].token_count(), 300);
            assert_eq!(&manifest_store.tokens(seven, 0)[..], &m.tokens[..]);
        }
        // Recovery hands the tokens off and holds none of them.
        let mut handed = Vec::new();
        let mut epoch = 0;
        let recovered = DiskStore::open_with_token_storage(
            &ledger,
            &separate_path,
            u64::MAX,
            DiskTokenStorage::Separate,
            Some(&mut |entry: &DurableEntry, tokens: &[Token]| {
                handed = tokens.to_vec();
                epoch = entry.epoch();
                Ok(())
            }),
        )
        .expect("open store");
        assert!(handed == m.tokens && epoch == recovered.entries()[0].epoch());
        assert!(recovered.tokens(seven, 0).is_empty());
        assert_eq!(recovered.entries()[0].token_count(), 300);
        assert_eq!(
            recovered.owned_manifest_bytes().expect("owned"),
            manifest_storage(&m) - m.tokens.len() * std::mem::size_of::<Token>()
        );
    }
    let (_dir, path) = temp();
    let refused = DiskStore::open_with_token_storage(
        &ledger,
        &path,
        u64::MAX,
        DiskTokenStorage::Manifest,
        Some(&mut |_: &DurableEntry, _: &[Token]| Ok(())),
    );
    assert!(matches!(refused, Err(Error::InvalidArgument(_))), "{refused:?}");
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

/// Released tokens leave empty handles and keep their count; release is
/// idempotent, exact in its charge, and a no-op for a `Manifest` store.
#[test]
fn released_tokens_are_empty_not_dangling() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let m = token_manifest(7, 1000);
    let (seven, eight) = (CheckpointId(7), CheckpointId(8));
    let metadata = || ledger.snapshot().bytes[ResourceCategory::Metadata.index()];
    let token_bytes = 1000 * std::mem::size_of::<Token>();
    {
        let store = open_separate(&ledger, &path);
        publish_tokens(&store, &m, false);
        publish_tokens(&store, &token_manifest(8, 10), false);
        let description = store.describe(seven).expect("describe").expect("description");
        assert_eq!(
            store.owned_manifest_bytes().expect("owned"),
            manifest_storage(&m) + manifest_storage(&token_manifest(8, 10))
        );
        let before = metadata();
        store.release_tokens(seven);
        assert_eq!(metadata(), before - token_bytes);
        assert!(store.tokens(seven, 0).is_empty() && description.tokens().is_empty());
        assert!(description.token_count() == 1000 && store.entries()[0].token_count() == 1000);
        assert_eq!(
            store.open_snapshot(seven).expect("open").expect("snapshot").token_count(),
            1000
        );
        store.release_tokens(seven);
        assert_eq!(metadata(), before - token_bytes);
        assert_eq!(
            store.owned_manifest_bytes().expect("owned"),
            manifest_storage(&m) - token_bytes + manifest_storage(&token_manifest(8, 10))
        );
        // The other entry keeps its tokens; retirement drops them.
        assert_eq!(store.tokens(eight, 0).len(), 10);
        assert!(store.retire(eight).expect("retire") && store.tokens(eight, 0).is_empty());
        let retired = metadata();
        store.release_all_tokens();
        assert_eq!(metadata(), retired);
    }
    let store = open(&ledger, &path, u64::MAX);
    let before = metadata();
    store.release_tokens(seven);
    store.release_all_tokens();
    assert!(metadata() == before && store.tokens(seven, 0)[..] == m.tokens[..]);
    assert_eq!(store.entries()[0].manifest().tokens, m.tokens);
    drop(store);
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

/// A publication is in flight until durable: releasing every entry's
/// tokens meanwhile must not empty the manifest it still has to encode.
#[test]
fn in_flight_publication_keeps_its_tokens() {
    let ledger = ledger();
    let m = token_manifest(7, 200);
    let (_reference_dir, reference_path) = temp();
    let (_dir, path) = temp();
    {
        let reference = open(&ledger, &reference_path, u64::MAX);
        publish_tokens(&reference, &m, true);
    }
    let store = Arc::new(open_separate(&ledger, &path));
    let released = Arc::new(AtomicBool::new(false));
    {
        let (weak, released) = (Arc::downgrade(&store), released.clone());
        store.set_crash_hook(Box::new(move |step| {
            if step == DiskPublicationStep::DependenciesSynced
                && let Some(store) = weak.upgrade()
            {
                store.release_all_tokens();
                store.release_tokens(CheckpointId(7));
                released.store(true, Ordering::SeqCst);
            }
        }));
    }
    publish_tokens(&store, &m, true);
    store.set_crash_hook(Box::new(|_| {}));
    assert!(released.load(Ordering::SeqCst));
    assert_eq!(manifest_file(&path, 7), manifest_file(&reference_path, 7));
    assert_eq!(&store.tokens(CheckpointId(7), 0)[..], &m.tokens[..]);
}

#[test]
fn ledger_drains() {
    // Every handle a store hands out returns its charges.
    let ledger = ledger();
    let (_dir, path) = temp();
    let m = manifest();
    drop(open(&ledger, &path, u64::MAX));
    payloads(&path, &m);
    put(&path, &m, 7);
    {
        let store = open(&ledger, &path, u64::MAX);
        let description = store.describe(CheckpointId(7)).expect("describe").expect("entry");
        let pin = description.pin().expect("pin");
        assert!(pin.is_active());
        let snapshot = store.open_snapshot(CheckpointId(7)).expect("open").expect("entry");
        assert_eq!(snapshot.manifest().checkpoint, CheckpointId(7));
        drop(store);
        // A description outlives its store without keeping it open.
        assert!(!description.pin().expect("pin").is_active());
        drop(open(&ledger, &path, u64::MAX));
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn double_buffered_stream_write_and_empty_source_inheritance() {
    let ledger = ledger();
    let (_dir, path) = temp();
    let store = open(&ledger, &path, 4 << 20);
    // Three 64 KiB lanes and a short last piece.
    const CHUNK_BYTES: usize = (192 << 10) + 64;
    let payload: Vec<u8> = (0..CHUNK_BYTES).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    let expected_crc = disk_checksum(&payload, 0);
    let mut parent = DiskManifest {
        checkpoint: CheckpointId(10),
        lineage: LineageId(1),
        tokens: vec![1, 2, 3, 4],
        components: vec![component(
            ComponentDescriptor::append(1, 4, CHUNK_BYTES / 4, 4),
            4,
            vec![DiskPayload { file: id(100), bytes: CHUNK_BYTES as u64, checksum: 0 }],
            None,
            None,
        )],
        ..DiskManifest::default()
    };
    parent.compatibility[0] = 1;
    let mut staging = vec![0u8; 128 << 10];
    let mut sources = [DiskWriteSource {
        private_file: false,
        file: id(100),
        bytes: CHUNK_BYTES as u64,
        read: Box::new(|offset, destination: &mut [u8]| {
            let offset = offset as usize;
            destination.copy_from_slice(&payload[offset..offset + destination.len()]);
            Ok(())
        }),
        alignment: 16,
    }];
    // The lease is held across both lanes and released only after the helper
    // has written them, as often as it is taken.
    let acquired = AtomicUsize::new(0);
    let released = AtomicUsize::new(0);
    let held = AtomicBool::new(false);
    let temporary = path.join("v2/tmp").join(disk_file_name(id(100)));
    let acquire = || {
        assert!(!held.swap(true, Ordering::SeqCst));
        acquired.fetch_add(1, Ordering::SeqCst);
        Ok(())
    };
    let release = || {
        assert!(held.swap(false, Ordering::SeqCst));
        let released = released.fetch_add(1, Ordering::SeqCst) + 1;
        // Both lanes are on file by then.
        let size = std::fs::metadata(&temporary).expect("temporary payload").len();
        assert_eq!(size, if released == 1 { 128 << 10 } else { CHUNK_BYTES as u64 });
    };
    let access = DiskStagingAccess { acquire: &acquire, release: &release };
    let mut stats = DiskPublicationStats::default();
    store
        .publish_stream(
            id(10),
            &parent,
            &mut sources,
            &mut staging,
            Some(&mut stats),
            Some(&access),
            &StopToken::none(),
        )
        .expect("publish");
    assert!(!held.load(Ordering::SeqCst));
    assert_eq!(acquired.load(Ordering::SeqCst), 2);
    assert_eq!(released.load(Ordering::SeqCst), 2);
    let parent_description =
        store.describe(CheckpointId(10)).expect("describe").expect("description");
    assert_eq!(parent_description.manifest().components[0].chunks[0].checksum, expected_crc);
    let written = std::fs::read(path.join("v2/chunks").join(disk_file_name(id(100))))
        .expect("published chunk");
    assert_eq!(written, payload);
    // A streamed continuation that inherits all chunks with checksum 0 and
    // adds no new sources must still resolve inherited checksums and publish
    // cleanly.
    let mut child = parent.clone();
    child.checkpoint = CheckpointId(11);
    store
        .publish_stream(id(11), &child, &mut [], &mut staging, None, None, &StopToken::none())
        .expect("publish");
    let child_description =
        store.describe(CheckpointId(11)).expect("describe").expect("description");
    assert_eq!(child_description.manifest().components[0].chunks[0].checksum, expected_crc);
    drop(parent_description);
    drop(child_description);
    drop(store);
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

/// File id keys order ids exactly as their sixteen bytes do, and the id
/// hash tells sequential counters apart (Gufo #1551's `DiskFileIdKey` and
/// `DiskFileHash` contracts; Gufo has no test of its own).
#[test]
fn file_id_keys_order_as_bytes() {
    let mut ids: Vec<DiskFileId> = vec![[0; 16], [255; 16]];
    for at in [0usize, 7, 8, 15] {
        for value in [1u8, 127, 128, 255] {
            let mut id = [0u8; 16];
            id[at] = value;
            ids.push(id);
            let mut high = [255u8; 16];
            high[at] = value - 1;
            ids.push(high);
        }
    }
    for a in &ids {
        for b in &ids {
            assert_eq!(disk_file_key(a).cmp(&disk_file_key(b)), a.cmp(b), "{a:?} {b:?}");
        }
    }
    let hashes: std::collections::BTreeSet<u64> = (1..=4096u32)
        .flat_map(|n| {
            [id(n), {
                let mut high = DiskFileId::default();
                high[8..12].copy_from_slice(&n.to_be_bytes());
                high
            }]
        })
        .map(|id| disk_file_hash(&id))
        .collect();
    assert_eq!(hashes.len(), 2 * 4096);
}
