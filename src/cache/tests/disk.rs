//! Port of `tests/cache/disk_test.cpp`: the manifest format, checksums,
//! directory ownership, startup discovery and the metadata index.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use gufo_cache::disk::{
    DISK_FORMAT_VERSION, DISK_WINDOW_FORMAT_VERSION, DiskComponent, DiskFileId, DiskManifest,
    DiskPayload, DiskStore, DiskWriteBuffer, DiskWriteSource, IoFaults, MAX_MANIFEST_BYTES,
    decode_manifest, disk_checksum, disk_file_name, encode_manifest,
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
    DiskPayload {
        file,
        bytes,
        checksum,
    }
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
        position: ComponentPosition {
            id: descriptor.id,
            valid_rows: rows,
        },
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

fn write(path: &Path, bytes: &[u8]) {
    std::fs::write(path, bytes).expect("write");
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
    let dir = tempfile::Builder::new()
        .prefix("gufo-disk-test-")
        .tempdir()
        .expect("tempdir");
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
    assert_eq!(
        disk_checksum(&check[4..], disk_checksum(&check[..4], 0)),
        disk_checksum(check, 0)
    );
    let mut m = manifest();
    let encoded = encode_manifest(&m).expect("encode");
    let decoded = decode_manifest(&encoded).expect("decode");
    assert_eq!(decoded.tokens, m.tokens);
    assert_eq!(decoded.input, m.input);
    assert_eq!(decoded.compatibility, m.compatibility);
    assert_eq!(decoded.lineage, m.lineage);
    assert_eq!(decoded.components[0].chunks, m.components[0].chunks);
    assert_eq!(
        decoded.components[1].private_state,
        m.components[1].private_state
    );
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
                crc = (crc << 1)
                    ^ if crc >> 63 != 0 {
                        0x42f0_e1eb_a9ea_3693
                    } else {
                        0
                    };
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
        DiskWriteBuffer {
            private_file: false,
            file: id(1),
            bytes: &chunk,
        },
        DiskWriteBuffer {
            private_file: true,
            file: id(2),
            bytes: &tail,
        },
        DiskWriteBuffer {
            private_file: true,
            file: id(3),
            bytes: &state,
        },
    ];
    disk.publish(id(7), &manifest, &writes).expect("publish");
    let snapshot = disk
        .open_snapshot(CheckpointId(7))
        .expect("open")
        .expect("snapshot");
    let state_payload = snapshot.manifest().components[1]
        .private_state
        .expect("state");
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
                assert_eq!(
                    bytes,
                    &state[offset as usize..offset as usize + bytes.len()]
                );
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
    disk.prefetch_payload(&snapshot, true, &state_payload, state_payload.bytes)
        .expect("prefetch");
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut corrupt = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path.join("v2/private").join(disk_file_name(id(3))))
            .expect("open payload");
        corrupt.seek(SeekFrom::Start(513)).expect("seek");
        corrupt.write_all(&[0xff]).expect("corrupt");
    }
    let result = disk.read_payload(
        &snapshot,
        true,
        &state_payload,
        &mut staging,
        &mut |_, _| Ok(()),
        None,
    );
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
    drop(open(&ledger, &path, u64::MAX));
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
        assert_eq!(store.stats().dependency_stats, 3);
        assert_eq!(faults.manifest_bytes.load(Ordering::SeqCst), encoded_size);
        assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(store.stats().managed_bytes, encoded_size + 28);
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
    assert_eq!(
        faults.manifest_bytes.load(Ordering::SeqCst),
        encoded_size * 2
    );
    assert_eq!(faults.payload_bytes.load(Ordering::SeqCst), 0);
    resize(&path.join("v2/chunks").join(disk_file_name(id(1))), 7);
    {
        let store = open(&ledger, &path, u64::MAX);
        assert!(store.entries().is_empty());
        assert_eq!(store.stats().rejected_manifests, 1);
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
    write(
        &path.join("v2/manifests").join(disk_file_name(id(8))),
        &corrupt,
    );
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
        assert!(
            DiskStore::open(&ledger, &configured, 0).is_err(),
            "suffix {suffix:?}"
        );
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
            DiskWriteBuffer {
                private_file: false,
                file: id(11),
                bytes: &chunk,
            },
            DiskWriteBuffer {
                private_file: true,
                file: id(13),
                bytes: &state,
            },
        ];
        assert!(matches!(
            store.publish(id(18), &next, &writes),
            Err(Error::DiskExhausted)
        ));
        assert!(store.retire(CheckpointId(7)).expect("retire"));
        assert_eq!(store.stats().managed_bytes, 0);
        store.publish(id(18), &next, &writes).expect("publish");
        assert_eq!(store.entries().len(), 1);
        assert!(store.stats().managed_bytes < size);
    }
    std::fs::remove_dir_all(path.join("v2/private")).expect("remove");
    std::os::unix::fs::symlink(&unrelated, path.join("v2/private")).expect("symlink");
    assert!(DiskStore::open(&ledger, &path, u64::MAX).is_err());
    assert!(
        std::fs::read_dir(&unrelated)
            .expect("read")
            .next()
            .is_none()
    );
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
            store.publish_stream(
                id(8),
                next,
                &mut sources,
                staging,
                None,
                None,
                &StopToken::none(),
            )
        };
    for limit in [capacity, capacity + next_size] {
        let store =
            DiskStore::open_with_faults(&ledger, &path, limit, faults.clone()).expect("open");
        if store.entries().is_empty() {
            let buffers = [
                DiskWriteBuffer {
                    private_file: false,
                    file: id(1),
                    bytes: &chunk,
                },
                DiskWriteBuffer {
                    private_file: true,
                    file: id(3),
                    bytes: &state,
                },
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
        assert!(
            store
                .open_snapshot(CheckpointId(7))
                .expect("open")
                .is_some()
        );
        assert!(
            store
                .open_snapshot(CheckpointId(8))
                .expect("open")
                .is_some()
        );
        assert_eq!(
            faults.payload_bytes.load(Ordering::SeqCst),
            chunk.len() as u64
        );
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
        assert!(
            matches!(result, Err(Error::DiskDependency { .. })),
            "{result:?}"
        );
        assert!(
            store
                .open_snapshot(CheckpointId(7))
                .expect("open")
                .is_none()
        );
        assert!(
            store
                .open_snapshot(CheckpointId(8))
                .expect("open")
                .is_none()
        );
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
            DiskWriteBuffer {
                private_file: false,
                file: id(shared),
                bytes: chunk,
            },
            DiskWriteBuffer {
                private_file: true,
                file: id(checkpoint + 100),
                bytes: &state,
            },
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
    assert_eq!(
        publish(&store, 8, shared, &chunk).expect("publish"),
        chunk.len() as u64
    );
    assert_eq!(publish(&store, 9, shared, &chunk).expect("publish"), 0);
    let settled = retire(&store);
    // Removing a file releases its verification record.
    shared = 2;
    assert_eq!(publish(&store, 7, shared, &chunk).expect("publish"), 0);
    assert_eq!(
        publish(&store, 8, shared, &chunk).expect("publish"),
        chunk.len() as u64
    );
    // A rewritten file changes identity and is verified again.
    chunk[0] ^= 1;
    write(
        &path.join("v2/chunks").join(disk_file_name(id(shared))),
        &chunk,
    );
    chunk[0] ^= 1;
    assert!(matches!(
        publish(&store, 9, shared, &chunk),
        Err(Error::DiskDependency { .. })
    ));
    assert_eq!(retire(&store), settled);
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
                chunks
                    .iter()
                    .map(|&c| payload(id(c), 8, 90 + u64::from(c)))
                    .collect(),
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
            (0..count)
                .map(|row| payload(file(manifest, row), 1, checksum))
                .collect(),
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
        let buffers = [DiskWriteBuffer {
            private_file: false,
            file: file(STORED, 0),
            bytes: &byte,
        }];
        store
            .publish(id(2000), &candidate, &buffers)
            .expect("publish");
        assert!(
            store
                .open_snapshot(candidate.checkpoint)
                .expect("open")
                .is_some()
        );
        // The candidate is still checked against every stored checkpoint.
        let mut conflict = rows(STORED + 1, 1);
        // Same bytes, so verification passes; another lineage cannot share.
        conflict.lineage = LineageId(4);
        conflict.components[0].chunks[0].file = file(0, 0);
        let result = store.publish(id(2001), &conflict, &[]);
        assert!(
            matches!(result, Err(Error::InvalidArgument(_))),
            "{result:?}"
        );
        assert!(
            store
                .open_snapshot(conflict.checkpoint)
                .expect("open")
                .is_none()
        );
        let mut duplicate = rows(STORED + 2, 1);
        duplicate.checkpoint = CheckpointId(100);
        duplicate.components[0].chunks[0].file = file(0, 0);
        let result = store.publish(id(2002), &duplicate, &[]);
        assert!(
            matches!(result, Err(Error::InvalidArgument(_))),
            "{result:?}"
        );
    }
    assert_eq!(full.snapshot().total_bytes, 0);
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
        let description = store
            .describe(CheckpointId(7))
            .expect("describe")
            .expect("entry");
        let pin = description.pin().expect("pin");
        assert!(pin.is_active());
        let snapshot = store
            .open_snapshot(CheckpointId(7))
            .expect("open")
            .expect("entry");
        assert_eq!(snapshot.manifest().checkpoint, CheckpointId(7));
        drop(store);
        // A description outlives its store without keeping it open.
        assert!(!description.pin().expect("pin").is_active());
        drop(open(&ledger, &path, u64::MAX));
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}
