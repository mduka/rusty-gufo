//! The disk tier (`src/cache/disk.{hpp,cpp}`, `disk_catalog.{hpp,cpp}`):
//! manifests, shared chunk files and private files in Gufo v0.34.0's
//! component format, byte-compatible with C++.

pub mod catalog;
pub mod format;
mod io;
pub mod store;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::checkpoint::{CheckpointId, CheckpointPurpose, LineageId};
use crate::identity::Identity;
use crate::ledger::ResourceCharge;
use crate::types::{ComponentDescriptor, ComponentPosition, Token};

pub use catalog::{DiskCatalog, DiskEviction};
pub use format::{decode_manifest, disk_checksum, disk_file_name, encode_manifest};
pub use store::DiskStore;

pub const DISK_FORMAT_VERSION: u32 = 2;
/// Written only by manifests with window components, which also encode the
/// window size; version 2 manifests remain readable.
pub const DISK_WINDOW_FORMAT_VERSION: u32 = 3;
pub const MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// A payload or manifest file name: 16 bytes, written in hex.
pub type DiskFileId = [u8; 16];

/// SHA-256 of the adapter's canonical compatibility identity, supplied by
/// the caller. Display names never take part in the persistent key.
pub type CompatibilityDigest = [u8; 32];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DiskPayload {
    pub file: DiskFileId,
    pub bytes: u64,
    pub checksum: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiskComponent {
    pub descriptor: ComponentDescriptor,
    pub position: ComponentPosition,
    pub chunks: Vec<DiskPayload>,
    pub tail: Option<DiskPayload>,
    pub private_state: Option<DiskPayload>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiskManifest {
    pub checkpoint: CheckpointId,
    pub lineage: LineageId,
    pub compatibility: CompatibilityDigest,
    pub input: Identity,
    pub tokens: Vec<Token>,
    pub components: Vec<DiskComponent>,
    pub purpose: CheckpointPurpose,
    pub rank: u32,
}

/// The logical availability of one publication, shared by its descriptions:
/// quarantine survives physical retirement.
#[derive(Debug, Default)]
pub(crate) struct DiskAvailability {
    pub(crate) _metadata: ResourceCharge,
    pub(crate) quarantined: AtomicBool,
}

impl DiskAvailability {
    pub(crate) fn quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskStartupStats {
    pub manifest_bytes_read: u64,
    /// Actual dependency `stat` calls; the directory scans stat every file
    /// independently.
    pub dependency_stats: u64,
    pub rejected_manifests: u64,
    pub managed_bytes: u64,
    /// Decoded references versus distinct (namespace, file ID) observations
    /// during recovery.
    pub dependency_references: u64,
    pub distinct_dependency_files: u64,
}

/// Advisory use history of one checkpoint (`v2/uses`): its last use, the
/// admitted unique bytes at that use and, once reused, the admitted bytes at
/// the reuse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskUseHistory {
    pub last_used: u64,
    pub admitted_bytes: u64,
    pub reused_at: Option<u64>,
}

/// Host-buffer publication: the caller keeps the immutable buffers admitted
/// until `publish` returns. Full chunks already referenced by a checkpoint
/// can be omitted.
#[derive(Debug, Clone, Copy)]
pub struct DiskWriteBuffer<'a> {
    pub private_file: bool,
    pub file: DiskFileId,
    pub bytes: &'a [u8],
}

/// Fills `destination` with the source's bytes from `offset`.
pub type SourceRead<'a> = Box<dyn FnMut(u64, &mut [u8]) -> crate::Result<()> + 'a>;

/// Produces exactly one requested piece (`offset`, destination), settling
/// device work before returning. New payload checksums may be zero in the
/// manifest; they are computed during the write.
pub struct DiskWriteSource<'a> {
    pub private_file: bool,
    pub file: DiskFileId,
    pub bytes: u64,
    pub read: SourceRead<'a>,
    pub alignment: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskReadStats {
    pub bytes: u64,
    pub filesystem_ns: u64,
    pub checksum_ns: u64,
    pub verification_cached: bool,
}

/// Optional piece lease: `acquire` runs before touching staging; `release`
/// runs on every exit, including acquire or read failure. Neither runs under
/// index locks.
pub struct DiskStagingAccess<'a> {
    pub acquire: &'a (dyn Fn() -> crate::Result<()> + Sync),
    pub release: &'a (dyn Fn() + Sync),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DiskPublicationStats {
    pub fsync_calls: u64,
    pub fsync_ns: u64,
    pub filesystem_ns: u64,
    pub checksum_ns: u64,
    pub metadata_lock_ns: u64,
    pub io_lock_ns: u64,
}

/// A checkpoint's dependency pin, retained while the store is alive; it
/// blocks retirement until every copy is released.
#[derive(Debug, Clone, Default)]
pub struct DiskReadPin {
    pub(crate) token: Option<Arc<ResourceCharge>>,
    pub(crate) epoch: u64,
}

impl DiskReadPin {
    pub fn is_active(&self) -> bool {
        self.token.is_some()
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskRetireResult {
    Retired,
    Missing,
    Pinned,
    Busy,
}

#[cfg(feature = "testing")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskPublicationStep {
    PayloadWritten,
    PayloadSynced,
    PayloadRenamed,
    TemporaryDirectorySynced,
    ChunkDirectorySynced,
    DependenciesSynced,
    ManifestWritten,
    ManifestSynced,
    ManifestRenamed,
    ManifestDirectorySynced,
    FinalTemporaryDirectorySynced,
    Indexed,
}

#[cfg(feature = "testing")]
pub use io::IoFaults;
pub use store::{DiskDescription, DiskSnapshot, DurableEntry};
