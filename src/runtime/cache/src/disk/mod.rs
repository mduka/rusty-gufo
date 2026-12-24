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
use crate::memory::Region;
use crate::types::{ComponentDescriptor, ComponentPosition, Token};

#[cfg(feature = "testing")]
pub use catalog::DiskCatalogRankForTesting;
pub use catalog::{
    DiskCatalog, DiskCatalogTokens, DiskEviction, DiskEvictionVisitor, DiskWallClock,
    disk_metadata_allowance,
};
pub use format::{decode_manifest, disk_checksum, disk_file_name, encode_manifest};
pub use store::DiskStore;

pub const DISK_FORMAT_VERSION: u32 = 2;
/// Written only by manifests with window components, which also encode the
/// window size; version 2 manifests remain readable.
pub const DISK_WINDOW_FORMAT_VERSION: u32 = 3;
pub const MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// A payload or manifest file name: 16 bytes, written in hex.
pub type DiskFileId = [u8; 16];

/// The hash for any container keyed by a file id: the catalog's reverse
/// index and the sets the maintenance sweeps build (`DiskFileHash`, Gufo
/// #1551). Ids are digests or counters, so the two words are finalised
/// rather than merely combined: a family of sequential counters must not
/// land in neighbouring buckets. Ordering is a separate question, so this
/// reads the words as they are stored.
pub fn disk_file_hash(id: &DiskFileId) -> u64 {
    let mut words = [[0u8; 8]; 2];
    words[0].copy_from_slice(&id[..8]);
    words[1].copy_from_slice(&id[8..]);
    finalise(u64::from_ne_bytes(words[0]))
        ^ finalise(u64::from_ne_bytes(words[1]).wrapping_add(HASH_GOLDEN))
}

const HASH_GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// The finaliser [`disk_file_hash`] applies to each word.
fn finalise(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The hash of an in-memory payload key, its kind and its id's
/// [`DiskFileIdKey`] (`KeyHash`, Gufo #1593): the key's two words go
/// straight through [`disk_file_hash`]'s finaliser, and the private flag
/// keeps a private payload and a chunk of the same id apart.
pub(crate) fn payload_key_hash(private_file: bool, key: &DiskFileIdKey) -> u64 {
    finalise(key.high)
        ^ finalise(key.low.wrapping_add(HASH_GOLDEN))
        ^ if private_file { HASH_GOLDEN } else { 0 }
}

/// Passes the one `u64` a key's `Hash` writes, already finalised, through
/// as its hash: hash maps keyed by payloads look up by exact key only, and
/// need no second mixing.
#[derive(Default)]
pub(crate) struct WordHasher(u64);

impl std::hash::Hasher for WordHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        // Only `write_u64` is used; fold anything else in.
        for &byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// The two 64-bit words of a file id, each read big-endian
/// (`DiskFileIdKey`, Gufo #1551): comparing keys orders ids exactly as their
/// sixteen bytes do, so ordered maps keyed by them compare two words instead
/// of the bytes. Used only in memory: the id itself stays what the manifest
/// codec carries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DiskFileIdKey {
    pub high: u64,
    pub low: u64,
}

/// The key of `id` (`DiskFileKey`).
pub fn disk_file_key(id: &DiskFileId) -> DiskFileIdKey {
    let mut words = [[0u8; 8]; 2];
    words[0].copy_from_slice(&id[..8]);
    words[1].copy_from_slice(&id[8..]);
    DiskFileIdKey { high: u64::from_be_bytes(words[0]), low: u64::from_be_bytes(words[1]) }
}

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

/// Where a store keeps the tokens of the checkpoints it decodes (Gufo
/// #1476). `Manifest` keeps them in `manifest().tokens` for the entry's
/// lifetime. `Separate` keeps every entry's, description's and snapshot's
/// `manifest().tokens` empty from the start: the tokens are held beside the
/// manifest, charged to the ledger separately, until
/// [`DiskStore::release_tokens`], or are handed to the recovery sink at
/// startup and never held. `token_count()` reports them in both modes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DiskTokenStorage {
    #[default]
    Manifest,
    Separate,
}

/// Receives each recovered entry's tokens once while a `Separate` store
/// opens, right after its manifest is decoded; the store holds none of these
/// tokens afterwards. Entries that recovery rejects later are passed too:
/// keep only what [`DiskStore::entries`] lists. An error fails the opening.
pub type DiskRecoveredTokens<'a> = dyn FnMut(&DurableEntry, &[Token]) -> crate::Result<()> + 'a;

/// Tokens a `Separate` store holds beside one manifest, with their charge:
/// the vector frees before the charge.
#[derive(Debug)]
pub(crate) struct HeldTokens {
    pub(crate) tokens: Vec<Token>,
    pub(crate) _metadata: ResourceCharge,
}

#[derive(Debug, Clone, Default)]
enum TokenSource {
    #[default]
    Empty,
    Manifest(Arc<DiskManifest>),
    Held(Arc<HeldTokens>),
}

/// A durable publication's tokens from [`DiskStore::tokens`]: its
/// manifest's under `Manifest`, the held ones under `Separate`, empty when
/// missing, retired, in flight or released. Where Gufo returns a span valid
/// until the release, the handle keeps the tokens and their charge alive
/// while it is held; a later `tokens` call after the release reads empty.
#[derive(Debug, Clone, Default)]
pub struct DiskTokens(TokenSource);

impl DiskTokens {
    pub(crate) fn of_manifest(manifest: Arc<DiskManifest>) -> Self {
        Self(TokenSource::Manifest(manifest))
    }

    pub(crate) fn held(held: Arc<HeldTokens>) -> Self {
        Self(TokenSource::Held(held))
    }
}

impl std::ops::Deref for DiskTokens {
    type Target = [Token];

    fn deref(&self) -> &[Token] {
        match &self.0 {
            TokenSource::Empty => &[],
            TokenSource::Manifest(manifest) => &manifest.tokens,
            TokenSource::Held(held) => &held.tokens,
        }
    }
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
    /// The dependency observations taken, one per distinct file, all read
    /// from the one directory listing at open (Gufo #1934).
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
    /// Wall-clock time of the last store or restore, in seconds since the
    /// Unix epoch; 0 when unknown (Gufo #2061).
    pub used_at_seconds: i64,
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

/// Fills `destination`, a piece of the publication's staging, with the
/// source's bytes from `offset`.
pub type SourceRead<'a> = Box<dyn FnMut(u64, &Region) -> crate::Result<()> + 'a>;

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
