//! The prompt-cache partitions of text adapter selections (Gufo #1536,
//! `src/serving/text/selection_partitions.{hpp,cpp}`).
//!
//! A selection ([`RequestLora::selection`](crate::text_lora::RequestLora::selection))
//! caches under its own compatibility digest: the first half of the model's,
//! then half a hash of the model's digest and the selection. Its
//! compatibility identity is the model's followed by that digest. So the
//! prefix index, retention and the disk catalog keep its entries apart from
//! stock and from other selections, memory and sessions stay shared, as
//! between conversations, and a recovered record's digest names its
//! partition. Stock keeps the model's identity and digest and needs no
//! [`SelectionPartitions`]. Caller serialized.

use std::sync::Arc;

use gufo_cache::disk::CompatibilityDigest;
use gufo_cache::prefix_index::PrefixIndex;
use gufo_cache::{ComponentDescriptor, Identity, ResourceCategory, ResourceCharge, ResourceLedger};
use sha2::{Digest, Sha256};

type CacheResult<T> = gufo_cache::Result<T>;

/// Half a compatibility digest (`kHalf`).
const HALF: usize = std::mem::size_of::<CompatibilityDigest>() / 2;

/// One selection's tree (`SelectionPartitions::Partition`): its
/// compatibility identity and digest, charged as metadata.
pub struct Partition {
    pub identity: Identity,
    pub digest: CompatibilityDigest,
    _metadata: ResourceCharge,
}

/// The registered selections' partitions (`SelectionPartitions`). A
/// partition stays while something holds it (a session or lease that ran
/// the selection) or its tree holds records.
pub struct SelectionPartitions {
    _metadata: ResourceCharge,
    registered: Vec<Arc<Partition>>,
}

impl SelectionPartitions {
    /// An empty registry, charged to `ledger`.
    pub fn new(ledger: &ResourceLedger) -> CacheResult<Self> {
        let metadata =
            ledger.reserve(ResourceCategory::Metadata, std::mem::size_of::<Self>())?.convert()?;
        Ok(Self { _metadata: metadata, registered: Vec::new() })
    }

    /// A selection's digest; the model's for stock, an empty selection
    /// (`DigestFor`).
    pub fn digest_for(model: &CompatibilityDigest, selection: &[u8]) -> CompatibilityDigest {
        if selection.is_empty() {
            return *model;
        }
        let mut hash = Sha256::new();
        hash.update(model);
        hash.update(selection);
        let mixed = hash.finalize();
        let mut digest = CompatibilityDigest::default();
        digest[..HALF].copy_from_slice(&model[..HALF]);
        digest[HALF..].copy_from_slice(&mixed[..HALF]);
        digest
    }

    /// Whether `digest` is one of the model's selections'
    /// ([`Self::digest_for`], `Adapted`).
    pub fn adapted(model: &CompatibilityDigest, digest: &CompatibilityDigest) -> bool {
        digest != model && model[..HALF] == digest[..HALF]
    }

    /// The digest of the model's identity or a selection partition's, from
    /// the identity alone; `None` for any other identity (`DigestOf`).
    pub fn digest_of(
        model: &[u8],
        digest: &CompatibilityDigest,
        identity: &[u8],
    ) -> Option<CompatibilityDigest> {
        if identity == model {
            return Some(*digest);
        }
        let selection = identity.strip_prefix(model)?;
        CompatibilityDigest::try_from(selection).ok()
    }

    /// The partition of a registered selection digest, if any (`Find`).
    pub fn find(&self, digest: &CompatibilityDigest) -> Option<&Arc<Partition>> {
        self.registered.iter().find(|registered| registered.digest == *digest)
    }

    /// The partition of a selection digest, registered with `index` beside
    /// the `model` identity's tree if new (`Register`). A new one first
    /// forgets the partitions that nothing else holds and whose trees are
    /// empty, so per-request scales cannot grow the registry without bound.
    pub fn register(
        &mut self,
        digest: &CompatibilityDigest,
        model: &[u8],
        index: &mut PrefixIndex,
        components: &[ComponentDescriptor],
    ) -> CacheResult<Arc<Partition>> {
        if let Some(registered) = self.find(digest) {
            return Ok(registered.clone());
        }
        self.registered.retain(|registered| {
            Arc::strong_count(registered) != 1 || !index.unregister(&registered.identity)
        });
        // The partition with its reference counts, its registry slot and
        // its identity.
        let mut reservation = index.ledger().reserve(
            ResourceCategory::Metadata,
            std::mem::size_of::<Partition>()
                + 2 * std::mem::size_of::<usize>()
                + std::mem::size_of::<Arc<Partition>>()
                + model.len()
                + digest.len(),
        )?;
        let mut identity = Vec::with_capacity(model.len() + digest.len());
        identity.extend_from_slice(model);
        identity.extend_from_slice(digest);
        let partition =
            Arc::new(Partition { identity, digest: *digest, _metadata: reservation.convert()? });
        self.registered.reserve_exact(1);
        index.register(partition.identity.clone(), components, Some(*digest))?;
        self.registered.push(partition.clone());
        // Only charged slots: after a prune, compact once the new one is in.
        if self.registered.capacity() > self.registered.len() {
            self.registered.shrink_to_fit();
        }
        Ok(partition)
    }
}
