//! Gufo's component cache over Loom rows (`loom_cache.hpp`): named device
//! checkpoints, or portable checkpoint images when a disk tier is
//! configured.

use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::resources::{CaptureBuffer, CaptureStorage, ComponentCacheResources};
use gufo_cache::{
    Adapter, Capabilities, Completion, ComponentDescriptor, ComponentId, ComponentKind,
    ComponentPosition, HostMemory, HostStream, Identity, Memory, Payload, PayloadRequest, Region,
    ResourceCategory, ResourceCharge, ResourceLedger, ResourceReservation, Rows, SlotGuard,
    SlotLease, Stream, TransferResult,
};
use gufo_loom_embed::{CheckpointInfo, TextEmbed};

use crate::model::{CHECKPOINTS, LoomModel, Releases};
use crate::state::{Images, LoomState, RowPool};

type CacheResult<T> = gufo_cache::Result<T>;

/// Bytes of a cache payload that names a checkpoint.
pub(crate) const MARKER_BYTES: usize = 16;

/// The one component of endpoint mode: the row endpoint, held on device by
/// a Loom checkpoint and named in Gufo's cache by {checkpoint id, deferred
/// token}.
const ENDPOINT: ComponentId = ComponentId(1);

/// Image mode: the checkpoint travels as bytes. Full Loom pages are append
/// rows; the fixed state, the partial last page and a header are private
/// state.
const IMAGE_STATE: ComponentId = ComponentId(2);
const IMAGE_PAGES: ComponentId = ComponentId(3);
const PAGES_PER_CHUNK: Rows = 4;
const IMAGE_MAGIC: u32 = 0x4c4d_4931; // "LMI1"
const IMAGE_HEADER_BYTES: usize = 64;
/// Rows are equal slices of the image's page bytes, small enough for Gufo's
/// disk staging buffer.
const MAX_IMAGE_ROW_BYTES: usize = 512 << 10;

/// How checkpoint images are cut into cache components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageLayout {
    pub block_size: u32,
    pub fixed_bytes: usize,
    pub page_bytes: usize,
    pub rows_per_page: usize,
}

impl ImageLayout {
    pub fn private_bytes(&self) -> usize {
        IMAGE_HEADER_BYTES + self.fixed_bytes + self.page_bytes
    }

    pub fn row_bytes(&self) -> usize {
        self.page_bytes / self.rows_per_page
    }

    /// The smallest even split of a page into rows that fit; one token's
    /// slice of a page when it divides evenly.
    pub fn rows_per_page(page_bytes: usize, block_size: usize) -> Option<usize> {
        if block_size != 0
            && page_bytes.is_multiple_of(block_size)
            && page_bytes / block_size <= MAX_IMAGE_ROW_BYTES
        {
            return Some(block_size);
        }
        (1..=page_bytes).find(|&rows| {
            page_bytes.is_multiple_of(rows) && page_bytes / rows <= MAX_IMAGE_ROW_BYTES
        })
    }
}

/// The header of an image's private bytes, laid out as Gufo's
/// `ImageHeader` (native little-endian, with its padding).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ImageHeader {
    magic: u32,
    loom_position: u32,
    /// Gufo's count (includes a deferred token).
    position: u64,
    deferred: i64,
    source_position: u32,
    token: i32,
    has_prediction: i32,
}

impl ImageHeader {
    fn encode(&self) -> Vec<u8> {
        let mut bytes = vec![0u8; IMAGE_HEADER_BYTES];
        bytes[0..4].copy_from_slice(&self.magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.loom_position.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.position.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.deferred.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.source_position.to_le_bytes());
        bytes[28..32].copy_from_slice(&self.token.to_le_bytes());
        bytes[32..36].copy_from_slice(&self.has_prediction.to_le_bytes());
        bytes
    }

    fn decode(bytes: &[u8]) -> Self {
        let u32_at = |at: usize| {
            bytes
                .get(at..at + 4)
                .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let u64_at = |at: usize| {
            bytes.get(at..at + 8).map_or(0, |b| {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        };
        Self {
            magic: u32_at(0),
            loom_position: u32_at(4),
            position: u64_at(8),
            deferred: u64_at(16) as i64,
            source_position: u32_at(24),
            token: u32_at(28) as i32,
            has_prediction: u32_at(32) as i32,
        }
    }
}

fn deferred_code(deferred: Option<i32>) -> i64 {
    deferred.map_or(-1, i64::from)
}

fn deferred_token(code: i64) -> Option<i32> {
    (code >= 0).then(|| i32::try_from(code).unwrap_or(i32::MAX))
}

fn done(ok: bool) -> Completion {
    Completion::settled(if ok {
        TransferResult::Succeeded
    } else {
        TransferResult::Failed
    })
}

/// The bytes of one endpoint payload; the checkpoint they name lives as
/// long as Gufo keeps the payload (`EndpointPayload`).
struct EndpointMemory {
    bytes: Mutex<[u8; MARKER_BYTES]>,
    releases: Arc<Releases>,
}

impl Memory for EndpointMemory {
    fn len(&self) -> usize {
        MARKER_BYTES
    }

    fn is_host(&self) -> bool {
        true
    }

    fn read(&self, offset: usize, len: usize, f: &mut dyn FnMut(&[u8])) -> CacheResult<()> {
        let bytes = self.bytes.lock().unwrap_or_else(PoisonError::into_inner);
        let range = offset
            .checked_add(len)
            .filter(|&end| end <= MARKER_BYTES)
            .ok_or(gufo_cache::Error::InvalidArgument(
                "endpoint access exceeds its bytes",
            ))?;
        f(&bytes[offset..range]);
        Ok(())
    }

    fn write(&self, offset: usize, len: usize, f: &mut dyn FnMut(&mut [u8])) -> CacheResult<()> {
        let mut bytes = self.bytes.lock().unwrap_or_else(PoisonError::into_inner);
        let range = offset
            .checked_add(len)
            .filter(|&end| end <= MARKER_BYTES)
            .ok_or(gufo_cache::Error::InvalidArgument(
                "endpoint access exceeds its bytes",
            ))?;
        f(&mut bytes[offset..range]);
        Ok(())
    }
}

impl Drop for EndpointMemory {
    fn drop(&mut self) {
        let bytes = self.bytes.lock().unwrap_or_else(PoisonError::into_inner);
        let (checkpoint, _) = decode_endpoint(&bytes[..]);
        if checkpoint != 0 {
            self.releases.push(checkpoint);
        }
    }
}

fn encode_endpoint(checkpoint: u64, deferred: Option<i32>) -> [u8; MARKER_BYTES] {
    let mut bytes = [0u8; MARKER_BYTES];
    bytes[..8].copy_from_slice(&checkpoint.to_le_bytes());
    bytes[8..].copy_from_slice(&deferred_code(deferred).to_le_bytes());
    bytes
}

fn decode_endpoint(bytes: &[u8]) -> (u64, Option<i32>) {
    let mut checkpoint = [0u8; 8];
    let mut deferred = [0u8; 8];
    if bytes.len() >= MARKER_BYTES {
        checkpoint.copy_from_slice(&bytes[..8]);
        deferred.copy_from_slice(&bytes[8..16]);
    }
    (
        u64::from_le_bytes(checkpoint),
        deferred_token(i64::from_le_bytes(deferred)),
    )
}

/// The rows of a slot of this adapter.
pub(crate) struct LoomAdapter<E: TextEmbed> {
    model: Arc<LoomModel<E>>,
    pool: RowPool,
    images: Option<ImageLayout>,
    components: Vec<ComponentDescriptor>,
}

impl<E: TextEmbed> LoomAdapter<E> {
    pub fn new(model: Arc<LoomModel<E>>, rows: u32, images: Option<ImageLayout>) -> Self {
        let components = match images {
            Some(layout) => vec![
                ComponentDescriptor::private(IMAGE_STATE.0, 1, layout.private_bytes()),
                ComponentDescriptor {
                    id: IMAGE_PAGES,
                    layout_version: 1,
                    kind: ComponentKind::AppendRows,
                    row_bytes: layout.row_bytes(),
                    rows_per_chunk: PAGES_PER_CHUNK * layout.rows_per_page as Rows,
                    state_bytes: 0,
                    window_rows: 0,
                },
            ],
            None => vec![ComponentDescriptor::private(ENDPOINT.0, 1, MARKER_BYTES)],
        };
        Self {
            model,
            pool: Arc::new(Mutex::new(vec![false; rows as usize])),
            images,
            components,
        }
    }

    /// The row's image, exported through a short-lived pin and kept until
    /// the row moves on (`ImageLocked`).
    fn image_locked(
        &self,
        inner: &mut crate::model::Inner<E>,
        slot: &LoomState<E>,
        images: &mut Images,
    ) -> CacheResult<()> {
        let position = inner.embed.row_position(slot.row());
        if images.generation == Some(slot.generation) && images.position == position {
            return Ok(());
        }
        images.image.clear();
        images.generation = None;
        if position == 0 {
            return Err(gufo_cache::Error::Runtime(
                "loom image of an empty row".into(),
            ));
        }
        let pinned = inner
            .embed
            .row_pin(slot.row())
            .map_err(|e| gufo_cache::Error::Runtime(format!("loom: pin: {}", e.message())))?;
        let Some(checkpoint) = pinned else {
            return Err(gufo_cache::Error::Exhausted);
        };
        let exported = inner.embed.checkpoint_export(&checkpoint);
        inner.embed.checkpoint_release(checkpoint);
        let (image, info) = exported.map_err(|e| {
            gufo_cache::Error::Runtime(format!("loom: export checkpoint: {}", e.message()))
        })?;
        let header = ImageHeader {
            magic: IMAGE_MAGIC,
            loom_position: info.position,
            position: slot.position as u64,
            deferred: deferred_code(slot.deferred),
            source_position: info.source_position,
            token: info.token,
            has_prediction: info.has_prediction,
        };
        images.image = image;
        images.header = header.encode();
        images.generation = Some(slot.generation);
        images.position = position;
        Ok(())
    }

    /// Header, fixed state and the partial last page (zeros when the
    /// position ends a page), as the private component holds them.
    fn private_bytes(&self, slot: &LoomState<E>, layout: &ImageLayout) -> CacheResult<Vec<u8>> {
        let mut inner = self.model.lock();
        let mut images = slot.images();
        self.image_locked(&mut inner, slot, &mut images)?;
        let mut out = vec![0u8; layout.private_bytes()];
        out[..IMAGE_HEADER_BYTES].copy_from_slice(&images.header);
        let fixed = images
            .image
            .get(..layout.fixed_bytes)
            .ok_or(gufo_cache::Error::Runtime("loom image is short".into()))?;
        out[IMAGE_HEADER_BYTES..IMAGE_HEADER_BYTES + layout.fixed_bytes].copy_from_slice(fixed);
        let header = ImageHeader::decode(&images.header);
        let block = layout.block_size;
        if block != 0 && !header.loom_position.is_multiple_of(block) {
            let page = (header.loom_position / block) as usize;
            let start = layout.fixed_bytes + page * layout.page_bytes;
            let partial = images
                .image
                .get(start..start + layout.page_bytes)
                .ok_or(gufo_cache::Error::Runtime("loom image is short".into()))?;
            out[IMAGE_HEADER_BYTES + layout.fixed_bytes..].copy_from_slice(partial);
        }
        Ok(out)
    }

    /// Assembles the image from its private bytes and pages, loads it into
    /// a fresh checkpoint and restores the row from it (`RestoreImage`).
    fn restore_image(&self, slot: &mut LoomState<E>, layout: &ImageLayout) -> bool {
        let images = std::mem::take(&mut *slot.images());
        if images.restore_private_bytes < images.restore_private.len()
            || images.restore_have.iter().any(|&have| !have)
        {
            *slot.images() = images;
            return false;
        }
        let header = ImageHeader::decode(&images.restore_private);
        let rows_per_page = layout.rows_per_page.max(1);
        let pages = images.restore_have.len() / rows_per_page;
        let block = layout.block_size.max(1);
        if header.magic != IMAGE_MAGIC
            || header.position != slot.position as u64
            || !images.restore_have.len().is_multiple_of(rows_per_page)
            || (header.loom_position / block) as usize != pages
            || header.loom_position == 0
        {
            *slot.images() = images;
            return false;
        }
        let partial = !header.loom_position.is_multiple_of(block);
        let fixed = &images.restore_private[IMAGE_HEADER_BYTES..];
        let mut image = Vec::with_capacity(
            layout.fixed_bytes + (pages + usize::from(partial)) * layout.page_bytes,
        );
        image.extend_from_slice(&fixed[..layout.fixed_bytes]);
        image.extend_from_slice(&images.restore_pages);
        if partial {
            image.extend_from_slice(
                &fixed[layout.fixed_bytes..layout.fixed_bytes + layout.page_bytes],
            );
        }
        let info = CheckpointInfo {
            position: header.loom_position,
            source_position: header.source_position,
            token: header.token,
            has_prediction: header.has_prediction,
        };
        let mut inner = self.model.lock();
        let imported = match inner.embed.checkpoint_import(&info, &image) {
            Ok(Some(checkpoint)) => checkpoint,
            Ok(None) | Err(_) => return false,
        };
        let restored = inner.embed.row_restore(slot.row(), &imported);
        inner.embed.checkpoint_release(imported);
        let restored = restored.unwrap_or(false);
        slot.generation += 1;
        slot.deferred = deferred_token(header.deferred);
        slot.stale = !restored;
        restored
    }
}

impl<E: TextEmbed> Adapter for LoomAdapter<E> {
    type Slot = LoomState<E>;

    fn is_valid(&self, _slot: &LoomState<E>) -> bool {
        true
    }

    fn capabilities(&self) -> Capabilities {
        // Endpoint mode names device checkpoints (never written to disk);
        // image mode carries portable bytes.
        Capabilities {
            continuation: true,
            persistent_encoding: self.images.is_some(),
            shared_restore: false,
        }
    }

    fn components(&self) -> &[ComponentDescriptor] {
        &self.components
    }

    fn compatibility_identity(&self) -> Identity {
        let mut id = format!("loom-text-2:{}", self.model.info().model_id);
        if let Some(layout) = &self.images {
            id.push_str(&format!(
                ":image-1:{}:{}:{}:{}:{}",
                layout.block_size,
                layout.rows_per_page,
                layout.fixed_bytes,
                layout.page_bytes,
                self.model.fingerprint()
            ));
        }
        id.into_bytes()
    }

    fn create_slot(&self, _guard: SlotGuard<LoomState<E>>) -> CacheResult<LoomState<E>> {
        let row = {
            let mut used = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(row) = used.iter().position(|&used| !used) else {
                return Err(gufo_cache::Error::Exhausted);
            };
            used[row] = true;
            row as u32
        };
        let decoder = self.model.lock().embed.decoder_open();
        match decoder {
            Ok(decoder) => Ok(LoomState::new(row, self.pool.clone(), decoder)),
            Err(error) => {
                let mut used = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
                used[row as usize] = false;
                Err(gufo_cache::Error::Runtime(format!(
                    "loom: decoder: {}",
                    error.message()
                )))
            }
        }
    }

    fn positions(&self, slot: &LoomState<E>) -> Vec<ComponentPosition> {
        let position = slot.position as Rows;
        match &self.images {
            Some(layout) => {
                let consumed = position - Rows::from(slot.deferred.is_some());
                let block = Rows::from(layout.block_size.max(1));
                vec![
                    ComponentPosition {
                        id: IMAGE_STATE,
                        valid_rows: position,
                    },
                    ComponentPosition {
                        id: IMAGE_PAGES,
                        valid_rows: consumed / block * layout.rows_per_page as Rows,
                    },
                ]
            }
            None => vec![ComponentPosition {
                id: ENDPOINT,
                valid_rows: position,
            }],
        }
    }

    fn plan_prefill(&self, _slot: &LoomState<E>, first: Rows, end: Rows) -> Vec<Rows> {
        let mut boundaries = Vec::new();
        if first >= end {
            return boundaries;
        }
        let step = Rows::from(self.model.info().prefill_capacity.max(1));
        let mut at = first + step;
        while at < end {
            boundaries.push(at);
            at += step;
        }
        boundaries.push(end);
        boundaries
    }

    fn begin_restore(
        &self,
        slot: &mut LoomState<E>,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        slot.restore_ok = false;
        slot.position = positions.first().map_or(0, |p| p.valid_rows as usize);
        if let Some(layout) = &self.images {
            let mut pages = 0;
            for position in positions {
                if position.id == IMAGE_STATE {
                    slot.position = position.valid_rows as usize;
                }
                if position.id == IMAGE_PAGES {
                    pages = position.valid_rows as usize;
                }
            }
            let mut images = slot.images();
            images.restore_private = vec![0; layout.private_bytes()];
            images.restore_private_bytes = 0;
            images.restore_pages = vec![0; pages * layout.row_bytes()];
            images.restore_have = vec![false; pages];
        }
        Ok(())
    }

    fn capture_private(
        &self,
        slot: &LoomState<E>,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> CacheResult<Completion> {
        if self.images.is_some() {
            return self.capture_private_piece(slot, id, 0, destination, stream);
        }
        let mut inner = self.model.lock();
        // Loom pins only a nonempty row.
        if inner.embed.row_position(slot.row()) == 0 {
            return Ok(done(false));
        }
        let checkpoint = match inner.embed.row_pin(slot.row()) {
            Ok(Some(checkpoint)) => checkpoint,
            Ok(None) => return Ok(done(false)),
            Err(error) => {
                return Err(gufo_cache::Error::Runtime(format!(
                    "loom: pin: {}",
                    error.message()
                )));
            }
        };
        let id = inner.keep(checkpoint);
        let bytes = encode_endpoint(id, slot.deferred);
        let len = destination.len().min(MARKER_BYTES);
        destination.prefix(len)?.copy_from(&bytes[..len])?;
        Ok(done(true))
    }

    fn capture_private_piece(
        &self,
        slot: &LoomState<E>,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> CacheResult<Completion> {
        let Some(layout) = &self.images else {
            if offset != 0 {
                return Err(gufo_cache::Error::InvalidArgument(
                    "private capture requires piece support",
                ));
            }
            return self.capture_private(slot, id, destination, stream);
        };
        let Ok(all) = self.private_bytes(slot, layout) else {
            return Ok(done(false));
        };
        let Some(piece) = offset
            .checked_add(destination.len())
            .and_then(|end| all.get(offset..end))
        else {
            return Ok(done(false));
        };
        destination.copy_from(piece)?;
        Ok(done(true))
    }

    fn copy_rows_out(
        &self,
        slot: &LoomState<E>,
        _id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        _stream: &mut dyn Stream,
    ) -> CacheResult<Completion> {
        let Some(layout) = &self.images else {
            return Err(gufo_cache::Error::Logic("loom endpoints have no rows"));
        };
        let mut inner = self.model.lock();
        let mut images = slot.images();
        if self.image_locked(&mut inner, slot, &mut images).is_err() || end < first {
            return Ok(done(false));
        }
        let begin = layout.fixed_bytes + first as usize * layout.row_bytes();
        let size = (end - first) as usize * layout.row_bytes();
        let Some(bytes) = images.image.get(begin..begin + size) else {
            return Ok(done(false));
        };
        if destination.len() < size {
            return Ok(done(false));
        }
        destination.prefix(size)?.copy_from(bytes)?;
        Ok(done(true))
    }

    fn copy_rows_in(
        &self,
        slot: &mut LoomState<E>,
        _id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        _stream: &mut dyn Stream,
    ) -> CacheResult<Completion> {
        let Some(layout) = &self.images else {
            return Err(gufo_cache::Error::Logic("loom endpoints have no rows"));
        };
        let mut images = slot.images();
        if end < first || end as usize > images.restore_have.len() {
            return Ok(done(false));
        }
        let size = (end - first) as usize * layout.row_bytes();
        if source.len() < size {
            return Ok(done(false));
        }
        let start = first as usize * layout.row_bytes();
        source
            .prefix(size)?
            .copy_to(&mut images.restore_pages[start..start + size])?;
        for row in first..end {
            images.restore_have[row as usize] = true;
        }
        Ok(done(true))
    }

    fn load_private(
        &self,
        slot: &mut LoomState<E>,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> CacheResult<Completion> {
        if self.images.is_some() {
            return self.load_private_piece(slot, id, 0, source, stream);
        }
        let bytes = source.to_vec()?;
        let (checkpoint, deferred) = decode_endpoint(&bytes);
        let restored = {
            let mut inner = self.model.lock();
            inner
                .restore(slot.row(), checkpoint)
                .map_err(|error| gufo_cache::Error::Runtime(error.message().to_owned()))?
        };
        slot.restore_ok = restored;
        slot.deferred = deferred;
        slot.stale = !restored;
        Ok(done(restored))
    }

    fn load_private_piece(
        &self,
        slot: &mut LoomState<E>,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> CacheResult<Completion> {
        if self.images.is_none() {
            if offset != 0 {
                return Err(gufo_cache::Error::InvalidArgument(
                    "private restore requires piece support",
                ));
            }
            return self.load_private(slot, id, source, stream);
        }
        let mut images = slot.images();
        let total = images.restore_private.len();
        if offset > total || source.len() > total - offset {
            return Ok(done(false));
        }
        source.copy_to(&mut images.restore_private[offset..offset + source.len()])?;
        images.restore_private_bytes += source.len();
        Ok(done(true))
    }

    fn validate(
        &self,
        slot: &mut LoomState<E>,
        _positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        if let Some(layout) = &self.images
            && !slot.restore_ok
        {
            slot.restore_ok = self.restore_image(slot, layout);
        }
        Ok(slot.restore_ok)
    }

    fn invalidate(&self, slot: &mut LoomState<E>) -> bool {
        slot.generation += 1;
        *slot.images() = Images::default();
        slot.position = 0;
        slot.deferred = None;
        slot.restore_ok = false;
        slot.stale = true;
        true
    }
}

/// One ledger block of the cache's budget and what it may hold.
struct Block {
    pool: ResourceCharge,
    bytes: usize,
    private_state: bool,
}

/// A claimed block's storage: committed when the capture finishes.
struct BlockStorage {
    reservation: ResourceReservation,
    owner: Region,
}

impl<A: Adapter + ?Sized> CaptureStorage<A> for BlockStorage {
    fn finish(self: Box<Self>) -> CacheResult<Payload> {
        let mut reservation = self.reservation;
        Payload::committed(reservation.convert()?, self.owner)
    }

    fn borrow(
        self: Box<Self>,
        _lease: &mut SlotLease<A>,
        _source: Option<Region>,
    ) -> CacheResult<Payload> {
        Err(gufo_cache::Error::Logic("loom payloads are never borrowed"))
    }

    fn can_borrow(&self) -> bool {
        false
    }
}

/// The cache's resources: payloads in host memory charged to the ledger as
/// blocks committed up front, as Gufo's cache expects; each capture claims
/// a free block. Transfers are host copies that settle at once.
pub(crate) fn cache_resources<E: TextEmbed>(
    model: Arc<LoomModel<E>>,
    rows: u32,
    images: Option<ImageLayout>,
    image_cache_bytes: usize,
    ledger: &ResourceLedger,
) -> CacheResult<ComponentCacheResources<dyn Adapter<Slot = LoomState<E>>>> {
    let mut blocks = Vec::new();
    match images {
        // One block per retainable checkpoint: when Gufo's cache holds
        // CHECKPOINTS entries, a new capture makes it evict one first.
        None => {
            for _ in 0..CHECKPOINTS {
                blocks.push(Block {
                    pool: ledger
                        .reserve(ResourceCategory::BackingFree, 64)?
                        .convert()?,
                    bytes: MARKER_BYTES,
                    private_state: true,
                });
            }
        }
        // Private-state blocks and page-chunk blocks within the budget.
        Some(layout) => {
            let private_bytes = layout.private_bytes();
            let chunk_bytes = PAGES_PER_CHUNK as usize * layout.page_bytes;
            let private_blocks =
                (image_cache_bytes / 4 / private_bytes.max(1)).clamp(2, CHECKPOINTS);
            let chunk_blocks = if image_cache_bytes > private_blocks * private_bytes {
                (image_cache_bytes - private_blocks * private_bytes) / chunk_bytes.max(1)
            } else {
                0
            };
            for i in 0..private_blocks + chunk_blocks {
                let private_state = i < private_blocks;
                let bytes = if private_state {
                    private_bytes
                } else {
                    chunk_bytes
                };
                blocks.push(Block {
                    pool: ledger
                        .reserve(ResourceCategory::BackingFree, bytes)?
                        .convert()?,
                    bytes,
                    private_state,
                });
            }
        }
    }
    let blocks = Arc::new(blocks);
    let releases = model.releases().clone();
    let endpoints = images.is_none();
    let adapter: Arc<dyn Adapter<Slot = LoomState<E>>> =
        Arc::new(LoomAdapter::new(model, rows, images));
    let allocate_blocks = blocks.clone();
    Ok(ComponentCacheResources {
        owner: Some(blocks),
        adapter,
        stream: Arc::new(|| Some(Box::new(HostStream) as Box<dyn Stream>)),
        allocate: Arc::new(move |request: &PayloadRequest| {
            let private_state = request.category == ResourceCategory::PrivateState;
            for block in allocate_blocks.iter() {
                if (!endpoints && block.private_state != private_state)
                    || request.bytes > block.bytes
                    || block
                        .pool
                        .info()
                        .is_ok_and(|info| info.category != ResourceCategory::BackingFree)
                {
                    continue;
                }
                let Ok(reservation) = block.pool.reserve_backing(request.category) else {
                    continue;
                };
                let owner = if endpoints {
                    Region::new(Arc::new(EndpointMemory {
                        bytes: Mutex::new([0; MARKER_BYTES]),
                        releases: releases.clone(),
                    }))
                } else {
                    HostMemory::region(request.bytes)
                };
                return Ok(CaptureBuffer::new(
                    owner.prefix(request.bytes)?,
                    Box::new(BlockStorage { reservation, owner }),
                ));
            }
            Err(gufo_cache::Error::Exhausted)
        }),
        staging: Arc::new(|size| Ok(HostMemory::region(size))),
        prepare_prefill: None,
        prepare_capture: None,
        await_capture: None,
        restore_stream: None,
        background_stream: None,
        restore_beside_decode: false,
        reserve_backing: None,
        short_grow_ahead: None,
        backing_activity: None,
        can_capture: None,
        commit_backing: None,
        pinned_bytes: None,
        copy_observed_rows: None,
        backing_metrics: None,
        transfer_batch_size: 1,
        reassignment_batch_size: 1,
        release_host: None,
        host_releasable: None,
        set_shed: None,
        start_serving: None,
        share: None,
        device_only: None,
        copy_device_only: None,
        settle: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_rows_split_pages() {
        assert_eq!(ImageLayout::rows_per_page(16 * 1024, 16), Some(16));
        // A page too large for one token's slice per row splits further.
        assert_eq!(ImageLayout::rows_per_page(16 * 1024 * 1024, 16), Some(32));
        assert_eq!(ImageLayout::rows_per_page(0, 16), Some(16));
    }

    #[test]
    fn headers_round_trip() {
        let header = ImageHeader {
            magic: IMAGE_MAGIC,
            loom_position: 77,
            position: 78,
            deferred: 1234,
            source_position: 70,
            token: -1,
            has_prediction: 1,
        };
        assert_eq!(ImageHeader::decode(&header.encode()), header);
        assert_eq!(decode_endpoint(&encode_endpoint(9, Some(4))), (9, Some(4)));
        assert_eq!(decode_endpoint(&encode_endpoint(3, None)), (3, None));
    }
}
