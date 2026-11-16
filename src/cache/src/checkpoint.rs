//! Checkpoints, chunks and execution lineage (`src/cache/checkpoint.{hpp,cpp}`).
//!
//! One [`ExecutionHistory`] per uninterrupted execution branch. A checkpoint
//! inherits the complete chunks its branch already captured and captures only
//! new chunks, the partial tail and private state. A restored history
//! inherits only its checkpoint's complete chunks; sibling suffixes and
//! partial tails never become candidates for sharing.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use crate::error::{Error, Result, add, bytes};
use crate::identity::{Identity, InputIdentity};
use crate::ledger::{
    PersistencePin, ResourceCategory, ResourceCharge, ResourceLedger, ResourceReservation,
};
use crate::memory::Region;
use crate::slot::{BorrowedRows, RowPin};
use crate::stop::StopToken;
use crate::types::{
    BorrowedLocation, ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Rows,
    Token, first_chunk_row,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LineageId(pub u64);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkId(pub u64);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CheckpointId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PayloadRequest {
    pub component: ComponentId,
    pub category: ResourceCategory,
    pub first: Rows,
    pub end: Rows,
    pub bytes: usize,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> Result<u64> {
    let mut value = NEXT_ID.load(Ordering::Relaxed);
    loop {
        if value == u64::MAX {
            return Err(Error::Overflow("cache identifiers exhausted"));
        }
        match NEXT_ID.compare_exchange_weak(value, value + 1, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => return Ok(value),
            Err(current) => value = current,
        }
    }
}

fn validate_descriptors(descriptors: &[ComponentDescriptor]) -> Result<()> {
    if descriptors.is_empty() {
        return Err(Error::InvalidArgument("checkpoint has no components"));
    }
    for (i, d) in descriptors.iter().enumerate() {
        if descriptors[..i].iter().any(|other| other.id == d.id) {
            return Err(Error::InvalidArgument("duplicate checkpoint component"));
        }
        if d.kind.has_rows() {
            if d.row_bytes == 0
                || d.rows_per_chunk == 0
                || d.state_bytes != 0
                || (d.kind == ComponentKind::WindowRows) != (d.window_rows != 0)
            {
                return Err(Error::InvalidArgument("invalid append component geometry"));
            }
            bytes(d.rows_per_chunk, d.row_bytes)?;
        } else if d.kind != ComponentKind::PrivateState
            || d.state_bytes == 0
            || d.row_bytes != 0
            || d.rows_per_chunk != 0
            || d.window_rows != 0
        {
            return Err(Error::InvalidArgument("invalid private component geometry"));
        }
    }
    Ok(())
}

fn validate_payload(payload: &Payload, request: &PayloadRequest) -> Result<()> {
    let borrowed = payload.borrowed_from().is_some();
    let expected = if request.category == ResourceCategory::BackingAssigned && !borrowed {
        ResourceCategory::BackingMaterialized
    } else {
        request.category
    };
    let owned = borrowed || payload.owner.is_some() || payload.rows.is_some();
    if !payload.is_valid()
        || !owned
        || payload.bytes() < request.bytes
        || payload.category() != expected
        || (request.category == ResourceCategory::PrivateState && borrowed)
    {
        return Err(Error::InvalidArgument(
            "incomplete or incompatible checkpoint payload",
        ));
    }
    Ok(())
}

/// Ownership of one retained payload: committed storage with its charge, or
/// managed borrowed rows that retain assigned backing and their source guard.
/// Physical storage drops before its accounting token.
pub struct Payload {
    owner: Option<Region>,
    rows: Option<Arc<BorrowedRows>>,
    charge: ResourceCharge,
    bytes: usize,
    category: ResourceCategory,
}

impl std::fmt::Debug for Payload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Payload")
            .field("bytes", &self.bytes)
            .field("category", &self.category)
            .field("borrowed", &self.rows.is_some())
            .finish()
    }
}

impl Payload {
    /// Committed storage: `owner` is the allocation (its capacity), `charge`
    /// the converted, owned charge of it.
    pub fn committed(charge: ResourceCharge, owner: Region) -> Result<Self> {
        let info = charge.info()?;
        if info.reserved
            || (info.pool_backing && !info.assigned_backing)
            || !matches!(
                info.category,
                ResourceCategory::BackingMaterialized
                    | ResourceCategory::PrivateState
                    | ResourceCategory::PrivateTail
            )
        {
            return Err(Error::InvalidArgument(
                "committed payload requires owned backing",
            ));
        }
        Ok(Self {
            owner: Some(owner),
            rows: None,
            charge,
            bytes: info.bytes,
            category: info.category,
        })
    }

    pub fn borrowed(rows: Arc<BorrowedRows>) -> Result<Self> {
        if !rows.is_valid() || !rows.has_backing() {
            return Err(Error::InvalidArgument("invalid managed borrowed rows"));
        }
        Ok(Self {
            owner: None,
            bytes: rows.bytes(),
            category: rows.category(),
            rows: Some(rows),
            charge: ResourceCharge::default(),
        })
    }

    /// Managed borrowed rows require this pin for every source transfer.
    /// Keep it until the completion settles.
    pub fn pin_rows(&self, stop: &StopToken) -> Result<RowPin> {
        match &self.rows {
            Some(rows) => rows.pin(stop),
            None => {
                let owner = self.owner.clone().ok_or(Error::Logic("empty payload"))?;
                Ok(RowPin::committed(self.charge.clone(), owner))
            }
        }
    }

    pub fn borrowed_storage(&self) -> Option<Arc<BorrowedRows>> {
        self.rows.clone()
    }

    pub fn is_valid(&self) -> bool {
        match &self.rows {
            Some(rows) => rows.is_valid(),
            None => self.owner.is_some(),
        }
    }

    /// Allocation capacity, not the logical range size.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn category(&self) -> ResourceCategory {
        match &self.rows {
            Some(rows) => rows.category(),
            None => self.category,
        }
    }

    pub fn borrowed_from(&self) -> Option<BorrowedLocation> {
        self.rows.as_ref().and_then(|rows| rows.location())
    }

    /// The committed storage; for borrowed rows only after preservation
    /// (`None` once retired).
    pub fn owner(&self) -> Result<Option<Region>> {
        match &self.rows {
            Some(rows) => rows.owner(),
            None => Ok(self.owner.clone()),
        }
    }

    /// Removing a checkpoint frees none of this storage while a disk job
    /// holds it.
    pub fn persistence_pinned(&self) -> bool {
        match &self.rows {
            Some(rows) => rows.persistence_pinned(),
            None => self.charge.info().is_ok_and(|info| info.persistence_pinned),
        }
    }

    /// The assigned immutable storage charge, never the original pool handle.
    pub fn committed_charge(&self) -> Result<ResourceCharge> {
        if self.rows.is_some() {
            return Err(Error::Logic("borrowed payload requires preservation"));
        }
        Ok(self.charge.clone())
    }

    pub(crate) fn pin_persistence(&self) -> Result<PersistencePin> {
        match &self.rows {
            Some(rows) => rows.pin_persistence(),
            None => self.charge.pin_persistence(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChunkReferences {
    pub checkpoints: usize,
    pub readers: usize,
    pub persistence: usize,
}

pub(crate) struct Lineage {
    id: LineageId,
    _metadata: ResourceCharge,
}

pub(crate) struct Chunk {
    storage: Payload,
    metadata: ResourceCharge,
    lineage: Arc<Lineage>,
    id: ChunkId,
    component: ComponentId,
    first: Rows,
    end: Rows,
    references: [AtomicUsize; 3],
}

const CHECKPOINT: usize = 0;
const READER: usize = 1;
const PERSISTENCE: usize = 2;

impl Chunk {
    fn references(&self) -> ChunkReferences {
        ChunkReferences {
            checkpoints: self.references[CHECKPOINT].load(Ordering::Relaxed),
            readers: self.references[READER].load(Ordering::Relaxed),
            persistence: self.references[PERSISTENCE].load(Ordering::Relaxed),
        }
    }

    fn reference(
        chunk: &Arc<Self>,
        kind: usize,
        pin: PersistencePin,
        rows_pin: RowPin,
    ) -> ChunkReference {
        chunk.references[kind].fetch_add(1, Ordering::Relaxed);
        ChunkReference {
            rows_pin,
            pin,
            chunk: chunk.clone(),
            kind,
        }
    }

    fn pin_reader(chunk: &Arc<Self>) -> Result<ChunkReference> {
        let rows = chunk.storage.pin_rows(&StopToken::none())?;
        Ok(Self::reference(
            chunk,
            READER,
            PersistencePin::default(),
            rows,
        ))
    }

    fn pin_persistence(chunk: &Arc<Self>) -> Result<ChunkReference> {
        let rows = chunk.storage.pin_rows(&StopToken::none())?;
        let pin = chunk.storage.pin_persistence()?;
        Ok(Self::reference(chunk, PERSISTENCE, pin, rows))
    }
}

/// A handle to an immutable chunk. Reader and persistence handles retain
/// both the chunk and its storage (pinned) even after checkpoint eviction.
pub struct ChunkReference {
    rows_pin: RowPin,
    pin: PersistencePin,
    chunk: Arc<Chunk>,
    kind: usize,
}

impl ChunkReference {
    pub fn id(&self) -> ChunkId {
        self.chunk.id
    }

    /// Identifies the same immutable chunk regardless of reference kind.
    pub fn same_chunk(&self, other: &ChunkReference) -> bool {
        Arc::ptr_eq(&self.chunk, &other.chunk)
    }

    pub fn same_checkpoint_chunk(&self, other: &CheckpointChunk) -> bool {
        Arc::ptr_eq(&self.chunk, &other.chunk)
    }

    pub fn lineage(&self) -> LineageId {
        self.chunk.lineage.id
    }

    pub fn component(&self) -> ComponentId {
        self.chunk.component
    }

    pub fn first(&self) -> Rows {
        self.chunk.first
    }

    pub fn end(&self) -> Rows {
        self.chunk.end
    }

    pub fn storage(&self) -> &Payload {
        &self.chunk.storage
    }

    /// The pin a reader or persistence reference holds.
    pub fn rows_pin(&self) -> &RowPin {
        &self.rows_pin
    }

    pub fn references(&self) -> ChunkReferences {
        self.chunk.references()
    }

    pub fn pin_reader(&self) -> Result<ChunkReference> {
        Chunk::pin_reader(&self.chunk)
    }

    pub fn pin_persistence(&self) -> Result<ChunkReference> {
        Chunk::pin_persistence(&self.chunk)
    }
}

impl std::fmt::Debug for ChunkReference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChunkReference")
            .field("id", &self.chunk.id)
            .field("rows", &(self.chunk.first..self.chunk.end))
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for CheckpointChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckpointChunk")
            .field("id", &self.chunk.id)
            .field("rows", &(self.chunk.first..self.chunk.end))
            .finish_non_exhaustive()
    }
}

impl Clone for ChunkReference {
    fn clone(&self) -> Self {
        Chunk::reference(
            &self.chunk,
            self.kind,
            self.pin.clone(),
            self.rows_pin.clone(),
        )
    }
}

impl Drop for ChunkReference {
    fn drop(&mut self) {
        self.rows_pin = RowPin::default();
        self.pin = PersistencePin::default();
        self.chunk.references[self.kind].fetch_sub(1, Ordering::Relaxed);
    }
}

impl From<&CheckpointChunk> for ChunkReference {
    fn from(chunk: &CheckpointChunk) -> Self {
        Chunk::reference(
            &chunk.chunk,
            CHECKPOINT,
            PersistencePin::default(),
            RowPin::default(),
        )
    }
}

/// A checkpoint's ownership of one immutable chunk, without an active
/// reader. Acquire the storage pin only for an actual reader or persistence
/// job.
pub struct CheckpointChunk {
    chunk: Arc<Chunk>,
}

impl CheckpointChunk {
    fn new(chunk: Arc<Chunk>) -> Self {
        chunk.references[CHECKPOINT].fetch_add(1, Ordering::Relaxed);
        Self { chunk }
    }

    pub fn id(&self) -> ChunkId {
        self.chunk.id
    }

    pub fn same_chunk(&self, other: &CheckpointChunk) -> bool {
        Arc::ptr_eq(&self.chunk, &other.chunk)
    }

    pub fn same_reference(&self, other: &ChunkReference) -> bool {
        Arc::ptr_eq(&self.chunk, &other.chunk)
    }

    pub fn lineage(&self) -> LineageId {
        self.chunk.lineage.id
    }

    pub fn component(&self) -> ComponentId {
        self.chunk.component
    }

    pub fn first(&self) -> Rows {
        self.chunk.first
    }

    pub fn end(&self) -> Rows {
        self.chunk.end
    }

    pub fn storage(&self) -> &Payload {
        &self.chunk.storage
    }

    pub fn references(&self) -> ChunkReferences {
        self.chunk.references()
    }

    pub fn pin_reader(&self) -> Result<ChunkReference> {
        Chunk::pin_reader(&self.chunk)
    }

    pub fn pin_persistence(&self) -> Result<ChunkReference> {
        Chunk::pin_persistence(&self.chunk)
    }
}

impl Clone for CheckpointChunk {
    fn clone(&self) -> Self {
        Self::new(self.chunk.clone())
    }
}

impl Drop for CheckpointChunk {
    fn drop(&mut self) {
        self.chunk.references[CHECKPOINT].fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct CheckpointComponent {
    pub descriptor: ComponentDescriptor,
    pub position: ComponentPosition,
    pub chunks: Vec<CheckpointChunk>,
    pub tail: Option<Payload>,
    pub private_state: Option<Payload>,
}

impl CheckpointComponent {
    pub fn is_valid(&self) -> bool {
        self.chunks.iter().all(|chunk| chunk.storage().is_valid())
            && self.tail.as_ref().is_none_or(Payload::is_valid)
            && self.private_state.as_ref().is_none_or(Payload::is_valid)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CheckpointPurpose {
    #[default]
    Prompt,
    Generated,
    Grid,
    Learned,
}

pub struct CheckpointRequest<'a> {
    pub tokens: &'a [Token],
    pub input: InputIdentity,
    pub positions: Vec<ComponentPosition>,
    pub purpose: CheckpointPurpose,
    pub rank: u32,
}

pub struct Checkpoint {
    components: Vec<CheckpointComponent>,
    lineage: Arc<Lineage>,
    id: CheckpointId,
    tokens: Vec<Token>,
    compatibility: Identity,
    input: Identity,
    purpose: CheckpointPurpose,
    rank: u32,
    metadata_bytes: usize,
    _metadata: ResourceCharge,
}

impl std::fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint")
            .field("id", &self.id)
            .field("boundary", &self.tokens.len())
            .field("purpose", &self.purpose)
            .finish_non_exhaustive()
    }
}

impl Checkpoint {
    pub fn is_valid(&self) -> bool {
        self.components.iter().all(CheckpointComponent::is_valid)
    }

    pub fn id(&self) -> CheckpointId {
        self.id
    }

    pub fn lineage(&self) -> LineageId {
        self.lineage.id
    }

    pub fn boundary(&self) -> Rows {
        self.tokens.len() as Rows
    }

    pub fn compatibility(&self) -> &Identity {
        &self.compatibility
    }

    pub fn input(&self) -> &Identity {
        &self.input
    }

    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    pub fn components(&self) -> &[CheckpointComponent] {
        &self.components
    }

    pub fn purpose(&self) -> CheckpointPurpose {
        self.purpose
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn metadata_bytes(&self) -> usize {
        self.metadata_bytes
    }
}

struct Entry {
    /// Weak handles retain a control block, so keep its metadata charge too.
    _metadata: ResourceCharge,
    component: ComponentId,
    first: Rows,
    chunk: Weak<Chunk>,
}

impl Entry {
    fn key(&self) -> (u32, Rows) {
        (self.component.0, self.first)
    }
}

/// Finds a component's chunks in increasing row order.
struct ChunkCursor<'a> {
    entries: &'a [Entry],
    next: usize,
    component: ComponentId,
}

impl ChunkCursor<'_> {
    fn find(&mut self, first: Rows) -> Option<Arc<Chunk>> {
        while let Some(entry) = self.entries.get(self.next) {
            if entry.component == self.component && entry.first < first {
                self.next += 1;
            } else {
                break;
            }
        }
        let entry = self.entries.get(self.next)?;
        if entry.component != self.component || entry.first != first {
            return None;
        }
        self.next += 1;
        entry.chunk.upgrade()
    }
}

/// Captures a payload for one request: a fresh committed copy or a fully
/// reserved borrowed description, with every transfer settled.
pub type CapturePayload<'a> = dyn FnMut(&PayloadRequest) -> Result<Payload> + 'a;

/// Optional preparation that sees the exact new payload plan with shared
/// chunks pinned, before the first capture.
pub type PreparePayloads<'a> = dyn FnMut(&[PayloadRequest]) -> Result<()> + 'a;

enum Destination {
    Private(usize),
    Tail(usize),
    Chunk(usize, usize),
}

enum PlannedChunk {
    /// Counted as a checkpoint reference from planning on, so shared chunks
    /// stay pinned through preparation and capture.
    Shared(CheckpointChunk),
    New {
        metadata: ResourceCharge,
        first: Rows,
        end: Rows,
        storage: Option<Payload>,
    },
}

struct PlannedComponent {
    descriptor: ComponentDescriptor,
    position: ComponentPosition,
    chunks: Vec<PlannedChunk>,
    tail: Option<Payload>,
    private_state: Option<Payload>,
}

/// One history per uninterrupted execution branch, never per token hash or
/// just per lineage ID. `cold` and `restored` attest provenance, not
/// successful execution: callers create them only after cold initialization
/// or a successful adapter validation.
pub struct ExecutionHistory {
    entries: Vec<Entry>,
    ledger: ResourceLedger,
    lineage: Arc<Lineage>,
    descriptors: Vec<ComponentDescriptor>,
    compatibility: Identity,
    input: Identity,
    positions: Vec<ComponentPosition>,
    tokens: Vec<Token>,
    _entries_metadata: ResourceCharge,
    _tokens_metadata: ResourceCharge,
    _metadata: ResourceCharge,
}

fn convert(mut reservation: ResourceReservation) -> Result<ResourceCharge> {
    reservation.convert()
}

impl ExecutionHistory {
    fn with_lineage(
        ledger: &ResourceLedger,
        descriptors: &[ComponentDescriptor],
        compatibility: Identity,
        lineage: Arc<Lineage>,
    ) -> Result<Self> {
        let size = add(
            add(
                std::mem::size_of::<Self>(),
                bytes(
                    descriptors.len() as Rows,
                    std::mem::size_of::<ComponentDescriptor>(),
                )?,
            )?,
            compatibility.capacity(),
        )?;
        let mut reservation = ledger.reserve(ResourceCategory::Metadata, size)?;
        let descriptors = descriptors.to_vec();
        Ok(Self {
            entries: Vec::new(),
            ledger: ledger.clone(),
            lineage,
            descriptors,
            compatibility,
            input: Identity::new(),
            positions: Vec::new(),
            tokens: Vec::new(),
            _entries_metadata: ResourceCharge::default(),
            _tokens_metadata: ResourceCharge::default(),
            _metadata: reservation.convert()?,
        })
    }

    pub fn cold(
        ledger: &ResourceLedger,
        descriptors: &[ComponentDescriptor],
        compatibility: Identity,
    ) -> Result<Self> {
        validate_descriptors(descriptors)?;
        let mut reservation =
            ledger.reserve(ResourceCategory::Metadata, std::mem::size_of::<Lineage>())?;
        let lineage = Arc::new(Lineage {
            id: LineageId(next_id()?),
            _metadata: reservation.convert()?,
        });
        Self::with_lineage(ledger, descriptors, compatibility, lineage)
    }

    /// A validated durable restore with no resident chunk owners starts a
    /// fresh branch. Future captures copy its rows rather than infer sharing.
    pub fn restored_unshared(
        ledger: &ResourceLedger,
        descriptors: &[ComponentDescriptor],
        compatibility: Identity,
    ) -> Result<Self> {
        Self::cold(ledger, descriptors, compatibility)
    }

    /// Startup discovery calls this before creating histories: IDs of
    /// retained durable checkpoints are never reused after a restart.
    pub fn observe_durable_id(id: CheckpointId) -> Result<()> {
        if id.0 == u64::MAX {
            return Err(Error::Overflow("cache identifiers exhausted"));
        }
        NEXT_ID.fetch_max(id.0 + 1, Ordering::Relaxed);
        Ok(())
    }

    /// Disk-only capture uses the same restart-safe identifier space.
    pub fn allocate_checkpoint_id() -> Result<CheckpointId> {
        Ok(CheckpointId(next_id()?))
    }

    pub fn restored(ledger: &ResourceLedger, checkpoint: &Checkpoint) -> Result<Self> {
        if !checkpoint.is_valid() {
            return Err(Error::InvalidArgument(
                "cannot inherit a retired checkpoint",
            ));
        }
        let descriptors: Vec<ComponentDescriptor> =
            checkpoint.components.iter().map(|c| c.descriptor).collect();
        let mut history = Self::with_lineage(
            ledger,
            &descriptors,
            checkpoint.compatibility.clone(),
            checkpoint.lineage.clone(),
        )?;
        let mut chunks = 0;
        for c in &checkpoint.components {
            chunks = add(chunks, c.chunks.len())?;
        }
        let entries_reservation = if chunks == 0 {
            None
        } else {
            Some(ledger.reserve(
                ResourceCategory::Metadata,
                bytes(chunks as Rows, std::mem::size_of::<Entry>())?,
            )?)
        };
        let token_bytes = add(
            add(
                bytes(
                    checkpoint.tokens.len() as Rows,
                    std::mem::size_of::<Token>(),
                )?,
                bytes(
                    checkpoint.components.len() as Rows,
                    std::mem::size_of::<ComponentPosition>(),
                )?,
            )?,
            checkpoint.input.len(),
        )?;
        let tokens_reservation = ledger.reserve(ResourceCategory::Metadata, token_bytes)?;
        history.tokens = checkpoint.tokens.clone();
        history.input = checkpoint.input.clone();
        history.positions = Vec::with_capacity(checkpoint.components.len());
        history.entries = Vec::with_capacity(chunks);
        for c in &checkpoint.components {
            history.positions.push(c.position);
            for chunk in &c.chunks {
                history.entries.push(Entry {
                    _metadata: chunk.chunk.metadata.clone(),
                    component: chunk.component(),
                    first: chunk.first(),
                    chunk: Arc::downgrade(&chunk.chunk),
                });
            }
        }
        let actual_token_bytes = add(
            add(
                bytes(
                    history.tokens.capacity() as Rows,
                    std::mem::size_of::<Token>(),
                )?,
                bytes(
                    history.positions.capacity() as Rows,
                    std::mem::size_of::<ComponentPosition>(),
                )?,
            )?,
            history.input.capacity(),
        )?;
        history.entries.sort_by_key(Entry::key);
        if history.entries.capacity() > chunks || actual_token_bytes > token_bytes {
            return Err(Error::Logic(
                "allocator exceeded reserved metadata capacity",
            ));
        }
        if let Some(reservation) = entries_reservation {
            history._entries_metadata = convert(reservation)?;
        }
        history._tokens_metadata = convert(tokens_reservation)?;
        Ok(history)
    }

    pub fn lineage(&self) -> LineageId {
        self.lineage.id
    }

    pub fn descriptors(&self) -> &[ComponentDescriptor] {
        &self.descriptors
    }

    pub fn compatibility(&self) -> &Identity {
        &self.compatibility
    }

    /// Tokens of the last capture or restore.
    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }

    pub fn chunk_metadata_bytes() -> usize {
        std::mem::size_of::<Chunk>()
    }

    fn chunks(&self, id: ComponentId) -> ChunkCursor<'_> {
        let next = self
            .entries
            .partition_point(|entry| entry.key() < (id.0, 0));
        ChunkCursor {
            entries: &self.entries,
            next,
            component: id,
        }
    }

    fn position_for(
        positions: &[ComponentPosition],
        id: ComponentId,
        message: &'static str,
    ) -> Result<ComponentPosition> {
        let mut matching = positions.iter().filter(|p| p.id == id);
        match (matching.next(), matching.next()) {
            (Some(p), None) => Ok(*p),
            _ => Err(Error::InvalidArgument(message)),
        }
    }

    /// Captures a checkpoint continuing this history. `capture` returns only
    /// complete private copies or fully reserved borrowed descriptions and
    /// settles every transfer before returning. No checkpoint escapes before
    /// all callbacks and validation succeed; a failure changes no history.
    /// Every private state/tail callback returns a fresh copy or a distinct
    /// committed assignment. `prepare` sees the exact new payload plan with
    /// shared chunks pinned and can reserve every backing assignment before
    /// the first capture; a refused preparation copies nothing.
    pub fn capture(
        &mut self,
        request: &CheckpointRequest<'_>,
        capture: &mut CapturePayload<'_>,
        mut prepare: Option<&mut PreparePayloads<'_>>,
    ) -> Result<Arc<Checkpoint>> {
        let continues = request.positions.len() == self.descriptors.len()
            && request.tokens.len() >= self.tokens.len()
            && request.tokens[..self.tokens.len()] == self.tokens[..];
        if !continues {
            return Err(Error::InvalidArgument(
                "checkpoint is not a continuation of this history",
            ));
        }
        let previous_input = request.input.at(self.tokens.len() as Rows)?;
        if !self.positions.is_empty() && self.input[..] != *previous_input {
            return Err(Error::InvalidArgument(
                "checkpoint input changed within inherited prefix",
            ));
        }
        const POSITION: &str = "checkpoint needs exactly one position per component";
        let mut chunk_count = 0;
        for (i, d) in self.descriptors.iter().enumerate() {
            let p = Self::position_for(&request.positions, d.id, POSITION)?;
            if !self.positions.is_empty() && p.valid_rows < self.positions[i].valid_rows {
                return Err(Error::InvalidArgument(
                    "checkpoint component rewound without restore",
                ));
            }
            if d.kind.has_rows() {
                bytes(p.valid_rows, d.row_bytes)?;
                let full_end = p.valid_rows - p.valid_rows % d.rows_per_chunk;
                chunk_count = add(
                    chunk_count,
                    bytes(
                        (full_end - first_chunk_row(d, p.valid_rows)) / d.rows_per_chunk,
                        1,
                    )?,
                )?;
            }
        }
        let input = request.input.at(request.tokens.len() as Rows)?;
        let mut size = add(
            std::mem::size_of::<Checkpoint>(),
            bytes(request.tokens.len() as Rows, std::mem::size_of::<Token>())?,
        )?;
        size = add(size, add(self.compatibility.len(), input.len())?)?;
        size = add(
            size,
            bytes(
                self.descriptors.len() as Rows,
                std::mem::size_of::<CheckpointComponent>(),
            )?,
        )?;
        size = add(
            size,
            bytes(chunk_count as Rows, std::mem::size_of::<CheckpointChunk>())?,
        )?;
        let checkpoint_reservation = self.ledger.reserve(ResourceCategory::Metadata, size)?;
        // Charge old and replacement history buffers together until
        // publication. Adjacent prompt/framing checkpoints often have
        // identical complete chunks: keep the existing weak index unless a
        // predecessor actually expired.
        let entry_capacity = chunk_count;
        let mut reuse_entries = entry_capacity == self.entries.len();
        let mut entries_reservation = if entry_capacity == 0 || reuse_entries {
            None
        } else {
            Some(self.ledger.reserve(
                ResourceCategory::Metadata,
                bytes(entry_capacity as Rows, std::mem::size_of::<Entry>())?,
            )?)
        };
        let token_bytes = add(
            add(
                bytes(request.tokens.len() as Rows, std::mem::size_of::<Token>())?,
                bytes(
                    self.descriptors.len() as Rows,
                    std::mem::size_of::<ComponentPosition>(),
                )?,
            )?,
            input.len(),
        )?;
        let tokens_reservation = self
            .ledger
            .reserve(ResourceCategory::Metadata, token_bytes)?;
        let id = CheckpointId(next_id()?);
        let mut components: Vec<PlannedComponent> = Vec::with_capacity(self.descriptors.len());
        let mut positions = Vec::with_capacity(self.descriptors.len());
        let planned_requests = add(chunk_count, bytes(self.descriptors.len() as Rows, 2)?)?;
        let _preparation_metadata = match prepare {
            Some(_) => Some(self.ledger.reserve(
                ResourceCategory::Metadata,
                bytes(
                    planned_requests as Rows,
                    std::mem::size_of::<PayloadRequest>() + std::mem::size_of::<Destination>(),
                )?,
            )?),
            None => None,
        };
        let mut payloads: Vec<PayloadRequest> = Vec::new();
        let mut destinations: Vec<Destination> = Vec::new();
        if prepare.is_some() {
            payloads.reserve_exact(planned_requests);
            destinations.reserve_exact(planned_requests);
        }
        // With preparation, record the request; otherwise capture now.
        let mut save = |request: PayloadRequest,
                        destination: Destination,
                        payloads: &mut Vec<PayloadRequest>,
                        destinations: &mut Vec<Destination>|
         -> Result<Option<Payload>> {
            if prepare.is_some() {
                payloads.push(request);
                destinations.push(destination);
                return Ok(None);
            }
            let storage = capture(&request)?;
            validate_payload(&storage, &request)?;
            Ok(Some(storage))
        };
        for (index, d) in self.descriptors.iter().enumerate() {
            let p = Self::position_for(&request.positions, d.id, POSITION)?;
            positions.push(p);
            let end = p.valid_rows;
            let mut component = PlannedComponent {
                descriptor: *d,
                position: p,
                chunks: Vec::new(),
                tail: None,
                private_state: None,
            };
            if d.kind == ComponentKind::PrivateState {
                let r = PayloadRequest {
                    component: d.id,
                    category: ResourceCategory::PrivateState,
                    first: 0,
                    end,
                    bytes: d.state_bytes,
                };
                component.private_state = save(
                    r,
                    Destination::Private(index),
                    &mut payloads,
                    &mut destinations,
                )?;
            } else {
                let full_end = end - end % d.rows_per_chunk;
                // Window components keep only the chunks a continuation
                // still reads.
                let first_row = first_chunk_row(d, end);
                component
                    .chunks
                    .reserve_exact(((full_end - first_row) / d.rows_per_chunk) as usize);
                let mut cursor = self.chunks(d.id);
                let mut first = first_row;
                while first < full_end {
                    // Every descriptor/range occurs once in this capture, so
                    // only the published history can hold a predecessor.
                    match cursor.find(first) {
                        Some(chunk) => {
                            if !chunk.storage.is_valid() {
                                return Err(Error::InvalidArgument(
                                    "cannot publish retired checkpoint rows",
                                ));
                            }
                            component
                                .chunks
                                .push(PlannedChunk::Shared(CheckpointChunk::new(chunk)));
                        }
                        None => {
                            if reuse_entries {
                                // A hole requires a new index.
                                entries_reservation = Some(self.ledger.reserve(
                                    ResourceCategory::Metadata,
                                    bytes(entry_capacity as Rows, std::mem::size_of::<Entry>())?,
                                )?);
                                reuse_entries = false;
                            }
                            let r = PayloadRequest {
                                component: d.id,
                                category: ResourceCategory::BackingAssigned,
                                first,
                                end: first + d.rows_per_chunk,
                                bytes: bytes(d.rows_per_chunk, d.row_bytes)?,
                            };
                            let metadata_reservation = self.ledger.reserve(
                                ResourceCategory::Metadata,
                                Self::chunk_metadata_bytes(),
                            )?;
                            let storage = save(
                                r,
                                Destination::Chunk(index, component.chunks.len()),
                                &mut payloads,
                                &mut destinations,
                            )?;
                            component.chunks.push(PlannedChunk::New {
                                metadata: convert(metadata_reservation)?,
                                first: r.first,
                                end: r.end,
                                storage,
                            });
                        }
                    }
                    first += d.rows_per_chunk;
                }
                if full_end != end {
                    let r = PayloadRequest {
                        component: d.id,
                        category: ResourceCategory::PrivateTail,
                        first: full_end,
                        end,
                        bytes: bytes(end - full_end, d.row_bytes)?,
                    };
                    component.tail = save(
                        r,
                        Destination::Tail(index),
                        &mut payloads,
                        &mut destinations,
                    )?;
                }
            }
            components.push(component);
        }
        if let Some(prepare) = prepare.as_mut() {
            // The plan pins every shared chunk it uses. Admit all new backing
            // before any capture can submit a transfer.
            prepare(&payloads)?;
            for (r, destination) in payloads.iter().zip(&destinations) {
                let storage = capture(r)?;
                validate_payload(&storage, r)?;
                match *destination {
                    Destination::Private(i) => components[i].private_state = Some(storage),
                    Destination::Tail(i) => components[i].tail = Some(storage),
                    Destination::Chunk(i, j) => {
                        if let PlannedChunk::New { storage: slot, .. } =
                            &mut components[i].chunks[j]
                        {
                            *slot = Some(storage);
                        }
                    }
                }
            }
        }
        // Build the published chunks and the replacement index.
        let mut entries: Vec<Entry> = if reuse_entries {
            Vec::new()
        } else {
            Vec::with_capacity(entry_capacity)
        };
        let mut published = Vec::with_capacity(components.len());
        for component in components {
            let mut chunks = Vec::with_capacity(component.chunks.len());
            for planned in component.chunks {
                let owner = match planned {
                    PlannedChunk::Shared(owner) => owner,
                    PlannedChunk::New {
                        metadata,
                        first,
                        end,
                        storage,
                    } => CheckpointChunk::new(Arc::new(Chunk {
                        storage: storage.ok_or(Error::Logic("unfilled checkpoint chunk"))?,
                        metadata,
                        lineage: self.lineage.clone(),
                        id: ChunkId(next_id()?),
                        component: component.descriptor.id,
                        first,
                        end,
                        references: Default::default(),
                    })),
                };
                if !reuse_entries {
                    let chunk = &owner.chunk;
                    entries.push(Entry {
                        _metadata: chunk.metadata.clone(),
                        component: chunk.component,
                        first: chunk.first,
                        chunk: Arc::downgrade(chunk),
                    });
                }
                chunks.push(owner);
            }
            if component.descriptor.kind == ComponentKind::PrivateState
                && component.private_state.is_none()
            {
                return Err(Error::Logic("unfilled checkpoint private state"));
            }
            published.push(CheckpointComponent {
                descriptor: component.descriptor,
                position: component.position,
                chunks,
                tail: component.tail,
                private_state: component.private_state,
            });
        }
        let tokens = request.tokens.to_vec();
        let new_input = input.to_vec();
        let mut actual = add(
            std::mem::size_of::<Checkpoint>(),
            bytes(tokens.capacity() as Rows, std::mem::size_of::<Token>())?,
        )?;
        actual = add(actual, add(self.compatibility.len(), new_input.capacity())?)?;
        actual = add(
            actual,
            bytes(
                published.capacity() as Rows,
                std::mem::size_of::<CheckpointComponent>(),
            )?,
        )?;
        for c in &published {
            actual = add(
                actual,
                bytes(
                    c.chunks.capacity() as Rows,
                    std::mem::size_of::<CheckpointChunk>(),
                )?,
            )?;
        }
        let actual_token_bytes = add(
            add(
                bytes(tokens.capacity() as Rows, std::mem::size_of::<Token>())?,
                bytes(
                    positions.capacity() as Rows,
                    std::mem::size_of::<ComponentPosition>(),
                )?,
            )?,
            new_input.capacity(),
        )?;
        if actual > size || entries.capacity() > entry_capacity || actual_token_bytes > token_bytes
        {
            return Err(Error::Logic(
                "allocator exceeded reserved metadata capacity",
            ));
        }
        let checkpoint_metadata = convert(checkpoint_reservation)?;
        let entries_metadata = entries_reservation.map(convert).transpose()?;
        let tokens_metadata = convert(tokens_reservation)?;
        // Each component's rows are already ordered. Keep arbitrary adapter
        // descriptor order, but avoid sorting the whole index when IDs ascend.
        if !reuse_entries && !self.descriptors.is_sorted_by_key(|d| d.id.0) {
            entries.sort_by_key(Entry::key);
        }
        let checkpoint = Arc::new(Checkpoint {
            components: published,
            lineage: self.lineage.clone(),
            id,
            tokens: tokens.clone(),
            compatibility: self.compatibility.clone(),
            input: new_input.clone(),
            purpose: request.purpose,
            rank: request.rank,
            metadata_bytes: size,
            _metadata: checkpoint_metadata,
        });
        // Publication cannot fail; no checkpoint or new history escapes
        // earlier.
        if !reuse_entries {
            self.entries = entries;
            self._entries_metadata = entries_metadata.unwrap_or_default();
        }
        self.tokens = tokens;
        self.positions = positions;
        self.input = new_input;
        self._tokens_metadata = tokens_metadata;
        Ok(checkpoint)
    }

    /// Removes expired chunk bookkeeping. Evicts no checkpoint or payload.
    pub fn prune(&mut self) {
        self.entries.retain(|entry| entry.chunk.strong_count() != 0);
    }

    /// New unique payload capacity needed at these positions. Excludes
    /// separately charged metadata; inherited full chunks contribute zero.
    pub fn new_payload_bytes(&self, positions: &[ComponentPosition]) -> Result<usize> {
        if positions.len() != self.descriptors.len() {
            return Err(Error::InvalidArgument("incomplete capture positions"));
        }
        let mut total = 0;
        for (i, d) in self.descriptors.iter().enumerate() {
            let p =
                Self::position_for(positions, d.id, "capture needs unique component positions")?;
            if !self.positions.is_empty() && p.valid_rows < self.positions[i].valid_rows {
                return Err(Error::InvalidArgument(
                    "capture estimate rewound without restore",
                ));
            }
            if d.kind == ComponentKind::PrivateState {
                total = add(total, d.state_bytes)?;
                continue;
            }
            let full = p.valid_rows - p.valid_rows % d.rows_per_chunk;
            bytes(p.valid_rows, d.row_bytes)?;
            total = add(total, bytes(p.valid_rows - full, d.row_bytes)?)?;
            let mut cursor = self.chunks(d.id);
            let mut first = first_chunk_row(d, p.valid_rows);
            while first < full {
                match cursor.find(first) {
                    Some(chunk) if !chunk.storage.is_valid() => {
                        return Err(Error::InvalidArgument("cannot estimate retired rows"));
                    }
                    Some(_) => {}
                    None => total = add(total, bytes(d.rows_per_chunk, d.row_bytes)?)?,
                }
                first += d.rows_per_chunk;
            }
        }
        Ok(total)
    }
}

impl std::fmt::Debug for ExecutionHistory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecutionHistory")
            .field("lineage", &self.lineage.id)
            .field("tokens", &self.tokens.len())
            .finish_non_exhaustive()
    }
}
