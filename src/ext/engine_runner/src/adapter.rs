//! The component-cache adapter of an engine, derived from its inventory
//! (`ContinuationAdapter`). Captures copy rows, ring pieces and private
//! blocks out of the engine state's memory; it lends no rows. Restores load
//! every component and check that each byte arrived and that the metadata
//! names the restored position. Device copies run as the inventory's
//! [`Transfers`] say: settled on transfer streams, or gathered into launches
//! of the engine's kernel ([`crate::gather`]).

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::{
    Adapter, BackingClass, Capabilities, CaptureScope, Completion, CompletionSignal,
    ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Error as CacheError,
    Identity, Region, Result as CacheResult, Rows, SlotGuard, Stream as CacheStream,
    TransferResult, first_chunk_row,
};
use gufo_ext_llm::{
    Component, Engine, EngineState, GatherLaunch, InPassCheckpoints, Inventory, Piece, Storage,
    Transfers,
};
use gufo_hip::cache_backing::{DeviceRows, Settled, TransferStream, cache_error};
use gufo_hip::{DeviceSlice, DeviceSliceMut};

use crate::gather::{CopyStream, EngineHome, GatherQueue};
use crate::slot::{
    ComponentSlot, EngineSlot, Restore, RowComponent, SharedCompletion, SlotGuardHandle, Tracking,
    guard_rows, invalidate_slot,
};

/// Rows and private state share the same committed pages (`BackingPlan`):
/// contiguous page groups keep one payload owner and charge all slack.
pub fn backing_plan(ram: usize) -> Vec<BackingClass> {
    const PAGE: usize = 65536;
    const PER_BLOCK: usize = 1024;
    const HEADER: usize = 4096;
    let budget = if ram > 4 << 20 { (ram - (4 << 20)) / 10 * 9 } else { 0 };
    if budget <= HEADER {
        return Vec::new();
    }
    let blocks = (budget - HEADER) / (PAGE + PER_BLOCK);
    if blocks == 0 {
        return Vec::new();
    }
    vec![BackingClass { block_bytes: PAGE, blocks, metadata_bytes: HEADER + blocks * PER_BLOCK }]
}

/// Metadata (`Metadata`): `version`, then the frontier's position; zeros to
/// `bytes`.
fn encode_metadata(version: u32, position: u32, bytes: usize) -> Vec<u8> {
    let mut out = vec![0; bytes];
    out[0..4].copy_from_slice(&version.to_le_bytes());
    out[4..8].copy_from_slice(&position.to_le_bytes());
    out
}

fn decode_metadata(bytes: &[u8]) -> Option<(u32, u32)> {
    let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    Some((word(0)?, word(4)?))
}

/// Ends a capture's proof when the cache drops its scope.
struct CaptureEnd(Arc<Mutex<Option<Settled>>>);

impl Drop for CaptureEnd {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

/// A transfer counted in its slot's tracking until it settles; a failed load
/// latches the slot's failure even when the completion is only dropped
/// (`State::Job`).
struct Tracked {
    inner: Completion,
    tracking: Arc<Tracking>,
    load: bool,
    settled: bool,
}

impl Tracked {
    fn settle(&mut self) -> TransferResult {
        let result = self.inner.wait();
        if !self.settled {
            self.settled = true;
            if self.load && result == TransferResult::Failed {
                self.tracking.failed.store(true, Ordering::Release);
            }
            self.tracking.pending.fetch_sub(1, Ordering::AcqRel);
        }
        result
    }
}

impl CompletionSignal for Tracked {
    fn ready(&self) -> bool {
        self.inner.ready()
    }

    fn wait(&mut self) -> TransferResult {
        self.settle()
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        let _ = self.settle();
    }
}

fn hip(error: gufo_hip::HipError) -> CacheError {
    cache_error(error)
}

fn transfer(stream: &mut dyn CacheStream, plain: bool) -> CacheResult<&mut TransferStream> {
    let transfer = stream
        .downcast_mut::<TransferStream>()
        .ok_or(CacheError::InvalidArgument("engine components need a HIP transfer stream"))?;
    // Gathered engines copy the rest with `hipMemcpyAsync` (the Gemma 4
    // extension's adapter), not Gufo's snapshot kernel.
    if plain {
        transfer.plain_copies();
    }
    Ok(transfer)
}

/// The copies of `pieces` (ascending, disjoint component byte ranges) that
/// fall into bytes `offset..` of a component, each into its place in
/// `destination`; bytes no piece covers are written as zeros.
fn piece_runs<'a>(
    pieces: &[Piece<'a>],
    offset: usize,
    destination: &Region,
) -> CacheResult<Vec<(DeviceSlice<'a, u8>, Region)>> {
    let end = offset + destination.len();
    let zero = |from: usize, to: usize| -> CacheResult<()> {
        if from < to {
            destination.sub(from - offset, to - from)?.write(&mut |bytes| bytes.fill(0))?;
        }
        Ok(())
    };
    let mut runs = Vec::new();
    let (mut placed, mut previous) = (offset, 0);
    for piece in pieces {
        let piece_end = piece.offset + piece.bytes.len();
        if piece.offset < previous {
            return Err(CacheError::Logic("engine pieces overlap or are out of order"));
        }
        previous = piece_end;
        let (first, last) = (piece.offset.max(offset), piece_end.min(end));
        if first >= last {
            continue;
        }
        zero(placed, first)?;
        let bytes = piece.bytes.range(first - piece.offset..last - piece.offset);
        runs.push((bytes, destination.sub(first - offset, last - first)?));
        placed = last;
    }
    zero(placed, end)?;
    Ok(runs)
}

/// Bytes of a row's stripe in each of `planes` planes
/// ([`Storage::Planes`]).
fn plane_width(row_bytes: usize, planes: usize) -> CacheResult<usize> {
    if planes == 0 || !row_bytes.is_multiple_of(planes) {
        return Err(CacheError::Logic("engine planes do not stripe their rows"));
    }
    Ok(row_bytes / planes)
}

/// Covered when the sorted ranges reach `end` from `begin` without a gap
/// (`Covered`).
fn covered(mut ranges: Vec<(usize, usize)>, begin: usize, end: usize) -> bool {
    ranges.sort_unstable();
    let mut frontier = begin;
    for (first, last) in ranges {
        if first > frontier {
            return false;
        }
        frontier = frontier.max(last);
    }
    frontier == end
}

/// Byte ranges of rows `[first, end)` of a component's buffer: one, or two
/// where a window range wraps the ring (`RowPieces`).
fn row_pieces(
    window: bool,
    ring: Rows,
    row: usize,
    first: Rows,
    end: Rows,
) -> Vec<std::ops::Range<usize>> {
    let count = (end - first) as usize;
    let mut pieces = Vec::with_capacity(2);
    if !window {
        let at = first as usize * row;
        pieces.push(at..at + count * row);
        return pieces;
    }
    let at = (first % ring) as usize;
    let head = count.min(ring as usize - at);
    pieces.push(at * row..(at + head) * row);
    if count > head {
        pieces.push(0..(count - head) * row);
    }
    pieces
}

/// The device pieces of `pieces` in `buffer`, in order; a wrapped range's
/// tail lies below its head in the ring.
fn split_mut<'a>(
    buffer: DeviceSliceMut<'a, u8>,
    pieces: &[std::ops::Range<usize>],
) -> CacheResult<Vec<DeviceSliceMut<'a, u8>>> {
    if pieces.iter().any(|range| range.end > buffer.len()) {
        return Err(CacheError::InvalidArgument("invalid engine row restore"));
    }
    match pieces {
        [one] => Ok(vec![buffer.range(one.clone())]),
        [head, tail] => {
            let (low, high) = buffer.split_at(head.start);
            Ok(vec![high.range(0..head.len()), low.range(tail.clone())])
        }
        _ => Err(CacheError::Logic("engine rows in more than two pieces")),
    }
}

/// `source` against the ranges `pieces` of `buffer`, in order.
fn restore_runs<'a>(
    buffer: DeviceSliceMut<'a, u8>,
    pieces: &[std::ops::Range<usize>],
    source: &Region,
) -> CacheResult<Vec<(Region, DeviceSliceMut<'a, u8>)>> {
    let mut runs = Vec::with_capacity(pieces.len());
    let mut offset = 0;
    for target in split_mut(buffer, pieces)? {
        let len = target.len();
        runs.push((source.sub(offset, len)?, target));
        offset += len;
    }
    Ok(runs)
}

/// The adapter's gathered transfers: the engine's kernel and the stream
/// captures gather on.
struct Gathered {
    launch: GatherLaunch,
    copies: Arc<CopyStream>,
}

/// The adapter of an engine: its inventory and the compatibility identity.
pub struct InventoryAdapter<E: Engine> {
    engine: Arc<E>,
    descriptors: Vec<ComponentDescriptor>,
    /// Each component's counter ([`Component::counter`]).
    counters: Vec<u32>,
    rows: Arc<[RowComponent]>,
    identity: Identity,
    gathered: Option<Gathered>,
}

impl<E: Engine> InventoryAdapter<E> {
    /// `identity` names what stored states depend on (the engine's
    /// [`cache_identity`](Engine::cache_identity)); the adapter adds the
    /// inventory's part.
    pub fn new(engine: Arc<E>, identity: Identity) -> Result<Self, String> {
        if identity.is_empty() {
            return Err("invalid engine adapter configuration".into());
        }
        let inventory = engine.inventory();
        if inventory.context() == 0 || inventory.components().is_empty() {
            return Err("empty engine inventory".into());
        }
        inventory.check()?;
        if inventory.components()[0].counter != 0 {
            return Err("an engine inventory's first component follows the position".into());
        }
        // Chunk-aligned window ranges never wrap the ring, and a capture
        // reads a whole window plus its partial leading chunk while a round's
        // rows past the frontier may already be written.
        let ring = Rows::from(inventory.ring_rows());
        let written = engine.speculation().map_or(1, |s| s.round_rows()).max(1) as Rows;
        for c in inventory.components() {
            let d = &c.descriptor;
            if d.kind != ComponentKind::WindowRows {
                continue;
            }
            if d.rows_per_chunk == 0
                || !ring.is_multiple_of(d.rows_per_chunk)
                || ring < d.window_rows + d.rows_per_chunk - 1 + written
            {
                return Err("the engine's ring cannot hold a window".into());
            }
        }
        let mut identity = identity;
        identity.extend_from_slice(inventory.identity());
        let descriptors = inventory.components().iter().map(|c| c.descriptor).collect();
        let counters = inventory.components().iter().map(|c| c.counter).collect();
        let rows = inventory
            .components()
            .iter()
            .filter(|c| c.descriptor.kind.has_rows())
            .map(|c| RowComponent {
                id: c.descriptor.id,
                window: c.descriptor.kind == ComponentKind::WindowRows,
                counter: c.counter,
            })
            .collect();
        let gathered = match inventory.copies() {
            Transfers::Settled => None,
            Transfers::Gathered(_) if inventory.lends_append_rows() => {
                return Err("an engine with gathered copies cannot lend its rows".into());
            }
            Transfers::Gathered(_)
                if inventory.components().iter().any(|c| {
                    matches!(c.storage, Storage::Pieces { .. } | Storage::Planes { .. })
                }) =>
            {
                return Err("an engine with gathered copies cannot copy pieces or planes".into());
            }
            Transfers::Gathered(launch) => {
                Some(Gathered { launch, copies: Arc::new(CopyStream::new()?) })
            }
        };
        Ok(Self { engine, descriptors, counters, rows, identity, gathered })
    }

    pub(crate) fn inventory(&self) -> &Inventory {
        self.engine.inventory()
    }

    fn component(&self, id: ComponentId) -> CacheResult<Component> {
        self.inventory()
            .component(id)
            .copied()
            .ok_or(CacheError::InvalidArgument("invalid engine component ID"))
    }

    fn ring(&self) -> Rows {
        Rows::from(self.inventory().ring_rows())
    }

    /// Each component's rows: the count of its counter as `count` gives it.
    fn positions_with(&self, count: impl Fn(u32) -> u32) -> Vec<ComponentPosition> {
        self.descriptors
            .iter()
            .zip(&self.counters)
            .map(|(d, &c)| ComponentPosition { id: d.id, valid_rows: Rows::from(count(c)) })
            .collect()
    }

    /// The rows of component `index` the slot holds.
    fn valid_rows(&self, slot: &EngineSlot<E>, index: usize) -> Rows {
        Rows::from(slot.engine.rows(self.counters[index]))
    }

    fn track(&self, tracking: &Arc<Tracking>, load: bool, completion: Completion) -> Completion {
        Completion::new(Box::new(Tracked {
            inner: completion,
            tracking: tracking.clone(),
            load,
            settled: false,
        }))
    }

    /// Submits `copy`, counted in `tracking` until it settles.
    fn submit_with(
        &self,
        tracking: &Arc<Tracking>,
        load: bool,
        copy: impl FnOnce() -> CacheResult<Completion>,
    ) -> CacheResult<Completion> {
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        match copy() {
            Ok(completion) => Ok(Completion::new(Box::new(Tracked {
                inner: completion,
                tracking: tracking.clone(),
                load,
                settled: false,
            }))),
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                if load {
                    tracking.failed.store(true, Ordering::Release);
                }
                Err(error)
            }
        }
    }

    /// The slot may be captured: valid, with no pass or encoding paused.
    fn stable(&self, slot: &EngineSlot<E>) -> CacheResult<()> {
        if !self.is_valid(slot) || slot.paused_prefill() {
            return Err(CacheError::Logic("cannot capture an invalid engine frontier"));
        }
        Ok(())
    }

    /// Copies device `pieces` (in order) into `destination`.
    fn download(
        &self,
        slot: &EngineSlot<E>,
        pieces: Vec<DeviceSlice<'_, u8>>,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if pieces.is_empty() || pieces.len() > 2 {
            return Err(CacheError::Logic("engine rows in more than two pieces"));
        }
        let total: usize = pieces.iter().map(DeviceSlice::len).sum();
        if total != destination.len() {
            return Err(CacheError::InvalidArgument("engine capture size mismatch"));
        }
        let mut runs = Vec::with_capacity(pieces.len());
        let mut offset = 0;
        for piece in pieces {
            let len = piece.len();
            runs.push((piece, destination.sub(offset, len)?));
            offset += len;
        }
        match &self.gathered {
            None => self.download_settled(slot, runs, stream),
            Some(_) => self.download_gathered(slot, runs, stream),
        }
    }

    /// Bytes `offset..offset + destination.len()` of a component the state
    /// assembles from `pieces`: what they cover copied, the rest zeros.
    fn download_pieces(
        &self,
        slot: &EngineSlot<E>,
        pieces: Vec<Piece<'_>>,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let runs = piece_runs(&pieces, offset, destination)?;
        if runs.is_empty() {
            return Ok(Completion::succeeded());
        }
        self.download_settled(slot, runs, stream)
    }

    /// Bytes `offset..` of a component the state reads through the engine
    /// ([`Engine::with_engine_pieces`]): the slot settles first, since the
    /// engine may hold the lock settling takes while it lends the pieces,
    /// and the state's next call waits for the copy (`engine_reads`);
    /// `None` when the engine has none.
    #[allow(clippy::too_many_arguments)]
    fn download_engine_pieces(
        &self,
        slot: &EngineSlot<E>,
        part: u32,
        layer: u32,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> Option<CacheResult<Completion>> {
        let settled = self.settle_slot(slot);
        self.engine.with_engine_pieces(&slot.engine, part, layer, |pieces| {
            settled?;
            let runs = piece_runs(pieces, offset, destination)?;
            if runs.is_empty() {
                return Ok(Completion::succeeded());
            }
            let transfer = transfer(stream, false)?;
            let completion = self.submit_with(&slot.component.tracking, false, || {
                transfer.download_settled(&runs).map_err(hip)
            })?;
            let (read, completion) = SharedCompletion::share(completion);
            slot.component.engine_reads.lock().unwrap_or_else(PoisonError::into_inner).push(read);
            Ok(completion)
        })
    }

    /// Writes `source`, bytes `offset..` of a component the restoring state
    /// assembles from pieces, into the pieces it overlaps, once the engine's
    /// stream finished the state's work; bytes no piece covers are dropped.
    fn upload_pieces(
        &self,
        slot: &mut EngineSlot<E>,
        part: u32,
        layer: u32,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let end = offset + source.len();
        if offset == end {
            return Ok(Completion::succeeded());
        }
        self.settle_restore(&mut slot.component)?;
        let tracking = slot.component.tracking.clone();
        let mut runs = Vec::new();
        let mut previous = 0;
        for piece in slot.engine.pieces_mut(part, layer) {
            let piece_end = piece.offset + piece.bytes.len();
            if piece.offset < previous {
                return Err(CacheError::Logic("engine pieces overlap or are out of order"));
            }
            previous = piece_end;
            let (first, last) = (piece.offset.max(offset), piece_end.min(end));
            if first >= last {
                continue;
            }
            let bytes = piece.bytes.range(first - piece.offset..last - piece.offset);
            runs.push((source.sub(first - offset, last - first)?, bytes));
        }
        if runs.is_empty() {
            return Ok(Completion::succeeded());
        }
        let transfer = transfer(stream, false)?;
        self.submit_with(&tracking, true, || transfer.upload_settled(runs).map_err(hip))
    }

    /// A capture's copy in Gufo's order: the engine's stream is synchronized
    /// on the host first, then the copy runs on the transfer stream with
    /// nothing ordered behind it. The slot's guard keeps later writes behind
    /// the completion (`guard_writes` refuses while it is pending). Joining
    /// the engine's stream after each copy instead would chain a capture's
    /// copies one after another through it.
    fn download_settled(
        &self,
        slot: &EngineSlot<E>,
        runs: Vec<(DeviceSlice<'_, u8>, Region)>,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let transfer = transfer(stream, false)?;
        self.settled_download(slot, || transfer.download_settled(&runs))
    }

    /// Submits `copy` of the slot's device memory, which orders itself
    /// after no stream, once the slot's work settled
    /// ([`download_settled`](Self::download_settled)).
    fn settled_download(
        &self,
        slot: &EngineSlot<E>,
        copy: impl FnOnce() -> Result<Completion, gufo_hip::HipError>,
    ) -> CacheResult<Completion> {
        self.settle_slot(slot)?;
        self.submit_with(&slot.component.tracking, false, || copy().map_err(hip))
    }

    /// Has a valid state with no transfer pending complete its deferred
    /// work (`complete`: a capture's preparation or a commit's
    /// materialization); work queued on the engine's streams is fenced anew,
    /// for the capture's settlement.
    fn complete_deferred(
        &self,
        slot: &mut EngineSlot<E>,
        complete: impl FnOnce(&mut E::State) -> gufo_core::text::Result<bool>,
    ) -> CacheResult<()> {
        if !self.is_valid(slot) || slot.component.pending() {
            return Ok(());
        }
        let queued = complete(&mut slot.engine)
            .map_err(|error| CacheError::Runtime(error.message().to_string()))?;
        if queued && !self.engine.info().calls_end_settled {
            let fence = &mut slot.component.fence;
            if self.engine.with_streams(|stream, sides| fence.record(stream, sides)).is_err() {
                fence.clear();
            }
        }
        Ok(())
    }

    /// Waits until the slot's work finished, for copies that order
    /// themselves after no stream.
    fn settle_slot(&self, slot: &EngineSlot<E>) -> CacheResult<()> {
        // A state between calls of an engine whose calls end settled, or
        // inside a capture, whose proof covers the slot's work: no
        // synchronization per copy.
        if self.engine.info().calls_end_settled
            || slot.component.capture.lock().unwrap_or_else(PoisonError::into_inner).is_some()
        {
            return Ok(());
        }
        // Outside one, the slot's fences where they hold.
        if let Some(settled) = slot.component.fence.settle() {
            return settled.map(drop).map_err(hip);
        }
        self.engine.with_stream(gufo_hip::Stream::synchronize).map_err(hip)
    }

    /// Rows `first..end` of a [`Storage::Planes`] component into the
    /// token-major rows of `destination`: one strided copy per plane, once
    /// the slot's work settled, without the engine's stream or lock.
    #[allow(clippy::too_many_arguments)]
    fn download_planes(
        &self,
        slot: &EngineSlot<E>,
        part: u32,
        layer: u32,
        row_bytes: usize,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if first == end {
            return Ok(Completion::succeeded());
        }
        let planes = slot.engine.planes(part, layer);
        let width = plane_width(row_bytes, planes.len())?;
        let range = first as usize * width..end as usize * width;
        let sources = planes
            .into_iter()
            .map(|plane| (range.end <= plane.len()).then(|| plane.range(range.clone())))
            .collect::<Option<Vec<_>>>()
            .ok_or(CacheError::Logic("engine rows exceed their planes"))?;
        let transfer = transfer(stream, false)?;
        self.settled_download(slot, || {
            transfer.download_interleaved_settled(&sources, destination, width)
        })
    }

    /// Behind the slot's fence while it holds (a capture), otherwise after
    /// the work queued on the engine's stream: gathered when the kernel can
    /// take the runs, otherwise on transfer streams.
    fn download_gathered(
        &self,
        slot: &EngineSlot<E>,
        runs: Vec<(DeviceSlice<'_, u8>, Region)>,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let tracking = &slot.component.tracking;
        if let Some(fence) = slot.component.fence.holding() {
            if let Some(queue) = &slot.component.capture_gather {
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                if let Some(gathered) = queue.queue_fenced(runs.clone(), fence) {
                    return Ok(self.track(tracking, false, gathered));
                }
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
            }
            // The slot's fenced work, waited for on the host: the copies
            // below are ordered after no stream.
            Settled::after(fence).map_err(hip)?;
            return self.download_runs(slot, runs, stream, None);
        }
        if let Some(queue) = &slot.component.gather {
            tracking.pending.fetch_add(1, Ordering::AcqRel);
            if let Some(gathered) = queue.queue(runs.len(), |batch| batch.download(runs.clone())) {
                return Ok(self.track(tracking, false, gathered));
            }
            tracking.pending.fetch_sub(1, Ordering::AcqRel);
        }
        self.engine.with_stream(|home| self.download_runs(slot, runs, stream, Some(home)))
    }

    /// Copies runs, both pieces of a wrapped range among them, on the
    /// transfer stream with one completion: after `home`'s queued work, or
    /// settled.
    fn download_runs(
        &self,
        slot: &EngineSlot<E>,
        runs: Vec<(DeviceSlice<'_, u8>, Region)>,
        stream: &mut dyn CacheStream,
        home: Option<&gufo_hip::Stream>,
    ) -> CacheResult<Completion> {
        if runs.is_empty() {
            return Err(CacheError::Logic("no engine rows"));
        }
        let transfer = transfer(stream, true)?;
        self.submit_with(&slot.component.tracking, false, || {
            match home {
                Some(home) => transfer.download_pieces(&runs, home),
                None => transfer.download_settled(&runs),
            }
            .map_err(hip)
        })
    }

    /// Copies `source` into the byte ranges `pieces` (in order) of the
    /// device buffer of component `part`, `layer` of a restoring slot;
    /// `total` is the buffer's size where it is fixed.
    #[allow(clippy::too_many_arguments)]
    fn upload(
        &self,
        slot: &mut EngineSlot<E>,
        part: u32,
        layer: u32,
        pieces: &[std::ops::Range<usize>],
        total: Option<usize>,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if pieces.iter().map(|range| range.len()).sum::<usize>() != source.len() {
            return Err(CacheError::InvalidArgument("engine restore size mismatch"));
        }
        let tracking = slot.component.tracking.clone();
        if self.gathered.is_some() {
            if let Some(queue) = slot.component.gather.clone() {
                let gathered = Self::restore_runs(slot, part, layer, total, pieces, source)?;
                let count = gathered.len();
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                if let Some(gathered) = queue.queue(count, |batch| batch.upload(gathered)) {
                    return Ok(self.track(&tracking, true, gathered));
                }
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
            }
            let runs = Self::restore_runs(slot, part, layer, total, pieces, source)?;
            return self.upload_runs(&tracking, runs, stream);
        }
        let on_engine = transfer(stream, false)?.on_engine();
        // Beside decode (a lease on the copy engine) or for an engine whose
        // calls end settled: settled copies without the engine's lock;
        // otherwise in the engine stream's order.
        if on_engine || self.engine.info().calls_end_settled {
            self.settle_restore(&mut slot.component)?;
            let runs = Self::restore_runs(slot, part, layer, total, pieces, source)?;
            let transfer = transfer(stream, false)?;
            return self
                .submit_with(&tracking, true, || transfer.upload_settled(runs).map_err(hip));
        }
        let runs = Self::restore_runs(slot, part, layer, total, pieces, source)?;
        self.upload_runs(&tracking, runs, stream)
    }

    /// `source` against the ranges `pieces` of the device buffer of
    /// component `part`, `layer` (of `total` bytes, where fixed), in order.
    fn restore_runs<'a>(
        slot: &'a mut EngineSlot<E>,
        part: u32,
        layer: u32,
        total: Option<usize>,
        pieces: &[std::ops::Range<usize>],
        source: &Region,
    ) -> CacheResult<Vec<(Region, DeviceSliceMut<'a, u8>)>> {
        let buffer = slot
            .engine
            .device_mut(part, layer)
            .filter(|buffer| total.is_none_or(|total| buffer.len() == total))
            .ok_or(CacheError::Logic("engine state lacks a component"))?;
        restore_runs(buffer, pieces, source)
    }

    /// Uploads runs ordered after the engine's stream with one completion:
    /// a single run from host pages or rows another slot lends, both pieces
    /// of a wrapped window range (never lent) from host pages.
    fn upload_runs(
        &self,
        tracking: &Arc<Tracking>,
        mut runs: Vec<(Region, DeviceSliceMut<'_, u8>)>,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let transfer = transfer(stream, self.gathered.is_some())?;
        let single = match runs.len() {
            0 => return Err(CacheError::Logic("no engine rows")),
            1 => runs.pop(),
            _ => None,
        };
        self.submit_with(tracking, true, || {
            self.engine.with_stream(|home| {
                match single {
                    Some((source, destination)) => transfer.upload(&source, destination, home),
                    None => transfer.upload_pieces(runs, home),
                }
                .map_err(hip)
            })
        })
    }

    /// Rows `first..end` of token-major `source` into the planes of a
    /// restoring slot's [`Storage::Planes`] component: one strided copy per
    /// plane once the engine's stream settled for the restore, without its
    /// lock.
    #[allow(clippy::too_many_arguments)]
    fn upload_planes(
        &self,
        slot: &mut EngineSlot<E>,
        part: u32,
        layer: u32,
        row_bytes: usize,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        self.settle_restore(&mut slot.component)?;
        let tracking = slot.component.tracking.clone();
        let planes = slot.engine.planes_mut(part, layer);
        let width = plane_width(row_bytes, planes.len())?;
        let range = first as usize * width..end as usize * width;
        let targets = planes
            .into_iter()
            .map(|plane| (range.end <= plane.len()).then(|| plane.range(range.clone())))
            .collect::<Option<Vec<_>>>()
            .ok_or(CacheError::Logic("engine rows exceed their planes"))?;
        let transfer = transfer(stream, false)?;
        self.submit_with(&tracking, true, || {
            transfer.upload_interleaved_settled(source, targets, width).map_err(hip)
        })
    }

    /// Before a restore's first copy on the copy engine, which no stream
    /// orders: waits on the host, once per restore, until the engine's
    /// stream finished the work queued so far, this state's included (an
    /// engine whose calls end settled finished it already). Other states
    /// decode meanwhile; later copies take no lock.
    fn settle_restore(&self, component: &mut ComponentSlot<E>) -> CacheResult<()> {
        let restore = component
            .restore
            .as_mut()
            .ok_or(CacheError::Logic("engine load requires an unfailed restore"))?;
        if !restore.settled {
            if !self.engine.info().calls_end_settled {
                self.engine.with_stream(gufo_hip::Stream::synchronize).map_err(hip)?;
            }
            restore.settled = true;
        }
        Ok(())
    }

    fn copy_rows_in_checked(
        &self,
        slot: &mut EngineSlot<E>,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let component = self.component(id)?;
        let d = component.descriptor;
        let restore = slot
            .component
            .restore
            .as_mut()
            .ok_or(CacheError::Logic("engine load requires an unfailed restore"))?;
        let n = restore.expected[id.0 as usize - 1].valid_rows;
        if !d.kind.has_rows()
            || d.row_bytes == 0
            || first > end
            || end > n
            || first < first_chunk_row(&d, n)
            || source.len() != (end - first) as usize * d.row_bytes
        {
            return Err(CacheError::InvalidArgument("invalid engine row restore"));
        }
        let (part, layer, planes) = match component.storage {
            Storage::State { part, layer } => (part, layer, false),
            Storage::Planes { part, layer } => (part, layer, true),
            _ => return Err(CacheError::InvalidArgument("invalid engine row restore")),
        };
        restore.coverage[id.0 as usize - 1]
            .push((first as usize * d.row_bytes, end as usize * d.row_bytes));
        if first == end {
            return Ok(Completion::succeeded());
        }
        if planes {
            return self.upload_planes(slot, part, layer, d.row_bytes, first, end, source, stream);
        }
        let window = d.kind == ComponentKind::WindowRows;
        let pieces = row_pieces(window, self.ring(), d.row_bytes, first, end);
        if slot.engine.device(part, layer).is_none() {
            // Rows the state keeps on the host (tokens).
            let mut bytes = vec![0; source.len()];
            source.copy_to(&mut bytes)?;
            if window || !slot.engine.write_host(part, layer, pieces[0].start, &bytes) {
                return Err(CacheError::Logic("engine state lacks its rows"));
            }
            return Ok(Completion::succeeded());
        }
        self.upload(slot, part, layer, &pieces, None, source, stream)
    }

    fn load_piece(
        &self,
        slot: &mut EngineSlot<E>,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let component = self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = source.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument("invalid engine private piece"));
        }
        let index = id.0 as usize - 1;
        let restore = slot
            .component
            .restore
            .as_mut()
            .ok_or(CacheError::Logic("engine load requires an unfailed restore"))?;
        restore.coverage[index].push((offset, offset + len));
        let (part, layer) = match component.storage {
            Storage::Position { .. } | Storage::Metadata => {
                if len != 0 {
                    source.copy_to(&mut restore.metadata[index][offset..offset + len])?;
                }
                return Ok(Completion::succeeded());
            }
            Storage::Pieces { part, layer } => {
                return self.upload_pieces(slot, part, layer, offset, source, stream);
            }
            Storage::Planes { .. } => {
                return Err(CacheError::InvalidArgument("invalid engine private piece"));
            }
            Storage::State { part, layer } => (part, layer),
        };
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        if slot.engine.device(part, layer).is_none() {
            // Straight from the cache's pages into the state's host copy.
            let mut written = false;
            let engine = &mut slot.engine;
            source.read(&mut |bytes| written = engine.write_host(part, layer, offset, bytes))?;
            if !written {
                return Err(CacheError::Logic("engine state lacks a private component"));
            }
            return Ok(Completion::succeeded());
        }
        let piece = offset..offset + len;
        self.upload(slot, part, layer, std::slice::from_ref(&piece), Some(total), source, stream)
    }
}

impl<E: Engine> Adapter for InventoryAdapter<E> {
    type Slot = EngineSlot<E>;

    /// Not restoring or failed, and holding a frontier, or the guard copies
    /// rows out of an engine that allows it (`IsValid`:
    /// `guarding || session->IsValid()`).
    fn is_valid(&self, slot: &EngineSlot<E>) -> bool {
        slot.component.restore.is_none()
            && !slot.component.failed()
            && ((E::GUARD_READS_AFTER_FAILURE && slot.component.guarding())
                || !slot.engine.needs_reset())
    }

    fn backing_plan(&self, ram_bytes: usize) -> Vec<BackingClass> {
        backing_plan(ram_bytes)
    }

    fn cost(&self) -> Option<gufo_cache::CostEstimate> {
        self.inventory().cost_estimate()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            continuation: true,
            persistent_encoding: true,
            shared_restore: false,
            grid_on_pass_ends: false,
        }
    }

    fn components(&self) -> &[ComponentDescriptor] {
        &self.descriptors
    }

    fn compatibility_identity(&self) -> Identity {
        self.identity.clone()
    }

    fn create_slot(&self, guard: SlotGuard<EngineSlot<E>>) -> CacheResult<EngineSlot<E>> {
        let mut slot = EngineSlot::create(&*self.engine)
            .map_err(|e| CacheError::Runtime(e.message().to_string()))?;
        if let Some(gathered) = &self.gathered {
            let home = Arc::new(EngineHome(Arc::clone(&self.engine)));
            slot.component.gather = Some(Arc::new(
                GatherQueue::new(home, gathered.launch).map_err(CacheError::Runtime)?,
            ));
            slot.component.capture_gather = Some(Arc::new(
                GatherQueue::new(gathered.copies.clone(), gathered.launch)
                    .map_err(CacheError::Runtime)?,
            ));
        }
        slot.component.guard = Some(SlotGuardHandle {
            guard,
            rows: self.rows.clone(),
            context: self.inventory().context(),
            ring: self.inventory().ring_rows(),
        });
        Ok(slot)
    }

    fn positions(&self, slot: &EngineSlot<E>) -> Vec<ComponentPosition> {
        self.positions_with(|c| slot.engine.rows(c))
    }

    /// The engine's forwards: every `chunk_rows` rows, a remainder of at
    /// most `tail_rows` joining the forward before it.
    fn plan_prefill(&self, _slot: &EngineSlot<E>, first: Rows, end: Rows) -> Vec<Rows> {
        let info = self.engine.info();
        let chunk = info.chunk_rows.max(1) as Rows;
        let tail = info.tail_rows as Rows;
        if end > Rows::from(self.inventory().context()) {
            return Vec::new();
        }
        let mut first = first.min(end);
        let mut result = Vec::new();
        while first < end {
            let remaining = end - first;
            first += if remaining <= chunk + tail { remaining } else { chunk };
            result.push(first);
        }
        result
    }

    /// Every component of an in-pass checkpoint stands at the boundary, as
    /// after a pass to it.
    fn prefill_checkpoint_positions(
        &self,
        slot: &EngineSlot<E>,
        boundary: Rows,
    ) -> Vec<ComponentPosition> {
        if self.engine.info().in_pass_checkpoints == InPassCheckpoints::None
            || !self.is_valid(slot)
            || slot.component.pending()
            || boundary <= Rows::from(slot.engine.position())
            || boundary > Rows::from(self.inventory().context())
        {
            return Vec::new();
        }
        self.positions_with(|c| slot.engine.rows_at(c, boundary as u32))
    }

    fn begin_restore(
        &self,
        slot: &mut EngineSlot<E>,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        slot.component.fence.clear();
        if slot.component.busy() {
            return Err(CacheError::Logic("engine slot is not ready for execution"));
        }
        if positions.len() != self.descriptors.len() {
            return Err(CacheError::InvalidArgument("incomplete engine restore positions"));
        }
        let mut ordered = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let mut matching = positions.iter().filter(|p| p.id == d.id);
            match (matching.next(), matching.next()) {
                (Some(p), None) => ordered.push(*p),
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "missing or duplicate engine frontier",
                    ));
                }
            }
        }
        let target = ordered[0].valid_rows;
        if target > Rows::from(self.inventory().context()) {
            return Err(CacheError::InvalidArgument("engine frontier exceeds context"));
        }
        // Every component of a counter stands at one count, the position's
        // components at the target.
        let mut counters: Vec<Option<u32>> = vec![None; self.inventory().counters()];
        counters[0] = Some(target as u32);
        for (p, &c) in ordered.iter().zip(&self.counters) {
            let rows = u32::try_from(p.valid_rows).ok();
            match &mut counters[c as usize] {
                Some(count) if Some(*count) == rows => {}
                slot @ None if rows.is_some_and(|r| r <= target as u32) => *slot = rows,
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "inconsistent engine component frontiers",
                    ));
                }
            }
        }
        // A counter no component follows stands at none.
        let counters: Vec<u32> = counters.into_iter().map(Option::unwrap_or_default).collect();
        // Guard all ranges while the original state is still readable; a
        // refusal leaves execution valid.
        guard_rows(slot, 0, Rows::from(self.inventory().context()))?;
        slot.begin_component_restore(target as u32, &counters)
            .map_err(|error| CacheError::Runtime(error.message().to_string()))?;
        let metadata = self
            .inventory()
            .components()
            .iter()
            .map(|c| match c.storage {
                Storage::Position { .. } | Storage::Metadata => vec![0; c.descriptor.state_bytes],
                Storage::State { .. } | Storage::Pieces { .. } | Storage::Planes { .. } => {
                    Vec::new()
                }
            })
            .collect();
        slot.component.restore = Some(Restore {
            expected: ordered,
            coverage: vec![Vec::new(); self.descriptors.len()],
            metadata,
            settled: false,
        });
        Ok(())
    }

    /// The state finishes what its components still owe (fenced anew when
    /// that queued work); then the slot's work is settled once for the
    /// capture (`BorrowRowsView`'s proof), which the capture's copies and the
    /// rows it borrows rely on until the cache drops the scope: through the
    /// slot's fences while they hold, without the engine's lock and other
    /// states' work, else the engine's stream under its lock. An engine whose
    /// calls end settled needs the proof only to lend, and gathered copies
    /// order themselves behind the fence.
    fn begin_capture(&self, slot: &mut EngineSlot<E>) -> CacheResult<CaptureScope> {
        let settled_calls = self.engine.info().calls_end_settled;
        self.complete_deferred(slot, EngineState::prepare_capture)?;
        if !self.inventory().lends_append_rows() && (settled_calls || self.gathered.is_some()) {
            return Ok(CaptureScope::default());
        }
        let settled = match slot.component.fence.settle() {
            Some(settled) => settled,
            None => self.engine.with_stream(Settled::new),
        }
        .map_err(hip)?;
        let capture = Arc::clone(&slot.component.capture);
        *capture.lock().unwrap_or_else(PoisonError::into_inner) = Some(settled);
        Ok(CaptureScope::new(CaptureEnd(capture)))
    }

    /// The state's deferred work, at the commit of a frontier the cache
    /// captures beside the next admission; that capture's
    /// [`begin_capture`](Self::begin_capture) then waits only for the fence.
    fn materialize_frontier(&self, slot: &mut EngineSlot<E>) -> CacheResult<()> {
        self.complete_deferred(slot, EngineState::materialize_frontier)
    }

    fn capture_private(
        &self,
        slot: &EngineSlot<E>,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if destination.len() != self.component(id)?.descriptor.state_bytes {
            return Err(CacheError::InvalidArgument("incorrect engine private buffer size"));
        }
        self.capture_private_piece(slot, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        slot: &EngineSlot<E>,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        self.stable(slot)?;
        let component = self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = destination.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument("invalid engine private piece"));
        }
        let (part, layer) = match component.storage {
            Storage::Position { version } => {
                let metadata = encode_metadata(version, slot.engine.position(), total);
                destination.copy_from(&metadata[offset..offset + len])?;
                return Ok(Completion::succeeded());
            }
            Storage::Metadata => {
                let metadata = slot
                    .engine
                    .metadata()
                    .map_err(|e| CacheError::Runtime(e.message().to_string()))?;
                let piece = metadata
                    .get(offset..offset + len)
                    .filter(|_| metadata.len() == total)
                    .ok_or(CacheError::Logic("engine metadata of the wrong size"))?;
                destination.copy_from(piece)?;
                return Ok(Completion::succeeded());
            }
            Storage::Pieces { part, layer } => {
                let pieces = slot.engine.pieces(part, layer);
                return self.download_pieces(slot, pieces, offset, destination, stream);
            }
            Storage::Planes { .. } => {
                return Err(CacheError::InvalidArgument("invalid engine private piece"));
            }
            Storage::State { part, layer } => (part, layer),
        };
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        match slot.engine.device(part, layer) {
            Some(source) if source.len() == total => {
                self.download(slot, vec![source.range(offset..offset + len)], destination, stream)
            }
            Some(_) => Err(CacheError::Logic("engine state lacks a private component")),
            None => {
                if let Some(copied) =
                    self.download_engine_pieces(slot, part, layer, offset, destination, stream)
                {
                    return copied;
                }
                let mut read = false;
                destination
                    .write(&mut |bytes| read = slot.engine.read_host(part, layer, offset, bytes))?;
                if !read {
                    return Err(CacheError::Logic("engine state lacks a private component"));
                }
                Ok(Completion::succeeded())
            }
        }
    }

    fn copy_rows_out(
        &self,
        slot: &EngineSlot<E>,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if !self.is_valid(slot) {
            return Err(CacheError::Logic("cannot read an invalid engine slot"));
        }
        let component = self.component(id)?;
        let d = component.descriptor;
        if !d.kind.has_rows()
            || d.row_bytes == 0
            || first > end
            || end > self.valid_rows(slot, id.0 as usize - 1)
            || destination.len() != (end - first) as usize * d.row_bytes
        {
            return Err(CacheError::InvalidArgument("invalid engine row capture"));
        }
        let (part, layer) = match component.storage {
            Storage::State { part, layer } => (part, layer),
            Storage::Planes { part, layer } => {
                return self.download_planes(
                    slot,
                    part,
                    layer,
                    d.row_bytes,
                    first,
                    end,
                    destination,
                    stream,
                );
            }
            _ => return Err(CacheError::InvalidArgument("invalid engine row capture")),
        };
        let window = d.kind == ComponentKind::WindowRows;
        // Rows past the frontier (lookahead, drafts) may already be written,
        // each evicting the ring slot's earlier position.
        if window && !slot.engine.holds_rows(first as u32, end as u32) {
            return Err(CacheError::InvalidArgument("engine window rows left the ring"));
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        let pieces = row_pieces(window, self.ring(), d.row_bytes, first, end);
        let Some(buffer) = slot.engine.device(part, layer) else {
            // Rows the state keeps on the host (tokens).
            let mut bytes = vec![0; destination.len()];
            if window || !slot.engine.read_host(part, layer, pieces[0].start, &mut bytes) {
                return Err(CacheError::Logic("engine state lacks its rows"));
            }
            destination.copy_from(&bytes)?;
            return Ok(Completion::succeeded());
        };
        if pieces.iter().any(|range| range.end > buffer.len()) {
            return Err(CacheError::InvalidArgument("invalid engine row capture"));
        }
        let sources = pieces.into_iter().map(|range| buffer.range(range)).collect();
        self.download(slot, sources, destination, stream)
    }

    /// Append rows of an engine that lends them, at their device addresses
    /// (`BorrowRowsView`): settled by the capture's proof, otherwise by a
    /// synchronization of the engine's stream for this borrow.
    fn borrow_rows_view(
        &self,
        slot: &EngineSlot<E>,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Option<Region> {
        if !self.inventory().lends_append_rows() {
            return None;
        }
        let component = self.component(id).ok()?;
        let d = component.descriptor;
        let Storage::State { part, layer } = component.storage else {
            return None;
        };
        if d.kind != ComponentKind::AppendRows
            || self.stable(slot).is_err()
            || first >= end
            || end > self.valid_rows(slot, id.0 as usize - 1)
        {
            return None;
        }
        let range = first as usize * d.row_bytes..end as usize * d.row_bytes;
        let rows = slot.engine.device(part, layer).filter(|rows| range.end <= rows.len())?;
        let rows = rows.range(range);
        let capture = slot.component.capture.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(settled) = capture.as_ref() {
            return DeviceRows::lend(rows, settled).ok();
        }
        drop(capture);
        let settled = match slot.component.fence.settle() {
            Some(settled) => settled,
            None => self.engine.with_stream(Settled::new),
        }
        .ok()?;
        DeviceRows::lend(rows, &settled).ok()
    }

    fn copy_rows_in(
        &self,
        slot: &mut EngineSlot<E>,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        slot.component.fence.clear();
        if slot.component.restore.is_none() || slot.component.failed {
            return Err(CacheError::Logic("engine load requires an unfailed restore"));
        }
        let result = self.copy_rows_in_checked(slot, id, first, end, source, stream);
        if result.is_err() {
            slot.component.failed = true;
        }
        result
    }

    fn load_private(
        &self,
        slot: &mut EngineSlot<E>,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        slot.component.fence.clear();
        if slot.component.restore.is_none() || slot.component.failed {
            return Err(CacheError::Logic("engine load requires an unfailed restore"));
        }
        let size = self.component(id).map(|c| c.descriptor.state_bytes);
        if size.ok() != Some(source.len()) {
            slot.component.failed = true;
            return Err(CacheError::InvalidArgument("incorrect engine private buffer size"));
        }
        self.load_private_piece(slot, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        slot: &mut EngineSlot<E>,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        slot.component.fence.clear();
        if slot.component.restore.is_none() || slot.component.failed {
            return Err(CacheError::Logic("engine load requires an unfailed restore"));
        }
        let result = self.load_piece(slot, id, offset, source, stream);
        if result.is_err() {
            slot.component.failed = true;
        }
        result
    }

    fn validate(
        &self,
        slot: &mut EngineSlot<E>,
        positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        slot.component.fence.clear();
        let Some(restore) = slot.component.restore.take() else {
            return Err(CacheError::Logic("engine validation requires an active restore"));
        };
        let refused = |slot: &mut EngineSlot<E>, restore: Restore| {
            slot.component.restore = Some(restore);
            slot.component.failed = true;
            Ok(false)
        };
        if slot.component.failed()
            || slot.component.pending()
            || positions.len() != restore.expected.len()
        {
            return refused(slot, restore);
        }
        for (i, expected) in restore.expected.iter().enumerate() {
            let d = &self.descriptors[i];
            let n = expected.valid_rows;
            let (begin, end) = if d.kind.has_rows() {
                (first_chunk_row(d, n) as usize * d.row_bytes, n as usize * d.row_bytes)
            } else {
                (0, d.state_bytes)
            };
            if positions.iter().filter(|p| *p == expected).count() != 1
                || !covered(restore.coverage[i].clone(), begin, end)
            {
                return refused(slot, restore);
            }
        }
        let target = restore.expected[0].valid_rows;
        let mut engine_metadata: &[u8] = &[];
        for (component, bytes) in self.inventory().components().iter().zip(&restore.metadata) {
            match component.storage {
                Storage::Position { version } => match decode_metadata(bytes) {
                    Some((v, position)) if v == version && Rows::from(position) == target => {}
                    _ => return refused(slot, restore),
                },
                Storage::Metadata => engine_metadata = bytes,
                Storage::State { .. } | Storage::Pieces { .. } | Storage::Planes { .. } => {}
            }
        }
        if !slot.engine.finish_restore(target as u32, engine_metadata) {
            return refused(slot, restore);
        }
        Ok(true)
    }

    fn invalidate(&self, slot: &mut EngineSlot<E>) -> bool {
        invalidate_slot(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_round_trips() {
        let bytes = encode_metadata(1, 1031, 16);
        assert_eq!(bytes[..8], [1, 0, 0, 0, 7, 4, 0, 0]);
        assert!(bytes[8..].iter().all(|&b| b == 0));
        assert_eq!(decode_metadata(&bytes), Some((1, 1031)));
    }

    #[test]
    fn coverage_needs_every_byte() {
        assert!(covered(vec![(4, 8), (0, 4)], 0, 8));
        assert!(covered(vec![(0, 6), (2, 8)], 0, 8));
        assert!(!covered(vec![(0, 3), (4, 8)], 0, 8));
        assert!(!covered(vec![(0, 7)], 0, 8));
        assert!(covered(Vec::new(), 0, 0));
        // Window rows start at their first chunk.
        assert!(covered(vec![(64, 128)], 64, 128));
        assert!(!covered(vec![(64, 128)], 0, 128));
    }

    #[test]
    fn window_ranges_wrap_the_ring_in_two_pieces() {
        assert_eq!(row_pieces(false, 0, 4, 3, 5), vec![12..20]);
        assert_eq!(row_pieces(true, 8, 4, 3, 5), vec![12..20]);
        assert_eq!(row_pieces(true, 8, 4, 6, 10), vec![24..32, 0..8]);
        assert_eq!(row_pieces(true, 8, 4, 8, 10), vec![0..8]);
    }

    /// A failed or cancelled step leaves the state needing a reset, but the
    /// guard still copies out the rows checkpoints borrow before a write or
    /// the reset replaces them (`CaptureDuringGuard` of Gufo's Flash-Next
    /// and Qwen4 adapters). Refused, the rows were retired, and with them
    /// the conversation's checkpoints after a cancelled speculative stream.
    mod guarded_reads {
        use std::sync::OnceLock;

        use gufo_cache::MutationGuard;
        use gufo_core::text::{Result, TextRunnerState};
        use gufo_ext_llm::{
            DecodeLane, Embedding, EngineInfo, EngineResources, FrontierRow, ImagesPrompt,
            NoImages, PassInput, PassProgress, PromptFormat, Tokenizer,
        };
        use gufo_hip::Stream;

        use super::*;

        /// An engine of one append-row component that runs nothing; `READS`
        /// is its [`Engine::GUARD_READS_AFTER_FAILURE`].
        struct Fake<const READS: bool> {
            info: EngineInfo,
            inventory: Inventory,
        }

        /// A state whose last step failed or was cancelled until its reset.
        #[derive(Default)]
        struct State {
            position: u32,
            failed: bool,
        }

        impl EngineState for State {
            fn position(&self) -> u32 {
                self.position
            }

            fn frontier(&mut self) -> Result<FrontierRow<'_>> {
                unreachable!("no selection")
            }

            fn has_paused_pass(&self) -> bool {
                false
            }

            fn invalidate(&mut self) {
                self.failed = true;
            }

            fn needs_reset(&self) -> bool {
                self.failed
            }

            fn reset(&mut self) -> Result<()> {
                *self = Self::default();
                Ok(())
            }

            fn device(&self, _: u32, _: u32) -> Option<DeviceSlice<'_, u8>> {
                None
            }

            fn device_mut(&mut self, _: u32, _: u32) -> Option<DeviceSliceMut<'_, u8>> {
                None
            }

            fn begin_restore(&mut self, _: u32, _: &[u32]) -> Result<()> {
                Ok(())
            }

            fn finish_restore(&mut self, _: u32, _: &[u8]) -> bool {
                false
            }
        }

        impl<const READS: bool> Engine for Fake<READS> {
            type State = State;
            type Images = NoImages;

            const GUARD_READS_AFTER_FAILURE: bool = READS;

            fn info(&self) -> &EngineInfo {
                &self.info
            }

            fn resources(&self) -> EngineResources {
                EngineResources::default()
            }

            fn tokenizer(&self) -> &dyn Tokenizer {
                unreachable!("no text")
            }

            fn prompt_format(&self) -> &dyn PromptFormat<ImagesPrompt<Self>> {
                unreachable!("no text")
            }

            fn inventory(&self) -> &Inventory {
                &self.inventory
            }

            fn cache_identity(&self) -> Vec<u8> {
                vec![1]
            }

            fn new_state(&self) -> Result<State> {
                Ok(State::default())
            }

            fn begin_pass(
                &self,
                _: &mut State,
                _: PassInput<'_, Embedding<Self>>,
                _: usize,
            ) -> Result<PassProgress> {
                unreachable!("no passes")
            }

            fn resume_pass(&self, _: &mut State) -> Result<PassProgress> {
                unreachable!("no passes")
            }

            fn decode(&self, _: &mut [DecodeLane<'_, State>]) -> Vec<Result<()>> {
                unreachable!("no decoding")
            }

            fn with_stream<T>(&self, _: impl FnOnce(&Stream) -> T) -> T {
                unreachable!("no device work")
            }
        }

        /// Records whether the adapter could read the slot whenever the
        /// guard ran, as the cache's preservation copies it then.
        #[derive(Default)]
        struct Probe<const READS: bool> {
            adapter: OnceLock<Arc<InventoryAdapter<Fake<READS>>>>,
            readable: Mutex<Vec<bool>>,
        }

        impl<const READS: bool> Probe<READS> {
            fn record(&self, slot: &EngineSlot<Fake<READS>>) {
                let readable = self.adapter.get().is_some_and(|a| a.is_valid(slot));
                self.readable.lock().unwrap().push(readable);
            }

            fn take(&self) -> Vec<bool> {
                std::mem::take(&mut *self.readable.lock().unwrap())
            }
        }

        impl<const READS: bool> MutationGuard<EngineSlot<Fake<READS>>> for Probe<READS> {
            fn before_overwrite(
                &self,
                slot: &EngineSlot<Fake<READS>>,
                _: ComponentId,
                _: Rows,
                _: Rows,
            ) -> CacheResult<()> {
                self.record(slot);
                Ok(())
            }

            fn before_release(
                &self,
                slot: &EngineSlot<Fake<READS>>,
                _: ComponentId,
                _: Rows,
                _: Rows,
            ) {
                self.record(slot);
            }
        }

        /// Runs a failed state through a guarded write and an invalidation;
        /// returns what the guard could read at each.
        fn guarded_reads<const READS: bool>() -> (Vec<bool>, Vec<bool>) {
            let mut inventory = Inventory::new(64, 1);
            inventory.append_rows(0, 0, 16, 16);
            let info = EngineInfo { max_context: 64, max_batch: 1, ..EngineInfo::default() };
            let engine = Arc::new(Fake::<READS> { info, inventory });
            let adapter = Arc::new(InventoryAdapter::new(engine, vec![1]).unwrap());
            let probe = Arc::new(Probe::<READS>::default());
            assert!(probe.adapter.set(Arc::clone(&adapter)).is_ok());
            let mut slot = adapter.create_slot(probe.clone()).unwrap();
            slot.engine.position = 32;
            assert!(adapter.is_valid(&slot));
            // A step failed or was cancelled.
            slot.engine.failed = true;
            assert!(!adapter.is_valid(&slot));
            // A write to a state awaiting its reset guards every row first.
            slot.engine_mut().unwrap();
            let write = probe.take();
            assert!(!adapter.is_valid(&slot), "the guard left the state readable");
            // Invalidation releases the rows before the reset.
            TextRunnerState::invalidate(&mut slot);
            let release = probe.take();
            assert_eq!(slot.engine.position, 0);
            assert!(adapter.is_valid(&slot));
            (write, release)
        }

        #[test]
        fn a_state_needing_a_reset_reads_while_the_guard_copies_its_rows() {
            let (write, release) = guarded_reads::<true>();
            assert_eq!(write, [true], "the guard could not copy the rows a write replaces");
            assert_eq!(release, [true], "the guard could not copy the rows a reset releases");
        }

        /// Engines whose reference adapter has no guard exemption (DeepSeek
        /// V4 Flash's `ds4_session_coherent`) keep retiring the rows.
        #[test]
        fn without_the_opt_in_the_guard_cannot_read_a_failed_state() {
            let (write, release) = guarded_reads::<false>();
            assert_eq!(write, [false]);
            assert_eq!(release, [false]);
        }
    }
}
