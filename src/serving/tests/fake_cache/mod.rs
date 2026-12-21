//! The component cache of the serving tests without a device
//! (`tests/cli/fake_cache_resources.hpp`): host-memory backing for an
//! adapter, and [`ObservedAdapter`], gufo-cache's fake adapter whose slot
//! also carries a fake runner's own fields (the C++ tests' `ObservedAdapter`
//! and `FakeState`).
//!
//! The observed slot holds the fake's slot behind a guard that does
//! nothing and calls the cache's guard itself, before the same appends,
//! restores and releases the fake's slot would guard: the cache's guard
//! takes the observed slot, which the inner slot cannot name.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;

use gufo_cache::adapter::{BackingClass, MutationGuard, SlotGuard};
use gufo_cache::resources::{CanCapture, CaptureBuffer, CaptureStorage, CopyRows};
use gufo_cache::testing::{DRAFT, FakeAdapter, FakeSlot, FakeStream, TARGET};
use gufo_cache::{
    Adapter, AssignedBacking, Capabilities, Completion, ComponentDescriptor, ComponentId,
    ComponentPosition, HostMemory, Identity, Payload, PayloadRequest, Region, ResourceCategory,
    ResourceCharge, ResourceLedger, ResourceReservation, Rows, SlotLease, Stream, TransferResult,
};
use gufo_core::text::{ComponentCacheResources, Token};

pub type DynAdapter<S> = dyn Adapter<Slot = S>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Host backing of [`make_fake_cache_resources`] (`FakeCacheOptions`).
#[derive(Clone)]
pub struct FakeCacheOptions {
    pub private_blocks: usize,
    pub row_backing_bytes: usize,
    pub total_row_bytes: usize,
    /// Idle work (another thread than the creating one) gets no transfer
    /// stream while this is set.
    pub defer_idle: Option<Arc<AtomicBool>>,
    pub captures: Option<Arc<AtomicUsize>>,
    /// `can_capture` tells whether free blocks hold every request.
    pub check_capacity: bool,
    /// Restores may copy beside decode, as on a copy engine.
    pub restore_beside_decode: bool,
}

impl Default for FakeCacheOptions {
    fn default() -> Self {
        Self {
            private_blocks: 128,
            row_backing_bytes: 16,
            total_row_bytes: 2048 * 16,
            defer_idle: None,
            captures: None,
            check_capacity: false,
            restore_beside_decode: true,
        }
    }
}

struct Block {
    pool: ResourceCharge,
    region: Region,
    private_state: bool,
}

/// One allocated block: committed on finish, or assigned backing of
/// borrowed rows.
struct BlockStorage {
    reservation: ResourceReservation,
    owner: Region,
    request: PayloadRequest,
}

impl<S: Send + 'static> CaptureStorage<DynAdapter<S>> for BlockStorage {
    fn finish(self: Box<Self>) -> gufo_cache::Result<Payload> {
        let mut reservation = self.reservation;
        Payload::committed(reservation.convert()?, self.owner)
    }

    fn borrow(
        self: Box<Self>,
        lease: &mut SlotLease<DynAdapter<S>>,
        source: Option<Region>,
    ) -> gufo_cache::Result<Payload> {
        let bytes = self.owner.prefix(self.request.bytes)?;
        let rows = lease.borrow(
            self.request.component,
            self.request.first,
            self.request.end,
            AssignedBacking { reservation: self.reservation, owner: self.owner, bytes },
            source,
        )?;
        Payload::borrowed(rows)
    }
}

/// Host-memory backing for an adapter, so serving tests run the component
/// cache without a device. Physical backing commits once, before any
/// request, as fixed blocks of one allocation (adjacent blocks join);
/// assigned owners account for the whole block.
pub fn make_fake_cache_resources<A: Adapter>(
    ledger: &ResourceLedger,
    adapter: Arc<A>,
    options: FakeCacheOptions,
) -> gufo_cache::Result<ComponentCacheResources<A::Slot>> {
    let row_backing = options.total_row_bytes;
    let row_bytes = options.row_backing_bytes;
    let row_blocks = row_backing / row_bytes;
    let memory = HostMemory::zeroed(row_backing + options.private_blocks * 64);
    let mut blocks = Vec::with_capacity(row_blocks + options.private_blocks);
    for i in 0..row_blocks + options.private_blocks {
        let private_state = i >= row_blocks;
        let size = if private_state { 64 } else { row_bytes };
        let offset =
            if private_state { row_backing + (i - row_blocks) * 64 } else { i * row_bytes };
        let pool = ledger.reserve(ResourceCategory::BackingFree, size)?.convert()?;
        blocks.push(Block {
            pool,
            region: Region::of(memory.clone(), offset, size)?,
            private_state,
        });
    }
    let blocks = Arc::new(blocks);
    let foreground: ThreadId = std::thread::current().id();
    let defer_idle = options.defer_idle.clone();
    let captures = options.captures.clone();
    let allocate_blocks = blocks.clone();
    let capacity_blocks = blocks.clone();
    let can_capture: Option<CanCapture> = options.check_capacity.then(|| {
        Arc::new(move |requests: &[PayloadRequest]| {
            let mut assigned = vec![false; capacity_blocks.len()];
            requests.iter().all(|request| {
                let found = capacity_blocks.iter().enumerate().position(|(i, block)| {
                    !assigned[i]
                        && request.bytes <= block.region.len()
                        && (request.category == ResourceCategory::PrivateState)
                            == block.private_state
                        && block
                            .pool
                            .info()
                            .is_ok_and(|info| info.category == ResourceCategory::BackingFree)
                });
                found.inspect(|&i| assigned[i] = true).is_some()
            })
        }) as CanCapture
    });
    let copy_observed_rows: CopyRows =
        Arc::new(|source: &Region, destination: &Region, stream: &mut dyn Stream| {
            let fake = stream
                .downcast_mut::<FakeStream>()
                .ok_or(gufo_cache::Error::InvalidArgument("fake copy needs a fake stream"))?;
            let (source, destination) = (source.clone(), destination.clone());
            fake.submit(move || match source.to_vec() {
                Ok(bytes) if destination.copy_from(&bytes).is_ok() => TransferResult::Succeeded,
                _ => TransferResult::Failed,
            })
        });
    Ok(ComponentCacheResources {
        owner: Some(blocks.clone()),
        adapter: adapter as Arc<DynAdapter<A::Slot>>,
        stream: Arc::new(move || {
            if defer_idle.as_ref().is_some_and(|defer| defer.load(Ordering::Relaxed))
                && std::thread::current().id() != foreground
            {
                return None;
            }
            Some(Box::new(FakeStream::delayed()) as Box<dyn Stream>)
        }),
        allocate: Arc::new(move |request: &PayloadRequest| {
            for block in allocate_blocks.iter() {
                if request.bytes > block.region.len()
                    || (request.category == ResourceCategory::PrivateState) != block.private_state
                {
                    continue;
                }
                // Occupied blocks are normal, not allocation failures.
                if block
                    .pool
                    .info()
                    .is_ok_and(|info| info.category != ResourceCategory::BackingFree)
                {
                    continue;
                }
                let Ok(reservation) = block.pool.reserve_backing(request.category) else {
                    continue;
                };
                if let Some(captures) = &captures {
                    captures.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(CaptureBuffer::new(
                    block.region.clone(),
                    Box::new(BlockStorage {
                        reservation,
                        owner: block.region.clone(),
                        request: *request,
                    }),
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
        restore_beside_decode: options.restore_beside_decode,
        reserve_backing: None,
        short_grow_ahead: None,
        backing_activity: None,
        can_capture,
        commit_backing: None,
        pinned_bytes: None,
        copy_observed_rows: Some(copy_observed_rows),
        backing_metrics: None,
        backing_limit: None,
        transfer_batch_size: 4,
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

/// What an [`ObservedAdapter`] reports to its test.
pub trait Observer: Send + Sync + 'static {
    fn slot_created(&self) {}

    /// An invalidation; `executed` when the slot held rows (assigning a
    /// cold slot also resets it).
    fn invalidated(&self, _executed: bool) {}

    /// A capture of the private state began (`CapturePrivatePiece` at offset
    /// zero), in a slot whose request has `label`.
    fn private_captured(&self, _label: Token) {}

    fn restore_began(&self) {}

    /// A restore copies rows `[first, ..)` in (`CopyRowsIn`), on the thread
    /// that runs the restore's copies.
    fn rows_copied_in(&self, _first: Rows) {}
}

/// A fake runner's fields in its slot.
pub trait SlotFields: Send + 'static {
    /// Forgets what the invalidated slot executed.
    fn reset(&mut self);

    /// The label of the request the slot serves, for captures; zero when
    /// the runner has none.
    fn label(&self) -> Token {
        0
    }
}

/// A slot of the fake adapter that is also a fake runner's state.
pub struct ObservedSlot<F: SlotFields> {
    slot: FakeSlot,
    guard: SlotGuard<ObservedSlot<F>>,
    adapter: Arc<FakeAdapter>,
    observer: Arc<dyn Observer>,
    pub fields: F,
}

/// The inner slot's guard: the observed slot guards for it.
struct NoGuard;

impl MutationGuard<FakeSlot> for NoGuard {
    fn before_overwrite(
        &self,
        _slot: &FakeSlot,
        _id: ComponentId,
        _first: Rows,
        _end: Rows,
    ) -> gufo_cache::Result<()> {
        Ok(())
    }

    fn before_release(&self, _slot: &FakeSlot, _id: ComponentId, _first: Rows, _end: Rows) {}
}

fn rows_of(positions: &[ComponentPosition], id: ComponentId) -> Rows {
    positions.iter().find(|p| p.id == id).map_or(0, |p| p.valid_rows)
}

impl<F: SlotFields> ObservedSlot<F> {
    /// The target and draft rows the slot holds.
    fn rows(&self) -> (Rows, Rows) {
        let positions = self.adapter.positions(&self.slot);
        (rows_of(&positions, TARGET), rows_of(&positions, DRAFT))
    }

    /// Target rows: the executed tokens.
    pub fn position(&self) -> usize {
        self.rows().0 as usize
    }

    /// The hash of the restored or executed recurrent state.
    pub fn recurrent_hash(&self) -> u64 {
        self.adapter.recurrent_hash(&self.slot)
    }

    pub fn target(&self) -> Vec<Token> {
        self.slot.target()
    }

    /// Execution of `tokens` on both components.
    pub fn append(&mut self, tokens: &[Token]) -> gufo_cache::Result<()> {
        let guard = self.guard.clone();
        let (target, draft) = self.rows();
        let added = tokens.len() as Rows;
        guard.before_overwrite(self, TARGET, 0, target + added)?;
        guard.before_overwrite(self, DRAFT, 0, draft + added)?;
        self.adapter.append(&mut self.slot, tokens, tokens)
    }

    fn release_rows(&self) {
        let (target, draft) = self.rows();
        if target != 0 {
            self.guard.before_release(self, TARGET, 0, target);
        }
        if draft != 0 {
            self.guard.before_release(self, DRAFT, 0, draft);
        }
    }

    /// The adapter's invalidation (`ObservedAdapter::Invalidate`): false
    /// while a transfer is pending, else an empty valid slot whose fields
    /// are reset.
    pub fn invalidate(&mut self) -> bool {
        let executed = self.rows().0 != 0;
        self.observer.invalidated(executed);
        self.release_rows();
        if !self.slot.invalidate() {
            return false;
        }
        self.guard.after_reset();
        self.fields.reset();
        true
    }
}

impl<F: SlotFields> Drop for ObservedSlot<F> {
    fn drop(&mut self) {
        self.release_rows();
    }
}

type MakeFields<F> = Box<dyn Fn() -> F + Send + Sync>;

/// Gufo-cache's fake adapter with observers, whose slots carry `F`.
pub struct ObservedAdapter<F> {
    inner: Arc<FakeAdapter>,
    observer: Arc<dyn Observer>,
    fields: MakeFields<F>,
}

impl<F: SlotFields + Default> ObservedAdapter<F> {
    pub fn new(inner: FakeAdapter, observer: Arc<dyn Observer>) -> Self {
        Self::with_fields(inner, observer, F::default)
    }
}

impl<F: SlotFields> ObservedAdapter<F> {
    /// New slots take `fields()`.
    pub fn with_fields(
        inner: FakeAdapter,
        observer: Arc<dyn Observer>,
        fields: impl Fn() -> F + Send + Sync + 'static,
    ) -> Self {
        Self { inner: Arc::new(inner), observer, fields: Box::new(fields) }
    }

    pub fn inner(&self) -> &FakeAdapter {
        &self.inner
    }
}

impl<F: SlotFields> Adapter for ObservedAdapter<F> {
    type Slot = ObservedSlot<F>;

    fn is_valid(&self, slot: &Self::Slot) -> bool {
        self.inner.is_valid(&slot.slot)
    }

    fn execution_complete(&self, slot: &Self::Slot) -> bool {
        self.inner.execution_complete(&slot.slot)
    }

    fn backing_plan(&self, ram_bytes: usize) -> Vec<BackingClass> {
        self.inner.backing_plan(ram_bytes)
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn components(&self) -> &[ComponentDescriptor] {
        self.inner.components()
    }

    fn compatibility_identity(&self) -> Identity {
        self.inner.compatibility_identity()
    }

    fn create_slot(&self, guard: SlotGuard<Self::Slot>) -> gufo_cache::Result<Self::Slot> {
        self.observer.slot_created();
        let slot = self.inner.create_slot(Arc::new(NoGuard))?;
        Ok(ObservedSlot {
            slot,
            guard,
            adapter: self.inner.clone(),
            observer: self.observer.clone(),
            fields: (self.fields)(),
        })
    }

    fn positions(&self, slot: &Self::Slot) -> Vec<ComponentPosition> {
        self.inner.positions(&slot.slot)
    }

    fn materialize_frontier(&self, slot: &mut Self::Slot) -> gufo_cache::Result<()> {
        self.inner.materialize_frontier(&mut slot.slot)
    }

    fn plan_prefill(&self, slot: &Self::Slot, first: Rows, end: Rows) -> Vec<Rows> {
        self.inner.plan_prefill(&slot.slot, first, end)
    }

    fn prefill_checkpoint_positions(
        &self,
        slot: &Self::Slot,
        boundary: Rows,
    ) -> Vec<ComponentPosition> {
        self.inner.prefill_checkpoint_positions(&slot.slot, boundary)
    }

    fn begin_restore(
        &self,
        slot: &mut Self::Slot,
        positions: &[ComponentPosition],
    ) -> gufo_cache::Result<()> {
        self.observer.restore_began();
        // All preservation runs while the old rows remain readable.
        let guard = slot.guard.clone();
        let (target, draft) = slot.rows();
        guard.before_overwrite(slot, TARGET, 0, target.max(rows_of(positions, TARGET)))?;
        guard.before_overwrite(slot, DRAFT, 0, draft.max(rows_of(positions, DRAFT)))?;
        self.inner.begin_restore(&mut slot.slot, positions)
    }

    fn begin_shared_restore(
        &self,
        slot: &mut Self::Slot,
        positions: &[ComponentPosition],
        sources: &[gufo_cache::RestoreSource],
    ) -> gufo_cache::Result<Vec<gufo_cache::RestoredRows>> {
        self.observer.restore_began();
        let guard = slot.guard.clone();
        let (target, draft) = slot.rows();
        guard.before_overwrite(slot, TARGET, 0, target.max(rows_of(positions, TARGET)))?;
        guard.before_overwrite(slot, DRAFT, 0, draft.max(rows_of(positions, DRAFT)))?;
        self.inner.begin_shared_restore(&mut slot.slot, positions, sources)
    }

    fn capture_private(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.observer.private_captured(slot.fields.label());
        self.inner.capture_private(&slot.slot, id, destination, stream)
    }

    fn capture_private_piece(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        if offset == 0 {
            self.observer.private_captured(slot.fields.label());
        }
        self.inner.capture_private_piece(&slot.slot, id, offset, destination, stream)
    }

    fn copy_rows_out(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.inner.copy_rows_out(&slot.slot, id, first, end, destination, stream)
    }

    fn borrow_rows_view(
        &self,
        slot: &Self::Slot,
        id: ComponentId,
        first: Rows,
        end: Rows,
    ) -> Option<Region> {
        self.inner.borrow_rows_view(&slot.slot, id, first, end)
    }

    fn copy_rows_in(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.observer.rows_copied_in(first);
        self.inner.copy_rows_in(&mut slot.slot, id, first, end, source, stream)
    }

    fn load_private(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.inner.load_private(&mut slot.slot, id, source, stream)
    }

    fn load_private_piece(
        &self,
        slot: &mut Self::Slot,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn Stream,
    ) -> gufo_cache::Result<Completion> {
        self.inner.load_private_piece(&mut slot.slot, id, offset, source, stream)
    }

    fn validate(
        &self,
        slot: &mut Self::Slot,
        positions: &[ComponentPosition],
    ) -> gufo_cache::Result<bool> {
        self.inner.validate(&mut slot.slot, positions)
    }

    fn invalidate(&self, slot: &mut Self::Slot) -> bool {
        slot.invalidate()
    }
}

/// What a checkpoint restores besides the adapter's rows, by the recurrent
/// hash of the state that reached it (the C++ fakes' `Remember` and
/// `Recall`).
pub struct Frontiers<T> {
    by_hash: Mutex<HashMap<u64, T>>,
}

impl<T> Default for Frontiers<T> {
    fn default() -> Self {
        Self { by_hash: Mutex::new(HashMap::new()) }
    }
}

impl<T: Clone + Default> Frontiers<T> {
    pub fn remember(&self, hash: u64, frontier: &T) {
        lock(&self.by_hash).insert(hash, frontier.clone());
    }

    /// The frontier of the state with this hash; empty for one never
    /// executed.
    pub fn recall(&self, hash: u64) -> T {
        lock(&self.by_hash).get(&hash).cloned().unwrap_or_default()
    }
}
