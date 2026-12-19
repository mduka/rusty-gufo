//! A runner state: the engine's state inside its cache slot, with what the
//! host keeps beside it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::{
    Completion, CompletionSignal, ComponentId, ComponentPosition, Result as CacheResult, Rows,
    SlotGuard, TransferResult,
};
use gufo_core::text::{self, Error, Result, Token};
use gufo_ext_llm::{Embedding, Engine, EngineState, ImageInput, ImagesPrompt, RowWant};

use gufo_hip::cache_backing::Settled;

use crate::gather::{CaptureFence, GatherQueue};

pub(crate) type Job<E> = <<E as Engine>::Images as ImageInput>::Job;

/// A prefill step paused at a yield of the image encoder or of the pass
/// (`PrefillYield`), or at its in-pass boundary. It holds what the step
/// carries on: the engine state keeps its paused pass, the encoder job its
/// residual stream.
pub(crate) struct PausedPrefill<E: Engine> {
    pub(crate) offset: usize,
    pub(crate) consumed: usize,
    pub(crate) decode_ready: bool,
    pub(crate) tokens: Vec<Token>,
    /// The request's prompt, kept when the step yields before its pass.
    pub(crate) prompt: Option<Vec<Token>>,
    pub(crate) lookahead: Vec<Token>,
    pub(crate) boundaries: Vec<u32>,
    pub(crate) groups: usize,
    pub(crate) stage: Stage<E>,
}

pub(crate) enum Stage<E: Engine> {
    /// Encoding image `image`, between two of its blocks.
    Encoding { image: usize, job: Job<E> },
    /// Before the next image or the pass: after an image's last block, the
    /// encoder's yield.
    Encoded,
    /// The pass, between two layer groups.
    Pass,
    /// The pass, at one of its in-pass boundaries: the state reads as the
    /// component state there.
    Boundary,
}

/// Decayed means of a state's recent speculation rounds: the tokens each
/// emitted and its wall time.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RoundRate {
    pub(crate) tokens: f64,
    pub(crate) seconds: f64,
    pub(crate) measured: bool,
}

/// Outstanding transfers of a slot and whether a load failed
/// (`State::pending`, `State::failed`).
#[derive(Debug, Default)]
pub(crate) struct Tracking {
    pub(crate) pending: AtomicUsize,
    pub(crate) failed: AtomicBool,
}

/// Bookkeeping of a restore in progress (`State::{restoring, expected,
/// coverage, metadata}`).
#[derive(Debug)]
pub(crate) struct Restore {
    pub(crate) expected: Vec<ComponentPosition>,
    pub(crate) coverage: Vec<Vec<(usize, usize)>>,
    /// The loaded bytes of each metadata component, empty for the others.
    pub(crate) metadata: Vec<Vec<u8>>,
    /// The engine's stream finished this state's work before the restore's
    /// first copy on the copy engine.
    pub(crate) settled: bool,
}

/// A row component the guard covers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowComponent {
    pub(crate) id: ComponentId,
    /// It holds window rows in the ring.
    pub(crate) window: bool,
    /// The state's count its rows follow (zero: the position).
    pub(crate) counter: u32,
}

pub(crate) struct SlotGuardHandle<E: Engine> {
    pub(crate) guard: SlotGuard<EngineSlot<E>>,
    pub(crate) rows: Arc<[RowComponent]>,
    pub(crate) context: u32,
    /// Rows of the window components' ring.
    pub(crate) ring: u32,
}

impl<E: Engine> Clone for SlotGuardHandle<E> {
    fn clone(&self) -> Self {
        Self {
            guard: self.guard.clone(),
            rows: Arc::clone(&self.rows),
            context: self.context,
            ring: self.ring,
        }
    }
}

/// The component side of a slot.
pub(crate) struct ComponentSlot<E: Engine> {
    /// The slot's guard, with the row components it covers; `None` until
    /// the adapter makes the state a slot.
    pub(crate) guard: Option<SlotGuardHandle<E>>,
    pub(crate) tracking: Arc<Tracking>,
    pub(crate) restore: Option<Restore>,
    /// A restore or a load failed before submission; cleared by
    /// invalidation.
    pub(crate) failed: bool,
    /// The guard copies rows out (`CaptureDuringGuard`): they stay readable
    /// while a failed or cancelled step leaves the state needing a reset.
    pub(crate) guarding: AtomicBool,
    /// With gathered transfers: the slot's copies waiting for a gather on
    /// the engine's stream and, for captures, on the adapter's copy stream.
    pub(crate) gather: Option<Arc<GatherQueue>>,
    pub(crate) capture_gather: Option<Arc<GatherQueue>>,
    /// The slot's work on the engine's stream, fenced at the end of its last
    /// runner call.
    pub(crate) fence: CaptureFence,
    /// While a capture of an engine that lends its append rows holds the
    /// slot: the proof that the engine's stream finished the slot's work,
    /// which the capture's copies and lent rows rely on.
    pub(crate) capture: Arc<Mutex<Option<Settled>>>,
    /// Copies of memory the engine lent for the state
    /// ([`Engine::with_engine_pieces`]), such as a boundary's executor
    /// storage: the state's next runner call or invalidation waits for
    /// them first, after which the engine may reuse that memory.
    pub(crate) engine_reads: Mutex<Vec<Arc<SharedCompletion>>>,
}

impl<E: Engine> Default for ComponentSlot<E> {
    fn default() -> Self {
        Self {
            guard: None,
            tracking: Arc::default(),
            restore: None,
            failed: false,
            guarding: AtomicBool::new(false),
            gather: None,
            capture_gather: None,
            fence: CaptureFence::default(),
            capture: Arc::default(),
            engine_reads: Mutex::default(),
        }
    }
}

impl<E: Engine> ComponentSlot<E> {
    pub(crate) fn pending(&self) -> bool {
        self.tracking.pending.load(Ordering::Acquire) != 0
    }

    pub(crate) fn failed(&self) -> bool {
        self.failed || self.tracking.failed.load(Ordering::Acquire)
    }

    /// The guard is copying rows out ([`Guarding`]).
    pub(crate) fn guarding(&self) -> bool {
        self.guarding.load(Ordering::Relaxed)
    }

    /// Restoring, failed or with a transfer in flight (`RequireIdle`).
    pub(crate) fn busy(&self) -> bool {
        self.restoring_or_failed() || self.pending()
    }

    /// Between `begin_restore` and its validation, or failed until
    /// invalidated.
    pub(crate) fn restoring_or_failed(&self) -> bool {
        self.restore.is_some() || self.failed()
    }

    /// Waits for the copies of memory the engine lent for the state
    /// (`BoundaryScope`).
    pub(crate) fn settle_engine_reads(&self) {
        let reads =
            std::mem::take(&mut *self.engine_reads.lock().unwrap_or_else(PoisonError::into_inner));
        for read in reads {
            read.wait();
        }
    }
}

/// A completion the cache holds and the slot shares, to wait for it before
/// the engine reuses the memory it reads (`State::Job`).
pub(crate) struct SharedCompletion(Mutex<SharedState>);

struct SharedState {
    completion: Option<Completion>,
    result: Option<TransferResult>,
}

impl SharedCompletion {
    /// `completion` shared: the slot keeps the result, the cache the signal.
    pub(crate) fn share(completion: Completion) -> (Arc<Self>, Completion) {
        let shared =
            Arc::new(Self(Mutex::new(SharedState { completion: Some(completion), result: None })));
        (Arc::clone(&shared), Completion::new(Box::new(Shared(shared))))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SharedState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn ready(&self) -> bool {
        let state = self.lock();
        state.result.is_some() || state.completion.as_ref().is_some_and(Completion::ready)
    }

    fn wait(&self) -> TransferResult {
        let mut state = self.lock();
        if let Some(result) = state.result {
            return result;
        }
        let result = state.completion.take().map_or(TransferResult::Failed, |mut c| c.wait());
        state.result = Some(result);
        result
    }
}

/// The cache's side of a [`SharedCompletion`].
struct Shared(Arc<SharedCompletion>);

impl CompletionSignal for Shared {
    fn ready(&self) -> bool {
        self.0.ready()
    }

    fn wait(&mut self) -> TransferResult {
        self.0.wait()
    }
}

/// One cache slot's engine state and the request's bookkeeping beside it.
pub struct EngineSlot<E: Engine> {
    pub(crate) engine: E::State,
    /// What the sampler of the request decoding from this state needs of
    /// each next row.
    pub(crate) want: RowWant,
    /// The frontier's head was computed for the current request's want.
    pub(crate) head_fresh: bool,
    /// False for an `ignore_eos` request.
    pub(crate) stop_at_eos: bool,
    /// The current prompt's images, and the embeddings of those that
    /// prefill has reached but not yet passed, by image index.
    pub(crate) images: Option<Arc<ImagesPrompt<E>>>,
    pub(crate) embeddings: BTreeMap<usize, Arc<Embedding<E>>>,
    /// A prefill step waiting at a yield or its boundary; the state takes no
    /// other work until it ends.
    pub(crate) paused: Option<PausedPrefill<E>>,
    /// What the current request's rounds have yielded.
    pub(crate) round_rate: RoundRate,
    /// The position where the current request's answer began.
    pub(crate) answer_start: u32,
    pub(crate) component: ComponentSlot<E>,
    /// A changed adapter selection whose continuation reset is still owed
    /// (`ContinuationFrontier::reset_selection`): a failed reset leaves it
    /// for the next install.
    pub(crate) reset_selection: bool,
}

impl<E: Engine> Drop for EngineSlot<E> {
    fn drop(&mut self) {
        // What the engine lent the state stays until copied, and every
        // borrower of this state's rows is preserved or retired before its
        // rows go (`~State`).
        self.component.settle_engine_reads();
        release_rows(self);
    }
}

impl<E: Engine> EngineSlot<E> {
    /// A slot with a new engine state at position zero.
    pub(crate) fn create(engine: &E) -> Result<Self> {
        Ok(Self {
            engine: engine.new_state()?,
            want: RowWant::Full,
            head_fresh: false,
            stop_at_eos: true,
            images: None,
            embeddings: BTreeMap::new(),
            paused: None,
            round_rate: RoundRate::default(),
            answer_start: 0,
            component: ComponentSlot::default(),
            reset_selection: false,
        })
    }

    pub fn engine(&self) -> &E::State {
        &self.engine
    }

    /// The engine state, for driving the engine directly (tests). Calls the
    /// slot's guard for every row first: the caller may write any of them.
    pub fn engine_mut(&mut self) -> Result<&mut E::State> {
        self.component.fence.clear();
        guard_writes(self, 0, usize::MAX)?;
        Ok(&mut self.engine)
    }

    /// A pass or an encoding waits between its pieces: the state cannot be
    /// captured. A step at its in-pass boundary can.
    pub(crate) fn paused_prefill(&self) -> bool {
        self.paused.as_ref().is_some_and(|p| !matches!(p.stage, Stage::Boundary))
            || self.engine.has_paused_pass()
    }

    /// No paused step, and the frontier's head belongs to no request.
    pub(crate) fn clear_pause(&mut self) {
        self.paused = None;
        self.head_fresh = false;
    }

    /// Before a component restore's loads (`BeginRestore`).
    pub(crate) fn begin_component_restore(
        &mut self,
        position: u32,
        counters: &[u32],
    ) -> Result<()> {
        self.engine.begin_restore(position, counters)?;
        self.clear_pause();
        Ok(())
    }

    /// The prompt ends at the state's position. Rates of earlier requests
    /// describe other text.
    pub(crate) fn start_answer(&mut self) {
        self.round_rate = RoundRate::default();
        self.answer_start = self.engine.position();
    }

    /// What a slot starts with when the cache binds it to a request
    /// (`BindComponentState`): what the engine learned from the previous
    /// request's text and the answer's bookkeeping begin anew. The prompt's
    /// images and the stop policy are the request's, set before.
    pub(crate) fn bind(&mut self) {
        self.clear_pause();
        self.engine.rebind();
        self.round_rate = RoundRate::default();
        self.answer_start = 0;
        self.want = RowWant::Full;
    }

    /// Refuses work while a prefill step waits at a yield, and on a cache
    /// slot that is restoring or failed (`GetSession`).
    pub(crate) fn require_unpaused(&self) -> Result<()> {
        if self.paused.is_some() {
            return Err(Error::logic("engine state waits inside a prefill step"));
        }
        if self.component.restoring_or_failed() {
            return Err(Error::logic("engine slot is not ready for execution"));
        }
        Ok(())
    }
}

impl<E: Engine> text::TextRunnerState for EngineSlot<E> {
    fn invalidate(&mut self) {
        // The engine may reuse what it lent once the state leaves its
        // boundary.
        self.component.settle_engine_reads();
        self.component.fence.clear();
        // A cache slot resets at once; a pending transfer defers that to the
        // cache.
        if self.component.guard.is_some() && invalidate_slot(self) {
            return;
        }
        self.engine.invalidate();
        self.clear_pause();
    }

    fn set_cancellation_check(&mut self, check: Option<text::CancellationCheck>) {
        self.engine.set_cancellation_check(check);
    }

    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.stop_at_eos = stop_at_eos;
        Ok(())
    }

    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.engine.state_account()
    }

    /// The state's bytes as the engine measures them; nothing beside them.
    fn measured_resources(&self) -> text::TextRunnerMeasuredResources {
        let bytes = self.engine.allocated_bytes();
        text::TextRunnerMeasuredResources {
            per_request_state_bytes: bytes,
            temporary_scratch_bytes: bytes.map(|_| 0),
        }
    }
}

/// Keeps the slot readable while the guard copies its rows out
/// (`CaptureDuringGuard`): a step that failed or was cancelled leaves the
/// state needing a reset, but the rows its writes did not reach are intact,
/// and checkpoints borrowing them are preserved instead of retired.
struct Guarding<'a> {
    flag: &'a AtomicBool,
    previous: bool,
}

impl<'a> Guarding<'a> {
    fn new(flag: &'a AtomicBool) -> Self {
        Self { previous: flag.swap(true, Ordering::Relaxed), flag }
    }
}

impl Drop for Guarding<'_> {
    fn drop(&mut self) {
        self.flag.store(self.previous, Ordering::Relaxed);
    }
}

/// Calls the guard before rows `first..end` change: every row component's
/// rows, and for window components the positions one ring earlier, whose
/// ring slots the writes take.
pub(crate) fn guard_rows<E: Engine>(
    slot: &EngineSlot<E>,
    first: Rows,
    end: Rows,
) -> CacheResult<()> {
    let Some(handle) = slot.component.guard.clone() else {
        return Ok(());
    };
    let end = end.min(Rows::from(handle.context));
    if first >= end {
        return Ok(());
    }
    let _guarding = Guarding::new(&slot.component.guarding);
    let ring = Rows::from(handle.ring);
    let all = first == 0 && end == Rows::from(handle.context);
    for row in handle.rows.iter() {
        if row.counter != 0 && !all {
            // Rows of a count of their own: from where the count stands or
            // a write from `first` leaves it, to where one through `end`
            // takes it.
            let at = |position: Rows| Rows::from(slot.engine.rows_at(row.counter, position as u32));
            let from = Rows::from(slot.engine.rows(row.counter)).min(at(first));
            if from < at(end) {
                handle.guard.before_overwrite(slot, row.id, from, at(end))?;
            }
            continue;
        }
        handle.guard.before_overwrite(slot, row.id, first, end)?;
        // A ring slot held the position one ring earlier.
        if row.window && ring != 0 && end > ring {
            handle.guard.before_overwrite(slot, row.id, first.saturating_sub(ring), end - ring)?;
        }
    }
    Ok(())
}

/// Called before a pass writes rows `first..end` of `slot` (`BeforeWrite`);
/// a state awaiting its reset guards every row first (`BeforeReset`). A
/// state the adapter did not create has nothing to guard.
pub(crate) fn guard_writes<E: Engine>(
    slot: &EngineSlot<E>,
    first: usize,
    end: usize,
) -> Result<()> {
    let Some(handle) = &slot.component.guard else {
        return Ok(());
    };
    if slot.component.busy() {
        return Err(Error::logic("engine slot is not ready for execution"));
    }
    let (first, end) =
        if slot.engine.needs_reset() { (0, handle.context as usize) } else { (first, end) };
    guard_rows(slot, first as Rows, end as Rows).map_err(Error::from)
}

/// Preserves or retires every borrower before the rows are released
/// (`Release`); cannot refuse.
pub(crate) fn release_rows<E: Engine>(slot: &EngineSlot<E>) {
    let Some(handle) = slot.component.guard.clone() else {
        return;
    };
    let _guarding = Guarding::new(&slot.component.guarding);
    for row in handle.rows.iter() {
        handle.guard.before_release(slot, row.id, 0, Rows::from(handle.context));
    }
}

/// `Invalidate`: false without changing the slot while a transfer is
/// pending or a step waits at its in-pass boundary (a consumer reads that
/// frontier); otherwise the rows are released, the state reset to an empty
/// frontier and the guard told. A failed reset marks the slot failed.
pub(crate) fn invalidate_slot<E: Engine>(slot: &mut EngineSlot<E>) -> bool {
    slot.component.fence.clear();
    if slot.component.pending()
        || slot.paused.as_ref().is_some_and(|p| matches!(p.stage, Stage::Boundary))
    {
        return false;
    }
    release_rows(slot);
    if slot.engine.reset().is_err() {
        slot.component.failed = true;
        return false;
    }
    slot.clear_pause();
    slot.component.failed = false;
    slot.component.restore = None;
    slot.component.tracking.failed.store(false, Ordering::Release);
    if let Some(handle) = slot.component.guard.clone() {
        handle.guard.after_reset();
    }
    true
}
