//! The component-cache adapter of Gemma 4 sessions (the extension's
//! `continuation_adapter.{hpp,cpp}` and `continuation_hooks.hpp`).
//!
//! A checkpoint is: the tokens and every global layer's K and V rows as
//! append rows (256 rows per chunk), every sliding layer's K and V rows as
//! window rows (64 rows per chunk; a continuation reads the last
//! `sliding_window - 1`, which the session's ring holds), and as private
//! state the frontier logits, the frontier hidden state (the MTP drafter's
//! input) and the image records. The drafter reads the target's cache, so
//! speculative decoding adds no components. Component order, sizes, byte
//! layouts and the identity the adapter appends are the extension's, so Rust
//! and C++ share a disk cache directory.
//!
//! The adapter's slot is the runner's [`Gemma4State`]. Captures copy their
//! rows; the adapter lends none. The extension's executor calls the slot's
//! guard before each forward through installed hooks; here the runner calls
//! it before every engine call that writes rows ([`guard_writes`]), for
//! those rows and the ring slots they evict. A slot's device copies gather
//! into one kernel launch on the model's stream (`GatherQueue`, the
//! extension's `CopyRuns` batch): a copy that finds no gather of the slot
//! copying and nothing queued on the model's stream launches the batch at
//! once; otherwise the batch launches at the first wait or when full. The
//! kernel reads the descriptors in place from pinned host memory. Copies
//! the gather cannot take (pageable pages, unaligned ranges) use gufo-hip
//! transfer streams ordered after the model's stream; a window range that
//! wraps the ring copies its second piece on a stream of its own.
//!
//! A capture gathers as the extension does: on the adapter's copy stream,
//! which waits, GPU side, only for the slot's own writes. The runner fences
//! each slot's work at the end of every call on it ([`CaptureFence`]); while
//! that fence holds, the slot's gathers queue on the copy stream behind it,
//! with no model lock, and copies the gather cannot take wait for the fence
//! on the host. Restores stay inline on the model's stream: their gathers
//! would queue behind decode graphs.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use gufo_cache::{
    Adapter, BackingClass, Capabilities, Completion, CompletionSignal, ComponentDescriptor,
    ComponentId, ComponentKind, ComponentPosition, Error as CacheError, Identity, Region,
    Result as CacheResult, Rows, SlotGuard, Stream as CacheStream, TransferResult, first_chunk_row,
};
use gufo_gemma4_kernels as k;
use gufo_hip::cache_backing::{CopyRuns, Settled, TransferPool, TransferStream};
use gufo_hip::{DeviceSlice, DeviceSliceMut, Stream, StreamFence};

use crate::config::Config;
use crate::engine::{ImageSpan, Model, Session, SpeculativeStats};
use crate::executor::SPLIT_ROWS;
use crate::runner::Gemma4State;
use crate::snapshot::Held;
use crate::tokenizer::TokenId;

/// Image records a checkpoint holds (`kContinuationImages`). A session with
/// more is not captured: a restore that dropped records would prefill again
/// from the first image it lacks.
pub const CONTINUATION_IMAGES: usize = 1024;
/// Global rows share 256-row chunks. Window chunks of 64 rows bound each
/// checkpoint's private tail to 63 sliding rows (31B: 52 MB, 26B: 13 MB).
const GLOBAL_CHUNK_ROWS: Rows = 256;
const WINDOW_CHUNK_ROWS: Rows = 64;
/// One image record: u32 offset, u32 rows, 32-byte identity.
const IMAGE_RECORD_BYTES: usize = 40;
/// `sizeof(Metadata)`: version, position, images, reserved, then
/// [`CONTINUATION_IMAGES`] image records.
pub const METADATA_BYTES: usize = 16 + CONTINUATION_IMAGES * IMAGE_RECORD_BYTES;
/// The component layout version the identity names (2: 1,024 image
/// records).
const LAYOUT_VERSION: u32 = 2;
/// Streams for the second piece of window ranges that wrap the ring: more
/// than one transfer batch of the cache (16) holds at once.
const WRAP_STREAMS: usize = 32;
/// How long a wrapped copy waits for one of those streams.
const WRAP_STREAM_WAIT: Duration = Duration::from_secs(10);

/// What a component holds (`ContinuationPart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Tokens,
    Key,
    Value,
    Logits,
    Hidden,
    Metadata,
}

/// One continuation component (`ContinuationComponent`); its ID is its
/// index plus one.
#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub descriptor: ComponentDescriptor,
    pub part: Part,
    pub layer: u32,
}

/// The components of a model with `key_widths` and `vocab` (the adapter
/// constructor's inventory): tokens, then K and V of every layer (window
/// rows for sliding layers), then logits, hidden state and metadata.
pub fn layout(c: &Config, key_widths: &[u32], vocab: u32) -> Vec<Component> {
    let mut components = Vec::new();
    let mut add = |part: Part, layer: u32, mut descriptor: ComponentDescriptor| {
        descriptor.id = ComponentId(components.len() as u32 + 1);
        descriptor.layout_version = 1;
        components.push(Component {
            descriptor,
            part,
            layer,
        });
    };
    add(
        Part::Tokens,
        0,
        ComponentDescriptor::append(0, 1, size_of::<TokenId>(), GLOBAL_CHUNK_ROWS),
    );
    let window = Rows::from(c.sliding_window.saturating_sub(1));
    for l in 0..c.num_layers {
        for part in [Part::Key, Part::Value] {
            let width = if part == Part::Key {
                key_widths[l as usize]
            } else {
                c.kv_dim(l)
            };
            let row = width as usize * 2;
            add(
                part,
                l,
                if c.is_sliding(l) {
                    ComponentDescriptor::window(0, 1, row, WINDOW_CHUNK_ROWS, window)
                } else {
                    ComponentDescriptor::append(0, 1, row, GLOBAL_CHUNK_ROWS)
                },
            );
        }
    }
    add(
        Part::Logits,
        0,
        ComponentDescriptor::private(0, 1, vocab as usize * 4),
    );
    add(
        Part::Hidden,
        0,
        ComponentDescriptor::private(0, 1, c.hidden_size as usize * 4),
    );
    add(
        Part::Metadata,
        0,
        ComponentDescriptor::private(0, 1, METADATA_BYTES),
    );
    components
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

/// `Metadata` of a session at `position` with `images` (at most
/// [`CONTINUATION_IMAGES`]): version 1, the position, the image count, a
/// reserved word, then the image records, zeros after the last.
pub fn encode_metadata(position: u32, images: &[ImageSpan]) -> CacheResult<Vec<u8>> {
    if images.len() > CONTINUATION_IMAGES {
        return Err(CacheError::InvalidArgument(
            "a Gemma 4 checkpoint holds at most 1024 images",
        ));
    }
    let mut bytes = vec![0; METADATA_BYTES];
    put_u32(&mut bytes, 0, 1);
    put_u32(&mut bytes, 4, position);
    put_u32(&mut bytes, 8, images.len() as u32);
    for (i, image) in images.iter().enumerate() {
        let at = 16 + i * IMAGE_RECORD_BYTES;
        put_u32(&mut bytes, at, image.offset);
        put_u32(&mut bytes, at + 4, image.rows);
        bytes[at + 8..at + IMAGE_RECORD_BYTES].copy_from_slice(&image.identity);
    }
    Ok(bytes)
}

/// The image records of a restored `Metadata` for a checkpoint of `n`
/// tokens; `None` when the block is not a valid one (`Validate`).
pub fn decode_metadata(bytes: &[u8], n: Rows) -> Option<Vec<ImageSpan>> {
    if bytes.len() != METADATA_BYTES {
        return None;
    }
    let (version, position, count) = (get_u32(bytes, 0), get_u32(bytes, 4), get_u32(bytes, 8));
    if version != 1 || Rows::from(position) != n || count as usize > CONTINUATION_IMAGES {
        return None;
    }
    let mut images = Vec::with_capacity(count as usize);
    let mut previous_end = 0u64;
    for i in 0..count as usize {
        let at = 16 + i * IMAGE_RECORD_BYTES;
        let mut identity = [0; 32];
        identity.copy_from_slice(&bytes[at + 8..at + IMAGE_RECORD_BYTES]);
        let image = ImageSpan {
            offset: get_u32(bytes, at),
            rows: get_u32(bytes, at + 4),
            identity,
        };
        let end = u64::from(image.offset) + u64::from(image.rows);
        if image.rows == 0 || u64::from(image.offset) < previous_end || end > n {
            return None;
        }
        previous_end = end;
        images.push(image);
    }
    Some(images)
}

/// Writes bytes `[offset, offset + bytes.len())` of `values` in
/// little-endian order into `bytes`: whole values in one pass, as the
/// extension's `memcpy`, a partial value at either end byte by byte.
fn load_f32_bytes(values: &[f32], offset: usize, bytes: &mut [u8]) {
    let mut at = offset;
    let mut out = bytes;
    let within = at % 4;
    if within != 0 && !out.is_empty() {
        let take = (4 - within).min(out.len());
        out[..take].copy_from_slice(&values[at / 4].to_le_bytes()[within..within + take]);
        at += take;
        out = &mut out[take..];
    }
    let (words, tail) = out.as_chunks_mut::<4>();
    let first = at / 4;
    let last = first + words.len();
    for (word, value) in words.iter_mut().zip(&values[first..last]) {
        *word = value.to_le_bytes();
    }
    if !tail.is_empty() {
        let value = values[last].to_le_bytes();
        tail.copy_from_slice(&value[..tail.len()]);
    }
}

/// Writes `bytes` over bytes `[offset, ..)` of `values` (little-endian),
/// keeping the other bytes of a partly written value: whole values in one
/// pass, as the extension's `memcpy`, a partial value at either end byte by
/// byte.
fn store_f32_bytes(values: &mut [f32], offset: usize, bytes: &[u8]) {
    let mut at = offset;
    let mut rest = bytes;
    let within = at % 4;
    if within != 0 && !rest.is_empty() {
        let take = (4 - within).min(rest.len());
        let mut value = values[at / 4].to_le_bytes();
        value[within..within + take].copy_from_slice(&rest[..take]);
        values[at / 4] = f32::from_le_bytes(value);
        at += take;
        rest = &rest[take..];
    }
    let (words, tail) = rest.as_chunks::<4>();
    let first = at / 4;
    for (value, word) in values[first..first + words.len()].iter_mut().zip(words) {
        *value = f32::from_le_bytes(*word);
    }
    if !tail.is_empty() {
        let last = first + words.len();
        let mut value = values[last].to_le_bytes();
        value[..tail.len()].copy_from_slice(tail);
        values[last] = f32::from_le_bytes(value);
    }
}

/// Outstanding transfers of a slot and whether a load failed
/// (`State::pending`, `State::failed`).
#[derive(Debug, Default)]
pub(crate) struct Tracking {
    pending: AtomicUsize,
    failed: AtomicBool,
}

/// A transfer counted in its slot's tracking until it settles; a failed load
/// latches the slot's failure even when the completion is only dropped.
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

/// The two pieces of a window range that wraps the ring: the first on the
/// caller's stream, the second on a stream of the adapter's, kept until the
/// copy settles.
struct Wrapped {
    first: Completion,
    second: Completion,
    _stream: TransferStream,
}

impl CompletionSignal for Wrapped {
    fn ready(&self) -> bool {
        self.first.ready() && self.second.ready()
    }

    fn wait(&mut self) -> TransferResult {
        let first = self.first.wait();
        let second = self.second.wait();
        if first == TransferResult::Succeeded && second == TransferResult::Succeeded {
            TransferResult::Succeeded
        } else {
            TransferResult::Failed
        }
    }
}

/// Runs one gather launch takes (`kBatchRuns`); a fuller batch launches
/// early.
const GATHER_RUNS: usize = 1024;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The stream a slot's gathers launch on, under the lock that guards it:
/// the model's stream and its executor lock.
pub(crate) trait GatherHome: Send + Sync {
    /// Runs `f` on the stream, waiting for the lock.
    fn with_stream(&self, f: &mut dyn FnMut(&Stream));

    /// Runs `f` on the stream when no thread holds the lock, without
    /// waiting; false, without calling `f`, while one does.
    fn try_with_stream(&self, f: &mut dyn FnMut(&Stream)) -> bool;
}

impl GatherHome for Model {
    fn with_stream(&self, f: &mut dyn FnMut(&Stream)) {
        f(self.exec().stream());
    }

    fn try_with_stream(&self, f: &mut dyn FnMut(&Stream)) -> bool {
        self.try_exec().map(|exec| f(exec.stream())).is_some()
    }
}

/// The adapter's copy stream, which captures gather on (the extension's
/// copy stream): it carries only gathers, each behind its slot's fence.
pub(crate) struct CopyStream(Mutex<Stream>);

impl CopyStream {
    fn new() -> Result<Self, String> {
        Ok(Self(Mutex::new(Stream::new().map_err(|e| e.to_string())?)))
    }
}

impl GatherHome for CopyStream {
    fn with_stream(&self, f: &mut dyn FnMut(&Stream)) {
        f(&lock(&self.0));
    }

    fn try_with_stream(&self, f: &mut dyn FnMut(&Stream)) -> bool {
        match self.0.try_lock() {
            Ok(stream) => {
                f(&stream);
                true
            }
            Err(std::sync::TryLockError::Poisoned(stream)) => {
                f(&stream.into_inner());
                true
            }
            Err(std::sync::TryLockError::WouldBlock) => false,
        }
    }
}

/// A fence recorded on the model's stream at the end of every runner call
/// on a slot, and cleared at its start and by every adapter call that
/// writes the slot (the extension's per-session fence): while it holds, the
/// stream finished all of the slot's work once it passes it.
#[derive(Debug, Default)]
pub(crate) struct CaptureFence(Option<StreamFence>);

impl CaptureFence {
    pub(crate) fn clear(&mut self) {
        if let Some(fence) = &mut self.0 {
            fence.clear();
        }
    }

    /// Fences the work queued on `stream` (the model's) so far.
    pub(crate) fn record(&mut self, stream: &Stream) -> Result<(), gufo_hip::HipError> {
        let fence = match &mut self.0 {
            Some(fence) => fence,
            None => self.0.insert(StreamFence::new()?),
        };
        fence.record(stream)
    }

    /// The fence, while it holds.
    fn holding(&self) -> Option<&StreamFence> {
        self.0.as_ref().filter(|fence| fence.stream().is_some())
    }
}

/// A launched gather, shared by the copies it carries.
struct Launched {
    completion: Completion,
    result: Option<TransferResult>,
}

impl Launched {
    fn wait(&mut self) -> TransferResult {
        *self.result.get_or_insert_with(|| self.completion.wait())
    }
}

/// One copy of a gather batch: the launch that carries it, once launched.
#[derive(Default)]
struct GatherJob {
    launched: Mutex<Option<Arc<Mutex<Launched>>>>,
}

/// A slot's device copies waiting for one gather launch on the model's
/// stream (`State::{batch, batch_runs, gathers}`). A copy that joins the
/// batch while no gather of the slot is copying and the model's stream has
/// no queued work launches the batch at once (`Transfer`); otherwise the
/// batch launches at the first wait for any copy of the slot, or when it is
/// full. The descriptors of a launch stay in one of the batch's two pinned
/// regions, which the kernel reads in place (`cache_backing::CopyRuns`).
pub(crate) struct GatherQueue {
    home: Arc<dyn GatherHome>,
    batch: Mutex<Batch>,
}

struct Batch {
    runs: CopyRuns,
    jobs: Vec<Arc<GatherJob>>,
}

impl std::fmt::Debug for GatherQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatherQueue").finish_non_exhaustive()
    }
}

impl GatherQueue {
    fn new(home: Arc<dyn GatherHome>) -> Result<Self, String> {
        let mut runs = None;
        home.with_stream(&mut |stream| runs = Some(CopyRuns::new(stream, GATHER_RUNS)));
        let runs = runs.ok_or("no gather stream")?.map_err(|e| e.to_string())?;
        Ok(Self {
            home,
            batch: Mutex::new(Batch {
                runs,
                jobs: Vec::new(),
            }),
        })
    }

    /// Queues copies of memory of `fence`'s stream as one copy, behind the
    /// fence on the batch's stream (`CopyRuns::download_fenced`); `None`
    /// when they cannot be gathered.
    fn queue_fenced(
        self: &Arc<Self>,
        runs: Vec<(DeviceSlice<'_, u8>, Region)>,
        fence: &StreamFence,
    ) -> Option<Completion> {
        let home = self.home.clone();
        let count = runs.len();
        let mut runs = Some(runs);
        self.queue(count, |batch| {
            let mut added = false;
            home.with_stream(&mut |stream| {
                if let Some(runs) = runs.take() {
                    added = batch.download_fenced(stream, runs, fence).unwrap_or(false);
                }
            });
            added
        })
    }

    /// Queues `add`'s runs as one copy; `None` when they cannot be gathered
    /// (the caller copies them otherwise).
    fn queue(
        self: &Arc<Self>,
        runs: usize,
        add: impl FnOnce(&mut CopyRuns) -> bool,
    ) -> Option<Completion> {
        let mut batch = lock(&self.batch);
        if runs > batch.runs.remaining() {
            self.launch(&mut batch);
        }
        if !add(&mut batch.runs) {
            return None;
        }
        let job = Arc::new(GatherJob::default());
        batch.jobs.push(job.clone());
        // Launch once the previous gather has finished: the stream copies
        // while the caller queues its next copies, which then launch
        // together instead of each paying for a launch. A batch that would
        // wait for queued work (another session's forward, or one in flight
        // that holds the model's lock) launches at the first wait instead
        // and gathers the copies queued meanwhile. Event queries, a lock
        // attempt and a stream query: nothing here blocks.
        if batch.runs.idle() {
            self.home.try_with_stream(&mut |stream| {
                if stream.query().unwrap_or(false) {
                    Self::launch_on(&mut batch, stream);
                }
            });
        }
        Some(Completion::new(Box::new(GatherSignal {
            queue: self.clone(),
            job,
        })))
    }

    /// Launches the batch on the model's stream, after the work queued
    /// there.
    fn launch(&self, batch: &mut Batch) {
        if !batch.jobs.is_empty() {
            self.home
                .with_stream(&mut |stream| Self::launch_on(batch, stream));
        }
    }

    /// Launches the batch on `stream`; every copy in it shares the launch's
    /// completion.
    fn launch_on(batch: &mut Batch, stream: &Stream) {
        if batch.jobs.is_empty() {
            return;
        }
        let completion = match batch.runs.prepare(stream) {
            Ok(Some(prepared)) => {
                let launched = k::copy_runs(stream, Some(&prepared)).map(|_| ());
                prepared
                    .finish(launched)
                    .unwrap_or_else(|_| Completion::settled(TransferResult::Failed))
            }
            Ok(None) | Err(_) => Completion::settled(TransferResult::Failed),
        };
        let launched = Arc::new(Mutex::new(Launched {
            completion,
            result: None,
        }));
        for job in batch.jobs.drain(..) {
            *lock(&job.launched) = Some(launched.clone());
        }
    }
}

/// A copy in a gather batch.
struct GatherSignal {
    queue: Arc<GatherQueue>,
    job: Arc<GatherJob>,
}

impl GatherSignal {
    /// The launch that carries this copy, once launched.
    fn launched(&self) -> Option<Arc<Mutex<Launched>>> {
        lock(&self.job.launched).clone()
    }
}

impl CompletionSignal for GatherSignal {
    /// A copy is not ready before its batch launches.
    fn ready(&self) -> bool {
        self.launched().is_some_and(|launched| {
            let launched = lock(&launched);
            launched.result.is_some() || launched.completion.ready()
        })
    }

    fn wait(&mut self) -> TransferResult {
        if let Some(result) = self.launched().and_then(|launched| lock(&launched).result) {
            return result;
        }
        // The slot's batch launches first, also when this copy launched
        // before (`Job::Wait` flushes its slot): the stream copies the rest
        // while this caller waits.
        {
            let mut batch = lock(&self.queue.batch);
            self.queue.launch(&mut batch);
        }
        match self.launched() {
            Some(launched) => lock(&launched).wait(),
            None => TransferResult::Failed,
        }
    }
}

/// Bookkeeping of a restore in progress (`State::{restoring, expected,
/// coverage, metadata}`).
#[derive(Debug, Default)]
pub(crate) struct Restore {
    expected: Vec<ComponentPosition>,
    coverage: Vec<Vec<(usize, usize)>>,
    metadata: Vec<u8>,
}

/// The component side of a [`Gemma4State`].
#[derive(Debug, Default)]
pub(crate) struct ComponentSlot {
    pub(crate) guard: Option<GuardHandle>,
    /// The slot's copies waiting for a gather launch.
    gather: Option<Arc<GatherQueue>>,
    /// The slot's capture copies waiting for a gather launch on the
    /// adapter's copy stream.
    capture_gather: Option<Arc<GatherQueue>>,
    /// The slot's work on the model's stream, fenced at the end of its last
    /// runner call (`Gemma4Runner::fenced`).
    pub(crate) fence: CaptureFence,
    tracking: Arc<Tracking>,
    restore: Option<Restore>,
    /// A restore or execution failed; cleared by invalidation.
    failed: bool,
}

impl ComponentSlot {
    /// No restore in progress and no failure latched.
    pub(crate) fn is_valid(&self) -> bool {
        self.restore.is_none() && !self.failed && !self.tracking.failed.load(Ordering::Acquire)
    }

    pub(crate) fn pending(&self) -> bool {
        self.tracking.pending.load(Ordering::Acquire) != 0
    }
}

/// A slot's guard, with the row components it covers (and whether each is
/// a window component) and the session geometry.
#[derive(Clone)]
pub(crate) struct GuardHandle {
    guard: SlotGuard<Gemma4State>,
    rows: Arc<[(ComponentId, bool)]>,
    context: u32,
    ring: u32,
}

impl std::fmt::Debug for GuardHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuardHandle")
            .field("rows", &self.rows.len())
            .field("context", &self.context)
            .field("ring", &self.ring)
            .finish_non_exhaustive()
    }
}

/// Calls `state`'s guard before the engine writes positions `[first, end)`
/// (`BeforeWrite`): every row component's rows, and for window components
/// the positions one ring earlier, whose ring slots the writes take. A
/// state without a guard (outside the component cache) has nothing to
/// preserve.
pub(crate) fn guard_writes(
    state: &Gemma4State,
    first: usize,
    end: usize,
) -> gufo_core::text::Result<()> {
    let Some(handle) = state.component.guard.clone() else {
        return Ok(());
    };
    if !state.component.is_valid() || state.component.pending() {
        return Err(gufo_core::text::Error::logic(
            "Gemma 4 slot is not ready for mutation",
        ));
    }
    let end = (end as Rows).min(Rows::from(handle.context));
    let first = first as Rows;
    if first >= end {
        return Ok(());
    }
    let ring = Rows::from(handle.ring);
    for &(id, window) in handle.rows.iter() {
        handle.guard.before_overwrite(state, id, first, end)?;
        // A ring slot held the position one ring earlier.
        if window && end > ring {
            handle
                .guard
                .before_overwrite(state, id, first.saturating_sub(ring), end - ring)?;
        }
    }
    Ok(())
}

/// Guards every row before a restore replaces them (`GuardAll`).
fn guard_all(state: &Gemma4State) -> CacheResult<()> {
    let Some(handle) = state.component.guard.clone() else {
        return Ok(());
    };
    for &(id, _) in handle.rows.iter() {
        handle
            .guard
            .before_overwrite(state, id, 0, Rows::from(handle.context))?;
    }
    Ok(())
}

/// Preserves or retires every borrower before rows are released
/// (`BeforeRelease`); cannot refuse.
pub(crate) fn release_rows(state: &Gemma4State) {
    let Some(handle) = state.component.guard.clone() else {
        return;
    };
    for &(id, _) in handle.rows.iter() {
        handle
            .guard
            .before_release(state, id, 0, Rows::from(handle.context));
    }
}

/// Leaves the session empty, as a fresh branch: no tokens, no rows the ring
/// is known to hold, no snapshot blocks it still holds.
fn forget_session(session: &mut Session) {
    session.reset();
    *session.held.lock().unwrap_or_else(PoisonError::into_inner) = Held::default();
    session.cache.written_from.store(0, Ordering::Relaxed);
    session.cache.written_to.store(u32::MAX, Ordering::Relaxed);
    session.cache.forget_ring_writes();
}

/// Resets a slot to a valid empty one (`Invalidate`): false without
/// changing it while a transfer is pending. Releases the rows through the
/// guard first and reports the reset to it afterwards.
pub(crate) fn reset_slot(state: &mut Gemma4State) -> bool {
    state.component.fence.clear();
    if state.component.pending() {
        return false;
    }
    release_rows(state);
    forget_session(&mut state.session);
    state.in_pass = None;
    state.component.failed = false;
    state.component.restore = None;
    state
        .component
        .tracking
        .failed
        .store(false, Ordering::Release);
    if let Some(handle) = state.component.guard.clone() {
        handle.guard.after_reset();
    }
    true
}

fn hip(error: gufo_hip::HipError) -> CacheError {
    gufo_hip::cache_backing::cache_error(error)
}

/// The HIP transfer stream, with plain copies: the Gemma 4 extension's
/// adapter copies with `hipMemcpyAsync`, not Gufo's snapshot kernel.
fn transfer(stream: &mut dyn CacheStream) -> CacheResult<&mut TransferStream> {
    let transfer = stream
        .downcast_mut::<TransferStream>()
        .ok_or(CacheError::InvalidArgument(
            "Gemma 4 components need a HIP transfer stream",
        ))?;
    transfer.plain_copies();
    Ok(transfer)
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

/// Rows `[first, end)` a restore loaded into the session's ring.
fn note_window_rows(session: &mut Session, first: Rows, end: Rows) {
    let ring = &mut session.cache.ring_positions;
    let slots = ring.len() as Rows;
    for p in first..end {
        ring[(p % slots) as usize] = p as u32;
    }
}

/// Element ranges of rows `[first, end)` of one layer's K or V buffer: one,
/// or two where a window range wraps the session's ring (`RowPieces`).
fn row_pieces(
    window: bool,
    ring: Rows,
    width: usize,
    first: Rows,
    end: Rows,
) -> Vec<std::ops::Range<usize>> {
    let count = (end - first) as usize;
    let mut pieces = Vec::with_capacity(2);
    if !window {
        let at = first as usize * width;
        pieces.push(at..at + count * width);
        return pieces;
    }
    let at = (first % ring) as usize;
    let head = count.min(ring as usize - at);
    pieces.push(at * width..(at + head) * width);
    if count > head {
        pieces.push(0..(count - head) * width);
    }
    pieces
}

/// Serves Gemma 4 sessions to the component cache (`ContinuationAdapter`).
/// The caller supplies the artifact and template identity; the adapter adds
/// its layout.
pub struct Gemma4Adapter {
    model: Arc<Model>,
    context: u32,
    ring: u32,
    components: Vec<Component>,
    descriptors: Vec<ComponentDescriptor>,
    rows: Arc<[(ComponentId, bool)]>,
    identity: Identity,
    /// Second pieces of wrapping window ranges.
    wrap: TransferPool,
    /// The stream captures gather on.
    copies: Arc<CopyStream>,
}

impl Gemma4Adapter {
    pub fn new(model: Arc<Model>, context: u32, identity: Identity) -> Result<Self, String> {
        if identity.is_empty() || context == 0 || context > model.max_context() {
            return Err("invalid Gemma 4 adapter configuration".into());
        }
        let c = model.config();
        let (ring, key_widths) = {
            let exec = model.exec();
            (exec.ring(), exec.widths().to_vec())
        };
        let window = Rows::from(c.sliding_window.saturating_sub(1));
        // Chunk-aligned window ranges never wrap the ring, and a capture
        // reads a whole window plus its partial leading chunk while up to
        // SPLIT_ROWS rows past the frontier (verification) may already be
        // written; prompt lookahead stops short of that chunk.
        if !Rows::from(ring).is_multiple_of(WINDOW_CHUNK_ROWS)
            || Rows::from(ring) < window + WINDOW_CHUNK_ROWS - 1 + Rows::from(SPLIT_ROWS)
        {
            return Err("Gemma 4 ring cannot hold a window".into());
        }
        let components = layout(c, &key_widths, model.vocab_size());
        let descriptors = components.iter().map(|c| c.descriptor).collect();
        let rows = components
            .iter()
            .filter(|c| c.descriptor.kind.has_rows())
            .map(|c| {
                (
                    c.descriptor.id,
                    c.descriptor.kind == ComponentKind::WindowRows,
                )
            })
            .collect();
        let mut identity = identity;
        for value in [
            LAYOUT_VERSION,
            Session::SNAPSHOT_PAYLOAD_VERSION,
            context,
            ring,
            // The prefill chunk width changes the rows' arithmetic.
            model.options.prefill_chunk,
        ] {
            identity.extend_from_slice(&value.to_le_bytes());
        }
        let wrap = TransferPool::new(WRAP_STREAMS).map_err(|e| e.to_string())?;
        Ok(Self {
            model,
            context,
            ring,
            components,
            descriptors,
            rows,
            identity,
            wrap,
            copies: Arc::new(CopyStream::new()?),
        })
    }

    /// The components with their parts and layers (`Layout`).
    pub fn layout(&self) -> &[Component] {
        &self.components
    }

    fn component(&self, id: ComponentId) -> CacheResult<&Component> {
        match id.0 {
            0 => Err(CacheError::InvalidArgument("invalid Gemma 4 component ID")),
            value => self
                .components
                .get(value as usize - 1)
                .ok_or(CacheError::InvalidArgument("invalid Gemma 4 component ID")),
        }
    }

    fn track(&self, state: &Gemma4State, load: bool, completion: Completion) -> Completion {
        Completion::new(Box::new(Tracked {
            inner: completion,
            tracking: state.component.tracking.clone(),
            load,
            settled: false,
        }))
    }

    /// One of the adapter's own transfer streams, for a wrapped range's
    /// second piece; waits while every one is busy.
    fn wrap_stream(&self) -> CacheResult<TransferStream> {
        let started = Instant::now();
        loop {
            if let Some(stream) = self.wrap.try_acquire() {
                return Ok(stream);
            }
            if started.elapsed() > WRAP_STREAM_WAIT {
                return Err(CacheError::Runtime(
                    "Gemma 4 wrapped-row transfer streams are exhausted".into(),
                ));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Copies device `pieces` (in order) into `destination`: behind the
    /// slot's fence while it holds (a capture), otherwise after the work
    /// queued on the model's stream.
    fn download(
        &self,
        state: &Gemma4State,
        pieces: Vec<DeviceSlice<'_, u8>>,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if pieces.is_empty() || pieces.len() > 2 {
            return Err(CacheError::Logic("Gemma 4 rows in more than two pieces"));
        }
        let total: usize = pieces.iter().map(DeviceSlice::len).sum();
        if total != destination.len() {
            return Err(CacheError::InvalidArgument("Gemma 4 capture size mismatch"));
        }
        if let Some(fence) = state.component.fence.holding() {
            return self.download_fenced(state, pieces, fence, destination, stream);
        }
        if let Some(queue) = &state.component.gather {
            let mut runs = Vec::with_capacity(pieces.len());
            let mut offset = 0;
            for piece in &pieces {
                runs.push((*piece, destination.sub(offset, piece.len())?));
                offset += piece.len();
            }
            let tracking = &state.component.tracking;
            tracking.pending.fetch_add(1, Ordering::AcqRel);
            if let Some(gathered) = queue.queue(runs.len(), |batch| batch.download(runs)) {
                return Ok(self.track(state, false, gathered));
            }
            tracking.pending.fetch_sub(1, Ordering::AcqRel);
        }
        let transfer = transfer(stream)?;
        let mut second = if pieces.len() == 2 {
            Some(self.wrap_stream()?)
        } else {
            None
        };
        let mut pieces = pieces.into_iter();
        let head = pieces.next().ok_or(CacheError::Logic("no Gemma 4 rows"))?;
        let head_len = head.len();
        state
            .component
            .tracking
            .pending
            .fetch_add(1, Ordering::AcqRel);
        let submitted = (|| {
            let exec = self.model.exec();
            let home = exec.stream();
            let first = transfer
                .download(head, home, &destination.sub(0, head_len)?)
                .map_err(hip)?;
            let (Some(tail), Some(mut extra)) = (pieces.next(), second.take()) else {
                return Ok(first);
            };
            let tail_len = tail.len();
            let rest = extra
                .download(tail, home, &destination.sub(head_len, tail_len)?)
                .map_err(hip);
            match rest {
                Ok(rest) => Ok(Completion::new(Box::new(Wrapped {
                    first,
                    second: rest,
                    _stream: extra,
                }))),
                Err(error) => {
                    // The first piece may still read the rows: settle it.
                    let mut first = first;
                    let _ = first.wait();
                    Err(error)
                }
            }
        })();
        match submitted {
            Ok(completion) => Ok(self.track(state, false, completion)),
            Err(error) => {
                state
                    .component
                    .tracking
                    .pending
                    .fetch_sub(1, Ordering::AcqRel);
                Err(error)
            }
        }
    }

    /// [`download`](Self::download) behind the slot's `fence`, with no model
    /// lock: a gather on the adapter's copy stream, which waits for the
    /// fence GPU side; copies the gather cannot take wait for it on the host
    /// and run on transfer streams. The cache holds the slot, so no work for
    /// it is queued until the copies settle.
    fn download_fenced(
        &self,
        state: &Gemma4State,
        pieces: Vec<DeviceSlice<'_, u8>>,
        fence: &StreamFence,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let mut runs = Vec::with_capacity(pieces.len());
        let mut offset = 0;
        for piece in &pieces {
            runs.push((*piece, destination.sub(offset, piece.len())?));
            offset += piece.len();
        }
        let tracking = &state.component.tracking;
        if let Some(queue) = &state.component.capture_gather {
            tracking.pending.fetch_add(1, Ordering::AcqRel);
            if let Some(gathered) = queue.queue_fenced(runs.clone(), fence) {
                return Ok(self.track(state, false, gathered));
            }
            tracking.pending.fetch_sub(1, Ordering::AcqRel);
        }
        // The slot's fenced work, waited for on the host: the copies below
        // are ordered after no stream.
        Settled::after(fence).map_err(hip)?;
        let transfer = transfer(stream)?;
        let mut second = if runs.len() == 2 {
            Some(self.wrap_stream()?)
        } else {
            None
        };
        let mut runs = runs.into_iter();
        let head = runs.next().ok_or(CacheError::Logic("no Gemma 4 rows"))?;
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = (|| {
            let first = transfer.download_settled(&[head]).map_err(hip)?;
            let (Some(tail), Some(mut extra)) = (runs.next(), second.take()) else {
                return Ok(first);
            };
            match extra.download_settled(&[tail]).map_err(hip) {
                Ok(rest) => Ok(Completion::new(Box::new(Wrapped {
                    first,
                    second: rest,
                    _stream: extra,
                }))),
                Err(error) => {
                    // The first piece may still read the rows: settle it.
                    let mut first = first;
                    let _ = first.wait();
                    Err(error)
                }
            }
        })();
        match submitted {
            Ok(completion) => Ok(self.track(state, false, completion)),
            Err(error) => {
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
                Err(error)
            }
        }
    }

    /// Writes `bytes[offset..offset + destination.len()]` (host data) into
    /// `destination`.
    fn host_piece(bytes: &[u8], offset: usize, destination: &Region) -> CacheResult<Completion> {
        let end = offset
            .checked_add(destination.len())
            .filter(|&end| end <= bytes.len())
            .ok_or(CacheError::InvalidArgument("invalid Gemma 4 private piece"))?;
        destination.copy_from(&bytes[offset..end])?;
        Ok(Completion::succeeded())
    }

    /// Ranks `positions` in component order; every component exactly once,
    /// all at the same frontier `n` with `0 < n <= context`.
    fn ordered(&self, positions: &[ComponentPosition]) -> CacheResult<Vec<ComponentPosition>> {
        if positions.len() != self.descriptors.len() {
            return Err(CacheError::InvalidArgument(
                "incomplete Gemma 4 restore positions",
            ));
        }
        let mut ordered = Vec::with_capacity(self.descriptors.len());
        for d in &self.descriptors {
            let mut matching = positions.iter().filter(|p| p.id == d.id);
            match (matching.next(), matching.next()) {
                (Some(p), None) => ordered.push(*p),
                _ => {
                    return Err(CacheError::InvalidArgument(
                        "missing or duplicate Gemma 4 frontier",
                    ));
                }
            }
        }
        let n = ordered[0].valid_rows;
        if n == 0 || n > Rows::from(self.context) || ordered.iter().any(|p| p.valid_rows != n) {
            return Err(CacheError::InvalidArgument(
                "inconsistent Gemma 4 component frontiers",
            ));
        }
        Ok(ordered)
    }

    fn copy_rows_in_checked(
        &self,
        state: &mut Gemma4State,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let component = *self.component(id)?;
        let d = component.descriptor;
        let restore = state.component.restore.as_mut().ok_or(CacheError::Logic(
            "Gemma 4 load requires an unfailed restore",
        ))?;
        let n = restore.expected[id.0 as usize - 1].valid_rows;
        if !d.kind.has_rows()
            || first > end
            || end > n
            || first < first_chunk_row(&d, n)
            || source.len() as u64 != (end - first) * d.row_bytes as u64
        {
            return Err(CacheError::InvalidArgument("invalid Gemma 4 row restore"));
        }
        restore.coverage[id.0 as usize - 1]
            .push((first as usize * d.row_bytes, end as usize * d.row_bytes));
        if first == end {
            return Ok(Completion::succeeded());
        }
        if component.part == Part::Tokens {
            let mut bytes = vec![0; source.len()];
            source.copy_to(&mut bytes)?;
            let tokens = &mut state.session.tokens[first as usize..end as usize];
            for (token, word) in tokens.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *token = TokenId::from_le_bytes(*word);
            }
            return Ok(Completion::succeeded());
        }
        let window = d.kind == ComponentKind::WindowRows;
        let width = d.row_bytes / 2;
        let pieces = row_pieces(window, Rows::from(self.ring), width, first, end);
        let tracking = state.component.tracking.clone();
        let layer = component.layer as usize;
        let value = component.part == Part::Value;
        if let Some(queue) = state.component.gather.clone() {
            let buffer = if value {
                &mut state.session.cache.v[layer]
            } else {
                &mut state.session.cache.k[layer]
            };
            if pieces.iter().all(|range| range.end <= buffer.len()) {
                let whole = buffer.as_mut_slice();
                // A wrapped range's tail lies below its head in the ring.
                let targets = match pieces.as_slice() {
                    [one] => vec![whole.range(one.clone())],
                    [head, tail] => {
                        let (low, high) = whole.split_at(head.start);
                        vec![high.range(0..head.len()), low.range(tail.clone())]
                    }
                    _ => return Err(CacheError::Logic("Gemma 4 rows in more than two pieces")),
                };
                let mut runs = Vec::with_capacity(targets.len());
                let mut offset = 0;
                for target in targets {
                    let target = target.cast::<u8>().ok_or(CacheError::Logic(
                        "Gemma 4 KV cache is not byte addressable",
                    ))?;
                    let len = target.len();
                    runs.push((source.sub(offset, len)?, target));
                    offset += len;
                }
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                if let Some(gathered) = queue.queue(runs.len(), |batch| batch.upload(runs)) {
                    if window {
                        note_window_rows(&mut state.session, first, end);
                    }
                    return Ok(self.track(state, true, gathered));
                }
                tracking.pending.fetch_sub(1, Ordering::AcqRel);
            }
        }
        let mut second = if pieces.len() == 2 {
            Some(self.wrap_stream()?)
        } else {
            None
        };
        let transfer = transfer(stream)?;
        let exec = self.model.exec();
        let home = exec.stream();
        let mut completions = Vec::with_capacity(2);
        let mut offset = 0;
        tracking.pending.fetch_add(1, Ordering::AcqRel);
        let submitted = (|| -> CacheResult<()> {
            for (i, range) in pieces.iter().enumerate() {
                let buffer = if value {
                    &mut state.session.cache.v[layer]
                } else {
                    &mut state.session.cache.k[layer]
                };
                if range.end > buffer.len() {
                    return Err(CacheError::InvalidArgument("invalid Gemma 4 row restore"));
                }
                let destination: DeviceSliceMut<'_, u8> = buffer
                    .slice_mut(range.clone())
                    .cast::<u8>()
                    .ok_or(CacheError::Logic(
                        "Gemma 4 KV cache is not byte addressable",
                    ))?;
                let len = destination.len();
                let piece = source.sub(offset, len)?;
                offset += len;
                let completion = if i == 0 {
                    transfer.upload(&piece, destination, home)
                } else {
                    let extra = second
                        .as_mut()
                        .ok_or(CacheError::Logic("no wrapped-row stream"))?;
                    extra.upload(&piece, destination, home)
                }
                .map_err(hip)?;
                completions.push(completion);
            }
            Ok(())
        })();
        drop(exec);
        if let Err(error) = submitted {
            for mut completion in completions {
                let _ = completion.wait();
            }
            tracking.pending.fetch_sub(1, Ordering::AcqRel);
            return Err(error);
        }
        if window {
            note_window_rows(&mut state.session, first, end);
        }
        let mut completions = completions.into_iter();
        let first_copy = completions
            .next()
            .ok_or(CacheError::Logic("no Gemma 4 row copy"))?;
        let completion = match (completions.next(), second) {
            (Some(rest), Some(stream)) => Completion::new(Box::new(Wrapped {
                first: first_copy,
                second: rest,
                _stream: stream,
            })),
            _ => first_copy,
        };
        Ok(self.track(state, true, completion))
    }

    fn load_piece(
        &self,
        state: &mut Gemma4State,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let component = *self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = source.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument("invalid Gemma 4 private piece"));
        }
        let restore = state.component.restore.as_mut().ok_or(CacheError::Logic(
            "Gemma 4 load requires an unfailed restore",
        ))?;
        restore.coverage[id.0 as usize - 1].push((offset, offset + len));
        if len == 0 {
            return Ok(Completion::succeeded());
        }
        match component.part {
            Part::Metadata => {
                source.copy_to(&mut restore.metadata[offset..offset + len])?;
                Ok(Completion::succeeded())
            }
            Part::Logits => {
                if state.session.logits.len() * 4 != total {
                    return Err(CacheError::Logic("Gemma 4 restore has no logits"));
                }
                // Straight from the cache's pages into the logits.
                let logits = &mut state.session.logits;
                source.read(&mut |bytes| store_f32_bytes(logits, offset, bytes))?;
                Ok(Completion::succeeded())
            }
            Part::Hidden => {
                let tracking = state.component.tracking.clone();
                if let Some(queue) = state.component.gather.clone() {
                    let hidden = state.session.cache.hidden.as_mut_slice();
                    if let Some(target) = hidden.cast::<u8>()
                        && offset + len <= target.len()
                    {
                        let runs = vec![(source.clone(), target.range(offset..offset + len))];
                        tracking.pending.fetch_add(1, Ordering::AcqRel);
                        if let Some(gathered) = queue.queue(1, |batch| batch.upload(runs)) {
                            return Ok(self.track(state, true, gathered));
                        }
                        tracking.pending.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                let transfer = transfer(stream)?;
                let exec = self.model.exec();
                let hidden = state.session.cache.hidden.as_mut_slice();
                let destination: DeviceSliceMut<'_, u8> = hidden.cast::<u8>().ok_or(
                    CacheError::Logic("Gemma 4 hidden state is not byte addressable"),
                )?;
                if offset + len > destination.len() {
                    return Err(CacheError::InvalidArgument("invalid Gemma 4 private piece"));
                }
                tracking.pending.fetch_add(1, Ordering::AcqRel);
                let submitted = transfer.upload(
                    source,
                    destination.range(offset..offset + len),
                    exec.stream(),
                );
                drop(exec);
                match submitted {
                    Ok(completion) => Ok(self.track(state, true, completion)),
                    Err(error) => {
                        tracking.pending.fetch_sub(1, Ordering::AcqRel);
                        Err(hip(error))
                    }
                }
            }
            _ => Err(CacheError::InvalidArgument(
                "component is not private state",
            )),
        }
    }
}

impl Adapter for Gemma4Adapter {
    type Slot = Gemma4State;

    /// An empty session is a valid cold slot.
    fn is_valid(&self, state: &Gemma4State) -> bool {
        state.component.is_valid() && (state.session.position() == 0 || state.session.is_valid())
    }

    /// Rows, tails and private states share the same committed pages; a
    /// payload takes a contiguous page group and charges all of its slack.
    fn backing_plan(&self, ram: usize) -> Vec<BackingClass> {
        const PAGE: usize = 65536;
        const PER_BLOCK: usize = 1024;
        const HEADER: usize = 4096;
        let budget = if ram > 4 << 20 {
            (ram - (4 << 20)) / 10 * 9
        } else {
            0
        };
        if budget <= HEADER {
            return Vec::new();
        }
        let blocks = (budget - HEADER) / (PAGE + PER_BLOCK);
        if blocks == 0 {
            return Vec::new();
        }
        vec![BackingClass {
            block_bytes: PAGE,
            blocks,
            metadata_bytes: HEADER + blocks * PER_BLOCK,
        }]
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            continuation: true,
            persistent_encoding: true,
            shared_restore: false,
        }
    }

    fn components(&self) -> &[ComponentDescriptor] {
        &self.descriptors
    }

    fn compatibility_identity(&self) -> Identity {
        self.identity.clone()
    }

    fn create_slot(&self, guard: SlotGuard<Gemma4State>) -> CacheResult<Gemma4State> {
        let session = self
            .model
            .create_session(self.context)
            .map_err(CacheError::Runtime)?;
        let mut state = Gemma4State::new(session);
        state.component.gather = Some(Arc::new(
            GatherQueue::new(self.model.clone()).map_err(CacheError::Runtime)?,
        ));
        state.component.capture_gather = Some(Arc::new(
            GatherQueue::new(self.copies.clone()).map_err(CacheError::Runtime)?,
        ));
        state.component.guard = Some(GuardHandle {
            guard,
            rows: self.rows.clone(),
            context: self.context,
            ring: self.ring,
        });
        Ok(state)
    }

    fn positions(&self, state: &Gemma4State) -> Vec<ComponentPosition> {
        let position = Rows::from(state.session.position());
        self.descriptors
            .iter()
            .map(|d| ComponentPosition {
                id: d.id,
                valid_rows: position,
            })
            .collect()
    }

    /// `Session::extend`'s chunks: a remainder of `SPLIT_ROWS` rows or fewer
    /// joins the chunk before it. Images can end a pass early.
    fn plan_prefill(&self, state: &Gemma4State, first: Rows, end: Rows) -> Vec<Rows> {
        if !self.is_valid(state) || first > end || end > Rows::from(self.context) {
            return Vec::new();
        }
        let chunk = Rows::from(self.model.options.prefill_chunk);
        let mut first = first;
        let mut result = Vec::new();
        while first < end {
            let remaining = end - first;
            first += if remaining <= chunk + Rows::from(SPLIT_ROWS) {
                remaining
            } else {
                chunk
            };
            result.push(first);
        }
        result
    }

    /// Every component of an in-pass checkpoint stands at the boundary, as
    /// after a sync to it.
    fn prefill_checkpoint_positions(
        &self,
        state: &Gemma4State,
        boundary: Rows,
    ) -> Vec<ComponentPosition> {
        if !self.is_valid(state)
            || state.component.pending()
            || boundary <= Rows::from(state.session.position())
            || boundary > Rows::from(self.context)
        {
            return Vec::new();
        }
        self.descriptors
            .iter()
            .map(|d| ComponentPosition {
                id: d.id,
                valid_rows: boundary,
            })
            .collect()
    }

    fn begin_restore(
        &self,
        state: &mut Gemma4State,
        positions: &[ComponentPosition],
    ) -> CacheResult<()> {
        state.component.fence.clear();
        if state.component.restore.is_some()
            || state.component.failed
            || state.component.tracking.failed.load(Ordering::Acquire)
            || state.component.pending()
        {
            return Err(CacheError::Logic(
                "reset failed restores and settle transfers before begin_restore",
            ));
        }
        let ordered = self.ordered(positions)?;
        let n = ordered[0].valid_rows as usize;
        let vocab = self.model.vocab_size() as usize;
        // Allocate before guarding: a refusal leaves execution valid.
        let session = &mut state.session;
        session
            .tokens
            .reserve(n.saturating_sub(session.tokens.len()));
        session
            .logits
            .reserve(vocab.saturating_sub(session.logits.len()));
        // Guard every replaced range while the old rows are still readable.
        guard_all(state)?;
        self.model.exec().stream().synchronize().map_err(hip)?;
        state.in_pass = None;
        let session = &mut state.session;
        forget_session(session);
        session.tokens.resize(n, 0);
        session.logits.resize(vocab, 0.0);
        state.component.restore = Some(Restore {
            coverage: vec![Vec::new(); ordered.len()],
            expected: ordered,
            metadata: vec![0; METADATA_BYTES],
        });
        Ok(())
    }

    fn capture_private(
        &self,
        state: &Gemma4State,
        id: ComponentId,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if destination.len() != self.component(id)?.descriptor.state_bytes {
            return Err(CacheError::InvalidArgument(
                "incorrect Gemma 4 private buffer size",
            ));
        }
        self.capture_private_piece(state, id, 0, destination, stream)
    }

    fn capture_private_piece(
        &self,
        state: &Gemma4State,
        id: ComponentId,
        offset: usize,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        if !self.is_valid(state) || state.session.position() == 0 {
            return Err(CacheError::Logic(
                "cannot capture an empty or invalid Gemma 4 slot",
            ));
        }
        let component = *self.component(id)?;
        let total = component.descriptor.state_bytes;
        let len = destination.len();
        if component.descriptor.kind != ComponentKind::PrivateState
            || offset > total
            || len > total - offset
        {
            return Err(CacheError::InvalidArgument("invalid Gemma 4 private piece"));
        }
        let session = &state.session;
        match component.part {
            Part::Metadata => {
                let bytes = encode_metadata(session.position(), session.images())?;
                Self::host_piece(&bytes, offset, destination)
            }
            _ if len == 0 => Ok(Completion::succeeded()),
            Part::Logits if !session.logits_on_device => {
                if session.logits.len() * 4 != total {
                    return Err(CacheError::Logic("Gemma 4 session has no frontier logits"));
                }
                let logits = &session.logits;
                destination.write(&mut |bytes| load_f32_bytes(logits, offset, bytes))?;
                Ok(Completion::succeeded())
            }
            Part::Logits | Part::Hidden => {
                let buffer = if component.part == Part::Logits {
                    &session.cache.logits
                } else {
                    &session.cache.hidden
                };
                let source = buffer
                    .as_slice()
                    .cast::<u8>()
                    .ok_or(CacheError::Logic("Gemma 4 state is not byte addressable"))?;
                if offset + len > source.len() {
                    return Err(CacheError::InvalidArgument("invalid Gemma 4 private piece"));
                }
                self.download(
                    state,
                    vec![source.range(offset..offset + len)],
                    destination,
                    stream,
                )
            }
            _ => Err(CacheError::InvalidArgument(
                "component is not private state",
            )),
        }
    }

    fn copy_rows_out(
        &self,
        state: &Gemma4State,
        id: ComponentId,
        first: Rows,
        end: Rows,
        destination: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        let component = *self.component(id)?;
        let d = component.descriptor;
        if !self.is_valid(state) {
            return Err(CacheError::Logic("cannot read an invalid Gemma 4 slot"));
        }
        let n = Rows::from(state.session.position());
        if !d.kind.has_rows()
            || first > end
            || end > n
            || destination.len() as u64 != (end - first) * d.row_bytes as u64
        {
            return Err(CacheError::InvalidArgument("invalid Gemma 4 row capture"));
        }
        let cache = &state.session.cache;
        let window = d.kind == ComponentKind::WindowRows;
        // Rows past the frontier (lookahead, drafts) may already be written,
        // each evicting the ring slot's earlier position.
        if window {
            let ring = cache.ring_positions.len() as Rows;
            if (first..end).any(|p| Rows::from(cache.ring_positions[(p % ring) as usize]) != p) {
                return Err(CacheError::InvalidArgument(
                    "Gemma 4 window rows left the ring",
                ));
            }
        }
        if first == end {
            return Ok(Completion::succeeded());
        }
        if component.part == Part::Tokens {
            let bytes: Vec<u8> = state.session.tokens[first as usize..end as usize]
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect();
            destination.copy_from(&bytes)?;
            return Ok(Completion::succeeded());
        }
        let buffer = if component.part == Part::Value {
            &cache.v[component.layer as usize]
        } else {
            &cache.k[component.layer as usize]
        };
        let width = d.row_bytes / 2;
        let mut pieces = Vec::with_capacity(2);
        for range in row_pieces(window, Rows::from(self.ring), width, first, end) {
            if range.end > buffer.len() {
                return Err(CacheError::InvalidArgument("invalid Gemma 4 row capture"));
            }
            pieces.push(buffer.slice(range).cast::<u8>().ok_or(CacheError::Logic(
                "Gemma 4 KV cache is not byte addressable",
            ))?);
        }
        self.download(state, pieces, destination, stream)
    }

    fn copy_rows_in(
        &self,
        state: &mut Gemma4State,
        id: ComponentId,
        first: Rows,
        end: Rows,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        state.component.fence.clear();
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic(
                "Gemma 4 load requires an unfailed restore",
            ));
        }
        let result = self.copy_rows_in_checked(state, id, first, end, source, stream);
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn load_private(
        &self,
        state: &mut Gemma4State,
        id: ComponentId,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        state.component.fence.clear();
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic(
                "Gemma 4 load requires an unfailed restore",
            ));
        }
        let size = self.component(id).map(|c| c.descriptor.state_bytes);
        if size.is_err() || size.ok() != Some(source.len()) {
            state.component.failed = true;
            return Err(CacheError::InvalidArgument(
                "incorrect Gemma 4 private buffer size",
            ));
        }
        self.load_private_piece(state, id, 0, source, stream)
    }

    fn load_private_piece(
        &self,
        state: &mut Gemma4State,
        id: ComponentId,
        offset: usize,
        source: &Region,
        stream: &mut dyn CacheStream,
    ) -> CacheResult<Completion> {
        state.component.fence.clear();
        if state.component.restore.is_none() || state.component.failed {
            return Err(CacheError::Logic(
                "Gemma 4 load requires an unfailed restore",
            ));
        }
        let result = self.load_piece(state, id, offset, source, stream);
        if result.is_err() {
            state.component.failed = true;
        }
        result
    }

    fn validate(
        &self,
        state: &mut Gemma4State,
        positions: &[ComponentPosition],
    ) -> CacheResult<bool> {
        state.component.fence.clear();
        let Some(restore) = state.component.restore.take() else {
            return Err(CacheError::Logic(
                "Gemma 4 validation requires an active restore",
            ));
        };
        let refused = |state: &mut Gemma4State, restore: Restore| {
            state.component.restore = Some(restore);
            state.component.failed = true;
            Ok(false)
        };
        if state.component.failed
            || state.component.pending()
            || state.component.tracking.failed.load(Ordering::Acquire)
            || positions.len() != restore.expected.len()
        {
            return refused(state, restore);
        }
        for (i, expected) in restore.expected.iter().enumerate() {
            let d = &self.descriptors[i];
            let n = expected.valid_rows;
            let (begin, end) = if d.kind.has_rows() {
                (
                    first_chunk_row(d, n) as usize * d.row_bytes,
                    n as usize * d.row_bytes,
                )
            } else {
                (0, d.state_bytes)
            };
            if positions.iter().filter(|p| *p == expected).count() != 1
                || !covered(restore.coverage[i].clone(), begin, end)
            {
                return refused(state, restore);
            }
        }
        let n = restore.expected[0].valid_rows;
        let Some(images) = decode_metadata(&restore.metadata, n) else {
            return refused(state, restore);
        };
        let session = &mut state.session;
        session.images = images;
        session.logits_on_device = false;
        session.stats = SpeculativeStats::default();
        session.valid = true;
        Ok(true)
    }

    fn invalidate(&self, state: &mut Gemma4State) -> bool {
        reset_slot(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_round_trips_its_image_records() {
        let images = [
            ImageSpan {
                offset: 3,
                rows: 256,
                identity: [7; 32],
            },
            ImageSpan {
                offset: 300,
                rows: 70,
                identity: [9; 32],
            },
        ];
        let bytes = encode_metadata(400, &images).unwrap();
        assert_eq!(bytes.len(), 40_976);
        assert_eq!(&bytes[..12], &[1, 0, 0, 0, 144, 1, 0, 0, 2, 0, 0, 0]);
        assert_eq!(decode_metadata(&bytes, 400).unwrap(), images);
        // Another frontier, overlapping or empty images are refused.
        assert!(decode_metadata(&bytes, 401).is_none());
        let overlapping = [
            images[0],
            ImageSpan {
                offset: 200,
                ..images[1]
            },
        ];
        assert!(decode_metadata(&encode_metadata(400, &overlapping).unwrap(), 400).is_none());
        let empty = [ImageSpan {
            rows: 0,
            ..images[0]
        }];
        assert!(decode_metadata(&encode_metadata(400, &empty).unwrap(), 400).is_none());
        let past = [ImageSpan {
            offset: 380,
            ..images[1]
        }];
        assert!(decode_metadata(&encode_metadata(400, &past).unwrap(), 400).is_none());
        // One record more than a checkpoint holds is not captured.
        let many = vec![images[0]; CONTINUATION_IMAGES + 1];
        assert!(encode_metadata(400, &many).is_err());
    }

    #[test]
    fn private_bytes_round_trip_in_any_pieces() {
        let values: Vec<f32> = (0..9).map(|i| i as f32 * 1.25 - 3.0).collect();
        let all: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut loaded = vec![0; 36];
        load_f32_bytes(&values, 0, &mut loaded);
        assert_eq!(loaded, all);
        for split in [0, 1, 2, 5, 17, 35, 36] {
            let mut restored = vec![0.0f32; 9];
            store_f32_bytes(&mut restored, split, &all[split..]);
            store_f32_bytes(&mut restored, 0, &all[..split]);
            assert_eq!(restored, values);
            let mut piece = vec![0; 36 - split];
            load_f32_bytes(&values, split, &mut piece);
            assert_eq!(piece, all[split..]);
        }
        // Pieces inside one value and across several, both ends partial.
        for (offset, len) in [(1, 2), (2, 1), (3, 6), (5, 22), (6, 0)] {
            let mut piece = vec![0; len];
            load_f32_bytes(&values, offset, &mut piece);
            assert_eq!(piece, all[offset..offset + len]);
            let mut restored = values.clone();
            restored[1] = 0.0;
            restored[2] = 0.0;
            store_f32_bytes(&mut restored, offset, &all[offset..offset + len]);
            let mut expected = values.clone();
            for word in [1, 2] {
                let mut bytes = [0u8; 4];
                for (i, byte) in bytes.iter_mut().enumerate() {
                    let at = word * 4 + i;
                    if at >= offset && at < offset + len {
                        *byte = all[at];
                    }
                }
                expected[word] = f32::from_le_bytes(bytes);
            }
            assert_eq!(restored, expected, "offset {offset} len {len}");
        }
    }

    #[test]
    fn window_ranges_wrap_the_ring_in_two_pieces() {
        assert_eq!(row_pieces(false, 512, 4, 600, 700), vec![2400..2800]);
        assert_eq!(row_pieces(true, 512, 4, 448, 512), vec![1792..2048]);
        assert_eq!(row_pieces(true, 512, 4, 600, 700), vec![352..752]);
        assert_eq!(row_pieces(true, 512, 4, 448, 576), vec![1792..2048, 0..256]);
    }

    #[test]
    fn coverage_must_reach_the_end_without_a_gap() {
        assert!(covered(vec![(64, 128), (0, 64)], 0, 128));
        assert!(covered(vec![(64, 128)], 64, 128));
        assert!(!covered(vec![(0, 60), (64, 128)], 0, 128));
        assert!(!covered(vec![(0, 64)], 0, 128));
        assert!(covered(Vec::new(), 0, 0));
    }
}

/// The gather queue on a stream of its own under a lock, as the model's
/// stream under its executor lock (no model needed): a copy launches at
/// once while nothing is queued, and joins the batch while the stream is
/// busy, a gather copies or the lock is held; a wait launches the batch,
/// also when its own copy launched before.
#[cfg(all(test, feature = "gpu"))]
mod gather_tests {
    #![allow(clippy::unwrap_used)]

    use gufo_hip::DeviceBuffer;
    use gufo_hip::cache_backing::PinnedPages;

    use super::*;

    struct Home(Mutex<Stream>);

    impl GatherHome for Home {
        fn with_stream(&self, f: &mut dyn FnMut(&Stream)) {
            f(&lock(&self.0));
        }

        fn try_with_stream(&self, f: &mut dyn FnMut(&Stream)) -> bool {
            self.0.try_lock().map(|stream| f(&stream)).is_ok()
        }
    }

    fn setup() -> (Arc<Home>, Arc<GatherQueue>) {
        let home = Arc::new(Home(Mutex::new(Stream::new().unwrap())));
        let queue = Arc::new(GatherQueue::new(home.clone()).unwrap());
        (home, queue)
    }

    /// Registered pages of `n` bytes holding a pattern of `seed`.
    fn source(n: usize, seed: u8) -> (Region, Vec<u8>) {
        let pattern: Vec<u8> = (0..n).map(|i| (i as u8).wrapping_mul(29) ^ seed).collect();
        let pages = PinnedPages::commit(n, true).unwrap();
        assert!(pages.is_registered());
        let region = Region::new(pages).prefix(n).unwrap();
        region.copy_from(&pattern).unwrap();
        (region, pattern)
    }

    /// `n` device bytes of the home stream, with the stream idle afterwards.
    fn target(home: &Home, n: usize) -> DeviceBuffer<u8> {
        let stream = lock(&home.0);
        let buffer = stream.alloc::<u8>(n).unwrap();
        stream.synchronize().unwrap();
        buffer
    }

    fn upload(
        queue: &Arc<GatherQueue>,
        source: &Region,
        target: &mut DeviceBuffer<u8>,
    ) -> Completion {
        queue
            .queue(1, |runs| {
                runs.upload(vec![(source.clone(), target.as_mut_slice())])
            })
            .expect("a gatherable copy")
    }

    /// Copies waiting in the batch.
    fn queued(queue: &GatherQueue) -> usize {
        lock(&queue.batch).jobs.len()
    }

    fn read(home: &Home, target: &DeviceBuffer<u8>) -> Vec<u8> {
        let mut bytes = vec![0; target.len()];
        lock(&home.0)
            .download(target.as_slice(), &mut bytes)
            .unwrap();
        bytes
    }

    #[test]
    fn copies_launch_at_once_while_nothing_is_queued() {
        let (home, queue) = setup();
        let n = 1 << 20;
        let (source, pattern) = source(n, 1);
        let mut target = target(&home, n);
        let mut done = upload(&queue, &source, &mut target);
        assert_eq!(queued(&queue), 0, "an idle stream launches at once");
        assert!(done.succeeded_after_wait());
        assert!(read(&home, &target) == pattern);
    }

    #[test]
    fn copies_join_the_batch_while_the_stream_is_busy_or_held() {
        let (home, queue) = setup();
        let n = 1 << 20;
        let (first, first_pattern) = source(n, 2);
        let (second, second_pattern) = source(n, 3);
        let mut a = target(&home, n);
        let mut b = target(&home, n);
        let mut busy = target(&home, 256 << 20);
        {
            let stream = lock(&home.0);
            for _ in 0..16 {
                stream.fill_bytes(busy.as_mut_slice(), 1).unwrap();
            }
        }
        let mut done_a = upload(&queue, &first, &mut a);
        let mut done_b = upload(&queue, &second, &mut b);
        assert_eq!(queued(&queue), 2, "a busy stream gathers the copies");
        assert!(!done_a.ready(), "not ready before the batch launches");
        assert!(done_a.succeeded_after_wait());
        assert_eq!(queued(&queue), 0, "the wait launched the batch");
        assert!(done_b.succeeded_after_wait());
        assert!(read(&home, &a) == first_pattern);
        assert!(read(&home, &b) == second_pattern);

        // A held lock (a forward in flight) also defers the launch. The
        // completion outlives the guard, so a failing check never waits
        // for the lock this thread holds.
        let mut done;
        let held = lock(&home.0);
        done = upload(&queue, &first, &mut b);
        assert_eq!(queued(&queue), 1, "a held lock gathers the copies");
        drop(held);
        assert!(done.succeeded_after_wait());
        assert!(read(&home, &b) == first_pattern);
    }

    #[test]
    fn copies_join_the_batch_while_a_gather_copies() {
        let (home, queue) = setup();
        let big = 512 << 20;
        let n = 1 << 20;
        let (large, large_pattern) = source(big, 4);
        let (small, small_pattern) = source(n, 5);
        let mut a = target(&home, big);
        let mut b = target(&home, n);
        let mut done_a = upload(&queue, &large, &mut a);
        assert_eq!(queued(&queue), 0, "an idle stream launches at once");
        let mut done_b = upload(&queue, &small, &mut b);
        assert_eq!(
            queued(&queue),
            1,
            "a gather in flight gathers the next copy"
        );
        // Waiting for the launched copy launches the batch first.
        assert!(done_a.succeeded_after_wait());
        assert_eq!(queued(&queue), 0, "the wait launched the batch");
        assert!(done_b.succeeded_after_wait());
        assert!(read(&home, &a) == large_pattern);
        assert!(read(&home, &b) == small_pattern);
    }
}
