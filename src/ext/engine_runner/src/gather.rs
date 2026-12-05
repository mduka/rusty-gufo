//! Gathered copies ([`Transfers::Gathered`](gufo_ext_llm::Transfers::Gathered),
//! the Gemma 4 extension's `CopyRuns` batches): a slot's device copies wait
//! for one launch of the engine's gather kernel on a stream. A copy that
//! finds no gather of the slot copying and nothing queued on the stream
//! launches the batch at once; otherwise the batch launches at the first
//! wait or when full. The kernel reads the descriptors in place from pinned
//! host memory.
//!
//! A capture gathers on the adapter's copy stream, which waits, GPU side,
//! only for the slot's own writes: the runner fences each slot's work at the
//! end of every call on it ([`CaptureFence`]); while that fence holds, the
//! slot's capture gathers queue on the copy stream behind it, with no engine
//! lock.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::{Completion, CompletionSignal, Region, TransferResult};
use gufo_ext_llm::{Engine, GatherLaunch};
use gufo_hip::cache_backing::{CopyRuns, Settled};
use gufo_hip::{DeviceSlice, Stream, StreamFence};

/// Runs one gather launch takes (`kBatchRuns`); a fuller batch launches
/// early.
const GATHER_RUNS: usize = 1024;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The stream a slot's gathers launch on, under the lock that guards it.
pub trait GatherHome: Send + Sync {
    /// Runs `f` on the stream, waiting for the lock.
    fn with_stream(&self, f: &mut dyn FnMut(&Stream));

    /// Runs `f` on the stream when no thread holds the lock, without
    /// waiting; false, without calling `f`, while one does.
    fn try_with_stream(&self, f: &mut dyn FnMut(&Stream)) -> bool;
}

/// The engine's stream under its lock.
pub(crate) struct EngineHome<E>(pub(crate) Arc<E>);

impl<E: Engine> GatherHome for EngineHome<E> {
    fn with_stream(&self, f: &mut dyn FnMut(&Stream)) {
        self.0.with_stream(|stream| f(stream));
    }

    fn try_with_stream(&self, f: &mut dyn FnMut(&Stream)) -> bool {
        self.0.try_with_stream(|stream| f(stream)).is_some()
    }
}

/// The adapter's copy stream, which captures gather on (the extension's
/// copy stream): it carries only gathers, each behind its slot's fence.
pub(crate) struct CopyStream(Mutex<Stream>);

impl CopyStream {
    pub(crate) fn new() -> Result<Self, String> {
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

/// Fences recorded on the engine's streams at the end of every runner call
/// on a slot (`Engine::with_streams`), and cleared at its start and by every
/// adapter call that writes the slot (the extension's per-session fences):
/// while they hold, the streams finished all of the slot's work once they
/// pass them.
#[derive(Debug, Default)]
pub(crate) struct CaptureFence {
    engine: Option<StreamFence>,
    sides: Vec<StreamFence>,
}

impl CaptureFence {
    pub(crate) fn clear(&mut self) {
        if let Some(fence) = &mut self.engine {
            fence.clear();
        }
        for fence in &mut self.sides {
            fence.clear();
        }
    }

    /// Fences the work queued so far on `stream` (the engine's) and on
    /// `sides`, the further streams of the slot's work.
    pub(crate) fn record(
        &mut self,
        stream: &Stream,
        sides: &[&Stream],
    ) -> Result<(), gufo_hip::HipError> {
        self.clear();
        while self.sides.len() < sides.len() {
            self.sides.push(StreamFence::new()?);
        }
        for (fence, side) in self.sides.iter_mut().zip(sides) {
            fence.record(side)?;
        }
        let fence = match &mut self.engine {
            Some(fence) => fence,
            None => self.engine.insert(StreamFence::new()?),
        };
        fence.record(stream)
    }

    /// The engine stream's fence, while the fences hold.
    pub(crate) fn holding(&self) -> Option<&StreamFence> {
        self.engine.as_ref().filter(|fence| fence.stream().is_some())
    }

    /// Waits on the host until the slot's work on every stream finished,
    /// without the engine's lock: the proof the capture's reads rely on.
    /// `None` while the fences do not hold.
    pub(crate) fn settle(&self) -> Option<Result<Settled, gufo_hip::HipError>> {
        let engine = self.holding()?;
        Some((|| {
            for fence in self.sides.iter().filter(|fence| fence.stream().is_some()) {
                fence.synchronize()?;
            }
            Settled::after(engine)
        })())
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

/// A slot's device copies waiting for one gather launch on its home's
/// stream (`State::{batch, batch_runs, gathers}`). A copy that joins the
/// batch while no gather of the slot is copying and the stream has no
/// queued work launches the batch at once (`Transfer`); otherwise the batch
/// launches at the first wait for any copy of the slot, or when it is full.
/// The descriptors of a launch stay in one of the batch's two pinned
/// regions, which the kernel reads in place (`cache_backing::CopyRuns`).
pub struct GatherQueue {
    home: Arc<dyn GatherHome>,
    launch: GatherLaunch,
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
    /// A queue launching `launch` on `home`'s stream.
    pub fn new(home: Arc<dyn GatherHome>, launch: GatherLaunch) -> Result<Self, String> {
        let mut runs = None;
        home.with_stream(&mut |stream| runs = Some(CopyRuns::new(stream, GATHER_RUNS)));
        let runs = runs.ok_or("no gather stream")?.map_err(|e| e.to_string())?;
        Ok(Self { home, launch, batch: Mutex::new(Batch { runs, jobs: Vec::new() }) })
    }

    /// Queues copies of memory of `fence`'s stream as one copy, behind the
    /// fence on the batch's stream (`CopyRuns::download_fenced`); `None`
    /// when they cannot be gathered.
    pub(crate) fn queue_fenced(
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
    pub fn queue(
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
        // that holds the engine's lock) launches at the first wait instead
        // and gathers the copies queued meanwhile. Event queries, a lock
        // attempt and a stream query: nothing here blocks.
        if batch.runs.idle() {
            let launch = self.launch;
            self.home.try_with_stream(&mut |stream| {
                if stream.query().unwrap_or(false) {
                    Self::launch_on(launch, &mut batch, stream);
                }
            });
        }
        Some(Completion::new(Box::new(GatherSignal { queue: self.clone(), job })))
    }

    /// Copies waiting in the batch.
    pub fn queued(&self) -> usize {
        lock(&self.batch).jobs.len()
    }

    /// Launches the batch on the home's stream, after the work queued
    /// there.
    fn launch(&self, batch: &mut Batch) {
        if !batch.jobs.is_empty() {
            let launch = self.launch;
            self.home.with_stream(&mut |stream| Self::launch_on(launch, batch, stream));
        }
    }

    /// Launches the batch on `stream`; every copy in it shares the launch's
    /// completion.
    fn launch_on(launch: GatherLaunch, batch: &mut Batch, stream: &Stream) {
        if batch.jobs.is_empty() {
            return;
        }
        let completion = match batch.runs.prepare(stream) {
            Ok(Some(prepared)) => {
                let launched = launch(stream, Some(&prepared)).map(|_| ());
                prepared
                    .finish(launched)
                    .unwrap_or_else(|_| Completion::settled(TransferResult::Failed))
            }
            Ok(None) | Err(_) => Completion::settled(TransferResult::Failed),
        };
        let launched = Arc::new(Mutex::new(Launched { completion, result: None }));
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
