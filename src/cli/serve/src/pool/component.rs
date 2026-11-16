//! Requests of a runner served through the component cache (Gufo v0.34.0
//! `TextRunnerPool::Request::Impl` over `ComponentTextCache::Lease`).
//!
//! The legacy continuation cache stays for runners without the opt-in
//! ([`TextModelRunner::uses_component_cache`]); this path follows C++
//! v0.34.0: passes end on the prefill alignment (#877) and outside
//! indivisible inputs (#1011), the lease plans the optional checkpoints, a
//! nearby stable boundary does not freeze the live frontier twice, and a
//! prefill frontier off the alignment is never kept live. Prompt and
//! boundary captures move the lease to a worker thread and back, as the
//! legacy path moves the state. A runner with in-pass checkpoints captures
//! planned checkpoints and prompt targets inside its passes (#963): the
//! step stops at each boundary ([`TextPrefillProgress::Boundary`]) while
//! the lease captures the slot there. Each step names the prompt tokens up
//! to the next frontier (`prefill_lookahead`) and the whole prompt's end
//! (#1069).

use std::thread::JoinHandle;

use gufo_core::text::{TextPrefillPass, TextPrefillProgress, TextRunnerNgramRows};

use super::*;
use crate::component_text_cache::{
    ComponentCacheMetrics, ComponentLease, ComponentSnapshot, ComponentTextCache,
};

/// A component capture's freeze of a live frontier just before a nearby
/// stable boundary doubles the synchronous cost of each tool-loop turn
/// (`kNearbyStableTokens`).
const NEARBY_STABLE_TOKENS: usize = 64;

type PromptCapture<R> = (ComponentLease<R>, Result<ComponentSnapshot>);
type BoundaryCapture<R> = (ComponentLease<R>, BoundaryOutcome);

/// What a boundary capture published.
#[derive(Debug, Clone, Copy, Default)]
struct BoundaryOutcome {
    snapshot_bytes: usize,
    snapshot_ms: f64,
}

/// A capture holding the lease on a worker, or its result taken on the
/// request's own thread.
enum Capture<R: TextModelRunner> {
    Prompt(JoinHandle<PromptCapture<R>>),
    PromptTaken(Result<ComponentSnapshot>),
    Boundary(JoinHandle<BoundaryCapture<R>>),
}

impl<R: TextModelRunner> Capture<R> {
    fn pending(&self) -> bool {
        match self {
            Self::Prompt(handle) => !handle.is_finished(),
            Self::Boundary(handle) => !handle.is_finished(),
            Self::PromptTaken(_) => false,
        }
    }
}

/// A capture a prefill step takes in place (`InPassCapture`).
#[derive(Debug, Clone, Copy)]
struct InPassCapture {
    position: usize,
    /// The prompt snapshot target, else a checkpoint.
    prompt: bool,
}

/// A prompt target captured in place, with the bytes it reserved; published
/// after the step as the request reaches it (`PromptCapture`).
struct InPassPrompt {
    position: usize,
    bytes: usize,
    snapshot: Option<ComponentSnapshot>,
    /// Its reservation keeps the request's fallback.
    preserve: bool,
    /// The cache refused the reservation; nothing was captured.
    refused: bool,
}

/// Where a planned prefill step runs: from `offset`, over at most
/// `max_input_tokens`, up to the model frontier `frontier`.
#[derive(Debug, Clone, Copy)]
struct PlannedStep {
    offset: usize,
    max_input_tokens: usize,
    frontier: usize,
    snapshot_position: usize,
    layer_groups: usize,
}

/// The immutable outcome of acquisition, readable while a worker holds the
/// lease.
#[derive(Debug, Clone, Copy, Default)]
struct Restored {
    cache_hit: bool,
    cached_tokens: usize,
    restored_bytes: usize,
    restore_ms: f64,
    disk_hit: bool,
    lookup: ContinuationLookup,
}

pub(super) struct ComponentRequest<R: TextModelRunner> {
    runner: Arc<R>,
    capabilities: TextRunnerCapabilities,
    /// `None` while a capture worker holds it.
    lease: Option<ComponentLease<R>>,
    restored: Restored,
    prompt: Vec<Token>,
    snapshot_tokens: Vec<Token>,
    /// Bounded intermediate positions retained in RAM before state advances.
    checkpoints: Vec<usize>,
    /// Checkpoints shared with other requests, retained like continuations.
    shared_checkpoints: Vec<usize>,
    generated: Vec<Token>,
    prefill_offset: usize,
    decode_ready: bool,
    /// The leased state's cumulative n-gram rows before this request ran.
    ngram_baseline: TextRunnerNgramRows,
    /// A failed model call may have partially mutated device state; never
    /// publish that state as a live continuation.
    state_reusable: bool,
    /// The caller's cancellation poll, checked before each prefill step; a
    /// step a partial-retention runner must finish runs without it.
    cancelled: Option<CancellationCheck>,
    stopped: bool,
    pending_selection: Option<TextDecodeSelection>,
    sampler: R::Sampler,
    context: Option<Arc<R::PromptContext>>,
    retain_fallback: bool,
    overlap_snapshots: bool,
    /// Where the branching fallback was taken; zero before.
    fallback_position: usize,
    /// `TextRunnerCapabilities::prefill_alignment`.
    alignment: usize,
    /// This turn's stable boundary when the reused frontier sits before it,
    /// so it is checkpointed after the frozen fallback instead of being
    /// skipped. Zero once taken, or when the two positions coincide.
    stable_prefix_position: usize,
    prompt_snapshot_attempted: bool,
    prompt_snapshot: Option<Arc<ComponentSnapshot>>,
    snapshot_metrics: CommitMetrics,
    snapshot_bytes: usize,
    retain_snapshot: bool,
    snapshot_start: Instant,
    capture: Option<Capture<R>>,
}

fn missing_lease() -> Error {
    Error::logic("component cache lease is held by a capture")
}

/// Captures and publishes an intermediate checkpoint at `position`
/// (`CaptureBoundarySnapshotNow`): copies others depend on compete like
/// continuation boundaries; the rest give way under pressure.
fn capture_boundary<R: TextModelRunner>(
    runner: &R,
    lease: &mut ComponentLease<R>,
    prompt: &[Token],
    position: usize,
    purpose: SnapshotPurpose,
) -> BoundaryOutcome {
    let started = Instant::now();
    let mut outcome = BoundaryOutcome::default();
    let mut bytes = 0;
    let mut reserved = false;
    let _ = (|| -> Result<()> {
        if runner.checkpoint_position(lease.state()?)? != position {
            return Ok(());
        }
        let prefix = &prompt[..position];
        bytes = lease.capture_bytes()?;
        // Intermediate copies must not displace the frontier this request
        // branched from, including its stable image or reasoning fallback.
        if lease.has_snapshot_for(prefix) {
            return Ok(());
        }
        reserved = lease.try_reserve_snapshot(bytes, position, true, purpose, prefix);
        if !reserved {
            return Ok(());
        }
        let snapshot = lease.capture()?;
        outcome.snapshot_bytes += lease.publish_snapshot(prefix.to_vec(), Arc::new(snapshot), true);
        reserved = false;
        Ok(())
    })();
    if reserved {
        lease.skip_snapshot(SnapshotEventReason::CaptureFailure, bytes, position);
    }
    outcome.snapshot_ms = elapsed_ms(started);
    outcome
}

fn spawn_capture<T: Send + 'static>(
    job: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<JoinHandle<T>> {
    std::thread::Builder::new()
        .name("gufo-snapshot".into())
        .spawn(job)
}

impl<R: TextModelRunner> ComponentRequest<R> {
    /// The request over a fresh lease (`Request::Impl`'s constructor).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        runner: Arc<R>,
        capabilities: TextRunnerCapabilities,
        mut lease: ComponentLease<R>,
        prompt: Vec<Token>,
        sampling: &SamplingConfig,
        context: Option<Arc<R::PromptContext>>,
        cache_prefix_tokens: usize,
        overlap_snapshots: bool,
        cancelled: Option<CancellationCheck>,
    ) -> Result<Self> {
        let sampler = runner.create_sampler(sampling, &prompt)?;
        let restored = Restored {
            cache_hit: lease.cache_hit(),
            cached_tokens: lease.cached_tokens(),
            restored_bytes: lease.restored_snapshot_bytes(),
            restore_ms: lease.restore_ms(),
            disk_hit: lease.restored_from_disk(),
            lookup: lease.lookup(),
        };
        let prefill_offset = restored.cached_tokens;
        let mut request = Self {
            runner,
            capabilities,
            lease: None,
            restored,
            snapshot_tokens: Vec::new(),
            checkpoints: Vec::new(),
            shared_checkpoints: Vec::new(),
            generated: Vec::new(),
            prefill_offset,
            decode_ready: prefill_offset == prompt.len(),
            ngram_baseline: TextRunnerNgramRows::default(),
            state_reusable: true,
            cancelled,
            stopped: false,
            pending_selection: None,
            sampler,
            context,
            retain_fallback: cache_prefix_tokens != 0,
            overlap_snapshots,
            fallback_position: 0,
            alignment: capabilities.prefill_alignment.max(1),
            stable_prefix_position: 0,
            prompt_snapshot_attempted: false,
            prompt_snapshot: None,
            snapshot_metrics: CommitMetrics::default(),
            snapshot_bytes: 0,
            retain_snapshot: false,
            snapshot_start: Instant::now(),
            capture: None,
            prompt,
        };
        // On a warm continuation the reused frontier is already a safe
        // fallback. Freeze it before prefill, then retain this turn's own
        // stable boundary before mutable assistant framing.
        let mut count = if cache_prefix_tokens == 0 {
            request.prompt.len()
        } else {
            cache_prefix_tokens
        };
        // Neither snapshots nor any other planned stop may split an
        // indivisible input. A stable boundary inside the first input leaves
        // nothing to retain.
        count = request.legal_stop(count, false)?;
        if count == 0 {
            count = request.prompt.len();
        }
        // A newly consumed image needs its own stable checkpoint. Otherwise
        // the next assistant turn can invalidate the complete prompt's
        // framing and force the image through prefill again from the older
        // text frontier.
        let new_images = request
            .context
            .as_ref()
            .is_some_and(|c| c.cache_identity_for(prefill_offset) != c.cache_identity_for(count));
        // A component capture copies the whole private state, so freezing a
        // live frontier just before a nearby stable boundary doubles the
        // synchronous cost of each tool-loop turn. Only an edit inside that
        // gap would need the frontier; it falls back to an earlier boundary.
        let nearby_stable =
            prefill_offset < count && count - prefill_offset <= NEARBY_STABLE_TOKENS;
        if request.retain_fallback
            && restored.cache_hit
            && prefill_offset <= count
            && !new_images
            && !nearby_stable
        {
            // Freezing the reused frontier must not cost this turn its own
            // stable boundary. A client that rewrites the assistant turn, as
            // one dropping reasoning does, diverges after that boundary, so
            // retaining only the frontier pins every later turn to the same
            // early position and the re-prefilled tail grows.
            if prefill_offset < count {
                request.stable_prefix_position = count;
            }
            count = prefill_offset;
        }
        if restored.disk_hit && prefill_offset == request.prompt.len() {
            count = request.prompt.len();
        }
        // Cancellation can leave a component live frontier past the stable
        // checkpoint. That earlier state cannot be captured here; keep its
        // immutable fallback and freeze the complete prompt before decoding.
        if prefill_offset > count {
            count = request.prompt.len();
        }
        // Capture the aligned boundary at or before each later target
        // instead: only it continues the prompt exactly. A reused frontier is
        // already the state this request continues. The complete prompt
        // stays exact: an unchanged retry continues it without prefill, and
        // a longer prompt never restores it.
        if request.alignment > 1 {
            request.stable_prefix_position = request.aligned(request.stable_prefix_position)?;
            if request.stable_prefix_position <= prefill_offset {
                request.stable_prefix_position = 0;
            }
            if count > prefill_offset && count < request.prompt.len() {
                // Raw completions have no earlier stable chat boundary.
                // Retain the aligned prompt tail too, or a longer request
                // loses all reuse when acquisition rejects the exact
                // unaligned prompt checkpoint.
                count = request.aligned(count)?.max(prefill_offset);
            } else {
                let aligned = request.aligned(count)?;
                if aligned > prefill_offset && aligned < count {
                    // A disabled cache (or a refused disk-only capture) must
                    // not split a pass for a fallback it cannot keep.
                    let bytes = lease.capture_bytes_at(aligned)?;
                    if lease.try_reserve_snapshot(
                        bytes,
                        aligned,
                        request.retain_fallback,
                        SnapshotPurpose::Continuation,
                        &request.prompt[..aligned],
                    ) {
                        count = aligned;
                    }
                }
            }
        }
        request.snapshot_tokens = request.prompt[..count].to_vec();
        // A live continuation can already be beyond the desired snapshot
        // point: keep its existing immutable checkpoint; never snapshot
        // mismatched state.
        request.prompt_snapshot_attempted = prefill_offset > count;
        if restored.cache_hit {
            request
                .runner
                .prepare_prefix_reuse(lease.state_mut()?, &request.prompt[..prefill_offset])?;
        }
        request.ngram_baseline = request.runner.ngram_rows(lease.state()?);
        let mut checkpoints = lease.planned_captures(cache_prefix_tokens);
        if request.alignment > 1 || request.context.is_some() {
            for position in &mut checkpoints {
                *position = request.aligned(*position)?;
            }
            checkpoints.retain(|&position| position > prefill_offset);
            checkpoints.sort_unstable();
            checkpoints.dedup();
        }
        request.checkpoints = checkpoints;
        request.lease = Some(lease);
        Ok(request)
    }

    fn lease(&self) -> Result<&ComponentLease<R>> {
        self.lease.as_ref().ok_or_else(missing_lease)
    }

    fn lease_mut(&mut self) -> Result<&mut ComponentLease<R>> {
        self.lease.as_mut().ok_or_else(missing_lease)
    }

    fn state_mut(&mut self) -> Result<&mut R::State> {
        self.lease_mut()?.state_mut()
    }

    /// The prompt context's stop for `position`; a context moving the wrong
    /// way would keep the loops below from ending.
    fn legal_stop(&self, position: usize, up: bool) -> Result<usize> {
        let Some(context) = &self.context else {
            return Ok(position);
        };
        let stop = context.prefill_stop(position, up);
        if (up && stop < position) || (!up && stop > position) {
            return Err(Error::logic(
                "prompt context moved a prefill stop the wrong way",
            ));
        }
        Ok(stop)
    }

    /// The nearest position at or before `position` where a pass may end: on
    /// the prefill alignment and outside every indivisible input.
    fn aligned(&self, mut position: usize) -> Result<usize> {
        loop {
            let next = self.legal_stop(position - position % self.alignment, false)?;
            if next == position {
                return Ok(position);
            }
            position = next;
        }
    }

    /// The nearest such position after `position`, or the prompt end.
    fn next_stop(&self, mut position: usize) -> Result<usize> {
        loop {
            if position >= self.prompt.len() {
                return Ok(self.prompt.len());
            }
            let mut next = position;
            let over = next % self.alignment;
            if over != 0 {
                next += self.alignment - over;
            }
            if next < self.prompt.len() {
                next = self.legal_stop(next, true)?;
            }
            if next == position {
                return Ok(position);
            }
            position = next;
        }
    }

    pub(super) fn cache_hit(&self) -> bool {
        self.restored.cache_hit
    }

    pub(super) fn cache_lookup(&self) -> ContinuationLookup {
        self.restored.lookup
    }

    pub(super) fn cached_prompt_tokens(&self) -> usize {
        self.restored.cached_tokens
    }

    pub(super) fn cache_restore_bytes(&self) -> usize {
        self.restored.restored_bytes
    }

    pub(super) fn cache_restore_ms(&self) -> f64 {
        self.restored.restore_ms
    }

    pub(super) fn cache_disk_hit(&self) -> bool {
        self.restored.disk_hit
    }

    pub(super) fn prompt(&self) -> &[Token] {
        &self.prompt
    }

    pub(super) fn prefill_position(&self) -> usize {
        self.prefill_offset
    }

    pub(super) fn prefill_complete(&self) -> bool {
        self.decode_ready
    }

    pub(super) fn input_identity(&self, token_count: usize) -> &[u8] {
        self.context
            .as_ref()
            .map_or(&[], |c| c.cache_identity_for(token_count))
    }

    /// The lease's report, with the tokens this request prefilled
    /// (`component_cache_metrics`); `None` while a capture holds the lease.
    pub(super) fn component_cache_metrics(&self) -> Option<ComponentCacheMetrics> {
        let mut report = self.lease.as_ref()?.metrics();
        report.prefilled = self.prefill_offset - self.restored.cached_tokens;
        Some(report)
    }

    /// `ShareCheckpoint`: the position, at most `common_tokens`, where this
    /// request publishes a RAM checkpoint before prefilling past it.
    pub(super) fn share_checkpoint(&mut self, common_tokens: usize) -> usize {
        if self.decode_ready
            || self.stopped
            || !self.capabilities.incremental_prefill
            || !self.capabilities.prefix_reuse
        {
            return 0;
        }
        // The complete prompt is retained only after decoding starts; share
        // the last prefill position instead so peers can start sooner.
        let Ok(target) = self.aligned(common_tokens.min(self.prompt.len() - 1)) else {
            return 0;
        };
        let offset = self.prefill_offset;
        if target <= offset {
            return 0;
        }
        // A peer can arrive while the stable-boundary copy is pending, or
        // just after it was published. Reuse that nearby frontier instead of
        // inserting another pass a few tokens later.
        if offset != 0 && target - offset <= SHARED_CHECKPOINT_SLACK {
            let capturing = match &self.capture {
                Some(Capture::Boundary(_)) => true,
                Some(_) => self.snapshot_tokens.len() == offset,
                None => false,
            };
            let published = self.fallback_position == offset
                && self
                    .lease
                    .as_ref()
                    .is_some_and(|lease| lease.has_snapshot_for(&self.prompt[..offset]));
            if capturing || published {
                return offset;
            }
        }
        // Prefill already publishes the fallback, this turn's stable
        // boundary and intermediate checkpoints before advancing past them.
        let mut planned = 0;
        let mut consider = |position: usize| {
            if position > offset && position <= target && position > planned {
                planned = position;
            }
        };
        if self.snapshot_tokens.len() < self.prompt.len() {
            consider(self.snapshot_tokens.len());
        }
        consider(self.stable_prefix_position);
        for &position in &self.checkpoints {
            consider(position);
        }
        let position = if planned != 0 && target - planned <= SHARED_CHECKPOINT_SLACK {
            planned
        } else {
            target
        };
        if position == target
            && let Err(index) = self.checkpoints.binary_search(&target)
        {
            self.checkpoints.insert(index, target);
        }
        // Prompt snapshots are retained as continuation boundaries already.
        if self.checkpoints.binary_search(&position).is_ok() {
            self.shared_checkpoints.push(position);
        }
        position
    }

    /// `CapturePromptSnapshot(wait)`.
    pub(super) fn capture_prompt_snapshot(&mut self, wait: bool) {
        if matches!(self.capture, Some(Capture::Boundary(_))) {
            if !wait && self.capture.as_ref().is_some_and(Capture::pending) {
                return;
            }
            self.finish_capture();
        }
        if !self.prompt_snapshot_attempted {
            self.start_prompt_snapshot(wait);
        }
        if let Some(capture) = &self.capture {
            if !wait && capture.pending() {
                return;
            }
            self.finish_capture();
        }
        if self.prompt_snapshot_attempted
            && self.prefill_offset == self.snapshot_tokens.len()
            && self.snapshot_tokens.len() < self.prompt.len()
        {
            self.advance_prompt_target();
        }
    }

    /// True once no capture is outstanding.
    pub(super) fn prepare_prompt_snapshot(&mut self) -> bool {
        self.capture_prompt_snapshot(false);
        self.capture.is_none()
    }

    pub(super) fn snapshot_pending(&self) -> bool {
        self.capture.as_ref().is_some_and(Capture::pending)
    }

    /// Publishes the captured prompt target and moves on to the next one.
    fn advance_prompt_target(&mut self) {
        // Keep both the branching fallback and the complete prompt. The
        // latter is captured after first-token publication, as for ordinary
        // requests; admission may refuse it without discarding the fallback.
        if let Some(snapshot) = self.prompt_snapshot.take()
            && self.retain_snapshot
            && let Some(lease) = self.lease.as_mut()
        {
            self.snapshot_metrics.snapshot_bytes += lease.publish_snapshot(
                self.snapshot_tokens.clone(),
                snapshot,
                self.fallback_position != 0,
            );
        }
        self.retain_snapshot = false;
        self.fallback_position = self.snapshot_tokens.len();
        // Take this turn's stable boundary next, before the complete prompt:
        // the boundary is a prefix of whatever the client sends next, while
        // the complete prompt ends in assistant framing the client may
        // rewrite.
        let stable = std::mem::take(&mut self.stable_prefix_position);
        self.snapshot_tokens = if stable > self.snapshot_tokens.len() && stable < self.prompt.len()
        {
            self.prompt[..stable].to_vec()
        } else {
            self.prompt.clone()
        };
        self.prompt_snapshot_attempted = false;
    }

    fn start_prompt_snapshot(&mut self, wait: bool) {
        if self.prompt_snapshot_attempted || self.prefill_offset != self.snapshot_tokens.len() {
            return;
        }
        self.prompt_snapshot_attempted = true;
        if !self.capabilities.prefix_reuse {
            return;
        }
        let tokens = self.snapshot_tokens.len();
        let Some(lease) = self.lease.as_mut() else {
            return;
        };
        if self.restored.cache_hit
            && !self.restored.disk_hit
            && self.restored.cached_tokens == tokens
            && lease.has_snapshot_for(&self.snapshot_tokens)
        {
            return;
        }
        self.snapshot_bytes = 0;
        let sized = (|| -> Result<usize> {
            if self.runner.checkpoint_position(lease.state()?)? != tokens {
                return Err(Error::logic("checkpoint position mismatch"));
            }
            lease.capture_bytes()
        })();
        match sized {
            Ok(bytes) => self.snapshot_bytes = bytes,
            Err(_) => {
                lease.skip_snapshot(SnapshotEventReason::CaptureFailure, 0, tokens);
                return;
            }
        }
        // The complete prompt behind a stable boundary is a retry copy; the
        // fallback and the turn's boundary are continuations.
        let complete = tokens == self.prompt.len();
        let purpose = if self.retain_fallback && complete {
            SnapshotPurpose::Retry
        } else {
            SnapshotPurpose::Continuation
        };
        self.retain_snapshot = lease.try_reserve_snapshot(
            self.snapshot_bytes,
            tokens,
            self.retain_fallback && (self.fallback_position == 0 || complete),
            purpose,
            &self.snapshot_tokens,
        );
        if !self.retain_snapshot {
            return;
        }
        self.snapshot_start = Instant::now();
        if wait {
            // A warm prefill must await its fallback before mutating
            // recurrent state: run that copy on this thread instead of
            // starting one only to join it. Post-token captures stay
            // asynchronous.
            let snapshot = catch_unwind(AssertUnwindSafe(|| lease.capture()))
                .unwrap_or_else(|_| Err(Error::runtime("snapshot capture panicked")));
            self.capture = Some(Capture::PromptTaken(snapshot));
            return;
        }
        let Some(mut lease) = self.lease.take() else {
            return;
        };
        // The closure only moves the lease in; a failed spawn drops it with
        // the closure, which ends this request's lease.
        match spawn_capture(move || {
            let snapshot = catch_unwind(AssertUnwindSafe(|| lease.capture()))
                .unwrap_or_else(|_| Err(Error::runtime("snapshot capture panicked")));
            (lease, snapshot)
        }) {
            Ok(handle) => self.capture = Some(Capture::Prompt(handle)),
            Err(_) => {
                self.retain_snapshot = false;
                self.state_reusable = false;
            }
        }
    }

    /// Joins any capture and returns its lease (`FinishSnapshot`).
    fn finish_capture(&mut self) {
        let Some(capture) = self.capture.take() else {
            return;
        };
        let snapshot = match capture {
            Capture::Boundary(handle) => {
                match handle.join() {
                    Ok((lease, outcome)) => {
                        self.lease = Some(lease);
                        self.snapshot_metrics.snapshot_bytes += outcome.snapshot_bytes;
                        self.snapshot_metrics.snapshot_ms += outcome.snapshot_ms;
                    }
                    // The lease went down with the worker.
                    Err(_) => self.state_reusable = false,
                }
                return;
            }
            Capture::PromptTaken(snapshot) => snapshot,
            Capture::Prompt(handle) => match handle.join() {
                Ok((lease, snapshot)) => {
                    self.lease = Some(lease);
                    snapshot
                }
                Err(_) => {
                    self.state_reusable = false;
                    Err(Error::runtime("snapshot capture thread failed"))
                }
            },
        };
        self.finish_prompt_snapshot(snapshot);
    }

    fn finish_prompt_snapshot(&mut self, snapshot: Result<ComponentSnapshot>) {
        self.snapshot_metrics.snapshot_ms += elapsed_ms(self.snapshot_start);
        let tokens = self.snapshot_tokens.len();
        let Ok(snapshot) = snapshot else {
            self.prompt_snapshot = None;
            if self.retain_snapshot
                && let Some(lease) = self.lease.as_mut()
            {
                lease.skip_snapshot(
                    SnapshotEventReason::CaptureFailure,
                    self.snapshot_bytes,
                    tokens,
                );
            }
            return;
        };
        let payload = snapshot.payload_bytes();
        if self.retain_snapshot && payload != self.snapshot_bytes {
            if let Some(lease) = self.lease.as_mut() {
                lease.skip_snapshot(SnapshotEventReason::ReservationMismatch, payload, tokens);
            }
            self.retain_snapshot = false;
        }
        self.prompt_snapshot = self.retain_snapshot.then(|| Arc::new(snapshot));
    }

    /// `CaptureBoundarySnapshot`: with more than one execution slot the copy
    /// runs on a worker, so it does not stall unrelated users (the scheduler
    /// parks this lease meanwhile); a single slot has no peer work to
    /// overlap with it.
    fn capture_boundary_snapshot(&mut self, position: usize, purpose: SnapshotPurpose) {
        if !self.capabilities.prefix_reuse {
            return;
        }
        if !self.overlap_snapshots {
            let Some(lease) = self.lease.as_mut() else {
                return;
            };
            let outcome = capture_boundary(&*self.runner, lease, &self.prompt, position, purpose);
            self.snapshot_metrics.snapshot_bytes += outcome.snapshot_bytes;
            self.snapshot_metrics.snapshot_ms += outcome.snapshot_ms;
            return;
        }
        let Some(mut lease) = self.lease.take() else {
            return;
        };
        let runner = self.runner.clone();
        let prefix = self.prompt[..position].to_vec();
        match spawn_capture(move || {
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                capture_boundary(&*runner, &mut lease, &prefix, position, purpose)
            }))
            .unwrap_or_default();
            (lease, outcome)
        }) {
            Ok(handle) => self.capture = Some(Capture::Boundary(handle)),
            // Optional caching must not fail the request, but the lease went
            // with the closure.
            Err(_) => self.state_reusable = false,
        }
    }

    pub(super) fn preview_first_token(&mut self) -> Result<Option<TextDecodeSelection>> {
        if !self.decode_ready
            || !self.generated.is_empty()
            || self.pending_selection.is_some()
            || self.stopped
        {
            return Ok(None);
        }
        // The scheduler previews before any capture starts; join one anyway
        // rather than race it for the lease.
        if self.capture.is_some() {
            self.finish_capture();
        }
        let mut sampler = self.sampler.clone();
        let runner = self.runner.clone();
        runner.preview_first_token(self.state_mut()?, &mut sampler)
    }

    pub(super) fn prepare_batch_execution(&mut self) -> Result<()> {
        let runner = self.runner.clone();
        runner.prepare_batch_execution(self.state_mut()?)
    }

    /// Retains an intermediate checkpoint at `position` while the runner
    /// exposes it inside a prefill step (`CaptureInPassCheckpoint`).
    /// Optional retention may refuse it; the live prefill stays valid either
    /// way.
    fn capture_in_pass_checkpoint(&mut self, position: usize) {
        let Self {
            lease,
            prompt,
            shared_checkpoints,
            snapshot_metrics,
            ..
        } = self;
        let Some(lease) = lease.as_mut() else {
            return;
        };
        let prefix = &prompt[..position];
        if lease.has_snapshot_for(prefix) {
            return;
        }
        let purpose = if shared_checkpoints.contains(&position) {
            SnapshotPurpose::BranchPoint
        } else {
            SnapshotPurpose::History
        };
        let mut bytes = 0;
        let mut reserved = false;
        let _ = (|| -> Result<()> {
            bytes = lease.capture_bytes()?;
            reserved = lease.try_reserve_snapshot(bytes, position, true, purpose, prefix);
            if !reserved {
                return Ok(());
            }
            let snapshot = lease.capture()?;
            snapshot_metrics.snapshot_bytes +=
                lease.publish_snapshot(prefix.to_vec(), Arc::new(snapshot), true);
            reserved = false;
            Ok(())
        })();
        if reserved {
            lease.skip_snapshot(SnapshotEventReason::CaptureFailure, bytes, position);
        }
    }

    /// Captures the prompt target at `position` while the runner exposes it
    /// inside a prefill step; the step publishes it after it ends.
    fn capture_in_pass_prompt(&mut self, position: usize, taken: &mut Vec<InPassPrompt>) {
        // Only the first target keeps the request's fallback.
        let preserve = taken.is_empty() && self.retain_fallback && self.fallback_position == 0;
        let mut capture = InPassPrompt {
            position,
            bytes: self.snapshot_bytes,
            snapshot: None,
            preserve,
            refused: false,
        };
        let Self { lease, prompt, .. } = self;
        if let Some(lease) = lease.as_mut() {
            let _ = (|| -> Result<()> {
                // A checkpoint captured before it in this step took the
                // lease's reservation and shares rows with it: reserve what
                // this capture adds now.
                capture.bytes = lease.capture_bytes()?;
                capture.refused = !lease.try_reserve_snapshot(
                    capture.bytes,
                    position,
                    preserve,
                    SnapshotPurpose::Continuation,
                    &prompt[..position],
                );
                if !capture.refused {
                    capture.snapshot = lease.capture().ok();
                }
                Ok(())
            })();
        }
        taken.push(capture);
    }

    /// The captures a step from `offset` takes in place, ascending, without
    /// ending a pass there: intermediate checkpoints and the prompt snapshot
    /// targets, whether the current prompt target is among them, and where
    /// the step must stop. The first boundary the runner cannot capture in
    /// place ends the step and is captured after it, as are all of them for
    /// other runners. An in-place prompt target is admitted before the
    /// pass, as for a prompt snapshot captured after one.
    fn plan_in_pass(
        &mut self,
        offset: usize,
        max_input_tokens: usize,
        snapshot_position: usize,
    ) -> Result<(Vec<InPassCapture>, bool, usize)> {
        let mut in_pass = Vec::new();
        let mut in_pass_prompt = false;
        let mut stop = self.prompt.len();
        if !self.capabilities.in_pass_checkpoint {
            if let Some(&first) = self.checkpoints.first() {
                stop = first;
            }
            return Ok((in_pass, in_pass_prompt, stop));
        }
        // The prompt targets this step may reach in turn: the current one,
        // then the stable boundary the target moves to after a frozen
        // fallback. The complete prompt follows the step.
        let mut targets = Vec::new();
        if !self.prompt_snapshot_attempted
            && offset < snapshot_position
            && snapshot_position < self.prompt.len()
        {
            targets.push(snapshot_position);
            let stable = self.stable_prefix_position;
            if stable > snapshot_position && stable < self.prompt.len() {
                targets.push(stable);
            }
        }
        let mut candidates: Vec<InPassCapture> = self
            .checkpoints
            .iter()
            .filter(|&position| !targets.contains(position))
            .map(|&position| InPassCapture {
                position,
                prompt: false,
            })
            .collect();
        for &position in &targets {
            let at = candidates.partition_point(|c| c.position <= position);
            candidates.insert(
                at,
                InPassCapture {
                    position,
                    prompt: true,
                },
            );
        }
        let max_in_pass = self.capabilities.max_in_pass_checkpoints.max(1);
        for candidate in candidates {
            if candidate.position >= offset + max_input_tokens {
                break;
            }
            // The runner captures a bounded number of boundaries per step;
            // the next one ends this step and is captured after it.
            if in_pass.len() == max_in_pass {
                stop = candidate.position;
                break;
            }
            let lease = self.lease.as_mut().ok_or_else(missing_lease)?;
            let mut bytes = self.runner.prefill_checkpoint_bytes(
                lease.state()?,
                &self.prompt,
                offset,
                max_input_tokens,
                candidate.position,
            )?;
            if bytes.is_some() && candidate.position == snapshot_position {
                // Later targets are admitted when captured.
                let claim = lease.capture_bytes_at(snapshot_position)?;
                if lease.try_reserve_snapshot(
                    claim,
                    snapshot_position,
                    self.retain_fallback && self.fallback_position == 0,
                    SnapshotPurpose::Continuation,
                    &self.snapshot_tokens,
                ) {
                    self.snapshot_bytes = claim;
                    self.retain_snapshot = true;
                    self.prompt_snapshot_attempted = true;
                    in_pass_prompt = true;
                } else {
                    bytes = None;
                }
            }
            // A later prompt target is taken in place only after the ones
            // before it.
            if bytes.is_none() || (candidate.prompt && !in_pass_prompt) {
                stop = candidate.position;
                break;
            }
            in_pass.push(candidate);
        }
        Ok((in_pass, in_pass_prompt, stop))
    }

    /// Runs one planned prefill step with its layer-group yields and
    /// in-pass captures; `taken` collects the prompt targets captured in
    /// place, `checkpoint_ms` the time the captures took.
    fn run_prefill_step(
        &mut self,
        planned: PlannedStep,
        in_pass: &[InPassCapture],
        yield_round: &mut dyn FnMut(),
        taken: &mut Vec<InPassPrompt>,
        checkpoint_ms: &mut f64,
    ) -> Result<TextPrefillStep> {
        let PlannedStep {
            offset,
            max_input_tokens,
            frontier,
            snapshot_position,
            layer_groups,
        } = planned;
        // Fallback captures and admission finish before backing is prepared.
        let remaining = self.prompt.len() - offset;
        self.lease_mut()?
            .prepare_prefill(remaining.min(max_input_tokens));
        // The following step starts at this frontier and stops at the next
        // one, so the runner may read its inputs during this step.
        // Checkpoints and prompt targets end the following step only when
        // this runner cannot take them in place.
        let mut lookahead_end = self.prompt.len();
        if !self.capabilities.in_pass_checkpoint {
            for &point in &self.checkpoints {
                if point > frontier {
                    lookahead_end = lookahead_end.min(point);
                }
            }
            if snapshot_position > frontier {
                lookahead_end = lookahead_end.min(snapshot_position);
            }
        }
        let boundaries: Vec<usize> = in_pass.iter().map(|c| c.position).collect();
        let runner = self.runner.clone();
        let mut progress = {
            let Self { lease, prompt, .. } = &mut *self;
            let lease = lease.as_mut().ok_or_else(missing_lease)?;
            let pass = TextPrefillPass {
                prompt: &prompt[..frontier],
                offset,
                max_input_tokens,
                checkpoint: None,
                boundaries: &boundaries,
                layer_groups,
                lookahead: &prompt[frontier..lookahead_end],
                prompt_end: prompt.len(),
            };
            runner.begin_prefill(lease.state_mut()?, pass)?
        };
        loop {
            match progress {
                TextPrefillProgress::Paused => {
                    yield_round();
                    progress = runner.resume_prefill(self.state_mut()?)?;
                }
                TextPrefillProgress::Boundary(index) => {
                    // In-pass checkpoint `index`, read while the runner
                    // exposes it. The captures drain their transfers before
                    // the step goes on.
                    let capture = *in_pass.get(index).ok_or_else(|| {
                        Error::runtime("text runner reached an unplanned in-pass boundary")
                    })?;
                    let started = Instant::now();
                    if capture.prompt {
                        self.capture_in_pass_prompt(capture.position, taken);
                    } else {
                        self.capture_in_pass_checkpoint(capture.position);
                    }
                    *checkpoint_ms += elapsed_ms(started);
                    progress = runner.resume_prefill(self.state_mut()?)?;
                }
                TextPrefillProgress::Done(step) => return Ok(step),
                TextPrefillProgress::Interrupted => {
                    // Only a cancelled step the runner rolled back to its
                    // start leaves a reusable state.
                    let cancelled = self.cancelled.as_ref().is_some_and(|c| c());
                    let position = runner.checkpoint_position(self.lease()?.state()?)?;
                    if !self.capabilities.prefill_rollback || !cancelled || position != offset {
                        return Err(Error::runtime("invalid interrupted prefill frontier"));
                    }
                    self.state_reusable = true;
                    return Err(Error::runtime("generation cancelled"));
                }
                TextPrefillProgress::Through(_) => {
                    return Err(Error::runtime(
                        "text runner returned a prefill step of the wrong kind",
                    ));
                }
            }
        }
    }

    /// Publishes a prompt target the step captured in place, then moves on
    /// to the next target.
    fn publish_in_pass_prompt(&mut self, capture: InPassPrompt) {
        self.prompt_snapshot_attempted = true;
        self.snapshot_bytes = capture.bytes;
        let payload = capture
            .snapshot
            .as_ref()
            .map_or(0, ComponentSnapshot::payload_bytes);
        let Self {
            lease,
            prompt,
            prefill_offset,
            ..
        } = self;
        let retained = match lease.as_mut() {
            Some(lease) => {
                // Checkpoints captured after it in the step reserved for
                // themselves. Publication admits under the lease's
                // reservation, so restore this target's continuation purpose
                // first.
                let reserved = capture.snapshot.is_some()
                    && lease.try_reserve_snapshot(
                        capture.bytes,
                        capture.position,
                        capture.preserve,
                        SnapshotPurpose::Continuation,
                        &prompt[..capture.position],
                    );
                let retained =
                    reserved && *prefill_offset > capture.position && payload == capture.bytes;
                if !retained && !capture.refused {
                    lease.skip_snapshot(
                        if reserved {
                            SnapshotEventReason::ReservationMismatch
                        } else {
                            SnapshotEventReason::ByteCapacity
                        },
                        payload,
                        capture.position,
                    );
                }
                retained
            }
            None => false,
        };
        self.retain_snapshot = retained;
        if retained {
            self.prompt_snapshot = capture.snapshot.map(Arc::new);
        }
        self.advance_prompt_target();
    }

    /// `Prefill(budget, layer_groups, yield)`.
    pub(super) fn prefill_layered(
        &mut self,
        max_input_tokens: usize,
        layer_groups: usize,
        yield_round: &mut dyn FnMut(),
    ) -> Result<TextPrefillStep> {
        if self.pending_selection.is_some() {
            return Err(Error::logic(
                "text runner cannot prefill with a pending decode token",
            ));
        }
        if self.stopped {
            return Err(Error::logic("text runner request already stopped"));
        }
        if self.decode_ready {
            return Ok(TextPrefillStep {
                consumed_tokens: 0,
                decode_ready: true,
            });
        }
        if max_input_tokens == 0 {
            return Err(Error::invalid(
                "text runner prefill budget must be at least one token",
            ));
        }
        // A step after this request's own steps starts on the alignment: a
        // pass continuing an unaligned prompt pass would not match one pass
        // over the prompt.
        debug_assert!(
            self.prefill_offset == self.restored.cached_tokens
                || self.prefill_offset.is_multiple_of(self.alignment)
        );
        // Join any capture before mutating its state.
        self.capture_prompt_snapshot(true);
        let snapshot_position = self.snapshot_tokens.len();
        let offset = self.prefill_offset;
        self.checkpoints.retain(|&position| position > offset);
        let mut max_input_tokens = max_input_tokens;
        // A budget-limited pass ends on an aligned position, so the next
        // pass continues the prompt exactly: shorter, or a budget below the
        // alignment runs to the next one. Every capture boundary is aligned
        // already, so neither crosses one.
        let end = offset + max_input_tokens;
        if end < self.prompt.len() && !end.is_multiple_of(self.alignment) {
            let over = end % self.alignment;
            max_input_tokens = if max_input_tokens > over {
                max_input_tokens - over
            } else {
                (max_input_tokens + self.alignment - over).min(self.prompt.len() - offset)
            };
        }
        // Nor does it end inside an indivisible input: it ends before one,
        // or a step starting at one consumes it whole, beyond the budget.
        // Every planned stop is legal already, so later clamps keep the
        // step legal.
        let end = offset + max_input_tokens;
        if self.context.is_some() && end < self.prompt.len() {
            let mut stop = self.aligned(end)?;
            if stop <= offset {
                stop = self.next_stop(offset + 1)?;
            }
            max_input_tokens = stop - offset;
        }
        let (in_pass, in_pass_prompt, stop) =
            self.plan_in_pass(offset, max_input_tokens, snapshot_position)?;
        if stop < offset + max_input_tokens {
            max_input_tokens = stop - offset;
        }
        if !in_pass_prompt && offset < snapshot_position {
            max_input_tokens = max_input_tokens.min(snapshot_position - offset);
        }
        let remaining = self.prompt.len() - offset;
        if self.cancelled.as_ref().is_some_and(|c| c()) {
            return Err(Error::runtime("generation cancelled"));
        }
        self.state_reusable = false;
        // Complete the model frontier at the cache boundary, including
        // logits and draft catch-up, so its snapshot restores independently.
        let frontier = if !in_pass_prompt && offset < snapshot_position {
            snapshot_position
        } else {
            self.prompt.len()
        }
        .min(stop);
        // A runner must either roll back an interrupted step or finish it
        // before cancellation can retain the completed frontier: such a step
        // runs without the cancellation check, which returns after it.
        let finish_step = self.capabilities.partial_prefill_retention
            && !self.capabilities.prefill_rollback
            && self.cancelled.is_some();
        if finish_step {
            self.state_mut()?.set_cancellation_check(None);
        }
        let mut taken = Vec::new();
        let mut checkpoint_ms = 0.0;
        let outcome = self.run_prefill_step(
            PlannedStep {
                offset,
                max_input_tokens,
                frontier,
                snapshot_position,
                layer_groups,
            },
            &in_pass,
            yield_round,
            &mut taken,
            &mut checkpoint_ms,
        );
        if finish_step {
            let check = self.cancelled.clone();
            if let Ok(state) = self.state_mut() {
                state.set_cancellation_check(check);
            }
        }
        self.snapshot_metrics.snapshot_ms += checkpoint_ms;
        let mut step = outcome?;
        let maximum_consumed = remaining.min(max_input_tokens);
        if step.consumed_tokens == 0 || step.consumed_tokens > maximum_consumed {
            return Err(Error::runtime(
                "text runner returned an invalid prefill token count",
            ));
        }
        self.prefill_offset += step.consumed_tokens;
        if self.legal_stop(self.prefill_offset, false)? != self.prefill_offset {
            return Err(Error::runtime(
                "text runner stopped prefill inside an indivisible input",
            ));
        }
        let reached_frontier = self.prefill_offset == self.prompt.len();
        if step.decode_ready != (self.prefill_offset == frontier) {
            return Err(Error::runtime(
                "text runner returned an inconsistent prefill boundary",
            ));
        }
        self.decode_ready = reached_frontier;
        step.decode_ready = reached_frontier;
        self.state_reusable = true;
        if in_pass_prompt && taken.is_empty() {
            taken.push(InPassPrompt {
                position: snapshot_position,
                bytes: self.snapshot_bytes,
                snapshot: None,
                preserve: false,
                refused: false,
            });
        }
        for capture in taken {
            // The prompt target moves through the targets planned above.
            if self.snapshot_tokens.len() != capture.position {
                break;
            }
            self.publish_in_pass_prompt(capture);
        }
        if !reached_frontier && self.prefill_offset == self.snapshot_tokens.len() {
            self.capture_prompt_snapshot(false);
        }
        // Checkpoints this step captured in place are behind its frontier.
        let position = self.prefill_offset;
        self.checkpoints
            .retain(|&checkpoint| checkpoint >= position);
        let history = self.checkpoints.first() == Some(&position);
        if history {
            self.checkpoints.remove(0);
        }
        // A prompt or fallback capture also persists this boundary: do not
        // start a second worker over the same state.
        if history && position != self.snapshot_tokens.len() {
            let purpose = if self.shared_checkpoints.contains(&position) {
                SnapshotPurpose::BranchPoint
            } else {
                SnapshotPurpose::History
            };
            self.capture_boundary_snapshot(position, purpose);
        }
        Ok(step)
    }

    pub(super) fn select_next(&mut self) -> Result<TextDecodeSelection> {
        if !self.decode_ready {
            return Err(Error::logic(
                "text runner cannot decode before prefill completes",
            ));
        }
        if self.pending_selection.is_some() {
            return Err(Error::logic(
                "text runner decode token must be advanced before selecting another",
            ));
        }
        if self.stopped {
            return Err(Error::logic("text runner request already stopped"));
        }
        self.state_reusable = false;
        let runner = self.runner.clone();
        let Self { lease, sampler, .. } = self;
        let lease = lease.as_mut().ok_or_else(missing_lease)?;
        let selection = runner.select_next(lease.state_mut()?, sampler)?;
        self.state_reusable = true;
        if selection.stop {
            self.stopped = true;
            return Ok(selection);
        }
        self.sampler.accept(selection.token);
        self.generated.push(selection.token);
        self.pending_selection = Some(selection.clone());
        Ok(selection)
    }

    pub(super) fn advance(&mut self) -> Result<()> {
        let Some(token) = self.pending_selection.as_ref().map(|s| s.token) else {
            return Err(Error::logic(
                "text runner request has no selected token to advance",
            ));
        };
        self.capture_prompt_snapshot(true);
        self.state_reusable = false;
        let runner = self.runner.clone();
        runner.advance(self.state_mut()?, token)?;
        self.pending_selection = None;
        self.state_reusable = true;
        Ok(())
    }

    pub(super) fn decode_step(&mut self, max_tokens: usize) -> Result<TextDecodeStep> {
        if !self.decode_ready {
            return Err(Error::logic(
                "text runner cannot decode before prefill completes",
            ));
        }
        if self.pending_selection.is_some() {
            return Err(Error::logic(
                "text runner cannot decode a step with a pending token",
            ));
        }
        if self.stopped {
            return Err(Error::logic("text runner request already stopped"));
        }
        if max_tokens == 0 {
            return Err(Error::invalid(
                "text runner decode step budget must be at least one token",
            ));
        }
        self.capture_prompt_snapshot(true);
        self.state_reusable = false;
        let runner = self.runner.clone();
        let Self { lease, sampler, .. } = self;
        let lease = lease.as_mut().ok_or_else(missing_lease)?;
        let step = runner.decode_step(lease.state_mut()?, max_tokens, sampler)?;
        self.record_step(&step, max_tokens)?;
        Ok(step)
    }

    /// Accepts a decode step's selections.
    fn record_step(&mut self, step: &TextDecodeStep, max_tokens: usize) -> Result<()> {
        if step.selections.len() > max_tokens || (step.selections.is_empty() && !step.stop) {
            return Err(Error::runtime(
                "text runner returned an invalid decode step",
            ));
        }
        for selection in &step.selections {
            if selection.stop {
                return Err(Error::runtime(
                    "text runner decode step contains an embedded stop selection",
                ));
            }
            self.sampler.accept(selection.token);
            self.generated.push(selection.token);
        }
        self.stopped = step.stop;
        self.state_reusable = true;
        Ok(())
    }

    fn clear_cancellation(&mut self) {
        if let Some(lease) = self.lease.as_mut()
            && let Ok(state) = lease.state_mut()
        {
            state.set_cancellation_check(None);
        }
    }

    /// The n-gram rows this request gathered (`ngram_rows`).
    fn ngram_rows(&self) -> TextRunnerNgramRows {
        self.lease
            .as_ref()
            .and_then(|lease| lease.state().ok())
            .map_or_else(TextRunnerNgramRows::default, |state| {
                self.runner.ngram_rows(state).since(&self.ngram_baseline)
            })
    }

    /// Commits through the lease and reports what it kept.
    fn finish(mut self, tokens: Vec<Token>) -> Result<CommitMetrics> {
        let mut metrics = std::mem::take(&mut self.snapshot_metrics);
        // Read before the commit returns the leased state.
        metrics.ngram_rows = self.ngram_rows();
        let snapshot_tokens = std::mem::take(&mut self.snapshot_tokens);
        let prompt_snapshot = self.prompt_snapshot.take();
        let lease = self.lease.as_mut().ok_or_else(missing_lease)?;
        metrics.snapshot_bytes += lease.commit(snapshot_tokens, prompt_snapshot, tokens)?;
        metrics.component_cache = self.component_cache_metrics();
        if let Some(component) = &metrics.component_cache {
            metrics.disk_queued_bytes = component.disk_queued_bytes;
            metrics.disk_enqueue_ms = component.disk_enqueue_ms;
        }
        Ok(metrics)
    }

    /// `Commit`: keeps the immutable prompt frontier and the final live
    /// state.
    pub(super) fn commit(mut self) -> Result<CommitMetrics> {
        if !self.decode_ready {
            return Err(Error::logic(
                "text runner cannot commit before prefill completes",
            ));
        }
        if self.pending_selection.is_some() {
            if self.capabilities.final_token_advance_required {
                return Err(Error::logic(
                    "text runner cannot commit an unadvanced decode token",
                ));
            }
            self.pending_selection = None;
        }
        self.capture_prompt_snapshot(true);
        self.clear_cancellation();
        if !self.capabilities.prefix_reuse {
            self.invalidate();
            return Ok(CommitMetrics::default());
        }
        let mut checkpoint = self.prompt.clone();
        checkpoint.extend_from_slice(&self.generated);
        let position = self.runner.checkpoint_position(self.lease()?.state()?)?;
        if position < self.restored.cached_tokens || position > checkpoint.len() {
            return Err(Error::runtime(format!(
                "text runner checkpoint is outside executed token history: position={position} \
                 cached={} prompt={} generated={}",
                self.restored.cached_tokens,
                self.prompt.len(),
                self.generated.len()
            )));
        }
        checkpoint.truncate(position);
        // As in cancellation: an unaligned prefill frontier is not kept
        // live. The lease drops the state after publishing the prompt
        // snapshot, which reads its positions.
        if !position.is_multiple_of(self.alignment)
            && position > self.restored.cached_tokens
            && position <= self.prefill_offset
        {
            checkpoint.clear();
        }
        self.finish(checkpoint)
    }

    /// `Cancel`: keeps only completed model work and an already captured
    /// prompt snapshot; neither advances nor samples.
    pub(super) fn cancel(mut self) -> CommitMetrics {
        // Join only an existing capture; cancellation must not start a new
        // copy or execute the pending token merely to retain the session.
        if self.capture.is_some() {
            self.finish_capture();
        }
        self.clear_cancellation();
        if !self.capabilities.prefix_reuse {
            self.invalidate();
            return CommitMetrics::default();
        }
        let kept = (|| -> Result<Vec<Token>> {
            let mut checkpoint = Vec::new();
            // A partial-retention runner keeps any frontier it reached.
            if self.state_reusable
                && (self.decode_ready
                    || self.prefill_offset == self.snapshot_tokens.len()
                    || self.prefill_offset == self.fallback_position
                    || (self.capabilities.partial_prefill_retention
                        && self.prefill_offset > self.restored.cached_tokens))
            {
                let runner = self.runner.clone();
                if self.decode_ready {
                    runner.prepare_cancellation(self.state_mut()?)?;
                }
                checkpoint.extend_from_slice(&self.prompt[..self.prefill_offset]);
                if self.decode_ready {
                    checkpoint.extend_from_slice(&self.generated);
                }
                let position = runner.checkpoint_position(self.lease()?.state()?)?;
                if position < self.restored.cached_tokens || position > checkpoint.len() {
                    return Err(Error::runtime(
                        "cancelled checkpoint is outside completed work",
                    ));
                }
                checkpoint.truncate(position);
                // This request's prefill frontier off the alignment cannot
                // continue the prompt exactly; a decoded or reused frontier
                // is kept there.
                if !position.is_multiple_of(self.alignment)
                    && position > self.restored.cached_tokens
                    && position <= self.prefill_offset
                {
                    checkpoint.clear();
                }
            } else {
                TextRunnerState::invalidate(self.state_mut()?);
            }
            Ok(checkpoint)
        })();
        let Ok(checkpoint) = kept else {
            self.invalidate();
            return CommitMetrics::default();
        };
        self.finish(checkpoint).unwrap_or_default()
    }

    /// Discards the request's state.
    pub(super) fn invalidate(&mut self) {
        if self.capture.is_some() {
            self.finish_capture();
        }
        self.clear_cancellation();
        if let Some(lease) = self.lease.as_mut() {
            lease.invalidate();
        }
    }
}

impl<R: TextModelRunner> Drop for ComponentRequest<R> {
    fn drop(&mut self) {
        // A capture worker holds the lease: join it before the lease goes,
        // then let the lease's own drop release the slot.
        if self.capture.is_some() {
            self.finish_capture();
        }
        self.clear_cancellation();
    }
}

impl<R: TextModelRunner> TextRunnerPool<R> {
    /// Builds the component cache of a runner with the opt-in
    /// (`TextRunnerPool::Impl`): the RAM budget is the explicit limit or
    /// the automatic one, within the ceiling the host keeps above its
    /// reserve after the sessions allocate.
    pub(super) fn component_cache(
        runner: &Arc<R>,
        state_count: usize,
        disk_cache: Option<&TextRunnerDiskCacheOptions>,
        ram_cache: TextRunnerRamCacheOptions,
    ) -> Result<ComponentTextCache<R>> {
        let claim = runner.resource_claim();
        let automatic = claim.retained_snapshot_capacity_bytes.unwrap_or(0);
        let ceiling = claim.retained_snapshot_ceiling_bytes.unwrap_or(automatic);
        let requested = if ram_cache.capacity_bytes != 0 {
            ram_cache.capacity_bytes
        } else {
            TextRunnerRamCacheOptions::AUTOMATIC_MAX_BYTES.min(automatic)
        };
        // An upper bound: providers commit backing only as captures need
        // it. Slots allocate under the ceiling; what they pin is charged on
        // top. The cache's own metadata still needs a little room, or the
        // load fails before it can serve with the RAM cache off.
        let cache = ComponentTextCache::new(
            runner.clone(),
            state_count,
            requested.min(ceiling),
            disk_cache,
            ram_cache.capacity_bytes == 0,
            ceiling.max(ComponentTextCache::<R>::OFF_METADATA_BYTES),
            ram_cache.enabled,
        )
        .map_err(|error| {
            // Exhaustion has no message of its own; name the budget.
            if error.message() == gufo_cache::Error::Exhausted.to_string() {
                Error::runtime(format!(
                    "the RAM cache budget was exhausted while preparing {state_count} \
                     sessions; use fewer --sessions, a smaller --context, or \
                     --cache-ram-bytes off"
                ))
            } else {
                error
            }
        })?;
        // An explicit budget the host cannot hold is trimmed. Say so: the
        // user asked for that much retention and gets less.
        let granted = cache.ram_budget();
        if ram_cache.enabled && ram_cache.capacity_bytes != 0 && granted < ram_cache.capacity_bytes
        {
            logging::warn(
                "cache",
                &format!(
                    "schema=component-cache-v1 event=ram_cache_trimmed requested_bytes={} \
                     capacity_bytes={granted}",
                    ram_cache.capacity_bytes
                ),
            );
        }
        Ok(cache)
    }

    /// When a text-only prompt repeats an idle live frontier's text, uses
    /// that frontier's tokens for it, so a different split of a previous
    /// answer does not lose the frontier (#1154, `AlignToLiveFrontier`).
    /// Moves `cache_prefix_tokens` with the rewrite; `chat_template` allows
    /// whitespace the template trimmed from the edges of a reply. Runners on
    /// the continuation cache keep their prompt.
    pub fn align_to_live_frontier(
        &self,
        prompt: &mut Vec<Token>,
        cache_prefix_tokens: &mut usize,
        chat_template: bool,
    ) -> bool {
        self.component.as_ref().is_some_and(|cache| {
            cache.align_to_live_frontier(
                prompt,
                cache_prefix_tokens,
                self.validated.descriptor.max_context as usize,
                chat_template,
            )
        })
    }

    /// Leases a slot through the component cache (`TextRunnerPool::Acquire`).
    pub(super) fn acquire_component(
        &self,
        cache: &ComponentTextCache<R>,
        prompt: Vec<Token>,
        options: AcquireOptions<R::PromptContext>,
    ) -> Result<PoolRequest<R>> {
        let AcquireOptions {
            sampling,
            is_cancelled,
            context,
            reuse_prompt,
            cache_prefix_tokens,
            stop_at_eos,
            persist,
        } = options;
        sampling.validate()?;
        if prompt.is_empty() {
            return Err(Error::invalid("text runner prompt must not be empty"));
        }
        if prompt.len() > self.validated.descriptor.max_context as usize {
            return Err(Error::length("text runner prompt exceeds model context"));
        }
        if cache_prefix_tokens > prompt.len() {
            return Err(Error::invalid("cache prefix exceeds prompt length"));
        }
        let Some(_admission) = self.admission.lock(is_cancelled.as_ref()) else {
            return Ok(PoolRequest::empty());
        };
        let Some(lease) = cache.acquire(
            &prompt,
            is_cancelled.as_ref(),
            context.clone(),
            reuse_prompt,
            cache_prefix_tokens,
            stop_at_eos,
            persist,
        )?
        else {
            return Ok(PoolRequest::empty());
        };
        let request = ComponentRequest::new(
            self.validated.runner.clone(),
            self.validated.descriptor.capabilities,
            lease,
            prompt,
            &sampling,
            context,
            cache_prefix_tokens,
            cache.capacity() > 1,
            is_cancelled,
        )?;
        let mut request = PoolRequest::component(request);
        if reuse_prompt {
            let common = cache.cached_prefix_tokens(
                request.prompt(),
                request.component_context().as_deref(),
                true,
            );
            if common >= request.prefill_position() + SHARED_PREFIX_MIN_TOKENS
                && (common + SHARED_CHECKPOINT_SLACK < request.prompt_tokens()
                    || (self.shared_prefix_max_boundaries != 0
                        && common >= self.shared_prefix_min_tokens
                        && common < request.prompt_tokens()))
            {
                request.share_checkpoint(common);
            }
        }
        Ok(request)
    }

    /// `AdvanceBatch` over component requests.
    pub(super) fn component_advance_batch(
        &self,
        requests: &mut [&mut PoolRequest<R>],
        plan: &TextExecutionPlan,
    ) -> Result<Vec<Result<()>>> {
        self.check_batched_plan(requests.len(), plan)?;
        for request in requests.iter() {
            let component = request
                .component
                .as_ref()
                .ok_or_else(|| Error::logic("invalid request in batched text advance"))?;
            if !Arc::ptr_eq(&component.runner, &self.validated.runner)
                || component.pending_selection.is_none()
            {
                return Err(Error::logic("invalid request in batched text advance"));
            }
        }
        let mut components = Vec::with_capacity(requests.len());
        for request in requests.iter_mut() {
            let component = request
                .component
                .as_mut()
                .ok_or_else(|| Error::logic("invalid request in batched text advance"))?;
            component.capture_prompt_snapshot(true);
            component.state_reusable = false;
            components.push(component);
        }
        let mut advances = Vec::with_capacity(components.len());
        for component in components.iter_mut() {
            let token = component
                .pending_selection
                .as_ref()
                .map(|s| s.token)
                .ok_or_else(|| Error::logic("invalid request in batched text advance"))?;
            advances.push(TextRunnerAdvance {
                state: component.state_mut()?,
                token,
            });
        }
        let results = self.validated.runner.advance_batch(&mut advances)?;
        drop(advances);
        if results.len() != components.len() {
            return Err(Error::runtime(
                "text runner returned an invalid advance batch size",
            ));
        }
        for (component, result) in components.iter_mut().zip(&results) {
            if result.is_ok() {
                component.pending_selection = None;
                component.state_reusable = true;
            }
        }
        Ok(results)
    }

    /// `DecodeBatch` over component requests.
    pub(super) fn component_decode_batch(
        &self,
        requests: &mut [&mut PoolRequest<R>],
        max_tokens: &[usize],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        for (request, &budget) in requests.iter().zip(max_tokens) {
            let component = request
                .component
                .as_ref()
                .ok_or_else(|| Error::logic("invalid request in batched text decode"))?;
            if !Arc::ptr_eq(&component.runner, &self.validated.runner)
                || !component.decode_ready
                || component.stopped
                || component.pending_selection.is_some()
                || budget == 0
            {
                return Err(Error::logic("invalid request in batched text decode"));
            }
        }
        let mut components = Vec::with_capacity(requests.len());
        for request in requests.iter_mut() {
            let component = request
                .component
                .as_mut()
                .ok_or_else(|| Error::logic("invalid request in batched text decode"))?;
            component.capture_prompt_snapshot(true);
            component.state_reusable = false;
            components.push(component);
        }
        let mut decodes = Vec::with_capacity(components.len());
        for (component, &budget) in components.iter_mut().zip(max_tokens) {
            let ComponentRequest { lease, sampler, .. } = &mut ***component;
            let lease = lease.as_mut().ok_or_else(missing_lease)?;
            decodes.push(TextRunnerDecode {
                state: lease.state_mut()?,
                max_tokens: budget,
                sampler,
            });
        }
        let steps = self.validated.runner.decode_batch(&mut decodes)?;
        drop(decodes);
        if steps.len() != components.len() {
            return Err(Error::runtime(
                "text runner returned an invalid decode batch size",
            ));
        }
        for ((component, step), &budget) in components.iter_mut().zip(&steps).zip(max_tokens) {
            let Ok(step) = step else {
                continue;
            };
            let plan = step.execution_plan;
            if plan.physical_width == 0
                || plan.physical_width > max_tokens.len()
                || (plan.kind == TextExecutionPlanKind::Serial && plan.physical_width != 1)
            {
                return Err(Error::runtime(
                    "text runner returned an invalid execution width",
                ));
            }
            if step.selections.len() > budget || (step.selections.is_empty() && !step.stop) {
                return Err(Error::runtime(
                    "text runner returned an invalid batched decode step",
                ));
            }
            component.record_step(step, budget)?;
        }
        Ok(steps)
    }
}

impl<R: TextModelRunner> PoolRequest<R> {
    pub(super) fn component(request: ComponentRequest<R>) -> Self {
        Self {
            inner: None,
            component: Some(Box::new(request)),
        }
    }

    fn component_context(&self) -> Option<Arc<R::PromptContext>> {
        self.component.as_ref().and_then(|c| c.context.clone())
    }

    /// The component cache's report of this request (`usage.gufo.component_cache`);
    /// `None` for runners on the continuation cache.
    pub fn component_cache_metrics(&self) -> Option<ComponentCacheMetrics> {
        self.component.as_ref()?.component_cache_metrics()
    }
}
