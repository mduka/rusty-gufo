//! A text runner on gufo-cache's fake adapter, served through the component
//! cache without a device (`tests/cli/fake_cache_resources.hpp` and the
//! `Runner` of `tests/cli/component_text_cache_test.cpp`).
//!
//! The runner's state is the adapter's [`FakeSlot`]: target and draft rows
//! advance with every prefilled or generated token, and the next token is a
//! hash of the restored recurrent state (and window rows), so a wrong
//! restore changes the output. Tests change behaviour through [`Hooks`],
//! the C++ tests' subclasses.

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;

use gufo_cache::resources::{CaptureBuffer, CaptureStorage, CopyRows};
use gufo_cache::testing::{FakeAdapter, FakeSlot, FakeStream};
use gufo_cache::{
    Adapter, AssignedBacking, Completion, HostMemory, Payload, PayloadRequest, Region,
    ResourceCategory, ResourceCharge, ResourceLedger, ResourceReservation, Rows, SlotLease, Stream,
    TransferResult,
};
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{
    ChatRequest, ComponentCacheResources, ContinuationInputPrefix, Error, PromptContext, Result,
    Sampler, TextDecodeSelection, TextExecutionPlan, TextModelRunner, TextPrefillPass,
    TextPrefillProgress, TextPrefillStep, TextRunnerCapabilities, TextRunnerDescriptor,
    TextRunnerNgramRows, TextRunnerResourceClaim, TextRunnerSnapshot, Token,
};

pub type FakeAdapterDyn = dyn Adapter<Slot = FakeSlot>;
pub type FakeResources = ComponentCacheResources<FakeSlot>;

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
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
}

impl Default for FakeCacheOptions {
    fn default() -> Self {
        Self {
            private_blocks: 128,
            row_backing_bytes: 16,
            total_row_bytes: 2048 * 16,
            defer_idle: None,
            captures: None,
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

impl CaptureStorage<FakeAdapterDyn> for BlockStorage {
    fn finish(self: Box<Self>) -> gufo_cache::Result<Payload> {
        let mut reservation = self.reservation;
        Payload::committed(reservation.convert()?, self.owner)
    }

    fn borrow(
        self: Box<Self>,
        lease: &mut SlotLease<FakeAdapterDyn>,
        source: Option<Region>,
    ) -> gufo_cache::Result<Payload> {
        let bytes = self.owner.prefix(self.request.bytes)?;
        let rows = lease.borrow(
            self.request.component,
            self.request.first,
            self.request.end,
            AssignedBacking {
                reservation: self.reservation,
                owner: self.owner,
                bytes,
            },
            source,
        )?;
        Payload::borrowed(rows)
    }
}

/// Host-memory backing for a fake adapter, so serving tests run the
/// component cache without a device. Physical backing commits once, before
/// any request, as fixed blocks of one allocation (adjacent blocks join);
/// assigned owners account for the whole block.
pub fn make_fake_cache_resources(
    ledger: &ResourceLedger,
    adapter: Arc<FakeAdapter>,
    options: FakeCacheOptions,
) -> gufo_cache::Result<FakeResources> {
    let row_backing = options.total_row_bytes;
    let row_bytes = options.row_backing_bytes;
    let row_blocks = row_backing / row_bytes;
    let memory = HostMemory::zeroed(row_backing + options.private_blocks * 64);
    let mut blocks = Vec::with_capacity(row_blocks + options.private_blocks);
    for i in 0..row_blocks + options.private_blocks {
        let private_state = i >= row_blocks;
        let size = if private_state { 64 } else { row_bytes };
        let offset = if private_state {
            row_backing + (i - row_blocks) * 64
        } else {
            i * row_bytes
        };
        let pool = ledger
            .reserve(ResourceCategory::BackingFree, size)?
            .convert()?;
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
    let copy_observed_rows: CopyRows =
        Arc::new(
            |source: &Region, destination: &Region, stream: &mut dyn Stream| {
                let fake = stream.downcast_mut::<FakeStream>().ok_or(
                    gufo_cache::Error::InvalidArgument("fake copy needs a fake stream"),
                )?;
                let (source, destination) = (source.clone(), destination.clone());
                fake.submit(move || match source.to_vec() {
                    Ok(bytes) if destination.copy_from(&bytes).is_ok() => TransferResult::Succeeded,
                    _ => TransferResult::Failed,
                })
            },
        );
    Ok(FakeResources {
        owner: Some(blocks.clone()),
        adapter: adapter as Arc<FakeAdapterDyn>,
        stream: Arc::new(move || {
            if defer_idle
                .as_ref()
                .is_some_and(|defer| defer.load(Ordering::Relaxed))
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
        can_capture: None,
        commit_backing: None,
        pinned_bytes: None,
        copy_observed_rows: Some(copy_observed_rows),
        backing_metrics: None,
        transfer_batch_size: 4,
        reassignment_batch_size: 1,
    })
}

/// A prompt context with an input identity, prefix identities and
/// indivisible spans.
#[derive(Debug, Default, Clone)]
pub struct FakeContext {
    pub identity: Vec<u8>,
    pub prefixes: Vec<ContinuationInputPrefix>,
    /// Inputs prefill must take whole, as `[start, end)`.
    pub spans: Vec<(usize, usize)>,
    /// A broken hook: a stop inside an input always moves to its start,
    /// also when asked to move up.
    pub wrong_way: bool,
}

impl PromptContext for FakeContext {
    fn cache_identity(&self) -> &[u8] {
        &self.identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.prefixes
    }

    fn prefill_stop(&self, position: usize, up: bool) -> usize {
        for &(start, end) in &self.spans {
            if start < position && position < end {
                return if up && !self.wrong_way { end } else { start };
            }
        }
        position
    }
}

#[derive(Clone, Default)]
pub struct FakeSampler;

impl Sampler for FakeSampler {
    fn accept(&mut self, _token: Token) {}
}

/// The fake runner keeps no legacy snapshots.
pub struct FakeSnapshot;

impl TextRunnerSnapshot for FakeSnapshot {
    fn payload_bytes(&self) -> usize {
        0
    }
}

/// Behaviour a test changes (the C++ tests' `Runner` subclasses). `None`
/// keeps the runner's default.
pub trait Hooks: Send + Sync {
    fn descriptor(&self, _runner: &FakeRunner, base: TextRunnerDescriptor) -> TextRunnerDescriptor {
        base
    }

    fn resource_claim(
        &self,
        _runner: &FakeRunner,
        base: TextRunnerResourceClaim,
    ) -> TextRunnerResourceClaim {
        base
    }

    fn supported_plans(&self) -> Option<Vec<TextExecutionPlan>> {
        None
    }

    /// Changes the resources the runner created.
    fn resources(
        &self,
        _runner: &FakeRunner,
        _resources: &mut FakeResources,
        _ledger: &ResourceLedger,
        _ram: usize,
    ) -> Result<()> {
        Ok(())
    }

    fn prefill(
        &self,
        _runner: &FakeRunner,
        _state: &mut FakeSlot,
        _prompt: &[Token],
        _offset: usize,
        _budget: usize,
    ) -> Option<Result<TextPrefillStep>> {
        None
    }

    /// Replaces the start of a step (an interrupted or rolled-back pass).
    fn begin_prefill(
        &self,
        _runner: &FakeRunner,
        _state: &mut FakeSlot,
        _pass: &TextPrefillPass<'_>,
    ) -> Option<Result<TextPrefillProgress<FakeSnapshot>>> {
        None
    }

    fn prefill_checkpoint_bytes(
        &self,
        _prompt: &[Token],
        _offset: usize,
        _budget: usize,
        _boundary: usize,
    ) -> Option<Result<Option<usize>>> {
        None
    }

    fn ngram_rows(&self, _state: &FakeSlot) -> Option<TextRunnerNgramRows> {
        None
    }

    fn tokenize(&self, _text: &str) -> Option<Result<Vec<Token>>> {
        None
    }

    fn decode(&self, _tokens: &[Token]) -> Option<Result<Vec<u8>>> {
        None
    }

    fn has_decode_frontier(&self, _runner: &FakeRunner, _state: &FakeSlot) -> Option<bool> {
        None
    }

    fn can_continue(&self, _state: &FakeSlot, _prompt_tokens: usize) -> Option<bool> {
        None
    }

    fn advance(
        &self,
        _runner: &FakeRunner,
        _state: &mut FakeSlot,
        _token: Token,
    ) -> Option<Result<()>> {
        None
    }

    fn checkpoint_position(
        &self,
        _runner: &FakeRunner,
        _state: &FakeSlot,
    ) -> Option<Result<usize>> {
        None
    }
}

struct NoHooks;

impl Hooks for NoHooks {}

/// A step as the runner saw it: its frontier (the end of its prompt), the
/// end of the host's lookahead past it, and the whole prompt's end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepView {
    pub frontier: usize,
    pub lookahead_end: usize,
    pub prompt_end: usize,
}

/// An in-pass step between its boundaries (`PrefillThrough`).
pub struct ThroughPass {
    prompt: Vec<Token>,
    offset: usize,
    end: usize,
    /// Rows appended so far.
    at: usize,
    boundaries: Vec<usize>,
    /// The boundaries exposed so far.
    reached: usize,
}

/// The C++ tests' `Runner`. Configure the public fields before the pool
/// creates its resources.
pub struct FakeRunner {
    pub adapter: Mutex<Option<Arc<FakeAdapter>>>,
    pub captures: Arc<AtomicUsize>,
    pub defer_idle: Arc<AtomicBool>,
    pub in_pass: bool,
    /// `partial_prefill_retention`.
    pub partial: bool,
    pub alignment: usize,
    /// Every prefill step's end, in order.
    pub pass_ends: Mutex<Vec<usize>>,
    /// Every in-pass checkpoint the steps exposed, in order.
    pub in_pass_points: Mutex<Vec<usize>>,
    /// What the host told each step beyond its own prompt.
    pub steps: Mutex<Vec<StepView>>,
    /// The in-pass step stopped at a boundary.
    pub paused: Mutex<Option<ThroughPass>>,
    pub private_blocks: usize,
    /// Nonzero: the adapter adds a ring-backed window component, and the
    /// next token also depends on the window rows.
    pub window_rows: Rows,
    pub ring_rows: Rows,
    pub private_state: bool,
    pub rows_per_chunk: Rows,
    pub row_backing_bytes: usize,
    pub through_calls: AtomicUsize,
    /// Longest prefill tail an in-pass checkpoint may leave after it.
    pub max_in_pass_tail: usize,
    pub hooks: Box<dyn Hooks>,
}

impl Default for FakeRunner {
    fn default() -> Self {
        Self {
            adapter: Mutex::new(None),
            captures: Arc::new(AtomicUsize::new(0)),
            defer_idle: Arc::new(AtomicBool::new(false)),
            in_pass: false,
            partial: false,
            alignment: 1,
            pass_ends: Mutex::new(Vec::new()),
            in_pass_points: Mutex::new(Vec::new()),
            steps: Mutex::new(Vec::new()),
            paused: Mutex::new(None),
            private_blocks: 128,
            window_rows: 0,
            ring_rows: 0,
            private_state: true,
            rows_per_chunk: 4,
            row_backing_bytes: 16,
            through_calls: AtomicUsize::new(0),
            max_in_pass_tail: 8,
            hooks: Box::new(NoHooks),
        }
    }
}

impl FakeRunner {
    pub fn with_hooks(hooks: impl Hooks + 'static) -> Self {
        Self {
            hooks: Box::new(hooks),
            ..Self::default()
        }
    }

    /// The adapter the pool's resources hold, once created.
    pub fn adapter(&self) -> Arc<FakeAdapter> {
        lock(&self.adapter)
            .clone()
            .expect("the pool created the fake adapter")
    }

    pub fn has_adapter(&self) -> bool {
        lock(&self.adapter).is_some()
    }

    pub fn captures(&self) -> usize {
        self.captures.load(Ordering::Relaxed)
    }

    pub fn pass_ends(&self) -> Vec<usize> {
        lock(&self.pass_ends).clone()
    }

    /// The default prefill: both rows advance by the step's tokens.
    pub fn default_prefill(
        &self,
        state: &mut FakeSlot,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> Result<TextPrefillStep> {
        let count = budget.min(prompt.len() - offset);
        let tokens = &prompt[offset..offset + count];
        self.adapter().append(state, tokens, tokens)?;
        lock(&self.pass_ends).push(offset + count);
        Ok(TextPrefillStep {
            consumed_tokens: count,
            decode_ready: offset + count == prompt.len(),
        })
    }

    /// Advances the in-pass step to its next boundary, or to its end
    /// (`PrefillThrough`): rows up to each boundary, which the step then
    /// exposes, then the tail.
    fn through_progress(&self, state: &mut FakeSlot) -> Result<TextPrefillProgress<FakeSnapshot>> {
        let mut paused = lock(&self.paused);
        let pass = paused
            .as_mut()
            .ok_or_else(|| Error::logic("the fake runner has no paused prefill step"))?;
        if pass.reached != 0 {
            lock(&self.in_pass_points).push(pass.boundaries[pass.reached - 1]);
        }
        let adapter = self.adapter();
        if pass.reached < pass.boundaries.len() {
            let boundary = pass.boundaries[pass.reached];
            let head = &pass.prompt[pass.at..boundary];
            adapter.append(state, head, head)?;
            pass.at = boundary;
            pass.reached += 1;
            return Ok(TextPrefillProgress::Boundary(pass.reached - 1));
        }
        let tail = &pass.prompt[pass.at..pass.end];
        adapter.append(state, tail, tail)?;
        lock(&self.pass_ends).push(pass.end);
        let step = TextPrefillStep {
            consumed_tokens: pass.end - pass.offset,
            decode_ready: pass.end == pass.prompt.len(),
        };
        *paused = None;
        Ok(TextPrefillProgress::Done(step))
    }

    /// The target rows of `state`.
    pub fn position(&self, state: &FakeSlot) -> usize {
        self.adapter()
            .positions(state)
            .first()
            .map_or(0, |p| p.valid_rows as usize)
    }
}

impl TextModelRunner for FakeRunner {
    type State = FakeSlot;
    type Snapshot = FakeSnapshot;
    type Sampler = FakeSampler;
    type PromptContext = FakeContext;

    fn descriptor(&self) -> TextRunnerDescriptor {
        let base = TextRunnerDescriptor {
            model_id: "component-fake".into(),
            state_abi: "component-fake-v1".into(),
            max_context: 4096,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: false,
                prefix_reuse: true,
                in_pass_checkpoint: self.in_pass,
                partial_prefill_retention: self.partial,
                prefill_alignment: self.alignment,
                max_in_pass_checkpoints: 64,
                ..TextRunnerCapabilities::default()
            },
            persistence: None,
        };
        self.hooks.descriptor(self, base)
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        let base = TextRunnerResourceClaim {
            resident_weights_bytes: None,
            state_capacity_bytes: Some(1 << 30),
            per_request_state_bytes: Some(256),
            temporary_scratch_bytes: None,
            retained_snapshot_capacity_bytes: Some(1 << 22),
            retained_snapshot_ceiling_bytes: None,
            requires_device_runtime_lock: false,
        };
        self.hooks.resource_claim(self, base)
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        self.hooks
            .supported_plans()
            .unwrap_or_else(|| vec![TextExecutionPlan::SERIAL, TextExecutionPlan::batched(2)])
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        self.hooks.tokenize(text).unwrap_or_else(|| Ok(vec![1]))
    }

    fn render_and_tokenize(&self, _request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(Some(vec![1]))
    }

    fn set_prompt_context(
        &self,
        _state: &mut FakeSlot,
        _context: Option<&Arc<FakeContext>>,
    ) -> Result<()> {
        Ok(())
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        self.hooks.decode(tokens).unwrap_or_else(|| Ok(Vec::new()))
    }

    fn create_state(&self) -> Result<FakeSlot> {
        Err(Error::logic(
            "the fake runner serves through the component cache",
        ))
    }

    fn create_sampler(&self, _config: &SamplingConfig, _prompt: &[Token]) -> Result<FakeSampler> {
        Ok(FakeSampler)
    }

    fn prefill(
        &self,
        state: &mut FakeSlot,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        if let Some(step) = self
            .hooks
            .prefill(self, state, prompt, offset, max_input_tokens)
        {
            return step;
        }
        self.default_prefill(state, prompt, offset, max_input_tokens)
    }

    fn prefill_checkpoint_bytes(
        &self,
        _state: &FakeSlot,
        prompt: &[Token],
        offset: usize,
        budget: usize,
        boundary: usize,
    ) -> Result<Option<usize>> {
        if let Some(bytes) = self
            .hooks
            .prefill_checkpoint_bytes(prompt, offset, budget, boundary)
        {
            return bytes;
        }
        let end = offset + budget.min(prompt.len() - offset);
        Ok(
            (boundary > offset && boundary < end && end - boundary <= self.max_in_pass_tail)
                .then_some(1),
        )
    }

    fn begin_prefill(
        &self,
        state: &mut FakeSlot,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress<FakeSnapshot>> {
        // The lookahead continues the step's prompt in the host's buffer.
        assert!(
            pass.lookahead.is_empty()
                || std::ptr::eq(
                    pass.lookahead.as_ptr(),
                    pass.prompt.as_ptr().wrapping_add(pass.prompt.len())
                ),
            "the lookahead does not follow the step's prompt"
        );
        lock(&self.steps).push(StepView {
            frontier: pass.prompt.len(),
            lookahead_end: pass.prompt.len() + pass.lookahead.len(),
            prompt_end: pass.prompt_end,
        });
        if let Some(progress) = self.hooks.begin_prefill(self, state, &pass) {
            return progress;
        }
        if pass.boundaries.is_empty() {
            return self
                .prefill(state, pass.prompt, pass.offset, pass.max_input_tokens)
                .map(TextPrefillProgress::Done);
        }
        if !self.in_pass || lock(&self.paused).is_some() {
            return Err(Error::logic("invalid fake in-pass checkpoint request"));
        }
        self.through_calls.fetch_add(1, Ordering::Relaxed);
        let count = pass.max_input_tokens.min(pass.prompt.len() - pass.offset);
        *lock(&self.paused) = Some(ThroughPass {
            prompt: pass.prompt.to_vec(),
            offset: pass.offset,
            end: pass.offset + count,
            at: pass.offset,
            boundaries: pass.boundaries.to_vec(),
            reached: 0,
        });
        self.through_progress(state)
    }

    fn resume_prefill(&self, state: &mut FakeSlot) -> Result<TextPrefillProgress<FakeSnapshot>> {
        self.through_progress(state)
    }

    fn ngram_rows(&self, state: &FakeSlot) -> TextRunnerNgramRows {
        self.hooks.ngram_rows(state).unwrap_or_default()
    }

    fn select_next(
        &self,
        state: &mut FakeSlot,
        _sampler: &mut FakeSampler,
    ) -> Result<TextDecodeSelection> {
        let adapter = self.adapter();
        let mut hash = adapter.recurrent_hash(state);
        if self.window_rows != 0 {
            for token in adapter.window_tokens(state)? {
                hash = (hash ^ u64::from(token)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        Ok(TextDecodeSelection {
            stop: false,
            token: (hash % 100_000) as Token,
            piece: b"x".to_vec(),
            logprobs: None,
        })
    }

    fn advance(&self, state: &mut FakeSlot, token: Token) -> Result<()> {
        if let Some(result) = self.hooks.advance(self, state, token) {
            return result;
        }
        self.adapter().append(state, &[token], &[token])?;
        Ok(())
    }

    fn checkpoint_position(&self, state: &FakeSlot) -> Result<usize> {
        if let Some(position) = self.hooks.checkpoint_position(self, state) {
            return position;
        }
        Ok(self.position(state))
    }

    fn uses_component_cache(&self) -> bool {
        true
    }

    fn create_cache_resources(
        &self,
        ledger: &ResourceLedger,
        ram_bytes: usize,
    ) -> Result<FakeResources> {
        let adapter = Arc::new(if self.window_rows != 0 {
            FakeAdapter::windowed(self.window_rows, self.ring_rows, self.private_state)?
        } else {
            FakeAdapter::new(self.rows_per_chunk)
        });
        *lock(&self.adapter) = Some(adapter.clone());
        let mut resources = make_fake_cache_resources(
            ledger,
            adapter,
            FakeCacheOptions {
                private_blocks: self.private_blocks,
                row_backing_bytes: self.row_backing_bytes,
                defer_idle: Some(self.defer_idle.clone()),
                captures: Some(self.captures.clone()),
                ..FakeCacheOptions::default()
            },
        )?;
        self.hooks
            .resources(self, &mut resources, ledger, ram_bytes)?;
        Ok(resources)
    }

    fn reconcile_state(&self, state: &mut FakeSlot, position: usize) -> Result<()> {
        assert_eq!(self.position(state), position, "reconciled position");
        Ok(())
    }

    fn has_decode_frontier(&self, state: &FakeSlot) -> bool {
        self.hooks.has_decode_frontier(self, state).unwrap_or(true)
    }

    fn can_continue(&self, state: &FakeSlot, prompt_tokens: usize) -> bool {
        self.hooks
            .can_continue(state, prompt_tokens)
            .unwrap_or(true)
    }
}

/// A completion that settled at submission.
pub fn settled() -> Completion {
    Completion::succeeded()
}
