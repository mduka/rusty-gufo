//! A text runner on gufo-cache's fake adapter, served through the component
//! cache without a device (the `Runner` of
//! `tests/cli/component_text_cache_test.cpp`; resources from
//! [`crate::fake_cache`]).
//!
//! The runner's state is the adapter's [`FakeSlot`]: target and draft rows
//! advance with every prefilled or generated token, and the next token is a
//! hash of the restored recurrent state (and window rows), so a wrong
//! restore changes the output. Tests change behaviour through [`Hooks`],
//! the C++ tests' subclasses.

#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_cache::testing::{FakeAdapter, FakeSlot};
use gufo_cache::{Adapter, Completion, CostEstimate, ResourceLedger, Rows};
use gufo_core::sampling::SamplingConfig;
use gufo_core::text::{
    ChatRequest, ComponentCacheResources, ContinuationInputPrefix, Error, PromptContext, Result,
    Sampler, TextDecodeSelection, TextExecutionPlan, TextModelRunner, TextPrefillPass,
    TextPrefillProgress, TextPrefillStep, TextRunnerCapabilities, TextRunnerDescriptor,
    TextRunnerNgramRows, TextRunnerResourceClaim, TextSchedulingProfile, Token,
    find_placeholder_run,
};
use gufo_serve::sched::PREFILL_UNIT_TOKENS;

pub use crate::fake_cache::{FakeCacheOptions, make_fake_cache_resources};

pub type FakeResources = ComponentCacheResources<FakeSlot>;

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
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
    /// Images at token positions ([`FakeContext::with_images`]).
    pub images: Vec<FakeImage>,
    /// [`PromptContext::realigned`] moves the images.
    pub movable: bool,
}

/// The placeholder token of a [`FakeImage`].
pub const FAKE_IMAGE_TOKEN: Token = 60;

/// An image of [`FakeContext::with_images`]: `count` placeholder tokens
/// ([`FAKE_IMAGE_TOKEN`]) from `first`, with `pixels` standing for its
/// contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FakeImage {
    pub first: usize,
    pub count: usize,
    pub pixels: u8,
}

impl FakeContext {
    /// Images whose identity covers each image's position and pixels, as
    /// the models' does; `movable` lets [`PromptContext::realigned`] move
    /// them (`MovableImages::Make`).
    pub fn with_images(images: Vec<FakeImage>, movable: bool) -> Self {
        let mut identity = Vec::new();
        let mut prefixes = Vec::new();
        for image in &images {
            prefixes.push(ContinuationInputPrefix {
                token_count: image.first,
                identity: identity.clone(),
            });
            identity.push(image.first as u8);
            identity.push(image.pixels);
        }
        Self { identity, prefixes, images, movable, ..Self::default() }
    }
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

    /// Images after the seam move with it; images inside the replaced
    /// tokens move to their placeholders there (`MovableImages::Realigned`).
    fn realigned(
        &self,
        tokens: &[Token],
        common: usize,
        seam: usize,
        aligned_seam: usize,
    ) -> Option<Self> {
        if !self.movable {
            return None;
        }
        let mut moved = self.images.clone();
        let mut from = common;
        for image in &mut moved {
            if image.first >= seam {
                image.first = image.first - seam + aligned_seam;
            } else if image.first >= common && image.first + image.count <= seam {
                let at = find_placeholder_run(
                    &tokens[..aligned_seam],
                    from,
                    FAKE_IMAGE_TOKEN,
                    image.count,
                )?;
                image.first = at;
                from = at + image.count;
            } else if image.first + image.count > common {
                return None;
            }
        }
        Some(Self::with_images(moved, true))
    }
}

#[derive(Clone, Default)]
pub struct FakeSampler;

impl Sampler for FakeSampler {
    fn accept(&mut self, _token: Token) {}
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
    ) -> Option<Result<TextPrefillProgress>> {
        None
    }

    /// Replaces the continuation of a step after a boundary.
    fn resume_prefill(
        &self,
        _runner: &FakeRunner,
        _state: &mut FakeSlot,
    ) -> Option<Result<TextPrefillProgress>> {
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
    /// The ledger the pool's resources charge, once created.
    pub ledger: Mutex<Option<ResourceLedger>>,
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
    /// The resources' `can_capture` checks the free blocks.
    pub check_capacity: bool,
    /// Nonzero: the adapter adds a ring-backed window component, and the
    /// next token also depends on the window rows.
    pub window_rows: Rows,
    pub ring_rows: Rows,
    pub private_state: bool,
    pub rows_per_chunk: Rows,
    pub row_backing_bytes: usize,
    /// Wide rows (`FakeAdapter::wide`) when not one token, the rows they
    /// hold at most, and the fake backing's row pool.
    pub row_bytes: usize,
    pub max_rows: Rows,
    pub total_row_bytes: usize,
    /// The adapter's prefill and restore costs (`FakeAdapter::set_cost`).
    pub cost: Option<CostEstimate>,
    pub through_calls: AtomicUsize,
    /// Longest prefill tail an in-pass checkpoint may leave after it.
    pub max_in_pass_tail: usize,
    pub hooks: Box<dyn Hooks>,
}

impl Default for FakeRunner {
    fn default() -> Self {
        Self {
            adapter: Mutex::new(None),
            ledger: Mutex::new(None),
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
            check_capacity: false,
            window_rows: 0,
            ring_rows: 0,
            private_state: true,
            rows_per_chunk: 4,
            row_backing_bytes: 16,
            row_bytes: std::mem::size_of::<Token>(),
            max_rows: 8192,
            total_row_bytes: 2048 * 16,
            cost: None,
            through_calls: AtomicUsize::new(0),
            max_in_pass_tail: 8,
            hooks: Box::new(NoHooks),
        }
    }
}

impl FakeRunner {
    pub fn with_hooks(hooks: impl Hooks + 'static) -> Self {
        Self { hooks: Box::new(hooks), ..Self::default() }
    }

    /// The adapter the pool's resources hold, once created.
    pub fn adapter(&self) -> Arc<FakeAdapter> {
        lock(&self.adapter).clone().expect("the pool created the fake adapter")
    }

    /// The ledger the pool's resources charge, once created.
    pub fn ledger(&self) -> ResourceLedger {
        lock(&self.ledger).clone().expect("the pool created the cache resources")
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
        Ok(TextPrefillStep { consumed_tokens: count, decode_ready: offset + count == prompt.len() })
    }

    /// Advances the in-pass step to its next boundary, or to its end
    /// (`PrefillThrough`): rows up to each boundary, which the step then
    /// exposes, then the tail.
    fn through_progress(&self, state: &mut FakeSlot) -> Result<TextPrefillProgress> {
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
        self.adapter().positions(state).first().map_or(0, |p| p.valid_rows as usize)
    }
}

impl TextModelRunner for FakeRunner {
    type State = FakeSlot;
    type Sampler = FakeSampler;
    type PromptContext = FakeContext;

    /// One unsplit pass of the scheduler's prompt unit beside decoders.
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: PREFILL_UNIT_TOKENS,
            ..TextSchedulingProfile::default()
        }
    }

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
            // A 4 MiB budget; the ceiling also holds disk staging beyond its
            // first MiB, so a disk cache keeps 3 MiB of RAM as with one
            // staging piece.
            retained_snapshot_ceiling_bytes: Some(
                (1 << 22) + gufo_cache::streaming::DEFAULT_DISK_STAGING_BYTES - (1 << 20),
            ),
            requires_device_runtime_lock: false,
            demand_mapped_state_bytes: None,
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
        if let Some(step) = self.hooks.prefill(self, state, prompt, offset, max_input_tokens) {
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
        if let Some(bytes) = self.hooks.prefill_checkpoint_bytes(prompt, offset, budget, boundary) {
            return bytes;
        }
        let end = offset + budget.min(prompt.len() - offset);
        Ok((boundary > offset && boundary < end && end - boundary <= self.max_in_pass_tail)
            .then_some(1))
    }

    fn begin_prefill(
        &self,
        state: &mut FakeSlot,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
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

    fn resume_prefill(&self, state: &mut FakeSlot) -> Result<TextPrefillProgress> {
        if let Some(progress) = self.hooks.resume_prefill(self, state) {
            return progress;
        }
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

    fn create_cache_resources(
        &self,
        ledger: &ResourceLedger,
        ram_bytes: usize,
    ) -> Result<FakeResources> {
        let adapter = Arc::new(if self.window_rows != 0 {
            FakeAdapter::windowed(self.window_rows, self.ring_rows, self.private_state)?
        } else if self.row_bytes != std::mem::size_of::<Token>() {
            FakeAdapter::wide(self.rows_per_chunk, self.row_bytes, self.max_rows)?
        } else {
            FakeAdapter::new(self.rows_per_chunk)
        });
        adapter.set_cost(self.cost);
        *lock(&self.adapter) = Some(adapter.clone());
        *lock(&self.ledger) = Some(ledger.clone());
        let mut resources = make_fake_cache_resources(
            ledger,
            adapter,
            FakeCacheOptions {
                private_blocks: self.private_blocks,
                row_backing_bytes: self.row_backing_bytes,
                total_row_bytes: self.total_row_bytes,
                defer_idle: Some(self.defer_idle.clone()),
                captures: Some(self.captures.clone()),
                check_capacity: self.check_capacity,
                ..FakeCacheOptions::default()
            },
        )?;
        self.hooks.resources(self, &mut resources, ledger, ram_bytes)?;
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
        self.hooks.can_continue(state, prompt_tokens).unwrap_or(true)
    }
}

/// A completion that settled at submission.
pub fn settled() -> Completion {
    Completion::succeeded()
}
