//! The model adapter the serving layer drives (`TextModelRunner`,
//! `src/ext/text.hpp`): the runner pool, the component cache and the
//! scheduler see only this trait, never a model's internals.
//!
//! Prefill and advance are the model's work units. `select_next` exposes an
//! already computed frontier token separately, so streaming does not wait for
//! the next forward pass. States are model-private and mutable. The component
//! cache owns every state: the runner's adapter creates them as its slots and
//! moves their components, which serving code accounts for but never
//! inspects.

use std::path::Path;
use std::sync::Arc;

use crate::json_constraint::{ConstraintVocabulary, ToolFormat, ToolSyntax};
use crate::sampling::{SamplingConfig, TokenLogprobs};

use super::chat::ChatRequest;
use super::error::{Error, Result};

/// The component cache's resources for a runner whose state is the
/// adapter's slot.
pub type ComponentCacheResources<S> =
    gufo_cache::resources::ComponentCacheResources<dyn gufo_cache::Adapter<Slot = S>>;

pub type Token = u32;

/// A request-scoped cancellation check. It may run on the scheduler thread
/// inside model loops, so it must be cheap and must not block.
pub type CancellationCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// The input identity of the prefixes ending at or before `token_count`
/// (`ContinuationInputPrefix`). Ordered boundaries let a checkpoint taken
/// before a new image keep the identity it was computed with; the complete
/// identity applies after the last boundary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ContinuationInputPrefix {
    pub token_count: usize,
    pub identity: Vec<u8>,
}

/// The input identity of the first `token_count` tokens
/// (`PrefixInputIdentity`).
pub fn prefix_input_identity<'a>(
    complete: &'a [u8],
    prefixes: &'a [ContinuationInputPrefix],
    token_count: usize,
) -> &'a [u8] {
    prefixes
        .iter()
        .find(|prefix| token_count <= prefix.token_count)
        .map_or(complete, |prefix| &prefix.identity)
}

/// Immutable model-owned input that travels with one request, e.g. image
/// embeddings. Its identity supplements the token IDs as a cache key.
pub trait PromptContext: Send + Sync + 'static {
    fn cache_identity(&self) -> &[u8];

    /// The identities of prefixes that end before later inputs, in token
    /// order; empty when the complete identity covers every prefix.
    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &[]
    }

    /// The identity of the first `token_count` tokens.
    fn cache_identity_for(&self, token_count: usize) -> &[u8] {
        prefix_input_identity(self.cache_identity(), self.cache_prefixes(), token_count)
    }

    /// The nearest position at or before `position` (`up`: at or after)
    /// where prefill may stop (`PrefillStop`). A model can need an input
    /// whole, such as an image whose rows attend each other; a step starting
    /// at such an input then consumes it entirely, even beyond its token
    /// budget.
    fn prefill_stop(&self, position: usize, up: bool) -> usize {
        let _ = up;
        position
    }

    /// Whether the context stays correct for any tokenization of the same
    /// prompt text: no token positions, input rows or prepared handles
    /// (`TokenizationIndependent`, Gufo #1427). The host may then rewrite a
    /// replayed answer to the tokens a live frontier sampled for that text
    /// (#1154), as for a request without a context. A context with cache
    /// inputs is rewritten only through [`realigned`](Self::realigned). The
    /// default keeps the rendered tokens.
    fn tokenization_independent(&self) -> bool {
        false
    }

    /// The context for `tokens`, another tokenization of this prompt's text
    /// that keeps its first `common` tokens and continues with its tokens
    /// from `seam` on at `aligned_seam` (`Realigned`, Gufo #1539). Inputs
    /// before `common` stay, inputs at or after `seam` move by
    /// `aligned_seam - seam`, and inputs inside `[common, seam)` move, in
    /// order, to where `tokens` repeats their placeholders before
    /// `aligned_seam` ([`find_placeholder_run`]); their cache identities
    /// follow the moved positions. The host keeps the rewrite only when the
    /// identity up to the frontier's end is the frontier's own. `None` when
    /// an input straddles `common` or `seam`, when its placeholders are not
    /// found, or when the context cannot move its inputs, as the default
    /// does: the host then keeps the rendered tokens.
    fn realigned(
        &self,
        tokens: &[Token],
        common: usize,
        seam: usize,
        aligned_seam: usize,
    ) -> Option<Self>
    where
        Self: Sized,
    {
        let _ = (tokens, common, seam, aligned_seam);
        None
    }
}

/// For [`PromptContext::realigned`]: the first run of exactly `count`
/// `placeholder` tokens in `tokens` at or after `from`
/// (`FindPlaceholderRun`).
pub fn find_placeholder_run(
    tokens: &[Token],
    from: usize,
    placeholder: Token,
    count: usize,
) -> Option<usize> {
    let mut i = from;
    while i + count <= tokens.len() {
        if tokens[i] != placeholder || (i != 0 && tokens[i - 1] == placeholder) {
            i += 1;
            continue;
        }
        let mut end = i;
        while end < tokens.len() && tokens[end] == placeholder {
            end += 1;
        }
        if end - i == count {
            return Some(i);
        }
        // The token at `end` is no placeholder: no run starts there.
        i = end + 1;
    }
    None
}

/// The prompt context of runners without model-owned prompt inputs.
#[derive(Debug, Default)]
pub struct NoPromptContext;

impl PromptContext for NoPromptContext {
    fn cache_identity(&self) -> &[u8] {
        &[]
    }
}

#[derive(Debug)]
pub struct TextPreparedPrompt<C> {
    pub tokens: Vec<Token>,
    pub context: Option<Arc<C>>,
    /// The snapshot boundary before mutable assistant framing; zero uses the
    /// complete prompt.
    pub cache_prefix_tokens: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TextExecutionPlanKind {
    #[default]
    Serial,
    Batched,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextExecutionPlan {
    pub kind: TextExecutionPlanKind,
    pub physical_width: usize,
}

impl Default for TextExecutionPlan {
    fn default() -> Self {
        Self::SERIAL
    }
}

impl TextExecutionPlan {
    pub const SERIAL: Self = Self { kind: TextExecutionPlanKind::Serial, physical_width: 1 };

    pub fn batched(physical_width: usize) -> Self {
        Self { kind: TextExecutionPlanKind::Batched, physical_width }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextRunnerCapabilities {
    pub incremental_prefill: bool,
    pub final_token_advance_required: bool,
    pub incremental_text_is_exact: bool,
    pub multi_token_decode: bool,
    pub batched_multi_token_decode: bool,
    /// Zero means no physical width limit.
    pub batched_multi_token_decode_max_width: usize,
    /// The runner retains continuations: finished and cancelled requests
    /// publish their frontiers and checkpoints to the component cache.
    pub prefix_reuse: bool,
    /// A prefill pass can capture boundaries on its way and keep going
    /// ([`TextPrefillPass::boundaries`]).
    pub in_pass_checkpoint: bool,
    /// A prefill frontier between planned boundaries is a valid
    /// continuation: cancellation keeps it live, and a step that cancellation
    /// would cut short runs to its end first.
    pub partial_prefill_retention: bool,
    /// The runner may stop a cancelled prefill step and roll the state back
    /// to the step's start ([`TextPrefillProgress::Interrupted`]).
    pub prefill_rollback: bool,
    /// Prefill continues a prompt exactly only from positions divisible by
    /// this. Intermediate pass ends and published prompt checkpoints are
    /// rounded down to it, except the complete prompt, which only an
    /// unchanged retry restores; one keeps every position (Gufo #877).
    pub prefill_alignment: usize,
    /// Boundaries one in-pass prefill step may capture (Gufo #963).
    pub max_in_pass_checkpoints: usize,
    /// Without `multi_token_decode`, the host still decodes a request
    /// through [`TextModelRunner::decode_step`] when its sampler has a
    /// constraint and draws no random numbers (greedy), unless other
    /// requests decode beside it: the runner may then return several tokens
    /// per step, for example grammar-forced tokens verified in one pass. Its
    /// other requests keep one-token steps (Gufo #1855).
    pub constrained_multi_token_decode: bool,
}

impl Default for TextRunnerCapabilities {
    fn default() -> Self {
        Self {
            incremental_prefill: false,
            final_token_advance_required: true,
            incremental_text_is_exact: false,
            multi_token_decode: false,
            batched_multi_token_decode: false,
            batched_multi_token_decode_max_width: 0,
            prefix_reuse: true,
            in_pass_checkpoint: false,
            partial_prefill_retention: false,
            prefill_rollback: false,
            prefill_alignment: 1,
            max_in_pass_checkpoints: 1,
            constrained_multi_token_decode: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextRunnerDescriptor {
    pub model_id: String,
    pub state_abi: String,
    pub max_context: u32,
    pub capabilities: TextRunnerCapabilities,
}

/// Byte claims made before state allocation; `None` means "not yet
/// measurable".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextRunnerResourceClaim {
    pub resident_weights_bytes: Option<usize>,
    pub state_capacity_bytes: Option<usize>,
    pub per_request_state_bytes: Option<usize>,
    pub temporary_scratch_bytes: Option<usize>,
    /// Bytes currently available for retained checkpoints, read after the
    /// cache created every request state.
    pub retained_snapshot_capacity_bytes: Option<usize>,
    /// The most an explicit RAM-cache limit may claim; `None` makes the
    /// automatic `retained_snapshot_capacity_bytes` the ceiling too.
    pub retained_snapshot_ceiling_bytes: Option<usize>,
    pub requires_device_runtime_lock: bool,
    /// The part of `per_request_state_bytes` in demand-mapped state regions
    /// charged to the session's state account
    /// ([`TextRunnerState::state_account`]): pages a session takes only as
    /// it writes rows. When the configured sessions do not all fit at full
    /// context, the host lets them share this memory instead of refusing the
    /// configuration ([`gufo_mem::fit_sessions`]), and admits each request
    /// against its own tokens. `None` or zero keeps the full-context check.
    pub demand_mapped_state_bytes: Option<usize>,
}

/// Batches of concurrent requests that a runner's engine decoded one request
/// at a time instead, after the batch itself failed: how many so far and why
/// the last one did. Gufo's engines fall back silently; rusty-gufo reports it
/// (`TextModelRunner::batch_fallbacks`) so the fallback is visible in the log,
/// in `/metrics` and to tests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BatchFallbacks {
    pub count: u64,
    pub last_reason: Option<String>,
}

/// An engine's record of its [`BatchFallbacks`], shared with whoever reads
/// them, so that reading takes none of the engine's locks.
#[derive(Debug, Default)]
pub struct BatchFallbackLog {
    fallbacks: std::sync::Mutex<BatchFallbacks>,
}

impl BatchFallbackLog {
    /// One more batch fell back, for `reason`.
    pub fn record(&self, reason: &str) {
        let mut fallbacks =
            self.fallbacks.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        fallbacks.count += 1;
        fallbacks.last_reason = Some(reason.to_owned());
    }

    pub fn snapshot(&self) -> BatchFallbacks {
        self.fallbacks.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextRunnerMeasuredResources {
    pub per_request_state_bytes: Option<usize>,
    pub temporary_scratch_bytes: Option<usize>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextPrefillStep {
    pub consumed_tokens: usize,
    pub decode_ready: bool,
}

/// Hashed n-gram embedding rows a state gathered since it was created, split
/// by how each was served ([`TextModelRunner::ngram_rows`]). Every row is a
/// deduplicated copy of another row in the same gather, a row-cache hit or a
/// disk read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextRunnerNgramRows {
    pub rows: u64,
    pub dedup_rows: u64,
    pub cache_hits: u64,
    pub disk_reads: u64,
}

impl TextRunnerNgramRows {
    /// The rows gathered since `baseline` was read from the same state.
    pub fn since(&self, baseline: &Self) -> Self {
        Self {
            rows: self.rows.wrapping_sub(baseline.rows),
            dedup_rows: self.dedup_rows.wrapping_sub(baseline.dedup_rows),
            cache_hits: self.cache_hits.wrapping_sub(baseline.cache_hits),
            disk_reads: self.disk_reads.wrapping_sub(baseline.disk_reads),
        }
    }
}

/// How a runner wants its prompts scheduled while other states decode
/// (`TextSchedulingProfile`, `src/sched/profile.hpp`). Every runner declares
/// one; the host refuses a runner whose fields are not all at least one, so
/// the default, which leaves `pass_tokens` zero, is no profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSchedulingProfile {
    /// Prompt tokens one pass covers beside decoders: the model's efficient
    /// width, normally its full prefill pass.
    pub pass_tokens: usize,
    /// Layer groups one such pass may be split into, with a decode round for
    /// the other states between groups. One runs the pass unsplit.
    pub max_layer_groups: usize,
    /// States one decode step between layer groups may batch. Each round
    /// steps every decoder once, in as many steps as this width needs.
    pub max_yield_decode_width: usize,
}

impl Default for TextSchedulingProfile {
    /// Unsplit passes and one decoder per yield step, with no pass width:
    /// a runner sets `pass_tokens`.
    fn default() -> Self {
        Self { pass_tokens: 0, max_layer_groups: 1, max_yield_decode_width: 1 }
    }
}

/// One prefill step as [`TextModelRunner::begin_prefill`] takes it: the
/// arguments of [`prefill`](TextModelRunner::prefill), the in-pass
/// checkpoints it captures, and what the host knows beyond the step's own
/// prompt.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextPrefillPass<'a> {
    /// The prompt up to the step's frontier, which may be a cache boundary
    /// short of the whole prompt.
    pub prompt: &'a [Token],
    pub offset: usize,
    pub max_input_tokens: usize,
    /// Ascending positions the step captures in place as component states
    /// (`PrefillThrough` with an `InPassConsumer`): at most
    /// `max_in_pass_checkpoints`, each with a
    /// [`prefill_checkpoint_bytes`](TextModelRunner::prefill_checkpoint_bytes)
    /// claim. Each capture must equal the state a pass ending at its
    /// boundary leaves. The step stops at each with
    /// [`TextPrefillProgress::Boundary`].
    pub boundaries: &'a [usize],
    /// Layer groups the host asks the pass to be split into
    /// (`SetPrefillYield`); one runs it unsplit.
    pub layer_groups: usize,
    /// The prompt tokens after `prompt` up to the next frontier
    /// (`prefill_lookahead`): when the step ends at `prompt`'s end, the
    /// following step most likely takes them, so the runner may read their
    /// inputs, such as n-gram rows, during this one. Empty when the step
    /// ends the prompt.
    pub lookahead: &'a [Token],
    /// The whole prompt's token count (`prefill_prompt_end`, #1069); zero
    /// when a caller drives the runner without the cache, meaning the
    /// step's own prompt end.
    pub prompt_end: usize,
}

/// Where a prefill step stands after [`TextModelRunner::begin_prefill`] or
/// [`TextModelRunner::resume_prefill`].
pub enum TextPrefillProgress {
    /// The pass stopped between two layer groups. The state holds the rest
    /// of it and takes no call but `resume_prefill` and `invalidate` until
    /// the step ends; other states may decode meanwhile.
    Paused,
    /// The step reached [`TextPrefillPass::boundaries`]`[index]`. Until
    /// `resume_prefill`, the state reads as the component state at that
    /// boundary: the host captures it through its cache lease and drains
    /// every transfer that reads it before resuming. The state takes no
    /// other call but `invalidate`.
    Boundary(usize),
    /// The step ended, as [`prefill`](TextModelRunner::prefill) ends it.
    Done(TextPrefillStep),
    /// Cancellation stopped the step, and the runner rolled the state back
    /// to the step's start (`interrupted`; requires `prefill_rollback`).
    Interrupted,
}

/// A [`TextModelRunner::poll_device`] result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceStatus {
    Usable,
    /// The check may be queued behind long kernels; poll again.
    Pending,
    /// A hard device error: the context is lost for good.
    Lost,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextDecodeSelection {
    pub stop: bool,
    pub token: Token,
    /// The token's text bytes; a piece may end inside a UTF-8 sequence
    /// (byte fallback), which the transport repairs across pieces.
    pub piece: Vec<u8>,
    /// The raw target log probabilities of a request that asks for them,
    /// also of a stopping token.
    pub logprobs: Option<TokenLogprobs>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextDecodeStep {
    pub selections: Vec<TextDecodeSelection>,
    /// Speculative verification rounds actually executed.
    pub draft_rounds: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
    /// Of `draft_tokens`: proposals copied from the context (prompt
    /// lookup).
    pub lookup_tokens: usize,
    pub lookup_accepted_tokens: usize,
    pub stop: bool,
    /// The log probabilities of the stop token that ended the step.
    pub terminal_logprobs: Option<TokenLogprobs>,
    /// The execution actually used for this request, including model-owned
    /// subgroup dispatch; an advertised maximum is not evidence of batching.
    pub execution_plan: TextExecutionPlan,
}

/// `TextGenerationBackend::InitialOutputState`: whether generated text starts
/// inside a reasoning block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum InitialOutputState {
    #[default]
    Auto,
    Reasoning,
    Content,
    /// The prompt closed reasoning (for example, it ends in
    /// `<think></think>`): output is content, and the host drops the
    /// separator before it as after a reasoning end the model wrote
    /// (`kContentAfterReasoning`).
    ContentAfterReasoning,
}

impl InitialOutputState {
    /// Output that starts as content, after a reasoning block the prompt
    /// closed or with no reasoning at all (`IsContent`).
    pub fn is_content(self) -> bool {
        matches!(self, Self::Content | Self::ContentAfterReasoning)
    }
}

/// Model-private mutable continuation state.
pub trait TextRunnerState: Send + 'static {
    /// Discards any partially or fully computed continuation.
    fn invalidate(&mut self);

    /// Installs (or with `None` clears) a request-scoped cancellation check
    /// for model calls that can yield internally.
    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        let _ = check;
    }

    /// Whether the request stops at the model's stop tokens; false
    /// (`ignore_eos`) generates through them up to the token limit. Runners
    /// that cannot continue past a stop token refuse false.
    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        if stop_at_eos {
            Ok(())
        } else {
            Err(Error::invalid("this model does not support ignore_eos"))
        }
    }

    /// Actual request-owned allocations, when the model can measure them.
    fn measured_resources(&self) -> TextRunnerMeasuredResources {
        TextRunnerMeasuredResources::default()
    }

    /// The session's state account, whose regions hold the demand-mapped
    /// state [`TextRunnerResourceClaim::demand_mapped_state_bytes`] counts;
    /// `None` when the runner has none. The host claims a request's tokens
    /// on it before the request writes them, sets it to the live frontier
    /// afterwards, and trims an idle session's pages when another request
    /// needs them; every write past the claim maps only what the shared
    /// budget allows.
    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        None
    }
}

/// gufo-cache's fake slot serves as the state of fake runners in serving
/// tests of the component cache.
#[cfg(feature = "cache-testing")]
impl TextRunnerState for gufo_cache::testing::FakeSlot {
    fn invalidate(&mut self) {
        let _ = gufo_cache::testing::FakeSlot::invalidate(self);
    }

    fn set_stop_at_eos(&mut self, _stop_at_eos: bool) -> Result<()> {
        Ok(())
    }

    fn state_account(&self) -> Option<Arc<gufo_mem::StateAccount>> {
        self.account()
    }
}

/// Request-owned sampling state (penalty history, RNG, pending draw). The
/// pool calls `accept` only for committed tokens and clones it for a
/// first-token preview.
pub trait Sampler: Clone + Send + 'static {
    fn accept(&mut self, token: Token);

    /// The sampler has a constraint and draws no random numbers
    /// ([`TextRunnerCapabilities::constrained_multi_token_decode`]).
    fn greedy_constrained(&self) -> bool {
        false
    }
}

pub struct TextRunnerDecode<'a, S, P> {
    pub state: &'a mut S,
    pub max_tokens: usize,
    pub sampler: &'a mut P,
}

pub struct TextRunnerAdvance<'a, S> {
    pub state: &'a mut S,
    pub token: Token,
}

/// The coarse text-model adapter used by caching, scheduling and HTTP.
///
/// The reasoning tags of a token budget (`ReasoningTags`): `forced_end` is
/// emitted once the budget is spent, and any of `ends` closes reasoning
/// early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningTags {
    pub start: &'static str,
    pub forced_end: &'static str,
    pub ends: &'static [&'static str],
}

impl Default for ReasoningTags {
    fn default() -> Self {
        Self { start: "<think>", forced_end: "</think>", ends: &["</think>"] }
    }
}

/// The reasoning block a model writes (`ext::ReasoningMarkup` of Gufo
/// 0e2de43e, the Gemma 4 extension's base): the response parsers split
/// `reasoning_content` at `start` and `end`, and constrained reasoning ends
/// at `end`. `start` must not begin with whitespace, which the parsers skip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningMarkup {
    pub start: &'static str,
    pub end: &'static str,
    /// In an automatic output state ([`InitialOutputState::Auto`]) the model
    /// may open its reasoning itself: constrained output admits `start`
    /// before the answer while the request leaves reasoning on, and a
    /// reasoning budget starts at the start tag's control token. Off, an
    /// automatic output keeps Gufo v0.28.1's unconstrained-only reasoning.
    pub model_opens: bool,
}

impl Default for ReasoningMarkup {
    fn default() -> Self {
        Self { start: "<think>", end: "</think>", model_opens: false }
    }
}

/// Methods taking `&self` may run concurrently: tokenization and prompt
/// preparation on HTTP threads, and the adapter's captures on capture
/// workers and the disk writer while other states execute. Work on states
/// is serialised by the scheduler.
pub trait TextModelRunner: Send + Sync + 'static {
    type State: TextRunnerState;
    type Sampler: Sampler;
    type PromptContext: PromptContext;

    fn descriptor(&self) -> TextRunnerDescriptor;
    fn resource_claim(&self) -> TextRunnerResourceClaim;

    /// The model's default for the free RAM-cache backing committed before
    /// readiness and kept through idle periods, where
    /// `--cache-ram-warm-bytes` is not given; `None` takes the host's
    /// default of 512 MiB. Rust only (Gufo commits a fixed 2 GiB for every
    /// model).
    fn ram_cache_warm_bytes(&self) -> Option<usize> {
        None
    }

    /// The model's free RAM-cache backing grown ahead of a prompt shorter
    /// than 512 tokens; `None` takes the host's 512 MiB. Gufo grows 1 GiB
    /// ahead of them for every model (2 GiB ahead of longer ones, as here).
    fn ram_cache_short_grow_ahead_bytes(&self) -> Option<usize> {
        None
    }
    fn supported_plans(&self) -> Vec<TextExecutionPlan>;

    fn tokenize(&self, text: &str) -> Result<Vec<Token>>;
    /// Control text such as `</think>` as the chat template renders it
    /// (`TokenizeControl`).
    fn tokenize_control(&self, text: &str) -> Result<Vec<Token>> {
        self.tokenize(text)
    }
    /// The reasoning tags of a token budget as llama.cpp's chat format for
    /// the model defines them (`ReasoningBudgetTags`).
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags::default()
    }
    /// The delimiters of the reasoning block the model generates; the budget
    /// tags still come from [`Self::reasoning_budget_tags`].
    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup::default()
    }

    /// Whether unconstrained output may open further thoughts after
    /// content, as a model that writes its turn as a list of blocks can
    /// (Gufo 0.39.0's `ReasoningMarkup::repeats`, #1427): the response
    /// parsers move each later `start`...`end` span of
    /// [`Self::reasoning_markup`] to the reasoning, in order, and join the
    /// content around it; otherwise a later `start` is content. Needs a
    /// non-empty `start`. A method rather than a field of
    /// [`ReasoningMarkup`], so that the runners' markup literals stay valid.
    fn reasoning_repeats(&self) -> bool {
        false
    }

    /// Whether the model may still open its reasoning when a request turns
    /// reasoning off. In an automatic output state with
    /// [`ReasoningMarkup::model_opens`], constrained output then keeps the
    /// optional reasoning phase and a budget waits for the start tag
    /// whatever the request asks, as Gufo 0.39.0's host does for every
    /// runner that reports `kAuto` (since Gufo #1340: a runner whose prompt
    /// closed reasoning reports a text state, so `kAuto` with reasoning off
    /// is a model whose lowest effort still thinks, such as Inkling 2).
    /// `false` keeps both off for a request that turns reasoning off, the
    /// rule of Gufo 0.36.0 and of the Gemma 4 extension.
    fn reasoning_room_when_off(&self) -> bool {
        true
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>>;

    /// The text [`Self::render_and_tokenize`] tokenizes (`RenderPrompt`), or
    /// `None` when the runner cannot render its template as text.
    fn render_prompt(&self, _request: &ChatRequest) -> Result<Option<String>> {
        Ok(None)
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<Self::PromptContext>>> {
        if request.messages.iter().any(|m| !m.images.is_empty()) {
            return Err(Error::invalid("model does not support image input"));
        }
        Ok(self.render_and_tokenize(request)?.map(|tokens| TextPreparedPrompt {
            tokens,
            context: None,
            cache_prefix_tokens: 0,
        }))
    }

    /// The prompt tokens `request` would use (`CountPromptTokens`), without
    /// admission to an execution context or inference; `None` when the
    /// template does not render. Image runners override it with their
    /// model's visual token expansion.
    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        if request.messages.iter().any(|m| !m.images.is_empty()) {
            return Err(Error::invalid("model does not support image input"));
        }
        Ok(self.render_and_tokenize(request)?.map(|tokens| tokens.len()))
    }

    /// Called before cache restoration, prefill or selection, including a
    /// complete prefix hit. Replaces, never inherits, the previous request's
    /// context.
    fn set_prompt_context(
        &self,
        state: &mut Self::State,
        context: Option<&Arc<Self::PromptContext>>,
    ) -> Result<()> {
        let _ = state;
        match context {
            Some(_) => Err(Error::invalid("model does not support this prompt context")),
            None => Ok(()),
        }
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        let _ = request;
        InitialOutputState::Auto
    }

    /// The tool-call syntax the model's chat template teaches; constrained
    /// calls use it unless a schema needs the JSON fallback.
    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Json
    }

    /// For a runner that publishes [`Self::tool_format`] markup but whose
    /// model writes another call syntax: the syntax grammars constrain for
    /// `request` (`ToolGrammarSyntax`, Gufo #1303). `None` constrains the
    /// published one.
    fn tool_grammar_syntax(&self, request: &ChatRequest) -> Option<ToolSyntax> {
        let _ = request;
        None
    }

    /// As [`Self::tool_grammar_syntax`] for reasoning: the markers grammars
    /// use for `request` when the model writes other ones than
    /// [`Self::reasoning_markup`] publishes (`ReasoningGrammarMarkers`).
    fn reasoning_grammar_markers(&self, request: &ChatRequest) -> Option<ReasoningMarkup> {
        let _ = request;
        None
    }

    /// Whether chat requests may carry images: a vision encoder is loaded.
    fn supports_images(&self) -> bool {
        false
    }

    /// Called on the scheduler thread when it goes idle (no request runs,
    /// is queued or waits) and about once a second while it stays idle
    /// (`TextModelRunner::Idle`). Release memory held only while work runs,
    /// such as scratch a prefill kept for the next one. It must be cheap
    /// when nothing is held.
    fn idle(&self) {}

    /// Polls whether the execution device still runs work, without waiting:
    /// a submitted check that has not completed is `Pending`. Called by the
    /// scheduler between work units only.
    fn poll_device(&self) -> DeviceStatus {
        DeviceStatus::Usable
    }

    /// Each token's bytes and whether it stops generation, for structured
    /// output; built only when a request first needs a grammar
    /// (`BuildConstraintVocabulary`).
    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        Err(Error::invalid("model does not support structured output"))
    }

    /// The bytes of `tokens`, which need not be valid UTF-8.
    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>>;

    /// The request's sampler over `config`, with `prompt` as penalty history.
    fn create_sampler(&self, config: &SamplingConfig, prompt: &[Token]) -> Result<Self::Sampler>;

    /// An optional first-token preview that does not advance the state; the
    /// caller passes a copy of the sampler and normal decoding must produce
    /// the same token. Serving publishes it before capturing the prompt
    /// checkpoint.
    fn preview_first_token(
        &self,
        state: &mut Self::State,
        sampler: &mut Self::Sampler,
    ) -> Result<Option<TextDecodeSelection>> {
        let _ = (state, sampler);
        Ok(None)
    }

    /// Reconciles model-private metadata after an exact live or restored
    /// prefix is leased.
    fn prepare_prefix_reuse(&self, state: &mut Self::State, prefix: &[Token]) -> Result<()> {
        let _ = (state, prefix);
        Ok(())
    }

    /// The n-gram embedding rows `state` gathered since it was created
    /// (`NgramRows`); the pool reports a request's difference. Zero for
    /// models without hashed n-gram inputs.
    fn ngram_rows(&self, state: &Self::State) -> TextRunnerNgramRows {
        let _ = state;
        TextRunnerNgramRows::default()
    }

    /// Tells a state that its next execution will be part of a multi-request
    /// batch; request-local speculative work the batch cannot use may go.
    fn prepare_batch_execution(&self, state: &mut Self::State) -> Result<()> {
        let _ = state;
        Ok(())
    }

    /// Processes at most `max_input_tokens` of `prompt` from `offset`,
    /// yielding after one model-owned chunk even when granted more.
    fn prefill(
        &self,
        state: &mut Self::State,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep>;

    /// A claim for capturing `boundary` in place
    /// ([`TextPrefillPass::boundaries`]) during the step with the same
    /// arguments, or `None` when that step cannot both capture it and
    /// continue past it. Admission happens before allocating checkpoint
    /// state.
    fn prefill_checkpoint_bytes(
        &self,
        state: &Self::State,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        boundary: usize,
    ) -> Result<Option<usize>> {
        let _ = (state, prompt, offset, max_input_tokens, boundary);
        Ok(None)
    }

    /// How this runner's prompts are scheduled beside other states'
    /// decoding (`TextRunnerDescriptor::scheduling`). Required: every field
    /// must be at least one, and the host refuses the runner otherwise. A
    /// runner without `incremental_prefill` prefills every prompt whole, in
    /// one unsplit pass; its profile is only checked.
    fn scheduling_profile(&self) -> TextSchedulingProfile;

    /// Starts one prefill step. A runner whose scheduling profile allows
    /// layer groups splits the pass into about `pass.layer_groups` of similar
    /// duration and returns [`TextPrefillProgress::Paused`] between them;
    /// the host then decodes other states and calls
    /// [`resume_prefill`](Self::resume_prefill). Every layer keeps the
    /// arithmetic of an unsplit pass, so the step's outputs are bit-identical
    /// to it. The paused pass lives in `state` and owns every row it carries
    /// from one layer to the next that another state's decode could reach;
    /// the runner holds no lock while paused, because it has returned. A
    /// runner may ignore the request and run the step unsplit, as this
    /// default does. The default refuses in-pass component boundaries.
    fn begin_prefill(
        &self,
        state: &mut Self::State,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        if !pass.boundaries.is_empty() {
            return Err(Error::logic("text runner does not support in-pass checkpoints"));
        }
        self.prefill(state, pass.prompt, pass.offset, pass.max_input_tokens)
            .map(TextPrefillProgress::Done)
    }

    /// Runs the next layer groups of the pass `state` holds paused, up to
    /// the next stop or the end of the step; after a
    /// [`Boundary`](TextPrefillProgress::Boundary), continues past it.
    fn resume_prefill(&self, state: &mut Self::State) -> Result<TextPrefillProgress> {
        let _ = state;
        Err(Error::logic("text runner has no paused prefill pass"))
    }

    fn select_next(
        &self,
        state: &mut Self::State,
        sampler: &mut Self::Sampler,
    ) -> Result<TextDecodeSelection>;

    fn advance(&self, state: &mut Self::State, token: Token) -> Result<()>;

    /// Text the selections' pieces have held back so far (`HeldText`, Gufo
    /// #1451): a runner that lets later tokens decide what earlier ones
    /// mean, such as Inkling's block headers, as of the advanced tokens plus
    /// `unadvanced`, a selected token not advanced yet. Generation that ends
    /// on a stop token or the token limit publishes it as the reply's last
    /// text.
    fn held_text(&self, state: &Self::State, unadvanced: Option<Token>) -> Result<Vec<u8>> {
        let _ = (state, unadvanced);
        Ok(Vec::new())
    }

    fn decode_step(
        &self,
        state: &mut Self::State,
        max_tokens: usize,
        sampler: &mut Self::Sampler,
    ) -> Result<TextDecodeStep> {
        default_decode_step(self, state, max_tokens, sampler)
    }

    /// One step for each request; the outer error fails the whole batch, the
    /// inner ones single requests.
    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, Self::State, Self::Sampler>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        Ok(default_decode_batch(self, decodes))
    }

    /// Advances each state by its token; the outer error fails the whole
    /// batch, the inner ones single requests.
    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, Self::State>],
    ) -> Result<Vec<Result<()>>> {
        Ok(default_advance_batch(self, advances))
    }

    /// Batches that fell back to one request at a time after failing
    /// ([`BatchFallbacks`]); none for a runner whose engine never batches.
    fn batch_fallbacks(&self) -> BatchFallbacks {
        BatchFallbacks::default()
    }

    fn checkpoint_position(&self, state: &Self::State) -> Result<usize>;

    /// The component cache's adapter and backing (Gufo
    /// `CreateComponentCacheResources`), created once per pool on `ledger`.
    /// The cache owns every execution slot: the adapter's slot is this
    /// runner's state, so the adapter creates the states, moves their
    /// components and guards their rows. `ram_bytes` is the RAM budget the
    /// pool may select.
    fn create_cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
    ) -> Result<ComponentCacheResources<Self::State>>;

    /// [`create_cache_resources`](Self::create_cache_resources) for a cache
    /// of `sessions` serving slots (Gufo
    /// `CreateComponentCacheResourcesForSessions`): a runner may size its
    /// eager transfer resources from them before the slots and the cache
    /// budget exist. The default keeps the runner's own policy.
    fn create_cache_resources_for_sessions(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
        sessions: usize,
    ) -> Result<ComponentCacheResources<Self::State>> {
        let _ = sessions;
        self.create_cache_resources(ledger, ram_bytes)
    }

    /// Brings a state whose components were restored at `position` prompt
    /// tokens into a consistent logical state (Gufo
    /// `ReconcileComponentState`): its position and decode frontier.
    fn reconcile_state(&self, state: &mut Self::State, position: usize) -> Result<()>;

    /// The state can select a next token without more prefill (Gufo
    /// `HasDecodeFrontier`).
    fn has_decode_frontier(&self, state: &Self::State) -> bool {
        let _ = state;
        true
    }

    /// The state, live or restored, continues a prompt of `prompt_tokens`
    /// (Gufo `CanContinue`, #1069). A model that skips work on rows far from
    /// the prompt's end may keep only what longer prompts need; the cache
    /// then serves a refused prompt from a shallower boundary.
    fn can_continue(&self, state: &Self::State, prompt_tokens: usize) -> bool {
        let _ = (state, prompt_tokens);
        true
    }

    /// Retains a safe executed frontier when cancellation interrupts a
    /// completed speculative block; runs with cancellation checks cleared.
    fn prepare_cancellation(&self, state: &mut Self::State) -> Result<()> {
        let _ = state;
        Ok(())
    }
}

/// Select, then advance (`TextModelRunner::DecodeStep`).
pub fn default_decode_step<R: TextModelRunner + ?Sized>(
    runner: &R,
    state: &mut R::State,
    max_tokens: usize,
    sampler: &mut R::Sampler,
) -> Result<TextDecodeStep> {
    if max_tokens == 0 {
        return Err(Error::invalid("text runner decode step budget must be at least one token"));
    }
    let selection = runner.select_next(state, sampler)?;
    if selection.stop {
        return Ok(TextDecodeStep {
            stop: true,
            terminal_logprobs: selection.logprobs,
            ..TextDecodeStep::default()
        });
    }
    runner.advance(state, selection.token)?;
    Ok(TextDecodeStep { selections: vec![selection], ..TextDecodeStep::default() })
}

/// One `decode_step` per request (`TextModelRunner::DecodeBatch`).
pub fn default_decode_batch<R: TextModelRunner + ?Sized>(
    runner: &R,
    decodes: &mut [TextRunnerDecode<'_, R::State, R::Sampler>],
) -> Vec<Result<TextDecodeStep>> {
    decodes.iter_mut().map(|d| runner.decode_step(d.state, d.max_tokens, d.sampler)).collect()
}

/// One `advance` per request (`TextModelRunner::AdvanceBatch`).
pub fn default_advance_batch<R: TextModelRunner + ?Sized>(
    runner: &R,
    advances: &mut [TextRunnerAdvance<'_, R::State>],
) -> Vec<Result<()>> {
    advances.iter_mut().map(|a| runner.advance(a.state, a.token)).collect()
}

/// The value of a `/proc/meminfo` field in KiB, as the kernel prints it.
fn meminfo_kib(meminfo: &str, name: &str) -> Option<u64> {
    meminfo
        .lines()
        .find_map(|l| l.strip_prefix(name))
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
}

/// KiB in bytes, saturating at the byte range.
fn kib_to_bytes(kib: u64) -> u64 {
    kib.saturating_mul(1024)
}

/// `MemAvailable` minus `CmaFree` from `/proc/meminfo` text, in bytes: free
/// CMA pages count as available but only hold movable pages, not GPU
/// allocations, and the kernel's KHO scratch area can make that several GiB.
/// `None` without `MemAvailable`.
pub fn meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    let available = meminfo_kib(meminfo, "MemAvailable:")?;
    let cma_free = meminfo_kib(meminfo, "CmaFree:").unwrap_or(0);
    // Both fields can exceed the byte range while their difference fits.
    Some(kib_to_bytes(available.saturating_sub(cma_free)))
}

/// The host memory figures the snapshot budgets derive from, in bytes
/// (`ext::HostMemorySample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemorySample {
    /// `MemAvailable`, or `MemFree` without it.
    pub available: u64,
    /// `CmaFree`: free CMA pages, KHO scratch included. `MemAvailable`
    /// counts them, but they hold only movable pages (page cache, anonymous
    /// memory), never pinned or GPU memory.
    pub cma_free: u64,
    /// Room left under the process's cgroup v2 limits; `u64::MAX` without
    /// one.
    pub cgroup_available: u64,
    /// State promised to sessions but not yet committed.
    pub outstanding: u64,
}

impl Default for HostMemorySample {
    fn default() -> Self {
        Self { available: 0, cma_free: 0, cgroup_available: u64::MAX, outstanding: 0 }
    }
}

impl HostMemorySample {
    /// RAM that pinned and GPU memory may still take: available less free
    /// CMA pages, within the cgroup limit, less outstanding state
    /// (`PinnableBytes`).
    pub fn pinnable_bytes(&self) -> u64 {
        self.available
            .saturating_sub(self.cma_free)
            .min(self.cgroup_available)
            .saturating_sub(self.outstanding)
    }

    /// The automatic snapshot budget: half of [`Self::pinnable_bytes`], or
    /// [`Self::snapshot_ceiling_bytes`] when `--cache-ram-reserve-bytes` set
    /// the reserve (`SnapshotBudgetBytes`).
    pub fn snapshot_budget_bytes(&self) -> u64 {
        if gufo_mem::host_reserve_configured() {
            return self.snapshot_ceiling_bytes();
        }
        self.pinnable_bytes() / 2
    }

    /// The most an explicit cache limit may pin: available less the larger
    /// of free CMA pages and the host reserve
    /// ([`gufo_mem::host_reserve_bytes`]), within the cgroup limit less the
    /// reserve, less outstanding state (`SnapshotCeilingBytes`). The reserve
    /// and free CMA pages overlap: the OS and other processes keep their
    /// headroom in pages pins cannot use, so it is not subtracted twice
    /// (#1198). Pins still never count CMA pages.
    pub fn snapshot_ceiling_bytes(&self) -> u64 {
        let reserve = gufo_mem::host_reserve_bytes();
        let host = self.available.saturating_sub(self.cma_free.max(reserve));
        let cgroup = self.cgroup_available.saturating_sub(reserve);
        host.min(cgroup).saturating_sub(self.outstanding)
    }

    /// How far the host's available memory is below its reserve
    /// (`HostReserveShortfallBytes`): max(`CmaFree`,
    /// [`gufo_mem::host_reserve_bytes`]) minus `MemAvailable`, or 0. Memory
    /// actually in use, not state promised to sessions: a page the RAM
    /// cache borrowed from that promise and gives back raises the promise
    /// as much as `MemAvailable`, so only real memory measures what a
    /// release achieves. Gufo's own growth stops well above it, so a
    /// shortfall means memory another process took (Gufo #932). The cgroup
    /// limit is not used: state pages are not charged to it.
    pub fn reserve_shortfall_bytes(&self) -> u64 {
        self.cma_free.max(gufo_mem::host_reserve_bytes()).saturating_sub(self.available)
    }

    /// The sample and the ceiling it implies, as space-separated key=value
    /// pairs for refusal logs (`DescribeHostMemory`).
    pub fn describe(&self) -> String {
        let mut text =
            format!("host_available_bytes={} cma_free_bytes={}", self.available, self.cma_free);
        if self.cgroup_available != u64::MAX {
            text += &format!(" cgroup_available_bytes={}", self.cgroup_available);
        }
        text + &format!(
            " outstanding_state_bytes={} host_reserve_bytes={} host_ceiling_bytes={}",
            self.outstanding,
            gufo_mem::host_reserve_bytes(),
            self.snapshot_ceiling_bytes()
        )
    }
}

/// `MemAvailable` and `CmaFree` from `/proc/meminfo` text (`MeminfoSample`);
/// `None` without `MemAvailable`. The cgroup and outstanding fields keep
/// their defaults.
pub fn meminfo_sample(meminfo: &str) -> Option<HostMemorySample> {
    Some(HostMemorySample {
        available: kib_to_bytes(meminfo_kib(meminfo, "MemAvailable:")?),
        cma_free: kib_to_bytes(meminfo_kib(meminfo, "CmaFree:").unwrap_or(0)),
        ..HostMemorySample::default()
    })
}

/// `/proc/meminfo` alone, without the cgroup walk of [`sample_host_memory`]:
/// enough for [`HostMemorySample::reserve_shortfall_bytes`], which ignores
/// cgroup limits, on paths that sample per request.
pub fn sample_host_meminfo() -> HostMemorySample {
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    meminfo_sample(&meminfo).unwrap_or_else(|| HostMemorySample {
        available: meminfo_kib(&meminfo, "MemFree:").map_or(0, kib_to_bytes),
        ..HostMemorySample::default()
    })
}

/// This host's sample now (`SampleHostMemory`): `/proc/meminfo`, the
/// cgroup v2 limits of `/proc/self/cgroup`, and the state promised to
/// sessions but not committed yet. Unified-memory device allocations draw
/// from the same RAM, so HIP's device capacity is not used.
pub fn sample_host_memory() -> HostMemorySample {
    let mut sample = sample_host_meminfo();
    let membership = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    sample.cgroup_available =
        cgroup_available_bytes(Path::new("/sys/fs/cgroup"), &membership, u64::MAX);
    sample.outstanding = gufo_mem::StateLedger::process().outstanding_bytes() as u64;
    sample
}

/// `host_available` bounded by every cgroup v2 memory limit from the
/// process's cgroup (named in `membership`, the `/proc/self/cgroup` text) up
/// to `root` (upstream `CgroupAvailableBytes`). A child cgroup may
/// say "max" beneath a limited ancestor. `memory.current` includes page cache
/// the kernel reclaims under pressure: inactive file pages count as free, the
/// active ones may still be in use, and dirty and writeback pages cannot be
/// dropped until written, so both stay charged. A malformed `memory.stat` is
/// ignored.
pub fn cgroup_available_bytes(root: &Path, membership: &str, host_available: u64) -> u64 {
    let mut available = host_available;
    // A rooted remainder or a parent step would leave `root` (Gufo #1489):
    // such a line supplies no limit.
    let Some(relative) = membership
        .lines()
        .filter_map(|l| l.strip_prefix("0::/"))
        .find(|r| !Path::new(r).has_root() && !r.split('/').any(|part| part == ".."))
    else {
        return available;
    };
    let mut path = root.join(relative);
    loop {
        let read =
            |name: &str| std::fs::read_to_string(path.join(name)).ok()?.trim().parse::<u64>().ok();
        if let (Some(limit), Some(mut used)) = (read("memory.max"), read("memory.current")) {
            if let Some(reclaimable) = std::fs::read_to_string(path.join("memory.stat"))
                .ok()
                .and_then(|stat| reclaimable_file_bytes(&stat))
            {
                used -= used.min(reclaimable);
            }
            available = available.min(limit.saturating_sub(used));
        }
        if path == root || !path.pop() {
            break;
        }
    }
    available
}

/// `inactive_file` minus dirty and writeback pages from a cgroup's
/// `memory.stat`; `None` without `inactive_file` or with a malformed value.
fn reclaimable_file_bytes(stat: &str) -> Option<u64> {
    let mut words = stat.split_whitespace();
    let (mut inactive, mut unreclaimable) = (None, 0u64);
    while let Some(key) = words.next() {
        let value = words.next()?.parse::<u64>().ok()?;
        match key {
            "inactive_file" => inactive = Some(value),
            "file_dirty" | "file_writeback" => unreclaimable = unreclaimable.saturating_add(value),
            _ => {}
        }
    }
    Some(inactive?.saturating_sub(unreclaimable))
}

/// Host memory for snapshots: half of what pins may still take on the host
/// and in every enclosing cgroup (`HostSnapshotBudgetBytes`). Retained
/// snapshots and disk staging draw on it; nothing is reserved.
pub fn host_snapshot_budget_bytes() -> usize {
    usize::try_from(sample_host_memory().snapshot_budget_bytes()).unwrap_or(usize::MAX)
}

/// A line sink of the component cache's backing events.
pub type CacheLog = Arc<dyn Fn(&str) + Send + Sync>;

/// Where `backing_prepared`, `backing_grown`, `backing_released` (info) and
/// `backing_limited` (warning) go: the server's log once it set it, else
/// nowhere.
static CACHE_LOG: std::sync::RwLock<Option<(CacheLog, CacheLog)>> = std::sync::RwLock::new(None);

/// Routes the component cache's backing events: `info` and `warn` receive
/// whole `schema=component-cache-v1` lines. The server sets it once, before
/// it creates a runner's cache resources.
pub fn set_cache_log(info: CacheLog, warn: CacheLog) {
    *CACHE_LOG.write().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((info, warn));
}

fn cache_log(warn: bool, line: &str) {
    let sinks = CACHE_LOG.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    if let Some((info, warning)) = sinks {
        if warn { warning(line) } else { info(line) }
    }
}

/// The hooks a runner gives its cache backing (Gufo `ComponentCacheHooks`):
/// the host ceiling and the log [`set_cache_log`] routes to.
pub fn component_cache_hooks() -> gufo_cache::resources::ComponentCacheHooks {
    // `new` takes the warning sink before the info sink, as Gufo's hooks.
    gufo_cache::resources::ComponentCacheHooks::new(
        Arc::new(host_snapshot_ceiling_bytes),
        Arc::new(|line: &str| cache_log(true, line)),
        Arc::new(|line: &str| cache_log(false, line)),
    )
}

/// Default RAM an explicit retained-snapshot limit leaves to the OS and
/// other processes; `--cache-ram-reserve-bytes` replaces it
/// ([`gufo_mem::host_reserve_bytes`]).
pub const HOST_SNAPSHOT_HEADROOM_BYTES: u64 = 4 << 30;

/// The most an explicit `--cache-ram-bytes` may claim on this host
/// (`HostSnapshotCeilingBytes`): [`HostMemorySample::snapshot_ceiling_bytes`]
/// of a fresh sample.
pub fn host_snapshot_ceiling_bytes() -> usize {
    usize::try_from(sample_host_memory().snapshot_ceiling_bytes()).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod batch_fallback_tests {
    use super::*;

    #[test]
    fn the_log_counts_fallbacks_and_keeps_the_last_reason() {
        let log = BatchFallbackLog::default();
        assert_eq!(log.snapshot(), BatchFallbacks::default());
        log.record("first");
        log.record("second");
        assert_eq!(
            log.snapshot(),
            BatchFallbacks { count: 2, last_reason: Some("second".to_owned()) }
        );
    }
}

#[cfg(test)]
mod placeholder_tests {
    use super::*;

    #[test]
    fn placeholder_runs_match_their_whole_length() {
        let tokens = [1, 9, 9, 2, 9, 9, 9, 3, 9, 9];
        assert_eq!(find_placeholder_run(&tokens, 0, 9, 2), Some(1));
        assert_eq!(find_placeholder_run(&tokens, 2, 9, 2), Some(8));
        assert_eq!(find_placeholder_run(&tokens, 0, 9, 3), Some(4));
        // A run is found only from its first token.
        assert_eq!(find_placeholder_run(&tokens, 5, 9, 3), None);
        assert_eq!(find_placeholder_run(&tokens, 0, 9, 1), None);
        assert_eq!(find_placeholder_run(&tokens[..9], 0, 9, 1), Some(8));
        assert_eq!(find_placeholder_run(&tokens, 0, 9, 4), None);
    }
}
