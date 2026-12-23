//! The runner of an LLM engine (`TextModelRunner` over an
//! [`Engine`]): one engine state per cache slot, chunked prefill split
//! into layer groups beside decoding states or stopped at an in-pass
//! boundary, image encoding before the pass that reaches an image, one
//! decode per token or speculation rounds, and the choice between rounds
//! in turn and shared passes.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use gufo_core::json_constraint::{ConstraintVocabulary, Piece, ToolFormat, ToolSyntax};
use gufo_core::sampling::{SamplerState, SamplingConfig, collect_logprobs};
use gufo_core::text::{
    self, BatchFallbacks, ChatRequest, Error, InitialOutputState, PromptContext, ReasoningMarkup,
    ReasoningTags, Result, TextDecodeSelection, TextDecodeStep, TextExecutionPlan, TextModelRunner,
    TextPrefillPass, TextPrefillProgress, TextPrefillStep, TextPreparedPrompt, TextRunnerAdvance,
    TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor, TextRunnerResourceClaim,
    TextSchedulingProfile, Token, ToolDialect,
};
use gufo_ext_llm::{
    Concurrency, DecodeLane, Encode, Engine, EngineState, ImageInput, ImagePrompt, ImagesPrompt,
    InPassCheckpoints, NO_HEAD, PassImage, PassInput, PassProgress, Round, RoundLane, RowWant,
    Speculation, Transfers, TurnPolicy, sample_with_head,
};

use crate::adapter::InventoryAdapter;
use crate::slot::{EngineSlot, Job, PausedPrefill, Stage, guard_writes};

fn measure(mean: &mut f64, value: f64, first: bool, weight: f64) {
    *mean = if first { value } else { *mean + weight * (value - *mean) };
}

/// `CoverThoughtHeader`: a request's budget widened by the tokens the model
/// writes after the budget's start tag, so a budget spent inside them cannot
/// leave unparsable markup.
fn cover_reasoning_header(config: &SamplingConfig, header: usize) -> SamplingConfig {
    let mut config = config.clone();
    if header != 0
        && let Some(budget) = &config.reasoning_budget
    {
        let mut widened = (**budget).clone();
        widened.tokens = widened.tokens.saturating_add(header);
        config.reasoning_budget = Some(Arc::new(widened));
    }
    config
}

/// The runner of the engine `E`.
pub struct EngineRunner<E: Engine> {
    engine: Arc<E>,
    /// Decayed mean wall time of a shared decode pass, by width; zero
    /// before the first.
    pass_seconds: Mutex<Vec<f64>>,
}

impl<E: Engine> EngineRunner<E> {
    pub fn new(engine: E) -> Self {
        Self::from_arc(Arc::new(engine))
    }

    pub fn from_arc(engine: Arc<E>) -> Self {
        let widths = engine.info().max_batch + 1;
        Self { engine, pass_seconds: Mutex::new(vec![0.0; widths]) }
    }

    pub fn engine(&self) -> &Arc<E> {
        &self.engine
    }

    /// The engine, while no cache or adapter shares it.
    pub fn engine_mut(&mut self) -> Option<&mut E> {
        Arc::get_mut(&mut self.engine)
    }

    fn context(&self) -> u32 {
        self.engine.info().max_context
    }

    fn max_batch(&self) -> usize {
        self.engine.info().max_batch
    }

    fn is_stop(&self, token: Token) -> bool {
        self.engine.tokenizer().is_stop(token)
    }

    /// The cache's resources over the inventory adapter, with `transfers`
    /// replacing the host's default transfer streams and leases.
    fn cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        transfers: Option<gufo_cache::resources::ComponentTransferPlan>,
    ) -> Result<text::ComponentCacheResources<EngineSlot<E>>> {
        let adapter = InventoryAdapter::new(Arc::clone(&self.engine), self.engine.cache_identity())
            .map_err(Error::invalid)?;
        let adapter: Arc<dyn gufo_cache::Adapter<Slot = EngineSlot<E>>> = Arc::new(adapter);
        let mut hooks = text::component_cache_hooks();
        if let Some(plan) = transfers {
            hooks.transfer_streams = plan.native_streams;
            hooks.transfer_leases = plan.leases;
        }
        let mut resources =
            gufo_hip::cache_backing::component_cache_resources(adapter, ledger, hooks)?;
        if self.gathered() {
            resources.restore_beside_decode = false;
        }
        if let Some(slots) = self.engine.inventory().reassignment_batch_size() {
            resources.reassignment_batch_size = slots;
        }
        Ok(resources)
    }

    fn gathered(&self) -> bool {
        matches!(self.engine.inventory().copies(), Transfers::Gathered(_))
    }

    /// Whether runner calls fence their states' work (`CaptureFence`):
    /// unless every call of the engine ends settled.
    pub(crate) fn fences(&self) -> bool {
        !self.engine.info().calls_end_settled
    }

    /// Runs `run` on a state between clearing its capture fence and
    /// recording it again (`CaptureFence`), once the copies of memory the
    /// engine lent for it finished: every runner call that may queue work
    /// for a state goes through here or
    /// [`record_fences`](Self::record_fences).
    fn fenced<T>(&self, slot: &mut EngineSlot<E>, run: impl FnOnce(&mut EngineSlot<E>) -> T) -> T {
        slot.component.settle_engine_reads();
        if !self.fences() {
            return run(slot);
        }
        slot.component.fence.clear();
        let result = run(slot);
        self.record_fences(std::iter::once(slot));
        result
    }

    /// Fences everything queued so far for `slots` on the engine's streams;
    /// a fence that cannot be recorded stays clear, so its capture waits
    /// for the engine's stream (or gathers behind it) instead.
    fn record_fences<'a>(&self, slots: impl Iterator<Item = &'a mut EngineSlot<E>>) {
        if !self.fences() {
            return;
        }
        self.engine.with_streams(|stream, sides| {
            for slot in slots {
                if slot.component.fence.record(stream, sides).is_err() {
                    slot.component.fence.clear();
                }
            }
        });
    }

    /// Whether the requests emit tokens faster drafting in turn than in a
    /// shared pass, by their recent rounds and the recent passes of this
    /// width.
    fn draft_in_turn(
        &self,
        policy: &TurnPolicy,
        decodes: &[TextRunnerDecode<'_, EngineSlot<E>, SamplerState>],
    ) -> bool {
        if decodes.len() > policy.max_in_turn {
            return false;
        }
        let (mut tokens, mut seconds, mut unmeasured) = (0.0, 0.0, false);
        for decode in decodes {
            let slot = &*decode.state;
            if decode.max_tokens <= 1
                || slot.engine.position()
                    < slot.answer_start.saturating_add(policy.shared_answer_tokens)
            {
                return false;
            }
            let rate = slot.round_rate;
            unmeasured |= !rate.measured;
            tokens += rate.tokens;
            seconds += rate.seconds;
        }
        // A request without rounds of its own drafts one to measure its text.
        if unmeasured {
            return true;
        }
        let width = decodes.len();
        let measured = self.pass_seconds.lock().map_or(0.0, |passes| passes[width]);
        let pass = if measured > 0.0 {
            measured
        } else {
            policy.pass_seconds + policy.per_request_seconds * (width - 1) as f64
        };
        tokens * pass > width as f64 * seconds
    }

    fn measure_pass(&self, weight: f64, width: usize, seconds: f64) {
        if let Ok(mut passes) = self.pass_seconds.lock() {
            let mean = &mut passes[width];
            let first = *mean == 0.0;
            measure(mean, seconds, first, weight);
        }
    }

    fn piece(&self, token: Token) -> Vec<u8> {
        self.engine.tokenizer().token_bytes(token).to_vec()
    }

    fn select(
        &self,
        slot: &mut EngineSlot<E>,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        slot.require_unpaused()?;
        if slot.engine.position() >= self.context() {
            return Ok(TextDecodeSelection { stop: true, ..TextDecodeSelection::default() });
        }
        if slot.engine.position() == 0 {
            return Err(Error::logic("engine selection before its frontier"));
        }
        slot.want = RowWant::for_sampler(sampler.config());
        let fresh = slot.head_fresh;
        let row = slot.engine.frontier()?;
        let head = if fresh { row.head } else { &NO_HEAD };
        let token = sample_with_head(sampler, row.logits, head)?;
        let logprobs = collect_logprobs(row.logits, token, sampler.config().logprobs)?;
        let stop = slot.stop_at_eos && self.is_stop(token);
        Ok(TextDecodeSelection {
            stop,
            token,
            piece: if stop { Vec::new() } else { self.piece(token) },
            logprobs,
        })
    }

    fn check_token(&self, token: Token) -> Result<Token> {
        if token as usize >= self.engine.tokenizer().vocab_size() || i32::try_from(token).is_err() {
            return Err(Error::invalid("token ID exceeds the vocabulary"));
        }
        Ok(token)
    }

    /// One token of each state, in one pass when there are several
    /// (`AdvanceBatch`): one result per state, or an error that refused them
    /// all before the pass.
    fn advance_lanes(
        &self,
        advances: &mut [TextRunnerAdvance<'_, EngineSlot<E>>],
    ) -> Result<Vec<Result<()>>> {
        let n = advances.len();
        if n == 0 || n > self.max_batch() {
            return Err(Error::invalid("batched decode exceeds the engine's width"));
        }
        let mut tokens = Vec::with_capacity(n);
        for advance in advances.iter() {
            advance.state.require_unpaused()?;
            tokens.push(self.check_token(advance.token)?);
        }
        for advance in advances.iter() {
            let position = advance.state.engine.position() as usize;
            guard_writes(advance.state, position, position + 1)?;
        }
        let mut results = {
            let mut lanes: Vec<DecodeLane<'_, E::State>> = advances
                .iter_mut()
                .zip(&tokens)
                .map(|(advance, &token)| {
                    let slot = &mut *advance.state;
                    DecodeLane { state: &mut slot.engine, token, want: slot.want }
                })
                .collect();
            self.engine.decode(&mut lanes)
        };
        if results.len() != n {
            let error = Error::logic("engine decode returned another number of results");
            results = vec![Err(error); n];
        }
        for (advance, result) in advances.iter_mut().zip(&results) {
            let slot = &mut *advance.state;
            slot.head_fresh = result.is_ok() && slot.want.head().is_some();
        }
        Ok(results)
    }

    /// [`advance_lanes`](Self::advance_lanes) of one state.
    fn advance_one(&self, slot: &mut EngineSlot<E>, token: Token) -> Result<()> {
        self.advance_lanes(&mut [TextRunnerAdvance { state: slot, token }])?
            .pop()
            .unwrap_or_else(|| Err(Error::logic("engine decode returned no result")))
    }

    /// Where a step from `offset` of at most `max_input_tokens` ends
    /// (`StepEnd`): with whole images never inside an image or before the
    /// token that closes it; it stops before the image, or takes the whole
    /// image when it starts there.
    fn step_end(
        &self,
        slot: &EngineSlot<E>,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<usize> {
        if offset != slot.engine.position() as usize {
            return Err(Error::logic("prefill offset does not match state"));
        }
        if offset >= prompt.len() {
            return Err(Error::logic("prefill has no remaining input"));
        }
        let budget = max_input_tokens.min(self.engine.info().pass_tokens);
        if budget == 0 {
            return Err(Error::invalid("prefill budget must be positive"));
        }
        let end = self.engine.step_end(&slot.engine, prompt, offset, budget);
        if end <= offset || end > offset + budget.min(prompt.len() - offset) {
            return Err(Error::logic("engine prefill step ends outside its budget"));
        }
        let Some(images) = slot.images.as_ref().filter(|_| self.engine.info().whole_images) else {
            return Ok(end);
        };
        let stop = images.prefill_stop(end, false);
        Ok(if stop > offset { stop } else { images.prefill_stop(end, true) })
    }

    /// An image starts at or after `position` (`ImageAtOrAfter`).
    fn image_at_or_after(slot: &EngineSlot<E>, position: usize) -> bool {
        slot.images.as_ref().is_some_and(|images| {
            images.images().iter().any(|image| image.offset as usize >= position)
        })
    }

    /// Whether a step over `offset..end` can hand the cache its state at
    /// `b` (`InPassBoundary`). A stopping pass evaluates the rows past `b`
    /// as lookahead, so they are text within the engine's lookahead: `b` is
    /// a prefill stop and no image starts after it. A pass that reads views
    /// asks the engine.
    fn in_pass_boundary(&self, slot: &EngineSlot<E>, offset: usize, end: usize, b: usize) -> bool {
        let info = self.engine.info();
        if b <= offset || b >= end {
            return false;
        }
        match info.in_pass_checkpoints {
            InPassCheckpoints::None => return false,
            InPassCheckpoints::Views { .. } => {
                return self
                    .engine
                    .boundary_bytes(&slot.engine, offset as u32, end as u32, b as u32)
                    .is_some();
            }
            InPassCheckpoints::Stop => {}
        }
        let lookahead = info.lookahead_rows;
        if lookahead == 0 || end - b > lookahead {
            return false;
        }
        slot.images.as_ref().is_none_or(|images| {
            images.prefill_stop(b, false) == b
                && !images.images().iter().any(|image| {
                    let first = image.offset as usize;
                    first >= b && first < end
                })
        })
    }

    /// One prefill step of `prompt` from `offset` (`Prefill`): to its end
    /// split into about `groups` layer groups, handing the cache its state
    /// at each of `boundaries` on the way. A step without boundaries that
    /// ends the step's prompt, which may stop short of the request's at a
    /// checkpoint, evaluates `lookahead` alongside for an engine that takes
    /// it; image rows are never looked ahead.
    fn start_prefill(
        &self,
        slot: &mut EngineSlot<E>,
        pass: &TextPrefillPass<'_>,
        boundaries: &[usize],
        groups: usize,
    ) -> Result<TextPrefillProgress> {
        slot.require_unpaused()?;
        let (prompt, offset) = (pass.prompt, pass.offset);
        let end = self.step_end(slot, prompt, offset, pass.max_input_tokens)?;
        // An image starting here is evaluated whole; the pool's step covers
        // it (`PromptContext::prefill_stop`).
        if end - offset > pass.max_input_tokens {
            return Err(Error::logic(format!(
                "a prefill step of {} tokens ends inside an image of {} tokens",
                pass.max_input_tokens,
                end - offset
            )));
        }
        if boundaries.windows(2).any(|pair| pair[0] >= pair[1])
            || !boundaries.iter().all(|&b| self.in_pass_boundary(slot, offset, end, b))
        {
            return Err(Error::logic("in-pass boundary is outside the step"));
        }
        let lookahead = if boundaries.is_empty()
            && self.engine.info().lookahead_rows != 0
            && end == prompt.len()
            && !Self::image_at_or_after(slot, end)
        {
            pass.lookahead.iter().map(|&t| self.check_token(t)).collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let tokens =
            prompt[offset..end].iter().map(|&t| self.check_token(t)).collect::<Result<Vec<_>>>()?;
        let step = PausedPrefill {
            offset,
            consumed: end - offset,
            decode_ready: end == prompt.len(),
            tokens,
            prompt: None,
            lookahead,
            boundaries: boundaries.iter().map(|&b| b as u32).collect(),
            groups,
            stage: Stage::Encoded,
        };
        self.drive_prefill(slot, step, Some(prompt))
    }

    /// Runs a prefill step from where it stands to its next yield, its
    /// boundary or its end. The embeddings of the images the step reaches
    /// are encoded on first use, in order. `prompt` is the request's when
    /// the step starts; a step that yields before its pass keeps a copy.
    fn drive_prefill(
        &self,
        slot: &mut EngineSlot<E>,
        mut step: PausedPrefill<E>,
        prompt: Option<&[Token]>,
    ) -> Result<TextPrefillProgress> {
        if let Some(prompt) = prompt.filter(|_| step.prompt.is_none())
            && self.next_image(slot, &step).is_some()
            && step.groups > 1
        {
            step.prompt = Some(prompt.to_vec());
        }
        let yields = step.groups > 1;
        loop {
            match std::mem::replace(&mut step.stage, Stage::Encoded) {
                Stage::Encoding { image, job } => {
                    let input = self
                        .engine
                        .images()
                        .ok_or_else(|| Error::logic("image prompt without its encoder"))?;
                    let progress = input.resume_encode(job);
                    return self.encoded(slot, step, image, progress);
                }
                Stage::Encoded => {
                    let Some(image) = self.next_image(slot, &step) else {
                        break;
                    };
                    let (Some(input), Some(prompt)) = (self.engine.images(), slot.images.clone())
                    else {
                        return Err(Error::logic("image prompt without its encoder"));
                    };
                    let progress = input.begin_encode(&prompt, image, yields);
                    if yields {
                        return self.encoded(slot, step, image, progress);
                    }
                    match progress {
                        Ok(Encode::Done(embedding)) => {
                            slot.embeddings.insert(image, embedding);
                        }
                        Ok(Encode::Paused(_)) => {
                            return Err(Error::logic("image encoder paused without layer groups"));
                        }
                        Err(error) => return Err(Self::failed(slot, error)),
                    }
                }
                Stage::Pass => {
                    let progress = self.engine.resume_pass(&mut slot.engine);
                    return self.passed(slot, step, progress);
                }
                Stage::Boundary => {
                    // A stopping pass writes the rest of the step only now;
                    // one that reads views wrote it before the first.
                    if self.engine.info().in_pass_checkpoints == InPassCheckpoints::Stop {
                        let (boundary, end) =
                            (slot.engine.position() as usize, step.offset + step.consumed);
                        guard_writes(slot, boundary, end)?;
                    }
                    let progress = self.engine.resume_pass(&mut slot.engine);
                    return self.passed(slot, step, progress);
                }
            }
        }
        let first = step.offset;
        let end = step.offset + step.consumed;
        // A state awaiting its reset guards every row (`BeforeReset`).
        guard_writes(slot, first, end + step.lookahead.len())?;
        let mut reached = Vec::new();
        if let Some(images) = &slot.images {
            for (i, image) in images.images().iter().enumerate() {
                let image_end = image.offset as usize + image.rows as usize;
                if image_end <= first || image.offset as usize >= end {
                    continue;
                }
                let embedding =
                    slot.embeddings.get(&i).ok_or_else(|| Error::logic("image was not encoded"))?;
                reached.push((*image, Arc::clone(embedding)));
            }
        }
        if !reached.is_empty() && self.engine.images().is_none() {
            return Err(Error::logic("image prompt without its encoder"));
        }
        let progress = {
            let images: Vec<PassImage<'_, _>> = reached
                .iter()
                .map(|(span, embedding)| PassImage { span: *span, embedding: &**embedding })
                .collect();
            let prompt = prompt
                .or(step.prompt.as_deref())
                .ok_or_else(|| Error::logic("prefill step lost its prompt"))?;
            self.engine.begin_pass(
                &mut slot.engine,
                PassInput {
                    tokens: &step.tokens,
                    prompt,
                    images: &images,
                    lookahead: &step.lookahead,
                    boundaries: &step.boundaries,
                },
                step.groups,
            )
        };
        self.passed(slot, step, progress)
    }

    /// A pass or an encoding failed: the state is invalidated, its rows
    /// released through the guard (`Sync`'s failure).
    fn failed(slot: &mut EngineSlot<E>, error: Error) -> Error {
        text::TextRunnerState::invalidate(slot);
        error
    }

    /// The first image the step reaches that has no embedding yet.
    fn next_image(&self, slot: &EngineSlot<E>, step: &PausedPrefill<E>) -> Option<usize> {
        let images = slot.images.as_ref()?;
        let end = step.offset + step.consumed;
        images.images().iter().enumerate().position(|(i, image)| {
            let image_end = image.offset as usize + image.rows as usize;
            image_end > step.offset
                && (image.offset as usize) < end
                && !slot.embeddings.contains_key(&i)
        })
    }

    /// After an encoder call of image `image`: the step pauses at the
    /// encoder's yield between blocks, or after its last block, since the
    /// pass that takes the rows follows at once and its first layer group
    /// would add up with the encoder's tail.
    fn encoded(
        &self,
        slot: &mut EngineSlot<E>,
        mut step: PausedPrefill<E>,
        image: usize,
        progress: Result<Encode<Job<E>, gufo_ext_llm::Embedding<E>>>,
    ) -> Result<TextPrefillProgress> {
        match progress.map_err(|error| Self::failed(slot, error))? {
            Encode::Paused(job) => step.stage = Stage::Encoding { image, job },
            Encode::Done(embedding) => {
                slot.embeddings.insert(image, embedding);
                step.stage = Stage::Encoded;
            }
        }
        slot.paused = Some(step);
        Ok(TextPrefillProgress::Paused)
    }

    /// After the pass ran its next layer groups, or to its boundary.
    fn passed(
        &self,
        slot: &mut EngineSlot<E>,
        mut step: PausedPrefill<E>,
        progress: Result<PassProgress>,
    ) -> Result<TextPrefillProgress> {
        slot.head_fresh = false;
        match progress {
            Ok(PassProgress::Paused) => {
                step.stage = Stage::Pass;
                slot.paused = Some(step);
                return Ok(TextPrefillProgress::Paused);
            }
            Ok(PassProgress::Boundary(index)) => {
                step.stage = Stage::Boundary;
                slot.paused = Some(step);
                return Ok(TextPrefillProgress::Boundary(index));
            }
            Ok(PassProgress::Interrupted) => {
                // The state stands at the step's start again; images the
                // step encoded stay for its retry.
                if !self.engine.info().prefill_rollback
                    || slot.engine.position() as usize != step.offset
                {
                    let error = Error::logic("engine interrupted a pass it cannot roll back");
                    return Err(Self::failed(slot, error));
                }
                return Ok(TextPrefillProgress::Interrupted);
            }
            Ok(PassProgress::Done) | Err(_) => {}
        }
        // Images this step finished are not read again unless a restore
        // returns before them, which encodes them anew.
        let end = step.offset + step.consumed;
        if let Some(images) = &slot.images {
            let spans = images.images();
            slot.embeddings.retain(|&i, _| {
                spans.get(i).is_some_and(|image| image.offset as usize + image.rows as usize > end)
            });
        }
        progress.map_err(|error| Self::failed(slot, error))?;
        // The frontier is read when a selection asks for it: reading it here
        // would wait for the pass before the scheduler moves on.
        if step.decode_ready {
            slot.start_answer();
        }
        Ok(TextPrefillProgress::Done(TextPrefillStep {
            consumed_tokens: step.consumed,
            decode_ready: step.decode_ready,
        }))
    }

    /// The emitted tokens of a round, up to a stop token whose logprobs
    /// become the step's terminal entry (`AppendTokens`), with its counts.
    fn round_step(&self, round: Round, stop_at_eos: bool) -> TextDecodeStep {
        let mut step = TextDecodeStep::default();
        let mut logprobs = round.logprobs.into_iter();
        let mut pieces = round.pieces.into_iter();
        for token in round.tokens {
            let token_logprobs = logprobs.next();
            let piece = pieces.next();
            if stop_at_eos && self.is_stop(token) {
                step.stop = true;
                step.terminal_logprobs = token_logprobs;
                break;
            }
            step.selections.push(TextDecodeSelection {
                stop: false,
                token,
                piece: piece.unwrap_or_else(|| self.piece(token)),
                logprobs: token_logprobs,
            });
        }
        step.draft_rounds = round.verified as usize;
        step.draft_tokens = round.drafted as usize;
        step.draft_accepted_tokens = round.accepted as usize;
        step.lookup_tokens = round.lookup as usize;
        step.lookup_accepted_tokens = round.lookup_accepted as usize;
        step
    }

    /// Whether a decode of `max_tokens` runs as a round: always for an
    /// engine that decodes in rounds, else more than one token or a token
    /// the last round left pending.
    fn rounds(&self, slot: &EngineSlot<E>, max_tokens: usize) -> bool {
        self.engine.speculation().is_some()
            && (self.engine.info().decode_in_rounds
                || max_tokens > 1
                || slot.engine.has_pending_token())
    }

    /// The engine drafts: its rounds may emit several tokens, so its decode
    /// steps are multi-token (`multi_token_decode`). Without a drafter it
    /// decodes one token per step, as Gufo's runners do.
    fn drafts(&self) -> bool {
        self.engine.speculation().is_some_and(|speculation| speculation.max_tokens() > 1)
    }

    /// Who selects in single-token steps (`SelectNext`, `Advance`): the host
    /// (`None`), or an engine that decodes in rounds of one token, through
    /// its preview. A drafting engine takes multi-token steps only.
    fn single_token_selector(&self) -> Result<Option<&dyn Speculation<E::State>>> {
        if !self.engine.info().decode_in_rounds {
            return Ok(None);
        }
        match self.engine.speculation() {
            Some(speculation) if speculation.max_tokens() <= 1 => Ok(Some(speculation)),
            _ => Err(Error::logic("engine selects its tokens in its decode rounds")),
        }
    }

    /// The engine's own selection (`SelectNext`): the first token its next
    /// round would emit ([`Speculation::preview`]), drawn with `sampler`;
    /// `None` when it previews nothing.
    fn select_in_rounds(
        &self,
        speculation: &dyn Speculation<E::State>,
        slot: &mut EngineSlot<E>,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        slot.require_unpaused()?;
        if slot.engine.position() >= self.context() {
            return Ok(Some(TextDecodeSelection { stop: true, ..TextDecodeSelection::default() }));
        }
        if slot.engine.position() == 0 {
            return Err(Error::logic("engine selection before its frontier"));
        }
        let stop_at_eos = slot.stop_at_eos;
        let mut lane = RoundLane { state: &mut slot.engine, budget: 1, sampler, stop_at_eos };
        let Some(round) = speculation.preview(&mut lane)? else {
            return Ok(None);
        };
        let mut step = self.round_step(round, stop_at_eos);
        Ok(if step.stop {
            Some(TextDecodeSelection {
                stop: true,
                logprobs: step.terminal_logprobs,
                ..TextDecodeSelection::default()
            })
        } else if step.selections.is_empty() {
            None
        } else {
            Some(step.selections.swap_remove(0))
        })
    }

    /// A speculation round of one state: the engine drafts, verifies the
    /// drafts in one pass and keeps the tokens the request's sampler agrees
    /// with. Only the RNG and a pending draw from a rejected draft carry
    /// over to the request's sampler.
    fn round(
        &self,
        speculation: &dyn Speculation<E::State>,
        slot: &mut EngineSlot<E>,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        slot.require_unpaused()?;
        if slot.engine.position() >= self.context() {
            return Ok(TextDecodeStep { stop: true, ..TextDecodeStep::default() });
        }
        if slot.engine.position() == 0 {
            return Err(Error::logic("engine selection before its frontier"));
        }
        let budget = max_tokens.min(speculation.max_tokens() as usize) as u32;
        // The round appends its first token or verifies a block.
        let position = slot.engine.position() as usize;
        guard_writes(slot, position, position + speculation.round_rows())?;
        let mut working = sampler.clone();
        let start = Instant::now();
        let stop_at_eos = slot.stop_at_eos;
        let mut lanes =
            [RoundLane { state: &mut slot.engine, budget, sampler: &mut working, stop_at_eos }];
        let round = speculation
            .rounds(&mut lanes)
            .pop()
            .unwrap_or_else(|| Err(Error::logic("speculation returned no round")));
        slot.head_fresh = round.is_ok();
        let round = round?;
        if let Concurrency::InTurn(policy) = speculation.concurrency()
            && round.drafted != 0
        {
            let rate = &mut slot.round_rate;
            let first = !rate.measured;
            measure(&mut rate.tokens, round.tokens.len() as f64, first, policy.rate_weight);
            measure(&mut rate.seconds, start.elapsed().as_secs_f64(), first, policy.rate_weight);
            rate.measured = true;
        }
        sampler.copy_draw_state_from(&working);
        slot.want = RowWant::for_sampler(sampler.config());
        Ok(self.round_step(round, stop_at_eos))
    }

    /// Requests decoding together take one token each from a shared pass,
    /// or one speculation round each in turn when that is faster
    /// (`draft_in_turn`).
    fn shared_pass(
        &self,
        policy: Option<&TurnPolicy>,
        decodes: &mut [TextRunnerDecode<'_, EngineSlot<E>, SamplerState>],
    ) -> Vec<Result<TextDecodeStep>> {
        let start = Instant::now();
        let mut steps: Vec<Result<TextDecodeStep>> = Vec::with_capacity(decodes.len());
        let mut advanced = Vec::new();
        for (i, decode) in decodes.iter_mut().enumerate() {
            match self.select(decode.state, decode.sampler) {
                Ok(selection) if selection.stop => steps.push(Ok(TextDecodeStep {
                    stop: true,
                    terminal_logprobs: selection.logprobs,
                    ..TextDecodeStep::default()
                })),
                Ok(selection) => {
                    advanced.push((i, selection.token));
                    steps.push(Ok(TextDecodeStep {
                        selections: vec![selection],
                        ..TextDecodeStep::default()
                    }));
                }
                Err(error) => steps.push(Err(error)),
            }
        }
        let result = {
            let mut advances: Vec<TextRunnerAdvance<'_, EngineSlot<E>>> =
                Vec::with_capacity(advanced.len());
            let mut next = advanced.iter().peekable();
            for (i, decode) in decodes.iter_mut().enumerate() {
                if let Some(&&(index, token)) = next.peek()
                    && index == i
                {
                    next.next();
                    advances.push(TextRunnerAdvance { state: &mut *decode.state, token });
                }
            }
            if advances.is_empty() { Ok(Vec::new()) } else { self.advance_lanes(&mut advances) }
        };
        match result {
            Ok(results) => {
                let all = results.iter().all(Result::is_ok);
                for (&(i, _), result) in advanced.iter().zip(results) {
                    if let Err(error) = result {
                        steps[i] = Err(error);
                    }
                }
                if all
                    && advanced.len() == decodes.len()
                    && let Some(policy) = policy
                {
                    self.measure_pass(
                        policy.rate_weight,
                        advanced.len(),
                        start.elapsed().as_secs_f64(),
                    );
                }
            }
            Err(error) => {
                for &(i, _) in &advanced {
                    steps[i] = Err(error.clone());
                }
            }
        }
        if let Some(policy) = policy {
            for decode in decodes.iter_mut() {
                let rate = &mut decode.state.round_rate;
                if rate.measured && rate.tokens < policy.optimistic_round_tokens {
                    rate.tokens += policy.drift * (policy.optimistic_round_tokens - rate.tokens);
                }
            }
        }
        let plan = if advanced.len() > 1 {
            TextExecutionPlan::batched(advanced.len())
        } else {
            TextExecutionPlan::SERIAL
        };
        for step in steps.iter_mut().flatten() {
            step.execution_plan = plan;
        }
        steps
    }

    /// Requests decoding together verify their rounds in one pass; a
    /// one-token step without a pending token selects and advances alone.
    fn shared_rounds(
        &self,
        speculation: &dyn Speculation<E::State>,
        decodes: &mut [TextRunnerDecode<'_, EngineSlot<E>, SamplerState>],
    ) -> Vec<Result<TextDecodeStep>> {
        let mut steps: Vec<Option<Result<TextDecodeStep>>> =
            (0..decodes.len()).map(|_| None).collect();
        let mut index = Vec::new();
        for (i, decode) in decodes.iter_mut().enumerate() {
            let slot = &mut *decode.state;
            if !self.rounds(slot, decode.max_tokens) {
                steps[i] =
                    Some(text::default_decode_step(self, slot, decode.max_tokens, decode.sampler));
                continue;
            }
            if let Err(error) = slot.require_unpaused() {
                steps[i] = Some(Err(error));
            } else if slot.engine.position() >= self.context() {
                steps[i] = Some(Ok(TextDecodeStep { stop: true, ..TextDecodeStep::default() }));
            } else {
                let position = slot.engine.position() as usize;
                match guard_writes(slot, position, position + speculation.round_rows()) {
                    Ok(()) => index.push(i),
                    Err(error) => steps[i] = Some(Err(error)),
                }
            }
        }
        let mut working: Vec<SamplerState> =
            index.iter().map(|&i| decodes[i].sampler.clone()).collect();
        let limit = speculation.max_tokens() as usize;
        let rounds = {
            let mut lanes: Vec<RoundLane<'_, E::State>> = Vec::with_capacity(index.len());
            let mut next = index.iter().peekable();
            let mut samplers = working.iter_mut();
            for (i, decode) in decodes.iter_mut().enumerate() {
                if next.peek() != Some(&&i) {
                    continue;
                }
                next.next();
                let Some(sampler) = samplers.next() else {
                    break;
                };
                let slot = &mut *decode.state;
                lanes.push(RoundLane {
                    budget: decode.max_tokens.min(limit) as u32,
                    stop_at_eos: slot.stop_at_eos,
                    state: &mut slot.engine,
                    sampler,
                });
            }
            if lanes.is_empty() { Vec::new() } else { speculation.rounds(&mut lanes) }
        };
        let plan = if index.len() > 1 {
            TextExecutionPlan::batched(index.len())
        } else {
            TextExecutionPlan::SERIAL
        };
        let mut rounds = rounds.into_iter();
        for (k, &i) in index.iter().enumerate() {
            let decode = &mut decodes[i];
            let round =
                rounds.next().unwrap_or_else(|| Err(Error::logic("speculation lost a round")));
            decode.state.head_fresh = round.is_ok();
            steps[i] = Some(round.map(|round| {
                decode.sampler.copy_draw_state_from(&working[k]);
                decode.state.want = RowWant::for_sampler(decode.sampler.config());
                let mut step = self.round_step(round, decode.state.stop_at_eos);
                step.execution_plan = plan;
                step
            }));
        }
        steps
            .into_iter()
            .map(|step| step.unwrap_or_else(|| Err(Error::logic("engine batch lost a step"))))
            .collect()
    }
}

impl<E: Engine> TextModelRunner for EngineRunner<E> {
    type State = EngineSlot<E>;
    type Sampler = SamplerState;
    type PromptContext = ImagesPrompt<E>;

    fn descriptor(&self) -> TextRunnerDescriptor {
        let info = self.engine.info();
        let drafting = self.drafts();
        TextRunnerDescriptor {
            model_id: info.model_id.clone(),
            state_abi: info.state_abi.clone(),
            max_context: info.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: !info.pending_tokens,
                incremental_text_is_exact: info.incremental_text_is_exact,
                multi_token_decode: drafting,
                // Concurrent drafting requests decode together.
                batched_multi_token_decode: drafting && info.max_batch > 1,
                batched_multi_token_decode_max_width: if drafting { info.max_batch } else { 0 },
                prefix_reuse: true,
                in_pass_checkpoint: info.in_pass_checkpoints != InPassCheckpoints::None,
                max_in_pass_checkpoints: match info.in_pass_checkpoints {
                    InPassCheckpoints::Views { max } => max,
                    InPassCheckpoints::None | InPassCheckpoints::Stop => 1,
                },
                partial_prefill_retention: info.retains_cancelled_prefill,
                prefill_rollback: info.prefill_rollback,
                prefill_alignment: info.prefill_alignment.max(1),
                constrained_multi_token_decode: !drafting
                    && self.engine.constrained_speculation().is_some(),
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        let resources = self.engine.resources();
        let free = gufo_hip::device_memory()
            .ok()
            .map(|(free, _)| free.saturating_sub(resources.deferred_scratch_bytes));
        // Snapshots carved from the device heap are capped by it too.
        let cap = |bytes: usize| match free {
            Some(free) if self.engine.info().snapshots_in_device_heap => bytes.min(free),
            _ => bytes,
        };
        TextRunnerResourceClaim {
            resident_weights_bytes: Some(resources.resident_bytes),
            state_capacity_bytes: free,
            per_request_state_bytes: Some(resources.state_bytes),
            temporary_scratch_bytes: resources.scratch_bytes,
            retained_snapshot_capacity_bytes: Some(cap(text::host_snapshot_budget_bytes())),
            retained_snapshot_ceiling_bytes: Some(cap(text::host_snapshot_ceiling_bytes())),
            requires_device_runtime_lock: true,
            demand_mapped_state_bytes: resources.demand_mapped_bytes,
        }
    }

    fn ram_cache_warm_bytes(&self) -> Option<usize> {
        self.engine.info().ram_cache_warm_bytes
    }

    fn ram_cache_short_grow_ahead_bytes(&self) -> Option<usize> {
        self.engine.info().ram_cache_short_grow_ahead_bytes
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        std::iter::once(TextExecutionPlan::SERIAL)
            .chain((2..=self.max_batch()).map(TextExecutionPlan::batched))
            .collect()
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        Ok(self.engine.tokenizer().encode(text))
    }

    fn tokenize_control(&self, text: &str) -> Result<Vec<Token>> {
        Ok(self.engine.tokenizer().encode_control(text))
    }

    fn reasoning_budget_tags(&self) -> ReasoningTags {
        self.engine.prompt_format().reasoning_budget_tags()
    }

    fn reasoning_markup(&self) -> ReasoningMarkup {
        self.engine.prompt_format().reasoning_markup()
    }

    fn reasoning_repeats(&self) -> bool {
        self.engine.prompt_format().reasoning_repeats()
    }

    fn reasoning_room_when_off(&self) -> bool {
        self.engine.prompt_format().reasoning_room_when_off()
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        self.engine.prompt_format().render_and_tokenize(request)
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        self.engine.prompt_format().render_prompt(request)
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<ImagesPrompt<E>>>> {
        self.engine.prompt_format().prepare_prompt(request)
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        self.engine.prompt_format().count_prompt_tokens(request)
    }

    fn set_prompt_context(
        &self,
        slot: &mut EngineSlot<E>,
        context: Option<&Arc<ImagesPrompt<E>>>,
    ) -> Result<()> {
        // A context without images reaches an engine without an image input.
        if context.is_some_and(|context| !context.images().is_empty())
            && self.engine.images().is_none()
        {
            return Err(Error::invalid("model does not support this prompt context"));
        }
        self.engine.set_prompt(&mut slot.engine, context)?;
        let prompt = context.map(Arc::clone);
        let same = match (&prompt, &slot.images) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            slot.images = prompt;
            slot.embeddings.clear();
        }
        Ok(())
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        self.engine.prompt_format().initial_output_state(request)
    }

    fn tool_format(&self) -> ToolFormat {
        self.engine.prompt_format().tool_format()
    }

    fn tool_dialect(&self) -> Option<&'static dyn ToolDialect> {
        self.engine.prompt_format().tool_dialect()
    }

    fn tool_grammar_syntax(&self, request: &ChatRequest) -> Option<ToolSyntax> {
        self.engine.prompt_format().tool_grammar_syntax(request)
    }

    fn reasoning_grammar_markers(&self, request: &ChatRequest) -> Option<ReasoningMarkup> {
        self.engine.prompt_format().reasoning_grammar_markers(request)
    }

    fn supports_images(&self) -> bool {
        self.engine.images().is_some()
    }

    fn idle(&self) {
        self.engine.idle();
    }

    fn poll_device(&self) -> text::DeviceStatus {
        self.engine.poll_device()
    }

    fn text_lora(&self) -> Option<&dyn text::lora::TextLoraCapability<Self::State>> {
        crate::lora::text_lora(self)
    }

    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        let tokenizer = self.engine.tokenizer();
        ConstraintVocabulary::new(tokenizer.vocab_size() as u32, |id| {
            Ok(Piece { text: tokenizer.token_bytes(id).to_vec(), stop: tokenizer.is_stop(id) })
        })
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        let tokenizer = self.engine.tokenizer();
        let mut text = Vec::new();
        for &token in tokens {
            if token as usize >= tokenizer.vocab_size() {
                return Err(Error::invalid("token ID exceeds the vocabulary"));
            }
            text.extend_from_slice(tokenizer.token_bytes(token));
        }
        Ok(text)
    }

    /// The request's sampler; its reasoning budget widened by the tokens the
    /// model writes after the budget's start tag.
    fn create_sampler(&self, config: &SamplingConfig, prompt: &[Token]) -> Result<SamplerState> {
        let header = self.engine.prompt_format().reasoning_header_tokens();
        SamplerState::new(cover_reasoning_header(config, header), prompt)
    }

    fn preview_first_token(
        &self,
        slot: &mut EngineSlot<E>,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        if !self.engine.info().preview_first_token {
            return Ok(None);
        }
        if !self.engine.info().decode_in_rounds {
            return self.fenced(slot, |slot| self.select(slot, sampler).map(Some));
        }
        // An engine that decodes in rounds previews its own selection.
        let Some(speculation) = self.engine.speculation() else {
            return Ok(None);
        };
        self.fenced(slot, |slot| self.select_in_rounds(speculation, slot, sampler))
    }

    fn prepare_prefix_reuse(&self, slot: &mut EngineSlot<E>, prefix: &[Token]) -> Result<()> {
        self.fenced(slot, |slot| {
            slot.require_unpaused()?;
            if slot.engine.position() as usize != prefix.len() {
                return Err(Error::logic("reused prefix does not match its state"));
            }
            // A prompt served whole from the cache ends here; prefill
            // overrides it when more of the prompt follows.
            slot.engine.begin_request(prefix);
            slot.start_answer();
            Ok(())
        })
    }

    fn prefill(
        &self,
        slot: &mut EngineSlot<E>,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        let pass = TextPrefillPass { prompt, offset, max_input_tokens, ..Default::default() };
        match self.fenced(slot, |slot| self.start_prefill(slot, &pass, &[], 1))? {
            TextPrefillProgress::Done(step) => Ok(step),
            _ => Err(Error::logic("prefill paused without layer groups")),
        }
    }

    /// `PrefillCheckpointBytes`: a boundary inside the step where the
    /// engine can hand over its state. The component lease sizes the
    /// capture itself.
    fn prefill_checkpoint_bytes(
        &self,
        slot: &EngineSlot<E>,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        boundary: usize,
    ) -> Result<Option<usize>> {
        if self.engine.info().in_pass_checkpoints == InPassCheckpoints::None
            || offset != slot.engine.position() as usize
            || offset >= prompt.len()
        {
            return Ok(None);
        }
        let end = self.step_end(slot, prompt, offset, max_input_tokens)?;
        if !self.in_pass_boundary(slot, offset, end, boundary) {
            return Ok(None);
        }
        Ok(self.engine.boundary_bytes(&slot.engine, offset as u32, end as u32, boundary as u32))
    }

    fn scheduling_profile(&self) -> TextSchedulingProfile {
        let info = self.engine.info();
        TextSchedulingProfile {
            pass_tokens: info.step_tokens,
            max_layer_groups: info.max_layer_groups,
            max_yield_decode_width: match info.max_yield_decode_width {
                0 => info.max_batch,
                width => width,
            },
        }
    }

    /// Beside decoding states the host asks for layer groups: the encoder
    /// and the pass let the others decode in between. A step may hand the
    /// cache its state at in-pass boundaries: a stopping pass at one,
    /// unsplit, a pass that reads views at several, in layer groups;
    /// [`resume_prefill`](Self::resume_prefill) goes on past each.
    fn begin_prefill(
        &self,
        slot: &mut EngineSlot<E>,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        let groups = pass.layer_groups.max(1);
        self.fenced(slot, |slot| match (pass.boundaries, self.engine.info().in_pass_checkpoints) {
            ([], _) => self.start_prefill(slot, &pass, &[], groups),
            ([_], InPassCheckpoints::Stop) => self.start_prefill(slot, &pass, pass.boundaries, 1),
            (boundaries, InPassCheckpoints::Views { max }) if boundaries.len() <= max => {
                self.start_prefill(slot, &pass, boundaries, groups)
            }
            _ => Err(Error::logic("text runner does not support these in-pass checkpoints")),
        })
    }

    fn resume_prefill(&self, slot: &mut EngineSlot<E>) -> Result<TextPrefillProgress> {
        self.fenced(slot, |slot| {
            let Some(paused) = slot.paused.take() else {
                return Err(Error::logic("text runner has no paused prefill pass"));
            };
            self.drive_prefill(slot, paused, None)
        })
    }

    /// The host's draw from the frontier, or the selection of an engine that
    /// decodes in rounds of one token, which [`advance`](Self::advance) then
    /// runs, as Gufo's runners without a drafter step.
    fn select_next(
        &self,
        slot: &mut EngineSlot<E>,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        let Some(speculation) = self.single_token_selector()? else {
            return self.fenced(slot, |slot| self.select(slot, sampler));
        };
        self.fenced(slot, |slot| {
            slot.want = RowWant::for_sampler(sampler.config());
            self.select_in_rounds(speculation, slot, sampler)?
                .ok_or_else(|| Error::logic("engine selected no token"))
        })
    }

    fn advance(&self, slot: &mut EngineSlot<E>, token: Token) -> Result<()> {
        self.single_token_selector()?;
        self.fenced(slot, |slot| self.advance_one(slot, token))
    }

    fn held_text(&self, slot: &EngineSlot<E>, unadvanced: Option<Token>) -> Result<Vec<u8>> {
        Ok(slot.engine.held_text(unadvanced))
    }

    fn decode_step(
        &self,
        slot: &mut EngineSlot<E>,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        self.fenced(slot, |slot| match self.engine.speculation() {
            Some(speculation) if self.rounds(slot, max_tokens) => {
                self.round(speculation, slot, max_tokens, sampler)
            }
            // Without a drafter, a greedy constrained step still verifies
            // the grammar's forced tokens in one pass (Gufo #1855).
            None if max_tokens > 1
                && sampler.has_constraint()
                && !sampler.config().uses_random_sampling() =>
            {
                match self.engine.constrained_speculation() {
                    Some(speculation) => self.round(speculation, slot, max_tokens, sampler),
                    None => text::default_decode_step(self, slot, max_tokens, sampler),
                }
            }
            _ => text::default_decode_step(self, slot, max_tokens, sampler),
        })
    }

    fn batch_fallbacks(&self) -> BatchFallbacks {
        self.engine.batch_fallbacks()
    }

    /// Requests decoding together: with shared rounds one verification pass
    /// for all of them; otherwise one token each from a shared pass, or one
    /// round each in turn when that is faster (`draft_in_turn`).
    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, EngineSlot<E>, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        if decodes.len() < 2 || decodes.len() > self.max_batch() {
            return Ok(text::default_decode_batch(self, decodes));
        }
        for decode in decodes.iter_mut() {
            decode.state.component.settle_engine_reads();
            if self.fences() {
                decode.state.component.fence.clear();
            }
        }
        let speculation = self.engine.speculation();
        let steps = match speculation.map(|s| (s, s.concurrency())) {
            Some((speculation, Concurrency::Shared)) => self.shared_rounds(speculation, decodes),
            Some((_, Concurrency::InTurn(policy))) if self.draft_in_turn(&policy, decodes) => {
                decodes
                    .iter_mut()
                    .map(|decode| {
                        self.decode_step(decode.state, decode.max_tokens, decode.sampler).map(
                            |mut step| {
                                step.execution_plan = TextExecutionPlan::SERIAL;
                                step
                            },
                        )
                    })
                    .collect()
            }
            Some((_, Concurrency::InTurn(policy))) => self.shared_pass(Some(&policy), decodes),
            None => self.shared_pass(None, decodes),
        };
        self.record_fences(decodes.iter_mut().map(|decode| &mut *decode.state));
        Ok(steps)
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, EngineSlot<E>>],
    ) -> Result<Vec<Result<()>>> {
        self.single_token_selector()?;
        match advances.len() {
            0 => Ok(Vec::new()),
            n if n > self.max_batch() => Ok(text::default_advance_batch(self, advances)),
            1 => Ok(text::default_advance_batch(self, advances)),
            n => {
                for advance in advances.iter_mut() {
                    advance.state.component.settle_engine_reads();
                    if self.fences() {
                        advance.state.component.fence.clear();
                    }
                }
                let results = self.advance_lanes(advances);
                self.record_fences(advances.iter_mut().map(|advance| &mut *advance.state));
                Ok(results.unwrap_or_else(|error| vec![Err(error); n]))
            }
        }
    }

    fn checkpoint_position(&self, slot: &EngineSlot<E>) -> Result<usize> {
        Ok(slot.engine.position() as usize)
    }

    /// `CreateComponentCacheResources`: the HIP backing of the adapter the
    /// engine's inventory gives. Gathered restores order their copies before
    /// the engine's stream, which decode rounds use from the serving thread:
    /// they stay inline there, not beside decoders.
    fn create_cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
    ) -> Result<text::ComponentCacheResources<EngineSlot<E>>> {
        let _ = ram_bytes;
        self.cache_resources(ledger, None)
    }

    /// `CreateComponentCacheResourcesForSessions`: the transfer streams and
    /// leases of `sessions` slots, for an engine that asks for them.
    fn create_cache_resources_for_sessions(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
        sessions: usize,
    ) -> Result<text::ComponentCacheResources<EngineSlot<E>>> {
        let _ = ram_bytes;
        let plan = if self.engine.info().transfers_per_session {
            Some(gufo_cache::resources::plan_component_transfers(sessions)?)
        } else {
            None
        };
        self.cache_resources(ledger, plan)
    }

    /// `ReconcileComponentState`: the request starts as on a newly bound
    /// state.
    fn reconcile_state(&self, slot: &mut EngineSlot<E>, position: usize) -> Result<()> {
        let _ = position;
        self.fenced(slot, |slot| {
            slot.bind();
            Ok(())
        })
    }

    fn has_decode_frontier(&self, slot: &EngineSlot<E>) -> bool {
        slot.engine.has_frontier()
    }

    fn prepare_cancellation(&self, slot: &mut EngineSlot<E>) -> Result<()> {
        self.fenced(slot, |slot| slot.engine.prepare_cancellation())
    }

    fn ngram_rows(&self, slot: &EngineSlot<E>) -> text::TextRunnerNgramRows {
        slot.engine.ngram_rows()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_core::sampling::ReasoningBudget;

    #[test]
    fn budgets_are_widened_by_the_reasoning_header() {
        let config = SamplingConfig {
            reasoning_budget: Some(Arc::new(ReasoningBudget {
                tokens: 10,
                ..ReasoningBudget::default()
            })),
            ..SamplingConfig::default()
        };
        let widened = cover_reasoning_header(&config, 2);
        assert_eq!(widened.reasoning_budget.as_ref().map(|b| b.tokens), Some(12));
        // The caller's budget is left alone.
        assert_eq!(config.reasoning_budget.as_ref().map(|b| b.tokens), Some(10));
        assert_eq!(cover_reasoning_header(&config, 0).reasoning_budget.map(|b| b.tokens), Some(10));
        assert!(cover_reasoning_header(&SamplingConfig::default(), 2).reasoning_budget.is_none());
    }

    /// The decode capabilities follow Gufo's runners: an engine decodes
    /// several tokens per step only while it drafts; otherwise the host
    /// steps one token at a time, through the engine's own selection when
    /// it decodes in rounds.
    mod single_token_steps {
        use std::sync::{LazyLock, Mutex};

        use gufo_core::json_constraint::ToolSyntax;
        use gufo_core::sampling::{SamplerState, SamplingConfig};
        use gufo_core::text::{
            ChatRequest, DialectScan, Result, TextModelRunner, TextRunnerAdvance, Token,
            ToolDialect,
        };
        use gufo_ext_llm::{
            Concurrency, DecodeLane, Embedding, Engine, EngineInfo, EngineResources, EngineState,
            FrontierRow, ImagesPrompt, Inventory, NO_HEAD, NoImages, PassInput, PassProgress,
            PromptFormat, Round, RoundLane, Speculation, Tokenizer,
        };
        use gufo_hip::{DeviceSlice, DeviceSliceMut, Stream};

        use crate::{EngineRunner, EngineSlot};

        const VOCAB: &[u8] = b"abcdefghijklmnop";
        const STOP: Token = 15;

        /// One byte per token; the last token stops.
        struct Bytes;

        impl Tokenizer for Bytes {
            fn vocab_size(&self) -> usize {
                VOCAB.len()
            }

            fn token_bytes(&self, token: Token) -> &[u8] {
                &VOCAB[token as usize..=token as usize]
            }

            fn is_stop(&self, token: Token) -> bool {
                token == STOP
            }

            fn encode(&self, _: &str) -> Vec<Token> {
                Vec::new()
            }
        }

        /// A state with a fixed frontier row; the engine's selection stays
        /// pending until a decode runs it.
        #[derive(Default)]
        struct State {
            position: u32,
            row: Vec<f32>,
            pending: Option<Token>,
        }

        impl EngineState for State {
            fn position(&self) -> u32 {
                self.position
            }

            fn frontier(&mut self) -> Result<FrontierRow<'_>> {
                Ok(FrontierRow { logits: &self.row, head: &NO_HEAD })
            }

            fn has_paused_pass(&self) -> bool {
                false
            }

            fn invalidate(&mut self) {}

            fn needs_reset(&self) -> bool {
                false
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

        /// An engine that computes nothing: rounds of at most `rounds`
        /// tokens (no speculation without), grammar spans without a drafter
        /// when `constrained`, and the width of every decode recorded.
        struct Fake {
            info: EngineInfo,
            inventory: Inventory,
            rounds: Option<u32>,
            constrained: bool,
            decodes: Mutex<Vec<usize>>,
        }

        impl Engine for Fake {
            type State = State;
            type Images = NoImages;

            fn info(&self) -> &EngineInfo {
                &self.info
            }

            fn resources(&self) -> EngineResources {
                EngineResources::default()
            }

            fn tokenizer(&self) -> &dyn Tokenizer {
                &Bytes
            }

            fn prompt_format(&self) -> &dyn PromptFormat<ImagesPrompt<Self>> {
                &OwnPrompt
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

            /// Runs the tokens: each state moves on and its pending
            /// selection is evaluated.
            fn decode(&self, lanes: &mut [DecodeLane<'_, State>]) -> Vec<Result<()>> {
                self.decodes.lock().unwrap().push(lanes.len());
                lanes
                    .iter_mut()
                    .map(|lane| {
                        lane.state.position += 1;
                        lane.state.pending = None;
                        Ok(())
                    })
                    .collect()
            }

            fn speculation(&self) -> Option<&dyn Speculation<State>> {
                self.rounds.map(|_| self as &dyn Speculation<State>)
            }

            fn constrained_speculation(&self) -> Option<&dyn Speculation<State>> {
                self.constrained.then_some(self as &dyn Speculation<State>)
            }

            fn with_stream<T>(&self, _: impl FnOnce(&Stream) -> T) -> T {
                unreachable!("no device work")
            }
        }

        /// A dialect of the model's own, as NemoChonk's.
        struct Own;

        impl ToolDialect for Own {
            fn id(&self) -> &str {
                "own"
            }

            fn markers(&self) -> &'static [&'static str] {
                &["<[CALL]>"]
            }

            fn syntax(&self) -> &ToolSyntax {
                static SYNTAX: LazyLock<ToolSyntax> = LazyLock::new(|| ToolSyntax {
                    open: "<[CALL]>".into(),
                    name_suffix: "<[ARGS]>".into(),
                    ..ToolSyntax::default()
                });
                &SYNTAX
            }

            fn scan(&self, _: &[u8], _: &[&[u8]], _: bool) -> DialectScan {
                DialectScan::default()
            }
        }

        /// No template; tool calls in [`Own`].
        struct OwnPrompt;

        impl PromptFormat<ImagesPrompt<Fake>> for OwnPrompt {
            fn render_and_tokenize(&self, _: &ChatRequest) -> Result<Option<Vec<Token>>> {
                Ok(None)
            }

            fn tool_dialect(&self) -> Option<&'static dyn ToolDialect> {
                static OWN: Own = Own;
                Some(&OWN)
            }
        }

        impl Speculation<State> for Fake {
            fn max_tokens(&self) -> u32 {
                self.rounds.unwrap_or(1)
            }

            fn round_rows(&self) -> usize {
                1
            }

            fn concurrency(&self) -> Concurrency {
                Concurrency::Shared
            }

            fn rounds(&self, _: &mut [RoundLane<'_, State>]) -> Vec<Result<Round>> {
                unreachable!("single-token steps run no rounds")
            }

            /// `SelectNext`: a draw from the frontier row, kept pending.
            fn preview(&self, lane: &mut RoundLane<'_, State>) -> Result<Option<Round>> {
                let token = lane.sampler.sample(&lane.state.row)?;
                lane.state.pending = Some(token);
                Ok(Some(Round { tokens: vec![token], ..Round::default() }))
            }
        }

        fn runner(
            rounds: Option<u32>,
            decode_in_rounds: bool,
            pending_tokens: bool,
            max_batch: usize,
        ) -> EngineRunner<Fake> {
            let info = EngineInfo {
                max_context: 64,
                logit_width: VOCAB.len(),
                max_batch,
                decode_in_rounds,
                pending_tokens,
                // No stream to fence calls on.
                calls_end_settled: true,
                ..EngineInfo::default()
            };
            EngineRunner::new(Fake {
                info,
                inventory: Inventory::new(64, 1),
                rounds,
                constrained: false,
                decodes: Mutex::default(),
            })
        }

        /// A slot at `position` whose frontier's best token is `best`.
        fn slot(runner: &EngineRunner<Fake>, position: u32, best: Token) -> EngineSlot<Fake> {
            let mut slot = EngineSlot::create(runner.engine().as_ref()).unwrap();
            slot.engine.position = position;
            slot.engine.row = (0..VOCAB.len() as Token)
                .map(|t| if t == best { 4.0 } else { 0.1 * t as f32 })
                .collect();
            slot
        }

        fn greedy() -> SamplerState {
            SamplerState::new(SamplingConfig { temperature: 0.0, ..SamplingConfig::default() }, &[])
                .unwrap()
        }

        /// (multi_token_decode, batched_multi_token_decode, its width,
        /// final_token_advance_required) of an engine.
        fn decoding(
            rounds: Option<u32>,
            decode_in_rounds: bool,
            pending_tokens: bool,
            max_batch: usize,
        ) -> (bool, bool, usize, bool) {
            let c = runner(rounds, decode_in_rounds, pending_tokens, max_batch)
                .descriptor()
                .capabilities;
            (
                c.multi_token_decode,
                c.batched_multi_token_decode,
                c.batched_multi_token_decode_max_width,
                c.final_token_advance_required,
            )
        }

        #[test]
        fn engines_decode_several_tokens_per_step_only_while_drafting() {
            // The 27B, dense Qwen3.5 and Qwen3.6 35B-A3B without a drafter:
            // one token per step, the final one advanced too
            // (`speculative_enabled` false), and /slots reports no
            // speculation.
            assert_eq!(decoding(Some(1), true, false, 8), (false, false, 0, true));
            // With DFlash2 or MTP: verified blocks, batched while the context
            // holds two sessions' rows (`MaximumDecodeBatchWidth() > 1`).
            assert_eq!(decoding(Some(u32::MAX), true, true, 8), (true, true, 8, false));
            assert_eq!(decoding(Some(u32::MAX), true, true, 1), (true, false, 1, false));
            // Inkling 2 Mini on weights without the batched kernels
            // (`batch_capable` false): one token per step.
            assert_eq!(decoding(Some(1), true, true, 8), (false, false, 0, false));
            // DeepSeek V4 Flash, Gemma 4 and qwen4exp without a drafter.
            assert_eq!(decoding(None, false, true, 8), (false, false, 0, false));
            // Nemotron 3.5 Bolt advances the final token, drafting or not.
            assert_eq!(decoding(None, false, false, 8), (false, false, 0, true));
            assert_eq!(decoding(Some(5), false, false, 8), (true, true, 8, true));
        }

        /// The prompt format's own dialect is the runner's, which the
        /// server parses and constrains calls with (`ToolDialectId`).
        #[test]
        fn the_runner_publishes_the_prompt_formats_tool_dialect() {
            let runner = runner(None, false, false, 8);
            let dialect = runner.tool_dialect().expect("the prompt format's dialect");
            assert_eq!(dialect.id(), "own");
            assert_eq!(dialect.syntax().name_suffix, "<[ARGS]>");
        }

        #[test]
        fn grammar_spans_need_an_engine_without_a_drafter() {
            let constrained = |rounds| {
                let mut runner = runner(rounds, rounds.is_some(), true, 8);
                runner.engine_mut().unwrap().constrained = true;
                runner.descriptor().capabilities.constrained_multi_token_decode
            };
            assert!(constrained(None));
            assert!(!constrained(Some(u32::MAX)));
        }

        #[test]
        fn an_engine_without_a_drafter_selects_and_the_host_advances() {
            let runner = runner(Some(1), true, false, 8);
            let mut slots = [slot(&runner, 5, 3), slot(&runner, 9, 7)];
            // A sampled selection draws with the request's own sampler.
            let config = SamplingConfig { temperature: 1.0, seed: 7, ..SamplingConfig::default() };
            let mut sampler = SamplerState::new(config, &[]).unwrap();
            let mut expected = sampler.clone();
            let token = expected.sample(&slots[0].engine.row).unwrap();
            let selection = runner.select_next(&mut slots[0], &mut sampler).unwrap();
            assert!(!selection.stop);
            assert_eq!(selection.token, token);
            assert_eq!(selection.piece, Bytes.token_bytes(token));
            assert_eq!(sampler.rng_state(), expected.rng_state(), "the request's draw was lost");
            assert_eq!(slots[0].engine.pending, Some(token), "the engine did not select");
            runner.advance(&mut slots[0], token).unwrap();
            assert_eq!((slots[0].engine.position, slots[0].engine.pending), (6, None));
            // Concurrent requests advance in one decode (`AdvanceBatch`).
            let tokens: Vec<Token> = slots
                .iter_mut()
                .map(|slot| runner.select_next(slot, &mut greedy()).unwrap().token)
                .collect();
            assert_eq!(tokens, [3, 7]);
            let mut advances: Vec<TextRunnerAdvance<'_, EngineSlot<Fake>>> = slots
                .iter_mut()
                .zip(&tokens)
                .map(|(state, &token)| TextRunnerAdvance { state, token })
                .collect();
            let results = runner.advance_batch(&mut advances).unwrap();
            assert!(results.iter().all(std::result::Result::is_ok));
            assert_eq!(*runner.engine().decodes.lock().unwrap(), [1, 2]);
            assert_eq!(slots.map(|slot| slot.engine.position), [7, 10]);
            // A stop token ends the request unadvanced.
            let mut stopping = slot(&runner, 5, STOP);
            assert!(runner.select_next(&mut stopping, &mut greedy()).unwrap().stop);
        }

        #[test]
        fn a_drafting_engine_takes_no_single_token_steps() {
            let runner = runner(Some(u32::MAX), true, true, 8);
            let mut slot = slot(&runner, 5, 3);
            assert!(runner.select_next(&mut slot, &mut greedy()).is_err());
            assert!(runner.advance(&mut slot, 3).is_err());
            let mut advances = [TextRunnerAdvance { state: &mut slot, token: 3 }];
            assert!(runner.advance_batch(&mut advances).is_err());
        }

        #[test]
        fn the_host_selects_for_an_engine_that_does_not_decode_in_rounds() {
            let runner = runner(None, false, false, 8);
            let mut slot = slot(&runner, 5, 3);
            assert_eq!(runner.select_next(&mut slot, &mut greedy()).unwrap().token, 3);
            assert_eq!(slot.engine.pending, None);
            runner.advance(&mut slot, 3).unwrap();
            assert_eq!(slot.engine.position, 6);
        }
    }
}
