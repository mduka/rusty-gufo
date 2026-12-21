//! Inkling 2 Mini as an LLM engine of the host's runner
//! (`gufo-engine-runner`): the inventory of the checkpoint layout
//! ([`StateLayout`]), prefill steps whose in-pass checkpoints read as views
//! after the pass, and decoding in rounds, in which the runner's cycles
//! select every token with the model's block framing and masks, emit only
//! evaluated tokens and keep the next selection for the next round.
//!
//! The runner's request logic drives the engine: the rounds are its decode
//! steps, a pass is its prefill step, the prompt format and the tokenizer
//! are its own. Images are encoded inside the pass that reaches
//! them, under the engine's lock, as before; the prompt reports no image
//! spans to the host. Text adapters adapt the target; the DFlash2 drafter
//! stays stock and the adapted target verifies its proposals.

use std::convert::Infallible;
use std::sync::{Arc, PoisonError, TryLockError};

use gufo_core::json_constraint::ToolFormat;
use gufo_core::sampling::{SamplerState, TokenLogprobs};
use gufo_core::text::lora::{TextAdapterKind, TextLoraRegistration, TextLoraSelection};
use gufo_core::text::{
    self, CancellationCheck, ChatRequest, Error, InitialOutputState, ReasoningMarkup,
    ReasoningTags, Result, TextDecodeStep, TextPrefillPass, TextPrefillProgress,
    TextPreparedPrompt, TextRunnerAdvance, TextRunnerDecode, Token, ToolChoice,
};
use gufo_ext_llm::{
    Concurrency, DecodeLane, Encode, Engine, EngineInfo, EngineLora, EngineResources, EngineState,
    FrontierRow, ImageInput, ImagePrompt, ImageSpan, InPassCheckpoints, Inventory, NO_HEAD,
    PassInput, PassProgress, PromptFormat, Round, RoundLane, Speculation, Tokenizer,
};
use gufo_hip::{DeviceSlice, DeviceSliceMut, Stream};
use gufo_lora::device::ResidentLoraFactors;
use gufo_mem::StateAccount;

use super::{
    Inkling2PromptContext, Inkling2Runner, Inkling2State, MAX_LAYER_GROUPS, MODEL_ID,
    SHARED_PASS_TOKENS, engine_error,
};
use crate::continuation::{Reached, STATE_ABI, lock};
use crate::engine::{
    CheckpointStorage, FrontierLogits, MAX_DECODE_BATCH, MAX_PASS_CHECKPOINTS, MAX_VERIFY_ROWS,
};
use crate::state_layout::{
    Block, DraftShape, KV_ROW_BYTES, META_BYTES, PASS_STRIDE, Part, ROWS_PER_CHUNK, StateLayout,
    StateMeta, VISITS, can_capture_in_pass, next_pass,
};
use crate::text::gufo_adapter as ga;
use crate::vision::prompt::{image_counts, place_images, refuse_images};

/// The parts the inventory names a state's components by.
mod parts {
    pub const LOGITS: u32 = 1;
    pub const CONV: u32 = 2;
    pub const KEY: u32 = 3;
    pub const VALUE: u32 = 4;
    pub const DRAFT_F: u32 = 5;
}

/// The inventory of the checkpoint layout, component for component: the
/// metadata the state encodes, the logits, the convolution histories, each
/// visit slot's K and V rows (append rows for the global slots, window rows
/// otherwise) and with a drafter its Markov vector and context layers.
fn inventory(layout: &StateLayout, context: u32) -> Inventory {
    let mut inventory = Inventory::new(context, 1);
    // The global slots' rows lie in demand-mapped regions at fixed
    // addresses: a checkpoint keeps their pages.
    inventory.ring(layout.ring_rows()).lend_append_rows();
    for c in layout.components() {
        let d = &c.descriptor;
        match c.part {
            Part::Meta => inventory.engine_metadata(d.state_bytes),
            Part::Logits => inventory.private(parts::LOGITS, 0, d.state_bytes),
            Part::Conv => inventory.private(parts::CONV, 0, d.state_bytes),
            Part::DraftF => inventory.private(parts::DRAFT_F, 0, d.state_bytes),
            Part::Key | Part::Value => {
                let part = if c.part == Part::Key { parts::KEY } else { parts::VALUE };
                if c.global {
                    inventory.append_rows(part, c.visit, KV_ROW_BYTES, ROWS_PER_CHUNK)
                } else {
                    inventory.window_rows(
                        part,
                        c.visit,
                        KV_ROW_BYTES,
                        ROWS_PER_CHUNK,
                        d.window_rows,
                    )
                }
            }
        };
    }
    inventory
}

/// Bytes `[offset, offset + out.len())` of `values` as little-endian F32:
/// whole values in one pass, as Gufo's `memcpy`, a
/// partial value at either end byte by byte.
fn f32_bytes(values: &[f32], offset: usize, out: &mut [u8]) {
    let mut at = offset;
    let mut out = out;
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
        tail.copy_from_slice(&values[last].to_le_bytes()[..tail.len()]);
    }
}

impl Inkling2State {
    fn core(&self) -> &Inkling2Runner {
        &self.core
    }

    /// The in-pass checkpoint the state reads as, with the step's storage.
    fn reached(&self) -> Option<(&Reached, Option<&CheckpointStorage>)> {
        let (pass, index) = (self.pass.as_ref()?, self.boundary?);
        Some((pass.reached.get(index)?, pass.storage.as_ref()))
    }

    /// Rows the rings hold up to: the pass's end at a checkpoint inside it.
    fn written(&self) -> usize {
        self.reached().map_or(self.session.position(), |(r, _)| r.valid_end)
    }

    fn ring(&self) -> u32 {
        let core = self.core();
        core.ring_window + core.ubatch
    }

    fn logits_bytes(&self) -> usize {
        self.core().vocab_text * 4
    }

    fn rows(&self, part: u32, slot: usize) -> Option<DeviceSlice<'_, u8>> {
        let value = part == parts::VALUE;
        let buffer = if slot < VISITS {
            let table = self.session.table();
            if value { table.v(slot) } else { table.k(slot) }
        } else {
            let d = self.session.draft()?;
            let l = slot - VISITS;
            if value { d.v.get(l)? } else { d.k.get(l)? }
        };
        buffer.as_slice().cast::<u8>()
    }

    fn rows_mut(&mut self, part: u32, slot: usize) -> Option<DeviceSliceMut<'_, u8>> {
        let value = part == parts::VALUE;
        if slot < VISITS {
            let views = self.session.table_mut().slot_mut(slot);
            return if value { views.v } else { views.k }.cast::<u8>();
        }
        let d = self.session.draft_mut()?;
        let l = slot - VISITS;
        if value { d.v.get_mut(l)? } else { d.k.get_mut(l)? }.as_mut_slice().cast::<u8>()
    }

    /// Ends a step at its checkpoints: their storage goes back to the
    /// engine.
    fn end_pass(&mut self) {
        self.boundary = None;
        if let Some(storage) = self.pass.take().and_then(|pass| pass.storage) {
            lock(&self.core().engine).return_checkpoint_storage(storage);
        }
    }
}

impl EngineState for Inkling2State {
    fn position(&self) -> u32 {
        self.reached().map_or(self.session.position(), |(r, _)| r.position) as u32
    }

    fn frontier(&mut self) -> Result<FrontierRow<'_>> {
        let engine = Arc::clone(&self.core().engine);
        let logits = lock(&engine).logits(&mut self.session).map_err(engine_error)?;
        if logits.is_empty() {
            return Err(Error::runtime("Inkling 2 Mini token selection has no logits"));
        }
        Ok(FrontierRow { logits, head: &NO_HEAD })
    }

    fn has_paused_pass(&self) -> bool {
        self.paused.is_some() || self.session.paused()
    }

    fn invalidate(&mut self) {
        self.boundary = None;
        self.turn.pending = None;
        self.invalid = true;
    }

    fn needs_reset(&self) -> bool {
        self.invalid
    }

    /// Back to position zero: a step's checkpoint storage and a paused
    /// pass go back to the engine.
    fn reset(&mut self) -> Result<()> {
        self.end_pass();
        self.paused = None;
        self.restore = None;
        self.turn.pending = None;
        self.turn.block = Block::Idle;
        let engine = Arc::clone(&self.core().engine);
        lock(&engine).reset(&mut self.session).map_err(engine_error)?;
        self.invalid = false;
        Ok(())
    }

    /// At an in-pass checkpoint the histories, the Markov vector and the
    /// logits are the step's; the rows are the session's. Logits on the
    /// host, or of another size, are read by [`read_host`](Self::read_host).
    fn device(&self, part: u32, layer: u32) -> Option<DeviceSlice<'_, u8>> {
        let reached = self.reached();
        match part {
            parts::LOGITS => {
                if self.restore.is_some() || reached.is_some() {
                    return None;
                }
                match self.session.frontier_logits() {
                    FrontierLogits::Device(logits) => {
                        logits.cast::<u8>().filter(|bytes| bytes.len() == self.logits_bytes())
                    }
                    _ => None,
                }
            }
            parts::CONV => match reached {
                Some((r, storage)) => storage?.conv(r.slot?)?.cast::<u8>(),
                None => self.session.table().shared_histories()?.cast::<u8>(),
            },
            parts::DRAFT_F => {
                let kept = reached
                    .and_then(|(r, storage)| r.slot.zip(storage))
                    .and_then(|(slot, storage)| storage.draft_f(slot));
                match kept {
                    Some(f) => f.cast::<u8>(),
                    None => self.session.draft()?.f.as_slice().cast::<u8>(),
                }
            }
            parts::KEY | parts::VALUE => self.rows(part, layer as usize),
            _ => None,
        }
    }

    fn device_mut(&mut self, part: u32, layer: u32) -> Option<DeviceSliceMut<'_, u8>> {
        match part {
            parts::CONV => self.session.table_mut().shared_histories_mut()?.cast::<u8>(),
            parts::DRAFT_F => self.session.draft_mut()?.f.as_mut_slice().cast::<u8>(),
            parts::KEY | parts::VALUE => self.rows_mut(part, layer as usize),
            _ => None,
        }
    }

    /// The logits of a checkpoint inside the step, or of the frontier on the
    /// host; logits of another size, and none, read as zeros (`LogitsOut`).
    fn read_host(&self, part: u32, _layer: u32, offset: usize, out: &mut [u8]) -> bool {
        let total = self.logits_bytes();
        if part != parts::LOGITS || offset + out.len() > total {
            return false;
        }
        let host = match self.reached() {
            Some((r, _)) => Some(&r.logits[..]),
            None => match self.session.frontier_logits() {
                FrontierLogits::Host(logits) => Some(logits),
                _ => None,
            },
        };
        match host {
            Some(logits) if logits.len() * 4 == total => f32_bytes(logits, offset, out),
            _ => out.fill(0),
        }
        true
    }

    fn write_host(&mut self, part: u32, _layer: u32, offset: usize, bytes: &[u8]) -> bool {
        let Some(Some(logits)) = self.restore.as_mut().filter(|_| part == parts::LOGITS) else {
            return false;
        };
        match logits.get_mut(offset..offset + bytes.len()) {
            Some(piece) => {
                piece.copy_from_slice(bytes);
                true
            }
            None => false,
        }
    }

    /// A ring holds the rows from one ring before the rows written.
    fn holds_rows(&self, first: u32, end: u32) -> bool {
        let (written, ring) = (self.written(), self.ring() as usize);
        let oldest = written.saturating_sub(ring);
        first >= end || first as usize >= oldest
    }

    /// The 64-byte metadata (`StateMeta`): the frontier, its block, whether
    /// logits are valid, the ring and the drafter context's bounds.
    fn metadata(&self) -> Result<Vec<u8>> {
        let mut m = StateMeta { ring_rows: self.ring(), ..StateMeta::default() };
        let draft = match self.reached() {
            Some((r, storage)) => {
                m.position = r.position as u64;
                m.block = r.block as u32;
                m.logits_valid = 1;
                r.slot.zip(storage).and_then(|(slot, storage)| storage.draft(slot))
            }
            None => {
                m.position = self.session.position() as u64;
                m.block = self.turn.block as u32;
                m.logits_valid = u32::from(self.session.has_logits());
                self.session.draft_context()
            }
        };
        if self.core().draft_window > 0
            && let Some(d) = draft
        {
            m.draft_first = d.first as u64;
            m.draft_valid = d.valid as u64;
            m.draft_f_pos = d.f_pos.map_or(u64::MAX, |p| p as u64);
        }
        Ok(m.to_bytes().to_vec())
    }

    /// Releases what others share of the rows and backs `position` rows;
    /// the drafter context is dropped until the restore validates. A
    /// session that cannot back them refuses the checkpoint, at its
    /// validation as before.
    fn begin_restore(&mut self, position: u32, _counters: &[u32]) -> Result<()> {
        self.end_pass();
        self.paused = None;
        self.turn.pending = None;
        let engine = Arc::clone(&self.core().engine);
        if self.session.paused() {
            lock(&engine).release_pass(&mut self.session);
        }
        self.session.drop_draft_context();
        let prepared = self.session.prepare_restore(position as usize).is_ok();
        self.restore = Some(prepared.then(|| vec![0; self.logits_bytes()]));
        Ok(())
    }

    /// Checks the metadata against the frontier (`Validate`) and installs
    /// the logits, the drafter context and the block.
    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool {
        let Some(Some(logits)) = self.restore.take() else {
            return false;
        };
        let Ok(bytes) = <&[u8; META_BYTES]>::try_from(metadata) else {
            return false;
        };
        let meta = StateMeta::from_bytes(bytes);
        let block = crate::continuation::block_of(meta.block);
        if meta.version != StateMeta::VERSION
            || meta.position != u64::from(position)
            || meta.ring_rows != self.ring()
            || block.is_none()
            || meta.logits_valid > 1
            || (meta.logits_valid == 0 && position != 0)
        {
            return false;
        }
        let logits = (meta.logits_valid == 1)
            .then(|| logits.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect());
        self.session.set_frontier(position as usize, logits);
        if self.core().draft_window > 0 {
            self.session.draft_in(meta.draft_first, meta.draft_valid, meta.draft_f_pos);
        }
        self.turn.block = block.unwrap_or(Block::Idle);
        self.invalid = false;
        true
    }

    /// The selection a round kept belongs to the previous request.
    fn rebind(&mut self) {
        self.turn.pending = None;
    }

    fn allocated_bytes(&self) -> Option<usize> {
        Some(self.session.allocated_bytes())
    }

    fn state_account(&self) -> Option<Arc<StateAccount>> {
        self.session.account().cloned()
    }

    /// The header text the framing holds back (`HeldText`).
    fn held_text(&self, unadvanced: Option<Token>) -> Vec<u8> {
        self.core().held_text(self, unadvanced).unwrap_or_default()
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.cancelled = check;
    }
}

/// Inkling encodes a prompt's images inside the pass that reaches them: the
/// host sees no image spans.
impl ImagePrompt for Inkling2PromptContext {
    fn images(&self) -> &[ImageSpan] {
        &[]
    }
}

/// The image input of an engine loaded with `--mmproj`: the prompt context
/// carries the images, which the passes encode.
pub struct Inkling2Images;

impl ImageInput for Inkling2Images {
    type Prompt = Inkling2PromptContext;
    type Job = Infallible;
    type Embedding = Infallible;

    fn begin_encode(
        &self,
        _prompt: &Inkling2PromptContext,
        _image: usize,
        _yields: bool,
    ) -> Result<Encode<Infallible, Infallible>> {
        Err(Error::logic("Inkling 2 Mini encodes images inside its passes"))
    }

    fn resume_encode(&self, job: Infallible) -> Result<Encode<Infallible, Infallible>> {
        match job {}
    }
}

impl Tokenizer for Inkling2Runner {
    fn vocab_size(&self) -> usize {
        self.tok.vocab_size()
    }

    fn token_bytes(&self, token: Token) -> &[u8] {
        self.tok.token_bytes(token)
    }

    fn is_stop(&self, token: Token) -> bool {
        self.tok.is_stop(token)
    }

    fn encode(&self, text: &str) -> Vec<Token> {
        self.tok.encode(text.as_bytes(), true)
    }
}

impl PromptFormat<Inkling2PromptContext> for Inkling2Runner {
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ga::budget_tags()
    }

    /// The streamed text carries the open framing and one <|end_message|>
    /// closing the block (`ReasoningDelimiters`).
    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup {
            start: ga::REASONING_DELIMITERS.0,
            end: ga::REASONING_DELIMITERS.1,
            model_opens: true,
        }
    }

    /// A turn is a list of blocks: the model can think again after an
    /// answer block, and the later thought joins the reasoning.
    fn reasoning_repeats(&self) -> bool {
        true
    }

    /// No effort level turns thinking off (level 0 is the minimum, per the
    /// model card): the model may still open a thought.
    fn reasoning_room_when_off(&self) -> bool {
        true
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        let rendered = ga::render_and_tokenize(&self.tok, request, None).map_err(Error::invalid)?;
        Ok(Some(rendered.ids))
    }

    /// The chat template's text for /apply-template, control tokens spelled
    /// out.
    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        ga::render_prompt(request).map(Some).map_err(Error::invalid)
    }

    /// The prompt and what the request tells the runner: whether a call is
    /// required or a single one allowed, the declared names' tokens, the
    /// images at their placeholders. The cache snapshots the prompt before
    /// the assistant framing.
    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<Inkling2PromptContext>>> {
        // Images: decode them all first (the row count of each sets how
        // many placeholders the template writes), in the order the template
        // renders them.
        let mut images = match &self.vision {
            Some(vision) => vision.decode_images(request)?,
            None => {
                refuse_images(request)?;
                Vec::new()
            }
        };
        let rendered = ga::render_and_tokenize(&self.tok, request, Some(&image_counts(&images)))
            .map_err(Error::invalid)?;
        let tokens = rendered.ids;
        let framing = ga::generation_framing_tokens(request);
        let prefix =
            if framing != 0 && tokens.len() > framing { tokens.len() - framing } else { 0 };
        let tools = !request.tools.is_empty() && request.tool_choice != ToolChoice::None;
        let mut context = Inkling2PromptContext {
            tokens: if self.max_draft > 0 {
                tokens.iter().map(|&t| t as i32).collect()
            } else {
                Vec::new()
            },
            call_required: ga::call_required(request),
            // The grammar's rule: parallel calls only without a response
            // format.
            single_call: tools
                && (!request.parallel_tool_calls || request.response_format.is_some()),
            ..Inkling2PromptContext::default()
        };
        if tools {
            for tool in &request.tools {
                let mut ids = Vec::new();
                self.tok.encode_ordinary(tool.name.as_bytes(), &mut ids);
                context.call_names.push(ids);
            }
            context.header_names = request.response_format.is_none();
        }
        if let Some(vision) = self.vision.as_ref().filter(|_| !images.is_empty()) {
            place_images(&mut images, &rendered.image_positions)?;
            for e in &mut images {
                e.placeholder = tokens[e.first];
            }
            // The tokens (placeholders) are a separate key, so a prefix
            // reuses state only when its images are the same pixels at the
            // same positions.
            context.images = images;
            context.vision_identity = vision.identity().to_owned();
            context.identify_images();
        }
        Ok(Some(TextPreparedPrompt {
            tokens,
            context: Some(Arc::new(context)),
            cache_prefix_tokens: prefix,
            shared_prefix_tokens: 0,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        Ok(self.prepare_prompt(request)?.map(|prompt| prompt.tokens.len()))
    }

    /// The prompt ends with the assistant header and the model chooses the
    /// block: a thought, an answer or a call. No effort level turns thinking
    /// off, so reasoning "off" only lowers the effort.
    fn initial_output_state(&self, _request: &ChatRequest) -> InitialOutputState {
        InitialOutputState::Auto
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Inkling2
    }

    /// Grammars see the tokens' own bytes: the prompt already wrote the
    /// thought's header, so the model opens it with <|content_thinking|>
    /// alone, and closes it with the answer block's framing, which the
    /// streamed text drops (`ReasoningGrammarMarkers`).
    fn reasoning_grammar_markers(&self, _request: &ChatRequest) -> Option<ReasoningMarkup> {
        Some(ReasoningMarkup {
            start: ga::REASONING_GRAMMAR_MARKERS.0,
            end: ga::REASONING_GRAMMAR_MARKERS.1,
            model_opens: true,
        })
    }
}

/// The engine: the runner's model, framing and drafting behind the host's
/// runner.
pub struct Inkling2Engine {
    runner: Arc<Inkling2Runner>,
    images: Option<Inkling2Images>,
    info: EngineInfo,
    inventory: Inventory,
    /// What an in-pass checkpoint takes of the step's storage
    /// (`PrefillCheckpointBytes`).
    boundary_bytes: usize,
    /// The registered adapters' device factors (`factors_`).
    factors: ResidentLoraFactors,
}

impl Inkling2Engine {
    /// The engine over a loaded runner (`CreateInkling2TextRunner`).
    pub fn new(runner: Inkling2Runner) -> Result<Self> {
        let (layout, boundary_bytes) = {
            let engine = lock(&runner.engine);
            let layout = StateLayout::new(
                engine.config(),
                engine.ring_rows(),
                DraftShape::of(engine.drafter()),
            )
            .map_err(Error::invalid)?;
            (layout, engine.prefill_checkpoint_scratch_bytes())
        };
        let inventory = inventory(&layout, runner.max_context);
        let stride = (PASS_STRIDE.min(runner.ubatch)) as usize;
        let info = EngineInfo {
            model_id: MODEL_ID.into(),
            state_abi: STATE_ABI.into(),
            max_context: runner.max_context,
            logit_width: runner.vocab_text,
            step_tokens: SHARED_PASS_TOKENS,
            pass_tokens: runner.ubatch as usize,
            // A step is one pass (`NextPass`): strides, and a remainder of up
            // to a ubatch at once. The cache plans checkpoints at their ends.
            chunk_rows: stride,
            tail_rows: runner.ubatch as usize - stride,
            max_layer_groups: MAX_LAYER_GROUPS,
            max_batch: MAX_DECODE_BATCH,
            // The streamed pieces are the text (`piece`).
            incremental_text_is_exact: true,
            lookahead_rows: 0,
            in_pass_checkpoints: InPassCheckpoints::Views { max: MAX_PASS_CHECKPOINTS },
            whole_images: false,
            // The cycle keeps its next selection unevaluated until the next
            // round: Gufo's runner needs no final advance.
            pending_tokens: true,
            decode_in_rounds: true,
            retains_cancelled_prefill: false,
            prefill_rollback: false,
            prefill_alignment: 1,
            max_yield_decode_width: 0,
            preview_first_token: true,
            snapshots_in_device_heap: false,
            ram_cache_warm_bytes: None,
            ram_cache_short_grow_ahead_bytes: None,
            transfers_per_session: true,
            calls_end_settled: false,
        };
        Ok(Self {
            images: runner.vision.is_some().then_some(Inkling2Images),
            runner: Arc::new(runner),
            info,
            inventory,
            boundary_bytes,
            factors: ResidentLoraFactors::new(),
        })
    }

    pub fn runner(&self) -> &Inkling2Runner {
        &self.runner
    }

    /// The tokens and counts of a runner step as a round: a stop token
    /// ends it, the end of the context ends it without one.
    fn round(&self, state: &mut Inkling2State, step: TextDecodeStep) -> Round {
        let mut round = Round {
            verified: step.draft_rounds as u32,
            drafted: step.draft_tokens as u32,
            accepted: step.draft_accepted_tokens as u32,
            lookup: step.lookup_tokens as u32,
            lookup_accepted: step.lookup_accepted_tokens as u32,
            ..Round::default()
        };
        let mut logprobs: Vec<TokenLogprobs> = Vec::new();
        for selection in step.selections {
            round.tokens.push(selection.token);
            round.pieces.push(selection.piece);
            logprobs.extend(selection.logprobs);
        }
        let stopped = state.turn.stopped.take();
        if step.stop
            && let Some(token) =
                stopped.filter(|&t| state.turn.stop_at_eos && self.runner.is_stop(t))
        {
            round.tokens.push(token);
            round.pieces.push(Vec::new());
            logprobs.extend(step.terminal_logprobs);
        }
        if logprobs.len() == round.tokens.len() {
            round.logprobs = logprobs;
        }
        round
    }

    /// One token of each lane, without proposals, for weights that do not
    /// verify several rows (`DecodeStep` without a drafter).
    fn plain_rounds(&self, lanes: &mut [RoundLane<'_, Inkling2State>]) -> Vec<Result<Round>> {
        let runner = &*self.runner;
        let mut rounds: Vec<Option<Result<Round>>> = (0..lanes.len()).map(|_| None).collect();
        let mut advanced = Vec::new();
        for (i, lane) in lanes.iter_mut().enumerate() {
            match runner.select_next(lane.state, lane.sampler) {
                Ok(selection) if selection.stop => {
                    lane.state.turn.stopped = Some(selection.token);
                    let step = TextDecodeStep {
                        stop: true,
                        terminal_logprobs: selection.logprobs,
                        ..TextDecodeStep::default()
                    };
                    rounds[i] = Some(Ok(self.round(lane.state, step)));
                }
                Ok(selection) => advanced.push((i, selection)),
                Err(error) => rounds[i] = Some(Err(error)),
            }
        }
        let results = {
            let mut advances: Vec<TextRunnerAdvance<'_, Inkling2State>> = Vec::new();
            let mut next = advanced.iter().peekable();
            for (i, lane) in lanes.iter_mut().enumerate() {
                if let Some((index, selection)) = next.peek()
                    && *index == i
                {
                    advances.push(TextRunnerAdvance {
                        state: &mut *lane.state,
                        token: selection.token,
                    });
                    next.next();
                }
            }
            match advances.len() {
                0 => Vec::new(),
                1 => {
                    let advance = &mut advances[0];
                    vec![runner.advance(advance.state, advance.token)]
                }
                _ => runner
                    .advance_batch(&mut advances)
                    .unwrap_or_else(|error| advances.iter().map(|_| Err(error.clone())).collect()),
            }
        };
        for ((i, selection), result) in advanced.into_iter().zip(results) {
            rounds[i] = Some(result.map(|()| {
                let step =
                    TextDecodeStep { selections: vec![selection], ..TextDecodeStep::default() };
                self.round(lanes[i].state, step)
            }));
        }
        rounds
            .into_iter()
            .map(|round| round.unwrap_or_else(|| Err(Error::logic("Inkling 2 Mini lost a round"))))
            .collect()
    }
}

/// The host's runner over Inkling 2 Mini.
pub type Inkling2HostRunner = gufo_engine_runner::EngineRunner<Inkling2Engine>;

/// Loads the model and its engine under the host's runner
/// (`CreateInkling2TextRunner`).
pub fn new(options: &super::RunnerOptions) -> Result<Inkling2HostRunner> {
    let engine = Inkling2Engine::new(Inkling2Runner::load(options)?)?;
    Ok(gufo_engine_runner::EngineRunner::new(engine))
}

/// The step of a runner prefill as a pass's progress.
fn pass_progress(progress: Result<TextPrefillProgress>) -> Result<PassProgress> {
    Ok(match progress? {
        TextPrefillProgress::Paused => PassProgress::Paused,
        TextPrefillProgress::Boundary(index) => PassProgress::Boundary(index),
        TextPrefillProgress::Done(_) => PassProgress::Done,
        TextPrefillProgress::Interrupted => {
            return Err(Error::logic("Inkling 2 Mini prefill was interrupted"));
        }
    })
}

impl Engine for Inkling2Engine {
    type State = Inkling2State;
    type Images = Inkling2Images;

    // `IsValid` is `!restoring && !failed` and never asks the session
    // (inkling2/cache_adapter.hpp).
    const GUARD_READS_AFTER_FAILURE: bool = true;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// One session: its device K/V (8 global slots x context rows, the
    /// demand-mapped part, and 40 rings) and convolution histories. With
    /// `--mmproj` the encoder's weights, its workspace for a 4096-token
    /// image and the image cache's rows.
    fn resources(&self) -> EngineResources {
        let runner = &*self.runner;
        let vision = runner.vision.as_ref();
        EngineResources {
            resident_bytes: runner.weight_bytes
                + self.factors.bytes()
                + vision.map_or(0, |v| v.encoder().weight_bytes() + v.encoder().workspace_bytes()),
            state_bytes: runner.session_bytes,
            scratch_bytes: Some(vision.map_or(0, |v| v.scratch_bytes())),
            demand_mapped_bytes: Some(runner.demand_mapped_bytes),
            deferred_scratch_bytes: 0,
        }
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &*self.runner
    }

    fn prompt_format(&self) -> &dyn PromptFormat<Inkling2PromptContext> {
        &*self.runner
    }

    fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    fn cache_identity(&self) -> Vec<u8> {
        self.runner.identity.clone()
    }

    fn new_state(&self) -> Result<Inkling2State> {
        let session = lock(&self.runner.engine).new_session().map_err(engine_error)?;
        Ok(Inkling2State::new(session, Arc::clone(&self.runner)))
    }

    /// The request's tools, call requirement, images and copy history
    /// (`SetPromptContext`).
    fn set_prompt(
        &self,
        state: &mut Inkling2State,
        prompt: Option<&Arc<Inkling2PromptContext>>,
    ) -> Result<()> {
        self.runner.set_prompt_context(state, prompt);
        Ok(())
    }

    /// One prefill step (`PrefillThrough`): its in-pass checkpoints read as
    /// views after the whole pass.
    fn begin_pass(
        &self,
        state: &mut Inkling2State,
        input: PassInput<'_, Infallible>,
        layer_groups: usize,
    ) -> Result<PassProgress> {
        let boundaries: Vec<usize> = input.boundaries.iter().map(|&b| b as usize).collect();
        let offset = state.session.position();
        if input.prompt.get(offset..offset + input.tokens.len()) != Some(input.tokens) {
            return Err(Error::logic("Inkling 2 Mini pass tokens are not the prompt's"));
        }
        let pass = TextPrefillPass {
            prompt: input.prompt,
            offset,
            max_input_tokens: input.tokens.len(),
            boundaries: &boundaries,
            layer_groups,
            ..TextPrefillPass::default()
        };
        pass_progress(self.runner.start_prefill(state, pass))
    }

    fn resume_pass(&self, state: &mut Inkling2State) -> Result<PassProgress> {
        pass_progress(self.runner.resume_prefill(state))
    }

    /// A step is one pass of the engine (`NextPass`): a remainder of up to
    /// a ubatch at once, else a stride.
    fn step_end(
        &self,
        _state: &Inkling2State,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> usize {
        let remaining = prompt.len().saturating_sub(offset);
        offset + budget.min(remaining).min(next_pass(remaining, self.runner.ubatch))
    }

    /// `CanCaptureInPass`; a checkpoint takes the step's storage for its
    /// histories, Markov vector and drafter context
    /// (`PrefillCheckpointBytes`).
    fn boundary_bytes(
        &self,
        _state: &Inkling2State,
        offset: u32,
        end: u32,
        boundary: u32,
    ) -> Option<usize> {
        let runner = &*self.runner;
        let accepted = end > offset
            && can_capture_in_pass(
                offset as usize,
                (end - offset) as usize,
                boundary as usize,
                runner.ubatch,
                runner.ring_window,
            );
        accepted.then_some(self.boundary_bytes)
    }

    /// Tokens the host selected; the rounds select every token of a
    /// request, so only the conformance checks advance this way.
    fn decode(&self, lanes: &mut [DecodeLane<'_, Inkling2State>]) -> Vec<Result<()>> {
        let runner = &*self.runner;
        if let [lane] = lanes {
            return vec![runner.advance(lane.state, lane.token)];
        }
        let mut advances: Vec<TextRunnerAdvance<'_, Inkling2State>> = lanes
            .iter_mut()
            .map(|lane| TextRunnerAdvance { state: &mut *lane.state, token: lane.token })
            .collect();
        runner
            .advance_batch(&mut advances)
            .unwrap_or_else(|error| advances.iter().map(|_| Err(error.clone())).collect())
    }

    fn speculation(&self) -> Option<&dyn Speculation<Inkling2State>> {
        Some(self)
    }

    fn images(&self) -> Option<&Inkling2Images> {
        self.images.as_ref()
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        f(lock(&self.runner.engine).stream())
    }

    fn try_with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> Option<T> {
        match self.runner.engine.try_lock() {
            Ok(engine) => Some(f(engine.stream())),
            Err(TryLockError::Poisoned(poisoned)) => {
                Some(f(PoisonError::into_inner(poisoned).stream()))
            }
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn idle(&self) {
        self.runner.idle();
    }

    fn poll_device(&self) -> text::DeviceStatus {
        self.runner.poll_device()
    }

    fn text_lora(&self) -> Option<&dyn EngineLora<Inkling2State>> {
        Some(self)
    }
}

/// LoRA adapters and control vectors on the target (`TextLoraCapability`
/// of `Inkling2Runner`, Gufo #1537, #1978): one registration at a time,
/// under the engine's lock, so each upload's memory check sees the factors
/// uploaded before it; their bytes count as resident weights.
impl EngineLora<Inkling2State> for Inkling2Engine {
    fn register(&self, path: &str) -> Result<TextLoraRegistration> {
        self.factors.track(|| lock(&self.runner.engine).register_lora(path))
    }

    fn register_steering(&self, path: &str, kind: TextAdapterKind) -> Result<TextLoraRegistration> {
        self.factors.track(|| lock(&self.runner.engine).register_steering(path, kind))
    }

    fn install(
        &self,
        state: &mut Inkling2State,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> Result<bool> {
        lock(&self.runner.engine).install_lora(&mut state.session, selection)
    }

    fn reset_refusal(&self) -> String {
        "inkling2: cannot reset changed selection".into()
    }
}

/// Every decode is a round of the runner's cycle: the anchor (the kept
/// selection, or one from the frontier) is emitted, proposals (drafter or
/// copies) are verified with it, the request's own selections keep them,
/// and the next selection is kept. Requests decoding together share one
/// verification.
impl Speculation<Inkling2State> for Inkling2Engine {
    /// A cycle emits its anchor and at most the rows a wide copy verifies.
    fn max_tokens(&self) -> u32 {
        if self.runner.batch_capable { MAX_VERIFY_ROWS as u32 } else { 1 }
    }

    fn round_rows(&self) -> usize {
        MAX_VERIFY_ROWS
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::Shared
    }

    fn rounds(&self, lanes: &mut [RoundLane<'_, Inkling2State>]) -> Vec<Result<Round>> {
        for lane in lanes.iter_mut() {
            lane.state.turn.stop_at_eos = lane.stop_at_eos;
            lane.state.turn.stopped = None;
        }
        let runner = &*self.runner;
        if !runner.batch_capable {
            return self.plain_rounds(lanes);
        }
        if let [lane] = lanes {
            let step = runner.decode_step(lane.state, lane.budget as usize, lane.sampler);
            return vec![step.map(|step| self.round(lane.state, step))];
        }
        let steps = {
            let mut decodes: Vec<TextRunnerDecode<'_, Inkling2State, SamplerState>> = lanes
                .iter_mut()
                .map(|lane| TextRunnerDecode {
                    state: &mut *lane.state,
                    max_tokens: lane.budget as usize,
                    sampler: &mut *lane.sampler,
                })
                .collect();
            match runner.decode_batch(&mut decodes) {
                Ok(steps) => steps,
                Err(error) => decodes.iter().map(|_| Err(error.clone())).collect(),
            }
        };
        steps
            .into_iter()
            .zip(lanes.iter_mut())
            .map(|(step, lane)| step.map(|step| self.round(lane.state, step)))
            .collect()
    }

    /// The kept selection, or one from the frontier, not committed
    /// (`SelectNext` as a preview).
    fn preview(&self, lane: &mut RoundLane<'_, Inkling2State>) -> Result<Option<Round>> {
        lane.state.turn.stop_at_eos = lane.stop_at_eos;
        let selection = self.runner.select_next(lane.state, lane.sampler)?;
        // The round takes the same selection again.
        let stop = selection.stop;
        let step = if stop {
            lane.state.turn.stopped = Some(selection.token);
            TextDecodeStep {
                stop: true,
                terminal_logprobs: selection.logprobs,
                ..TextDecodeStep::default()
            }
        } else {
            TextDecodeStep { selections: vec![selection], ..TextDecodeStep::default() }
        };
        Ok(Some(self.round(lane.state, step)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_read_as_little_endian_bytes_from_any_offset() {
        let values = [1.0f32, -2.5, 3.25];
        let all: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        for offset in 0..12 {
            for len in 0..=12 - offset {
                let mut out = vec![0xAA; len];
                f32_bytes(&values, offset, &mut out);
                assert_eq!(out, all[offset..offset + len]);
            }
        }
    }
}
