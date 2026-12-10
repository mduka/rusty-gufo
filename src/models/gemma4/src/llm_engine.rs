//! Gemma 4 as an LLM engine: one engine session per state, prefill syncs
//! with lookahead and in-pass boundaries, MTP cycles (the drafter, prompt
//! lookup and siblings) over every drafting session in one verification
//! forward, and the vision sidecar. The host runs everything around them
//! (`gufo-engine-runner`).
//!
//! The inventory is the extension's (`continuation_adapter.cpp`): the
//! tokens and every global layer's K and V rows as append rows (256 rows per
//! chunk), every sliding layer's K and V rows as window rows (64 rows per
//! chunk; a continuation reads the last `sliding_window - 1`, which the
//! session's ring holds), and as private state the frontier logits, the
//! frontier hidden state (the MTP drafter's input) and the image records.
//! The drafter reads the target's cache, so speculative decoding adds no
//! components. Component order, sizes, byte layouts and the identity are the
//! extension's, so Rust and C++ share a disk cache directory. A slot's
//! device copies gather into launches of the extension's `CopyRuns` kernel.

use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

use gufo_cache::{ComponentKind, Rows, first_chunk_row};
use gufo_core::text::{self, Error, Result, Token};
use gufo_ext_llm::{
    Concurrency, DecodeLane, Encode, Engine, EngineInfo, EngineResources, EngineState, FrontierRow,
    ImageInput, InPassCheckpoints, Inventory, NO_HEAD, PassImage, PassInput, PassProgress,
    PromptFormat, Round, RoundLane, Speculation, Tokenizer,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, DeviceSlice, DeviceSliceMut, DeviceTensor, Stream};

use crate::continuation::{self, parts};
use crate::engine::{
    BatchDecode, DecodeResult, ImageSpan, LOOKAHEAD_ROWS, Model, Session, SpeculativeStats,
};
use crate::executor::SPLIT_ROWS;
use crate::runner::{Gemma4Prompt, ImageContext, STATE_ABI};
use crate::snapshot::Held;
use crate::tokenizer::TokenId;
use crate::vision_encoder::VisionEncoder;

/// Most sessions one decode forward serves.
pub const MAX_BATCH: usize = 8;

fn runtime(message: impl Into<String>) -> Error {
    Error::runtime(message.into())
}

/// The host checked every token against the vocabulary.
fn engine_tokens(tokens: &[Token]) -> Vec<TokenId> {
    tokens.iter().map(|&t| t as TokenId).collect()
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

/// Leaves the session empty, as a fresh branch: no tokens, no rows the ring
/// is known to hold, no snapshot blocks it still holds.
fn forget_session(session: &mut Session) {
    session.reset();
    *session.held.lock().unwrap_or_else(PoisonError::into_inner) = Held::default();
    session.cache.written_from.store(0, Ordering::Relaxed);
    session.cache.written_to.store(u32::MAX, Ordering::Relaxed);
    session.cache.forget_ring_writes();
}

/// One request's session, and the rest of a prefill step paused at its
/// in-pass boundary: the session stands at the boundary with the rest
/// evaluated as its lookahead.
pub struct Gemma4Session {
    session: Session,
    in_pass: Option<Vec<TokenId>>,
    /// Rows of the window components' first chunk at a frontier
    /// (`first_chunk_row`), for the ring a restore loaded.
    window: Option<gufo_cache::ComponentDescriptor>,
}

impl Gemma4Session {
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The session, for driving the engine directly (tests).
    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// Syncs the session to its tokens and `tokens` with the images among
    /// them (`Sync`); `lookahead` rides in the last forward.
    fn sync(
        &mut self,
        tokens: &[Token],
        images: &[PassImage<'_, ImageRows>],
        lookahead: &[TokenId],
    ) -> Result<()> {
        let session = &mut self.session;
        let mut prompt = Vec::with_capacity(session.tokens().len() + tokens.len());
        prompt.extend_from_slice(session.tokens());
        prompt.extend(tokens.iter().map(|&t| t as TokenId));
        let known = session.images().len();
        let mut spans = session.images().to_vec();
        spans.extend(images.iter().map(|image| ImageSpan {
            offset: image.span.offset,
            rows: image.span.rows,
            identity: image.embedding.identity,
        }));
        let embed = |index: usize| -> std::result::Result<Arc<DeviceTensor<f32>>, String> {
            index
                .checked_sub(known)
                .and_then(|i| images.get(i))
                .map(|image| Arc::clone(&image.embedding.rows))
                .ok_or_else(|| "Gemma 4 image was not encoded".into())
        };
        session
            .sync_with(&prompt, &spans, &embed, lookahead, &[])
            .map_err(|error| runtime(format!("Gemma 4 prefill failed: {error}")))
    }
}

impl EngineState for Gemma4Session {
    fn position(&self) -> u32 {
        self.session.position()
    }

    fn frontier(&mut self) -> Result<FrontierRow<'_>> {
        let logits = self
            .session
            .logits()
            .map_err(|e| runtime(format!("Gemma 4 token selection failed: {e}")))?;
        if logits.is_empty() {
            return Err(runtime("Gemma 4 token selection has no logits"));
        }
        Ok(FrontierRow { logits, head: &NO_HEAD })
    }

    fn has_pending_token(&self) -> bool {
        self.session.has_pending_token()
    }

    fn has_paused_pass(&self) -> bool {
        false
    }

    /// The rows stay as they are until the reset: a transfer may still read
    /// them.
    fn invalidate(&mut self) {
        self.in_pass = None;
        self.session.valid = false;
    }

    /// An empty session is a valid cold slot.
    fn needs_reset(&self) -> bool {
        self.session.position() != 0 && !self.session.is_valid()
    }

    fn reset(&mut self) -> Result<()> {
        forget_session(&mut self.session);
        self.in_pass = None;
        Ok(())
    }

    fn device(&self, part: u32, layer: u32) -> Option<DeviceSlice<'_, u8>> {
        let cache = &self.session.cache;
        match part {
            parts::KEY => cache.k.get(layer as usize)?.as_slice().cast::<u8>(),
            parts::VALUE => cache.v.get(layer as usize)?.as_slice().cast::<u8>(),
            parts::HIDDEN => cache.hidden.as_slice().cast::<u8>(),
            // Decoding keeps the frontier logits on the device; prefill and
            // restores on the host.
            parts::LOGITS if self.session.logits_on_device => cache.logits.as_slice().cast::<u8>(),
            _ => None,
        }
    }

    fn device_mut(&mut self, part: u32, layer: u32) -> Option<DeviceSliceMut<'_, u8>> {
        let cache = &mut self.session.cache;
        match part {
            parts::KEY => cache.k.get_mut(layer as usize)?.as_mut_slice().cast::<u8>(),
            parts::VALUE => cache.v.get_mut(layer as usize)?.as_mut_slice().cast::<u8>(),
            parts::HIDDEN => cache.hidden.as_mut_slice().cast::<u8>(),
            _ => None,
        }
    }

    fn read_host(&self, part: u32, _layer: u32, offset: usize, out: &mut [u8]) -> bool {
        let session = &self.session;
        match part {
            parts::TOKENS => {
                let first = offset / 4;
                let Some(tokens) = session.tokens.get(first..first + out.len() / 4) else {
                    return false;
                };
                for (word, token) in out.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
                    *word = token.to_le_bytes();
                }
                offset.is_multiple_of(4) && out.len().is_multiple_of(4)
            }
            parts::LOGITS if !session.logits_on_device => {
                if offset + out.len() > session.logits.len() * 4 {
                    return false;
                }
                load_f32_bytes(&session.logits, offset, out);
                true
            }
            _ => false,
        }
    }

    fn write_host(&mut self, part: u32, _layer: u32, offset: usize, bytes: &[u8]) -> bool {
        let session = &mut self.session;
        match part {
            parts::TOKENS => {
                let first = offset / 4;
                let Some(tokens) = session.tokens.get_mut(first..first + bytes.len() / 4) else {
                    return false;
                };
                for (token, word) in tokens.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *token = TokenId::from_le_bytes(*word);
                }
                offset.is_multiple_of(4) && bytes.len().is_multiple_of(4)
            }
            // Straight from the cache's pages into the logits.
            parts::LOGITS => {
                if offset + bytes.len() > session.logits.len() * 4 {
                    return false;
                }
                store_f32_bytes(&mut session.logits, offset, bytes);
                true
            }
            _ => false,
        }
    }

    /// Rows past the frontier (lookahead, drafts) may already be written,
    /// each evicting the ring slot's earlier position.
    fn holds_rows(&self, first: u32, end: u32) -> bool {
        let ring = &self.session.cache.ring_positions;
        let slots = ring.len() as u32;
        slots != 0 && (first..end).all(|p| ring[(p % slots) as usize] == p)
    }

    /// A session with more image records than a checkpoint holds is not
    /// captured: a restore that dropped records would prefill again from the
    /// first image it lacks.
    fn metadata(&self) -> Result<Vec<u8>> {
        continuation::encode_metadata(self.session.position(), self.session.images())
            .map_err(|e| Error::invalid(e.to_string()))
    }

    /// The session is emptied and sized for `position` tokens once the
    /// model's stream finished its work.
    fn begin_restore(&mut self, position: u32, _counters: &[u32]) -> Result<()> {
        let _ = self.session.model.exec().stream().synchronize();
        self.in_pass = None;
        let vocab = self.session.model.vocab_size() as usize;
        let session = &mut self.session;
        forget_session(session);
        session.tokens.resize(position as usize, 0);
        session.logits.resize(vocab, 0.0);
        Ok(())
    }

    /// The image records name the restored images; the ring holds the
    /// window rows the restore loaded.
    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool {
        let n = Rows::from(position);
        let Some(images) = continuation::decode_metadata(metadata, n) else {
            return false;
        };
        let session = &mut self.session;
        if let Some(window) = &self.window {
            let ring = &mut session.cache.ring_positions;
            let slots = ring.len() as Rows;
            if slots != 0 {
                for p in first_chunk_row(window, n)..n {
                    ring[(p % slots) as usize] = p as u32;
                }
            }
        }
        session.images = images;
        session.logits_on_device = false;
        session.stats = SpeculativeStats::default();
        session.valid = true;
        true
    }

    /// A fully reused prompt decodes without a sync; it still starts a
    /// request.
    fn begin_request(&mut self, _prefix: &[Token]) {
        self.session.begin_request();
    }

    fn allocated_bytes(&self) -> Option<usize> {
        Some(self.session.allocated_bytes())
    }
}

/// The rows of an encoded image and its identity, which its checkpoint
/// record names.
pub struct ImageRows {
    rows: Arc<DeviceTensor<f32>>,
    identity: [u8; 32],
}

/// The vision sidecar as the engine's image input.
pub struct Gemma4Images {
    encoder: Arc<VisionEncoder>,
}

impl ImageInput for Gemma4Images {
    type Prompt = ImageContext;
    type Job = Infallible;
    type Embedding = ImageRows;

    /// The sidecar encodes an image in one call.
    fn begin_encode(
        &self,
        prompt: &ImageContext,
        image: usize,
        _yields: bool,
    ) -> Result<Encode<Infallible, ImageRows>> {
        let image = prompt
            .prompt()
            .images
            .get(image)
            .ok_or_else(|| runtime("Gemma 4 prefill failed: image index outside the prompt"))?;
        let rows = self
            .encoder
            .encode(&image.pixels)
            .map_err(|e| runtime(format!("Gemma 4 prefill failed: {e}")))?;
        Ok(Encode::Done(Arc::new(ImageRows { rows, identity: image.prefix_identity })))
    }

    fn resume_encode(&self, job: Infallible) -> Result<Encode<Infallible, ImageRows>> {
        match job {}
    }
}

/// The tokenizer's pieces, as the chat template's render and the text
/// pieces of selections spell them: special tokens parsed, no BOS.
pub struct Gemma4Tokenizer {
    model: Arc<Model>,
    bytes: Vec<u8>,
    /// Where each token's piece ends in `bytes`.
    ends: Vec<u32>,
}

impl Gemma4Tokenizer {
    fn new(model: Arc<Model>) -> Self {
        let vocab = model.vocab_size();
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(vocab as usize);
        for token in 0..vocab {
            bytes.extend_from_slice(&model.token_text(token as TokenId));
            ends.push(bytes.len() as u32);
        }
        Self { model, bytes, ends }
    }
}

impl Tokenizer for Gemma4Tokenizer {
    fn vocab_size(&self) -> usize {
        self.ends.len()
    }

    fn token_bytes(&self, token: Token) -> &[u8] {
        let i = token as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.bytes[start..self.ends[i] as usize]
    }

    fn is_stop(&self, token: Token) -> bool {
        TokenId::try_from(token).is_ok_and(|t| self.model.is_stop_token(t))
    }

    fn encode(&self, text: &str) -> Vec<Token> {
        self.model.tokenize(text).into_iter().map(|t| t as Token).collect()
    }
}

/// The engine: the target with its MTP drafter, the vision sidecar, the
/// tokenizer and the prompt format.
pub struct Gemma4Engine {
    model: Arc<Model>,
    images: Option<Gemma4Images>,
    tokenizer: Gemma4Tokenizer,
    prompt: Gemma4Prompt,
    info: EngineInfo,
    inventory: Inventory,
    max_context: u32,
    /// The component cache's identity before the inventory's layout: the
    /// artifacts' compatibility identity, or this process's.
    component_identity: Vec<u8>,
    device_probe: DeviceProbe,
}

impl Gemma4Engine {
    /// One token of each lane (`Evaluate`, `EvaluateBatch`).
    fn decode_all(&self, lanes: &mut [DecodeLane<'_, Gemma4Session>]) -> Result<()> {
        if let [lane] = lanes {
            return lane
                .state
                .session
                .evaluate(lane.token as TokenId)
                .map_err(|e| runtime(format!("Gemma 4 decode failed: {e}")));
        }
        let tokens: Vec<TokenId> = lanes.iter().map(|lane| lane.token as TokenId).collect();
        let mut sessions: Vec<&mut Session> =
            lanes.iter_mut().map(|lane| &mut lane.state.session).collect();
        Session::evaluate_batch(&mut sessions, &tokens)
            .map_err(|e| runtime(format!("Gemma 4 batched decode failed: {e}")))
    }

    /// An engine over a loaded model and its vision sidecar, with the
    /// component cache's identity before the layout.
    pub fn new(
        model: Arc<Model>,
        max_context: u32,
        vision: Option<Arc<VisionEncoder>>,
        image_tokens: u32,
        component_identity: Vec<u8>,
    ) -> Result<Self> {
        if max_context == 0 || max_context > model.max_context() {
            return Err(Error::invalid("invalid Gemma 4 adapter configuration"));
        }
        let prompt =
            Gemma4Prompt::new(Arc::clone(&model), vision.clone(), image_tokens, max_context);
        let inventory = continuation::inventory(&model, max_context);
        let info = EngineInfo {
            model_id: model.model_name(),
            state_abi: STATE_ABI.into(),
            max_context,
            logit_width: model.vocab_size() as usize,
            // Beside decoders, prompts keep the 512-token steps Gufo gave
            // runners without a profile; a step syncs whole, in forwards of
            // the prefill chunk.
            step_tokens: (max_context as usize).min(512),
            pass_tokens: usize::MAX,
            chunk_rows: model.options.prefill_chunk as usize,
            // A remainder of `SPLIT_ROWS` rows or fewer joins the chunk
            // before it (`Session::extend`).
            tail_rows: SPLIT_ROWS as usize,
            max_layer_groups: 1,
            max_batch: MAX_BATCH,
            incremental_text_is_exact: true,
            lookahead_rows: LOOKAHEAD_ROWS,
            in_pass_checkpoints: InPassCheckpoints::Stop,
            whole_images: true,
            pending_tokens: true,
            decode_in_rounds: false,
            retains_cancelled_prefill: false,
            prefill_rollback: false,
            prefill_alignment: 1,
            max_yield_decode_width: 0,
            preview_first_token: true,
            // Snapshots are device allocations carved from host RAM on the
            // APU.
            snapshots_in_device_heap: true,
            ram_cache_reserve_bytes: None,
            ram_cache_short_grow_ahead_bytes: None,
            transfers_per_session: false,
            calls_end_settled: false,
        };
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| runtime(format!("device probe: {e}")))?,
            images: vision.map(|encoder| Gemma4Images { encoder }),
            tokenizer: Gemma4Tokenizer::new(Arc::clone(&model)),
            prompt,
            info,
            inventory,
            max_context,
            component_identity,
            model,
        })
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn vision_encoder(&self) -> Option<&Arc<VisionEncoder>> {
        self.images.as_ref().map(|images| &images.encoder)
    }
}

impl Engine for Gemma4Engine {
    type State = Gemma4Session;
    type Images = Gemma4Images;

    // `IsValid`: `!restoring && !failed && (guarding || session->Position() == 0
    // || session->IsValid())` (the extension's gemma4/continuation_adapter.cpp).
    const GUARD_READS_AFTER_FAILURE: bool = true;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn resources(&self) -> EngineResources {
        EngineResources {
            resident_bytes: self.model.resident_bytes()
                + self.vision_encoder().map_or(0, |v| v.resident_bytes()),
            state_bytes: self.model.session_bytes(self.max_context),
            scratch_bytes: Some(0),
            demand_mapped_bytes: None,
            deferred_scratch_bytes: 0,
        }
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tokenizer
    }

    fn prompt_format(&self) -> &dyn PromptFormat<ImageContext> {
        &self.prompt
    }

    fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    fn cache_identity(&self) -> Vec<u8> {
        self.component_identity.clone()
    }

    fn new_state(&self) -> Result<Gemma4Session> {
        let session = self.model.create_session(self.max_context).map_err(runtime)?;
        let window = self
            .inventory
            .components()
            .iter()
            .find(|c| c.descriptor.kind == ComponentKind::WindowRows)
            .map(|c| c.descriptor);
        Ok(Gemma4Session { session, in_pass: None, window })
    }

    /// A pass with a boundary syncs to it, the rest of the step riding in
    /// its forward as lookahead; [`resume_pass`](Self::resume_pass) adopts
    /// it. An image is evaluated whole.
    fn begin_pass(
        &self,
        state: &mut Gemma4Session,
        input: PassInput<'_, ImageRows>,
        _layer_groups: usize,
    ) -> Result<PassProgress> {
        if state.in_pass.is_some() {
            return Err(Error::logic("Gemma 4 prefill step is paused at a boundary"));
        }
        let boundary = match *input.boundaries {
            [] => {
                state.sync(input.tokens, input.images, &engine_tokens(input.lookahead))?;
                return Ok(PassProgress::Done);
            }
            [boundary] => boundary,
            _ => return Err(Error::logic("Gemma 4 stops at one in-pass boundary")),
        };
        let split = (boundary as usize)
            .checked_sub(state.session.position() as usize)
            .filter(|&split| split > 0 && split < input.tokens.len())
            .ok_or_else(|| Error::logic("Gemma 4 in-pass boundary is outside the step"))?;
        let rest = engine_tokens(&input.tokens[split..]);
        state.sync(&input.tokens[..split], input.images, &rest)?;
        state.in_pass = Some(rest);
        Ok(PassProgress::Boundary(0))
    }

    /// Ends a step paused at its in-pass boundary: the session adopts the
    /// rows the boundary's forward evaluated past it.
    fn resume_pass(&self, state: &mut Gemma4Session) -> Result<PassProgress> {
        let rest = state
            .in_pass
            .take()
            .ok_or_else(|| Error::logic("Gemma 4 has no paused prefill step"))?;
        let rest: Vec<Token> = rest.iter().map(|&t| t as Token).collect();
        state.sync(&rest, &[], &[])?;
        Ok(PassProgress::Done)
    }

    /// A batch fails or succeeds as a whole.
    fn decode(&self, lanes: &mut [DecodeLane<'_, Gemma4Session>]) -> Vec<Result<()>> {
        let n = lanes.len();
        match self.decode_all(lanes) {
            Ok(()) => vec![Ok(()); n],
            Err(error) => vec![Err(error); n],
        }
    }

    fn speculation(&self) -> Option<&dyn Speculation<Gemma4Session>> {
        self.model.has_mtp().then_some(self as &dyn Speculation<Gemma4Session>)
    }

    fn images(&self) -> Option<&Gemma4Images> {
        self.images.as_ref()
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        f(self.model.exec().stream())
    }

    fn try_with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> Option<T> {
        self.model.try_exec().map(|exec| f(exec.stream()))
    }

    fn poll_device(&self) -> text::DeviceStatus {
        match self.device_probe.poll() {
            DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
            DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
            DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
        }
    }
}

/// What a cycle emitted, with the counts it added to the session's
/// statistics (`AppendTokens`, `Count`).
fn round(
    decoded: DecodeResult,
    before: &SpeculativeStats,
    after: &SpeculativeStats,
) -> Result<Round> {
    let tokens = decoded
        .tokens
        .iter()
        .map(|&t| Token::try_from(t).map_err(|_| runtime("Gemma 4 produced a negative token ID")))
        .collect::<Result<Vec<Token>>>()?;
    Ok(Round {
        tokens,
        logprobs: decoded.logprobs,
        pieces: Vec::new(),
        verified: (after.verified - before.verified) as u32,
        drafted: (after.drafted - before.drafted) as u32,
        accepted: (after.accepted - before.accepted) as u32,
        lookup: (after.copied - before.copied) as u32,
        lookup_accepted: (after.copied_accepted - before.copied_accepted) as u32,
    })
}

/// MTP cycles: each drafts, verifies and emits the accepted prefix plus the
/// target's own next sample, which stays pending. Requests decoding together
/// draft and verify in one forward of at most `SPLIT_ROWS` rows.
impl Speculation<Gemma4Session> for Gemma4Engine {
    fn max_tokens(&self) -> u32 {
        self.model.draft_tokens() + 1
    }

    /// A cycle verifies at most `SPLIT_ROWS` rows from the frontier.
    fn round_rows(&self) -> usize {
        SPLIT_ROWS as usize
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::Shared
    }

    fn rounds(&self, lanes: &mut [RoundLane<'_, Gemma4Session>]) -> Vec<Result<Round>> {
        if let [lane] = lanes {
            let session = &mut lane.state.session;
            let before = *session.statistics();
            let decoded = session
                .decode_step(lane.budget as usize, lane.sampler, lane.stop_at_eos)
                .map_err(|e| runtime(format!("Gemma 4 MTP decode failed: {e}")));
            return vec![decoded.and_then(|decoded| round(decoded, &before, session.statistics()))];
        }
        let before: Vec<SpeculativeStats> =
            lanes.iter().map(|lane| *lane.state.session.statistics()).collect();
        let outcomes: Vec<(DecodeResult, Option<String>)> = {
            let mut batch: Vec<BatchDecode<'_>> = lanes
                .iter_mut()
                .map(|lane| BatchDecode {
                    session: &mut lane.state.session,
                    max_tokens: lane.budget as usize,
                    sampler: &mut *lane.sampler,
                    result: DecodeResult::default(),
                    stop_at_eos: lane.stop_at_eos,
                    error: None,
                })
                .collect();
            let _ = Session::decode_batch(&mut batch);
            batch.into_iter().map(|b| (b.result, b.error)).collect()
        };
        outcomes
            .into_iter()
            .zip(lanes.iter())
            .zip(&before)
            .map(|(((decoded, error), lane), before)| match error {
                Some(error) => Err(runtime(format!("Gemma 4 MTP decode failed: {error}"))),
                None => round(decoded, before, lane.state.session.statistics()),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_bytes_round_trip_in_any_pieces() {
        let values: Vec<f32> = (0..9).map(|i| i as f32 * 1.25 - 3.0).collect();
        let all: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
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
}
