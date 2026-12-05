//! Nemotron 3.5 Bolt as an LLM engine: the trunk's passes over one session
//! per state, the device logit heads of top-k sampling, LiLiCorr rounds and
//! NVIDIA's vision projector. The host runs everything around them
//! (`gufo-engine-runner`).
//!
//! The inventory is the extension's (`continuation_layout.cpp`): the
//! frontier's logits, a 16-byte metadata block, every Mamba block's
//! convolution and SSM state, every attention block's K and V rows as
//! append rows (256 rows per chunk, FP16 in token order) and, with the
//! LiLiCorr drafter, the drafter context's rings and anchor rows as one
//! private component. Component order, sizes, byte layouts and the
//! compatibility identity are the extension's, so Rust and C++ share a disk
//! cache directory.

use std::sync::Arc;

use gufo_core::sampling::collect_logprobs;
use gufo_core::text::{self, Error, Result, Token};
use gufo_ext_llm::{
    Concurrency, DecodeLane, Encode, Engine, EngineInfo, EngineResources, EngineState, Frontier,
    FrontierRow, ImageInput, Inventory, PassInput, PassProgress, PromptFormat, Round, RoundLane,
    SamplerJudge, Speculation, Tokenizer as ExtTokenizer, TurnPolicy,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, DeviceSlice, DeviceSliceMut, Stream};

use crate::config::{BlockType, Config};
use crate::drafter::DraftContext;
use crate::engine::{self, InputRows, MAX_BATCH, Model, PREFILL_CHUNK, Session};
use crate::logit_head::LogitHead;
use crate::runner::{MODEL_ID, NemotronPrompt, STATE_ABI, VisionContext};
use crate::speculative::{DraftHistory, speculative_round};
use crate::tokenizer::Tokenizer;
use crate::vision_encoder::{EncodeProgress, PausedEncode, VisionEmbedding, VisionEncoder};

/// Beside decoders, a prompt keeps its 2,048-token pass and splits it into
/// layer groups (`kMaxPrefillLayerGroups`): one pass takes about 2 s (2.5 s
/// at a depth of 32K), a decode step 27 ms. The scheduler asks for a group
/// per 250 ms, at most one per 512 tokens.
const MAX_PREFILL_LAYER_GROUPS: usize = 8;

// Concurrent requests either decode one token each in a shared pass, or
// draft in turn, one LiLiCorr round each, when their recent rounds emit
// tokens faster than that pass does. A round costs about 42 ms plus 2.9 ms
// per draft, a shared pass 27 ms plus 3 ms per further request: two
// requests writing code (6 of 7 drafts kept) gain from rounds, prose does
// not.
const TURN_POLICY: TurnPolicy = TurnPolicy {
    // Four share a pass at 111 tok/s or more, which rounds of eight tokens
    // in 62 ms barely beat (the extension measured 1 % slower).
    max_in_turn: 3,
    // A reply this short gains nothing from rounds, and peers that arrive
    // together still form a batch.
    shared_answer_tokens: 16,
    // A shared pass on Strix Halo before measurements.
    pass_seconds: 0.0273,
    per_request_seconds: 0.003,
    rate_weight: 0.2,
    // About the rate of code.
    optimistic_round_tokens: 5.0,
    drift: 0.01,
};

/// The device parts of a state (`ContinuationPart`).
mod parts {
    pub const LOGITS: u32 = 0;
    pub const CONV: u32 = 1;
    pub const SSM: u32 = 2;
    /// Attention rows are final once written.
    pub const KEY: u32 = 3;
    pub const VALUE: u32 = 4;
    /// The drafter's rings and anchor rows. Rings overwrite their slots, so
    /// they cannot be shared between checkpoints and are copied whole.
    pub const DRAFT: u32 = 5;
}

/// `kContinuationMetadataBytes`.
const METADATA_BYTES: usize = 16;
/// Rows per append-row chunk.
const ROWS_PER_CHUNK: u64 = 256;
/// `Metadata::version`.
const METADATA_VERSION: u32 = 1;

/// The state inventory (`ContinuationLayout`); `draft_bytes` is the drafter
/// context's state when sessions draft.
pub fn inventory(
    c: &Config,
    context: u32,
    draft_bytes: Option<usize>,
) -> std::result::Result<Inventory, String> {
    if context == 0
        || c.blocks.len() != c.num_layers as usize
        || c.vocab_size == 0
        || c.attention_kv_dim() == 0
        || c.ssm_conv_kernel < 2
    {
        return Err("invalid Nemotron continuation geometry".into());
    }
    // Component layout version 1: F16 K/V rows, F32 Mamba states.
    let mut inventory = Inventory::new(context, 1);
    inventory.private(parts::LOGITS, 0, c.vocab_size as usize * 4);
    inventory.metadata(METADATA_VERSION, METADATA_BYTES);
    // FP16 rows.
    let kv_row = c.attention_kv_dim() as usize * 2;
    for (il, &block) in c.blocks.iter().enumerate() {
        let layer = il as u32;
        match block {
            BlockType::Mamba => {
                inventory.private(
                    parts::CONV,
                    layer,
                    (c.ssm_conv_kernel as usize - 1) * c.ssm_conv_channels() as usize * 4,
                );
                inventory.private(
                    parts::SSM,
                    layer,
                    c.ssm_heads as usize
                        * c.ssm_head_dim() as usize
                        * c.ssm_state_size as usize
                        * 4,
                );
            }
            BlockType::Attention => {
                inventory.append_rows(parts::KEY, layer, kv_row, ROWS_PER_CHUNK);
                inventory.append_rows(parts::VALUE, layer, kv_row, ROWS_PER_CHUNK);
            }
            BlockType::Moe => {}
        }
    }
    if let Some(bytes) = draft_bytes {
        inventory.private(parts::DRAFT, 0, bytes);
    }
    // The identity's layout part: the component layout version, the context
    // and whether the drafter's rings are present.
    inventory.identify(1).identify(context).identify(u32::from(draft_bytes.is_some()));
    Ok(inventory)
}

fn runtime(message: impl Into<String>) -> Error {
    Error::runtime(message.into())
}

/// One state's session, how its conversation's text has accepted drafts,
/// and the next-token distribution on the host.
pub struct SessionState {
    session: Session,
    draft_history: DraftHistory,
    frontier: Frontier,
    /// `frontier` holds the row after the session's last token.
    ready: bool,
}

impl SessionState {
    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        self.ready = false;
        &mut self.session
    }

    /// The host copy of the frontier, read from the device when stale.
    fn ready_frontier(&mut self) -> Result<&mut Frontier> {
        if !self.ready {
            self.session
                .read_logits(&mut self.frontier.logits)
                .map_err(|e| runtime(format!("Nemotron frontier read failed: {e}")))?;
            self.frontier.head.candidates.clear();
            self.ready = true;
        }
        Ok(&mut self.frontier)
    }
}

impl EngineState for SessionState {
    fn position(&self) -> u32 {
        self.session.position()
    }

    fn frontier(&mut self) -> Result<FrontierRow<'_>> {
        Ok(self.ready_frontier()?.row())
    }

    fn has_paused_pass(&self) -> bool {
        self.session.has_paused_pass()
    }

    fn invalidate(&mut self) {
        self.ready = false;
        self.session.invalidate();
    }

    fn needs_reset(&self) -> bool {
        self.session.needs_reset()
    }

    fn reset(&mut self) -> Result<()> {
        self.ready = false;
        self.session.reset().map_err(runtime)
    }

    fn device(&self, part: u32, layer: u32) -> Option<DeviceSlice<'_, u8>> {
        let layer = layer as usize;
        match part {
            parts::LOGITS => self.session.logits_bytes(),
            parts::CONV | parts::SSM => self.session.recurrent_bytes(part == parts::SSM, layer),
            parts::DRAFT => self.session.draft_state(),
            parts::KEY | parts::VALUE => self.session.kv_bytes(part == parts::VALUE, layer),
            _ => None,
        }
    }

    fn device_mut(&mut self, part: u32, layer: u32) -> Option<DeviceSliceMut<'_, u8>> {
        let layer = layer as usize;
        match part {
            parts::LOGITS => self.session.logits_bytes_mut(),
            parts::CONV | parts::SSM => self.session.recurrent_bytes_mut(part == parts::SSM, layer),
            parts::DRAFT => self.session.draft_state_mut(),
            parts::KEY | parts::VALUE => self.session.kv_bytes_mut(part == parts::VALUE, layer),
            _ => None,
        }
    }

    fn begin_restore(&mut self, _position: u32, _counters: &[u32]) -> Result<()> {
        self.ready = false;
        self.session.begin_component_restore();
        Ok(())
    }

    fn finish_restore(&mut self, position: u32, _metadata: &[u8]) -> bool {
        self.session.finish_component_restore(position);
        true
    }

    /// The conversation's draft statistics begin anew.
    fn rebind(&mut self) {
        self.draft_history = DraftHistory::default();
    }
}

impl ExtTokenizer for Tokenizer {
    fn vocab_size(&self) -> usize {
        Tokenizer::vocab_size(self)
    }

    fn token_bytes(&self, token: Token) -> &[u8] {
        Tokenizer::token_bytes(self, token)
    }

    fn is_stop(&self, token: Token) -> bool {
        Tokenizer::is_stop(self, token)
    }

    /// Raw prompts map control-token spellings to their special tokens, as
    /// the chat template's render does and as llama-server's `/completion`
    /// does.
    fn encode(&self, text: &str) -> Vec<Token> {
        Tokenizer::encode(self, text, true)
    }
}

/// NVIDIA's vision projector as the engine's image input.
pub struct NemotronImages {
    encoder: Arc<VisionEncoder>,
}

fn encoded(progress: EncodeProgress) -> Encode<PausedEncode, VisionEmbedding> {
    match progress {
        EncodeProgress::Paused(job) => Encode::Paused(job),
        EncodeProgress::Done(embedding) => Encode::Done(embedding),
    }
}

impl ImageInput for NemotronImages {
    type Prompt = VisionContext;
    type Job = PausedEncode;
    type Embedding = VisionEmbedding;

    fn begin_encode(
        &self,
        prompt: &VisionContext,
        image: usize,
        yields: bool,
    ) -> Result<Encode<PausedEncode, VisionEmbedding>> {
        let image = prompt
            .prompt()
            .images
            .get(image)
            .ok_or_else(|| Error::logic("Nemotron image prompt without its pixels"))?;
        let patches = image
            .patches
            .as_ref()
            .ok_or_else(|| Error::logic("Nemotron image prompt without its pixels"))?;
        if yields {
            return self
                .encoder
                .begin_encode(patches, &image.grid)
                .map(encoded)
                .map_err(|e| runtime(format!("Nemotron {e}")));
        }
        self.encoder
            .encode(patches, &image.grid, None)
            .map(Encode::Done)
            .map_err(|e| runtime(format!("Nemotron {e}")))
    }

    fn resume_encode(&self, job: PausedEncode) -> Result<Encode<PausedEncode, VisionEmbedding>> {
        self.encoder.resume_encode(job).map(encoded).map_err(|e| runtime(format!("Nemotron {e}")))
    }
}

/// The engine: the trunk with its drafter, the projector and the prompt
/// format.
pub struct NemotronEngine {
    model: Arc<Model>,
    images: Option<NemotronImages>,
    prompt: NemotronPrompt,
    info: EngineInfo,
    inventory: Inventory,
    context: u32,
    draft_tokens: u32,
    /// Tells a lost GPU context from an ordinary failure.
    device_probe: DeviceProbe,
    /// What component checkpoints depend on: the artifacts' contents with a
    /// disk cache, else this process's model.
    component_identity: Vec<u8>,
}

impl NemotronEngine {
    /// One token of each lane, batched across up to eight.
    fn decode_all(&self, lanes: &mut [DecodeLane<'_, SessionState>]) -> Result<()> {
        for lane in lanes.iter_mut() {
            lane.state.ready = false;
            lane.state.frontier.head.candidates.clear();
        }
        if let [lane] = lanes {
            let one = [lane.token as i32];
            let state = &mut *lane.state;
            let frontier = &mut state.frontier;
            let result = match lane.want.head() {
                Some(filter) => state.session.append_with_head(
                    &one,
                    &mut frontier.logits,
                    filter,
                    &mut frontier.head,
                ),
                None => state.session.append(&one, &mut frontier.logits),
            };
            result.map_err(|e| runtime(format!("Nemotron decode failed: {e}")))?;
            state.ready = true;
            return Ok(());
        }
        let n = lanes.len();
        if !(2..=MAX_BATCH).contains(&n) {
            return Err(Error::invalid("Nemotron batched decode requires two to eight sessions"));
        }
        let tokens: Vec<i32> = lanes.iter().map(|lane| lane.token as i32).collect();
        let filters: Vec<_> = lanes.iter().map(|lane| lane.want.head().copied()).collect();
        let mut heads = vec![LogitHead::default(); n];
        let result = {
            let mut sessions: Vec<&mut Session> = Vec::with_capacity(n);
            let mut logits: Vec<&mut [f32]> = Vec::with_capacity(n);
            for lane in lanes.iter_mut() {
                let SessionState { session, frontier, .. } = &mut *lane.state;
                sessions.push(session);
                logits.push(&mut frontier.logits[..]);
            }
            Session::decode_batch(&mut sessions, &tokens, &mut logits, &filters, &mut heads)
        };
        result.map_err(|e| runtime(format!("Nemotron batched decode failed: {e}")))?;
        for (lane, head) in lanes.iter_mut().zip(heads) {
            lane.state.frontier.head = head;
            lane.state.ready = true;
        }
        Ok(())
    }

    /// An engine over a loaded model (`CreateNemotronRunner`).
    /// `draft_tokens` bounds the drafts of one round; zero decodes one token
    /// per step.
    pub fn new(
        model: Arc<Model>,
        context: u32,
        draft_tokens: u32,
        vision: Option<Arc<VisionEncoder>>,
    ) -> Result<Self> {
        let draft_tokens = model.drafter().map_or(0, |d| draft_tokens.min(d.config().slots()));
        let prompt = NemotronPrompt::new(Arc::clone(&model), vision.clone())?;
        let draft_bytes =
            model.drafter().map(|drafter| DraftContext::state_bytes_for(drafter.config()));
        let inventory = inventory(model.config(), context, draft_bytes).map_err(Error::invalid)?;
        let drafting = draft_tokens != 0;
        let info = EngineInfo {
            model_id: MODEL_ID.into(),
            // States of a drafting engine also carry the drafter's context.
            state_abi: format!("{STATE_ABI}{}", if drafting { ";draft=lilicorr" } else { "" }),
            max_context: context,
            logit_width: model.config().vocab_size as usize,
            // A pass takes at most one chunk; continuing from a multiple of
            // it repeats an uninterrupted prefill's arithmetic.
            step_tokens: PREFILL_CHUNK,
            pass_tokens: PREFILL_CHUNK,
            chunk_rows: PREFILL_CHUNK,
            tail_rows: 0,
            max_layer_groups: MAX_PREFILL_LAYER_GROUPS,
            max_batch: MAX_BATCH,
            incremental_text_is_exact: true,
            // Every step ends at a decodable frontier and runs to its end,
            // as the state takes no cancellation check: a cancelled request
            // keeps its completed steps.
            retains_cancelled_prefill: true,
            ..EngineInfo::default()
        };
        // Without file fingerprints the loaded model is the identity;
        // durable caches need the artifact identities.
        let component_identity = format!(
            "schema=gufo-process-text-continuation-v1\nmodel_instance={:p}\n\
             context_tokens={context}\n",
            Arc::as_ptr(&model)
        )
        .into_bytes();
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| runtime(format!("device probe: {e}")))?,
            images: vision.map(|encoder| NemotronImages { encoder }),
            component_identity,
            prompt,
            info,
            inventory,
            model,
            context,
            draft_tokens,
        })
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn vision_encoder(&self) -> Option<&Arc<VisionEncoder>> {
        self.images.as_ref().map(|images| &images.encoder)
    }

    /// Keys component checkpoints to the contents of the trunk and of the
    /// loaded drafter (their `gguf-sha256-v1` fingerprints), so they survive
    /// the process in a disk cache (`CreateNemotronRunner`'s fingerprints).
    pub fn set_persistent_identity(&mut self, artifact: &str, drafter: Option<&str>) -> Result<()> {
        if drafter.is_some() != self.model.drafter().is_some() {
            return Err(Error::invalid(
                "Nemotron drafter fingerprint does not match the loaded drafter",
            ));
        }
        self.component_identity =
            crate::runner::persistent_identity(self.context, artifact, drafter)?;
        Ok(())
    }
}

fn tokens(input: &[Token]) -> Vec<i32> {
    // The host checked every token against the vocabulary.
    input.iter().map(|&t| t as i32).collect()
}

impl Engine for NemotronEngine {
    type State = SessionState;
    type Images = NemotronImages;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn resources(&self) -> EngineResources {
        let vision = self.vision_encoder();
        EngineResources {
            resident_bytes: self.model.resident_bytes()
                + self.model.drafter().map_or(0, |d| d.resident_bytes())
                + vision.map_or(0, |v| v.resident_bytes()),
            state_bytes: self.model.session_bytes(self.context),
            scratch_bytes: vision.map(|v| v.max_scratch_bytes()),
            demand_mapped_bytes: None,
            deferred_scratch_bytes: 0,
        }
    }

    fn tokenizer(&self) -> &dyn ExtTokenizer {
        self.model.tokenizer()
    }

    fn prompt_format(&self) -> &dyn PromptFormat<VisionContext> {
        &self.prompt
    }

    fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    fn cache_identity(&self) -> Vec<u8> {
        self.component_identity.clone()
    }

    fn new_state(&self) -> Result<SessionState> {
        let session = self
            .model
            .create_session(self.context)
            .map_err(|e| runtime(format!("Nemotron session allocation failed: {e}")))?;
        let frontier = Frontier {
            logits: vec![0.0; self.model.config().vocab_size as usize],
            head: Default::default(),
        };
        Ok(SessionState { session, draft_history: DraftHistory::default(), frontier, ready: false })
    }

    /// Attention is causal, so a pass may end inside an image.
    fn begin_pass(
        &self,
        state: &mut SessionState,
        input: PassInput<'_, VisionEmbedding>,
        layer_groups: usize,
    ) -> Result<PassProgress> {
        state.ready = false;
        state.frontier.head.candidates.clear();
        let rows: Vec<InputRows<'_>> = input
            .images
            .iter()
            .map(|image| InputRows { position: image.span.offset, rows: image.embedding.data() })
            .collect();
        match state.session.begin_pass(&tokens(input.tokens), &rows, layer_groups) {
            Ok(engine::PassProgress::Paused) => Ok(PassProgress::Paused),
            Ok(engine::PassProgress::Done) => Ok(PassProgress::Done),
            Err(error) => Err(runtime(format!("Nemotron prefill failed: {error}"))),
        }
    }

    fn resume_pass(&self, state: &mut SessionState) -> Result<PassProgress> {
        state.ready = false;
        match state.session.resume_pass() {
            Ok(engine::PassProgress::Paused) => Ok(PassProgress::Paused),
            Ok(engine::PassProgress::Done) => Ok(PassProgress::Done),
            Err(error) => Err(runtime(format!("Nemotron prefill failed: {error}"))),
        }
    }

    /// A batch fails or succeeds as a whole.
    fn decode(&self, lanes: &mut [DecodeLane<'_, SessionState>]) -> Vec<Result<()>> {
        let n = lanes.len();
        match self.decode_all(lanes) {
            Ok(()) => vec![Ok(()); n],
            Err(error) => vec![Err(error); n],
        }
    }

    fn speculation(&self) -> Option<&dyn Speculation<SessionState>> {
        (self.draft_tokens != 0).then_some(self as &dyn Speculation<SessionState>)
    }

    fn images(&self) -> Option<&NemotronImages> {
        self.images.as_ref()
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        self.model.with_stream(f)
    }

    fn poll_device(&self) -> text::DeviceStatus {
        match self.device_probe.poll() {
            DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
            DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
            DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
        }
    }
}

/// A LiLiCorr round: the drafter proposes, the trunk verifies them in one
/// pass and the tokens the request's sampler agrees with are kept.
/// Concurrent requests draft in turn or share decode passes
/// ([`TURN_POLICY`]).
impl Speculation<SessionState> for NemotronEngine {
    fn max_tokens(&self) -> u32 {
        self.draft_tokens + 1
    }

    /// The round appends its first token or verifies a block of at most
    /// `MAX_BATCH` rows.
    fn round_rows(&self) -> usize {
        MAX_BATCH
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::InTurn(TURN_POLICY)
    }

    fn rounds(&self, lanes: &mut [RoundLane<'_, SessionState>]) -> Vec<Result<Round>> {
        lanes.iter_mut().map(|lane| self.round(lane)).collect()
    }
}

impl NemotronEngine {
    fn round(&self, lane: &mut RoundLane<'_, SessionState>) -> Result<Round> {
        let tokenizer = self.model.tokenizer();
        let stop_at_eos = lane.stop_at_eos;
        let is_stop = |token: Token| stop_at_eos && tokenizer.is_stop(token);
        let logprobs = lane.sampler.config().logprobs;
        let state = &mut *lane.state;
        state.ready_frontier()?;
        state.ready = false;
        let SessionState { session, draft_history, frontier, ready } = state;
        let mut judge = SamplerJudge {
            sampler: lane.sampler,
            is_stop: &is_stop,
            keep_rows: logprobs.is_some(),
        };
        let emitted = speculative_round(session, &mut judge, frontier, draft_history, lane.budget)
            .map_err(|e| runtime(format!("Nemotron draft round failed: {e}")))?;
        *ready = true;
        let vocab = frontier.logits.len();
        let mut round = Round {
            verified: u32::from(emitted.drafted != 0),
            drafted: emitted.drafted,
            accepted: emitted.accepted,
            ..Round::default()
        };
        for (i, &token) in emitted.tokens.iter().enumerate() {
            let token = token as Token;
            round.tokens.push(token);
            if logprobs.is_some()
                && let Some(entry) =
                    collect_logprobs(&emitted.rows[i * vocab..(i + 1) * vocab], token, logprobs)?
            {
                round.logprobs.push(entry);
            }
        }
        Ok(round)
    }
}
