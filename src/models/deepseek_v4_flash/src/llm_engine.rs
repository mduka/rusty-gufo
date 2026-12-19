//! DeepSeek V4 Flash as an LLM engine of the host's runner
//! (`gufo-engine-runner`), the port of `DeepSeekTextRunner` (upstream
//! `src/cli/serve/inference_backend.cpp`) and its component adapter: one
//! engine session per state, prompt passes through checkpoint sync, split
//! into layer groups beside decoding states, and decoding either one token
//! per host selection (autoregressive) or in DSpark cycles.
//!
//! Autoregressive decoding draws from the full logits row with the host's
//! sampler, as the C++ runner's `SelectNext` does. A DSpark cycle selects
//! its tokens itself: the target's argmax for greedy requests, otherwise a
//! working copy of the request's sampler with point-mass or stochastic
//! proposals, exact p/q acceptance and residual draws
//! ([`DsparkSampler`]); a rejected draw stays in the session as the next
//! cycle's anchor. So with DSpark every decode is a cycle
//! ([`EngineInfo::decode_in_rounds`]), batched across requests, and the host
//! never selects; only the RNG returns to the request's sampler.
//!
//! The state hands the host C++'s components ([`continuation::inventory`])
//! where C++'s adapter finds them: the tokens and the logits on the host,
//! the compressed rows in their tensors from row zero, counted per
//! compression ratio ([`EngineState::rows`]), and the layer states and
//! DSpark windows as the device pieces of their rings in frontier order and
//! their compressor frontiers ([`EngineState::pieces`]). The host copies
//! the device bytes on its transfer streams.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use gufo_core::json;
use gufo_core::json_constraint::ToolFormat;
use gufo_core::sampling::collect_logprobs;
use gufo_core::text::{
    self, CancellationCheck, ChatRequest, ChatRole, Error, InitialOutputState, NoPromptContext,
    Result, TextPreparedPrompt, Token, ToolChoice,
};
use gufo_ext_llm::{
    Concurrency, DecodeLane, EngineInfo, EngineResources, EngineState, FrontierRow,
    InPassCheckpoints, Inventory, NO_HEAD, NoImages, PassInput, PassProgress, Piece, PieceMut,
    PromptFormat, Round, RoundLane, Speculation, Tokenizer,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, DeviceSlice, DeviceSliceMut, Stream};
use gufo_mem::StateAccount;

use crate::chat_template::{
    self, ChatMessage, ChatTemplateOptions, ChatTool, ToolArgument, ToolCall,
};
use crate::continuation::{self, Geometry, Layout, Metadata, Part, parts};
use crate::dspark_sampler::DsparkSampler;
use crate::engine::Engine;
use crate::graph::{ContinuationTensor, TensorRange, prefill_capacity};
use crate::runner::{STATE_ABI, SessionClaim};
use crate::session::{DsparkItem, Session, SessionError, SyncProgress};
use crate::shape::MODEL_SHAPE_NAME;
use crate::tokenizer::Vocab;

/// Beside decoders, prompts keep the full pass and split it into layer
/// groups: one 4,096-row pass takes about 8.2 s, a decode step about 56 ms.
const MAX_PREFILL_LAYER_GROUPS: usize = 16;
/// Batched AR decode and DSpark verification take two to eight sessions.
pub const MAX_BATCH: usize = 8;
/// Most tokens one DSpark cycle emits (`emitted_cap`).
const MAX_CYCLE_TOKENS: u32 = 32;
/// Target rows a DSpark cycle may write past the frontier, rolled back
/// ones included: its anchor and verified block, at most the emitted cap.
const DSPARK_WRITE_ROWS: usize = 33;

fn runtime(message: impl Into<String>) -> Error {
    Error::runtime(message.into())
}

fn lock(engine: &Mutex<Engine>) -> MutexGuard<'_, Engine> {
    engine.lock().unwrap_or_else(PoisonError::into_inner)
}

fn runner_tokens(tokens: &[i32]) -> Result<Vec<Token>> {
    tokens
        .iter()
        .map(|&t| {
            Token::try_from(t).map_err(|_| Error::invalid("DeepSeek token ID must not be negative"))
        })
        .collect()
}

fn engine_tokens(tokens: &[Token]) -> Result<Vec<i32>> {
    tokens
        .iter()
        .map(|&t| {
            i32::try_from(t).map_err(|_| Error::invalid("DeepSeek token ID exceeds engine range"))
        })
        .collect()
}

/// Writes bytes `[offset, offset + bytes.len())` of `values` in
/// little-endian order into `bytes`: whole values in one pass, a partial
/// value at either end byte by byte.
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
/// keeping the other bytes of a partly written value, so a piece may end
/// inside a float.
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

/// The compressed-row tensor of a row part.
fn row_tensor(part: u32) -> Option<ContinuationTensor> {
    match part {
        parts::ATTENTION_ROWS => Some(ContinuationTensor::AttentionRows),
        parts::INDEXER_ROWS => Some(ContinuationTensor::IndexerRows),
        _ => None,
    }
}

/// The layout part of a private component the state assembles from pieces.
fn piece_part(part: u32) -> Option<Part> {
    match part {
        parts::LAYER => Some(Part::LayerState),
        parts::DRAFT_WINDOW => Some(Part::DraftWindow),
        _ => None,
    }
}

/// What the engine and its states share: the loaded engine behind the lock
/// every device call takes, and what the states' components need.
struct Shared {
    engine: Mutex<Engine>,
    geometry: Geometry,
    /// The compression ratio of each counter after the position
    /// ([`Geometry::counter_ratios`]).
    counter_ratios: Vec<u32>,
    speculative: bool,
}

/// One request's session (`DeepSeekTextRunnerState`).
pub struct DeepSeekSession {
    session: Session,
    /// The tokens the state holds as the runner counts them: the end of the
    /// last pass or decode, zero while invalid or restoring.
    position: u32,
    /// The end of the prefill step whose pass stopped between layer groups
    /// (#1080).
    paused_end: Option<u32>,
    /// The frontier a restore loads, from `begin_restore` to its validation.
    restoring: Option<u32>,
    shared: Arc<Shared>,
}

impl DeepSeekSession {
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Keeps a stopped step for [`Engine::resume_pass`](gufo_ext_llm::Engine::resume_pass),
    /// or ends it at `end`.
    fn finish_pass(
        &mut self,
        progress: std::result::Result<SyncProgress, SessionError>,
        end: u32,
    ) -> Result<PassProgress> {
        match progress.map_err(|e| runtime(format!("DeepSeek prefill failed: {e}")))? {
            SyncProgress::Paused => {
                self.paused_end = Some(end);
                Ok(PassProgress::Paused)
            }
            SyncProgress::Done => {
                self.position = end;
                Ok(PassProgress::Done)
            }
        }
    }

    /// The pieces of a layer's state or a DSpark window at a frontier of
    /// `position` tokens, each checked against its tensor
    /// (`PrivateRegion`).
    fn placed(
        &self,
        part: Part,
        index: u32,
        position: u32,
    ) -> std::result::Result<Vec<continuation::Piece>, &'static str> {
        let graph = &self.session.graph;
        let pieces =
            continuation::device_pieces(graph, &self.shared.geometry, part, index, position)?;
        for piece in &pieces {
            graph
                .continuation_bytes(piece.tensor, index, piece.tensor_offset, piece.bytes as u64)
                .map_err(|_| "DeepSeek component tensor is missing")?;
        }
        Ok(pieces)
    }

    /// The device pieces of a layer's state or a DSpark window at the
    /// frontier, as C++'s adapter captures them: rows the session does not
    /// cover (a DSpark window before its first draft) read as zeros.
    fn capture_pieces(
        &self,
        part: u32,
        index: u32,
    ) -> std::result::Result<Vec<Piece<'_>>, &'static str> {
        let kind = piece_part(part).ok_or("invalid DeepSeek component")?;
        if kind == Part::DraftWindow && self.session.draft_tokens() == 0 {
            return Ok(Vec::new());
        }
        let position = self.session.position() as u32;
        let graph = &self.session.graph;
        continuation::device_pieces(graph, &self.shared.geometry, kind, index, position)?
            .into_iter()
            .map(|piece| {
                let bytes = graph
                    .continuation_bytes(
                        piece.tensor,
                        index,
                        piece.tensor_offset,
                        piece.bytes as u64,
                    )
                    .map_err(|_| "DeepSeek component tensor is missing")?;
                Ok(Piece { offset: piece.offset, bytes })
            })
            .collect()
    }

    /// Every layer state and DSpark window a capture reads can be placed in
    /// its tensors.
    fn check_capture(&self) -> std::result::Result<(), &'static str> {
        let geometry = &self.shared.geometry;
        for layer in 0..geometry.ratios.len() as u32 {
            self.capture_pieces(parts::LAYER, layer)?;
        }
        for stage in 0..geometry.draft_stages {
            self.capture_pieces(parts::DRAFT_WINDOW, stage)?;
        }
        Ok(())
    }

    /// Every layer state and DSpark window a restore of `position` writes
    /// can be placed in its tensors.
    fn check_restore(&self, position: u32) -> std::result::Result<(), &'static str> {
        let geometry = &self.shared.geometry;
        for layer in 0..geometry.ratios.len() as u32 {
            self.placed(Part::LayerState, layer, position)?;
        }
        for stage in 0..geometry.draft_stages {
            self.placed(Part::DraftWindow, stage, position)?;
        }
        Ok(())
    }

    /// Bytes `offset..` of a component the state keeps on the host, as
    /// C++'s adapter captures it: the tokens and the logits.
    fn read(
        &self,
        part: u32,
        offset: usize,
        out: &mut [u8],
    ) -> std::result::Result<(), &'static str> {
        let session = &self.session;
        match part {
            parts::TOKENS => {
                if !offset.is_multiple_of(4) || !out.len().is_multiple_of(4) {
                    return Err("DeepSeek token rows are whole tokens");
                }
                let first = offset / 4;
                let tokens = session
                    .checkpoint()
                    .get(first..first + out.len() / 4)
                    .ok_or("invalid DeepSeek row capture")?;
                for (word, token) in out.as_chunks_mut::<4>().0.iter_mut().zip(tokens) {
                    *word = token.to_le_bytes();
                }
                Ok(())
            }
            parts::LOGITS => {
                if !session.graph.rows_at(session.position() as u32) {
                    return Err("DeepSeek rows disagree with the frontier");
                }
                let logits = session.frontier_logits();
                if offset + out.len() > logits.len() * 4 {
                    return Err("invalid DeepSeek private piece");
                }
                load_f32_bytes(logits, offset, out);
                Ok(())
            }
            _ => Err("invalid DeepSeek component"),
        }
    }

    /// Bytes `offset..` of the tokens or the logits during a restore, as
    /// C++'s adapter loads them.
    fn write(
        &mut self,
        part: u32,
        offset: usize,
        bytes: &[u8],
    ) -> std::result::Result<(), &'static str> {
        if self.restoring.is_none() {
            return Err("DeepSeek load requires an unfailed restore");
        }
        match part {
            parts::TOKENS => {
                if !offset.is_multiple_of(4) || !bytes.len().is_multiple_of(4) {
                    return Err("DeepSeek token rows are whole tokens");
                }
                let first = offset / 4;
                let tokens = self
                    .session
                    .tokens_mut()
                    .get_mut(first..first + bytes.len() / 4)
                    .ok_or("invalid DeepSeek row restore")?;
                for (token, word) in tokens.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *token = i32::from_le_bytes(*word);
                }
                Ok(())
            }
            parts::LOGITS => {
                // Whole floats around the piece, so a piece may end mid-float.
                let logits = self.session.frontier_logits_mut();
                if offset + bytes.len() > logits.len() * 4 {
                    return Err("invalid DeepSeek private piece");
                }
                store_f32_bytes(logits, offset, bytes);
                Ok(())
            }
            _ => Err("invalid DeepSeek component"),
        }
    }
}

impl EngineState for DeepSeekSession {
    fn position(&self) -> u32 {
        self.position
    }

    /// Compressed rows, one per counter's ratio of tokens.
    fn rows(&self, counter: u32) -> u32 {
        self.rows_at(counter, self.position)
    }

    fn rows_at(&self, counter: u32, position: u32) -> u32 {
        match counter.checked_sub(1) {
            Some(i) => self.shared.counter_ratios.get(i as usize).map_or(0, |&r| position / r),
            None => position,
        }
    }

    fn frontier(&mut self) -> Result<FrontierRow<'_>> {
        let logits = self.session.logits().ok_or_else(|| {
            runtime("DeepSeek token selection failed: session has no valid checkpoint")
        })?;
        Ok(FrontierRow { logits, head: &NO_HEAD })
    }

    fn has_paused_pass(&self) -> bool {
        self.session.paused()
    }

    /// While a transfer reads the rows: the frontier is merely invalid until
    /// the reset, and the request's cancellation check goes with it, as the
    /// C++ runner's `Invalidate` drops it.
    fn invalidate(&mut self) {
        self.session.set_cancellation(None);
        self.session.invalidate();
        self.paused_end = None;
        self.position = 0;
    }

    /// The session holds tokens it no longer vouches for
    /// (`ds4_session_coherent`).
    fn needs_reset(&self) -> bool {
        !self.session.coherent()
    }

    /// `ds4_session_clear`: the frontier is forgotten without device work;
    /// the next prefill resets the graph.
    fn reset(&mut self) -> Result<()> {
        self.session.clear();
        self.paused_end = None;
        self.position = 0;
        self.restoring = None;
        Ok(())
    }

    /// A layer's compressed rows from row zero to the cache's current
    /// capacity; the tokens and the logits stay on the host
    /// ([`Self::read_host`]).
    fn device(&self, part: u32, layer: u32) -> Option<DeviceSlice<'_, u8>> {
        let tensor = row_tensor(part)?;
        let graph = &self.session.graph;
        let len = graph.continuation_len(tensor, layer).ok()?;
        graph.continuation_bytes(tensor, layer, 0, len).ok()
    }

    /// During a restore, the rows `begin_restore` reserved.
    fn device_mut(&mut self, part: u32, layer: u32) -> Option<DeviceSliceMut<'_, u8>> {
        let tensor = row_tensor(part)?;
        let len = self.session.graph.continuation_len(tensor, layer).ok()?;
        self.session.graph.continuation_bytes_mut(&[(tensor, layer, 0, len)]).ok()?.pop()
    }

    /// The live ring rows oldest first, then a layer's compressor
    /// frontiers. Errors cannot be reported here (missing: fallible
    /// pieces); [`Self::metadata`] refuses a frontier whose pieces cannot be
    /// placed, which fails the capture as C++'s adapter fails it.
    fn pieces(&self, part: u32, layer: u32) -> Vec<Piece<'_>> {
        self.capture_pieces(part, layer).unwrap_or_default()
    }

    /// The pieces placed from the restored frontier, as C++'s adapter loads
    /// them: a load may arrive before the metadata. `begin_restore` checked
    /// that they can be placed.
    fn pieces_mut(&mut self, part: u32, layer: u32) -> Vec<PieceMut<'_>> {
        let (Some(kind), Some(target)) = (piece_part(part), self.restoring) else {
            return Vec::new();
        };
        let Ok(pieces) = self.placed(kind, layer, target) else {
            return Vec::new();
        };
        let ranges: Vec<TensorRange> = pieces
            .iter()
            .map(|piece| (piece.tensor, layer, piece.tensor_offset, piece.bytes as u64))
            .collect();
        let Ok(slices) = self.session.graph.continuation_bytes_mut(&ranges) else {
            return Vec::new();
        };
        pieces
            .iter()
            .zip(slices)
            .map(|(piece, bytes)| PieceMut { offset: piece.offset, bytes })
            .collect()
    }

    /// The tokens and the logits, as C++'s adapter captures them from the
    /// session's host copies.
    fn read_host(&self, part: u32, _layer: u32, offset: usize, out: &mut [u8]) -> bool {
        self.read(part, offset, out).is_ok()
    }

    fn write_host(&mut self, part: u32, _layer: u32, offset: usize, bytes: &[u8]) -> bool {
        self.write(part, offset, bytes).is_ok()
    }

    /// C++'s 192-byte metadata: the frontier, the DSpark coverage and the
    /// request's controller state. A frontier whose rows disagree with it,
    /// whose pieces cannot be placed or whose DSpark support state is
    /// incomplete is not captured.
    fn metadata(&self) -> Result<Vec<u8>> {
        let session = &self.session;
        let position = session.position() as u32;
        if !session.graph.rows_at(position) {
            return Err(Error::logic("DeepSeek rows disagree with the frontier"));
        }
        self.check_capture().map_err(Error::logic)?;
        let capture = session.draft_capture();
        let draft_tokens = session.draft_tokens();
        if capture && draft_tokens != position {
            return Err(runtime("DSpark prefix lacks complete support state"));
        }
        Ok(Metadata {
            version: 1,
            position,
            draft_tokens,
            draft_capture: u32::from(capture),
            request: *session.dspark_state(),
        }
        .encode()
        .to_vec())
    }

    /// Refuses compressed row counts other than the frontier's (C++'s
    /// `Positions` check), then sizes the compressed caches for a frontier
    /// at `position` while the old state stays readable
    /// (`ds4_session_begin_restore`); a refusal leaves the state as it was.
    /// The session has no frontier until the validation.
    fn begin_restore(&mut self, position: u32, counters: &[u32]) -> Result<()> {
        let ratios = &self.shared.counter_ratios;
        if counters.len() != ratios.len() + 1
            || counters[0] != position
            || ratios.iter().zip(&counters[1..]).any(|(&ratio, &rows)| rows != position / ratio)
        {
            return Err(Error::invalid("inconsistent DeepSeek component frontiers"));
        }
        self.check_restore(position).map_err(Error::logic)?;
        {
            let shared = Arc::clone(&self.shared);
            let engine = lock(&shared.engine);
            self.session
                .begin_component_restore(&engine, position)
                .map_err(|e| runtime(e.to_string()))?;
        }
        self.paused_end = None;
        self.position = 0;
        self.restoring = Some(position);
        Ok(())
    }

    /// C++'s checks of the metadata, then the restored rows' counts, the
    /// DSpark coverage and the request state (`ds4_session_finish_restore`).
    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool {
        if self.restoring.take() != Some(position) {
            return false;
        }
        let Some(metadata) = Metadata::decode(metadata) else {
            return false;
        };
        let speculative = self.shared.speculative;
        let capture = metadata.draft_capture != 0;
        if metadata.version != 1
            || metadata.position != position
            || metadata.draft_capture > 1
            || (capture && !speculative)
            || metadata.draft_tokens != if capture { metadata.position } else { 0 }
            || (speculative && metadata.request.force_plain_request == capture)
        {
            return false;
        }
        let shared = Arc::clone(&self.shared);
        let engine = lock(&shared.engine);
        let finished = self.session.finish_component_restore(
            &engine,
            metadata.position,
            metadata.draft_tokens,
            capture,
            metadata.request,
        );
        if finished.is_err() {
            return false;
        }
        self.position = position;
        true
    }

    /// `ds4_session_begin_request` (`PreparePrefixReuse`): a reused prefix
    /// starts the request's statistics and draft policy anew.
    fn begin_request(&mut self, _prefix: &[Token]) {
        self.session.begin_request();
    }

    /// The C++ runner keeps `HasDecodeFrontier`'s default: every state may
    /// select.
    fn has_frontier(&self) -> bool {
        true
    }

    /// The snapshot size of the frontier, as the C++ runner measured a
    /// state.
    fn allocated_bytes(&self) -> Option<usize> {
        usize::try_from(self.session.payload_bytes()).ok().filter(|&bytes| bytes != 0)
    }

    fn state_account(&self) -> Option<Arc<StateAccount>> {
        self.session.state_account().cloned()
    }

    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        self.session.set_cancellation(
            check.map(|check| Box::new(move || check()) as Box<dyn Fn() -> bool + Send>),
        );
    }
}

/// The vocabulary's pieces, as selections stream them.
pub struct DeepSeekTokenizer {
    vocab: Arc<Vocab>,
    bytes: Vec<u8>,
    /// Where each token's piece ends in `bytes`.
    ends: Vec<u32>,
}

impl DeepSeekTokenizer {
    fn new(vocab: Arc<Vocab>) -> Self {
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(vocab.len());
        for token in 0..vocab.len() {
            bytes.extend_from_slice(&vocab.token_text(token as i32));
            ends.push(bytes.len() as u32);
        }
        Self { vocab, bytes, ends }
    }
}

impl Tokenizer for DeepSeekTokenizer {
    fn vocab_size(&self) -> usize {
        self.ends.len()
    }

    fn token_bytes(&self, token: Token) -> &[u8] {
        let i = token as usize;
        let Some(&end) = self.ends.get(i) else {
            return &[];
        };
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.bytes[start..end as usize]
    }

    fn is_stop(&self, token: Token) -> bool {
        i32::try_from(token).is_ok_and(|t| self.vocab.is_stop(t))
    }

    /// Raw prompts map control-token spellings to their special tokens, as
    /// the C++ runner's `Tokenize` and llama-server's `/completion` do;
    /// control text such as `</think>` therefore needs no `encode_control`
    /// of its own. Chat prompts keep caller text as text
    /// ([`DeepSeekPrompt`]).
    fn encode(&self, text: &str) -> Vec<Token> {
        let mut tokens = Vec::new();
        self.vocab.tokenize_rendered_chat(text.as_bytes(), &mut tokens);
        tokens.into_iter().map(|t| t as Token).collect()
    }
}

/// The template role of a request message (`ChatRoleName`): developer
/// messages keep their own role.
fn role_name(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::Developer => "developer",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

/// DeepSeek's chat template and its tool dialect.
pub struct DeepSeekPrompt {
    vocab: Arc<Vocab>,
}

impl DeepSeekPrompt {
    /// The template input of a request (`ConvertChat`).
    fn template_input(
        request: &ChatRequest,
    ) -> Result<(Vec<ChatMessage>, Vec<ChatTool>, ChatTemplateOptions)> {
        let (messages, tools) = Self::conversation(request)?;
        let mut options = chat_template::resolve_chat_options(&request.reasoning);
        options.tools_present =
            !request.tools.is_empty() && request.tool_choice != ToolChoice::None;
        Ok((messages, tools, options))
    }

    fn conversation(request: &ChatRequest) -> Result<(Vec<ChatMessage>, Vec<ChatTool>)> {
        let messages = request
            .messages
            .iter()
            .map(|message| ChatMessage {
                role: role_name(message.role).into(),
                // The template reads the server's instructions as content.
                content: format!("{}{}", message.content, message.framing_suffix),
                reasoning_content: message.thought.clone(),
                tool_call_id: message.tool_call_id.clone(),
                tool_calls: message
                    .tool_calls
                    .iter()
                    .map(|call| ToolCall {
                        name: call.name.clone(),
                        id: call.id.clone(),
                        arguments: call
                            .arguments
                            .iter()
                            .map(|a| ToolArgument {
                                name: a.name.clone(),
                                value: a.value.clone(),
                                is_string: a.is_string,
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect();
        let mut tools = Vec::new();
        if request.tool_choice != ToolChoice::None {
            for tool in &request.tools {
                let definition_json = if tool.definition_json.is_empty() {
                    String::new()
                } else {
                    let definition = json::parse(tool.definition_json.as_bytes())?;
                    definition.find("function").cloned().unwrap_or_default().dump()?
                };
                tools.push(ChatTool {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    parameters_json: tool.parameters_json.clone(),
                    definition_json,
                });
            }
        }
        Ok((messages, tools))
    }
}

impl PromptFormat<NoPromptContext> for DeepSeekPrompt {
    /// `RenderAndTokenize`: caller text never becomes a control token.
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        let (messages, tools, options) = Self::template_input(request)?;
        let tokens = chat_template::encode_chat(&self.vocab, &messages, &tools, &options);
        if tokens.is_empty() {
            return Ok(None);
        }
        runner_tokens(&tokens).map(Some)
    }

    /// The conversation through DeepSeek's template, as generation
    /// tokenizes it (`RenderChat`).
    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        let (messages, tools, options) = Self::template_input(request)?;
        Ok(Some(chat_template::render_chat(&messages, &tools, &options)))
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<NoPromptContext>>> {
        if request.messages.iter().any(|m| !m.images.is_empty()) {
            return Err(Error::invalid("model does not support image input"));
        }
        let Some(tokens) = self.render_and_tokenize(request)? else {
            return Ok(None);
        };
        // DeepSeek joins adjacent user and tool messages into one user
        // block, so a new user turn after a discarded assistant can also
        // change the final token before the generation suffix: the stable
        // frontier comes from the renderer and tokenizer.
        let mut continuation = request.clone();
        continuation.messages.push(gufo_core::text::ChatMessage::new(ChatRole::User, ""));
        let cache_prefix_tokens = match self.render_and_tokenize(&continuation)? {
            Some(continued) => tokens.iter().zip(&continued).take_while(|(a, b)| a == b).count(),
            None => 0,
        };
        Ok(Some(TextPreparedPrompt {
            tokens,
            context: None,
            cache_prefix_tokens,
            shared_prefix_tokens: 0,
        }))
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::DeepSeek
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        if chat_template::resolve_chat_options(&request.reasoning).enable_thinking {
            InitialOutputState::Reasoning
        } else {
            InitialOutputState::Content
        }
    }
}

/// The engine: the target with its optional DSpark support model, the
/// tokenizer and the prompt format.
pub struct DeepSeekEngine {
    shared: Arc<Shared>,
    tokenizer: DeepSeekTokenizer,
    prompt: DeepSeekPrompt,
    info: EngineInfo,
    inventory: Inventory,
    max_context: u32,
    /// At most this many support tokens per DSpark cycle.
    max_draft_tokens: u32,
    /// What each session claims: its whole allocations and its
    /// demand-mapped rows at full context; `None` without state regions.
    claim: Option<SessionClaim>,
    /// The sessions the cache creates at load, and how many it created: once
    /// every one exists, the engine builds its F16 weight copies.
    sessions: usize,
    created: AtomicUsize,
    /// What component checkpoints depend on before the inventory's layout:
    /// the durable compatibility identity, or this process's.
    component_identity: Vec<u8>,
    /// Tells a lost GPU context from an ordinary failure.
    device_probe: DeviceProbe,
}

impl DeepSeekEngine {
    /// An engine over a loaded DS4 engine serving `max_context` tokens per
    /// session (`sessions` of them, each claiming `claim`), with the
    /// component cache's identity before the layout.
    pub fn new(
        engine: Engine,
        max_context: u32,
        max_draft_tokens: u32,
        sessions: usize,
        claim: Option<SessionClaim>,
        component_identity: Vec<u8>,
    ) -> Result<Self> {
        if component_identity.is_empty() {
            return Err(Error::invalid("invalid DeepSeek adapter configuration"));
        }
        let stages = engine.dspark.as_ref().map_or(0, |dspark| dspark.stages.len() as u32);
        let speculative = engine.dspark.is_some();
        let layout = Layout::new(Geometry::model(stages), max_context).map_err(Error::invalid)?;
        let inventory = continuation::inventory(&layout, speculative);
        let vocab = Arc::clone(&engine.vocab);
        let capacity = prefill_capacity(max_context) as usize;
        let info = EngineInfo {
            model_id: MODEL_SHAPE_NAME.into(),
            state_abi: STATE_ABI.into(),
            max_context,
            logit_width: vocab.len(),
            // The decodes between layer groups, batched ones and DSpark
            // verification included, use the engine's decode workspace
            // (`rocm_graph_yield_prefill`).
            step_tokens: capacity,
            // A step syncs at most one prompt chunk.
            pass_tokens: capacity,
            chunk_rows: capacity,
            tail_rows: 0,
            max_layer_groups: MAX_PREFILL_LAYER_GROUPS,
            max_batch: MAX_BATCH,
            incremental_text_is_exact: true,
            lookahead_rows: 0,
            in_pass_checkpoints: InPassCheckpoints::None,
            whole_images: false,
            // A session stays a valid continuation beside a selection the
            // host has not advanced: Gufo's runner needs no final advance,
            // with DSpark or without.
            pending_tokens: true,
            decode_in_rounds: speculative,
            retains_cancelled_prefill: false,
            prefill_rollback: false,
            prefill_alignment: 1,
            // Every decode width (`MAX_BATCH`).
            max_yield_decode_width: 0,
            preview_first_token: true,
            snapshots_in_device_heap: false,
            // Gufo's fixed 2 GiB: with the host's 512 MiB every request
            // grows the backing by a segment of state pages, and a growth
            // that waits for a running graph capture slows the decoders
            // beside it (DSpark serving against Gufo 0.36.0, paired rounds:
            // time to first token +2.3 %, three of eight rounds above 1.8 s;
            // with 2 GiB +0.2 to +1.7 %, four concurrent requests even), for
            // 1.5 GiB more RAM held when idle.
            ram_cache_warm_bytes: Some(2 << 30),
            // Gufo's 1 GiB, as for the 27B: concurrent requests capture more
            // than 512 MiB between prefills.
            ram_cache_short_grow_ahead_bytes: Some(1 << 30),
            transfers_per_session: false,
            // Passes and decodes end reading their logits after all queued
            // work, and restores synchronize: C++'s adapter copies settled.
            calls_end_settled: true,
        };
        let shared = Arc::new(Shared {
            counter_ratios: layout.geometry().counter_ratios(),
            geometry: layout.geometry().clone(),
            speculative,
            engine: Mutex::new(engine),
        });
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| runtime(format!("device probe: {e}")))?,
            tokenizer: DeepSeekTokenizer::new(Arc::clone(&vocab)),
            prompt: DeepSeekPrompt { vocab },
            info,
            inventory,
            max_context,
            max_draft_tokens,
            claim,
            sessions: sessions.max(1),
            created: AtomicUsize::new(0),
            component_identity,
            shared,
        })
    }

    /// The DS4 engine under its lock, for tests that read sessions.
    pub fn lock(&self) -> MutexGuard<'_, Engine> {
        lock(&self.shared.engine)
    }

    /// One DSpark cycle of `lanes` together (the C++ `DecodeBatch` of a
    /// cohort); `None` when a request was cancelled, which the batch rejects
    /// before any session moves, so the others can step alone.
    fn cohort(
        &self,
        lanes: &mut [RoundLane<'_, DeepSeekSession>],
    ) -> Result<Option<Vec<Result<Round>>>> {
        // Greedy and sampled requests share one cohort; requests without a
        // bridge keep the greedy verifier. Requested logprobs need the
        // bridge to observe every draw.
        let mut bridges: Vec<Option<DsparkSampler>> = lanes
            .iter()
            .map(|lane| {
                let config = lane.sampler.config();
                (!config.can_use_unmodified_argmax() || config.logprobs.is_some())
                    .then(|| DsparkSampler::new(lane.sampler))
            })
            .collect();
        let before: Vec<_> = lanes.iter().map(|lane| lane.state.session.dspark_stats()).collect();
        let emitted = {
            let mut engine = lock(&self.shared.engine);
            let mut items: Vec<DsparkItem<'_>> = lanes
                .iter_mut()
                .zip(bridges.iter_mut())
                .map(|(lane, bridge)| DsparkItem {
                    stop_at_eos: lane.stop_at_eos,
                    session: &mut lane.state.session,
                    max_tokens: lane.budget as usize,
                    max_draft_tokens: self.max_draft_tokens,
                    sampler: bridge.as_mut(),
                    emitted: Vec::new(),
                })
                .collect();
            match Session::dspark_step_batch(&mut engine, &mut items) {
                Ok(()) => {}
                Err(e) if e.interrupted => return Ok(None),
                Err(e) => {
                    return Err(runtime(format!("DeepSeek DSpark batch decode failed: {e}")));
                }
            }
            items.into_iter().map(|item| item.emitted).collect::<Vec<_>>()
        };
        let tokenizer = &self.tokenizer;
        let rounds = lanes
            .iter_mut()
            .zip(emitted)
            .zip(before.into_iter().zip(bridges))
            .map(|((lane, emitted), (before, bridge))| {
                if emitted.is_empty() {
                    return Err(runtime("DeepSeek DSpark batch produced no tokens"));
                }
                // Only the RNG returns to the request's sampler, and no
                // deferred draw (`set_rng_state`).
                if let Some(bridge) = &bridge {
                    lane.sampler.set_rng_state(bridge.rng_state());
                }
                lane.state.position = lane.state.session.position() as u32;
                let tokens = runner_tokens(&emitted)?;
                // The log probabilities the cycle's hook observed, one per
                // token up to the first stop, whose entry ends the step.
                let logprobs = match bridge.filter(|_| lane.sampler.config().logprobs.is_some()) {
                    Some(bridge) => {
                        let count = tokens
                            .iter()
                            .position(|&t| lane.stop_at_eos && tokenizer.is_stop(t))
                            .map_or(tokens.len(), |stop| stop + 1);
                        bridge.logprobs().get(..count).map(<[_]>::to_vec).ok_or_else(|| {
                            runtime("DeepSeek DSpark cycle lost a token's logprobs")
                        })?
                    }
                    None => Vec::new(),
                };
                let after = lane.state.session.dspark_stats();
                Ok(Round {
                    tokens,
                    logprobs,
                    pieces: Vec::new(),
                    verified: (after.steps - before.steps) as u32,
                    drafted: (after.support_drafted - before.support_drafted) as u32,
                    accepted: (after.support_accepted - before.support_accepted) as u32,
                    lookup: 0,
                    lookup_accepted: 0,
                })
            })
            .collect();
        Ok(Some(rounds))
    }
}

impl gufo_ext_llm::Engine for DeepSeekEngine {
    type State = DeepSeekSession;
    type Images = NoImages;

    fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// With demand-mapped compressed rows the sessions claim their worst
    /// case, and share those rows when not all fit at full context (Gufo
    /// #715). Otherwise (managed or whole allocations) a state claims
    /// nothing: without scratch bytes the host reserves none. The C++
    /// runner claims no resident bytes, nor does the host read them.
    fn resources(&self) -> EngineResources {
        EngineResources {
            resident_bytes: 0,
            state_bytes: self.claim.map_or(0, |claim| claim.session_bytes),
            scratch_bytes: self.claim.map(|_| 0),
            demand_mapped_bytes: self.claim.map(|claim| claim.demand_mapped_bytes),
            deferred_scratch_bytes: 0,
        }
    }

    fn tokenizer(&self) -> &dyn Tokenizer {
        &self.tokenizer
    }

    fn prompt_format(&self) -> &dyn PromptFormat<NoPromptContext> {
        &self.prompt
    }

    fn inventory(&self) -> &Inventory {
        &self.inventory
    }

    fn cache_identity(&self) -> Vec<u8> {
        self.component_identity.clone()
    }

    /// A session of the engine's context. Every session exists once the
    /// last one is created: the weight copies are built then, at load, not
    /// inside the first request (`BindComponentState`).
    fn new_state(&self) -> Result<DeepSeekSession> {
        let mut engine = lock(&self.shared.engine);
        let session = engine
            .create_session(self.max_context, self.shared.speculative)
            .map_err(|e| runtime(e.to_string()))?;
        if self.created.fetch_add(1, Ordering::AcqRel) + 1 == self.sessions {
            engine.build_weight_copies();
        }
        drop(engine);
        Ok(DeepSeekSession {
            session,
            position: 0,
            paused_end: None,
            restoring: None,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Syncs the session to the prompt up to the step's end: a frontier the
    /// prompt extends grows by the step, any other one is replaced by a
    /// prompt pass from the start (`ds4_session_sync`), in `layer_groups`
    /// groups.
    fn begin_pass(
        &self,
        state: &mut DeepSeekSession,
        input: PassInput<'_, NoImages>,
        layer_groups: usize,
    ) -> Result<PassProgress> {
        if !input.boundaries.is_empty() {
            return Err(Error::logic("DeepSeek does not support in-pass checkpoints"));
        }
        let end = state.position as usize + input.tokens.len();
        let prefix = input
            .prompt
            .get(..end)
            .ok_or_else(|| Error::logic("DeepSeek prefill step is outside its prompt"))?;
        let prefix = engine_tokens(prefix)?;
        let progress = {
            let mut engine = lock(&self.shared.engine);
            state.session.begin_sync(&mut engine, &prefix, layer_groups.max(1))
        };
        state.finish_pass(progress, end as u32)
    }

    fn resume_pass(&self, state: &mut DeepSeekSession) -> Result<PassProgress> {
        let end = state
            .paused_end
            .take()
            .ok_or_else(|| Error::logic("DeepSeek state has no paused prefill pass"))?;
        let progress = {
            let mut engine = lock(&self.shared.engine);
            state.session.resume_sync(&mut engine)
        };
        state.finish_pass(progress, end)
    }

    /// One token per session (`ds4_session_eval`), two to eight as one
    /// batch (`ds4_sessions_eval_batch`). A batch with a cancelled request
    /// is rejected before any session moves: each session then advances
    /// alone, so only the cancelled request fails (`AdvanceBatch`).
    fn decode(&self, lanes: &mut [DecodeLane<'_, DeepSeekSession>]) -> Vec<Result<()>> {
        let n = lanes.len();
        let tokens = match engine_tokens(&lanes.iter().map(|lane| lane.token).collect::<Vec<_>>()) {
            Ok(tokens) => tokens,
            Err(error) => return vec![Err(error); n],
        };
        let mut engine = lock(&self.shared.engine);
        let alone = |engine: &mut Engine, lane: &mut DecodeLane<'_, DeepSeekSession>, token| {
            lane.state
                .session
                .eval(engine, token)
                .map_err(|e| runtime(format!("DeepSeek decode failed: {e}")))?;
            lane.state.position += 1;
            Ok(())
        };
        if let [lane] = lanes {
            return vec![alone(&mut engine, lane, tokens[0])];
        }
        let batch = {
            let mut items: Vec<(&mut Session, i32)> = lanes
                .iter_mut()
                .zip(&tokens)
                .map(|(lane, &token)| (&mut lane.state.session, token))
                .collect();
            Session::eval_batch(&mut engine, &mut items)
        };
        match batch {
            Ok(()) => lanes
                .iter_mut()
                .map(|lane| {
                    lane.state.position += 1;
                    Ok(())
                })
                .collect(),
            Err(e) if e.interrupted => lanes
                .iter_mut()
                .zip(tokens)
                .map(|(lane, token)| alone(&mut engine, lane, token))
                .collect(),
            Err(e) => vec![Err(runtime(format!("DeepSeek batch decode failed: {e}"))); n],
        }
    }

    fn speculation(&self) -> Option<&dyn Speculation<DeepSeekSession>> {
        self.shared.speculative.then_some(self as &dyn Speculation<DeepSeekSession>)
    }

    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T {
        f(lock(&self.shared.engine).backend.stream())
    }

    fn try_with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> Option<T> {
        match self.shared.engine.try_lock() {
            Ok(engine) => Some(f(engine.backend.stream())),
            Err(TryLockError::Poisoned(engine)) => Some(f(engine.into_inner().backend.stream())),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn poll_device(&self) -> text::DeviceStatus {
        match self.device_probe.poll() {
            DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
            DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
            DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
        }
    }
}

/// DSpark cycles: each emits the target-known anchor plus the accepted tail
/// the support model drafted after it, every emitted token evaluated but a
/// stop token; requests decoding together draft and verify as one cohort.
impl Speculation<DeepSeekSession> for DeepSeekEngine {
    fn max_tokens(&self) -> u32 {
        MAX_CYCLE_TOKENS
    }

    fn round_rows(&self) -> usize {
        DSPARK_WRITE_ROWS
    }

    fn concurrency(&self) -> Concurrency {
        Concurrency::Shared
    }

    /// A cohort with a cancelled request steps its requests alone instead
    /// of failing its peers; the cancelled one fails.
    fn rounds(&self, lanes: &mut [RoundLane<'_, DeepSeekSession>]) -> Vec<Result<Round>> {
        let cancelled = || Err(runtime("DeepSeek DSpark decode cancelled"));
        match self.cohort(lanes) {
            Ok(Some(rounds)) => rounds,
            Ok(None) if lanes.len() == 1 => vec![cancelled()],
            Ok(None) => lanes
                .iter_mut()
                .map(|lane| match self.cohort(std::slice::from_mut(lane)) {
                    Ok(Some(mut rounds)) => rounds
                        .pop()
                        .unwrap_or_else(|| Err(runtime("DeepSeek DSpark cycle lost a round"))),
                    Ok(None) => cancelled(),
                    Err(error) => Err(error),
                })
                .collect(),
            Err(error) => lanes.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    /// The first token, drawn from the frontier with a copy of the
    /// request's sampler as the C++ runner's `PreviewFirstToken` draws it;
    /// the first cycle draws its anchor the same way.
    fn preview(&self, lane: &mut RoundLane<'_, DeepSeekSession>) -> Result<Option<Round>> {
        let logits = lane.state.session.logits().ok_or_else(|| {
            runtime("DeepSeek token preview failed: session has no valid checkpoint")
        })?;
        let token = lane.sampler.sample(logits)?;
        let logprobs = collect_logprobs(logits, token, lane.sampler.config().logprobs)?;
        Ok(Some(Round {
            tokens: vec![token],
            logprobs: logprobs.into_iter().collect(),
            ..Round::default()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_round_trip_in_any_pieces() {
        let values: Vec<f32> = (0..9).map(|i| i as f32 * 1.25 - 3.0).collect();
        let all: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
        for split in [0, 1, 2, 5, 17, 35, 36] {
            let mut restored = vec![0.0f32; 9];
            store_f32_bytes(&mut restored, split, &all[split..]);
            store_f32_bytes(&mut restored, 0, &all[..split]);
            assert_eq!(restored, values);
            let mut piece = vec![0; 36 - split];
            load_f32_bytes(&values, split, &mut piece);
            assert_eq!(piece, all[split..]);
        }
        for (offset, len) in [(1, 2), (2, 1), (3, 6), (5, 22), (6, 0)] {
            let mut piece = vec![0; len];
            load_f32_bytes(&values, offset, &mut piece);
            assert_eq!(piece, all[offset..offset + len]);
        }
    }
}
