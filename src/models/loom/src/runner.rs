//! Loom model packages as Gufo text models (`loom_runner.cpp`).
//!
//! A fetched Loom package (model.json, its compiled programs and parameters)
//! runs through the ordinary step contract, [`TextModelRunner`]. The server,
//! scheduler, component cache, sampler policy and parsers stay in charge;
//! Loom supplies the model's kernels, chat program, tokenizer, output parser
//! and drafter through libloom_text_embed:
//!
//! - Each session slot is one resident Loom row. Gufo decides which sessions
//!   step together; one decode batch is one packed Loom epoch, and a package
//!   with a drafter decodes several verified tokens per step.
//! - The component cache keeps Loom row checkpoints: a capture pins the
//!   row's exact state on device (pages shared copy-on-write), a restore puts
//!   it into any row, and evicting the cache entry releases it.
//! - Output is read with the package's own chat program, as loom-serve reads
//!   it, and streamed in one canonical markup: reasoning inside
//!   `<think>...</think>`, answers as text, tool calls as `<tool_call>` JSON
//!   blocks. The server's parsers then serve every endpoint.
//!
//! Sampling runs on device with the package's sampler (temperature, top-k,
//! top-p, seed). Grammars, logprobs, min-p and penalties need the logit row,
//! which a package that declares `llm.logits` returns when it is loaded with
//! the capability (always, when it declares it): a request that needs them
//! is marked `"logits": true` for the package, every selection of its row
//! leaves the full row, and the token is chosen here with the request's
//! [`SamplerState`] and fed back through the epoch (`decode_batch_tokens`).
//! Every other request, and every package without the capability, keeps
//! the device path unchanged.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use gufo_cache::ResourceLedger;
use gufo_core::json_constraint::{ConstraintVocabulary, Piece, ToolFormat, ToolSyntax};
use gufo_core::sampling::{SamplerState, SamplingConfig, collect_logprobs};
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatRole, ComponentCacheResources, ContinuationInputPrefix, Error,
    InitialOutputState, ReasoningMarkup, ReasoningTags, Result, TextDecodeSelection,
    TextDecodeStep, TextExecutionPlan, TextModelRunner, TextPrefillStep, TextPreparedPrompt,
    TextRunnerAdvance, TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor,
    TextRunnerResourceClaim, TextSchedulingProfile, Token, ToolChoice,
};
use gufo_loom_embed::{MemoryInfo, TextEmbed};
use sha2::{Digest as _, Sha256};

use crate::cache::{ImageLayout, cache_resources};
use crate::chat::{chat_body, sampling_body, tool_markup};
use crate::dialect::{NativeDialect, native_dialect_of};
use crate::model::{CHECKPOINTS, Inner, LoomModel, LoomOptions, check};
use crate::state::{HostNext, LoomPromptContext, LoomState};

/// Tokens of slack a row reserves beyond what a step needs.
const EXTENT_SLACK: u64 = 1024;
/// Marker blocks plus the cache's per-slot metadata.
const HOST_CACHE_BYTES: usize = 8 << 20;
/// Bytes of text one output call may return beyond its input.
const TEXT_BUFFER: usize = 1 << 16;
/// Recently prepared prompts whose reasoning state is remembered.
const RECENT_PROMPTS: usize = 32;
/// Raw bytes of output kept to see a lazy call marker.
const TAIL_BYTES: usize = 160;

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(haystack.len());
    }
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

fn trimmed(text: &[u8]) -> &[u8] {
    text.trim_ascii()
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn to_token(token: i32) -> Token {
    token as Token
}

fn to_loom(token: Token) -> i32 {
    token as i32
}

/// A string kept for the process: reasoning markers come from the package,
/// and the runner interface publishes them as `&'static str`.
fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

/// The Loom runner over the embed handle `E` (the runtime, or a test's
/// fake).
pub struct LoomRunner<E: TextEmbed> {
    model: Arc<LoomModel<E>>,
    /// `--context`, at most the package's own context.
    max_context: u32,
    rows: u32,
    width: u32,
    ram_cache_bytes: usize,
    images: Option<ImageLayout>,
    memory: MemoryInfo,
    /// Logits load only: the model's own call syntax and reasoning markers,
    /// and whether grammars may run around its reasoning at all.
    native: NativeDialect,
    reasoning_ok: bool,
    /// The grammar's reasoning markers without and with a response format.
    grammar_markers: Option<(ReasoningMarkup, ReasoningMarkup)>,
}

impl<E: TextEmbed> LoomRunner<E> {
    /// Opens the package of `options` on `runtime` and prepares the runner.
    pub fn open<R: gufo_loom_embed::Runtime<Embed = E>>(
        runtime: &R,
        options: &LoomOptions,
    ) -> Result<Self> {
        let model = Arc::new(LoomModel::open(runtime, options)?);
        Self::new(model, options)
    }

    fn new(model: Arc<LoomModel<E>>, options: &LoomOptions) -> Result<Self> {
        let info = model.info().clone();
        let max_context = if options.max_context == 0 {
            info.context_capacity
        } else {
            options.max_context.min(info.context_capacity)
        };
        let rows = info.rows.max(1);
        let width = info.max_epoch_spans.min(rows).max(1);
        let mut images = None;
        if options.disk_cache {
            // A disk tier persists what the RAM tier holds, so entries become
            // portable checkpoint images instead of named device checkpoints.
            let layout = model.lock().embed.image_layout();
            let rows_per_page =
                ImageLayout::rows_per_page(layout.page_bytes as usize, layout.block_size as usize);
            match rows_per_page {
                Some(rows_per_page) if layout.supported && layout.page_bytes > 0 => {
                    images = Some(ImageLayout {
                        block_size: layout.block_size,
                        fixed_bytes: layout.fixed_bytes as usize,
                        page_bytes: layout.page_bytes as usize,
                        rows_per_page,
                    });
                }
                _ => eprintln!(
                    "loom: this preset's state cannot be saved as images; the prompt cache stays \
                     in device memory"
                ),
            }
        }
        let mut runner = Self {
            model,
            max_context,
            rows,
            width,
            ram_cache_bytes: options.ram_cache_bytes,
            images,
            memory: MemoryInfo::default(),
            native: NativeDialect::default(),
            reasoning_ok: false,
            grammar_markers: None,
        };
        let close = runner.discover_reasoning_close();
        let source = if close.is_empty() {
            "probe"
        } else {
            "template"
        };
        runner.model.lock().close_tokens = close;
        if runner.model.lock().close_tokens.is_empty() {
            runner.probe_reasoning_close();
        }
        let mut inner = runner.model.lock();
        // Every session's KV comes from one pool that Loom pages itself,
        // sized for each session's full context.
        runner.memory = inner.embed.memory();
        let gib = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
        eprintln!(
            "loom: device memory {:.1} GiB, KV pool {:.1} GiB of it ({} tokens shared by {} \
             sessions)",
            gib(runner.memory.device_bytes),
            gib(runner.kv_bytes()),
            runner.memory.state_tokens,
            runner.rows
        );
        let close_text = if inner.close_tokens.is_empty() {
            None
        } else {
            let tokens = inner.close_tokens.clone();
            Some(decode_locked(&mut inner, &tokens)?)
        };
        eprintln!(
            "loom: reasoning close {} ({source})",
            close_text.as_ref().map_or_else(
                || "unknown; reasoning budgets are not enforced".to_owned(),
                |text| format!("'{}'", String::from_utf8_lossy(text))
            )
        );
        if runner.model.logits().enabled {
            // Host sampling applies grammars to the model's own tokens, so
            // they must be written in the dialect the model speaks, which the
            // package's llm_config.json names. Without it, tool grammars stay
            // off.
            if let Some(chat) = runner.model.chat_config() {
                runner.native = native_dialect_of(chat);
                runner.reasoning_ok = true;
            } else {
                runner.reasoning_ok = close_text
                    .as_ref()
                    .is_none_or(|text| trimmed(text) == b"</think>");
            }
            let native = &runner.native;
            eprintln!(
                "loom: logits on ({} floats per row); native tool calls: {}{}; reasoning \
                 markers: {}",
                runner.model.logits().width,
                if native.tools.is_some() {
                    "grammar available"
                } else {
                    "no grammar"
                },
                if native.known {
                    format!(" ({})", native.call_format)
                } else {
                    " (undeclared)".to_owned()
                },
                if !runner.reasoning_ok {
                    "differ: grammars stay off".to_owned()
                } else if native.reasoning_open.is_empty() {
                    "none".to_owned()
                } else {
                    format!(
                        "'{}' ... '{}'",
                        native.reasoning_open, native.reasoning_close
                    )
                }
            );
            if native.known {
                runner.grammar_markers = Some(if native.reasoning_open.is_empty() {
                    // No reasoning phase.
                    let markup = ReasoningMarkup {
                        start: "",
                        end: "</think>",
                        model_opens: false,
                    };
                    (markup, markup)
                } else {
                    let start = leak(native.reasoning_open.clone());
                    let close = format!("{}{}", native.reasoning_close, native.after_reasoning);
                    let answer = format!("{close}{}", native.answer_channel);
                    (
                        ReasoningMarkup {
                            start,
                            end: leak(close),
                            model_opens: true,
                        },
                        ReasoningMarkup {
                            start,
                            end: leak(answer),
                            model_opens: true,
                        },
                    )
                });
            }
        }
        drop(inner);
        Ok(runner)
    }

    /// The opened package.
    pub fn model(&self) -> &Arc<LoomModel<E>> {
        &self.model
    }

    /// Whether tool requests get a grammar in this package's own call
    /// syntax (logits load only).
    pub fn native_tool_grammar(&self) -> bool {
        self.native.tools.is_some()
    }

    /// Device bytes of the KV pool's pages.
    fn kv_bytes(&self) -> u64 {
        if self.memory.block_size == 0 {
            return 0;
        }
        self.memory.state_tokens / u64::from(self.memory.block_size) * self.memory.page_bytes
    }

    /// The host cache's metadata: its fixed share, and the token history
    /// each retained checkpoint keeps, so long contexts in every session do
    /// not exhaust it.
    fn metadata_bytes(&self) -> usize {
        HOST_CACHE_BYTES + CHECKPOINTS * self.max_context as usize * 8
    }

    /// Host bytes the RAM tier may hold as images: `--cache-ram-bytes`, or
    /// room for a few full-context images.
    fn image_cache_bytes(&self) -> usize {
        if self.ram_cache_bytes > 0 {
            return self.ram_cache_bytes;
        }
        let Some(layout) = &self.images else {
            return 0;
        };
        let block = layout.block_size.max(1) as usize;
        let pages = (self.model.info().context_capacity as usize).div_ceil(block);
        (4 * (layout.private_bytes() + pages * layout.page_bytes)).clamp(1 << 30, 16 << 30)
    }

    fn model_id(&self) -> &str {
        &self.model.info().model_id
    }

    /// Renders `request` with the package's chat program; with `next_turn`,
    /// also renders the next turn to find the stable cache prefix
    /// (`PrepareWith`).
    fn prepare_with(
        &self,
        request: &ChatRequest,
        next_turn: bool,
    ) -> Result<TextPreparedPrompt<LoomPromptContext<E>>> {
        let mut body = chat_body(self.model_id(), request, true);
        let key = sha256(body.as_bytes());
        let capacity = self.model.info().context_capacity as usize;
        let mut inner = self.model.lock();
        let mut prepared = inner
            .embed
            .chat_prepare(body.as_bytes(), Some(capacity), true);
        if prepared.is_err() && request.reasoning.effort.is_some() {
            // A package without this effort level: other runners ignore an
            // effort they do not support, so render without it.
            body = chat_body(self.model_id(), request, false);
            prepared = inner
                .embed
                .chat_prepare(body.as_bytes(), Some(capacity), true);
        }
        let prepared =
            prepared.map_err(|error| Error::invalid(format!("loom: {}", error.message())))?;
        let request_handle = prepared
            .request
            .ok_or_else(|| Error::runtime("loom: the runtime returned no request"))?;
        let tokens = prepared.tokens;
        let opens_reasoning = opens_reasoning_locked(&mut inner, &tokens)?;
        remember_reasoning(&mut inner, key, opens_reasoning);
        // Automatic tool use stays on the device where a lazy grammar cannot
        // follow the model (Glimmer's and harmony's headers).
        let lazy_ambiguous = (self.native.atem || self.native.call_format == "harmony")
            && request.tool_choice == ToolChoice::Auto;
        let constraint_ok = self.model.logits().enabled
            && self.reasoning_ok
            && (request.tools.is_empty() || (self.native.tools.is_some() && !lazy_ambiguous));
        let reasoning_budget = request
            .reasoning
            .budget_tokens
            .filter(|_| !inner.close_tokens.is_empty());
        let media = inner.embed.request_media(&request_handle);
        let mut images = Vec::new();
        let mut cache_prefixes = Vec::new();
        let mut identity = Vec::new();
        if !media.is_empty() {
            // Image rows are placeholders in token space: each prefix carries
            // the identity of the images before it, so cached state never
            // crosses different images.
            for (index, image) in request.messages.iter().flat_map(|m| &m.images).enumerate() {
                if let Some(&(offset, count)) = media.get(index) {
                    cache_prefixes.push(ContinuationInputPrefix {
                        token_count: offset as usize,
                        identity: identity.clone(),
                    });
                    images.push((offset as usize, count as usize));
                }
                identity.extend_from_slice(&sha256(image.bytes.as_slice()));
            }
        }
        drop(inner);
        let context = LoomPromptContext {
            _model: self.model.clone(),
            request: request_handle,
            images,
            projected: false.into(),
            reasoning_budget,
            opens_reasoning,
            constraint_ok,
            lazy_open: self
                .native
                .tools
                .as_ref()
                .map(|tools| tools.open.as_bytes().to_vec())
                .unwrap_or_default(),
            lazy_tools: !request.tools.is_empty()
                && request.response_format.is_none()
                && request.tool_choice == ToolChoice::Auto,
            cache_identity: identity,
            cache_prefixes,
        };
        // The next turn renders this conversation plus the answer and a new
        // user message. Where that rendering departs from this prompt, the
        // assistant framing begins: the cache checkpoints before it so the
        // next turn reuses all earlier work, whatever the template.
        let mut stable = 0;
        if next_turn && !request.messages.is_empty() {
            let mut next = request.clone();
            next.messages
                .push(ChatMessage::new(ChatRole::Assistant, "\u{1}"));
            next.messages
                .push(ChatMessage::new(ChatRole::User, "\u{1}"));
            let next_body = chat_body(self.model_id(), &next, true);
            let rendered =
                self.model
                    .lock()
                    .embed
                    .chat_prepare(next_body.as_bytes(), Some(capacity), false);
            if let Ok(rendered) = rendered {
                stable = tokens
                    .iter()
                    .zip(&rendered.tokens)
                    .take_while(|(a, b)| a == b)
                    .count();
            }
        }
        let count = tokens.len();
        Ok(TextPreparedPrompt {
            tokens: tokens.into_iter().map(to_token).collect(),
            context: Some(Arc::new(context)),
            cache_prefix_tokens: if stable < count { stable } else { 0 },
        })
    }

    /// Whether this request's state can take a grammar: logits are on and
    /// its context allows one.
    fn can_constrain(&self, state: &LoomState<E>) -> bool {
        self.model.logits().enabled && state.context.as_ref().is_some_and(|c| c.constraint_ok)
    }

    /// Whether this request samples on the host when it needs to: logits are
    /// on and it has a grammar this package can take, or controls the
    /// device lacks (`HostedLocked`).
    fn hosted(&self, state: &mut LoomState<E>, config: &SamplingConfig) -> bool {
        if !state.hosted_known {
            state.hosted_known = true;
            state.hosted = self.model.logits().enabled
                && ((config.constraint.is_some() && self.can_constrain(state))
                    || static_need(config));
        }
        state.hosted
    }

    /// Binds the request's sampling (with the row's logits flag).
    fn bind_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        config: &SamplingConfig,
    ) -> Result<()> {
        let body = sampling_body(
            self.model_id(),
            config,
            state.flag && self.model.logits().enabled,
        );
        if body != state.bound {
            let prepared = check(
                inner.embed.chat_prepare(body.as_bytes(), None, true),
                "sampling options",
            )?;
            let request = prepared
                .request
                .ok_or_else(|| Error::runtime("loom: sampling options: no request"))?;
            check(inner.embed.row_bind(state.row(), &request), "bind sampling")?;
            state.bound = body;
        }
        Ok(())
    }

    /// Binds the request's sampling and consumes a deferred prompt token
    /// (`PrepareLocked`).
    fn prepare_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        sampler: &mut SamplerState,
    ) -> Result<()> {
        // Without the logits capability (or a grammar this package's tokens
        // can take) the package samples on device and its parser reads the
        // output.
        if !self.can_constrain(state) && !state.unconstrained {
            *sampler = sampler.without_constraint();
            state.unconstrained = true;
        }
        self.ensure_extent_locked(inner, state, 2)?;
        let hosted = self.hosted(state, sampler.config());
        let consuming = state.deferred.is_some();
        // The epoch that consumes the prompt's last token makes the first
        // selection: it leaves its logits when the host will pick it.
        if hosted && consuming {
            state.flag = need(state, sampler)?;
        }
        let config = sampler.config().clone();
        self.bind_locked(inner, state, &config)?;
        if let Some(token) = state.deferred.take() {
            check(inner.embed.row_prefill(state.row(), &[token]), "prefill")?;
            if hosted {
                if state.flag {
                    self.sample_next_locked(inner, state, sampler)?;
                } else {
                    state.next = None;
                }
            }
        }
        Ok(())
    }

    /// Chooses the row's pending selection from its logit row with the
    /// request's sampler state; the draw's RNG state is kept so the real
    /// sampler, which has not drawn, continues the same stream.
    fn sample_next_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        sampler: &mut SamplerState,
    ) -> Result<()> {
        let vocabulary = usize::try_from(inner.embed.vocabulary_size()).unwrap_or(0);
        let width = self.model.logits().width as usize;
        state.logits.clear();
        state.logits.resize(width.max(vocabulary), -3e38);
        check(
            inner
                .embed
                .row_logits(state.row(), &mut state.logits[..width]),
            "logits",
        )?;
        // Ids the head has no row for stay at the padding value; ids past
        // the tokenizer are not tokens.
        let row = &state.logits[..vocabulary];
        let token = sampler.sample(row)?;
        let stop = state.stop_at_eos && inner.embed.is_stop_token(to_loom(token));
        state.next = Some(HostNext {
            token,
            stop,
            rng: sampler.rng_state(),
            logprobs: collect_logprobs(row, token, sampler.config().logprobs)?,
        });
        Ok(())
    }

    /// The row's pending selection: the host's when it chose one from the
    /// logits (the sampler then continues the draw's RNG stream), else the
    /// device's.
    fn selection_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        sampler: Option<&mut SamplerState>,
    ) -> Result<TextDecodeSelection> {
        if let Some(next) = state.next.take() {
            if let Some(sampler) = sampler {
                sampler.set_rng_state(next.rng);
            }
            if next.stop {
                return Ok(TextDecodeSelection {
                    stop: true,
                    token: next.token,
                    piece: Vec::new(),
                    logprobs: next.logprobs,
                });
            }
            return Ok(TextDecodeSelection {
                stop: false,
                token: next.token,
                piece: self.piece_locked(inner, state, to_loom(next.token))?,
                logprobs: next.logprobs,
            });
        }
        let token = to_token(inner.embed.row_token(state.row()));
        if state.stop_at_eos && inner.embed.row_is_eos(state.row()) {
            return Ok(TextDecodeSelection {
                stop: true,
                token,
                ..TextDecodeSelection::default()
            });
        }
        Ok(TextDecodeSelection {
            token,
            piece: self.piece_locked(inner, state, to_loom(token))?,
            ..TextDecodeSelection::default()
        })
    }

    fn advance_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        token: Token,
    ) -> Result<()> {
        // A forced token (reasoning budget) replaces whatever the host
        // chose; the next selection comes from the device.
        state.next = None;
        state.snapshot = None;
        self.ensure_extent_locked(inner, state, 2)?;
        if state.deferred.is_none() && to_token(inner.embed.row_token(state.row())) == token {
            check(inner.embed.row_decode(state.row()), "decode")?;
        } else {
            // A token other than the pending selection replaces it, after
            // any prompt token still deferred.
            let mut input = Vec::with_capacity(2);
            input.extend(state.deferred.take());
            input.push(to_loom(token));
            check(inner.embed.row_prefill(state.row(), &input), "advance")?;
        }
        commit(state);
        Ok(())
    }

    /// Consumes the token the host chose (`select_next`/`advance` flow): the
    /// epoch leaves the next logit row when the host needs it, and the host
    /// picks the next selection right away.
    fn advance_hosted_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        token: Token,
    ) -> Result<()> {
        self.ensure_extent_locked(inner, state, 2)?;
        let Some(mut probe) = state.snapshot.take() else {
            return Err(Error::logic("loom advance without a selection"));
        };
        probe.accept(token)?;
        state.flag = need(state, &probe)?;
        let config = probe.config().clone();
        self.bind_locked(inner, state, &config)?;
        let row = state.row();
        match state.deferred.take() {
            None => check(
                inner.embed.decode_batch_tokens(&[row], &[to_loom(token)]),
                "decode",
            )?,
            Some(deferred) => check(
                inner.embed.row_prefill(row, &[deferred, to_loom(token)]),
                "advance",
            )?,
        }
        commit(state);
        if state.flag {
            self.sample_next_locked(inner, state, &mut probe)?;
        } else {
            state.next = None;
        }
        Ok(())
    }

    /// Text this token settles: decoded by the row's streaming
    /// detokenizer, then read by the request's output reader into canonical
    /// markup (`PieceLocked`).
    fn piece_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        token: i32,
    ) -> Result<Vec<u8>> {
        let key = (state.generated, token);
        if state.piece_key == Some(key) {
            return Ok(state.piece.clone());
        }
        if state
            .piece_key
            .is_some_and(|(generated, _)| generated == key.0)
        {
            return Err(Error::logic(
                "loom selection changed before it was consumed",
            ));
        }
        let raw = check(
            inner.embed.decoder_feed(&mut state.decoder, &[token], 256),
            "decode",
        )?;
        state.tail.extend_from_slice(&raw);
        if state.tail.len() > TAIL_BYTES {
            state.tail.drain(..state.tail.len() - TAIL_BYTES);
        }
        state.piece_key = Some(key);
        let mut piece = output_locked(inner, state, &raw, false)?;
        // The prompt opened reasoning and the model closed it at once: the
        // output reader consumed the close as framing, so restore it for the
        // parser, which reads this response as reasoning until a close.
        if !state.emitted && !piece.is_empty() {
            state.emitted = true;
            if state.reasoning
                && !piece.starts_with(b"<think>")
                && find(&piece, b"</think>").is_none()
            {
                piece.splice(0..0, b"</think>".iter().copied());
            }
        }
        state.produced = true;
        if inner.close_tokens.is_empty()
            && let Some(context) = state.context.clone()
        {
            learn_close_locked(inner, &context.request);
        }
        // Track reasoning from the canonical markers the reader emits.
        let open = rfind(&piece, b"<think>");
        let close = rfind(&piece, b"</think>");
        if open.is_some() || close.is_some() {
            state.reasoning = match (open, close) {
                (Some(open), Some(close)) => open > close,
                (Some(_), None) => true,
                _ => false,
            };
        }
        if state.reasoning {
            state.reasoning_tokens += 1;
        }
        state.piece = piece.clone();
        Ok(piece)
    }

    /// Ends the response when the next selection is EOS or the token budget
    /// is spent: releases withheld text and the parsed tool calls.
    fn finish_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        step: &mut TextDecodeStep,
        remaining: usize,
    ) -> Result<()> {
        if state.flushed || step.selections.is_empty() {
            return Ok(());
        }
        let Some(context) = state.context.clone() else {
            return Ok(());
        };
        let eos = match &state.next {
            Some(next) => next.stop,
            None => state.stop_at_eos && inner.embed.row_is_eos(state.row()),
        };
        let spent = step.selections.len() >= remaining;
        if !eos && !spent {
            return Ok(());
        }
        let mut tail = output_locked(inner, state, b"", true)?;
        if let Ok(json) = inner
            .embed
            .output_tools(&context.request, !eos, TEXT_BUFFER)
        {
            tail.extend_from_slice(tool_markup(&String::from_utf8_lossy(&json)).as_bytes());
        }
        state.flushed = true;
        if let Some(last) = step.selections.last_mut() {
            last.piece.extend_from_slice(&tail);
        }
        Ok(())
    }

    /// Grows the row's reservation before a step that consumes `step`
    /// tokens.
    fn ensure_extent_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        step: u64,
    ) -> Result<()> {
        let row = state.row();
        let position = inner.embed.row_position(row) + u64::from(state.deferred.is_some());
        if position + step <= inner.embed.row_extent(row) {
            return Ok(());
        }
        let extent = u64::from(self.max_context).min(position + step + EXTENT_SLACK);
        if position + step > extent {
            return Err(Error::length("loom row reached the context capacity"));
        }
        if !reserve_locked(inner, |embed| embed.row_extend(row, extent))? {
            return Err(gufo_cache::Error::Exhausted.into());
        }
        // The reservation restarted the request; bind its sampling again.
        state.bound.clear();
        Ok(())
    }

    fn reset_row_locked(&self, inner: &mut Inner<E>, state: &mut LoomState<E>) -> Result<()> {
        inner.embed.row_end(state.row());
        check(inner.embed.row_reset(state.row()), "reset")?;
        state.position = 0;
        state.deferred = None;
        state.stale = false;
        state.generation += 1;
        state.bound.clear();
        state.reset_host();
        Ok(())
    }

    /// Forces the reasoning close once the request's budget is spent.
    fn close_reasoning_locked(
        &self,
        inner: &mut Inner<E>,
        state: &mut LoomState<E>,
        step: &mut TextDecodeStep,
        remaining: usize,
    ) -> Result<bool> {
        let budget = state.context.as_ref().and_then(|c| c.reasoning_budget);
        let Some(budget) = budget else {
            return Ok(false);
        };
        if state.budget_closed || !state.reasoning || state.reasoning_tokens < budget {
            return Ok(false);
        }
        state.budget_closed = true;
        for token in inner.close_tokens.clone() {
            if step.selections.len() >= remaining {
                break;
            }
            let piece = self.piece_locked(inner, state, token)?;
            step.selections.push(TextDecodeSelection {
                token: to_token(token),
                piece,
                ..TextDecodeSelection::default()
            });
            self.advance_locked(inner, state, to_token(token))?;
        }
        self.finish_locked(inner, state, step, remaining)?;
        Ok(true)
    }

    /// The package's reasoning close marker: render an earlier turn with
    /// known reasoning and answer, and read what the chat program puts
    /// between them; else compare the generation prompt with thinking on and
    /// off (`DiscoverReasoningClose`).
    fn discover_reasoning_close(&self) -> Vec<i32> {
        const THOUGHT: &[u8] = b"Q7reasoning9";
        const ANSWER: &[u8] = b"Q7answer9";
        let capacity = self.model.info().context_capacity as usize;
        let render = |request: &ChatRequest| -> Option<Vec<u8>> {
            let body = chat_body(self.model_id(), request, true);
            let mut inner = self.model.lock();
            let tokens = inner
                .embed
                .chat_prepare(body.as_bytes(), Some(capacity), false)
                .ok()?
                .tokens;
            decode_locked(&mut inner, &tokens).ok()
        };
        let tokenize = |close: &[u8]| -> Option<Vec<i32>> {
            self.model
                .lock()
                .embed
                .tokenize(close, true, close.len() + 16)
                .ok()
        };
        for trailing_user in [false, true] {
            let mut request = ChatRequest::new(vec![
                ChatMessage::new(ChatRole::User, "Hi."),
                ChatMessage {
                    thought: String::from_utf8_lossy(THOUGHT).into_owned(),
                    ..ChatMessage::new(ChatRole::Assistant, String::from_utf8_lossy(ANSWER))
                },
            ]);
            if trailing_user {
                request
                    .messages
                    .push(ChatMessage::new(ChatRole::User, "Thanks."));
            }
            request.reasoning.enabled = Some(true);
            let Some(text) = render(&request) else {
                continue;
            };
            let (Some(thought), Some(answer)) = (find(&text, THOUGHT), find(&text, ANSWER)) else {
                continue;
            };
            if answer <= thought + THOUGHT.len() {
                continue;
            }
            let close = &text[thought + THOUGHT.len()..answer];
            if close.iter().all(|byte| b" \t\r\n".contains(byte)) {
                continue;
            }
            if let Some(tokens) = tokenize(close) {
                return tokens;
            }
        }
        // Templates that drop earlier reasoning: the generation prompt with
        // thinking off adds the close to the one with thinking on.
        let mut rendered = [Vec::new(), Vec::new()];
        for (on, slot) in rendered.iter_mut().enumerate() {
            let mut request = ChatRequest::new(vec![ChatMessage::new(ChatRole::User, "Hi.")]);
            request.reasoning.enabled = Some(on == 1);
            let Some(text) = render(&request) else {
                return Vec::new();
            };
            *slot = text;
        }
        let [off, on] = rendered;
        if on.len() >= off.len() || !off.starts_with(&on) {
            return Vec::new();
        }
        let close = &off[on.len()..];
        if find(close, b"</").is_none() && find(close, b"<|").is_none() {
            return Vec::new();
        }
        tokenize(close).unwrap_or_default()
    }

    /// Packages whose templates show neither a reasoning close nor a way to
    /// turn reasoning off: learn the close from one short greedy generation
    /// at load (`ProbeReasoningClose`).
    fn probe_reasoning_close(&self) {
        const PROBE_TOKENS: usize = 768;
        let mut request = ChatRequest::new(vec![ChatMessage::new(
            ChatRole::User,
            "What is 2+2? Answer briefly.",
        )]);
        request.reasoning.enabled = Some(true);
        let body = chat_body(self.model_id(), &request, true);
        let capacity = self.model.info().context_capacity as usize;
        let mut inner = self.model.lock();
        let Ok(prepared) = inner
            .embed
            .chat_prepare(body.as_bytes(), Some(capacity), true)
        else {
            return;
        };
        let Some(handle) = prepared.request else {
            return;
        };
        let count = prepared.tokens.len();
        let extent = (capacity as u64).min((count + PROBE_TOKENS + 1) as u64);
        let Ok(mut decoder) = inner.embed.decoder_open() else {
            return;
        };
        if count == 0
            || count + PROBE_TOKENS >= capacity
            || !inner
                .embed
                .row_begin(0, Some(&handle), extent, true)
                .unwrap_or(false)
        {
            return;
        }
        if inner.embed.row_prefill(0, &prepared.tokens).is_ok() {
            for _ in 0..PROBE_TOKENS {
                if !inner.close_tokens.is_empty() || inner.embed.row_is_eos(0) {
                    break;
                }
                let token = inner.embed.row_token(0);
                let Ok(raw) = inner.embed.decoder_feed(&mut decoder, &[token], 256) else {
                    break;
                };
                if inner
                    .embed
                    .output_feed(&handle, &raw, false, raw.len() + TEXT_BUFFER)
                    .is_err()
                {
                    break;
                }
                learn_close_locked(&mut inner, &handle);
                if !inner.close_tokens.is_empty() || inner.embed.row_decode(0).is_err() {
                    break;
                }
            }
        }
        inner.embed.row_end(0);
        let _ = inner.embed.row_reset(0);
    }
}

/// Controls the device sampler does not implement: they need the logit row.
fn static_need(config: &SamplingConfig) -> bool {
    config.logprobs.is_some() || config.penalties_enabled() || config.min_p > 0.0
}

/// Whether the selection after `sampler` (the request's sampler with every
/// consumed token accepted) must be chosen from the logit row. A lazy tool
/// grammar admits everything until a call starts, so those requests run on
/// the device until it restricts, then stay on the host (`NeedLocked`).
fn need<E: TextEmbed>(state: &mut LoomState<E>, sampler: &SamplerState) -> Result<bool> {
    if state.sticky {
        return Ok(true);
    }
    let config = sampler.config();
    if static_need(config) {
        state.sticky = true;
        return Ok(true);
    }
    if config.constraint.is_none() {
        return Ok(false);
    }
    // A lazy tool grammar admits the whole vocabulary until the call marker
    // is complete; computing its mask every step would tax every tool
    // request, so look at the text first.
    if let Some(context) = &state.context
        && context.lazy_tools
        && find(&state.tail, &context.lazy_open).is_none()
    {
        return Ok(false);
    }
    if sampler.needs_constraint_mask()? {
        state.sticky = true;
    }
    Ok(state.sticky)
}

fn commit<E: TextEmbed>(state: &mut LoomState<E>) {
    state.generated += 1;
    state.position += 1;
}

/// Runs a row reservation; when the device pool cannot back it, retained
/// checkpoints are released oldest first (their cache entries then miss and
/// re-prefill) and it is tried again, as loom-serve's prefix cache gives way
/// under pressure (`ReserveLocked`).
fn reserve_locked<E: TextEmbed>(
    inner: &mut Inner<E>,
    mut reserve: impl FnMut(&mut E) -> gufo_loom_embed::Result<bool>,
) -> Result<bool> {
    loop {
        if check(reserve(&mut inner.embed), "reserve")? {
            return Ok(true);
        }
        if !inner.release_oldest() {
            return Ok(false);
        }
    }
}

/// Tokens as text, special tokens included (`DecodeLocked`): the buffer
/// grows while the runtime reports it short.
fn decode_locked<E: TextEmbed>(inner: &mut Inner<E>, tokens: &[i32]) -> Result<Vec<u8>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let mut capacity = 16 * tokens.len() + 64;
    for attempt in 0.. {
        match inner.embed.detokenize(tokens, capacity) {
            Ok(text) => return Ok(text),
            Err(error) if attempt < 6 && error.message().contains("RESOURCE_EXHAUSTED") => {
                capacity *= 4;
            }
            Err(error) => {
                return Err(Error::runtime(format!(
                    "loom: detokenize: {}",
                    error.message()
                )));
            }
        }
    }
    unreachable!("the loop returns")
}

/// Whether the prompt ends inside an open `<think>` block.
fn opens_reasoning_locked<E: TextEmbed>(inner: &mut Inner<E>, tokens: &[i32]) -> Result<bool> {
    if tokens.is_empty() {
        return Ok(false);
    }
    let text = decode_locked(inner, &tokens[tokens.len().saturating_sub(4)..])?;
    Ok(text.trim_ascii_end().ends_with(b"<think>"))
}

fn remember_reasoning<E: TextEmbed>(inner: &mut Inner<E>, key: [u8; 32], opens: bool) {
    inner.recent_reasoning.retain(|(digest, _)| *digest != key);
    if inner.recent_reasoning.len() >= RECENT_PROMPTS {
        inner.recent_reasoning.remove(0);
    }
    inner.recent_reasoning.push((key, opens));
}

/// Raw output through the request's output reader, unless it was flushed.
fn output_locked<E: TextEmbed>(
    inner: &mut Inner<E>,
    state: &LoomState<E>,
    raw: &[u8],
    last: bool,
) -> Result<Vec<u8>> {
    let Some(context) = state.context.as_ref().filter(|_| !state.flushed) else {
        return Ok(raw.to_vec());
    };
    check(
        inner
            .embed
            .output_feed(&context.request, raw, last, raw.len() + TEXT_BUFFER),
        "read output",
    )
}

/// Takes the model's own reasoning close from a response that reached its
/// answer: the framing the package's output reader consumed in between
/// (`LearnCloseLocked`).
fn learn_close_locked<E: TextEmbed>(inner: &mut Inner<E>, request: &E::Request) {
    let Ok(close) = inner.embed.output_close(request, TEXT_BUFFER) else {
        return;
    };
    if close.is_empty() {
        return;
    }
    if let Ok(tokens) = inner.embed.tokenize(&close, true, close.len() + 16)
        && !tokens.is_empty()
    {
        inner.close_tokens = tokens;
    }
}

impl<E: TextEmbed> TextModelRunner for LoomRunner<E> {
    type State = LoomState<E>;
    type Sampler = SamplerState;
    type PromptContext = LoomPromptContext<E>;

    fn descriptor(&self) -> TextRunnerDescriptor {
        TextRunnerDescriptor {
            model_id: self.model_id().to_owned(),
            state_abi: "loom-text-2".into(),
            max_context: self.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: false,
                incremental_text_is_exact: true,
                // Every decode step goes through decode_batch, which sees the
                // next selection before publishing (end of output).
                multi_token_decode: true,
                batched_multi_token_decode: self.width > 1,
                batched_multi_token_decode_max_width: self.width as usize,
                prefix_reuse: true,
                ..TextRunnerCapabilities::default()
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        // From what Loom committed: the pool holds every session's full
        // context, so each claims its share of the KV; the host cache holds
        // only checkpoint names and its own metadata.
        let kv = self.kv_bytes();
        let retained = if self.images.is_some() {
            self.image_cache_bytes() + self.metadata_bytes() * 8
        } else {
            self.metadata_bytes()
        };
        TextRunnerResourceClaim {
            resident_weights_bytes: usize::try_from(
                self.memory.device_bytes - self.memory.device_bytes.min(kv),
            )
            .ok(),
            per_request_state_bytes: usize::try_from(kv / u64::from(self.rows)).ok(),
            temporary_scratch_bytes: Some(0),
            retained_snapshot_capacity_bytes: Some(retained),
            retained_snapshot_ceiling_bytes: Some(retained),
            ..TextRunnerResourceClaim::default()
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        let mut plans = vec![TextExecutionPlan::SERIAL];
        plans.extend((2..=self.width as usize).map(TextExecutionPlan::batched));
        plans
    }

    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: self.model.info().prefill_capacity.max(1) as usize,
            max_layer_groups: 1,
            max_yield_decode_width: 1,
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        let tokens = check(
            self.model
                .lock()
                .embed
                .tokenize(text.as_bytes(), true, text.len() + 16),
            "tokenize",
        )?;
        Ok(tokens.into_iter().map(to_token).collect())
    }

    /// Reasoning budgets are enforced by the runner, with the package's own
    /// close marker; the server's token-tag budget is not used.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags {
            start: "",
            forced_end: "",
            ends: &[],
        }
    }

    /// The canonical markup the output reader streams, for every package;
    /// the model may open its reasoning itself.
    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup {
            start: "<think>",
            end: "</think>",
            model_opens: true,
        }
    }

    /// The model's own reasoning markers (see `dialect`): logits loads of a
    /// package that declares its dialect.
    fn reasoning_grammar_markers(&self, request: &ChatRequest) -> Option<ReasoningMarkup> {
        let (plain, answer) = self.grammar_markers?;
        Some(if request.response_format.is_some() {
            answer
        } else {
            plain
        })
    }

    /// Output is parsed in canonical JSON markup.
    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Json
    }

    /// Grammars constrain the model's own call syntax (logits load only).
    fn tool_grammar_syntax(&self, _request: &ChatRequest) -> Option<ToolSyntax> {
        if self.model.logits().enabled {
            self.native.tools.clone()
        } else {
            None
        }
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(Some(self.prepare_with(request, true)?.tokens))
    }

    /// The package's chat program renders the prompt; the request's output
    /// reader travels with it to the state.
    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<LoomPromptContext<E>>>> {
        Ok(Some(self.prepare_with(request, true)?))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        Ok(Some(self.prepare_with(request, false)?.tokens.len()))
    }

    fn set_prompt_context(
        &self,
        state: &mut LoomState<E>,
        context: Option<&Arc<LoomPromptContext<E>>>,
    ) -> Result<()> {
        // Called again after a restore within the same request.
        let same = match (context, &state.context) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if same && !state.produced {
            return Ok(());
        }
        let mut inner = self.model.lock();
        state.context = context.cloned();
        state.bound.clear();
        state.piece_key = None;
        state.generated = 0;
        state.produced = false;
        state.unconstrained = false;
        state.flushed = false;
        state.reasoning = state.context.as_ref().is_some_and(|c| c.opens_reasoning);
        state.reasoning_tokens = 0;
        state.budget_closed = false;
        state.emitted = false;
        state.reset_host();
        check(inner.embed.decoder_reset(&mut state.decoder), "decoder")
    }

    /// Where the package's chat program leaves the prompt; usage counts
    /// reasoning from a prompt-opened reasoning block.
    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        // Asked also with no messages (defaults at load); some chat programs
        // refuse a chat without a user turn, so render a placeholder.
        let placeholder;
        let rendered = if request.messages.is_empty() {
            let mut copy = request.clone();
            copy.messages.push(ChatMessage::new(ChatRole::User, "."));
            placeholder = copy;
            &placeholder
        } else {
            request
        };
        let key = sha256(chat_body(self.model_id(), rendered, true).as_bytes());
        let recalled = self
            .model
            .lock()
            .recent_reasoning
            .iter()
            .find(|(digest, _)| *digest == key)
            .map(|&(_, opens)| opens);
        let opens = recalled.unwrap_or_else(|| {
            self.prepare_with(rendered, false)
                .ok()
                .and_then(|prepared| prepared.context)
                .is_some_and(|context| context.opens_reasoning)
        });
        // A model that always reasons starts in reasoning even when the
        // request turned it off, when a grammar must leave it room to reason
        // and frame its answer.
        let constrained = request.response_format.is_some()
            || request.tool_choice == ToolChoice::Required
            || !request.forced_tool_name.is_empty();
        let always = self.model.logits().enabled
            && self.native.known
            && self.native.always_reasons
            && !self.native.reasoning_open.is_empty()
            && constrained;
        if opens || always {
            InitialOutputState::Reasoning
        } else {
            InitialOutputState::Auto
        }
    }

    fn supports_images(&self) -> bool {
        self.model.info().max_images > 0
    }

    /// The package's stop token ends a response: grammars admit it once
    /// they are complete (host sampling only).
    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        // One lock for the whole walk: it runs once, at load.
        let mut inner = self.model.lock();
        let size = u32::try_from(inner.embed.vocabulary_size())
            .map_err(|_| Error::runtime("loom: invalid vocabulary"))?;
        ConstraintVocabulary::new(size, |id| {
            let stop = inner.embed.is_stop_token(to_loom(id));
            let text = if stop {
                Vec::new()
            } else {
                decode_locked(&mut inner, &[to_loom(id)])?
            };
            Ok(Piece { text, stop })
        })
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        let tokens: Vec<i32> = tokens.iter().copied().map(to_loom).collect();
        decode_locked(&mut self.model.lock(), &tokens)
    }

    fn create_sampler(&self, config: &SamplingConfig, prompt: &[Token]) -> Result<SamplerState> {
        SamplerState::new(config.clone(), prompt)
    }

    fn prefill(
        &self,
        state: &mut LoomState<E>,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        if offset != state.position || offset >= prompt.len() {
            return Err(Error::invalid("loom prefill must continue the row"));
        }
        let count = (prompt.len() - offset).min(max_input_tokens.max(1));
        let last = offset + count == prompt.len();
        let row = state.row();
        let mut inner = self.model.lock();
        // The pool holds sessions x --context tokens: a row's slack stays
        // within its own share, or concurrent rows run the pool dry.
        let extent = u64::from(self.max_context).min(prompt.len() as u64 + EXTENT_SLACK);
        if offset == 0 || state.stale {
            if offset != 0 {
                return Err(Error::logic("loom row lost its state"));
            }
            self.reset_row_locked(&mut inner, state)?;
            if !reserve_locked(&mut inner, |embed| embed.row_begin(row, None, extent, true))? {
                return Err(gufo_cache::Error::Exhausted.into());
            }
        } else {
            let actual = inner.embed.row_position(row) + u64::from(state.deferred.is_some());
            if actual != offset as u64 {
                // The row cannot be rewound: its state must end exactly where
                // the prompt continues.
                return Err(Error::logic(format!(
                    "loom row holds {actual} tokens, continued at {offset}"
                )));
            }
            if inner.embed.row_extent(row) < extent {
                if !reserve_locked(&mut inner, |embed| embed.row_extend(row, extent))? {
                    return Err(gufo_cache::Error::Exhausted.into());
                }
                state.bound.clear();
            }
        }
        let last_token = to_loom(prompt[prompt.len() - 1]);
        if let Some(context) = state.context.clone().filter(|c| c.has_images()) {
            // Image prompts run through the request's checked input, whose
            // rows at image positions are projected features.
            if !context.projected.load(Ordering::Relaxed) {
                check(
                    inner.embed.request_project(&context.request),
                    "project images",
                )?;
                context.projected.store(true, Ordering::Relaxed);
            }
            if let Some(token) = state.deferred {
                check(inner.embed.row_prefill(row, &[token]), "prefill")?;
            }
            let now = count - usize::from(last);
            let step = self.model.info().prefill_capacity.max(1) as usize;
            let mut done = 0;
            while done < now {
                let chunk = step.min(now - done);
                check(
                    inner.embed.row_prefill_request(
                        row,
                        &context.request,
                        offset + done,
                        chunk,
                        false,
                    ),
                    "prefill",
                )?;
                done += chunk;
            }
            state.deferred = last.then_some(last_token);
            state.position += count;
            return Ok(TextPrefillStep {
                consumed_tokens: count,
                decode_ready: last,
            });
        }
        // A deferred token from the last prefill (or a restored checkpoint)
        // enters state first; this prompt's final token waits for its
        // sampler.
        let mut input: Vec<i32> = state.deferred.into_iter().collect();
        input.extend(
            prompt[offset..offset + count - usize::from(last)]
                .iter()
                .copied()
                .map(to_loom),
        );
        state.deferred = last.then_some(last_token);
        if !input.is_empty() {
            check(inner.embed.row_prefill(row, &input), "prefill")?;
        }
        state.position += count;
        Ok(TextPrefillStep {
            consumed_tokens: count,
            decode_ready: last,
        })
    }

    fn select_next(
        &self,
        state: &mut LoomState<E>,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        let mut inner = self.model.lock();
        self.prepare_locked(&mut inner, state, sampler)?;
        if let Some(forced) = sampler.forced_token() {
            let piece = self.piece_locked(&mut inner, state, to_loom(forced))?;
            return Ok(TextDecodeSelection {
                token: forced,
                piece,
                ..TextDecodeSelection::default()
            });
        }
        let selection = self.selection_locked(&mut inner, state, Some(&mut *sampler))?;
        // The advance that follows chooses the next epoch's flag from this
        // sampler once the selected token is accepted.
        if state.hosted {
            state.snapshot = Some(sampler.clone());
        }
        Ok(selection)
    }

    fn advance(&self, state: &mut LoomState<E>, token: Token) -> Result<()> {
        let mut inner = self.model.lock();
        if state.hosted && state.snapshot.is_some() {
            return self.advance_hosted_locked(&mut inner, state, token);
        }
        self.advance_locked(&mut inner, state, token)
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, LoomState<E>>],
    ) -> Result<Vec<Result<()>>> {
        let mut inner = self.model.lock();
        let mut results: Vec<Result<()>> = (0..advances.len()).map(|_| Ok(())).collect();
        let mut packed = Vec::new();
        let mut rows = Vec::new();
        for (i, advance) in advances.iter_mut().enumerate() {
            let token = advance.token;
            let state = &mut *advance.state;
            let result = (|| {
                if state.hosted && state.snapshot.is_some() {
                    self.advance_hosted_locked(&mut inner, state, token)?;
                    return Ok(false);
                }
                if state.deferred.is_some() || to_token(inner.embed.row_token(state.row())) != token
                {
                    self.advance_locked(&mut inner, state, token)?;
                    return Ok(false);
                }
                self.ensure_extent_locked(&mut inner, state, 2)?;
                Ok(true)
            })();
            match result {
                Ok(true) => {
                    packed.push(i);
                    rows.push(state.row());
                }
                Ok(false) => {}
                Err(error) => results[i] = Err(error),
            }
        }
        if rows.is_empty() {
            return Ok(results);
        }
        match check(inner.embed.decode_batch(&rows), "decode") {
            Ok(()) => {
                for &i in &packed {
                    commit(&mut *advances[i].state);
                }
            }
            Err(error) => {
                for &i in &packed {
                    results[i] = Err(error.clone());
                }
            }
        }
        Ok(results)
    }

    fn decode_step(
        &self,
        state: &mut LoomState<E>,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        let mut decodes = [TextRunnerDecode {
            state,
            max_tokens,
            sampler,
        }];
        self.decode_batch(&mut decodes)?
            .pop()
            .unwrap_or_else(|| Err(Error::logic("loom decode returned no step")))
    }

    /// One packed epoch for every session the scheduler batches; drafted
    /// when the package has a drafter. After the epoch each row's next
    /// selection is known, so a response that ends here releases its
    /// withheld output (tool calls) with its last token. Requests that
    /// sample on the host run their own undrafted epoch with the host's
    /// token.
    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, LoomState<E>, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        let mut steps: Vec<TextDecodeStep> = vec![TextDecodeStep::default(); decodes.len()];
        let mut failures: Vec<Option<Error>> = vec![None; decodes.len()];
        let mut inner = self.model.lock();
        let depth = self.model.info().draft_depth;
        let mut active = Vec::new();
        let mut rows = Vec::new();
        let mut limits = Vec::new();
        // Rows whose token the host chose: index, token, the request's
        // sampler after accepting it.
        let mut hosted: Vec<(usize, i32, SamplerState)> = Vec::new();
        for (i, decode) in decodes.iter_mut().enumerate() {
            let remaining = decode.max_tokens;
            if remaining == 0 {
                continue;
            }
            let state = &mut *decode.state;
            let sampler = &mut *decode.sampler;
            let step = &mut steps[i];
            let result: Result<()> = (|| {
                self.prepare_locked(&mut inner, state, sampler)?;
                if self.close_reasoning_locked(&mut inner, state, step, remaining)? {
                    return Ok(());
                }
                if let Some(forced) = sampler.forced_token() {
                    // A reasoning budget forces this token in place of the
                    // row's own selection.
                    let piece = self.piece_locked(&mut inner, state, to_loom(forced))?;
                    step.selections.push(TextDecodeSelection {
                        token: forced,
                        piece,
                        ..TextDecodeSelection::default()
                    });
                    self.advance_locked(&mut inner, state, forced)?;
                    return self.finish_locked(&mut inner, state, step, remaining);
                }
                let selection = self.selection_locked(&mut inner, state, Some(&mut *sampler))?;
                if selection.stop {
                    step.stop = true;
                    step.terminal_logprobs = selection.logprobs;
                    return Ok(());
                }
                if state.hosted {
                    // The epoch that consumes this token leaves the logits of
                    // the next selection when the host will need them.
                    self.ensure_extent_locked(&mut inner, state, 2)?;
                    let mut probe = sampler.clone();
                    probe.accept(selection.token)?;
                    state.flag = need(state, &probe)?;
                    let config = sampler.config().clone();
                    self.bind_locked(&mut inner, state, &config)?;
                    hosted.push((i, to_loom(selection.token), probe));
                    step.selections.push(selection);
                    return Ok(());
                }
                let limit = if depth == 0 || remaining < 2 {
                    0
                } else {
                    u32::try_from((depth as usize + 1).min(remaining)).unwrap_or(u32::MAX)
                };
                let reserve = if limit != 0 { u64::from(depth) + 2 } else { 2 };
                self.ensure_extent_locked(&mut inner, state, reserve)?;
                step.selections.push(selection);
                active.push(i);
                rows.push(state.row());
                limits.push(limit);
                Ok(())
            })();
            if let Err(error) = result {
                failures[i] = Some(error);
            }
        }
        if !hosted.is_empty() {
            let hosted_rows: Vec<u32> = hosted
                .iter()
                .map(|&(i, ..)| decodes[i].state.row())
                .collect();
            let tokens: Vec<i32> = hosted.iter().map(|&(_, token, _)| token).collect();
            let result: Result<()> = (|| {
                check(
                    inner.embed.decode_batch_tokens(&hosted_rows, &tokens),
                    "decode",
                )?;
                let plan = plan_of(hosted.len());
                for (i, _, probe) in &mut hosted {
                    let max_tokens = decodes[*i].max_tokens;
                    let state = &mut *decodes[*i].state;
                    commit(state);
                    if state.flag {
                        self.sample_next_locked(&mut inner, state, probe)?;
                    } else {
                        state.next = None;
                    }
                    steps[*i].execution_plan = plan;
                    self.finish_locked(&mut inner, state, &mut steps[*i], max_tokens)?;
                }
                Ok(())
            })();
            if let Err(error) = result {
                for &(i, ..) in &hosted {
                    failures[i] = Some(error.clone());
                }
            }
        }
        if !active.is_empty() {
            let drafted = limits.iter().any(|&limit| limit != 0);
            let plan = plan_of(active.len());
            let result: Result<()> = (|| {
                if !drafted {
                    check(inner.embed.decode_batch(&rows), "decode")?;
                    for &i in &active {
                        let max_tokens = decodes[i].max_tokens;
                        let state = &mut *decodes[i].state;
                        commit(state);
                        steps[i].execution_plan = plan;
                        self.finish_locked(&mut inner, state, &mut steps[i], max_tokens)?;
                    }
                    return Ok(());
                }
                let verified = check(inner.embed.verify_batch(&rows, &limits), "verify")?;
                for (k, &i) in active.iter().enumerate() {
                    let max_tokens = decodes[i].max_tokens;
                    let state = &mut *decodes[i].state;
                    let step = &mut steps[i];
                    commit(state);
                    let accepted = verified
                        .get(k)
                        .map(|v| v.tokens.clone())
                        .unwrap_or_default();
                    // Every output but the last entered state; the last stays
                    // pending.
                    for &token in accepted.iter().take(accepted.len().saturating_sub(1)) {
                        let piece = self.piece_locked(&mut inner, state, token)?;
                        step.selections.push(TextDecodeSelection {
                            token: to_token(token),
                            piece,
                            ..TextDecodeSelection::default()
                        });
                        commit(state);
                    }
                    if limits[k] != 0 {
                        step.draft_rounds = 1;
                        step.draft_tokens = depth as usize;
                        step.draft_accepted_tokens = accepted.len().saturating_sub(1);
                    }
                    step.execution_plan = plan;
                    self.finish_locked(&mut inner, state, step, max_tokens)?;
                }
                Ok(())
            })();
            if let Err(error) = result {
                for &i in &active {
                    failures[i] = Some(error.clone());
                }
            }
        }
        Ok(steps
            .into_iter()
            .zip(failures)
            .map(|(step, failure)| match failure {
                Some(error) => Err(error),
                None => Ok(step),
            })
            .collect())
    }

    fn checkpoint_position(&self, state: &LoomState<E>) -> Result<usize> {
        Ok(state.position())
    }

    fn create_cache_resources(
        &self,
        ledger: &ResourceLedger,
        _ram_bytes: usize,
    ) -> Result<ComponentCacheResources<LoomState<E>>> {
        Ok(cache_resources(
            self.model.clone(),
            self.rows,
            self.images,
            self.image_cache_bytes(),
            ledger,
        )?)
    }

    /// After a restore the row holds the checkpoint's state at `position`.
    fn reconcile_state(&self, state: &mut LoomState<E>, position: usize) -> Result<()> {
        let mut inner = self.model.lock();
        state.position = position;
        if position == 0 {
            return self.reset_row_locked(&mut inner, state);
        }
        state.stale = false;
        Ok(())
    }
}

/// The execution an epoch of `rows` rows used.
fn plan_of(rows: usize) -> TextExecutionPlan {
    if rows > 1 {
        TextExecutionPlan::batched(rows)
    } else {
        TextExecutionPlan::SERIAL
    }
}

/// Loads the package at `options.model_path` on the Loom runtime, opening
/// the library on first use.
pub fn load(options: &LoomOptions) -> Result<LoomRunner<gufo_loom_embed::Model>> {
    let runtime = gufo_loom_embed::runtime().map_err(|error| Error::runtime(error.message()))?;
    LoomRunner::open(&runtime, options)
}
