//! A session's Loom row (`LoomSlot` of `loom_cache.hpp`) and the request
//! state the runner keeps on it (`LoomState` of `loom_runner.cpp`): in
//! rusty-gufo the cache's slot is the runner's state.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, PoisonError};

use gufo_core::prompt_lookup::PromptLookup;
use gufo_core::sampling::{SamplerState, TokenLogprobs};
use gufo_core::text::{ContinuationInputPrefix, PromptContext, Result, TextRunnerState, Token};
use gufo_loom_embed::TextEmbed;

use crate::model::LoomModel;

/// Free Loom rows, shared by the adapter and its slots.
pub(crate) type RowPool = Arc<Mutex<Vec<bool>>>;

/// One request's prompt and output reader (the package's chat program and
/// parser), with what the runner decided about it when it was prepared.
pub struct LoomPromptContext<E: TextEmbed> {
    /// Keeps the package open while its request handle lives.
    pub(crate) _model: Arc<LoomModel<E>>,
    pub(crate) request: E::Request,
    /// The rendered prompt, where a request's copy drafts come from (a
    /// package with a drafter only).
    pub(crate) tokens: Vec<i32>,
    /// Input ranges `(offset, count)` replaced by projected image features;
    /// images are projected on the first prefill that needs them.
    pub(crate) images: Vec<(usize, usize)>,
    pub(crate) projected: AtomicBool,
    /// Reasoning tokens allowed before the runner closes reasoning.
    pub(crate) reasoning_budget: Option<usize>,
    /// The prompt ends inside an open reasoning block.
    pub(crate) opens_reasoning: bool,
    /// The request's grammar can constrain this package's raw tokens.
    pub(crate) constraint_ok: bool,
    /// The marker that starts a native tool call (a lazy tool grammar
    /// restricts once it is written).
    pub(crate) lazy_open: Vec<u8>,
    /// Tools with tool_choice auto and no response format: the grammar is
    /// lazy, free until the call marker has been written.
    pub(crate) lazy_tools: bool,
    /// The request may call tools, and the server's parsers read this
    /// package's native calls: they stream raw from their marker.
    pub(crate) stream_calls: bool,
    /// The request asks for a constrained answer: a response format, or a
    /// required or named tool call.
    pub(crate) shaped: bool,
    pub(crate) cache_identity: Vec<u8>,
    pub(crate) cache_prefixes: Vec<ContinuationInputPrefix>,
}

impl<E: TextEmbed> LoomPromptContext<E> {
    pub(crate) fn has_images(&self) -> bool {
        !self.images.is_empty()
    }
}

impl<E: TextEmbed> PromptContext for LoomPromptContext<E> {
    fn cache_identity(&self) -> &[u8] {
        &self.cache_identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.cache_prefixes
    }
}

/// The selection the host already chose from the row's logits, right after
/// the epoch that produced them.
#[derive(Debug, Clone, Default)]
pub(crate) struct HostNext {
    pub token: Token,
    pub stop: bool,
    pub rng: u64,
    pub logprobs: Option<TokenLogprobs>,
}

/// The last exported image of a row and a restore in progress (image mode,
/// with a disk tier).
#[derive(Debug, Default)]
pub(crate) struct Images {
    /// The image of `generation` at row position `position`.
    pub generation: Option<u64>,
    pub position: u64,
    pub image: Vec<u8>,
    pub header: Vec<u8>,
    pub restore_private: Vec<u8>,
    pub restore_pages: Vec<u8>,
    pub restore_have: Vec<bool>,
    pub restore_private_bytes: usize,
}

/// One session: a resident Loom row and the request on it.
pub struct LoomState<E: TextEmbed> {
    row: u32,
    pool: RowPool,
    /// Tokens Gufo counts as consumed, and the prompt token still deferred
    /// (consumed by Gufo's count, not yet by the Loom row).
    pub(crate) position: usize,
    pub(crate) deferred: Option<i32>,
    /// A restore in progress loaded its checkpoint.
    pub(crate) restore_ok: bool,
    /// The row must be reset before reuse.
    pub(crate) stale: bool,
    /// Bumped whenever the row's history is replaced (reset or restore), so
    /// a cached image is keyed by generation and row position.
    pub(crate) generation: u64,
    pub(crate) images: Mutex<Images>,

    pub(crate) context: Option<Arc<LoomPromptContext<E>>>,
    pub(crate) decoder: E::Decoder,
    /// The sampling body bound to the row.
    pub(crate) bound: String,
    /// The selection whose piece was produced, and its piece.
    pub(crate) piece_key: Option<(usize, i32)>,
    pub(crate) piece: Vec<u8>,
    pub(crate) generated: usize,
    pub(crate) produced: bool,
    pub(crate) unconstrained: bool,
    pub(crate) flushed: bool,
    /// A drafted step consumed one of the package's extra stop tokens: the
    /// response has ended, though the row went on.
    pub(crate) ended: bool,
    /// Whether the streamed output is inside reasoning, and its token count.
    pub(crate) reasoning: bool,
    pub(crate) reasoning_tokens: usize,
    pub(crate) budget_closed: bool,
    /// Whether any canonical output text was streamed yet.
    pub(crate) emitted: bool,
    /// Copy drafts (prompt lookup): the request's committed tokens and the
    /// pending selection after them, and the index over them. Off for the
    /// rest of the request once the history no longer matches the row.
    pub(crate) history: Vec<i32>,
    pub(crate) lookup: PromptLookup<i32>,
    pub(crate) history_ok: bool,
    /// The response wrote a native call marker: from it on, its raw text
    /// goes to the server's parser instead of the package's output reader.
    pub(crate) raw_calls: bool,
    /// Whether the raw output is inside the model's reasoning markers.
    pub(crate) raw_reasoning: bool,
    pub(crate) stop_at_eos: bool,

    /// Host sampling (the logits capability). `flag` is what the row's bound
    /// sampling asks of the package's next epoch; `sticky` keeps it on once
    /// a constraint restricts; `hosted` says the request samples on the
    /// host when it needs to.
    pub(crate) flag: bool,
    pub(crate) sticky: bool,
    pub(crate) hosted: bool,
    pub(crate) hosted_known: bool,
    pub(crate) next: Option<HostNext>,
    /// `select_next`'s sampler, for the `advance` that follows it.
    pub(crate) snapshot: Option<SamplerState>,
    pub(crate) logits: Vec<f32>,
    /// The last raw bytes the request wrote: a lazy tool grammar restricts
    /// only once the call marker is in it.
    pub(crate) tail: Vec<u8>,
}

impl<E: TextEmbed> LoomState<E> {
    pub(crate) fn new(row: u32, pool: RowPool, decoder: E::Decoder) -> Self {
        Self {
            row,
            pool,
            position: 0,
            deferred: None,
            restore_ok: false,
            stale: true,
            generation: 0,
            images: Mutex::new(Images::default()),
            context: None,
            decoder,
            bound: String::new(),
            piece_key: None,
            piece: Vec::new(),
            generated: 0,
            produced: false,
            unconstrained: false,
            flushed: false,
            ended: false,
            reasoning: false,
            reasoning_tokens: 0,
            budget_closed: false,
            emitted: false,
            history: Vec::new(),
            lookup: PromptLookup::default(),
            history_ok: false,
            raw_calls: false,
            raw_reasoning: false,
            stop_at_eos: true,
            flag: false,
            sticky: false,
            hosted: false,
            hosted_known: false,
            next: None,
            snapshot: None,
            logits: Vec::new(),
            tail: Vec::new(),
        }
    }

    pub fn row(&self) -> u32 {
        self.row
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn images(&self) -> std::sync::MutexGuard<'_, Images> {
        self.images.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn reset_host(&mut self) {
        self.flag = false;
        self.sticky = false;
        self.hosted = false;
        self.hosted_known = false;
        self.tail.clear();
        self.next = None;
        self.snapshot = None;
    }
}

impl<E: TextEmbed> Drop for LoomState<E> {
    fn drop(&mut self) {
        let mut used = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(used) = used.get_mut(self.row as usize) {
            *used = false;
        }
    }
}

impl<E: TextEmbed> TextRunnerState for LoomState<E> {
    fn invalidate(&mut self) {
        self.position = 0;
        self.deferred = None;
        self.stale = true;
        self.reset_host();
    }

    /// Loom continues past its stop tokens (`ignore_eos`).
    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.stop_at_eos = stop_at_eos;
        Ok(())
    }
}
