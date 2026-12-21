//! The engine: a model's forward pass over an inventoried state.

use std::sync::Arc;

use gufo_core::text::lora::{
    TextAdapterKind, TextLoraRegistration, TextLoraSelection, unsupported_steering,
};
use gufo_core::text::{
    BatchFallbacks, CancellationCheck, DeviceStatus, Result, TextRunnerNgramRows, Token,
};
use gufo_hip::{DeviceSlice, DeviceSliceMut, Stream};
use gufo_mem::StateAccount;

use crate::head::{FrontierRow, RowWant};
use crate::image::{ImageInput, ImageSpan};
use crate::inventory::{Inventory, Piece, PieceMut};
use crate::prompt::{PromptFormat, Tokenizer};
use crate::speculation::Speculation;

/// What the host needs to know of an engine to drive it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineInfo {
    /// The model ID clients name.
    pub model_id: String,
    /// The layout of a state (`kStateAbi`).
    pub state_abi: String,
    pub max_context: u32,
    /// Logits of one row.
    pub logit_width: usize,
    /// Prompt tokens of one prefill step beside decoding states (the
    /// scheduling profile's pass).
    pub step_tokens: usize,
    /// Most tokens one pass takes: the host cuts steps to it.
    pub pass_tokens: usize,
    /// Where a long pass's forwards end, which their arithmetic depends on:
    /// every `chunk_rows` rows, a remainder of at most `tail_rows` joining
    /// the forward before it. The cache plans checkpoints there.
    pub chunk_rows: usize,
    pub tail_rows: usize,
    /// Layer groups one pass may be split into beside decoding states.
    pub max_layer_groups: usize,
    /// States one [`Engine::decode`] takes.
    pub max_batch: usize,
    /// Token pieces concatenate to the decoded text.
    pub incremental_text_is_exact: bool,
    /// Tokens a pass evaluates at most past its end, beside its last
    /// forward, for the next pass to adopt ([`PassInput::lookahead`]); zero
    /// for none.
    pub lookahead_rows: usize,
    /// How a pass hands the host states inside it to capture.
    pub in_pass_checkpoints: InPassCheckpoints,
    /// An image's rows attend each other: a step never ends inside an image
    /// or before the token that closes it (the prompt context's prefill
    /// stops).
    pub whole_images: bool,
    /// A request needs no final advance (`final_token_advance_required`
    /// false, as the model's Gufo runner declares it): the state stays a
    /// valid continuation while the last token it emitted is unevaluated, as
    /// when a round leaves that token for the next round or pass to evaluate
    /// ([`EngineState::has_pending_token`]).
    pub pending_tokens: bool,
    /// The engine selects every token itself, with the request's sampler,
    /// in the rounds of its [`Speculation`]; the host never selects for it.
    /// A drafting engine decodes in its rounds, which evaluate each token
    /// they emit and keep the next selection until the next round. Without
    /// a drafter (rounds of at most one token) the host steps one token at a
    /// time, as Gufo's runners without one do: the engine selects
    /// ([`Speculation::preview`], `SelectNext`) and [`Engine::decode`] runs
    /// the token (`Advance`).
    pub decode_in_rounds: bool,
    /// A prefill frontier between planned boundaries is a valid
    /// continuation: cancellation keeps it.
    pub retains_cancelled_prefill: bool,
    /// A pass polls the request's cancellation check and, when it fires,
    /// rolls the state back to the step's start
    /// ([`PassProgress::Interrupted`]).
    pub prefill_rollback: bool,
    /// Prefill continues a prompt exactly only from positions divisible by
    /// this (Gufo #877): the host rounds the ends of its budget-limited
    /// steps and published checkpoints down to it. Zero or one keeps every
    /// position.
    pub prefill_alignment: usize,
    /// States that decode between two layer groups of a pass; zero for
    /// [`max_batch`](Self::max_batch).
    pub max_yield_decode_width: usize,
    /// The host may draw the first token before capturing the prompt's
    /// checkpoint.
    pub preview_first_token: bool,
    /// Snapshots are allocated from the device heap: the host caps their
    /// budgets by free device memory.
    pub snapshots_in_device_heap: bool,
    /// The host's default free RAM-cache backing and its grow-ahead for
    /// short prompts, where the model wants other values than the host's
    /// 512 MiB.
    pub ram_cache_warm_bytes: Option<usize>,
    pub ram_cache_short_grow_ahead_bytes: Option<usize>,
    /// The cache gets transfer streams and leases for the number of
    /// sessions the server runs (`CreateComponentCacheResourcesForSessions`)
    /// instead of the host's defaults.
    pub transfers_per_session: bool,
    /// Every call returns once the device finished the state's work (its
    /// last read waits for the engine's stream), restores' included: the
    /// cache copies a state between calls without the engine's lock or a
    /// synchronization, as C++ adapters that copy settled rows do.
    pub calls_end_settled: bool,
}

/// How a pass hands the host the states at boundaries inside it
/// (`InPassCheckpoint`), which the cache captures in place.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InPassCheckpoints {
    #[default]
    None,
    /// The pass stops at its one boundary and evaluates the rest of its
    /// tokens beside it as lookahead, which [`Engine::resume_pass`] adopts:
    /// boundaries lie within [`EngineInfo::lookahead_rows`] of the step's
    /// end, and a step with one is not split into layer groups.
    Stop,
    /// The pass runs whole, in layer groups if asked, and then reads as the
    /// state at each of up to `max` boundaries in turn
    /// ([`Engine::accepts_boundary`]); [`Engine::resume_pass`] moves to the
    /// next one or ends the step.
    Views { max: usize },
}

/// Device memory an engine holds and a state takes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EngineResources {
    /// Weights and other resident buffers of the loaded model.
    pub resident_bytes: usize,
    /// One state at the engine's context.
    pub state_bytes: usize,
    /// Scratch beyond both, such as an image encoder's.
    pub scratch_bytes: Option<usize>,
    /// Bytes of `state_bytes` mapped only as rows are written, which the
    /// states account for ([`EngineState::state_account`]).
    pub demand_mapped_bytes: Option<usize>,
    /// Device scratch the engine allocates after its load, once for all
    /// states (such as a first batched decode's logit rows): the host leaves
    /// it free of states.
    pub deferred_scratch_bytes: usize,
}

/// An image a pass reaches: where its rows stand and the engine's
/// embedding of it, which replaces the image's token embeddings.
pub struct PassImage<'a, M> {
    pub span: ImageSpan,
    pub embedding: &'a M,
}

/// One pass over a state: tokens from the state's position on, the images
/// they reach, and what may follow.
pub struct PassInput<'a, M> {
    pub tokens: &'a [Token],
    /// The request's prompt, of which `tokens` are the part from the state's
    /// position on: for an engine that reads tokens before the pass or
    /// whether the pass ends the prompt.
    pub prompt: &'a [Token],
    /// In prompt order.
    pub images: &'a [PassImage<'a, M>],
    /// Text tokens likely to follow the pass ([`EngineInfo::lookahead_rows`]
    /// at most): evaluated beside its last forward while the state ends at
    /// `tokens`; a later pass that takes exactly them adopts their rows.
    pub lookahead: &'a [Token],
    /// Ascending positions inside the pass where the host captures the
    /// state ([`EngineInfo::in_pass_checkpoints`]): the pass returns
    /// [`PassProgress::Boundary`] with the index of each in turn.
    pub boundaries: &'a [u32],
}

/// The embedding of an engine's image input.
pub type Embedding<E> = <<E as Engine>::Images as ImageInput>::Embedding;

/// Where [`Engine::begin_pass`] and [`Engine::resume_pass`]
/// stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassProgress {
    /// Between two layer groups, with the device idle. The state holds the
    /// rest of the pass.
    Paused,
    /// At [`PassInput::boundaries`]`[index]`: the state reads as a state
    /// that a pass ending there leaves, and holds the rest of the step.
    Boundary(usize),
    /// The tokens are appended; the frontier's row is on the device.
    Done,
    /// The request's cancellation stopped the pass, and the state stands at
    /// the step's start again ([`EngineInfo::prefill_rollback`]).
    Interrupted,
}

/// One state of a decode: the token it appends and what the host's sampler
/// needs of the row after it.
pub struct DecodeLane<'a, S> {
    pub state: &'a mut S,
    pub token: Token,
    pub want: RowWant,
}

/// A state of an engine: one session's device memory and what the engine
/// keeps beside it. The host owns it inside its cache slot.
pub trait EngineState: Send + 'static {
    /// Rows the state holds.
    fn position(&self) -> u32;
    /// Rows of the components following `counter`
    /// ([`Inventory::counted_append_rows`]); at an in-pass boundary, as the
    /// state reads there. Counter zero is the position.
    fn rows(&self, counter: u32) -> u32 {
        let _ = counter;
        self.position()
    }
    /// Rows of `counter` that a state holds once a pass took it to
    /// `position`: where an in-pass checkpoint at `position` stands, and up
    /// to which a write through `position` may reach (from
    /// `rows(counter).min(rows_at(counter, first))` for a write from
    /// `first`).
    fn rows_at(&self, counter: u32, position: u32) -> u32 {
        let _ = counter;
        position
    }
    /// The next-token distribution at the frontier on the host: its row and
    /// the head the last decode's want asked for, empty when none. An engine
    /// that keeps the row on the device copies it now.
    fn frontier(&mut self) -> Result<FrontierRow<'_>>;
    /// The last token a round emitted is not evaluated yet
    /// ([`EngineInfo::pending_tokens`]): the next round evaluates it.
    fn has_pending_token(&self) -> bool {
        false
    }
    /// A [`Engine::begin_pass`] waits between layer groups.
    fn has_paused_pass(&self) -> bool;
    /// Discards the continuation; the state needs a reset before more work.
    fn invalidate(&mut self);
    fn needs_reset(&self) -> bool;
    /// An empty state at position zero.
    fn reset(&mut self) -> Result<()>;
    /// The device bytes of an inventory component
    /// ([`Storage::State`](crate::Storage::State)): a private block, append
    /// rows from row zero, or a window component's ring. `None` while the
    /// state keeps the component on the host.
    fn device(&self, part: u32, layer: u32) -> Option<DeviceSlice<'_, u8>>;
    fn device_mut(&mut self, part: u32, layer: u32) -> Option<DeviceSliceMut<'_, u8>>;
    /// The device pieces of a [`Storage::Pieces`](crate::Storage::Pieces)
    /// component at the frontier (or the boundary the state reads as), in
    /// ascending, disjoint byte ranges.
    fn pieces(&self, part: u32, layer: u32) -> Vec<Piece<'_>> {
        let _ = (part, layer);
        Vec::new()
    }
    /// The pieces a restore of the position [`begin_restore`](Self::begin_restore)
    /// named writes.
    fn pieces_mut(&mut self, part: u32, layer: u32) -> Vec<PieceMut<'_>> {
        let _ = (part, layer);
        Vec::new()
    }
    /// The device planes of a [`Storage::Planes`](crate::Storage::Planes)
    /// component, in the order of their stripes in a row, each from row
    /// zero; empty while the state has none.
    fn planes(&self, part: u32, layer: u32) -> Vec<DeviceSlice<'_, u8>> {
        let _ = (part, layer);
        Vec::new()
    }
    /// The planes a restore writes.
    fn planes_mut(&mut self, part: u32, layer: u32) -> Vec<DeviceSliceMut<'_, u8>> {
        let _ = (part, layer);
        Vec::new()
    }
    /// Copies bytes `offset..offset + out.len()` of a component the state
    /// keeps on the host; false when it keeps none there.
    fn read_host(&self, part: u32, layer: u32, offset: usize, out: &mut [u8]) -> bool {
        let _ = (part, layer, offset, out);
        false
    }
    /// Writes `bytes` over bytes `offset..` of a component the state keeps
    /// on the host during a restore.
    fn write_host(&mut self, part: u32, layer: u32, offset: usize, bytes: &[u8]) -> bool {
        let _ = (part, layer, offset, bytes);
        false
    }
    /// The ring still holds window rows `first..end`: rows written past the
    /// frontier (lookahead, drafts) may have taken their slots.
    fn holds_rows(&self, first: u32, end: u32) -> bool {
        let _ = (first, end);
        true
    }
    /// Before the cache captures the state: work the frontier still owes its
    /// components, such as a recurrent state a chained decode has not
    /// applied yet (`BeginCapture`). True when it queued work on the
    /// engine's streams, which the capture then waits for.
    fn prepare_capture(&mut self) -> Result<bool> {
        Ok(false)
    }
    /// At the commit of a live frontier the cache captures next: the part
    /// of [`prepare_capture`](Self::prepare_capture) that completes
    /// deferred work, such as a chained recurrent state (Gufo's `Commit`
    /// reads the positions through `CaptureState`). True when it queued
    /// work on the engine's streams.
    fn materialize_frontier(&mut self) -> Result<bool> {
        Ok(false)
    }
    /// The engine's metadata component
    /// ([`Storage::Metadata`](crate::Storage::Metadata)).
    fn metadata(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    /// Before the host loads a checkpoint of `position` rows whose counted
    /// components hold `counters[c]` rows of counter `c` (`counters[0]` is
    /// `position`), as [`rows`](Self::rows) would report them
    /// (`BeginRestore`). An error refuses the checkpoint: counts the state
    /// cannot hold are refused before anything changes; a state that failed
    /// after changing reports [`needs_reset`](Self::needs_reset).
    fn begin_restore(&mut self, position: u32, counters: &[u32]) -> Result<()>;
    /// The host loaded and checked every component up to `position`;
    /// `metadata` holds the loaded metadata component (empty without one).
    /// False refuses the checkpoint.
    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool;
    /// The cache bound the state to a new request: what the engine learned
    /// from the previous one's text starts anew.
    fn rebind(&mut self) {}
    /// A request continues from the frontier, whose rows are `prefix`, the
    /// part of its prompt the cache reused (`PreparePrefixReuse`); passes
    /// follow for the rest of the prompt, if any.
    fn begin_request(&mut self, prefix: &[Token]) {
        let _ = prefix;
    }
    /// The state can select a next token without another pass
    /// (`HasDecodeFrontier`).
    fn has_frontier(&self) -> bool {
        self.position() > 0
    }
    /// Cancellation interrupted the request after a round: keeps a frontier
    /// a later request can continue from (`PrepareCancellation`).
    fn prepare_cancellation(&mut self) -> Result<()> {
        Ok(())
    }
    /// The hashed n-gram rows the state gathered since it was made
    /// (`NgramRows`).
    fn ngram_rows(&self) -> TextRunnerNgramRows {
        TextRunnerNgramRows::default()
    }
    /// Device bytes the state holds, when the engine can measure them.
    fn allocated_bytes(&self) -> Option<usize> {
        None
    }
    /// The account of the state's demand-mapped bytes
    /// ([`EngineResources::demand_mapped_bytes`]).
    fn state_account(&self) -> Option<Arc<StateAccount>> {
        None
    }
    /// Text the emitted tokens' pieces held back so far (`HeldText`), as of
    /// them plus `unadvanced`, a selected token not emitted yet: an engine
    /// whose later tokens decide what earlier ones mean publishes it when
    /// generation ends.
    fn held_text(&self, unadvanced: Option<Token>) -> Vec<u8> {
        let _ = unadvanced;
        Vec::new()
    }
    /// The request's cancellation check (`None` clears it), for an engine
    /// that polls it inside a pass.
    fn set_cancellation_check(&mut self, check: Option<CancellationCheck>) {
        let _ = check;
    }
}

/// A model's forward pass over an inventoried state. Methods taking `&self`
/// may run concurrently; work on a state is serialised by the host.
pub trait Engine: Send + Sync + 'static {
    type State: EngineState;
    /// The image input; [`NoImages`](crate::NoImages) for text-only models.
    type Images: ImageInput;

    /// Whether the host's guard may copy out the rows stored states borrow
    /// while a failed or cancelled step leaves the state needing a reset
    /// ([`EngineState::needs_reset`]), as the reference adapter's `IsValid`
    /// allows it when it reads `guarding || ...` (`CaptureDuringGuard`).
    /// Without it those rows are retired, and the states that borrow them
    /// with them.
    const GUARD_READS_AFTER_FAILURE: bool = false;

    fn info(&self) -> &EngineInfo;
    fn resources(&self) -> EngineResources;
    fn tokenizer(&self) -> &dyn Tokenizer;
    fn prompt_format(&self) -> &dyn PromptFormat<ImagesPrompt<Self>>;
    fn inventory(&self) -> &Inventory;
    /// What stored states depend on: the artifacts and, for a disk cache,
    /// their contents, the tokenizer and the template. The host appends the
    /// inventory's part.
    fn cache_identity(&self) -> Vec<u8>;

    /// A new state at position zero, of the inventory's context.
    fn new_state(&self) -> Result<Self::State>;

    /// The prompt context of the state's request (`None` clears it), for an
    /// engine that reads more of it than its images, such as the prompt's
    /// tokens or tools.
    fn set_prompt(
        &self,
        state: &mut Self::State,
        prompt: Option<&Arc<ImagesPrompt<Self>>>,
    ) -> Result<()> {
        let _ = (state, prompt);
        Ok(())
    }

    /// Runs `input` from the state's position on, split into about
    /// `layer_groups` groups: with more than one, the pass may return
    /// [`PassProgress::Paused`] between them.
    fn begin_pass(
        &self,
        state: &mut Self::State,
        input: PassInput<'_, Embedding<Self>>,
        layer_groups: usize,
    ) -> Result<PassProgress>;
    fn resume_pass(&self, state: &mut Self::State) -> Result<PassProgress>;

    /// Where a prefill step of `prompt` from the state's position `offset`
    /// ends when it may take `budget` tokens (`StepTokens`): the budget or
    /// the prompt's end, or sooner for an engine whose arithmetic needs it,
    /// such as a token it replays alone or a block boundary.
    fn step_end(
        &self,
        state: &Self::State,
        prompt: &[Token],
        offset: usize,
        budget: usize,
    ) -> usize {
        let _ = state;
        offset + budget.min(prompt.len().saturating_sub(offset))
    }

    /// What handing the cache the state at `boundary` inside a pass over
    /// rows `offset..end` takes besides the cache's copies
    /// (`PrefillCheckpointBytes`), or `None` when the pass cannot
    /// (`CanCaptureInPass`). With [`InPassCheckpoints::Stop`] the host checks
    /// the boundary's place first, and the default claims a whole state.
    fn boundary_bytes(
        &self,
        state: &Self::State,
        offset: u32,
        end: u32,
        boundary: u32,
    ) -> Option<usize> {
        let _ = (state, offset, end, boundary);
        (self.info().in_pass_checkpoints == InPassCheckpoints::Stop)
            .then(|| self.resources().state_bytes)
    }

    /// One token of each lane, in one pass when there are several, with one
    /// result per lane: a lane that failed alone fails alone. Each lane's
    /// frontier then holds its next row and the head its want asks for.
    fn decode(&self, lanes: &mut [DecodeLane<'_, Self::State>]) -> Vec<Result<()>>;

    fn speculation(&self) -> Option<&dyn Speculation<Self::State>> {
        None
    }

    /// Rounds of an engine without a drafter ([`speculation`](Self::speculation)
    /// `None`) for a request whose sampler has a constraint and draws no
    /// random numbers: each selects its token and verifies the grammar's
    /// forced tokens after it in the same pass, emitting the tokens one-token
    /// steps would select (`constrained_multi_token_decode`, Gufo #1855). The
    /// host runs them for such a request decoding alone with a budget above
    /// one token; every other decode stays a one-token step.
    fn constrained_speculation(&self) -> Option<&dyn Speculation<Self::State>> {
        None
    }

    /// The image input, when this engine was loaded with one.
    fn images(&self) -> Option<&Self::Images> {
        None
    }

    /// Runs `f` on the stream the engine's work is ordered on, under its
    /// lock: the host orders cache copies there.
    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T;

    /// Runs `f` on the engine's stream and the further streams a state's
    /// work may be queued on (a drafter's), under its lock: unless its calls
    /// end settled ([`EngineInfo::calls_end_settled`]), the host fences a
    /// state's work on each after every call, and a capture waits for those
    /// fences instead of the streams, which carry other states' work too.
    fn with_streams<T>(&self, f: impl FnOnce(&Stream, &[&Stream]) -> T) -> T {
        self.with_stream(|stream| f(stream, &[]))
    }

    /// Runs `f` on the device pieces of a [`Storage::State`](crate::Storage::State)
    /// component the state reads through the engine instead of holding it
    /// ([`EngineState::device`] gives `None`), such as an in-pass
    /// checkpoint's state the executor keeps, or a valid prefix of the
    /// state's buffer: ascending, disjoint byte ranges, bytes no piece
    /// covers reading as zeros. `f` only queues copies of the settled
    /// pieces, under whatever lock keeps them; the host waits for those
    /// copies before the state's next call or invalidation, after which the
    /// engine may reuse that memory. `None`, without calling `f`, when the
    /// engine has none (the state keeps the component on the host).
    fn with_engine_pieces<T>(
        &self,
        state: &Self::State,
        part: u32,
        layer: u32,
        f: impl FnOnce(&[Piece<'_>]) -> T,
    ) -> Option<T> {
        let _ = (state, part, layer, f);
        None
    }

    /// [`with_stream`](Self::with_stream) without waiting: `None`, without
    /// calling `f`, while another thread holds the lock.
    fn try_with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> Option<T> {
        Some(self.with_stream(f))
    }

    /// Frees memory only work needs.
    fn idle(&self) {}

    fn poll_device(&self) -> DeviceStatus {
        DeviceStatus::Usable
    }

    /// Batches of concurrent requests this engine decoded one at a time
    /// after the batch itself failed ([`BatchFallbacks`]); read without the
    /// engine's locks. An engine that never batches keeps the default.
    fn batch_fallbacks(&self) -> BatchFallbacks {
        BatchFallbacks::default()
    }

    /// The text adapters the engine applies to its states (`TextLora`,
    /// Gufo #1536, #1978): LoRA factors and steering vectors. An engine
    /// without them keeps the default, and the host refuses `--lora` and
    /// the steering options.
    fn text_lora(&self) -> Option<&dyn EngineLora<Self::State>> {
        None
    }
}

/// An engine's text adapters (`TextLoraCapability` of Gufo's runners): the
/// host keeps the registry and resets a populated state whose selection an
/// install changed.
pub trait EngineLora<S>: Send + Sync {
    /// Registers the LoRA adapter at `path` (`Register`).
    fn register(&self, path: &str) -> Result<TextLoraRegistration>;
    /// Registers the control vector at `path` (`RegisterSteering`).
    fn register_steering(&self, path: &str, kind: TextAdapterKind) -> Result<TextLoraRegistration> {
        let _ = kind;
        Err(unsupported_steering(path))
    }
    /// Installs `selection` on `state`, `None` selecting the stock model
    /// (`InstallLora`): true when the state's plan changed.
    fn install(&self, state: &mut S, selection: Option<Arc<TextLoraSelection>>) -> Result<bool>;
    /// The failure of an install whose changed selection cannot reset the
    /// populated state's continuation, in the model's own words (Gufo's
    /// runners: "Qwen cannot reset changed selection", or the qwen4exp
    /// model's display name before "cannot reset a changed adapter
    /// selection").
    fn reset_refusal(&self) -> String;
    /// Fits the session resources after every registration, before the
    /// host reads the claim or creates a state (`FinalizeRegistration`).
    fn finalize_registration(&self, sessions: usize) -> Result<()> {
        let _ = sessions;
        Ok(())
    }
}

/// The prompt an engine's image input travels with: the runner's prompt
/// context.
pub type ImagesPrompt<E> = <<E as Engine>::Images as ImageInput>::Prompt;
