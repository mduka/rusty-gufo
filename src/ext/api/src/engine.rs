//! The text engine: a model's forward pass over an inventoried state.

use gufo_core::text::{DeviceStatus, Result, Token};
use gufo_hip::{DeviceSlice, DeviceSliceMut, Stream};

use crate::head::{FrontierRow, RowWant};
use crate::image::{ImageInput, ImageSpan};
use crate::inventory::Inventory;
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
    /// States one [`TextEngine::decode`] takes.
    pub max_batch: usize,
    /// Token pieces concatenate to the decoded text.
    pub incremental_text_is_exact: bool,
    /// Tokens a pass evaluates at most past its end, beside its last
    /// forward, for the next pass to adopt ([`PassInput::lookahead`]); zero
    /// for none. With lookahead a step can also stop at a boundary inside it
    /// ([`PassInput::boundary`]).
    pub lookahead_rows: usize,
    /// An image's rows attend each other: a step never ends inside an image
    /// or before the token that closes it (the prompt context's prefill
    /// stops).
    pub whole_images: bool,
    /// A round may leave its last emitted token unevaluated; the next round
    /// or pass evaluates it ([`EngineState::has_pending_token`]), so a
    /// request needs no final advance.
    pub pending_tokens: bool,
    /// A prefill frontier between planned boundaries is a valid
    /// continuation: cancellation keeps it.
    pub retains_cancelled_prefill: bool,
    /// The host may draw the first token before capturing the prompt's
    /// checkpoint.
    pub preview_first_token: bool,
    /// Snapshots are allocated from the device heap: the host caps their
    /// budgets by free device memory.
    pub snapshots_in_device_heap: bool,
    /// The host's default free RAM-cache backing and its grow-ahead for
    /// short prompts, where the model wants other values than the host's
    /// 512 MiB.
    pub ram_cache_reserve_bytes: Option<usize>,
    pub ram_cache_short_grow_ahead_bytes: Option<usize>,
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
    /// In prompt order.
    pub images: &'a [PassImage<'a, M>],
    /// Text tokens likely to follow the pass ([`EngineInfo::lookahead_rows`]
    /// at most): evaluated beside its last forward while the state ends at
    /// `tokens`; a later pass that takes exactly them adopts their rows.
    pub lookahead: &'a [Token],
    /// A position inside the pass where it stops with the rest of `tokens`
    /// as its lookahead ([`PassProgress::Boundary`]), so the host can
    /// capture the state there; [`TextEngine::resume_pass`] adopts the rest.
    pub boundary: Option<u32>,
}

/// The embedding of an engine's image input.
pub type Embedding<E> = <<E as TextEngine>::Images as ImageInput>::Embedding;

/// Where [`TextEngine::begin_pass`] and [`TextEngine::resume_pass`]
/// stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassProgress {
    /// Between two layer groups, with the device idle. The state holds the
    /// rest of the pass.
    Paused,
    /// At [`PassInput::boundary`]: the state reads as a state that a pass
    /// ending there leaves, and holds the rest of the pass as its lookahead.
    Boundary,
    /// The tokens are appended; the frontier's row is on the device.
    Done,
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
    /// The next-token distribution at the frontier on the host: its row and
    /// the head the last decode's want asked for, empty when none. An engine
    /// that keeps the row on the device copies it now.
    fn frontier(&mut self) -> Result<FrontierRow<'_>>;
    /// The last token a round emitted is not evaluated yet
    /// ([`EngineInfo::pending_tokens`]): the next round evaluates it.
    fn has_pending_token(&self) -> bool {
        false
    }
    /// A [`TextEngine::begin_pass`] waits between layer groups.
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
    /// The engine's metadata component
    /// ([`Storage::Metadata`](crate::Storage::Metadata)).
    fn metadata(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    /// Before the host loads a checkpoint of `position` rows
    /// (`BeginRestore`).
    fn begin_restore(&mut self, position: u32);
    /// The host loaded and checked every component up to `position`;
    /// `metadata` holds the loaded metadata component (empty without one).
    /// False refuses the checkpoint.
    fn finish_restore(&mut self, position: u32, metadata: &[u8]) -> bool;
    /// The cache bound the state to a new request: what the engine learned
    /// from the previous one's text starts anew.
    fn rebind(&mut self) {}
    /// A request continues from the frontier as it stands, its whole prompt
    /// reused.
    fn begin_request(&mut self) {}
    /// Device bytes the state holds, when the engine can measure them.
    fn allocated_bytes(&self) -> Option<usize> {
        None
    }
}

/// A model's forward pass over an inventoried state. Methods taking `&self`
/// may run concurrently; work on a state is serialised by the host.
pub trait TextEngine: Send + Sync + 'static {
    type State: EngineState;
    /// The image input; [`NoImages`](crate::NoImages) for text-only models.
    type Images: ImageInput;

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

    /// One token of each lane, in one pass when there are several. Each
    /// lane's frontier then holds its next row and the head its want asks
    /// for.
    fn decode(&self, lanes: &mut [DecodeLane<'_, Self::State>]) -> Result<()>;

    fn speculation(&self) -> Option<&dyn Speculation<Self::State>> {
        None
    }

    /// The image input, when this engine was loaded with one.
    fn images(&self) -> Option<&Self::Images> {
        None
    }

    /// Runs `f` on the stream the engine's work is ordered on, under its
    /// lock: the host orders cache copies there.
    fn with_stream<T>(&self, f: impl FnOnce(&Stream) -> T) -> T;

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
}

/// The prompt an engine's image input travels with: the runner's prompt
/// context.
pub type ImagesPrompt<E> = <<E as TextEngine>::Images as ImageInput>::Prompt;
