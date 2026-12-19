//! The extension API's LLM contract. An extension supplies the model: an
//! engine with its forward pass over an inventoried state, its tokenizer,
//! prompt format and image input. The host supplies the operation: the
//! runner the serving layer drives, the component-cache adapter derived from
//! the inventory, prefill stepping, next-token selection, batching and the
//! loop around speculation (`gufo-engine-runner`).
//!
//! An engine never sees a request, the cache or the scheduler. What the
//! host's sampler needs of the next row travels into the pass that computes
//! it ([`RowWant`]); a speculation round draws with a working copy of the
//! request's sampler ([`RoundLane`]).

#![forbid(unsafe_code)]

pub mod engine;
pub mod head;
pub mod image;
pub mod inventory;
pub mod prompt;
pub mod speculation;

pub use engine::{
    DecodeLane, Embedding, Engine, EngineInfo, EngineLora, EngineResources, EngineState,
    ImagesPrompt, InPassCheckpoints, PassImage, PassInput, PassProgress,
};
pub use head::{
    Frontier, FrontierRow, LogitHead, LogitHeadFilter, NO_HEAD, RowWant, head_filter_for,
    sample_with_head,
};
pub use image::{Encode, ImageInput, ImagePrompt, ImageSpan, NoImages};
pub use inventory::{Component, GatherLaunch, Inventory, Piece, PieceMut, Storage, Transfers};
pub use prompt::{PromptFormat, Tokenizer};
pub use speculation::{
    Concurrency, Judge, Round, RoundLane, SamplerJudge, Speculation, TurnPolicy,
};
