//! The extension API's rerank contract (Gufo's `src/ext/rerank.hpp`): a
//! loaded model declares what it serves ([`RerankInfo`]) and scores one
//! request's documents against its query per call ([`RerankModel`]). A
//! request is one query and N documents, handed to the model whole, so it can
//! share work across the documents and across concurrent requests. The model
//! owns the template that frames each pair, tokenization, truncation, packing
//! and scheduling; the host owns the HTTP routes, `top_n`, sorting and
//! `usage`.
//!
//! A crate of its own, apart from `gufo-ext-llm`'s engine: it needs no HIP,
//! so the serving layer stays without it.

#![forbid(unsafe_code)]

pub use gufo_ext_embedding::{CancellationCheck, EmbeddingPart, EmbeddingPartType};

/// A query or one document: text, image, audio and video parts in order, as
/// embeddings take them (`RerankInput`; an image is a URL or data URL, a
/// video or audio clip a URL or base64 data). The host passes every kind it
/// parses; a model returns [`RerankStatus::UnsupportedInput`] for a kind it
/// cannot score. A document may be one empty text part, a query never is.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RerankInput {
    pub content: Vec<EmbeddingPart>,
}

impl RerankInput {
    /// One text part.
    pub fn text(value: impl Into<String>) -> Self {
        Self { content: vec![EmbeddingPart::text(value)] }
    }
}

/// Relevance scores for one request, in document order (`RerankScores`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RerankScores {
    /// One score per document. A higher score is more relevant. The host
    /// sorts and trims; it applies no normalization, so the scale is the
    /// model's own.
    pub scores: Vec<f32>,
    /// Tokens evaluated per document, including the template, after any
    /// truncation. The host sums them for `usage`.
    pub token_counts: Vec<usize>,
    /// Index of the offending document, set only with
    /// [`RerankStatus::InputTooLong`].
    pub failed_index: usize,
}

/// How a call ended (`RerankStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RerankStatus {
    Ok,
    Cancelled,
    InputTooLong,
    InvalidInput,
    /// The input holds a part of a kind the model cannot score, such as an
    /// image for a text-only model. The error names the kind.
    UnsupportedInput,
    Failed,
    /// The device failed a probe after an error. The service stays lost.
    DeviceLost,
}

/// Per-request choices that change how a query and its documents are scored
/// (`RerankRequestOptions`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RerankRequestOptions {
    /// Task instruction for models that take one. Empty selects the model's
    /// own default.
    pub instruction: String,
    /// Truncate a pair that exceeds the model's limit instead of returning
    /// [`RerankStatus::InputTooLong`].
    pub truncate: bool,
}

/// What a loaded model serves.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RerankInfo {
    /// The model identifier a client may send as `model` (`ModelId`). Empty
    /// means the host uses the served model name alone.
    pub model_id: String,
}

/// A loaded reranking model (`RerankRunner`). Calls may overlap; the model
/// serializes the device itself.
pub trait RerankModel: Send + Sync {
    fn info(&self) -> &RerankInfo;

    /// Scores every document against `query` into `out`, which the host
    /// resets first (`Rerank`). On [`RerankStatus::Ok`], `out.scores` and
    /// `out.token_counts` hold one entry per document in input order. Any
    /// other status says why not, with `error` a human-readable message and,
    /// for [`RerankStatus::InputTooLong`], `out.failed_index` the document.
    /// `is_cancelled` is polled between device batches.
    fn rerank(
        &self,
        query: &RerankInput,
        documents: &[RerankInput],
        request: &RerankRequestOptions,
        is_cancelled: Option<&CancellationCheck>,
        out: &mut RerankScores,
        error: &mut String,
    ) -> RerankStatus;

    /// The device was lost after an error; every later call fails.
    fn device_lost(&self) -> bool {
        false
    }
}
