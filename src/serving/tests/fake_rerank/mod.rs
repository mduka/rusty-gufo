//! Reranking models for the service tests: a scoring function over a
//! request's query and documents, with the ID the test gives.

#![allow(dead_code)]

use gufo_ext_rerank::{
    CancellationCheck, EmbeddingPartType, RerankInfo, RerankInput, RerankModel,
    RerankRequestOptions, RerankScores, RerankStatus,
};

/// The scoring function of a fake model.
pub trait Score:
    Fn(
        &RerankInput,
        &[RerankInput],
        &RerankRequestOptions,
        Option<&CancellationCheck>,
        &mut RerankScores,
        &mut String,
    ) -> RerankStatus
    + Send
    + Sync
{
}

impl<F> Score for F where
    F: Fn(
            &RerankInput,
            &[RerankInput],
            &RerankRequestOptions,
            Option<&CancellationCheck>,
            &mut RerankScores,
            &mut String,
        ) -> RerankStatus
        + Send
        + Sync
{
}

struct Fake<F> {
    info: RerankInfo,
    score: F,
}

impl<F: Score> RerankModel for Fake<F> {
    fn info(&self) -> &RerankInfo {
        &self.info
    }

    fn rerank(
        &self,
        query: &RerankInput,
        documents: &[RerankInput],
        request: &RerankRequestOptions,
        is_cancelled: Option<&CancellationCheck>,
        out: &mut RerankScores,
        error: &mut String,
    ) -> RerankStatus {
        (self.score)(query, documents, request, is_cancelled, out, error)
    }
}

/// A model without an ID of its own that scores with `score`.
pub fn model(score: impl Score + 'static) -> Box<dyn RerankModel> {
    named("", score)
}

/// A model named `model_id` that scores with `score`.
pub fn named(model_id: &str, score: impl Score + 'static) -> Box<dyn RerankModel> {
    Box::new(Fake { info: RerankInfo { model_id: model_id.into() }, score })
}

/// The text parts of an input, joined.
pub fn text(input: &RerankInput) -> String {
    input
        .content
        .iter()
        .filter(|part| part.kind == EmbeddingPartType::Text)
        .map(|part| part.value.as_str())
        .collect()
}

/// Scores a document by the number of its characters and counts that plus
/// two tokens (`SizeScoringRunner`).
pub fn by_size() -> Box<dyn RerankModel> {
    model(|_, documents, _, _, scores, _| {
        for document in documents {
            let text = text(document);
            scores.scores.push(text.len() as f32);
            scores.token_counts.push(text.len() + 2);
        }
        RerankStatus::Ok
    })
}
