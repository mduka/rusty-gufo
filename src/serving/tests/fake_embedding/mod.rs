//! Embedding models for the service tests: an embedding function over a
//! request's inputs, admitted one request at a time unless declared
//! concurrent. They declare EmbeddingGemma 2's ID
//! (`gufo_embedding_gemma2::embedding::info`, which needs HIP and so stays
//! out of these tests) unless they declare their own.

#![allow(dead_code)]

use gufo_ext_embedding::{
    CancellationCheck, EmbeddingBatch, EmbeddingInfo, EmbeddingInput, EmbeddingModel,
    EmbeddingRequestOptions, EmbeddingStatus, MediaReader,
};

struct Fake<F> {
    info: EmbeddingInfo,
    embed: F,
}

impl<F> EmbeddingModel for Fake<F>
where
    F: Fn(
            &[EmbeddingInput],
            &EmbeddingRequestOptions,
            &mut dyn MediaReader,
            Option<&CancellationCheck>,
            &mut EmbeddingBatch,
            &mut String,
        ) -> EmbeddingStatus
        + Send
        + Sync,
{
    fn info(&self) -> &EmbeddingInfo {
        &self.info
    }

    fn embed(
        &self,
        inputs: &[EmbeddingInput],
        request: &EmbeddingRequestOptions,
        media: &mut dyn MediaReader,
        is_cancelled: Option<&CancellationCheck>,
        batch: &mut EmbeddingBatch,
        error: &mut String,
    ) -> EmbeddingStatus {
        (self.embed)(inputs, request, media, is_cancelled, batch, error)
    }
}

/// The ID EmbeddingGemma 2 declares.
pub fn gemma() -> EmbeddingInfo {
    EmbeddingInfo { model_id: "embeddinggemma-2".into(), aliases: Vec::new(), concurrent: false }
}

/// A model with EmbeddingGemma 2's ID, admitted one request at a time, that
/// embeds the inputs with the request's options into the batch or sets the
/// error.
pub fn model(
    embed: impl Fn(
        &[EmbeddingInput],
        &EmbeddingRequestOptions,
        &mut EmbeddingBatch,
        &mut String,
    ) -> EmbeddingStatus
    + Send
    + Sync
    + 'static,
) -> Box<dyn EmbeddingModel> {
    declared(gemma(), move |inputs, request, _, _, batch, error| {
        embed(inputs, request, batch, error)
    })
}

/// A model that declares `info` and also takes the host's media reads and
/// the cancellation check.
pub fn declared(
    info: EmbeddingInfo,
    embed: impl Fn(
        &[EmbeddingInput],
        &EmbeddingRequestOptions,
        &mut dyn MediaReader,
        Option<&CancellationCheck>,
        &mut EmbeddingBatch,
        &mut String,
    ) -> EmbeddingStatus
    + Send
    + Sync
    + 'static,
) -> Box<dyn EmbeddingModel> {
    Box::new(Fake { info, embed })
}
