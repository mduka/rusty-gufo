//! The model of `gufo serve rerank` over the contract: the template, the
//! shared head, truncation and the refusals (Gufo's `runner.cpp`).
//!
//! ```sh
//! GUFO_QWEN3_RERANKER_MODEL=<dir> cargo test --profile gpu-test \
//!     -p gufo-qwen3-reranker --features gpu,models --test runner
//! ```

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use gufo_ext_rerank::{
    EmbeddingPart, EmbeddingPartType, RerankInput, RerankModel, RerankRequestOptions, RerankScores,
    RerankStatus,
};
use gufo_qwen3_reranker::engine::{Engine, EngineOptions};
use gufo_qwen3_reranker::prompt::{MAX_PAIR_TOKENS, PromptBuilder};
use gufo_qwen3_reranker::runner::sigmoid;
use gufo_qwen3_reranker::{MODEL_ID, Qwen3Reranker};

fn rerank(
    model: &Qwen3Reranker,
    query: &RerankInput,
    documents: &[RerankInput],
    request: &RerankRequestOptions,
) -> (RerankStatus, RerankScores, String) {
    let mut out = RerankScores::default();
    let mut error = String::new();
    let status = model.rerank(query, documents, request, None, &mut out, &mut error);
    (status, out, error)
}

#[test]
fn scores_are_the_sigmoid_of_the_engine_margins_with_and_without_the_shared_head() {
    let root = common::model_root();
    let pairs: Vec<_> =
        common::golden_set("g40").into_iter().filter(|p| p.set == "t00").take(6).collect();
    let query = RerankInput::text(pairs[0].query.clone());
    let documents: Vec<RerankInput> =
        pairs.iter().map(|p| RerankInput::text(p.document.clone())).collect();
    let request =
        RerankRequestOptions { instruction: pairs[0].instruction.clone(), truncate: false };
    let expected: Vec<u32> = {
        // Full prefill of each pair, through the engine alone.
        let pb = PromptBuilder::load(&root, 151669).unwrap();
        let seqs: Vec<Vec<u32>> = pairs
            .iter()
            .map(|p| pb.build(&p.query, &p.instruction, &p.document, MAX_PAIR_TOKENS).ids)
            .collect();
        let mut engine = Engine::create(&root, EngineOptions::default()).unwrap();
        engine.score(&seqs, None, 0).unwrap().iter().map(|s| sigmoid(s.margin).to_bits()).collect()
    };
    let model = Qwen3Reranker::load(&root).unwrap();
    assert_eq!(model.info().model_id, MODEL_ID);
    let (status, out, error) = rerank(&model, &query, &documents, &request);
    assert_eq!(status, RerankStatus::Ok, "{error}");
    assert_eq!(out.scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(), expected);
    assert_eq!(out.token_counts, pairs.iter().map(|p| p.n_tokens).collect::<Vec<_>>());

    // Over-length documents: refused, or cut with truncate.
    let long = RerankInput::text("word ".repeat(10_000));
    let (status, out, _) = rerank(&model, &query, &[documents[0].clone(), long.clone()], &request);
    assert_eq!(status, RerankStatus::InputTooLong);
    assert_eq!(out.failed_index, 1);
    let truncating = RerankRequestOptions { truncate: true, ..request.clone() };
    let (status, out, error) = rerank(&model, &query, &[documents[0].clone(), long], &truncating);
    assert_eq!(status, RerankStatus::Ok, "{error}");
    assert_eq!(out.token_counts[1], MAX_PAIR_TOKENS);
    assert_eq!(out.scores[0].to_bits(), expected[0]);

    // A query that fills the pair is refused whatever truncate says.
    let huge = RerankInput::text("word ".repeat(10_000));
    let (status, _, _) = rerank(&model, &huge, &documents[..1], &truncating);
    assert_eq!(status, RerankStatus::InvalidInput);
    // No documents, and a part the model cannot score.
    assert_eq!(rerank(&model, &query, &[], &request).0, RerankStatus::InvalidInput);
    let image = RerankInput {
        content: vec![EmbeddingPart { kind: EmbeddingPartType::Image, value: "data:".into() }],
    };
    let (status, _, error) = rerank(&model, &query, &[image], &request);
    assert_eq!(status, RerankStatus::UnsupportedInput);
    assert_eq!(error, "document 0 has an image part; Qwen3-Reranker scores text only");
    assert!(!model.device_lost());
}
