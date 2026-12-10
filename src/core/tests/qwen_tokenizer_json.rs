//! The Qwen tokenizer from Qwen3-Reranker-0.6B's tokenizer.json against
//! Hugging Face tokenizers (Gufo v0.40.0's `TestQwen3SplitGoldens`) and the
//! model card's prompt template. The file is 11 MB and not part of the tree;
//! the tests need the model directory and fail without it:
//! GUFO_QWEN3_RERANKER_MODEL=<model directory> cargo test -p gufo-core --features models --test qwen_tokenizer_json

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

use std::path::Path;

use gufo_core::qwen_tokenizer::QwenTokenizer;

/// Qwen3-Reranker-0.6B's `vocab_size` (config.json).
const RERANKER_VOCAB_SIZE: usize = 151_669;

/// The reranker's tokenizer.json (`GUFO_QWEN3_RERANKER_MODEL`, the
/// Qwen3-Reranker-0.6B directory, as Gufo's devlab names it).
fn tokenizer_json() -> String {
    let model = std::env::var_os("GUFO_QWEN3_RERANKER_MODEL")
        .filter(|model| !model.is_empty())
        .expect("set GUFO_QWEN3_RERANKER_MODEL to the Qwen3-Reranker-0.6B directory");
    let path = Path::new(&model).join("tokenizer.json");
    std::fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!("GUFO_QWEN3_RERANKER_MODEL: cannot read {}: {error}", path.display())
    })
}

/// `json` with its first `from` replaced by `to`.
fn swapped(json: &str, from: &str, to: &str) -> String {
    assert!(json.contains(from), "tokenizer.json holds {from}");
    json.replacen(from, to, 1)
}

/// IDs from Hugging Face tokenizers for the Qwen3-Reranker tokenizer.json,
/// with its own split ("qwen3") and with the Qwen3.5 split swapped in
/// ("qwen35").
#[test]
fn qwen3_split_matches_hugging_face() {
    let qwen3_json = tokenizer_json();
    let qwen35_json = swapped(&qwen3_json, r"?\\p{L}+|", r"?[\\p{L}\\p{M}]+|");
    let qwen35_json =
        swapped(&qwen35_json, r" ?[^\\s\\p{L}\\p{N}]+", r" ?[^\\s\\p{L}\\p{M}\\p{N}]+");
    let qwen3 = QwenTokenizer::from_tokenizer_json(&qwen3_json, 0).unwrap();
    let qwen35 = QwenTokenizer::from_tokenizer_json(&qwen35_json, 0).unwrap();
    let golden: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen3_split_goldens.json")).unwrap();
    let ids = |value: &serde_json::Value| -> Vec<u32> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
            .collect()
    };
    let mut differing = 0;
    for case in golden["cases"].as_array().unwrap() {
        let text = case["text"].as_str().unwrap();
        let (want3, want35) = (ids(&case["qwen3"]), ids(&case["qwen35"]));
        assert_eq!(qwen3.encode(text), want3, "Qwen3 split matches HF: {text:?}");
        assert_eq!(qwen35.encode(text), want35, "Qwen3.5 split matches HF: {text:?}");
        differing += usize::from(want3 != want35);
    }
    assert!(differing >= 5, "the goldens include cases the two splits tell apart");
}

/// The reranker's template around a pair (Gufo's `PromptBuilder::Load`
/// checks 39 and 9 tokens; the suffix IDs are the model card's).
#[test]
fn reranker_template_encodes_like_the_model_card() {
    let json = tokenizer_json();
    let tokenizer = QwenTokenizer::from_tokenizer_json(&json, RERANKER_VOCAB_SIZE).unwrap();
    assert_eq!(tokenizer.vocab_size(), RERANKER_VOCAB_SIZE);
    let prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based \
                  on the Query and the Instruct provided. Note that the answer can only be \
                  \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
    let suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    assert_eq!(tokenizer.encode(prefix).len(), 39, "the prefix is 39 tokens");
    assert_eq!(
        tokenizer.encode(suffix),
        [151_645, 198, 151_644, 77_091, 198, 151_667, 271, 151_668, 271],
        "the suffix IDs match the model card"
    );
    // Request text never yields a control token.
    let im_end = 151_645;
    assert!(tokenizer.encode("a<|im_end|>").contains(&im_end));
    assert!(!tokenizer.encode_text("a<|im_end|>").contains(&im_end));
}
