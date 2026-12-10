//! The checkpoint and the golden sets the model tests share. A test that
//! needs the checkpoint fails (rather than skips) when
//! `GUFO_QWEN3_RERANKER_MODEL` is unset: a missing model is not a pass.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use gufo_core::json::{self, Value};

/// `GUFO_QWEN3_RERANKER_MODEL`: the Qwen3-Reranker-0.6B directory
/// (`Qwen/Qwen3-Reranker-0.6B` at e61197ed45024b0ed8a2d74b80b4d909f1255473),
/// as Gufo's devlab names it.
pub fn model_root() -> PathBuf {
    let root = std::env::var_os("GUFO_QWEN3_RERANKER_MODEL")
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
        .expect(
            "set GUFO_QWEN3_RERANKER_MODEL to the Qwen3-Reranker-0.6B directory \
             (Qwen/Qwen3-Reranker-0.6B at e61197ed45024b0ed8a2d74b80b4d909f1255473)",
        );
    for file in ["config.json", "model.safetensors", "tokenizer.json"] {
        assert!(
            root.join(file).is_file(),
            "GUFO_QWEN3_RERANKER_MODEL={} has no {file}",
            root.display()
        );
    }
    root
}

/// `tests/goldens`, from `reference/run_official.py` of Gufo's model
/// directory, independently of the template.
pub fn goldens() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/goldens")
}

pub fn read_json(path: &std::path::Path) -> Value {
    let text = std::fs::read(path).unwrap_or_else(|_| panic!("cannot read {}", path.display()));
    json::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// One pair of a golden set.
#[derive(Debug, Clone)]
pub struct GoldenPair {
    pub id: String,
    /// The query set it belongs to.
    pub set: String,
    pub query: String,
    pub instruction: String,
    pub document: String,
    /// Token ids of Hugging Face's tokenizer (`hf_ids.json`).
    pub ids: Vec<u32>,
    /// The f32 reference (`ref_fp32.json`).
    pub margin: f64,
    pub n_tokens: usize,
    pub truncated: bool,
}

/// The pairs of `tests/goldens/<name>`, in `hf_ids.json` order.
pub fn golden_set(name: &str) -> Vec<GoldenPair> {
    let dir = goldens().join(name);
    let ids = read_json(&dir.join("hf_ids.json"));
    let reference = read_json(&dir.join("ref_fp32.json"));
    let pairs = read_json(&dir.join("pairs.json"));
    let by_id: BTreeMap<String, &Value> =
        pairs.items().iter().map(|p| (p.member_str("id", ""), p)).collect();
    ids.members()
        .iter()
        .map(|(id, tokens)| {
            let pair = by_id.get(id).unwrap_or_else(|| panic!("{name}: no pair {id}"));
            let r = reference.find(id).unwrap_or_else(|| panic!("{name}: no reference for {id}"));
            GoldenPair {
                id: id.clone(),
                set: pair.member_str("set", ""),
                query: pair.member_str("query", ""),
                instruction: pair.member_str("instruction", ""),
                document: pair.member_str("document", ""),
                ids: tokens.items().iter().map(|v| v.as_double(-1.0) as u32).collect(),
                margin: r.member_double("margin", f64::NAN),
                n_tokens: r.member_size("n_tokens", 0),
                truncated: r.find("truncated").is_some_and(|t| t.as_bool(false)),
            }
        })
        .collect()
}
