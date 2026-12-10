//! Host-only probing of a model directory (`probe.{hpp,cpp}`).

use std::path::Path;

use gufo_core::json;

use crate::config::ModelConfig;

/// Text of the reranker's chat template (`kRerankerMarker`).
const RERANKER_MARKER: &str = "Judge whether the Document meets the requirements";

/// The file's bytes when it reads and holds at most `limit` bytes (`Slurp`).
fn slurp(path: &Path, limit: usize) -> Option<Vec<u8>> {
    std::fs::read(path).ok().filter(|bytes| bytes.len() <= limit)
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack.windows(needle.len()).any(|window| window == needle.as_bytes())
}

/// `LooksLikeReranker`.
fn looks_like_reranker(root: &Path) -> bool {
    if slurp(&root.join("chat_template.jinja"), 1 << 20)
        .is_some_and(|text| contains(&text, RERANKER_MARKER))
    {
        return true;
    }
    if slurp(&root.join("README.md"), 1 << 20)
        .is_some_and(|text| contains(&text, "# Qwen3-Reranker"))
    {
        return true;
    }
    // Older snapshots carry no template file: the template text lives in
    // tokenizer_config.json only when it was added explicitly, so accept the
    // directory name as the last resort.
    root.file_name()
        .map(|name| name.to_string_lossy().to_ascii_lowercase())
        .is_some_and(|name| name.contains("qwen3-reranker"))
}

/// `ProbeQwen3Reranker`: true when `model_root` is an official
/// Qwen3-Reranker checkpoint this model runs: config.json names
/// `Qwen3ForCausalLM`, the reranker chat template (chat_template.jinja) or
/// README is present and model.safetensors exists. A plain Qwen3 language
/// model is not claimed. The shape is checked by [`resolve`].
pub fn probe(model_root: &Path) -> bool {
    let Some(config) = slurp(&model_root.join("config.json"), 1 << 20) else {
        return false;
    };
    let Ok(root) = json::parse(&config) else {
        return false;
    };
    let is_qwen3 = root.find("architectures").is_some_and(|architectures| {
        architectures.is_array()
            && architectures
                .items()
                .iter()
                .any(|name| name.is_string() && name.str() == "Qwen3ForCausalLM")
    });
    is_qwen3 && model_root.join("model.safetensors").exists() && looks_like_reranker(model_root)
}

/// `ResolveQwen3Reranker`: checks the artifacts the model needs; the error
/// names the first missing or unsupported item.
pub fn resolve(model_root: &Path) -> Result<(), String> {
    for file in ["config.json", "model.safetensors", "tokenizer.json"] {
        if !model_root.join(file).exists() {
            return Err(format!("missing {file} in {}", model_root.display()));
        }
    }
    ModelConfig::read(model_root)?.supported()
}
