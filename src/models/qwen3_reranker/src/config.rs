//! `config.json` of a Qwen3-Reranker checkpoint (`config.{hpp,cpp}`): the
//! geometry and the check that only Qwen3-Reranker-0.6B's runs.

use std::path::Path;

use gufo_core::json;

/// The token rows of the head: "yes" and "no" in the Qwen3 vocabulary
/// (`kYes`, `kNo`).
pub const YES_TOKEN: i32 = 9693;
pub const NO_TOKEN: i32 = 2152;

/// `ModelConfig`; the defaults are Qwen3-Reranker-0.6B's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelConfig {
    pub layers: i32,
    pub hidden: i32,
    pub heads: i32,
    pub kv_heads: i32,
    pub head_dim: i32,
    pub inter: i32,
    pub vocab: i32,
    pub eps: f32,
    pub rope_theta: f64,
    pub tied: bool,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            layers: 28,
            hidden: 1024,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            inter: 3072,
            vocab: 151669,
            eps: 1e-6,
            rope_theta: 1e6,
            tied: true,
        }
    }
}

impl ModelConfig {
    /// Parses the text of `config.json` (`ReadModelConfig` after the read).
    /// A missing or non-numeric field reads as 0 (`rms_norm_eps` as 1e-6,
    /// `rope_theta` as 1e6), which [`ModelConfig::supported`] then refuses.
    pub fn parse(text: &[u8]) -> Result<Self, String> {
        let root = json::parse(text).map_err(|error| format!("config.json: {error}"))?;
        let num = |key: &str, default: f64| match root.find(key) {
            Some(value) if value.is_number() => value.as_double(default),
            _ => default,
        };
        // C++ `static_cast<int>` of a double; Rust's `as` saturates where
        // C++ is undefined, which only an absurd file reaches.
        Ok(Self {
            layers: num("num_hidden_layers", 0.0) as i32,
            hidden: num("hidden_size", 0.0) as i32,
            heads: num("num_attention_heads", 0.0) as i32,
            kv_heads: num("num_key_value_heads", 0.0) as i32,
            head_dim: num("head_dim", 0.0) as i32,
            inter: num("intermediate_size", 0.0) as i32,
            vocab: num("vocab_size", 0.0) as i32,
            eps: num("rms_norm_eps", 1e-6) as f32,
            rope_theta: num("rope_theta", 1e6),
            tied: root.find("tie_word_embeddings").is_none_or(|value| value.as_bool(true)),
        })
    }

    /// `ReadModelConfig`: `<dir>/config.json`.
    pub fn read(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read(&path).map_err(|_| format!("cannot read {}", path.display()))?;
        Self::parse(&text)
    }

    /// `SupportedShape`: true when the config is a shape this engine runs
    /// (today: Qwen3-Reranker-0.6B).
    pub fn supported(&self) -> Result<(), String> {
        let ok = self.layers == 28
            && self.hidden == 1024
            && self.heads == 16
            && self.kv_heads == 8
            && self.head_dim == 128
            && self.inter == 3072
            && self.tied
            // The yes/no token rows (9693, 2152) must exist.
            && self.vocab > YES_TOKEN;
        if ok {
            Ok(())
        } else {
            Err("unsupported model shape (this build runs Qwen3-Reranker-0.6B only)".into())
        }
    }
}
