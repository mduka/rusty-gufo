//! The probe claims the reranker checkpoint and nothing else (Gufo's
//! `tests/probe_test.cpp`), and config.json's shape check (`config.cpp`).

use std::path::{Path, PathBuf};

use gufo_qwen3_reranker::{ModelConfig, probe, resolve};

const CONFIG: &str = r#"{"architectures":["Qwen3ForCausalLM"],"head_dim":128,"hidden_size":1024,
"intermediate_size":3072,"num_attention_heads":16,"num_hidden_layers":28,"num_key_value_heads":8,
"rms_norm_eps":1e-06,"rope_theta":1000000,"tie_word_embeddings":true,"vocab_size":151669}"#;

const TEMPLATE: &str = "<|im_start|>system\nJudge whether the Document meets the requirements ...";

fn make(
    base: &Path,
    name: &str,
    config: &str,
    weights: bool,
    template: &str,
    tokenizer: bool,
) -> PathBuf {
    let dir = base.join(name);
    std::fs::create_dir_all(&dir).expect("model directory");
    std::fs::write(dir.join("config.json"), config).expect("config.json");
    if weights {
        std::fs::write(dir.join("model.safetensors"), "x").expect("model.safetensors");
    }
    if tokenizer {
        std::fs::write(dir.join("tokenizer.json"), "{}").expect("tokenizer.json");
    }
    if !template.is_empty() {
        std::fs::write(dir.join("chat_template.jinja"), template).expect("chat_template.jinja");
    }
    dir
}

#[test]
fn the_probe_claims_the_reranker_checkpoint_and_nothing_else() {
    let base = tempfile::tempdir().expect("temporary directory");
    let base = base.path();
    let good = make(base, "model-a", CONFIG, true, TEMPLATE, true);
    assert!(probe(&good), "reranker checkpoint is claimed");
    assert_eq!(resolve(&good), Ok(()), "reranker artifacts resolve");

    assert!(
        !probe(&make(base, "plain-qwen3", CONFIG, true, "", true)),
        "a plain Qwen3 language model (no reranker template) is not claimed"
    );
    assert!(
        !probe(&make(base, "no-weights", CONFIG, false, TEMPLATE, true)),
        "missing model.safetensors is not claimed"
    );
    let other = CONFIG.replace("Qwen3ForCausalLM", "LlamaForCausalLM");
    assert!(
        !probe(&make(base, "llama", &other, true, TEMPLATE, true)),
        "other architectures are not claimed"
    );
    assert!(!probe(&base.join("absent")), "a missing directory is not claimed");

    let big = CONFIG.replacen("1024", "2560", 1);
    let b4 = make(base, "qwen3-reranker-4b", &big, true, TEMPLATE, true);
    assert!(probe(&b4), "a larger Qwen3 reranker is probed as a reranker");
    assert!(
        resolve(&b4).is_err_and(|error| !error.is_empty()),
        "but resolve reports the unsupported shape"
    );
    let no_tokenizer = make(base, "no-tokenizer", CONFIG, true, TEMPLATE, false);
    assert!(resolve(&no_tokenizer).is_err(), "resolve reports a missing tokenizer.json");
}

#[test]
fn the_directory_name_is_the_last_resort() {
    let base = tempfile::tempdir().expect("temporary directory");
    let dir = make(base.path(), "Qwen3-Reranker-0.6B", CONFIG, true, "", true);
    assert!(probe(&dir));
    let readme = make(base.path(), "snapshot", CONFIG, true, "", true);
    assert!(!probe(&readme));
    std::fs::write(readme.join("README.md"), "# Qwen3-Reranker-0.6B\n").expect("README.md");
    assert!(probe(&readme));
}

#[test]
fn config_json_reads_the_geometry_and_refuses_other_shapes() {
    let config = ModelConfig::parse(CONFIG.as_bytes()).expect("config.json");
    assert_eq!(config, ModelConfig::default());
    assert_eq!(config.supported(), Ok(()));
    let untied = CONFIG.replace(r#""tie_word_embeddings":true"#, r#""tie_word_embeddings":false"#);
    assert!(ModelConfig::parse(untied.as_bytes()).expect("config.json").supported().is_err());
    // A missing field reads as 0, which the shape check refuses; a missing
    // tie reads as tied.
    let missing = ModelConfig::parse(br#"{"num_hidden_layers":28}"#).expect("config.json");
    assert_eq!(missing.hidden, 0);
    assert!(missing.tied);
    assert_eq!(
        missing.supported(),
        Err("unsupported model shape (this build runs Qwen3-Reranker-0.6B only)".into())
    );
    let small_vocab = CONFIG.replace("151669", "9693");
    assert!(ModelConfig::parse(small_vocab.as_bytes()).expect("config.json").supported().is_err());
    assert!(ModelConfig::parse(b"{").is_err_and(|e| e.starts_with("config.json: ")));
}
