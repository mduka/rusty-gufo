//! Refusals and the configuration on synthetic GGUF headers
//! (`tests/probe_test.cpp`). No device and no model files: `weights_model`
//! binds the released file.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "common/gguf_builder.rs"]
mod gguf_builder;

use gguf_builder::{Kv, TensorSpec, Value, build_gguf};
use gufo_core::gguf::Gguf;
use gufo_formats::GgmlType;
use gufo_inkling2::config::Inkling2Config;
use gufo_inkling2::probe::{probe_inkling2, probe_inkling2_gguf};
use gufo_inkling2::weights::{
    NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMENTS, is_supported_type, nvfp4_bytes,
};

const P: &str = "inkling2_loop";

fn key(k: &str) -> String {
    format!("{P}.{k}")
}

/// The metadata of Inkling 2 Mini (`ValidMeta`).
fn valid_meta() -> Vec<Kv> {
    let n = 24u32;
    // Layers 5, 11, 17, 23 are global.
    let swa: Vec<bool> = (0..n).map(|il| il % 6 != 5).collect();
    let mut kv = vec![
        Kv::new("general.architecture", Value::Str(P.into())),
        Kv::new(key("block_count"), Value::U32(n)),
        Kv::new(key("context_length"), Value::U32(1048576)),
        Kv::new(key("embedding_length"), Value::U32(2304)),
        Kv::new(key("feed_forward_length"), Value::U32(1152)),
        Kv::new(key("expert_feed_forward_length"), Value::U32(1152)),
        Kv::new(key("attention.head_count"), Value::U32Array(vec![24; n as usize])),
        Kv::new(key("attention.head_count_kv"), Value::U32Array(vec![8; n as usize])),
        Kv::new(key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        Kv::new(key("expert_count"), Value::U32(128)),
        Kv::new(key("expert_used_count"), Value::U32(8)),
        Kv::new(key("attention.key_length"), Value::U32(128)),
        Kv::new(key("attention.value_length"), Value::U32(128)),
        Kv::new(key("attention.key_length_swa"), Value::U32(128)),
        Kv::new(key("attention.value_length_swa"), Value::U32(128)),
        Kv::new(key("loop.gate_rank"), Value::U32(64)),
        Kv::new(key("vocab_size"), Value::U32(201024)),
        Kv::new(key("vocab_size_unpadded"), Value::U32(200058)),
        Kv::new(key("rope.dimension_count"), Value::U32(0)),
        Kv::new(key("attention.sliding_window"), Value::U32(1024)),
        Kv::new(key("attention.sliding_window_pattern"), Value::BoolArray(swa)),
        Kv::new(key("shortconv.l_cache"), Value::U32(4)),
        Kv::new(key("expert_weights_scale"), Value::F32(8.0)),
        Kv::new(key("activation.situ_beta"), Value::F32(4.0)),
        Kv::new(key("activation.situ_linear_beta"), Value::F32(25.0)),
        Kv::new(key("attn_res.block_size"), Value::U32(6)),
        Kv::new(key("final_logit_softcapping"), Value::F32(30.0)),
        Kv::new(key("attention.relative_length"), Value::U32(16)),
        Kv::new(key("attention.relative_extent"), Value::U32(1024)),
        Kv::new(key("attention.qk_clip"), Value::F32(22.627417)),
        Kv::new(key("attention.relative_clip"), Value::F32(8.0)),
        Kv::new(key("attention.log_scale_floor"), Value::U32(8192)),
        Kv::new(key("attention.log_scale_alpha"), Value::F32(0.1)),
    ];
    kv.push(Kv::new(key("loop.count"), Value::U32(3)));
    kv.push(Kv::new(key("loop.start"), Value::U32(6)));
    kv.push(Kv::new(key("loop.end"), Value::U32(18)));
    kv.push(Kv::new(key("loop.varying"), Value::Bool(false)));
    kv
}

/// `kv` with `key` set to `value` (`With`).
fn with(mut kv: Vec<Kv>, key: &str, value: Value) -> Vec<Kv> {
    match kv.iter_mut().find(|e| e.key == key) {
        Some(entry) => entry.value = value,
        None => kv.push(Kv::new(key, value)),
    }
    kv
}

/// `kv` without `key` (`Without`).
fn without(mut kv: Vec<Kv>, key: &str) -> Vec<Kv> {
    kv.retain(|e| e.key != key);
    kv
}

/// Probes a synthetic file; the refusal reason, "" when accepted (`Probe`).
fn probe(kv: &[Kv], tensors: &[TensorSpec]) -> String {
    let image = build_gguf(kv, tensors);
    let gguf = match Gguf::parse(&image) {
        Ok(gguf) => gguf,
        Err(error) => return format!("reader: {error}"),
    };
    probe_inkling2_gguf(&gguf, &image).err().unwrap_or_default()
}

/// Whether `text` holds `part`, naming both when it does not (`Has`).
#[track_caller]
fn has(text: &str, part: &str) {
    assert!(text.contains(part), "reason '{text}' lacks '{part}'");
}

#[test]
fn nvfp4_layout() {
    assert_eq!((NVFP4_BLOCK_ELEMENTS, NVFP4_BLOCK_BYTES), (64, 36));
    // One expert tensor of layers 0..19: 2304 x 2304 x 128 values.
    assert_eq!(nvfp4_bytes(2304 * 2304 * 128), 2304 * 2304 * 128 / 64 * 36);
    assert_eq!(nvfp4_bytes(2304 * 2304 * 128), 382_205_952);
    assert_eq!(nvfp4_bytes(100), 0);
    assert!(is_supported_type(GgmlType::Nvfp4) && is_supported_type(GgmlType::Iq4Xs));
    assert!(!is_supported_type(GgmlType::Q4_0) && !is_supported_type(GgmlType::Q2K));
}

#[test]
fn config() {
    let image = build_gguf(&valid_meta(), &[]);
    let gguf = Gguf::parse(&image).expect("reader");
    let config = Inkling2Config::from_gguf(&gguf).unwrap();
    assert!(config.n_phys == 24 && config.n_visits == 48);
    for il in 0..24 {
        assert_eq!(config.global_layer[il], [5, 11, 17, 23].contains(&il), "layer {il}");
    }
    // Visits: prelude 0-5, core 6-17 three times, postlude 18-23.
    assert!(config.phys_of_visit(5) == 5 && config.phys_of_visit(6) == 6);
    assert!(config.phys_of_visit(17) == 17 && config.phys_of_visit(18) == 6);
    assert!(config.phys_of_visit(41) == 17 && config.phys_of_visit(42) == 18);
    assert_eq!(config.phys_of_visit(47), 23);
    // With no tensors the probe stops at the first missing one.
    has(&probe(&valid_meta(), &[]), "missing tensor token_embd.weight");
}

#[test]
fn refusals() {
    let meta = valid_meta;
    has(
        &probe(&with(meta(), "general.architecture", Value::Str("qwen4exp".into())), &[]),
        "is not inkling2_loop",
    );
    // Unsloth's earlier root layout of the same tensors is no longer read.
    has(
        &probe(&with(meta(), "general.architecture", Value::Str("inkling2".into())), &[]),
        "is not inkling2_loop",
    );
    has(&probe(&without(meta(), "general.architecture"), &[]), "general.architecture is missing");
    has(
        &probe(&with(meta(), &key("block_count"), Value::U32(48)), &[]),
        "block_count is 48, expected 24",
    );
    has(&probe(&with(meta(), &key("loop.count"), Value::U32(2)), &[]), "loop.count is 2");
    has(&probe(&with(meta(), &key("loop.end"), Value::U32(17)), &[]), "end is 17");
    has(&probe(&with(meta(), &key("loop.varying"), Value::Bool(true)), &[]), "variable passes");
    has(&probe(&without(meta(), &key("loop.start")), &[]), "start is missing");
    has(&probe(&with(meta(), &key("expert_count"), Value::U32(256)), &[]), "expert_count is 256");
    has(&probe(&with(meta(), &key("attention.qk_clip"), Value::F32(11.0)), &[]), "qk_clip");
    has(
        &probe(&with(meta(), &key("rope.dimension_count"), Value::U32(128)), &[]),
        "rope.dimension_count is 128",
    );
    has(
        &probe(&with(meta(), &key("attention.head_count"), Value::U32Array(vec![24; 23])), &[]),
        "has 23 entries, expected 24",
    );
    let mut heads = vec![24u32; 24];
    heads[7] = 16;
    has(
        &probe(&with(meta(), &key("attention.head_count"), Value::U32Array(heads)), &[]),
        "holds 16",
    );
    // Layer 4 global instead of sliding-window.
    let mut swa = vec![true; 24];
    for il in [4, 11, 17, 23] {
        swa[il] = false;
    }
    has(
        &probe(&with(meta(), &key("attention.sliding_window_pattern"), Value::BoolArray(swa)), &[]),
        "marks layer 4 as global",
    );
}

#[test]
fn refusal_messages_are_the_cpp() {
    let meta = valid_meta;
    // Whole messages, where the C++ test checks parts.
    assert_eq!(
        probe(&with(meta(), &key("attention.qk_clip"), Value::F32(11.0)), &[]),
        "inkling2_loop.attention.qk_clip is 11.000000, expected 22.627417"
    );
    assert_eq!(
        probe(&with(meta(), &key("loop.varying"), Value::Bool(true)), &[]),
        "inkling2_loop.loop.varying is true; variable passes are not supported"
    );
    assert_eq!(
        probe(&with(meta(), &key("attention.head_count"), Value::U32Array(vec![24; 23])), &[]),
        "inkling2_loop.attention.head_count has 23 entries, expected 24"
    );
    assert_eq!(
        probe(&with(meta(), &key("attention.head_count_kv"), Value::Str("8".into())), &[]),
        "inkling2_loop.attention.head_count_kv is not an integer array"
    );
    // A value of another type reads as missing, as GetMetadataUint32 does.
    assert_eq!(
        probe(&with(meta(), &key("expert_count"), Value::F32(128.0)), &[]),
        "inkling2_loop.expert_count is missing"
    );
    // The first difference wins, in the order of the checks.
    let two =
        with(with(meta(), &key("expert_count"), Value::U32(256)), &key("loop.end"), Value::U32(17));
    assert_eq!(probe(&two, &[]), "inkling2_loop.loop.end is 17, expected 18");
    // Only layer 5 global: layer 11 is the first that differs.
    let swa: Vec<bool> = (0..24).map(|il| il != 5).collect();
    assert_eq!(
        probe(&with(meta(), &key("attention.sliding_window_pattern"), Value::BoolArray(swa)), &[]),
        "inkling2_loop.attention.sliding_window_pattern marks layer 11 as sliding-window; \
         expected global layers 5, 11, 17, 23"
    );
    // Writers may store the counts as signed integers; a negative one never
    // matches.
    let signed = with(meta(), &key("attention.head_count"), Value::I32Array(vec![24; 24]));
    has(&probe(&signed, &[]), "missing tensor token_embd.weight");
    let mut heads = vec![24i32; 24];
    heads[3] = -24;
    assert_eq!(
        probe(&with(meta(), &key("attention.head_count"), Value::I32Array(heads)), &[]),
        "inkling2_loop.attention.head_count holds 18446744073709551592, expected 24 everywhere"
    );
    // An absent `loop.varying` is a fixed pass count.
    let gguf_image = build_gguf(&without(meta(), &key("loop.varying")), &[]);
    let gguf = Gguf::parse(&gguf_image).unwrap();
    assert!(Inkling2Config::from_gguf(&gguf).is_ok());
}

#[test]
fn tensor_refusals() {
    let meta = valid_meta();
    // token_embd: the type is checked before the payload size matters.
    let spec = |ty: u32, bytes: u64| [TensorSpec::new("token_embd.weight", &[2304, 8], ty, bytes)];
    has(&probe(&meta, &spec(2, 2304 / 32 * 18 * 8)), "is Q4_0, not an allowed weight type");
    has(&probe(&meta, &spec(0, 2304 * 8 * 4)), "has shape [2304, 8], expected [2304, 201024]");
    // NVFP4 is only for experts.
    has(&probe(&meta, &spec(40, 2304 / 64 * 36 * 8)), "is NVFP4, not an allowed weight type");
    has(&probe(&meta, &spec(3, 2304 / 32 * 20 * 8)), "Q4_1");
}

#[test]
fn files_that_are_not_models() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(!probe_inkling2(dir));
    assert!(!probe_inkling2(&dir.join("Cargo.toml")));
    assert!(!probe_inkling2(&dir.join("no such file.gguf")));
}
