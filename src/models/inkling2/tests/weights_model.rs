//! Binds the released Inkling 2 Mini GGUF and checks every tensor
//! (`tests/weights_test.cpp`): the expected types of the quant, NVFP4 sizes,
//! and the rule that decode reads the router and loop controllers as BF16
//! copies. Only the header and the small F32 tensors of the mapping are read;
//! no device is needed.
//!
//! `cargo test -p gufo-inkling2 --features models --test weights_model`, with
//! `GUFO_INKLING2_MODEL` naming the GGUF; without it the tests fail, since a
//! missing model is not a pass. The C++ test's `--equal` comparison of the two
//! Unsloth layouts of one quant has no counterpart: the earlier layout is no
//! longer read.

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use gufo_core::gguf::Gguf;
use gufo_formats::GgmlType;
use gufo_hip::MappedFile;
use gufo_inkling2::config::Inkling2Config;
use gufo_inkling2::probe::probe_inkling2;
use gufo_inkling2::state_layout::{DraftShape, UBATCH, declare_session_state};
use gufo_inkling2::weights::{Inkling2Weights, LoopStream, nvfp4_bytes};
use gufo_mem::StateBytes;

fn model_path() -> PathBuf {
    std::env::var_os("GUFO_INKLING2_MODEL")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "GUFO_INKLING2_MODEL must name the Inkling 2 Mini GGUF (its header and small \
                 tensors are read through a mapping): the models feature runs the weights checks"
            )
        })
}

/// The mapped file, mapped once per test binary.
fn file() -> &'static Arc<MappedFile> {
    static FILE: OnceLock<Arc<MappedFile>> = OnceLock::new();
    FILE.get_or_init(|| {
        let path = model_path();
        MappedFile::open(&path).unwrap_or_else(|e| panic!("{}: cannot open: {e}", path.display()))
    })
}

/// The parsed header and the bound weights.
fn bound() -> (Gguf<'static>, Inkling2Weights) {
    let bytes = file().bytes();
    let start = Instant::now();
    let gguf = Gguf::parse(bytes).expect("header");
    let weights = Inkling2Weights::bind(&gguf, bytes)
        .unwrap_or_else(|why| panic!("{}: refused: {why}", model_path().display()));
    println!(
        "{} (open + bind {:.0} ms, {} file tensors)\n{}",
        model_path().display(),
        start.elapsed().as_secs_f64() * 1e3,
        gguf.tensors().len(),
        weights.summarize()
    );
    (gguf, weights)
}

/// Independent expectations per quant, from the artifact census
/// (`CheckQuant`).
#[test]
fn quant_types() {
    let (_, w) = bound();
    let path = model_path().display().to_string();
    let nvfp4 = path.contains("UD-Q4_K_XL");
    let iq4nl = path.contains("IQ4_NL");
    let q8 = path.contains("Q8_0") && !iq4nl;
    assert_eq!(w.layers.len(), 24);
    for (il, l) in w.layers.iter().enumerate() {
        // Layers 20-23 are 8-bit in the mixed quants.
        let tail = il >= 20;
        assert_eq!(l.is_global, il % 6 == 5, "layer {il}");
        assert_eq!(l.is_core, (6..18).contains(&il), "layer {il}");
        assert_eq!(l.attn_res_query.is_bound(), il != 0, "layer {il}");
        let rows = if l.is_global && il != 0 { 3 } else { 1 };
        assert_eq!(l.attn_res_query.ne[1], rows, "layer {il}");
        assert_eq!(l.attn_norm.is_bound(), !l.is_global, "layer {il}");
        assert_eq!(l.attn_k_conv_proj.is_bound(), l.is_global, "layer {il}");
        assert_eq!(l.msg_query[LoopStream::Ffn as usize].is_bound(), l.is_core, "layer {il}");
        if nvfp4 {
            let want = if tail { GgmlType::Q8_0 } else { GgmlType::Nvfp4 };
            assert_eq!((l.ffn_gate_up_exps.ty, l.ffn_down_exps.ty), (want, want), "layer {il}");
            assert_eq!(l.ffn_gate_up_scale.is_bound(), !tail, "layer {il}");
            assert_eq!(l.ffn_down_scale.is_bound(), !tail, "layer {il}");
        } else if iq4nl {
            let want = if tail { GgmlType::Q8_0 } else { GgmlType::Iq4Nl };
            assert_eq!((l.ffn_gate_up_exps.ty, l.ffn_down_exps.ty), (want, want), "layer {il}");
        } else if q8 {
            assert_eq!(l.ffn_gate_up_exps.ty, GgmlType::Q8_0, "layer {il}");
            assert_eq!(l.attn_q.ty, GgmlType::Q8_0, "layer {il}");
        }
    }
    assert!(w.token_embd.ty == GgmlType::Q8_0 || !(iq4nl || q8 || nvfp4));
}

/// NVFP4 sizes are the format's; every bound tensor lies in the file
/// (`CheckSizing`).
#[test]
fn sizing() {
    let (gguf, w) = bound();
    let bytes = file().bytes();
    let (mut nvfp4_tensors, mut total, mut views) = (0usize, 0u64, 0usize);
    w.for_each_tensor(|name, t| {
        assert!(t.is_bound() && t.size_bytes > 0, "{name}");
        assert_eq!(w.bytes(bytes, t).map(<[u8]>::len), Some(t.size_bytes), "{name}");
        if t.ty == GgmlType::Nvfp4 {
            nvfp4_tensors += 1;
            assert_eq!(t.size_bytes as u64, nvfp4_bytes(t.elements()), "{name}");
        }
        if let Some(info) = gguf.tensor(name) {
            assert!(
                info.bytes >= t.size_bytes && info.bytes - t.size_bytes < 32,
                "{name}: reserved {}, sized {}",
                info.bytes,
                t.size_bytes
            );
            total += t.size_bytes as u64;
        } else {
            assert!(
                name.contains(".msg_query.") || name.contains(".loop."),
                "{name} is not a tensor of the file"
            );
            views += 1;
        }
    });
    println!(
        "  NVFP4 tensors: {nvfp4_tensors}, sized tensor bytes: {:.2} GiB of {:.2} GiB file",
        total as f64 / (1u64 << 30) as f64,
        bytes.len() as f64 / (1u64 << 30) as f64
    );
    assert!(total <= bytes.len() as u64);
    // 12 core layers x 4 streams x (a query row and three controller parts).
    assert_eq!(views, 12 * 4 * 4);
    if model_path().display().to_string().contains("UD-Q4_K_XL") {
        // Layers 0-19, gate/up and down.
        assert_eq!(nvfp4_tensors, 40);
        // Every file tensor is bound once; the packed message queries are
        // bound through their rows.
        assert_eq!(gguf.tensors().len(), 744);
        assert!(w.widened.is_empty());
    }
}

/// Decode reads the router and the loop controllers as BF16 copies: the
/// file's F32 values of them are BF16-exact (`InitDecode`'s device check,
/// here on the host bytes).
#[test]
fn router_and_controllers_are_bf16_exact() {
    let (_, w) = bound();
    let tensors = w.bf16_copy_tensors();
    // 24 routers and 12 core layers x 4 streams x 3 matrices.
    assert_eq!(tensors.len(), 24 + 12 * 4 * 3);
    assert!(tensors.iter().all(|t| t.ty == GgmlType::F32));
    assert!(w.bf16_copies_exact(file().bytes()));
}

/// The path probe accepts the file, and the configuration is the shipped
/// one: 32 KiB of global K/V per token.
#[test]
fn probe_and_state() {
    assert!(probe_inkling2(&model_path()));
    let (gguf, w) = bound();
    let config = Inkling2Config::from_gguf(&gguf).unwrap();
    assert_eq!(config, w.config);
    let mut shipped = Inkling2Config::default();
    for (il, global) in shipped.global_layer.iter_mut().enumerate() {
        *global = il % 6 == 5;
    }
    assert_eq!(config, shipped);
    let ring = DraftShape::none().ring_rows(UBATCH);
    let layout =
        declare_session_state(&config, config.n_ctx_train, ring, &DraftShape::none()).unwrap();
    assert_eq!(layout.context_bytes(StateBytes::Size), 32 * 1024 * config.n_ctx_train as usize);
}
