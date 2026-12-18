//! Batched decoding against isolated execution: two sessions at different
//! positions decode and verify chains together, and every logit row equals
//! the session's own forward bit for bit (shared projections, private
//! state, the batched Gated DeltaNet), also where the batch is wider than
//! one vector tile. The same holds with separate attention projections,
//! which a model file whose Q/K/V are not all Q8_0 keeps:
//! cargo test -p gufo-qwen4-35b-a3b --features gpu --test batch

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use common::trunk_path;
use gufo_hip::{MappedFile, Stream};
use gufo_qwen4_35b_a3b::batch::BatchItem;
use gufo_qwen4_35b_a3b::config::Config;
use gufo_qwen4_35b_a3b::device::{Block, DeviceModel};
use gufo_qwen4_35b_a3b::executor::{Executor, ForwardMode, Options, SessionMode};
use gufo_qwen4_35b_a3b::ngram::NgramTable;
use gufo_qwen4_35b_a3b::weights::{GgufFiles, ModelTensors};

fn prompt() -> Vec<i32> {
    let path = std::env::var_os("GUFO_QWEN4_FIXTURES")
        .map_or_else(
            || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/qwen4-35b-a3b"),
            PathBuf::from,
        )
        .join("prompt50.bin");
    std::fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as i32)
        .collect()
}

/// One model load at a time.
static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn batched_forwards_match_isolated_ones() {
    batched_forwards_match_isolated(false, false);
}

/// Both sessions past the indexer's token budget: the batched sparse
/// attention (pooling, selection, compacted lists) against each session's
/// own route (Gufo #2018); the cases above run the batched dense sweep
/// before the budget (Gufo #2035).
#[test]
fn batched_forwards_past_the_token_budget_match_isolated_ones() {
    batched_forwards_match_isolated(false, true);
}

/// The batch projects separate Q, K and V over all rows and every session
/// reads its query/gate rows at their own stride, as Gufo's
/// `ForwardBatchImpl` does. The trunk's stacked Q8_0 rows stand in for
/// such a file's projections. It refused them, so every batch of such a
/// model fell back to one session at a time.
#[test]
fn batched_forwards_with_separate_attention_projections_match_isolated_ones() {
    batched_forwards_match_isolated(true, false);
}

/// Splits every stacked [q|gate ; k ; v] projection into three matrices
/// sharing its rows.
fn separate_attention_projections(device: &mut DeviceModel, c: &Config) {
    let (q_rows, kv_rows) = (2 * c.attention_q_dim(), c.attention_kv_dim());
    let mut split = 0;
    for layer in &mut device.layers {
        if let Block::Attention(a) = &mut layer.block {
            let qkv = a.qkv.take().unwrap();
            assert_eq!(qkv.rows, q_rows + 2 * kv_rows);
            a.q = qkv.first_rows(q_rows);
            a.k = qkv.last_rows(2 * kv_rows).and_then(|kv| kv.first_rows(kv_rows));
            a.v = qkv.last_rows(kv_rows);
            assert!(a.q.is_some() && a.k.is_some() && a.v.is_some());
            split += 1;
        }
    }
    assert!(split > 0, "no attention layer to split");
}

fn batched_forwards_match_isolated(separate: bool, deep: bool) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let files = GgufFiles::open(&trunk_path()).unwrap();
    let model = ModelTensors::bind(&files.parse().unwrap()).unwrap();
    let mapped: Vec<Arc<MappedFile>> =
        files.paths.iter().map(|p| MappedFile::open(p).unwrap()).collect();
    let stream = Stream::new().unwrap();
    let mut device = DeviceModel::upload(&stream, &model, &mapped, None).unwrap();
    if separate {
        separate_attention_projections(&mut device, &model.config);
    }
    let table = model.ple_table.as_ref().unwrap();
    let shard = std::fs::File::open(&files.paths[table.shard]).unwrap();
    let ngram = NgramTable::open(
        &shard,
        table.offset as u64,
        table.rows,
        model.config.ple_head_dim,
        table.ty,
    )
    .unwrap();
    let mut ex = Executor::new(
        Arc::new(device),
        Some(Arc::new(ngram)),
        Options {
            ops: &gufo_qwen4_35b_a3b::OPS,
            max_batch: 2048,
            narrow_batch: 0,
            max_logit_rows: 8,
            max_speculative: 8,
            max_verify: 0,
            max_context: 0,
            dflash2_layers: [0; 5],
            dflash2_mixed: false,
            // The model keeps its wide prefill residual as BF16 (traits).
            bf16_prefill_residual: true,
        },
    )
    .unwrap();
    let vocab = ex.config().vocab_size as usize;
    let mut prompt = prompt();
    // Past the token budget (2,048): the prompt repeated.
    let b_len = if deep {
        prompt = prompt.iter().copied().cycle().take(2100).collect();
        2093
    } else {
        43
    };
    let mut a = ex.create_session(SessionMode::Autoregressive, 4096).unwrap();
    let mut b = ex.create_session(SessionMode::Autoregressive, 4096).unwrap();
    let mut last = vec![0f32; vocab];
    // Prefill passes of at most `max_batch` tokens, as the engine splits a
    // longer prompt.
    let pass = ex.options().max_batch as usize;
    for chunk in prompt.chunks(pass) {
        ex.forward(&mut a, chunk, 1, Some(&mut last), ForwardMode::Prefill).unwrap();
    }
    for chunk in prompt[..b_len].chunks(pass) {
        ex.forward(&mut b, chunk, 1, Some(&mut last), ForwardMode::Prefill).unwrap();
    }
    // Each case runs the chains alone, restores both contexts, runs them
    // together and restores again.
    for (label, na, nb, spec) in [
        ("1+1 decode", 1usize, 1usize, false),
        ("3+2 verify", 3, 2, true),
        // Wider than one vector tile: the producers' Q8_1 rows in the
        // staging buffer, reused by the shared projections.
        ("6+3 verify", 6, 3, true),
        ("8+5 verify", 8, 5, true),
        // Eleven rows: the routed expert launches of 9-64 rows (Gufo #2018)
        // and, at rank 256, the fused mixer of up to twelve (Gufo #2035).
        ("7+4 verify", 7, 4, true),
    ] {
        let ta: Vec<i32> = (0..na as i32).map(|i| 1000 + i).collect();
        let tb: Vec<i32> = (0..nb as i32).map(|i| 2000 + i).collect();
        let snap_a = ex.snapshot_bytes(&a, 0);
        let mut pa = vec![0u8; snap_a as usize];
        ex.save_snapshot(&mut a, 0, &mut pa).unwrap();
        let snap_b = ex.snapshot_bytes(&b, 0);
        let mut pb = vec![0u8; snap_b as usize];
        ex.save_snapshot(&mut b, 0, &mut pb).unwrap();
        let mode = if spec { ForwardMode::Verify } else { ForwardMode::Decode };
        let mut single_a = vec![0f32; na * vocab];
        let mut single_b = vec![0f32; nb * vocab];
        ex.forward(&mut a, &ta, na as u32, Some(&mut single_a), mode).unwrap();
        ex.forward(&mut b, &tb, nb as u32, Some(&mut single_b), mode).unwrap();
        if spec {
            ex.rollback(&mut a, na as u32, None).unwrap();
            ex.rollback(&mut b, nb as u32, None).unwrap();
        }
        ex.restore_snapshot(&mut a, &pa, Some(7)).unwrap();
        ex.restore_snapshot(&mut b, &pb, Some(7)).unwrap();
        {
            let mut items = vec![
                BatchItem { session: &mut a, tokens: &ta, speculative: spec },
                BatchItem { session: &mut b, tokens: &tb, speculative: spec },
            ];
            let before = ex.attention_batches();
            ex.forward_batch(&mut items).unwrap();
            // Separate projections keep each session's own attention route.
            let batched = ex.attention_batches() != before;
            assert_eq!(batched, !separate, "{label}: batched attention route");
        }
        let mut batch_a = vec![0f32; na * vocab];
        let mut batch_b = vec![0f32; nb * vocab];
        ex.select_batch_logits(0, na as u32, Some(&mut batch_a)).unwrap();
        ex.select_batch_logits(na as u32, nb as u32, Some(&mut batch_b)).unwrap();
        if spec {
            ex.rollback(&mut a, na as u32, None).unwrap();
            ex.rollback(&mut b, nb as u32, None).unwrap();
        }
        for (name, s, bt) in [("a", &single_a, &batch_a), ("b", &single_b, &batch_b)] {
            let differ = s.iter().zip(bt).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(differ, 0, "{label}, session {name}: logits differ");
        }
        ex.restore_snapshot(&mut a, &pa, Some(7)).unwrap();
        ex.restore_snapshot(&mut b, &pb, Some(7)).unwrap();
    }
}
