//! WMMA prefill attention: cargo test --profile gpu-test -p gufo-qwen-kernels
//! --features gpu --test attention
//!
//! For every instantiated head shape (24/4 of the Qwen3.8 27B, 16/4 and 8/2
//! of the dense Qwen3.5 models):
//!
//! - restricted to its last query tiles (upstream `wmma_prefill_ops_test.cpp`):
//!   the final prefill layer keeps only the tile holding its last token. The
//!   retained rows must equal the full call's bytes at ragged depths and
//!   tails, with the canonical FP16 cache and every bounded head-group
//!   workspace, and the skipped rows stay untouched;
//! - against an FP64 CPU reference of the gated causal attention over the FP16
//!   cache, on rows at tile edges and the last row of each chunk, with every
//!   output row written (NaN-filled before the call).
//!
//! The decode and verification attention on WMMA (upstream
//! `wmma_decode_ops_test.cpp`), for six (24/4, the 27B) and eight (16/2) query
//! heads per KV head: against an FP64 reference to FP16 precision, head by
//! head, and every row equal to the same position decoded alone over a cache
//! with other values past it, bit for bit; at one and many key partitions,
//! one to eleven rows, rows on both sides of a partition-size step, and
//! peaked attention (a sink key and a retrieved key taking most of the
//! weight).
//!
//! And the decode attention of verification rows over the FP16 cache in the
//! 27B shape (upstream `backend_ops_test.cpp`): every count of rows must
//! equal one decode per row bit for bit, below the split-K threshold, across
//! it and on WMMA beyond it.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceCopy, F16, Launch, Stream};
use gufo_qwen_kernels as k;

const HEAD_DIM: usize = 256;

/// The instantiated shapes: (query heads, KV heads).
const SHAPES: [(usize, usize); 3] = [(24, 4), (16, 4), (8, 2)];

fn next_random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn floats(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| ((next_random(&mut state) & 0xFFFF) as i32 - 32768) as f32 / 32768.0 * scale)
        .collect()
}

/// FP16 values of magnitude 1/8 to 1.
fn halves(count: usize, seed: u32) -> Vec<F16> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            let r = next_random(&mut state);
            F16((r & 0x8000) as u16 | (0x3000 + (r >> 16) % 0x0C00) as u16)
        })
        .collect()
}

/// Standard normal values (Box-Muller over the xorshift stream).
fn normals(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let mut uniform = || ((next_random(&mut state) >> 8) as f64 + 0.5) / f64::from(1u32 << 24);
    (0..count)
        .map(|_| {
            let (u, v) = (uniform(), uniform());
            ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
        })
        .collect()
}

fn upload<T: DeviceCopy>(stream: &Stream, values: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(values.len()).unwrap();
    stream.upload(values, buffer.as_mut_slice()).unwrap();
    buffer
}

/// Workspace floats one packed KV head of `length` positions takes: FP16 keys,
/// and values padded to whole 16-key tiles.
fn packed_head_floats(length: usize) -> usize {
    length.next_multiple_of(16) * HEAD_DIM / 2
}

/// One prompt chunk of `batch` rows at `start_pos` over layer 1 of a two-layer
/// cache, with packed K/V workspaces of `workspace` floats each.
fn first_tile_matches(
    stream: &Stream,
    (heads, kv_heads): (usize, usize),
    start_pos: usize,
    batch: usize,
    workspace: usize,
) {
    let max_context = start_pos + batch + 5;
    let layer = 1usize;
    let rows_q = batch * heads * HEAD_DIM;
    let rows_kv = batch * kv_heads * HEAD_DIM;
    let cache = (layer + 1) * max_context * kv_heads * HEAD_DIM;
    let seed = (start_pos * 31 + batch + heads) as u32 | 1;
    let q = upload(stream, &floats(rows_q, seed, 0.25));
    let gate = upload(stream, &floats(rows_q, seed ^ 0x55, 4.0));
    let kv_rows = upload(stream, &floats(rows_kv, seed ^ 0x77, 1.0));
    let k_cache = upload(stream, &halves(cache, seed ^ 0x99));
    let v_cache = upload(stream, &halves(cache, seed ^ 0xBB));
    let mut packed_k = stream.alloc::<f32>(workspace.max(1)).unwrap();
    let mut packed_v = stream.alloc::<f32>(workspace.max(1)).unwrap();
    let mut out = stream.alloc::<f32>(rows_q).unwrap();
    let mut run = |out: &mut DeviceBuffer<f32>, first_query: usize| {
        stream.fill_bytes(out.as_mut_slice(), 0xA5).unwrap();
        let launched = k::wmma_attention(
            stream,
            q.as_slice(),
            kv_rows.as_slice(),
            kv_rows.as_slice(),
            gate.as_slice(),
            k_cache.as_slice(),
            v_cache.as_slice(),
            out.as_mut_slice(),
            layer as u32,
            start_pos as u32,
            batch,
            max_context as u32,
            heads as u32,
            kv_heads as u32,
            HEAD_DIM as u32,
            packed_k.slice_mut(0..workspace),
            workspace,
            packed_v.slice_mut(0..workspace),
            workspace,
            first_query,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{heads}/{kv_heads} heads run on WMMA");
        let mut host = vec![0f32; rows_q];
        stream.download(out.as_slice(), &mut host).unwrap();
        host
    };
    let full = run(&mut out, 0);
    assert!(full.iter().all(|v| v.is_finite()));
    let first_query = (batch - 1) / 32 * 32;
    let tile = run(&mut out, first_query);
    let first = first_query * heads * HEAD_DIM;
    assert!(
        tile[..first].iter().all(|v| v.to_bits() == 0xA5A5_A5A5),
        "{heads}/{kv_heads} start {start_pos} batch {batch}: skipped rows were written"
    );
    assert!(
        tile[first..].iter().zip(&full[first..]).all(|(a, b)| a.to_bits() == b.to_bits()),
        "{heads}/{kv_heads} start {start_pos} batch {batch} workspace {workspace}: retained rows \
         changed"
    );
}

#[test]
fn the_last_query_tile_keeps_the_full_arithmetic() {
    let stream = Stream::new().unwrap();
    for shape in SHAPES {
        // Short chunks at ragged depths and tails, canonical cache reads.
        for (start_pos, batch) in [(0, 33), (7, 70), (300, 95), (1025, 64)] {
            first_tile_matches(&stream, shape, start_pos, batch, 0);
        }
        // From 1024 rows the KV heads are packed, as many as the workspace
        // holds: one, two, or all heads of the visible context.
        for (start_pos, batch) in [(0, 1100), (30, 1030), (2048, 1025)] {
            let head = packed_head_floats(start_pos + batch);
            for packed_heads in [1, 2, shape.1] {
                first_tile_matches(&stream, shape, start_pos, batch, packed_heads * head);
            }
        }
    }
}

/// The gated causal attention of query row `row` (all heads) in FP64:
/// softmax(q . k / 16) v over cache positions `0..=start_pos + row`, times
/// sigmoid(gate). `cache` holds one layer, `[position][kv head][dim]`.
#[allow(clippy::too_many_arguments)]
fn reference_row(
    (heads, kv_heads): (usize, usize),
    q: &[f32],
    gate: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    start_pos: usize,
    row: usize,
) -> Vec<f64> {
    let visible = start_pos + row + 1;
    let group = heads / kv_heads;
    let mut out = vec![0f64; heads * HEAD_DIM];
    let mut scores = vec![0f64; visible];
    for head in 0..heads {
        let kv = head / group;
        let query = &q[(row * heads + head) * HEAD_DIM..][..HEAD_DIM];
        for (p, score) in scores.iter_mut().enumerate() {
            let key = &k_cache[(p * kv_heads + kv) * HEAD_DIM..][..HEAD_DIM];
            let dot: f64 = query.iter().zip(key).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            *score = dot / 16.0;
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = scores
            .iter_mut()
            .map(|s| {
                *s = (*s - max).exp();
                *s
            })
            .sum();
        let o = &mut out[head * HEAD_DIM..][..HEAD_DIM];
        for (p, &weight) in scores.iter().enumerate() {
            let value = &v_cache[(p * kv_heads + kv) * HEAD_DIM..][..HEAD_DIM];
            for (o, &v) in o.iter_mut().zip(value) {
                *o += weight / sum * f64::from(v);
            }
        }
        let g = &gate[(row * heads + head) * HEAD_DIM..][..HEAD_DIM];
        for (o, &g) in o.iter_mut().zip(g) {
            *o /= 1.0 + (-f64::from(g)).exp();
        }
    }
    out
}

/// One chunk against the FP64 reference. Queries and keys carry the Qwen3.5
/// QK-norm scale (RMS 1.5, scores of standard deviation about 2.25),
/// values and gates are standard normal. Measured on such data (and on twice
/// the query scale) from 512 to 32K visible positions, the WMMA output's
/// relative L2 error is 2e-4 to 6.3e-4 and its largest error 1.4% of the
/// output RMS: FP16 queries and probabilities. The bounds leave a margin of
/// three and two; a wrong head, key or causal mask is off by the output's
/// own size.
fn matches_fp64_reference(
    stream: &Stream,
    (heads, kv_heads): (usize, usize),
    start_pos: usize,
    batch: usize,
    workspace: usize,
) {
    let max_context = start_pos + batch;
    let rows_q = batch * heads * HEAD_DIM;
    let cache = max_context * kv_heads * HEAD_DIM;
    let seed = (start_pos * 131 + batch * 7 + heads) as u32 | 1;
    let q: Vec<f32> = normals(rows_q, seed).iter().map(|x| x * 1.5).collect();
    let gate = normals(rows_q, seed ^ 0x5555);
    let k_half: Vec<F16> =
        normals(cache, seed ^ 0x7777).iter().map(|x| F16::from_f32(x * 1.5)).collect();
    let v_half: Vec<F16> =
        normals(cache, seed ^ 0x9999).iter().map(|&x| F16::from_f32(x)).collect();
    let d_q = upload(stream, &q);
    let d_gate = upload(stream, &gate);
    // Read only by the KV write, which the caller already did.
    let kv_rows = stream.alloc::<f32>(batch * kv_heads * HEAD_DIM).unwrap();
    let k_cache = upload(stream, &k_half);
    let v_cache = upload(stream, &v_half);
    let mut packed_k = stream.alloc::<f32>(workspace.max(1)).unwrap();
    let mut packed_v = stream.alloc::<f32>(workspace.max(1)).unwrap();
    let mut out = stream.alloc::<f32>(rows_q).unwrap();
    // NaN everywhere: a row or head the kernel misses stays NaN.
    stream.fill_bytes(out.as_mut_slice(), 0xFF).unwrap();
    let launched = k::wmma_attention(
        stream,
        d_q.as_slice(),
        kv_rows.as_slice(),
        kv_rows.as_slice(),
        d_gate.as_slice(),
        k_cache.as_slice(),
        v_cache.as_slice(),
        out.as_mut_slice(),
        0,
        start_pos as u32,
        batch,
        max_context as u32,
        heads as u32,
        kv_heads as u32,
        HEAD_DIM as u32,
        packed_k.slice_mut(0..workspace),
        workspace,
        packed_v.slice_mut(0..workspace),
        workspace,
        0,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched, "{heads}/{kv_heads} heads run on WMMA");
    let mut host = vec![0f32; rows_q];
    stream.download(out.as_slice(), &mut host).unwrap();
    let case = format!("{heads}/{kv_heads} start {start_pos} batch {batch} workspace {workspace}");
    assert!(host.iter().all(|v| v.is_finite()), "{case}: an output was not written");

    let k_cache: Vec<f32> = k_half.iter().map(|h| h.to_f32()).collect();
    let v_cache: Vec<f32> = v_half.iter().map(|h| h.to_f32()).collect();
    let rows = [0, 1, 31, 32, 63, 64, batch / 2, batch - 33, batch - 32, batch - 1];
    let (mut err2, mut ref2, mut max_err) = (0f64, 0f64, 0f64);
    for row in rows {
        let expected =
            reference_row((heads, kv_heads), &q, &gate, &k_cache, &v_cache, start_pos, row);
        let got = &host[row * heads * HEAD_DIM..][..heads * HEAD_DIM];
        for (&g, &e) in got.iter().zip(&expected) {
            let d = f64::from(g) - e;
            err2 += d * d;
            ref2 += e * e;
            max_err = max_err.max(d.abs());
        }
    }
    let n = (rows.len() * heads * HEAD_DIM) as f64;
    let rel_l2 = (err2 / ref2).sqrt();
    let max_rel_rms = max_err / (ref2 / n).sqrt();
    assert!(
        rel_l2 < 2e-3 && max_rel_rms < 3e-2,
        "{case}: relative L2 error {rel_l2:.2e}, largest error {max_rel_rms:.2e} of the RMS"
    );
}

#[test]
fn every_shape_matches_an_fp64_reference() {
    let stream = Stream::new().unwrap();
    for shape in SHAPES {
        // Canonical cache reads below 1024 rows, at and away from depth 0.
        matches_fp64_reference(&stream, shape, 0, 512, 0);
        matches_fp64_reference(&stream, shape, 1500, 300, 0);
        // Packed heads from 1024 rows: all of them, and one per pass.
        matches_fp64_reference(&stream, shape, 0, 2048, shape.1 * packed_head_floats(2048));
        matches_fp64_reference(&stream, shape, 2048, 2048, packed_head_floats(4096));
    }
}

/// Query heads per 256-wide KV head the WMMA decode attention takes: six
/// (24/4, the Qwen3.8 27B) and eight (16/2).
const DECODE_SHAPES: [(usize, usize); 2] = [(24, 4), (16, 2)];

/// Largest error of a head relative to its largest output magnitude: FP16
/// queries and probabilities with FP32 accumulation.
const DECODE_TOLERANCE: f64 = 4e-3;

/// `DecodeAttentionScratchElements` per row: heads x 32 splits x
/// (head_dim + 2).
fn decode_row_scratch(heads: usize) -> usize {
    heads * 32 * (HEAD_DIM + 2)
}

/// The linear congruential stream of upstream's test.
struct Lcg(u32);

impl Lcg {
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((self.0 >> 8) & 0xFFFF) as f32 / 65535.0;
        lo + u * (hi - lo)
    }
}

/// `positions` rows from `start_pos` on WMMA over a one-layer cache of
/// `context` rows whose rows from `valid_end` hold other values (50 and -9),
/// as single-token decoding has not written them yet.
#[allow(clippy::too_many_arguments)]
fn wmma_decode(
    stream: &Stream,
    (heads, kv_heads): (usize, usize),
    q: &[f32],
    gate: &[f32],
    keys: &[F16],
    values: &[F16],
    context: usize,
    start_pos: usize,
    positions: usize,
    valid_end: usize,
) -> Vec<f32> {
    let kv_width = kv_heads * HEAD_DIM;
    let rows = positions * heads * HEAD_DIM;
    let mut k_host = keys.to_vec();
    let mut v_host = values.to_vec();
    k_host[valid_end * kv_width..].fill(F16::from_f32(50.0));
    v_host[valid_end * kv_width..].fill(F16::from_f32(-9.0));
    let k_cache = upload(stream, &k_host);
    let v_cache = upload(stream, &v_host);
    let d_q = upload(stream, &q[..rows]);
    let d_gate = upload(stream, &gate[..rows]);
    let mut out = stream.alloc::<f32>(rows).unwrap();
    let scratch_len = positions * decode_row_scratch(heads);
    let mut scratch = stream.alloc::<f32>(scratch_len).unwrap();
    let launched = k::wmma_decode_attention(
        stream,
        d_q.as_slice(),
        d_gate.as_slice(),
        k_cache.as_slice(),
        v_cache.as_slice(),
        out.as_mut_slice(),
        0,
        start_pos as u32,
        positions,
        context as u32,
        heads as u32,
        kv_heads as u32,
        HEAD_DIM as u32,
        scratch.as_mut_slice(),
        scratch_len,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched, "{heads}/{kv_heads} heads run on WMMA");
    let mut host = vec![0f32; rows];
    stream.download(out.as_slice(), &mut host).unwrap();
    host
}

/// One case of upstream's `RunCase`: `positions` rows at `start_pos` against
/// the FP64 reference, head by head, and each row against itself decoded
/// alone. Peaked cases scale the queries up and plant, per KV head, a sink key
/// at position 0 and a retrieved key in the middle of the context, both
/// aligned with the sign of the group's mean query.
fn wmma_decode_case(
    stream: &Stream,
    (heads, kv_heads): (usize, usize),
    start_pos: usize,
    positions: usize,
    peaked: bool,
) {
    let kv_width = kv_heads * HEAD_DIM;
    let width = heads * HEAD_DIM;
    let group = heads / kv_heads;
    let context = start_pos + positions + 32;
    let mut rng = Lcg((start_pos * 31 + positions) as u32);
    let mut keys: Vec<F16> =
        (0..context * kv_width).map(|_| F16::from_f32(rng.uniform(-1.0, 1.0))).collect();
    let values: Vec<F16> =
        (0..context * kv_width).map(|_| F16::from_f32(rng.uniform(-1.0, 1.0))).collect();
    let q_scale = if peaked { 4.0 } else { 1.0 };
    let q: Vec<f32> = (0..positions * width).map(|_| rng.uniform(-3.0, 3.0) * q_scale).collect();
    let gate: Vec<f32> = (0..positions * width).map(|_| rng.uniform(-2.0, 2.0)).collect();
    if peaked {
        let retrieved = start_pos / 2;
        for kv_head in 0..kv_heads {
            for d in 0..HEAD_DIM {
                let mut mean = 0f64;
                for row in 0..positions {
                    for h in 0..group {
                        mean += f64::from(q[row * width + (kv_head * group + h) * HEAD_DIM + d]);
                    }
                }
                let sign = if mean < 0.0 { -1.0 } else { 1.0 };
                keys[kv_head * HEAD_DIM + d] = F16::from_f32(sign);
                keys[retrieved * kv_width + kv_head * HEAD_DIM + d] = F16::from_f32(0.9 * sign);
            }
        }
    }
    let case = format!(
        "{heads}/{kv_heads} heads, start {start_pos}, {positions} rows{}",
        if peaked { ", peaked" } else { "" }
    );
    let batched = wmma_decode(
        stream,
        (heads, kv_heads),
        &q,
        &gate,
        &keys,
        &values,
        context,
        start_pos,
        positions,
        start_pos + positions,
    );

    let k_ref: Vec<f64> = keys.iter().map(|h| f64::from(h.to_f32())).collect();
    let v_ref: Vec<f64> = values.iter().map(|h| f64::from(h.to_f32())).collect();
    for row in 0..positions {
        let pos = start_pos + row;
        let mut scores = vec![0f64; pos + 1];
        for head in 0..heads {
            let kv_head = head / group;
            let qh = &q[row * width + head * HEAD_DIM..][..HEAD_DIM];
            for (key, score) in scores.iter_mut().enumerate() {
                let k_row = &k_ref[key * kv_width + kv_head * HEAD_DIM..][..HEAD_DIM];
                let dot: f64 = qh.iter().zip(k_row).map(|(&a, &b)| f64::from(a) * b).sum();
                *score = dot / 16.0;
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = scores
                .iter_mut()
                .map(|s| {
                    *s = (*s - max).exp();
                    *s
                })
                .sum();
            let (mut max_error, mut magnitude) = (0f64, 0f64);
            for d in 0..HEAD_DIM {
                let acc: f64 = scores
                    .iter()
                    .enumerate()
                    .map(|(key, &w)| w * v_ref[key * kv_width + kv_head * HEAD_DIM + d])
                    .sum();
                let at = row * width + head * HEAD_DIM + d;
                let want = acc / sum / (1.0 + (-f64::from(gate[at])).exp());
                max_error = max_error.max((want - f64::from(batched[at])).abs());
                magnitude = magnitude.max(want.abs());
            }
            let ratio = max_error / magnitude.max(1e-3);
            assert!(
                ratio <= DECODE_TOLERANCE,
                "{case}: row {row} head {head} is {max_error:.3e} from the reference \
                 (largest output {magnitude:.3e})"
            );
        }
    }

    for row in 0..positions {
        let alone = wmma_decode(
            stream,
            (heads, kv_heads),
            &q[row * width..(row + 1) * width],
            &gate[row * width..(row + 1) * width],
            &keys,
            &values,
            context,
            start_pos + row,
            1,
            start_pos + row + 1,
        );
        assert!(
            alone.iter().zip(&batched[row * width..]).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{case}: row {row} differs from the same position decoded alone"
        );
    }
}

#[test]
fn wmma_decode_rows_match_an_fp64_reference_and_decode_alone() {
    let stream = Stream::new().unwrap();
    for shape in DECODE_SHAPES {
        for (start_pos, positions) in [
            // One partition; the second case's rows cross a 16-key tile.
            (140, 1),
            (158, 3),
            // Many partitions. Six heads take blocks of two, five and eight
            // positions (eleven rows: eight, then three); eight heads take
            // four.
            (5000, 1),
            (5000, 2),
            (5000, 5),
            (5000, 7),
            (5000, 8),
            (5000, 11),
            (20000, 3),
            // Rows on both sides of the 256-to-512 partition step: at 4096
            // positions with four KV heads, at 8192 with two.
            (4094, 4),
            (8190, 4),
        ] {
            wmma_decode_case(&stream, shape, start_pos, positions, false);
        }
        // Peaked attention, decoding and verification, one and many
        // partitions.
        for (start_pos, positions) in [(300, 1), (5000, 1), (5000, 8), (20000, 3)] {
            wmma_decode_case(&stream, shape, start_pos, positions, true);
        }
    }
}

#[test]
fn verification_rows_match_decoded_rows() {
    const HEADS: usize = 24;
    const KV_HEADS: usize = 4;
    const MAX_CONTEXT: usize = 3072;
    const LAYER: u32 = 1;
    const MAX_ROWS: usize = 10;
    const WIDTH: usize = HEADS * HEAD_DIM;
    // DecodeAttentionScratchElements: heads x 32 splits x (head_dim + 2).
    const ROW_SCRATCH: usize = HEADS * 32 * (HEAD_DIM + 2);
    let stream = Stream::new().unwrap();
    let cache = 2 * MAX_CONTEXT * KV_HEADS * HEAD_DIM;
    let host_q: Vec<f32> = (0..MAX_ROWS * WIDTH).map(|i| 1.5 * (i as f32 * 0.073).sin()).collect();
    let host_gate: Vec<f32> = (0..MAX_ROWS * WIDTH).map(|i| (i as f32 * 0.019).cos()).collect();
    // Large keys on some heads keep the running maximum moving.
    let host_k: Vec<F16> = (0..cache)
        .map(|i| {
            let scale = if (i / HEAD_DIM).is_multiple_of(3) { 2.5 } else { 0.5 };
            F16::from_f32(scale * (i as f32 * 0.011).sin())
        })
        .collect();
    let host_v: Vec<F16> = (0..cache).map(|i| F16::from_f32((i as f32 * 0.007).cos())).collect();
    let q = upload(&stream, &host_q);
    let gate = upload(&stream, &host_gate);
    let mut k_cache = upload(&stream, &host_k);
    let mut v_cache = upload(&stream, &host_v);
    // The per-row launcher takes the new row's K/V but skips the cache write.
    let unused_kv = upload(&stream, &vec![0f32; KV_HEADS * HEAD_DIM]);
    let mut decoded = stream.alloc::<f32>(MAX_ROWS * WIDTH).unwrap();
    let mut batched = stream.alloc::<f32>(MAX_ROWS * WIDTH).unwrap();
    let mut scratch = stream.alloc::<f32>(MAX_ROWS * ROW_SCRATCH).unwrap();
    let mut checked = 0;
    // Below the split-K threshold, rows across it, and on WMMA.
    for start in [100usize, 120, 126, 509, 512, 777, 2047, 3000] {
        for rows in (1..=MAX_ROWS).filter(|rows| start + rows <= MAX_CONTEXT) {
            stream.fill_bytes(decoded.as_mut_slice(), 0xFF).unwrap();
            stream.fill_bytes(batched.as_mut_slice(), 0x7F).unwrap();
            for row in 0..rows {
                k::attention_split_k(
                    &stream,
                    q.slice(row * WIDTH..(row + 1) * WIDTH),
                    unused_kv.as_slice(),
                    unused_kv.as_slice(),
                    gate.slice(row * WIDTH..(row + 1) * WIDTH),
                    k_cache.as_mut_slice(),
                    v_cache.as_mut_slice(),
                    decoded.slice_mut(row * WIDTH..(row + 1) * WIDTH),
                    LAYER,
                    (start + row) as u32,
                    MAX_CONTEXT as u32,
                    HEADS as u32,
                    KV_HEADS as u32,
                    HEAD_DIM as u32,
                    scratch.slice_mut(0..ROW_SCRATCH),
                )
                .unwrap();
            }
            k::causal_decode_attention(
                &stream,
                q.slice(0..rows * WIDTH),
                gate.slice(0..rows * WIDTH),
                k_cache.as_slice(),
                v_cache.as_slice(),
                batched.slice_mut(0..rows * WIDTH),
                LAYER,
                start as u32,
                rows,
                MAX_CONTEXT as u32,
                HEADS as u32,
                KV_HEADS as u32,
                HEAD_DIM as u32,
                scratch.as_mut_slice(),
                MAX_ROWS * ROW_SCRATCH,
            )
            .unwrap();
            let mut expected = vec![0f32; rows * WIDTH];
            let mut got = vec![0f32; rows * WIDTH];
            stream.download(decoded.slice(0..rows * WIDTH), &mut expected).unwrap();
            stream.download(batched.slice(0..rows * WIDTH), &mut got).unwrap();
            assert!(
                expected.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "verification attention differs from decoded rows at start {start} with {rows} rows"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 8 * MAX_ROWS);
}
