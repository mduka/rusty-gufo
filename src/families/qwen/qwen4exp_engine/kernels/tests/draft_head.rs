//! The MTP draft head's Q4_K copy (`CheckQ4KDraftHead` of the C++
//! `tests/families/qwen/qwen4exp/mtp_ops_test.cpp`): the device bytes
//! equal ggml's `quantize_row_q4_K_ref` on the dequantized Q8_0 values,
//! rows stay close to those values, and a row's routed projection is the
//! same at every batch width. The dense Q4_K kernel (`mmq_q4k_dense_vec`,
//! the C++ draft head at decode widths since Gufo 0.36) reproduces the
//! routed projection bit for bit at every width from one to eight rows and
//! every row offset: its one-row form rounds like the wider ones since
//! Gufo #1397, so a seeded sampled draft does not depend on concurrent
//! sessions:
//! cargo test -p gufo-qwen4exp-kernels --features gpu --test draft_head

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{F16, GgmlType, IndexSpec, Launch, QuantSlice, Stream};
use gufo_qwen4exp_kernels as k;

/// The weight tail the launch contract requires.
const TAIL: usize = 4096;

/// ggml's `nearest_int`: round half to even.
fn nearest(value: f32) -> i32 {
    value.round_ties_even() as i32
}

fn code(iscale: f32, x: f32, min: f32) -> i32 {
    nearest(iscale * (x - min)).clamp(0, 15)
}

/// `make_qkx2_quants(32, 15, x, w, L, &the_min, Laux, -1, 0.1, 20, false)`
/// in plain IEEE single precision (Rust never contracts): the scale, the
/// negated minimum and the best step's codes `L` (which a sub-block keeps
/// when its 6-bit scale rounds to zero, as in ggml).
fn qkx2(x: &[f32], w: &[f32]) -> (f32, f32, [u8; 32]) {
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..32 {
        min = min.min(x[i]);
        max = max.max(x[i]);
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        return (0.0, -min, [0; 32]);
    }
    let mut iscale = 15.0f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best = 0.0f32;
    let mut codes = [0u8; 32];
    for i in 0..32 {
        let l = code(iscale, x[i], min);
        codes[i] = l as u8;
        let diff = scale * l as f32 + min - x[i];
        best += w[i] * (diff * diff);
    }
    for step in 0..=20 {
        iscale = (-1.0f32 + 0.1 * step as f32 + 15.0) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..32 {
            let l = code(iscale, x[i], min) as f32;
            sum_l += w[i] * l;
            sum_l2 += w[i] * l * l;
            sum_xl += w[i] * l * x[i];
        }
        let det = sum_w * sum_l2 - sum_l * sum_l;
        if det <= 0.0 {
            continue;
        }
        let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
        let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
        if this_min > 0.0 {
            this_min = 0.0;
            this_scale = sum_xl / sum_l2;
        }
        let mut error = 0.0f32;
        for i in 0..32 {
            let l = code(iscale, x[i], min) as f32;
            let diff = this_scale * l + this_min - x[i];
            error += w[i] * (diff * diff);
        }
        if error < best {
            for i in 0..32 {
                codes[i] = code(iscale, x[i], min) as u8;
            }
            best = error;
            scale = this_scale;
            min = this_min;
        }
    }
    (scale, -min, codes)
}

/// `quantize_row_q4_K_ref` of one superblock of 256 values into 144 bytes.
fn host_q4k(x: &[f32], out: &mut [u8]) {
    let (mut scales, mut mins) = ([0f32; 8], [0f32; 8]);
    let (mut max_scale, mut max_min) = (0f32, 0f32);
    let mut codes = [0u8; 256];
    for j in 0..8 {
        let v = &x[32 * j..32 * j + 32];
        let mut sum_x2 = 0f32;
        for &value in v {
            sum_x2 += value * value;
        }
        let av_x = (sum_x2 / 32.0).sqrt();
        let w: Vec<f32> = v.iter().map(|value| av_x + value.abs()).collect();
        let search;
        (scales[j], mins[j], search) = qkx2(v, &w);
        codes[32 * j..32 * j + 32].copy_from_slice(&search);
        max_scale = max_scale.max(scales[j]);
        max_min = max_min.max(mins[j]);
    }
    let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
    let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
    let mut packed = [0u8; 12];
    let (mut sc, mut m) = ([0u8; 8], [0u8; 8]);
    for j in 0..8 {
        // `static_cast<std::uint8_t>(int)` wraps like `as u8`.
        sc[j] = (nearest(inv_scale * scales[j]) as u8).min(63);
        m[j] = (nearest(inv_min * mins[j]) as u8).min(63);
        if j < 4 {
            packed[j] = sc[j];
            packed[j + 4] = m[j];
        } else {
            packed[j + 4] = (sc[j] & 0xF) | ((m[j] & 0xF) << 4);
            packed[j - 4] |= (sc[j] >> 4) << 6;
            packed[j] |= (m[j] >> 4) << 6;
        }
    }
    let d = F16::from_f32(max_scale / 63.0);
    let dmin = F16::from_f32(max_min / 63.0);
    out[..2].copy_from_slice(&d.0.to_le_bytes());
    out[2..4].copy_from_slice(&dmin.0.to_le_bytes());
    out[4..16].copy_from_slice(&packed);
    // A zero 6-bit scale keeps the search's codes, as ggml does.
    for j in 0..8 {
        let scale = d.to_f32() * f32::from(sc[j]);
        let shift = dmin.to_f32() * f32::from(m[j]);
        if scale == 0.0 {
            continue;
        }
        for i in 0..32 {
            codes[32 * j + i] = nearest((x[32 * j + i] + shift) / scale).clamp(0, 15) as u8;
        }
    }
    for byte in 0..128 {
        out[16 + byte] =
            codes[64 * (byte / 32) + byte % 32] | (codes[64 * (byte / 32) + 32 + byte % 32] << 4);
    }
}

#[test]
fn q4k_draft_head_matches_the_reference_and_any_batch_width() {
    const ROWS: usize = 96;
    const COLS: usize = 2560;
    const BLOCKS: usize = COLS / 32;
    let mut state: u32 = 0x1234567;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    let mut q8 = vec![0u8; ROWS * BLOCKS * 34];
    let mut values = vec![0f32; ROWS * COLS];
    for b in 0..ROWS * BLOCKS {
        // Mixed scales, so some sub-blocks round to a zero 6-bit scale; a
        // few constant, positive-only, negative-only and zero blocks.
        let scale = if b % 7 == 3 { 1.0e-5f32 } else { 1.0e-3 } * (1 + next() % 1000) as f32;
        let d = F16::from_f32(scale);
        q8[b * 34..b * 34 + 2].copy_from_slice(&d.0.to_le_bytes());
        for i in 0..32 {
            let mut code = (next() % 255) as i32 - 127;
            if b % 29 == 5 {
                code = 17;
            } else if b % 31 == 7 {
                code = code.abs();
            } else if b % 37 == 11 {
                code = -code.abs();
            } else if b % 41 == 13 {
                code = 0;
            }
            q8[b * 34 + 2 + i] = code as i8 as u8;
            values[b * 32 + i] = f32::from(code as i8) * d.to_f32();
        }
    }
    let bytes = ROWS * (COLS / 256) * 144;
    let stream = Stream::new().unwrap();
    let mut device_q8 = stream.alloc::<u8>(q8.len()).unwrap();
    stream.upload(&q8, device_q8.as_mut_slice()).unwrap();
    let mut device_q4 = stream.alloc::<u8>(bytes + TAIL).unwrap();
    stream.fill_bytes(device_q4.as_mut_slice(), 0).unwrap();
    k::quantize_q8_0_to_q4k(
        &stream,
        device_q8.as_slice(),
        device_q4.slice_mut(0..bytes),
        ROWS,
        COLS as u32,
    )
    .unwrap();
    let mut actual = vec![0u8; bytes];
    stream.download(device_q4.slice(0..bytes), &mut actual).unwrap();
    let mut expected = vec![0u8; bytes];
    for (sb, out) in expected.chunks_mut(144).enumerate() {
        host_q4k(&values[sb * 256..sb * 256 + 256], out);
    }
    for (sb, (a, e)) in actual.chunks(144).zip(expected.chunks(144)).enumerate() {
        let detail: Vec<String> = (0..144)
            .filter(|&i| a[i] != e[i])
            .map(|i| format!("[{i}] {}/{}", a[i], e[i]))
            .collect();
        assert!(
            detail.is_empty(),
            "Q4_K superblock {sb} differs from the reference (device/host): {}",
            detail.join(" ")
        );
    }
    // Reconstruction error relative to the Q8_0 values.
    let (mut error, mut norm) = (0f64, 0f64);
    for (sb, block) in actual.chunks(144).enumerate() {
        let d = f64::from(F16(u16::from_le_bytes([block[0], block[1]])).to_f32());
        let dmin = f64::from(F16(u16::from_le_bytes([block[2], block[3]])).to_f32());
        let packed = &block[4..16];
        for j in 0..8 {
            let (sc, m) = if j < 4 {
                (packed[j] & 63, packed[j + 4] & 63)
            } else {
                (
                    (packed[j + 4] & 0xF) | ((packed[j - 4] >> 6) << 4),
                    (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4),
                )
            };
            for i in 0..32 {
                let byte = 32 * (j / 2) + i;
                let code = (block[16 + byte] >> (4 * (j % 2))) & 0xF;
                let value = d * f64::from(sc) * f64::from(code) - dmin * f64::from(m);
                let reference = f64::from(values[sb * 256 + 32 * j + i]);
                error += (value - reference) * (value - reference);
                norm += reference * reference;
            }
        }
    }
    assert!((error / norm).sqrt() < 0.1, "Q4_K draft head reconstruction error");
    // One projection of eight rows against eight projections of one row.
    const TOKENS: usize = 8;
    let x: Vec<f32> =
        (0..TOKENS * COLS).map(|_| ((next() % 2001) as i32 - 1000) as f32 / 997.0).collect();
    let mut device_x = stream.alloc::<f32>(x.len()).unwrap();
    stream.upload(&x, device_x.as_mut_slice()).unwrap();
    let mut ids = stream.alloc_indices_with(TOKENS, IndexSpec::below(1).padded()).unwrap();
    stream.upload_indices(&[0; TOKENS], &mut ids).unwrap();
    let scratch_bytes = k::moe_vec_scratch(TOKENS, COLS);
    let mut scratch = stream.alloc::<u8>(scratch_bytes).unwrap();
    let mut batch = stream.alloc::<f32>(TOKENS * ROWS).unwrap();
    let mut single = stream.alloc::<f32>(TOKENS * ROWS).unwrap();
    let launched = k::mmq_moe_vec(
        &stream,
        QuantSlice::new(device_q4.as_slice(), GgmlType::Q4K),
        device_x.as_slice(),
        ids.slice(0..TOKENS),
        batch.as_mut_slice(),
        ROWS as u32,
        COLS as u32,
        TOKENS as u32,
        1,
        1,
        scratch.as_mut_slice(),
        scratch_bytes,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched, "batched Q4_K draft head projection");
    for t in 0..TOKENS {
        let launched = k::mmq_moe_vec(
            &stream,
            QuantSlice::new(device_q4.as_slice(), GgmlType::Q4K),
            device_x.slice(t * COLS..(t + 1) * COLS),
            ids.slice(0..1),
            single.slice_mut(t * ROWS..(t + 1) * ROWS),
            ROWS as u32,
            COLS as u32,
            1,
            1,
            1,
            scratch.as_mut_slice(),
            scratch_bytes,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "single-row Q4_K draft head projection");
    }
    let mut batched = vec![0f32; TOKENS * ROWS];
    stream.download(batch.as_slice(), &mut batched).unwrap();
    let mut rows = vec![0f32; TOKENS * ROWS];
    stream.download(single.as_slice(), &mut rows).unwrap();
    assert!(batched.iter().all(|v| v.is_finite()));
    assert!(
        batched.iter().zip(&rows).all(|(a, b)| a.to_bits() == b.to_bits()),
        "Q4_K draft logits depend on the batch width"
    );
    // The executor projects the draft head with the dense kernel at 1..8
    // rows; every width must round each row like the routed single-row
    // projection, or a seeded sampled draft depends on concurrent sessions.
    let mut q8_1 = stream.alloc::<u8>(k::q8_1_bytes(TOKENS, COLS)).unwrap();
    let launched = k::mmq_quantize_q8_1(
        &stream,
        device_x.as_slice(),
        q8_1.as_mut_slice(),
        TOKENS as u32,
        COLS as u32,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched);
    let dense = |width: usize, first: usize| -> Vec<f32> {
        let count = width * ROWS;
        let mut out = stream.alloc::<f32>(count + 4).unwrap();
        stream.fill_bytes(out.as_mut_slice(), 0xA5).unwrap();
        let launched = k::mmq_q4k_dense_vec(
            &stream,
            QuantSlice::new(device_q4.as_slice(), GgmlType::Q4K),
            q8_1.slice(k::q8_1_bytes(first, COLS)..k::q8_1_bytes(first + width, COLS)),
            out.slice_mut(0..count),
            ROWS as u32,
            width as u32,
            COLS as u32,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "dense Q4_K draft head, width {width}");
        let mut host = vec![0f32; count + 4];
        stream.download(out.as_slice(), &mut host).unwrap();
        assert!(
            host[count..].iter().all(|v| v.to_bits() == 0xA5A5_A5A5),
            "dense Q4_K draft head overwrote its guard at width {width}"
        );
        host.truncate(count);
        host
    };
    for width in 1..=TOKENS {
        for start in (0..=TOKENS - width).step_by(width) {
            let got = dense(width, start);
            let first =
                got.iter().zip(&rows[start * ROWS..]).position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                first, None,
                "dense Q4_K draft logits of width {width} at row {start} differ from the single-row projection"
            );
        }
    }
}
