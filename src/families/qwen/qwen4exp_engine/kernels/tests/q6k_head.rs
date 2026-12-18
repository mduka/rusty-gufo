//! The Q6_K output head (`mmq_q6k_dense_vec`) over 2..8 caller-quantized
//! inputs gives every input the logits of its one-input launch bit for bit,
//! also with two weight rows per wave and an odd row count (Gufo #1696,
//! `CheckQ6KHeadWidths`), and so does its int8 WMMA form (`mmq_q6k_head`,
//! Gufo #2018) over 1..32 inputs, the one- and two-input chains at K 2048
//! included:
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test q6k_head

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{F16, GgmlType, Launch, QuantSlice, Stream};
use gufo_qwen4exp_kernels as k;

/// block_q6_K: 128 bytes of low bits, 64 of high bits, 16 scales, an F16 d.
const BLOCK_BYTES: usize = 128 + 64 + 16 + 2;
/// The weight tail the launch contract requires.
const TAIL: usize = 4096;

fn next(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed
}

/// A deterministic value in `[-scale, scale)`.
fn uniform(seed: &mut u32, scale: f32) -> f32 {
    ((next(seed) >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
}

#[test]
fn every_width_equals_one_input_launches() {
    const ROWS: usize = 1027;
    const COLS: usize = 2048;
    const TOKENS: usize = 8;
    let stream = Stream::new().unwrap();
    let blocks = ROWS * (COLS / 256);
    let mut seed = 4242;
    let mut w = vec![0u8; blocks * BLOCK_BYTES + TAIL];
    for (b, block) in w[..blocks * BLOCK_BYTES].chunks_mut(BLOCK_BYTES).enumerate() {
        for byte in &mut block[..192] {
            *byte = next(&mut seed) as u8;
        }
        for scale in &mut block[192..208] {
            *scale = ((next(&mut seed) % 63) as i32 - 31) as i8 as u8;
        }
        let d = F16::from_f32(0.0005 + 0.001 * (b % 7) as f32);
        block[208..210].copy_from_slice(&d.0.to_le_bytes());
    }
    let x: Vec<f32> = (0..TOKENS * COLS).map(|_| uniform(&mut seed, 1.0)).collect();
    let mut dw = stream.alloc::<u8>(w.len()).unwrap();
    stream.upload(&w, dw.as_mut_slice()).unwrap();
    let mut dx = stream.alloc::<f32>(x.len()).unwrap();
    stream.upload(&x, dx.as_mut_slice()).unwrap();
    let mut q = stream.alloc::<u8>(k::q8_1_bytes(TOKENS, COLS)).unwrap();
    let launched =
        k::mmq_quantize_q8_1(&stream, dx.as_slice(), q.as_mut_slice(), TOKENS as u32, COLS as u32)
            .unwrap();
    assert_eq!(launched, Launch::Launched);
    let weights = || QuantSlice::new(dw.as_slice(), GgmlType::Q6K);
    let count = TOKENS * ROWS;
    let row_bytes = k::q8_1_bytes(1, COLS);
    let mut single = stream.alloc::<f32>(count).unwrap();
    for t in 0..TOKENS {
        let launched = k::mmq_q6k_dense_vec(
            &stream,
            weights(),
            q.slice(t * row_bytes..(t + 1) * row_bytes),
            single.slice_mut(t * ROWS..(t + 1) * ROWS),
            ROWS as u32,
            1,
            COLS as u32,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "one input, row {t}");
    }
    let mut reference = vec![0f32; count];
    stream.download(single.as_slice(), &mut reference).unwrap();
    assert!(reference.iter().all(|v| v.is_finite()) && reference.iter().any(|&v| v != 0.0));
    let mut batch = stream.alloc::<f32>(count).unwrap();
    for n in 2..=TOKENS {
        let launched = k::mmq_q6k_dense_vec(
            &stream,
            weights(),
            q.slice(0..k::q8_1_bytes(n, COLS)),
            batch.slice_mut(0..n * ROWS),
            ROWS as u32,
            n as u32,
            COLS as u32,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{n} inputs");
        let mut out = vec![0f32; n * ROWS];
        stream.download(batch.slice(0..n * ROWS), &mut out).unwrap();
        let first = out.iter().zip(&reference).position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(first, None, "{n} inputs differ from one-input launches");
    }
}

#[test]
fn every_wmma_head_width_equals_one_input_launches() {
    const ROWS: usize = 1027;
    const TOKENS: usize = 32;
    let stream = Stream::new().unwrap();
    let mut seed = 2018;
    // K 2048 takes the one- and two-input chains; K 4096 the WMMA tiles at
    // every width.
    for cols in [2048usize, 4096] {
        let blocks = ROWS * (cols / 256);
        let mut w = vec![0u8; blocks * BLOCK_BYTES + TAIL];
        for (b, block) in w[..blocks * BLOCK_BYTES].chunks_mut(BLOCK_BYTES).enumerate() {
            for byte in &mut block[..192] {
                *byte = next(&mut seed) as u8;
            }
            for scale in &mut block[192..208] {
                *scale = ((next(&mut seed) % 63) as i32 - 31) as i8 as u8;
            }
            let d = F16::from_f32(0.0005 + 0.001 * (b % 7) as f32);
            block[208..210].copy_from_slice(&d.0.to_le_bytes());
        }
        let x: Vec<f32> = (0..TOKENS * cols).map(|_| uniform(&mut seed, 1.0)).collect();
        let mut dw = stream.alloc::<u8>(w.len()).unwrap();
        stream.upload(&w, dw.as_mut_slice()).unwrap();
        let mut dx = stream.alloc::<f32>(x.len()).unwrap();
        stream.upload(&x, dx.as_mut_slice()).unwrap();
        let mut q = stream.alloc::<u8>(k::q8_1_bytes(TOKENS, cols)).unwrap();
        let launched = k::mmq_quantize_q8_1(
            &stream,
            dx.as_slice(),
            q.as_mut_slice(),
            TOKENS as u32,
            cols as u32,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        let weights = || QuantSlice::new(dw.as_slice(), GgmlType::Q6K);
        let count = TOKENS * ROWS;
        let row_bytes = k::q8_1_bytes(1, cols);
        let mut single = stream.alloc::<f32>(count).unwrap();
        for t in 0..TOKENS {
            let launched = k::mmq_q6k_head(
                &stream,
                weights(),
                q.slice(t * row_bytes..(t + 1) * row_bytes),
                single.slice_mut(t * ROWS..(t + 1) * ROWS),
                ROWS as u32,
                1,
                cols as u32,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched, "one input, row {t}");
        }
        let mut reference = vec![0f32; count];
        stream.download(single.as_slice(), &mut reference).unwrap();
        assert!(reference.iter().all(|v| v.is_finite()) && reference.iter().any(|&v| v != 0.0));
        let mut batch = stream.alloc::<f32>(count).unwrap();
        for n in [2, 3, 8, 9, 16, 17, 31, 32] {
            let launched = k::mmq_q6k_head(
                &stream,
                weights(),
                q.slice(0..k::q8_1_bytes(n, cols)),
                batch.slice_mut(0..n * ROWS),
                ROWS as u32,
                n as u32,
                cols as u32,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched, "{n} inputs");
            let mut out = vec![0f32; n * ROWS];
            stream.download(batch.slice(0..n * ROWS), &mut out).unwrap();
            let first = out.iter().zip(&reference).position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(first, None, "K {cols}: {n} inputs differ from one-input launches");
        }
    }
}
