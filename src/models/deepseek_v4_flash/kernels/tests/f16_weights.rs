//! F16 weight copies (`f16_weights_test` of the C++ tests): prefill
//! projections must not depend on how much device memory is free. With the
//! reported free memory capped at zero before the first lookup, the one
//! build pass places every registered copy in managed memory, and every
//! layer still computes layer 0's result from its F16 copies, close to an
//! F16 reference the Q8 path (which quantizes the activations) cannot reach:
//! the shared-expert down projection (a row-major copy) and the attention
//! output (a row-major A copy and a transposed B copy):
//! cargo test -p gufo-deepseek-v4-flash-kernels --features gpu --test f16_weights

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::io::Write;

use gufo_deepseek_v4_flash_kernels::{Backend, DeviceTensor, F16WeightCopy, Input, Model, Weight};
use gufo_hip::MappedFile;

const IN: usize = 2048;
const OUT: usize = 4096;
const ROWS: usize = 32;
const LAYERS: u64 = 4;
const GROUPS: usize = 4;
const GROUP_DIM: usize = 1024;
const RANK: usize = 256;
const LOW_DIM: usize = GROUPS * RANK;
const ATTN_OUT: usize = 2048;
const TOKENS: usize = 96;

/// Q8_0 rows with exact F16 scales, and their dequantized values.
fn make_weights(rows: usize, inp: usize, seed: usize) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(rows * inp / 32 * 34);
    let mut values = Vec::with_capacity(rows * inp);
    for r in 0..rows {
        for blk in 0..inp / 32 {
            // Scales 2^-6 to 2^-9 hold exactly in F16.
            let shift = ((r + blk + seed) % 4) as i32 + 6;
            let scale = 2f64.powi(-shift);
            let h: u16 = ((15 - shift) as u16) << 10;
            bytes.extend_from_slice(&h.to_le_bytes());
            for i in 0..32 {
                let q = (((r * 31 + blk * 17 + i * 7 + seed) % 255) as i32 - 127) as i8;
                bytes.push(q as u8);
                values.push(scale * f64::from(q));
            }
        }
    }
    (bytes, values)
}

fn activations(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 29 + seed * 11) % 401) as f32 - 200.0) / 256.0)
        .collect()
}

fn write(b: &Backend, values: &[f32]) -> DeviceTensor {
    let mut t = b.alloc(values.len() as u64 * 4).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    b.write(&mut t, 0, &bytes).unwrap();
    t
}

fn read(b: &Backend, t: &impl Input, count: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; count * 4];
    b.read(t, 0, &mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Every layer equals layer 0, which lies within `tolerance` of `reference`
/// relative to its largest magnitude.
fn check_layers(name: &str, results: &[Vec<f32>], reference: &[f64], tolerance: f64) {
    for (l, result) in results.iter().enumerate().skip(1) {
        let same = result
            .iter()
            .zip(&results[0])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            same,
            "{name}: layer {l} matches layer 0 without device memory"
        );
    }
    let (mut max_error, mut max_reference) = (0f64, 0f64);
    for (r, e) in results[0].iter().zip(reference) {
        max_error = max_error.max((f64::from(*r) - e).abs());
        max_reference = max_reference.max(e.abs());
    }
    assert!(
        max_error <= tolerance * max_reference,
        "{name}: outputs use the F16 weight copies ({max_error} of {max_reference})"
    );
}

#[test]
fn f16_copies_survive_device_memory_exhaustion() {
    let mut b = Backend::init().unwrap();
    let (proj, proj_v) = make_weights(OUT, IN, 7);
    let (attn_a, a_v) = make_weights(LOW_DIM, GROUP_DIM, 13);
    let (attn_b, b_v) = make_weights(ATTN_OUT, LOW_DIM, 17);
    let layer_bytes = (proj.len() + attn_a.len() + attn_b.len()) as u64;
    let mut model = Vec::new();
    for _ in 0..LAYERS {
        model.extend_from_slice(&proj);
        model.extend_from_slice(&attn_a);
        model.extend_from_slice(&attn_b);
    }
    let len = model.len() as u64;
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&model).unwrap();
    file.flush().unwrap();
    let map = MappedFile::open(file.path()).unwrap();
    b.set_support(
        map,
        len.next_multiple_of(256),
        &[(0, len, "f16 weight fixture")],
    )
    .unwrap();
    let a_offset = proj.len() as u64;
    let b_offset = a_offset + attn_a.len() as u64;
    let copies: Vec<F16WeightCopy> = (0..LAYERS)
        .flat_map(|l| {
            let base = l * layer_bytes;
            [
                F16WeightCopy {
                    offset: base,
                    in_dim: IN as u64,
                    out_dim: OUT as u64,
                    transposed: false,
                },
                F16WeightCopy {
                    offset: base + a_offset,
                    in_dim: GROUP_DIM as u64,
                    out_dim: LOW_DIM as u64,
                    transposed: false,
                },
                F16WeightCopy {
                    offset: base + b_offset,
                    in_dim: LOW_DIM as u64,
                    out_dim: ATTN_OUT as u64,
                    transposed: true,
                },
            ]
        })
        .collect();
    b.register_q8_f16_weights(Model::Support, &copies).unwrap();
    // No device heap is left for the build pass that the first lookup runs.
    gufo_hip::cap_reported_device_free(0);

    let x = activations(ROWS * IN, 11);
    let input = write(&b, &x);
    let mut output = b.alloc((ROWS * OUT * 4) as u64).unwrap();
    let mut results = Vec::new();
    for l in 0..LAYERS {
        b.matmul_q8_0(
            &mut output,
            Weight::support(l * layer_bytes),
            IN as u64,
            OUT as u64,
            &input,
            ROWS as u64,
        )
        .unwrap();
        results.push(read(&b, &output, ROWS * OUT));
    }
    let reference: Vec<f64> = (0..ROWS * OUT)
        .map(|i| {
            let (t, o) = (i / OUT, i % OUT);
            (0..IN)
                .map(|k| proj_v[o * IN + k] * f64::from(x[t * IN + k]))
                .sum()
        })
        .collect();
    check_layers("projection", &results, &reference, 1e-5);

    let heads = activations(TOKENS * GROUPS * GROUP_DIM, 19);
    let heads_t = write(&b, &heads);
    let mut low = b.alloc((TOKENS * LOW_DIM * 4) as u64).unwrap();
    let mut output = b.alloc((TOKENS * ATTN_OUT * 4) as u64).unwrap();
    let mut results = Vec::new();
    for l in 0..LAYERS {
        let base = l * layer_bytes;
        b.attention_output_q8_batch(
            &mut output,
            &mut low,
            Weight::support(base + a_offset),
            Weight::support(base + b_offset),
            GROUP_DIM as u64,
            RANK as u64,
            GROUPS as u32,
            ATTN_OUT as u64,
            &heads_t,
            TOKENS as u32,
        )
        .unwrap();
        results.push(read(&b, &output, TOKENS * ATTN_OUT));
    }
    gufo_hip::cap_reported_device_free(usize::MAX);
    let mut low_ref = vec![0f64; TOKENS * LOW_DIM];
    for t in 0..TOKENS {
        for row in 0..LOW_DIM {
            let g = row / RANK;
            low_ref[t * LOW_DIM + row] = (0..GROUP_DIM)
                .map(|k| {
                    a_v[row * GROUP_DIM + k] * f64::from(heads[(t * GROUPS + g) * GROUP_DIM + k])
                })
                .sum();
        }
    }
    let reference: Vec<f64> = (0..TOKENS * ATTN_OUT)
        .map(|i| {
            let (t, o) = (i / ATTN_OUT, i % ATTN_OUT);
            (0..LOW_DIM)
                .map(|k| b_v[o * LOW_DIM + k] * low_ref[t * LOW_DIM + k])
                .sum()
        })
        .collect();
    check_layers("attention output", &results, &reference, 1e-3);
}
