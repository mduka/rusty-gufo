//! The LoRA merge operators against an FP64 oracle
//! (`tests/models/qwen_image_21/kernel_test.hip`, `LoraMerge`): the
//! low-rank update through `hipblasSgemm` without atomics, as the runtime
//! issues it, and the `Dora` kernel at strength 1 and below, each
//! reproducible run to run.
//!
//! cargo test --profile gpu-test -p gufo-qwen-image-21 --features gpu --test lora_kernel

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::blas::{Blas, Op};
use gufo_hip::{DeviceBuffer, Stream};
use gufo_qwen_image_21_kernels as k;

/// Uniform in `[low, high)` from a 64-bit LCG.
struct Uniform(u64);

impl Uniform {
    fn next(&mut self, low: f32, high: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        low + (high - low) * ((self.0 >> 40) as f32 / (1u64 << 24) as f32)
    }

    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.next(-1.0, 1.0)).collect()
    }
}

fn device(stream: &Stream, host: &[f32]) -> DeviceBuffer<f32> {
    let mut buffer = stream.alloc::<f32>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

/// `LoraLowRank`: row-major `weight += scale · up · down` as the
/// column-major `Wᵀ += scale · Dᵀ · Uᵀ`, without atomics.
#[allow(clippy::too_many_arguments)]
fn low_rank(
    blas: &Blas,
    stream: &Stream,
    weight: &mut DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    down: &DeviceBuffer<f32>,
    (rows, cols, rank): (usize, usize, usize),
    scale: f32,
) {
    blas.without_atomics(|blas| {
        blas.sgemm_beta(
            stream,
            Op::N,
            Op::N,
            cols,
            rows,
            rank,
            scale,
            down.as_slice(),
            cols,
            up.as_slice(),
            rank,
            1.0,
            weight.as_mut_slice(),
            cols,
        )
    })
    .unwrap()
    .unwrap();
}

#[test]
fn low_rank_and_dora_match_the_fp64_oracle() {
    let stream = Stream::new().unwrap();
    let blas = Blas::with_default_atomics(&stream).unwrap();
    let mut random = Uniform(97);
    const SCALE: f32 = 0.37;
    for (rows, cols, rank) in [(96usize, 80usize, 5usize), (96, 80, 1), (1, 80, 5)] {
        let count = rows * cols;
        let weight = random.values(count);
        let up = random.values(rows * rank);
        let down = random.values(rank * cols);
        let max_weight = weight.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let norms: Vec<f64> = weight
            .chunks(cols)
            .map(|row| {
                row.iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let magnitude: Vec<f32> = norms
            .iter()
            .map(|&norm| (norm * f64::from(random.next(0.8, 1.2))) as f32)
            .collect();
        let (u, d, m) = (
            device(&stream, &up),
            device(&stream, &down),
            device(&stream, &magnitude),
        );
        let run = |strength: f32, dora: bool| {
            let mut w = device(&stream, &weight);
            if dora {
                let mut delta = stream.alloc::<f32>(count).unwrap();
                stream.fill_bytes(delta.as_mut_slice(), 0).unwrap();
                low_rank(
                    &blas,
                    &stream,
                    &mut delta,
                    &u,
                    &d,
                    (rows, cols, rank),
                    SCALE,
                );
                k::lora_dora(
                    &stream,
                    w.as_mut_slice(),
                    delta.as_slice(),
                    m.as_slice(),
                    rows as u32,
                    cols as u32,
                    strength,
                )
                .unwrap();
            } else {
                low_rank(
                    &blas,
                    &stream,
                    &mut w,
                    &u,
                    &d,
                    (rows, cols, rank),
                    SCALE * strength,
                );
            }
            let mut result = vec![0.0f32; count];
            stream.download(w.as_slice(), &mut result).unwrap();
            result
        };
        for (strength, dora) in [(1.0f32, false), (0.6, false), (1.0, true), (0.6, true)] {
            let actual = run(strength, dora);
            assert_eq!(run(strength, dora), actual, "reproducible");
            let mut max_error = 0.0f64;
            for r in 0..rows {
                // ComfyUI DoRA divides by the pre-update row norm plus the
                // FP32 epsilon.
                let scale = f64::from(magnitude[r]) / (norms[r] + f64::from(f32::EPSILON));
                for c in 0..cols {
                    let product: f64 = (0..rank)
                        .map(|i| f64::from(up[r * rank + i]) * f64::from(down[i * cols + c]))
                        .sum();
                    let base = f64::from(weight[r * cols + c]);
                    let factor = f64::from(SCALE);
                    let expected = if dora {
                        let calc = (base + factor * product) * scale;
                        base + f64::from(strength) * (calc - base)
                    } else {
                        base + factor * f64::from(strength) * product
                    };
                    max_error = max_error.max((f64::from(actual[r * cols + c]) - expected).abs());
                }
            }
            assert!(
                max_error <= 1e-5 * f64::from(max_weight),
                "{rows}x{cols} rank {rank} strength {strength} dora {dora}: {max_error}"
            );
        }
    }
}
