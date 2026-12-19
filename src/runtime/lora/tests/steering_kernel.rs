//! Steering kernels against a float64 reference: ablation and addition on
//! F32 and FP16 rows, a row's bits independent of the batch, inactive
//! routed slots, the fused residual add and row scales, and the pair scales
//! of routed rows (upstream `tests/runtime/lora/steering_kernel_test.cpp`):
//! cargo test --profile gpu-test -p gufo-lora --features gpu --test steering_kernel

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, F16, IndexSpec, Stream};
use gufo_lora_kernels as k;

/// Widths of the steered models (2048, 2304, 2560, 5120) and a ragged one.
const WIDTHS: [u32; 5] = [2048, 2304, 2560, 5120, 1000];
const ROWS: u32 = 9;

fn upload<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download<T: DeviceCopy + Default + Clone>(
    stream: &Stream,
    device: DeviceSlice<'_, T>,
) -> Vec<T> {
    let mut host = vec![T::default(); device.len()];
    stream.download(device, &mut host).unwrap();
    host
}

fn sample(i: u32, salt: u32) -> f32 {
    let h = i.wrapping_mul(2_654_435_761) ^ salt.wrapping_mul(40_503);
    ((h % 2001) as i32 - 1000) as f32 / 1000.0
}

fn unit(width: u32) -> Vec<f32> {
    let mut v: Vec<f32> = (0..width).map(|i| sample(i, 7)).collect();
    let square: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    for x in &mut v {
        *x = (f64::from(*x) / square.sqrt()) as f32;
    }
    v
}

/// F32 rows with padding between them, against float64; ablation leaves no
/// component along v but (1 - s) of it; a row's bits do not depend on the
/// batch (`CheckF32`).
fn check_f32(stream: &Stream, width: u32, ablate: bool) {
    let w = width as usize;
    let stride = w + 3;
    let rows = ROWS as usize;
    let y: Vec<f32> = (0..rows * stride).map(|i| sample(i as u32, 3) * 4.0).collect();
    let v = unit(width);
    let s = if ablate { 0.75f32 } else { 1.5 };
    let mut dy = upload(stream, &y);
    let dv = upload(stream, &v);
    k::steer(stream, dy.as_mut_slice(), dv.as_slice(), s, ablate, ROWS, width, stride).unwrap();
    let out = download(stream, dy.as_slice());
    let mut worst = 0.0f64;
    for r in 0..rows {
        let row = &y[r * stride..(r + 1) * stride];
        let dot: f64 = (0..w).map(|i| f64::from(row[i]) * f64::from(v[i])).sum();
        let mut residual = 0.0;
        for i in 0..w {
            let want = if ablate {
                f64::from(row[i]) - f64::from(s) * dot * f64::from(v[i])
            } else {
                f64::from(row[i]) + f64::from(s) * f64::from(v[i])
            };
            worst = worst.max((f64::from(out[r * stride + i]) - want).abs());
            residual += f64::from(out[r * stride + i]) * f64::from(v[i]);
        }
        if ablate {
            assert!(
                (residual - (1.0 - f64::from(s)) * dot).abs() < 1e-4,
                "ablation leaves the wrong component"
            );
        }
        for i in w..stride {
            assert_eq!(out[r * stride + i].to_bits(), row[i].to_bits(), "padding changed");
        }
    }
    assert!(worst < 2e-5, "F32 rows differ from the float64 reference: {worst}");
    for r in 0..rows {
        let mut one = upload(stream, &y[r * stride..(r + 1) * stride]);
        k::steer(stream, one.as_mut_slice(), dv.as_slice(), s, ablate, 1, width, stride).unwrap();
        let solo = download(stream, one.as_slice());
        for i in 0..stride {
            assert_eq!(
                solo[i].to_bits(),
                out[r * stride + i].to_bits(),
                "row depends on the batch"
            );
        }
    }
}

/// FP16 rows, updated in float32 and rounded once; as routed rows, an
/// inactive slot keeps its row and an active one takes the same bits
/// (`CheckFp16AndSlots`).
fn check_fp16_and_slots(stream: &Stream, width: u32) {
    let w = width as usize;
    let rows = ROWS as usize;
    let y: Vec<F16> = (0..rows * w).map(|i| F16::from_f32(sample(i as u32, 5))).collect();
    let v = unit(width);
    let mut dy = upload(stream, &y);
    let dv = upload(stream, &v);
    k::steer_fp16(stream, dy.as_mut_slice(), dv.as_slice(), 1.0, true, ROWS, width, w).unwrap();
    let out = download(stream, dy.as_slice());
    for r in 0..rows {
        let dot: f64 = (0..w).map(|i| f64::from(y[r * w + i].to_f32()) * f64::from(v[i])).sum();
        for i in 0..w {
            let input = f64::from(y[r * w + i].to_f32());
            let got = f64::from(out[r * w + i].to_f32());
            let want = input - dot * f64::from(v[i]);
            // One FP16 rounding of the updated value.
            assert!(
                (got - want).abs() <= want.abs() * 2f64.powi(-11) + 2f64.powi(-24) + 1e-6,
                "FP16 rows differ from the float64 reference"
            );
        }
    }
    let experts: Vec<u32> = (0..ROWS).map(|r| if r % 3 == 1 { u32::MAX } else { r }).collect();
    let experts = indices(stream, &experts, ROWS);
    let mut routed = upload(stream, &y);
    k::steer_routed_fp16(
        stream,
        routed.as_mut_slice(),
        dv.as_slice(),
        1.0,
        true,
        ROWS,
        width,
        w,
        experts.view(),
        ROWS as usize,
    )
    .unwrap();
    let routed = download(stream, routed.as_slice());
    for r in 0..rows {
        let want = if r % 3 == 1 { &y[r * w..(r + 1) * w] } else { &out[r * w..(r + 1) * w] };
        let same = routed[r * w..(r + 1) * w].iter().zip(want).all(|(a, b)| a.0 == b.0);
        assert!(same, "routed row {r}: an inactive slot changed or an active one differs");
    }
}

/// Signed expert IDs, `u32::MAX` an inactive slot.
fn indices(stream: &Stream, values: &[u32], bound: u32) -> DeviceIndices {
    let spec = IndexSpec::below(bound).signed().padded();
    let mut device = stream.alloc_indices_with(values.len(), spec).unwrap();
    stream.upload_indices(values, &mut device).unwrap();
    device
}

/// The fused forms reproduce `steer`'s bits: the steered residual add (an
/// F32 add after it, the update left alone), and a consumer applying row
/// scales as y + scale * v in one fused multiply-add (`CheckFused`).
fn check_fused(stream: &Stream, width: u32, ablate: bool) {
    let w = width as usize;
    let rows = ROWS as usize;
    let y: Vec<f32> = (0..rows * w).map(|i| sample(i as u32, 5) * 4.0).collect();
    let h: Vec<f32> = (0..rows * w).map(|i| sample(i as u32, 11) * 8.0).collect();
    let v = unit(width);
    let s = if ablate { 0.75f32 } else { 1.5 };
    let mut steered = upload(stream, &y);
    let dy = upload(stream, &y);
    let mut out = upload(stream, &h);
    let dv = upload(stream, &v);
    k::steer(stream, steered.as_mut_slice(), dv.as_slice(), s, ablate, ROWS, width, w).unwrap();
    k::steer_residual_add(
        stream,
        dy.as_slice(),
        out.as_mut_slice(),
        dv.as_slice(),
        s,
        ablate,
        ROWS,
        width,
        w,
    )
    .unwrap();
    let mut scales = stream.alloc::<f32>(rows).unwrap();
    k::steer_row_scales(
        stream,
        dy.as_slice(),
        1,
        ROWS,
        width,
        dv.as_slice(),
        s,
        ablate,
        scales.as_mut_slice(),
    )
    .unwrap();
    let want = download(stream, steered.as_slice());
    let got = download(stream, out.as_slice());
    let update = download(stream, dy.as_slice());
    let scale = download(stream, scales.as_slice());
    for i in 0..rows * w {
        assert_eq!(got[i].to_bits(), (h[i] + want[i]).to_bits(), "steered residual add bits");
        assert_eq!(update[i].to_bits(), y[i].to_bits(), "the update changed");
        let fused = scale[i / w].mul_add(v[i % w], y[i]);
        assert_eq!(fused.to_bits(), want[i].to_bits(), "row scale bits");
    }
}

/// Pair scales of routed half rows against float64 (`CheckPairScales`).
fn check_pair_scales(stream: &Stream, width: u32, ablate: bool) {
    const SLOTS: u32 = 8;
    let w = width as usize;
    let (rows, slots) = (ROWS as usize, SLOTS as usize);
    let pairs: Vec<F16> =
        (0..rows * slots * w).map(|i| F16::from_f32(sample(i as u32, 13))).collect();
    let weights: Vec<f32> = (0..rows * slots).map(|i| 0.125 + sample(i as u32, 17) * 0.1).collect();
    let v = unit(width);
    let s = if ablate { 1.0f32 } else { 1.5 };
    let dp = upload(stream, &pairs);
    let dw = upload(stream, &weights);
    let dv = upload(stream, &v);
    let mut scales = stream.alloc::<f32>(rows).unwrap();
    k::steer_pair_scales(
        stream,
        dp.as_slice(),
        dw.as_slice(),
        SLOTS,
        ROWS,
        width,
        dv.as_slice(),
        s,
        ablate,
        scales.as_mut_slice(),
    )
    .unwrap();
    let got = download(stream, scales.as_slice());
    for t in 0..rows {
        let mut dot = 0.0f64;
        for i in 0..w {
            let x: f64 = (0..slots)
                .map(|k| {
                    f64::from(weights[t * slots + k])
                        * f64::from(pairs[(t * slots + k) * w + i].to_f32())
                })
                .sum();
            dot += x * f64::from(v[i]);
        }
        let want = if ablate { -f64::from(s) * dot } else { f64::from(s) };
        assert!(
            (f64::from(got[t]) - want).abs() <= 1e-4 * (1.0 + want.abs()),
            "pair scale of token {t}: {} against {want}",
            got[t]
        );
    }
}

#[test]
fn steering_kernels_match_the_float64_reference() {
    let stream = Stream::new().unwrap();
    for width in WIDTHS {
        check_f32(&stream, width, true);
        check_f32(&stream, width, false);
        check_fp16_and_slots(&stream, width);
        for ablate in [true, false] {
            check_fused(&stream, width, ablate);
            check_pair_scales(&stream, width, ablate);
        }
    }
}
