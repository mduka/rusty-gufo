//! The DiT kernels without weights, as Gufo v0.40.0's
//! `tests/models/minimax_h3_dit_hip_test.hip` checks them: `--analytic` is
//! every test of this file, `--ops` (`CheckAdaLnGateAndSwiGlu`) is
//! `ada_ln_gate_and_swiglu`. Each test is one of upstream's check functions
//! with its inputs, references and tolerances; launches go through the
//! kernel crate's checked launchers. Differences: the launchers have no
//! in-place gate, so the in-place gate checks compare the out-of-place
//! outputs instead, and upstream's test-only lookup kernel
//! (`ApplyLookupForTest`) has no launcher; `native_ffn_up` checks the lookup
//! SwiGLU against `LaunchSwiGlu` bit for bit instead.
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu --test dit_kernel
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu --test dit_kernel ada_ln_gate_and_swiglu

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::sync::{Mutex, MutexGuard, PoisonError};

use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, DeviceIndices, Stream};
use gufo_minimax_h3::dit::{
    ATTENTION_HEADS, ATTENTION_WIDTH, FEED_FORWARD_SIZE, HEAD_DIMENSION, HIDDEN_SIZE,
    MODULATION_SLOTS, NORM_EPSILON,
};
use gufo_minimax_h3_kernels as k;

/// One GPU test at a time in this binary.
static SERIAL: Mutex<()> = Mutex::new(());

const SENTINEL: u16 = 0x7fc1;

/// Upstream's `ToBf16`: round to nearest even.
fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// Upstream's `ToFloat`.
fn to_float(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

/// The failed checks of one test (upstream's `CHECK` counts them).
#[derive(Default)]
struct Failures(Vec<String>);

impl Failures {
    fn check(&mut self, condition: bool, what: impl FnOnce() -> String) {
        if !condition {
            self.0.push(what());
        }
    }

    fn close(&mut self, name: &str, got: &[u16], expected: &[f32], tolerance: f32) {
        self.check(got.len() == expected.len(), || format!("{name}: sizes differ"));
        if let Some((index, (&have, &want))) = got
            .iter()
            .zip(expected)
            .enumerate()
            .find(|(_, (have, want))| (to_float(**have) - **want).abs() > tolerance)
        {
            self.0.push(format!(
                "{name}: first mismatch index={index} got={} expected={want}",
                to_float(have)
            ));
        }
    }

    fn finish(self) {
        assert!(self.0.is_empty(), "{} checks failed:\n{}", self.0.len(), self.0.join("\n"));
    }
}

/// A test's stream, holding the serial lock and checking the device.
struct Device {
    stream: Stream,
    _serial: MutexGuard<'static, ()>,
}

impl Device {
    fn new() -> Self {
        let serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let properties = gufo_hip::device_properties(0).unwrap();
        assert!(
            properties.arch_name.starts_with("gfx1151") && properties.integrated,
            "integrated gfx1151 is unavailable"
        );
        Self { stream: Stream::new().unwrap(), _serial: serial }
    }

    fn buffer<T: DeviceCopy>(&self, host: &[T]) -> DeviceBuffer<T> {
        let mut buffer = self.stream.alloc::<T>(host.len()).unwrap();
        self.stream.upload(host, buffer.as_mut_slice()).unwrap();
        buffer
    }

    fn bf16(&self, host: &[u16]) -> DeviceBuffer<Bf16> {
        let host: Vec<Bf16> = host.iter().map(|&bits| Bf16(bits)).collect();
        self.buffer(&host)
    }

    fn zeros<T: DeviceCopy>(&self, len: usize) -> DeviceBuffer<T> {
        let mut buffer = self.stream.alloc::<T>(len).unwrap();
        self.stream.fill_bytes(buffer.as_mut_slice(), 0).unwrap();
        buffer
    }

    fn indices(&self, host: &[u32], bound: u32) -> DeviceIndices {
        let mut indices = self.stream.alloc_indices(host.len(), bound).unwrap();
        self.stream.upload_indices(host, &mut indices).unwrap();
        indices
    }

    fn read<T: DeviceCopy + Default + Clone>(&self, buffer: &DeviceBuffer<T>) -> Vec<T> {
        let mut host = vec![T::default(); buffer.len()];
        self.stream.download(buffer.as_slice(), &mut host).unwrap();
        host
    }

    fn read_bf16(&self, buffer: &DeviceBuffer<Bf16>) -> Vec<u16> {
        let mut host = vec![Bf16(0); buffer.len()];
        self.stream.download(buffer.as_slice(), &mut host).unwrap();
        host.into_iter().map(|value| value.0).collect()
    }
}

/// `CheckCastsElementwiseAndNorms`.
#[test]
fn casts_elementwise_and_norms() {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    let f32_values = [-4.25f32, -1.0, -0.125, 0.0, 0.25, 2.5, 19.0];
    let d_f32 = device.buffer(&f32_values);
    let mut d_bf16 = device.zeros::<Bf16>(f32_values.len());
    let mut d_roundtrip = device.zeros::<f32>(f32_values.len());
    k::dit_f32_to_bf16(s, d_f32.as_slice(), d_bf16.as_mut_slice(), f32_values.len()).unwrap();
    k::dit_bf16_to_f32(s, d_bf16.as_slice(), d_roundtrip.as_mut_slice(), f32_values.len()).unwrap();
    let roundtrip = device.read(&d_roundtrip);
    for (index, &value) in f32_values.iter().enumerate() {
        failures.check(roundtrip[index] == to_float(to_bf16(value)), || {
            format!("roundtrip[{index}] = {}", roundtrip[index])
        });
    }

    let left = [1.0f32, -2.0, 0.5, 9.0, -0.25, 7.0, 0.125].map(to_bf16);
    let right = [2.0f32, 0.25, -0.5, -4.0, 0.75, 1.0, -0.25].map(to_bf16);
    let d_left = device.bf16(&left);
    let d_right = device.bf16(&right);
    let mut d_output = device.zeros::<Bf16>(left.len());
    k::dit_add_subtract(
        s,
        d_left.as_slice(),
        d_right.as_slice(),
        d_output.as_mut_slice(),
        left.len(),
        false,
    )
    .unwrap();
    failures.close(
        "added",
        &device.read_bf16(&d_output),
        &[3.0, -1.75, 0.0, 5.0, 0.5, 8.0, -0.125],
        0.01,
    );
    k::dit_add_subtract(
        s,
        d_left.as_slice(),
        d_right.as_slice(),
        d_output.as_mut_slice(),
        left.len(),
        true,
    )
    .unwrap();
    failures.close(
        "subtracted",
        &device.read_bf16(&d_output),
        &[-1.0, -2.25, 1.0, 13.0, -1.0, 6.0, 0.375],
        0.01,
    );

    const ROWS: u32 = 2;
    const WIDTH: u32 = 5;
    let norm_input = [1.0f32, 2.0, 3.0, 4.0, 5.0, -2.0, 1.0, 0.5, -1.0, 3.0].map(to_bf16);
    let d_norm_input = device.bf16(&norm_input);
    let d_weight = device.bf16(&[to_bf16(1.0); WIDTH as usize]);
    let d_bias = device.bf16(&[to_bf16(0.125); WIDTH as usize]);
    let mut d_norm_output = device.zeros::<Bf16>(norm_input.len());
    k::dit_rms_norm(
        s,
        d_norm_input.as_slice(),
        d_weight.as_slice(),
        d_norm_output.as_mut_slice(),
        ROWS,
        WIDTH,
        1.0e-5,
    )
    .unwrap();
    for (index, value) in device.read_bf16(&d_norm_output).into_iter().enumerate() {
        failures.check(to_float(value).is_finite(), || format!("rms norm [{index}] not finite"));
    }
    k::dit_layer_norm(
        s,
        d_norm_input.as_slice(),
        d_weight.as_slice(),
        d_bias.as_slice(),
        d_norm_output.as_mut_slice(),
        ROWS,
        WIDTH,
        1.0e-5,
    )
    .unwrap();
    let got = device.read_bf16(&d_norm_output);
    let width = WIDTH as usize;
    for row in 0..ROWS as usize {
        let values = &norm_input[row * width..(row + 1) * width];
        let mut mean = 0.0f32;
        for &value in values {
            mean += to_float(value);
        }
        mean /= WIDTH as f32;
        let mut variance = 0.0f32;
        for &value in values {
            let delta = to_float(value) - mean;
            variance += delta * delta;
        }
        variance /= WIDTH as f32;
        for column in 0..width {
            let expected = (to_float(values[column]) - mean) / (variance + 1.0e-5).sqrt() + 0.125;
            let have = to_float(got[row * width + column]);
            failures.check((have - expected).abs() < 0.02, || {
                format!("layer norm [{row}][{column}] = {have}, expected {expected}")
            });
        }
    }
    failures.finish();
}

/// `CheckAdaLnGateAndSwiGlu` (upstream's `--ops`).
#[test]
fn ada_ln_gate_and_swiglu() {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 3;
    const WIDTH: usize = 8;
    const SLOTS: usize = 6;
    const MODULATION_ROWS: usize = 2;
    let input: Vec<u16> =
        (0..ROWS * WIDTH).map(|index| to_bf16((index as f32 - 6.0) / 7.0)).collect();
    let branch = vec![to_bf16(0.25); ROWS * WIDTH];
    let weight = vec![to_bf16(1.0); WIDTH];
    let mut modulation = vec![to_bf16(0.0); MODULATION_ROWS * SLOTS * WIDTH];
    let row_map = [0u32, 1, 0];
    for row in 0..MODULATION_ROWS {
        for column in 0..WIDTH {
            modulation[(row * SLOTS) * WIDTH + column] = to_bf16(0.1 * (row + 1) as f32);
            modulation[(row * SLOTS + 1) * WIDTH + column] = to_bf16(-0.05 * column as f32);
            modulation[(row * SLOTS + 2) * WIDTH + column] = to_bf16(0.5);
        }
    }
    let d_input = device.bf16(&input);
    let d_branch = device.bf16(&branch);
    let d_weight = device.bf16(&weight);
    let d_modulation = device.bf16(&modulation);
    let d_row_map = device.indices(&row_map, MODULATION_ROWS as u32);
    let mut d_inverse = device.zeros::<f32>(ROWS);
    let mut d_output = device.zeros::<Bf16>(input.len());
    let (rows, width, slots) = (ROWS as u32, WIDTH as u32, SLOTS as u32);
    k::dit_ada_ln_split(
        s,
        d_input.as_slice(),
        d_weight.as_slice(),
        d_modulation.as_slice(),
        d_row_map.view(),
        d_inverse.as_mut_slice(),
        d_output.as_mut_slice(),
        rows,
        width,
        slots,
        0,
        1,
        1.0e-5,
        MODULATION_ROWS,
    )
    .unwrap();
    let got = device.read_bf16(&d_output);
    for row in 0..ROWS {
        let mut mean_square = 0.0f32;
        for column in 0..WIDTH {
            let value = to_float(input[row * WIDTH + column]);
            mean_square += value * value;
        }
        let inverse = 1.0 / (mean_square / WIDTH as f32 + 1.0e-5).sqrt();
        let modulation_row = row_map[row] as usize;
        for column in 0..WIDTH {
            let normalized = to_float(input[row * WIDTH + column]) * inverse;
            let shift = to_float(modulation[(modulation_row * SLOTS) * WIDTH + column]);
            let scale = to_float(modulation[(modulation_row * SLOTS + 1) * WIDTH + column]);
            let expected = normalized * (1.0 + scale) + shift;
            let have = to_float(got[row * WIDTH + column]);
            failures.check((have - expected).abs() < 0.02, || {
                format!("AdaLN [{row}][{column}] = {have}, expected {expected}")
            });
        }
    }
    let mut d_final = device.zeros::<f32>(input.len());
    for modulation_row in 0..MODULATION_ROWS {
        k::dit_final_ada_ln(
            s,
            d_input.as_slice(),
            d_weight.as_slice(),
            d_modulation.as_slice(),
            modulation_row as u32,
            d_final.as_mut_slice(),
            rows,
            width,
            slots,
            0,
            1,
            1.0e-5,
            MODULATION_ROWS,
        )
        .unwrap();
        let final_output = device.read(&d_final);
        for (index, &value) in got.iter().enumerate() {
            if row_map[index / WIDTH] as usize == modulation_row {
                failures.check(final_output[index] == to_float(value), || {
                    format!("final AdaLN [{index}] = {}", final_output[index])
                });
            }
        }
    }
    k::dit_gate(
        s,
        d_input.as_slice(),
        d_branch.as_slice(),
        d_modulation.as_slice(),
        d_row_map.view(),
        d_output.as_mut_slice(),
        rows,
        width,
        slots,
        2,
        MODULATION_ROWS,
    )
    .unwrap();
    let got = device.read_bf16(&d_output);
    for (index, &value) in got.iter().enumerate() {
        let expected = to_float(input[index]) + 0.125;
        failures.check((to_float(value) - expected).abs() < 0.015, || {
            format!("gate [{index}] = {}, expected {expected}", to_float(value))
        });
    }
    // Upstream runs the gate and the gate with RMS factors in place; the
    // launchers write a separate output, which must equal the gate's.
    let mut d_gated = device.zeros::<Bf16>(input.len());
    k::dit_gate_rms_inverse(
        s,
        d_input.as_slice(),
        d_branch.as_slice(),
        d_modulation.as_slice(),
        d_row_map.view(),
        d_gated.as_mut_slice(),
        d_inverse.as_mut_slice(),
        rows,
        width,
        slots,
        2,
        1.0e-5,
        MODULATION_ROWS,
    )
    .unwrap();
    failures.check(device.read_bf16(&d_gated) == got, || "gate with RMS factors differs".into());
    let inverse = device.read(&d_inverse);
    for row in 0..ROWS {
        let mut square = 0.0f64;
        for column in 0..WIDTH {
            let value = f64::from(to_float(got[row * WIDTH + column]));
            square += value * value;
        }
        let expected = 1.0 / (square / WIDTH as f64 + 1.0e-5).sqrt();
        failures.check((f64::from(inverse[row]) - expected).abs() < 1.0e-6, || {
            format!("gate inverse [{row}] = {}, expected {expected}", inverse[row])
        });
    }

    const SWI_ROWS: usize = 2;
    const SWI_WIDTH: usize = 8;
    let mut fused = vec![0u16; SWI_ROWS * SWI_WIDTH * 2];
    for row in 0..SWI_ROWS {
        for column in 0..SWI_WIDTH {
            fused[(row * 2) * SWI_WIDTH + column] =
                to_bf16(((row * SWI_WIDTH + column) as f32 - 6.0) / 4.0);
            fused[(row * 2 + 1) * SWI_WIDTH + column] = to_bf16((column as f32 - 3.0) / 5.0);
        }
    }
    let d_fused = device.bf16(&fused);
    let mut d_swiglu = device.zeros::<Bf16>(SWI_ROWS * SWI_WIDTH);
    k::dit_swiglu(
        s,
        d_fused.as_slice(),
        d_swiglu.as_mut_slice(),
        SWI_ROWS as u32,
        SWI_WIDTH as u32,
    )
    .unwrap();
    let got = device.read_bf16(&d_swiglu);
    for row in 0..SWI_ROWS {
        for column in 0..SWI_WIDTH {
            let gate = to_float(fused[(row * 2) * SWI_WIDTH + column]);
            let up = to_float(fused[(row * 2 + 1) * SWI_WIDTH + column]);
            let expected = gate / (1.0 + (-gate).exp()) * up;
            let have = to_float(got[row * SWI_WIDTH + column]);
            failures.check((have - expected).abs() < 0.02, || {
                format!("SwiGLU [{row}][{column}] = {have}, expected {expected}")
            });
        }
    }
    failures.finish();
}

/// `CheckPatchAndFinalProjection`.
#[test]
fn patch_and_final_projection() {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 2;
    const PATCH_WIDTH: usize = 3;
    const HIDDEN_WIDTH: usize = 5;
    let patch = [1.0f32, -2.0, 0.5, 0.25, 3.0, -1.0];
    let patch_weight: Vec<f32> =
        (0..HIDDEN_WIDTH * PATCH_WIDTH).map(|index| (index as f32 - 5.0) / 11.0).collect();
    let patch_bias = [0.1f32, -0.2, 0.3, -0.4, 0.5];
    let d_patch = device.buffer(&patch);
    let d_patch_weight = device.buffer(&patch_weight);
    let d_patch_bias = device.buffer(&patch_bias);
    let mut d_hidden = device.zeros::<Bf16>(ROWS * HIDDEN_WIDTH);
    k::dit_patch_projection(
        s,
        d_patch.as_slice(),
        d_patch_weight.as_slice(),
        d_patch_bias.as_slice(),
        d_hidden.as_mut_slice(),
        ROWS as u32,
        PATCH_WIDTH as u32,
        HIDDEN_WIDTH as u32,
    )
    .unwrap();
    let hidden = device.read_bf16(&d_hidden);
    for row in 0..ROWS {
        for column in 0..HIDDEN_WIDTH {
            let mut expected = patch_bias[column];
            for index in 0..PATCH_WIDTH {
                expected = patch[row * PATCH_WIDTH + index]
                    .mul_add(patch_weight[column * PATCH_WIDTH + index], expected);
            }
            let have = to_float(hidden[row * HIDDEN_WIDTH + column]);
            failures.check((have - expected).abs() < 0.02, || {
                format!("patch [{row}][{column}] = {have}, expected {expected}")
            });
        }
    }

    const OUTPUT_WIDTH: usize = 3;
    let final_weight: Vec<f32> =
        (0..OUTPUT_WIDTH * HIDDEN_WIDTH).map(|index| (7.0 - index as f32) / 13.0).collect();
    let final_bias = [-0.25f32, 0.5, 0.125];
    let d_final_weight = device.buffer(&final_weight);
    let d_final_bias = device.buffer(&final_bias);
    let mut d_output = device.zeros::<f32>(ROWS * OUTPUT_WIDTH);
    k::dit_final_projection(
        s,
        d_hidden.as_slice(),
        d_final_weight.as_slice(),
        d_final_bias.as_slice(),
        d_output.as_mut_slice(),
        ROWS as u32,
        HIDDEN_WIDTH as u32,
        OUTPUT_WIDTH as u32,
    )
    .unwrap();
    let output = device.read(&d_output);
    for row in 0..ROWS {
        for column in 0..OUTPUT_WIDTH {
            let mut expected = final_bias[column];
            for index in 0..HIDDEN_WIDTH {
                expected = to_float(hidden[row * HIDDEN_WIDTH + index])
                    .mul_add(final_weight[column * HIDDEN_WIDTH + index], expected);
            }
            let have = output[row * OUTPUT_WIDTH + column];
            failures.check((have - expected).abs() < 1.0e-5, || {
                format!("final [{row}][{column}] = {have}, expected {expected}")
            });
        }
    }
    failures.finish();
}

/// `CheckGroupedQkvAndAttention`.
#[test]
fn grouped_qkv_and_attention() {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 3;
    const HEADS: usize = 2;
    const DIMENSION: usize = 4;
    const ROPE_HALF: usize = 2;
    const INNER: usize = HEADS * DIMENSION;
    let qkv: Vec<u16> =
        (0..ROWS * INNER * 3).map(|index| to_bf16(((index % 17) as f32 - 8.0) / 9.0)).collect();
    let norm = vec![to_bf16(1.0); DIMENSION];
    let mut cosine = vec![to_bf16(1.0); ROWS * ROPE_HALF];
    let mut sine = vec![to_bf16(0.0); ROWS * ROPE_HALF];
    cosine[ROPE_HALF] = to_bf16(0.5f32.cos());
    sine[ROPE_HALF] = to_bf16(0.5f32.sin());
    let d_qkv = device.bf16(&qkv);
    let d_norm = device.bf16(&norm);
    let d_cosine = device.bf16(&cosine);
    let d_sine = device.bf16(&sine);
    let mut d_query = device.zeros::<Bf16>(ROWS * INNER);
    let mut d_key = device.zeros::<Bf16>(ROWS * INNER);
    let mut d_value = device.zeros::<Bf16>(ROWS * INNER);
    let mut d_attention = device.zeros::<Bf16>(ROWS * INNER);
    k::dit_grouped_qkv_norm_rope(
        s,
        d_qkv.as_slice(),
        d_norm.as_slice(),
        d_norm.as_slice(),
        d_cosine.as_slice(),
        d_sine.as_slice(),
        d_query.as_mut_slice(),
        d_key.as_mut_slice(),
        d_value.as_mut_slice(),
        ROWS as u32,
        HEADS as u32,
        DIMENSION as u32,
        ROPE_HALF as u32,
        1.0e-5,
        false,
    )
    .unwrap();
    let value = device.read_bf16(&d_value);
    for row in 0..ROWS {
        for head in 0..HEADS {
            let grouped = row * INNER * 3 + head * DIMENSION * 3;
            let flat = (row * HEADS + head) * DIMENSION;
            for dimension in 0..DIMENSION {
                failures.check(
                    value[flat + dimension] == qkv[grouped + DIMENSION * 2 + dimension],
                    || format!("value [{row}][{head}][{dimension}]"),
                );
            }
        }
    }
    k::dit_full_attention(
        s,
        d_query.as_slice(),
        d_key.as_slice(),
        d_value.as_slice(),
        d_attention.as_mut_slice(),
        ROWS as u32,
        HEADS as u32,
        DIMENSION as u32,
        1.0 / (DIMENSION as f32).sqrt(),
        true,
    )
    .unwrap();
    for (index, element) in device.read_bf16(&d_attention).into_iter().enumerate() {
        failures.check(to_float(element).is_finite(), || format!("attention [{index}]"));
    }
    failures.finish();
}

/// `CheckFusedQkvNormRope`.
#[test]
fn fused_qkv_norm_rope() {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 17;
    const HEADS: usize = 3;
    const DIM: usize = 128;
    const HALF: usize = 48;
    const ELEMENTS: usize = ROWS * HEADS * DIM;
    let qkv: Vec<u16> = (0..ELEMENTS * 3).map(|i| to_bf16((i as f32 * 0.017).sin())).collect();
    let qw: Vec<u16> = (0..DIM).map(|i| to_bf16(0.7 + (i % 13) as f32 * 0.031)).collect();
    let kw: Vec<u16> = (0..DIM).map(|i| to_bf16(1.2 - (i % 17) as f32 * 0.029)).collect();
    let cosine: Vec<u16> = (0..ROWS * HALF).map(|i| to_bf16((i as f32 * 0.013).cos())).collect();
    let sine: Vec<u16> = (0..ROWS * HALF).map(|i| to_bf16((i as f32 * 0.013).sin())).collect();
    let dqkv = device.bf16(&qkv);
    let dqw = device.bf16(&qw);
    let dkw = device.bf16(&kw);
    let dc = device.bf16(&cosine);
    let ds = device.bf16(&sine);
    let mut dq = device.zeros::<Bf16>(ELEMENTS);
    let mut dk = device.zeros::<Bf16>(ELEMENTS);
    let mut dv = device.zeros::<Bf16>(ELEMENTS);
    let (mut row_query, mut row_key, mut row_value) = (Vec::new(), Vec::new(), Vec::new());
    for head_major in [false, true] {
        k::dit_grouped_qkv_norm_rope(
            s,
            dqkv.as_slice(),
            dqw.as_slice(),
            dkw.as_slice(),
            dc.as_slice(),
            ds.as_slice(),
            dq.as_mut_slice(),
            dk.as_mut_slice(),
            dv.as_mut_slice(),
            ROWS as u32,
            HEADS as u32,
            DIM as u32,
            HALF as u32,
            1.0e-5,
            head_major,
        )
        .unwrap();
        let query = device.read_bf16(&dq);
        let key = device.read_bf16(&dk);
        let value = device.read_bf16(&dv);
        let (mut error_squared, mut norm_squared) = (0.0f64, 0.0f64);
        for r in 0..ROWS {
            for h in 0..HEADS {
                let base = (r * HEADS + h) * DIM * 3;
                let out = (if head_major { h * ROWS + r } else { r * HEADS + h }) * DIM;
                for plane in 0..2 {
                    let weight = if plane == 0 { &qw } else { &kw };
                    let actual = if plane == 0 { &query } else { &key };
                    let mut square_sum = 0.0f64;
                    for d in 0..DIM {
                        let x = f64::from(to_float(qkv[base + plane * DIM + d]));
                        square_sum += x * x;
                    }
                    let inverse = 1.0 / (square_sum / DIM as f64 + 1.0e-5).sqrt();
                    let normalized = |d: usize| {
                        f64::from(to_float(qkv[base + plane * DIM + d]))
                            * inverse
                            * f64::from(to_float(weight[d]))
                    };
                    for d in 0..DIM {
                        let mut expected = normalized(d);
                        if d < HALF * 2 {
                            let rotary = r * HALF + d % HALF;
                            let c = f64::from(to_float(cosine[rotary]));
                            let sn = f64::from(to_float(sine[rotary]));
                            expected = if d < HALF {
                                expected * c - normalized(d + HALF) * sn
                            } else {
                                expected * c + normalized(d - HALF) * sn
                            };
                        }
                        let have = to_float(actual[out + d]);
                        failures.check(have.is_finite(), || format!("plane {plane} [{out}+{d}]"));
                        let delta = f64::from(have) - expected;
                        error_squared += delta * delta;
                        norm_squared += expected * expected;
                    }
                }
                for d in 0..DIM {
                    failures.check(value[out + d] == qkv[base + 2 * DIM + d], || {
                        format!("value [{r}][{h}][{d}]")
                    });
                    if head_major {
                        let row_out = (r * HEADS + h) * DIM + d;
                        failures.check(
                            query[out + d] == row_query[row_out]
                                && key[out + d] == row_key[row_out]
                                && value[out + d] == row_value[row_out],
                            || format!("head-major [{r}][{h}][{d}] differs from row-major"),
                        );
                    }
                }
            }
        }
        let relative = (error_squared / norm_squared).sqrt();
        failures.check(relative < 0.004, || format!("relative error {relative}"));
        if !head_major {
            (row_query, row_key, row_value) = (query, key, value);
        }
    }
    failures.finish();
}

/// `CheckNativeQkv`: the fused native QKV kernel against the grouped
/// norm/RoPE kernel on exactly soluble sparse dots.
#[test]
fn native_qkv() {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 129;
    const PADDED: usize = 160;
    const GUARD: usize = 16;
    let (heads, dim) = (ATTENTION_HEADS, HEAD_DIMENSION);
    let (m, kk) = (heads * dim * 3, HIDDEN_SIZE);
    let elements = ROWS * heads * dim;
    let packed_elements = PADDED * heads * dim;
    let mut weights = vec![0u16; m * kk];
    let input: Vec<u16> =
        (0..ROWS * kk).map(|i| to_bf16((((i * 17) % 193) as f32 - 96.0) / 32.0)).collect();
    let mut raw = vec![0u16; ROWS * m];
    // Independent, exactly soluble dots exercise every interleaved Q/K/V
    // head, both sides of every 256-channel tile, and the partial token tile.
    for r in 0..m {
        let first = (r * 37) % kk;
        let second = (first + kk / 2) % kk;
        weights[r * kk + first] = to_bf16(0.5);
        weights[r * kk + second] = to_bf16(-0.25);
        for t in 0..ROWS {
            raw[t * m + r] = to_bf16(
                to_float(input[t * kk + first]) * 0.5 - to_float(input[t * kk + second]) * 0.25,
            );
        }
    }
    let qw: Vec<u16> = (0..dim).map(|d| to_bf16((3 + d % 7) as f32 / 8.0)).collect();
    let kw: Vec<u16> = (0..dim).map(|d| to_bf16((5 + d % 11) as f32 / 8.0)).collect();
    let cosine: Vec<u16> = (0..ROWS * 48).map(|i| to_bf16((i as f32 * 0.013).cos())).collect();
    let sine: Vec<u16> = (0..ROWS * 48).map(|i| to_bf16((i as f32 * 0.013).sin())).collect();
    let dw = device.bf16(&weights);
    let mut pw = device.zeros::<Bf16>(weights.len());
    let dx = device.bf16(&input);
    let mut px = device.zeros::<Bf16>(input.len());
    let dr = device.bf16(&raw);
    let dqw = device.bf16(&qw);
    let dkw = device.bf16(&kw);
    let dc = device.bf16(&cosine);
    let ds = device.bf16(&sine);
    let mut dq = device.bf16(&vec![SENTINEL; elements + GUARD]);
    let mut dk = device.bf16(&vec![SENTINEL; elements + GUARD]);
    let mut dv = device.bf16(&vec![SENTINEL; packed_elements + GUARD]);
    let mut rq = device.zeros::<Bf16>(elements);
    let mut rk = device.zeros::<Bf16>(elements);
    let mut rv = device.zeros::<Bf16>(elements);
    k::dit_pack_dense(s, dw.as_slice(), pw.as_mut_slice(), m as u32, kk as u32).unwrap();
    k::dit_pack_dense(s, dx.as_slice(), px.as_mut_slice(), ROWS as u32, kk as u32).unwrap();
    k::dit_qkv(
        s,
        pw.as_slice(),
        px.as_slice(),
        dqw.as_slice(),
        dkw.as_slice(),
        dc.as_slice(),
        ds.as_slice(),
        dq.as_mut_slice(),
        dk.as_mut_slice(),
        dv.as_mut_slice(),
        ROWS as u32,
    )
    .unwrap();
    k::dit_grouped_qkv_norm_rope(
        s,
        dr.as_slice(),
        dqw.as_slice(),
        dkw.as_slice(),
        dc.as_slice(),
        ds.as_slice(),
        rq.as_mut_slice(),
        rk.as_mut_slice(),
        rv.as_mut_slice(),
        ROWS as u32,
        heads as u32,
        dim as u32,
        48,
        NORM_EPSILON,
        true,
    )
    .unwrap();
    let query = device.read_bf16(&dq);
    let key = device.read_bf16(&dk);
    let value = device.read_bf16(&dv);
    let expected_q = device.read_bf16(&rq);
    let expected_k = device.read_bf16(&rk);
    let expected_v = device.read_bf16(&rv);
    // Upstream's bound: exact cancellation of the sparse CPU dots may leave
    // an FP32 residual that selects an adjacent BF16 after RoPE.
    let matches = |actual: u16, expected: u16, cancellation_bound: f32, normalized: bool| {
        if actual == expected {
            return true;
        }
        if to_float(expected) == 0.0 {
            return to_float(actual).abs() <= cancellation_bound;
        }
        normalized
            && to_float(actual).is_finite()
            && (i32::from(actual) - i32::from(expected)).abs() <= 1
    };
    for i in 0..elements {
        failures.check(
            matches(query[i], expected_q[i], 1.0e-6, true)
                && matches(key[i], expected_k[i], 1.0e-6, true),
            || {
                format!(
                    "QKV norm/RoPE index={i} query={} expected={} key={} expected={}",
                    to_float(query[i]),
                    to_float(expected_q[i]),
                    to_float(key[i]),
                    to_float(expected_k[i])
                )
            },
        );
    }
    for h in 0..heads {
        for d in 0..dim {
            for t in 0..PADDED {
                let got = value[(h * dim + d) * PADDED + t];
                let expected = if t < ROWS { expected_v[(h * ROWS + t) * dim + d] } else { 0 };
                let bound = if t < ROWS { 1.0e-7 } else { 0.0 };
                failures.check(matches(got, expected, bound, false), || {
                    format!("QKV value head={h} channel={d} row={t}")
                });
            }
        }
    }
    for i in 0..GUARD {
        failures.check(
            query[elements + i] == SENTINEL
                && key[elements + i] == SENTINEL
                && value[packed_elements + i] == SENTINEL,
            || format!("guard [{i}] overwritten"),
        );
    }
    failures.truncate();
    failures.finish();
}

impl Failures {
    /// Keeps the first few messages of a long run of failures.
    fn truncate(&mut self) {
        let count = self.0.len();
        if count > 20 {
            self.0.truncate(20);
            self.0.push(format!("... {} more", count - 20));
        }
    }
}

/// `CheckNativeHiddenProjection`: two nonzero coefficients per output give
/// an exact result across every output tile and K group, including the
/// partial 129-row tile.
fn native_hidden_projection(attention: bool) {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 129;
    const GUARD: usize = 16;
    let m = HIDDEN_SIZE;
    let kk = if attention { ATTENTION_WIDTH } else { FEED_FORWARD_SIZE };
    let input: Vec<u16> =
        (0..ROWS * kk).map(|i| to_bf16((((i * 17) % 193) as f32 - 96.0) / 64.0)).collect();
    let mut weights = vec![0u16; m * kk];
    for r in 0..m {
        weights[r * kk + (r * 37) % kk] = to_bf16(0.5);
        weights[r * kk + ((r * 37) % kk + kk / 2) % kk] = to_bf16(-0.25);
    }
    let dw = device.bf16(&weights);
    let mut packed_weight = device.zeros::<Bf16>(weights.len());
    let dx = device.bf16(&input);
    let mut packed_input = device.zeros::<Bf16>(input.len());
    let mut dy = device.bf16(&vec![SENTINEL; ROWS * m + GUARD]);
    k::dit_pack_dense(s, dw.as_slice(), packed_weight.as_mut_slice(), m as u32, kk as u32).unwrap();
    k::dit_pack_dense(s, dx.as_slice(), packed_input.as_mut_slice(), ROWS as u32, kk as u32)
        .unwrap();
    if attention {
        k::dit_attention_output(
            s,
            packed_weight.as_slice(),
            packed_input.as_slice(),
            dy.as_mut_slice(),
            ROWS as u32,
        )
    } else {
        k::dit_ffn_down(
            s,
            packed_weight.as_slice(),
            packed_input.as_slice(),
            dy.as_mut_slice(),
            ROWS as u32,
        )
    }
    .unwrap();
    let result = device.read_bf16(&dy);
    for t in 0..ROWS {
        for r in 0..m {
            let first = (r * 37) % kk;
            let second = (first + kk / 2) % kk;
            let expected =
                to_float(input[t * kk + first]) * 0.5 - to_float(input[t * kk + second]) * 0.25;
            failures.check(result[t * m + r] == to_bf16(expected), || {
                format!(
                    "projection [{t}][{r}] = {}, expected {expected}",
                    to_float(result[t * m + r])
                )
            });
        }
    }
    for (i, &value) in result.iter().enumerate().skip(ROWS * m) {
        failures.check(value == SENTINEL, || format!("guard [{i}] overwritten"));
    }
    failures.truncate();
    failures.finish();
}

#[test]
fn native_attention_output_projection() {
    native_hidden_projection(true);
}

#[test]
fn native_ffn_down_projection() {
    native_hidden_projection(false);
}

/// `CheckPackedAdaLn`, with the unpacked diagnostic readback.
fn packed_ada_ln(attention: bool) {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 129;
    const GUARD: usize = 16;
    let width = HIDDEN_SIZE;
    let input: Vec<u16> =
        (0..ROWS * width).map(|i| to_bf16(((i % 193) as f32 - 96.0) / 32.0)).collect();
    let weight: Vec<u16> = (0..width).map(|i| to_bf16((3 + i % 7) as f32 / 8.0)).collect();
    let modulation: Vec<u16> = (0..3 * MODULATION_SLOTS * width)
        .map(|i| to_bf16(((i % 23) as f32 - 11.0) / 32.0))
        .collect();
    let row_map: Vec<u32> = (0..ROWS).map(|i| ((i * 13) % 3) as u32).collect();
    let inverse: Vec<f32> = (0..ROWS).map(|i| (1 + i % 3) as f32 / 4.0).collect();
    let mut dx = device.bf16(&input);
    let dw = device.bf16(&weight);
    let dm = device.bf16(&modulation);
    let dr = device.indices(&row_map, 3);
    let di = device.buffer(&inverse);
    let mut dy = device.bf16(&vec![SENTINEL; input.len() + GUARD]);
    if attention {
        k::dit_packed_attention_ada_ln(
            s,
            dx.as_slice(),
            dw.as_slice(),
            dm.as_slice(),
            dr.view(),
            di.as_slice(),
            dy.as_mut_slice(),
            ROWS as u32,
            3,
        )
    } else {
        k::dit_packed_mlp_ada_ln(
            s,
            dx.as_slice(),
            dw.as_slice(),
            dm.as_slice(),
            dr.view(),
            di.as_slice(),
            dy.as_mut_slice(),
            ROWS as u32,
            3,
        )
    }
    .unwrap();
    let result = device.read_bf16(&dy);
    let (shift_slot, scale_slot) = if attention { (0, 1) } else { (3, 4) };
    for t in 0..ROWS {
        for c in 0..width {
            let base = row_map[t] as usize * MODULATION_SLOTS * width;
            let norm = f64::from(to_float(input[t * width + c]))
                * f64::from(inverse[t])
                * f64::from(to_float(weight[c]));
            let expected = norm
                * (1.0 + f64::from(to_float(modulation[base + scale_slot * width + c])))
                + f64::from(to_float(modulation[base + shift_slot * width + c]));
            let index = (c / 16 * ROWS + t) * 16 + c % 16;
            failures.check(result[index] == to_bf16(expected as f32), || {
                format!(
                    "packed AdaLN [{t}][{c}] = {}, expected {expected}",
                    to_float(result[index])
                )
            });
        }
    }
    for (i, &value) in result.iter().enumerate().skip(input.len()) {
        failures.check(value == SENTINEL, || format!("guard [{i}] overwritten"));
    }
    // Diagnostic readback must restore the public row-major tensor layout.
    k::dit_unpack_dense(
        s,
        dy.as_slice().range(0..input.len()),
        dx.as_mut_slice(),
        ROWS as u32,
        width as u32,
    )
    .unwrap();
    let unpacked = device.read_bf16(&dx);
    for t in 0..ROWS {
        for c in 0..width {
            let packed = result[(c / 16 * ROWS + t) * 16 + c % 16];
            failures.check(unpacked[t * width + c] == packed, || format!("unpack [{t}][{c}]"));
        }
    }
    failures.truncate();
    failures.finish();
}

#[test]
fn packed_attention_ada_ln() {
    packed_ada_ln(true);
}

#[test]
fn packed_mlp_ada_ln() {
    packed_ada_ln(false);
}

/// `CheckNativeFfnUp`: the packed gate/up projection with the lookup SwiGLU
/// against `LaunchSwiGlu` of the exact products, bit for bit.
#[test]
fn native_ffn_up() {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const ROWS: usize = 129;
    const GUARD: usize = 16;
    let (m, kk) = (FEED_FORWARD_SIZE, HIDDEN_SIZE);
    let input: Vec<u16> =
        (0..ROWS * kk).map(|i| to_bf16((((i * 17) % 193) as f32 - 96.0) / 32.0)).collect();
    let mut weights = vec![0u16; m * kk * 2];
    for r in 0..m {
        weights[r * kk + (r * 37) % kk] = to_bf16(0.5);
        weights[(r + m) * kk + ((r * 37) % kk + kk / 2) % kk] = to_bf16(-0.25);
    }
    let mut expected_fused = vec![0u16; ROWS * m * 2];
    for t in 0..ROWS {
        for r in 0..m {
            let first = (r * 37) % kk;
            let second = (first + kk / 2) % kk;
            expected_fused[t * m * 2 + r] =
                to_bf16(to_float(input[t * kk + first]).mul_add(0.5, 0.0));
            expected_fused[t * m * 2 + m + r] =
                to_bf16(to_float(input[t * kk + second]).mul_add(-0.25, 0.0));
        }
    }
    let dw = device.bf16(&weights);
    let mut packed_weight = device.zeros::<Bf16>(weights.len());
    let dx = device.bf16(&input);
    let mut packed_input = device.zeros::<Bf16>(input.len());
    let mut dy = device.bf16(&vec![SENTINEL; ROWS * m + GUARD]);
    let d_expected_fused = device.bf16(&expected_fused);
    let mut d_expected = device.zeros::<Bf16>(ROWS * m);
    let mut lookup = device.zeros::<f32>(65_536);
    k::dit_bf16_silu_lookup(s, lookup.as_mut_slice()).unwrap();
    k::dit_pack_ffn_up_weights(s, dw.as_slice(), packed_weight.as_mut_slice()).unwrap();
    k::dit_pack_dense(s, dx.as_slice(), packed_input.as_mut_slice(), ROWS as u32, kk as u32)
        .unwrap();
    k::dit_ffn_up(
        s,
        packed_weight.as_slice(),
        packed_input.as_slice(),
        dy.as_mut_slice(),
        lookup.as_slice(),
        ROWS as u32,
    )
    .unwrap();
    k::dit_swiglu(s, d_expected_fused.as_slice(), d_expected.as_mut_slice(), ROWS as u32, m as u32)
        .unwrap();
    let result = device.read_bf16(&dy);
    let expected = device.read_bf16(&d_expected);
    for t in 0..ROWS {
        for r in 0..m {
            let actual = result[(r / 16 * ROWS + t) * 16 + r % 16];
            failures.check(actual == expected[t * m + r], || {
                format!(
                    "FFN up mismatch row={t} channel={r} actual_bits={actual} expected_bits={}",
                    expected[t * m + r]
                )
            });
        }
    }
    for (i, &value) in result.iter().enumerate().skip(ROWS * m) {
        failures.check(value == SENTINEL, || format!("guard [{i}] overwritten"));
    }
    failures.truncate();
    failures.finish();
}

/// `CheckNativeAttention`: the WMMA kernel (or, with `packed_output`, the
/// projection kernel on packed values) against an FP64 softmax for the
/// first, middle and last query of each head, twice with equal bytes.
fn native_attention(rows: usize, query_scale: f32, packed_output: bool) {
    let device = Device::new();
    let s = &device.stream;
    let mut failures = Failures::default();
    const HEADS: usize = 3;
    const DIMENSION: usize = 128;
    const GUARD: usize = 16;
    let elements = rows * HEADS * DIMENSION;
    let random = |x: u32| {
        let mut x = x;
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        ((x % 20_001) as i32 - 10_000) as f32 * 0.0001
    };
    let query: Vec<u16> =
        (0..elements).map(|i| to_bf16(random((i * 3) as u32) * query_scale)).collect();
    let key: Vec<u16> =
        (0..elements).map(|i| to_bf16(random((i * 3 + 1) as u32) * query_scale)).collect();
    let value: Vec<u16> = (0..elements).map(|i| to_bf16(random((i * 3 + 2) as u32))).collect();
    let stride = rows.div_ceil(32) * 32;
    let packed_elements = stride * HEADS * DIMENSION;
    let mut packed_host = vec![SENTINEL; packed_elements + GUARD];
    if packed_output {
        for h in 0..HEADS {
            for d in 0..DIMENSION {
                for t in 0..stride {
                    packed_host[(h * DIMENSION + d) * stride + t] =
                        if t < rows { value[(h * rows + t) * DIMENSION + d] } else { 0 };
                }
            }
        }
    }
    let mut packed = device.bf16(&packed_host);
    let dq = device.bf16(&query);
    let dk = device.bf16(&key);
    let dv = device.bf16(&value);
    let mut output = device.bf16(&vec![SENTINEL; elements + GUARD]);
    let run = |packed: &mut DeviceBuffer<Bf16>, output: &mut DeviceBuffer<Bf16>| {
        if packed_output {
            k::dit_projection_attention(
                s,
                dq.as_slice(),
                dk.as_slice(),
                packed.as_slice(),
                output.as_mut_slice(),
                rows as u32,
                HEADS as u32,
            )
        } else {
            k::dit_wmma_attention(
                s,
                dq.as_slice(),
                dk.as_slice(),
                dv.as_slice(),
                output.as_mut_slice(),
                packed.as_mut_slice(),
                rows as u32,
                HEADS as u32,
            )
        }
        .unwrap();
        s.synchronize().unwrap();
    };
    run(&mut packed, &mut output);
    let actual = device.read_bf16(&output);
    let packed_after = device.read_bf16(&packed);
    for (i, &bits) in packed_after.iter().enumerate().skip(packed_elements) {
        failures.check(bits == SENTINEL, || format!("packed guard [{i}] overwritten"));
    }
    if let Some(index) = actual[..elements].iter().position(|&bits| !to_float(bits).is_finite()) {
        failures.check(false, || format!("attention [{index}] not finite"));
        failures.finish();
        return;
    }
    for (i, &bits) in actual.iter().enumerate().skip(elements) {
        failures.check(bits == SENTINEL, || format!("output guard [{i}] overwritten"));
    }
    run(&mut packed, &mut output);
    failures.check(device.read_bf16(&output) == actual, || "replay differs".into());

    // Independent dense FP64 softmax/PV, including the final key and query
    // tails.
    let (mut error_squared, mut norm_squared, mut max_error, mut max_reference) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for head in 0..HEADS {
        for row in [0, rows / 2, rows - 1] {
            let mut probabilities = vec![0.0f64; rows];
            let mut maximum = f64::NEG_INFINITY;
            for (k_row, probability) in probabilities.iter_mut().enumerate() {
                let mut dot = 0.0f64;
                for d in 0..DIMENSION {
                    dot += f64::from(to_float(query[(head * rows + row) * DIMENSION + d]))
                        * f64::from(to_float(key[(head * rows + k_row) * DIMENSION + d]));
                }
                *probability = dot / (DIMENSION as f64).sqrt();
                maximum = maximum.max(*probability);
            }
            let mut denominator = 0.0f64;
            for probability in &mut probabilities {
                *probability = (*probability - maximum).exp();
                denominator += *probability;
            }
            for d in 0..DIMENSION {
                let mut reference = 0.0f64;
                for (k_row, probability) in probabilities.iter().enumerate() {
                    reference += probability / denominator
                        * f64::from(to_float(value[(head * rows + k_row) * DIMENSION + d]));
                }
                let index = if packed_output {
                    ((head * DIMENSION + d) / 16 * rows + row) * 16 + d % 16
                } else {
                    (row * HEADS + head) * DIMENSION + d
                };
                let delta = f64::from(to_float(actual[index])) - reference;
                error_squared += delta * delta;
                norm_squared += reference * reference;
                max_error = max_error.max(delta.abs());
                max_reference = max_reference.max(reference.abs());
            }
        }
    }
    let relative_l2 = (error_squared / norm_squared).sqrt();
    let relative_max = max_error / max_reference;
    println!(
        "H3 native attention FP64 teacher rows={rows} scale={query_scale} \
         packed={packed_output} relative_l2={relative_l2} relative_max={relative_max}"
    );
    failures.check(relative_l2 < 0.004, || format!("rows {rows}: relative L2 {relative_l2}"));
    failures.check(relative_max < 0.01, || format!("rows {rows}: relative max {relative_max}"));
    failures.finish();
}

#[test]
fn native_attention_rows() {
    for rows in [1, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 528, 4096, 4097] {
        native_attention(rows, 1.7, false);
    }
}

#[test]
fn native_attention_scales() {
    native_attention(33, 0.0, false);
    native_attention(65, 6.0, false);
}

#[test]
fn native_attention_packed_output() {
    native_attention(129, 1.7, true);
    native_attention(4097, 1.7, true);
}
