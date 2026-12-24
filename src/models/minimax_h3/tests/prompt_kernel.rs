//! The prompt encoder's kernels on analytic inputs, without weights: Gufo's
//! `tests/models/minimax_h3_prompt_encoder_hip_test.hip --analytic` (the
//! residual add, SwiGLU, row RMSNorm, per-head RMSNorm with RoPE and causal
//! grouped-query attention against host references within Gufo's
//! tolerances), plus the registered host pages the encoder leaves behind
//! (none).
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu --test prompt_kernel

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::sync::Mutex;

use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, Stream};
use gufo_minimax_h3::prompt_encoder::live_registered_host_bytes;
use gufo_minimax_h3_kernels as k;

/// One device test at a time in this binary.
static SERIAL: Mutex<()> = Mutex::new(());

/// `ToBf16`: round to nearest even.
fn to_bf16(value: f32) -> Bf16 {
    let bits = value.to_bits();
    Bf16((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16)
}

fn to_float(value: Bf16) -> f32 {
    f32::from_bits(u32::from(value.0) << 16)
}

fn device<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload_blocking(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download<T: DeviceCopy + Default + Clone>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut host = vec![T::default(); buffer.len()];
    stream.download_blocking(buffer.as_slice(), &mut host).unwrap();
    host
}

/// `CheckClose`.
fn check_close(what: &str, got: &[Bf16], expected: &[f32], tolerance: f32) {
    assert_eq!(got.len(), expected.len(), "{what}: length");
    for (index, (&got, &want)) in got.iter().zip(expected).enumerate() {
        let value = to_float(got);
        assert!(
            (value - want).abs() <= tolerance,
            "{what}[{index}]: {value} differs from {want} by more than {tolerance}"
        );
    }
}

/// The gfx1151 stream; another device or none fails the test (Gufo's SKIP
/// is not a pass here).
fn gfx1151_stream() -> Stream {
    let properties = gufo_hip::device_properties(0).unwrap_or_else(|error| {
        panic!("gfx1151 is unavailable: HIP device 0: {error}; --features gpu needs a gfx1151")
    });
    assert!(
        properties.arch_name.starts_with("gfx1151"),
        "gfx1151 is unavailable: HIP device 0 is {}; --features gpu needs a gfx1151",
        properties.arch_name
    );
    Stream::new().unwrap()
}

#[test]
fn elementwise_kernels_add_and_gate() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = gfx1151_stream();
    let left = [1.0, -2.0, 0.5, 9.0].map(to_bf16);
    let right = [2.0, 0.25, -0.5, -4.0].map(to_bf16);
    let d_left = device(&stream, &left);
    let d_right = device(&stream, &right);
    let mut d_output = stream.alloc::<Bf16>(left.len()).unwrap();
    k::prompt_add(&stream, d_left.as_slice(), d_right.as_slice(), d_output.as_mut_slice(), 4)
        .unwrap();
    check_close("add", &download(&stream, &d_output), &[3.0, -1.75, 0.0, 5.0], 0.01);

    let gate = [-1.0, 0.0, 2.0].map(to_bf16);
    let up = [3.0, 4.0, -0.5].map(to_bf16);
    let d_gate = device(&stream, &gate);
    let d_up = device(&stream, &up);
    let mut d_output = stream.alloc::<Bf16>(gate.len()).unwrap();
    k::prompt_swiglu(&stream, d_gate.as_slice(), d_up.as_slice(), d_output.as_mut_slice(), 3)
        .unwrap();
    let expected = [-1.0 / (1.0 + 1.0f32.exp()) * 3.0, 0.0, 2.0 / (1.0 + (-2.0f32).exp()) * -0.5];
    check_close("swiglu", &download(&stream, &d_output), &expected, 0.015);

    // The in-place forms Gufo's layer uses.
    let mut d_values = device(&stream, &left);
    k::prompt_add_in_place(&stream, d_right.as_slice(), d_values.as_mut_slice(), 4).unwrap();
    check_close("add in place", &download(&stream, &d_values), &[3.0, -1.75, 0.0, 5.0], 0.01);
    let mut d_values = device(&stream, &gate);
    k::prompt_swiglu_in_place(&stream, d_up.as_slice(), d_values.as_mut_slice(), 3).unwrap();
    check_close("swiglu in place", &download(&stream, &d_values), &expected, 0.015);
}

#[test]
fn row_rms_norm_matches_the_host() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = gfx1151_stream();
    const ROWS: usize = 2;
    const WIDTH: usize = 4;
    let input = [1.0, 2.0, 3.0, 4.0, -2.0, 1.0, 0.5, -1.0].map(to_bf16);
    let weight = [1.0, 0.5, -1.0, 2.0].map(to_bf16);
    let d_input = device(&stream, &input);
    let d_weight = device(&stream, &weight);
    let mut d_output = stream.alloc::<Bf16>(input.len()).unwrap();
    k::prompt_rms_norm(
        &stream,
        d_input.as_slice(),
        d_weight.as_slice(),
        d_output.as_mut_slice(),
        ROWS as u32,
        WIDTH as u32,
        1.0e-6,
    )
    .unwrap();
    let mut expected = [0.0f32; ROWS * WIDTH];
    for row in 0..ROWS {
        let mut squares = 0.0f32;
        for column in 0..WIDTH {
            let value = to_float(input[row * WIDTH + column]);
            squares = value.mul_add(value, squares);
        }
        let inverse = 1.0 / (squares / WIDTH as f32 + 1.0e-6).sqrt();
        for column in 0..WIDTH {
            expected[row * WIDTH + column] =
                to_float(input[row * WIDTH + column]) * inverse * to_float(weight[column]);
        }
    }
    check_close("rms norm", &download(&stream, &d_output), &expected, 0.015);
}

#[test]
fn head_norm_and_rope_stay_finite_and_rotate() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = gfx1151_stream();
    const SEQUENCE: usize = 2;
    const QUERY_HEADS: usize = 2;
    const KEY_VALUE_HEADS: usize = 1;
    const HEAD_DIMENSION: usize = 4;
    let query: Vec<Bf16> = (0..SEQUENCE * QUERY_HEADS * HEAD_DIMENSION)
        .map(|index| to_bf16((index + 1) as f32 / 8.0))
        .collect();
    let key: Vec<Bf16> = (0..SEQUENCE * KEY_VALUE_HEADS * HEAD_DIMENSION)
        .map(|index| to_bf16((index + 2) as f32 / 7.0))
        .collect();
    let weight = vec![to_bf16(1.0); HEAD_DIMENSION];
    let mut d_query = device(&stream, &query);
    let mut d_key = device(&stream, &key);
    let d_weight = device(&stream, &weight);
    let half = SEQUENCE * (HEAD_DIMENSION / 2);
    let mut d_cosine = stream.alloc::<f32>(half).unwrap();
    let mut d_sine = stream.alloc::<f32>(half).unwrap();
    k::prompt_head_rms_norm(
        &stream,
        d_query.as_mut_slice(),
        d_weight.as_slice(),
        SEQUENCE as u32,
        QUERY_HEADS as u32,
        HEAD_DIMENSION as u32,
        1.0e-6,
    )
    .unwrap();
    k::prompt_head_rms_norm(
        &stream,
        d_key.as_mut_slice(),
        d_weight.as_slice(),
        SEQUENCE as u32,
        KEY_VALUE_HEADS as u32,
        HEAD_DIMENSION as u32,
        1.0e-6,
    )
    .unwrap();
    k::prompt_prepare_rope(
        &stream,
        d_cosine.as_mut_slice(),
        d_sine.as_mut_slice(),
        SEQUENCE as u32,
        HEAD_DIMENSION as u32,
        5_000_000.0,
    )
    .unwrap();
    k::prompt_rope(
        &stream,
        d_query.as_mut_slice(),
        d_key.as_mut_slice(),
        d_cosine.as_slice(),
        d_sine.as_slice(),
        SEQUENCE as u32,
        QUERY_HEADS as u32,
        KEY_VALUE_HEADS as u32,
        HEAD_DIMENSION as u32,
    )
    .unwrap();
    let query = download(&stream, &d_query);
    let key = download(&stream, &d_key);
    assert!(query.iter().chain(&key).all(|&value| to_float(value).is_finite()));
    assert!((to_float(query[0]) - 0.365).abs() < 0.03, "query[0] = {}", to_float(query[0]));
    let rotated = to_float(query[QUERY_HEADS * HEAD_DIMENSION]);
    assert!((rotated - to_float(to_bf16(-0.416))).abs() < 0.04, "query[8] = {rotated}");
}

#[test]
fn causal_attention_sees_only_earlier_rows() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = gfx1151_stream();
    const SEQUENCE: u32 = 2;
    const QUERY_HEADS: u32 = 2;
    const KEY_VALUE_HEADS: u32 = 1;
    const HEAD_DIMENSION: u32 = 4;
    let query = [1., 0., 0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 0., 1., 1., 0.].map(to_bf16);
    let key = [1., 0., 0., 0., 0., 1., 0., 0.].map(to_bf16);
    let value = [1., 2., 3., 4., 5., 6., 7., 8.].map(to_bf16);
    let d_query = device(&stream, &query);
    let d_key = device(&stream, &key);
    let d_value = device(&stream, &value);
    let mut d_output = stream.alloc::<Bf16>(query.len()).unwrap();
    k::prompt_causal_gqa(
        &stream,
        d_query.as_slice(),
        d_key.as_slice(),
        d_value.as_slice(),
        d_output.as_mut_slice(),
        SEQUENCE,
        QUERY_HEADS,
        KEY_VALUE_HEADS,
        HEAD_DIMENSION,
        0.5,
    )
    .unwrap();
    let got = download(&stream, &d_output);
    check_close("first row", &got[..8], &[1., 2., 3., 4., 1., 2., 3., 4.], 0.02);
    assert!(got.iter().all(|&value| to_float(value).is_finite()));
}

/// The attention gives the same bits in every launch. Without the kernel's
/// barrier after the reads of a row's maximum, a late wave of a workgroup
/// takes the partial sum thread 0 writes into the same slot, and one head of
/// one row is wrong: in 6 to 10 of 800 of these launches, once other work on
/// the device sets the waves apart. Only rows past 32 keys are affected,
/// where the second wave has keys to add.
#[test]
fn causal_attention_repeats_its_bits_beside_other_work() {
    const LAUNCHES: usize = 1000;
    const SEQUENCE: usize = 300;
    const QUERY_HEADS: usize = 64;
    const KEY_VALUE_HEADS: usize = 8;
    const HEAD_DIMENSION: usize = 128;
    const OTHER_ELEMENTS: usize = 1 << 22;
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = gfx1151_stream();
    // A 64-bit LCG in [-1, 1).
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut random = |len: usize| -> Vec<Bf16> {
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695);
                to_bf16((state >> 40) as f32 / (1 << 23) as f32 - 1.0)
            })
            .collect()
    };
    let query = device(&stream, &random(SEQUENCE * QUERY_HEADS * HEAD_DIMENSION));
    let key = device(&stream, &random(SEQUENCE * KEY_VALUE_HEADS * HEAD_DIMENSION));
    let value = device(&stream, &random(SEQUENCE * KEY_VALUE_HEADS * HEAD_DIMENSION));
    let mut output = stream.alloc::<Bf16>(query.len()).unwrap();
    let other = Stream::new().unwrap();
    let up = device(&other, &vec![to_bf16(0.5); OTHER_ELEMENTS]);
    let mut gate = device(&other, &vec![to_bf16(0.5); OTHER_ELEMENTS]);
    let mut first = None;
    let mut wrong = Vec::new();
    for launch in 0..LAUNCHES {
        k::prompt_swiglu_in_place(&other, up.as_slice(), gate.as_mut_slice(), OTHER_ELEMENTS)
            .unwrap();
        k::prompt_causal_gqa(
            &stream,
            query.as_slice(),
            key.as_slice(),
            value.as_slice(),
            output.as_mut_slice(),
            SEQUENCE as u32,
            QUERY_HEADS as u32,
            KEY_VALUE_HEADS as u32,
            HEAD_DIMENSION as u32,
            1.0 / (HEAD_DIMENSION as f32).sqrt(),
        )
        .unwrap();
        let bits = download(&stream, &output);
        let first = first.get_or_insert_with(|| bits.clone());
        if let Some(at) = (0..bits.len()).find(|&at| bits[at].0 != first[at].0) {
            let head = at / HEAD_DIMENSION;
            wrong.push((launch, head / QUERY_HEADS, head % QUERY_HEADS));
        }
    }
    assert!(wrong.is_empty(), "(launch, row, head) with other bits: {wrong:?}");
}

#[test]
fn no_registered_host_pages_are_left() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(live_registered_host_bytes(), 0);
}
