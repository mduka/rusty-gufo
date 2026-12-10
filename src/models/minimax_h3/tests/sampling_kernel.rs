//! The device Euler update (`sampling.hip`'s `HipEulerUpdate`, the kernel
//! crate's `euler_update`) against its arithmetic on the host, bit for bit,
//! and the arguments it refuses. No weights.
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu --test sampling_kernel
#![cfg(feature = "gpu")]

use std::sync::Mutex;

use gufo_hip::{Launch, Stream};
use gufo_minimax_h3_kernels::euler_update;

static SERIAL: Mutex<()> = Mutex::new(());

/// `EulerUpdateKernel` on the host: each operation rounded to f32 in
/// Diffusers' order, without contraction.
fn euler_reference(
    sample: &mut [f32],
    offset: usize,
    last: &[f32],
    previous: &[f32],
    [sigma_from_timestep, ratio, extrapolation]: [f32; 3],
) {
    for (index, (&last, &previous)) in last.iter().zip(previous).enumerate() {
        let velocity_delta = last - previous;
        let extrapolated_delta = extrapolation * velocity_delta;
        let velocity = last + extrapolated_delta;
        let value = sample[offset + index];
        let denoised_delta = sigma_from_timestep * velocity;
        let denoised = value + denoised_delta;
        let sample_term = ratio * value;
        let denoised_weight = 1.0f32 - ratio;
        let denoised_term = denoised_weight * denoised;
        sample[offset + index] = sample_term + denoised_term;
    }
}

/// A deterministic spread of values with many mantissa bits.
fn pattern(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32 - 0.5) * scale
        })
        .collect()
}

fn run_case(
    stream: &Stream,
    sample_elements: usize,
    offset: usize,
    velocity_elements: usize,
    factors: [f32; 3],
) {
    let mut expected = pattern(sample_elements, 1, 4.0);
    let last = pattern(velocity_elements, 2, 2.0);
    let previous = pattern(velocity_elements, 3, 2.0);
    let mut sample = stream.alloc::<f32>(sample_elements).expect("sample");
    let mut last_device = stream.alloc::<f32>(velocity_elements).expect("last");
    let mut previous_device = stream.alloc::<f32>(velocity_elements).expect("previous");
    stream.upload(&expected, sample.as_mut_slice()).expect("upload sample");
    stream.upload(&last, last_device.as_mut_slice()).expect("upload last");
    stream.upload(&previous, previous_device.as_mut_slice()).expect("upload previous");
    let [sigma, ratio, extrapolation] = factors;
    let launched = euler_update(
        stream,
        sample.as_mut_slice(),
        sample_elements,
        offset,
        last_device.as_slice(),
        previous_device.as_slice(),
        velocity_elements,
        sigma,
        ratio,
        extrapolation,
    )
    .expect("euler_update");
    assert_eq!(launched, Launch::Launched);
    let mut actual = vec![0.0f32; sample_elements];
    stream.download(sample.as_slice(), &mut actual).expect("download");
    euler_reference(&mut expected, offset, &last, &previous, factors);
    let mismatches: Vec<usize> =
        (0..sample_elements).filter(|&i| actual[i].to_bits() != expected[i].to_bits()).collect();
    assert!(
        mismatches.is_empty(),
        "{} of {sample_elements} values differ, first at {}: {} vs {}",
        mismatches.len(),
        mismatches[0],
        actual[mismatches[0]],
        expected[mismatches[0]]
    );
}

#[test]
fn the_euler_update_is_the_host_arithmetic() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = Stream::new().expect("stream");
    // Without reuse (previous = last gives a zero delta, as the denoiser's
    // single-velocity steps), with extrapolation, with an offset, and over
    // a partial last block.
    run_case(&stream, 4096, 0, 4096, [0.5, 0.25, 0.0]);
    run_case(&stream, 70_000, 0, 70_000, [0.042_553_19, 0.957_446_8, 0.0]);
    run_case(&stream, 1000, 333, 667, [1.0, 0.0, -2.0]);
    run_case(&stream, 1025, 1, 1000, [0.3, 0.7, 1.75]);
}

#[test]
fn refused_euler_arguments_enqueue_nothing() {
    let _serial = SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = Stream::new().expect("stream");
    let mut sample = stream.alloc::<f32>(64).expect("sample");
    let velocity = stream.alloc::<f32>(64).expect("velocity");
    let original = pattern(64, 9, 1.0);
    stream.upload(&original, sample.as_mut_slice()).expect("upload");
    for [sigma, ratio, extrapolation] in [
        [0.0, 0.5, 0.0],
        [-1.0, 0.5, 0.0],
        [f32::NAN, 0.5, 0.0],
        [f32::INFINITY, 0.5, 0.0],
        [0.5, 1.0, 0.0],
        [0.5, -0.1, 0.0],
        [0.5, f32::NAN, 0.0],
        [0.5, 0.5, 2.5],
        [0.5, 0.5, -2.5],
        [0.5, 0.5, f32::NAN],
    ] {
        let launched = euler_update(
            &stream,
            sample.as_mut_slice(),
            64,
            0,
            velocity.as_slice(),
            velocity.as_slice(),
            64,
            sigma,
            ratio,
            extrapolation,
        )
        .expect("checked arguments");
        assert_eq!(launched, Launch::Unsupported, "{sigma} {ratio} {extrapolation}");
    }
    let mut after = vec![0.0f32; 64];
    stream.download(sample.as_slice(), &mut after).expect("download");
    assert_eq!(after, original);
}
