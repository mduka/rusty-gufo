//! The AudioVAE kernels against host references on synthetic data, without
//! weights: Gufo v0.40.0's `minimax_h3_audio_vae_hip_test --primitives`
//! (weight norm, Conv1d, alias-free SnakeBeta of a signal and of silence,
//! waveform clipping and ConvTranspose1d, with its tolerances).
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu --test audio_kernel

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::sync::{Mutex, PoisonError};

use gufo_hip::{DeviceBuffer, Stream};
use gufo_minimax_h3_kernels as k;

static SERIAL: Mutex<()> = Mutex::new(());

fn upload(stream: &Stream, values: &[f32]) -> DeviceBuffer<f32> {
    let mut buffer = stream.alloc::<f32>(values.len()).unwrap();
    stream.upload(values, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download(stream: &Stream, buffer: &DeviceBuffer<f32>, count: usize) -> Vec<f32> {
    let mut host = vec![0.0f32; count];
    stream.download(buffer.slice(0..count), &mut host).unwrap();
    host
}

/// `Compare`: finite and within `tolerance` of the reference.
fn compare(got: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label} shape mismatch");
    for (index, (&got, &want)) in got.iter().zip(expected).enumerate() {
        assert!(
            got.is_finite() && (got - want).abs() <= tolerance,
            "{label} differs at {index}: got {got}, expected {want}"
        );
    }
}

/// `HostConv`: time-major `[time][channels]` with zero padding.
#[allow(clippy::too_many_arguments)]
fn host_conv(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    input_length: usize,
    input_channels: usize,
    output_channels: usize,
    kernel: usize,
    padding: i64,
    dilation: i64,
) -> Vec<f32> {
    let mut output = vec![0.0f32; input_length * output_channels];
    for time in 0..input_length {
        for out in 0..output_channels {
            let mut value = bias[out];
            for channel in 0..input_channels {
                for tap in 0..kernel {
                    let source = time as i64 - padding + tap as i64 * dilation;
                    if source >= 0 && source < input_length as i64 {
                        value = input[source as usize * input_channels + channel].mul_add(
                            weight[(out * input_channels + channel) * kernel + tap],
                            value,
                        );
                    }
                }
            }
            output[time * output_channels + out] = value;
        }
    }
    output
}

/// `HostTranspose`.
#[allow(clippy::too_many_arguments)]
fn host_transpose(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    input_length: usize,
    input_channels: usize,
    output_channels: usize,
    kernel: usize,
    stride: i64,
    padding: i64,
) -> Vec<f32> {
    let output_length = (input_length - 1) * stride as usize + kernel - 2 * padding as usize;
    let mut output = vec![0.0f32; output_length * output_channels];
    for time in 0..output_length {
        for out in 0..output_channels {
            let mut value = bias[out];
            for channel in 0..input_channels {
                for tap in 0..kernel {
                    let numerator = time as i64 + padding - tap as i64;
                    if numerator < 0 || numerator % stride != 0 {
                        continue;
                    }
                    let source = (numerator / stride) as usize;
                    if source < input_length {
                        value = input[source * input_channels + channel].mul_add(
                            weight[(channel * output_channels + out) * kernel + tap],
                            value,
                        );
                    }
                }
            }
            output[time * output_channels + out] = value;
        }
    }
    output
}

/// `HostSnake`: the alias-free SnakeBeta with replicate padding.
fn host_snake(
    input: &[f32],
    alpha: &[f32],
    beta: &[f32],
    up: &[f32],
    down: &[f32],
    length: usize,
    channels: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; input.len()];
    let length = length as i32;
    for time in 0..length {
        for channel in 0..channels {
            let mut result = 0.0f32;
            for (down_tap, &down_weight) in down.iter().enumerate().take(12) {
                let up_time = (time * 2 + down_tap as i32 - 5).clamp(0, length * 2 - 1);
                let raw_time = up_time + 15;
                let mut upsampled = 0.0f32;
                for (up_tap, &up_weight) in up.iter().enumerate().take(12) {
                    let numerator = raw_time - up_tap as i32;
                    if numerator < 0 || numerator & 1 != 0 {
                        continue;
                    }
                    let source = (numerator / 2 - 5).clamp(0, length - 1) as usize;
                    upsampled =
                        input[source * channels + channel].mul_add(2.0 * up_weight, upsampled);
                }
                let sine = (alpha[channel].exp() * upsampled).sin();
                let activated = upsampled + sine * sine / (beta[channel].exp() + 1.0e-9);
                result = activated.mul_add(down_weight, result);
            }
            output[time as usize * channels + channel] = result;
        }
    }
    output
}

#[test]
fn primitives() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let stream = Stream::new().unwrap();
    let input = [-0.8f32, 0.1, -0.2, 0.4, 0.5, -0.6, 0.9, 0.3];
    let vector = [0.1f32, -0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8, 0.9, -1.0, 1.1, -1.2];
    let magnitude = [0.8f32, 1.2];
    let bias = [0.1f32, -0.05];
    let alpha = [-0.2f32, 0.3];
    let beta = [0.1f32, -0.4];
    let filter = [0.01f32, 0.02, 0.04, 0.08, 0.14, 0.21, 0.21, 0.14, 0.08, 0.04, 0.02, 0.01];
    let mut normalized = [0.0f32; 12];
    for row in 0..2 {
        let mut square = 0.0f32;
        for column in 0..6 {
            square = vector[row * 6 + column].mul_add(vector[row * 6 + column], square);
        }
        let scale = magnitude[row] / square.sqrt();
        for column in 0..6 {
            normalized[row * 6 + column] = vector[row * 6 + column] * scale;
        }
    }
    let input_gpu = upload(&stream, &input);
    let vector_gpu = upload(&stream, &vector);
    let magnitude_gpu = upload(&stream, &magnitude);
    let bias_gpu = upload(&stream, &bias);
    let alpha_gpu = upload(&stream, &alpha);
    let beta_gpu = upload(&stream, &beta);
    let filter_gpu = upload(&stream, &filter);
    let mut weight_gpu = stream.alloc::<f32>(normalized.len()).unwrap();
    let mut conv_gpu = stream.alloc::<f32>(input.len()).unwrap();
    let mut snake_gpu = stream.alloc::<f32>(input.len()).unwrap();
    let silence = [0.0f32; 8];
    let silence_gpu = upload(&stream, &silence);
    let mut silence_output_gpu = stream.alloc::<f32>(silence.len()).unwrap();
    let unclipped = [-2.0f32, -0.5, 0.5, 2.0];
    let clipped = [-1.0f32, -0.5, 0.5, 1.0];
    let unclipped_gpu = upload(&stream, &unclipped);
    let mut clipped_gpu = stream.alloc::<f32>(clipped.len()).unwrap();
    k::audio_vae_weight_norm(
        &stream,
        vector_gpu.as_slice(),
        magnitude_gpu.as_slice(),
        weight_gpu.as_mut_slice(),
        2,
        6,
    )
    .unwrap();
    k::audio_vae_conv1d(
        &stream,
        input_gpu.as_slice(),
        weight_gpu.as_slice(),
        Some(bias_gpu.as_slice()),
        conv_gpu.as_mut_slice(),
        1,
        4,
        2,
        4,
        2,
        3,
        1,
        1,
    )
    .unwrap();
    k::audio_vae_alias_free_snake(
        &stream,
        input_gpu.as_slice(),
        alpha_gpu.as_slice(),
        beta_gpu.as_slice(),
        filter_gpu.as_slice(),
        filter_gpu.as_slice(),
        snake_gpu.as_mut_slice(),
        1,
        4,
        2,
    )
    .unwrap();
    k::audio_vae_alias_free_snake(
        &stream,
        silence_gpu.as_slice(),
        alpha_gpu.as_slice(),
        beta_gpu.as_slice(),
        filter_gpu.as_slice(),
        filter_gpu.as_slice(),
        silence_output_gpu.as_mut_slice(),
        1,
        4,
        2,
    )
    .unwrap();
    k::audio_vae_clip_and_reorder(&stream, unclipped_gpu.as_slice(), clipped_gpu.as_mut_slice(), 2)
        .unwrap();
    stream.synchronize().unwrap();
    compare(&download(&stream, &weight_gpu, normalized.len()), &normalized, 3.0e-6, "weight norm");
    compare(
        &download(&stream, &conv_gpu, input.len()),
        &host_conv(&input, &normalized, &bias, 4, 2, 2, 3, 1, 1),
        3.0e-5,
        "Conv1d",
    );
    compare(
        &download(&stream, &snake_gpu, input.len()),
        &host_snake(&input, &alpha, &beta, &filter, &filter, 4, 2),
        3.0e-5,
        "SnakeBeta",
    );
    compare(
        &download(&stream, &silence_output_gpu, silence.len()),
        &silence,
        0.0,
        "SnakeBeta silence",
    );
    compare(&download(&stream, &clipped_gpu, clipped.len()), &clipped, 0.0, "waveform clipping");

    let transpose_input = [-0.5f32, 0.25, 0.75, -0.1, 0.2, 0.8];
    let transpose_weight = [0.2f32, -0.3, 0.4, 0.1, -0.2, 0.5, 0.3, -0.4];
    let transpose_bias = [0.05f32];
    let transpose_input_gpu = upload(&stream, &transpose_input);
    let transpose_weight_gpu = upload(&stream, &transpose_weight);
    let transpose_bias_gpu = upload(&stream, &transpose_bias);
    let mut transpose_gpu = stream.alloc::<f32>(6).unwrap();
    k::audio_vae_conv_transpose1d(
        &stream,
        transpose_input_gpu.as_slice(),
        transpose_weight_gpu.as_slice(),
        Some(transpose_bias_gpu.as_slice()),
        transpose_gpu.as_mut_slice(),
        1,
        3,
        2,
        6,
        1,
        4,
        2,
        1,
    )
    .unwrap();
    stream.synchronize().unwrap();
    compare(
        &download(&stream, &transpose_gpu, 6),
        &host_transpose(&transpose_input, &transpose_weight, &transpose_bias, 3, 2, 1, 4, 2, 1),
        3.0e-5,
        "ConvTranspose1d",
    );
}
