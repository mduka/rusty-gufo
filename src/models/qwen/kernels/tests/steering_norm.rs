//! The fused steered residual add and RMS norm of Qwen3.8-27B decode (Gufo
//! #2070, upstream `TestGpuSteerResidualRMSNorm` of
//! `tests/models/qwen/hip/basic/elementwise_ops_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen-kernels --features gpu --test steering_norm
//!
//! It keeps the bits of `steer` on the update, `residual_add` and `rms_norm`,
//! on the cached decode width and the generic path, and leaves the update
//! alone. The launcher always takes a weight, so the unweighted case runs
//! with weights of one, the arithmetic of the kernels' missing weight.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceSlice, Stream};
use gufo_lora_kernels as lora;
use gufo_qwen_kernels as k;

fn upload(stream: &Stream, host: &[f32]) -> DeviceBuffer<f32> {
    let mut buffer = stream.alloc::<f32>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download(stream: &Stream, device: DeviceSlice<'_, f32>) -> Vec<u32> {
    let mut host = vec![0.0f32; device.len()];
    stream.download(device, &mut host).unwrap();
    host.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn steered_residual_rms_norm_keeps_the_unfused_bits() {
    let stream = Stream::new().unwrap();
    for dim in [5120usize, 2048, 5121] {
        let hidden: Vec<f32> = (0..dim).map(|i| ((i % 127) as i32 - 63) as f32 / 16.0).collect();
        let update: Vec<f32> =
            (0..dim).map(|i| (((i * 7) % 251) as i32 - 125) as f32 / 32.0).collect();
        let weight: Vec<f32> = (0..dim).map(|i| 0.5 + (i % 31) as f32 / 32.0).collect();
        let mut v: Vec<f32> = (0..dim).map(|i| (((i * 13) % 199) as i32 - 99) as f32).collect();
        let square: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        for x in &mut v {
            *x = (f64::from(*x) / square.sqrt()) as f32;
        }
        let dv = upload(&stream, &v);
        let ones = upload(&stream, &vec![1.0f32; dim]);
        let weighted = upload(&stream, &weight);
        let width = u32::try_from(dim).unwrap();
        for ablate in [true, false] {
            for w in [&ones, &weighted] {
                let coefficient = if ablate { 0.75f32 } else { 1.5 };
                // Reference: the eager kernels in sequence.
                let mut ref_hidden = upload(&stream, &hidden);
                let mut ref_update = upload(&stream, &update);
                let mut ref_out = stream.alloc::<f32>(dim).unwrap();
                lora::steer(
                    &stream,
                    ref_update.as_mut_slice(),
                    dv.as_slice(),
                    coefficient,
                    ablate,
                    1,
                    width,
                    dim,
                )
                .unwrap();
                k::residual_add(&stream, ref_update.as_slice(), ref_hidden.as_mut_slice(), dim)
                    .unwrap();
                k::rms_norm(
                    &stream,
                    ref_hidden.as_slice(),
                    w.as_slice(),
                    ref_out.as_mut_slice(),
                    dim,
                    1e-6,
                )
                .unwrap();
                // Fused.
                let mut got_hidden = upload(&stream, &hidden);
                let got_update = upload(&stream, &update);
                let mut got_out = stream.alloc::<f32>(dim).unwrap();
                k::steer_residual_rms_norm(
                    &stream,
                    got_hidden.as_mut_slice(),
                    got_update.as_slice(),
                    dv.as_slice(),
                    coefficient,
                    ablate,
                    w.as_slice(),
                    got_out.as_mut_slice(),
                    dim,
                    1e-6,
                )
                .unwrap();
                let what =
                    format!("dim {dim} ablate {ablate} weighted {}", std::ptr::eq(w, &weighted));
                assert_eq!(
                    download(&stream, got_hidden.as_slice()),
                    download(&stream, ref_hidden.as_slice()),
                    "steered residual bits differ: {what}"
                );
                assert_eq!(
                    download(&stream, got_out.as_slice()),
                    download(&stream, ref_out.as_slice()),
                    "steered RMSNorm bits differ: {what}"
                );
                assert_eq!(
                    download(&stream, got_update.as_slice()),
                    update.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "the update changed: {what}"
                );
            }
        }
    }
}
