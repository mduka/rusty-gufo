//! The SwiGLU quantizer that also stores its FP32 activation, which an
//! adapter's down update reads in the 27B's adapted prefill (Gufo #1536,
//! upstream `CheckSwiGLUPrimal` of `tests/models/qwen27b/text_lora_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen-kernels --features gpu --test swiglu_primal
//!
//! Its Q8_1 activation keeps the bits of the stock quantizer, and the
//! activation it stores is `silu(gate) * up` within float rounding.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, Stream};
use gufo_qwen_kernels as k;

fn upload(stream: &Stream, host: &[f32]) -> DeviceBuffer<f32> {
    let mut buffer = stream.alloc::<f32>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

#[test]
fn the_primal_quantizer_keeps_the_stock_codes() {
    let stream = Stream::new().unwrap();
    for (rows, width) in [(5usize, 512usize), (17, 17408)] {
        // Seeded values around the SiLU knee: gate in [-5, 5), up in [-1, 3).
        let mut state = 0xDF27u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1u32 << 24)
        };
        let gate: Vec<f32> = (0..rows * width).map(|_| (10.0 * next() - 5.0) as f32).collect();
        let up: Vec<f32> = (0..rows * width).map(|_| (4.0 * next() - 1.0) as f32).collect();
        let (g, u) = (upload(&stream, &gate), upload(&stream, &up));
        let bytes = rows.div_ceil(16) * (width / 32) * 640;
        let mut stock = stream.alloc::<u8>(bytes).unwrap();
        let mut adapted = stream.alloc::<u8>(bytes).unwrap();
        let mut primal = stream.alloc::<f32>(rows * width).unwrap();
        stream.fill_bytes(stock.as_mut_slice(), 0).unwrap();
        stream.fill_bytes(adapted.as_mut_slice(), 0).unwrap();
        k::batched_swiglu_quantize_q8_1(
            &stream,
            g.as_slice(),
            u.as_slice(),
            stock.as_mut_slice(),
            rows,
            width,
        )
        .unwrap();
        k::swiglu_quantize_q8_1_with_primal(
            &stream,
            g.as_slice(),
            u.as_slice(),
            adapted.as_mut_slice(),
            primal.as_mut_slice(),
            rows,
            width,
        )
        .unwrap();
        let (mut want, mut got) = (vec![0u8; bytes], vec![0u8; bytes]);
        stream.download(stock.as_slice(), &mut want).unwrap();
        stream.download(adapted.as_slice(), &mut got).unwrap();
        assert!(want == got, "{rows}x{width}: the Q8_1 activation changed");
        let mut values = vec![0.0f32; rows * width];
        stream.download(primal.as_slice(), &mut values).unwrap();
        let mut worst = 0.0f64;
        for ((&g, &u), &value) in gate.iter().zip(&up).zip(&values) {
            let (g, u) = (f64::from(g), f64::from(u));
            let exact = g / (1.0 + (-g).exp()) * u;
            // A few float roundings of expf, the division and the product.
            let tolerance = 8.0 * f64::from(f32::EPSILON) * exact.abs().max(1e-30) + 1e-30;
            worst = worst.max((f64::from(value) - exact).abs() / tolerance);
        }
        assert!(worst <= 1.0, "{rows}x{width}: primal error/tolerance {worst}");
    }
}
