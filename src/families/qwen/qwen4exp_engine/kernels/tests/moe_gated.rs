//! `mmq_q8_moe_gated_vec` over the Q8_1 rows of `mmq_quantize_q8_1` equals
//! `mmq_moe_gated_vec`, which quantizes its input itself, bit for bit, for
//! every weight format (Q6_K since Gufo #1822) and token count of the
//! vector route; every row of a
//! Q4_K or Q5_K batch over eight rows (the wave32 expert groups; Q5_K since
//! Gufo #1697, `CheckGatedWideShape`) equals that row projected alone, with
//! the scratch the launch contract requires:
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test moe_gated

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{GgmlType, IndexSpec, Launch, QuantSlice, Stream};
use gufo_qwen4exp_kernels as k;

const M: usize = 640;
const K: usize = 2560;
const EXPERTS: usize = 16;
const USED: usize = 8;
/// The weight tail the launch contract requires.
const TAIL: usize = 4096;
const SCRATCH: usize = 4 << 20;
const GUARD: u32 = 0xA5A5_A5A5;

/// A deterministic value in `[-scale, scale)`.
fn uniform(seed: &mut u32, scale: f32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((*seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
}

/// Random blocks of `format` with finite F16 scales (`scales` bytes at the
/// start of each block), followed by the zero tail.
fn weights(format: GgmlType, seed: u32) -> Vec<u8> {
    weights_of(format, EXPERTS * M * K, seed)
}

/// `values` weights of `format` as [`weights`] builds them (Q6_K: its F16
/// scale at the end of the block, int8 sub-block scales).
fn weights_of(format: GgmlType, values: usize, mut seed: u32) -> Vec<u8> {
    let (block_bytes, block_values, scales) = match format {
        GgmlType::Q4K => (144, 256, 2),
        GgmlType::Q5K => (176, 256, 2),
        GgmlType::Q6K => (210, 256, 0),
        GgmlType::Q5_1 => (24, 32, 2),
        GgmlType::Q8_0 => (34, 32, 1),
        _ => unreachable!(),
    };
    let body = values / block_values * block_bytes;
    let mut bytes = vec![0u8; body + TAIL];
    for block in bytes[..body].chunks_mut(block_bytes) {
        for byte in block.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (seed >> 24) as u8;
        }
        for scale in 0..scales {
            // 0.0078 to 0.0156: F16 exponent 8, a random mantissa.
            let bits = (8u16 << 10) | (u16::from(block[2 * scale]) << 2);
            block[2 * scale..2 * scale + 2].copy_from_slice(&bits.to_le_bytes());
        }
        if format == GgmlType::Q6K {
            for scale in &mut block[192..208] {
                *scale = (*scale % 63) as i8 as u8;
            }
            let bits = (6u16 << 10) | (u16::from(block[208]) << 2);
            block[208..210].copy_from_slice(&bits.to_le_bytes());
        }
    }
    bytes
}

fn check(format: GgmlType, tokens: &[usize]) {
    let stream = Stream::new().unwrap();
    let host_w = weights(format, 7);
    let mut gate = stream.alloc::<u8>(host_w.len()).unwrap();
    stream.upload(&host_w, gate.as_mut_slice()).unwrap();
    let host_w = weights(format, 8);
    let mut up = stream.alloc::<u8>(host_w.len()).unwrap();
    stream.upload(&host_w, up.as_mut_slice()).unwrap();
    let max = *tokens.iter().max().unwrap();
    let mut seed = 29;
    let x: Vec<f32> = (0..max * K).map(|_| uniform(&mut seed, 3.0)).collect();
    let mut dx = stream.alloc::<f32>(x.len()).unwrap();
    stream.upload(&x, dx.as_mut_slice()).unwrap();
    // Distinct experts per token, repeated across tokens so groups form.
    let host_ids: Vec<u32> = (0..max * USED)
        .map(|i| ((i / USED) * 3 + (i % USED) * 5) as u32 % EXPERTS as u32)
        .collect();
    let mut ids = stream
        .alloc_indices_with(host_ids.len(), IndexSpec::below(EXPERTS as u32).signed())
        .unwrap();
    stream.upload_indices(&host_ids, &mut ids).unwrap();
    let mut scratch = stream.alloc::<u8>(SCRATCH).unwrap();
    let mut q = stream.alloc::<u8>(k::q8_1_bytes(max, K)).unwrap();
    for &n in tokens {
        let count = n * USED * M;
        let mut library = stream.alloc::<f32>(count).unwrap();
        let launched = k::mmq_moe_gated_vec(
            &stream,
            QuantSlice::new(gate.as_slice(), format),
            QuantSlice::new(up.as_slice(), format),
            dx.slice(0..n * K),
            ids.slice(0..n * USED),
            library.as_mut_slice(),
            M as u32,
            K as u32,
            n as u32,
            EXPERTS as u32,
            USED as u32,
            scratch.as_mut_slice(),
            SCRATCH,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{format:?} n {n}");
        let bytes = k::q8_1_bytes(n, K);
        let launched = k::mmq_quantize_q8_1(
            &stream,
            dx.slice(0..n * K),
            q.slice_mut(0..bytes),
            n as u32,
            K as u32,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        let mut own = stream.alloc::<f32>(count + 4).unwrap();
        stream.fill_bytes(own.as_mut_slice(), 0xA5).unwrap();
        let launched = k::mmq_q8_moe_gated_vec(
            &stream,
            QuantSlice::new(gate.as_slice(), format),
            QuantSlice::new(up.as_slice(), format),
            q.slice(0..bytes),
            ids.slice(0..n * USED),
            own.slice_mut(0..count),
            M as u32,
            K as u32,
            n as u32,
            EXPERTS as u32,
            USED as u32,
            scratch.as_mut_slice(),
            SCRATCH,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{format:?} n {n}");
        let mut expected = vec![0f32; count];
        stream.download(library.as_slice(), &mut expected).unwrap();
        let mut host = vec![0f32; count + 4];
        stream.download(own.as_slice(), &mut host).unwrap();
        assert!(
            expected.iter().all(|v| v.is_finite()) && expected.iter().any(|&v| v != 0.0),
            "{format:?} n {n}"
        );
        let first =
            host[..count].iter().zip(&expected).position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(first, None, "{format:?} n {n}: the outputs differ");
        assert!(
            host[count..].iter().all(|v| v.to_bits() == GUARD),
            "{format:?} n {n}: the projection overwrote its guard"
        );
    }
}

#[test]
fn prequantized_rows_reproduce_the_quantizing_projection() {
    let vector: Vec<usize> = (1..=8).collect();
    let mut wide = vector.clone();
    wide.extend([9, 16, 40, 64]);
    check(GgmlType::Q4K, &wide);
    check(GgmlType::Q5K, &wide);
    check(GgmlType::Q8_0, &vector);
    check(GgmlType::Q6K, &vector);
}

/// Expert IDs of `n` rows: experts 0-11 drawn at random (shared by many
/// rows, so groups of eight and a remainder form), a repeated slot within a
/// row, padding (`u32::MAX`, a zero output), expert 13 for exactly two rows
/// and experts 14 and 15 for one row each.
fn batch_ids(n: usize, mut seed: u32) -> Vec<u32> {
    let mut ids = Vec::with_capacity(n * USED);
    for _ in 0..n {
        for s in 0..USED {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let id = match (seed >> 8) % 16 {
                0 if s > 0 => ids[ids.len() - 1],
                1 => u32::MAX,
                r => r % 12,
            };
            ids.push(id);
        }
    }
    let row = |t: usize| t * USED;
    ids[row(1) + 2] = 13;
    ids[row(n - 2) + 5] = 13;
    ids[row(n / 2) + 1] = 14;
    ids[row(n - 1) + 7] = 15;
    ids
}

#[test]
fn batch_rows_equal_their_single_row_projection() {
    for format in [GgmlType::Q4K, GgmlType::Q5K] {
        batch_rows_equal_their_single_row_projection_for(format);
    }
}

fn batch_rows_equal_their_single_row_projection_for(format: GgmlType) {
    let stream = Stream::new().unwrap();
    let host_w = weights(format, 17);
    let mut gate = stream.alloc::<u8>(host_w.len()).unwrap();
    stream.upload(&host_w, gate.as_mut_slice()).unwrap();
    let host_w = weights(format, 18);
    let mut up = stream.alloc::<u8>(host_w.len()).unwrap();
    stream.upload(&host_w, up.as_mut_slice()).unwrap();
    let mut seed = 41;
    for n in [9, 12, 16, 17, 40, 64] {
        let x: Vec<f32> = (0..n * K).map(|_| uniform(&mut seed, 3.0)).collect();
        let mut dx = stream.alloc::<f32>(x.len()).unwrap();
        stream.upload(&x, dx.as_mut_slice()).unwrap();
        let host_ids = batch_ids(n, 1000 + n as u32);
        let mut ids = stream
            .alloc_indices_with(host_ids.len(), IndexSpec::below(EXPERTS as u32).signed().padded())
            .unwrap();
        stream.upload_indices(&host_ids, &mut ids).unwrap();
        let count = n * USED * M;
        // The quantizing projection with exactly the contract's scratch.
        let need = k::moe_gated_vec_scratch(n, K, USED);
        let mut scratch = stream.alloc::<u8>(need).unwrap();
        let mut batch = stream.alloc::<f32>(count + 4).unwrap();
        stream.fill_bytes(batch.as_mut_slice(), 0xA5).unwrap();
        let launched = k::mmq_moe_gated_vec(
            &stream,
            QuantSlice::new(gate.as_slice(), format),
            QuantSlice::new(up.as_slice(), format),
            dx.as_slice(),
            ids.slice(0..n * USED),
            batch.slice_mut(0..count),
            M as u32,
            K as u32,
            n as u32,
            EXPERTS as u32,
            USED as u32,
            scratch.as_mut_slice(),
            need,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{format:?} n {n}");
        // The pre-quantized form with its own minimum.
        let bytes = k::q8_1_bytes(n, K);
        let mut q = stream.alloc::<u8>(bytes).unwrap();
        let launched =
            k::mmq_quantize_q8_1(&stream, dx.as_slice(), q.as_mut_slice(), n as u32, K as u32)
                .unwrap();
        assert_eq!(launched, Launch::Launched);
        let groups = (8 + 2 * n * USED * 72 + n * USED * (n + 1) * 4).div_ceil(256) * 256;
        let mut q_scratch = stream.alloc::<u8>(groups).unwrap();
        let mut prequantized = stream.alloc::<f32>(count).unwrap();
        let launched = k::mmq_q8_moe_gated_vec(
            &stream,
            QuantSlice::new(gate.as_slice(), format),
            QuantSlice::new(up.as_slice(), format),
            q.as_slice(),
            ids.slice(0..n * USED),
            prequantized.as_mut_slice(),
            M as u32,
            K as u32,
            n as u32,
            EXPERTS as u32,
            USED as u32,
            q_scratch.as_mut_slice(),
            groups,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{format:?} n {n}");
        // Every row alone.
        let single_scratch = k::moe_gated_vec_scratch(1, K, USED);
        let mut alone = stream.alloc::<f32>(count).unwrap();
        for t in 0..n {
            let launched = k::mmq_moe_gated_vec(
                &stream,
                QuantSlice::new(gate.as_slice(), format),
                QuantSlice::new(up.as_slice(), format),
                dx.slice(t * K..(t + 1) * K),
                ids.slice(t * USED..(t + 1) * USED),
                alone.slice_mut(t * USED * M..(t + 1) * USED * M),
                M as u32,
                K as u32,
                1,
                EXPERTS as u32,
                USED as u32,
                scratch.slice_mut(0..single_scratch),
                single_scratch,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched, "{format:?} n {n} row {t}");
        }
        let mut host = vec![0f32; count + 4];
        stream.download(batch.as_slice(), &mut host).unwrap();
        let mut expected = vec![0f32; count];
        stream.download(alone.as_slice(), &mut expected).unwrap();
        let mut reused = vec![0f32; count];
        stream.download(prequantized.as_slice(), &mut reused).unwrap();
        assert!(
            expected.iter().all(|v| v.is_finite()) && expected.iter().any(|&v| v != 0.0),
            "n {n}"
        );
        for (t, slots) in host_ids.chunks(USED).enumerate() {
            for (s, &id) in slots.iter().enumerate() {
                let at = (t * USED + s) * M;
                let first = host[at..at + M]
                    .iter()
                    .zip(&expected[at..at + M])
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    first, None,
                    "{format:?} n {n} row {t} slot {s} (expert {id}): batch vs alone"
                );
                let first = reused[at..at + M]
                    .iter()
                    .zip(&expected[at..at + M])
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    first, None,
                    "{format:?} n {n} row {t} slot {s} (expert {id}): prequantized"
                );
                if id == u32::MAX {
                    assert!(expected[at..at + M].iter().all(|&v| v == 0.0), "n {n} padding");
                }
            }
        }
        assert!(
            host[count..].iter().all(|v| v.to_bits() == GUARD),
            "n {n}: the projection overwrote its guard"
        );
    }
}

/// One token's gated launch that also quantizes the down input
/// (`mmq_moe_gated_down_vec`, Gufo #1712) gives the gate/up rows of
/// `mmq_q8_moe_gated_vec` and the down rows of `mmq_moe_vec` over them
/// (one expert per slot row, the route a decode step takes), bit for bit,
/// at Qwen4's 512 x 2048 shape with top-8 routing, and leaves its counters
/// zero.
#[test]
fn fused_down_input_equals_the_separate_launches() {
    const FF: usize = 512;
    const HIDDEN: usize = 2048;
    const E: usize = 16;
    const U: usize = 8;
    let stream = Stream::new().unwrap();
    let upload = |bytes: &[u8]| {
        let mut buffer = stream.alloc::<u8>(bytes.len()).unwrap();
        stream.upload(bytes, buffer.as_mut_slice()).unwrap();
        buffer
    };
    // Small activations: the down input's Q8_1 blocks store d * sum(q) as
    // F16, which the Q5_1 down rows read. With x in [-3, 3) these random
    // weights give SwiGLU values of 1e5 to 3e6, every block's sum
    // overflows to infinity, every Q5_1 down row is then not finite and
    // both routes store zeros (the vector kernels' isfinite guard); with x
    // in [-0.05, 0.05) the values stay below 900 and no sum overflows.
    let mut seed = 77;
    let x: Vec<f32> = (0..HIDDEN).map(|_| uniform(&mut seed, 0.05)).collect();
    let mut dx = stream.alloc::<f32>(HIDDEN).unwrap();
    stream.upload(&x, dx.as_mut_slice()).unwrap();
    let mut q = stream.alloc::<u8>(k::q8_1_bytes(1, HIDDEN)).unwrap();
    let launched =
        k::mmq_quantize_q8_1(&stream, dx.as_slice(), q.as_mut_slice(), 1, HIDDEN as u32).unwrap();
    assert_eq!(launched, Launch::Launched);
    let host_ids: Vec<u32> = (0..U).map(|s| ((s * 5 + 3) % E) as u32).collect();
    let mut ids = stream.alloc_indices_with(U, IndexSpec::below(E as u32).signed()).unwrap();
    stream.upload_indices(&host_ids, &mut ids).unwrap();
    let mut scratch = stream.alloc::<u8>(SCRATCH).unwrap();
    let mut counters = stream.alloc::<u32>(U * FF / 32).unwrap();
    stream.fill_bytes(counters.as_mut_slice(), 0).unwrap();
    for (gate_format, down_format) in [
        (GgmlType::Q4K, GgmlType::Q6K),
        (GgmlType::Q5K, GgmlType::Q6K),
        (GgmlType::Q5K, GgmlType::Q5K),
        (GgmlType::Q4K, GgmlType::Q5_1),
        (GgmlType::Q8_0, GgmlType::Q8_0),
        (GgmlType::Q6K, GgmlType::Q6K),
    ] {
        let case = format!("{gate_format:?} gate/up, {down_format:?} down");
        let gate = upload(&weights_of(gate_format, E * FF * HIDDEN, 101));
        let up = upload(&weights_of(gate_format, E * FF * HIDDEN, 102));
        let down = upload(&weights_of(down_format, E * HIDDEN * FF, 103));
        // The separate launches.
        let mut gate_e = stream.alloc::<f32>(U * FF).unwrap();
        let launched = k::mmq_q8_moe_gated_vec(
            &stream,
            QuantSlice::new(gate.as_slice(), gate_format),
            QuantSlice::new(up.as_slice(), gate_format),
            q.as_slice(),
            ids.slice(0..U),
            gate_e.as_mut_slice(),
            FF as u32,
            HIDDEN as u32,
            1,
            E as u32,
            U as u32,
            scratch.as_mut_slice(),
            SCRATCH,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{case}: gated");
        let mut down_e = stream.alloc::<f32>(U * HIDDEN).unwrap();
        let launched = k::mmq_moe_vec(
            &stream,
            QuantSlice::new(down.as_slice(), down_format),
            gate_e.as_slice(),
            ids.slice(0..U),
            down_e.as_mut_slice(),
            HIDDEN as u32,
            FF as u32,
            U as u32,
            E as u32,
            1,
            scratch.as_mut_slice(),
            SCRATCH,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{case}: down");
        // The fused pair.
        let mut fused_gate = stream.alloc::<f32>(U * FF).unwrap();
        let mut fused_down = stream.alloc::<f32>(U * HIDDEN).unwrap();
        let need = k::moe_gated_down_vec_scratch(U, FF);
        let launched = k::mmq_moe_gated_down_vec(
            &stream,
            QuantSlice::new(gate.as_slice(), gate_format),
            QuantSlice::new(up.as_slice(), gate_format),
            q.as_slice(),
            ids.slice(0..U),
            fused_gate.as_mut_slice(),
            QuantSlice::new(down.as_slice(), down_format),
            fused_down.as_mut_slice(),
            FF as u32,
            HIDDEN as u32,
            E as u32,
            U as u32,
            counters.as_mut_slice(),
            scratch.slice_mut(0..need),
            need,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "{case}: fused");
        let bits = |buffer: &gufo_hip::DeviceBuffer<f32>, len: usize| {
            let mut host = vec![0f32; len];
            stream.download(buffer.as_slice(), &mut host).unwrap();
            host
        };
        let (want_gate, got_gate) = (bits(&gate_e, U * FF), bits(&fused_gate, U * FF));
        let (want_down, got_down) = (bits(&down_e, U * HIDDEN), bits(&fused_down, U * HIDDEN));
        assert!(
            want_down.iter().all(|v| v.is_finite())
                && want_down.chunks(HIDDEN).all(|row| row.iter().any(|&v| v != 0.0)),
            "{case}: a slot's separate down row is zero or not finite"
        );
        let differs =
            |a: &[f32], b: &[f32]| a.iter().zip(b).position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(differs(&got_gate, &want_gate), None, "{case}: gate/up rows");
        assert_eq!(differs(&got_down, &want_down), None, "{case}: down rows");
        let mut left = vec![1u32; U * FF / 32];
        stream.download(counters.as_slice(), &mut left).unwrap();
        assert!(left.iter().all(|&c| c == 0), "{case}: the counters were not left zero");
    }
}
