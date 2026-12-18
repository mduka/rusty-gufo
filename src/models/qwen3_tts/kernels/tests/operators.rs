//! The device predictor's and the decode graphs' kernels against the launches
//! they replace (Gufo's `talker_hip_prefill_test.cpp`, #1783 and #1794): the
//! indirect-position attention and q/k norm with rotation equal the direct
//! launches bit for bit, the projected-embedding lookup equals the BF16 bias
//! output, the precomputed projection equals the BF16 GEMV plus bias, the
//! fused SwiGLU GEMV equals the separate kernels, the device sampler
//! picks the host sampler's token, and the batched q/k norm with rotation
//! and attention of continuous batching (#1808) equal standalone launches
//! per slot, and the talker's BF16 KV prefix snapshots (#1781) restore the
//! saved positions bit for bit.
//! cargo test -p gufo-qwen3-tts-kernels --features gpu --test operators

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{
    Bf16, DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, Launch, Stream,
};
use gufo_qwen3_tts_kernels as k;

/// `Bf16`: round to nearest even, as the test's reference does.
fn bf16(value: f32) -> f32 {
    let mut bits = value.to_bits();
    bits = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    f32::from_bits(bits & 0xffff_0000)
}

fn bf16_bits(value: f32) -> u16 {
    (bf16(value).to_bits() >> 16) as u16
}

fn device<T: DeviceCopy>(stream: &Stream, values: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(values.len()).unwrap();
    stream.upload(values, buffer.as_mut_slice()).unwrap();
    buffer
}

fn bf16_device(stream: &Stream, bits: &[u16]) -> DeviceBuffer<Bf16> {
    let mut buffer = stream.alloc::<Bf16>(bits.len()).unwrap();
    stream.upload_bytes(&bytes_of(bits), buffer.as_mut_slice()).unwrap();
    buffer
}

fn bytes_of(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn read<T: DeviceCopy + Default + Clone>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut host = vec![T::default(); buffer.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host
}

fn read_bf16(stream: &Stream, buffer: &DeviceBuffer<Bf16>) -> Vec<u16> {
    let mut bytes = vec![0u8; buffer.len() * 2];
    stream.download_bytes(buffer.as_slice(), &mut bytes).unwrap();
    bytes.as_chunks::<2>().0.iter().map(|&pair| u16::from_le_bytes(pair)).collect()
}

fn position(stream: &Stream, value: u32, bound: u32) -> DeviceIndices {
    let mut indices = stream.alloc_indices(1, bound).unwrap();
    stream.upload_indices(&[value], &mut indices).unwrap();
    indices
}

const WIDTH: usize = 128;
const TOKENS: usize = 65;
const HEADS: usize = 2;

/// Indirect-position q/k norm with rotation and attention equal the direct
/// launches bit for bit in both thread-count regimes (contexts up to 32 and
/// beyond).
#[test]
fn indirect_positions_match_direct_launches() {
    let stream = Stream::new().unwrap();
    let mut input = vec![0.0f32; WIDTH];
    let mut weight = vec![0.0f32; WIDTH];
    for d in 0..WIDTH {
        input[d] = ((d % 13) as f32 - 6.0) / 8.0;
        weight[d] = 0.5 + (d % 7) as f32 / 8.0;
    }
    let device_weight = device(&stream, &weight);

    let mut queries = vec![0.0f32; TOKENS * HEADS * WIDTH];
    let mut keys = vec![0.0f32; TOKENS * WIDTH];
    let mut values = vec![0.0f32; TOKENS * WIDTH];
    for p in 0..TOKENS {
        for d in 0..WIDTH {
            keys[p * WIDTH + d] = (((p + d) % 17) as f32 - 8.0) / 16.0;
            values[p * WIDTH + d] = (((p * 3 + d) % 23) as f32 - 11.0) / 16.0;
            for h in 0..HEADS {
                queries[(p * HEADS + h) * WIDTH + d] = (((d + h) % 11) as f32 - 5.0) / 8.0;
            }
        }
    }
    let q = device(&stream, &queries);
    let kk = device(&stream, &keys);
    let v = device(&stream, &values);
    let mut kc = device(&stream, &vec![0.0f32; keys.len()]);
    let mut vc = device(&stream, &vec![0.0f32; values.len()]);
    let mut output = stream.alloc::<Bf16>(queries.len()).unwrap();
    k::bf16_attention(
        &stream,
        q.as_slice(),
        kk.as_slice(),
        v.as_slice(),
        kc.as_mut_slice(),
        vc.as_mut_slice(),
        output.as_mut_slice(),
        0,
        0,
        TOKENS,
        TOKENS,
        HEADS,
        1,
        WIDTH,
        false,
    )
    .unwrap();
    let actual = read_bf16(&stream, &output);
    let mut last = stream.alloc::<Bf16>(HEADS * WIDTH).unwrap();
    for p in [0usize, 15, 31, 64] {
        let shared_capacity = if p < 32 { 32 } else { TOKENS };
        let device_position = position(&stream, p as u32, shared_capacity as u32);
        k::bf16_attention_indirect_pos(
            &stream,
            q.slice(p * HEADS * WIDTH..(p + 1) * HEADS * WIDTH),
            kk.slice(p * WIDTH..(p + 1) * WIDTH),
            v.slice(p * WIDTH..(p + 1) * WIDTH),
            kc.as_mut_slice(),
            vc.as_mut_slice(),
            last.as_mut_slice(),
            0,
            device_position.view(),
            shared_capacity,
            TOKENS,
            HEADS,
            1,
            WIDTH,
            true,
        )
        .unwrap();
        assert_eq!(
            read_bf16(&stream, &last),
            actual[p * HEADS * WIDTH..(p + 1) * HEADS * WIDTH],
            "indirect-position attention matches direct causal prefill at {p}"
        );

        let mut direct =
            [device(&stream, &input), device(&stream, &input), device(&stream, &input)];
        let mut indirect =
            [device(&stream, &input), device(&stream, &input), device(&stream, &input)];
        let [dq, dk, dv] = &mut direct;
        let routes = [
            k::bf16_qk_norm_rope(
                &stream,
                dq.as_mut_slice(),
                dk.as_mut_slice(),
                dv.as_mut_slice(),
                Some(device_weight.as_slice()),
                Some(device_weight.as_slice()),
                1,
                1,
                1,
                WIDTH as u32,
                p as u32,
                10000.0,
                1e-6,
                None,
                None,
                0,
                0,
            )
            .unwrap(),
            {
                let [iq, ik, iv] = &mut indirect;
                let device_position = position(&stream, p as u32, TOKENS as u32);
                k::bf16_qk_norm_rope_indirect_pos(
                    &stream,
                    iq.as_mut_slice(),
                    ik.as_mut_slice(),
                    iv.as_mut_slice(),
                    Some(device_weight.as_slice()),
                    Some(device_weight.as_slice()),
                    1,
                    1,
                    WIDTH as u32,
                    device_position.view(),
                    10000.0,
                    1e-6,
                    None,
                    None,
                    0,
                    TOKENS as u32,
                )
                .unwrap()
            },
        ];
        assert!(routes.iter().all(|route| matches!(route, Launch::Launched)));
        for (name, (a, b)) in ["q", "k", "v"].iter().zip(direct.iter().zip(&indirect)) {
            let (a, b) = (read(&stream, a), read(&stream, b));
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "indirect-position QK norm/RoPE matches direct launch: {name} at {p}"
            );
        }
    }
}

/// The BF16 bias output looked up through a device code, and the
/// precomputed projection against the BF16 GEMV followed by the bias.
#[test]
fn projected_embeddings_match_the_projection() {
    let stream = Stream::new().unwrap();
    const VOCAB: usize = 6;
    const DIM: usize = 128;
    let bias: Vec<u16> = (0..DIM).map(|d| bf16_bits(((d % 9) as f32 - 4.0) / 8.0)).collect();
    let raw: Vec<f32> = (0..VOCAB * DIM)
        .map(|i| {
            let (v, d) = (i / DIM, i % DIM);
            (((v * 13 + d) % 21) as f32 - 10.0) / 4.0
        })
        .collect();
    let d_raw = device(&stream, &raw);
    let d_bias = bf16_device(&stream, &bias);
    let mut table = bf16_device(&stream, &vec![0u16; VOCAB * DIM]);
    k::bf16_bias_to_bf16(
        &stream,
        d_raw.as_slice(),
        d_bias.as_slice(),
        table.as_mut_slice(),
        VOCAB,
        DIM,
    )
    .unwrap();
    let code = position(&stream, 4, VOCAB as u32);
    let mut row = device(&stream, &vec![0.0f32; DIM]);
    k::projected_predictor_lookup_indirect(
        &stream,
        table.as_slice(),
        code.view(),
        VOCAB as u32,
        row.as_mut_slice(),
        DIM,
    )
    .unwrap();
    let row = read(&stream, &row);
    for d in 0..DIM {
        let bias = f32::from_bits(u32::from(bias[d]) << 16);
        assert_eq!(
            row[d].to_bits(),
            bf16(raw[4 * DIM + d] + bias).to_bits(),
            "indirect projected lookup matches BF16 bias output"
        );
    }

    const PROJ_VOCAB: usize = 37;
    const PROJ_ROWS: usize = 64;
    const PROJ_COLS: usize = 2048;
    let pw: Vec<u16> =
        (0..PROJ_ROWS * PROJ_COLS).map(|i| bf16_bits(((i % 19) as f32 - 9.0) / 16.0)).collect();
    let pb: Vec<u16> = (0..PROJ_ROWS).map(|i| bf16_bits(((i % 11) as f32 - 5.0) / 8.0)).collect();
    let pt: Vec<u16> =
        (0..PROJ_VOCAB * PROJ_COLS).map(|i| bf16_bits(((i % 17) as f32 - 8.0) / 16.0)).collect();
    let (d_pw, d_pb, d_pt) =
        (bf16_device(&stream, &pw), bf16_device(&stream, &pb), bf16_device(&stream, &pt));
    let mut precomputed = bf16_device(&stream, &vec![0u16; PROJ_VOCAB * PROJ_ROWS]);
    let route = k::precompute_projected_embeddings(
        &stream,
        d_pw.as_slice(),
        d_pb.as_slice(),
        d_pt.as_slice(),
        precomputed.as_mut_slice(),
        PROJ_VOCAB,
        PROJ_ROWS,
        PROJ_COLS,
    )
    .unwrap();
    assert!(matches!(route, Launch::Launched), "launch exact projected embedding precomputation");
    let precomputed = read_bf16(&stream, &precomputed);
    for check in [0usize, 3, 31, 32, 36] {
        let mut gemv = device(&stream, &vec![0.0f32; PROJ_ROWS]);
        let route = k::bf16_gemv(
            &stream,
            d_pw.as_slice(),
            d_pt.slice(check * PROJ_COLS..(check + 1) * PROJ_COLS),
            gemv.as_mut_slice(),
            1,
            PROJ_ROWS,
            PROJ_COLS,
        )
        .unwrap();
        assert!(matches!(route, Launch::Launched), "launch reference BF16 GEMV");
        k::bf16_bias_in_place(&stream, d_pb.as_slice(), gemv.as_mut_slice(), 1, PROJ_ROWS).unwrap();
        let reference = read(&stream, &gemv);
        for r in 0..PROJ_ROWS {
            assert_eq!(
                precomputed[check * PROJ_ROWS + r],
                bf16_bits(reference[r]),
                "precomputed projected embedding must match GEMV+bias bit-for-bit"
            );
        }
    }
}

/// The fused gate/up GEMV with SwiGLU equals the grouped GEMV followed by
/// the SwiGLU kernel bit for bit, for every batch width and both load widths
/// (Gufo #1794). The BF16 rounding hides most last-bit f32 differences, so
/// this guards indexing, the gate and up roles and the activation; the
/// waveform replay covers the summation order. Gufo's check that an output
/// aliasing the input is refused has no counterpart: the borrows exclude it.
#[test]
fn the_fused_swiglu_gemv_matches_the_separate_kernels() {
    let stream = Stream::new().unwrap();
    let mut state = 0x9e37_79b9u32;
    let mut next_value = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let unit = (state >> 8) as f32 / 16_777_216.0;
        let scale = 2.0f32.powi((state % 9) as i32 - 4);
        bf16_bits((unit - 0.5) * scale)
    };
    // 2048 columns take 16-byte loads; 2044 only divide into 8-byte loads.
    for columns in [2048usize, 2044] {
        const ROWS: usize = 96;
        let gate_weights: Vec<u16> = (0..ROWS * columns).map(|_| next_value()).collect();
        let up_weights: Vec<u16> = (0..ROWS * columns).map(|_| next_value()).collect();
        let inputs: Vec<u16> = (0..4 * columns).map(|_| next_value()).collect();
        let (d_gate_w, d_up_w, d_in) = (
            bf16_device(&stream, &gate_weights),
            bf16_device(&stream, &up_weights),
            bf16_device(&stream, &inputs),
        );
        for batch in 1..=4 {
            let count = batch * ROWS;
            let inputs = d_in.slice(0..batch * columns);
            let mut gate = device(&stream, &vec![0.0f32; count]);
            let mut up = device(&stream, &vec![0.0f32; count]);
            let mut reference = bf16_device(&stream, &vec![0u16; count]);
            let mut fused = bf16_device(&stream, &vec![0u16; count]);
            let route = k::bf16_gemv_grouped(
                &stream,
                d_gate_w.as_slice(),
                gate.as_mut_slice(),
                ROWS,
                d_up_w.as_slice(),
                up.as_mut_slice(),
                ROWS,
                None,
                None,
                0,
                inputs,
                batch,
                columns,
            )
            .unwrap();
            assert!(matches!(route, Launch::Launched), "launch reference grouped gate/up GEMV");
            k::bf16_swiglu(
                &stream,
                gate.as_slice(),
                up.as_slice(),
                None,
                Some(reference.as_mut_slice()),
                count,
            )
            .unwrap();
            let route = k::bf16_gemv_swiglu(
                &stream,
                d_gate_w.as_slice(),
                d_up_w.as_slice(),
                inputs,
                fused.as_mut_slice(),
                batch,
                ROWS,
                columns,
            )
            .unwrap();
            assert!(matches!(route, Launch::Launched), "launch fused gate/up GEMV with SwiGLU");
            assert_eq!(
                read_bf16(&stream, &fused),
                read_bf16(&stream, &reference),
                "fused SwiGLU GEMV must match grouped GEMV+SwiGLU bit-for-bit: {columns} columns, batch {batch}"
            );
        }
    }
}

/// `SampleCodec` as the test's reference writes it: greedy, or top-k
/// keeping boundary ties, then top-p and the draw `u`.
fn cpu_sample(
    scores: &[f32],
    top_k: u32,
    top_p: f32,
    temperature: f32,
    sample: bool,
    u: f64,
) -> u32 {
    let mut candidates: Vec<(u32, f32)> =
        scores.iter().enumerate().map(|(i, &score)| (i as u32, score)).collect();
    let higher = |a: &(u32, f32), b: &(u32, f32)| {
        if a.1 == b.1 {
            a.0.cmp(&b.0)
        } else if a.1 > b.1 {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Greater
        }
    };
    if !sample {
        return candidates.iter().min_by(|a, b| higher(a, b)).unwrap().0;
    }
    let top_k = top_k as usize;
    if top_k != 0 && top_k < candidates.len() {
        candidates.select_nth_unstable_by(top_k - 1, higher);
        let cut = candidates[top_k - 1].1;
        candidates.retain(|c| c.1 >= cut);
    }
    candidates.sort_by(higher);
    let max = f64::from(candidates[0].1);
    let weights: Vec<f64> = candidates
        .iter()
        .map(|c| ((f64::from(c.1) - max) / f64::from(temperature)).exp())
        .collect();
    let mut sum: f64 = weights.iter().sum();
    let mut kept = candidates.len();
    if top_p < 1.0 {
        let threshold = sum * f64::from(top_p);
        let mut cumulative = 0.0;
        kept = 0;
        loop {
            cumulative += weights[kept];
            kept += 1;
            if kept >= candidates.len() || cumulative >= threshold {
                break;
            }
        }
        sum = cumulative;
    }
    if kept <= 1 {
        return candidates[0].0;
    }
    let mut cp = 0.0;
    for i in 0..kept - 1 {
        cp += weights[i] / sum;
        if cp >= u {
            return candidates[i].0;
        }
    }
    candidates[kept - 1].0
}

/// The device sampler: greedy ties, top-k with boundary ties, nucleus
/// top-p, temperature, the full vocabulary (`top_k` 0) and the nonfinite
/// guard.
#[test]
fn the_device_sampler_matches_the_host_sampler() {
    let stream = Stream::new().unwrap();
    const VOCAB: u32 = 2048;
    let mut scores: Vec<f32> =
        (0..VOCAB).map(|i| bf16(-3.0 + ((i % 37) as f32 - 18.0) / 4.0)).collect();
    // Explicit boundary ties and a -0.0 / +0.0 tie.
    scores[17] = bf16(4.5);
    scores[42] = bf16(4.5);
    scores[100] = bf16(3.0);
    scores[200] = bf16(3.0);
    scores[300] = bf16(3.0);
    scores[400] = -0.0;
    scores[401] = 0.0;
    let d_scores = device(&stream, &scores);
    let mut out = stream.alloc_indices(1, VOCAB).unwrap();
    let mut nonfinite = device(&stream, &[0u32]);
    let configs: [(u32, f32, f32, bool); 5] = [
        (0, 1.0, 1.0, false),
        (3, 1.0, 0.8, true),
        (50, 1.0, 0.9, true),
        (30, 0.85, 0.7, true),
        (0, 0.9, 1.0, true),
    ];
    let mut sample = |scores: &DeviceBuffer<f32>,
                      (top_k, top_p, temperature, sample): (u32, f32, f32, bool),
                      u: f64|
     -> (u32, u32) {
        let params =
            device(&stream, &[top_k, top_p.to_bits(), temperature.to_bits(), u32::from(sample)]);
        let uniform = device(&stream, &[u.to_bits()]);
        stream.fill_bytes(nonfinite.as_mut_slice(), 0).unwrap();
        let route = k::sample_predictor_token(
            &stream,
            scores.as_slice(),
            VOCAB,
            true,
            params.as_slice(),
            uniform.as_slice(),
            out.view_mut(),
            nonfinite.as_mut_slice(),
        )
        .unwrap();
        assert!(matches!(route, Launch::Launched), "launch GPU predictor sampler");
        let mut token = [0u32];
        stream.download(out.view().values(), &mut token).unwrap();
        (token[0], read(&stream, &nonfinite)[0])
    };
    for config in configs {
        for u in [0.01, 0.23, 0.51, 0.79, 0.98] {
            let (token, flag) = sample(&d_scores, config, u);
            assert_eq!(flag, 0, "finite logits must not flag error");
            let (top_k, top_p, temperature, sampled) = config;
            assert_eq!(
                token,
                cpu_sample(&scores, top_k, top_p, temperature, sampled, u),
                "GPU predictor sampler must match CPU SampleCodec: {config:?} u={u}"
            );
        }
    }
    scores[1234] = f32::NAN;
    let d_nan = device(&stream, &scores);
    let (_, flag) = sample(&d_nan, (50, 1.0, 0.9, true), 0.5);
    assert_ne!(flag, 0, "NaN logit must set nonfinite flag");
}

/// A value in [-1, 1) from `seed`, the same on every run.
fn pseudo(seed: usize) -> f32 {
    (seed.wrapping_mul(2_654_435_761) % 1000) as f32 / 500.0 - 1.0
}

/// The batched q/k norm with rotation and attention equal standalone
/// launches per slot bit for bit (Gufo #1808): slots at their own positions
/// and capacities, one and two rows per slot, slots of short and long
/// contexts in one launch (128 and 256 threads alone, wave dot products
/// from 64 positions).
#[test]
fn batched_slots_match_standalone_launches() {
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const DIM: usize = 128;
    const LAYERS: usize = 2;
    const LAYER: usize = 1;
    let stream = Stream::new().unwrap();
    let weight: Vec<f32> = (0..DIM).map(|d| 0.5 + (d % 7) as f32 / 8.0).collect();
    let weight = device(&stream, &weight);
    let shapes: [(&[usize], usize); 4] = [
        (&[12], 1),
        (&[0, 3, 40, 70], 2),
        (&[5, 0, 31, 63, 64, 100, 7, 200], 1),
        (&[30, 2, 15], 2),
    ];
    for (positions, tokens) in shapes {
        let slots = positions.len();
        let capacities: Vec<usize> = positions.iter().map(|&p| p + tokens + 3 * (p % 2)).collect();
        let rows = slots * tokens;
        let queries: Vec<f32> = (0..rows * HEADS * DIM).map(|i| pseudo(i + 1)).collect();
        let keys: Vec<f32> = (0..rows * KV_HEADS * DIM).map(|i| pseudo(i + 7)).collect();
        let values: Vec<f32> = (0..rows * KV_HEADS * DIM).map(|i| pseudo(i + 13)).collect();
        let cache = |slot: usize, salt: usize| -> Vec<f32> {
            (0..LAYERS * KV_HEADS * capacities[slot] * DIM)
                .map(|i| bf16(pseudo(i * 3 + slot * 31 + salt)))
                .collect()
        };

        // Each slot alone.
        let mut expected = Vec::new();
        for slot in 0..slots {
            let range = |width: usize| slot * tokens * width..(slot + 1) * tokens * width;
            let mut q = device(&stream, &queries[range(HEADS * DIM)]);
            let mut kk = device(&stream, &keys[range(KV_HEADS * DIM)]);
            let mut v = device(&stream, &values[range(KV_HEADS * DIM)]);
            let mut kc = device(&stream, &cache(slot, 0));
            let mut vc = device(&stream, &cache(slot, 1));
            let route = k::bf16_qk_norm_rope(
                &stream,
                q.as_mut_slice(),
                kk.as_mut_slice(),
                v.as_mut_slice(),
                Some(weight.as_slice()),
                Some(weight.as_slice()),
                tokens,
                HEADS as u32,
                KV_HEADS as u32,
                DIM as u32,
                positions[slot] as u32,
                1e6,
                1e-6,
                Some(kc.as_mut_slice()),
                Some(vc.as_mut_slice()),
                LAYER as u32,
                capacities[slot] as u32,
            )
            .unwrap();
            assert!(matches!(route, Launch::Launched));
            let mut output = stream.alloc::<Bf16>(tokens * HEADS * DIM).unwrap();
            k::bf16_attention(
                &stream,
                q.as_slice(),
                kk.as_slice(),
                v.as_slice(),
                kc.as_mut_slice(),
                vc.as_mut_slice(),
                output.as_mut_slice(),
                LAYER,
                positions[slot],
                tokens,
                capacities[slot],
                HEADS,
                KV_HEADS,
                DIM,
                true,
            )
            .unwrap();
            expected.push((
                read(&stream, &q),
                read(&stream, &kk),
                read(&stream, &v),
                read(&stream, &kc),
                read(&stream, &vc),
                read_bf16(&stream, &output),
            ));
        }

        // Every slot in one launch each.
        let mut q = device(&stream, &queries);
        let mut kk = device(&stream, &keys);
        let mut v = device(&stream, &values);
        let mut key_caches: Vec<DeviceBuffer<f32>> =
            (0..slots).map(|slot| device(&stream, &cache(slot, 0))).collect();
        let mut value_caches: Vec<DeviceBuffer<f32>> =
            (0..slots).map(|slot| device(&stream, &cache(slot, 1))).collect();
        let slot_positions: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
        let slot_capacities: Vec<u32> = capacities.iter().map(|&c| c as u32).collect();
        {
            let mut key_views: Vec<DeviceSliceMut<'_, f32>> =
                key_caches.iter_mut().map(DeviceBuffer::as_mut_slice).collect();
            let mut value_views: Vec<DeviceSliceMut<'_, f32>> =
                value_caches.iter_mut().map(DeviceBuffer::as_mut_slice).collect();
            let route = k::bf16_qk_norm_rope_batched(
                &stream,
                q.as_mut_slice(),
                kk.as_mut_slice(),
                v.as_mut_slice(),
                weight.as_slice(),
                weight.as_slice(),
                &mut key_views,
                &mut value_views,
                &slot_positions,
                &slot_capacities,
                slots as u32,
                tokens as u32,
                HEADS as u32,
                KV_HEADS as u32,
                DIM as u32,
                1e6,
                1e-6,
                LAYER as u32,
            )
            .unwrap();
            assert!(matches!(route, Launch::Launched));
        }
        let mut output = stream.alloc::<Bf16>(rows * HEADS * DIM).unwrap();
        {
            let key_views: Vec<DeviceSlice<'_, f32>> =
                key_caches.iter().map(DeviceBuffer::as_slice).collect();
            let value_views: Vec<DeviceSlice<'_, f32>> =
                value_caches.iter().map(DeviceBuffer::as_slice).collect();
            k::bf16_attention_batched(
                &stream,
                q.as_slice(),
                output.as_mut_slice(),
                &key_views,
                &value_views,
                &slot_positions,
                &slot_capacities,
                slots as u32,
                tokens as u32,
                LAYER,
                HEADS,
                KV_HEADS,
                DIM,
            )
            .unwrap();
        }
        let (q, kk, v, output) =
            (read(&stream, &q), read(&stream, &kk), read(&stream, &v), read_bf16(&stream, &output));
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        for (slot, (eq, ek, ev, ekc, evc, eo)) in expected.iter().enumerate() {
            let range = |width: usize| slot * tokens * width..(slot + 1) * tokens * width;
            let at = format!("slot {slot} of {positions:?} with {tokens} rows");
            assert!(same(&q[range(HEADS * DIM)], eq), "q: {at}");
            assert!(same(&kk[range(KV_HEADS * DIM)], ek), "k: {at}");
            assert!(same(&v[range(KV_HEADS * DIM)], ev), "v: {at}");
            assert!(same(&read(&stream, &key_caches[slot]), ekc), "key cache: {at}");
            assert!(same(&read(&stream, &value_caches[slot]), evc), "value cache: {at}");
            assert_eq!(&output[range(HEADS * DIM)], &eo[..], "attention: {at}");
        }
    }
}

/// The BF16 KV prefix snapshot restores the saved positions bit for bit and
/// writes no other position (Gufo #1781's round trip in
/// `talker_hip_prefill_test.cpp`).
#[test]
fn kv_prefix_snapshots_round_trip_bit_for_bit() {
    const TOTAL_HEADS: usize = 4;
    const CAPACITY: usize = 32;
    const SNAPSHOT_TOKENS: usize = 11;
    const COPY_TOKENS: usize = 7;
    const DIM: usize = 128;
    let stream = Stream::new().unwrap();
    let mut keys = vec![0.0f32; TOTAL_HEADS * CAPACITY * DIM];
    let mut values = vec![0.0f32; TOTAL_HEADS * CAPACITY * DIM];
    for head in 0..TOTAL_HEADS {
        for position in 0..SNAPSHOT_TOKENS {
            for d in 0..DIM {
                let index = (head * CAPACITY + position) * DIM + d;
                keys[index] = bf16((((head + position * 3 + d) % 29) as i32 - 14) as f32 / 8.0);
                values[index] =
                    bf16((((head * 5 + position + d * 2) % 31) as i32 - 15) as f32 / 8.0);
            }
        }
    }
    let key_cache = device(&stream, &keys);
    let value_cache = device(&stream, &values);
    let snapshot_len = TOTAL_HEADS * SNAPSHOT_TOKENS * DIM;
    let mut snapshot_key = bf16_device(&stream, &vec![0; snapshot_len]);
    let mut snapshot_value = bf16_device(&stream, &vec![0; snapshot_len]);
    k::save_kv_prefix_bf16(
        &stream,
        key_cache.as_slice(),
        value_cache.as_slice(),
        snapshot_key.as_mut_slice(),
        snapshot_value.as_mut_slice(),
        TOTAL_HEADS,
        CAPACITY,
        SNAPSHOT_TOKENS,
        DIM,
    )
    .unwrap();
    let mut restored_key = device(&stream, &vec![-99.0f32; keys.len()]);
    let mut restored_value = device(&stream, &vec![-99.0f32; values.len()]);
    k::restore_kv_prefix_bf16(
        &stream,
        snapshot_key.as_slice(),
        snapshot_value.as_slice(),
        restored_key.as_mut_slice(),
        restored_value.as_mut_slice(),
        TOTAL_HEADS,
        CAPACITY,
        SNAPSHOT_TOKENS,
        COPY_TOKENS,
        DIM,
    )
    .unwrap();
    let restored_key = read(&stream, &restored_key);
    let restored_value = read(&stream, &restored_value);
    for head in 0..TOTAL_HEADS {
        for position in 0..CAPACITY {
            for d in 0..DIM {
                let index = (head * CAPACITY + position) * DIM + d;
                if position < COPY_TOKENS {
                    assert_eq!(restored_key[index].to_bits(), keys[index].to_bits(), "key {index}");
                    assert_eq!(
                        restored_value[index].to_bits(),
                        values[index].to_bits(),
                        "value {index}"
                    );
                } else {
                    assert_eq!(restored_key[index], -99.0, "key {index} untouched");
                    assert_eq!(restored_value[index], -99.0, "value {index} untouched");
                }
            }
        }
    }
}
