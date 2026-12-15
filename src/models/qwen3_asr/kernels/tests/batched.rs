//! The batched and graph decode kernels of Gufo #1812 against the batch-one
//! launches they replace (`CheckBatchedOps` of `text_decoder_hip_test.cpp`):
//! cargo test -p gufo-qwen3-asr-kernels --features gpu --test batched

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, Launch, Stream};
use gufo_qwen3_asr_kernels as k;

const SLOTS: usize = 8;

fn device<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn host<T: DeviceCopy + Default>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut values = vec![T::default(); buffer.len()];
    stream.download(buffer.as_slice(), &mut values).unwrap();
    values
}

fn bf16(x: f32) -> f32 {
    Bf16::from_f32(x).to_f32()
}

/// BF16 values from `seed`'s linear congruential sequence, in sixteenths
/// from -9/16 to 9/16.
fn fill_bf16(len: usize, seed: u32) -> Vec<Bf16> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            Bf16::from_f32((((state >> 24) % 19) as i32 - 9) as f32 / 16.0)
        })
        .collect()
}

/// Bit patterns, so that equal NaNs compare equal and signed zeros differ.
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn batched_decode_gemv_equals_batch_one_calls() {
    let stream = Stream::new().unwrap();
    const ROWS: [u32; 3] = [64, 48, 32];
    for columns in [512usize, 2048, 2360, 6144] {
        let seed = columns as u32;
        let weights: Vec<DeviceBuffer<Bf16>> = (0..3)
            .map(|t| {
                device(&stream, &fill_bf16(ROWS[t] as usize * columns, 101 * (t as u32 + 1) + seed))
            })
            .collect();
        let inputs = device(&stream, &fill_bf16(SLOTS * columns, 404 + seed));
        // Each row alone through the batch-one GEMV.
        let mut expected: Vec<Vec<f32>> = vec![Vec::new(); 3];
        for b in 0..SLOTS {
            let mut outputs: Vec<DeviceBuffer<f32>> =
                ROWS.iter().map(|&rows| stream.alloc::<f32>(rows as usize).unwrap()).collect();
            let [o0, o1, o2] = &mut outputs[..] else { unreachable!() };
            let launched = k::decode_gemv(
                &stream,
                weights[0].as_slice(),
                o0.as_mut_slice(),
                ROWS[0],
                Some(weights[1].as_slice()),
                Some(o1.as_mut_slice()),
                ROWS[1],
                Some(weights[2].as_slice()),
                Some(o2.as_mut_slice()),
                ROWS[2],
                inputs.slice(b * columns..(b + 1) * columns),
                columns,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched, "batch-one reference at {columns} columns");
            for (all, output) in expected.iter_mut().zip(&outputs) {
                all.extend(host(&stream, output));
            }
        }
        for batch in 2..=SLOTS {
            let mut outputs: Vec<DeviceBuffer<f32>> = ROWS
                .iter()
                .map(|&rows| stream.alloc::<f32>(batch * rows as usize).unwrap())
                .collect();
            let [o0, o1, o2] = &mut outputs[..] else { unreachable!() };
            let launched = k::decode_gemv_batched(
                &stream,
                weights[0].as_slice(),
                o0.as_mut_slice(),
                ROWS[0],
                Some(weights[1].as_slice()),
                Some(o1.as_mut_slice()),
                ROWS[1],
                Some(weights[2].as_slice()),
                Some(o2.as_mut_slice()),
                ROWS[2],
                inputs.slice(0..batch * columns),
                batch,
                columns,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched, "batch {batch} at {columns} columns");
            for (t, output) in outputs.iter().enumerate() {
                let rows = ROWS[t] as usize;
                assert_eq!(
                    bits(&host(&stream, output)),
                    bits(&expected[t][..batch * rows]),
                    "tensor {t}, batch {batch}, {columns} columns"
                );
            }
        }
    }
}

const LAYERS: usize = 3;
const TEST_LAYER: u32 = 2;
const HEADS: u32 = 4;
const KV_HEADS: u32 = 2;
const WIDTH: u32 = 128;
const CAPACITIES: [u32; SLOTS] = [16, 32, 48, 80, 96, 112, 128, 160];
// Positions below and above the 64 where batch-one attention changes route.
const POSITIONS: [u32; SLOTS] = [0, 1, 15, 62, 63, 64, 79, 95];
const MAX_SEQUENCE: u32 = 96;

fn cache_len(capacity: u32) -> usize {
    LAYERS * (KV_HEADS * capacity * WIDTH) as usize
}

#[test]
fn indirect_and_batched_attention_equal_batch_one_attention() {
    let stream = Stream::new().unwrap();
    let head_values = (HEADS * WIDTH) as usize;
    let queries: Vec<f32> =
        (0..SLOTS * head_values).map(|i| (((i * 7) % 13) as i32 - 6) as f32 / 8.0).collect();
    let queries = device(&stream, &queries);
    let mut keys = Vec::new();
    let mut values = Vec::new();
    let mut expected = Vec::new();
    let mut context = stream.alloc::<f32>(head_values).unwrap();
    for s in 0..SLOTS {
        let len = cache_len(CAPACITIES[s]);
        let k_cache: Vec<f32> =
            (0..len).map(|i| ((((i + s * 97) * 11) % 17) as i32 - 8) as f32 / 16.0).collect();
        let v_cache: Vec<f32> =
            (0..len).map(|i| ((((i + s * 53) * 13) % 19) as i32 - 9) as f32 / 16.0).collect();
        keys.push(device(&stream, &k_cache));
        values.push(device(&stream, &v_cache));
        let query = queries.slice(s * head_values..(s + 1) * head_values);
        let mut reference = stream.alloc::<Bf16>(head_values).unwrap();
        let decoded = k::decode_attention(
            &stream,
            query,
            keys[s].as_slice(),
            values[s].as_slice(),
            context.as_mut_slice(),
            Some(reference.as_mut_slice()),
            TEST_LAYER,
            POSITIONS[s],
            CAPACITIES[s],
            HEADS,
            KV_HEADS,
            WIDTH,
        )
        .unwrap();
        if decoded != Launch::Launched {
            k::batched_attention(
                &stream,
                query,
                keys[s].as_slice(),
                values[s].as_slice(),
                context.as_mut_slice(),
                Some(reference.as_mut_slice()),
                TEST_LAYER,
                POSITIONS[s],
                1,
                CAPACITIES[s],
                HEADS,
                KV_HEADS,
                WIDTH,
            )
            .unwrap();
        }
        let reference = host(&stream, &reference);

        // The graph's attention, reading the position from the device.
        let shared_capacity = CAPACITIES[s].min(128);
        let mut position = stream.alloc_indices(1, shared_capacity).unwrap();
        stream.upload_indices(&[POSITIONS[s]], &mut position).unwrap();
        let mut indirect = stream.alloc::<Bf16>(head_values).unwrap();
        let launched = k::decode_attention_indirect_pos(
            &stream,
            query,
            keys[s].as_slice(),
            values[s].as_slice(),
            context.as_mut_slice(),
            Some(indirect.as_mut_slice()),
            TEST_LAYER,
            position.view(),
            CAPACITIES[s],
            shared_capacity,
            HEADS,
            KV_HEADS,
            WIDTH,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        assert_eq!(host(&stream, &indirect), reference, "indirect attention of slot {s}");
        expected.extend(reference);
    }

    let mut context = stream.alloc::<f32>(SLOTS * head_values).unwrap();
    let mut output = stream.alloc::<Bf16>(SLOTS * head_values).unwrap();
    let key_views: Vec<_> = keys.iter().map(|cache| cache.as_slice()).collect();
    let value_views: Vec<_> = values.iter().map(|cache| cache.as_slice()).collect();
    let launched = k::attention_batched(
        &stream,
        queries.as_slice(),
        context.as_mut_slice(),
        Some(output.as_mut_slice()),
        &key_views,
        &value_views,
        &POSITIONS,
        &CAPACITIES,
        SLOTS as u32,
        TEST_LAYER,
        HEADS,
        KV_HEADS,
        WIDTH,
        MAX_SEQUENCE,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched);
    assert_eq!(host(&stream, &output), expected, "batched per-slot attention");

    // A position at or beyond a slot's capacity is refused before launch.
    let mut beyond = POSITIONS;
    beyond[0] = CAPACITIES[0];
    let error = k::attention_batched(
        &stream,
        queries.as_slice(),
        context.as_mut_slice(),
        None,
        &key_views,
        &value_views,
        &beyond,
        &CAPACITIES,
        SLOTS as u32,
        TEST_LAYER,
        HEADS,
        KV_HEADS,
        WIDTH,
        MAX_SEQUENCE,
    );
    assert!(error.is_err(), "{error:?}");
}

#[test]
fn indirect_and_batched_qk_norm_rope_equal_batch_one() {
    const THETA: f32 = 1_000_000.0;
    const EPS: f32 = 1.0e-6;
    let stream = Stream::new().unwrap();
    let width = WIDTH as usize;
    let q_norm: Vec<f32> = (0..width).map(|d| bf16(0.75 + (d % 9) as f32 * 0.0625)).collect();
    let k_norm: Vec<f32> = (0..width).map(|d| bf16(0.5 + (d % 11) as f32 * 0.0625)).collect();
    let (q_norm, k_norm) = (device(&stream, &q_norm), device(&stream, &k_norm));
    let q_values = (HEADS * WIDTH) as usize;
    let kv_values = (KV_HEADS * WIDTH) as usize;
    let q_in: Vec<f32> =
        (0..SLOTS * q_values).map(|i| (((i * 5) % 19) as i32 - 9) as f32 / 8.0).collect();
    let k_in: Vec<f32> =
        (0..SLOTS * kv_values).map(|i| (((i * 7) % 23) as i32 - 11) as f32 / 8.0).collect();
    let v_in: Vec<f32> =
        (0..SLOTS * kv_values).map(|i| (((i * 3) % 17) as i32 - 8) as f32 / 8.0).collect();

    let mut expected_q = Vec::new();
    let mut expected_k = Vec::new();
    let mut expected_v = Vec::new();
    let mut expected_caches = Vec::new();
    for s in 0..SLOTS {
        let len = cache_len(CAPACITIES[s]);
        let rows = |all: &[f32], width: usize| all[s * width..(s + 1) * width].to_vec();
        // Batch one at the slot's position.
        let mut q = device(&stream, &rows(&q_in, q_values));
        let mut key = device(&stream, &rows(&k_in, kv_values));
        let mut value = device(&stream, &rows(&v_in, kv_values));
        let mut k_cache = device(&stream, &vec![-7.25f32; len]);
        let mut v_cache = device(&stream, &vec![3.5f32; len]);
        let launched = k::qk_norm_rope(
            &stream,
            q.as_mut_slice(),
            key.as_mut_slice(),
            value.as_mut_slice(),
            q_norm.as_slice(),
            k_norm.as_slice(),
            1,
            HEADS,
            KV_HEADS,
            WIDTH,
            POSITIONS[s],
            THETA,
            EPS,
            Some(k_cache.as_mut_slice()),
            Some(v_cache.as_mut_slice()),
            TEST_LAYER,
            CAPACITIES[s],
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        let reference = [&q, &key, &value, &k_cache, &v_cache].map(|buffer| host(&stream, buffer));

        // The graph's variant, reading the position from the device.
        let mut position = stream.alloc_indices(1, CAPACITIES[s]).unwrap();
        stream.upload_indices(&[POSITIONS[s]], &mut position).unwrap();
        let mut q = device(&stream, &rows(&q_in, q_values));
        let mut key = device(&stream, &rows(&k_in, kv_values));
        let mut value = device(&stream, &rows(&v_in, kv_values));
        let mut k_cache = device(&stream, &vec![-7.25f32; len]);
        let mut v_cache = device(&stream, &vec![3.5f32; len]);
        let launched = k::qk_norm_rope_indirect_pos(
            &stream,
            q.as_mut_slice(),
            key.as_mut_slice(),
            value.as_mut_slice(),
            q_norm.as_slice(),
            k_norm.as_slice(),
            HEADS,
            KV_HEADS,
            WIDTH,
            position.view(),
            THETA,
            EPS,
            Some(k_cache.as_mut_slice()),
            Some(v_cache.as_mut_slice()),
            TEST_LAYER,
            CAPACITIES[s],
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        let indirect = [&q, &key, &value, &k_cache, &v_cache].map(|buffer| host(&stream, buffer));
        for (got, want) in indirect.iter().zip(&reference) {
            assert_eq!(bits(got), bits(want), "indirect q/k norm and RoPE of slot {s}");
        }
        let [q, key, value, k_cache, v_cache] = reference;
        expected_q.extend(q);
        expected_k.extend(key);
        expected_v.extend(value);
        expected_caches.push((k_cache, v_cache));
    }

    let mut q = device(&stream, &q_in);
    let mut key = device(&stream, &k_in);
    let mut value = device(&stream, &v_in);
    let mut k_caches: Vec<_> =
        CAPACITIES.iter().map(|&c| device(&stream, &vec![-7.25f32; cache_len(c)])).collect();
    let mut v_caches: Vec<_> =
        CAPACITIES.iter().map(|&c| device(&stream, &vec![3.5f32; cache_len(c)])).collect();
    {
        let mut key_views: Vec<_> = k_caches.iter_mut().map(|c| c.as_mut_slice()).collect();
        let mut value_views: Vec<_> = v_caches.iter_mut().map(|c| c.as_mut_slice()).collect();
        let launched = k::qk_norm_rope_batched(
            &stream,
            q.as_mut_slice(),
            key.as_mut_slice(),
            value.as_mut_slice(),
            q_norm.as_slice(),
            k_norm.as_slice(),
            HEADS,
            KV_HEADS,
            WIDTH,
            THETA,
            EPS,
            &mut key_views,
            &mut value_views,
            &POSITIONS,
            &CAPACITIES,
            SLOTS as u32,
            TEST_LAYER,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
    }
    assert_eq!(bits(&host(&stream, &q)), bits(&expected_q), "batched q");
    assert_eq!(bits(&host(&stream, &key)), bits(&expected_k), "batched k");
    assert_eq!(bits(&host(&stream, &value)), bits(&expected_v), "batched v");
    for (s, (k_cache, v_cache)) in expected_caches.iter().enumerate() {
        assert_eq!(bits(&host(&stream, &k_caches[s])), bits(k_cache), "key cache of slot {s}");
        assert_eq!(bits(&host(&stream, &v_caches[s])), bits(v_cache), "value cache of slot {s}");
    }
}
