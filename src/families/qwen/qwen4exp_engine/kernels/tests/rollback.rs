//! The batched verification rollback and the decode weight prefetch (Gufo
//! #1433). `restore_gdn_layers` restores every layer's recurrent state and
//! convolution history in one launch with the bits of `restore_gdn_state`
//! and a copy per layer, at every kept row count, and writes nothing else;
//! it launches nothing for a missing row or a misaligned address, so the
//! caller restores the layers one by one. `prefetch_ranges` reads weights on
//! a forked stream and writes nothing:
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test rollback

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceSlice, Event, Launch, Stream};
use gufo_qwen4exp_kernels as k;

const K_HEADS: usize = 16;
const V_HEADS: usize = 48;
const D: usize = 128;
/// The history of the four-tap convolution over q, k and v.
const CONV: usize = 3 * (2 * K_HEADS * D + V_HEADS * D);
const STATE: usize = V_HEADS * D * D;
/// An update row: keys, decays, betas and errors.
const UPDATE: usize = K_HEADS * D + V_HEADS * (D + 2);
const ROWS: usize = 7;
const GUARD: usize = 64;
const SENTINEL: f32 = 12345.0;

/// A deterministic value in `[low, high)`.
fn uniform(seed: &mut u32, low: f32, high: f32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    low + (*seed >> 8) as f32 / (1u32 << 24) as f32 * (high - low)
}

fn upload(stream: &Stream, host: &[f32]) -> DeviceBuffer<f32> {
    let mut buffer = stream.alloc::<f32>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

/// A buffer of `len` floats and a guard, every float `SENTINEL`.
fn guarded(stream: &Stream, len: usize) -> DeviceBuffer<f32> {
    upload(stream, &vec![SENTINEL; len + GUARD])
}

fn bits(stream: &Stream, buffer: &DeviceBuffer<f32>) -> Vec<u32> {
    let mut host = vec![0.0f32; buffer.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host.iter().map(|v| v.to_bits()).collect()
}

/// One layer's rollback rows: the full state after the first row, then the
/// update rows of the later ones, and the history after each row.
struct Layer {
    rows: Vec<DeviceBuffer<f32>>,
    histories: Vec<DeviceBuffer<f32>>,
}

fn layer(stream: &Stream, seed: &mut u32) -> Layer {
    let mut rows =
        vec![upload(stream, &(0..STATE).map(|_| uniform(seed, -1.0, 1.0)).collect::<Vec<_>>())];
    for _ in 1..ROWS {
        let mut row = Vec::with_capacity(UPDATE);
        row.extend((0..K_HEADS * D).map(|_| uniform(seed, -0.1, 0.1)));
        row.extend((0..V_HEADS).map(|_| uniform(seed, 0.5, 1.0)));
        row.extend((0..V_HEADS).map(|_| uniform(seed, 0.0, 1.0)));
        row.extend((0..V_HEADS * D).map(|_| uniform(seed, -1.0, 1.0)));
        rows.push(upload(stream, &row));
    }
    // Four floats more, for a misaligned view of a whole history.
    let histories = (0..ROWS)
        .map(|_| {
            upload(stream, &(0..CONV + 4).map(|_| uniform(seed, -1.0, 1.0)).collect::<Vec<_>>())
        })
        .collect();
    Layer { rows, histories }
}

/// Every layer restored with `keep` kept rows in one launch; `drop_row`
/// leaves that row out of the lists and `shift` offsets every history
/// source by that many floats.
fn batched(
    stream: &Stream,
    layers: &[Layer],
    keep: usize,
    drop_row: Option<usize>,
    shift: usize,
) -> (Launch, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut states: Vec<_> = layers.iter().map(|_| guarded(stream, STATE)).collect();
    let mut convs: Vec<_> = layers.iter().map(|_| guarded(stream, CONV)).collect();
    let first: Vec<_> = layers.iter().map(|l| l.rows[0].as_slice()).collect();
    let rest: Vec<Vec<Option<DeviceSlice<'_, f32>>>> = (1..ROWS)
        .map(|r| {
            layers
                .iter()
                .map(|l| (r < keep && drop_row != Some(r)).then(|| l.rows[r].as_slice()))
                .collect()
        })
        .collect();
    let sources: Vec<_> =
        layers.iter().map(|l| l.histories[keep - 1].slice(shift..shift + CONV)).collect();
    let launched = {
        let mut state_views: Vec<_> = states.iter_mut().map(|s| s.slice_mut(0..STATE)).collect();
        let mut conv_views: Vec<_> = convs.iter_mut().map(|c| c.slice_mut(0..CONV)).collect();
        k::restore_gdn_layers(
            stream,
            &mut state_views,
            &mut conv_views,
            &sources,
            &first,
            &rest[0],
            &rest[1],
            &rest[2],
            &rest[3],
            &rest[4],
            &rest[5],
            layers.len() as u32,
            keep as u32,
            K_HEADS as u32,
            V_HEADS as u32,
            CONV as u32,
        )
        .unwrap()
    };
    let states = states.iter().map(|s| bits(stream, s)).collect();
    let convs = convs.iter().map(|c| bits(stream, c)).collect();
    (launched, states, convs)
}

#[test]
fn batched_rollback_restores_every_layer_like_one_by_one() {
    let stream = Stream::new().unwrap();
    let mut seed = 0x51_0b_ac_c1;
    let layers: Vec<_> = (0..5).map(|_| layer(&stream, &mut seed)).collect();
    let sentinel = SENTINEL.to_bits();
    for keep in 1..=ROWS {
        // The C++ executor's per-layer route: restore_gdn_state and a copy.
        let mut expected_states = Vec::new();
        let mut expected_convs = Vec::new();
        for l in &layers {
            let mut state = guarded(&stream, STATE);
            let rest: Vec<_> = l.rows[1..keep].iter().map(DeviceBuffer::as_slice).collect();
            let launched = k::restore_gdn_state(
                &stream,
                state.slice_mut(0..STATE),
                l.rows[0].as_slice(),
                &rest,
                rest.len() as u32,
                keep as u32,
                K_HEADS as u32,
                V_HEADS as u32,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched);
            let mut conv = guarded(&stream, CONV);
            stream.copy(l.histories[keep - 1].slice(0..CONV), conv.slice_mut(0..CONV)).unwrap();
            expected_states.push(bits(&stream, &state));
            expected_convs.push(bits(&stream, &conv));
        }
        let (launched, states, convs) = batched(&stream, &layers, keep, None, 0);
        assert_eq!(launched, Launch::Launched, "keep {keep}");
        for (i, (state, expected)) in states.iter().zip(&expected_states).enumerate() {
            let first = state.iter().zip(expected).position(|(a, b)| a != b);
            assert_eq!(first, None, "layer {i}, keep {keep}: state differs");
        }
        for (i, (conv, expected)) in convs.iter().zip(&expected_convs).enumerate() {
            assert_eq!(conv, expected, "layer {i}, keep {keep}: history differs");
            assert!(conv[CONV..].iter().all(|&v| v == sentinel), "history guard");
        }
        for state in &states {
            assert!(state[STATE..].iter().all(|&v| v == sentinel), "state guard");
        }
    }
    // A row the kernel would read is missing, or a history source is not
    // 16-byte aligned: nothing is launched, nothing is written.
    let untouched = |states: &[Vec<u32>], convs: &[Vec<u32>]| {
        states.iter().chain(convs).all(|values| values.iter().all(|&v| v == sentinel))
    };
    let (launched, states, convs) = batched(&stream, &layers, 4, Some(3), 0);
    assert_eq!(launched, Launch::Unsupported, "a missing row");
    assert!(untouched(&states, &convs));
    let (launched, states, convs) = batched(&stream, &layers, 4, Some(5), 0);
    assert_eq!(launched, Launch::Launched, "a row past `keep` is not read");
    assert!(!untouched(&states, &convs));
    let (launched, states, convs) = batched(&stream, &layers, 4, None, 1);
    assert_eq!(launched, Launch::Unsupported, "a misaligned history source");
    assert!(untouched(&states, &convs));
}

/// The executor's use: frozen weights read on a stream forked off the one
/// that runs the pass, beside its work; nothing is written.
#[test]
fn prefetch_reads_frozen_weights_beside_the_pass() {
    let (stream, side) = (Stream::new().unwrap(), Stream::new().unwrap());
    let (start, done) = (Event::new().unwrap(), Event::new().unwrap());
    let len = 1 << 20;
    let host: Vec<u8> = (0..len).map(|i| (i * 7 % 251) as u8).collect();
    let mut buffer = stream.alloc::<u8>(len).unwrap();
    stream.upload(&host, buffer.as_mut_slice()).unwrap();
    let weights = buffer.freeze(&stream).unwrap();
    let fork = stream.fork(&side, &start, &done).unwrap();
    let launched = k::prefetch_ranges(
        fork.side(),
        weights.slice(0..len / 2),
        len / 2,
        Some(weights.slice(len / 2..len)),
        len / 2,
        None,
        0,
        16,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched);
    fork.sync().unwrap();
    let launched =
        k::prefetch_ranges(fork.side(), weights.slice(16..4112), 4096, None, 0, None, 0, 16)
            .unwrap();
    assert_eq!(launched, Launch::Launched);
    // Ranges the kernel cannot read in 16-byte words are refused.
    let refused =
        k::prefetch_ranges(fork.side(), weights.slice(4..4100), 4096, None, 0, None, 0, 16);
    assert_eq!(refused.unwrap(), Launch::Unsupported);
    let refused =
        k::prefetch_ranges(fork.side(), weights.slice(0..4100), 4100, None, 0, None, 0, 16);
    assert_eq!(refused.unwrap(), Launch::Unsupported);
    fork.join().unwrap();
    let mut back = vec![0u8; len];
    stream.download(weights.slice(0..len), &mut back).unwrap();
    assert_eq!(back, host);
}
