//! Prefill checkpoints inside `gated_delta_net` (`gdn_ops_test.cpp`): the full pass is unchanged bit for bit, each
//! captured recurrent state and convolution history equals that of a pass
//! ending at its checkpoint, one or up to four per pass, and nothing is
//! written past either buffer. Both recurrences (row split and per-row) and
//! the `history_prefix` launcher. The fused SSM projection keeps the raw rows
//! each checkpoint's history reads. A prompt finished by a short pass after a
//! restore gives each row the bits of the single pass (`CheckSplitPasses`):
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next-kernels --features gpu --test checkpoint

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceSliceMut, F16, GgmlType, Launch, QuantSlice, Stream};
use gufo_qwen38_flash_next_kernels as k;

const K_HEADS: usize = 16;
const V_HEADS: usize = 48;
const D: usize = 128;
const KERNEL: usize = 4;
const GUARD: usize = 16;
const SENTINEL: f32 = 12345.0;

/// A deterministic value in `[-scale, scale)`.
fn uniform(seed: &mut u32, scale: f32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((*seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
}

fn random(seed: &mut u32, count: usize, scale: f32) -> Vec<f32> {
    (0..count).map(|_| uniform(seed, scale)).collect()
}

fn upload(stream: &Stream, host: &[f32]) -> DeviceBuffer<f32> {
    let mut buffer = stream.alloc::<f32>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download(stream: &Stream, buffer: &DeviceBuffer<f32>) -> Vec<u32> {
    let mut host = vec![0.0f32; buffer.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host.iter().map(|v| v.to_bits()).collect()
}

/// One layer's inputs and the state a pass starts from.
struct Layer {
    qkvz: DeviceBuffer<f32>,
    alpha_beta: DeviceBuffer<f32>,
    conv_w: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    dt: DeviceBuffer<f32>,
    norm_w: DeviceBuffer<f32>,
    conv_state: Vec<f32>,
    state: Vec<f32>,
}

/// What a pass over the first `n` rows leaves: state, history and output.
struct Pass {
    state: Vec<u32>,
    history: Vec<u32>,
    out: Vec<u32>,
}

fn channels() -> usize {
    2 * K_HEADS * D + V_HEADS * D
}

/// A checkpoint's state and history buffers and its rows.
type Capture<'a> = (&'a mut DeviceBuffer<f32>, &'a mut DeviceBuffer<f32>, u32);

fn run(
    stream: &Stream,
    layer: &Layer,
    n: usize,
    row_split: bool,
    checkpoints: &mut [Capture<'_>],
) -> Pass {
    let channels = channels();
    let value = V_HEADS * D;
    let stride = channels + value;
    let mut conv = upload(stream, &layer.conv_state);
    let mut state = upload(stream, &layer.state);
    let mut scratch = stream.alloc::<f32>((n + KERNEL - 1) * channels).unwrap();
    let mut qn = stream.alloc::<f32>(n * K_HEADS * D).unwrap();
    let mut kn = stream.alloc::<f32>(n * K_HEADS * D).unwrap();
    let mut raw = stream.alloc::<f32>(n * value).unwrap();
    let mut out = stream.alloc::<f32>(n * value).unwrap();
    let count = checkpoints.len() as u32;
    let mut states: [Option<DeviceSliceMut<'_, f32>>; 4] = [None, None, None, None];
    let mut histories: [Option<DeviceSliceMut<'_, f32>>; 4] = [None, None, None, None];
    let mut tokens = [0u32; 4];
    for (i, (s, h, t)) in checkpoints.iter_mut().enumerate() {
        states[i] = Some(s.slice_mut(0..V_HEADS * D * D));
        histories[i] = Some(h.slice_mut(0..(KERNEL - 1) * channels));
        tokens[i] = *t;
    }
    let [s0, s1, s2, s3] = states;
    let [h0, h1, h2, h3] = histories;
    let launched = k::gated_delta_net(
        stream,
        layer.qkvz.slice(0..(n - 1) * stride + channels),
        stride as u32,
        layer
            .qkvz
            .slice(channels..(n - 1) * stride + channels + value),
        stride as u32,
        layer.alpha_beta.slice(0..n * 2 * V_HEADS),
        layer.conv_w.as_slice(),
        layer.a.as_slice(),
        layer.dt.as_slice(),
        layer.norm_w.as_slice(),
        conv.as_mut_slice(),
        scratch.as_mut_slice(),
        qn.as_mut_slice(),
        kn.as_mut_slice(),
        raw.as_mut_slice(),
        state.as_mut_slice(),
        out.as_mut_slice(),
        None,
        None,
        &mut [],
        &mut [],
        0,
        n as u32,
        K_HEADS as u32,
        V_HEADS as u32,
        KERNEL as u32,
        row_split,
        false,
        1e-6,
        s0,
        s1,
        s2,
        s3,
        h0,
        h1,
        h2,
        h3,
        tokens[0],
        tokens[1],
        tokens[2],
        tokens[3],
        count,
        None,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched);
    Pass {
        state: download(stream, &state),
        history: download(stream, &conv),
        out: download(stream, &out),
    }
}

#[test]
fn gated_delta_net_checkpoint_equals_a_pass_ending_there() {
    let stream = Stream::new().unwrap();
    let channels = channels();
    let stride = channels + V_HEADS * D;
    let mut seed = 71;
    for n in [3usize, 11, 130] {
        let layer = Layer {
            qkvz: upload(&stream, &random(&mut seed, n * stride, 1.0)),
            alpha_beta: upload(&stream, &random(&mut seed, n * 2 * V_HEADS, 2.0)),
            conv_w: upload(&stream, &random(&mut seed, channels * KERNEL, 0.5)),
            a: upload(&stream, &random(&mut seed, V_HEADS, 1.0)),
            dt: upload(&stream, &random(&mut seed, V_HEADS, 1.0)),
            norm_w: upload(
                &stream,
                &(0..D)
                    .map(|_| 1.0 + uniform(&mut seed, 0.3))
                    .collect::<Vec<_>>(),
            ),
            conv_state: random(&mut seed, (KERNEL - 1) * channels, 1.0),
            state: random(&mut seed, V_HEADS * D * D, 0.1),
        };
        for row_split in [true, false] {
            let full = run(&stream, &layer, n, row_split, &mut []);
            for prefix in [1, (n / 2).max(1), n] {
                let what = format!("n {n} prefix {prefix} row split {row_split}");
                let state_floats = V_HEADS * D * D;
                let history_floats = (KERNEL - 1) * channels;
                let mut state = upload(&stream, &vec![SENTINEL; state_floats + GUARD]);
                let mut history = upload(&stream, &vec![SENTINEL; history_floats + GUARD]);
                let captured = run(
                    &stream,
                    &layer,
                    n,
                    row_split,
                    &mut [(&mut state, &mut history, prefix as u32)],
                );
                assert!(
                    captured.state == full.state
                        && captured.history == full.history
                        && captured.out == full.out,
                    "{what}: the checkpoint changed the full pass"
                );
                let ending = run(&stream, &layer, prefix, row_split, &mut []);
                let state = download(&stream, &state);
                let history = download(&stream, &history);
                assert!(
                    state[..state_floats] == ending.state[..],
                    "{what}: captured state differs from a pass ending there"
                );
                assert!(
                    history[..history_floats] == ending.history[..],
                    "{what}: captured history differs from a pass ending there"
                );
                assert!(
                    state[state_floats..]
                        .iter()
                        .chain(&history[history_floats..])
                        .all(|&v| v == SENTINEL.to_bits()),
                    "{what}: the checkpoint wrote past its buffers"
                );
            }
        }
    }
}

/// Several checkpoints in one pass: the full pass keeps its bits and each
/// checkpoint equals a pass ending there.
#[test]
fn gated_delta_net_checkpoints_equal_passes_ending_there() {
    let stream = Stream::new().unwrap();
    let channels = channels();
    let stride = channels + V_HEADS * D;
    let mut seed = 0x963;
    for n in [3usize, 11, 130] {
        let layer = Layer {
            qkvz: upload(&stream, &random(&mut seed, n * stride, 1.0)),
            alpha_beta: upload(&stream, &random(&mut seed, n * 2 * V_HEADS, 2.0)),
            conv_w: upload(&stream, &random(&mut seed, channels * KERNEL, 0.5)),
            a: upload(&stream, &random(&mut seed, V_HEADS, 1.0)),
            dt: upload(&stream, &random(&mut seed, V_HEADS, 1.0)),
            norm_w: upload(
                &stream,
                &(0..D)
                    .map(|_| 1.0 + uniform(&mut seed, 0.3))
                    .collect::<Vec<_>>(),
            ),
            conv_state: random(&mut seed, (KERNEL - 1) * channels, 1.0),
            state: random(&mut seed, V_HEADS * D * D, 0.1),
        };
        let mut prefixes = vec![1usize];
        for v in [n / 3, n / 2, n] {
            if v > *prefixes.last().unwrap() {
                prefixes.push(v);
            }
        }
        for row_split in [true, false] {
            let what = format!("n {n} prefixes {prefixes:?} row split {row_split}");
            let full = run(&stream, &layer, n, row_split, &mut []);
            let mut states: Vec<_> = prefixes
                .iter()
                .map(|_| upload(&stream, &vec![SENTINEL; V_HEADS * D * D]))
                .collect();
            let mut histories: Vec<_> = prefixes
                .iter()
                .map(|_| upload(&stream, &vec![SENTINEL; (KERNEL - 1) * channels]))
                .collect();
            let mut captures: Vec<Capture<'_>> = states
                .iter_mut()
                .zip(histories.iter_mut())
                .zip(&prefixes)
                .map(|((s, h), &p)| (s, h, p as u32))
                .collect();
            let captured = run(&stream, &layer, n, row_split, &mut captures);
            drop(captures);
            assert!(
                captured.state == full.state
                    && captured.history == full.history
                    && captured.out == full.out,
                "{what}: the checkpoints changed the full pass"
            );
            for (i, &prefix) in prefixes.iter().enumerate() {
                let ending = run(&stream, &layer, prefix, row_split, &mut []);
                assert!(
                    download(&stream, &states[i]) == ending.state
                        && download(&stream, &histories[i]) == ending.history,
                    "{what}: the checkpoint at {prefix} differs from a pass ending there"
                );
            }
        }
    }
}

/// The fused SSM projection keeps the three raw QKV rows before each
/// in-pass checkpoint, which its convolution history reads: the rows one
/// launch with four checkpoints keeps are those launches with each one
/// alone keep, and the convolution and Z rows do not change.
#[test]
fn ssm_projection_keeps_the_rows_before_each_checkpoint() {
    const M: usize = 16384;
    const K: usize = 2560;
    const CHANNELS: usize = 10240;
    const TOKENS: usize = 1030;
    let stream = Stream::new().unwrap();
    let mut seed = 0x5511;
    // Q8_0 rows of small random codes with unit scales.
    let mut host_w = vec![0u8; M * (K / 32) * 34 + 4096];
    for block in host_w[..M * (K / 32) * 34].chunks_mut(34) {
        block[..2].copy_from_slice(&0x2000u16.to_le_bytes());
        for q in &mut block[2..] {
            *q = (uniform(&mut seed, 64.0) as i8) as u8;
        }
    }
    let mut w = stream.alloc::<u8>(host_w.len()).unwrap();
    stream.upload(&host_w, w.as_mut_slice()).unwrap();
    let x: Vec<F16> = (0..TOKENS * K)
        .map(|_| F16::from_f32(uniform(&mut seed, 1.0)))
        .collect();
    let mut dx = stream.alloc::<F16>(x.len()).unwrap();
    stream.upload(&x, dx.as_mut_slice()).unwrap();
    let conv_w = upload(&stream, &random(&mut seed, CHANNELS * KERNEL, 0.5));
    let history = upload(&stream, &random(&mut seed, (KERNEL - 1) * CHANNELS, 1.0));
    let project = |tokens: &[u32]| {
        let mut qkvz = upload(&stream, &vec![SENTINEL; TOKENS * M]);
        let mut convolved = stream.alloc::<f32>(TOKENS * CHANNELS).unwrap();
        let mut slots = [0u32; 4];
        slots[..tokens.len()].copy_from_slice(tokens);
        let launched = k::dense_f16_ssm_gemm(
            &stream,
            QuantSlice::new(w.as_slice(), GgmlType::Q8_0),
            dx.as_slice(),
            conv_w.as_slice(),
            history.as_slice(),
            qkvz.as_mut_slice(),
            convolved.as_mut_slice(),
            TOKENS as u32,
            M as u32,
            K as u32,
            CHANNELS as u32,
            KERNEL as u32,
            slots[0],
            slots[1],
            slots[2],
            slots[3],
            tokens.len() as u32,
            None,
            None,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        (download(&stream, &qkvz), download(&stream, &convolved))
    };
    let checkpoints = [2u32, 130, 515, 1030];
    let (many, many_conv) = project(&checkpoints);
    let (none, none_conv) = project(&[]);
    assert!(
        many_conv == none_conv,
        "checkpoints changed the convolution"
    );
    let singles: Vec<_> = checkpoints
        .iter()
        .map(|&c| {
            let (rows, conv) = project(&[c]);
            assert!(conv == none_conv, "checkpoint {c} changed the convolution");
            rows
        })
        .collect();
    let sentinel = SENTINEL.to_bits();
    for tok in 0..TOKENS {
        for row in 0..M {
            let at = tok * M + row;
            if row >= CHANNELS {
                assert_eq!(many[at], none[at], "checkpoints changed Z row {tok}");
                continue;
            }
            let kept = singles
                .iter()
                .map(|rows| rows[at])
                .chain([none[at]])
                .find(|&v| v != sentinel)
                .unwrap_or(sentinel);
            assert_eq!(
                many[at], kept,
                "token {tok} channel {row}: kept rows differ from the single checkpoints'"
            );
        }
    }
    // Each checkpoint's three rows before it are kept.
    for &c in &checkpoints {
        for tok in (c as usize).saturating_sub(3)..c as usize {
            assert_ne!(
                many[tok * M],
                sentinel,
                "row {tok} before checkpoint {c} was not kept"
            );
        }
    }
}

/// Rows `first..first + count` continuing from `conv` and `state`, their
/// output at row `first` of `out` (row split recurrence).
fn pass_rows(
    stream: &Stream,
    layer: &Layer,
    first: usize,
    count: usize,
    conv: &mut DeviceBuffer<f32>,
    state: &mut DeviceBuffer<f32>,
    out: &mut DeviceBuffer<f32>,
) {
    let channels = channels();
    let value = V_HEADS * D;
    let stride = channels + value;
    let base = first * stride;
    let mut scratch = stream.alloc::<f32>((count + KERNEL) * channels).unwrap();
    let mut qn = stream.alloc::<f32>(count * K_HEADS * D).unwrap();
    let mut kn = stream.alloc::<f32>(count * K_HEADS * D).unwrap();
    let mut raw = stream.alloc::<f32>(count * value).unwrap();
    let launched = k::gated_delta_net(
        stream,
        layer
            .qkvz
            .slice(base..base + (count - 1) * stride + channels),
        stride as u32,
        layer
            .qkvz
            .slice(base + channels..base + (count - 1) * stride + channels + value),
        stride as u32,
        layer
            .alpha_beta
            .slice(first * 2 * V_HEADS..(first + count) * 2 * V_HEADS),
        layer.conv_w.as_slice(),
        layer.a.as_slice(),
        layer.dt.as_slice(),
        layer.norm_w.as_slice(),
        conv.as_mut_slice(),
        scratch.as_mut_slice(),
        qn.as_mut_slice(),
        kn.as_mut_slice(),
        raw.as_mut_slice(),
        state.as_mut_slice(),
        out.slice_mut(first * value..(first + count) * value),
        None,
        None,
        &mut [],
        &mut [],
        0,
        count as u32,
        K_HEADS as u32,
        V_HEADS as u32,
        KERNEL as u32,
        true,
        false,
        1e-6,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        0,
        0,
        0,
        0,
        0,
        None,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched);
}

/// A prefill pass that finishes a prompt after a checkpoint restore covers
/// only its last rows: eight or fewer take the history-saving convolution,
/// wider ones the token-tiled one. Each row's output and the final recurrent
/// and convolution state equal the single pass's, bit for bit
/// (`CheckSplitPasses`).
#[test]
fn gated_delta_net_rows_do_not_depend_on_the_prefill_split() {
    let stream = Stream::new().unwrap();
    let channels = channels();
    let value = V_HEADS * D;
    let stride = channels + value;
    let tokens = 99;
    let mut seed = 0x5B11_7001;
    let layer = Layer {
        qkvz: upload(&stream, &random(&mut seed, tokens * stride, 1.0)),
        alpha_beta: upload(&stream, &random(&mut seed, tokens * 2 * V_HEADS, 2.0)),
        conv_w: upload(&stream, &random(&mut seed, channels * KERNEL, 0.5)),
        a: upload(
            &stream,
            &(0..V_HEADS)
                .map(|_| uniform(&mut seed, 1.0) - 1.5)
                .collect::<Vec<_>>(),
        ),
        dt: upload(&stream, &random(&mut seed, V_HEADS, 1.0)),
        norm_w: upload(
            &stream,
            &(0..D)
                .map(|_| 1.0 + uniform(&mut seed, 0.5))
                .collect::<Vec<_>>(),
        ),
        conv_state: random(&mut seed, (KERNEL - 1) * channels, 1.0),
        state: random(&mut seed, V_HEADS * D * D, 0.1),
    };
    let mut out = stream.alloc::<f32>(tokens * value).unwrap();
    let mut conv = upload(&stream, &layer.conv_state);
    let mut state = upload(&stream, &layer.state);
    pass_rows(&stream, &layer, 0, tokens, &mut conv, &mut state, &mut out);
    let full_out = download(&stream, &out);
    let (full_state, full_conv) = (download(&stream, &state), download(&stream, &conv));
    for tail in [1, 7, 8, 9, 40] {
        let prefix = tokens - tail;
        let mut conv = upload(&stream, &layer.conv_state);
        let mut state = upload(&stream, &layer.state);
        pass_rows(&stream, &layer, 0, prefix, &mut conv, &mut state, &mut out);
        pass_rows(
            &stream, &layer, prefix, tail, &mut conv, &mut state, &mut out,
        );
        let split_out = download(&stream, &out);
        assert!(
            split_out[prefix * value..] == full_out[prefix * value..]
                && download(&stream, &state) == full_state
                && download(&stream, &conv) == full_conv,
            "GDN rows depend on the prefill split ({prefix} + {tail} rows)"
        );
    }
}

/// `history_prefix` leaves the rolling history a pass over its first rows
/// would, without advancing the live one.
#[test]
fn history_prefix_is_the_shifted_window() {
    let stream = Stream::new().unwrap();
    let mut seed = 5;
    for (tokens, stride, channels, rows) in [(5usize, 2600usize, 2560usize, 9usize), (2, 40, 33, 3)]
    {
        let input = random(&mut seed, (tokens - 1) * stride + channels, 1.0);
        let history = random(&mut seed, rows * channels, 1.0);
        let input_d = upload(&stream, &input);
        let history_d = upload(&stream, &history);
        let mut destination = upload(&stream, &vec![SENTINEL; rows * channels]);
        k::history_prefix(
            &stream,
            input_d.as_slice(),
            stride as u32,
            history_d.as_slice(),
            destination.as_mut_slice(),
            tokens as u32,
            channels as u32,
            rows as u32,
        )
        .unwrap();
        let got = download(&stream, &destination);
        for j in 0..rows {
            let source = tokens + j;
            for c in 0..channels {
                let expected = if source < rows {
                    history[source * channels + c]
                } else {
                    input[(source - rows) * stride + c]
                };
                assert_eq!(
                    got[j * channels + c],
                    expected.to_bits(),
                    "row {j} channel {c}"
                );
            }
        }
        assert_eq!(
            download(&stream, &history_d),
            history.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
