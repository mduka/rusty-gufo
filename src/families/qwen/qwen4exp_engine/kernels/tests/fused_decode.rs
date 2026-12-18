//! The fused decode launches of Gufo #1459 against the launches they
//! replace, byte for byte (the C++ `gdn_ops_test`, `moe_ids_ops_test` and
//! `mtp_ops_test` checks of that change):
//! - `gated_delta_net_fused*`: a decode pass of one to eight rows, with and
//!   without rollback rows and the alpha/beta projection inside, against
//!   `gated_delta_net_q8_1` (`CheckFusedDecode`); a verification cut back
//!   and rebuilt by the next pass (`CheckPendingRollback`); and sequences
//!   of chained passes kept by `k::GdnChain`, flushed and applied by
//!   `apply_gdn_chains` before readers and at the end, with and without
//!   rollback rows (`CheckChainedPasses`);
//! - `router_fused` against `small_gemm` and `router_top_k`
//!   (`CheckRouterFused`);
//! - `indexer_decode_fused` against the separate indexer launches;
//! - the sketched draft head (`sketch_q4k`, `mmq_q4k_sketch_vec`) against
//!   `mmq_q4k_dense_vec` (`CheckQ4KSketch`), and its rows launch
//!   (`mmq_q4k_sketch_rows`) against one-row launches (`CheckQ4KSketchRows`,
//!   Gufo #2088):
//!
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test fused_decode

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSliceMut, F16, GgmlType, IndexSpec, Launch,
    QuantSlice, Stream,
};
use gufo_qwen4exp_kernels as k;

const K_HEADS: u32 = 16;
const V_HEADS: u32 = 48;
const D: u32 = 128;
const CHANNELS: usize = ((2 * K_HEADS + V_HEADS) * D) as usize;
const Z: usize = (V_HEADS * D) as usize;
const CONV: usize = 3 * CHANNELS;
const STATE: usize = (V_HEADS * D * D) as usize;
/// A later rollback row: keys, decays, betas and errors.
const UPDATE: usize = (K_HEADS * D + V_HEADS * (D + 2)) as usize;
const ROWS: usize = 7;
const EPS: f32 = 1e-6;
const AB_K: u32 = 2560;
/// The weight tail the quantized launch contracts require.
const TAIL: usize = 4096;

fn next_random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// `MakeValues`: values in `[offset - scale, offset + scale)`.
fn make_values(count: usize, mut seed: u32, scale: f32, offset: f32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            offset + scale * ((next_random(&mut seed) & 0xFFFF) as i32 - 32768) as f32 / 32768.0
        })
        .collect()
}

fn upload<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn bytes<T: DeviceCopy>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<u8> {
    let mut host = vec![0u8; buffer.len() * size_of::<T>()];
    stream.download_bytes(buffer.as_slice(), &mut host).unwrap();
    host
}

fn zeroed<T: DeviceCopy>(stream: &Stream, len: usize) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(len).unwrap();
    stream.fill_bytes(buffer.as_mut_slice(), 0).unwrap();
    buffer
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|&v| F16::from_f32(v).0.to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The layer's fixed operands.
struct Layer {
    conv_w: DeviceBuffer<f32>,
    a: DeviceBuffer<f32>,
    dt: DeviceBuffer<f32>,
    norm_w: DeviceBuffer<f32>,
}

impl Layer {
    fn new(stream: &Stream) -> Self {
        Self {
            conv_w: upload(stream, &make_values(CHANNELS * 4, 0xC047_1234, 0.5, 0.0)),
            a: upload(stream, &make_values(V_HEADS as usize, 0xC0FF_EE11, 1.0, -1.5)),
            dt: upload(stream, &make_values(V_HEADS as usize, 0xFEED_FACE, 1.0, 0.0)),
            norm_w: upload(stream, &make_values(D as usize, 0x600D_CAFE, 0.5, 1.0)),
        }
    }
}

/// One layer's recurrent state, history and rollback rows.
struct Recurrent {
    state: DeviceBuffer<f32>,
    conv: DeviceBuffer<f32>,
    state_rows: Vec<DeviceBuffer<f32>>,
    conv_rows: Vec<DeviceBuffer<f32>>,
}

impl Recurrent {
    fn new(stream: &Stream) -> Self {
        Self {
            state: upload(stream, &make_values(STATE, 0x2468_ACE0, 0.1, 0.0)),
            conv: upload(stream, &make_values(CONV, 0x1357_9BDF, 1.0, 0.0)),
            state_rows: (0..ROWS)
                .map(|r| zeroed(stream, if r == 0 { STATE } else { UPDATE }))
                .collect(),
            conv_rows: (0..ROWS).map(|_| zeroed(stream, CONV)).collect(),
        }
    }

    /// RestoreGdnState of the first `keep` rows and the history copy.
    fn restore(&mut self, stream: &Stream, keep: usize) {
        let rest: Vec<_> = self.state_rows[1..keep].iter().map(DeviceBuffer::as_slice).collect();
        let launched = k::restore_gdn_state(
            stream,
            self.state.as_mut_slice(),
            self.state_rows[0].as_slice(),
            &rest,
            rest.len() as u32,
            keep as u32,
            K_HEADS,
            V_HEADS,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        stream.copy(self.conv_rows[keep - 1].as_slice(), self.conv.as_mut_slice()).unwrap();
    }

    fn snapshot(&self, stream: &Stream) -> Vec<Vec<u8>> {
        let mut all = vec![bytes(stream, &self.state), bytes(stream, &self.conv)];
        for (state, conv) in self.state_rows.iter().zip(&self.conv_rows) {
            all.push(bytes(stream, state));
            all.push(bytes(stream, conv));
        }
        all
    }
}

/// One pass's inputs and outputs.
struct Pass {
    n: u32,
    qkv: DeviceBuffer<f32>,
    z: DeviceBuffer<f32>,
    alpha_beta: DeviceBuffer<f32>,
    ab_x: DeviceBuffer<f32>,
    scratch: DeviceBuffer<f32>,
    qn: DeviceBuffer<f32>,
    kn: DeviceBuffer<f32>,
    raw: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    q8: DeviceBuffer<u8>,
}

impl Pass {
    fn new(stream: &Stream, n: u32, seed: u32) -> Self {
        let rows = n as usize;
        Self {
            n,
            qkv: upload(stream, &make_values(rows * CHANNELS, seed, 1.0, 0.0)),
            z: upload(stream, &make_values(rows * Z, seed + 1, 2.0, 0.0)),
            alpha_beta: upload(
                stream,
                &make_values(rows * 2 * V_HEADS as usize, seed + 2, 2.0, 0.0),
            ),
            ab_x: upload(stream, &make_values(rows * AB_K as usize, seed + 3, 1.0, 0.0)),
            scratch: zeroed(stream, (rows + 4) * CHANNELS),
            qn: zeroed(stream, rows * (K_HEADS * D) as usize),
            kn: zeroed(stream, rows * (K_HEADS * D) as usize),
            raw: zeroed(stream, rows * Z),
            out: zeroed(stream, rows * Z),
            q8: zeroed(stream, k::q8_1_bytes(rows, Z)),
        }
    }

    fn outputs(&self, stream: &Stream) -> Vec<Vec<u8>> {
        vec![
            bytes(stream, &self.out),
            bytes(stream, &self.raw),
            bytes(stream, &self.q8),
            bytes(stream, &self.alpha_beta),
        ]
    }
}

/// The alpha/beta projection weights of one format.
struct Projection {
    format: GgmlType,
    weights: DeviceBuffer<u8>,
}

impl Projection {
    fn new(stream: &Stream, format: GgmlType) -> Self {
        let values = make_values(2 * V_HEADS as usize * AB_K as usize, 0x00AB_0002, 0.03, 0.0);
        let host = if format == GgmlType::F16 { f16_bytes(&values) } else { f32_bytes(&values) };
        Self { format, weights: upload(stream, &host) }
    }

    fn view(&self) -> QuantSlice<'_> {
        QuantSlice::new(self.weights.as_slice(), self.format)
    }
}

/// The separate launches (`gated_delta_net_q8_1`) with `snapshots` rows.
fn separate(stream: &Stream, layer: &Layer, rec: &mut Recurrent, pass: &mut Pass, snapshots: bool) {
    let n = pass.n;
    let saved = if snapshots { n as usize - 1 } else { 0 };
    let Recurrent { state, conv, state_rows, conv_rows } = rec;
    let (first_state, rest_states) = state_rows.split_first_mut().unwrap();
    let (first_conv, rest_convs) = conv_rows.split_first_mut().unwrap();
    let rest = saved.saturating_sub(1);
    let mut state_rest: Vec<_> = rest_states[..rest].iter_mut().map(|b| b.as_mut_slice()).collect();
    let mut conv_rest: Vec<_> = rest_convs[..rest].iter_mut().map(|b| b.as_mut_slice()).collect();
    let launched = k::gated_delta_net_q8_1(
        stream,
        pass.qkv.as_slice(),
        CHANNELS as u32,
        pass.z.as_slice(),
        Z as u32,
        pass.alpha_beta.as_slice(),
        layer.conv_w.as_slice(),
        layer.a.as_slice(),
        layer.dt.as_slice(),
        layer.norm_w.as_slice(),
        conv.as_mut_slice(),
        pass.scratch.as_mut_slice(),
        pass.qn.as_mut_slice(),
        pass.kn.as_mut_slice(),
        pass.raw.as_mut_slice(),
        state.as_mut_slice(),
        pass.out.as_mut_slice(),
        pass.q8.as_mut_slice(),
        (saved > 0).then(|| first_state.as_mut_slice()),
        (saved > 0).then(|| first_conv.as_mut_slice()),
        &mut state_rest,
        &mut conv_rest,
        rest as u32,
        n,
        K_HEADS,
        V_HEADS,
        4,
        false,
        false,
        EPS,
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

/// How a fused pass gets its alpha/beta rows and its recurrent state.
enum Route<'a> {
    /// Given alpha/beta rows.
    Plain,
    /// Projected inside the launch.
    Project(&'a Projection),
    /// With a pending rollback word and optionally a chain, projected or
    /// given alpha/beta rows, over the first `rows` rollback rows.
    Pending {
        projection: Option<&'a Projection>,
        keep: &'a DeviceIndices,
        chain: &'a DeviceIndices,
        ring: Option<&'a mut DeviceBuffer<f32>>,
        table: &'a mut DeviceBuffer<u8>,
        rows: usize,
    },
}

/// One fused launch with the first `snapshots` rows receiving this pass's.
fn fused(
    stream: &Stream,
    layer: &Layer,
    rec: &mut Recurrent,
    pass: &mut Pass,
    snapshots: usize,
    route: Route<'_>,
    counters: &mut DeviceBuffer<u32>,
) -> Launch {
    let n = pass.n;
    let present = match route {
        Route::Pending { rows, .. } => rows,
        _ => snapshots,
    };
    let Recurrent { state, conv, state_rows, conv_rows } = rec;
    let (state_ptr, conv_ptr) = (state.as_mut_slice(), conv.as_mut_slice());
    let [s0, s1, s2, s3, s4, s5, s6] = row_options(state_rows, present);
    let [c0, c1, c2, c3, c4, c5, c6] = row_options(conv_rows, present);
    let ab_x = pass.ab_x.as_slice();
    let result = match route {
        Route::Plain => k::gated_delta_net_fused(
            stream,
            pass.qkv.as_slice(),
            CHANNELS as u32,
            pass.z.as_slice(),
            Z as u32,
            pass.alpha_beta.as_mut_slice(),
            layer.conv_w.as_slice(),
            layer.a.as_slice(),
            layer.dt.as_slice(),
            layer.norm_w.as_slice(),
            conv_ptr,
            pass.scratch.as_mut_slice(),
            pass.qn.as_mut_slice(),
            pass.kn.as_mut_slice(),
            pass.raw.as_mut_slice(),
            state_ptr,
            pass.out.as_mut_slice(),
            Some(pass.q8.as_mut_slice()),
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            snapshots as u32,
            n,
            K_HEADS,
            V_HEADS,
            EPS,
            counters.as_mut_slice(),
            k::GDN_FUSED_STATE_WORDS,
        ),
        Route::Project(projection) => k::gated_delta_net_fused_project(
            stream,
            pass.qkv.as_slice(),
            CHANNELS as u32,
            pass.z.as_slice(),
            Z as u32,
            pass.alpha_beta.as_mut_slice(),
            layer.conv_w.as_slice(),
            layer.a.as_slice(),
            layer.dt.as_slice(),
            layer.norm_w.as_slice(),
            conv_ptr,
            pass.scratch.as_mut_slice(),
            pass.qn.as_mut_slice(),
            pass.kn.as_mut_slice(),
            pass.raw.as_mut_slice(),
            state_ptr,
            pass.out.as_mut_slice(),
            Some(pass.q8.as_mut_slice()),
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            c6,
            snapshots as u32,
            projection.view(),
            ab_x,
            AB_K,
            n,
            K_HEADS,
            V_HEADS,
            EPS,
            counters.as_mut_slice(),
            k::GDN_FUSED_STATE_WORDS,
        ),
        Route::Pending { projection: Some(projection), keep, chain, ring, table, rows } => {
            k::gated_delta_net_fused_project_pending(
                stream,
                pass.qkv.as_slice(),
                CHANNELS as u32,
                pass.z.as_slice(),
                Z as u32,
                pass.alpha_beta.as_mut_slice(),
                layer.conv_w.as_slice(),
                layer.a.as_slice(),
                layer.dt.as_slice(),
                layer.norm_w.as_slice(),
                conv_ptr,
                pass.scratch.as_mut_slice(),
                pass.qn.as_mut_slice(),
                pass.kn.as_mut_slice(),
                pass.raw.as_mut_slice(),
                state_ptr,
                pass.out.as_mut_slice(),
                Some(pass.q8.as_mut_slice()),
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                snapshots as u32,
                projection.view(),
                ab_x,
                AB_K,
                keep.view(),
                chain.view(),
                ring.map(|r| r.as_mut_slice()),
                table.as_mut_slice(),
                rows as u32,
                n,
                K_HEADS,
                V_HEADS,
                EPS,
                counters.as_mut_slice(),
                k::GDN_FUSED_STATE_WORDS,
            )
        }
        Route::Pending { projection: None, keep, chain, ring, table, rows } => {
            k::gated_delta_net_fused_pending(
                stream,
                pass.qkv.as_slice(),
                CHANNELS as u32,
                pass.z.as_slice(),
                Z as u32,
                pass.alpha_beta.as_mut_slice(),
                layer.conv_w.as_slice(),
                layer.a.as_slice(),
                layer.dt.as_slice(),
                layer.norm_w.as_slice(),
                conv_ptr,
                pass.scratch.as_mut_slice(),
                pass.qn.as_mut_slice(),
                pass.kn.as_mut_slice(),
                pass.raw.as_mut_slice(),
                state_ptr,
                pass.out.as_mut_slice(),
                Some(pass.q8.as_mut_slice()),
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                snapshots as u32,
                keep.view(),
                chain.view(),
                ring.map(|r| r.as_mut_slice()),
                table.as_mut_slice(),
                rows as u32,
                n,
                K_HEADS,
                V_HEADS,
                EPS,
                counters.as_mut_slice(),
                k::GDN_FUSED_STATE_WORDS,
            )
        }
    };
    result.unwrap()
}

/// The first `count` rollback rows as launcher options, the rest absent.
fn row_options(
    rows: &mut [DeviceBuffer<f32>],
    count: usize,
) -> [Option<DeviceSliceMut<'_, f32>>; ROWS] {
    let mut it = rows.iter_mut().map(|b| b.as_mut_slice());
    std::array::from_fn(|r| it.next().filter(|_| r < count))
}

fn counters(stream: &Stream) -> DeviceBuffer<u32> {
    zeroed(stream, k::GDN_FUSED_STATE_WORDS)
}

/// `CheckFusedDecode`: every output, Q8_1 row, state, history and rollback
/// row of the fused launch equals the separate launches'; the counters are
/// reused, and the projecting route equals the plain one on small_gemm's
/// rows.
fn check_fused_decode(n: u32, rollback: bool) {
    let stream = Stream::new().unwrap();
    let layer = Layer::new(&stream);
    let snapshots = if rollback { n as usize - 1 } else { 0 };
    let seed = 0x51F0_A11D + n;
    let mut reference = None;
    let mut fused_counters = counters(&stream);
    for route in 0..3 {
        let mut rec = Recurrent::new(&stream);
        let mut pass = Pass::new(&stream, n, seed);
        if route == 0 {
            separate(&stream, &layer, &mut rec, &mut pass, rollback && n > 1);
        } else {
            let launched = fused(
                &stream,
                &layer,
                &mut rec,
                &mut pass,
                snapshots,
                Route::Plain,
                &mut fused_counters,
            );
            assert_eq!(launched, Launch::Launched);
        }
        let mut result = pass.outputs(&stream);
        result.extend(rec.snapshot(&stream));
        match &reference {
            None => reference = Some(result),
            Some(expected) => {
                for (i, (a, b)) in result.iter().zip(expected).enumerate() {
                    assert!(a == b, "fused GDN decode changed result {i} at {n} rows ({rollback})");
                }
            }
        }
    }
    // The alpha/beta projection inside the launch: the plain fused launch on
    // small_gemm's rows against the projecting one, twice.
    for format in [GgmlType::F32, GgmlType::F16] {
        let projection = Projection::new(&stream, format);
        let mut expected = None;
        for route in 0..3 {
            let mut rec = Recurrent::new(&stream);
            let mut pass = Pass::new(&stream, n, seed);
            let launched = if route == 0 {
                k::small_gemm(
                    &stream,
                    projection.view(),
                    pass.ab_x.as_slice(),
                    pass.alpha_beta.as_mut_slice(),
                    n,
                    2 * V_HEADS,
                    AB_K,
                )
                .unwrap();
                fused(
                    &stream,
                    &layer,
                    &mut rec,
                    &mut pass,
                    snapshots,
                    Route::Plain,
                    &mut fused_counters,
                )
            } else {
                stream.fill_bytes(pass.alpha_beta.as_mut_slice(), 0xFF).unwrap();
                fused(
                    &stream,
                    &layer,
                    &mut rec,
                    &mut pass,
                    snapshots,
                    Route::Project(&projection),
                    &mut fused_counters,
                )
            };
            assert_eq!(launched, Launch::Launched);
            let mut result = pass.outputs(&stream);
            result.extend(rec.snapshot(&stream));
            match &expected {
                None => expected = Some(result),
                Some(expected) => {
                    for (i, (a, b)) in result.iter().zip(expected).enumerate() {
                        assert!(
                            a == b,
                            "projected GDN changed result {i} at {n} rows ({format:?})"
                        );
                    }
                }
            }
        }
    }
    // The counters are zero again.
    let mut words = vec![1u32; k::GDN_FUSED_STATE_WORDS];
    stream.download(fused_counters.as_slice(), &mut words).unwrap();
    assert!(words[..5].iter().all(|&w| w == 0), "fused GDN counters not cleared");
}

#[test]
fn fused_gdn_decode_equals_the_separate_launches() {
    for n in 1..=8 {
        check_fused_decode(n, false);
        check_fused_decode(n, true);
    }
}

/// `CheckPendingRollback`: a verification of `first` rows cut back to
/// `keep`, then a pass of `second` rows; the rollback applied before the pass
/// against the pass rebuilding it itself from the rollback rows.
fn check_pending_rollback(first: u32, keep: u32, second: u32) {
    let stream = Stream::new().unwrap();
    let layer = Layer::new(&stream);
    let projection = Projection::new(&stream, GgmlType::F32);
    let mut reference: Option<Vec<Vec<u8>>> = None;
    for pending in [false, true] {
        let mut rec = Recurrent::new(&stream);
        let mut fused_counters = counters(&stream);
        let mut keep_word = stream.alloc_indices(1, ROWS as u32 + 1).unwrap();
        let chain = stream.alloc_indices(4, 25).unwrap();
        let mut table = stream.alloc_managed::<u8>(k::GDN_PENDING_TABLE_BYTES).unwrap();
        let mut verify = Pass::new(&stream, first, 0x0123_4567 + first);
        let launched = fused(
            &stream,
            &layer,
            &mut rec,
            &mut verify,
            first as usize - 1,
            Route::Project(&projection),
            &mut fused_counters,
        );
        assert_eq!(launched, Launch::Launched);
        let mut next = Pass::new(&stream, second, 0x0765_4321 + second);
        let snapshots = if second > 1 { second as usize - 1 } else { 0 };
        let launched = if pending {
            stream.upload_indices(&[keep], &mut keep_word).unwrap();
            fused(
                &stream,
                &layer,
                &mut rec,
                &mut next,
                snapshots,
                Route::Pending {
                    projection: Some(&projection),
                    keep: &keep_word,
                    chain: &chain,
                    ring: None,
                    table: &mut table,
                    rows: ROWS,
                },
                &mut fused_counters,
            )
        } else {
            rec.restore(&stream, keep as usize);
            fused(
                &stream,
                &layer,
                &mut rec,
                &mut next,
                snapshots,
                Route::Project(&projection),
                &mut fused_counters,
            )
        };
        assert_eq!(launched, Launch::Launched);
        let mut result = next.outputs(&stream);
        result.extend(rec.snapshot(&stream));
        match &reference {
            None => reference = Some(result),
            Some(expected) => {
                for (i, (a, b)) in result.iter().zip(expected).enumerate() {
                    assert!(
                        a == b,
                        "pending GDN rollback changed result {i} ({first} rows kept to {keep}, then {second})"
                    );
                }
            }
        }
    }
}

#[test]
fn pending_gdn_rollback_equals_the_eager_restore() {
    for keep in 1..8 {
        for second in [1, 3, 8] {
            check_pending_rollback(8, keep, second);
        }
    }
    check_pending_rollback(3, 2, 2);
}

/// What a reader of the chained state applies first (`MaterializeGdn`):
/// the chain's rows (`apply_gdn_chains`) and the history a rollback left.
fn materialize(
    stream: &Stream,
    rec: &mut Recurrent,
    ring: &DeviceBuffer<f32>,
    chain: &mut k::GdnChain,
) {
    let Some(apply) = chain.take().unwrap() else { return };
    if apply.rows != 0 {
        let launched = k::apply_gdn_chains(
            stream,
            &mut [rec.state.as_mut_slice()],
            &[ring.as_slice()],
            1,
            apply.start,
            apply.rows,
            K_HEADS,
            V_HEADS,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
    }
    if apply.conv != 0 {
        stream
            .copy(rec.conv_rows[apply.conv as usize - 1].as_slice(), rec.conv.as_mut_slice())
            .unwrap();
    }
}

/// `CheckChainedPasses`: decode passes and verifications cut back to their
/// kept rows, once storing the state every pass with eager rollbacks and once
/// chaining it with the executor's words (`k::GdnChain`, Gufo's `Forward`
/// and `Rollback`), flushes included. After the steps in `readers` a reader
/// applies the chain first (`MaterializeGdn`, as a snapshot or a cache
/// capture does) and must find the stored state and history; the chain then
/// goes on from there, and the end applies what is left. `rows`: the
/// rollback rows given (none for a session that never verifies);
/// `projected`: alpha/beta projected inside the launch or given.
fn check_chained_passes(steps: &[(u32, u32)], readers: &[usize], rows: usize, projected: bool) {
    let stream = Stream::new().unwrap();
    let layer = Layer::new(&stream);
    let projection = Projection::new(&stream, GgmlType::F32);
    let projection = projected.then_some(&projection);
    let mut reference: Option<Vec<Vec<u8>>> = None;
    let mut flushes = 0;
    for chained in [false, true] {
        let mut rec = Recurrent::new(&stream);
        let mut fused_counters = counters(&stream);
        // The word a verification that stored its state leaves: this
        // engine's never do, as Gufo's only wide ones do.
        let keep_word = stream.alloc_indices(1, 1).unwrap();
        let mut chain_words = stream.alloc_indices(4, 25).unwrap();
        let mut ring = stream.alloc::<f32>(k::GDN_CHAIN_SLOTS as usize * UPDATE).unwrap();
        stream.fill_bytes(ring.as_mut_slice(), 0xFF).unwrap();
        let mut table = stream.alloc_managed::<u8>(k::GDN_PENDING_TABLE_BYTES).unwrap();
        let mut chain = k::GdnChain::default();
        let mut results = Vec::new();
        let mut seed = 0x5EED_0000;
        for (step, &(n, keep)) in steps.iter().enumerate() {
            assert!(rows != 0 || (n == 1 && keep == 1), "a verification needs rollback rows");
            seed += 4;
            let mut pass = Pass::new(&stream, n, seed);
            let snapshots = if n > 1 { n as usize - 1 } else { 0 };
            let launched = if chained {
                let words = chain.begin(n);
                stream.upload_indices(&words, &mut chain_words).unwrap();
                flushes += words[3];
                let launched = fused(
                    &stream,
                    &layer,
                    &mut rec,
                    &mut pass,
                    snapshots,
                    Route::Pending {
                        projection,
                        keep: &keep_word,
                        chain: &chain_words,
                        ring: Some(&mut ring),
                        table: &mut table,
                        rows,
                    },
                    &mut fused_counters,
                );
                chain.end(words, n, n > 1);
                launched
            } else {
                let route = match projection {
                    Some(projection) => Route::Project(projection),
                    None => Route::Plain,
                };
                fused(&stream, &layer, &mut rec, &mut pass, snapshots, route, &mut fused_counters)
            };
            assert_eq!(launched, Launch::Launched);
            if chained {
                if n > 1 {
                    assert!(chain.rollback(n, keep).unwrap());
                }
            } else if keep < n {
                rec.restore(&stream, keep as usize);
            }
            results.push(bytes(&stream, &pass.out));
            results.push(bytes(&stream, &pass.raw));
            results.push(bytes(&stream, &pass.q8));
            if readers.contains(&step) {
                if chained {
                    materialize(&stream, &mut rec, &ring, &mut chain);
                }
                results.push(bytes(&stream, &rec.state));
                results.push(bytes(&stream, &rec.conv));
            }
        }
        if chained {
            materialize(&stream, &mut rec, &ring, &mut chain);
        }
        results.push(bytes(&stream, &rec.state));
        results.push(bytes(&stream, &rec.conv));
        match &reference {
            None => reference = Some(results),
            Some(expected) => {
                assert_eq!(results.len(), expected.len());
                for (i, (a, b)) in results.iter().zip(expected).enumerate() {
                    assert!(a == b, "chained GDN state changed result {i}");
                }
            }
        }
    }
    assert!(flushes >= 2, "the chained sequence did not flush");
}

#[test]
fn chained_gdn_state_equals_stored_passes() {
    const STEPS: [(u32, u32); 18] = [
        (1, 1),
        (8, 3),
        (1, 1),
        (5, 5),
        (8, 2),
        (1, 1),
        (1, 1),
        (7, 7),
        (8, 8),
        (4, 1),
        (1, 1),
        (8, 6),
        (2, 2),
        (1, 1),
        (8, 1),
        (1, 1),
        (6, 4),
        (1, 1),
    ];
    // Readers after decode passes and after cut verifications, whose
    // history word is pending.
    check_chained_passes(&STEPS, &[2, 4, 9, 14], ROWS, true);
    check_chained_passes(&STEPS, &[1, 10], ROWS, false);
}

/// A session that never verifies chains without rollback rows: every word
/// names none.
#[test]
fn chained_gdn_state_needs_no_rollback_rows() {
    let steps = [(1, 1); 48];
    check_chained_passes(&steps, &[0, 20], 0, true);
    check_chained_passes(&steps, &[7], 0, false);
}

#[test]
fn fused_router_equals_the_separate_launches() {
    const ROWS_M: u32 = 513;
    const COLS: u32 = 2560;
    const EXPERTS: u32 = 512;
    const TOP: u32 = 10;
    let stream = Stream::new().unwrap();
    for format in [GgmlType::F32, GgmlType::F16] {
        for n in 1..=8u32 {
            let mut seed = 0x70C7_E400 + n;
            let w = make_values((ROWS_M * COLS) as usize, next_random(&mut seed), 0.05, 0.0);
            let host = if format == GgmlType::F16 { f16_bytes(&w) } else { f32_bytes(&w) };
            let w = upload(&stream, &host);
            let w = || QuantSlice::new(w.as_slice(), format);
            let x = upload(
                &stream,
                &make_values((n * COLS) as usize, next_random(&mut seed), 2.0, 0.0),
            );
            let slots = (n * TOP) as usize;
            let spec = IndexSpec::below(EXPERTS).padded();
            let route = |fused: Option<&mut DeviceBuffer<u32>>| {
                let mut logits = stream.alloc::<f32>((n * ROWS_M) as usize).unwrap();
                stream.fill_bytes(logits.as_mut_slice(), 0xFF).unwrap();
                let mut ids = stream.alloc_indices_with(slots, spec).unwrap();
                let mut weights = stream.alloc::<f32>(slots).unwrap();
                match fused {
                    Some(state) => {
                        let launched = k::router_fused(
                            &stream,
                            w(),
                            x.as_slice(),
                            logits.as_mut_slice(),
                            ids.view_mut(),
                            weights.as_mut_slice(),
                            n,
                            ROWS_M,
                            COLS,
                            EXPERTS,
                            TOP,
                            state.as_mut_slice(),
                            k::ROUTER_FUSED_STATE_WORDS,
                        )
                        .unwrap();
                        assert_eq!(launched, Launch::Launched, "fused router declined");
                    }
                    None => {
                        k::small_gemm(
                            &stream,
                            w(),
                            x.as_slice(),
                            logits.as_mut_slice(),
                            n,
                            ROWS_M,
                            COLS,
                        )
                        .unwrap();
                        k::router_top_k(
                            &stream,
                            logits.as_slice(),
                            ROWS_M,
                            ids.view_mut(),
                            weights.as_mut_slice(),
                            n,
                            EXPERTS,
                            TOP,
                        )
                        .unwrap();
                    }
                }
                let mut ids_host = vec![0u32; slots];
                stream.download(ids.view().values(), &mut ids_host).unwrap();
                (bytes(&stream, &logits), ids_host, bytes(&stream, &weights))
            };
            let expected = route(None);
            let mut state = zeroed::<u32>(&stream, k::ROUTER_FUSED_STATE_WORDS);
            for _ in 0..2 {
                assert!(route(Some(&mut state)) == expected, "fused router differs at {n} rows");
            }
        }
    }
}

/// `CheckQ4KSketch`: every row within the margin of the largest sketch logit
/// gets the dense kernel's logit bit for bit, every other row its sketch
/// logit, the counters return to zero, and the argmax matches.
#[test]
fn sketched_draft_head_rescores_its_candidates_exactly() {
    // Not a multiple of the sketch kernel's 32 rows per block.
    const ROWS_M: u32 = 4133;
    const COLS: u32 = 2560;
    const BLOCKS: u32 = COLS / 32;
    const MARGIN: f32 = 10.0;
    let stream = Stream::new().unwrap();
    let mut state = 0x9E37_79B9u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    let groups = (ROWS_M * BLOCKS) as usize;
    let mut q8 = vec![0u8; groups * 34];
    for (b, block) in q8.chunks_mut(34).enumerate() {
        let d = 1.0e-4 * (1 + next() % 100) as f32 * if b % 53 == 3 { 0.0 } else { 1.0 };
        block[..2].copy_from_slice(&F16::from_f32(d).0.to_le_bytes());
        for code in &mut block[2..] {
            *code = ((next() % 255) as i32 - 127) as i8 as u8;
        }
    }
    let q4_bytes = (ROWS_M * (COLS / 256) * 144) as usize;
    let device_q8 = upload(&stream, &q8);
    let mut device_q4 = zeroed::<u8>(&stream, q4_bytes + TAIL);
    k::quantize_q8_0_to_q4k(
        &stream,
        device_q8.as_slice(),
        device_q4.slice_mut(0..q4_bytes),
        ROWS_M as usize,
        COLS,
    )
    .unwrap();
    let mut codes = zeroed::<u8>(&stream, groups * 8);
    let mut scales = zeroed::<u8>(&stream, groups);
    let mut row_scales = zeroed::<f32>(&stream, ROWS_M as usize);
    let launched = k::sketch_q4k(
        &stream,
        device_q4.slice(0..q4_bytes),
        codes.as_mut_slice(),
        scales.as_mut_slice(),
        row_scales.as_mut_slice(),
        ROWS_M,
        COLS,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched);
    let mut counters = zeroed::<u32>(&stream, 2);
    let w = || QuantSlice::new(device_q4.as_slice(), GgmlType::Q4K);
    let mut x_q8 = zeroed::<u8>(&stream, k::q8_1_bytes(1, COLS as usize));
    let logits =
        |x_q8: &DeviceBuffer<u8>, counters: &mut DeviceBuffer<u32>, margin: Option<f32>| {
            let mut out = zeroed::<f32>(&stream, ROWS_M as usize);
            let launched = match margin {
                Some(margin) => k::mmq_q4k_sketch_vec(
                    &stream,
                    codes.as_slice(),
                    scales.as_slice(),
                    row_scales.as_slice(),
                    w(),
                    x_q8.as_slice(),
                    out.as_mut_slice(),
                    counters.as_mut_slice(),
                    ROWS_M,
                    COLS,
                    margin,
                ),
                None => k::mmq_q4k_dense_vec(
                    &stream,
                    w(),
                    x_q8.as_slice(),
                    out.as_mut_slice(),
                    ROWS_M,
                    1,
                    COLS,
                ),
            }
            .unwrap();
            assert_eq!(launched, Launch::Launched);
            let mut host = vec![0f32; ROWS_M as usize];
            stream.download(out.as_slice(), &mut host).unwrap();
            host
        };
    let (mut error, mut norm, mut candidates) = (0f64, 0f64, 0usize);
    for input in 0..8 {
        // Inputs with one dominant direction give the head a clear argmax,
        // as a confident draft has; the others leave many close logits.
        let spike = (next() % ROWS_M) as usize;
        let mut x: Vec<f32> =
            (0..COLS).map(|_| ((next() % 2001) as i32 - 1000) as f32 / 400.0).collect();
        if input % 2 == 0 {
            for (i, value) in x.iter_mut().enumerate() {
                let b = (spike * BLOCKS as usize + i / 32) * 34 + 2 + i % 32;
                *value += 0.05 * f32::from(q8[b] as i8);
            }
        }
        let device_x = upload(&stream, &x);
        let launched =
            k::mmq_quantize_q8_1(&stream, device_x.as_slice(), x_q8.as_mut_slice(), 1, COLS)
                .unwrap();
        assert_eq!(launched, Launch::Launched);
        let exact = logits(&x_q8, &mut counters, None);
        let approx = logits(&x_q8, &mut counters, Some(f32::NEG_INFINITY));
        let mixed = logits(&x_q8, &mut counters, Some(MARGIN));
        let again = logits(&x_q8, &mut counters, Some(MARGIN));
        let mut words = [1u32; 2];
        stream.download(counters.as_slice(), &mut words).unwrap();
        assert_eq!(words, [0, 0], "sketch counters not cleared");
        assert!(
            mixed.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()),
            "sketch logits differ between passes"
        );
        let top = approx.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for r in 0..ROWS_M as usize {
            let candidate = approx[r] >= top - MARGIN;
            candidates += usize::from(candidate);
            let want = if candidate { exact[r] } else { approx[r] };
            assert_eq!(
                mixed[r].to_bits(),
                want.to_bits(),
                "sketch row {r} (candidate {candidate})"
            );
            error += f64::from(approx[r] - exact[r]).powi(2);
            norm += f64::from(exact[r]).powi(2);
        }
        // An unbounded margin rescores every row.
        let all = logits(&x_q8, &mut counters, Some(f32::INFINITY));
        assert!(
            all.iter().zip(&exact).all(|(a, b)| a.to_bits() == b.to_bits()),
            "rescoring every row differs from the head"
        );
        let first_max = |v: &[f32]| {
            let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            v.iter().position(|&value| value == top).unwrap()
        };
        assert_eq!(
            first_max(&mixed),
            first_max(&exact),
            "sketch argmax differs from the exact head"
        );
    }
    assert!((error / norm).sqrt() < 0.5, "sketch logit error {}", (error / norm).sqrt());
    assert!(candidates > 0);
}

/// `CheckQ4KSketchRows` (Gufo #2088): each row of a 1..8-row
/// `mmq_q4k_sketch_rows` launch equals its one-row `mmq_q4k_sketch_vec`
/// launch bit for bit, and every counter returns to zero.
#[test]
fn sketched_draft_head_rows_equal_their_one_row_launches() {
    const ROWS_M: u32 = 4133;
    const COLS: u32 = 2048;
    const BLOCKS: u32 = COLS / 32;
    const INPUTS: u32 = 8;
    const STRIDE: u32 = ROWS_M + 7;
    const MARGIN: f32 = 10.0;
    let stream = Stream::new().unwrap();
    let mut state = 0x2545_F491u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    let groups = (ROWS_M * BLOCKS) as usize;
    let mut q8 = vec![0u8; groups * 34];
    for block in q8.chunks_mut(34) {
        let d = 1.0e-4 * (1 + next() % 100) as f32;
        block[..2].copy_from_slice(&F16::from_f32(d).0.to_le_bytes());
        for code in &mut block[2..] {
            *code = ((next() % 255) as i32 - 127) as i8 as u8;
        }
    }
    let q4_bytes = (ROWS_M * (COLS / 256) * 144) as usize;
    let device_q8 = upload(&stream, &q8);
    let mut device_q4 = zeroed::<u8>(&stream, q4_bytes + TAIL);
    k::quantize_q8_0_to_q4k(
        &stream,
        device_q8.as_slice(),
        device_q4.slice_mut(0..q4_bytes),
        ROWS_M as usize,
        COLS,
    )
    .unwrap();
    let mut codes = zeroed::<u8>(&stream, groups * 8);
    let mut scales = zeroed::<u8>(&stream, groups);
    let mut row_scales = zeroed::<f32>(&stream, ROWS_M as usize);
    let launched = k::sketch_q4k(
        &stream,
        device_q4.slice(0..q4_bytes),
        codes.as_mut_slice(),
        scales.as_mut_slice(),
        row_scales.as_mut_slice(),
        ROWS_M,
        COLS,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched);
    let mut counters = zeroed::<u32>(&stream, k::Q4K_SKETCH_COUNTERS);
    let w = || QuantSlice::new(device_q4.as_slice(), GgmlType::Q4K);
    let mut x = Vec::with_capacity((INPUTS * COLS) as usize);
    for t in 0..INPUTS {
        // Half the inputs have one dominant direction, as a confident
        // draft has.
        let spike = (next() % ROWS_M) as usize;
        for i in 0..COLS as usize {
            let mut value = ((next() % 2001) as i32 - 1000) as f32 / 400.0;
            if t % 2 == 0 {
                let b = (spike * BLOCKS as usize + i / 32) * 34 + 2 + i % 32;
                value += 0.05 * f32::from(q8[b] as i8);
            }
            x.push(value);
        }
    }
    let device_x = upload(&stream, &x);
    let row_bytes = k::q8_1_bytes(1, COLS as usize);
    let mut x_q8 = zeroed::<u8>(&stream, k::q8_1_bytes(INPUTS as usize, COLS as usize));
    let launched =
        k::mmq_quantize_q8_1(&stream, device_x.as_slice(), x_q8.as_mut_slice(), INPUTS, COLS)
            .unwrap();
    assert_eq!(launched, Launch::Launched);
    let mut want = vec![0f32; (INPUTS * ROWS_M) as usize];
    let mut single = zeroed::<f32>(&stream, ROWS_M as usize);
    for (t, row) in want.chunks_mut(ROWS_M as usize).enumerate() {
        let launched = k::mmq_q4k_sketch_vec(
            &stream,
            codes.as_slice(),
            scales.as_slice(),
            row_scales.as_slice(),
            w(),
            x_q8.slice(t * row_bytes..(t + 1) * row_bytes),
            single.as_mut_slice(),
            counters.as_mut_slice(),
            ROWS_M,
            COLS,
            MARGIN,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched);
        stream.download(single.as_slice(), row).unwrap();
    }
    let mut batch = zeroed::<f32>(&stream, (INPUTS * STRIDE) as usize);
    for n in 1..=INPUTS {
        let launched = k::mmq_q4k_sketch_rows(
            &stream,
            codes.as_slice(),
            scales.as_slice(),
            row_scales.as_slice(),
            w(),
            x_q8.slice(0..n as usize * row_bytes),
            batch.slice_mut(0..((n - 1) * STRIDE + ROWS_M) as usize),
            counters.as_mut_slice(),
            ROWS_M,
            n,
            COLS,
            STRIDE,
            MARGIN,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "sketch rows, {n} rows");
        let mut got = vec![0f32; (INPUTS * STRIDE) as usize];
        stream.download(batch.as_slice(), &mut got).unwrap();
        for t in 0..n as usize {
            let (got, want) = (
                &got[t * STRIDE as usize..t * STRIDE as usize + ROWS_M as usize],
                &want[t * ROWS_M as usize..(t + 1) * ROWS_M as usize],
            );
            assert!(
                got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()),
                "sketch row {t} of {n} differs from its one-row launch"
            );
        }
        let mut words = vec![1u32; k::Q4K_SKETCH_COUNTERS];
        stream.download(counters.as_slice(), &mut words).unwrap();
        assert!(words.iter().all(|&w| w == 0), "sketch counters not cleared");
    }
}

/// A sparse decode pass's indexer as one launch against the key and query
/// projections, the key store, the query norm and rotation and the block
/// pooling as separate launches: every byte of the keys, queries, ring and
/// pooled blocks, twice on the same counters, with and without YaRN.
#[test]
fn fused_indexer_equals_the_separate_launches() {
    const HEADS: u32 = 4;
    const DIM: u32 = 128;
    const COLS: u32 = 2560;
    const RATIO: u32 = 4;
    const ROTARY: u32 = 64;
    const THETA: f32 = 1e7;
    const CAPACITY: u32 = 64;
    const MAX_CONTEXT: u32 = 256;
    let stream = Stream::new().unwrap();
    for (format, yarn) in [(GgmlType::Bf16, false), (GgmlType::F16, true), (GgmlType::F32, false)] {
        for n in 1..=8u32 {
            let seed = 0x1D3E_0000 + n * 16 + u32::from(yarn);
            let encode = |values: &[f32]| match format {
                GgmlType::F16 => f16_bytes(values),
                GgmlType::Bf16 => values
                    .iter()
                    .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
                _ => f32_bytes(values),
            };
            let wk = upload(&stream, &encode(&make_values((DIM * COLS) as usize, seed, 0.03, 0.0)));
            let wq = upload(
                &stream,
                &encode(&make_values((HEADS * DIM * COLS) as usize, seed + 1, 0.03, 0.0)),
            );
            let wk = || QuantSlice::new(wk.as_slice(), format);
            let wq = || QuantSlice::new(wq.as_slice(), format);
            let x = upload(&stream, &make_values((n * COLS) as usize, seed + 2, 1.0, 0.0));
            let q_gamma = upload(&stream, &make_values(DIM as usize, seed + 3, 0.25, 1.0));
            let k_gamma = upload(&stream, &make_values(DIM as usize, seed + 4, 0.25, 1.0));
            let ring0 = make_values((CAPACITY * DIM) as usize, seed + 5, 1.0, 0.0);
            // A position whose rows complete blocks to pool.
            let pos = 37 + n;
            let first = (pos - 9) / RATIO;
            let pool = (pos + n) / RATIO - first;
            let mut start_pos = stream.alloc_indices(1, MAX_CONTEXT - n + 1).unwrap();
            stream.upload_indices(&[pos], &mut start_pos).unwrap();
            let mut first_block = stream.alloc_indices(1, MAX_CONTEXT / RATIO + 1).unwrap();
            stream.upload_indices(&[first], &mut first_block).unwrap();
            let (yarn_enabled, low, high, inv, mscale) =
                if yarn { (1, 2.0, 20.0, 0.25, 1.1) } else { (0, 0.0, 0.0, 1.0, 1.0) };
            let route = |state: Option<&mut DeviceBuffer<u32>>| {
                let mut ik = zeroed::<f32>(&stream, (n * DIM) as usize);
                let mut iq = zeroed::<f32>(&stream, (n * HEADS * DIM) as usize);
                let mut ring = upload(&stream, &ring0);
                let mut blocks = zeroed::<F16>(&stream, (MAX_CONTEXT / RATIO * DIM) as usize);
                match state {
                    Some(state) => {
                        let launched = k::indexer_decode_fused(
                            &stream,
                            wk(),
                            wq(),
                            x.as_slice(),
                            COLS,
                            ik.as_mut_slice(),
                            iq.as_mut_slice(),
                            ring.as_mut_slice(),
                            q_gamma.as_slice(),
                            k_gamma.as_slice(),
                            blocks.as_mut_slice(),
                            first_block.view(),
                            start_pos.view(),
                            n,
                            HEADS,
                            DIM,
                            RATIO,
                            ROTARY,
                            THETA,
                            EPS,
                            CAPACITY,
                            pool,
                            None,
                            yarn_enabled,
                            low,
                            high,
                            inv,
                            mscale,
                            state.as_mut_slice(),
                            k::INDEXER_FUSED_STATE_WORDS,
                            MAX_CONTEXT,
                        )
                        .unwrap();
                        assert_eq!(launched, Launch::Launched, "fused indexer declined");
                    }
                    None => {
                        k::small_gemm(&stream, wk(), x.as_slice(), ik.as_mut_slice(), n, DIM, COLS)
                            .unwrap();
                        k::store_rows(
                            &stream,
                            ik.as_slice(),
                            ring.as_mut_slice(),
                            n,
                            DIM,
                            start_pos.view(),
                            CAPACITY,
                            MAX_CONTEXT,
                        )
                        .unwrap();
                        k::small_gemm(
                            &stream,
                            wq(),
                            x.as_slice(),
                            iq.as_mut_slice(),
                            n,
                            HEADS * DIM,
                            COLS,
                        )
                        .unwrap();
                        k::rms_norm_rows_in_place(
                            &stream,
                            q_gamma.as_slice(),
                            iq.as_mut_slice(),
                            n * HEADS,
                            DIM,
                            1,
                            EPS,
                        )
                        .unwrap();
                        k::rope(
                            &stream,
                            iq.as_mut_slice(),
                            n,
                            HEADS,
                            DIM,
                            ROTARY,
                            start_pos.view(),
                            THETA,
                            None,
                            yarn_enabled,
                            low,
                            high,
                            inv,
                            mscale,
                            MAX_CONTEXT,
                        )
                        .unwrap();
                        k::pool_indexer_blocks(
                            &stream,
                            ring.as_slice(),
                            k_gamma.as_slice(),
                            blocks.as_mut_slice(),
                            first_block.view(),
                            start_pos.view(),
                            n,
                            pool,
                            RATIO,
                            DIM,
                            ROTARY,
                            THETA,
                            EPS,
                            CAPACITY,
                            None,
                            yarn_enabled,
                            low,
                            high,
                            inv,
                            mscale,
                            MAX_CONTEXT,
                        )
                        .unwrap();
                    }
                }
                [
                    bytes(&stream, &ik),
                    bytes(&stream, &iq),
                    bytes(&stream, &ring),
                    bytes(&stream, &blocks),
                ]
            };
            let expected = route(None);
            assert!(expected[3].iter().any(|&b| b != 0), "no block pooled");
            let mut state = zeroed::<u32>(&stream, k::INDEXER_FUSED_STATE_WORDS);
            for _ in 0..2 {
                let got = route(Some(&mut state));
                for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
                    assert!(a == b, "fused indexer changed output {i} at {n} rows ({format:?})");
                }
            }
        }
    }
}
