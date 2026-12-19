//! The one-launch decode mixer (`hc_mix_q8_fused`) writes byte for byte what
//! the separate kernels write: the combine with its norm's Q8_1 rows, the
//! Q8_0 down projection, the SiLU scale with its Q8_1 rows, the Q8_0 up
//! projection and the epilogue with mixed's Q8_1 rows and the inject
//! partials, for 1 to 8 rows, on repeated launches and graph replays (its
//! counters reset), against the session route and the batched route at small
//! and large inputs (`CheckFusedDecodeMixer`), and with the MoE epilogue
//! that writes its block output as the launch's first phase (Gufo #1459,
//! `hc_mix_q8_fused_moe`), at Flash-Next's 2560 x rank 320 and at
//! Qwen4-35B-A3B's 2048 x rank 256 (Gufo #1614's cases of
//! `hc_mix_ops_test`), each through its model's operator table (Gufo #1628:
//! the fused mixer instantiated at the model's geometry). A steered mix
//! (Gufo #2070, `HcFusedMix::steer`) writes what the separate kernels write
//! after the standalone steer of the block output's row (the MoE epilogue's
//! row with it):
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test hc_mix

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{
    DeviceBuffer, DeviceCopy, GgmlType, GraphCache, GraphRun, Launch, QuantSlice, Stream,
};
use gufo_qwen4exp_kernels::{self as k, Qwen4expOps};

const STREAMS: u32 = 4;
const EPS: f32 = 1e-6;

/// The stream width and the mixer's rank.
#[derive(Clone, Copy, Debug)]
struct Shape {
    hidden: u32,
    rank: u32,
}

/// Flash-Next's mixer, the kernels' first geometry.
const FLASH_NEXT: Shape = Shape { hidden: 2560, rank: 320 };
/// Qwen4-35B-A3B's mixer.
const QWEN4: Shape = Shape { hidden: 2048, rank: 256 };

impl Shape {
    fn dim(self) -> u32 {
        STREAMS * self.hidden
    }

    /// Q8_1 columns of each `lo` row: the rank padded to 512 values.
    fn lo_cols(self) -> u32 {
        (k::q8_1_bytes(1, self.rank as usize) / 36 * 32) as u32
    }

    /// The operator table of the model with this mixer
    /// (`OpsForHidden`, `qwen4exp_test_ops.hpp`).
    fn ops(self) -> &'static Qwen4expOps {
        match self.hidden {
            2560 => &gufo_qwen38_flash_next_kernels::OPS,
            2048 => &gufo_qwen4_35b_a3b_kernels::OPS,
            hidden => panic!("no known qwen4exp geometry is {hidden} wide"),
        }
    }
}

/// The weight tail the launch contract requires.
const TAIL: usize = 4096;

fn next_random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// `MakeValues`: values in `[-scale, scale)` from a xorshift stream.
fn make_values(count: usize, mut seed: u32, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| scale * ((next_random(&mut seed) & 0xFFFF) as i32 - 32768) as f32 / 32768.0)
        .collect()
}

/// `MakeQ8_0`: blocks with small half scales and codes in -127..=127, and
/// the zero tail.
fn make_q8_0(blocks: usize, mut seed: u32) -> Vec<u8> {
    let mut bytes = vec![0u8; blocks * 34 + TAIL];
    for block in bytes[..blocks * 34].chunks_mut(34) {
        let scale = gufo_hip::F16::from_f32((1 + next_random(&mut seed) % 13) as f32 / 2048.0);
        block[..2].copy_from_slice(&scale.0.to_le_bytes());
        for code in &mut block[2..] {
            *code = ((next_random(&mut seed) % 255) as i32 - 127) as i8 as u8;
        }
    }
    bytes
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

/// Every output of one mixer, and the inject partials it reads and
/// rewrites.
struct Outputs {
    res: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
    xn_q8: DeviceBuffer<u8>,
    lo: DeviceBuffer<f32>,
    lo_q8: DeviceBuffer<u8>,
    gate: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    mixed_q8: DeviceBuffer<u8>,
    inject: DeviceBuffer<f32>,
    /// What the MoE epilogue of `hc_mix_q8_fused_moe` writes.
    block_out: DeviceBuffer<f32>,
}

impl Outputs {
    fn new(stream: &Stream, n: usize, shape: Shape) -> Self {
        let alloc_f32 = |len| stream.alloc::<f32>(len).unwrap();
        let alloc_u8 = |len| stream.alloc::<u8>(len).unwrap();
        let (hidden, rank, dim) =
            (shape.hidden as usize, shape.rank as usize, shape.dim() as usize);
        Self {
            res: alloc_f32(n * dim),
            xn: alloc_f32(n * dim),
            xn_q8: alloc_u8(k::q8_1_bytes(n, dim)),
            lo: alloc_f32(n * rank),
            lo_q8: alloc_u8(n * shape.lo_cols() as usize / 32 * 36),
            gate: alloc_f32(n * dim),
            mixed: alloc_f32(n * hidden),
            mixed_q8: alloc_u8(k::q8_1_bytes(n, hidden)),
            inject: alloc_f32(n * (STREAMS * k::inject_parts(shape.hidden)) as usize),
            block_out: alloc_f32(n * hidden),
        }
    }

    /// Poisons every output (a skipped write cannot match) and reloads the
    /// residual and the combine's inject partials.
    fn reset(&mut self, stream: &Stream, poison: u8, res: &[f32], inject: &[f32]) {
        stream.fill_bytes(self.xn.as_mut_slice(), poison).unwrap();
        stream.fill_bytes(self.xn_q8.as_mut_slice(), poison).unwrap();
        stream.fill_bytes(self.lo.as_mut_slice(), poison).unwrap();
        stream.fill_bytes(self.lo_q8.as_mut_slice(), poison).unwrap();
        stream.fill_bytes(self.mixed.as_mut_slice(), poison).unwrap();
        stream.fill_bytes(self.mixed_q8.as_mut_slice(), poison).unwrap();
        stream.fill_bytes(self.block_out.as_mut_slice(), poison).unwrap();
        stream.upload(res, self.res.as_mut_slice()).unwrap();
        stream.upload(inject, self.inject.as_mut_slice()).unwrap();
    }
}

#[derive(Clone, Copy, Debug)]
enum Reference {
    /// The session route: hc_combine_q8_1, the Q8_0 GEMVs over its rows,
    /// silu_scale_q8_1 and the Q8_1-writing epilogue.
    Session,
    /// The batched route: hc_combine and the epilogue without rows, each
    /// projection's input quantized on its own.
    Batch,
}

/// With `with_moe`, the fused launch also runs the MoE epilogue that writes
/// block_out (`hc_mix_q8_fused_moe`; reference: moe_epilogue, then the
/// mixer reading it).
fn check_fused_decode_mixer(
    shape: Shape,
    n: u32,
    with_inject: bool,
    input_scale: f32,
    reference: Reference,
    with_moe: bool,
) {
    check_steered_decode_mixer(shape, n, with_inject, input_scale, reference, with_moe, None);
}

/// [`check_fused_decode_mixer`] with the block output's write steered by an
/// ablation (`Some(true)`) or addition term (reference: the standalone
/// steer of the row, then the separate kernels reading it).
fn check_steered_decode_mixer(
    shape: Shape,
    n: u32,
    with_inject: bool,
    input_scale: f32,
    reference: Reference,
    with_moe: bool,
    ablate: Option<bool>,
) {
    let stream = Stream::new().unwrap();
    let rows = n as usize;
    let (hidden, rank, dim, lo_cols) = (shape.hidden, shape.rank, shape.dim(), shape.lo_cols());
    let parts = k::inject_parts(hidden);
    let mixed_count = rows * hidden as usize;
    let inject_count = rows * (STREAMS * parts) as usize;
    let down = upload(&stream, &make_q8_0((rank * dim / 32) as usize, 0x5EED_0001 + n));
    let up = upload(&stream, &make_q8_0((dim * rank / 32) as usize, 0x5EED_0002 + n));
    let down = || QuantSlice::new(down.as_slice(), GgmlType::Q8_0);
    let up = || QuantSlice::new(up.as_slice(), GgmlType::Q8_0);
    let res = make_values(rows * dim as usize, 0x0123_ABCD + n, input_scale);
    let mut block_out =
        upload(&stream, &make_values(mixed_count, 0x0BAD_F00D + n, 0.25 * input_scale));
    // The MoE epilogue's operands: ten slot rows per token, their weights,
    // the shared expert's rows and its gate logit, one of 513 router columns.
    const SLOTS: u32 = 10;
    const GATE_STRIDE: u32 = 513;
    let moe_rows = upload(
        &stream,
        &make_values(mixed_count * SLOTS as usize, 0x0E0E_0000 + n, 0.5 * input_scale),
    );
    let moe_w: Vec<f32> = make_values(rows * SLOTS as usize, 0x0E0E_1000 + n, 0.05)
        .into_iter()
        .map(|v| v + 0.1)
        .collect();
    let moe_w = upload(&stream, &moe_w);
    let moe_shared =
        upload(&stream, &make_values(mixed_count, 0x0E0E_2000 + n, 0.25 * input_scale));
    let moe_gate = upload(&stream, &make_values(rows * GATE_STRIDE as usize, 0x0E0E_3000 + n, 2.0));
    let gate_len = (rows - 1) * GATE_STRIDE as usize + 1;
    let moe_gate = || moe_gate.slice(GATE_STRIDE as usize - 1..GATE_STRIDE as usize - 1 + gate_len);
    if with_moe {
        k::moe_epilogue(
            &stream,
            moe_rows.as_slice(),
            moe_w.as_slice(),
            moe_shared.as_slice(),
            moe_gate(),
            GATE_STRIDE,
            block_out.as_mut_slice(),
            n,
            SLOTS,
            hidden,
        )
        .unwrap();
    }
    let block_out = block_out;
    // The steering term: a unit direction for ablation.
    let term = ablate.map(|ablate| {
        let mut v = make_values(hidden as usize, 0x57EE_0000 + n, 1.0);
        if ablate {
            let norm = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
        }
        (upload(&stream, &v), if ablate { 0.75 } else { 1.5 }, ablate)
    });
    let steered = term.as_ref().map(|(v, coefficient, ablate)| {
        let mut rows = stream.alloc::<f32>(mixed_count).unwrap();
        stream.copy(block_out.as_slice(), rows.as_mut_slice()).unwrap();
        gufo_lora_kernels::steer(
            &stream,
            rows.as_mut_slice(),
            v.as_slice(),
            *coefficient,
            *ablate,
            n,
            hidden,
            hidden as usize,
        )
        .unwrap();
        rows
    });
    let reference_block = steered.as_ref().unwrap_or(&block_out);
    let (steer_v, steer_c, steer_a) = match &term {
        Some((v, coefficient, ablate)) => (Some(v.as_slice()), *coefficient, *ablate),
        None => (None, 0.0, false),
    };
    let inject = make_values(inject_count, 0xC0FF_EE00 + n, 0.05);
    let gamma: Vec<f32> =
        make_values(dim as usize, 0x6A6A_6A6A, 0.25).into_iter().map(|g| g + 1.0).collect();
    let gamma = upload(&stream, &gamma);
    let inject_w = upload(&stream, &make_values((STREAMS * dim) as usize, 0x1F1F_1F1F, 0.02));
    let inject_w = || with_inject.then(|| inject_w.as_slice());
    let scale = 1.0 / STREAMS as f32;

    let mut reference_out = Outputs::new(&stream, rows, shape);
    reference_out.reset(&stream, 0x5A, &res, &inject);
    let r = &mut reference_out;
    let launched = |result: Result<Launch, gufo_hip::LaunchError>| {
        assert_eq!(result.unwrap(), Launch::Launched);
    };
    match reference {
        Reference::Session => {
            launched(k::hc_combine_q8_1(
                &stream,
                r.res.as_mut_slice(),
                reference_block.as_slice(),
                r.inject.as_slice(),
                parts,
                gamma.as_slice(),
                r.xn.as_mut_slice(),
                r.xn_q8.as_mut_slice(),
                n,
                hidden,
                STREAMS,
                EPS,
                None,
                0.0,
                false,
            ));
            launched(k::mmq_q8_dense_vec(
                &stream,
                down(),
                r.xn_q8.as_slice(),
                r.lo.as_mut_slice(),
                rank,
                n,
                dim,
            ));
            // The lo rows are Q8_1 rows padded to 512 values, as in the
            // session route's staging slot.
            launched(k::silu_scale_q8_1(
                &stream,
                r.lo.as_mut_slice(),
                scale,
                r.lo_q8.as_mut_slice(),
                n,
                rank,
            ));
            launched(k::mmq_q8_dense_vec(
                &stream,
                up(),
                r.lo_q8.as_slice(),
                r.gate.as_mut_slice(),
                dim,
                n,
                rank,
            ));
            launched(match inject_w() {
                Some(w) => k::hc_mix_epilogue_inject_q8_1(
                    &stream,
                    r.xn.as_slice(),
                    r.gate.as_slice(),
                    w,
                    r.mixed.as_mut_slice(),
                    r.inject.as_mut_slice(),
                    r.mixed_q8.as_mut_slice(),
                    n,
                    hidden,
                    STREAMS,
                ),
                None => k::hc_mix_epilogue_q8_1(
                    &stream,
                    r.xn.as_slice(),
                    r.gate.as_slice(),
                    r.mixed.as_mut_slice(),
                    r.mixed_q8.as_mut_slice(),
                    n,
                    hidden,
                    STREAMS,
                ),
            });
        }
        Reference::Batch => {
            k::hc_combine(
                &stream,
                r.res.as_mut_slice(),
                reference_block.as_slice(),
                r.inject.as_slice(),
                parts,
                Some(gamma.as_slice()),
                r.xn.as_mut_slice(),
                n,
                hidden,
                STREAMS,
                EPS,
                true,
                None,
                0.0,
                false,
            )
            .unwrap();
            launched(k::mmq_quantize_q8_1(
                &stream,
                r.xn.as_slice(),
                r.xn_q8.as_mut_slice(),
                n,
                dim,
            ));
            launched(k::mmq_q8_dense_vec(
                &stream,
                down(),
                r.xn_q8.as_slice(),
                r.lo.as_mut_slice(),
                rank,
                n,
                dim,
            ));
            k::silu_scale(&stream, r.lo.as_mut_slice(), scale, rows * rank as usize).unwrap();
            launched(k::mmq_quantize_q8_1(
                &stream,
                r.lo.as_slice(),
                r.lo_q8.as_mut_slice(),
                n,
                rank,
            ));
            launched(k::mmq_q8_dense_vec(
                &stream,
                up(),
                r.lo_q8.as_slice(),
                r.gate.as_mut_slice(),
                dim,
                n,
                rank,
            ));
            match inject_w() {
                Some(w) => k::hc_mix_epilogue_inject(
                    &stream,
                    r.xn.as_slice(),
                    r.gate.as_slice(),
                    w,
                    r.mixed.as_mut_slice(),
                    r.inject.as_mut_slice(),
                    n,
                    hidden,
                    STREAMS,
                ),
                None => k::hc_mix_epilogue(
                    &stream,
                    r.xn.as_slice(),
                    r.gate.as_slice(),
                    r.mixed.as_mut_slice(),
                    n,
                    hidden,
                    STREAMS,
                ),
            }
            .unwrap();
            launched(k::mmq_quantize_q8_1(
                &stream,
                r.mixed.as_slice(),
                r.mixed_q8.as_mut_slice(),
                n,
                hidden,
            ));
        }
    }

    let ops = shape.ops();
    let mut state = stream.alloc::<u32>(ops.hc_mix_q8_fused_state_words).unwrap();
    stream.fill_bytes(state.as_mut_slice(), 0).unwrap();
    let mut out = Outputs::new(&stream, rows, shape);
    let inject_len = inject_count;
    let fused = |stream: &Stream, out: &mut Outputs, state: &mut DeviceBuffer<u32>| {
        if with_moe {
            (ops.hc_mix_q8_fused_moe)(
                stream,
                down(),
                up(),
                out.res.as_mut_slice(),
                out.block_out.as_mut_slice(),
                out.inject.as_mut_slice(),
                parts,
                gamma.as_slice(),
                out.xn.as_mut_slice(),
                out.xn_q8.as_mut_slice(),
                out.lo.as_mut_slice(),
                out.lo_q8.as_mut_slice(),
                lo_cols,
                inject_w(),
                out.mixed.as_mut_slice(),
                Some(out.mixed_q8.as_mut_slice()),
                hidden,
                STREAMS,
                rank,
                EPS,
                scale,
                // The down weights stand in for the next projection's.
                Some(down().bytes().range(0..4096)),
                4096,
                moe_rows.as_slice(),
                moe_w.as_slice(),
                moe_shared.as_slice(),
                moe_gate(),
                GATE_STRIDE,
                SLOTS,
                state.as_mut_slice(),
                ops.hc_mix_q8_fused_state_words,
                n,
                steer_v,
                steer_c,
                steer_a,
                inject_len,
            )
        } else {
            (ops.hc_mix_q8_fused)(
                stream,
                down(),
                up(),
                out.res.as_mut_slice(),
                block_out.as_slice(),
                out.inject.as_mut_slice(),
                parts,
                gamma.as_slice(),
                out.xn.as_mut_slice(),
                out.xn_q8.as_mut_slice(),
                out.lo.as_mut_slice(),
                out.lo_q8.as_mut_slice(),
                lo_cols,
                inject_w(),
                out.mixed.as_mut_slice(),
                Some(out.mixed_q8.as_mut_slice()),
                hidden,
                STREAMS,
                rank,
                EPS,
                scale,
                None,
                0,
                state.as_mut_slice(),
                ops.hc_mix_q8_fused_state_words,
                n,
                steer_v,
                steer_c,
                steer_a,
                inject_len,
            )
        }
    };
    let what = format!(
        "{shape:?}, {n} rows, inject {with_inject}, scale {input_scale}, {reference:?}, \
         ablate {ablate:?}"
    );
    let compare = |out: &Outputs, when: &str| {
        let same = |a: &[u8], b: &[u8], name: &str| {
            assert!(a == b, "fused decode mixer changed {name} ({when}, {what})");
        };
        let r = &reference_out;
        same(&bytes(&stream, &r.res), &bytes(&stream, &out.res), "res");
        same(&bytes(&stream, &r.xn), &bytes(&stream, &out.xn), "xn");
        same(&bytes(&stream, &r.xn_q8), &bytes(&stream, &out.xn_q8), "xn Q8_1");
        same(&bytes(&stream, &r.lo), &bytes(&stream, &out.lo), "lo");
        // Only each row's rank / 32 blocks are written; its padding keeps the
        // poison.
        let (lo_ref, lo_out) = (bytes(&stream, &r.lo_q8), bytes(&stream, &out.lo_q8));
        for t in 0..rows {
            let row = t * lo_cols as usize / 32 * 36;
            let blocks = row..row + rank as usize / 32 * 36;
            same(&lo_ref[blocks.clone()], &lo_out[blocks], "lo Q8_1");
        }
        same(&bytes(&stream, &r.mixed), &bytes(&stream, &out.mixed), "mixed");
        same(&bytes(&stream, &r.mixed_q8), &bytes(&stream, &out.mixed_q8), "mixed Q8_1");
        same(&bytes(&stream, &r.inject), &bytes(&stream, &out.inject), "inject partials");
        if with_moe {
            same(&bytes(&stream, &block_out), &bytes(&stream, &out.block_out), "MoE block_out");
        }
    };
    // Eager launches, then a captured graph replayed from poisoned outputs.
    for launch in 0..3u8 {
        out.reset(&stream, 0xA5 + launch, &res, &inject);
        assert_eq!(fused(&stream, &mut out, &mut state).unwrap(), Launch::Launched);
        compare(&out, "eager");
    }
    let mut graphs = GraphCache::new().with_validation(true);
    let mut runs = Vec::new();
    for replay in 0..4u8 {
        out.reset(&stream, 0x3C + replay, &res, &inject);
        let run = graphs
            .run(&stream, 0u32, |s| {
                assert_eq!(fused(s, &mut out, &mut state)?, Launch::Launched);
                Ok(())
            })
            .unwrap();
        runs.push(run);
        compare(&out, "graph");
    }
    use GraphRun::*;
    assert_eq!(runs, [Eager, Captured, Replayed, Replayed]);
    // The compared outputs are finite and carry signal.
    for buffer in [&out.res, &out.xn, &out.lo, &out.mixed] {
        let mut values = vec![0f32; buffer.len()];
        stream.download(buffer.as_slice(), &mut values).unwrap();
        assert!(values.iter().all(|v| v.is_finite()), "{what}");
        let nonzero = values.iter().filter(|&&v| v != 0.0).count();
        assert!(nonzero * 10 >= values.len() * 9, "mostly zero ({what})");
    }
}

#[test]
fn fused_decode_mixer_equals_the_session_route() {
    for n in 1..=8 {
        check_fused_decode_mixer(FLASH_NEXT, n, true, 1.0, Reference::Session, false);
    }
    check_fused_decode_mixer(FLASH_NEXT, 1, false, 1.0, Reference::Session, false);
    check_fused_decode_mixer(FLASH_NEXT, 5, false, 1.0, Reference::Session, false);
}

#[test]
fn fused_decode_mixer_equals_the_batched_route() {
    for n in 1..=8 {
        for with_inject in [false, true] {
            for scale in [1e-4, 1.0, 1e4] {
                check_fused_decode_mixer(
                    FLASH_NEXT,
                    n,
                    with_inject,
                    scale,
                    Reference::Batch,
                    false,
                );
            }
        }
    }
}

/// Gufo #1459: the MoE epilogue as the fused mixer's first phase, and the
/// next projection's head loaded by idle blocks.
#[test]
fn fused_decode_mixer_runs_the_moe_epilogue() {
    for n in 1..=8 {
        for scale in [1e-4, 1.0, 1e4] {
            check_fused_decode_mixer(FLASH_NEXT, n, n % 2 == 1, scale, Reference::Session, true);
        }
    }
}

/// Gufo #1614: the one-launch mixer at Qwen4-35B-A3B's 2048 x rank 256,
/// against both routes and with the MoE epilogue.
#[test]
fn fused_decode_mixer_at_the_qwen4_shape() {
    for n in 1..=8 {
        check_fused_decode_mixer(QWEN4, n, true, 1.0, Reference::Session, false);
        check_fused_decode_mixer(QWEN4, n, n % 2 == 0, 1e4, Reference::Session, true);
        check_fused_decode_mixer(QWEN4, n, true, 1e-4, Reference::Batch, false);
    }
}

/// Gufo #2070: the steered mix at both geometries, with and without the
/// MoE epilogue, against both routes.
#[test]
fn steered_decode_mixer_equals_the_steered_routes() {
    for shape in [FLASH_NEXT, QWEN4] {
        for n in [1, 3, 8] {
            for ablate in [true, false] {
                let steer = Some(ablate);
                check_steered_decode_mixer(shape, n, true, 1.0, Reference::Session, false, steer);
                check_steered_decode_mixer(shape, n, n == 3, 1.0, Reference::Batch, false, steer);
                check_steered_decode_mixer(shape, n, n != 3, 1.0, Reference::Session, true, steer);
            }
        }
    }
}
