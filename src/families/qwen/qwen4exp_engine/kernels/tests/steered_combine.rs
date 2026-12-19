//! A combine that folds a write's steering term into its read of the block
//! output (Gufo #2070) writes the bits of the eager route, the standalone
//! steer of the row followed by the unsteered combine: hc_combine in its
//! prefill and decode forms, its Q8_1 rows and its F16 norm, the deferring
//! combine (whose stored-back row is the eagerly steered row, which the
//! update it defers then reads), and the fused MoE combine, whose epilogue
//! row is steered once it is built, for ablation and addition at
//! Flash-Next's and Qwen4-35B-A3B's widths. The one-launch decode mixer's
//! steered form is in `hc_mix.rs`:
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test steered_combine

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceCopy, F16, Launch, Stream};
use gufo_qwen4exp_kernels as k;

const STREAMS: usize = 4;
const EPS: f32 = 1e-6;
/// Flash-Next's and Qwen4-35B-A3B's stream widths.
const WIDTHS: [usize; 2] = [2560, 2048];

/// A deterministic value in `[-scale, scale)`.
fn uniform(seed: &mut u32, scale: f32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((*seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
}

fn random(seed: &mut u32, count: usize, scale: f32) -> Vec<f32> {
    (0..count).map(|_| uniform(seed, scale)).collect()
}

fn upload<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

/// A Q8 tile buffer cleared to zero: the combines leave the tiles' padding
/// unwritten (Gufo's hc_route_ops_test clears its Q8 buffers too), so both
/// routes compare the same bytes there.
fn q8_tiles(stream: &Stream, bytes: usize) -> DeviceBuffer<u8> {
    let mut buffer = stream.alloc::<u8>(bytes).unwrap();
    stream.fill_bytes(buffer.as_mut_slice(), 0).unwrap();
    buffer
}

fn download<T: DeviceCopy + Default + Clone>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut host = vec![T::default(); buffer.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host
}

fn bits(stream: &Stream, buffer: &DeviceBuffer<f32>) -> Vec<u32> {
    download(stream, buffer).iter().map(|v| v.to_bits()).collect()
}

fn half_bits(stream: &Stream, buffer: &DeviceBuffer<F16>) -> Vec<u16> {
    download(stream, buffer).iter().map(|v| v.0).collect()
}

/// One steering term: a unit direction for ablation, any for addition.
struct Term {
    v: DeviceBuffer<f32>,
    coefficient: f32,
    ablate: bool,
}

impl Term {
    fn new(stream: &Stream, hidden: usize, ablate: bool, seed: u32) -> Self {
        let mut seed = seed;
        let mut v = random(&mut seed, hidden, 1.0);
        if ablate {
            let norm = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
        }
        let coefficient = if ablate { 0.75 } else { 1.5 };
        Self { v: upload(stream, &v), coefficient, ablate }
    }

    /// A copy of `rows` hidden-wide rows of `block` with the term applied by
    /// the standalone kernel (the eager route).
    fn steered(&self, stream: &Stream, block: &[f32], rows: usize) -> DeviceBuffer<f32> {
        let mut out = upload(stream, block);
        let hidden = self.v.len();
        gufo_lora_kernels::steer(
            stream,
            out.as_mut_slice(),
            self.v.as_slice(),
            self.coefficient,
            self.ablate,
            rows as u32,
            hidden as u32,
            hidden,
        )
        .unwrap();
        out
    }
}

/// Both terms at each width.
fn terms(stream: &Stream, hidden: usize) -> [Term; 2] {
    [Term::new(stream, hidden, true, 0x5EE7_0001), Term::new(stream, hidden, false, 0x5EE7_0002)]
}

#[test]
fn combines_fold_the_write_steering() {
    let stream = Stream::new().unwrap();
    let mut seed = 0x2070_0001;
    for hidden in WIDTHS {
        let hc = STREAMS * hidden;
        let parts = 3;
        for term in terms(&stream, hidden) {
            // hc_combine: prefill and decode forms; decode rows also take
            // the Q8_1-writing combine.
            for (n, decode) in [(17usize, false), (3, true), (8, true)] {
                let res = random(&mut seed, n * hc, 1.0);
                let block = random(&mut seed, n * hidden, 0.5);
                let inject = upload(&stream, &random(&mut seed, n * STREAMS * parts, 0.5));
                let gamma: Vec<f32> = random(&mut seed, hc, 0.5).iter().map(|g| g + 1.0).collect();
                let gamma = upload(&stream, &gamma);
                let steered = term.steered(&stream, &block, n);
                let block = upload(&stream, &block);
                let combine = |fused: bool| {
                    let mut res = upload(&stream, &res);
                    let mut xn = stream.alloc::<f32>(n * hc).unwrap();
                    let (block, v) =
                        if fused { (&block, Some(term.v.as_slice())) } else { (&steered, None) };
                    k::hc_combine(
                        &stream,
                        res.as_mut_slice(),
                        block.as_slice(),
                        inject.as_slice(),
                        parts as u32,
                        Some(gamma.as_slice()),
                        xn.as_mut_slice(),
                        n as u32,
                        hidden as u32,
                        STREAMS as u32,
                        EPS,
                        decode,
                        v,
                        if fused { term.coefficient } else { 0.0 },
                        fused && term.ablate,
                    )
                    .unwrap();
                    (bits(&stream, &res), bits(&stream, &xn))
                };
                let what = format!("hc_combine {hidden} n {n} ablate {}", term.ablate);
                assert!(combine(true) == combine(false), "{what}");
                if !decode {
                    continue;
                }
                let rows = |fused: bool| {
                    let mut res = upload(&stream, &res);
                    let mut xn = stream.alloc::<f32>(n * hc).unwrap();
                    let mut rows = q8_tiles(&stream, k::q8_1_bytes(n, hc));
                    let (block, v) =
                        if fused { (&block, Some(term.v.as_slice())) } else { (&steered, None) };
                    let launched = k::hc_combine_q8_1(
                        &stream,
                        res.as_mut_slice(),
                        block.as_slice(),
                        inject.as_slice(),
                        parts as u32,
                        gamma.as_slice(),
                        xn.as_mut_slice(),
                        rows.as_mut_slice(),
                        n as u32,
                        hidden as u32,
                        STREAMS as u32,
                        EPS,
                        v,
                        if fused { term.coefficient } else { 0.0 },
                        fused && term.ablate,
                    )
                    .unwrap();
                    assert_eq!(launched, Launch::Launched);
                    (bits(&stream, &res), bits(&stream, &xn), download(&stream, &rows))
                };
                assert!(rows(true) == rows(false), "Q8_1 {what}");
            }
        }
    }
}

#[test]
fn f16_and_deferring_combines_fold_the_write_steering() {
    const TOKENS: usize = 130;
    let stream = Stream::new().unwrap();
    let mut seed = 0x2070_0002;
    for hidden in WIDTHS {
        let hc = STREAMS * hidden;
        let parts = k::inject_parts_vec4(hidden as u32) as usize;
        let q8t = TOKENS.div_ceil(128) * 8 * (hc / 32) * 576;
        for term in terms(&stream, hidden) {
            let res = random(&mut seed, TOKENS * hc, 1.0);
            let block = random(&mut seed, TOKENS * hidden, 0.5);
            let inject = random(&mut seed, TOKENS * STREAMS * parts, 0.5);
            let gamma: Vec<f32> = random(&mut seed, hc, 0.5).iter().map(|g| g + 1.0).collect();
            let gamma = upload(&stream, &gamma);
            let steered = download(&stream, &term.steered(&stream, &block, TOKENS));
            let what = format!("{hidden} ablate {}", term.ablate);

            let plain = |fused: bool| {
                let mut res = upload(&stream, &res);
                let mut xn = stream.alloc::<F16>(TOKENS * hc).unwrap();
                let mut xn_q8 = q8_tiles(&stream, q8t);
                let block = upload(&stream, if fused { &block } else { &steered });
                let inject = upload(&stream, &inject);
                k::hc_combine_f16(
                    &stream,
                    res.as_mut_slice(),
                    block.as_slice(),
                    inject.as_slice(),
                    parts as u32,
                    gamma.as_slice(),
                    xn.as_mut_slice(),
                    Some(xn_q8.as_mut_slice()),
                    TOKENS as u32,
                    hidden as u32,
                    STREAMS as u32,
                    EPS,
                    fused.then(|| term.v.as_slice()),
                    if fused { term.coefficient } else { 0.0 },
                    fused && term.ablate,
                )
                .unwrap();
                (bits(&stream, &res), half_bits(&stream, &xn), download(&stream, &xn_q8))
            };
            assert!(plain(true) == plain(false), "hc_combine_f16 {what}");

            // The deferring combine leaves the residual, stores the stream
            // weights and the steered row; applying the update reads both.
            let deferring = |fused: bool| {
                let mut res = upload(&stream, &res);
                let mut block = upload(&stream, if fused { &block } else { &steered });
                let mut inject = upload(&stream, &inject);
                let mut xn = stream.alloc::<F16>(TOKENS * hc).unwrap();
                let mut xn_q8 = q8_tiles(&stream, q8t);
                let mut defer = stream.alloc::<f32>(TOKENS * STREAMS).unwrap();
                let launched = k::hc_combine_f16_deferred(
                    &stream,
                    res.as_mut_slice(),
                    block.as_mut_slice(),
                    inject.as_mut_slice(),
                    parts as u32,
                    gamma.as_slice(),
                    xn.as_mut_slice(),
                    Some(xn_q8.as_mut_slice()),
                    TOKENS as u32,
                    hidden as u32,
                    STREAMS as u32,
                    EPS,
                    defer.as_mut_slice(),
                    None,
                    None,
                    fused.then(|| term.v.as_slice()),
                    if fused { term.coefficient } else { 0.0 },
                    fused && term.ablate,
                    parts as u32,
                )
                .unwrap();
                assert_eq!(launched, Launch::Launched, "deferring {what}");
                let outputs = (
                    bits(&stream, &block),
                    half_bits(&stream, &xn),
                    download(&stream, &xn_q8),
                    bits(&stream, &defer),
                );
                k::hc_apply_deferred(
                    &stream,
                    res.as_mut_slice(),
                    block.as_slice(),
                    defer.as_slice(),
                    TOKENS as u32,
                    hidden as u32,
                )
                .unwrap();
                (outputs, bits(&stream, &res))
            };
            let (fused, eager) = (deferring(true), deferring(false));
            assert!(fused.0.0 == eager.0.0, "stored-back row {what}");
            assert!(fused == eager, "hc_combine_f16_deferred {what}");
        }
    }
}

#[test]
fn fused_moe_combine_steers_its_epilogue_row() {
    const TOKENS: usize = 130;
    let stream = Stream::new().unwrap();
    let mut seed = 0x2070_0003;
    for (hidden, used, gate_stride) in [(2560usize, 10usize, 513usize), (2048, 8, 257)] {
        let hc = STREAMS * hidden;
        let parts = k::inject_parts_vec4(hidden as u32) as usize;
        let q8t = TOKENS.div_ceil(128) * 8 * (hc / 32) * 576;
        let residual = random(&mut seed, TOKENS * hc, 1.0);
        let experts = upload(&stream, &random(&mut seed, TOKENS * used * hidden, 0.5));
        let mut experts_half = stream.alloc::<F16>(TOKENS * used * hidden).unwrap();
        k::narrow_f16(
            &stream,
            experts.as_slice(),
            experts_half.as_mut_slice(),
            TOKENS * used * hidden,
        )
        .unwrap();
        let weights = upload(&stream, &random(&mut seed, TOKENS * used, 1.0));
        let shared = upload(&stream, &random(&mut seed, TOKENS * hidden, 0.5));
        let gate = upload(&stream, &random(&mut seed, TOKENS * gate_stride, 2.0));
        let inject = upload(&stream, &random(&mut seed, TOKENS * STREAMS * parts, 0.5));
        let gamma: Vec<f32> = random(&mut seed, hc, 0.5).iter().map(|g| g + 1.0).collect();
        let gamma = upload(&stream, &gamma);
        for term in terms(&stream, hidden) {
            let what = format!("{hidden} ablate {}", term.ablate);
            // The fused combine with the term, with and without the norm:
            // the same residual.
            let fused = |normalize: bool| {
                let mut res = upload(&stream, &residual);
                let mut xn = stream.alloc::<F16>(TOKENS * hc).unwrap();
                let mut xn_q8 = q8_tiles(&stream, q8t);
                let launched = k::hc_combine_moe_f16(
                    &stream,
                    res.as_mut_slice(),
                    experts_half.as_slice(),
                    weights.as_slice(),
                    shared.as_slice(),
                    gate.as_slice(),
                    gate_stride as u32,
                    used as u32,
                    inject.as_slice(),
                    parts as u32,
                    normalize.then(|| gamma.as_slice()),
                    normalize.then(|| xn.as_mut_slice()),
                    normalize.then(|| xn_q8.as_mut_slice()),
                    TOKENS as u32,
                    hidden as u32,
                    STREAMS as u32,
                    EPS,
                    None,
                    false,
                    Some(term.v.as_slice()),
                    term.coefficient,
                    term.ablate,
                )
                .unwrap();
                assert_eq!(launched, Launch::Launched, "{what}");
                bits(&stream, &res)
            };
            let with_norm = fused(true);
            assert!(with_norm == fused(false), "the norm changed the steered residual {what}");
            // The eager route: the epilogue's row, steered, then the
            // residual-only combine.
            let mut block_out = stream.alloc::<f32>(TOKENS * hidden).unwrap();
            k::moe_epilogue_vec4_f16(
                &stream,
                experts_half.as_slice(),
                weights.as_slice(),
                shared.as_slice(),
                gate.as_slice(),
                gate_stride as u32,
                block_out.as_mut_slice(),
                TOKENS as u32,
                used as u32,
                hidden as u32,
            )
            .unwrap();
            let steered = term.steered(&stream, &download(&stream, &block_out), TOKENS);
            let mut separate = upload(&stream, &residual);
            let mut unused = stream.alloc::<f32>(TOKENS * hc).unwrap();
            k::hc_combine(
                &stream,
                separate.as_mut_slice(),
                steered.as_slice(),
                inject.as_slice(),
                parts as u32,
                None,
                unused.as_mut_slice(),
                TOKENS as u32,
                hidden as u32,
                STREAMS as u32,
                EPS,
                false,
                None,
                0.0,
                false,
            )
            .unwrap();
            assert!(bits(&stream, &separate) == with_norm, "fused MoE combine {what}");
        }
    }
}

/// Diagnostic (Gufo #2070): one layer of a 40-row prefill pass with an F32
/// residual on the kernels of each steering route, at Flash-Next's and
/// Qwen4-35B-A3B's widths. The fused route's FFN combine defers the mixer
/// update and steers the mixer row as it reads it, and the next mixer's
/// combine applies that update with the MoE epilogue it builds and steers;
/// the eager route (`KeepsOutputs`) steers the mixer row with the standalone
/// kernel, stores the residual in an unsteered FFN combine, runs the
/// separate MoE epilogue, steers its row (the ablation, then an addition at
/// coefficient 0) and combines it unsteered.
///
/// The FFN norm, its Q8 rows and the residual after the MoE combine have
/// the same bits on both routes, which it asserts. The next mixer's norm
/// and its Q8 rows differ at both widths on gfx1151, which it only
/// reports: Gufo's own route difference, since the
/// fused MoE combine pins its square sum while the eager route's unsteered
/// `HcCombineVec4Kernel` instantiation leaves its order to the compiler.
/// Gufo never claims the routes agree, so the model checks hold each route
/// to the C++ engine's logits of the same route (`text_lora.rs` of each
/// model, `cpp_steering_dump.cpp`); these kernels are Gufo's:
/// cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test steered_combine -- --ignored --nocapture fused_and_eager_layer_routes
#[test]
#[ignore = "diagnostic: where Gufo's fused and eager steering routes part"]
fn fused_and_eager_layer_routes() {
    const TOKENS: usize = 40;
    let stream = Stream::new().unwrap();
    let mut seed = 0x2070_0004;
    let mut differ = Vec::new();
    for (hidden, used, gate_stride) in [(2560usize, 10usize, 513usize), (2048, 8, 257)] {
        let hc = STREAMS * hidden;
        let parts = k::inject_parts_vec4(hidden as u32) as usize;
        let q8t = TOKENS.div_ceil(128) * 8 * (hc / 32) * 576;
        let residual = random(&mut seed, TOKENS * hc, 1.0);
        let mixer = random(&mut seed, TOKENS * hidden, 0.5);
        let ffn_inject = random(&mut seed, TOKENS * STREAMS * parts, 0.5);
        let attn_inject = random(&mut seed, TOKENS * STREAMS * parts, 0.5);
        let gammas: [Vec<f32>; 2] =
            std::array::from_fn(|_| random(&mut seed, hc, 0.5).iter().map(|g| g + 1.0).collect());
        let experts = upload(&stream, &random(&mut seed, TOKENS * used * hidden, 0.5));
        let mut experts_half = stream.alloc::<F16>(TOKENS * used * hidden).unwrap();
        k::narrow_f16(
            &stream,
            experts.as_slice(),
            experts_half.as_mut_slice(),
            TOKENS * used * hidden,
        )
        .unwrap();
        let weights = upload(&stream, &random(&mut seed, TOKENS * used, 1.0));
        let shared = upload(&stream, &random(&mut seed, TOKENS * hidden, 0.5));
        let gate = upload(&stream, &random(&mut seed, TOKENS * gate_stride, 2.0));
        let (ffn_gamma, attn_gamma) = (upload(&stream, &gammas[0]), upload(&stream, &gammas[1]));
        let mixer_term = Term::new(&stream, hidden, true, 0x5EE7_0003);
        let moe_term = Term::new(&stream, hidden, true, 0x5EE7_0004);
        let zero_addition =
            Term { coefficient: 0.0, ..Term::new(&stream, hidden, false, 0x5EE7_0005) };

        // Fused: the deferring steered FFN combine, then the prior MoE
        // combine with the MoE write's term.
        let fused = {
            let mut res = upload(&stream, &residual);
            let mut block = upload(&stream, &mixer);
            let mut inject = upload(&stream, &ffn_inject);
            let mut xn = stream.alloc::<F16>(TOKENS * hc).unwrap();
            let mut xn_q8 = q8_tiles(&stream, q8t);
            let mut defer = stream.alloc::<f32>(TOKENS * STREAMS).unwrap();
            let launched = k::hc_combine_f16_deferred(
                &stream,
                res.as_mut_slice(),
                block.as_mut_slice(),
                inject.as_mut_slice(),
                parts as u32,
                ffn_gamma.as_slice(),
                xn.as_mut_slice(),
                Some(xn_q8.as_mut_slice()),
                TOKENS as u32,
                hidden as u32,
                STREAMS as u32,
                EPS,
                defer.as_mut_slice(),
                None,
                None,
                Some(mixer_term.v.as_slice()),
                mixer_term.coefficient,
                mixer_term.ablate,
                parts as u32,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched, "deferring combine at {hidden}");
            let ffn = (half_bits(&stream, &xn), download(&stream, &xn_q8));
            let mut inject = upload(&stream, &attn_inject);
            let mut xn = stream.alloc::<F16>(TOKENS * hc).unwrap();
            let mut xn_q8 = q8_tiles(&stream, q8t);
            let launched = k::hc_combine_moe_f16_prior(
                &stream,
                res.as_mut_slice(),
                experts_half.as_slice(),
                weights.as_slice(),
                shared.as_slice(),
                gate.as_slice(),
                gate_stride as u32,
                used as u32,
                inject.as_mut_slice(),
                parts as u32,
                Some(attn_gamma.as_slice()),
                Some(xn.as_mut_slice()),
                Some(xn_q8.as_mut_slice()),
                TOKENS as u32,
                hidden as u32,
                STREAMS as u32,
                EPS,
                block.as_slice(),
                defer.as_slice(),
                None,
                None,
                false,
                Some(moe_term.v.as_slice()),
                moe_term.coefficient,
                moe_term.ablate,
                parts as u32,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched, "prior MoE combine at {hidden}");
            (ffn, bits(&stream, &res), half_bits(&stream, &xn), download(&stream, &xn_q8))
        };

        // Eager: standalone steers before unsteered combines.
        let eager = {
            let mut res = upload(&stream, &residual);
            let block = mixer_term.steered(&stream, &mixer, TOKENS);
            let inject = upload(&stream, &ffn_inject);
            let mut xn = stream.alloc::<F16>(TOKENS * hc).unwrap();
            let mut xn_q8 = q8_tiles(&stream, q8t);
            k::hc_combine_f16(
                &stream,
                res.as_mut_slice(),
                block.as_slice(),
                inject.as_slice(),
                parts as u32,
                ffn_gamma.as_slice(),
                xn.as_mut_slice(),
                Some(xn_q8.as_mut_slice()),
                TOKENS as u32,
                hidden as u32,
                STREAMS as u32,
                EPS,
                None,
                0.0,
                false,
            )
            .unwrap();
            let ffn = (half_bits(&stream, &xn), download(&stream, &xn_q8));
            let mut block_out = stream.alloc::<f32>(TOKENS * hidden).unwrap();
            k::moe_epilogue_vec4_f16(
                &stream,
                experts_half.as_slice(),
                weights.as_slice(),
                shared.as_slice(),
                gate.as_slice(),
                gate_stride as u32,
                block_out.as_mut_slice(),
                TOKENS as u32,
                used as u32,
                hidden as u32,
            )
            .unwrap();
            let steered = moe_term.steered(&stream, &download(&stream, &block_out), TOKENS);
            let steered = zero_addition.steered(&stream, &download(&stream, &steered), TOKENS);
            let inject = upload(&stream, &attn_inject);
            let mut xn = stream.alloc::<F16>(TOKENS * hc).unwrap();
            let mut xn_q8 = q8_tiles(&stream, q8t);
            k::hc_combine_f16(
                &stream,
                res.as_mut_slice(),
                steered.as_slice(),
                inject.as_slice(),
                parts as u32,
                attn_gamma.as_slice(),
                xn.as_mut_slice(),
                Some(xn_q8.as_mut_slice()),
                TOKENS as u32,
                hidden as u32,
                STREAMS as u32,
                EPS,
                None,
                0.0,
                false,
            )
            .unwrap();
            (ffn, bits(&stream, &res), half_bits(&stream, &xn), download(&stream, &xn_q8))
        };
        // (output, same bits, whether both routes must agree on it)
        let outputs = [
            ("FFN norm", fused.0.0 == eager.0.0, true),
            ("FFN norm Q8", fused.0.1 == eager.0.1, true),
            ("residual after the MoE combine", fused.1 == eager.1, true),
            ("next mixer norm", fused.2 == eager.2, false),
            ("next mixer norm Q8", fused.3 == eager.3, false),
        ];
        for (what, same, held) in outputs {
            let known = if held { "" } else { " (Gufo's route difference)" };
            eprintln!("{hidden}: {what}: {}{known}", if same { "same bits" } else { "differs" });
            if held && !same {
                differ.push(format!("{hidden}: {what}"));
            }
        }
    }
    assert!(differ.is_empty(), "the routes differ where they agree on Gufo: {differ:?}");
}
