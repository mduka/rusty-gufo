//! Routed down updates over Inkling 2's MoE route
//! (`indexed_low_rank_add_fp16_route`, Gufo #1964): x in the expert-sorted
//! order `moe_route` derives from the router IDs, y in pair order. Every
//! row must equal, bit for bit, the same update of the pair-order rows in
//! runs padded to 16 slots (`indexed_low_rank_add_fp16`, whose FP64 checks
//! are gufo-lora's `low_rank` tests); upstream's `CheckIndexedTile` checks
//! the compact map against the padded runs the same way:
//! cargo test --profile gpu-test -p gufo-inkling2 --features gpu --test route_lora

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, F16, IndexSpec, Launch, Stream,
};
use gufo_inkling2_kernels as ik;
use gufo_lora_kernels as lk;

const INPUTS: usize = 80;
const OUTPUTS: usize = 67;
const MULTIPLIER: f32 = 0.75;
/// Tokens of a prefill tile; 8 routed pairs each.
const TOKENS: usize = 37;
/// The first group offset in `moe_route`'s words (after the 128 counts).
const GOFF: usize = 128;

struct Generator(u32);

impl Generator {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
    }

    fn halves(&mut self, n: usize, scale: f32) -> Vec<F16> {
        (0..n).map(|_| F16::from_f32(self.next(scale))).collect()
    }
}

fn upload<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download<T: DeviceCopy + Default + Clone>(
    stream: &Stream,
    device: DeviceSlice<'_, T>,
) -> Vec<T> {
    let mut host = vec![T::default(); device.len()];
    stream.download(device, &mut host).unwrap();
    host
}

fn indices(stream: &Stream, values: &[i32], bound: u32, padded: bool) -> DeviceIndices {
    let spec = IndexSpec::below(bound).signed();
    let spec = if padded { spec.padded() } else { spec };
    let mut device = stream.alloc_indices_with(values.len(), spec).unwrap();
    let raw: Vec<u32> = values.iter().map(|&v| v as u32).collect();
    stream.upload_indices(&raw, &mut device).unwrap();
    device
}

/// The factors as IEEE half or as F32, and their values as stored.
struct Factor {
    half: Option<DeviceBuffer<F16>>,
    single: Option<DeviceBuffer<f32>>,
    values: Vec<f32>,
}

impl Factor {
    fn new(stream: &Stream, values: Vec<F16>, half: bool) -> Self {
        let wide: Vec<f32> = values.iter().map(|v| v.to_f32()).collect();
        if half {
            Self { half: Some(upload(stream, &values)), single: None, values: wide }
        } else {
            Self { half: None, single: Some(upload(stream, &wide)), values: wide }
        }
    }

    fn half(&self) -> Option<DeviceSlice<'_, F16>> {
        self.half.as_ref().map(DeviceBuffer::as_slice)
    }

    fn single(&self) -> Option<DeviceSlice<'_, f32>> {
        self.single.as_ref().map(DeviceBuffer::as_slice)
    }
}

/// The router's IDs: a few experts with long, uneven runs, or Inkling's
/// 128 with eight distinct experts per token.
fn router_ids(stack: u32) -> Vec<i32> {
    (0..TOKENS * 8)
        .map(|pair| {
            let (t, k) = (pair / 8, pair % 8);
            if stack == 128 {
                ((t * 37 + k * 16) % 128) as i32
            } else {
                [0, 2, 2, 1, 2, 0, 2, 2][(k + t) % 8] % stack as i32
            }
        })
        .collect()
}

#[test]
fn routed_rows_equal_pair_order_runs() {
    let stream = Stream::new().unwrap();
    let p = TOKENS * 8;
    for stack in [3u32, 128] {
        let ids = router_ids(stack);
        let experts = indices(&stream, &ids, stack, false);
        let weights = upload(&stream, &vec![0.125f32; p]);
        let mut rng = Generator(2070 + stack);
        let x_pairs = rng.halves(p * INPUTS, 1.0);
        let initial = rng.halves(p * OUTPUTS, 1.0);
        let x_pair = upload(&stream, &x_pairs);
        for tile in [32u32, 64, 128, 256] {
            let words = ik::sizes::route_words(p, tile as usize);
            let spec = IndexSpec::below(p as u32 + 129).signed();
            let mut route = stream.alloc_indices_with(words, spec).unwrap();
            let mut posw = stream.alloc::<f32>(p).unwrap();
            let launched = ik::moe_route(
                &stream,
                experts.view(),
                weights.as_slice(),
                route.view_mut(),
                posw.as_mut_slice(),
                p as u32,
                tile,
                stack,
            );
            assert!(
                matches!(launched, Ok(Launch::Launched)),
                "moe_route, tile {tile}: {launched:?}"
            );
            let host = download(&stream, route.view().values());
            let goff = &host[GOFF..GOFF + stack as usize + 1];
            let map = &host[words - p..];
            // The route's sorted rows, and its runs padded to 16 slots.
            let mut sorted = vec![F16::default(); p * INPUTS];
            let (mut offsets, mut slots) = (vec![0i32], Vec::new());
            let mut seen = vec![false; p];
            for e in 0..stack as usize {
                for pos in goff[e] as usize..goff[e + 1] as usize {
                    let pair = map[pos] as usize;
                    assert_eq!(ids[pair], e as i32, "tile {tile}: sorted row {pos} in run {e}");
                    assert!(!seen[pair], "tile {tile}: pair {pair} sorted twice");
                    seen[pair] = true;
                    sorted[pos * INPUTS..(pos + 1) * INPUTS]
                        .copy_from_slice(&x_pairs[pair * INPUTS..(pair + 1) * INPUTS]);
                    slots.push(pair as i32);
                }
                slots.resize(slots.len().next_multiple_of(16), -1);
                offsets.push(slots.len() as i32);
            }
            assert!(seen.iter().all(|&s| s), "tile {tile}: a pair is missing from the route");
            let x_sorted = upload(&stream, &sorted);
            let offsets = indices(&stream, &offsets, slots.len() as u32 + 1, false);
            let slot_rows = slots.len() as u32;
            let slots = indices(&stream, &slots, p as u32, true);
            for rank in [5u32, 65, 128] {
                let n_rank = rank as usize;
                for half in [true, false] {
                    let size = stack as usize * n_rank;
                    let a = Factor::new(&stream, rng.halves(size * INPUTS, 0.125), half);
                    let b = Factor::new(&stream, rng.halves(size * OUTPUTS, 0.25), half);
                    for matrix in [true, false] {
                        let what = format!(
                            "{stack} experts, tile {tile}, rank {rank}, half {half}, matrix {matrix}"
                        );
                        let mut got = upload(&stream, &initial);
                        lk::indexed_low_rank_add_fp16_route(
                            &stream,
                            x_sorted.as_slice(),
                            a.half(),
                            a.single(),
                            b.half(),
                            b.single(),
                            MULTIPLIER,
                            got.as_mut_slice(),
                            p as u32,
                            INPUTS as u32,
                            OUTPUTS as u32,
                            rank,
                            experts.view(),
                            matrix,
                            route.view(),
                            tile,
                            stack,
                            route.bound() as usize,
                        )
                        .unwrap();
                        let mut want = upload(&stream, &initial);
                        lk::indexed_low_rank_add_fp16(
                            &stream,
                            x_pair.as_slice(),
                            a.half(),
                            a.single(),
                            b.half(),
                            b.single(),
                            MULTIPLIER,
                            want.as_mut_slice(),
                            p as u32,
                            INPUTS as u32,
                            OUTPUTS as u32,
                            rank,
                            experts.view(),
                            None,
                            matrix,
                            offsets.view(),
                            slots.view(),
                            stack,
                            p as u32,
                            slot_rows,
                        )
                        .unwrap();
                        let got = download(&stream, got.as_slice());
                        let want = download(&stream, want.as_slice());
                        for pair in 0..p {
                            let row = pair * OUTPUTS..(pair + 1) * OUTPUTS;
                            let same = got[row.clone()]
                                .iter()
                                .zip(&want[row.clone()])
                                .all(|(g, w)| g.0 == w.0);
                            assert!(same, "{what}: pair {pair} differs from its pair-order run");
                            check_row(
                                &what,
                                pair,
                                &ids,
                                &x_pairs,
                                &a,
                                &b,
                                n_rank,
                                &initial[row.clone()],
                                &got[row],
                            );
                        }
                    }
                }
            }
        }
    }
}

/// A coarse FP64 bound, so the comparison above cannot pass on two
/// launches that both skip the update.
#[allow(clippy::too_many_arguments)]
fn check_row(
    what: &str,
    pair: usize,
    ids: &[i32],
    x: &[F16],
    a: &Factor,
    b: &Factor,
    rank: usize,
    initial: &[F16],
    got: &[F16],
) {
    let e = ids[pair] as usize;
    let row = &x[pair * INPUTS..(pair + 1) * INPUTS];
    let t: Vec<f64> = (0..rank)
        .map(|k| {
            let a_k = &a.values[(e * rank + k) * INPUTS..(e * rank + k + 1) * INPUTS];
            a_k.iter().zip(row).map(|(&w, v)| f64::from(w) * f64::from(v.to_f32())).sum()
        })
        .collect();
    let m = f64::from(MULTIPLIER);
    for o in 0..OUTPUTS {
        let b_o = &b.values[(e * OUTPUTS + o) * rank..(e * OUTPUTS + o + 1) * rank];
        let delta: f64 = b_o.iter().zip(&t).map(|(&w, t)| f64::from(w) * t).sum();
        let magnitude: f64 = b_o.iter().zip(&t).map(|(&w, t)| (f64::from(w) * t).abs()).sum();
        let base = f64::from(initial[o].to_f32());
        let want = base + m * delta;
        let error = (f64::from(got[o].to_f32()) - want).abs();
        let bound = (base.abs() + m * magnitude) * 2f64.powi(-7) + 2f64.powi(-14);
        assert!(error <= bound, "{what}: pair {pair} output {o}: {error} > {bound}");
    }
}
