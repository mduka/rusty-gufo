//! The FP64 oracle of dense low-rank updates (`tests/support/dense_lora_oracle.hpp`):
//! rank vectors and the error allowances of float32 arithmetic, factor
//! storage and the F16 tile. The original factors come from the caller as
//! FP64 values (the C++ oracle reads them back from the GGUF by name);
//! [`original_f32`] and [`original_f16`] widen raw tensor values as it does.
//! The GDN oracle row of the 27B's recurrent sites stays with that model's
//! tests.

#![allow(dead_code, clippy::needless_range_loop, clippy::too_many_arguments, clippy::unwrap_used)]

use std::path::Path;

use gufo_hip::{DeviceSlice, DeviceSliceMut, F16, Stream};
use gufo_lora::device::{DeviceLoraPlan, LowRankRegime};
use gufo_lora::fixture::{FactorFixture, text_lora_metadata, write_text_lora};

/// The asymmetric input generator of the fixed-order row oracle
/// (`Generator`): uniform in [-1, 1).
pub struct Generator(u32);

impl Generator {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

/// Float32 values widened to FP64 from their bits (`OriginalFactor`), so
/// subnormals stay exact whatever the floating-point mode.
pub fn original_f32(raw: &[f32]) -> Vec<f64> {
    raw.iter()
        .map(|&value| {
            let bits = value.to_bits();
            if bits & 0x7F80_0000 != 0 {
                return f64::from(value);
            }
            let magnitude = f64::from(bits & 0x7F_FFFF) * 2f64.powi(-149);
            if bits >> 31 != 0 { -magnitude } else { magnitude }
        })
        .collect()
}

/// IEEE half values widened to FP64 (`OriginalFactor` of an F16 tensor).
pub fn original_f16(raw: &[F16]) -> Vec<f64> {
    raw.iter().map(|&value| f64::from(value.to_f32())).collect()
}

/// Half an ulp for normal values, or half a subnormal step (`StorageError`).
/// The latter includes the 2^-25 tie that rounds to zero. F16 files are
/// already exact.
pub fn storage_error(value: f64, rounded: bool) -> f64 {
    if rounded && value != 0.0 { (2f64.powi(-11) * value.abs()).max(2f64.powi(-25)) } else { 0.0 }
}

/// |m| (|b| sum |da x| + |db| sum |a x| + |db| sum |da x|) (`StorageSlack`).
pub fn storage_slack(m: f64, b: f64, round_b: bool, magnitude: f64, a_error: f64) -> f64 {
    m.abs() * (b.abs() * a_error + storage_error(b, round_b) * (magnitude + a_error))
}

/// Equal bits, and not empty (`BitEqual`).
pub fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && !a.is_empty() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// One row of a pair's update in FP64 (`RankVector`): t_k, sum_i |a_ki x_i|,
/// and the input error the matrix-regime F16 tile may add to t_k. FP32 input
/// enters the tile as halves scaled per class (eight contiguous runs of the
/// 16-wide steps) by a power of two, so an element rounds within 2^-11 |x_i|,
/// or 2^-39 of its class's largest |x| below the half normal range.
pub struct RankVector {
    pub t: Vec<f64>,
    pub magnitude: Vec<f64>,
    pub input_error: Vec<f64>,
    pub a_error: Vec<f64>,
    /// max_k (sum_i |a_ki x_i| + input_error_k): float32 accumulation can
    /// leave a cancelled t_k as large as its absolute sum, and the largest t
    /// of each pass of 64 ranks sets that pass's half scale; the whole
    /// vector's largest bounds every pass's.
    pub largest: f64,
}

/// The rank vector of one row `x` (`Shrink`), `a` as [rank][x.len()].
pub fn shrink(a: &[f64], x: &[f32], rank: usize, half_input: bool, round_a: bool) -> RankVector {
    let inputs = x.len();
    let mut r = RankVector {
        t: vec![0.0; rank],
        magnitude: vec![0.0; rank],
        input_error: vec![0.0; rank],
        a_error: vec![0.0; rank],
        largest: 0.0,
    };
    let steps = inputs / 16;
    let mut top = vec![0.0f64; inputs];
    for c in 0..8 {
        let first = c * steps / 8 * 16;
        let end = if c == 7 { inputs } else { (c + 1) * steps / 8 * 16 };
        let largest = x[first..end].iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
        top[first..end].fill(largest);
    }
    for k in 0..rank {
        for i in 0..inputs {
            let ak = a[k * inputs + i];
            let xi = f64::from(x[i]);
            let v = ak * xi;
            r.t[k] += v;
            r.magnitude[k] += v.abs();
            r.a_error[k] += storage_error(ak, round_a) * xi.abs();
            if !half_input {
                r.input_error[k] +=
                    ak.abs() * (2f64.powi(-11) * xi.abs() + 2f64.powi(-39) * top[i]);
            }
        }
        r.largest = r.largest.max(r.magnitude[k] + r.input_error[k]);
    }
    r
}

/// The F16 tile's error beyond the float32 oracle's for one output, with
/// weights w_k = multiplier * b_ok and float32 bound `bound` (`TileSlack`):
/// the input error; the rank vector rounded to half after a scale per row
/// and pass of 64 ranks, within (2^-11 + 2^-39) of the largest absolute sum;
/// and float32 accumulation over 64 ranks per pass in the expand, one
/// rounding per pass's term, and over 16-wide steps, class chains of
/// in / 128 steps and eight classes in the shrink.
pub fn tile_slack(r: &RankVector, w: &[f64], bound: f64, inputs: usize) -> f64 {
    let eps = f64::from(f32::EPSILON);
    let mut weights = 0.0;
    let mut input = 0.0;
    for (k, wk) in w.iter().enumerate() {
        weights += wk.abs();
        input += wk.abs() * r.input_error[k];
    }
    let passes = w.len().div_ceil(64) as f64;
    input
        + (2f64.powi(-11) + 2f64.powi(-39) + 64.0 * eps) * r.largest * weights
        + (inputs as f64 / 128.0 + 23.0 + passes) * eps * bound
}

/// A dense site of the fixtures (`Site`).
#[derive(Debug, Clone)]
pub struct Site {
    pub name: String,
    pub layer: u32,
    pub inputs: u32,
    pub outputs: u32,
    pub recurrent: bool,
    pub down: bool,
    pub id: usize,
}

/// One adapter's pair at a site, as the oracle sees it: the original factors
/// (`a` as [rank][inputs], `b` as [outputs][rank]), the effective multiplier,
/// whether the device stores both factors as half, and whether storage
/// rounded each factor (half storage of a float32 file).
#[derive(Debug, Clone)]
pub struct OraclePair {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub rank: usize,
    pub multiplier: f64,
    pub half_factors: bool,
    pub round_a: bool,
    pub round_b: bool,
}

/// The worst ratio of each output's error to its allowance (`ErrorRatio`):
/// FP64 dot products against the original factors, with separate allowances
/// for float32 arithmetic, factor storage and, where `LaunchLowRankAdd`
/// routes to it, the F16 tile.
pub fn error_ratio(
    site: &Site,
    pairs: &[OraclePair],
    x: &[f32],
    base: &[f32],
    actual: &[f32],
    regime: LowRankRegime,
    half_input: bool,
) -> f64 {
    let inputs = site.inputs as usize;
    let outputs = site.outputs as usize;
    let mut expected: Vec<f64> = base.iter().map(|&v| f64::from(v)).collect();
    let mut bound = vec![0.0f64; base.len()];
    let mut slack = vec![0.0f64; base.len()];
    for pair in pairs {
        let rank = pair.rank;
        let m = pair.multiplier;
        // FP32 input wider than 2,048 takes the tile only from rank 16, and
        // multipliers outside [2^-80, 2^24] never.
        let tile = regime == LowRankRegime::Matrix
            && rank > 4
            && pair.half_factors
            && inputs != 0
            && inputs.is_multiple_of(16)
            && (half_input || inputs <= 2048 || rank >= 16)
            && m.abs() >= 2f64.powi(-80)
            && m.abs() <= 2f64.powi(24);
        let mut w = vec![0.0f64; rank];
        for row in 0..x.len() / inputs {
            let r = shrink(
                &pair.a,
                &x[row * inputs..(row + 1) * inputs],
                rank,
                half_input,
                pair.round_a,
            );
            for o in 0..outputs {
                let out = row * outputs + o;
                let mut pair_bound = 0.0;
                for k in 0..rank {
                    w[k] = m * pair.b[o * rank + k];
                    expected[out] += w[k] * r.t[k];
                    pair_bound += w[k].abs() * r.magnitude[k];
                    slack[out] += storage_slack(
                        m,
                        pair.b[o * rank + k],
                        pair.round_b,
                        r.magnitude[k],
                        r.a_error[k],
                    );
                }
                bound[out] += pair_bound;
                if tile {
                    slack[out] += tile_slack(&r, &w, pair_bound, inputs);
                }
            }
        }
    }
    let eps = f64::from(f32::EPSILON);
    let mut worst = 0.0f64;
    for i in 0..actual.len() {
        let tolerance =
            2.0 * eps * (f64::from(base[i]).abs() + expected[i].abs()) + 1e-6 * bound[i] + slack[i];
        let ratio = (f64::from(actual[i]) - expected[i]).abs() / tolerance.max(1e-30);
        assert!(ratio.is_finite(), "{} nonfinite oracle error", site.name);
        worst = worst.max(ratio);
    }
    worst
}

/// Each regime with both input types: batched rows equal rows alone, bit for
/// bit, and every row is within its regime's FP64 bound (`CheckSites`).
/// `pairs[i]` holds the selected pairs at `sites[i]`, which the plan
/// updates at its `id` (Gufo's test moves the dense sites to the plan's
/// front instead); `scratch` serves small-row work above rank 4.
pub fn check_sites(
    stream: &Stream,
    plan: &DeviceLoraPlan,
    sites: &[Site],
    pairs: &[Vec<OraclePair>],
    mut scratch: DeviceSliceMut<'_, f32>,
) {
    const ROWS: usize = 5;
    for regime in [LowRankRegime::SmallRows, LowRankRegime::Matrix] {
        let (mut worst, mut half_worst) = (0.0f64, 0.0f64);
        for (i, site) in sites.iter().enumerate() {
            let (inputs, outputs) = (site.inputs as usize, site.outputs as usize);
            let mut rng = Generator::new(0x9E37_79B9 ^ i as u32);
            let x: Vec<f32> = (0..ROWS * inputs).map(|_| rng.next()).collect();
            let y: Vec<f32> = (0..ROWS * outputs).map(|_| rng.next()).collect();
            let half: Vec<F16> = x.iter().map(|&v| F16::from_f32(v)).collect();
            let rounded: Vec<f32> = half.iter().map(|v| v.to_f32()).collect();
            let input = upload(stream, &x);
            let fp16 = upload(stream, &half);
            let mut output = upload(stream, &y);
            let mut single = upload(stream, &y);
            for is_half in [false, true] {
                let mut add = |first: usize, count: usize, out: DeviceSliceMut<'_, f32>| {
                    let range = first * inputs..(first + count) * inputs;
                    let scratch = Some(scratch.reborrow());
                    if is_half {
                        plan.add_fp16(
                            stream,
                            site.id,
                            fp16.slice(range),
                            out,
                            count,
                            regime,
                            scratch,
                            None,
                        )
                    } else {
                        plan.add(
                            stream,
                            site.id,
                            input.slice(range),
                            out,
                            count,
                            regime,
                            scratch,
                            None,
                        )
                    }
                    .unwrap();
                };
                stream.upload(&y, output.as_mut_slice()).unwrap();
                stream.upload(&y, single.as_mut_slice()).unwrap();
                add(0, ROWS, output.as_mut_slice());
                for row in 0..ROWS {
                    add(row, 1, single.slice_mut(row * outputs..(row + 1) * outputs));
                }
                let result = download(stream, output.as_slice());
                assert!(
                    bit_equal(&result, &download(stream, single.as_slice())),
                    "{} single and batched rows differ",
                    site.name
                );
                let ratio = error_ratio(
                    site,
                    &pairs[i],
                    if is_half { &rounded } else { &x },
                    &y,
                    &result,
                    regime,
                    is_half,
                );
                let target = if is_half { &mut half_worst } else { &mut worst };
                *target = target.max(ratio);
            }
        }
        println!(
            "sites={} rows/site={ROWS} {} FP32 worst={worst} FP16 worst={half_worst} limit=1",
            sites.len(),
            if regime == LowRankRegime::Matrix { "matrix" } else { "small rows" }
        );
        assert!(worst <= 1.0 && half_worst <= 1.0, "per-site FP64 delta mismatch");
    }
}

/// An adapter for `sites` with alpha 1/16 and F32 factors of seeded powers
/// of two (`WriteDenseFixture`): each site's rank is `fixed_rank`, or cycles
/// through 1, 3, 7 and 16 (around the 4-wide chunk; 7 and 16 take the F16
/// tile in prefill) by layer, seed and projection.
pub fn write_dense_fixture(
    architecture: &str,
    sites: &[Site],
    path: &Path,
    seed: u32,
    fixed_rank: u32,
) {
    const RANKS: [u32; 4] = [1, 3, 7, 16];
    let mut metadata = text_lora_metadata(architecture);
    metadata.add_f32("adapter.lora.alpha", 0.0625);
    let mut factors = Vec::new();
    for s in sites {
        let rank = if fixed_rank != 0 {
            fixed_rank
        } else {
            RANKS[s.layer.wrapping_add(seed).wrapping_add(u32::from(s.down)) as usize % RANKS.len()]
        };
        let (rank, inputs, outputs) = (u64::from(rank), u64::from(s.inputs), u64::from(s.outputs));
        factors.push(FactorFixture::new(&format!("{}.lora_a", s.name), &[inputs, rank]));
        factors.push(FactorFixture::new(&format!("{}.lora_b", s.name), &[rank, outputs]));
    }
    write_text_lora(path, &metadata, &factors, seed);
}

/// A device copy of `host`.
pub fn upload<T: gufo_hip::DeviceCopy>(stream: &Stream, host: &[T]) -> gufo_hip::DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

/// A host copy of `device`.
pub fn download<T: gufo_hip::DeviceCopy + Default + Clone>(
    stream: &Stream,
    device: DeviceSlice<'_, T>,
) -> Vec<T> {
    let mut host = vec![T::default(); device.len()];
    stream.download(device, &mut host).unwrap();
    host
}
