//! The full-vocabulary row queries behind top-k and top-p
//! (`core/sampling_logit_row.{hpp,cpp}` and `SelectTopP` of `sampling.cpp`).
//! Penalties are added to logits lazily, and per-block maxima let each query
//! skip the blocks that cannot affect its answer. Top-p brackets the
//! full-vocabulary softmax sum with float approximations and computes the
//! exact sequential sum only when the bracket cannot decide the keep count,
//! so the keep count is always the one the exact sum gives.

use std::f32::consts::LOG2_E;

use super::{
    Candidate, PenaltyWalk, SKIP_BLOCK, SamplingConfig, TokenId, TokenPenalty, adjusted_logit,
    better_first, block_maximum, minimum_kept, positive_finite,
};
use crate::text::{Error, Result};

const APPROX_FLOOR: f32 = -40.0;
/// Blocks whose every term is below `exp(SKIP_EXPONENT)` are not summed; the
/// interval widens by their bound instead.
const SKIP_EXPONENT: f64 = -28.0;

/// `(logit - maximum) * inverse`, raised to [`APPROX_FLOOR`] when below it
/// or NaN (`ClampedExponent`).
fn clamped_exponent(logit: f32, maximum: f32, inverse: f32) -> f32 {
    let x = (logit - maximum) * inverse;
    if x > APPROX_FLOOR { x } else { APPROX_FLOOR }
}

// The error figures below hold for exactly these float operations, without
// FMA contraction or fast-math, which Rust never applies on its own (the C++
// build compiles this code with -ffp-contract=off). `LOG2_E` is the same
// float as the C++ literal 1.44269504F.

/// Cephes `expf` for `x` from [`APPROX_FLOOR`] to 0; relative error below
/// 1e-7 (`AccurateExp`; `exp_approximations_hold_their_bounds` sweeps the
/// range).
#[allow(clippy::excessive_precision, reason = "the Cephes constants verbatim")]
fn accurate_exp(x: f32) -> f32 {
    let n = (x * LOG2_E - 0.5) as i32;
    let nf = n as f32;
    let mut r = x - nf * 0.693_359_375;
    r -= nf * -2.121_944_40e-4;
    let mut p = 1.987_569_150_0e-4_f32;
    p = p * r + 1.398_199_950_7e-3;
    p = p * r + 8.333_451_907_3e-3;
    p = p * r + 4.166_579_589_4e-2;
    p = p * r + 1.666_666_545_9e-1;
    p = p * r + 5.000_000_120_1e-1;
    p = p * (r * r) + r + 1.0;
    p * f32::from_bits(((n + 127) as u32) << 23)
}

/// `exp(x)` with `2^f` replaced by `1 + f`: the exponent field of the float
/// built from `x * log2(e)` is `2^n * (1 + f)`. For `x` from
/// [`APPROX_FLOOR`] to 0 it is at most 6.2% above and 1e-5 below `exp(x)`
/// (`CoarseExp`).
fn coarse_exp(x: f32) -> f32 {
    f32::from_bits(((x * LOG2_E + 127.0) * 8_388_608.0) as i32 as u32)
}

/// The terms in eight float lanes, then the lanes in double (`LaneSum`).
fn lane_sum(terms: &[f32; SKIP_BLOCK]) -> f64 {
    let mut lanes = [0.0f32; 8];
    for chunk in terms.as_chunks::<8>().0 {
        for (lane, &term) in lanes.iter_mut().zip(chunk) {
            *lane += term;
        }
    }
    lanes
        .into_iter()
        .fold(0.0, |sum, lane| sum + f64::from(lane))
}

/// Sum of `exp((logit - maximum) * inverse)` over one block, with plain
/// loops over a fixed block size that vectorize (`AccurateBlockSum`).
fn accurate_block_sum(logits: &[f32; SKIP_BLOCK], maximum: f32, inverse: f32) -> f64 {
    let mut terms = [0.0f32; SKIP_BLOCK];
    for (term, &logit) in terms.iter_mut().zip(logits) {
        *term = accurate_exp(clamped_exponent(logit, maximum, inverse));
    }
    lane_sum(&terms)
}

/// [`accurate_block_sum`] with [`coarse_exp`] (`CoarseBlockSum`).
fn coarse_block_sum(logits: &[f32; SKIP_BLOCK], maximum: f32, inverse: f32) -> f64 {
    let mut terms = [0.0f32; SKIP_BLOCK];
    for (term, &logit) in terms.iter_mut().zip(logits) {
        *term = coarse_exp(clamped_exponent(logit, maximum, inverse));
    }
    lane_sum(&terms)
}

/// A range containing the exact softmax sum (`LogitRow::Interval`).
#[derive(Debug, Clone, Copy)]
pub(super) struct Interval {
    pub(super) low: f64,
    pub(super) high: f64,
}

/// Buffers a row's queries reuse (`LogitRowScratch`): top-p collects the
/// same row several times with growing limits.
#[derive(Default)]
struct LogitRowScratch {
    histogram: Vec<u32>,
    block_maxima: Vec<f64>,
}

/// A logit row with its sampler's penalties, answering the three questions
/// top-k and top-p ask of a full vocabulary: its maximum, its best
/// candidates and its softmax mass (`LogitRow`).
pub(super) struct LogitRow<'a> {
    logits: &'a [f32],
    config: &'a SamplingConfig,
    penalties: &'a [TokenPenalty],
    /// The largest finite adjusted logit of each block, -inf without one.
    block_max: Vec<f64>,
    /// Blocks summed token by token: penalized, or holding +inf.
    scalar_block: Vec<bool>,
    finite_blocks: usize,
    maximum: f64,
    scratch: LogitRowScratch,
}

impl<'a> LogitRow<'a> {
    /// Scans the block maxima (`LogitRow::Scan`); fails when no logit is
    /// finite or a penalty makes one non-finite.
    pub(super) fn new(
        logits: &'a [f32],
        config: &'a SamplingConfig,
        penalties: &'a [TokenPenalty],
    ) -> Result<Self> {
        let blocks = logits.len().div_ceil(SKIP_BLOCK);
        let mut block_max = Vec::with_capacity(blocks);
        let mut scalar_block = Vec::with_capacity(blocks);
        let mut walk = PenaltyWalk::new(penalties);
        for (block, chunk) in logits.chunks(SKIP_BLOCK).enumerate() {
            let begin = block * SKIP_BLOCK;
            if walk.none_in(begin, begin + chunk.len()) {
                let maximum = block_maximum(chunk);
                // +inf is not a finite logit; any other maximum is exact.
                if maximum != f32::INFINITY {
                    block_max.push(f64::from(maximum));
                    scalar_block.push(false);
                    continue;
                }
            }
            let mut maximum = f64::NEG_INFINITY;
            for (offset, &logit) in chunk.iter().enumerate() {
                if logit.is_finite() {
                    let value = adjusted_logit(config, &mut walk, begin + offset, logit)?;
                    if maximum < value {
                        maximum = value;
                    }
                }
            }
            block_max.push(maximum);
            scalar_block.push(true);
        }
        let mut finite_blocks = 0;
        let mut maximum = f64::NEG_INFINITY;
        for &value in &block_max {
            if value != f64::NEG_INFINITY {
                finite_blocks += 1;
                if maximum < value {
                    maximum = value;
                }
            }
        }
        if finite_blocks == 0 {
            return Err(Error::runtime(
                "logit distribution contains no finite values",
            ));
        }
        Ok(Self {
            logits,
            config,
            penalties,
            block_max,
            scalar_block,
            finite_blocks,
            maximum,
            scratch: LogitRowScratch::default(),
        })
    }

    pub(super) fn vocabulary(&self) -> usize {
        self.logits.len()
    }

    /// The best `min(limit, finite count)` candidates into `out`,
    /// better-first when `sorted` and in no particular order otherwise
    /// (`LogitRow::Collect`).
    pub(super) fn collect(
        &mut self,
        limit: usize,
        out: &mut Vec<Candidate>,
        sorted: bool,
    ) -> Result<()> {
        out.clear();
        if limit == 0 {
            return Ok(());
        }
        let threshold = if limit < self.finite_blocks {
            // Each of the `limit` strongest blocks holds a distinct element
            // at least as large as its maximum, so the limit-th best element
            // is at least the limit-th best block maximum. The scan below
            // needs the maxima in block order, so the selection reorders a
            // copy.
            let maxima = &mut self.scratch.block_maxima;
            maxima.clear();
            maxima.extend_from_slice(&self.block_max);
            *maxima
                .select_nth_unstable_by(limit - 1, |a, b| b.total_cmp(a))
                .1
        } else if limit < self.logits.len() / 2 {
            self.histogram_threshold(limit)
        } else {
            f64::NEG_INFINITY
        };
        let mut walk = PenaltyWalk::new(self.penalties);
        let blocks = self.logits.chunks(SKIP_BLOCK).zip(&self.block_max);
        for (block, (chunk, &block_max)) in blocks.enumerate() {
            if block_max < threshold || block_max == f64::NEG_INFINITY {
                continue;
            }
            let begin = block * SKIP_BLOCK;
            for (offset, &logit) in chunk.iter().enumerate() {
                if !logit.is_finite() {
                    continue;
                }
                let index = begin + offset;
                let value = adjusted_logit(self.config, &mut walk, index, logit)?;
                if value >= threshold {
                    out.push(Candidate {
                        token: index as TokenId,
                        value,
                    });
                }
            }
        }
        if out.len() > limit {
            out.select_nth_unstable_by(limit, better_first);
            out.truncate(limit);
        }
        if sorted {
            out.sort_unstable_by(better_first);
        }
        Ok(())
    }

    /// Sum of `exp((logit - maximum) / T)` over finite logits in token order
    /// (`LogitRow::ExactSoftmaxSum`).
    pub(super) fn exact_softmax_sum(&self) -> Result<f64> {
        let temperature = f64::from(self.config.temperature);
        let mut sum = 0.0;
        let mut walk = PenaltyWalk::new(self.penalties);
        for (index, &logit) in self.logits.iter().enumerate() {
            if logit.is_finite() {
                let value = adjusted_logit(self.config, &mut walk, index, logit)?;
                sum += ((value - self.maximum) / temperature).exp();
            }
        }
        if !positive_finite(sum) {
            return Err(Error::runtime("logit softmax normalization failed"));
        }
        Ok(sum)
    }

    /// A range containing [`Self::exact_softmax_sum`], from vectorized float
    /// approximations; `None` when the row or temperature is outside the
    /// range the error bounds cover (`LogitRow::ApproxSoftmaxSum`).
    pub(super) fn approx_softmax_sum(&self) -> Option<Interval> {
        let temperature = self.config.temperature;
        // The bounds assume x = (logit - maximum) / T stays within float
        // range.
        if !(1e-4..=1e4).contains(&temperature) {
            return None;
        }
        let temperature = f64::from(temperature);
        // Unpenalized terms are formed against a float no smaller than the
        // maximum, so x <= 0, and rescaled by exp((float - maximum) / T). The
        // clamp and skip bounds below assume that shift is negligible.
        let mut maximum = self.maximum as f32;
        if f64::from(maximum) < self.maximum {
            maximum = maximum.next_up();
        }
        let shift = (f64::from(maximum) - self.maximum) / temperature;
        if shift.is_nan() || shift > 1e-3 {
            return None;
        }
        let rescale = shift.exp();
        let inverse = (1.0 / temperature) as f32;
        // Blocks whose coarse sum is small are kept as the coarse sum; the
        // rest are recomputed accurately. Together with the head those are
        // the only terms that matter for a peaked row.
        const COARSE_BLOCK_LIMIT: f64 = 1e-6;
        let mut accurate = 0.0;
        let mut coarse = 0.0;
        let mut exact = 0.0;
        let mut skipped = 0usize;
        let mut walk = PenaltyWalk::new(self.penalties);
        let blocks = self
            .logits
            .chunks(SKIP_BLOCK)
            .zip(&self.block_max)
            .zip(&self.scalar_block);
        for (block, ((chunk, &block_max), &scalar)) in blocks.enumerate() {
            if block_max == f64::NEG_INFINITY {
                continue;
            }
            if !scalar && let Ok(full) = <&[f32; SKIP_BLOCK]>::try_from(chunk) {
                if (block_max - self.maximum) / temperature < SKIP_EXPONENT {
                    skipped += 1;
                    continue;
                }
                let estimate = coarse_block_sum(full, maximum, inverse);
                if estimate <= COARSE_BLOCK_LIMIT {
                    coarse += estimate;
                } else {
                    accurate += accurate_block_sum(full, maximum, inverse);
                }
                continue;
            }
            let begin = block * SKIP_BLOCK;
            for (offset, &logit) in chunk.iter().enumerate() {
                if logit.is_finite() {
                    // The scan already proved every penalized logit finite.
                    let value =
                        adjusted_logit(self.config, &mut walk, begin + offset, logit).ok()?;
                    exact += ((value - self.maximum) / temperature).exp();
                }
            }
        }
        // Relative error of the accurate terms, each bounded by u = 2^-24:
        // `accurate_exp` is within 1e-7 of exp; x = (logit - maximum) *
        // inverse carries three roundings, 3u * |x|; and the |x|-weighted
        // terms sum to at most ln(N) * S, because they are probabilities of
        // N tokens (Jensen, S >= 1). Float lane sums of eight terms add 7u.
        // The slack factor is 1.5. Coarse terms lie within 6.2% of exp(x)
        // before the same rounding. Clamped terms add under 1e-12.
        const UNIT: f64 = 1.0 / (1u32 << 24) as f64;
        const COARSE_ERROR: f64 = 0.065;
        let accurate_error =
            1.5 * (1e-7 + 7.0 * UNIT + 3.0 * UNIT * (self.logits.len() as f64).ln());
        let accurate = accurate * rescale;
        let coarse = coarse * rescale;
        let sum = accurate + coarse + exact;
        let error = accurate_error * sum + COARSE_ERROR * coarse;
        let dropped = (skipped * SKIP_BLOCK) as f64 * SKIP_EXPONENT.exp();
        Some(Interval {
            low: sum - error,
            high: sum + error + dropped,
        })
    }

    /// A value no larger than the limit-th best adjusted logit, from a
    /// histogram of the unpenalized logits' leading 16 bits. Penalized tokens
    /// are left out of the count, which only lowers the bound
    /// (`LogitRow::HistogramThreshold`).
    fn histogram_threshold(&mut self, limit: usize) -> f64 {
        const BINS: usize = 1 << 16;
        let counts = &mut self.scratch.histogram;
        counts.clear();
        counts.resize(BINS, 0);
        let mut walk = PenaltyWalk::new(self.penalties);
        let blocks = self.logits.chunks(SKIP_BLOCK).zip(&self.block_max);
        for (block, (chunk, &block_max)) in blocks.enumerate() {
            if block_max == f64::NEG_INFINITY {
                continue;
            }
            let begin = block * SKIP_BLOCK;
            for (offset, &value) in chunk.iter().enumerate() {
                if !value.is_finite() || walk.at(begin + offset).is_some() {
                    continue;
                }
                // -0.0 and +0.0 compare equal, so they must share a bin.
                let bits = (value + 0.0).to_bits();
                let key = if bits & 0x8000_0000 != 0 {
                    !bits
                } else {
                    bits | 0x8000_0000
                };
                counts[(key >> 16) as usize] += 1;
            }
        }
        let mut seen = 0usize;
        for (bin, &count) in counts.iter().enumerate().rev() {
            seen += count as usize;
            if seen >= limit {
                // The bin holds a counted, finite logit, so its lower bound
                // is finite: only infinities and NaNs fill the outer bins.
                let key = (bin as u32) << 16;
                let bits = if key & 0x8000_0000 != 0 {
                    key & 0x7fff_ffff
                } else {
                    !key
                };
                return f64::from(f32::from_bits(bits));
            }
        }
        f64::NEG_INFINITY
    }
}

/// How many leading candidates top-p keeps: the shortest prefix, at least
/// `min_keep`, whose softmax mass reaches top-p times the full-vocabulary sum,
/// or every finite candidate when none does (`SelectTopP`). On return the
/// first `keep` entries of `scratch` are those candidates, better-first.
pub(super) fn select_top_p(
    row: &mut LogitRow<'_>,
    config: &SamplingConfig,
    scratch: &mut Vec<Candidate>,
) -> Result<usize> {
    if let Some(interval) = row.approx_softmax_sum()
        && let Some(keep) = keep_within(row, config, interval, scratch)?
    {
        return Ok(keep);
    }
    let sum = row.exact_softmax_sum()?;
    let exact = Interval {
        low: sum,
        high: sum,
    };
    // An exact sum decides every keep count.
    keep_within(row, config, exact, scratch)?
        .ok_or_else(|| Error::logic("the exact softmax sum left top-p undecided"))
}

/// The top-p keep count if every full-vocabulary sum in `sum` gives the same
/// one (`keep_for` of `SelectTopP`). The cumulative mass of the sorted prefix
/// grows monotonically, so the counts at `sum.low` and `sum.high` bound the
/// count at the exact sum; when they agree, it is that count.
fn keep_within(
    row: &mut LogitRow<'_>,
    config: &SamplingConfig,
    sum: Interval,
    scratch: &mut Vec<Candidate>,
) -> Result<Option<usize>> {
    const INITIAL_CANDIDATES: usize = 64;
    let top_p = f64::from(config.top_p);
    let temperature = f64::from(config.temperature);
    let vocabulary = row.vocabulary();
    let mut limit = vocabulary.min(INITIAL_CANDIDATES.max(config.min_keep.max(1)));
    loop {
        row.collect(limit, scratch, false)?;
        let candidates = scratch.as_mut_slice();
        if candidates.len() <= 1 {
            return Ok(Some(candidates.len()));
        }
        let minimum = minimum_kept(config, candidates.len());
        let mut maximum = 0.0;
        let mut cumulative = 0.0;
        let mut last = 1.0;
        let mut keep_low = 0;
        let mut keep_high = 0;
        // Sort only as far as the scan needs, in chunks that double: the
        // keep count is usually far below the candidate count.
        let mut sorted = 0;
        while sorted < candidates.len() && keep_high == 0 {
            let chunk_end = candidates.len().min((sorted * 2).max(64));
            if chunk_end < candidates.len() {
                candidates[sorted..].select_nth_unstable_by(chunk_end - sorted, better_first);
            }
            candidates[sorted..chunk_end].sort_unstable_by(better_first);
            if sorted == 0 {
                maximum = candidates[0].value;
            }
            for (offset, candidate) in candidates[sorted..chunk_end].iter().enumerate() {
                let kept = sorted + offset + 1;
                last = ((candidate.value - maximum) / temperature).exp();
                cumulative += last;
                if kept < minimum {
                    continue;
                }
                if keep_low == 0 && cumulative >= top_p * sum.low {
                    keep_low = kept;
                }
                if cumulative >= top_p * sum.high {
                    keep_high = kept;
                    break;
                }
            }
            sorted = chunk_end;
        }
        if keep_high != 0 {
            return Ok((keep_low == keep_high).then_some(keep_high));
        }
        if candidates.len() < limit || limit >= vocabulary {
            return Ok((keep_low == 0).then_some(candidates.len()));
        }
        // Every further candidate adds at most `last`, which bounds how many
        // more are needed.
        let more = (top_p * sum.high - cumulative) / last;
        limit = vocabulary.min((limit * 8).max(limit + more.min(vocabulary as f64) as usize));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{find_penalty, penalize};

    /// The LCG of the C++ sampling tests, uniform in [0, 1).
    struct Lcg(u64);

    impl Lcg {
        fn uniform(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / 16_777_216.0
        }
    }

    /// Rows that stress each query: a wide or a narrow nucleus, a long tail
    /// across the skip and coarse limits, equal logits, ties at every
    /// boundary, signed zeros, subnormals and non-finite values (a whole NaN
    /// block, a whole -inf block, +inf in an otherwise finite block), and a
    /// maximum far beyond everything else.
    fn rows(size: usize) -> Vec<(&'static str, Vec<f32>)> {
        let mut lcg = Lcg(0x9e37_79b9_7f4a_7c15 ^ size as u64);
        let mut uniform = |scale: f32, offset: f32| -> Vec<f32> {
            (0..size).map(|_| scale * lcg.uniform() + offset).collect()
        };
        let mut narrow = uniform(6.0, -3.0);
        for i in 0..3 {
            narrow[(i * 7919 + 13) % size] = 8.0 + 0.25 * i as f32;
        }
        let mut wide = uniform(6.0, -3.0);
        for i in 0..900 {
            wide[(i * 7919 + 13) % size] = 8.0 + (i % 7) as f32 * 0.0625;
        }
        let tail = uniform(80.0, -60.0);
        let ties: Vec<f32> = (0..size)
            .map(|i| ((i as f32 * 0.37).sin() * 8.0).floor())
            .collect();
        let mut odd = uniform(4.0, -2.0);
        for value in &mut odd[64..128] {
            *value = f32::NAN;
        }
        for value in &mut odd[128..192] {
            *value = f32::NEG_INFINITY;
        }
        odd[3] = f32::NAN;
        odd[7] = f32::INFINITY;
        odd[11] = f32::NEG_INFINITY;
        odd[200] = f32::INFINITY;
        odd[201] = 0.0;
        odd[202] = -0.0;
        odd[203] = f32::from_bits(1);
        odd[204] = -f32::from_bits(1);
        odd[205] = -f32::MAX;
        odd[206] = -1e30;
        odd[size - 1] = 2.0;
        odd[size - 2] = 2.0;
        let mut huge = uniform(6.0, -3.0);
        huge[size / 2] = f32::MAX;
        vec![
            ("narrow", narrow),
            ("wide", wide),
            ("tail", tail),
            ("flat", vec![0.5; size]),
            ("ties", ties),
            ("odd", odd),
            ("huge", huge),
        ]
    }

    fn strongest(logits: &[f32]) -> usize {
        let mut best = 0;
        for (index, &logit) in logits.iter().enumerate() {
            if logit.is_finite() && (!logits[best].is_finite() || logit > logits[best]) {
                best = index;
            }
        }
        best
    }

    /// Penalty controls with their sorted sparse counts: none, a frequency
    /// penalty on the strongest token, a repeat penalty that raises it to a
    /// maximum no float represents, and a crowd of penalties whose negative
    /// presence penalty lifts low tokens to the top.
    fn penalty_sets(logits: &[f32]) -> Vec<(SamplingConfig, Vec<TokenPenalty>)> {
        let top = strongest(logits) as TokenId;
        let mut crowd: Vec<TokenPenalty> = (0..300usize)
            .map(|i| TokenPenalty {
                token: ((i * 7919 + 5) % logits.len()) as TokenId,
                generated_count: (i % 3) as u32,
                repeated: u32::from(i % 3 == 0 || i % 2 == 1),
            })
            .collect();
        crowd.sort_by_key(|p| p.token);
        crowd.dedup_by_key(|p| p.token);
        vec![
            (SamplingConfig::default(), Vec::new()),
            (
                SamplingConfig {
                    frequency_penalty: 0.37,
                    ..SamplingConfig::default()
                },
                vec![TokenPenalty {
                    token: top,
                    generated_count: 2,
                    repeated: 0,
                }],
            ),
            (
                SamplingConfig {
                    repeat_penalty: 0.9,
                    ..SamplingConfig::default()
                },
                vec![TokenPenalty {
                    token: top,
                    generated_count: 0,
                    repeated: 1,
                }],
            ),
            (
                SamplingConfig {
                    repeat_penalty: 1.3,
                    frequency_penalty: 0.2,
                    presence_penalty: -6.0,
                    ..SamplingConfig::default()
                },
                crowd,
            ),
        ]
    }

    /// Finite penalized logits in token order.
    fn adjusted(
        logits: &[f32],
        config: &SamplingConfig,
        penalties: &[TokenPenalty],
    ) -> Vec<Candidate> {
        let mut values = Vec::new();
        for (index, &logit) in logits.iter().enumerate() {
            if logit.is_finite() {
                let token = index as TokenId;
                let value = find_penalty(penalties, token)
                    .map_or(f64::from(logit), |p| penalize(f64::from(logit), config, p));
                values.push(Candidate { token, value });
            }
        }
        values
    }

    fn sorted(mut values: Vec<Candidate>) -> Vec<Candidate> {
        values.sort_by(better_first);
        values
    }

    /// The index-order sum of `exp((value - maximum) / T)`.
    fn softmax_sum(values: &[Candidate], maximum: f64, temperature: f32) -> f64 {
        let temperature = f64::from(temperature);
        values.iter().fold(0.0, |sum, candidate| {
            sum + ((candidate.value - maximum) / temperature).exp()
        })
    }

    /// Top-p by definition: the shortest prefix of the sorted candidates,
    /// at least `min_keep`, whose mass reaches top-p times `sum`; all of
    /// them when none does.
    fn keep_by_definition(sorted: &[Candidate], sum: f64, config: &SamplingConfig) -> usize {
        let temperature = f64::from(config.temperature);
        let target = f64::from(config.top_p) * sum;
        let minimum = minimum_kept(config, sorted.len());
        let mut cumulative = 0.0;
        let mut keep = 0;
        while keep < sorted.len() {
            cumulative += ((sorted[keep].value - sorted[0].value) / temperature).exp();
            keep += 1;
            if keep >= minimum && cumulative >= target {
                break;
            }
        }
        keep
    }

    fn same(left: &[Candidate], right: &[Candidate]) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(a, b)| a.token == b.token && a.value.to_bits() == b.value.to_bits())
    }

    /// Checks one float range against the bounds the interval relies on:
    /// `accurate_exp` within 1e-7 of exp, `coarse_exp` at most 6.2% above
    /// and 1e-5 below it.
    fn check_exp_bounds(bits: impl Iterator<Item = u32>) {
        for bits in bits {
            let x = f32::from_bits(bits);
            let exact = f64::from(x).exp();
            let accurate = f64::from(accurate_exp(x));
            assert!(
                (accurate - exact).abs() <= 1e-7 * exact,
                "accurate_exp({x:e}) = {accurate:e}, exp = {exact:e}"
            );
            let coarse = f64::from(coarse_exp(x));
            assert!(
                coarse <= 1.062 * exact && coarse >= (1.0 - 1e-5) * exact,
                "coarse_exp({x:e}) = {coarse:e}, exp = {exact:e}"
            );
        }
    }

    /// Every 4099th float of [-40, 0] and the range ends.
    #[test]
    fn exp_approximations_hold_their_bounds() {
        let floor = APPROX_FLOOR.to_bits();
        check_exp_bounds((0x8000_0000..=floor).step_by(4099));
        check_exp_bounds([0x8000_0000, 0, floor, floor - 1].into_iter());
    }

    /// The sweep the error figures come from (`exp_check`): every float of
    /// [-40, 0], about 1.1e9.
    ///   cargo test --release -p gufo-core --lib exhaustively -- --ignored
    #[test]
    #[ignore = "exhaustive sweep, seconds in release"]
    fn exp_approximations_hold_their_bounds_exhaustively() {
        check_exp_bounds(0x8000_0000..=APPROX_FLOOR.to_bits());
        check_exp_bounds(std::iter::once(0));
    }

    #[test]
    fn the_bracket_holds_the_exact_sum() {
        let mut bracketed = 0;
        let mut total = 0;
        for size in [1025, 4099, 70_001] {
            for (name, logits) in rows(size) {
                for (controls, penalties) in penalty_sets(&logits) {
                    let values = adjusted(&logits, &controls, &penalties);
                    let maximum = sorted(values.clone())[0].value;
                    for temperature in [1e-4, 0.05, 0.7, 1.0, 1.7, 100.0, 1e4] {
                        let config = SamplingConfig {
                            temperature,
                            ..controls.clone()
                        };
                        let row = LogitRow::new(&logits, &config, &penalties).expect("row");
                        let exact = row.exact_softmax_sum().expect("sum");
                        assert_eq!(
                            exact.to_bits(),
                            softmax_sum(&values, maximum, temperature).to_bits(),
                            "{name}/{size}/{temperature}: exact sum in token order"
                        );
                        total += 1;
                        let Some(interval) = row.approx_softmax_sum() else {
                            continue;
                        };
                        bracketed += 1;
                        assert!(
                            interval.low <= exact && exact <= interval.high,
                            "{name}/{size}/{temperature}: {exact:e} outside [{:e}, {:e}]",
                            interval.low,
                            interval.high
                        );
                        assert!(
                            interval.high - interval.low < 1e-4 * exact,
                            "{name}/{size}/{temperature}: bracket too wide to decide"
                        );
                    }
                }
            }
        }
        // Only a maximum out of float range or a penalized maximum at the
        // smallest temperature leaves the bracket out.
        assert!(
            bracketed * 10 > total * 8,
            "{bracketed} of {total} bracketed"
        );
    }

    #[test]
    fn collect_matches_a_full_sort() {
        for size in [1025, 4099, 70_001] {
            for (name, logits) in rows(size) {
                for (config, penalties) in penalty_sets(&logits) {
                    let expected = sorted(adjusted(&logits, &config, &penalties));
                    let mut row = LogitRow::new(&logits, &config, &penalties).expect("row");
                    let blocks = row.finite_blocks;
                    let mut out = Vec::new();
                    for limit in [
                        1,
                        2,
                        63,
                        64,
                        65,
                        blocks - 1,
                        blocks,
                        blocks + 1,
                        size / 2 - 1,
                        size / 2,
                        size - 1,
                        size,
                        size * 10,
                    ] {
                        let want = &expected[..limit.min(expected.len())];
                        row.collect(limit, &mut out, true).expect("collect");
                        assert!(same(&out, want), "{name}/{size}: limit {limit}");
                        if limit <= 4096 {
                            row.collect(limit, &mut out, false).expect("collect");
                            assert!(
                                same(&sorted(out.clone()), want),
                                "{name}/{size}: unsorted limit {limit}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn top_p_keep_is_the_exact_keep() {
        let mut decided = 0;
        let mut total = 0;
        // The full-row path over a large vocabulary is the integration
        // test's; 4099 already takes the histogram and the full collection.
        for size in [1025, 4099] {
            for (name, logits) in rows(size) {
                for (controls, penalties) in penalty_sets(&logits) {
                    let values = adjusted(&logits, &controls, &penalties);
                    let expected = sorted(values.clone());
                    for temperature in [1e-4, 0.05, 0.7, 1.0, 1e4, 2e4] {
                        let sum = softmax_sum(&values, expected[0].value, temperature);
                        // Top-p and `min_keep` do not reach the row.
                        let row_config = SamplingConfig {
                            temperature,
                            ..controls.clone()
                        };
                        let mut row = LogitRow::new(&logits, &row_config, &penalties).expect("row");
                        let bracket = row.approx_softmax_sum();
                        for top_p in [0.0, 0.3, 0.9, 1.0 - f32::EPSILON / 2.0] {
                            let min_keeps: &[usize] = if size == 1025 {
                                &[0, 100, 5000]
                            } else {
                                &[0, 100]
                            };
                            for &min_keep in min_keeps {
                                let config = SamplingConfig {
                                    top_p,
                                    min_keep,
                                    ..row_config.clone()
                                };
                                let case =
                                    format!("{name}/{size}/T{temperature}/p{top_p}/k{min_keep}");
                                let want = keep_by_definition(&expected, sum, &config);
                                let mut scratch = Vec::new();
                                let keep =
                                    select_top_p(&mut row, &config, &mut scratch).expect("keep");
                                assert_eq!(keep, want, "{case}");
                                assert!(
                                    same(&scratch[..keep], &expected[..keep]),
                                    "{case}: prefix"
                                );
                                total += 1;
                                if let Some(interval) = bracket
                                    && let Some(bracketed) =
                                        keep_within(&mut row, &config, interval, &mut scratch)
                                            .expect("keep")
                                {
                                    assert_eq!(bracketed, want, "{case}: bracketed");
                                    decided += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            decided * 2 > total,
            "{decided} of {total} decided by the bracket"
        );
    }

    /// A row whose keep count turns on the last bits of the sum: the token
    /// at ln(2047) holds half the mass of 2047 zeros within float rounding,
    /// so the bracket cannot tell whether one token reaches top-p 0.5.
    #[test]
    fn an_undecided_bracket_falls_back_to_the_exact_sum() {
        let mut logit = 2047f32.ln().next_down().next_down();
        let mut undecided = 0;
        let mut keeps = Vec::new();
        for _ in 0..5 {
            let mut logits = vec![0.0f32; 2048];
            logits[700] = logit;
            let config = SamplingConfig {
                temperature: 1.0,
                top_p: 0.5,
                ..SamplingConfig::default()
            };
            let mut row = LogitRow::new(&logits, &config, &[]).expect("row");
            let values = adjusted(&logits, &config, &[]);
            let expected = sorted(values.clone());
            let want = keep_by_definition(
                &expected,
                softmax_sum(&values, f64::from(logit), 1.0),
                &config,
            );
            let mut scratch = Vec::new();
            let interval = row.approx_softmax_sum().expect("bracket");
            if keep_within(&mut row, &config, interval, &mut scratch)
                .expect("keep")
                .is_none()
            {
                undecided += 1;
            }
            let keep = select_top_p(&mut row, &config, &mut scratch).expect("keep");
            assert_eq!(keep, want, "logit {logit:e}");
            assert!(same(&scratch[..keep], &expected[..keep]));
            keeps.push(keep);
            logit = logit.next_up();
        }
        assert!(undecided > 0, "the bracket decided every row");
        assert!(keeps.contains(&1) && keeps.contains(&2), "keeps {keeps:?}");
    }

    #[test]
    fn rows_without_finite_logits_fail() {
        let config = SamplingConfig::with_temperature(1.0);
        let logits = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY].repeat(700);
        let Err(error) = LogitRow::new(&logits, &config, &[]) else {
            panic!("a row without finite logits must fail");
        };
        assert!(error.to_string().contains("no finite values"), "{error}");
    }
}
