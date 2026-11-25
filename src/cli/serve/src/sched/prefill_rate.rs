//! The recent prefill rate (`sched::PrefillRate`, `src/sched/prefill_rate.hpp`).

use std::time::Duration;

/// One estimator per scheduler, used by its thread only. Scheduling needs
/// the cost of prefill work now, not a lifetime average dominated by an old
/// warmup or by tiny cached continuations.
#[derive(Debug, Clone, Default)]
pub struct PrefillRate {
    /// Tokens and milliseconds of the last eight qualifying steps.
    samples: [(f64, f64); 8],
    next: usize,
    /// Depth and milliseconds of the last few-token passes.
    context: [(f64, f64); CONTEXT_SAMPLES],
    context_next: usize,
    context_count: usize,
}

const CONTEXT_SAMPLES: usize = 16;
/// The most tokens of a pass that samples its context.
const CONTEXT_TOKENS: usize = 16;
/// Two passes this far apart in depth give a slope.
const SLOPE_DEPTH: f64 = 4096.0;

/// The middle element of `values` (the upper one of an even count).
fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}

impl PrefillRate {
    /// Records one prefill step that ran alone; short or untimed steps say
    /// little about the cost per token.
    pub fn observe(&mut self, tokens: usize, milliseconds: f64) {
        if tokens < 256 || !milliseconds.is_finite() || milliseconds < 1.0 {
            return;
        }
        self.samples[self.next] = (tokens as f64, milliseconds);
        self.next = (self.next + 1) % self.samples.len();
    }

    /// Milliseconds to prefill `tokens` at the recent rate; `None` until
    /// calibrated.
    pub fn estimate_ms(&self, tokens: usize) -> Option<f64> {
        let (observed, milliseconds) = self
            .samples
            .iter()
            .fold((0.0, 0.0), |(t, m), &(tokens, ms)| (t + tokens, m + ms));
        if observed == 0.0 {
            return None;
        }
        Some(tokens as f64 * (milliseconds / observed))
    }

    /// Records a pass of a few tokens that started `depth` tokens into its
    /// context. Its tokens cost little; it reads the context's attention
    /// rows for them, so its time follows the depth, which the per-token
    /// rate above does not see: seven tokens at 76K took a dense model
    /// 351 ms in Gufo. Longer passes are not samples: their tokens' cost
    /// grows with the depth too.
    pub fn observe_context(&mut self, tokens: usize, depth: usize, milliseconds: f64) {
        if tokens == 0
            || tokens > CONTEXT_TOKENS
            || !milliseconds.is_finite()
            || milliseconds <= 0.0
        {
            return;
        }
        self.context[self.context_next] = (depth as f64, milliseconds);
        self.context_next = (self.context_next + 1) % CONTEXT_SAMPLES;
        self.context_count = (self.context_count + 1).min(CONTEXT_SAMPLES);
    }

    /// Milliseconds any pass spends on a context `depth` tokens deep before
    /// its own tokens count: a fixed part plus a part per token of depth.
    /// `None` until a few-token pass was measured. It is the median line
    /// through the recent ones (Theil-Sen), which a stalled pass cannot
    /// tilt. Passes at one depth give no slope: their median then holds at
    /// that depth and deeper and shrinks with the depth below it, so no
    /// estimate exceeds what was measured without a slope to support it.
    pub fn estimate_context_ms(&self, depth: usize) -> Option<f64> {
        if self.context_count == 0 {
            return None;
        }
        let samples = &self.context[..self.context_count];
        let mut rest = [0.0; CONTEXT_SAMPLES];
        let mut slopes = [0.0; CONTEXT_SAMPLES * (CONTEXT_SAMPLES - 1) / 2];
        let mut pairs = 0;
        let mut deepest = 0.0f64;
        for (i, &(depth_i, ms_i)) in samples.iter().enumerate() {
            rest[i] = ms_i;
            deepest = deepest.max(depth_i);
            for &(depth_j, ms_j) in &samples[i + 1..] {
                let apart = depth_i - depth_j;
                if apart.abs() >= SLOPE_DEPTH {
                    slopes[pairs] = (ms_i - ms_j) / apart;
                    pairs += 1;
                }
            }
        }
        let at = depth as f64;
        let count = self.context_count;
        if pairs == 0 {
            let measured = median(&mut rest[..count]);
            return Some(if at < deepest {
                measured * at / deepest
            } else {
                measured
            });
        }
        let slope = median(&mut slopes[..pairs]).max(0.0);
        for (value, &(depth, _)) in rest.iter_mut().zip(samples) {
            *value = (*value - slope * depth).max(0.0);
        }
        Some(median(&mut rest[..count]) + slope * at)
    }

    /// [`estimate_ms`](Self::estimate_ms) as a duration.
    pub fn estimate(&self, tokens: usize) -> Option<Duration> {
        self.estimate_ms(tokens)
            .map(|milliseconds| Duration::from_secs_f64(milliseconds / 1e3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `PrefillRateTracksRecentWork` of `tests/sched/policy_test.cpp`.
    #[test]
    fn the_rate_tracks_recent_work() {
        let mut rate = PrefillRate::default();
        assert_eq!(rate.estimate_ms(4096), None);
        rate.observe(255, 100.0);
        rate.observe(4096, 0.5);
        assert_eq!(rate.estimate_ms(4096), None);
        rate.observe(4096, 2000.0);
        assert_eq!(rate.estimate_ms(2048), Some(1000.0));
        for _ in 0..8 {
            rate.observe(1000, 100.0);
        }
        assert_eq!(rate.estimate_ms(2048), Some(204.8));
    }

    /// The `PrefillRate` part of `ShortPassesFollowTheirContext` of
    /// `tests/sched/policy_test.cpp`.
    #[test]
    fn short_passes_follow_their_context() {
        let mut rate = PrefillRate::default();
        assert_eq!(rate.estimate_context_ms(76000), None);
        // Not samples: nothing consumed, no time, or enough tokens to cost
        // time of their own.
        rate.observe_context(0, 76000, 300.0);
        rate.observe_context(7, 76000, 0.0);
        rate.observe_context(17, 76000, 900.0);
        assert_eq!(rate.estimate_context_ms(76000), None);
        // One depth gives no slope: the measurement holds there and deeper,
        // and shrinks with the depth below it.
        rate.observe_context(7, 76000, 350.0);
        assert_eq!(rate.estimate_context_ms(76000), Some(350.0));
        assert_eq!(rate.estimate_context_ms(200000), Some(350.0));
        assert_eq!(rate.estimate_context_ms(38000), Some(175.0));
        assert_eq!(rate.estimate_context_ms(0), Some(0.0));
        // Nor do passes closer than 4,096 tokens.
        rate.observe_context(16, 78000, 354.0);
        assert_eq!(rate.estimate_context_ms(200000), Some(354.0));
        // A shallow pass gives the line: 130 ms fixed, 220 ms per 76K of
        // depth.
        let mut line = PrefillRate::default();
        line.observe_context(7, 0, 130.0);
        line.observe_context(7, 76000, 350.0);
        assert_eq!(line.estimate_context_ms(0), Some(130.0));
        assert!((line.estimate_context_ms(152000).unwrap() - 570.0).abs() < 1e-6);
        // One stalled pass does not tilt it.
        line.observe_context(7, 38000, 240.0);
        line.observe_context(7, 114000, 460.0);
        line.observe_context(7, 60000, 5000.0);
        assert!((line.estimate_context_ms(152000).unwrap() - 570.0).abs() < 1.0);
        // A falling line is no slope.
        let mut falling = PrefillRate::default();
        falling.observe_context(7, 0, 300.0);
        falling.observe_context(7, 76000, 100.0);
        assert!(falling.estimate_context_ms(152000).unwrap() <= 300.0);
        // Only the 16 most recent passes count.
        for _ in 0..16 {
            line.observe_context(7, 50000, 90.0);
        }
        assert_eq!(line.estimate_context_ms(50000), Some(90.0));
    }
}
