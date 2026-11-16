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
}
