//! Fixed per-model cost estimates (`src/cache/cost.hpp`). Retention and
//! capture thresholds do not use them.

use crate::error::{Error, Result};
use crate::types::Rows;

/// Calibration for one model and mode on gfx1151. Coefficients are seconds;
/// depth is normalized to 100,000 tokens. Retention and capture thresholds
/// do not use it. The component cache uses it to decide whether, and bound
/// how long, a cold acquire waits for pending disk writes that read its slot
/// in place: the prefill a write saves minus restoring it from disk, at most
/// 5 s. Without an estimate, it does not wait (Gufo #1480).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CostEstimate {
    pub d: f64,
    pub e: f64,
    pub ram_bytes_per_second: f64,
    pub disk_bytes_per_second: f64,
}

impl CostEstimate {
    /// Seconds to prefill rows `[first, end)`.
    pub fn prefill_seconds(&self, first: Rows, end: Rows) -> Result<f64> {
        if end < first || !self.d.is_finite() || !self.e.is_finite() || self.d < 0.0 || self.e < 0.0
        {
            return Err(Error::InvalidArgument("invalid prefill cost interval or calibration"));
        }
        Ok((end - first) as f64 * (self.d + self.e * (end as f64 + first as f64) / 200_000.0))
    }

    /// Seconds to restore `bytes` from RAM or disk.
    pub fn restore_seconds(&self, bytes: usize, disk: bool) -> Result<f64> {
        let rate = if disk { self.disk_bytes_per_second } else { self.ram_bytes_per_second };
        if !rate.is_finite() || rate <= 0.0 {
            return Err(Error::InvalidArgument("invalid restore cost calibration"));
        }
        Ok(bytes as f64 / rate)
    }
}
