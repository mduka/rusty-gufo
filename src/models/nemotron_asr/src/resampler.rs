//! The streaming resampler of live transcription (`resampler.hpp`,
//! `resampler.cpp`): a polyphase resampler for a rational rate change with a
//! Kaiser-windowed sinc low-pass (flat to 0.913 of the lower Nyquist
//! frequency, about 100 dB stop band), linear phase and no delay. Pushing
//! the samples in any split gives the same output; [`Resampler::finish`]
//! ends the signal with silence and emits round(n · to / from) samples in
//! all.
//!
//! The taps and sums are computed in the C++ extension's types and order
//! (float64 design and sums, float32 taps and samples, the same libm
//! calls), so the output is bit-identical to its `Resampler`.

use std::f64::consts::PI;

/// Inputs no output reads any more are erased once more than this many
/// have gathered.
const SLACK: u64 = 4096;

/// The modified Bessel function of the first kind, order 0 (`BesselI0`).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..64 {
        let step = x / (2.0 * f64::from(k));
        term *= step * step;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A streaming rate change from `from` Hz to `to` Hz (`Resampler`).
#[derive(Debug, Clone)]
pub struct Resampler {
    /// L.
    up: u64,
    /// M.
    down: u64,
    from: u64,
    to: u64,
    /// N taps at the upsampled rate.
    taps: Vec<f32>,
    center: u64,
    /// Samples from absolute index `base` on.
    input: Vec<f32>,
    base: u64,
    received: u64,
    emitted: u64,
    finished: bool,
}

impl Resampler {
    /// Fails when a rate is zero or one exceeds 64 times the other.
    pub fn new(from: u32, to: u32) -> Result<Self, String> {
        if from == 0 || to == 0 {
            return Err("sample rates must be positive".into());
        }
        let (from, to) = (u64::from(from), u64::from(to));
        if from > 64 * to || to > 64 * from {
            return Err("the rate change is too large".into());
        }
        let g = gcd(from, to);
        let mut resampler = Self {
            up: to / g,
            down: from / g,
            from,
            to,
            taps: Vec::new(),
            center: 0,
            input: Vec::new(),
            base: 0,
            received: 0,
            emitted: 0,
            finished: false,
        };
        if resampler.passthrough() {
            return Ok(resampler);
        }
        // Cut-off between the pass band (0.913) and the lower Nyquist
        // frequency.
        const ATTENUATION: f64 = 100.0;
        let nyquist = 0.5 * from.min(to) as f64;
        let upsampled = from as f64 * resampler.up as f64;
        let transition = (1.0 - 0.913) * nyquist;
        let cutoff = (0.913 + 1.0) / 2.0 * nyquist / upsampled;
        let delta = 2.0 * PI * transition / upsampled;
        let length = ((ATTENUATION - 8.0) / (2.285 * delta)).ceil() as u64;
        let length = length.max(3) | 1;
        let beta = 0.1102 * (ATTENUATION - 8.7);
        let norm = bessel_i0(beta);
        let center = (length - 1) / 2;
        resampler.center = center;
        resampler.taps = (0..length)
            .map(|n| {
                let x = n as f64 - center as f64;
                let arg = 2.0 * cutoff * x;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    (PI * arg).sin() / (PI * arg)
                };
                let ratio = x / center as f64;
                let window = bessel_i0(beta * 0f64.max(1.0 - ratio * ratio).sqrt()) / norm;
                (resampler.up as f64 * 2.0 * cutoff * sinc * window) as f32
            })
            .collect();
        Ok(resampler)
    }

    /// Equal rates: samples pass unchanged.
    pub fn passthrough(&self) -> bool {
        self.up == self.down
    }

    /// Appends `input` and every output sample it completes to `out`.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<(), String> {
        if self.finished {
            return Err("Push after Finish".into());
        }
        self.received += input.len() as u64;
        if self.passthrough() {
            out.extend_from_slice(input);
            return Ok(());
        }
        self.input.extend_from_slice(input);
        self.emit(false, out);
        Ok(())
    }

    /// Ends the signal with silence: the remaining output samples.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.finished {
            return;
        }
        self.finished = true;
        if self.passthrough() {
            return;
        }
        self.emit(true, out);
    }

    fn emit(&mut self, last: bool, out: &mut Vec<f32>) {
        let length = self.taps.len() as u64;
        // All output samples once the signal has ended: round(n · to / from).
        let total = (self.received * self.to + self.from / 2) / self.from;
        loop {
            let m = self.emitted;
            if last && m >= total {
                break;
            }
            // The upsampled index and the newest input it uses.
            let position = m * self.down + self.center;
            let newest = position / self.up;
            if !last && newest >= self.received {
                break;
            }
            // Inputs j with 0 <= position - j · L < length.
            let first = if position + 1 > length {
                (position + 1 - length).div_ceil(self.up)
            } else {
                0
            };
            let mut sum = 0.0f64;
            for j in first..=newest {
                if j >= self.received {
                    break;
                }
                sum += f64::from(self.taps[(position - j * self.up) as usize])
                    * f64::from(self.input[(j - self.base) as usize]);
            }
            out.push(sum as f32);
            self.emitted += 1;
        }
        // Drop inputs no later output reads.
        let next = self.emitted * self.down + self.center;
        let keep = if next + 1 > length {
            (next + 1 - length) / self.up
        } else {
            0
        };
        if keep > self.base + SLACK {
            self.input.drain(..(keep - self.base) as usize);
            self.base = keep;
        }
    }
}
