//! The front end of the network (`TFMelBanks` of the authors' code): the
//! pre-emphasized signal's power spectra under a Hamming window of 25 ms every
//! 10 ms, 72 triangular mel filters, the logarithm, and every filter's mean
//! over the recording taken off.

use std::f64::consts::PI;

use gufo_nemotron_asr::features::{LANES, PowerSpectrum, filtered};

/// Samples per second.
pub const SAMPLE_RATE: usize = 16_000;
/// Mel filters.
pub const BINS: usize = 72;
/// Samples between frames.
pub const HOP: usize = 160;

const WINDOW: usize = 400;
const FFT: usize = 512;
/// The spectrum's bins below half the sample rate.
const SPECTRUM: usize = FFT / 2;
/// Zeros before and after the signal.
const PADDING: usize = HOP / 2;
const PREEMPHASIS: f32 = 0.97;
/// The limits of the powers and of the filters' sums. The lower one is added
/// to the sums once more before the logarithm.
const FLOOR: f32 = 1e-8;
const CEILING: f32 = 1e8;

/// The frames of `samples` samples.
pub fn frames(samples: usize) -> usize {
    (samples + 2 * PADDING).checked_sub(WINDOW).map_or(0, |rest| rest / HOP + 1)
}

fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// The front end's window and filters.
pub struct Features {
    window: Vec<f32>,
    /// Each filter's first spectrum bin and its weights from there on.
    filters: Vec<(usize, Vec<f32>)>,
}

impl Default for Features {
    fn default() -> Self {
        let window = (0..WINDOW)
            .map(|i| (0.54 - 0.46 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos()) as f32)
            .collect();
        // BINS + 2 points evenly spaced in mels from 20 to 7600 Hz. The
        // authors space the spectrum's bins up to 8 kHz inclusive.
        let (low, high) = (hz_to_mel(20.0), hz_to_mel(7600.0));
        let point = |i: usize| low + (high - low) * i as f64 / (BINS + 1) as f64;
        let bins: Vec<f64> = (0..SPECTRUM)
            .map(|k| hz_to_mel(k as f64 * (SAMPLE_RATE / 2) as f64 / (SPECTRUM - 1) as f64))
            .collect();
        let filters = (0..BINS)
            .map(|filter| {
                let (lower, center, upper) = (point(filter), point(filter + 1), point(filter + 2));
                // The bin at 0 Hz, below the lowest edge, belongs to none.
                let weights = bins.iter().map(|&mel| {
                    let rise = (mel - lower) / (center - lower);
                    let fall = (upper - mel) / (upper - center);
                    rise.min(fall).max(0.0) as f32
                });
                let mut first = 0;
                let mut inside = Vec::new();
                for (bin, weight) in weights.enumerate() {
                    if weight > 0.0 {
                        if inside.is_empty() {
                            first = bin;
                        }
                        inside.push(weight);
                    }
                }
                (first, inside)
            })
            .collect();
        Self { window, filters }
    }
}

impl Features {
    /// `[frames][BINS]` of 16 kHz samples, as many frames as [`frames`] says.
    pub fn compute(&self, samples: &[f32]) -> Vec<f32> {
        let count = frames(samples.len());
        // Before the first sample lies the second one, mirrored.
        let mut previous = samples.get(1).copied().unwrap_or_default();
        let mut signal = vec![0.0f32; samples.len() + 2 * PADDING];
        for (emphasized, &sample) in signal[PADDING..].iter_mut().zip(samples) {
            *emphasized = sample - PREEMPHASIS * previous;
            previous = sample;
        }
        let mut transform = PowerSpectrum::new(FFT);
        let mut power = [[0.0f32; LANES]; SPECTRUM + 1];
        let mut mel = vec![0.0f32; count * BINS];
        for (first, rows) in (0..).step_by(LANES).zip(mel.chunks_mut(LANES * BINS)) {
            // Lanes without a frame repeat the last one.
            let signals: [&[f32]; LANES] = std::array::from_fn(|lane| {
                &signal[(first + lane).min(count - 1) * HOP..][..WINDOW]
            });
            let windowed = |lane: usize, i: usize| {
                if i < WINDOW { f64::from(signals[lane][i] * self.window[i]) } else { 0.0 }
            };
            transform.compute(windowed, &mut power);
            power
                .as_flattened_mut()
                .iter_mut()
                .for_each(|power| *power = power.clamp(FLOOR, CEILING));
            for (bin, (first, weights)) in self.filters.iter().enumerate() {
                let sums = filtered(weights, &power[*first..]);
                for (row, sum) in rows.as_chunks_mut::<BINS>().0.iter_mut().zip(sums) {
                    row[bin] = (sum.clamp(FLOOR, CEILING) + FLOOR).ln();
                }
            }
        }
        let mut means = [0.0f64; BINS];
        for row in mel.as_chunks::<BINS>().0 {
            means.iter_mut().zip(row).for_each(|(mean, &value)| *mean += f64::from(value));
        }
        for row in mel.as_chunks_mut::<BINS>().0 {
            for (value, mean) in row.iter_mut().zip(means) {
                *value -= (mean / count as f64) as f32;
            }
        }
        mel
    }
}
