//! The front end of the network (NeMo's `AudioToMelSpectrogramPreprocessor`):
//! Nemotron 3.5 ASR's log-mel frames with 80 filters, each filter scaled to
//! mean 0 and deviation 1 over the recording.

use gufo_nemotron_asr::config::FeatureConfig;
use gufo_nemotron_asr::features::FeatureStream;

/// Samples per second.
pub const SAMPLE_RATE: usize = 16_000;
/// Mel filters.
pub const BINS: usize = 80;
/// Samples between frames.
pub const HOP: usize = 160;

/// Added to a filter's deviation.
const GUARD: f64 = 1e-5;

pub struct Features {
    stream: FeatureStream,
}

impl Features {
    pub fn new() -> Result<Self, String> {
        Ok(Self { stream: FeatureStream::new(&FeatureConfig::default(), BINS)? })
    }

    /// `[frames][BINS]` of 16 kHz samples, a frame per [`HOP`] of them.
    pub fn compute(&self, samples: &[f32]) -> Vec<f32> {
        let count = samples.len() / HOP;
        let mut mel = Vec::with_capacity((count + 1) * BINS);
        let mut stream = self.stream.clone();
        stream.push(samples, &mut mel);
        stream.flush(count, &mut mel);
        mel.truncate(count * BINS);
        let rows = mel.as_chunks_mut::<BINS>().0;
        // Every filter's sums over the frames, side by side.
        let mut means = [0.0f64; BINS];
        for row in rows.iter() {
            means.iter_mut().zip(row).for_each(|(mean, &value)| *mean += f64::from(value));
        }
        means.iter_mut().for_each(|mean| *mean /= count as f64);
        let mut deviations = [0.0f64; BINS];
        for row in rows.iter() {
            for ((sum, &value), mean) in deviations.iter_mut().zip(row).zip(&means) {
                let distance = f64::from(value) - mean;
                *sum += distance * distance;
            }
        }
        for deviation in &mut deviations {
            *deviation = (*deviation / count.saturating_sub(1).max(1) as f64).sqrt() + GUARD;
        }
        for row in rows {
            for ((value, mean), deviation) in row.iter_mut().zip(&means).zip(&deviations) {
                *value = ((f64::from(*value) - mean) / deviation) as f32;
            }
        }
        mel
    }
}
