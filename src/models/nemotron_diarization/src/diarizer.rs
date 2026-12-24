//! Nemotron 3 Diarization as the diarization model of `gufo serve asr` and
//! `gufo transcribe`.

use std::path::Path;

use gufo_ext_asr::{Diarizer, LiveDiarization, SpeakerActivity};
use gufo_nemotron_asr::resampler::Resampler;

use crate::config::Config;
use crate::model::{Error, Model, Session};
use crate::probe::probe;

pub const MODEL_ID: &str = "nemotron-3-diarization";
/// The streaming mode of live streams: a frame is decided 1.04 s after its
/// audio at the latest.
const LIVE_MODE: &str = "low_latency";

pub struct NemotronDiarizer {
    model: Model,
}

impl NemotronDiarizer {
    /// Loads a model directory; refuses any other than Nemotron 3
    /// Diarization's.
    pub fn load(root: &Path) -> Result<Self, String> {
        if !probe(root) {
            return Err(format!("{} is not a Nemotron 3 Diarization directory", root.display()));
        }
        Ok(Self { model: Model::load(root)? })
    }
}

fn activity(config: &Config, probabilities: Vec<f32>) -> SpeakerActivity {
    SpeakerActivity {
        frame_seconds: config.frame_seconds(),
        speakers: config.speakers(),
        probabilities,
    }
}

fn message(error: Error) -> String {
    error.to_string()
}

impl Diarizer for NemotronDiarizer {
    fn model_id(&self) -> &str {
        MODEL_ID
    }

    fn diarize(
        &self,
        pcm16k: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String> {
        let probabilities = self.model.diarize(pcm16k, is_cancelled).map_err(message)?;
        Ok(activity(self.model.config(), probabilities))
    }

    fn live(&self, rate: u32) -> Result<Box<dyn LiveDiarization + '_>, String> {
        let config = self.model.config();
        let windows = config
            .streaming_mode(LIVE_MODE)
            .ok_or_else(|| format!("the diarization model has no {LIVE_MODE} mode"))?;
        Ok(Box::new(Live {
            config,
            resampler: Resampler::new(rate, config.features.sample_rate as u32)?,
            session: Session::new(&self.model, windows).map_err(message)?,
        }))
    }
}

#[derive(Clone)]
struct Live<'m> {
    config: &'m Config,
    resampler: Resampler,
    session: Session<'m>,
}

impl LiveDiarization for Live<'_> {
    fn push(
        &mut self,
        samples: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String> {
        let mut resampled = Vec::new();
        self.resampler.push(samples, &mut resampled)?;
        self.session.push(&resampled, is_cancelled).map_err(message)?;
        Ok(activity(self.config, self.session.take_probabilities()))
    }

    fn rest(&self, is_cancelled: &dyn Fn() -> bool) -> Result<SpeakerActivity, String> {
        let Live { config, mut resampler, mut session } = self.clone();
        let mut tail = Vec::new();
        resampler.finish(&mut tail);
        session.push(&tail, is_cancelled).map_err(message)?;
        session.finish(is_cancelled).map_err(message)?;
        Ok(activity(config, session.take_probabilities()))
    }
}
