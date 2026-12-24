//! Nemotron 3 Diarization as the diarization model of `gufo serve asr` and
//! `gufo transcribe`.

use std::path::Path;

use gufo_ext_asr::{Diarizer, SpeakerActivity};

use crate::model::Model;
use crate::probe::probe;

pub const MODEL_ID: &str = "nemotron-3-diarization";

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

impl Diarizer for NemotronDiarizer {
    fn model_id(&self) -> &str {
        MODEL_ID
    }

    fn diarize(
        &self,
        pcm16k: &[f32],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<SpeakerActivity, String> {
        let config = self.model.config();
        Ok(SpeakerActivity {
            frame_seconds: config.frame_seconds(),
            speakers: config.speakers(),
            probabilities: self
                .model
                .diarize(pcm16k, is_cancelled)
                .map_err(|error| error.to_string())?,
        })
    }
}
