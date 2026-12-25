//! TitaNet Large as the model of speaker prints of `gufo serve asr`.

use std::path::Path;

use gufo_ext_asr::SpeakerPrints;

use crate::model::Model;

pub const MODEL_ID: &str = "titanet-large";
/// Measured in docs/development/models/titanet-large/EXPERIMENTS.md.
const SAME_VOICE: f32 = 0.42;

pub struct TitanetPrints {
    model: Model,
}

impl TitanetPrints {
    pub fn load(root: &Path) -> Result<Self, String> {
        Ok(Self { model: Model::load(root).map_err(|error| error.to_string())? })
    }
}

impl SpeakerPrints for TitanetPrints {
    fn model_id(&self) -> &str {
        MODEL_ID
    }

    fn same_voice(&self) -> f32 {
        SAME_VOICE
    }

    fn print(&self, pcm16k: &[f32], is_cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        self.model.print(pcm16k, is_cancelled).map_err(|error| error.to_string())
    }
}
