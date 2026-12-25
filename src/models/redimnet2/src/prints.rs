//! ReDimNet2+ as the model of speaker prints of `gufo serve asr`.

use std::path::Path;

use gufo_ext_asr::SpeakerPrints;

use crate::model::Model;

pub const MODEL_ID: &str = "redimnet2-plus";
/// Measured in docs/development/models/redimnet2-plus/EXPERIMENTS.md.
const SAME_VOICE: f32 = 0.45;

pub struct Redimnet2Prints {
    model: Model,
}

impl Redimnet2Prints {
    pub fn load(root: &Path) -> Result<Self, String> {
        Ok(Self { model: Model::load(root).map_err(|error| error.to_string())? })
    }
}

impl SpeakerPrints for Redimnet2Prints {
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
