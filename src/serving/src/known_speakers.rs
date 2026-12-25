//! Known speakers (only in rusty-gufo): voices learned from recordings, for
//! a diarization model that then recognizes them. A transcription, a realtime
//! session or a diarization that starts from a [`KnownSpeakers`] set names
//! them instead of counting speakers. The server keeps its sets in memory
//! only ([`KnownSpeakerSets`]).

use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard};

use gufo_ext_asr::{AUDIO_SAMPLE_RATE, Diarizer, HeardSpeakers, SpeakerActivity};

use crate::speakers::SPEECH;
use crate::util::{random_id, unix_time};

/// Sets the server keeps at most, each about 1 MB of host memory.
pub const MAXIMUM_SETS: usize = 64;

/// A recording of the voice `name` at 16 kHz.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recording {
    pub name: String,
    pub pcm16k: Vec<f32>,
}

/// A voice of a set.
#[derive(Debug, Clone, PartialEq)]
pub struct KnownVoice {
    pub name: String,
    /// The diarization model's number for the speaker.
    pub channel: usize,
    /// How long the recordings have speech.
    pub speech_seconds: f64,
}

/// Voices a diarization model knows. A set never changes.
pub struct KnownSpeakers {
    pub id: String,
    /// Seconds since the epoch.
    pub created_at: u64,
    pub voices: Vec<KnownVoice>,
    pub heard: HeardSpeakers,
}

/// Why no set came from the recordings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LearnError {
    /// The model cannot tell the voices apart by these recordings.
    Recordings(String),
    /// The model failed or the work was cancelled.
    Model(String),
}

impl KnownSpeakers {
    /// Learns the voices of `recordings`, in the order of their names; those
    /// of one name belong together. Refuses recordings without speech and
    /// voices the model hears as one speaker.
    pub fn learn(
        diarizer: &dyn Diarizer,
        recordings: &[Recording],
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Self, LearnError> {
        let mut pcm16k = Vec::new();
        let mut parts: Vec<(&str, Range<usize>)> = Vec::new();
        for Recording { name, .. } in recordings {
            if parts.iter().any(|(known, _)| known == name) {
                continue;
            }
            let begin = pcm16k.len();
            for recording in recordings.iter().filter(|recording| recording.name == *name) {
                pcm16k.extend_from_slice(&recording.pcm16k);
            }
            parts.push((name, begin..pcm16k.len()));
        }
        let (activity, heard) = diarizer.hear(&pcm16k, is_cancelled).map_err(LearnError::Model)?;
        let mut voices: Vec<KnownVoice> = Vec::with_capacity(parts.len());
        for (name, samples) in parts {
            let voice = voice(name, samples, &activity).ok_or_else(|| {
                LearnError::Recordings(format!("no speech of '{name}' was heard"))
            })?;
            if let Some(other) = voices.iter().find(|other| other.channel == voice.channel) {
                return Err(LearnError::Recordings(format!(
                    "'{}' and '{name}' sound like the same speaker",
                    other.name
                )));
            }
            voices.push(voice);
        }
        Ok(Self { id: random_id("spk_", 24), created_at: unix_time(), voices, heard })
    }
}

/// Who talks in `samples`, the recordings of `name`; `None` when nobody does.
fn voice(name: &str, samples: Range<usize>, activity: &SpeakerActivity) -> Option<KnownVoice> {
    let &SpeakerActivity { frame_seconds, speakers, ref probabilities } = activity;
    let frame =
        |sample: usize| (sample as f64 / f64::from(AUDIO_SAMPLE_RATE) / frame_seconds) as usize;
    let mut sums = vec![0.0f64; speakers];
    let mut frames = 0;
    let rows = probabilities.chunks_exact(speakers.max(1));
    for row in rows.take(frame(samples.end)).skip(frame(samples.start)) {
        if row.iter().any(|&p| p > SPEECH) {
            frames += 1;
            sums.iter_mut().zip(row).for_each(|(sum, &p)| *sum += f64::from(p));
        }
    }
    let channel = (0..speakers).reduce(|best, i| if sums[i] > sums[best] { i } else { best })?;
    (frames > 0).then(|| KnownVoice {
        name: name.to_owned(),
        channel,
        speech_seconds: f64::from(frames) * frame_seconds,
    })
}

/// The server's sets by their IDs, the oldest first.
#[derive(Default)]
pub struct KnownSpeakerSets(Mutex<Vec<Arc<KnownSpeakers>>>);

impl KnownSpeakerSets {
    fn sets(&self) -> MutexGuard<'_, Vec<Arc<KnownSpeakers>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Keeps `set`; false when there are already [`MAXIMUM_SETS`].
    pub fn add(&self, set: Arc<KnownSpeakers>) -> bool {
        let mut sets = self.sets();
        let room = sets.len() < MAXIMUM_SETS;
        if room {
            sets.push(set);
        }
        room
    }

    pub fn list(&self) -> Vec<Arc<KnownSpeakers>> {
        self.sets().clone()
    }

    pub fn find(&self, id: &str) -> Option<Arc<KnownSpeakers>> {
        self.sets().iter().find(|set| set.id == id).cloned()
    }

    /// Forgets a set; whatever already started from it goes on.
    pub fn remove(&self, id: &str) -> Option<Arc<KnownSpeakers>> {
        let mut sets = self.sets();
        let place = sets.iter().position(|set| set.id == id)?;
        Some(sets.remove(place))
    }
}
