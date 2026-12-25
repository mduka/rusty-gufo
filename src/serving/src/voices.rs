//! Which known speaker a voice belongs to (only in rusty-gufo), by the
//! prints of a [`SpeakerPrints`] model. A diarization model gives every voice
//! the channel of the most similar one it has heard, so that a stranger may
//! end up in a known speaker's; the print of what was said tells them apart.

use std::ops::Range;

use gufo_ext_asr::{AUDIO_SAMPLE_RATE, SpeakerActivity, SpeakerPrints};

use crate::known_speakers::KnownVoice;
use crate::speakers::SPEECH;
use crate::transcription_audio::{AudioBuffer, resample_mono};

/// The speech a print needs at least, in seconds; the diarization model
/// decides about less.
const LEAST: f64 = 0.5;
/// What it counts, as a cosine, that the diarization model heard the known
/// speaker too.
const SAME_CHANNEL: f32 = 0.05;

/// Audio and who talks in it.
#[derive(Clone, Copy)]
pub(crate) struct Heard<'a> {
    pub activity: &'a SpeakerActivity,
    pub samples: &'a [f32],
    pub rate: u32,
    /// Where the first sample is in the activity, in seconds; negative when
    /// the samples begin before it.
    pub start: f64,
}

impl Heard<'_> {
    /// The latest speech of `channel` alone in the seconds `range` of the
    /// activity, at most `most` seconds; `None` when it is too little to
    /// tell a voice.
    pub fn alone(&self, channel: usize, range: Range<f64>, most: f64) -> Option<Vec<f32>> {
        let &SpeakerActivity { frame_seconds, speakers, ref probabilities } = self.activity;
        let first = (range.start.max(0.0) / frame_seconds) as usize;
        let end = (range.end / frame_seconds).ceil() as usize;
        let sample = |frame: usize| {
            let seconds = frame as f64 * frame_seconds - self.start;
            (seconds * f64::from(self.rate)).round().max(0.0) as usize
        };
        let alone = |row: &[f32]| {
            row.iter().enumerate().all(|(speaker, &p)| (p > SPEECH) == (speaker == channel))
        };
        let rows = probabilities.chunks_exact(speakers.max(1)).enumerate();
        let mut frames: Vec<&[f32]> = rows
            .take(end)
            .skip(first)
            .filter(|(_, row)| alone(row))
            .filter_map(|(frame, _)| {
                let end = sample(frame + 1).min(self.samples.len());
                self.samples.get(sample(frame)..end).filter(|samples| !samples.is_empty())
            })
            .collect();
        let latest = frames.len().saturating_sub((most / frame_seconds) as usize);
        let speech = frames.split_off(latest).concat();
        (speech.len() as f64 >= LEAST * f64::from(self.rate)).then_some(speech)
    }
}

/// Whose voice speech has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Voice<'a> {
    /// The speech is too little: the diarization model decides.
    Unclear,
    Known(&'a str),
    Stranger,
}

/// Known speakers with their prints, and the model that made them.
pub(crate) struct Voices<'a> {
    prints: &'a dyn SpeakerPrints,
    known: Vec<KnownVoice>,
}

impl<'a> Voices<'a> {
    pub fn new(prints: &'a dyn SpeakerPrints, known: &[KnownVoice]) -> Self {
        Self { prints, known: known.to_vec() }
    }

    /// Whose voice `channel` has in the seconds `range` of the activity, by
    /// its latest `most` seconds of speech.
    pub fn of(
        &self,
        heard: Heard<'_>,
        channel: usize,
        (range, most): (Range<f64>, f64),
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Voice<'_>, String> {
        let Some(speech) = heard.alone(channel, range, most) else {
            return Ok(Voice::Unclear);
        };
        let print = print(self.prints, speech, heard.rate, is_cancelled)?;
        let likeness = |voice: &KnownVoice| {
            let cosine: f32 = voice.print.iter().zip(&print).map(|(a, b)| a * b).sum();
            if voice.channel == channel { cosine + SAME_CHANNEL } else { cosine }
        };
        let voices = self.known.iter().map(|voice| (likeness(voice), voice));
        let best = voices.reduce(|best, next| if next.0 > best.0 { next } else { best });
        Ok(match best {
            Some((likeness, voice)) if likeness >= self.prints.same_voice() => {
                Voice::Known(&voice.name)
            }
            _ => Voice::Stranger,
        })
    }
}

/// The print of mono `speech` at `rate` Hz.
fn print(
    prints: &dyn SpeakerPrints,
    speech: Vec<f32>,
    rate: u32,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Vec<f32>, String> {
    let audio = AudioBuffer { sample_rate: rate, channels: 1, samples: speech };
    prints.print(&resample_mono(&audio, AUDIO_SAMPLE_RATE)?, is_cancelled)
}

/// The print of a speaker with the number `channel` whose `recordings` are
/// those seconds of the activity: the mean of one per recording. `None` when
/// none has enough speech.
pub(crate) fn learn(
    prints: &dyn SpeakerPrints,
    heard: Heard<'_>,
    channel: usize,
    recordings: &[Range<f64>],
    is_cancelled: &dyn Fn() -> bool,
) -> Result<Option<Vec<f32>>, String> {
    let mut sum: Vec<f32> = Vec::new();
    for recording in recordings {
        let Some(speech) = heard.alone(channel, recording.clone(), f64::INFINITY) else {
            continue;
        };
        let print = print(prints, speech, heard.rate, is_cancelled)?;
        sum.resize(print.len(), 0.0);
        sum.iter_mut().zip(&print).for_each(|(sum, value)| *sum += value);
    }
    let length = sum.iter().map(|value| value * value).sum::<f32>().sqrt();
    sum.iter_mut().for_each(|value| *value /= length);
    Ok((length > 0.0).then_some(sum))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 10;

    /// Half a second per frame, each naming who talks; the samples of a frame
    /// have its number.
    fn heard(frames: &[&[usize]]) -> (SpeakerActivity, Vec<f32>) {
        let talks = |frame: &[usize], speaker| if frame.contains(&speaker) { 0.9 } else { 0.1 };
        let activity = SpeakerActivity {
            frame_seconds: 0.5,
            speakers: 2,
            probabilities: frames
                .iter()
                .flat_map(|frame| [0, 1].map(|speaker| talks(frame, speaker)))
                .collect(),
        };
        let samples = (0..frames.len()).flat_map(|frame| [frame as f32; 5]).collect();
        (activity, samples)
    }

    #[test]
    fn a_print_hears_the_latest_speech_of_one_speaker_alone() {
        let (activity, samples) = heard(&[&[0], &[0, 1], &[0], &[1], &[], &[0], &[0]]);
        let audio = Heard { activity: &activity, samples: &samples, rate: RATE, start: 0.0 };
        let frames = |audio: Heard<'_>, channel, range, most| -> Option<Vec<usize>> {
            let speech = audio.alone(channel, range, most)?;
            Some(speech.as_chunks::<5>().0.iter().map(|frame| frame[0] as usize).collect())
        };
        assert_eq!(frames(audio, 0, 0.0..9.0, 9.0), Some(vec![0, 2, 5, 6]));
        assert_eq!(frames(audio, 0, 0.0..9.0, 1.0), Some(vec![5, 6]));
        assert_eq!(frames(audio, 0, 0.6..2.9, 9.0), Some(vec![2, 5]));
        assert_eq!(frames(audio, 1, 0.0..9.0, 9.0), Some(vec![3]));
        assert_eq!(frames(audio, 1, 2.0..9.0, 9.0), None);
        // The samples begin later than the activity, or before it.
        let later = Heard { samples: &samples[25..], start: 2.5, ..audio };
        assert_eq!(frames(later, 0, 0.0..9.0, 9.0), Some(vec![5, 6]));
        let earlier = [&[9.0; 5][..], &samples].concat();
        let earlier = Heard { samples: &earlier, start: -0.5, ..audio };
        assert_eq!(frames(earlier, 0, 0.0..9.0, 9.0), Some(vec![0, 2, 5, 6]));
    }

    /// A print is the first sample's row.
    struct Rows([[f32; 2]; 3]);

    impl SpeakerPrints for Rows {
        fn model_id(&self) -> &str {
            "rows"
        }

        fn same_voice(&self) -> f32 {
            0.6
        }

        fn print(&self, pcm16k: &[f32], _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
            Ok(self.0[pcm16k[pcm16k.len() / 2].round() as usize].to_vec())
        }
    }

    #[test]
    fn the_diarization_model_counts_beside_the_print() {
        let (activity, samples) = heard(&[&[0], &[1], &[0]]);
        let audio = Heard { activity: &activity, samples: &samples, rate: RATE, start: 0.0 };
        let voice = |name: &str, channel, print: [f32; 2]| KnownVoice {
            name: name.into(),
            channel,
            speech_seconds: 1.0,
            print: print.to_vec(),
        };
        let known = [voice("Anna", 0, [1.0, 0.0]), voice("Ben", 1, [0.0, 1.0])];
        let of = |prints: [[f32; 2]; 3], channel, range| {
            let prints = Rows(prints);
            let voices = Voices::new(&prints, &known);
            match voices.of(audio, channel, (range, 0.5), &|| false).unwrap() {
                Voice::Known(name) => name.to_owned(),
                other => format!("{other:?}"),
            }
        };
        // A little short of the threshold is enough on the speaker's channel.
        let nearly = [0.57, 0.57];
        assert_eq!(of([nearly; 3], 0, 0.0..0.5), "Anna");
        assert_eq!(of([nearly; 3], 1, 0.5..1.0), "Ben");
        assert_eq!(of([[0.5, 0.5]; 3], 0, 0.0..0.5), "Stranger");
        assert_eq!(of([[0.1, 0.9]; 3], 0, 0.0..0.5), "Ben");
        assert_eq!(of([nearly; 3], 1, 1.0..1.5), "Unclear");

        // The mean of one print per recording, those without speech left out.
        let prints = Rows([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]);
        let learned = |ranges: &[Range<f64>]| learn(&prints, audio, 0, ranges, &|| false).unwrap();
        let mean = learned(&[0.0..0.5, 0.5..1.0, 1.0..1.5]).unwrap();
        assert!(mean.iter().all(|value| (value - 0.5f32.sqrt()).abs() < 1e-6), "{mean:?}");
        assert_eq!(learned(&[0.5..1.0]), None);
    }
}
