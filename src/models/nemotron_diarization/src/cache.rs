//! What a pass sees of the audio before its chunk (transformers'
//! `Nemotron3DiarizationSpeakerCache`): the Arrival-Order Speaker Cache,
//! which holds the frames that tell the speakers apart, and the FIFO of the
//! most recent frames. The frames are the encoder's inputs, not its states.

use std::cmp::Ordering;

use crate::config::{CachePolicy, Windows};

/// ln 0.5.
const LOG_HALF: f32 = -std::f32::consts::LN_2;

#[derive(Debug, Clone)]
pub struct SpeakerCache {
    policy: CachePolicy,
    hidden: usize,
    fifo_length: usize,
    update: usize,
    /// Kept frames of a speaker without its silence slots.
    min_positive: usize,
    strong_boosted: usize,
    weak_boosted: usize,
    /// The speaker cache's frames `[frames][hidden]` and their speaker
    /// probabilities `[frames][speakers]`.
    embeds: Vec<f32>,
    probabilities: Vec<f32>,
    fifo: Vec<f32>,
    /// The cache was compressed: its frames are grouped by speaker, and the
    /// probabilities kept with them are the only valid ones. Before, a pass
    /// estimates them anew.
    compressed: bool,
}

impl SpeakerCache {
    pub fn new(policy: &CachePolicy, windows: &Windows, hidden: usize) -> Self {
        let budget = (policy.length / policy.speakers - policy.silence_frames) as f64;
        Self {
            policy: policy.clone(),
            hidden,
            fifo_length: windows.fifo,
            update: windows.update,
            min_positive: (budget * policy.min_positive_rate).floor() as usize,
            strong_boosted: (budget * policy.strong_boost_rate).floor() as usize,
            weak_boosted: (budget * policy.weak_boost_rate).floor() as usize,
            embeds: Vec::new(),
            probabilities: Vec::new(),
            fifo: Vec::new(),
            compressed: false,
        }
    }

    /// The cache for passes with `windows` from here on.
    pub fn with_windows(self, windows: &Windows) -> Self {
        Self { fifo_length: windows.fifo, update: windows.update, ..self }
    }

    /// Whether a model with this policy and encoder width can go on from the
    /// cache.
    pub fn fits(&self, policy: &CachePolicy, hidden: usize) -> bool {
        self.policy == *policy && self.hidden == hidden
    }

    /// Frames before the chunk in a pass.
    pub fn frames(&self) -> usize {
        (self.embeds.len() + self.fifo.len()) / self.hidden
    }

    /// The frames before the chunk: the speaker cache's, then the FIFO's.
    pub fn rows(&self) -> [&[f32]; 2] {
        [&self.embeds, &self.fifo]
    }

    /// Appends a pass's chunk `[frames][hidden]` to the FIFO and moves its
    /// oldest frames to the speaker cache when it overflows.
    /// `probabilities` are the pass's speaker probabilities per encoder
    /// frame, for [`Self::rows`] and the chunk; `silence` is the learned
    /// silence frame.
    pub fn update(&mut self, chunk: &[f32], probabilities: &[f32], silence: &[f32]) {
        let speakers = self.policy.speakers;
        let cached = self.embeds.len() / self.hidden;
        self.fifo.extend_from_slice(chunk);
        let waiting = self.fifo.len() / self.hidden;
        if waiting <= self.fifo_length {
            return;
        }
        let moved = self.update.max(waiting - self.fifo_length).min(waiting);
        if !self.compressed {
            self.probabilities.clear();
            self.probabilities.extend_from_slice(&probabilities[..cached * speakers]);
        }
        self.probabilities
            .extend_from_slice(&probabilities[cached * speakers..(cached + moved) * speakers]);
        self.embeds.extend(self.fifo.drain(..moved * self.hidden));
        if cached + moved > self.policy.length {
            self.compress(silence);
            self.compressed = true;
        }
    }

    /// The frames' scores `[speakers][frames]`: high where the speaker talks
    /// alone, -inf where they are silent, and where others talk too once
    /// enough frames of the speaker are better.
    fn scores(&self, frames: usize) -> Vec<Vec<f32>> {
        let speakers = self.policy.speakers;
        let floor = self.policy.score_threshold as f32;
        let mut scores = vec![vec![f32::NEG_INFINITY; frames]; speakers];
        for (frame, row) in self.probabilities.chunks_exact(speakers).enumerate() {
            let others: f32 = row.iter().map(|p| (1.0 - p).max(floor).ln()).sum();
            for (speaker, &p) in row.iter().enumerate() {
                if p > 0.5 {
                    scores[speaker][frame] =
                        p.max(floor).ln() - (1.0 - p).max(floor).ln() + others - LOG_HALF;
                }
            }
        }
        for scores in &mut scores {
            if scores.iter().filter(|&&score| score > 0.0).count() >= self.min_positive {
                for score in scores.iter_mut().filter(|score| **score <= 0.0) {
                    *score = f32::NEG_INFINITY;
                }
            }
        }
        scores
    }

    /// Keeps the cache's `length` most important frames, grouped by speaker
    /// and in order within a speaker, with the silence in each speaker's
    /// reserved slots and wherever speech frames are missing.
    fn compress(&mut self, silence: &[f32]) {
        let speakers = self.policy.speakers;
        let length = self.policy.length;
        let frames = self.embeds.len() / self.hidden;
        let mut kept: Vec<(f32, usize, usize)> = Vec::with_capacity(speakers * frames);
        for (speaker, mut scores) in self.scores(frames).into_iter().enumerate() {
            // The frames past the cache's length are the newest.
            for score in &mut scores[length..] {
                *score += self.policy.latest_boost as f32;
            }
            boost(&mut scores, self.strong_boosted, -2.0 * LOG_HALF);
            boost(&mut scores, self.weak_boosted, -LOG_HALF);
            kept.extend(
                scores
                    .iter()
                    .enumerate()
                    .filter(|(_, score)| **score > f32::NEG_INFINITY)
                    .map(|(frame, &score)| (score, speaker, frame)),
            );
            // `frames` stands for a silence slot, always kept.
            kept.extend((0..self.policy.silence_frames).map(|_| (f32::INFINITY, speaker, frames)));
        }
        kept.sort_by(|a, b| descending(a.0, b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        kept.truncate(length);
        kept.sort_by_key(|&(_, speaker, frame)| (speaker, frame));

        let mut embeds = Vec::with_capacity(length * self.hidden);
        let mut probabilities = Vec::with_capacity(length * speakers);
        let slots = kept.iter().map(|&(_, _, frame)| frame).chain(std::iter::repeat(frames));
        for frame in slots.take(length) {
            if frame == frames {
                embeds.extend_from_slice(silence);
                probabilities.resize(probabilities.len() + speakers, 0.0);
            } else {
                embeds.extend_from_slice(&self.embeds[frame * self.hidden..][..self.hidden]);
                probabilities
                    .extend_from_slice(&self.probabilities[frame * speakers..][..speakers]);
            }
        }
        self.embeds = embeds;
        self.probabilities = probabilities;
    }
}

fn descending(a: f32, b: f32) -> Ordering {
    b.total_cmp(&a)
}

/// Adds `by` to the `count` highest scores, the earlier of equal ones first.
fn boost(scores: &mut [f32], count: usize, by: f32) {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| descending(scores[a], scores[b]).then(a.cmp(&b)));
    for &frame in order.iter().take(count) {
        scores[frame] += by;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> CachePolicy {
        CachePolicy {
            length: 8,
            speakers: 2,
            silence_frames: 1,
            score_threshold: 0.25,
            latest_boost: 0.05,
            min_positive_rate: 0.5,
            strong_boost_rate: 0.75,
            weak_boost_rate: 1.5,
        }
    }

    const WINDOWS: Windows =
        Windows { chunk: 4, lookahead: 0, fifo: 4, update: 4, whole_tail: false };

    /// One pass of four frames numbered from `first`; the speaker of a frame
    /// is given by `speaker` (`None`: silence).
    fn pass(cache: &mut SpeakerCache, first: usize, speaker: impl Fn(usize) -> Option<usize>) {
        let before: Vec<f32> = cache.rows().concat();
        let frames: Vec<f32> = (first..first + 4).map(|frame| frame as f32).collect();
        let probabilities: Vec<f32> = before
            .iter()
            .chain(&frames)
            .flat_map(|&frame| {
                let talking = if frame < 0.0 { None } else { speaker(frame as usize) };
                [0, 1].map(|s| if talking == Some(s) { 0.9 } else { 0.1 })
            })
            .collect();
        cache.update(&frames, &probabilities, &[-1.0]);
    }

    #[test]
    fn frames_move_through_the_fifo_in_order_until_the_cache_is_full() {
        let mut cache = SpeakerCache::new(&policy(), &WINDOWS, 1);
        for first in [0, 4, 8] {
            pass(&mut cache, first, |_| Some(0));
        }
        assert_eq!(cache.rows()[0], (0..8).map(|f| f as f32).collect::<Vec<_>>());
        assert_eq!(cache.rows()[1], [8.0, 9.0, 10.0, 11.0]);
        assert_eq!(cache.frames(), 12);
        assert!(!cache.compressed);
        assert!(cache.fits(&policy(), 1) && !cache.fits(&policy(), 2));
        assert!(!cache.fits(&CachePolicy { length: 9, ..policy() }, 1));
    }

    #[test]
    fn a_full_cache_keeps_frames_of_every_speaker_and_silence_between() {
        let mut cache = SpeakerCache::new(&policy(), &WINDOWS, 1);
        // Speaker 0 talks up to frame 5, then nobody, speaker 1 from 9 on.
        let speaker = |frame: usize| match frame {
            0..=5 => Some(0),
            9.. => Some(1),
            _ => None,
        };
        for first in [0, 4, 8, 12] {
            pass(&mut cache, first, speaker);
        }
        assert!(cache.compressed);
        // Three frames and the silence of each speaker, of equally good ones
        // the earliest; no silent frame of the audio is kept.
        assert_eq!(cache.rows()[0], [0.0, 1.0, 2.0, -1.0, 9.0, 10.0, 11.0, -1.0].as_slice());
        assert_eq!(cache.rows()[1], [12.0, 13.0, 14.0, 15.0]);
    }

    #[test]
    fn missing_speech_frames_are_filled_with_silence() {
        let mut cache = SpeakerCache::new(&policy(), &WINDOWS, 1);
        for first in [0, 4, 8, 12] {
            pass(&mut cache, first, |frame| (frame == 2).then_some(0));
        }
        assert_eq!(cache.rows()[0], [2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0].as_slice());
    }
}
