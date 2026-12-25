//! Live transcription of one utterance at any input rate (`Live` of
//! `runner.cpp`): the samples go through the streaming [`Resampler`] to
//! 16 kHz and into an [`Utterance`] at lookahead 6, or the one of another
//! [`LiveDelay`], with short passes, the
//! model's default prompt (automatic language detection); each push or the
//! finish reports the text it added. Its passes take turns with other
//! utterances at the model's gate.

use gufo_ext_asr::{LiveDelay, TranscriptionSegment, TranscriptionWord};

use crate::config::Config;
use crate::model::{Error, Model, Utterance};
use crate::resampler::Resampler;
use crate::times::{frame_seconds, timed_rows};

/// The model's sample rate (`kRate`).
pub const RATE: u32 = 16_000;
/// Live sessions update every 0.56 s (lookahead 6); NVIDIA's processor
/// defaults to 0.32 s (3), at about 0.4 points more word errors on FLEURS
/// (`kLiveLookahead`).
pub const LIVE_LOOKAHEAD: usize = 6;
/// Encoder frames (80 ms each) per pass of live sessions and of uploads
/// that stream their text: about 4.5 s of audio (`kShortPassFrames`).
pub const SHORT_PASS_FRAMES: usize = 56;

/// The lookahead of a delay, by default 6, when the checkpoint supports it,
/// else the checkpoint's default (`LiveLookahead`). The checkpoint has four:
/// updates every 0.08, 0.32, 0.56 and 1.12 s.
pub fn live_lookahead(config: &Config, delay: Option<LiveDelay>) -> usize {
    let lookahead = match delay {
        Some(LiveDelay::Minimal) => 0,
        Some(LiveDelay::Low) => 3,
        Some(LiveDelay::Medium) | None => LIVE_LOOKAHEAD,
        Some(LiveDelay::High | LiveDelay::XHigh) => 13,
    };
    if config.encoder.lookaheads.contains(&lookahead) {
        lookahead
    } else {
        config.encoder.default_lookahead
    }
}

/// Receives the text a push or the finish added; false stops.
pub type TextDelta<'a> = &'a mut dyn FnMut(&str) -> bool;

/// One live utterance (`Live`).
pub struct Live<'m> {
    config: &'m Config,
    resampler: Resampler,
    utterance: Utterance<'m>,
    /// The transcript reported so far.
    text: String,
}

impl<'m> Live<'m> {
    /// An utterance whose samples arrive at `rate` Hz; fails when the rate
    /// is zero or more than 64 times off 16 kHz.
    pub fn new(model: &'m Model, rate: u32, delay: Option<LiveDelay>) -> Result<Self, Error> {
        let resampler = Resampler::new(rate, RATE)?;
        let config = model.config();
        let utterance = Utterance::new(
            model,
            live_lookahead(config, delay),
            config.default_prompt,
            SHORT_PASS_FRAMES,
        )?;
        Ok(Self { config, resampler, utterance, text: String::new() })
    }

    /// Appends mono samples and transcribes every chunk they complete;
    /// `on_text` receives the text they added. `Ok(false)` when `on_text`
    /// stopped.
    pub fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, Error> {
        let mut resampled = Vec::new();
        self.resampler.push(samples, &mut resampled)?;
        self.utterance.push(&resampled, true)?;
        Ok(self.report(on_text))
    }

    /// Flushes the audio and ends the transcript.
    pub fn finish(&mut self, on_text: TextDelta<'_>) -> Result<bool, Error> {
        let mut resampled = Vec::new();
        self.resampler.finish(&mut resampled);
        self.utterance.push(&resampled, true)?;
        self.utterance.finish()?;
        Ok(self.report(on_text))
    }

    /// The transcript reported so far.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The words and segments of the transcript so far (only in rusty-gufo);
    /// until the finish the last word may still grow.
    pub fn timed(&self) -> (Vec<TranscriptionWord>, Vec<TranscriptionSegment>) {
        let duration = self.utterance.samples() as f64 / f64::from(RATE);
        timed_rows(self.utterance.text(), frame_seconds(self.config), duration)
    }

    /// The utterance (token IDs, counts and timings).
    pub fn utterance(&self) -> &Utterance<'m> {
        &self.utterance
    }

    /// Reports the text the transcript gained, when it only grew.
    fn report(&mut self, on_text: TextDelta<'_>) -> bool {
        let now = self.utterance.text().text();
        if now.len() > self.text.len() && now.starts_with(self.text.as_str()) {
            let delta = now[self.text.len()..].to_owned();
            self.text = now;
            return on_text(&delta);
        }
        true
    }
}
