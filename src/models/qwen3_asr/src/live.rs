//! Live transcription, a port of `LiveSession` in
//! `hip/transcription_runtime.cpp` (Gufo v0.42.0, #1812): the audio of a
//! stream is decoded again every 600 ms on the shared worker, with the
//! previous hypothesis verified as drafts in the prefill; text is sent once
//! two passes agree on it, and a stream is cut into pieces where a recording
//! of the same audio is cut, so its final text equals the recording's.

use gufo_core::utf8::Utf8Decoder;
use gufo_ext_asr::{LiveTranscription, LiveTranscriptionOptions, TextDelta};

use crate::audio::{self, AudioBuffer, FFT_SIZE, HOP_LENGTH, SAMPLE_RATE};
use crate::decoder::is_stop_token;
use crate::live_text::{live_final_suffix, stable_live_prefix};
use crate::prompt::{build_prompt, parse_transcription};
use crate::transcriber::{LIVE_CANCELLED, LiveLease, Transcriber, normalize_language};

/// Audio a stream holds before its first pass (`kLiveMinInitialSamples16k`,
/// 0.5 s at 16 kHz).
const MIN_INITIAL_SAMPLES_16K: usize = 8000;
/// Audio between passes (`kLiveStepSamples16k`, 0.6 s at 16 kHz).
const STEP_SAMPLES_16K: usize = 9600;
/// The highest input rate a stream accepts.
const MAX_INPUT_RATE: u32 = 192_000;

/// One live stream of a [`Transcriber`] (`LiveSession`).
pub struct LiveSession<'a> {
    transcriber: &'a Transcriber,
    _lease: LiveLease<'a>,
    input_rate: u32,
    context: String,
    language: Option<String>,
    is_cancelled: Option<Box<dyn Fn() -> bool + 'a>>,
    max_new_tokens: usize,
    /// The capacity of one piece, as a recording's pieces are cut.
    chunk_samples_16k: usize,
    /// The audio of a piece whose text is sent before the piece is cut.
    stable_samples_16k: usize,
    raw_audio: Vec<f32>,
    samples_since_decode: usize,
    drafts: Vec<u32>,
    previous_text: String,
    /// The text of the current piece sent so far.
    emitted: String,
    text: String,
    finished: bool,
}

impl Transcriber {
    /// Opens a live stream (`CreateLiveTranscription`) of mono samples at
    /// `options.rate`, one of [`crate::transcriber::MAX_LIVE_SESSIONS`].
    pub fn live<'a>(
        &'a self,
        options: LiveTranscriptionOptions<'a>,
    ) -> Result<LiveSession<'a>, String> {
        if options.rate == 0 || options.rate > MAX_INPUT_RATE {
            return Err("Qwen3-ASR live sample rate must be 1 to 192000 Hz".into());
        }
        let lease = self.acquire_live_session()?;
        let language =
            normalize_language(options.language.as_deref(), &self.config().supported_languages)?;
        LiveSession::new(self, lease, options, language)
    }
}

impl<'a> LiveSession<'a> {
    fn new(
        transcriber: &'a Transcriber,
        lease: LiveLease<'a>,
        options: LiveTranscriptionOptions<'a>,
        language: Option<String>,
    ) -> Result<Self, String> {
        let base = build_prompt(transcriber.tokenizer(), &options.context, language.as_deref(), 1)?;
        let overhead = base.len() - 1;
        let capacity = transcriber.capacity();
        let one_second = audio::audio_embedding_token_count(SAMPLE_RATE as usize / HOP_LENGTH)?;
        if capacity <= overhead + one_second {
            return Err("Qwen3-ASR context capacity leaves no room for one second of live audio \
                        after the prompt"
                .into());
        }
        // A long prompt shortens the output rather than refusing the stream;
        // a piece always holds at least one second of audio.
        let requested = if options.max_new_tokens > 0 {
            options.max_new_tokens
        } else {
            (capacity / 2).min(256)
        };
        let max_new_tokens = requested.min(capacity - overhead - one_second);
        let budget = capacity - overhead - max_new_tokens;
        // The capacity of one piece, as a recording's, so a stream is cut
        // where a recording of the same audio would be.
        let chunk_samples_16k = audio::audio_samples_for_token_budget(budget);
        // `split_audio` cuts within the last 2 * search samples of a piece.
        // Text of audio there may belong to the next piece, so it is sent
        // only once the piece is cut; earlier text is sent as soon as it is
        // stable.
        let search = (5 * SAMPLE_RATE as usize).min(chunk_samples_16k / 4);
        Ok(Self {
            transcriber,
            _lease: lease,
            input_rate: options.rate,
            context: options.context,
            language,
            is_cancelled: options.is_cancelled,
            max_new_tokens,
            chunk_samples_16k,
            stable_samples_16k: chunk_samples_16k - 2 * search,
            raw_audio: Vec::new(),
            samples_since_decode: 0,
            drafts: Vec::new(),
            previous_text: String::new(),
            emitted: String::new(),
            text: String::new(),
            finished: false,
        })
    }

    fn cancelled(&self) -> bool {
        self.is_cancelled.as_ref().is_some_and(|cancelled| cancelled())
    }

    fn to_16k(&self, samples: usize) -> usize {
        (samples as u64 * u64::from(SAMPLE_RATE) / u64::from(self.input_rate)) as usize
    }

    /// The first `samples` of the buffered audio at 16 kHz.
    fn resampled(&self, samples: usize) -> Result<Vec<f32>, String> {
        let head = &self.raw_audio[..samples];
        if self.input_rate == SAMPLE_RATE {
            return Ok(head.to_vec());
        }
        audio::resample_mono_16k(&AudioBuffer {
            sample_rate: self.input_rate,
            channels: 1,
            samples: head.to_vec(),
        })
    }

    /// Pieces join as a recording's do, with no separator, so the final
    /// text matches a recording of the same audio.
    fn emit(&mut self, delta: &str, on_text: TextDelta<'_>) -> Result<(), String> {
        if delta.is_empty() {
            return Ok(());
        }
        self.text.push_str(delta);
        if !on_text(delta) {
            return Err(LIVE_CANCELLED.into());
        }
        Ok(())
    }

    /// `RunPass`: decodes the first `samples` of the buffered audio.
    fn run_pass(
        &mut self,
        is_final: bool,
        samples: usize,
        on_text: TextDelta<'_>,
    ) -> Result<(), String> {
        let pcm16k = self.resampled(samples)?;
        // Reflected STFT padding requires more than 200 samples (12.5 ms at
        // 16 kHz).
        if pcm16k.len() <= FFT_SIZE / 2 {
            return Ok(());
        }
        let cancelled = || self.cancelled();
        let generated = self.transcriber.run_live_pass(
            &pcm16k,
            &self.context,
            self.language.as_deref(),
            &self.drafts,
            self.max_new_tokens,
            &cancelled,
        )?;
        let raw = self.transcriber.tokenizer().decode(&generated, true);
        let parsed = parse_transcription(&raw, self.language.as_deref());
        let current = Utf8Decoder::default().push(&parsed.text, true);
        self.drafts =
            generated.iter().copied().take_while(|&token| !is_stop_token(token)).collect();

        if !is_final && self.to_16k(samples) > self.stable_samples_16k {
            // The piece may still be cut inside this audio: keep the
            // hypothesis as drafts, send nothing new.
            self.previous_text = current;
            return Ok(());
        }
        if !is_final {
            let stable = stable_live_prefix(&self.previous_text, &current);
            if stable.len() > self.emitted.len() && stable.starts_with(self.emitted.as_str()) {
                let delta = stable[self.emitted.len()..].to_string();
                self.emit(&delta, &mut *on_text)?;
                self.emitted = stable.to_string();
            }
            self.previous_text = current;
            return Ok(());
        }
        let suffix = live_final_suffix(&self.emitted, &current);
        if !suffix.is_empty() {
            self.emit(&suffix, &mut *on_text)?;
            self.emitted.push_str(&suffix);
        }
        self.previous_text = current;
        Ok(())
    }
}

impl LiveTranscription for LiveSession<'_> {
    /// Text the stream stopped is a failure with Gufo's message.
    fn push(&mut self, samples: &[f32], on_text: TextDelta<'_>) -> Result<bool, String> {
        if self.finished {
            return Err("Qwen3-ASR live transcription is already finished".into());
        }
        if self.cancelled() {
            return Err(LIVE_CANCELLED.into());
        }
        if samples.is_empty() {
            return Ok(true);
        }
        if !samples.iter().all(|sample| sample.is_finite()) {
            return Err("Qwen3-ASR live PCM must be finite".into());
        }
        self.raw_audio.extend_from_slice(samples);
        self.samples_since_decode += samples.len();

        // Finish every piece that is complete: once the audio exceeds one
        // piece's capacity, cut it at the quietest point, as `split_audio`
        // cuts a recording, and keep the rest for the next piece. One push
        // may hold several pieces.
        while self.to_16k(self.raw_audio.len()) > self.chunk_samples_16k {
            let pcm16k = self.resampled(self.raw_audio.len())?;
            let pieces = audio::split_audio(&pcm16k, self.chunk_samples_16k)?;
            let mut cut = pieces[0].samples;
            if self.input_rate != SAMPLE_RATE {
                cut = (cut as u64 * u64::from(self.input_rate) / u64::from(SAMPLE_RATE)) as usize;
            }
            let cut = cut.clamp(1, self.raw_audio.len() - 1);
            self.run_pass(true, cut, &mut *on_text)?;
            self.raw_audio.drain(..cut);
            self.drafts.clear();
            self.previous_text.clear();
            self.emitted.clear();
            self.samples_since_decode = self.raw_audio.len();
        }
        if self.to_16k(self.raw_audio.len()) >= MIN_INITIAL_SAMPLES_16K
            && self.to_16k(self.samples_since_decode) >= STEP_SAMPLES_16K
        {
            self.samples_since_decode = 0;
            self.run_pass(false, self.raw_audio.len(), on_text)?;
        }
        Ok(true)
    }

    fn finish(&mut self, on_text: TextDelta<'_>) -> Result<bool, String> {
        if self.finished {
            return Ok(true);
        }
        self.finished = true;
        if self.cancelled() {
            self.raw_audio.clear();
            self.drafts.clear();
            return Err(LIVE_CANCELLED.into());
        }
        if self.raw_audio.is_empty() {
            return Ok(true);
        }
        let outcome = self.run_pass(true, self.raw_audio.len(), on_text);
        self.raw_audio.clear();
        self.drafts.clear();
        outcome.map(|()| true)
    }

    fn text(&self) -> &str {
        &self.text
    }
}
