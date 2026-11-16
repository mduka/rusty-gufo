//! Encoded audio to mono 16-kHz samples (`audio_decoder.cpp`), following
//! transformers' librosa decoder backend: libsndfile's float32 conversion
//! and arithmetic channel mean (Gufo's audio decoder with `downmix_mono`),
//! resampling with SOXR_HQ's response (Gufo's resampler), then zero padding
//! to ceil(frames * 16000 / rate) samples. Bounded to 30 seconds, 8
//! channels, 8–192 kHz and 20 MiB encoded bytes. Every format decodes to
//! the samples of Gufo 0.34.0 except Ogg Opus, which is refused
//! (`gufo-audio-decode`).

use std::time::{Duration, Instant};

use gufo_audio_decode::{AudioLimits, Error, Formats, decode_audio as decode, resample};

use crate::audio_processor::AUDIO_SAMPLE_RATE;

const MAX_ENCODED_BYTES: usize = 20 * 1024 * 1024;

const LIMITS: AudioLimits = AudioLimits {
    formats: Formats::All,
    max_channels: 8,
    min_sample_rate: 8000,
    max_sample_rate: 192_000,
    max_seconds: 30,
    max_pcm_bits: 16,
    // Mixed down block by block: no buffer holds every channel.
    downmix_mono: true,
};

const STOPPED: &str = "embedding audio decoding cancelled or timed out";

/// Why `decode_audio` produced no samples: malformed or out-of-bounds input
/// (`std::invalid_argument`), or a cancelled or timed-out decode
/// (`std::runtime_error`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioDecodeError {
    Invalid(String),
    Failed(String),
}

impl std::fmt::Display for AudioDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) | Self::Failed(message) => f.write_str(message),
        }
    }
}

/// The message of a rejected input (`Message`).
fn message(error: Error) -> &'static str {
    match error {
        Error::UnsupportedCodec => "embedding audio supports WAV, FLAC, Ogg and MP3",
        Error::OutOfBounds => "embedding audio exceeds 30 seconds, 8 channels or 8–192 kHz bounds",
        Error::TooLong => "embedding audio exceeds 30 seconds",
        Error::NonFinite => "embedding audio has nonfinite samples",
        Error::NoAudio | Error::Truncated => "embedding audio is truncated or decoding failed",
        Error::Stopped => STOPPED,
        Error::Unrecognized | Error::MalformedHeader | Error::UnsupportedLayout => {
            "embedding audio could not be decoded"
        }
    }
}

/// `DecodeAudio`: mono float samples at 16 kHz. The decode stops when
/// `is_cancelled` returns true or after 15 seconds.
pub fn decode_audio(
    bytes: &[u8],
    is_cancelled: Option<&dyn Fn() -> bool>,
) -> Result<Vec<f32>, AudioDecodeError> {
    if bytes.is_empty() || bytes.len() > MAX_ENCODED_BYTES {
        return Err(AudioDecodeError::Invalid(
            "embedding audio is empty or exceeds 20 MiB".into(),
        ));
    }
    let deadline = Instant::now() + Duration::from_secs(15);
    let stop = || is_cancelled.is_some_and(|cancelled| cancelled()) || Instant::now() > deadline;
    let audio = decode(bytes, &LIMITS, &mut || stop()).map_err(|error| match error {
        Error::Stopped => AudioDecodeError::Failed(STOPPED.into()),
        error => AudioDecodeError::Invalid(message(error).into()),
    })?;
    let rate = audio.sample_rate as usize;
    // The decoder's rates (8 to 192 kHz) are within the resampler's ratio.
    let mut output = resample(&audio.samples, audio.sample_rate, AUDIO_SAMPLE_RATE as u32)
        .map_err(|_| {
            AudioDecodeError::Invalid(
                "Resample: a rate is 0 or more than 64 times the other".into(),
            )
        })?;
    if stop() {
        return Err(AudioDecodeError::Failed(STOPPED.into()));
    }
    // Resample returns soxr's rounded length; librosa's fix_length pads with
    // zeros to the ceiling.
    output.resize(
        (audio.samples.len() * AUDIO_SAMPLE_RATE).div_ceil(rate),
        0.0,
    );
    Ok(output)
}
