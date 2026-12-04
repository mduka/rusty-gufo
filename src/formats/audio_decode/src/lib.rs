//! Encoded audio to float samples: Gufo 0.34.0's `src/core/audio_decode`
//! with the C++ glue of `src/core/audio.{hpp,cpp}` (`DecodeAudio`,
//! `DownmixMono`, `Resample`) as its Rust interface instead of the C ABI.
//!
//! `decode.rs` and `pcm.rs` are Gufo's, verbatim except that Ogg Opus, which
//! Gufo hands to libopus, is refused as an unsupported codec. With the same
//! symphonia release (0.6.1, pinned) every other input decodes to Gufo's
//! samples bit for bit.

#![forbid(unsafe_code)]

mod decode;
mod pcm;

pub use decode::{Error, Formats};
pub use gufo_resample::{Error as ResampleError, MAX_RATIO, resample};

use decode::{Info, Limits};

/// What `decode_audio` accepts, and whether it wants one channel
/// (`AudioLimits`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioLimits {
    /// `PcmWav`: RIFF WAV with interleaved integer PCM (16 bits up to
    /// `max_pcm_bits`) or 32-bit float, read strictly: unknown chunks are
    /// skipped, the last `fmt ` and `data` chunks win, and a chunk past the
    /// end is an error; floats are clamped to [-1, 1]. The input contract of
    /// serve, Qwen3-ASR and Qwen3-TTS. `All`: WAV (integer PCM, float, A-law,
    /// mu-law, IMA and Microsoft ADPCM), FLAC, MPEG audio layers I to III and
    /// Ogg Vorbis, decoded to floats as libsndfile does.
    pub formats: Formats,
    pub max_channels: u32,
    pub min_sample_rate: u32,
    pub max_sample_rate: u32,
    pub max_seconds: u64,
    /// `PcmWav` only: the widest integer PCM accepted, 16, 24 or 32 bits.
    pub max_pcm_bits: u32,
    /// Mix the channels down while decoding, block by block, to the samples
    /// `downmix_mono` returns, without holding every channel of the stream.
    pub downmix_mono: bool,
}

impl Default for AudioLimits {
    fn default() -> Self {
        Self {
            formats: Formats::PcmWav,
            max_channels: 8,
            min_sample_rate: 1,
            max_sample_rate: 192_000,
            max_seconds: 30,
            max_pcm_bits: 16,
            downmix_mono: false,
        }
    }
}

/// The English description of a status (`AudioError::what`); callers that
/// keep their own wording map the status.
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Unrecognized => "audio format is not recognized",
            Self::MalformedHeader => "audio header is malformed",
            Self::UnsupportedCodec => "audio codec is not supported",
            Self::UnsupportedLayout => "audio sample layout is not supported",
            Self::OutOfBounds => "audio channels or sample rate are out of bounds",
            Self::NoAudio => "audio has no samples",
            Self::TooLong => "audio is too long",
            Self::Truncated => "audio is truncated or fails to decode",
            Self::NonFinite => "audio has non-finite samples",
            Self::Stopped => "audio decoding was stopped",
        })
    }
}

impl std::error::Error for Error {}

/// Decoded audio (`DecodedAudio`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodedAudio {
    pub sample_rate: u32,
    /// The stream's channels, or 1 with `downmix_mono`.
    pub channels: u32,
    /// Interleaved float samples: frames * channels.
    pub samples: Vec<f32>,
}

/// The mean of each frame's channels into `mono`, one value per frame
/// (`Mix`).
fn mix(interleaved: &[f32], channels: usize, mono: &mut Vec<f32>) {
    mono.extend(interleaved.chunks_exact(channels).map(|frame| {
        let mut sum = 0.0f32;
        for &sample in frame {
            sum += sample;
        }
        sum / channels as f32
    }));
}

/// Decodes `bytes` as one of `limits.formats` (`DecodeAudio`). An MPEG
/// stream keeps the frames that decode; every other input must hold the
/// frames it declares. `should_stop` is polled between packets (between
/// blocks of frames for `PcmWav`).
pub fn decode_audio(
    bytes: &[u8],
    limits: &AudioLimits,
    should_stop: &mut dyn FnMut() -> bool,
) -> Result<DecodedAudio, Error> {
    let decode_limits = Limits {
        formats: limits.formats,
        max_channels: limits.max_channels,
        min_sample_rate: limits.min_sample_rate,
        max_sample_rate: limits.max_sample_rate,
        max_seconds: limits.max_seconds,
        max_pcm_bits: limits.max_pcm_bits,
    };
    let mut output = DecodedAudio::default();
    let mut append = |info: &Info, samples: &[f32]| {
        if output.samples.is_empty() {
            output.sample_rate = info.sample_rate;
            output.channels = if limits.downmix_mono {
                1
            } else {
                info.channels
            };
            // The declared length, within the caller's limits: a forged
            // header reserves address space that stays untouched. Decoding
            // goes on without the reservation if it cannot be had.
            let reserve = info.frames.saturating_mul(u64::from(output.channels));
            let _ = output
                .samples
                .try_reserve_exact(usize::try_from(reserve).unwrap_or(usize::MAX));
        }
        if limits.downmix_mono {
            // The decoder hands over whole frames.
            mix(samples, info.channels as usize, &mut output.samples);
        } else {
            output.samples.extend_from_slice(samples);
        }
        true
    };
    decode::decode(bytes, &decode_limits, should_stop, &mut append)?;
    Ok(output)
}

/// The mean of each frame's channels: a float sum in channel order divided
/// by the channel count (`DownmixMono`). Fails when `channels` is 0 or does
/// not divide the sample count.
pub fn downmix_mono(interleaved: &[f32], channels: u32) -> Result<Vec<f32>, &'static str> {
    let channels = channels as usize;
    if channels == 0 || !interleaved.len().is_multiple_of(channels) {
        return Err("DownmixMono: channels must divide the sample count");
    }
    let mut mono = Vec::with_capacity(interleaved.len() / channels);
    mix(interleaved, channels, &mut mono);
    Ok(mono)
}
