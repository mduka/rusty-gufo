//! Encoded audio to float samples: Gufo 0.42.0's `src/formats/audio_decode`
//! with the C++ glue of its `cpp/audio.{hpp,cpp}` (`DecodeAudio`,
//! `DownmixMono`, `Resample`) as its Rust interface instead of the C ABI.
//!
//! `aac.rs`, `decode.rs`, `mp4.rs`, `opus.rs` and `pcm.rs` are Gufo's,
//! verbatim. With the same symphonia release (0.6.1, pinned) every input
//! decodes to Gufo's samples bit for bit; Ogg, WebM and MP4 Opus packets go
//! to libopus, as in Gufo.

// `opus.rs` holds the calls into libopus, the crate's only `unsafe`
// (tools/ci/check-unsafe.py).
#![deny(unsafe_code)]

mod aac;
mod decode;
mod mp4;
mod opus;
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
    /// mu-law, IMA and Microsoft ADPCM), FLAC, MPEG audio layers I to III,
    /// Ogg Vorbis and Ogg Opus, decoded to floats as libsndfile does, and
    /// WebM (Matroska) Vorbis and Opus, which libsndfile does not read. Opus
    /// decodes at the lowest Opus rate (8, 12, 16, 24 or 48 kHz) that is at
    /// least the header's input rate. WebM keeps the encoder's end padding,
    /// which its DiscardPadding marks. MP4 (M4A, MOV) AAC-LC, ALAC and Opus
    /// play the track's edit list as FFmpeg does, without the encoder delay
    /// and padding; without an edit, as in a fragmented file, every decoded
    /// frame plays. HE-AAC (v1 and v2) decodes its AAC-LC core at half the
    /// output rate, without SBR or parametric stereo. Raw AAC (ADTS) keeps
    /// every decoded frame. AAC with more than two channels is unsupported.
    /// MP4 fragments whose track runs declare more samples than the file has
    /// bytes, or point outside it, are malformed.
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
            output.channels = if limits.downmix_mono { 1 } else { info.channels };
            // The declared length, within the caller's limits: a forged
            // header reserves address space that stays untouched. Decoding
            // goes on without the reservation if it cannot be had.
            let reserve = info.frames.saturating_mul(u64::from(output.channels));
            let _ =
                output.samples.try_reserve_exact(usize::try_from(reserve).unwrap_or(usize::MAX));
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
