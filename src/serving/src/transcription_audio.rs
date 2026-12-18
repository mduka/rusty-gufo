//! The decoding and resampling of transcription audio every ASR model
//! receives from serve (`DecodeTranscriptionAudio`, `ResampleMono`,
//! `EncodeMonoFloatWav` and `ResampleForTranscription` of
//! `src/serving/audio/audio_buffer.cpp`). The model contract itself is
//! `gufo-ext-asr`.

use std::collections::HashMap;

use gufo_audio_decode::{AudioLimits, Error as AudioError, Formats, decode_audio};
use gufo_ext_asr::AUDIO_SAMPLE_RATE;

/// Interleaved float audio.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AudioBuffer {
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: Vec<f32>,
}

/// Uploads are at most 30 minutes unless the model declares otherwise
/// (`kMaximumTranscriptionSeconds`).
pub const MAXIMUM_TRANSCRIPTION_SECONDS: u64 = 30 * 60;

/// What the strict WAV reader accepts of uploads
/// (`kTranscriptionWavLimits`).
const TRANSCRIPTION_WAV_LIMITS: AudioLimits = AudioLimits {
    formats: Formats::PcmWav,
    max_channels: 8,
    min_sample_rate: 1,
    max_sample_rate: 192_000,
    max_seconds: MAXIMUM_TRANSCRIPTION_SECONDS,
    max_pcm_bits: 32,
    downmix_mono: false,
};

/// Everything else the shared decoder reads (`kTranscriptionEncodedLimits`).
/// Transcription only needs mono, so the channels are mixed down while
/// decoding.
const TRANSCRIPTION_ENCODED_LIMITS: AudioLimits = AudioLimits {
    formats: Formats::All,
    max_pcm_bits: 16,
    downmix_mono: true,
    ..TRANSCRIPTION_WAV_LIMITS
};

/// The message of a rejected upload (`TranscriptionMessage`).
fn transcription_message(error: AudioError) -> &'static str {
    match error {
        AudioError::Unrecognized | AudioError::UnsupportedCodec | AudioError::UnsupportedLayout => {
            "audio must be WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus, WebM or M4A"
        }
        AudioError::MalformedHeader => "audio header is invalid",
        AudioError::OutOfBounds => "audio must have 1 to 8 channels and at most 192 kHz",
        AudioError::NoAudio => "audio contains no samples",
        AudioError::TooLong => "audio must be at most 30 minutes",
        AudioError::Truncated => "audio is truncated",
        AudioError::NonFinite => "audio contains non-finite samples",
        AudioError::Stopped => "audio decoding was cancelled",
    }
}

/// Decodes an uploaded transcription file (`DecodeTranscriptionAudio`):
/// WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus, WebM (Opus or Vorbis) or M4A (AAC,
/// ALAC or Opus), at most `maximum_seconds` (the model's; 30 minutes by
/// default, [`MAXIMUM_TRANSCRIPTION_SECONDS`]) and 8 channels. PCM16,
/// PCM24, PCM32 and float32 WAV keep every channel, as Qwen3-ASR has always
/// read them; other inputs are mixed down to mono while decoding. Fails with
/// an English message when the input cannot be decoded, or when
/// `should_stop` returns true.
pub fn decode_transcription_audio(
    bytes: &[u8],
    should_stop: &mut dyn FnMut() -> bool,
    maximum_seconds: u64,
) -> Result<AudioBuffer, String> {
    if maximum_seconds == 0 {
        return Err("maximum transcription duration must be positive".into());
    }
    let fail = |error: AudioError| match error {
        AudioError::TooLong if maximum_seconds != MAXIMUM_TRANSCRIPTION_SECONDS => {
            format!("audio must be at most {maximum_seconds} seconds")
        }
        error => transcription_message(error).to_string(),
    };
    let wav_limits = AudioLimits { max_seconds: maximum_seconds, ..TRANSCRIPTION_WAV_LIMITS };
    let encoded_limits =
        AudioLimits { max_seconds: maximum_seconds, ..TRANSCRIPTION_ENCODED_LIMITS };
    let decoded = match decode_audio(bytes, &wav_limits, should_stop) {
        Ok(wav) => wav,
        // Only a container, codec or sample width the strict reader does not
        // take goes on to the shared decoder; a WAV it rejected for any other
        // reason, such as its length, would be rejected there too.
        Err(
            AudioError::Unrecognized | AudioError::UnsupportedCodec | AudioError::UnsupportedLayout,
        ) => decode_audio(bytes, &encoded_limits, should_stop).map_err(fail)?,
        Err(error) => return Err(fail(error)),
    };
    Ok(AudioBuffer {
        sample_rate: decoded.sample_rate,
        channels: decoded.channels,
        samples: decoded.samples,
    })
}

const RESAMPLER_RADIUS: i64 = 24;

struct ResamplerPhase {
    weights: Vec<f64>,
    offsets: Vec<i64>,
    normalization: f64,
}

fn reflect_index(mut index: i64, length: i64) -> i64 {
    if length <= 1 {
        return 0;
    }
    while index < 0 || index >= length {
        index = if index < 0 { -index } else { 2 * length - index - 2 };
    }
    index
}

/// `ResampleMono`: mixes to mono and resamples to `output_sample_rate` with
/// a Hann-windowed sinc of radius 24, one tap set per distinct fractional
/// phase; input at that rate is copied exactly.
pub fn resample_mono(audio: &AudioBuffer, output_sample_rate: u32) -> Result<Vec<f32>, String> {
    let channels = audio.channels as usize;
    if audio.sample_rate == 0
        || channels == 0
        || audio.samples.is_empty()
        || !audio.samples.len().is_multiple_of(channels)
        || output_sample_rate == 0
    {
        return Err("audio buffer is invalid".into());
    }
    let input_frames = audio.samples.len() / channels;
    let mono: Vec<f32> = audio
        .samples
        .chunks_exact(channels)
        .map(|frame| {
            let sum = frame.iter().fold(0.0, |sum, &s| sum + f64::from(s));
            (sum / f64::from(audio.channels)) as f32
        })
        .collect();
    if audio.sample_rate == output_sample_rate {
        return Ok(mono);
    }
    let output_frames = (input_frames as u64 * u64::from(output_sample_rate))
        .div_ceil(u64::from(audio.sample_rate)) as usize;
    let scale = f64::from(audio.sample_rate) / f64::from(output_sample_rate);
    let cutoff = (f64::from(output_sample_rate) / f64::from(audio.sample_rate)).min(1.0);
    let mut phases: HashMap<u64, ResamplerPhase> = HashMap::new();
    let mut result = Vec::with_capacity(output_frames);
    for frame in 0..output_frames {
        let position = frame as f64 * scale;
        let center = position.floor() as i64;
        let fraction = position - center as f64;
        let phase_taps = phases.entry(fraction.to_bits()).or_insert_with(|| {
            let mut phase =
                ResamplerPhase { weights: Vec::new(), offsets: Vec::new(), normalization: 0.0 };
            for tap in (-RESAMPLER_RADIUS + 1)..=RESAMPLER_RADIUS {
                let distance = position - (center + tap) as f64;
                let window_position = distance.abs() / RESAMPLER_RADIUS as f64;
                if window_position >= 1.0 {
                    continue;
                }
                let angle = std::f64::consts::PI * cutoff * distance;
                let sinc = if angle == 0.0 { 1.0 } else { angle.sin() / angle };
                let window = 0.5 + 0.5 * (std::f64::consts::PI * window_position).cos();
                let weight = cutoff * sinc * window;
                phase.offsets.push(tap);
                phase.weights.push(weight);
                phase.normalization += weight;
            }
            phase
        });
        let mut weighted = 0.0;
        for (offset, weight) in phase_taps.offsets.iter().zip(&phase_taps.weights) {
            let reflected = reflect_index(center + offset, input_frames as i64);
            weighted += f64::from(mono[reflected as usize]) * weight;
        }
        result.push(if phase_taps.normalization == 0.0 {
            0.0
        } else {
            (weighted / phase_taps.normalization) as f32
        });
    }
    Ok(result)
}

/// `ResampleMono16k`: [`resample_mono`] to 16 kHz.
pub fn resample_mono_16k(audio: &AudioBuffer) -> Result<Vec<f32>, String> {
    resample_mono(audio, AUDIO_SAMPLE_RATE)
}

/// `EncodeMonoFloatWav`: mono IEEE float32 WAV of `samples` at
/// `sample_rate` (8000 to 192000 Hz), every sample stored bit for bit, so
/// [`crate::wav::decode_wav`] returns the same values (clamped to [-1, 1]
/// as for every float WAV). Fails for an empty or oversized input, another
/// rate, or a non-finite sample.
pub fn encode_mono_float_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, String> {
    if !(8000..=192_000).contains(&sample_rate)
        || samples.is_empty()
        || samples.len() > (u32::MAX as usize - 36) / 4
    {
        return Err("invalid mono float WAV dimensions".into());
    }
    let payload = (samples.len() * 4) as u32;
    let mut bytes = Vec::with_capacity(44 + samples.len() * 4);
    bytes.extend(b"RIFF");
    bytes.extend((36 + payload).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(sample_rate.to_le_bytes());
    bytes.extend((sample_rate * 4).to_le_bytes());
    bytes.extend(4u16.to_le_bytes());
    bytes.extend(32u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(payload.to_le_bytes());
    for sample in samples {
        if !sample.is_finite() {
            return Err("mono float WAV sample is not finite".into());
        }
        bytes.extend(sample.to_bits().to_le_bytes());
    }
    Ok(bytes)
}

/// Audio for one transcription at the model's input rate
/// (`TranscriptionAudio`), resampled once from the decoded audio's own rate:
/// at 16000 Hz in `pcm16k`, at any other rate a mono float32 WAV in `wav`
/// ([`encode_mono_float_wav`]); the other field stays empty. `samples`
/// counts the mono samples at that rate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TranscriptionAudio {
    pub pcm16k: Vec<f32>,
    pub wav: Vec<u8>,
    pub samples: usize,
}

/// `ResampleForTranscription` (Gufo #1870). Fails for invalid audio, a rate
/// outside 8000 to 192000 Hz, or a resampled sample that is not finite.
pub fn resample_for_transcription(
    audio: &AudioBuffer,
    input_sample_rate: u32,
) -> Result<TranscriptionAudio, String> {
    let pcm = resample_mono(audio, input_sample_rate)?;
    let samples = pcm.len();
    if input_sample_rate == AUDIO_SAMPLE_RATE {
        return Ok(TranscriptionAudio { pcm16k: pcm, wav: Vec::new(), samples });
    }
    let wav = encode_mono_float_wav(&pcm, input_sample_rate)?;
    Ok(TranscriptionAudio { pcm16k: Vec::new(), wav, samples })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Complete, valid mono PCM16 silence at 8 kHz (`Wav` of Gufo #1869's
    /// `tests/serving/audio/audio_buffer_test.cpp`).
    fn wav(samples: u32) -> Vec<u8> {
        const RATE: u32 = 8000;
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((36 + 2 * samples).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(RATE.to_le_bytes());
        bytes.extend((2 * RATE).to_le_bytes());
        bytes.extend(2u16.to_le_bytes());
        bytes.extend(16u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend((2 * samples).to_le_bytes());
        bytes.resize(44 + 2 * samples as usize, 0);
        bytes
    }

    /// The float WAV handed to a model at a rate other than 16 kHz stores
    /// every sample bit for bit; the host's own decoders read it back
    /// unchanged, except that they clamp floats to [-1, 1] as they do for
    /// every float WAV (Gufo #1870's `TestMonoFloatWav`).
    #[test]
    fn mono_float_wavs_keep_every_sample() {
        let samples = [0.0f32, -0.0, 0.25, -1.0, 1.0, 1.5, f32::from_bits(1), -0.1234];
        for rate in [8000, 24000, 192_000] {
            let wav = encode_mono_float_wav(&samples, rate).expect("wav");
            assert_eq!(wav.len(), 44 + 4 * samples.len());
            for (stored, sample) in wav[44..].as_chunks::<4>().0.iter().zip(samples) {
                assert_eq!(u32::from_le_bytes(*stored), sample.to_bits());
            }
            for transcription in [false, true] {
                let decoded = if transcription {
                    decode_transcription_audio(&wav, &mut || false, MAXIMUM_TRANSCRIPTION_SECONDS)
                        .expect("transcription")
                } else {
                    let wav = crate::wav::decode_wav(&wav).expect("wav");
                    AudioBuffer {
                        sample_rate: wav.sample_rate,
                        channels: wav.channels,
                        samples: wav.samples,
                    }
                };
                assert!(decoded.sample_rate == rate && decoded.channels == 1);
                assert_eq!(decoded.samples.len(), samples.len());
                for (read, sample) in decoded.samples.iter().zip(samples) {
                    assert_eq!(read.to_bits(), sample.min(1.0).to_bits());
                }
            }
        }
        assert!(encode_mono_float_wav(&[0.5], 7999).is_err());
        assert!(encode_mono_float_wav(&[0.5], 192_001).is_err());
        assert!(encode_mono_float_wav(&[], 24000).is_err());
        assert!(encode_mono_float_wav(&[0.5, f32::NAN], 24000).is_err());
        assert!(encode_mono_float_wav(&[f32::INFINITY], 24000).is_err());
    }

    /// A model at 16 kHz gets PCM, at any other rate a float WAV at that
    /// rate, resampled once (Gufo #1870).
    #[test]
    fn transcription_audio_follows_the_model_rate() {
        let audio = AudioBuffer { sample_rate: 48000, channels: 1, samples: vec![0.25; 4800] };
        let pcm = resample_for_transcription(&audio, 16000).expect("16 kHz");
        assert!(pcm.wav.is_empty() && pcm.pcm16k.len() == 1600 && pcm.samples == 1600);
        let wav = resample_for_transcription(&audio, 24000).expect("24 kHz");
        assert!(wav.pcm16k.is_empty() && wav.samples == 2400);
        assert_eq!(wav.wav.len(), 44 + 4 * 2400);
        assert!(resample_for_transcription(&AudioBuffer::default(), 24000).is_err());
        assert!(resample_for_transcription(&audio, 7999).is_err());
    }

    /// The duration limit is the model's (Gufo #1869): 30 minutes by
    /// default, its own number of seconds otherwise.
    #[test]
    fn uploads_keep_the_model_duration_limit() {
        const RATE: u32 = 8000;
        let decode =
            |bytes: &[u8], maximum| decode_transcription_audio(bytes, &mut || false, maximum);
        let exact = decode(&wav(1800 * RATE), MAXIMUM_TRANSCRIPTION_SECONDS).expect("30 minutes");
        assert!(exact.sample_rate == RATE && exact.channels == 1);
        assert_eq!(exact.samples.len(), 1800 * RATE as usize);
        let over = wav(1800 * RATE + 1);
        assert_eq!(
            decode(&over, MAXIMUM_TRANSCRIPTION_SECONDS),
            Err("audio must be at most 30 minutes".into())
        );
        assert_eq!(decode(&over, 3600).expect("an hour").samples.len(), 1800 * RATE as usize + 1);
        let hour = decode(&wav(3600 * RATE), 3600).expect("an hour");
        assert_eq!(hour.samples.len(), 3600 * RATE as usize);
        assert_eq!(
            decode(&wav(3600 * RATE + 1), 3600),
            Err("audio must be at most 3600 seconds".into())
        );
        let short = wav(RATE);
        assert_eq!(
            decode(&short, 0),
            Err("maximum transcription duration must be positive".into())
        );
        assert_eq!(
            decode_transcription_audio(&short, &mut || true, 3600),
            Err("audio decoding was cancelled".into())
        );
    }

    #[test]
    fn resampling_keeps_16k_and_converts_24k() {
        let same =
            AudioBuffer { sample_rate: 16_000, channels: 2, samples: vec![1.0, 0.0, 0.5, 0.5] };
        assert_eq!(resample_mono_16k(&same).expect("resample"), [0.5, 0.5]);
        let constant = AudioBuffer { sample_rate: 24_000, channels: 1, samples: vec![0.25; 2400] };
        let output = resample_mono_16k(&constant).expect("resample");
        assert_eq!(output.len(), 1600);
        assert!(output.iter().all(|&s| (s - 0.25).abs() < 1e-6));
        assert!(resample_mono_16k(&AudioBuffer::default()).is_err());
    }
}
