//! Strict WAV decoding of reference voices and uploaded audio
//! (`audio_buffer.cpp`): base64 with an optional data URL prefix, then
//! Gufo's PCM16 or float32 RIFF reader.

use gufo_ext_tts::AudioBuffer;

const MAXIMUM_ENCODED_BYTES: usize = 12 << 20;

/// Base64 with an optional `data:audio/wav;base64,` prefix; padding only
/// at the end, and nonzero bits under it accepted (`DecodeBase64` of
/// `audio_buffer.cpp`).
fn decode_base64(encoded: &str) -> Result<Vec<u8>, String> {
    let encoded = encoded.strip_prefix("data:audio/wav;base64,").unwrap_or(encoded).as_bytes();
    let invalid = || "reference audio base64 is invalid".to_owned();
    if encoded.is_empty()
        || encoded.len() > MAXIMUM_ENCODED_BYTES
        || !encoded.len().is_multiple_of(4)
    {
        return Err(invalid());
    }
    gufo_base64::decode_to_vec(encoded, false, usize::MAX).map_err(|error| match error {
        gufo_base64::Error::Padding | gufo_base64::Error::AfterPadding => {
            "reference audio base64 padding is invalid".to_owned()
        }
        gufo_base64::Error::Length
        | gufo_base64::Error::Character
        | gufo_base64::Error::NonCanonical
        | gufo_base64::Error::TooLong => invalid(),
    })
}

/// The message of a rejected reference WAV (`WavMessage` of
/// `audio_buffer.cpp`).
fn wav_message(error: gufo_audio_decode::Error) -> &'static str {
    use gufo_audio_decode::Error;
    match error {
        Error::Unrecognized => "reference audio must be a RIFF WAV",
        Error::MalformedHeader => "reference WAV fmt is invalid",
        Error::UnsupportedCodec | Error::OutOfBounds | Error::NoAudio => {
            "reference WAV format is unsupported"
        }
        Error::UnsupportedLayout => "supports PCM16 or float32 interleaved WAV",
        Error::TooLong => "reference WAV must be at most 30 seconds",
        Error::Truncated => "reference WAV is truncated",
        Error::NonFinite => "reference WAV contains non-finite samples",
        Error::Stopped => "reference WAV could not be decoded",
    }
}

/// `DecodeWav`: PCM16 or float32 interleaved RIFF WAV of at most 30 s,
/// through Gufo's strict WAV reader (floats clamped to [-1, 1]).
pub fn decode_wav(bytes: &[u8]) -> Result<AudioBuffer, String> {
    let limits = gufo_audio_decode::AudioLimits::default();
    let wav = gufo_audio_decode::decode_audio(bytes, &limits, &mut || false)
        .map_err(|error| wav_message(error).to_string())?;
    Ok(AudioBuffer { sample_rate: wav.sample_rate, channels: wav.channels, samples: wav.samples })
}

/// `DecodeBase64Wav`.
pub fn decode_base64_wav(encoded: &str) -> Result<AudioBuffer, String> {
    decode_wav(&decode_base64(encoded)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_wav_decodes_pcm16() {
        let wav = decode_base64_wav(
            "UklGRiwAAABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0YQgAAAAAAOgDGPwAAA==",
        )
        .expect("wav");
        assert_eq!((wav.sample_rate, wav.channels), (24000, 1));
        assert_eq!(wav.samples, [0.0, 1000.0 / 32768.0, -1000.0 / 32768.0, 0.0]);
        assert!(decode_base64_wav("UklG").is_err());
        assert!(decode_base64_wav("A===").is_err());
    }
}
