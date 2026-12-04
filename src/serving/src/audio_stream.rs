//! PCM16 and strict base64 for audio APIs and the WebSocket handshake
//! (`src/serving/audio/audio_stream.hpp`).

/// Little-endian PCM16; empty for nonempty input with a non-finite sample.
pub fn encode_pcm16(samples: &[f32]) -> Vec<u8> {
    if !samples.iter().all(|sample| sample.is_finite()) {
        return Vec::new();
    }
    // Checked first, so this loop has no early exit and vectorizes.
    let mut bytes = vec![0; samples.len() * 2];
    for (pair, &sample) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
        *pair = ((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes();
    }
    bytes
}

/// Mono floats of little-endian PCM16 bytes (`DecodePcm16`).
pub fn decode_pcm16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
        .collect()
}

/// `EncodeAudioBase64`.
pub fn encode_audio_base64(bytes: &[u8]) -> String {
    gufo_base64::encode_to_string(bytes)
}

/// Strict canonical base64 (padding only at the end, zero pad bits) of at
/// most `limit` decoded bytes, with the allocation bounded before decoding
/// (`DecodeAudioBase64`).
pub fn decode_audio_base64(text: &[u8], limit: usize) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(4) || text.len() / 4 > limit.saturating_add(2) / 3 {
        return None;
    }
    gufo_base64::decode_to_vec(text, true, limit).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip_and_strictness() {
        for input in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"] {
            let encoded = encode_audio_base64(input);
            assert_eq!(decode_audio_base64(encoded.as_bytes(), 16).as_deref(), Some(input));
        }
        assert_eq!(encode_audio_base64(b"foobar"), "Zm9vYmFy");
        assert!(decode_audio_base64(b"Zm9=", 16).is_none(), "nonzero pad bits");
        assert!(decode_audio_base64(b"Zg==Zg==", 16).is_none(), "inner padding");
        assert!(decode_audio_base64(b"Zm9v", 2).is_none(), "limit");
        assert!(decode_audio_base64(b"Zm9", 16).is_none(), "length");
    }

    #[test]
    fn base64_round_trips_every_tail_length() {
        let bytes: Vec<u8> = (0..300u32).map(|i| (i * 89 + 7) as u8).collect();
        for len in 0..bytes.len() {
            let encoded = encode_audio_base64(&bytes[..len]);
            assert_eq!(encoded.len(), len.div_ceil(3) * 4);
            assert_eq!(
                decode_audio_base64(encoded.as_bytes(), len).as_deref(),
                Some(&bytes[..len])
            );
        }
    }

    #[test]
    fn pcm16_clamps_and_rejects_non_finite() {
        assert_eq!(encode_pcm16(&[0.0, 1.0, -2.0]), [0, 0, 0xff, 0x7f, 0x01, 0x80]);
        assert!(encode_pcm16(&[0.0, f32::NAN]).is_empty());
    }
}
