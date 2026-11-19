//! PCM16 and strict base64 for audio APIs and the WebSocket handshake
//! (`src/cli/serve/audio_stream.hpp`).

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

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

pub fn encode_audio_base64(bytes: &[u8]) -> String {
    let (triples, tail) = bytes.as_chunks::<3>();
    let mut encoded = Vec::with_capacity(bytes.len().div_ceil(3) * 4);
    for &[a, b, c] in triples {
        encoded.extend_from_slice(&[
            ALPHABET[usize::from(a >> 2)],
            ALPHABET[usize::from(((a & 3) << 4) | (b >> 4))],
            ALPHABET[usize::from(((b & 15) << 2) | (c >> 6))],
            ALPHABET[usize::from(c & 63)],
        ]);
    }
    if let [a, rest @ ..] = tail {
        let b = rest.first().copied().unwrap_or(0);
        encoded.extend_from_slice(&[
            ALPHABET[usize::from(a >> 2)],
            ALPHABET[usize::from(((a & 3) << 4) | (b >> 4))],
            if rest.is_empty() {
                b'='
            } else {
                ALPHABET[usize::from((b & 15) << 2)]
            },
            b'=',
        ]);
    }
    // The alphabet and '=' are ASCII, so the conversion cannot fail.
    String::from_utf8(encoded).unwrap_or_default()
}

/// Strict canonical base64 (padding only at the end, zero pad bits) of at
/// most `limit` decoded bytes.
pub fn decode_audio_base64(text: &[u8], limit: usize) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(4) || text.len() / 4 > limit.saturating_add(2) / 3 {
        return None;
    }
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
    for (index, quad) in text.chunks(4).enumerate() {
        let last = (index + 1) * 4 == text.len();
        let mut word: u32 = 0;
        let mut padding = 0;
        for (j, &c) in quad.iter().enumerate() {
            if c == b'=' {
                if j < 2 || !last {
                    return None;
                }
                padding += 1;
                word <<= 6;
            } else {
                let value = ALPHABET.iter().position(|&a| a == c)?;
                if padding != 0 {
                    return None;
                }
                word = (word << 6) | value as u32;
            }
        }
        if (padding == 1 && (word & 255) != 0) || (padding == 2 && (word & 65535) != 0) {
            return None;
        }
        let count = 3 - padding;
        if count > limit - bytes.len() {
            return None;
        }
        for j in 0..count {
            bytes.push(((word >> (16 - j * 8)) & 255) as u8);
        }
    }
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip_and_strictness() {
        for input in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"] {
            let encoded = encode_audio_base64(input);
            assert_eq!(
                decode_audio_base64(encoded.as_bytes(), 16).as_deref(),
                Some(input)
            );
        }
        assert_eq!(encode_audio_base64(b"foobar"), "Zm9vYmFy");
        assert!(
            decode_audio_base64(b"Zm9=", 16).is_none(),
            "nonzero pad bits"
        );
        assert!(
            decode_audio_base64(b"Zg==Zg==", 16).is_none(),
            "inner padding"
        );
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
        assert_eq!(
            encode_pcm16(&[0.0, 1.0, -2.0]),
            [0, 0, 0xff, 0x7f, 0x01, 0x80]
        );
        assert!(encode_pcm16(&[0.0, f32::NAN]).is_empty());
    }
}
