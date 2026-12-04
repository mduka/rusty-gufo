//! Standard base64 (RFC 4648, section 4): Gufo 0.39.0's `src/formats/base64`,
//! whose `codec.rs` is taken verbatim but for `decode_uninit` (#1501), which
//! only fills the C ABI's uninitialized output with an unsafe copy, with the
//! Rust interface of `src/formats/base64/cpp/base64.{hpp,cpp}`
//! (`EncodeBase64`, `DecodeBase64` into a vector) instead of its C ABI. The
//! serving APIs map `Error` to their own messages.

#![forbid(unsafe_code)]

// `encode_uninit` serves Gufo's C ABI (#1466: no zero-filled output); a
// `String` cannot be filled uninitialized without unsafe code, so
// `encode_to_string` zero-fills its buffer.
#[allow(dead_code)]
mod codec;

pub use codec::{Error, decode, decoded_capacity, encode, encoded_len};

/// `EncodeBase64`: `bytes` as base64 text with `=` padding.
pub fn encode_to_string(bytes: &[u8]) -> String {
    // A slice holds at most `isize::MAX` bytes, whose encoding fits `usize`.
    let mut text = vec![0; bytes.len().div_ceil(3) * 4];
    codec::encode(bytes, &mut text);
    // The alphabet and `=` are ASCII, so the conversion cannot fail.
    String::from_utf8(text).unwrap_or_default()
}

/// `DecodeBase64` into a vector: the bytes of `text`, which must be whole
/// quads with padding only at the end. With `canonical`, the bits that
/// padding hides must be zero. More than `max_decoded` bytes are refused
/// once every quad is read; the first problem in reading order is reported.
pub fn decode_to_vec(text: &[u8], canonical: bool, max_decoded: usize) -> Result<Vec<u8>, Error> {
    let mut bytes = vec![0; decoded_capacity(text.len())];
    let len = codec::decode(text, canonical, max_decoded, &mut bytes)?;
    bytes.truncate(len);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_round_trip() {
        assert_eq!(encode_to_string(b"foobar"), "Zm9vYmFy");
        assert_eq!(encode_to_string(b"f"), "Zg==");
        assert_eq!(decode_to_vec(b"Zm9vYg==", true, 4).unwrap(), b"foob");
        assert_eq!(decode_to_vec(b"Zm9vYg==", true, 3), Err(Error::TooLong));
        assert_eq!(decode_to_vec(b"Zh==", true, 9), Err(Error::NonCanonical));
        assert_eq!(decode_to_vec(b"Zh==", false, 9).unwrap(), b"f");
        assert_eq!(decode_to_vec(b"", true, 0).unwrap(), b"");
    }
}
