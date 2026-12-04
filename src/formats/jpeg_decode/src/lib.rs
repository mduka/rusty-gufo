//! JPEG bytes to packed RGB8 as Pillow's `convert("RGB")` does with
//! libjpeg-turbo, apart from IDCT and chroma upsampling rounding: Gufo
//! 0.39.0's `src/formats/jpeg_decode`, whose `decode.rs` and `orientation.rs`
//! are taken verbatim, without its C ABI. zune-jpeg decodes in strict mode
//! (pinned as upstream pins it). A JPEG without EOI is rejected, as
//! libjpeg-turbo's warnings rejected it; arithmetic coding, lossless frames
//! and DNL markers, which zune-jpeg does not decode, are rejected as well.
//! ICC profiles are ignored.
//!
//! [`open`] reads the headers up to the first scan, so the caller checks
//! [`Jpeg::size`] before it allocates `width * height * 3` bytes for
//! [`Jpeg::decode_rgb8`]. [`orientation`] reads the EXIF orientation the
//! caller applies.

#![forbid(unsafe_code)]

mod decode;
mod orientation;

pub use decode::{Error, Jpeg, open};

/// The EXIF orientation (1 to 8) of the first APP1 Exif segment before the
/// first scan; missing or malformed data reads as 1, the identity.
pub fn orientation(bytes: &[u8]) -> u32 {
    orientation::of(bytes)
}
