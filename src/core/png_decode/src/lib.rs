//! PNG bytes to packed RGB8 as Pillow's `convert("RGB")` does: Gufo 0.35.0's
//! `src/core/png_decode`, whose `decode.rs` is taken verbatim, without its C
//! ABI. Palettes and low bit depths expand, 16-bit samples keep their high
//! byte (16-bit grayscale saturates instead), gray repeats into three
//! channels, alpha is dropped without compositing, gamma and ICC profiles are
//! ignored, APNG animation chunks are skipped and text chunks are not read.
//! Rows decode straight into the caller's buffer, interlaced ones through a
//! one-row scratch.
//!
//! `open` reads the header and the chunks before the image data, so the
//! caller checks `Png::size` before it allocates `width * height * 3` bytes
//! for `Png::decode_rgb8`.

#![forbid(unsafe_code)]

mod decode;

pub use decode::{Error, Png, open};
