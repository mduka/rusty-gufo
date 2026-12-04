//! PNG images in and out: Gufo 0.39.0's `src/formats/png`, whose
//! `decode.rs`, `rgba.rs` and `encode.rs` are taken verbatim, without its C
//! ABI.
//!
//! - [`Format::Rgb8`] decodes to packed RGB8 as Pillow's `convert("RGB")`
//!   does: palettes and low bit depths expand, 16-bit samples keep their high
//!   byte (16-bit grayscale saturates instead), gray repeats into three
//!   channels, alpha is dropped without compositing, gamma and ICC profiles
//!   are ignored. Chat and embedding images take it.
//! - [`Format::Rgba8`] decodes to RGBA8 as libpng's simplified API does with
//!   `PNG_FORMAT_RGBA`, gamma conversion to sRGB included. Image generation
//!   and edits take it.
//!
//! APNG animation chunks are skipped and text chunks are not read. [`open`]
//! reads the header and the chunks before the image data, so the caller
//! checks [`Png::size`] before it allocates the output for [`Png::decode`].
//! [`encode_rgba8`] writes RGBA8 as an sRGB PNG with adaptive filtering and
//! fast deflate.

#![forbid(unsafe_code)]

mod decode;
mod encode;
mod rgba;

pub use decode::{Error, Format, MAX_DIMENSION, Png, open};
pub use encode::encode_rgba8;
