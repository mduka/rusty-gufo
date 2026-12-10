//! Keyframe preprocessing: canvas fitting (the geometry anchor stretched,
//! a follower aspect-cover cropped), Lanczos resampling with PIL's
//! fixed-point arithmetic (a copy of `gufo-qwen-image-21`'s resampler, which
//! Gufo copied too; models do not call each other's code) and the vision
//! tower's patches (`BuildKeyframeVision`). Images are decoded by
//! `gufo_core::image::decode_image` (PNG, JPEG, WebP).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/image_processor.cpp` and
//! `image_processor.hpp`.
//!
//! Owner: WP2 (prompt and vision); S1 adds the shared types and signatures.

use gufo_core::image::Image;

use crate::runtime::{Error, Result};
use crate::vision_tower::KeyframeVision;

/// How a keyframe fills the canvas (`KeyframeFit`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyframeFit {
    /// Packed index 0: resized to exactly the canvas.
    Stretch,
    /// Packed index 1 and later: scaled to cover, then center-cropped.
    CoverCrop,
}

/// The processor's `size.shortest_edge` (`smart_resize`'s `min_pixels`).
/// Below it the reference upscales the keyframe before patching, which
/// [`build_keyframe_vision`] does not reproduce, so smaller canvases are
/// refused.
pub const VISION_MINIMUM_PIXELS: i64 = 65_536;

/// Values per vision row: (c, t, y, x) = 3 · 2 · 16 · 16.
const ROW_WIDTH: usize = 3 * 2 * 16 * 16;

/// One output pixel's 22-bit fixed-point Lanczos taps (`Filter`).
struct Filter {
    begin: usize,
    weights: Vec<i32>,
}

/// `LanczosFilters`: Pillow's Lanczos-3 coefficients, normalised and
/// rounded to 22 fractional bits (`gufo-qwen-image-21`'s, which Gufo's
/// `image_processor.cpp` copies from `qwen_image_21/image.cpp`).
fn lanczos_filters(input: usize, output: usize) -> Vec<Filter> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale * 3.0;
    let sinc = |z: f64| {
        if z == 0.0 { 1.0 } else { (z * std::f64::consts::PI).sin() / (z * std::f64::consts::PI) }
    };
    (0..output)
        .map(|dst| {
            let center = (dst as f64 + 0.5) * scale;
            // `static_cast<int>` truncates toward zero, as `as` does.
            let start = ((center - support + 0.5) as i64).max(0) as usize;
            let end = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let mut values = Vec::with_capacity(end.saturating_sub(start));
            let mut sum = 0.0;
            for i in start..end {
                let x = (i as f64 - center + 0.5) / filter_scale;
                let w = if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
                values.push(w);
                sum += w;
            }
            let weights = values
                .iter()
                .map(|&value| {
                    (value / sum * f64::from(1 << 22) + if value < 0.0 { -0.5 } else { 0.5 }) as i32
                })
                .collect();
            Filter { begin: start, weights }
        })
        .collect()
}

/// `ResizeRgb8`: the two-pass Lanczos resize of packed RGB8, each pass
/// rounded to 8 bits as Pillow does (Gufo drops the RGBA original's alpha
/// passes: for opaque pixels its premultiplication is the identity).
fn resize_rgb8(
    source: &[u8],
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let horizontal = lanczos_filters(source_width, width);
    let vertical = lanczos_filters(source_height, height);
    let clamp = |sum: i64| (sum >> 22).clamp(0, 255) as u8;
    let mut temp = vec![0u8; width * source_height * 3];
    for y in 0..source_height {
        let line = &source[y * source_width * 3..(y + 1) * source_width * 3];
        for (x, f) in horizontal.iter().enumerate() {
            for c in 0..3 {
                let mut sum: i64 = 1 << 21;
                for (k, &weight) in f.weights.iter().enumerate() {
                    sum += i64::from(weight) * i64::from(line[(f.begin + k) * 3 + c]);
                }
                temp[(y * width + x) * 3 + c] = clamp(sum);
            }
        }
    }
    let mut output = vec![0u8; width * height * 3];
    for (y, f) in vertical.iter().enumerate() {
        for x in 0..width {
            for c in 0..3 {
                let mut sum: i64 = 1 << 21;
                for (k, &weight) in f.weights.iter().enumerate() {
                    sum += i64::from(weight) * i64::from(temp[((f.begin + k) * width + x) * 3 + c]);
                }
                output[(y * width + x) * 3 + c] = clamp(sum);
            }
        }
    }
    output
}

/// `BankerRound`: Python's `round()`, half to even on the double's value.
fn banker_round(value: f64) -> i32 {
    let floored = value.floor();
    let fraction = value - floored;
    if fraction > 0.5 {
        return floored as i32 + 1;
    }
    if fraction < 0.5 {
        return floored as i32;
    }
    let low = floored as i32;
    if low % 2 == 0 { low } else { low + 1 }
}

/// `PrepareKeyframe`: `image` resampled onto the canvas as
/// `canvas_width · canvas_height · 3` packed RGB8; an image of the canvas
/// size passes through. The canvas is a positive multiple of 32, so the
/// vision grid stays even.
pub fn prepare_keyframe(
    image: &Image,
    canvas_width: i32,
    canvas_height: i32,
    fit: KeyframeFit,
) -> Result<Vec<u8>> {
    if canvas_width <= 0 || canvas_height <= 0 || canvas_width % 32 != 0 || canvas_height % 32 != 0
    {
        return Err(Error::invalid("MiniMax H3 keyframe canvas must be a positive multiple of 32"));
    }
    if image.width == 0
        || image.height == 0
        || image.pixels.len() as u64 != u64::from(image.width) * u64::from(image.height) * 3
    {
        return Err(Error::invalid("MiniMax H3 keyframe is not packed RGB8"));
    }
    let width = image.width as i32;
    let height = image.height as i32;
    if width == canvas_width && height == canvas_height {
        // The exact-size shortcut (before_encoder.py:136): no resampling.
        return Ok(image.pixels.clone());
    }
    let (canvas_w, canvas_h) = (canvas_width as usize, canvas_height as usize);
    if fit == KeyframeFit::Stretch {
        return Ok(resize_rgb8(&image.pixels, width as usize, height as usize, canvas_w, canvas_h));
    }
    // Aspect cover scale and center crop (before_encoder.py:150-158), with
    // explicit arithmetic: VaeImageProcessor's crop mode differs by 1 px on
    // many ratios.
    let scale = (f64::from(canvas_width) / f64::from(width))
        .max(f64::from(canvas_height) / f64::from(height));
    let resized_width = canvas_width.max(banker_round(f64::from(width) * scale));
    let resized_height = canvas_height.max(banker_round(f64::from(height) * scale));
    let scaled = if resized_width == width && resized_height == height {
        image.pixels.clone()
    } else {
        resize_rgb8(
            &image.pixels,
            width as usize,
            height as usize,
            resized_width as usize,
            resized_height as usize,
        )
    };
    let left = ((resized_width - canvas_width) / 2).max(0) as usize;
    let top = ((resized_height - canvas_height) / 2).max(0) as usize;
    let resized_width = resized_width as usize;
    let mut rgb = vec![0u8; canvas_w * canvas_h * 3];
    for (y, destination) in rgb.chunks_exact_mut(canvas_w * 3).enumerate() {
        let start = ((top + y) * resized_width + left) * 3;
        destination.copy_from_slice(&scaled[start..start + canvas_w * 3]);
    }
    Ok(rgb)
}

/// `BuildKeyframeVision`: the vision tower's rows of a canvas from
/// [`prepare_keyframe`] (`width` and `height` multiples of 32, `rgb` of
/// `width · height · 3` bytes).
pub fn build_keyframe_vision(rgb: &[u8], width: i32, height: i32) -> Result<KeyframeVision> {
    if width <= 0 || height <= 0 || width % 32 != 0 || height % 32 != 0 {
        return Err(Error::invalid(
            "MiniMax H3 keyframe size must be a positive multiple of 32 for vision patching",
        ));
    }
    let (w, h) = (width as usize, height as usize);
    if rgb.len() != w * h * 3 {
        return Err(Error::invalid("MiniMax H3 keyframe pixels do not cover the canvas"));
    }
    if i64::from(width) * i64::from(height) < VISION_MINIMUM_PIXELS {
        return Err(Error::invalid("MiniMax H3 keyframe canvas is below the vision minimum"));
    }
    let grid_h = height / 16;
    let grid_w = width / 16;
    let half_w = (grid_w / 2) as usize;
    let rows = (grid_h * grid_w) as usize;
    let mut pixel_values = vec![0.0f32; rows * ROW_WIDTH];
    for (token, row) in pixel_values.as_chunks_mut::<ROW_WIDTH>().0.iter_mut().enumerate() {
        // Merge-block-major token order: four consecutive rows form the 2x2
        // block (Qwen2VLImageProcessorFast's patchify).
        let py = token / 4 / half_w * 2 + (token / 2) % 2;
        let px = (token / 4) % half_w * 2 + token % 2;
        for c in 0..3 {
            // The single frame duplicated across both temporal taps.
            for t in 0..2 {
                for y in 0..16 {
                    let source = ((py * 16 + y) * w + px * 16) * 3 + c;
                    let destination = &mut row[((c * 2 + t) * 16 + y) * 16..][..16];
                    for (x, value) in destination.iter_mut().enumerate() {
                        *value = (f32::from(rgb[source + x * 3]) / 255.0 - 0.5) / 0.5;
                    }
                }
            }
        }
    }
    Ok(KeyframeVision { pixel_values, grid_h, grid_w })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banker_round_is_pythons() {
        assert_eq!(
            [0.5, 1.5, 2.5, 2.4999, 2.5001, -0.5, -1.5, 767.5].map(banker_round),
            [0, 2, 2, 2, 3, 0, -2, 768]
        );
    }

    #[test]
    fn canvases_and_payloads_are_checked() {
        let image = Image::new(2, 2, vec![0; 12]).unwrap();
        for (width, height) in [(0, 32), (32, -32), (48, 32), (32, 40)] {
            let error = prepare_keyframe(&image, width, height, KeyframeFit::Stretch).unwrap_err();
            assert_eq!(
                error.message(),
                "MiniMax H3 keyframe canvas must be a positive multiple of 32"
            );
        }
        let error = build_keyframe_vision(&[7; 96 * 96 * 3], 96, 96).unwrap_err();
        assert_eq!(error.message(), "MiniMax H3 keyframe canvas is below the vision minimum");
        let error = build_keyframe_vision(&[7; 10], 256, 256).unwrap_err();
        assert_eq!(error.message(), "MiniMax H3 keyframe pixels do not cover the canvas");
    }

    #[test]
    fn an_exact_size_image_passes_through() {
        let pixels: Vec<u8> = (0..32 * 64 * 3).map(|i| (i % 251) as u8).collect();
        let image = Image::new(32, 64, pixels.clone()).unwrap();
        for fit in [KeyframeFit::Stretch, KeyframeFit::CoverCrop] {
            assert_eq!(prepare_keyframe(&image, 32, 64, fit).unwrap(), pixels);
        }
    }

    #[test]
    fn vision_rows_are_merge_block_major() {
        let (width, height) = (256usize, 256usize);
        let rgb: Vec<u8> = (0..width * height * 3).map(|i| (i % 255) as u8).collect();
        let vision = build_keyframe_vision(&rgb, 256, 256).unwrap();
        assert_eq!((vision.grid_h, vision.grid_w), (16, 16));
        assert_eq!(vision.pixel_values.len(), 256 * ROW_WIDTH);
        // Token 5 is the top-right patch of the second merge block: (0, 3).
        let row = &vision.pixel_values[5 * ROW_WIDTH..6 * ROW_WIDTH];
        let expected = |c: usize, y: usize, x: usize| {
            (f32::from(rgb[(y * width + 3 * 16 + x) * 3 + c]) / 255.0 - 0.5) / 0.5
        };
        for c in 0..3 {
            for t in 0..2 {
                assert_eq!(
                    row[((c * 2 + t) * 16 + 7) * 16 + 9].to_bits(),
                    expected(c, 7, 9).to_bits()
                );
            }
        }
    }
}
