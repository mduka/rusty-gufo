//! Preprocessing of the images (`vision/nemochonk_vision_image.{hpp,cpp}`),
//! as mistral-common 2.0.0rc1 does it:
//!
//! - the image is scaled to fit 1540 pixels on its longer side and covered by
//!   a grid of 28-pixel cells, each one image token;
//! - its RGB samples are resized to that grid as OpenCV's `cv2.resize` does
//!   with `INTER_AREA` on float32;
//! - they are divided by 255 and normalized with the CLIP mean and deviation,
//!   each step in f32, into planar CHW.
//!
//! Every product and sum rounds on its own, as in OpenCV and NumPy: no fused
//! multiply-adds here.

use gufo_core::image::{self, Image};

/// Pixels per side of a patch (`kPatchSize`).
pub const PATCH_SIZE: usize = 14;
/// Patches per side of an image token (`kSpatialMerge`).
pub const SPATIAL_MERGE: usize = 2;
/// Pixels per side of an image token (`kCellPixels`).
pub const CELL_PIXELS: usize = PATCH_SIZE * SPATIAL_MERGE;
/// Pixels of the longer side at most (`kMaxImageSize`).
pub const MAX_IMAGE_SIZE: usize = 1540;
/// Tokens per side of the largest image (`kMaxGridSide`).
pub const MAX_GRID_SIDE: usize = MAX_IMAGE_SIZE / CELL_PIXELS;

/// mistral-common's `DATASET_MEAN` and `DATASET_STD` (RGB).
const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

const RGB: usize = 3;

/// An image's token grid (`ImageGrid`): `cols` `[IMG]` tokens a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageGrid {
    pub cols: usize,
    pub rows: usize,
}

impl ImageGrid {
    /// The largest image's.
    pub const MAX: Self = Self { cols: MAX_GRID_SIDE, rows: MAX_GRID_SIDE };

    /// Pixels of the resized image.
    pub fn width(self) -> usize {
        self.cols * CELL_PIXELS
    }

    pub fn height(self) -> usize {
        self.rows * CELL_PIXELS
    }

    /// Patches a row of the image has, and patch rows.
    pub fn patch_cols(self) -> usize {
        self.cols * SPATIAL_MERGE
    }

    pub fn patch_rows(self) -> usize {
        self.rows * SPATIAL_MERGE
    }

    /// Patches the encoder runs.
    pub fn patches(self) -> usize {
        self.patch_cols() * self.patch_rows()
    }

    /// Rows the encoder outputs, one per `[IMG]` token.
    pub fn embeddings(self) -> usize {
        self.cols * self.rows
    }

    /// Prompt tokens: `[IMG_BREAK]` ends each row but the last, which
    /// `[IMG_END]` ends.
    pub fn tokens(self) -> usize {
        (self.cols + 1) * self.rows
    }
}

/// A PNG, JPEG or WebP in display orientation (`DecodeImage`). A PNG with
/// transparency is composited over white, as mistral-common and vLLM do.
pub fn decode_image(bytes: &[u8]) -> Result<Image, String> {
    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
    let decoded = image::decode_image(bytes).map_err(|e| e.to_string())?;
    // Only a PNG keeps its alpha through the RGBA decode (tRNS included).
    if !bytes.starts_with(PNG) {
        return Ok(decoded);
    }
    let rgba = image::decode_image_rgba(bytes).map_err(|e| e.to_string())?;
    if rgba.rgba.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == u8::MAX) {
        return Ok(decoded);
    }
    let pixels = composite_on_white(&rgba.rgba);
    Image::new(rgba.width, rgba.height, pixels).map_err(|e| e.to_string())
}

/// RGB8 of unpremultiplied RGBA8 over white, in Pillow's arithmetic
/// (`CompositeOnWhite`).
pub fn composite_on_white(rgba: &[u8]) -> Vec<u8> {
    let over_white = |pixel: &[u8; 4]| {
        let alpha = u32::from(pixel[3]);
        // Pillow's BLEND: DIV255(255 (255 - a) + c a).
        [pixel[0], pixel[1], pixel[2]].map(|c| {
            let t = 255 * (255 - alpha) + u32::from(c) * alpha + 128;
            (((t >> 8) + t) >> 8) as u8
        })
    };
    rgba.as_chunks::<4>().0.iter().flat_map(over_white).collect()
}

/// The grid that covers a `width` x `height` image scaled to fit
/// [`MAX_IMAGE_SIZE`] (`PlanGrid`), its sides rounded half to even as
/// Python's `round` does.
pub fn plan_grid(width: usize, height: usize) -> ImageGrid {
    let max = MAX_IMAGE_SIZE as f64;
    let ratio = (height as f64 / max).max(width as f64 / max);
    let cells = |side: usize| {
        let side = match ratio > 1.0 {
            // An extreme aspect ratio would round the shorter side to 0.
            true => ((side as f64 / ratio).round_ties_even() as usize).max(1),
            false => side,
        };
        side.div_ceil(CELL_PIXELS)
    };
    ImageGrid { cols: cells(width), rows: cells(height) }
}

/// A source index and its weight in an output (OpenCV's `DecimateAlpha`).
#[derive(Clone, Copy)]
struct AreaTerm {
    source: usize,
    weight: f32,
}

/// The terms of each output index of one axis, in order
/// (`computeResizeAreaTab`).
fn area_table(src: usize, dst: usize, scale: f64) -> Vec<Vec<AreaTerm>> {
    let term = |source, weight: f64| AreaTerm { source, weight: weight as f32 };
    let last = src - 1;
    (0..dst)
        .map(|d| {
            let begin = d as f64 * scale;
            let end = begin + scale;
            let cell = scale.min(src as f64 - begin);
            let s2 = (end.floor() as usize).min(last);
            let s1 = (begin.ceil() as usize).min(s2);
            let mut terms = Vec::new();
            let before = s1 as f64 - begin;
            if before > 1e-3 {
                terms.push(term(s1 - 1, before / cell));
            }
            terms.extend((s1..s2).map(|s| term(s, 1.0 / cell)));
            let after = end - s2 as f64;
            if after > 1e-3 {
                terms.push(term(s2, after.min(1.0).min(cell) / cell));
            }
            terms
        })
        .collect()
}

/// The size of a packed image and of what it is resized to.
#[derive(Clone, Copy)]
struct Sizes {
    src: (usize, usize),
    dst: (usize, usize),
    channels: usize,
}

/// Both scales whole (`resizeAreaFast_`): each output is the mean of its
/// block, summed four terms at a time as OpenCV's unrolled loop does.
fn area_fast(src: &[f32], sizes: Sizes, (sx, sy): (usize, usize)) -> Vec<f32> {
    let Sizes { src: (sw, _), dst: (dw, dh), channels } = sizes;
    let scale = 1.0 / (sx * sy) as f32;
    let offsets: Vec<usize> =
        (0..sy).flat_map(|y| (0..sx).map(move |x| (y * sw + x) * channels)).collect();
    let (fours, rest) = offsets.as_chunks::<4>();
    let mut out = Vec::with_capacity(dw * dh * channels);
    for dy in 0..dh {
        for dx in 0..dw {
            let base = (dy * sy * sw + dx * sx) * channels;
            for c in 0..channels {
                let s = &src[base + c..];
                let mut sum = 0.0;
                for &[i, j, k, l] in fours {
                    sum += s[i] + s[j] + s[k] + s[l];
                }
                for &i in rest {
                    sum += s[i];
                }
                out.push(sum * scale);
            }
        }
    }
    out
}

/// Another downscale (`resizeArea_`): each source row's horizontal sums,
/// weighted into its output rows.
fn area_general(src: &[f32], sizes: Sizes, (scale_x, scale_y): (f64, f64)) -> Vec<f32> {
    let Sizes { src: (sw, sh), dst: (dw, dh), channels } = sizes;
    let columns = area_table(sw, dw, scale_x);
    let rows = area_table(sh, dh, scale_y);
    let mut out = vec![0.0f32; dw * dh * channels];
    let mut buffer = vec![0.0f32; dw * channels];
    for (out, terms) in out.chunks_exact_mut(dw * channels).zip(&rows) {
        for (i, y) in terms.iter().enumerate() {
            let row = &src[y.source * sw * channels..][..sw * channels];
            for (b, terms) in buffer.chunks_exact_mut(channels).zip(&columns) {
                b.fill(0.0);
                for x in terms {
                    let s = &row[x.source * channels..][..channels];
                    for (b, s) in b.iter_mut().zip(s) {
                        *b += s * x.weight;
                    }
                }
            }
            for (sum, b) in out.iter_mut().zip(&buffer) {
                let weighted = y.weight * b;
                *sum = if i == 0 { weighted } else { *sum + weighted };
            }
        }
    }
    out
}

/// The source index of output `d` and the weight of the one after it, in
/// OpenCV's area mode of the two-tap interpolation.
fn area_linear_tap(d: usize, scale: f64, inverse: f64) -> (usize, f32) {
    let source = (d as f64 * scale).floor();
    let fraction = ((d + 1) as f64 - (source + 1.0) * inverse) as f32;
    let fraction = if fraction <= 0.0 { 0.0 } else { fraction - fraction.floor() };
    (source as usize, fraction)
}

/// `INTER_AREA` when either axis grows (`HResizeLinear` over every source
/// row, then `VResizeLinear` of the two rows of each output).
fn area_linear(src: &[f32], sizes: Sizes, scale: (f64, f64), inverse: (f64, f64)) -> Vec<f32> {
    let Sizes { src: (sw, sh), dst: (dw, dh), channels } = sizes;
    // From the first output whose second tap is outside on, outputs copy
    // their source.
    let mut single = false;
    let taps: Vec<(usize, Option<[f32; 2]>)> = (0..dw)
        .map(|d| {
            let (source, fraction) = area_linear_tap(d, scale.0, inverse.0);
            single |= source + 1 >= sw;
            (source.min(sw - 1), (!single).then_some([1.0 - fraction, fraction]))
        })
        .collect();
    let width = dw * channels;
    let mut horizontal = Vec::with_capacity(width * sh);
    for row in src.chunks_exact(sw * channels) {
        for &(source, weights) in &taps {
            let at = source * channels;
            horizontal.extend((at..at + channels).map(|i| match weights {
                Some([a, b]) => row[i] * a + row[i + channels] * b,
                None => row[i],
            }));
        }
    }
    let mut out = Vec::with_capacity(width * dh);
    for d in 0..dh {
        let (source, b) = area_linear_tap(d, scale.1, inverse.1);
        let a = 1.0 - b;
        let row = |r: usize| &horizontal[r.min(sh - 1) * width..][..width];
        out.extend(row(source).iter().zip(row(source + 1)).map(|(x, y)| x * a + y * b));
    }
    out
}

/// `cv2.resize(src, dst, interpolation=cv2.INTER_AREA)` of a packed f32
/// image with `channels` channels, sizes as (width, height) (`ResizeArea`).
pub fn resize_area(
    src: &[f32],
    size: (usize, usize),
    channels: usize,
    target: (usize, usize),
) -> Vec<f32> {
    if size == target {
        return src.to_vec();
    }
    let sizes = Sizes { src: size, dst: target, channels };
    let inverse = (target.0 as f64 / size.0 as f64, target.1 as f64 / size.1 as f64);
    let scale = (1.0 / inverse.0, 1.0 / inverse.1);
    if scale.0 < 1.0 || scale.1 < 1.0 {
        return area_linear(src, sizes, scale, inverse);
    }
    let whole = (scale.0.round(), scale.1.round());
    if (scale.0 - whole.0).abs() < f64::EPSILON && (scale.1 - whole.1).abs() < f64::EPSILON {
        return area_fast(src, sizes, (whole.0 as usize, whole.1 as usize));
    }
    area_general(src, sizes, scale)
}

/// The encoder's input (`Preprocess`): planar `[3][height][width]` samples of
/// the image resized to `grid` and normalized.
pub fn preprocess(image: &Image, grid: ImageGrid) -> Vec<f32> {
    let samples: Vec<f32> = image.pixels.iter().map(|&sample| f32::from(sample)).collect();
    let size = (image.width as usize, image.height as usize);
    let resized = resize_area(&samples, size, RGB, (grid.width(), grid.height()));
    let (pixels, _) = resized.as_chunks::<RGB>();
    let mut out = Vec::with_capacity(resized.len());
    for c in 0..RGB {
        out.extend(pixels.iter().map(|pixel| (pixel[c] / 255.0 - MEAN[c]) / STD[c]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_cover_the_scaled_image() {
        let grid = |w, h| {
            let grid = plan_grid(w, h);
            (grid.cols, grid.rows)
        };
        assert_eq!(grid(1, 1), (1, 1));
        assert_eq!(grid(28, 29), (1, 2));
        assert_eq!(grid(1540, 1540), (55, 55));
        // 4000 x 3000 scales to 1540 x 1155, 3080 x 1541 to 1540 x 770.5,
        // which rounds to the even 770.
        assert_eq!(grid(4000, 3000), (55, 42));
        assert_eq!(grid(3080, 1541), (55, 28));
        assert_eq!(grid(100_000, 3), (55, 1));
        let largest = ImageGrid::MAX;
        assert_eq!(
            (largest.patches(), largest.embeddings(), largest.tokens()),
            (12100, 3025, 3080)
        );
    }

    #[test]
    fn transparent_pixels_show_white() {
        let rgba = [10, 20, 30, 255, 10, 20, 30, 0, 0, 100, 255, 128];
        assert_eq!(composite_on_white(&rgba), [10, 20, 30, 255, 255, 255, 127, 177, 255]);
    }

    #[test]
    fn whole_downscales_take_block_means() {
        let src: Vec<f32> = (0..24).map(|v| v as f32).collect();
        assert_eq!(resize_area(&src, (6, 4), 1, (3, 2)), [3.5, 5.5, 7.5, 15.5, 17.5, 19.5]);
        assert_eq!(resize_area(&src, (6, 4), 1, (6, 4)), src);
    }

    #[test]
    fn other_downscales_weight_by_area() {
        // 3 to 2: each output covers one and a half sources.
        let out = resize_area(&[0.0, 3.0, 9.0], (3, 1), 1, (2, 1));
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        assert!(near(out[0], 1.0) && near(out[1], 7.0), "{out:?}");
    }

    #[test]
    fn growing_axes_interpolate_between_two_sources() {
        // 2 to 4: whole outputs keep their source, the others none between.
        assert_eq!(resize_area(&[1.0, 5.0], (2, 1), 1, (4, 1)), [1.0, 1.0, 5.0, 5.0]);
        // 2 to 3: the middle output is half of each.
        let out = resize_area(&[1.0, 5.0], (2, 1), 1, (3, 1));
        assert_eq!((out[0], out[2]), (1.0, 5.0));
        assert!((out[1] - 3.0).abs() < 1e-5, "{out:?}");
    }

    #[test]
    fn samples_are_normalized_into_planes() {
        let image = Image::new(28, 28, [255, 0, 51].repeat(28 * 28)).unwrap();
        let out = preprocess(&image, plan_grid(28, 28));
        assert_eq!(out.len(), 3 * 28 * 28);
        assert_eq!(out[0], (1.0 - MEAN[0]) / STD[0]);
        assert_eq!(out[28 * 28], (0.0 - MEAN[1]) / STD[1]);
        assert_eq!(out[2 * 28 * 28 + 5], (51.0f32 / 255.0 - MEAN[2]) / STD[2]);
    }
}
