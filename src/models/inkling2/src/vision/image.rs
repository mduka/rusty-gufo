//! CPU-side image handling for the vision encoder (`vision_image.{hpp,cpp}`):
//! grid planning, the (rare) over-limit downscale and the low-detail
//! shrink. Padding and normalisation run on the GPU (`vision_patchify`).
//! The grid and limit rules follow llama.cpp `tools/mtmd/mtmd-image.cpp`
//! (`e412c6f`).
//!
//! The arithmetic is the C++'s, operation for operation in `f32` (the C++
//! compiles for baseline x86-64, which has no fused multiply-add), with
//! `std::min`/`std::max`'s comparisons and C++ rounding, so the resized
//! pixels are the C++ build's.

use gufo_core::image::Image;

/// Patch side (`kPatch`).
pub const PATCH: usize = 20;
/// Patches merged per token side (`kMerge`).
pub const MERGE: usize = 2;
/// Image sides are padded to a multiple of this (`kAlign`).
pub const ALIGN: usize = PATCH * MERGE;
/// Image tokens per image (`kMaxTokens`).
pub const MAX_TOKENS: usize = 4096;
/// Padded pixels above which an image is first scaled (`kMaxPixels`,
/// 4096 * 1600).
pub const MAX_PIXELS: i64 = (MAX_TOKENS * ALIGN * ALIGN) as i64;

/// The padded grid of an image (`ImagePlan`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImagePlan {
    /// After the optional downscale (the input's size when not too large).
    pub src_w: usize,
    pub src_h: usize,
    /// Multiples of 40.
    pub pad_w: usize,
    pub pad_h: usize,
    /// Patches (pad / 20).
    pub grid_w: usize,
    pub grid_h: usize,
    /// Image tokens (pad / 40), raster order.
    pub tok_w: usize,
    pub tok_h: usize,
    pub n_tokens: usize,
    pub downscaled: bool,
}

fn align_up(v: usize) -> usize {
    v.div_ceil(ALIGN) * ALIGN
}

/// `std::max(a, b)` of floats: `a < b ? b : a`.
fn max_f(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `std::min(a, b)` of floats: `b < a ? b : a`.
fn min_f(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// Plans the padded grid of an image of `w` x `h` (`PlanImage`). Images
/// whose padded area exceeds 4096 * 1600 pixels are first scaled (aspect
/// preserved, sides multiples of 40). `w` and `h` are at least 1.
pub fn plan_image(w: usize, h: usize) -> ImagePlan {
    let mut p = ImagePlan { src_w: w, src_h: h, ..ImagePlan::default() };
    if align_up(w) as i64 * align_up(h) as i64 > MAX_PIXELS {
        // mtmd img_tool::calc_size_preserved_ratio with align 40, max_pixels,
        // no min.
        let align = ALIGN as f32;
        let round_f = |x: f32| (x / align).round() as i64 * ALIGN as i64;
        let floor_f = |x: f32| (x / align).floor() as i64 * ALIGN as i64;
        let mut wb = round_f(w as f32).max(ALIGN as i64);
        let mut hb = round_f(h as f32).max(ALIGN as i64);
        if hb * wb > MAX_PIXELS {
            let beta = (h as f32 * w as f32 / MAX_PIXELS as f32).sqrt();
            hb = floor_f(h as f32 / beta).max(ALIGN as i64);
            wb = floor_f(w as f32 / beta).max(ALIGN as i64);
        }
        p.src_w = wb as usize;
        p.src_h = hb as usize;
        p.downscaled = true;
    }
    p.pad_w = align_up(p.src_w);
    p.pad_h = align_up(p.src_h);
    p.grid_w = p.pad_w / PATCH;
    p.grid_h = p.pad_h / PATCH;
    p.tok_w = p.pad_w / ALIGN;
    p.tok_h = p.pad_h / ALIGN;
    p.n_tokens = p.tok_w * p.tok_h;
    p
}

/// Image tokens of an image of `w` x `h` (`VisionEncoder::CountTokens`).
pub fn count_tokens(w: usize, h: usize) -> usize {
    plan_image(w, h).n_tokens
}

/// One output pixel's taps of the separable triangle filter (`Taps`).
struct Taps {
    first: Vec<usize>,
    count: Vec<usize>,
    w: Vec<f32>,
    maxn: usize,
}

/// `MakeTaps`: the taps of `dst` outputs over `src` inputs.
fn make_taps(src: usize, dst: usize) -> Taps {
    let scale = src as f32 / dst as f32;
    let support = max_f(1.0, scale);
    let maxn = (support * 2.0).ceil() as usize + 1;
    let mut t = Taps { first: vec![0; dst], count: vec![0; dst], w: vec![0.0; dst * maxn], maxn };
    for i in 0..dst {
        let c = (i as f32 + 0.5) * scale;
        let mut lo = ((c - support + 0.5).floor() as i64).max(0) as usize;
        let mut hi = ((c + support + 0.5).floor() as i64).min(src as i64).max(0) as usize;
        let mut sum = 0.0f32;
        for j in lo..hi {
            let wv = max_f(0.0, 1.0 - ((j as f32 + 0.5 - c) / support).abs());
            t.w[i * maxn + (j - lo)] = wv;
            sum += wv;
        }
        if sum <= 0.0 {
            lo = (src - 1).min(c as usize);
            hi = lo + 1;
            t.w[i * maxn] = 1.0;
            sum = 1.0;
        }
        for j in lo..hi {
            t.w[i * maxn + (j - lo)] /= sum;
        }
        t.first[i] = lo;
        t.count[i] = hi - lo;
    }
    t
}

/// Separable triangle-filter resize of `img` to `dw` x `dh` (box-like when
/// shrinking; `Resize`).
fn resize(img: &Image, dw: usize, dh: usize) -> Image {
    let (iw, ih) = (img.width as usize, img.height as usize);
    let tx = make_taps(iw, dw);
    let ty = make_taps(ih, dh);
    let mut tmp = vec![0.0f32; dw * ih * 3];
    for y in 0..ih {
        for x in 0..dw {
            for c in 0..3 {
                let mut a = 0.0f32;
                for k in 0..tx.count[x] {
                    a += tx.w[x * tx.maxn + k]
                        * f32::from(img.pixels[(y * iw + tx.first[x] + k) * 3 + c]);
                }
                tmp[(y * dw + x) * 3 + c] = a;
            }
        }
    }
    let mut pixels = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        for x in 0..dw {
            for c in 0..3 {
                let mut a = 0.0f32;
                for k in 0..ty.count[y] {
                    a += ty.w[y * ty.maxn + k] * tmp[((ty.first[y] + k) * dw + x) * 3 + c];
                }
                pixels[(y * dw + x) * 3 + c] = min_f(255.0, max_f(0.0, a.round())) as u8;
            }
        }
    }
    Image { width: dw as u32, height: dh as u32, pixels }
}

/// The image the encoder takes for `plan` (`ApplyPlan`): `None` when no
/// downscale is needed (use `img` itself), else `img` resized to the plan's
/// size (separable triangle filter; not bit-identical to mtmd's bicubic,
/// which only matters for images larger than about 2560 x 2560).
pub fn apply_plan(img: &Image, plan: &ImagePlan) -> Option<Image> {
    plan.downscaled.then(|| resize(img, plan.src_w, plan.src_h))
}

/// Scales `img` down (aspect kept, triangle filter) so its longer side is at
/// most `max_side`; never enlarges (`ShrinkToFit`). Returns whether it
/// changed the image. Used for `detail: low` (512 pixels).
pub fn shrink_to_fit(img: &mut Image, max_side: usize) -> bool {
    let (w, h) = (img.width as usize, img.height as usize);
    let longest = w.max(h);
    if max_side < 1 || longest <= max_side {
        return false;
    }
    let k = max_side as f32 / longest as f32;
    let dw = ((w as f32 * k).round() as usize).max(1);
    let dh = ((h as f32 * k).round() as usize).max(1);
    *img = resize(img, dw, dh);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: usize, h: usize, f: impl Fn(usize, usize, usize) -> u8) -> Image {
        let mut pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    pixels.push(f(x, y, c));
                }
            }
        }
        Image { width: w as u32, height: h as u32, pixels }
    }

    #[test]
    fn small_images_pad_to_whole_tokens() {
        // The repository's 40 x 28 WebP fixtures: one token.
        let p = plan_image(40, 28);
        assert_eq!((p.pad_w, p.pad_h, p.grid_w, p.grid_h), (40, 40, 2, 2));
        assert_eq!((p.tok_w, p.tok_h, p.n_tokens, p.downscaled), (1, 1, 1, false));
        assert_eq!((p.src_w, p.src_h), (40, 28));
        let p = plan_image(1, 1);
        assert_eq!((p.grid_w, p.grid_h, p.n_tokens), (2, 2, 1));
        let p = plan_image(640, 480);
        assert_eq!((p.grid_w, p.grid_h, p.tok_w, p.tok_h, p.n_tokens), (32, 24, 16, 12, 192));
        let p = plan_image(641, 481);
        assert_eq!((p.pad_w, p.pad_h, p.n_tokens), (680, 520, 17 * 13));
        assert_eq!(count_tokens(1280, 960), 32 * 24);
    }

    #[test]
    fn the_limit_holds_4096_tokens() {
        // 2560 x 2560 pads to exactly 4096 tokens and stays.
        let p = plan_image(2560, 2560);
        assert_eq!((p.n_tokens, p.downscaled), (4096, false));
        // 2600 x 2600 rounds to 2600 x 2600 > 6553600, then scales by
        // beta = sqrt(2600 * 2600 / 6553600) to 2560 x 2560.
        let p = plan_image(2600, 2600);
        assert!(p.downscaled);
        assert_eq!((p.src_w, p.src_h, p.n_tokens), (2560, 2560, 4096));
        // Rounding alone fits: 2581 x 2539 pads to 2600 x 2560 (over the
        // limit) but rounds to 2600 x 2520.
        let p = plan_image(2581, 2539);
        assert!(p.downscaled);
        assert_eq!((p.src_w, p.src_h, p.n_tokens), (2600, 2520, 4095));
        // A strip within the limit keeps its size; a longer one scales by
        // beta = sqrt(300 * 30000 / 6553600) = 75 / 64.
        assert!(!plan_image(20000, 300).downscaled);
        let p = plan_image(30000, 300);
        assert!(p.downscaled);
        assert_eq!((p.src_w, p.src_h, p.n_tokens), (25600, 240, 3840));
        for (w, h) in [(5000, 5000), (4000, 3000), (100_000, 41), (3000, 2200)] {
            let p = plan_image(w, h);
            assert!(p.n_tokens <= MAX_TOKENS, "{w} x {h}: {p:?}");
            assert_eq!(p.pad_w, p.src_w);
            assert_eq!(p.pad_h, p.src_h);
        }
    }

    #[test]
    fn shrinking_keeps_the_aspect_and_never_enlarges() {
        let mut img = image(1024, 600, |x, y, c| ((x + y * 3 + c * 7) % 256) as u8);
        assert!(shrink_to_fit(&mut img, 512));
        assert_eq!((img.width, img.height), (512, 300));
        assert_eq!(img.pixels.len(), 512 * 300 * 3);
        assert!(!shrink_to_fit(&mut img, 512));
        assert!(!shrink_to_fit(&mut img, 0));
        let mut small = image(30, 20, |_, _, _| 9);
        assert!(!shrink_to_fit(&mut small, 512));
        // 1000 x 3 -> 512 x round(1.536) = 2.
        let mut strip = image(1000, 3, |_, _, _| 1);
        assert!(shrink_to_fit(&mut strip, 512));
        assert_eq!((strip.width, strip.height), (512, 2));
        // 1 x 2000 -> 1 x 512 (a side never drops to zero).
        let mut thin = image(1, 2000, |_, _, _| 1);
        assert!(shrink_to_fit(&mut thin, 512));
        assert_eq!((thin.width, thin.height), (1, 512));
    }

    #[test]
    fn the_filter_averages_and_keeps_flat_colours() {
        // Halving: a triangle of support 2, so columns 0, 1, 2 weigh 3/7,
        // 3/7, 1/7 for the first output and 1, 2, 3 weigh 1/7, 3/7, 3/7 for
        // the second; the two rows average.
        let img = image(4, 2, |x, y, c| [10u8, 21, 30, 41][x] + (y * 100) as u8 + c as u8);
        let half = resize(&img, 2, 1);
        assert_eq!(half.pixels, vec![68, 69, 70, 83, 84, 85]);
        // The same size is the identity.
        let any = image(13, 9, |x, y, c| ((x * 31 + y * 17 + c * 5) % 256) as u8);
        assert_eq!(resize(&any, 13, 9), any);
        let flat = image(37, 23, |_, _, c| [200u8, 3, 77][c]);
        for (w, h) in [(10, 7), (36, 22), (1, 1), (37, 23)] {
            let out = resize(&flat, w, h);
            assert!(out.pixels.chunks(3).all(|p| p == [200, 3, 77]), "{w} x {h}");
        }
        let plan = plan_image(2600, 2600);
        let big = image(2600, 2600, |x, y, c| ((x * 3 + y * 5 + c) % 251) as u8);
        let applied = apply_plan(&big, &plan).expect("a downscale");
        assert_eq!((applied.width, applied.height), (2560, 2560));
        assert!(apply_plan(&flat, &plan_image(37, 23)).is_none());
    }

    #[test]
    fn taps_cover_the_source_and_sum_to_one() {
        for (src, dst) in [(2600, 2560), (1024, 512), (3, 2), (7, 1), (5, 9)] {
            let t = make_taps(src, dst);
            for i in 0..dst {
                assert!(t.count[i] >= 1 && t.count[i] <= t.maxn);
                assert!(t.first[i] + t.count[i] <= src);
                let sum: f32 = t.w[i * t.maxn..i * t.maxn + t.count[i]].iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "{src} -> {dst} at {i}: {sum}");
            }
        }
    }
}
