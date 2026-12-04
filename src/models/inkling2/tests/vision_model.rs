//! The vision encoder on the released projector against the C++ build:
//!
//! - `encoder_rows_match_the_cpp_build`: every dump of
//!   `tests/reference/vision_dump.cpp` (`I2VD` v1, see [`Dump`]) in the
//!   directory `GUFO_INKLING2_VISION`: the Rust preprocessing must give the
//!   dumped pixels (the image file decoded, or vision_bench's synthetic
//!   image, then the low-detail shrink when the dump says so), and the
//!   encoder's rows of those pixels must equal the C++ rows bit for bit
//!   (the encoder downscales over-limit images itself, as C++ `Encode`).
//! - Without a C++ fixture: encodes are deterministic and survive a
//!   workspace release, the row grid follows the plan, and the prompt path
//!   (`Vision::decode_images`, `input_rows`) hands each prefill chunk the
//!   rows of its placeholders, encoding an image once.
//!
//! `cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models
//! --test vision_model`, with `GUFO_INKLING2_MMPROJ` naming
//! `mmproj-BF16.gguf`. A missing projector, device or fixture fails: none
//! of them is a pass.

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use gufo_core::image::{Image, decode_image};
use gufo_core::text::{ChatMessage, ChatRequest, ImageDetail, ImagePart};
use gufo_hip::Stream;
use gufo_inkling2::vision::encoder::VisionEncoder;
use gufo_inkling2::vision::image::{plan_image, shrink_to_fit};
use gufo_inkling2::vision::prompt::{
    LOW_DETAIL_MAX_SIDE, ROW_DIM, Vision, image_counts, place_images,
};
use gufo_inkling2::vision::{ImageRows, PromptImage};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// The projector of `GUFO_INKLING2_MMPROJ`, loaded once per test binary.
fn vision() -> &'static Vision {
    static VISION: OnceLock<Vision> = OnceLock::new();
    VISION.get_or_init(|| {
        let path = std::env::var_os("GUFO_INKLING2_MMPROJ")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .expect(
                "GUFO_INKLING2_MMPROJ must name Inkling 2 Mini's mmproj-BF16.gguf: the gpu,models \
                 features run the vision encoder on it",
            );
        let start = Instant::now();
        let vision = Vision::load(&path)
            .unwrap_or_else(|e| panic!("inkling2: mmproj {}: {e}", path.display()));
        eprintln!(
            "loaded the projector ({:.0} MiB) in {:.2} s",
            vision.encoder().weight_bytes() as f64 / f64::from(1u32 << 20),
            start.elapsed().as_secs_f64()
        );
        vision
    })
}

fn encoder() -> &'static VisionEncoder {
    vision().encoder()
}

/// One test at a time: they share the encoder and its workspace.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// vision_bench.cpp's `MakeImage`.
fn synthetic(w: usize, h: usize) -> Image {
    let mut rgb = vec![0u8; w * h * 3];
    let mut s: u32 = 0x9e37_79b9 ^ (w as u32).wrapping_mul(131).wrapping_add(h as u32);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let smooth = ((x * (c + 1) + y * (3 - c)) >> 2) & 255;
                rgb[(y * w + x) * 3 + c] = ((smooth * 3 + (s >> 24) as usize) >> 2) as u8;
            }
        }
    }
    Image { width: w as u32, height: h as u32, pixels: rgb }
}

/// The rows on the host.
fn host_rows(rows: &ImageRows) -> Vec<f32> {
    let stream = Stream::new().expect("stream");
    let mut host = vec![0f32; rows.rows.len()];
    stream.download(rows.rows.view(), &mut host).expect("download");
    host
}

/// One `I2VD` dump of `vision_dump.cpp`.
struct Dump {
    source: String,
    low: bool,
    pixels: Image,
    n_tokens: usize,
    tok_w: usize,
    tok_h: usize,
    dim: usize,
    rows: Vec<f32>,
}

/// A cursor over a dump's bytes.
struct Reader<'a> {
    path: &'a Path,
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = self
            .b
            .get(self.at..self.at + n)
            .unwrap_or_else(|| panic!("{}: truncated", self.path.display()));
        self.at += n;
        s
    }

    fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }
}

impl Dump {
    fn read(path: &Path) -> Self {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut r = Reader { path, b: &b, at: 0 };
        assert_eq!(r.take(4), b"I2VD", "{}: not an I2VD dump", path.display());
        assert_eq!(r.u32(), 1, "{}: I2VD version", path.display());
        let n = r.u32();
        let source = String::from_utf8(r.take(n).to_vec()).expect("source");
        let low = r.u32() != 0;
        let (w, h) = (r.u32(), r.u32());
        let (n_tokens, tok_w, tok_h, dim) = (r.u32(), r.u32(), r.u32(), r.u32());
        let pixels = r.take(w * h * 3).to_vec();
        let rows = r
            .take(n_tokens * dim * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(r.at, b.len(), "{}: trailing bytes", path.display());
        Self {
            source,
            low,
            pixels: Image { width: w as u32, height: h as u32, pixels },
            n_tokens,
            tok_w,
            tok_h,
            dim,
            rows,
        }
    }

    /// The pixels the Rust preprocessing makes of the dump's source.
    fn reproduce(&self) -> Image {
        let mut image = if let Some(file) = self.source.strip_prefix("image:") {
            let mut path = PathBuf::from(file);
            if path.is_relative() {
                path = repo_root().join(path);
            }
            let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            decode_image(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        } else if let Some(size) = self.source.strip_prefix("synthetic:") {
            let (w, h) = size.split_once('x').expect("WxH");
            synthetic(w.parse().expect("width"), h.parse().expect("height"))
        } else {
            panic!("unknown dump source {}", self.source);
        };
        if self.low {
            shrink_to_fit(&mut image, LOW_DETAIL_MAX_SIDE);
        }
        image
    }
}

/// The `*.i2vd` dumps of `GUFO_INKLING2_VISION`.
fn dumps() -> Vec<PathBuf> {
    let dir = std::env::var_os("GUFO_INKLING2_VISION").map(PathBuf::from).expect(
        "GUFO_INKLING2_VISION must name a directory of vision_dump.cpp's *.i2vd dumps \
         (tests/reference/vision_dump.cpp)",
    );
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "i2vd"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "{}: no *.i2vd dumps", dir.display());
    paths
}

#[test]
fn encoder_rows_match_the_cpp_build() {
    let _serial = serial();
    let mut failures = Vec::new();
    for path in dumps() {
        let dump = Dump::read(&path);
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let mine = dump.reproduce();
        if (mine.width, mine.height) != (dump.pixels.width, dump.pixels.height)
            || mine.pixels != dump.pixels.pixels
        {
            let differing =
                mine.pixels.iter().zip(&dump.pixels.pixels).filter(|(a, b)| a != b).count();
            failures.push(format!(
                "{name} ({}): pixels {}x{} vs C++ {}x{}, {differing} values differ",
                dump.source, mine.width, mine.height, dump.pixels.width, dump.pixels.height
            ));
            continue;
        }
        let start = Instant::now();
        let rows = encoder().encode(&dump.pixels).expect("encode");
        let elapsed = start.elapsed();
        let plan = plan_image(dump.pixels.width as usize, dump.pixels.height as usize);
        assert_eq!(
            (rows.count, rows.tok_w, rows.tok_h, rows.dim),
            (dump.n_tokens, dump.tok_w, dump.tok_h, dump.dim),
            "{name}: grid"
        );
        assert_eq!(rows.count, plan.n_tokens, "{name}: plan");
        let host = host_rows(&rows);
        let mut differ = 0usize;
        let mut first = None;
        let mut worst = 0f32;
        for (i, (a, b)) in host.iter().zip(&dump.rows).enumerate() {
            if a.to_bits() != b.to_bits() {
                differ += 1;
                first.get_or_insert(i);
                worst = worst.max((a - b).abs());
            }
        }
        eprintln!(
            "{name} ({}{}): {} tokens in {:.1} ms, {differ} of {} values differ",
            dump.source,
            if dump.low { ", low" } else { "" },
            rows.count,
            elapsed.as_secs_f64() * 1e3,
            host.len()
        );
        if let Some(i) = first {
            failures.push(format!(
                "{name}: {differ} values differ, first at row {} column {} ({} vs C++ {}), \
                 largest difference {worst}",
                i / dump.dim,
                i % dump.dim,
                host[i],
                dump.rows[i]
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn encodes_are_deterministic_and_follow_the_plan() {
    let _serial = serial();
    let e = encoder();
    for (w, h) in [(1, 1), (40, 28), (641, 481), (2600, 2600)] {
        let image = synthetic(w, h);
        let plan = plan_image(w, h);
        let first = e.encode(&image).expect("encode");
        assert_eq!(
            (first.count, first.tok_w, first.tok_h),
            (plan.n_tokens, plan.tok_w, plan.tok_h)
        );
        assert_eq!((first.dim, first.rows.len()), (ROW_DIM, plan.n_tokens * ROW_DIM));
        let rows = host_rows(&first);
        assert!(rows.iter().all(|v| v.is_finite()), "{w}x{h}: non-finite rows");
        // A grown workspace, then a fresh one, give the same rows.
        e.encode(&synthetic(1280, 960)).expect("encode");
        assert_eq!(host_rows(&e.encode(&image).expect("encode")), rows, "{w}x{h}");
        e.release_workspace();
        assert_eq!(e.workspace_bytes(), 0);
        assert_eq!(host_rows(&e.encode(&image).expect("encode")), rows, "{w}x{h}");
    }
}

#[test]
fn prompt_rows_cover_each_chunk_and_encode_once() {
    let _serial = serial();
    let v = vision();
    let webp = std::fs::read(repo_root().join("src/core/tests/fixtures/webp/lossless.webp"))
        .expect("the WebP fixture");
    let png = {
        let img = synthetic(100, 70);
        let rgba: Vec<u8> = img.pixels.chunks(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        gufo_core::image::encode_png_rgba(100, 70, &rgba).expect("png")
    };
    let part =
        |bytes: &Vec<u8>, detail| ImagePart { offset: 0, bytes: Arc::new(bytes.clone()), detail };
    let mut request = ChatRequest::default();
    request.messages.push(ChatMessage {
        images: vec![part(&webp, ImageDetail::Auto), part(&png, ImageDetail::Low)],
        ..ChatMessage::default()
    });
    let mut images = v.decode_images(&request).expect("decoded");
    // 40 x 28: one token; 100 x 70 (already within 512): 3 x 2.
    assert_eq!(image_counts(&images), vec![1, 6]);
    place_images(&mut images, &[4, 10, 11, 12, 13, 14, 15]).expect("placed");
    // Chunks of 8 tokens: [0, 8) holds image 0 at 4, [8, 16) image 1 at 10..16.
    let first = v.input_rows(&images, 0, 8).expect("rows");
    assert_eq!(first.len(), 1);
    assert_eq!((first[0].first, first[0].count, first[0].rows.len()), (4, 1, ROW_DIM));
    let second = v.input_rows(&images, 8, 5).expect("rows");
    assert_eq!((second.len(), second[0].first, second[0].count), (1, 2, 3));
    let third = v.input_rows(&images, 13, 100).expect("rows");
    assert_eq!((third.len(), third[0].first, third[0].count), (1, 0, 3));
    assert_eq!(third[0].rows.len(), 3 * ROW_DIM);
    assert!(v.input_rows(&images, 5, 5).expect("rows").is_empty());
    // A chunk's rows are the image's rows from the chunk's first
    // placeholder on.
    let all = host_rows(images[1].rows().expect("encoded"));
    let stream = Stream::new().expect("stream");
    let mut tail = vec![0f32; 3 * ROW_DIM];
    stream.download(third[0].rows, &mut tail).expect("download");
    assert_eq!(tail, all[3 * ROW_DIM..]);
    // The same bytes in another request reuse the decode and the rows.
    let again = v.decode_images(&request).expect("decoded");
    assert!(Arc::ptr_eq(&again[0].image, &images[0].image));
    let reused: &PromptImage = &again[1];
    let rows = v.ensure_rows(reused).expect("rows");
    assert!(Arc::ptr_eq(rows, images[1].rows().expect("encoded")));
    // The encoder's rows equal the decoded pixels' encode.
    let direct = encoder().encode(&images[0].image.pixels).expect("encode");
    assert_eq!(host_rows(&direct), host_rows(images[0].rows().expect("encoded")));
}
