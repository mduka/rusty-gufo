//! JPEG decoding at the image caller (Gufo 0.36.0's
//! `tests/core/jpeg_decode_test.cpp`, without its libjpeg-turbo reference):
//! the pixels of a baseline image written here, the EXIF orientations,
//! framing errors and truncations, the listed deviations (arithmetic
//! coding, lossless frames) and the messages of the C++ caller. The images
//! hold DC coefficients only, so every 8x8 block decodes to one exact level:
//! cargo test --profile gpu-test -p gufo-core --test jpeg_decode

#![allow(clippy::unwrap_used)]

use gufo_core::image::decode_image;
use gufo_core::text::ErrorKind;

fn segment(out: &mut Vec<u8>, marker: u8, data: &[u8]) {
    out.extend_from_slice(&[0xff, marker]);
    out.extend_from_slice(&((data.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(data);
}

/// Appends `value` in `bits` bits, most significant first.
fn put(bits: &mut Vec<bool>, value: u32, count: u32) {
    for bit in (0..count).rev() {
        bits.push((value >> bit) & 1 != 0);
    }
}

/// A baseline grayscale JPEG of `levels.len()` 8x8 blocks in one row, each
/// a flat block of its level (any of 0 to 255), with `app` segments after
/// SOI and `frame` as the SOF marker.
fn jpeg_with(levels: &[u8], app: &[u8], frame: u8) -> Vec<u8> {
    let mut out = vec![0xff, 0xd8];
    out.extend_from_slice(app);
    // A quantizer of 8 for every coefficient: a DC coefficient d decodes to
    // the level 128 + d.
    let mut dqt = vec![0x00];
    dqt.extend_from_slice(&[8; 64]);
    segment(&mut out, 0xdb, &dqt);
    let width = 8 * levels.len() as u16;
    let mut sof = vec![8];
    sof.extend_from_slice(&8u16.to_be_bytes());
    sof.extend_from_slice(&width.to_be_bytes());
    sof.extend_from_slice(&[1, 1, 0x11, 0]);
    segment(&mut out, frame, &sof);
    // DC categories 0 to 8 under codes of four bits; an AC table with EOB.
    let mut dc = vec![0x00];
    let mut counts = [0u8; 16];
    counts[3] = 9;
    dc.extend_from_slice(&counts);
    dc.extend(0..9u8);
    segment(&mut out, 0xc4, &dc);
    let mut ac = vec![0x10];
    let mut counts = [0u8; 16];
    counts[0] = 1;
    ac.extend_from_slice(&counts);
    ac.push(0x00);
    segment(&mut out, 0xc4, &ac);
    segment(&mut out, 0xda, &[1, 1, 0x00, 0, 63, 0]);
    let mut bits = Vec::new();
    let mut previous = 0i32;
    for &level in levels {
        let difference = i32::from(level) - 128 - previous;
        previous = i32::from(level) - 128;
        let category = 32 - difference.unsigned_abs().leading_zeros();
        put(&mut bits, category, 4);
        let extra = if difference < 0 {
            difference + (1 << category) - 1
        } else {
            difference
        };
        put(&mut bits, extra as u32, category);
        // EOB.
        put(&mut bits, 0, 1);
    }
    while bits.len() % 8 != 0 {
        bits.push(true);
    }
    for byte in bits.chunks(8) {
        let byte = byte
            .iter()
            .fold(0u8, |value, &bit| value << 1 | u8::from(bit));
        out.push(byte);
        if byte == 0xff {
            out.push(0x00);
        }
    }
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

fn jpeg(levels: &[u8]) -> Vec<u8> {
    jpeg_with(levels, &[], 0xc0)
}

/// An APP1 Exif segment whose IFD0 holds `orientation`.
fn exif(orientation: u16, big_endian: bool) -> Vec<u8> {
    let word = |value: u16| {
        if big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        }
    };
    let long = |value: u32| {
        if big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        }
    };
    let mut data = b"Exif\0\0".to_vec();
    data.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    data.extend_from_slice(&word(42));
    data.extend_from_slice(&long(8));
    data.extend_from_slice(&word(1));
    data.extend_from_slice(&word(0x112));
    data.extend_from_slice(&word(3));
    data.extend_from_slice(&long(1));
    data.extend_from_slice(&word(orientation));
    data.extend_from_slice(&[0, 0]);
    data.extend_from_slice(&long(0));
    let mut out = Vec::new();
    segment(&mut out, 0xe1, &data);
    out
}

/// The expected RGB8 of a row of flat blocks.
fn pixels(levels: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..8 {
        for &level in levels {
            out.extend(std::iter::repeat_n(level, 8 * 3));
        }
    }
    out
}

fn rejected(bytes: &[u8]) -> (ErrorKind, String) {
    let error = decode_image(bytes).unwrap_err();
    (error.kind(), error.message().to_string())
}

const INVALID: (ErrorKind, &str) = (ErrorKind::InvalidArgument, "invalid JPEG image");

#[test]
fn baseline_gray_decodes_to_exact_levels() {
    for levels in [&[128][..], &[138, 118], &[0, 255, 1, 254, 77]] {
        let image = decode_image(&jpeg(levels)).unwrap();
        assert_eq!(
            (image.width, image.height),
            (8 * levels.len() as u32, 8),
            "{levels:?}"
        );
        assert_eq!(image.pixels, pixels(levels), "{levels:?}");
    }
}

#[test]
fn exif_orientations_apply() {
    // Two blocks side by side: left 10, right 250. Each orientation puts
    // the left block where the EXIF transform sends it.
    let levels = [10u8, 250];
    let block = |image: &gufo_core::image::Image, x: u32, y: u32| {
        image.pixels[3 * (y * image.width + x) as usize]
    };
    for big_endian in [false, true] {
        for orientation in 1..=8u16 {
            let bytes = jpeg_with(&levels, &exif(orientation, big_endian), 0xc0);
            let image = decode_image(&bytes).unwrap();
            let transposed = orientation >= 5;
            assert_eq!(
                (image.width, image.height),
                if transposed { (8, 16) } else { (16, 8) },
                "orientation {orientation}"
            );
            // Where the left block lands: first or second half of the long
            // side.
            let left_first = match orientation {
                1 | 3 => orientation == 1,
                2 | 4 => orientation == 4,
                5 | 6 => true,
                _ => false,
            };
            let (first, second) = if transposed {
                (block(&image, 0, 0), block(&image, 0, 15))
            } else {
                (block(&image, 0, 0), block(&image, 15, 0))
            };
            let expected = if left_first { (10, 250) } else { (250, 10) };
            assert_eq!((first, second), expected, "orientation {orientation}");
        }
    }
    // An orientation outside 1 to 8 and a malformed Exif segment keep the
    // image as it is.
    for app in [exif(9, true), {
        let mut short = Vec::new();
        segment(&mut short, 0xe1, b"Exif\0\0MM\0\x2a\0\0\0\x08\0");
        short
    }] {
        let image = decode_image(&jpeg_with(&levels, &app, 0xc0)).unwrap();
        assert_eq!((image.width, image.height), (16, 8));
        assert_eq!(image.pixels, pixels(&levels));
    }
}

#[test]
fn framing_errors_and_truncations_are_rejected() {
    let bytes = jpeg(&[138, 118]);
    // Every cut before EOI is rejected: libjpeg-turbo warned about a
    // missing end, which the C++ caller treated as an error.
    for len in 2..bytes.len() {
        let (kind, message) = rejected(&bytes[..len]);
        assert_eq!((kind, message.as_str()), INVALID, "{len} bytes");
    }
    // A byte between segments where a marker belongs.
    let mut stray = bytes.clone();
    stray.insert(2, 0x00);
    let (kind, message) = rejected(&stray);
    assert_eq!((kind, message.as_str()), INVALID);
    // SOI alone, or SOI and EOI, is no image.
    for bytes in [&[0xff, 0xd8][..], &[0xff, 0xd8, 0xff, 0xd9]] {
        let (kind, message) = rejected(bytes);
        assert_eq!((kind, message.as_str()), INVALID);
    }
}

#[test]
fn arithmetic_coding_and_lossless_frames_are_rejected() {
    // SOF9 and SOF10 (arithmetic coding) and SOF3 (lossless) are the
    // deviations from libjpeg-turbo that Gufo lists: rejected with 400.
    for frame in [0xc9, 0xca, 0xc3] {
        let (kind, message) = rejected(&jpeg_with(&[128], &[], frame));
        assert_eq!((kind, message.as_str()), INVALID, "SOF {frame:#x}");
    }
}

#[test]
fn dimensions_are_checked_before_decoding() {
    // 8192 x 8192 fits the frame limit of 65,535 but exceeds 32 megapixels:
    // the caller refuses it before it allocates the pixels.
    let mut bytes = jpeg(&[128]);
    let sof = bytes
        .windows(2)
        .position(|pair| pair == [0xff, 0xc0])
        .unwrap();
    // Height and width follow the length and the precision.
    bytes[sof + 5..sof + 7].copy_from_slice(&8192u16.to_be_bytes());
    bytes[sof + 7..sof + 9].copy_from_slice(&8192u16.to_be_bytes());
    let error = decode_image(&bytes).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(
        error.message(),
        "image dimensions exceed the decoded pixel limit"
    );
}
