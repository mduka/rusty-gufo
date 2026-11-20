//! PNG decoding at the image caller, against expected pixels (Gufo 0.35.0's
//! `tests/core/png_decode_test.cpp`): every color type and bit depth, plain
//! and Adam7-interlaced, with and without tRNS; the framing cases where
//! libpng and the png crate differ by default; and the EXIF orientations.
//! The format grid writes its fixtures here, in stored deflate blocks with
//! filter type 0; the framing cases take their image data from the png
//! crate's encoder:
//! cargo test --profile gpu-test -p gufo-core --test png_decode

#![allow(clippy::unwrap_used)]

use gufo_core::image::decode_image;
use gufo_core::text::ErrorKind;

const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

const GRAY: u8 = 0;
const RGB: u8 = 2;
const PALETTE: u8 = 3;
const GRAY_ALPHA: u8 = 4;
const RGBA: u8 = 6;

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xedb8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

struct Chunk {
    kind: [u8; 4],
    data: Vec<u8>,
    /// A wrong CRC to write instead of the right one.
    crc: Option<u32>,
}

fn make(kind: &[u8; 4], data: &[u8]) -> Chunk {
    Chunk {
        kind: *kind,
        data: data.to_vec(),
        crc: None,
    }
}

fn with_crc(chunk: Chunk, crc: u32) -> Chunk {
    Chunk {
        crc: Some(crc),
        ..chunk
    }
}

fn serialize(chunks: &[Chunk]) -> Vec<u8> {
    let mut out = SIGNATURE.to_vec();
    for chunk in chunks {
        out.extend((chunk.data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend(chunk.kind);
        out.extend(&chunk.data);
        let crc = chunk.crc.unwrap_or_else(|| crc32(&out[start..]));
        out.extend(crc.to_be_bytes());
    }
    out
}

/// The chunks of a well-formed PNG.
fn parse(png: &[u8]) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut offset = SIGNATURE.len();
    while offset + 12 <= png.len() {
        let length = u32::from_be_bytes(png[offset..offset + 4].try_into().unwrap()) as usize;
        let kind = png[offset + 4..offset + 8].try_into().unwrap();
        chunks.push(make(&kind, &png[offset + 8..offset + 8 + length]));
        offset += length + 12;
    }
    chunks
}

fn ihdr(width: u32, height: u32, depth: u8, color: u8, interlace: bool) -> Chunk {
    let mut data = Vec::new();
    data.extend(width.to_be_bytes());
    data.extend(height.to_be_bytes());
    data.extend([depth, color, 0, 0, u8::from(interlace)]);
    make(b"IHDR", &data)
}

/// A zlib stream of stored deflate blocks, so the bytes depend on no
/// compressor.
fn stored_zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65_535).collect()
    };
    for (index, block) in blocks.iter().enumerate() {
        out.push(u8::from(index + 1 == blocks.len()));
        let len = block.len() as u16;
        out.extend(len.to_le_bytes());
        out.extend((!len).to_le_bytes());
        out.extend(*block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    out.extend((b << 16 | a).to_be_bytes());
    out
}

#[derive(Clone, Copy, Debug)]
struct Format {
    color: u8,
    depth: u8,
}

const FORMATS: [Format; 15] = [
    Format {
        color: GRAY,
        depth: 1,
    },
    Format {
        color: GRAY,
        depth: 2,
    },
    Format {
        color: GRAY,
        depth: 4,
    },
    Format {
        color: GRAY,
        depth: 8,
    },
    Format {
        color: GRAY,
        depth: 16,
    },
    Format {
        color: PALETTE,
        depth: 1,
    },
    Format {
        color: PALETTE,
        depth: 2,
    },
    Format {
        color: PALETTE,
        depth: 4,
    },
    Format {
        color: PALETTE,
        depth: 8,
    },
    Format {
        color: GRAY_ALPHA,
        depth: 8,
    },
    Format {
        color: GRAY_ALPHA,
        depth: 16,
    },
    Format {
        color: RGB,
        depth: 8,
    },
    Format {
        color: RGB,
        depth: 16,
    },
    Format {
        color: RGBA,
        depth: 8,
    },
    Format {
        color: RGBA,
        depth: 16,
    },
];

/// Adam7 passes: first column and row, column and row steps.
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

fn channels(color: u8) -> usize {
    match color {
        GRAY_ALPHA => 2,
        RGB => 3,
        RGBA => 4,
        _ => 1,
    }
}

fn bits_per_pixel(format: Format) -> usize {
    channels(format.color) * usize::from(format.depth)
}

fn row_bytes(format: Format, width: usize) -> usize {
    (width * bits_per_pixel(format)).div_ceil(8)
}

fn allows_trns(color: u8) -> bool {
    matches!(color, GRAY | RGB | PALETTE)
}

/// Packed rows of pseudo-random bytes, `row_bytes` each.
fn random_rows(format: Format, width: usize, height: usize) -> Vec<u8> {
    let mut state = (width * 131 + height * 17) as u64
        + u64::from(format.color) * 5
        + u64::from(format.depth)
        + 0x9e37_79b9_7f4a_7c15;
    (0..row_bytes(format, width) * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8
        })
        .collect()
}

/// The image data of packed `rows`: a filter byte 0 before each scanline,
/// and with `interlace` the pixels of each Adam7 pass as its own scanlines.
fn scanlines(format: Format, width: usize, height: usize, rows: &[u8], interlace: bool) -> Vec<u8> {
    let bits = bits_per_pixel(format);
    let stride = row_bytes(format, width);
    let passes: &[(usize, usize, usize, usize)] = if interlace { &ADAM7 } else { &[(0, 0, 1, 1)] };
    let mut out = Vec::new();
    for &(x0, y0, dx, dy) in passes {
        let columns: Vec<usize> = (x0..width).step_by(dx).collect();
        if columns.is_empty() {
            continue;
        }
        for y in (y0..height).step_by(dy) {
            let row = &rows[y * stride..(y + 1) * stride];
            let mut packed = vec![0u8; (columns.len() * bits).div_ceil(8)];
            for (index, &x) in columns.iter().enumerate() {
                if bits < 8 {
                    let mask = (1u8 << bits) - 1;
                    let value = (row[x * bits / 8] >> (8 - bits - x * bits % 8)) & mask;
                    packed[index * bits / 8] |= value << (8 - bits - index * bits % 8);
                } else {
                    let bytes = bits / 8;
                    packed[index * bytes..(index + 1) * bytes]
                        .copy_from_slice(&row[x * bytes..(x + 1) * bytes]);
                }
            }
            out.push(0);
            out.extend(packed);
        }
    }
    out
}

/// A PNG of packed `rows`; palettes map index i to (37i, 91i, 255 - i),
/// and tRNS makes palette entries translucent or the first pixel's color
/// transparent.
fn write_png(
    format: Format,
    width: usize,
    height: usize,
    rows: &[u8],
    interlace: bool,
    trns: bool,
) -> Vec<u8> {
    let mut chunks = vec![ihdr(
        width as u32,
        height as u32,
        format.depth,
        format.color,
        interlace,
    )];
    if format.color == PALETTE {
        let entries = 1usize << format.depth;
        let palette: Vec<u8> = (0..entries)
            .flat_map(|i| [(i * 37) as u8, (i * 91) as u8, (255 - i) as u8])
            .collect();
        chunks.push(make(b"PLTE", &palette));
        if trns {
            let alpha: Vec<u8> = (0..entries.min(5)).map(|i| (i * 53) as u8).collect();
            chunks.push(make(b"tRNS", &alpha));
        }
    } else if trns {
        let sample = |index: usize| -> u16 {
            match format.depth {
                16 => u16::from_be_bytes([rows[index * 2], rows[index * 2 + 1]]),
                8 => u16::from(rows[index]),
                depth => u16::from(rows[0] >> (8 - depth)),
            }
        };
        let key: Vec<u8> = if format.color == RGB {
            [sample(0), sample(1), sample(2)]
                .iter()
                .flat_map(|value| value.to_be_bytes())
                .collect()
        } else {
            sample(0).to_be_bytes().to_vec()
        };
        chunks.push(make(b"tRNS", &key));
    }
    let data = scanlines(format, width, height, rows, interlace);
    chunks.push(make(b"IDAT", &stored_zlib(&data)));
    chunks.push(make(b"IEND", &[]));
    serialize(&chunks)
}

/// The RGB8 pixels Pillow's `convert("RGB")` gives for packed `rows`.
fn expected_pixels(format: Format, width: usize, height: usize, rows: &[u8]) -> Vec<u8> {
    let depth = usize::from(format.depth);
    let stride = row_bytes(format, width);
    let mut expected = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let sample = |c: usize| -> usize {
                let index = x * channels(format.color) + c;
                let row = &rows[y * stride..];
                match depth {
                    16 => usize::from(row[index * 2]) << 8 | usize::from(row[index * 2 + 1]),
                    8 => usize::from(row[index]),
                    _ => {
                        usize::from(row[index * depth / 8]) >> (8 - depth - index * depth % 8)
                            & ((1 << depth) - 1)
                    }
                }
            };
            if format.color == PALETTE {
                let index = sample(0);
                expected.extend([(index * 37) as u8, (index * 91) as u8, (255 - index) as u8]);
                continue;
            }
            for c in 0..3 {
                let value = sample(if matches!(format.color, RGB | RGBA) {
                    c
                } else {
                    0
                });
                // 16-bit gray saturates; other 16-bit samples keep the high
                // byte.
                let scaled = match depth {
                    16 if format.color == GRAY => value.min(255),
                    16 => value >> 8,
                    8 => value,
                    _ => value * 255 / ((1 << depth) - 1),
                };
                expected.push(scaled as u8);
            }
        }
    }
    expected
}

#[test]
fn formats_interlace_and_trns() {
    let (width, height) = (9, 7);
    for format in FORMATS {
        for interlace in [false, true] {
            for trns in [false, true] {
                if trns && !allows_trns(format.color) {
                    continue;
                }
                let rows = random_rows(format, width, height);
                let case = format!("{format:?} interlace {interlace} trns {trns}");
                let image = decode_image(&write_png(format, width, height, &rows, interlace, trns))
                    .unwrap_or_else(|error| panic!("{case}: {}", error.message()));
                assert_eq!(
                    (image.width, image.height),
                    (width as u32, height as u32),
                    "{case}"
                );
                assert_eq!(
                    image.pixels,
                    expected_pixels(format, width, height, &rows),
                    "{case}"
                );
            }
        }
    }
}

/// The pixel limit itself decodes: the png crate's default allocation
/// limit (64 MiB, as Gufo keeps it) counts rows, not the output.
#[test]
fn largest_image_decodes() {
    let (width, height) = (8192, 4096);
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer
        .write_image_data(&vec![7u8; width as usize * height as usize])
        .unwrap();
    writer.finish().unwrap();
    let image = decode_image(&png).unwrap();
    assert_eq!((image.width, image.height), (width, height));
    assert_eq!(image.pixels.len(), width as usize * height as usize * 3);
    assert!(image.pixels.iter().all(|&value| value == 7));
}

fn default_fill(x: usize, y: usize, c: usize) -> u8 {
    (x * 7 + y * 13 + c * 31) as u8
}

/// The image data of an 8x8 RGB8 image of `default_fill`, as the png
/// crate's encoder compresses it.
fn good_idat() -> Vec<u8> {
    let pixels: Vec<u8> = (0..8)
        .flat_map(|y| (0..8).flat_map(move |x| (0..3).map(move |c| default_fill(x, y, c))))
        .collect();
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, 8, 8);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&pixels).unwrap();
    writer.finish().unwrap();
    parse(&png)
        .into_iter()
        .filter(|chunk| &chunk.kind == b"IDAT")
        .flat_map(|chunk| chunk.data)
        .collect()
}

fn rgb8_chunks(idat: Vec<u8>, before: Vec<Chunk>, after: Vec<Chunk>) -> Vec<Chunk> {
    let mut chunks = vec![ihdr(8, 8, 8, RGB, false)];
    chunks.extend(before);
    chunks.push(Chunk {
        kind: *b"IDAT",
        data: idat,
        crc: None,
    });
    chunks.extend(after);
    chunks.push(make(b"IEND", &[]));
    chunks
}

#[test]
fn framing() {
    let check = |name: &str, png: &[u8], accepted: bool| match decode_image(png) {
        Ok(image) => {
            assert!(accepted, "{name}: accepted");
            assert_eq!((image.width, image.height), (8, 8), "{name}");
            let expected: Vec<u8> = (0..8)
                .flat_map(|y| (0..8).flat_map(move |x| (0..3).map(move |c| default_fill(x, y, c))))
                .collect();
            assert_eq!(image.pixels, expected, "{name}");
        }
        Err(error) => {
            assert!(!accepted, "{name}: {}", error.message());
            assert_eq!(error.message(), "invalid PNG image", "{name}");
        }
    };
    check(
        "valid",
        &serialize(&rgb8_chunks(good_idat(), vec![], vec![])),
        true,
    );
    let mut stream = good_idat();
    stream.truncate(stream.len() - 4);
    check(
        "missing Adler trailer",
        &serialize(&rgb8_chunks(stream, vec![], vec![])),
        true,
    );
    check(
        "unknown non-letter chunk",
        &serialize(&rgb8_chunks(good_idat(), vec![make(b"ab1d", &[])], vec![])),
        true,
    );
    let mut chunks = rgb8_chunks(good_idat(), vec![], vec![]);
    let last = chunks.len() - 1;
    chunks[last] = with_crc(make(b"IEND", &[]), 0);
    check("IEND CRC", &serialize(&chunks), false);
    chunks[last] = make(b"IEND", &[0]);
    check("nonempty IEND", &serialize(&chunks), false);
    let chunks = rgb8_chunks(
        good_idat(),
        vec![],
        vec![make(b"tEXt", b"k\0v"), make(b"IDAT", &[0])],
    );
    check("stray IDAT after text", &serialize(&chunks), false);
    let mut chunks = rgb8_chunks(good_idat(), vec![], vec![]);
    let idat = std::mem::replace(&mut chunks[1], make(b"IEND", &[]));
    chunks[1] = with_crc(idat, 0);
    check("IDAT CRC", &serialize(&chunks), false);
    check("truncated PNG", SIGNATURE, false);
    // The default image survives malformed animation metadata, including a
    // bad CRC.
    check(
        "APNG metadata ignored",
        &serialize(&rgb8_chunks(
            good_idat(),
            vec![make(b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0])],
            vec![make(b"fcTL", &[0]), with_crc(make(b"fdAT", &[0]), 0)],
        )),
        true,
    );
    for (width, height) in [(0, 8), (8, 0), (0x7fff_ffff, 8)] {
        let png = serialize(&[
            ihdr(width, height, 8, RGB, false),
            make(b"IDAT", &good_idat()),
            make(b"IEND", &[]),
        ]);
        let error = decode_image(&png).expect_err("invalid dimensions");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{width}x{height}");
    }
}

#[test]
fn exif_orientations() {
    let rows: Vec<u8> = (1..=18).collect();
    let format = Format {
        color: RGB,
        depth: 8,
    };
    let plain = parse(&write_png(format, 3, 2, &rows, false, false));
    // Pixel indices for EXIF orientations 1 to 8, in output row order.
    let order = [
        [0, 1, 2, 3, 4, 5],
        [2, 1, 0, 5, 4, 3],
        [5, 4, 3, 2, 1, 0],
        [3, 4, 5, 0, 1, 2],
        [0, 3, 1, 4, 2, 5],
        [3, 0, 4, 1, 5, 2],
        [5, 2, 4, 1, 3, 0],
        [2, 5, 1, 4, 0, 3],
    ];
    for orientation in 1..=8u8 {
        let mut chunks: Vec<Chunk> = plain
            .iter()
            .map(|chunk| make(&chunk.kind, &chunk.data))
            .collect();
        // A big-endian TIFF header and one IFD entry: Orientation (0x0112),
        // SHORT, one value.
        let mut exif = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0".to_vec();
        exif.extend([orientation, 0, 0, 0, 0, 0, 0]);
        chunks.insert(1, make(b"eXIf", &exif));
        let image = decode_image(&serialize(&chunks)).unwrap();
        let rotated = orientation >= 5;
        assert_eq!(
            (image.width, image.height),
            if rotated { (2, 3) } else { (3, 2) },
            "{orientation}"
        );
        let expected: Vec<u8> = order[usize::from(orientation) - 1]
            .iter()
            .flat_map(|&pixel| rows[pixel * 3..pixel * 3 + 3].to_vec())
            .collect();
        assert_eq!(image.pixels, expected, "{orientation}");
    }
}
