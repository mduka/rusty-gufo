//! Shared helpers of the Nemotron tests: fixtures and the released files.

#![allow(dead_code)]

use std::path::PathBuf;

use gufo_core::image::Image;

/// `tests/fixtures/<name>`.
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A golden fixture's JSON.
pub fn golden(name: &str) -> gufo_core::json::Value {
    let text = std::fs::read(fixture(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
    gufo_core::json::parse(&text).unwrap_or_else(|error| panic!("{name}: {error}"))
}

/// `GUFO_NEMOTRON_BOLT_GGUF`: the released trunk. The model tests fail
/// rather than skip without it, since a missing model is not a pass.
pub fn trunk_path() -> PathBuf {
    std::env::var_os("GUFO_NEMOTRON_BOLT_GGUF")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!("GUFO_NEMOTRON_BOLT_GGUF must name a Nemotron 3.5 Bolt trunk GGUF")
        })
}

/// `tools/vision_golden.py`'s synthetic image: gradients plus hash noise
/// (`vision_synthetic.hpp`).
pub fn synthetic(width: u32, height: u32) -> Image {
    let (w, h) = (u64::from(width), u64::from(height));
    let mut pixels = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3u64 {
                let hash = ((x * 73_856_093) ^ (y * 19_349_663) ^ (c * 83_492_791)) & 0xFFFF_FFFF;
                let v = (x * 255) / w + (y * 128) / h + c * 40 + (hash >> 13) % 48;
                pixels[((y * w + x) * 3 + c) as usize] = (v % 256) as u8;
            }
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

/// An uncompressed PNG of `image` (stored deflate blocks), enough for the
/// decoder.
pub fn encode_png(image: &Image) -> Vec<u8> {
    let mut table = [0u32; 256];
    for (n, entry) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *entry = c;
    }
    let mut png = vec![0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];
    let chunk = |png: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]| {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = ty.to_vec();
        body.extend_from_slice(data);
        let mut crc = 0xFFFF_FFFFu32;
        for &b in &body {
            crc = table[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
        }
        png.extend_from_slice(&body);
        png.extend_from_slice(&(crc ^ 0xFFFF_FFFF).to_be_bytes());
    };
    let mut header = image.width.to_be_bytes().to_vec();
    header.extend_from_slice(&image.height.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &header);
    let row = image.width as usize * 3;
    let mut raw = Vec::new();
    for y in 0..image.height as usize {
        raw.push(0);
        raw.extend_from_slice(&image.pixels[y * row..(y + 1) * row]);
    }
    let mut zlib = vec![0x78, 0x01];
    let mut at = 0;
    while at < raw.len() {
        let n = (raw.len() - at).min(65535);
        zlib.push(u8::from(at + n == raw.len()));
        let n16 = n as u16;
        zlib.extend_from_slice(&n16.to_le_bytes());
        zlib.extend_from_slice(&(!n16).to_le_bytes());
        zlib.extend_from_slice(&raw[at..at + n]);
        at += n;
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &v in &raw {
        a = (a + u32::from(v)) % 65521;
        b = (b + a) % 65521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    chunk(&mut png, b"IDAT", &zlib);
    chunk(&mut png, b"IEND", &[]);
    png
}
