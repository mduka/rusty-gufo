//! A fake image codec and request helpers shared by the image API tests.

#![allow(dead_code)]

use gufo_core::text::{Error, Result};
use gufo_serve::http::HttpRequest;
use gufo_serve::image_api::{Image, ImageCodec};

/// `FAKEIMG`, width and height (u32 little-endian), then RGBA.
pub struct FakeCodec;

const MAGIC: &[u8] = b"FAKEIMG";

impl ImageCodec for FakeCodec {
    fn decode(&self, bytes: &[u8]) -> Result<Image> {
        let header = MAGIC.len() + 8;
        if bytes.len() < header || !bytes.starts_with(MAGIC) {
            return Err(Error::invalid("cannot decode PNG image"));
        }
        let word = |offset: usize| {
            let mut b = [0; 4];
            b.copy_from_slice(&bytes[offset..offset + 4]);
            u32::from_le_bytes(b)
        };
        let (width, height) = (word(MAGIC.len()), word(MAGIC.len() + 4));
        let rgba = bytes[header..].to_vec();
        if rgba.len() != width as usize * height as usize * 4 {
            return Err(Error::invalid("invalid PNG image data"));
        }
        Ok(Image {
            width: width as i32,
            height: height as i32,
            rgba,
        })
    }

    fn encode_png(&self, image: &Image) -> Result<Vec<u8>> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&(image.width as u32).to_le_bytes());
        bytes.extend_from_slice(&(image.height as u32).to_le_bytes());
        bytes.extend_from_slice(&image.rgba);
        Ok(bytes)
    }
}

/// A 2x2 image with partial alpha.
pub fn image() -> Image {
    Image {
        width: 2,
        height: 2,
        rgba: vec![
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 127, 63, 21, 255,
        ],
    }
}

/// A uniform `width` x `height` image.
pub fn sized(width: i32, height: i32) -> Image {
    Image {
        width,
        height,
        rgba: vec![128; width as usize * height as usize * 4],
    }
}

/// The base64 of `image` as [`FakeCodec`] encodes it.
pub fn encoded(image: &Image) -> String {
    gufo_base64::encode_to_string(&FakeCodec.encode_png(image).expect("encode"))
}

/// A multipart edit body with `images` (FakeCodec) under `image_field`
/// and form `fields`.
pub fn form(image_field: &str, images: &[Image], fields: &[(&str, &str)]) -> Vec<u8> {
    let mut body = Vec::new();
    for image in images {
        body.extend_from_slice(
            format!(
                "--boundary\r\nContent-Disposition: form-data; name=\"{image_field}\"; \
                 filename=\"reference.png\"\r\nContent-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&FakeCodec.encode_png(image).expect("encode"));
        body.extend_from_slice(b"\r\n");
    }
    for (name, value) in fields {
        body.extend_from_slice(
            format!(
                "--boundary\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(b"--boundary--\r\n");
    body
}

/// A multipart edit body with `images` as `image[]` and form `fields`.
pub fn edit_body(images: &[Image], fields: &[(&str, &str)]) -> Vec<u8> {
    form("image[]", images, fields)
}

/// A JSON request to `path`.
pub fn json_request(method: &str, path: &str, body: &str) -> HttpRequest {
    HttpRequest {
        method: method.into(),
        path: path.into(),
        headers: vec![("Content-Type".into(), "application/json".into())],
        body: body.as_bytes().to_vec(),
        request_id: "r1".into(),
        ..HttpRequest::default()
    }
}

/// A multipart edit request to `/v1/images/edits`.
pub fn edit_request(body: Vec<u8>) -> HttpRequest {
    HttpRequest {
        method: "POST".into(),
        path: "/v1/images/edits".into(),
        headers: vec![(
            "Content-Type".into(),
            "multipart/form-data; boundary=\"boundary\"".into(),
        )],
        body,
        request_id: "r1".into(),
        ..HttpRequest::default()
    }
}

/// The `error.message` of an OpenAI error envelope.
pub fn openai_message(body: &[u8]) -> String {
    gufo_core::json::parse(body)
        .expect("JSON")
        .find("error")
        .expect("error")
        .member_str("message", "")
}
