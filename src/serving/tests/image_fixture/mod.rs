//! A fake image codec and model and request helpers shared by the image
//! API tests.

#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;

use gufo_core::text::{Error, Result};
use gufo_ext_image::{
    Image, ImageCapabilities, ImageError, ImageInfo, ImageLora, ImageLoraInfo, ImageModel,
    ImageRequest, ImageResult, LogSink,
};
use gufo_serve::http::HttpRequest;
use gufo_serve::image_api::{ImageService, ImageServiceOptions};

/// `FAKEIMG`, width and height (u32 little-endian), then RGBA.
pub struct FakeCodec;

const MAGIC: &[u8] = b"FAKEIMG";

impl FakeCodec {
    pub fn decode(&self, bytes: &[u8]) -> Result<Image> {
        let header = MAGIC.len() + 8;
        if bytes.len() < header || !bytes.starts_with(MAGIC) {
            return Err(Error::invalid("invalid PNG image"));
        }
        let word = |offset: usize| {
            let mut b = [0; 4];
            b.copy_from_slice(&bytes[offset..offset + 4]);
            u32::from_le_bytes(b)
        };
        let (width, height) = (word(MAGIC.len()), word(MAGIC.len() + 4));
        let rgba = bytes[header..].to_vec();
        if rgba.len() != width as usize * height as usize * 4 {
            return Err(Error::invalid("invalid PNG image"));
        }
        Ok(Image { width: width as i32, height: height as i32, rgba })
    }

    pub fn encode_png(&self, image: &Image) -> Result<Vec<u8>> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&(image.width as u32).to_le_bytes());
        bytes.extend_from_slice(&(image.height as u32).to_le_bytes());
        bytes.extend_from_slice(&image.rgba);
        Ok(bytes)
    }
}

type Generate = Box<
    dyn Fn(&ImageRequest, Option<&dyn Fn() -> bool>) -> std::result::Result<ImageResult, ImageError>
        + Send
        + Sync,
>;

/// The adapter registry of a fake model (`AddLora`, `ActiveLoras`).
pub trait Adapters: Send + Sync {
    fn add_lora(&self, name: &str, path: &Path) -> Result<ImageLoraInfo>;
    fn active_loras(&self) -> Vec<ImageLora>;
}

/// An image model for the service tests: a generation function and
/// [`FakeCodec`], admitted one request at a time, without capabilities, an
/// adapter registry or a lost-device report unless a test gives them. It
/// declares Qwen-Image-2.1's ID (`gufo_qwen_image_21::image_model::info`,
/// which needs HIP and so stays out of these tests), but none of its
/// capabilities.
pub struct FakeModel {
    info: ImageInfo,
    generate: Generate,
    adapters: Option<Arc<dyn Adapters>>,
    device_lost: Option<Box<dyn Fn() -> bool + Send + Sync>>,
}

/// A fake model that generates with `generate`.
pub fn model(
    generate: impl Fn(
        &ImageRequest,
        Option<&dyn Fn() -> bool>,
    ) -> std::result::Result<ImageResult, ImageError>
    + Send
    + Sync
    + 'static,
) -> FakeModel {
    FakeModel {
        info: ImageInfo { model_id: "Qwen-Image-2.1".into(), ..ImageInfo::default() },
        generate: Box::new(generate),
        adapters: None,
        device_lost: None,
    }
}

impl FakeModel {
    pub fn with_capabilities(mut self, capabilities: ImageCapabilities) -> Self {
        self.info.capabilities = capabilities;
        self
    }

    /// Declares that the model admits requests itself.
    pub fn concurrent(mut self) -> Self {
        self.info.concurrent = true;
        self
    }

    /// Declares the model's ID and further names.
    pub fn named(mut self, model_id: &str, aliases: &[&str]) -> Self {
        self.info.model_id = model_id.into();
        self.info.aliases = aliases.iter().map(|alias| (*alias).to_owned()).collect();
        self
    }

    /// Registers adapters with `adapters`, which also reports the active
    /// set; without it every adapter is registered unread.
    pub fn with_adapters(mut self, adapters: Arc<dyn Adapters>) -> Self {
        self.adapters = Some(adapters);
        self
    }

    pub fn with_device_lost(mut self, probe: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        self.device_lost = Some(Box::new(probe));
        self
    }

    /// The service of this model under `options`.
    pub fn serve(self, options: ImageServiceOptions) -> Result<ImageService> {
        ImageService::new(Box::new(self), options)
    }

    /// The service of this model under `model_id`.
    pub fn service(self, model_id: &str) -> ImageService {
        self.serve(ImageServiceOptions {
            model_id: model_id.into(),
            ..ImageServiceOptions::default()
        })
        .expect("service")
    }
}

impl ImageModel for FakeModel {
    fn info(&self) -> &ImageInfo {
        &self.info
    }

    fn generate(
        &self,
        request: &ImageRequest,
        is_cancelled: Option<&dyn Fn() -> bool>,
        _: LogSink<'_>,
    ) -> std::result::Result<ImageResult, ImageError> {
        (self.generate)(request, is_cancelled)
    }

    fn add_lora(&self, name: &str, path: &Path) -> Result<ImageLoraInfo> {
        match &self.adapters {
            Some(adapters) => adapters.add_lora(name, path),
            None => Ok(ImageLoraInfo::default()),
        }
    }

    fn active_loras(&self) -> Vec<ImageLora> {
        self.adapters.as_ref().map(|adapters| adapters.active_loras()).unwrap_or_default()
    }

    fn device_lost(&self) -> bool {
        self.device_lost.as_ref().is_some_and(|probe| probe())
    }

    fn decode_image(&self, bytes: &[u8]) -> Result<Image> {
        FakeCodec.decode(bytes)
    }

    fn encode_png(&self, image: &Image) -> Result<Vec<u8>> {
        FakeCodec.encode_png(image)
    }
}

/// A 2x2 image with partial alpha.
pub fn image() -> Image {
    Image {
        width: 2,
        height: 2,
        rgba: vec![255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 0, 127, 63, 21, 255],
    }
}

/// A uniform `width` x `height` image.
pub fn sized(width: i32, height: i32) -> Image {
    Image { width, height, rgba: vec![128; width as usize * height as usize * 4] }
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
        headers: vec![("Content-Type".into(), "multipart/form-data; boundary=\"boundary\"".into())],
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
