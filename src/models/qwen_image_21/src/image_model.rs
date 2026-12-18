//! Qwen-Image-2.1 as an image generation model of `gufo serve image`
//! (Gufo's `provider.cpp`): generation, edits, classifier-free guidance,
//! image to image and inpainting, the adapters registered at startup, and
//! core's codec for the images of requests and results ([`crate::image`]).
//! The model takes one request at a time, so the host admits them in turn.

use std::path::Path;

use gufo_core::text::Result;
use gufo_ext_image::{
    Image, ImageCapabilities, ImageError, ImageInfo, ImageLora, ImageLoraInfo, ImageMask,
    ImageMetrics, ImageModel, ImageRequest, ImageResult, LogSink,
};

use crate::image::{decode_image, encode_rgba_png, token_mask};
use crate::pipeline::{GenerateError, Model};

/// The model ID requests name by default.
pub const MODEL_ID: &str = "Qwen-Image-2.1";

/// What the model serves: its ID, and guidance, image to image and
/// inpainting beyond generation and edits.
pub fn info() -> ImageInfo {
    ImageInfo {
        model_id: MODEL_ID.into(),
        aliases: Vec::new(),
        concurrent: false,
        capabilities: ImageCapabilities { guidance: true, image_to_image: true, inpainting: true },
    }
}

/// Qwen-Image-2.1 loaded for serving.
pub struct QwenImage {
    info: ImageInfo,
    model: Model,
}

impl QwenImage {
    /// Maps the checkpoint; its weights upload on demand.
    pub fn load(model_root: &Path) -> Result<Self> {
        Ok(Self { info: info(), model: Model::load(model_root)? })
    }
}

fn model_image(image: &Image) -> crate::Image {
    crate::Image { width: image.width, height: image.height, rgba: image.rgba.clone() }
}

fn model_mask(mask: &ImageMask) -> crate::Mask {
    crate::Mask { width: mask.width, height: mask.height, values: mask.values.clone() }
}

impl ImageModel for QwenImage {
    fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// The model's memory events of large requests (Gufo's engine logs them
    /// as they happen) go to `log` once the request ends.
    fn generate(
        &self,
        request: &ImageRequest,
        is_cancelled: Option<&dyn Fn() -> bool>,
        log: LogSink<'_>,
    ) -> std::result::Result<ImageResult, ImageError> {
        let native = crate::Request {
            prompt: request.prompt.clone(),
            images: request.images.iter().map(model_image).collect(),
            width: request.width,
            height: request.height,
            steps: request.steps,
            seed: request.seed,
            loras: request
                .loras
                .iter()
                .map(|lora| crate::Lora { name: lora.name.clone(), scale: lora.scale })
                .collect(),
            negative_prompt: request.negative_prompt.clone(),
            guidance_scale: request.guidance_scale,
            init_image: request.init_image.as_ref().map(model_image),
            strength: request.strength,
            mask: request.mask.as_ref().map(model_mask),
        };
        let generation = match self.model.generate(&native, is_cancelled, None) {
            Ok(generation) => generation,
            Err(GenerateError::Failed(error)) => return Err(error.into()),
            Err(GenerateError::InsufficientMemory { message, events }) => {
                for event in &events {
                    log(&event.line());
                }
                return Err(ImageError::Resource(message));
            }
        };
        let metrics = generation.metrics;
        if let Some(check) = &metrics.memory_check {
            log(&check.line());
        }
        Ok(ImageResult {
            image: Image {
                width: generation.image.width,
                height: generation.image.height,
                rgba: generation.image.rgba,
            },
            metrics: ImageMetrics {
                prompt_ms: metrics.prompt_ms,
                denoise_ms: metrics.denoise_ms,
                vae_ms: metrics.vae_ms,
                total_ms: metrics.total_ms,
                resident_weight_bytes: metrics.resident_weight_bytes,
                steps: metrics.steps,
                lora_ms: metrics.lora_ms,
                guidance_scale: Some(metrics.guidance_scale),
            },
        })
    }

    fn validate_request(&self, request: &ImageRequest) -> Result<()> {
        // Refuse a mask that selects no latent token before the request
        // queues. Other sizes are refused by the model's own checks in
        // `generate`.
        if let Some(mask) = &request.mask
            && request.width > 0
            && request.height > 0
            && request.width % 16 == 0
            && request.height % 16 == 0
        {
            token_mask(&model_mask(mask), request.width, request.height)?;
        }
        Ok(())
    }

    fn add_lora(&self, name: &str, path: &Path) -> Result<ImageLoraInfo> {
        let info = self.model.add_lora(name, path)?;
        Ok(ImageLoraInfo {
            format: info.format,
            targets: info.targets,
            min_rank: info.min_rank,
            max_rank: info.max_rank,
        })
    }

    fn active_loras(&self) -> Vec<ImageLora> {
        self.model
            .active_loras()
            .into_iter()
            .map(|lora| ImageLora { name: lora.name, scale: lora.scale })
            .collect()
    }

    fn device_lost(&self) -> bool {
        self.model.device_lost()
    }

    fn decode_image(&self, bytes: &[u8]) -> Result<Image> {
        let image = decode_image(bytes)?;
        Ok(Image { width: image.width, height: image.height, rgba: image.rgba })
    }

    fn encode_png(&self, image: &Image) -> Result<Vec<u8>> {
        encode_rgba_png(image.width, image.height, &image.rgba)
    }
}
