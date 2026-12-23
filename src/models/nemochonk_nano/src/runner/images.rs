//! Images of a request (`NemoChonkPromptContext`, `EnsureRows`,
//! `ImageInputRows`): decoded for their token grids when the prompt is made,
//! encoded when a prompt pass first reaches them.

use std::convert::Infallible;
use std::sync::Arc;

use gufo_core::gguf_identity;
use gufo_core::text::{ContinuationInputPrefix, Error, PromptContext, Result, Token};
use gufo_ext_llm::{Encode, ImageInput, ImagePrompt, ImageSpan, PassImage};
use gufo_hip::DeviceTensor;
use sha2::{Digest, Sha256};

use crate::engine::InputRows;
use crate::text::chat_template::{self, ImageIds};
use crate::text::tokenizer::Tokenizer;
use crate::vision::{
    DecodedImage, ImageCache, ImageDigest, ImageGrid, ImageRows, Projector, ROWS_BYTES,
    VisionEncoder, decode_image, plan_grid,
};

use super::state::engine_error;

/// Values of an image's row: the text model's embedding width.
const WIDTH: usize = 3072;

/// The image input of a model loaded with its mmproj.
pub struct Vision {
    encoder: VisionEncoder,
    /// What the images' cache identity starts with.
    identity: Arc<str>,
    ids: ImageIds,
    cache: ImageCache,
}

impl Vision {
    pub(super) fn new(projector: &Projector, tokenizer: &Tokenizer) -> Result<Self> {
        let why = |e: String| Error::runtime(format!("nemochonk: {e}"));
        let file = gguf_identity::identity_hex(&[projector.path().to_owned()])
            .map_err(|e| why(format!("mmproj: {e}")))?;
        let ids = ImageIds::of(tokenizer)
            .ok_or_else(|| why("vocabulary has no image tokens".to_owned()))?;
        Ok(Self {
            encoder: VisionEncoder::new(projector).map_err(engine_error)?,
            identity: format!("nemochonk-vision-v1:{file}").into(),
            ids,
            cache: ImageCache::new(),
        })
    }

    /// Device bytes that stay: the weights and the rows of recent images.
    pub(super) fn resident_bytes(&self) -> usize {
        self.encoder.weight_bytes() + ROWS_BYTES
    }

    /// Device bytes the largest image's encoding takes beside them.
    pub(super) fn scratch_bytes(&self) -> usize {
        VisionEncoder::scratch_bytes(ImageGrid::MAX)
    }

    /// The image of an upload's `bytes`, from the cache or decoded here
    /// (`Decoded`).
    pub(super) fn decoded(&self, bytes: &[u8]) -> Result<Arc<DecodedImage>> {
        let digest: ImageDigest = Sha256::digest(bytes).into();
        self.cache.decoded(&digest, || {
            let image = decode_image(bytes)
                .map_err(|e| Error::invalid(format!("image decode failed: {e}")))?;
            let grid = plan_grid(image.width as usize, image.height as usize);
            Ok(DecodedImage { digest, image, grid })
        })
    }

    /// The context of a prompt whose images stand at `spans`.
    pub(super) fn context(
        &self,
        images: &[Arc<DecodedImage>],
        spans: &[chat_template::ImageSpan],
    ) -> Result<ImageContext> {
        if spans.len() != images.len() {
            return Err(Error::logic("NemoChonk prompt lost an image"));
        }
        let placed = spans
            .iter()
            .map(|span| Placed { first: span.first, image: Arc::clone(&images[span.image]) })
            .collect();
        Ok(ImageContext::new(Arc::clone(&self.identity), self.ids, placed))
    }
}

impl ImageInput for Vision {
    type Prompt = ImageContext;
    type Job = Infallible;
    type Embedding = ImageRows;

    /// The rows from the image cache, or encoded in one call, one image at a
    /// time.
    fn begin_encode(
        &self,
        prompt: &ImageContext,
        image: usize,
        _yields: bool,
    ) -> Result<Encode<Infallible, ImageRows>> {
        let placed = prompt
            .images
            .get(image)
            .ok_or_else(|| Error::logic("nemochonk: image index outside the prompt"))?;
        let DecodedImage { digest, image, grid } = &*placed.image;
        if let Some(rows) = self.cache.find_rows(digest) {
            return Ok(Encode::Done(rows));
        }
        let rows = Arc::new(self.encoder.encode(image, *grid).map_err(engine_error)?);
        self.cache.put_rows(digest, Arc::clone(&rows));
        Ok(Encode::Done(rows))
    }

    fn resume_encode(&self, job: Infallible) -> Result<Encode<Infallible, ImageRows>> {
        match job {}
    }
}

/// An image and the prompt index of its first token.
#[derive(Clone)]
struct Placed {
    first: usize,
    image: Arc<DecodedImage>,
}

impl Placed {
    /// Whether `tokens` holds the image's tokens at `at` (`ImageAt`).
    fn is_at(&self, tokens: &[Token], at: usize, ids: ImageIds) -> bool {
        let ImageGrid { cols, rows } = self.image.grid;
        tokens.get(at..at + self.image.grid.tokens()).is_some_and(|tokens| {
            tokens.chunks_exact(cols + 1).enumerate().all(|(row, tokens)| {
                let close = if row + 1 == rows { ids.end } else { ids.row_break };
                tokens[cols] == close && tokens[..cols].iter().all(|&token| token == ids.img)
            })
        })
    }
}

/// What a request with images tells the runner beyond its tokens
/// (`NemoChonkPromptContext`).
pub struct ImageContext {
    vision_identity: Arc<str>,
    ids: ImageIds,
    /// In prompt order.
    images: Vec<Placed>,
    spans: Vec<ImageSpan>,
    /// SHA-256 over the encoder's identity and, per image, its position,
    /// grid and bytes' digest: a prefix reuses state only when its images
    /// are the same at the same positions.
    identity: Vec<u8>,
    prefixes: Vec<ContinuationInputPrefix>,
}

impl ImageContext {
    /// `IdentifyImages`.
    fn new(vision_identity: Arc<str>, ids: ImageIds, images: Vec<Placed>) -> Self {
        let mut hash = Sha256::new_with_prefix(vision_identity.as_bytes());
        let mut prefixes = Vec::with_capacity(images.len());
        for (i, Placed { first, image }) in images.iter().enumerate() {
            // A boundary at or before the image keeps the identity of those
            // before it.
            let identity = if i == 0 { Vec::new() } else { hash.clone().finalize().to_vec() };
            prefixes.push(ContinuationInputPrefix { token_count: *first, identity });
            for value in [*first, image.grid.cols, image.grid.rows] {
                hash.update((value as u64).to_ne_bytes());
            }
            hash.update(image.digest);
        }
        let span = |Placed { first, image }: &Placed| ImageSpan {
            offset: *first as u32,
            rows: image.grid.tokens() as u32,
        };
        Self {
            vision_identity,
            ids,
            spans: images.iter().map(span).collect(),
            images,
            identity: hash.finalize().to_vec(),
            prefixes,
        }
    }
}

impl PromptContext for ImageContext {
    fn cache_identity(&self) -> &[u8] {
        &self.identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.prefixes
    }

    /// Images move with the text after the seam; their rows do not depend on
    /// their position (`Realigned`).
    fn realigned(
        &self,
        aligned: &[Token],
        common: usize,
        seam: usize,
        aligned_seam: usize,
    ) -> Option<Self> {
        // Where the next moved image's tokens may begin.
        let mut from = common;
        let mut images = Vec::with_capacity(self.images.len());
        for placed in &self.images {
            let end = placed.first + placed.image.grid.tokens();
            let first = if end <= common {
                placed.first
            } else if placed.first >= seam {
                placed.first - seam + aligned_seam
            } else if placed.first >= common && end <= seam {
                let head = &aligned[..aligned_seam.min(aligned.len())];
                let at = (from..head.len()).find(|&at| placed.is_at(head, at, self.ids))?;
                from = at + placed.image.grid.tokens();
                at
            } else {
                return None;
            };
            images.push(Placed { first, image: Arc::clone(&placed.image) });
        }
        Some(Self::new(Arc::clone(&self.vision_identity), self.ids, images))
    }
}

impl ImagePrompt for ImageContext {
    fn images(&self) -> &[ImageSpan] {
        &self.spans
    }
}

/// The rows of an image a prompt step reaches, held until the step ends.
pub(crate) struct StepImage {
    first: usize,
    grid: ImageGrid,
    rows: DeviceTensor<f32>,
}

impl StepImage {
    pub fn new(image: &PassImage<'_, ImageRows>) -> Self {
        let ImageRows { rows, grid } = image.embedding;
        Self { first: image.span.offset as usize, grid: *grid, rows: rows.clone() }
    }

    /// Its rows in the places of its `[IMG]` tokens, one span per image row:
    /// the `[IMG_BREAK]` or `[IMG_END]` after each stays a token.
    pub fn input(&self) -> impl Iterator<Item = InputRows<'_>> {
        let ImageGrid { cols, rows } = self.grid;
        (0..rows).map(move |row| InputRows {
            first: self.first + row * (cols + 1),
            count: cols,
            rows: self.rows.slice(row * cols * WIDTH..(row + 1) * cols * WIDTH),
        })
    }
}

#[cfg(test)]
mod tests {
    use gufo_core::image::Image;

    use super::*;

    const IDS: ImageIds = ImageIds { img: 10, row_break: 12, end: 13 };

    fn placed(first: usize, cols: usize, rows: usize) -> Placed {
        let image = Image::new(0, 0, Vec::new()).unwrap();
        let digest = [(cols * 16 + rows) as u8; 32];
        let grid = ImageGrid { cols, rows };
        Placed { first, image: Arc::new(DecodedImage { digest, image, grid }) }
    }

    fn context(images: Vec<Placed>) -> ImageContext {
        ImageContext::new("vision".into(), IDS, images)
    }

    #[test]
    fn a_prefix_knows_the_images_before_it() {
        let both = context(vec![placed(5, 2, 1), placed(20, 1, 1)]);
        let first = context(vec![placed(5, 2, 1)]);
        assert_eq!(both.cache_identity_for(5), b"");
        assert_eq!(both.cache_identity_for(6), first.cache_identity());
        assert_eq!(both.cache_identity_for(20), first.cache_identity());
        assert_eq!(both.cache_identity_for(21), both.cache_identity());
        // The same image elsewhere is another input.
        assert_ne!(context(vec![placed(6, 2, 1)]).cache_identity(), first.cache_identity());
        assert_eq!(
            both.images(),
            [ImageSpan { offset: 5, rows: 3 }, ImageSpan { offset: 20, rows: 2 }]
        );
    }

    #[test]
    fn images_follow_their_tokens_to_another_tokenization() {
        // Before the common prefix's end, inside the rewritten part, after
        // the seam.
        let context = context(vec![placed(1, 1, 1), placed(6, 2, 2), placed(20, 1, 1)]);
        let mut aligned = vec![1, 10, 13, 2, 10, 13, 3, 4, 10, 10, 12, 10, 10, 13, 5];
        aligned.extend([6, 10, 13]);
        let moved = context.realigned(&aligned, 4, 19, 15).unwrap();
        let firsts: Vec<u32> = moved.images().iter().map(|span| span.offset).collect();
        assert_eq!(firsts, [1, 8, 16]);
        assert_ne!(moved.cache_identity(), context.cache_identity());
        // Its tokens are gone, or it lies across the seam.
        assert!(context.realigned(&aligned[..9], 4, 19, 9).is_none());
        assert!(context.realigned(&aligned, 4, 8, 15).is_none());
    }
}
