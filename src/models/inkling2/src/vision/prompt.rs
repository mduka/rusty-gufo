//! What the runner does with a request's images (runner.cpp): decode them
//! all first, since each image's row count sets how many placeholders the
//! template writes (`PreparePrompt`); place them at the placeholder
//! positions of the tokenized prompt; key the prompt's cache identity on
//! the encoder and each image's position, row count and pixels; encode an
//! image once a prefill reaches its placeholders (`EnsureRows`) and hand
//! the rows of a chunk to the engine as [`InputRows`].
//!
//! The runner's use, in `PreparePrompt` order:
//!
//! ```text
//! let images = match &vision {
//!     Some(v) => v.decode_images(request)?,
//!     None => { refuse_images(request)?; Vec::new() }
//! };
//! let pt = render_and_tokenize(tok, request, Some(&image_counts(&images)))?;
//! place_images(&mut images, &pt.image_positions)?;
//! let id = cache_identity(vision.identity(), &images);   // when not empty
//! // prefill of [offset, offset + consumed):
//! let rows = vision.input_rows(&images, offset, consumed)?;
//! engine.forward(session, ids, sink, cancelled, &rows, ...)?;
//! // Idle(): vision.idle()
//! ```

use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use gufo_core::image::decode_image;
use gufo_core::text::{ChatRequest, ContinuationInputPrefix, Error, ImageDetail, Result, Token};
use sha2::{Digest, Sha256};

use super::encoder::VisionEncoder;
use super::image::{count_tokens, shrink_to_fit};
use super::image_cache::{DecodedImage, ImageCache, ImageRows, ROWS_BYTES};
use crate::engine::InputRows;

/// Width of the rows the text model consumes (`kVisionDim`).
pub const ROW_DIM: usize = gufo_inkling2_kernels::sizes::EMBD;
/// `detail: low` caps the longer side at 512 pixels (at most 13 x 13 = 169
/// rows), as Gufo's Qwen path does (`kLowDetailMaxSide`).
pub const LOW_DETAIL_MAX_SIDE: usize = 512;
/// Device scratch the runner claims for the encoder's workspace of a
/// 4096-token image (`kVisionScratchBytes`); the rows budget of the image
/// cache comes on top (`ImageCache::kRowsBytes`).
pub const SCRATCH_BYTES: usize = 1 << 30;
/// The message of an image request to a runner without `--mmproj`.
pub const NO_MMPROJ: &str = "image input requires the model's mmproj (--mmproj)";

/// One image of a request (`ImageEntry`): its decoded pixels and, once a
/// prefill needs them, its encoder rows (both shared through the image
/// cache).
pub struct PromptImage {
    pub image: Arc<DecodedImage>,
    /// Prompt index of the first placeholder token ([`place_images`]).
    pub first: usize,
    /// Rows = placeholder tokens.
    pub count: usize,
    /// The placeholder token, once placed.
    pub placeholder: Token,
    /// Held while the rows are looked up or encoded (`ImageEntry::mutex`).
    encoding: Mutex<()>,
    rows: OnceLock<Arc<ImageRows>>,
}

impl std::fmt::Debug for PromptImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptImage")
            .field("first", &self.first)
            .field("count", &self.count)
            .field("encoded", &self.rows.get().is_some())
            .finish_non_exhaustive()
    }
}

impl PromptImage {
    /// An image whose placeholders are not placed yet.
    pub fn new(image: Arc<DecodedImage>) -> Self {
        let count = count_tokens(image.pixels.width as usize, image.pixels.height as usize);
        Self {
            image,
            first: 0,
            count,
            placeholder: 0,
            encoding: Mutex::new(()),
            rows: OnceLock::new(),
        }
    }

    /// This image at `first`, with the rows it has: they do not depend on
    /// the position (`Inkling2PromptContext::Realigned`).
    pub fn moved_to(&self, first: usize) -> Self {
        let rows = OnceLock::new();
        if let Some(encoded) = self.rows() {
            let _ = rows.set(Arc::clone(encoded));
        }
        Self {
            image: Arc::clone(&self.image),
            first,
            count: self.count,
            placeholder: self.placeholder,
            encoding: Mutex::new(()),
            rows,
        }
    }

    /// The rows, once [`Vision::ensure_rows`] produced them.
    pub fn rows(&self) -> Option<&Arc<ImageRows>> {
        self.rows.get()
    }
}

/// The refusal of a request with images by a runner without the projector
/// (`PreparePrompt` without `vision_`).
pub fn refuse_images(request: &ChatRequest) -> Result<()> {
    if request.messages.iter().any(|m| !m.images.is_empty()) {
        return Err(Error::invalid(NO_MMPROJ));
    }
    Ok(())
}

/// The placeholder count of each image, in prompt order: the render
/// option `image_counts`.
pub fn image_counts(images: &[PromptImage]) -> Vec<usize> {
    images.iter().map(|e| e.count).collect()
}

/// Places image k at the next `images[k].count` entries of the rendered
/// prompt's placeholder positions (`PromptTokens::image_positions`).
pub fn place_images(images: &mut [PromptImage], positions: &[usize]) -> Result<()> {
    if images.is_empty() {
        return Ok(());
    }
    let mut at = 0;
    for e in images.iter_mut() {
        if at + e.count > positions.len() {
            return Err(Error::logic("image placeholders lost"));
        }
        e.first = positions[at];
        at += e.count;
    }
    if at != positions.len() {
        return Err(Error::logic("image placeholders left over"));
    }
    Ok(())
}

/// A prompt's cache identity with images.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageIdentity {
    /// SHA-256 over the encoder identity and, per image, its first position
    /// and row count (two native-endian `u64`) and its digest.
    pub complete: Vec<u8>,
    /// Per image, the identity of the prefixes up to its first row: empty
    /// for the first image, else the digest of what came before it.
    pub prefixes: Vec<ContinuationInputPrefix>,
}

/// The cache identity of a prompt with `images` (placed), as
/// `PreparePrompt` computes it: the tokens (placeholders) are a separate
/// key, so a prefix reuses state only when its images are the same pixels
/// at the same positions, and a boundary at or before image k's first row
/// keeps the identity of the images before it.
pub fn cache_identity(vision_identity: &str, images: &[PromptImage]) -> ImageIdentity {
    let mut running = Sha256::new();
    running.update(vision_identity.as_bytes());
    let mut prefixes = Vec::with_capacity(images.len());
    for (i, e) in images.iter().enumerate() {
        let identity = if i == 0 { Vec::new() } else { running.clone().finalize().to_vec() };
        prefixes.push(ContinuationInputPrefix { token_count: e.first, identity });
        running.update((e.first as u64).to_ne_bytes());
        running.update((e.count as u64).to_ne_bytes());
        running.update(e.image.digest);
    }
    ImageIdentity { complete: running.finalize().to_vec(), prefixes }
}

/// The runner's image side: the encoder of `--mmproj` and the image cache.
pub struct Vision {
    encoder: VisionEncoder,
    cache: ImageCache,
}

impl Vision {
    /// Loads the projector (`VisionEncoder::Load`); the error is the C++
    /// message (the runner prefixes `inkling2: mmproj PATH: `).
    pub fn load(path: &Path) -> std::result::Result<Self, String> {
        Ok(Self { encoder: VisionEncoder::load(path)?, cache: ImageCache::default() })
    }

    pub fn encoder(&self) -> &VisionEncoder {
        &self.encoder
    }

    pub fn cache(&self) -> &ImageCache {
        &self.cache
    }

    /// The encoder's part of the cache identity (`vision_identity_`).
    pub fn identity(&self) -> &str {
        self.encoder.identity()
    }

    /// Device scratch beyond the weights: the encoder's workspace for the
    /// largest image and the rows the cache keeps (the runner's claim).
    pub fn scratch_bytes(&self) -> usize {
        SCRATCH_BYTES + ROWS_BYTES
    }

    /// Decodes every image of `request`, in the order the template renders
    /// them (message order, then part order), through the image cache:
    /// Gufo's decoder (PNG, JPEG, WebP; display orientation, RGB8), the
    /// low-detail shrink, the digest and the token count.
    pub fn decode_images(&self, request: &ChatRequest) -> Result<Vec<PromptImage>> {
        let mut images = Vec::new();
        for message in &request.messages {
            for part in &message.images {
                if part.bytes.is_empty() {
                    return Err(Error::invalid("empty image"));
                }
                let low = part.detail == ImageDetail::Low;
                let image = self.cache.decoded(&part.bytes, low, || {
                    let mut pixels = decode_image(&part.bytes).map_err(|e| {
                        Error::invalid(format!("image decode failed: {}", e.message()))
                    })?;
                    if low {
                        shrink_to_fit(&mut pixels, LOW_DETAIL_MAX_SIDE);
                    }
                    Ok::<_, Error>(Arc::new(DecodedImage::new(pixels)))
                })?;
                images.push(PromptImage::new(image));
            }
        }
        Ok(images)
    }

    /// The image's encoder rows (`EnsureRows`): its own once set, else the
    /// image cache's, else encoded once (one encode at a time) and kept in
    /// the cache.
    pub fn ensure_rows<'a>(&self, e: &'a PromptImage) -> Result<&'a Arc<ImageRows>> {
        if let Some(rows) = e.rows.get() {
            return Ok(rows);
        }
        let _entry = e.encoding.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(rows) = e.rows.get() {
            return Ok(rows);
        }
        let rows = match self.cache.find_rows(&e.image.digest) {
            Some(rows) if rows.count != e.count => {
                return Err(Error::logic("inkling2: cached image rows do not match the prompt"));
            }
            Some(rows) => rows,
            None => {
                let rows = self.encoder.encode(&e.image.pixels).map_err(|why| {
                    Error::runtime(format!("inkling2: image encoding failed: {why}"))
                })?;
                if rows.count != e.count || rows.dim != ROW_DIM {
                    return Err(Error::logic(
                        "inkling2: image encoder row count does not match the prompt",
                    ));
                }
                let rows = Arc::new(rows);
                self.cache.put_rows(e.image.digest, rows.clone());
                rows
            }
        };
        Ok(e.rows.get_or_init(|| rows))
    }

    /// The image rows inside the prefill chunk `[offset, offset + consumed)`
    /// of the prompt, positions relative to the chunk, encoding images on
    /// first use (`Prefill`'s `InputRows`).
    pub fn input_rows<'a>(
        &self,
        images: &'a [PromptImage],
        offset: usize,
        consumed: usize,
    ) -> Result<Vec<InputRows<'a>>> {
        let mut rows = Vec::new();
        for e in images {
            let lo = e.first.max(offset);
            let hi = (e.first + e.count).min(offset + consumed);
            if lo >= hi {
                continue;
            }
            let image_rows = self.ensure_rows(e)?;
            rows.push(InputRows {
                first: lo - offset,
                count: hi - lo,
                rows: image_rows.rows.slice((lo - e.first) * ROW_DIM..(hi - e.first) * ROW_DIM),
            });
        }
        Ok(rows)
    }

    /// Frees the encoder's workspace (the runner's `Idle`): it grows to the
    /// largest image seen and is needed only while one is encoded.
    pub fn idle(&self) {
        self.encoder.release_workspace();
    }
}

#[cfg(test)]
mod tests {
    use gufo_core::image::Image;
    use gufo_core::text::{ChatMessage, ImagePart};

    use super::*;

    fn image(w: u32, h: u32, shade: u8) -> Arc<DecodedImage> {
        Arc::new(DecodedImage::new(Image {
            width: w,
            height: h,
            pixels: vec![shade; (w * h * 3) as usize],
        }))
    }

    #[test]
    fn token_counts_follow_the_padded_grid() {
        assert_eq!(PromptImage::new(image(40, 28, 0)).count, 1);
        assert_eq!(PromptImage::new(image(640, 480, 0)).count, 192);
        // detail: low of a 1024 x 768 image: 512 x 384 -> 13 x 10 tokens.
        let mut low = Image { width: 1024, height: 768, pixels: vec![5; 1024 * 768 * 3] };
        assert!(shrink_to_fit(&mut low, LOW_DETAIL_MAX_SIDE));
        assert_eq!((low.width, low.height), (512, 384));
        assert_eq!(PromptImage::new(Arc::new(DecodedImage::new(low))).count, 13 * 10);
        // At most 169 rows for any low-detail image.
        assert_eq!(count_tokens(512, 512), 169);
    }

    #[test]
    fn images_take_their_placeholders_in_order() {
        let mut images =
            vec![PromptImage::new(image(80, 40, 1)), PromptImage::new(image(40, 40, 2))];
        assert_eq!(image_counts(&images), vec![2, 1]);
        place_images(&mut images, &[5, 6, 20]).expect("placed");
        assert_eq!((images[0].first, images[1].first), (5, 20));
        let lost = place_images(&mut images, &[5, 6]).expect_err("too few placeholders");
        assert_eq!(lost.message(), "image placeholders lost");
        let left = place_images(&mut images, &[5, 6, 7, 8]).expect_err("too many placeholders");
        assert_eq!(left.message(), "image placeholders left over");
        assert!(place_images(&mut [], &[]).is_ok());
    }

    #[test]
    fn identities_key_pixels_and_positions() {
        let mut a = vec![PromptImage::new(image(40, 40, 1)), PromptImage::new(image(40, 40, 2))];
        place_images(&mut a, &[3, 9]).expect("placed");
        let id = cache_identity("inkling2-vision-v1:ab", &a);
        assert_eq!(id.complete.len(), 32);
        assert_eq!(id.prefixes.len(), 2);
        assert_eq!(
            id.prefixes[0],
            ContinuationInputPrefix { token_count: 3, identity: Vec::new() }
        );
        assert_eq!(id.prefixes[1].token_count, 9);
        // The second image's prefix identity is the digest after the first
        // image.
        let mut h = Sha256::new();
        h.update(b"inkling2-vision-v1:ab");
        h.update(3u64.to_ne_bytes());
        h.update(1u64.to_ne_bytes());
        h.update(a[0].image.digest);
        assert_eq!(id.prefixes[1].identity, h.clone().finalize().to_vec());
        h.update(9u64.to_ne_bytes());
        h.update(1u64.to_ne_bytes());
        h.update(a[1].image.digest);
        assert_eq!(id.complete, h.finalize().to_vec());
        // Another position, pixels or encoder changes the identity.
        let mut moved =
            vec![PromptImage::new(image(40, 40, 1)), PromptImage::new(image(40, 40, 2))];
        place_images(&mut moved, &[3, 10]).expect("placed");
        assert_ne!(cache_identity("inkling2-vision-v1:ab", &moved).complete, id.complete);
        assert_ne!(cache_identity("inkling2-vision-v1:cd", &a).complete, id.complete);
        let mut other =
            vec![PromptImage::new(image(40, 40, 1)), PromptImage::new(image(40, 40, 3))];
        place_images(&mut other, &[3, 9]).expect("placed");
        let other_id = cache_identity("inkling2-vision-v1:ab", &other);
        assert_ne!(other_id.complete, id.complete);
        assert_eq!(other_id.prefixes, id.prefixes);
    }

    #[test]
    fn runners_without_the_projector_refuse_images() {
        let mut request = ChatRequest::default();
        request.messages.push(ChatMessage::default());
        assert!(refuse_images(&request).is_ok());
        request.messages[0].images.push(ImagePart {
            offset: 0,
            bytes: Arc::new(vec![1]),
            detail: ImageDetail::Auto,
        });
        assert_eq!(refuse_images(&request).expect_err("refused").message(), NO_MMPROJ);
    }
}
