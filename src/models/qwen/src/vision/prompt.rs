//! Image prompts (`src/models/qwen/vision/prompt.cpp`): the rendered chat
//! with each `<|image_pad|>` replaced by the image's merged token grid, the
//! interleaved mRoPE layout of those grids, and the cache identity.

use std::sync::Arc;

use gufo_core::bpe::TokenId;
use gufo_core::image::{Image, decode_image};
use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_core::text::{
    ChatMessage, ChatRequest, ChatTool, ContinuationInputPrefix, Error, PromptContext, Result,
    Token, find_placeholder_run,
};
use sha2::{Digest, Sha256};

use super::{Encoder, IMAGE_TOKEN, ImageCache, RESIZE_FACTOR, resize_image};
use crate::chat_template::{
    ChatTemplateOptions, PreparedPrompt, leading_system_tokens, render, render_and_tokenize,
    request_options, request_tools, stable_prefix_tokens,
};

/// An image's language-token grid.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageGrid {
    /// First image-pad token.
    pub offset: u32,
    pub height: u32,
    pub width: u32,
}

/// `RopeLayout::Validate`: non-empty grids, in order, inside the context.
pub fn validate_image_grids(images: &[ImageGrid], max_context: u32) -> Result<(), String> {
    // Every non-overlapping image occupies at least one context position
    //.
    if images.len() > max_context as usize {
        return Err("image grids exceed model context".into());
    }
    let mut previous_end = 0u64;
    for image in images {
        let count = u64::from(image.height) * u64::from(image.width);
        if image.height == 0
            || image.width == 0
            || u64::from(image.offset) < previous_end
            || u64::from(image.offset) + count > u64::from(max_context)
            || max_context > i32::MAX as u32
        {
            return Err("invalid image position layout".into());
        }
        previous_end = u64::from(image.offset) + count;
    }
    Ok(())
}

/// The preprocessing version in the cache identity.
pub(super) const PREPROCESSING: &[u8] = b"qwen38-image-bicubic-rgb8-bf16-v1";

/// A prompt of at least `tokens` longer than the session context. The
/// scheduler rejects a prompt that fills the context, so the longest
/// accepted one is a token shorter.
pub(crate) fn context_exceeded(tokens: usize, max_context: u32) -> Error {
    Error::prompt_too_long(
        tokens,
        (max_context as usize).saturating_sub(1),
        format!(
            "prompt exceeds the {max_context}-token context; increase --context or shorten the \
             conversation"
        ),
    )
}

/// Request-owned position state: enough to restore RoPE without pixels or
/// encoder scratch, so continuation snapshots carry only the grids.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RopeLayout {
    pub images: Vec<ImageGrid>,
}

impl RopeLayout {
    /// The `[T, H, W]` rotary positions of a physical token: image tokens
    /// take their grid row and column from the image's start, later tokens
    /// shift by the images' `max(height, width) - height * width`.
    pub fn position(&self, physical: u32) -> [i32; 3] {
        let mut delta = 0i64;
        for image in &self.images {
            if physical < image.offset {
                break;
            }
            let count = u64::from(image.height) * u64::from(image.width);
            if u64::from(physical - image.offset) < count {
                let start = (i64::from(image.offset) + delta) as i32;
                let index = physical - image.offset;
                return [
                    start,
                    start + (index / image.width) as i32,
                    start + (index % image.width) as i32,
                ];
            }
            delta += i64::from(image.height.max(image.width)) - count as i64;
        }
        let value = (i64::from(physical) + delta) as i32;
        [value; 3]
    }

    /// The shift of every token after the last image.
    pub fn delta(&self) -> i32 {
        let end = self.prefix_length();
        self.position(end)[0] - end as i32
    }

    /// The tokens up to the end of the last image.
    pub fn prefix_length(&self) -> u32 {
        self.images.last().map_or(0, |last| last.offset + last.height * last.width)
    }

    /// The images contributing at least one embedding to the first
    /// `token_count` tokens.
    pub fn prefix(&self, token_count: u32) -> RopeLayout {
        RopeLayout {
            images: self
                .images
                .iter()
                .take_while(|image| image.offset < token_count)
                .copied()
                .collect(),
        }
    }

    pub fn validate(&self, max_context: u32) -> Result<()> {
        validate_image_grids(&self.images, max_context).map_err(Error::invalid)
    }
}

/// A resized RGB8 image and its grid; the encoder repeats it temporally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedImage {
    /// Resized RGB8, shared with the runner's [`ImageCache`].
    pub pixels: Arc<Image>,
    pub grid: ImageGrid,
    /// The cache identity of the prompt through this image.
    pub prefix_identity: [u8; 32],
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prompt {
    pub tokens: Vec<TokenId>,
    /// The tokens an interrupted assistant followed by a user turn leaves
    /// unchanged.
    pub stable_prefix_tokens: usize,
    /// The end of the leading system turns new conversations repeat, or 0.
    pub shared_prefix_tokens: usize,
    pub rope: RopeLayout,
    pub images: Vec<Arc<PreparedImage>>,
    /// SHA-256 over the decoded pixels, their grids, the preprocessing
    /// version and the encoder identity; empty without images. The tokens
    /// remain a separate key.
    pub cache_identity: Vec<u8>,
    /// The encoder identity `cache_identity` starts with; empty without
    /// images.
    pub encoder_identity: String,
}

impl Prompt {
    /// The cache identity of the first `token_count` tokens: that of the
    /// last image they reach, empty before the first.
    pub fn identity_for_prefix(&self, token_count: usize) -> &[u8] {
        self.images
            .iter()
            .rev()
            .find(|image| (image.grid.offset as usize) < token_count)
            .map_or(&[], |image| &image.prefix_identity)
    }
}

/// The cache identity's start: the preprocessing version and the encoder
/// identity (`StartIdentity`).
fn start_identity(encoder_identity: &str) -> Sha256 {
    let mut identity = Sha256::new();
    identity.update(PREPROCESSING);
    identity.update(encoder_identity.as_bytes());
    identity
}

/// An image's placement and pixels in the cache identity (`HashImage`).
fn hash_image(identity: &mut Sha256, grid: &ImageGrid, pixels: &Image) {
    for value in [grid.offset, grid.height, grid.width] {
        identity.update(value.to_le_bytes());
    }
    identity.update(&pixels.pixels);
}

/// Renders and tokenizes `messages`, decoding and resizing every image.
/// `encoder_identity` is empty without a vision encoder, which only a
/// text-only conversation accepts.
pub fn prepare(
    tokenizer: &QwenTokenizer,
    messages: &[ChatMessage],
    tools: &[ChatTool],
    options: &ChatTemplateOptions,
    encoder_identity: &str,
    max_context: u32,
    image_cache: Option<&ImageCache>,
) -> Result<Prompt> {
    let rendered = render(messages, tools, options).map_err(Error::invalid)?;
    let text = rendered.text.as_str();
    let mut prompt = Prompt::default();
    let append = |prompt: &mut Prompt, begin: usize, end: usize| -> Result<()> {
        let tokens = rendered.encode(tokenizer, begin, end);
        if tokens.len() > max_context as usize - prompt.tokens.len() {
            // Tokenization stops at the first part that overflows, so the
            // count is a lower bound.
            return Err(context_exceeded(prompt.tokens.len() + tokens.len(), max_context));
        }
        prompt.tokens.extend_from_slice(&tokens);
        Ok(())
    };
    let mut identity = start_identity(encoder_identity);
    let mut cursor = 0;
    let mut offsets = rendered.image_offsets.iter();
    // Qwen4 may render tool results in another order; the images follow it
    // (Gufo #1742).
    let ordered: Vec<&ChatMessage> = if rendered.message_order.is_empty() {
        messages.iter().collect()
    } else {
        rendered.message_order.iter().map(|&index| &messages[index]).collect()
    };
    for image in ordered.iter().flat_map(|message| &message.images) {
        if encoder_identity.is_empty() {
            return Err(Error::invalid("image input requires the model's matching mmproj"));
        }
        let &offset = offsets.next().ok_or_else(|| Error::logic("image rendering lost a part"))?;
        append(&mut prompt, cursor, offset)?;
        let pixels = match image_cache {
            Some(cache) => cache.get(&image.bytes, image.detail)?,
            None => Arc::new(resize_image(&decode_image(&image.bytes)?, image.detail)?),
        };
        let grid = ImageGrid {
            offset: prompt.tokens.len() as u32,
            height: pixels.height / RESIZE_FACTOR,
            width: pixels.width / RESIZE_FACTOR,
        };
        let count = grid.height as usize * grid.width as usize;
        if count > max_context as usize - prompt.tokens.len() {
            return Err(Error::prompt_too_long(
                prompt.tokens.len() + count,
                (max_context as usize).saturating_sub(1),
                "image tokens exceed model context",
            ));
        }
        hash_image(&mut identity, &grid, &pixels);
        prompt.tokens.resize(prompt.tokens.len() + count, IMAGE_TOKEN);
        prompt.rope.images.push(grid);
        prompt.images.push(Arc::new(PreparedImage {
            pixels,
            grid,
            prefix_identity: identity.clone().finalize().into(),
        }));
        cursor = offset + "<|image_pad|>".len();
    }
    if offsets.next().is_some() {
        return Err(Error::logic("image rendering added an unexpected part"));
    }
    append(&mut prompt, cursor, text.len())?;
    prompt.stable_prefix_tokens = stable_prefix_tokens(tokenizer, &rendered, &prompt.tokens)?;
    prompt.shared_prefix_tokens = leading_system_tokens(tokenizer, &prompt.tokens);
    prompt.rope.validate(max_context)?;
    if !prompt.images.is_empty() {
        prompt.cache_identity = identity.finalize().to_vec();
        prompt.encoder_identity = encoder_identity.to_owned();
    }
    Ok(prompt)
}

/// `prompt` for `tokens`, another tokenization of its text that keeps its
/// first `common` tokens and continues with its tokens from `seam` on at
/// `aligned_seam` (`Realign`, Gufo #1539, #1610): images after the seam
/// move, images inside `[common, seam)` move in order to the image-pad runs
/// `tokens` holds there, and the cache identity follows them. `None` when
/// an image straddles `common` or `seam`, or its pads are not found.
pub fn realign(
    prompt: &Prompt,
    tokens: &[TokenId],
    common: usize,
    seam: usize,
    aligned_seam: usize,
) -> Option<Prompt> {
    let shift = |position: usize| {
        if position >= seam { position - seam + aligned_seam } else { position }
    };
    let mut out = Prompt {
        tokens: tokens.to_vec(),
        stable_prefix_tokens: shift(prompt.stable_prefix_tokens),
        shared_prefix_tokens: if prompt.shared_prefix_tokens < seam {
            prompt.shared_prefix_tokens
        } else {
            0
        },
        encoder_identity: prompt.encoder_identity.clone(),
        ..Prompt::default()
    };
    let mut identity = start_identity(&prompt.encoder_identity);
    // Where the next replaced image's pads may begin.
    let mut from = common;
    for image in &prompt.images {
        let mut grid = image.grid;
        let offset = grid.offset as usize;
        let count = grid.height as usize * grid.width as usize;
        if offset + count > common && offset < seam {
            if offset < common || offset + count > seam {
                return None;
            }
            let at = find_placeholder_run(tokens.get(..aligned_seam)?, from, IMAGE_TOKEN, count)?;
            grid.offset = at as u32;
            from = at + count;
        } else {
            grid.offset = shift(offset) as u32;
        }
        hash_image(&mut identity, &grid, &image.pixels);
        out.rope.images.push(grid);
        out.images.push(Arc::new(PreparedImage {
            pixels: Arc::clone(&image.pixels),
            grid,
            prefix_identity: identity.clone().finalize().into(),
        }));
    }
    if !out.images.is_empty() {
        out.cache_identity = identity.finalize().to_vec();
    }
    Some(out)
}

/// A request's image prompt as the serving prompt context
/// (`QwenImageContext`); its identity joins the tokens as cache key.
#[derive(Debug)]
pub struct ImageContext {
    pub prompt: Arc<Prompt>,
    /// The identity of the prompt before each image, so an appended image
    /// keeps the checkpoints of the earlier text and images.
    pub cache_prefixes: Vec<ContinuationInputPrefix>,
}

impl ImageContext {
    pub fn new(prompt: Arc<Prompt>) -> Self {
        let cache_prefixes = prompt
            .images
            .iter()
            .map(|image| {
                let offset = image.grid.offset as usize;
                ContinuationInputPrefix {
                    token_count: offset,
                    identity: prompt.identity_for_prefix(offset).to_vec(),
                }
            })
            .collect();
        Self { prompt, cache_prefixes }
    }
}

impl PromptContext for ImageContext {
    fn cache_identity(&self) -> &[u8] {
        &self.prompt.cache_identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.cache_prefixes
    }

    /// The images move with the rewritten tokens ([`realign`]).
    fn realigned(
        &self,
        tokens: &[Token],
        common: usize,
        seam: usize,
        aligned_seam: usize,
    ) -> Option<Self> {
        let moved = realign(&self.prompt, tokens, common, seam, aligned_seam)?;
        Some(Self::new(Arc::new(moved)))
    }
}

/// `PrepareQwenPrompt` (`src/cli/serve/inference_backend.cpp`): the tokens,
/// the snapshot boundary before the generation suffix, and the image
/// context when the request has images. The sidecar identity enters only
/// for requests with images.
pub fn prepare_request(
    tokenizer: &QwenTokenizer,
    request: &ChatRequest,
    encoder: Option<&Encoder>,
    max_context: u32,
    image_cache: &ImageCache,
) -> Result<(PreparedPrompt, Option<Arc<ImageContext>>)> {
    prepare_request_with(
        tokenizer,
        request,
        &request_options(request, max_context),
        encoder,
        max_context,
        image_cache,
    )
}

/// [`prepare_request`] with the template options of the model's dialect
/// ([`crate::chat_template::request_options_for`]).
pub fn prepare_request_with(
    tokenizer: &QwenTokenizer,
    request: &ChatRequest,
    options: &ChatTemplateOptions,
    encoder: Option<&Encoder>,
    max_context: u32,
    image_cache: &ImageCache,
) -> Result<(PreparedPrompt, Option<Arc<ImageContext>>)> {
    let has_images = request.messages.iter().any(|m| !m.images.is_empty());
    let identity = match encoder {
        Some(encoder) if has_images => encoder.identity(),
        _ => "",
    };
    let prompt = prepare(
        tokenizer,
        &request.messages,
        request_tools(request),
        options,
        identity,
        max_context,
        // A request that opts out of the prompt cache leaves no images
        // behind either.
        request.cache_prompt.then_some(image_cache),
    )?;
    let cache_prefix_tokens = prompt.stable_prefix_tokens;
    let shared_prefix_tokens = prompt.shared_prefix_tokens;
    let tokens = prompt.tokens.clone();
    let context =
        (!prompt.images.is_empty()).then(|| Arc::new(ImageContext::new(Arc::new(prompt))));
    Ok((PreparedPrompt { tokens, cache_prefix_tokens, shared_prefix_tokens }, context))
}

/// `CountQwenPromptTokens`: the prompt
/// tokens of `request` as generation prepares them, without admission to
/// an execution context, the vision encoder or the image cache. Images take
/// generation's resizing, token expansion and projector check; only the
/// layout's signed position limit applies, so a client can size a prompt
/// longer than the context before trimming it. `None` when the template
/// does not render.
pub fn count_request_tokens(
    tokenizer: &QwenTokenizer,
    request: &ChatRequest,
    encoder: Option<&Encoder>,
    max_context: u32,
) -> Result<Option<usize>> {
    count_request_tokens_with(tokenizer, request, &request_options(request, max_context), encoder)
}

/// [`count_request_tokens`] with the template options of the model's
/// dialect ([`crate::chat_template::request_options_for`]).
pub fn count_request_tokens_with(
    tokenizer: &QwenTokenizer,
    request: &ChatRequest,
    options: &ChatTemplateOptions,
    encoder: Option<&Encoder>,
) -> Result<Option<usize>> {
    let tools = request_tools(request);
    if request.messages.iter().all(|m| m.images.is_empty()) {
        return Ok(render_and_tokenize(tokenizer, &request.messages, tools, options)
            .ok()
            .map(|tokens| tokens.len()));
    }
    let identity = encoder.map_or("", Encoder::identity);
    let prompt =
        prepare(tokenizer, &request.messages, tools, options, identity, i32::MAX as u32, None)?;
    Ok(Some(prompt.tokens.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_continue_after_image_grids() {
        // Tokens 0..2 text, a 2x3 grid at 2, then text.
        let layout = RopeLayout { images: vec![ImageGrid { offset: 2, height: 2, width: 3 }] };
        assert_eq!(layout.position(1), [1, 1, 1]);
        assert_eq!(layout.position(2), [2, 2, 2]);
        assert_eq!(layout.position(4), [2, 2, 4]);
        assert_eq!(layout.position(5), [2, 3, 2]);
        assert_eq!(layout.prefix_length(), 8);
        // After the grid: 8 + (max(2, 3) - 6) = 5.
        assert_eq!(layout.position(8), [5, 5, 5]);
        assert_eq!(layout.delta(), -3);
        assert_eq!(RopeLayout::default().delta(), 0);
    }

    #[test]
    fn prefixes_keep_the_images_they_consumed() {
        let grid = |offset, height, width| ImageGrid { offset, height, width };
        let layout = RopeLayout { images: vec![grid(5, 2, 3), grid(15, 3, 2)] };
        assert!(layout.prefix(5).images.is_empty());
        assert_eq!(layout.prefix(6).images.len(), 1);
        assert_eq!(layout.prefix(15).images.len(), 1);
        assert_eq!(layout.prefix(16), layout);
        for count in 0..32 {
            let prefix = layout.prefix(count);
            for token in 0..count {
                assert_eq!(prefix.position(token), layout.position(token));
            }
        }
        let image = |grid, fill| {
            Arc::new(PreparedImage {
                pixels: Arc::new(Image::new(32, 32, vec![0; 32 * 32 * 3]).unwrap()),
                grid,
                prefix_identity: [fill; 32],
            })
        };
        let prompt = Prompt {
            images: vec![image(layout.images[0], 1), image(layout.images[1], 2)],
            ..Prompt::default()
        };
        assert!(prompt.identity_for_prefix(5).is_empty());
        assert_eq!(prompt.identity_for_prefix(6), [1; 32]);
        assert_eq!(prompt.identity_for_prefix(15), [1; 32]);
        assert_eq!(prompt.identity_for_prefix(16), [2; 32]);
        // Each image's boundary carries the identity of what precedes it.
        let context = ImageContext::new(Arc::new(prompt));
        assert_eq!(
            context.cache_prefixes,
            [
                ContinuationInputPrefix { token_count: 5, identity: Vec::new() },
                ContinuationInputPrefix { token_count: 15, identity: vec![1; 32] },
            ]
        );
    }
}
