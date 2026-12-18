//! The Qwen chat template, image prompts and tokenizer as the LLM contract
//! (`gufo-ext-llm`) sees them: what the Qwen engines share around their
//! passes. A Qwen engine encodes a prompt's images inside the passes that
//! reach them, as the C++ runners do, so the host sees no image spans: the
//! prompt context only travels with the request.

use std::convert::Infallible;
use std::sync::Arc;

use gufo_core::json_constraint::ToolFormat;
use gufo_core::qwen_tokenizer::{QwenTokenizer, StopTokens};
use gufo_core::text::{
    ChatRequest, ContinuationInputPrefix, Error, InitialOutputState, PromptContext, ReasoningTags,
    Result, TextPreparedPrompt, Token,
};
use gufo_ext_llm::{Encode, ImageInput, ImagePrompt, ImageSpan, PromptFormat, Tokenizer};

use crate::chat_template::{
    ChatTemplateOptions, Dialect, render_and_tokenize, render_request_for, request_options_for,
    request_tools,
};
use crate::vision::{
    Encoder, ImageCache, ImageContext, count_request_tokens_with, prepare_request_with,
};

/// A request's image prompt ([`ImageContext`]) as an engine's prompt
/// context: the same cache identities and prefill stops. The second field
/// says whether its images move when the host rewrites a replayed answer to
/// a live frontier's tokens ([`QwenPromptFormat::realigning_images`]).
#[derive(Clone)]
pub struct QwenPrompt(pub Arc<ImageContext>, bool);

impl PromptContext for QwenPrompt {
    fn cache_identity(&self) -> &[u8] {
        self.0.cache_identity()
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        self.0.cache_prefixes()
    }

    fn cache_identity_for(&self, token_count: usize) -> &[u8] {
        self.0.cache_identity_for(token_count)
    }

    fn prefill_stop(&self, position: usize, up: bool) -> usize {
        self.0.prefill_stop(position, up)
    }

    fn tokenization_independent(&self) -> bool {
        self.0.tokenization_independent()
    }

    fn realigned(
        &self,
        tokens: &[Token],
        common: usize,
        seam: usize,
        aligned_seam: usize,
    ) -> Option<Self> {
        if !self.1 {
            return None;
        }
        let moved = self.0.realigned(tokens, common, seam, aligned_seam)?;
        Some(Self(Arc::new(moved), true))
    }
}

/// The passes encode the images: the host sees none.
impl ImagePrompt for QwenPrompt {
    fn images(&self) -> &[ImageSpan] {
        &[]
    }
}

/// The image input of a Qwen engine loaded with its vision sidecar: the
/// prompt context carries the images to the session, whose passes encode
/// them (`ConfigureVision`).
pub struct QwenImages;

impl ImageInput for QwenImages {
    type Prompt = QwenPrompt;
    type Job = Infallible;
    type Embedding = Infallible;

    fn begin_encode(
        &self,
        _prompt: &QwenPrompt,
        _image: usize,
        _yields: bool,
    ) -> Result<Encode<Infallible, Infallible>> {
        Err(Error::logic("Qwen encodes images inside its passes"))
    }

    fn resume_encode(&self, job: Infallible) -> Result<Encode<Infallible, Infallible>> {
        match job {}
    }
}

/// The Qwen tokenizer with every token's bytes laid out once, as
/// [`QwenTokenizer::decode`] spells a token alone, so pieces need no
/// allocation.
pub struct QwenTokens {
    tokenizer: Arc<QwenTokenizer>,
    stops: StopTokens,
    bytes: Vec<u8>,
    /// Where each token's piece ends in `bytes`.
    ends: Vec<u32>,
}

impl QwenTokens {
    /// The token table of `tokenizer`, which the prompt format may share
    /// ([`QwenPromptFormat::new`]).
    pub fn new(tokenizer: Arc<QwenTokenizer>) -> Self {
        let vocab = tokenizer.vocab_size();
        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(vocab);
        for token in 0..vocab {
            bytes.extend_from_slice(&tokenizer.decode(&[token as Token]));
            ends.push(bytes.len() as u32);
        }
        let stops = tokenizer.stop_tokens();
        Self { tokenizer, stops, bytes, ends }
    }

    pub fn tokenizer(&self) -> &QwenTokenizer {
        &self.tokenizer
    }

    pub fn stop_tokens(&self) -> StopTokens {
        self.stops
    }
}

impl Tokenizer for QwenTokens {
    fn vocab_size(&self) -> usize {
        self.ends.len()
    }

    /// Empty past the vocabulary, as [`QwenTokenizer::decode`].
    fn token_bytes(&self, token: Token) -> &[u8] {
        let i = token as usize;
        let Some(&end) = self.ends.get(i) else {
            return &[];
        };
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.bytes[start..end as usize]
    }

    fn is_stop(&self, token: Token) -> bool {
        self.stops.contains(token)
    }

    fn encode(&self, text: &str) -> Vec<Token> {
        self.tokenizer.encode(text)
    }
}

/// The Qwen chat template of `dialect` with the vision sidecar's image
/// prompts (`PrepareQwenPrompt`), the `<think>` budget tags of llama.cpp's
/// Qwen3-Coder format and the `<tool_call>` dialect.
pub struct QwenPromptFormat {
    tokenizer: Arc<QwenTokenizer>,
    dialect: Dialect,
    vision: Option<Arc<Encoder>>,
    /// Decoded and resized images of earlier requests.
    image_cache: ImageCache,
    max_context: u32,
    /// The prompt contexts move their images ([`Self::realigning_images`]).
    realigns: bool,
}

impl QwenPromptFormat {
    pub fn new(
        tokenizer: Arc<QwenTokenizer>,
        dialect: Dialect,
        vision: Option<Arc<Encoder>>,
        max_context: u32,
    ) -> Self {
        Self {
            tokenizer,
            dialect,
            vision,
            image_cache: ImageCache::default(),
            max_context,
            realigns: false,
        }
    }

    /// Prompt contexts that move their images when the host rewrites a
    /// replayed answer to the tokens a live frontier sampled
    /// ([`PromptContext::realigned`], Gufo #1610): the runners of Gufo's
    /// own Qwen models do. Without it a prompt with images keeps its
    /// rendered tokens, as the default context of an extension does.
    pub fn realigning_images(mut self) -> Self {
        self.realigns = true;
        self
    }

    /// The template options of `request` in the model's dialect.
    fn options(&self, request: &ChatRequest) -> ChatTemplateOptions {
        request_options_for(self.dialect, request, self.max_context)
    }
}

impl PromptFormat<QwenPrompt> for QwenPromptFormat {
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(render_and_tokenize(
            &self.tokenizer,
            &request.messages,
            request_tools(request),
            &self.options(request),
        )
        .ok())
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        render_request_for(self.dialect, request, self.max_context)
            .map(Some)
            .map_err(Error::invalid)
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<QwenPrompt>>> {
        let (prepared, context) = prepare_request_with(
            &self.tokenizer,
            request,
            &self.options(request),
            self.vision.as_deref(),
            self.max_context,
            &self.image_cache,
        )?;
        Ok(Some(TextPreparedPrompt {
            tokens: prepared.tokens,
            context: context.map(|context| Arc::new(QwenPrompt(context, self.realigns))),
            cache_prefix_tokens: prepared.cache_prefix_tokens,
            shared_prefix_tokens: prepared.shared_prefix_tokens,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        count_request_tokens_with(
            &self.tokenizer,
            request,
            &self.options(request),
            self.vision.as_deref(),
        )
    }

    /// llama.cpp's Qwen3-Coder format forces `\n</think>` and also ends
    /// reasoning at a tool call.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags {
            start: "<think>",
            forced_end: "\n</think>",
            ends: &["</think>", "<tool_call>"],
        }
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        if self.options(request).enable_thinking {
            InitialOutputState::Reasoning
        } else {
            InitialOutputState::Content
        }
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Qwen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_context_keeps_the_image_identities_and_shows_no_images() {
        let context = ImageContext {
            prompt: Arc::new(crate::vision::Prompt::default()),
            cache_prefixes: vec![ContinuationInputPrefix { token_count: 3, identity: vec![7; 4] }],
        };
        let prompt = QwenPrompt(Arc::new(context), true);
        assert_eq!(prompt.cache_prefixes().len(), 1);
        assert_eq!(prompt.cache_identity_for(2), prompt.0.cache_identity_for(2));
        assert_eq!(prompt.prefill_stop(5, true), 5);
        assert!(prompt.images().is_empty());
        // Only the contexts of a realigning format move their images.
        assert!(prompt.realigned(&[], 0, 0, 0).is_some());
        assert!(QwenPrompt(Arc::clone(&prompt.0), false).realigned(&[], 0, 0, 0).is_none());
    }
}
