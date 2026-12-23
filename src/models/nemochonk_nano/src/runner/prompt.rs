//! The front-end behind the host's runner: tokens, their streamed text, and
//! requests as prompts.

use std::sync::Arc;

use gufo_core::text::{
    ChatRequest, Error, ImagePart, InitialOutputState, ReasoningMarkup, ReasoningTags, Result,
    TextPreparedPrompt, Token, ToolDialect,
};
use gufo_ext_llm::{PromptFormat, Tokenizer};

use crate::text::chat_template::{self, ImageTokens};
use crate::text::gufo_adapter;
use crate::text::tokenizer;
use crate::text::tool_dialect::{self, NemoChonkDialect};
use crate::vision::DecodedImage;

use super::images::{ImageContext, Vision};

pub(crate) struct Text {
    pub tokenizer: tokenizer::Tokenizer,
    /// With the mmproj: images in user and tool messages.
    pub vision: Option<Vision>,
}

impl Text {
    /// An uploaded image. Its detail is ignored, as by Mistral's server:
    /// every image is read at its own size up to 1540 pixels a side.
    fn image(&self, part: &ImagePart) -> Result<Arc<DecodedImage>> {
        let Some(vision) = &self.vision else {
            return Err(Error::invalid("image input requires the model's mmproj (--mmproj)"));
        };
        if part.bytes.is_empty() {
            return Err(Error::invalid("empty image"));
        }
        vision.decoded(&part.bytes)
    }

    /// The request's prompt (`PreparePrompt`). Its images are decoded, as
    /// each one's grid sets its tokens, but not encoded.
    fn prompt(&self, request: &ChatRequest) -> Result<TextPreparedPrompt<ImageContext>> {
        let parts = gufo_adapter::images(request);
        let images = parts.into_iter().map(|part| self.image(part)).collect::<Result<Vec<_>>>()?;
        let grids: Vec<ImageTokens> = images
            .iter()
            .map(|image| ImageTokens { cols: image.grid.cols, rows: image.grid.rows })
            .collect();
        // The template writes <s> itself; nothing is added around it.
        let rendered = gufo_adapter::render(request).map_err(Error::invalid)?;
        let prompt = chat_template::tokenize(&self.tokenizer, &rendered, &grids)
            .map_err(|why| Error::invalid(format!("NemoChonk prompt: {why}")))?;
        let vision = self.vision.as_ref().filter(|_| !images.is_empty());
        let context = vision.map(|vision| vision.context(&images, &prompt.images)).transpose()?;
        Ok(TextPreparedPrompt {
            tokens: prompt.ids,
            context: context.map(Arc::new),
            // The last user turn is mutable framing: a following user turn
            // joins it.
            cache_prefix_tokens: prompt.stable_prefix_tokens,
            // System prompts and tools: the prefix other conversations share.
            shared_prefix_tokens: prompt.shared_prefix_tokens,
        })
    }
}

impl Tokenizer for Text {
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// The token's streamed text: its bytes, with the tool-call controls
    /// spelled as the dialect's markers (`PieceOf`).
    fn token_bytes(&self, token: Token) -> &[u8] {
        let bytes = self.tokenizer.token_bytes(token);
        match std::str::from_utf8(bytes) {
            Ok(text) if text.starts_with('[') => tool_dialect::stream_spelling(text).as_bytes(),
            _ => bytes,
        }
    }

    fn is_stop(&self, token: Token) -> bool {
        self.tokenizer.is_stop(token)
    }

    /// Plain text: spellings of control tokens stay text (stop sequences,
    /// counts).
    fn encode(&self, text: &str) -> Vec<Token> {
        self.tokenizer.encode(text.as_bytes(), false)
    }

    /// Control-token spellings (the reasoning budget's tags) become tokens.
    fn encode_control(&self, text: &str) -> Vec<Token> {
        self.tokenizer.encode(text.as_bytes(), true)
    }
}

impl PromptFormat<ImageContext> for Text {
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(Some(self.prompt(request)?.tokens))
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        gufo_adapter::render(request).map(|rendered| Some(rendered.text())).map_err(Error::invalid)
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<ImageContext>>> {
        self.prompt(request).map(Some)
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        Ok(Some(self.prompt(request)?.tokens.len()))
    }

    /// `[THINK]` and `[/THINK]` are single control tokens.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags {
            start: tool_dialect::THINK_OPEN,
            forced_end: tool_dialect::THINK_CLOSE,
            ends: &[tool_dialect::THINK_CLOSE],
        }
    }

    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup {
            start: tool_dialect::THINK_OPEN,
            end: tool_dialect::THINK_CLOSE,
            model_opens: true,
        }
    }

    /// The model may think again after text (the template renders assistant
    /// content as alternating `[THINK]` blocks and text).
    fn reasoning_repeats(&self) -> bool {
        true
    }

    /// The model opens with `[THINK]` or answers directly; no effort turns
    /// thinking off.
    fn initial_output_state(&self, _request: &ChatRequest) -> InitialOutputState {
        InitialOutputState::Auto
    }

    fn tool_dialect(&self) -> Option<&'static dyn ToolDialect> {
        Some(&NemoChonkDialect)
    }
}
