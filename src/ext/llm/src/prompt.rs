//! Tokenizer and prompt format: an engine returns its own implementations
//! or shared ones.

use gufo_core::json_constraint::{ToolFormat, ToolSyntax};
use gufo_core::text::{
    ChatRequest, Error, InitialOutputState, PromptContext, ReasoningMarkup, ReasoningTags, Result,
    TextPreparedPrompt, Token, ToolDialect,
};

pub trait Tokenizer: Send + Sync {
    fn vocab_size(&self) -> usize;
    /// The token's text bytes; a piece may end inside a UTF-8 sequence.
    fn token_bytes(&self, token: Token) -> &[u8];
    fn is_stop(&self, token: Token) -> bool;
    /// Raw text, with control-token spellings mapped to their special
    /// tokens as the chat template's render does.
    fn encode(&self, text: &str) -> Vec<Token>;
    /// Control text such as `</think>` as the chat template renders it.
    fn encode_control(&self, text: &str) -> Vec<Token> {
        self.encode(text)
    }
}

/// How a model frames a conversation: rendering to tokens, the stable
/// prefix for the cache, the places of images, the reasoning markers and
/// the tool dialect. `C` is the engine's image prompt.
pub trait PromptFormat<C: PromptContext>: Send + Sync {
    /// The conversation through the chat template, tokenized; `None` when the
    /// model has no template.
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>>;

    fn render_prompt(&self, _request: &ChatRequest) -> Result<Option<String>> {
        Ok(None)
    }

    /// The prompt with its images and the snapshot boundary before mutable
    /// assistant framing.
    fn prepare_prompt(&self, request: &ChatRequest) -> Result<Option<TextPreparedPrompt<C>>> {
        if request.messages.iter().any(|m| !m.images.is_empty()) {
            return Err(Error::invalid("model does not support image input"));
        }
        Ok(self.render_and_tokenize(request)?.map(|tokens| TextPreparedPrompt {
            tokens,
            context: None,
            cache_prefix_tokens: 0,
            shared_prefix_tokens: 0,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        if request.messages.iter().any(|m| !m.images.is_empty()) {
            return Err(Error::invalid("model does not support image input"));
        }
        Ok(self.render_and_tokenize(request)?.map(|tokens| tokens.len()))
    }

    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags::default()
    }

    /// Tokens the model writes after the budget's start tag before its
    /// reasoning (Gemma 4's `thought` header): the host widens a request's
    /// reasoning budget by them, so a budget spent inside the header cannot
    /// leave unparsable markup.
    fn reasoning_header_tokens(&self) -> usize {
        0
    }

    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup::default()
    }

    fn reasoning_repeats(&self) -> bool {
        false
    }

    fn reasoning_room_when_off(&self) -> bool {
        true
    }

    fn initial_output_state(&self, _request: &ChatRequest) -> InitialOutputState {
        InitialOutputState::Auto
    }

    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Json
    }

    /// The model's own dialect, for a call syntax [`Self::tool_format`] has
    /// no built-in format for (`TextModelRunner::ToolDialectId`, which
    /// NemoChonk's runner overrides with its registered dialect's identity):
    /// the runner hands it to the server
    /// ([`TextModelRunner::tool_dialect`](gufo_core::text::TextModelRunner::tool_dialect)).
    fn tool_dialect(&self) -> Option<&'static dyn ToolDialect> {
        None
    }

    fn tool_grammar_syntax(&self, _request: &ChatRequest) -> Option<ToolSyntax> {
        None
    }

    fn reasoning_grammar_markers(&self, _request: &ChatRequest) -> Option<ReasoningMarkup> {
        None
    }
}
