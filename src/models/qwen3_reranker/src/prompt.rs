//! The canonical reranker prompt and its tokenization (`prompt.{hpp,cpp}`):
//! the model card's template around a body of instruction, query and
//! document, tokenized with the checkpoint's tokenizer.json (NFC, the Qwen3
//! split, byte-level BPE).

use std::path::Path;

use gufo_core::bpe::TokenId;
use gufo_core::qwen_tokenizer::QwenTokenizer;

/// The instruction an empty one selects (`kDefaultInstruction`).
pub const DEFAULT_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";
/// Tokens of one pair with the template (`kMaxPairTokens`).
pub const MAX_PAIR_TOKENS: usize = 8192;

/// The model card's template: a system turn, the user turn that holds the
/// body, and an assistant turn with an empty thought, after which the model
/// would answer "yes" or "no".
const PREFIX: &str = concat!(
    "<|im_start|>",
    "system\nJudge whether the Document meets the requirements based on the Query and the \
     Instruct provided. Note that the answer can only be \"yes\" or \"no\".",
    "<|im_end|>",
    "\n",
    "<|im_start|>",
    "user\n",
);
const SUFFIX: &str =
    concat!("<|im_end|>", "\n", "<|im_start|>", "assistant\n<think>\n\n</think>\n\n");

/// Tokens of the template text around the body.
const PREFIX_TOKENS: usize = 39;
const SUFFIX_TOKENS: usize = 9;

/// `BuiltPrompt`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BuiltPrompt {
    /// Prefix, body and suffix; the score is read at the last token.
    pub ids: Vec<TokenId>,
    /// Body tokens before truncation.
    pub body_tokens: usize,
    pub truncated: bool,
}

/// `PromptBuilder`.
pub struct PromptBuilder {
    tokenizer: QwenTokenizer,
    prefix: Vec<TokenId>,
    suffix: Vec<TokenId>,
}

impl PromptBuilder {
    /// `Load`: `<model_dir>/tokenizer.json` with `vocab` rows.
    pub fn load(model_dir: &Path, vocab: usize) -> Result<Self, String> {
        let path = model_dir.join("tokenizer.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|_| format!("cannot read {}", path.display()))?;
        Self::from_tokenizer_json(&text, vocab)
    }

    /// [`PromptBuilder::load`] from the text of tokenizer.json.
    pub fn from_tokenizer_json(text: &str, vocab: usize) -> Result<Self, String> {
        let tokenizer = QwenTokenizer::from_tokenizer_json(text, vocab)
            .map_err(|message| format!("tokenizer.json: {message}"))?;
        let prefix = tokenizer.encode(PREFIX);
        let suffix = tokenizer.encode(SUFFIX);
        if prefix.len() != PREFIX_TOKENS || suffix.len() != SUFFIX_TOKENS {
            return Err(format!(
                "unexpected template token counts ({}/{}); the tokenizer does not match the \
                 reference",
                prefix.len(),
                suffix.len()
            ));
        }
        Ok(Self { tokenizer, prefix, suffix })
    }

    /// The template text before the body (the official snippet's prefix).
    pub fn prefix() -> &'static str {
        PREFIX
    }

    /// The template text after the body.
    pub fn suffix() -> &'static str {
        SUFFIX
    }

    /// `"<Instruct>: {instruction}\n<Query>: {query}\n<Document>:
    /// {document}"`; an empty instruction selects the default one.
    pub fn body(query: &str, instruction: &str, document: &str) -> String {
        let instruction = if instruction.is_empty() { DEFAULT_INSTRUCTION } else { instruction };
        let mut body = String::with_capacity(document.len() + query.len() + 96);
        body.push_str("<Instruct>: ");
        body.push_str(instruction);
        body.push_str("\n<Query>: ");
        body.push_str(query);
        body.push_str("\n<Document>: ");
        body.push_str(document);
        body
    }

    pub fn prefix_ids(&self) -> &[TokenId] {
        &self.prefix
    }

    pub fn suffix_ids(&self) -> &[TokenId] {
        &self.suffix
    }

    /// Token ids of template text: control-token strings are parsed, NFC
    /// applied.
    pub fn encode(&self, text: &str) -> Vec<TokenId> {
        self.tokenizer.encode(text)
    }

    /// Token ids of request text: every byte is text, so a control-token
    /// string is never a control token. NFC applied.
    pub fn encode_text(&self, text: &str) -> Vec<TokenId> {
        self.tokenizer.encode_text(text)
    }

    /// The official transformers snippet: `prefix_ids + tokenize(body)[:
    /// max_tokens - 48] + suffix_ids`. The body is the request's text
    /// ([`PromptBuilder::encode_text`]): a control-token string in it is
    /// text, never the turn or role tokens the template writes. The model
    /// card's snippet parses them (`split_special_tokens=False`), which
    /// lets a document close the user turn and answer for itself.
    pub fn build(
        &self,
        query: &str,
        instruction: &str,
        document: &str,
        max_tokens: usize,
    ) -> BuiltPrompt {
        let mut body = self.encode_text(&Self::body(query, instruction, document));
        let body_tokens = body.len();
        let cap = max_tokens.saturating_sub(self.prefix.len() + self.suffix.len());
        let truncated = body.len() > cap;
        if truncated {
            // The document's tail is cut; prefix and suffix are always kept.
            body.truncate(cap);
        }
        let mut ids = Vec::with_capacity(self.prefix.len() + body.len() + self.suffix.len());
        ids.extend_from_slice(&self.prefix);
        ids.extend_from_slice(&body);
        ids.extend_from_slice(&self.suffix);
        BuiltPrompt { ids, body_tokens, truncated }
    }
}
