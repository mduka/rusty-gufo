//! The serving runner of Gemma 4 (the extension's `runner.cpp`): the
//! engine ([`Gemma4Engine`]) under the host's runner, with the prompt format
//! of the extension's runner: the chat template, images expanded into the
//! sidecar's soft tokens, the stable cache boundary, the thought channel and
//! the `<|tool_call>` dialect.
//!
//! One engine session per cache slot: prefill syncs the session to each
//! step's prefix with the tokens up to the next stop riding along, decoding
//! runs MTP cycles (the drafter, prompt lookup and siblings) or single
//! tokens, and concurrent requests decode in one verification forward.
//! Conversations continue through the component cache with the adapter the
//! engine's inventory gives (with its disk tier); checkpoints persist under
//! the extension's compatibility identity.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf_identity;
use gufo_core::json_constraint::ToolFormat;
use gufo_core::text::{
    ChatRequest, ChatTool, ContinuationInputPrefix, Error, InitialOutputState, PromptContext,
    ReasoningMarkup, ReasoningTags, Result, TextPreparedPrompt, Token, ToolChoice,
};
use gufo_engine_runner::{EngineRunner, EngineSlot, InventoryAdapter};
use gufo_ext_llm::{ImagePrompt, ImageSpan, PromptFormat};

use crate::chat_template::{
    self, CHANNEL_OPEN, ChatOptions, TEMPLATE_ID, THOUGHT_END, THOUGHT_START,
    UNSLOTH_TEMPLATE_SHA256,
};
use crate::draft_policy::{DraftCalibrationScope, DraftPolicy};
use crate::engine::{Model, ModelOptions, Session};
pub use crate::llm_engine::Gemma4Engine;
use crate::provider_options::PrefillWeights;
use crate::tokenizer::TokenId;
use crate::vision_encoder::VisionEncoder;
use crate::vision_prompt::{self, Prompt as VisionPrompt};

/// Each request owns its KV cache (global rows plus the sliding-window ring)
/// and its snapshots; forwards of different requests are serialized
/// (`kStateAbi`).
pub(crate) const STATE_ABI: &str = "gemma4-rocm-session-v1";

/// The runner: the host's runner over the engine.
pub type Gemma4Runner = EngineRunner<Gemma4Engine>;
/// A runner state: the engine's session in its cache slot.
pub type Gemma4State = EngineSlot<Gemma4Engine>;
/// The component-cache adapter the engine's inventory gives.
pub type Gemma4Adapter = InventoryAdapter<Gemma4Engine>;

static NEXT_RUNNER: AtomicU64 = AtomicU64::new(1);

/// What `CreateGemma4TextRunner` takes: the server's options with the
/// provider options parsed.
#[derive(Debug, Clone, PartialEq)]
pub struct RunnerOptions {
    pub model_path: PathBuf,
    /// Zero for the native context.
    pub max_context: u32,
    /// The `gemma4-assistant` drafter (`--speculative mtp --mtp-model`).
    pub mtp_model_path: Option<PathBuf>,
    pub draft_tokens: u32,
    pub min_draft_tokens: u32,
    pub draft_policy: DraftPolicy,
    pub draft_calibration: DraftCalibrationScope,
    pub draft_trace_path: Option<PathBuf>,
    pub prefill_weights: PrefillWeights,
    /// `--mmproj`; without it `mmproj-BF16.gguf` beside the model is used
    /// when present.
    pub vision_model_path: Option<PathBuf>,
    /// Soft tokens per image.
    pub image_tokens: u32,
    /// Fingerprint the artifacts for the disk cache; without them
    /// checkpoints stay in this process.
    pub persistence: bool,
}

impl RunnerOptions {
    /// The engine's options.
    pub fn model_options(&self) -> ModelOptions {
        ModelOptions {
            max_context: self.max_context,
            mtp_model_path: self.mtp_model_path.clone(),
            draft_tokens: self.draft_tokens,
            draft_policy: self.draft_policy,
            min_draft_tokens: self.min_draft_tokens,
            draft_calibration: self.draft_calibration,
            draft_trace_path: self.draft_trace_path.clone(),
            prefill_weights: self.prefill_weights,
            ..ModelOptions::default()
        }
    }
}

/// Whether the model at `path` is a Gemma 4 target GGUF.
pub fn supports(path: &Path) -> bool {
    crate::probe::probe_gemma4(path)
}

fn runtime(message: impl Into<String>) -> Error {
    Error::runtime(message.into())
}

fn has_images(request: &ChatRequest) -> bool {
    request.messages.iter().any(|m| !m.images.is_empty())
}

fn runner_tokens(tokens: &[TokenId]) -> Result<Vec<Token>> {
    tokens
        .iter()
        .map(|&t| Token::try_from(t).map_err(|_| runtime("Gemma 4 produced a negative token ID")))
        .collect()
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The disk cache's compatibility identity (`CompatibilityIdentity`); the
/// adapter appends its layout.
pub fn compatibility_identity(
    artifact_fingerprint: &str,
    mtp_fingerprint: Option<&str>,
    max_context: u32,
    draft_tokens: u32,
    ring: usize,
) -> Result<Vec<u8>> {
    if !is_sha256_hex(artifact_fingerprint) || mtp_fingerprint.is_some_and(|f| !is_sha256_hex(f)) {
        return Err(Error::invalid("Gemma 4 disk cache requires artifact fingerprints"));
    }
    let scheme = gguf_identity::SCHEME;
    let mut identity = format!(
        "schema=gufo-text-continuation-v2\nmodel_kind=gemma4\n\
         artifact_id={scheme}:{artifact_fingerprint}\ntokenizer=embedded-in-artifact\n\
         chat_template={TEMPLATE_ID}\nchat_template_reference_sha256={UNSLOTH_TEMPLATE_SHA256}\n\
         state_abi={STATE_ABI}\npayload_layout=gemma4-rocm-session-snapshot-v{}\n\
         kv_layout=f16-token-major-global+sliding-ring-logical\nsliding_ring_slots={ring}\n\
         context_tokens={max_context}\nposition_policy=absolute-v1\nadapters=none\n",
        Session::SNAPSHOT_PAYLOAD_VERSION
    );
    if let Some(mtp) = mtp_fingerprint {
        identity.push_str(&format!(
            "draft_backend=gemma4-assistant-mtp-v1\ndraft_artifact_id={scheme}:{mtp}\n\
             draft_tokens={draft_tokens}\n"
        ));
    }
    Ok(identity.into_bytes())
}

/// The identity of checkpoints that stay in this process, without artifact
/// fingerprints: the runner instance stands for the loaded model.
pub fn process_identity(runner: u64, max_context: u32, mtp: bool, draft_tokens: u32) -> Vec<u8> {
    format!(
        "schema=gufo-process-text-continuation-v1\nmodel_instance={runner}\n\
         context_tokens={max_context}\nmtp={}\ndraft_max_tokens={draft_tokens}\n",
        u8::from(mtp)
    )
    .into_bytes()
}

/// The tokens of `thought\n` after the channel opener: the host starts a
/// reasoning budget after `<|channel>`, so they would count against it;
/// zero when the tokenizer does not split the markers that way.
fn thought_header_tokens(open: &[TokenId], channel: &[TokenId]) -> usize {
    match channel {
        [opener] if open.len() > 1 && open[0] == *opener => open.len() - 1,
        _ => 0,
    }
}

/// Images of one request (`ImageContext`): they extend the cache identity
/// at their first token, so a prefix ending at or before an image holds only
/// the earlier images.
pub struct ImageContext {
    prompt: Arc<VisionPrompt>,
    spans: Vec<ImageSpan>,
    cache_prefixes: Vec<ContinuationInputPrefix>,
}

impl ImageContext {
    fn new(prompt: VisionPrompt) -> Self {
        let cache_prefixes = prompt
            .images
            .iter()
            .map(|image| ContinuationInputPrefix {
                token_count: image.span.offset as usize,
                identity: prompt.identity_for_prefix(image.span.offset as usize).to_vec(),
            })
            .collect();
        let spans = prompt
            .images
            .iter()
            .map(|image| ImageSpan { offset: image.span.offset, rows: image.span.rows })
            .collect();
        Self { prompt: Arc::new(prompt), spans, cache_prefixes }
    }

    /// The prompt with its images' pixels.
    pub fn prompt(&self) -> &VisionPrompt {
        &self.prompt
    }
}

impl PromptContext for ImageContext {
    fn cache_identity(&self) -> &[u8] {
        &self.prompt.cache_identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.cache_prefixes
    }

    /// `ImageContext::PrefillStop`: before an image or after its closing
    /// token.
    fn prefill_stop(&self, position: usize, up: bool) -> usize {
        crate::text_contract::prefill_stop(Some(&self.prompt), position, up)
    }
}

impl ImagePrompt for ImageContext {
    fn images(&self) -> &[ImageSpan] {
        &self.spans
    }
}

/// Gemma 4's chat template and image expansion as the engine's prompt
/// format.
pub struct Gemma4Prompt {
    model: Arc<Model>,
    vision: Option<Arc<VisionEncoder>>,
    image_tokens: u32,
    max_context: u32,
    /// The tokens of `thought\n` after `<|channel>`.
    thought_header: usize,
}

impl Gemma4Prompt {
    pub(crate) fn new(
        model: Arc<Model>,
        vision: Option<Arc<VisionEncoder>>,
        image_tokens: u32,
        max_context: u32,
    ) -> Self {
        let thought_header =
            thought_header_tokens(&model.tokenize(THOUGHT_START), &model.tokenize(CHANNEL_OPEN));
        Self { model, vision, image_tokens, max_context, thought_header }
    }

    /// `Tools`: none when the request turned tools off.
    fn tools(request: &ChatRequest) -> &[ChatTool] {
        if request.tool_choice == ToolChoice::None { &[] } else { &request.tools }
    }

    /// `Options`.
    fn chat_options(request: &ChatRequest) -> ChatOptions {
        chat_template::resolve_chat_options(&request.reasoning)
    }

    /// The conversation through the chat template; images are rendered as
    /// placeholders.
    fn render(&self, request: &ChatRequest) -> Result<chat_template::RenderedPrompt> {
        let mut offsets = Vec::new();
        chat_template::render(
            &request.messages,
            Self::tools(request),
            &Self::chat_options(request),
            has_images(request).then_some(&mut offsets),
        )
        .map_err(|e| Error::invalid(format!("Gemma 4 chat template: {e}")))
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        runner_tokens(&self.model.tokenize(text))
    }

    fn require_vision(&self) -> Result<&Arc<VisionEncoder>> {
        self.vision
            .as_ref()
            .ok_or_else(|| Error::invalid("image input requires a matching --mmproj BF16 sidecar"))
    }

    /// The prompt with each image expanded into its soft tokens (`Prepare`).
    fn prepare_images(&self, request: &ChatRequest, max_context: u32) -> Result<VisionPrompt> {
        let encoder = self.require_vision()?;
        vision_prompt::prepare(
            self.model.tokenizer(),
            &request.messages,
            Self::tools(request),
            &Self::chat_options(request),
            encoder.identity(),
            max_context,
            self.image_tokens,
        )
    }

    /// `PrepareImagePrompt`.
    fn prepare_image_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<TextPreparedPrompt<ImageContext>> {
        let prompt = self.prepare_images(request, self.max_context)?;
        let tokens = runner_tokens(&prompt.tokens)?;
        let cache_prefix_tokens = prompt.stable_prefix_tokens;
        Ok(TextPreparedPrompt {
            tokens,
            context: Some(Arc::new(ImageContext::new(prompt))),
            cache_prefix_tokens,
            shared_prefix_tokens: 0,
        })
    }
}

impl PromptFormat<ImageContext> for Gemma4Prompt {
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(self.prepare_prompt(request)?.map(|prepared| prepared.tokens))
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        // Images expand into embedding rows, which no text spells.
        if has_images(request) {
            return Ok(None);
        }
        self.render(request).map(|rendered| Some(rendered.text))
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<ImageContext>>> {
        if has_images(request) {
            return self.prepare_image_prompt(request).map(Some);
        }
        let rendered = self.render(request)?;
        let tokens = self.tokenize(&rendered.text)?;
        // The stable prefix is shared by the next turn; the text after it
        // starts with a special token, so it tokenizes apart.
        let mut cache_prefix_tokens = 0;
        if rendered.stable_prefix_offset < rendered.text.len() {
            let suffix = self.tokenize(&rendered.text[rendered.stable_prefix_offset..])?;
            if suffix.len() < tokens.len() && tokens.ends_with(&suffix) {
                cache_prefix_tokens = tokens.len() - suffix.len();
            }
        }
        Ok(Some(TextPreparedPrompt {
            tokens,
            context: None,
            cache_prefix_tokens,
            shared_prefix_tokens: 0,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        if !has_images(request) {
            return Ok(self.prepare_prompt(request)?.map(|p| p.tokens.len()));
        }
        // Generation's CPU image preparation, without encoding. No context
        // limit, so oversized prompts can still be sized.
        Ok(Some(self.prepare_images(request, u32::MAX)?.tokens.len()))
    }

    /// The budget opens on the channel token; without a header length it
    /// would cut the header, so Gemma then declares none.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        if self.thought_header == 0 {
            return ReasoningTags { start: "", forced_end: "", ends: &[] };
        }
        ReasoningTags { start: CHANNEL_OPEN, forced_end: THOUGHT_END, ends: &[THOUGHT_END] }
    }

    /// `CoverThoughtHeader`: the `thought\n` header follows the channel
    /// opener the budget starts at.
    fn reasoning_header_tokens(&self) -> usize {
        self.thought_header
    }

    /// The thought channel the model opens itself (`ReasoningDelimiters`).
    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup { start: THOUGHT_START, end: THOUGHT_END, model_opens: true }
    }

    /// The Gemma 4 extension's rule: a request that turns thinking off keeps
    /// the thought channel closed under a grammar and a budget (Gufo 0.39.0
    /// leaves it open for every runner; Gemma 4's reference predates that).
    fn reasoning_room_when_off(&self) -> bool {
        false
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        let options = Self::chat_options(request);
        if !options.enable_thinking {
            // The prompt closes the thought channel; a repeated block still
            // parses.
            return InitialOutputState::Auto;
        }
        // After a tool response the prompt already opened the thought
        // channel.
        match self.render(request) {
            Ok(rendered) if rendered.text.ends_with(THOUGHT_START) => InitialOutputState::Reasoning,
            _ => InitialOutputState::Auto,
        }
    }

    /// `<|tool_call>call:NAME{...}<tool_call|>`.
    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Gemma4
    }
}

/// The provider's factory (`CreateGemma4TextRunner`): loads the target with
/// its MTP drafter, opens the vision sidecar and, for the disk cache,
/// fingerprints the artifacts.
pub fn load(options: &RunnerOptions) -> Result<Gemma4Runner> {
    if !vision_prompt::is_soft_token_budget(options.image_tokens) {
        return Err(Error::invalid("--image-tokens must be 70, 140, 280, 560 or 1120"));
    }
    if options.mtp_model_path.as_ref().is_some_and(|_| options.draft_tokens == 0) {
        return Err(Error::invalid("Gemma 4 MTP requires --mtp-model and a positive draft limit"));
    }
    let model = Model::load(&options.model_path, options.model_options())
        .map_err(|e| runtime(format!("Failed to create Gemma 4 model: {e}")))?;
    let vision = VisionEncoder::open(
        &options.model_path,
        options.vision_model_path.as_deref(),
        model.config().hidden_size,
    )
    .map_err(|e| runtime(format!("Gemma 4 vision sidecar: {e}")))?
    .map(Arc::new);
    let max_context =
        if options.max_context == 0 { model.max_context() } else { options.max_context };
    if max_context == 0 || max_context > model.max_context() {
        return Err(Error::invalid("Gemma 4 HTTP sessions or context exceed the loaded model"));
    }
    if options.mtp_model_path.is_some() != model.has_mtp() {
        return Err(Error::invalid("Gemma 4 MTP requires a model loaded with its drafter"));
    }
    let identity = if options.persistence {
        let fingerprint = |label: &str, path: &Path| {
            gguf_identity::identity_hex(&[path.to_path_buf()])
                .map_err(|e| runtime(format!("{label} fingerprinting failed: {e}")))
        };
        let artifact = fingerprint("Gemma 4", &options.model_path)?;
        let mtp = match &options.mtp_model_path {
            Some(path) => Some(fingerprint("Gemma 4 MTP", path)?),
            None => None,
        };
        Some(compatibility_identity(
            &artifact,
            mtp.as_deref(),
            max_context,
            model.draft_tokens(),
            model.session_ring_slots(),
        )?)
    } else {
        None
    };
    new(model, max_context, vision, options.image_tokens, identity)
}

/// A runner over a loaded model; the vision sidecar is hashed and uploaded
/// now, so the first image request pays neither (`PrepareVision`).
/// `identity` is the artifacts' compatibility identity
/// ([`compatibility_identity`]); without one, checkpoints stay in this
/// process.
pub fn new(
    model: Arc<Model>,
    max_context: u32,
    vision: Option<Arc<VisionEncoder>>,
    image_tokens: u32,
    identity: Option<Vec<u8>>,
) -> Result<Gemma4Runner> {
    if let Some(encoder) = &vision {
        let _ = encoder.identity();
        encoder
            .upload()
            .map_err(|e| runtime(format!("could not upload the Gemma 4 vision sidecar: {e}")))?;
    }
    let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
    let identity = identity.unwrap_or_else(|| {
        process_identity(id, max_context, model.has_mtp(), model.draft_tokens())
    });
    let engine = Gemma4Engine::new(model, max_context, vision, image_tokens, identity)?;
    Ok(EngineRunner::new(engine))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_thought_header_follows_the_channel_opener() {
        // `<|channel>` `thought` `\n`.
        assert_eq!(thought_header_tokens(&[100, 7, 8], &[100]), 2);
        // A tokenizer that does not split the opener off has no header.
        assert_eq!(thought_header_tokens(&[101, 7], &[100]), 0);
        assert_eq!(thought_header_tokens(&[100], &[100]), 0);
        assert_eq!(thought_header_tokens(&[100, 7], &[100, 9]), 0);
    }

    #[test]
    fn the_compatibility_identity_names_the_artifacts() {
        let artifact = "a".repeat(64);
        let mtp = "b".repeat(64);
        let identity =
            compatibility_identity(&artifact, Some(&mtp), 8192, 15, 2560).expect("identity");
        let text = String::from_utf8(identity).expect("text");
        assert!(text.starts_with("schema=gufo-text-continuation-v2\nmodel_kind=gemma4\n"));
        assert!(text.contains(&format!("artifact_id=gguf-sha256-v1:{artifact}\n")));
        assert!(text.contains("sliding_ring_slots=2560\ncontext_tokens=8192\n"));
        assert!(text.contains(&format!(
            "draft_backend=gemma4-assistant-mtp-v1\ndraft_artifact_id=gguf-sha256-v1:{mtp}\n\
             draft_tokens=15\n"
        )));
        let plain = compatibility_identity(&artifact, None, 8192, 15, 2560).expect("identity");
        assert!(!String::from_utf8(plain).expect("text").contains("draft_"));
        assert!(compatibility_identity("not-a-digest", None, 8192, 15, 2560).is_err());
        assert!(compatibility_identity(&artifact, Some("x"), 8192, 15, 2560).is_err());
    }
}
