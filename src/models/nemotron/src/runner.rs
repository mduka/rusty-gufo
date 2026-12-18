//! The serving runner of Nemotron 3.5 Bolt: the engine
//! ([`NemotronEngine`]) under the host's runner, with the prompt format of
//! the extension's runner (`runner.cpp`): NVIDIA's chat template, images
//! through NVIDIA's vision projector, and the stable cache boundary.
//!
//! One engine session per cache slot: chunked prefill, split into layer
//! groups beside decoding sessions, one decode step per token or one
//! LiLiCorr draft-and-verify round. Continuations go through the component
//! cache with the adapter the engine's inventory gives (with its disk
//! tier); Mamba states cannot rewind, so a checkpoint is captured where the
//! frontier stands.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_core::gguf_identity;
use gufo_core::json_constraint::ToolFormat;
use gufo_core::sampling::TokenId;
use gufo_core::text::{
    self, ChatRequest, ChatRole, ContinuationInputPrefix, Error, InitialOutputState, PromptContext,
    ReasoningTags, Result, TextPreparedPrompt, Token, ToolChoice,
};
use gufo_engine_runner::{EngineRunner, EngineSlot, InventoryAdapter};
use gufo_ext_llm::{ImagePrompt, ImageSpan, PromptFormat};

use crate::chat_template::{
    self, ChatMessage, ChatTool, ChatToolArgument, ChatToolCall, ContentSpan,
};
use crate::engine::{Model, ModelOptions};
pub use crate::llm_engine::NemotronEngine;
use crate::vision_encoder::{VisionEncoder, VisionEncoderOptions};
use crate::vision_gemm::VisionOperand;
use crate::vision_prompt::{
    ImageFraming, VisionInput, VisionPrompt, expand_images, find_image_framing,
};

/// The model ID clients name (the extension's descriptor).
pub const MODEL_ID: &str = "nemotron-3.5-bolt";

/// The layout of a session's state (`kStateAbi`).
pub(crate) const STATE_ABI: &str = "nemotron-h/state/v1;kv=f16;mamba=f32;chunk=2048";

/// The runner: the host's runner over the engine.
pub type NemotronRunner = EngineRunner<NemotronEngine>;
/// A runner state: the engine's session in its cache slot.
pub type NemotronState = EngineSlot<NemotronEngine>;
/// The component-cache adapter the engine's inventory gives.
pub type NemotronAdapter = InventoryAdapter<NemotronEngine>;

pub struct RunnerOptions {
    pub model_path: PathBuf,
    /// Zero for the native context.
    pub max_context: u32,
    /// NVIDIA's LiLiCorr drafter; `None` decodes one token per step.
    pub draft_model_path: Option<PathBuf>,
    /// At most this many drafts per round, bounded by the drafter's slots.
    pub max_draft_tokens: u32,
    /// NVIDIA's vision projector (`--mmproj`); `None` refuses images.
    pub vision_model_path: Option<PathBuf>,
    /// Checkpoints go to a disk cache: their identity names the GGUF files'
    /// contents instead of this process's model.
    pub persistence: bool,
}

/// The compatibility identity of continuations of `artifact` (and the
/// drafter `drafter`, when one is loaded) at `context` tokens, as the
/// extension's runner writes it: the fingerprints are `gguf-sha256-v1`
/// digests in lowercase hex.
pub fn persistent_identity(context: u32, artifact: &str, drafter: Option<&str>) -> Result<Vec<u8>> {
    let valid = |fingerprint: &str| {
        fingerprint.len() == 64
            && fingerprint.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    if !valid(artifact) || drafter.is_some_and(|d| !valid(d)) {
        return Err(Error::invalid("invalid Nemotron artifact fingerprint"));
    }
    let scheme = gguf_identity::SCHEME;
    let drafter = match drafter {
        Some(fingerprint) => format!("{scheme}:{fingerprint}"),
        None => "none".into(),
    };
    Ok(format!(
        "schema=gufo-text-continuation-v2\nmodel_kind=nemotron-h\n\
         artifact_id={scheme}:{artifact}\nstate_abi={STATE_ABI}\n\
         tokenizer=nemotron-byte-bpe-v1\nchat_template=nemotron-3.5-v1\n\
         context_tokens={context}\ndrafter={drafter}\n"
    )
    .into_bytes())
}

/// Whether the model at `path` is a Nemotron-H MoE (`nemotron_h_moe`)
/// artifact this runtime supports.
pub fn supports(path: &Path) -> bool {
    crate::probe::probe_bolt(path)
}

/// The provider's factory (`CreateNemotronTextRunner`): loads the trunk,
/// the LiLiCorr drafter and the vision projector.
pub fn load(options: &RunnerOptions) -> Result<NemotronRunner> {
    let mut model =
        Model::load(&options.model_path, ModelOptions { max_context: options.max_context })
            .map_err(Error::runtime)?;
    let context = model.max_context();
    if context < 2 {
        return Err(Error::invalid("Nemotron needs a context of at least two tokens"));
    }
    if let Some(path) = &options.draft_model_path {
        model.load_drafter(path).map_err(Error::runtime)?;
    }
    let model = Arc::new(model);
    // NVIDIA's vision projector, with its matrix-product algorithms chosen
    // now rather than during the first images.
    let vision = match &options.vision_model_path {
        Some(path) => {
            let encoder =
                VisionEncoder::load(path, model.config(), VisionEncoderOptions::default())
                    .map_err(Error::runtime)?;
            encoder.prepare().map_err(Error::runtime)?;
            Some(Arc::new(encoder))
        }
        None => None,
    };
    let mut engine =
        NemotronEngine::new(Arc::clone(&model), context, options.max_draft_tokens, vision)?;
    if options.persistence {
        // `Fingerprint`: the contents of each GGUF file.
        let fingerprint = |path: &Path| {
            gguf_identity::identity_hex(&[path.to_path_buf()])
                .map_err(|e| Error::runtime(format!("Nemotron fingerprinting failed: {e}")))
        };
        let artifact = fingerprint(&options.model_path)?;
        let drafter = match (&options.draft_model_path, model.drafter()) {
            (Some(path), Some(_)) => Some(fingerprint(path)?),
            _ => None,
        };
        engine.set_persistent_identity(&artifact, drafter.as_deref())?;
    }
    Ok(EngineRunner::new(engine))
}

/// A runner over a loaded model (`CreateNemotronRunner`). `draft_tokens`
/// bounds the drafts of one round; zero decodes one token per step.
pub fn new(
    model: Arc<Model>,
    context: u32,
    draft_tokens: u32,
    vision: Option<Arc<VisionEncoder>>,
) -> Result<NemotronRunner> {
    Ok(EngineRunner::new(NemotronEngine::new(model, context, draft_tokens, vision)?))
}

fn has_images(request: &ChatRequest) -> bool {
    request.messages.iter().any(|m| !m.images.is_empty())
}

/// The length of the common prefix of two token sequences.
fn agree(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The images of a prompt with images, travelling with its request.
pub struct VisionContext {
    prompt: Arc<VisionPrompt>,
    spans: Vec<ImageSpan>,
    cache_prefixes: Vec<ContinuationInputPrefix>,
}

impl VisionContext {
    pub fn prompt(&self) -> &VisionPrompt {
        &self.prompt
    }
}

impl PromptContext for VisionContext {
    fn cache_identity(&self) -> &[u8] {
        &self.prompt.cache_identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.cache_prefixes
    }
}

impl ImagePrompt for VisionContext {
    fn images(&self) -> &[ImageSpan] {
        &self.spans
    }
}

/// NVIDIA's chat template over the model's tokenizer, with the images'
/// framing when the projector is loaded.
pub struct NemotronPrompt {
    model: Arc<Model>,
    vision: Option<Arc<VisionEncoder>>,
    framing: Option<ImageFraming>,
    /// What image embeddings depend on: the projector and the operand
    /// format.
    vision_identity: String,
}

impl NemotronPrompt {
    pub(crate) fn new(model: Arc<Model>, vision: Option<Arc<VisionEncoder>>) -> Result<Self> {
        let (framing, vision_identity) = match &vision {
            Some(encoder) => {
                let framing = find_image_framing(model.tokenizer()).map_err(Error::invalid)?;
                // Embeddings depend on the projector and on the operand
                // format.
                let operand = match encoder.operand() {
                    VisionOperand::F16 => ";operand=fp16",
                    VisionOperand::Bf16 => ";operand=bf16",
                };
                (
                    Some(framing),
                    format!("{}:{}{operand}", gguf_identity::SCHEME, encoder.identity()),
                )
            }
            None => (None, String::new()),
        };
        Ok(Self { model, vision, framing, vision_identity })
    }

    /// The conversation through the model's chat template (`Render`).
    fn render(
        &self,
        request: &ChatRequest,
        generation_prompt: bool,
    ) -> Result<(String, Vec<ContentSpan>)> {
        let mut messages = Vec::with_capacity(request.messages.len());
        for message in &request.messages {
            if !message.images.is_empty() && self.vision.is_none() {
                return Err(Error::invalid("model does not support image input"));
            }
            let role = match message.role {
                ChatRole::System | ChatRole::Developer => chat_template::ChatRole::System,
                ChatRole::User => chat_template::ChatRole::User,
                ChatRole::Assistant => chat_template::ChatRole::Assistant,
                ChatRole::Tool => chat_template::ChatRole::Tool,
            };
            messages.push(ChatMessage {
                role,
                content: format!("{}{}", message.content, message.framing_suffix),
                reasoning: message.thought.clone(),
                tool_calls: message
                    .tool_calls
                    .iter()
                    .map(|call| ChatToolCall {
                        name: call.name.clone(),
                        arguments: call
                            .arguments
                            .iter()
                            .map(|a| ChatToolArgument {
                                name: a.name.clone(),
                                value: a.value.clone(),
                                is_string: a.is_string,
                            })
                            .collect(),
                    })
                    .collect(),
                image_offsets: message.images.iter().map(|image| image.offset).collect(),
            });
        }
        let tools: Vec<ChatTool> = if request.tool_choice == ToolChoice::None {
            Vec::new()
        } else {
            request
                .tools
                .iter()
                .map(|tool| ChatTool {
                    name: tool.name.clone(),
                    description: tool.description.clone(),
                    parameters_json: tool.parameters_json.clone(),
                    definition_json: tool.definition_json.clone(),
                })
                .collect()
        };
        let mut options = chat_template::resolve_chat_options(&request.reasoning);
        options.add_generation_prompt = generation_prompt;
        chat_template::render_chat(&messages, &tools, &options).map_err(Error::invalid)
    }

    /// The rendered conversation's tokens.
    fn rendered_tokens(
        &self,
        request: &ChatRequest,
        generation_prompt: bool,
    ) -> Result<Vec<TokenId>> {
        let (rendered, spans) = self.render(request, generation_prompt)?;
        Ok(chat_template::tokenize_chat(self.model.tokenizer(), &rendered, &spans))
    }

    /// Where the prompt agrees with both ways a conversation goes on. A
    /// client that discards the reply appends its next user turn after the
    /// history, before the assistant opening. A follow-up re-renders the
    /// reply after it, with earlier reasoning as "<think></think>". In
    /// both, the template moves the reasoning effort hint to the new last
    /// user turn.
    fn stable_boundary(&self, request: &ChatRequest, rendered: &[TokenId]) -> Result<usize> {
        let history = self.rendered_tokens(request, false)?;
        let mut continuation = request.clone();
        continuation.messages.push(text::ChatMessage::new(ChatRole::Assistant, ""));
        continuation.messages.push(text::ChatMessage::new(ChatRole::User, ""));
        let continued = self.rendered_tokens(&continuation, true)?;
        Ok(agree(rendered, &history).min(agree(rendered, &continued)))
    }

    /// The rendered prompt with each image placeholder expanded into its
    /// span (`ExpandRequest`).
    fn expand_request(&self, request: &ChatRequest, preprocess: bool) -> Result<VisionPrompt> {
        let (Some(vision), Some(framing)) = (&self.vision, &self.framing) else {
            return Err(Error::invalid("model does not support image input"));
        };
        let rendered = self.rendered_tokens(request, true)?;
        let images: Vec<VisionInput> = request
            .messages
            .iter()
            .flat_map(|m| m.images.iter())
            .map(|image| VisionInput {
                bytes: Some(Arc::clone(&image.bytes)),
                low_detail: image.detail == text::ImageDetail::Low,
            })
            .collect();
        expand_images(
            vision.config(),
            framing,
            &rendered,
            &images,
            &self.vision_identity,
            preprocess,
        )
        .map_err(Error::invalid)
    }

    /// `PrepareImagePrompt`: the stable boundary as for text prompts, found
    /// among the rendered tokens and moved past the images expanded before
    /// it.
    fn prepare_image_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<TextPreparedPrompt<VisionContext>> {
        let prompt = Arc::new(self.expand_request(request, true)?);
        let rendered = self.rendered_tokens(request, true)?;
        let common = self.stable_boundary(request, &rendered)?;
        // A prefix ending at or before an image holds only the images
        // before it.
        let cache_prefixes = prompt
            .images
            .iter()
            .zip(&prompt.prefix_identities)
            .map(|(image, identity)| ContinuationInputPrefix {
                token_count: image.offset as usize,
                identity: identity.clone(),
            })
            .collect();
        let spans = prompt
            .images
            .iter()
            .map(|image| ImageSpan { offset: image.offset, rows: image.rows })
            .collect();
        let cache_prefix_tokens =
            if common == rendered.len() { 0 } else { prompt.expanded(common) };
        Ok(TextPreparedPrompt {
            tokens: prompt.tokens.clone(),
            context: Some(Arc::new(VisionContext { prompt, spans, cache_prefixes })),
            cache_prefix_tokens,
            shared_prefix_tokens: 0,
        })
    }
}

impl PromptFormat<VisionContext> for NemotronPrompt {
    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        self.rendered_tokens(request, true).map(Some)
    }

    fn render_prompt(&self, request: &ChatRequest) -> Result<Option<String>> {
        // Images expand into embedding rows, which no text spells.
        if has_images(request) {
            return Ok(None);
        }
        self.render(request, true).map(|(text, _)| Some(text))
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
    ) -> Result<Option<TextPreparedPrompt<VisionContext>>> {
        if has_images(request) {
            return self.prepare_image_prompt(request).map(Some);
        }
        let tokens = self.rendered_tokens(request, true)?;
        let common = self.stable_boundary(request, &tokens)?;
        // Zero keeps the complete prompt as the stable checkpoint rather
        // than as an optional retry copy.
        let cache_prefix_tokens = if common == tokens.len() { 0 } else { common };
        Ok(Some(TextPreparedPrompt {
            tokens,
            context: None,
            cache_prefix_tokens,
            shared_prefix_tokens: 0,
        }))
    }

    fn count_prompt_tokens(&self, request: &ChatRequest) -> Result<Option<usize>> {
        if !has_images(request) {
            return self.render_and_tokenize(request).map(|t| t.map(|t| t.len()));
        }
        // Sized as generation prepares it, without resizing the pixels.
        Ok(Some(self.expand_request(request, false)?.tokens.len()))
    }

    /// llama.cpp forces "\n</think>" for this template, the newline after
    /// "<think>" in the generation prompt counting toward the budget.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        ReasoningTags { start: "<think>", forced_end: "\n</think>", ends: &["</think>"] }
    }

    fn initial_output_state(&self, request: &ChatRequest) -> InitialOutputState {
        // Without thinking the prompt ends in "<think></think>", and the host
        // drops the separator the model writes after it, as after a
        // "</think>" it wrote: the template continues
        // "<think></think>\n<tool_call>".
        if chat_template::resolve_chat_options(&request.reasoning).enable_thinking {
            InitialOutputState::Reasoning
        } else {
            InitialOutputState::ContentAfterReasoning
        }
    }

    /// The template's Qwen3-Coder XML calls.
    fn tool_format(&self) -> ToolFormat {
        ToolFormat::Qwen
    }
}
