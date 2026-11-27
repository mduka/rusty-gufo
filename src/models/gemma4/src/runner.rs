//! The serving runner of Gemma 4 (the extension's `runner.cpp`) on this
//! server's `TextModelRunner`, in the shape of `Gemma4TextRunner`
//! (`src/cli/serve/inference_backend.cpp` of franzmoca/gufo's `feat/gemma`
//! branch, which carries the extension onto Gufo v0.28.1).
//!
//! One engine session per request: prefill syncs the session to each step's
//! prefix (the engine reuses what it holds), decoding runs MTP cycles (the
//! drafter, prompt lookup and siblings) or single tokens, and concurrent
//! requests decode in one verification forward. Conversations continue
//! through the component cache, as in the extension: the sessions are the
//! slots of its adapter ([`crate::continuation`]), and with the disk cache
//! checkpoints persist under the extension's compatibility identity.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gufo_core::gguf_identity;
use gufo_core::json_constraint::{ConstraintVocabulary, Piece, ToolFormat};
use gufo_core::sampling::{SamplerState, SamplingConfig, collect_logprobs};
use gufo_core::text::{
    self, ChatRequest, ChatTool, ContinuationInputPrefix, Error, InitialOutputState, PromptContext,
    ReasoningMarkup, ReasoningTags, Result, TextDecodeSelection, TextDecodeStep, TextExecutionPlan,
    TextModelRunner, TextPrefillPass, TextPrefillProgress, TextPrefillStep, TextPreparedPrompt,
    TextRunnerAdvance, TextRunnerCapabilities, TextRunnerDecode, TextRunnerDescriptor,
    TextRunnerMeasuredResources, TextRunnerResourceClaim, TextSchedulingProfile, Token, ToolChoice,
};
use gufo_hip::{DeviceProbe, DeviceProbeStatus, DeviceTensor};

use crate::chat_template::{
    self, CHANNEL_OPEN, ChatOptions, TEMPLATE_ID, THOUGHT_END, THOUGHT_START,
    UNSLOTH_TEMPLATE_SHA256,
};
use crate::continuation::{self, ComponentSlot, Gemma4Adapter};
use crate::draft_policy::{DraftCalibrationScope, DraftPolicy};
use crate::engine::{
    BatchDecode, DecodeResult, ImageSpan, LOOKAHEAD_ROWS, Model, ModelOptions, Session,
    SpeculativeStats,
};
use crate::executor::SPLIT_ROWS;
use crate::provider_options::PrefillWeights;
use crate::tokenizer::TokenId;
use crate::vision_encoder::VisionEncoder;
use crate::vision_prompt::{self, Prompt as VisionPrompt};

/// Each request owns its KV cache (global rows plus the sliding-window ring)
/// and its snapshots; forwards of different requests are serialized
/// (`kStateAbi`).
const STATE_ABI: &str = "gemma4-rocm-session-v1";

/// Most sessions one decode forward serves.
const MAX_BATCH: usize = 8;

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

fn device_status(status: DeviceProbeStatus) -> text::DeviceStatus {
    match status {
        DeviceProbeStatus::Usable => text::DeviceStatus::Usable,
        DeviceProbeStatus::Pending => text::DeviceStatus::Pending,
        DeviceProbeStatus::Lost => text::DeviceStatus::Lost,
    }
}

fn has_images(request: &ChatRequest) -> bool {
    request.messages.iter().any(|m| !m.images.is_empty())
}

/// `EngineToken`.
fn engine_token(token: Token) -> Result<TokenId> {
    TokenId::try_from(token).map_err(|_| Error::invalid("Gemma 4 token ID exceeds engine range"))
}

fn engine_tokens(tokens: &[Token]) -> Result<Vec<TokenId>> {
    tokens.iter().map(|&t| engine_token(t)).collect()
}

fn runner_tokens(tokens: &[TokenId]) -> Result<Vec<Token>> {
    tokens
        .iter()
        .map(|&t| Token::try_from(t).map_err(|_| runtime("Gemma 4 produced a negative token ID")))
        .collect()
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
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
        return Err(Error::invalid(
            "Gemma 4 disk cache requires artifact fingerprints",
        ));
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

/// `CoverThoughtHeader`: a request's budget widened by the thought header,
/// so a budget spent inside the header cannot leave unparsable markup.
fn cover_thought_header(config: &SamplingConfig, header: usize) -> SamplingConfig {
    let mut config = config.clone();
    if header != 0
        && let Some(budget) = &config.reasoning_budget
    {
        let mut widened = (**budget).clone();
        widened.tokens = widened.tokens.saturating_add(header);
        config.reasoning_budget = Some(Arc::new(widened));
    }
    config
}

/// Images of one request (`ImageContext`): they extend the cache identity
/// at their first token, so a prefix ending at or before an image holds only
/// the earlier images.
pub struct ImageContext {
    prompt: Arc<VisionPrompt>,
    cache_prefixes: Vec<ContinuationInputPrefix>,
}

impl ImageContext {
    fn new(prompt: VisionPrompt) -> Self {
        let cache_prefixes = prompt
            .images
            .iter()
            .map(|image| ContinuationInputPrefix {
                token_count: image.span.offset as usize,
                identity: prompt
                    .identity_for_prefix(image.span.offset as usize)
                    .to_vec(),
            })
            .collect();
        Self {
            prompt: Arc::new(prompt),
            cache_prefixes,
        }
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

/// One request's session (`State`), with the images of its prompt and the
/// embeddings encoded for them. Serving creates it as a slot of the
/// component cache's adapter, which guards its rows.
pub struct Gemma4State {
    pub(crate) session: Session,
    stop_at_eos: bool,
    images: Option<Arc<VisionPrompt>>,
    embeddings: BTreeMap<usize, Arc<DeviceTensor<f32>>>,
    pub(crate) component: ComponentSlot,
    /// A prefill step paused at its in-pass boundary: the session stands at
    /// the boundary, the rest of the step evaluated as its lookahead.
    pub(crate) in_pass: Option<InPassStep>,
}

/// The rest of a prefill step paused at its in-pass boundary.
pub(crate) struct InPassStep {
    /// The step's prompt up to its end.
    prefix: Vec<TokenId>,
    offset: usize,
    decode_ready: bool,
}

impl Gemma4State {
    pub(crate) fn new(session: Session) -> Self {
        Self {
            session,
            stop_at_eos: true,
            images: None,
            embeddings: BTreeMap::new(),
            component: ComponentSlot::default(),
            in_pass: None,
        }
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    /// The session, for driving the engine directly (tests). Calls the
    /// slot's guard for every row first: the caller may write any of them.
    pub fn session_mut(&mut self) -> Result<&mut Session> {
        continuation::guard_writes(self, 0, usize::MAX)?;
        Ok(&mut self.session)
    }

    /// The current request's images; their embeddings are encoded on first
    /// use (`SetImages`).
    fn set_images(&mut self, prompt: Option<Arc<VisionPrompt>>) {
        let same = match (&prompt, &self.images) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.images = prompt;
            self.embeddings.clear();
        }
    }
}

impl Drop for Gemma4State {
    fn drop(&mut self) {
        // Every borrower of this session's rows is preserved or retired
        // before its KV cache goes (`~State`).
        continuation::release_rows(self);
    }
}

impl text::TextRunnerState for Gemma4State {
    /// Through the adapter for a slot of the component cache (`Invalidate`);
    /// a slot with a transfer in flight stays as it is.
    fn invalidate(&mut self) {
        self.component.fence.clear();
        self.in_pass = None;
        if self.component.guard.is_some() {
            let _ = continuation::reset_slot(self);
        } else {
            self.session.reset();
        }
    }

    fn set_stop_at_eos(&mut self, stop_at_eos: bool) -> Result<()> {
        self.stop_at_eos = stop_at_eos;
        Ok(())
    }

    fn measured_resources(&self) -> TextRunnerMeasuredResources {
        TextRunnerMeasuredResources {
            per_request_state_bytes: Some(self.session.allocated_bytes()),
            temporary_scratch_bytes: Some(0),
        }
    }
}

/// The emitted tokens of a decode, up to a stop token whose logprobs become
/// the step's terminal entry (`AppendTokens`), with the cycle counts
/// (`Count`).
struct StepTokens<'a> {
    runner: &'a Gemma4Runner,
    stop_at_eos: bool,
}

impl StepTokens<'_> {
    fn step(
        &self,
        decoded: DecodeResult,
        before: &SpeculativeStats,
        after: &SpeculativeStats,
    ) -> Result<TextDecodeStep> {
        let mut step = TextDecodeStep::default();
        let mut logprobs = decoded.logprobs.into_iter();
        for &token in &decoded.tokens {
            let token_logprobs = logprobs.next();
            if self.stop_at_eos && self.runner.model.is_stop_token(token) {
                step.stop = true;
                step.terminal_logprobs = token_logprobs;
                break;
            }
            step.selections.push(TextDecodeSelection {
                stop: false,
                token: engine_to_runner(token)?,
                piece: self.runner.model.token_text(token),
                logprobs: token_logprobs,
            });
        }
        step.draft_rounds = (after.verified - before.verified) as usize;
        step.draft_tokens = (after.drafted - before.drafted) as usize;
        step.draft_accepted_tokens = (after.accepted - before.accepted) as usize;
        step.lookup_tokens = (after.copied - before.copied) as usize;
        step.lookup_accepted_tokens = (after.copied_accepted - before.copied_accepted) as usize;
        Ok(step)
    }
}

fn engine_to_runner(token: TokenId) -> Result<Token> {
    Token::try_from(token).map_err(|_| runtime("Gemma 4 produced a negative token ID"))
}

pub struct Gemma4Runner {
    model: Arc<Model>,
    vision: Option<Arc<VisionEncoder>>,
    image_tokens: u32,
    max_context: u32,
    /// The tokens of `thought\n` after `<|channel>`.
    thought_header: usize,
    /// The component cache's identity before the adapter's layout: the
    /// artifacts' compatibility identity, or this process's.
    component_identity: Vec<u8>,
    device_probe: DeviceProbe,
}

impl Gemma4Runner {
    /// The provider's factory (`CreateGemma4TextRunner`): loads the target
    /// with its MTP drafter, opens the vision sidecar and, for the disk
    /// cache, fingerprints the artifacts.
    pub fn load(options: &RunnerOptions) -> Result<Self> {
        if !vision_prompt::is_soft_token_budget(options.image_tokens) {
            return Err(Error::invalid(
                "--image-tokens must be 70, 140, 280, 560 or 1120",
            ));
        }
        if options
            .mtp_model_path
            .as_ref()
            .is_some_and(|_| options.draft_tokens == 0)
        {
            return Err(Error::invalid(
                "Gemma 4 MTP requires --mtp-model and a positive draft limit",
            ));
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
        let max_context = if options.max_context == 0 {
            model.max_context()
        } else {
            options.max_context
        };
        if max_context == 0 || max_context > model.max_context() {
            return Err(Error::invalid(
                "Gemma 4 HTTP sessions or context exceed the loaded model",
            ));
        }
        if options.mtp_model_path.is_some() != model.has_mtp() {
            return Err(Error::invalid(
                "Gemma 4 MTP requires a model loaded with its drafter",
            ));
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
        Self::new(model, max_context, vision, options.image_tokens, identity)
    }

    /// A runner over a loaded model; the vision sidecar is hashed and
    /// uploaded now, so the first image request pays neither
    /// (`PrepareVision`). `identity` is the artifacts' compatibility identity
    /// ([`compatibility_identity`]); without one, checkpoints stay in this
    /// process.
    pub fn new(
        model: Arc<Model>,
        max_context: u32,
        vision: Option<Arc<VisionEncoder>>,
        image_tokens: u32,
        identity: Option<Vec<u8>>,
    ) -> Result<Self> {
        if let Some(encoder) = &vision {
            let _ = encoder.identity();
            encoder.upload().map_err(|e| {
                runtime(format!("could not upload the Gemma 4 vision sidecar: {e}"))
            })?;
        }
        let thought_header = thought_header_tokens(
            &model.tokenize(THOUGHT_START),
            &model.tokenize(CHANNEL_OPEN),
        );
        let id = NEXT_RUNNER.fetch_add(1, Ordering::Relaxed);
        let component_identity = identity.unwrap_or_else(|| {
            process_identity(id, max_context, model.has_mtp(), model.draft_tokens())
        });
        Ok(Self {
            device_probe: DeviceProbe::new().map_err(|e| runtime(format!("device probe: {e}")))?,
            model,
            vision,
            image_tokens,
            max_context,
            thought_header,
            component_identity,
        })
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn vision_encoder(&self) -> Option<&Arc<VisionEncoder>> {
        self.vision.as_ref()
    }

    /// `Tools`: none when the request turned tools off.
    fn tools(request: &ChatRequest) -> &[ChatTool] {
        if request.tool_choice == ToolChoice::None {
            &[]
        } else {
            &request.tools
        }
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
        })
    }

    /// Where a step starting at `offset` with `max_input_tokens` ends
    /// (`StepEnd`): never inside an image or before its closing token; it
    /// stops before the image, or takes the whole image when it starts
    /// there.
    fn step_end(
        state: &Gemma4State,
        prompt_len: usize,
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<usize> {
        if offset != state.session.position() as usize || offset >= prompt_len {
            return Err(Error::logic("Gemma 4 prefill offset does not match state"));
        }
        let mut end = offset + max_input_tokens.min(prompt_len - offset);
        if let Some(images) = &state.images {
            for image in &images.images {
                let first = image.span.offset as usize;
                let last = first + image.span.rows as usize; // closing token
                if end > first && end <= last {
                    end = if first > offset { first } else { last + 1 };
                }
            }
        }
        Ok(end)
    }

    /// Syncs the session to `prefix` with the images that end before it
    /// (`Sync`); the embeddings of images it must evaluate are encoded on
    /// first use. `lookahead` rides in the last forward (see
    /// [`Session::sync_with`]).
    fn sync(
        &self,
        state: &mut Gemma4State,
        prefix: &[TokenId],
        end: usize,
        lookahead: &[TokenId],
    ) -> Result<()> {
        let Gemma4State {
            session,
            images,
            embeddings,
            ..
        } = state;
        let mut spans = Vec::new();
        if let Some(prompt) = images {
            for image in &prompt.images {
                if (image.span.offset as usize) + (image.span.rows as usize) < end {
                    spans.push(ImageSpan {
                        offset: image.span.offset,
                        rows: image.span.rows,
                        identity: image.prefix_identity,
                    });
                }
            }
        }
        let synced = {
            let cache = RefCell::new(&mut *embeddings);
            let embed = |index: usize| -> std::result::Result<Arc<DeviceTensor<f32>>, String> {
                let mut cache = cache.borrow_mut();
                if let Some(embedding) = cache.get(&index) {
                    return Ok(Arc::clone(embedding));
                }
                let encoder = self
                    .vision
                    .as_ref()
                    .ok_or("Gemma 4 image input has no encoder")?;
                let image = images
                    .as_ref()
                    .and_then(|prompt| prompt.images.get(index))
                    .ok_or("Gemma 4 image index outside the prompt")?;
                let embedding = encoder.encode(&image.pixels)?;
                cache.insert(index, Arc::clone(&embedding));
                Ok(embedding)
            };
            session.sync_with(prefix, &spans, &embed, lookahead, &[])
        };
        if let Err(error) = synced {
            text::TextRunnerState::invalidate(state);
            return Err(runtime(format!("Gemma 4 prefill failed: {error}")));
        }
        // Images the session passed are read again only after a restore
        // before them, which encodes them anew.
        if let Some(prompt) = images {
            embeddings.retain(|&i, _| {
                prompt.images.get(i).is_some_and(|image| {
                    image.span.offset as usize + image.span.rows as usize >= end
                })
            });
        }
        Ok(())
    }

    /// An image starts at or after `position` (`ImageAtOrAfter`).
    fn image_at_or_after(state: &Gemma4State, position: usize) -> bool {
        state.images.as_ref().is_some_and(|images| {
            images
                .images
                .iter()
                .any(|image| image.span.offset as usize >= position)
        })
    }

    /// The rows past `boundary` ride in the boundary's forward only while
    /// they are text and within the engine's lookahead limit
    /// (`InPassBoundary`).
    fn in_pass_boundary(state: &Gemma4State, offset: usize, end: usize, boundary: usize) -> bool {
        if boundary <= offset || boundary >= end || end - boundary > LOOKAHEAD_ROWS {
            return false;
        }
        state.images.as_ref().is_none_or(|images| {
            !images.images.iter().any(|image| {
                let first = image.span.offset as usize;
                first + image.span.rows as usize >= boundary && first < end
            })
        })
    }

    /// One step of `prompt` from `offset` (`Prefill`). A step that ends the
    /// step's prompt, which may stop short of the request's at a checkpoint
    /// or before the generation prompt, evaluates `lookahead` (the tokens up
    /// to the next stop) alongside, and the next step adopts them. Image
    /// rows are never looked ahead.
    fn prefill_step(
        &self,
        state: &mut Gemma4State,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        lookahead: &[Token],
    ) -> Result<TextPrefillStep> {
        if state.in_pass.is_some() {
            return Err(Error::logic("Gemma 4 prefill step is paused at a boundary"));
        }
        let end = Self::step_end(state, prompt.len(), offset, max_input_tokens)?;
        // An image starting here is evaluated whole; the pool's step covers
        // it (`PromptContext::prefill_stop`).
        if end - offset > max_input_tokens {
            return Err(Error::logic(format!(
                "a Gemma 4 prefill step of {max_input_tokens} tokens ends inside an image of {} \
                 tokens",
                end - offset
            )));
        }
        let lookahead = if end == prompt.len() && !Self::image_at_or_after(state, end) {
            engine_tokens(lookahead)?
        } else {
            Vec::new()
        };
        let prefix = engine_tokens(&prompt[..end])?;
        continuation::guard_writes(state, offset, end + lookahead.len())?;
        self.sync(state, &prefix, end, &lookahead)?;
        Ok(TextPrefillStep {
            consumed_tokens: end - offset,
            decode_ready: end == prompt.len(),
        })
    }

    fn stop_step() -> TextDecodeStep {
        TextDecodeStep {
            stop: true,
            ..TextDecodeStep::default()
        }
    }
}

impl TextModelRunner for Gemma4Runner {
    type State = Gemma4State;
    type Sampler = SamplerState;
    type PromptContext = ImageContext;

    fn descriptor(&self) -> TextRunnerDescriptor {
        let mtp = self.model.has_mtp();
        TextRunnerDescriptor {
            model_id: self.model.model_name(),
            state_abi: STATE_ABI.into(),
            max_context: self.max_context,
            capabilities: TextRunnerCapabilities {
                incremental_prefill: true,
                final_token_advance_required: false,
                incremental_text_is_exact: true,
                multi_token_decode: mtp,
                batched_multi_token_decode: mtp,
                batched_multi_token_decode_max_width: MAX_BATCH,
                prefix_reuse: true,
                in_pass_checkpoint: true,
                ..TextRunnerCapabilities::default()
            },
        }
    }

    fn resource_claim(&self) -> TextRunnerResourceClaim {
        // Snapshots are device allocations carved from host RAM on the APU:
        // cap both limits by the host and by the device heap.
        let capacity = gufo_hip::device_memory().ok().map(|(free, _)| free);
        let cap = |bytes: usize| capacity.map_or(bytes, |free| bytes.min(free));
        TextRunnerResourceClaim {
            resident_weights_bytes: Some(
                self.model.resident_bytes()
                    + self.vision.as_ref().map_or(0, |v| v.resident_bytes()),
            ),
            state_capacity_bytes: capacity,
            per_request_state_bytes: Some(self.model.session_bytes(self.max_context)),
            temporary_scratch_bytes: Some(0),
            retained_snapshot_capacity_bytes: Some(cap(text::host_snapshot_budget_bytes())),
            retained_snapshot_ceiling_bytes: Some(cap(text::host_snapshot_ceiling_bytes())),
            requires_device_runtime_lock: true,
            demand_mapped_state_bytes: None,
        }
    }

    fn supported_plans(&self) -> Vec<TextExecutionPlan> {
        // Up to eight sessions share one forward (decode widths stay exact).
        std::iter::once(TextExecutionPlan::SERIAL)
            .chain((2..=MAX_BATCH).map(TextExecutionPlan::batched))
            .collect()
    }

    /// Beside decoders, prompts keep the 512-token passes Gufo gave runners
    /// without a profile. The runner has no prefill yield, so a pass runs
    /// unsplit; between passes a decode step batches up to the eight
    /// sessions one forward serves (the extension's profile).
    fn scheduling_profile(&self) -> TextSchedulingProfile {
        TextSchedulingProfile {
            pass_tokens: (self.max_context as usize).min(512),
            max_layer_groups: 1,
            max_yield_decode_width: MAX_BATCH,
        }
    }

    /// Special tokens parsed, no BOS: rendered chat prompts carry their own
    /// `<bos>`.
    fn tokenize(&self, text: &str) -> Result<Vec<Token>> {
        runner_tokens(&self.model.tokenize(text))
    }

    /// The budget opens on the channel token; without a header length it
    /// would cut the header, so Gemma then declares none.
    fn reasoning_budget_tags(&self) -> ReasoningTags {
        if self.thought_header == 0 {
            return ReasoningTags {
                start: "",
                forced_end: "",
                ends: &[],
            };
        }
        ReasoningTags {
            start: CHANNEL_OPEN,
            forced_end: THOUGHT_END,
            ends: &[THOUGHT_END],
        }
    }

    /// The thought channel the model opens itself (`ReasoningDelimiters`).
    fn reasoning_markup(&self) -> ReasoningMarkup {
        ReasoningMarkup {
            start: THOUGHT_START,
            end: THOUGHT_END,
            model_opens: true,
        }
    }

    fn render_and_tokenize(&self, request: &ChatRequest) -> Result<Option<Vec<Token>>> {
        Ok(self
            .prepare_prompt(request)?
            .map(|prepared| prepared.tokens))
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

    fn set_prompt_context(
        &self,
        state: &mut Gemma4State,
        context: Option<&Arc<ImageContext>>,
    ) -> Result<()> {
        state.set_images(context.map(|c| Arc::clone(&c.prompt)));
        Ok(())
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

    fn supports_images(&self) -> bool {
        self.vision.is_some()
    }

    fn poll_device(&self) -> text::DeviceStatus {
        device_status(self.device_probe.poll())
    }

    fn build_constraint_vocabulary(&self) -> Result<ConstraintVocabulary> {
        let model = &self.model;
        ConstraintVocabulary::new(model.vocab_size(), |id| {
            let token = engine_token(id)?;
            Ok(Piece {
                text: model.decode(&[token]),
                stop: model.is_stop_token(token),
            })
        })
    }

    fn decode(&self, tokens: &[Token]) -> Result<Vec<u8>> {
        let vocab = self.model.vocab_size();
        if tokens.iter().any(|&t| t >= vocab) {
            return Err(Error::invalid("Gemma 4 token ID exceeds the vocabulary"));
        }
        Ok(self.model.decode(&engine_tokens(tokens)?))
    }

    /// The request's sampler, its reasoning budget widened by the thought
    /// header (`CoverThoughtHeader`, which the extension applies before the
    /// first step: the sampler has accepted no output then either).
    fn create_sampler(&self, config: &SamplingConfig, prompt: &[Token]) -> Result<SamplerState> {
        SamplerState::new(cover_thought_header(config, self.thought_header), prompt)
    }

    fn preview_first_token(
        &self,
        state: &mut Gemma4State,
        sampler: &mut SamplerState,
    ) -> Result<Option<TextDecodeSelection>> {
        self.fenced(state, |state| self.select_next(state, sampler).map(Some))
    }

    fn prepare_prefix_reuse(&self, state: &mut Gemma4State, prefix: &[Token]) -> Result<()> {
        self.fenced(state, |state| {
            if state.session.position() as usize != prefix.len() {
                return Err(Error::logic(
                    "Gemma 4 reused prefix does not match checkpoint",
                ));
            }
            // A fully reused prompt decodes without a sync; it still starts a
            // request.
            state.session.begin_request();
            Ok(())
        })
    }

    fn prefill(
        &self,
        state: &mut Gemma4State,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
    ) -> Result<TextPrefillStep> {
        self.fenced(state, |state| {
            self.prefill_step(state, prompt, offset, max_input_tokens, &[])
        })
    }

    /// `PrefillCheckpointBytes`: a boundary inside the step whose rest rides
    /// in the boundary's forward. The component lease sizes the capture
    /// itself.
    fn prefill_checkpoint_bytes(
        &self,
        state: &Gemma4State,
        prompt: &[Token],
        offset: usize,
        max_input_tokens: usize,
        boundary: usize,
    ) -> Result<Option<usize>> {
        if offset != state.session.position() as usize || offset >= prompt.len() {
            return Ok(None);
        }
        let end = Self::step_end(state, prompt.len(), offset, max_input_tokens)?;
        if !Self::in_pass_boundary(state, offset, end, boundary) {
            return Ok(None);
        }
        Ok(Some(self.model.session_bytes(self.max_context)))
    }

    /// A step with lookahead, or (`PrefillThrough`) a step that stops at its
    /// in-pass boundary: the session syncs to the boundary with the rest of
    /// the step as lookahead, the host captures it there, and
    /// [`resume_prefill`](Self::resume_prefill) adopts the looked-ahead rows.
    /// One boundary per step (`max_in_pass_checkpoints` keeps its default).
    fn begin_prefill(
        &self,
        state: &mut Gemma4State,
        pass: TextPrefillPass<'_>,
    ) -> Result<TextPrefillProgress> {
        self.fenced(state, |state| {
            let boundary = match pass.boundaries {
                [] => {
                    return self
                        .prefill_step(
                            state,
                            pass.prompt,
                            pass.offset,
                            pass.max_input_tokens,
                            pass.lookahead,
                        )
                        .map(TextPrefillProgress::Done);
                }
                &[boundary] => boundary,
                _ => {
                    return Err(Error::logic("invalid Gemma 4 in-pass checkpoint request"));
                }
            };
            if state.in_pass.is_some() {
                return Err(Error::logic("Gemma 4 prefill step is paused at a boundary"));
            }
            let (prompt, offset) = (pass.prompt, pass.offset);
            let end = Self::step_end(state, prompt.len(), offset, pass.max_input_tokens)?;
            if !Self::in_pass_boundary(state, offset, end, boundary) {
                return Err(Error::logic("Gemma 4 in-pass boundary is outside the step"));
            }
            let prefix = engine_tokens(&prompt[..end])?;
            continuation::guard_writes(state, offset, end)?;
            self.sync(state, &prefix[..boundary], boundary, &prefix[boundary..])?;
            state.in_pass = Some(InPassStep {
                prefix,
                offset,
                decode_ready: end == prompt.len(),
            });
            Ok(TextPrefillProgress::Boundary(0))
        })
    }

    /// Ends a step paused at its in-pass boundary: the session adopts the
    /// rows the boundary's forward evaluated past it.
    fn resume_prefill(&self, state: &mut Gemma4State) -> Result<TextPrefillProgress> {
        self.fenced(state, |state| {
            let Some(step) = state.in_pass.take() else {
                return Err(Error::logic("Gemma 4 has no paused prefill step"));
            };
            let (boundary, end) = (state.session.position() as usize, step.prefix.len());
            continuation::guard_writes(state, boundary, end)?;
            self.sync(state, &step.prefix, end, &[])?;
            Ok(TextPrefillProgress::Done(TextPrefillStep {
                consumed_tokens: end - step.offset,
                decode_ready: step.decode_ready,
            }))
        })
    }

    fn select_next(
        &self,
        state: &mut Gemma4State,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeSelection> {
        self.fenced(state, |state| {
            if state.session.position() >= self.max_context {
                return Ok(TextDecodeSelection {
                    stop: true,
                    ..TextDecodeSelection::default()
                });
            }
            let stop_at_eos = state.stop_at_eos;
            let logits = state
                .session
                .logits()
                .map_err(|e| runtime(format!("Gemma 4 token selection failed: {e}")))?;
            if logits.is_empty() {
                return Err(runtime("Gemma 4 token selection has no logits"));
            }
            let token = sampler.sample(logits)?;
            let logprobs = collect_logprobs(logits, token, sampler.config().logprobs)?;
            let engine = engine_token(token)?;
            if stop_at_eos && self.model.is_stop_token(engine) {
                return Ok(TextDecodeSelection {
                    stop: true,
                    token: 0,
                    piece: Vec::new(),
                    logprobs,
                });
            }
            Ok(TextDecodeSelection {
                stop: false,
                token,
                piece: self.model.token_text(engine),
                logprobs,
            })
        })
    }

    fn advance(&self, state: &mut Gemma4State, token: Token) -> Result<()> {
        self.fenced(state, |state| {
            let position = state.session.position() as usize;
            continuation::guard_writes(state, position, position + 1)?;
            state
                .session
                .evaluate(engine_token(token)?)
                .map_err(|e| runtime(format!("Gemma 4 decode failed: {e}")))
        })
    }

    /// One MTP cycle: drafts, verifies and emits the accepted prefix plus the
    /// target's own next sample. Only the RNG and a pending draw carry over
    /// to the request's sampler; serving accepts the committed tokens.
    fn decode_step(
        &self,
        state: &mut Gemma4State,
        max_tokens: usize,
        sampler: &mut SamplerState,
    ) -> Result<TextDecodeStep> {
        self.fenced(state, |state| {
            // Select-and-advance samples the frontier logits, which predict the
            // next token only while no emitted token is pending.
            if !self.model.has_mtp() || (max_tokens == 1 && !state.session.has_pending_token()) {
                return text::default_decode_step(self, state, max_tokens, sampler);
            }
            if state.session.position() >= self.max_context {
                return Ok(Self::stop_step());
            }
            // A cycle verifies at most SPLIT_ROWS rows from the frontier.
            let position = state.session.position() as usize;
            continuation::guard_writes(state, position, position + SPLIT_ROWS as usize)?;
            let before = *state.session.statistics();
            let mut working = sampler.clone();
            let budget = max_tokens.min(self.model.draft_tokens() as usize + 1);
            let decoded = state
                .session
                .decode_step(budget, &mut working, state.stop_at_eos)
                .map_err(|e| runtime(format!("Gemma 4 MTP decode failed: {e}")))?;
            sampler.copy_draw_state_from(&working);
            let after = *state.session.statistics();
            StepTokens {
                runner: self,
                stop_at_eos: state.stop_at_eos,
            }
            .step(decoded, &before, &after)
        })
    }

    /// Requests decoding together draft and verify in one forward of at most
    /// 16 rows; a one-token step evaluates its token alone.
    fn decode_batch(
        &self,
        decodes: &mut [TextRunnerDecode<'_, Gemma4State, SamplerState>],
    ) -> Result<Vec<Result<TextDecodeStep>>> {
        for item in decodes.iter_mut() {
            item.state.component.fence.clear();
        }
        let result = (|| {
            if decodes.len() < 2 || !self.model.has_mtp() {
                return Ok(text::default_decode_batch(self, decodes));
            }
            let mut steps: Vec<Option<Result<TextDecodeStep>>> =
                (0..decodes.len()).map(|_| None).collect();
            let mut index = Vec::new();
            for (i, decode) in decodes.iter_mut().enumerate() {
                if decode.max_tokens == 1 && !decode.state.session.has_pending_token() {
                    steps[i] = Some(self.decode_step(decode.state, 1, decode.sampler));
                } else if decode.state.session.position() >= self.max_context {
                    steps[i] = Some(Ok(Self::stop_step()));
                } else {
                    let position = decode.state.session.position() as usize;
                    match continuation::guard_writes(
                        decode.state,
                        position,
                        position + SPLIT_ROWS as usize,
                    ) {
                        Ok(()) => index.push(i),
                        Err(error) => steps[i] = Some(Err(error)),
                    }
                }
            }
            let mut working: Vec<SamplerState> =
                index.iter().map(|&i| decodes[i].sampler.clone()).collect();
            let before: Vec<SpeculativeStats> = index
                .iter()
                .map(|&i| *decodes[i].state.session.statistics())
                .collect();
            let draft_limit = self.model.draft_tokens() as usize + 1;
            let outcomes: Vec<(DecodeResult, Option<String>, bool)> = {
                let mut batch: Vec<BatchDecode<'_>> = Vec::with_capacity(index.len());
                let mut next = index.iter().peekable();
                let mut samplers = working.iter_mut();
                for (i, decode) in decodes.iter_mut().enumerate() {
                    if next.peek() != Some(&&i) {
                        continue;
                    }
                    next.next();
                    let Some(sampler) = samplers.next() else {
                        break;
                    };
                    let stop_at_eos = decode.state.stop_at_eos;
                    batch.push(BatchDecode {
                        session: &mut decode.state.session,
                        max_tokens: decode.max_tokens.min(draft_limit),
                        sampler,
                        result: DecodeResult::default(),
                        stop_at_eos,
                        error: None,
                    });
                }
                if !batch.is_empty() {
                    let _ = Session::decode_batch(&mut batch);
                }
                batch
                    .into_iter()
                    .map(|b| (b.result, b.error, b.stop_at_eos))
                    .collect()
            };
            let plan = if index.len() > 1 {
                TextExecutionPlan::batched(index.len())
            } else {
                TextExecutionPlan::SERIAL
            };
            for (k, (decoded, error, stop_at_eos)) in outcomes.into_iter().enumerate() {
                let i = index[k];
                if let Some(error) = error {
                    steps[i] = Some(Err(runtime(format!("Gemma 4 MTP decode failed: {error}"))));
                    continue;
                }
                decodes[i].sampler.copy_draw_state_from(&working[k]);
                let after = *decodes[i].state.session.statistics();
                steps[i] = Some(
                    StepTokens {
                        runner: self,
                        stop_at_eos,
                    }
                    .step(decoded, &before[k], &after)
                    .map(|mut step| {
                        step.execution_plan = plan;
                        step
                    }),
                );
            }
            Ok(steps
                .into_iter()
                .map(|step| step.unwrap_or_else(|| Err(Error::logic("Gemma 4 batch lost a step"))))
                .collect())
        })();
        self.record_fences(decodes.iter_mut().map(|item| &mut *item.state));
        result
    }

    fn advance_batch(
        &self,
        advances: &mut [TextRunnerAdvance<'_, Gemma4State>],
    ) -> Result<Vec<Result<()>>> {
        for item in advances.iter_mut() {
            item.state.component.fence.clear();
        }
        let result = (|| {
            if advances.len() < 2 {
                return Ok(text::default_advance_batch(self, advances));
            }
            for advance in advances.iter() {
                let position = advance.state.session.position() as usize;
                continuation::guard_writes(advance.state, position, position + 1)?;
            }
            let tokens = advances
                .iter()
                .map(|a| engine_token(a.token))
                .collect::<Result<Vec<_>>>()?;
            let result = {
                let mut sessions: Vec<&mut Session> =
                    advances.iter_mut().map(|a| &mut a.state.session).collect();
                Session::evaluate_batch(&mut sessions, &tokens)
            };
            let result = result.map_err(|e| runtime(format!("Gemma 4 batched decode failed: {e}")));
            Ok((0..advances.len()).map(|_| result.clone()).collect())
        })();
        self.record_fences(advances.iter_mut().map(|item| &mut *item.state));
        result
    }

    fn checkpoint_position(&self, state: &Gemma4State) -> Result<usize> {
        Ok(state.session.position() as usize)
    }

    /// `CreateComponentCacheResources`: checkpoint rows and private states
    /// live in committed host pages (registered with the GPU, read by the
    /// disk tier), transferred on pooled streams. The adapter lends no rows,
    /// so persistence never reads a slot through the observed-row copy.
    fn create_cache_resources(
        &self,
        ledger: &gufo_cache::ResourceLedger,
        ram_bytes: usize,
    ) -> Result<text::ComponentCacheResources<Gemma4State>> {
        let _ = ram_bytes;
        let adapter = Gemma4Adapter::new(
            Arc::clone(&self.model),
            self.max_context,
            self.component_identity.clone(),
        )
        .map_err(Error::invalid)?;
        let adapter: Arc<dyn gufo_cache::Adapter<Slot = Gemma4State>> = Arc::new(adapter);
        let hooks = text::component_cache_hooks();
        let mut resources =
            gufo_hip::cache_backing::component_cache_resources(adapter, ledger, hooks)?;
        // Restores order their copies before the model's stream (`upload`
        // to its home stream), which decode rounds use from the serving
        // thread: they stay inline there, not beside decoders.
        resources.restore_beside_decode = false;
        Ok(resources)
    }

    /// `ReconcileComponentState`: a restored or live session already stands
    /// at its checkpoint.
    fn reconcile_state(&self, state: &mut Gemma4State, position: usize) -> Result<()> {
        self.fenced(state, |state| {
            if state.session.position() as usize != position {
                return Err(Error::logic("Gemma 4 component state position differs"));
            }
            Ok(())
        })
    }
}

/// The runner calls on states, between clearing their capture fences and
/// recording them again (`continuation::CaptureFence`): every trait method
/// that may queue work for a state goes through [`Gemma4Runner::fenced`] or
/// [`Gemma4Runner::record_fences`].
impl Gemma4Runner {
    fn fenced<T>(&self, state: &mut Gemma4State, run: impl FnOnce(&mut Gemma4State) -> T) -> T {
        state.component.fence.clear();
        let result = run(state);
        self.record_fences(std::iter::once(state));
        result
    }

    /// Fences everything queued so far for `states`; a fence that cannot be
    /// recorded stays clear, so its capture gathers behind the model's
    /// stream instead.
    fn record_fences<'a>(&self, states: impl Iterator<Item = &'a mut Gemma4State>) {
        let exec = self.model.exec();
        for state in states {
            if state.component.fence.record(exec.stream()).is_err() {
                state.component.fence.clear();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_core::sampling::ReasoningBudget;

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
    fn budgets_are_widened_by_the_thought_header() {
        let config = SamplingConfig {
            reasoning_budget: Some(Arc::new(ReasoningBudget {
                tokens: 10,
                ..ReasoningBudget::default()
            })),
            ..SamplingConfig::default()
        };
        let widened = cover_thought_header(&config, 2);
        assert_eq!(
            widened.reasoning_budget.as_ref().map(|b| b.tokens),
            Some(12)
        );
        // The caller's budget is left alone.
        assert_eq!(config.reasoning_budget.as_ref().map(|b| b.tokens), Some(10));
        assert_eq!(
            cover_thought_header(&config, 0)
                .reasoning_budget
                .map(|b| b.tokens),
            Some(10)
        );
        assert!(
            cover_thought_header(&SamplingConfig::default(), 2)
                .reasoning_budget
                .is_none()
        );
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
