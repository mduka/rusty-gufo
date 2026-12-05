//! The embedding service over a loaded model
//! (`src/cli/serve/embedding_service.cpp`): model identity, readiness, the
//! checkpoint's named prompts, admission of a model that does not admit
//! requests itself, the media reads of a request and the checks of its
//! result. The model (EmbeddingGemma 2's tokenizer, media preprocessing and
//! GPU encoder) comes from its own crate over `gufo-ext-embedding`, since
//! this crate has no GPU dependency.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use gufo_core::json;
use gufo_core::text::CancellationCheck;
use gufo_ext_embedding::{
    EmbeddingBatch, EmbeddingInput, EmbeddingModel, EmbeddingPart, EmbeddingRequestOptions,
    EmbeddingStatus, IMAGE_SOFT_TOKEN_BUDGETS, MediaReader,
};

use crate::embedding_metrics::{EmbeddingMetrics, EmbeddingRequestScope};
use crate::image_url::{ImageReadBudget, read_audio_url, read_image_url, read_video_url};
use crate::logging;

/// The refusal of a model directory no embedding model probes as its own
/// (`kInvalidModel`).
pub const INVALID_MODEL: &str = "embedding service requires an EmbeddingGemma 2 model directory";

/// The public ID when neither the operator nor the model names one.
const DEFAULT_MODEL_ID: &str = "embeddinggemma-2";

/// `SupportedImageSoftTokens`.
pub fn supported_image_soft_tokens(max_soft_tokens: u32) -> bool {
    IMAGE_SOFT_TOKEN_BUDGETS.contains(&max_soft_tokens)
}

/// What the operator sets.
#[derive(Debug, Clone, Default)]
pub struct EmbeddingServiceOptions {
    /// The public ID; empty takes the model's.
    pub model_id: String,
    /// Further IDs requests may name; `model_id` stays primary in listings
    /// and responses.
    pub model_aliases: Vec<String>,
    /// Named input prefixes, as in a checkpoint's
    /// config_sentence_transformers.json `prompts`.
    pub prompts: BTreeMap<String, String>,
    /// Prompt applied when a request names none; empty applies none. Must
    /// name an entry of `prompts`.
    pub default_prompt_name: String,
}

/// `LoadSentenceTransformerPrompts`: the `prompts` of
/// `model_root`/config_sentence_transformers.json. A missing file yields no
/// prompts; a malformed one fails.
pub fn load_sentence_transformer_prompts(
    model_root: &Path,
) -> Result<BTreeMap<String, String>, String> {
    let path = model_root.join("config_sentence_transformers.json");
    let mut prompts = BTreeMap::new();
    let Ok(text) = std::fs::read(&path) else {
        return Ok(prompts);
    };
    let root = json::parse(&text).map_err(|e| format!("{}: {}", path.display(), e.message()))?;
    let table = if root.is_object() { root.find("prompts") } else { None };
    let Some(table) = table.filter(|table| !table.is_null()) else {
        return Ok(prompts);
    };
    if !table.is_object() {
        return Err(format!("{}: 'prompts' must be an object", path.display()));
    }
    for (name, value) in table.members() {
        if !value.is_string() {
            return Err(format!("{}: prompt '{name}' must be a string", path.display()));
        }
        prompts.entry(name.clone()).or_insert_with(|| value.str().to_owned());
    }
    Ok(prompts)
}

fn has_usable_prefix_norm(values: &[f32], dimensions: usize) -> bool {
    let sum: f64 = values[..dimensions].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    sum > 0.0 && sum.is_finite()
}

/// Why a model's batch is unusable (`BatchProblem`).
fn batch_problem(
    inputs: usize,
    batch: &EmbeddingBatch,
    truncate_to: usize,
) -> Option<&'static str> {
    if batch.embeddings.len() != inputs || batch.token_counts.len() != inputs {
        return Some("embedding runtime returned an inconsistent batch");
    }
    for values in &batch.embeddings {
        if values.is_empty() {
            return Some("embedding runtime returned an empty embedding");
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Some("embedding runtime returned a non-finite value");
        }
        if truncate_to != 0
            && truncate_to < values.len()
            && !has_usable_prefix_norm(values, truncate_to)
        {
            return Some("embedding cannot be truncated to the requested size");
        }
    }
    None
}

/// The media reads of one request: data URLs and public HTTPS downloads
/// within one [`ImageReadBudget`], whose deadline starts when the model
/// does.
struct RequestMedia(ImageReadBudget);

impl MediaReader for RequestMedia {
    fn read_image(&mut self, url: &str) -> Result<Vec<u8>, String> {
        read_image_url(url, &mut self.0).map_err(|e| e.message().to_owned())
    }

    fn read_audio(&mut self, url: &str) -> Result<Vec<u8>, String> {
        read_audio_url(url, &mut self.0).map_err(|e| e.message().to_owned())
    }

    fn read_video(&mut self, url: &str) -> Result<Vec<u8>, String> {
        read_video_url(url, &mut self.0).map_err(|e| e.message().to_owned())
    }
}

/// The text, image, video and audio embedding service over a loaded model.
pub struct EmbeddingService {
    model: Box<dyn EmbeddingModel>,
    model_id: String,
    model_aliases: Vec<String>,
    prompts: BTreeMap<String, String>,
    default_prompt_name: String,
    /// Admits one request at a time to a model that does not admit requests
    /// itself.
    admission: Mutex<()>,
    device_lost: AtomicBool,
    metrics: EmbeddingMetrics,
    initialization_error: String,
    ready: bool,
}

impl EmbeddingService {
    /// Serves the loaded `model`; it is not ready when the default prompt
    /// name is not one of the prompts.
    pub fn new(model: Box<dyn EmbeddingModel>, options: EmbeddingServiceOptions) -> Self {
        let EmbeddingServiceOptions { mut model_id, model_aliases, prompts, default_prompt_name } =
            options;
        if model_id.is_empty() {
            model_id.clone_from(&model.info().model_id);
        }
        if model_id.is_empty() {
            model_id = DEFAULT_MODEL_ID.into();
        }
        let mut service = Self {
            model,
            model_id,
            model_aliases,
            prompts,
            default_prompt_name,
            admission: Mutex::new(()),
            device_lost: AtomicBool::new(false),
            metrics: EmbeddingMetrics::new(),
            initialization_error: String::new(),
            ready: true,
        };
        let name = &service.default_prompt_name;
        if !name.is_empty() && !service.prompts.contains_key(name) {
            service.initialization_error =
                format!("--default-prompt-name '{name}' is not a prompt of this model");
            service.ready = false;
        }
        service
    }

    /// The prefix registered under `name`.
    pub fn prompt(&self, name: &str) -> Option<&str> {
        self.prompts.get(name).map(String::as_str)
    }

    pub fn default_prompt_name(&self) -> &str {
        &self.default_prompt_name
    }

    pub fn ready(&self) -> bool {
        self.ready
    }

    /// True once any request reported [`EmbeddingStatus::DeviceLost`].
    pub fn device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    pub fn initialization_error(&self) -> String {
        self.initialization_error.clone()
    }

    pub fn model_id(&self) -> String {
        self.model_id.clone()
    }

    /// Whether requests may name `name`: the primary ID, a configured alias
    /// or a name the model declares.
    pub fn serves_model(&self, name: &str) -> bool {
        name == self.model_id
            || self.model_aliases.iter().any(|alias| alias == name)
            || self.model.info().aliases.iter().any(|alias| alias == name)
    }

    /// The configured aliases after the primary ID.
    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    pub fn backend_name(&self) -> String {
        "native-hip".into()
    }

    /// Embeds `texts` as one request (see [`Self::embed_inputs`]).
    pub fn embed(
        &self,
        texts: &[String],
        is_cancelled: Option<CancellationCheck>,
        batch: &mut EmbeddingBatch,
        error: &mut String,
    ) -> EmbeddingStatus {
        let inputs: Vec<EmbeddingInput> = texts
            .iter()
            .map(|text| EmbeddingInput { content: vec![EmbeddingPart::text(text.clone())] })
            .collect();
        self.embed_inputs(
            &inputs,
            is_cancelled,
            batch,
            error,
            &EmbeddingRequestOptions::default(),
            0,
        )
    }

    /// The service's `/metrics` text (`RenderMetrics`).
    pub fn render_metrics(&self) -> String {
        self.metrics.registry.render()
    }

    /// Embeds `inputs` as one request. A model that admits requests itself
    /// lets concurrent requests share device batches in arrival order, so a
    /// long request does not block shorter ones until it finishes; any other
    /// model takes one request at a time. Returns `Cancelled` for a request
    /// cancelled before the model takes it, before one of its batches
    /// reaches the device or before its result is returned. A nonzero
    /// `truncate_to` is the dimension count the caller keeps; the call fails
    /// when an embedding's prefix of that length has no usable norm. `batch`
    /// is reset first. Every call counts in the service's metrics.
    pub fn embed_inputs(
        &self,
        inputs: &[EmbeddingInput],
        is_cancelled: Option<CancellationCheck>,
        batch: &mut EmbeddingBatch,
        error: &mut String,
        request: &EmbeddingRequestOptions,
        truncate_to: usize,
    ) -> EmbeddingStatus {
        let mut scope = EmbeddingRequestScope::new(&self.metrics);
        let status =
            self.embed_admitted(inputs, is_cancelled, batch, error, request, truncate_to, &scope);
        scope.finish(status, batch);
        status
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_admitted(
        &self,
        inputs: &[EmbeddingInput],
        is_cancelled: Option<CancellationCheck>,
        batch: &mut EmbeddingBatch,
        error: &mut String,
        request: &EmbeddingRequestOptions,
        truncate_to: usize,
        scope: &EmbeddingRequestScope,
    ) -> EmbeddingStatus {
        *batch = EmbeddingBatch::default();
        if !self.ready {
            *error = self.initialization_error.clone();
            return EmbeddingStatus::Failed;
        }
        scope.accepted(inputs);
        let cancelled = || is_cancelled.as_ref().is_some_and(|cancelled| cancelled());
        let embed = |batch: &mut EmbeddingBatch, error: &mut String| {
            let mut media = RequestMedia(ImageReadBudget::default());
            self.model.embed(inputs, request, &mut media, is_cancelled.as_ref(), batch, error)
        };
        let status = if self.model.info().concurrent {
            embed(batch, error)
        } else {
            let _admitted = self.admission.lock().unwrap_or_else(|e| e.into_inner());
            if cancelled() {
                *error = "embedding request cancelled".into();
                return EmbeddingStatus::Cancelled;
            }
            embed(batch, error)
        };
        if status == EmbeddingStatus::DeviceLost && !self.device_lost.swap(true, Ordering::AcqRel) {
            self.metrics.device_lost.add(1);
            logging::error(
                "embedding",
                &format!("event=device_lost remedy=restart reason={error}"),
            );
        }
        if status != EmbeddingStatus::Ok {
            return status;
        }
        if cancelled() {
            *error = "embedding request cancelled".into();
            return EmbeddingStatus::Cancelled;
        }
        if let Some(problem) = batch_problem(inputs.len(), batch, truncate_to) {
            *error = problem.into();
            return EmbeddingStatus::Failed;
        }
        status
    }
}
