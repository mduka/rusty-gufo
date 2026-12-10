//! The rerank service over a loaded model
//! (`src/serving/embed/rerank_service.cpp`): model identity, readiness, the
//! checks of a model's scores, device loss and the service's metrics. The
//! model (Qwen3-Reranker's template, tokenizer and GPU engine) comes from its
//! own crate over `gufo-ext-rerank`, since this crate has no GPU dependency.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use gufo_core::text::CancellationCheck;
use gufo_ext_rerank::{RerankInput, RerankModel, RerankRequestOptions, RerankScores, RerankStatus};

use crate::rerank_metrics::{RerankMetrics, RerankRequestScope};

/// Most documents one request may carry (`RerankService::kMaxDocuments`).
pub const MAX_DOCUMENTS: usize = 2048;

/// A reranking model the host can open (`RerankProvider`): which model
/// directories it claims, the check of their artifacts and the loader.
#[derive(Clone, Copy)]
pub struct RerankProvider {
    pub id: &'static str,
    /// True when `model_root` is a checkpoint of this provider.
    pub probe: fn(&Path) -> bool,
    /// The first missing or unsupported artifact, if any.
    pub resolve: fn(&Path) -> Result<(), String>,
    /// Loads the model.
    pub create: fn(&Path) -> Result<Box<dyn RerankModel>, String>,
}

/// What the operator sets (`RerankServiceOptions`).
#[derive(Debug, Clone, Default)]
pub struct RerankServiceOptions {
    pub model_root: PathBuf,
    /// The name clients see. Empty takes the model's ID, then the model
    /// directory's name.
    pub model_id: String,
    /// Further IDs requests may name; `model_id` stays primary in listings
    /// and responses.
    pub model_aliases: Vec<String>,
}

/// Why a model's scores are unusable (`ScoresProblem`).
fn scores_problem(documents: usize, scores: &RerankScores) -> Option<&'static str> {
    if scores.scores.len() != documents || scores.token_counts.len() != documents {
        return Some("rerank runtime returned an inconsistent result");
    }
    if scores.scores.iter().any(|score| !score.is_finite()) {
        return Some("rerank runtime returned a non-finite score");
    }
    None
}

/// Serves one reranking model (`RerankService`).
pub struct RerankService {
    model: Option<Box<dyn RerankModel>>,
    /// The model was handed in rather than opened through a provider
    /// (Gufo's injected runner): it has no device turns of its own, so the
    /// service serializes its calls.
    injected: bool,
    runner_lock: Mutex<()>,
    model_root: PathBuf,
    model_id: String,
    model_aliases: Vec<String>,
    initialization_error: String,
    device_lost: AtomicBool,
    metrics: RerankMetrics,
}

impl RerankService {
    /// Serves `model` (Gufo's injected runner); the service serializes its
    /// calls.
    pub fn new(model: Box<dyn RerankModel>, options: RerankServiceOptions) -> Self {
        let mut service = Self::unloaded(options);
        service.model = Some(model);
        service.injected = true;
        service.name_model();
        service
    }

    /// Opens `options.model_root` with the first of `providers` whose probe
    /// claims it: its artifacts are checked, then the model loads. A service
    /// that failed is not ready and says why in
    /// [`Self::initialization_error`].
    pub fn open(providers: &[RerankProvider], options: RerankServiceOptions) -> Self {
        let mut service = Self::unloaded(options);
        let root = service.model_root.clone();
        let provider = if root.as_os_str().is_empty() {
            None
        } else {
            providers.iter().find(|provider| (provider.probe)(&root))
        };
        let Some(provider) = provider else {
            service.initialization_error =
                format!("rerank provider not available for model: {}", root.display());
            return service;
        };
        if let Err(error) = (provider.resolve)(&root) {
            service.initialization_error =
                format!("rerank model artifacts are incomplete: {error}");
            return service;
        }
        match (provider.create)(&root) {
            Ok(model) => {
                service.model = Some(model);
                service.name_model();
            }
            Err(error) => {
                service.initialization_error = format!("rerank model failed to load: {error}");
            }
        }
        service
    }

    fn unloaded(options: RerankServiceOptions) -> Self {
        let RerankServiceOptions { model_root, model_id, model_aliases } = options;
        Self {
            model: None,
            injected: false,
            runner_lock: Mutex::new(()),
            model_root,
            model_id,
            model_aliases,
            initialization_error: String::new(),
            device_lost: AtomicBool::new(false),
            metrics: RerankMetrics::new(),
        }
    }

    /// The name clients see: the one given, else the model's, else the model
    /// directory's (`NameModel`).
    fn name_model(&mut self) {
        if !self.model_id.is_empty() {
            return;
        }
        if let Some(model) = &self.model {
            self.model_id.clone_from(&model.info().model_id);
        }
        if self.model_id.is_empty() {
            self.model_id = self
                .model_root
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
        }
        if self.model_id.is_empty() {
            self.model_id = "rerank".into();
        }
    }

    pub fn ready(&self) -> bool {
        self.model.is_some()
    }

    /// True once any request reported [`RerankStatus::DeviceLost`].
    pub fn device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    pub fn initialization_error(&self) -> String {
        self.initialization_error.clone()
    }

    pub fn model_id(&self) -> String {
        self.model_id.clone()
    }

    /// True for the primary ID or a configured alias.
    pub fn serves_model(&self, name: &str) -> bool {
        name == self.model_id || self.model_aliases.iter().any(|alias| alias == name)
    }

    /// The configured aliases after the primary ID.
    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    pub fn backend_name(&self) -> String {
        if self.injected { "custom" } else { "extension" }.into()
    }

    /// The service's `/metrics` text (`RenderMetrics`).
    pub fn render_metrics(&self) -> String {
        self.metrics.registry.render()
    }

    fn mark_device_lost(&self) {
        if !self.device_lost.swap(true, Ordering::AcqRel) {
            self.metrics.device_lost.add(1);
        }
    }

    /// Scores `documents` against `query` as one request; the model receives
    /// the whole request. On success `scores` holds one score and one token
    /// count per document, all finite. `scores` is reset first. Every call
    /// counts in the service's metrics.
    pub fn rerank(
        &self,
        query: &RerankInput,
        documents: &[RerankInput],
        is_cancelled: Option<CancellationCheck>,
        scores: &mut RerankScores,
        error: &mut String,
        request: &RerankRequestOptions,
    ) -> RerankStatus {
        let mut scope = RerankRequestScope::new(&self.metrics);
        let status =
            self.rerank_admitted(query, documents, is_cancelled, scores, error, request, &scope);
        scope.finish(status, scores);
        status
    }

    #[allow(clippy::too_many_arguments)]
    fn rerank_admitted(
        &self,
        query: &RerankInput,
        documents: &[RerankInput],
        is_cancelled: Option<CancellationCheck>,
        scores: &mut RerankScores,
        error: &mut String,
        request: &RerankRequestOptions,
        scope: &RerankRequestScope,
    ) -> RerankStatus {
        *scores = RerankScores::default();
        let Some(model) = &self.model else {
            error.clone_from(&self.initialization_error);
            return if self.device_lost() {
                RerankStatus::DeviceLost
            } else {
                RerankStatus::Failed
            };
        };
        if self.device_lost() {
            *error = "rerank device lost".into();
            return RerankStatus::DeviceLost;
        }
        if documents.is_empty() {
            return RerankStatus::Ok;
        }
        scope.accepted(documents.len());
        let cancelled = || is_cancelled.as_ref().is_some_and(|cancelled| cancelled());
        if cancelled() {
            *error = "rerank request cancelled".into();
            return RerankStatus::Cancelled;
        }
        let status = if self.injected {
            let _turn = self.runner_lock.lock().unwrap_or_else(|e| e.into_inner());
            model.rerank(query, documents, request, is_cancelled.as_ref(), scores, error)
        } else {
            let status =
                model.rerank(query, documents, request, is_cancelled.as_ref(), scores, error);
            if model.device_lost() {
                self.mark_device_lost();
            }
            status
        };
        if status == RerankStatus::DeviceLost {
            self.mark_device_lost();
        }
        if status != RerankStatus::Ok {
            return status;
        }
        if cancelled() {
            *error = "rerank request cancelled".into();
            return RerankStatus::Cancelled;
        }
        if let Some(problem) = scores_problem(documents.len(), scores) {
            *error = problem.into();
            return RerankStatus::Failed;
        }
        status
    }
}
