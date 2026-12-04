//! The bounded Qwen3-ASR service (`src/cli/serve/asr_service.cpp`).

use std::path::{Path, PathBuf};

use std::sync::Arc;

use gufo_core::cancellable_gate::CancellableGate;

use crate::asr_metrics::{AsrMetrics, AsrRequestScope, MeteredLiveTranscription};
use crate::asr_model::{
    AsrRunner, LiveTranscriber, LiveTranscription, TextSink, TranscriptionError,
    TranscriptionRequest, TranscriptionResult,
};

/// Whether the checkpoint at the model root is the supported 1.7B model
/// (`LoadModelConfigFromPath` + `IsSupportedModelConfig`). The config parser
/// lives with the engine crate, which this crate cannot depend on, so the
/// binary supplies it.
pub type ModelValidator = Box<dyn Fn(&Path) -> bool + Send + Sync>;

/// Creates the native runtime from the model root and the context capacity
/// (`TranscriptionHipRuntime::Create`); the error is the load message.
pub type AsrRuntimeFactory = Box<dyn FnOnce(&Path, usize) -> Result<AsrRunner, String> + Send>;

pub struct AsrServiceOptions {
    pub model_root: PathBuf,
    pub native_context_tokens: usize,
    /// Rejects unsupported checkpoints through `model_validator` (none
    /// supplied counts as unsupported).
    pub validate_model: bool,
    pub model_validator: Option<ModelValidator>,
    pub model_id: String,
    /// Further IDs requests may name; `model_id` stays primary in listings
    /// and responses.
    pub model_aliases: Vec<String>,
    /// The transcription runtime. Without one, `runtime_factory` creates the
    /// native runtime after validation, as C++ does; this crate has no GPU
    /// code, so one of the two is required. The native runtime admits work
    /// per audio chunk itself, so other requests' frontend work proceeds
    /// while the GPU is busy; an injected runner goes through the service's
    /// FIFO gate.
    pub runner: Option<AsrRunner>,
    pub runtime_factory: Option<AsrRuntimeFactory>,
    /// Live transcription, for models that support it (`live`).
    pub live: Option<Box<dyn LiveTranscriber>>,
}

impl Default for AsrServiceOptions {
    fn default() -> Self {
        Self {
            model_root: PathBuf::new(),
            native_context_tokens: 1024,
            validate_model: true,
            model_validator: None,
            model_id: String::new(),
            model_aliases: Vec::new(),
            runner: None,
            runtime_factory: None,
            live: None,
        }
    }
}

pub struct AsrService {
    model_id: String,
    model_aliases: Vec<String>,
    runner: Option<AsrRunner>,
    live: Option<Box<dyn LiveTranscriber>>,
    /// The runner is the native runtime, which admits per chunk.
    native: bool,
    initialization_error: String,
    transcription_gate: CancellableGate,
    metrics: Arc<AsrMetrics>,
    ready: bool,
}

impl AsrService {
    pub fn new(options: AsrServiceOptions) -> Self {
        let AsrServiceOptions {
            model_root,
            native_context_tokens,
            validate_model,
            model_validator,
            mut model_id,
            model_aliases,
            runner,
            runtime_factory,
            live,
        } = options;
        let unready = |model_id: String, error: &str| Self {
            model_id,
            model_aliases: Vec::new(),
            runner: None,
            live: None,
            native: false,
            initialization_error: error.into(),
            transcription_gate: CancellableGate::default(),
            metrics: Arc::default(),
            ready: false,
        };
        if validate_model && !model_validator.is_some_and(|valid| valid(&model_root)) {
            return unready(model_id, "Qwen3-ASR service requires the supported 1.7B model");
        }
        if model_id.is_empty() {
            model_id = "qwen3-asr-1.7b".into();
        }
        let native = runner.is_none();
        let runner = match (runner, runtime_factory) {
            (Some(runner), _) => runner,
            (None, Some(factory)) => match factory(&model_root, native_context_tokens) {
                Ok(runner) => runner,
                Err(error) => return unready(model_id, &error),
            },
            (None, None) => {
                return unready(
                    model_id,
                    "Qwen3-ASR requires an injected transcription runtime in this build",
                );
            }
        };
        Self {
            model_id,
            model_aliases,
            runner: Some(runner),
            live,
            native,
            initialization_error: String::new(),
            transcription_gate: CancellableGate::default(),
            metrics: Arc::default(),
            ready: true,
        }
    }

    pub fn ready(&self) -> bool {
        self.ready
    }

    pub fn initialization_error(&self) -> String {
        self.initialization_error.clone()
    }

    pub fn model_id(&self) -> String {
        self.model_id.clone()
    }

    /// Whether requests may name `name`: the primary ID, the built-in
    /// `qwen3-asr` and `qwen3-asr-1.7b`, or a configured alias.
    pub fn serves_model(&self, name: &str) -> bool {
        name == self.model_id
            || name == "qwen3-asr"
            || name == "qwen3-asr-1.7b"
            || self.model_aliases.iter().any(|alias| alias == name)
    }

    /// The configured aliases after the primary ID.
    pub fn model_aliases(&self) -> &[String] {
        &self.model_aliases
    }

    pub fn backend_name(&self) -> String {
        "native-hip".into()
    }

    /// The service's `/metrics` text (`RenderMetrics`).
    pub fn render_metrics(&self) -> String {
        self.metrics.registry.render()
    }

    /// Transcribes after FIFO admission (cancellable while queued), which
    /// the native runtime does per chunk itself. `on_text` receives the
    /// cumulative transcript. Every call counts in the service's metrics.
    pub fn transcribe(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        let mut scope = AsrRequestScope::new(&self.metrics);
        let outcome = self.transcribe_admitted(request, on_text, is_cancelled);
        match &outcome {
            Ok(result) => scope.succeeded(result),
            Err(_) if is_cancelled() => scope.cancelled(),
            Err(error) if error.invalid_audio => scope.invalid_audio(),
            Err(_) => {}
        }
        outcome
    }

    fn transcribe_admitted(
        &self,
        request: &TranscriptionRequest,
        on_text: Option<TextSink<'_>>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<TranscriptionResult, TranscriptionError> {
        let Some(runner) = self.runner.as_ref().filter(|_| self.ready) else {
            return Err(self.initialization_error.clone().into());
        };
        if self.native {
            return runner(request, on_text, is_cancelled);
        }
        let _lease = self.transcription_gate.acquire(is_cancelled)?;
        runner(request, on_text, is_cancelled)
    }

    /// Live transcription while audio arrives, when the model supports it.
    pub fn supports_live(&self) -> bool {
        self.ready && self.live.is_some()
    }

    /// A live transcription of a stream at `rate` Hz.
    pub fn create_live_transcription(
        &self,
        rate: u32,
    ) -> Result<Box<dyn LiveTranscription + '_>, String> {
        match self.live.as_ref().filter(|_| self.ready) {
            Some(live) => {
                let live = live.create(rate)?;
                Ok(Box::new(MeteredLiveTranscription::new(live, self.metrics.clone(), rate)))
            }
            None => Err("live transcription is not supported by this model".into()),
        }
    }
}
