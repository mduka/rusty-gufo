//! Package probing and the shared model handle (`loom_model.hpp`).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_core::json::{self, Value};
use gufo_core::text::{Error, Result};
use gufo_loom_embed::{Info, LogitsInfo, OpenOptions, Runtime, TextEmbed};
use sha2::{Digest as _, Sha256};

use crate::package::{self, Gpu, Override, Resolved};

/// Retained row checkpoints, and host blocks naming them in Gufo's cache.
pub(crate) const CHECKPOINTS: usize = 64;

/// The manifest of a package path: `<dir>/model.json`, or the path itself
/// when it names a model.json.
pub(crate) fn manifest_path(model_root: &Path) -> Option<PathBuf> {
    let path =
        if model_root.is_dir() { model_root.join("model.json") } else { model_root.to_path_buf() };
    (path.file_name().is_some_and(|name| name == "model.json") && path.is_file()).then_some(path)
}

/// A Loom model card with programs and a service of kind `text`
/// (`ProbeLoomText`).
pub fn probe(model_root: &Path) -> bool {
    let Some(manifest) = manifest_path(model_root) else {
        return false;
    };
    if std::fs::metadata(&manifest).map_or(true, |m| m.len() > 4 << 20) {
        return false;
    }
    let Some(card) = std::fs::read(&manifest).ok().and_then(|text| json::parse(&text).ok()) else {
        return false;
    };
    let Some(services) = card.find("services").filter(|s| s.is_object()) else {
        return false;
    };
    card.contains("schema_version")
        && card.contains("programs")
        && services
            .members()
            .iter()
            .any(|(_, service)| service.is_object() && service.member_str("kind", "") == "text")
}

/// The speculative backend a command selected (`TextSpeculativeBackend`).
/// Loom drafts with the package's drafter whatever it is; the backend names
/// the option that gives a draft model and the refusal of a package without
/// a drafter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpeculativeBackend {
    #[default]
    Disabled,
    Mtp,
    DFlash,
    DSpark,
}

impl SpeculativeBackend {
    /// The option that gave the draft model, for errors (`DraftOption`).
    pub fn draft_option(self) -> &'static str {
        match self {
            Self::DFlash => "--dflash-model",
            Self::DSpark => "--dspark-model",
            Self::Disabled | Self::Mtp => "--mtp-model",
        }
    }

    /// The `--speculative` value that selected the backend, for errors
    /// (`BackendName`).
    pub fn name(self) -> &'static str {
        match self {
            Self::DFlash => "dflash2",
            Self::DSpark => "dspark",
            Self::Disabled | Self::Mtp => "mtp",
        }
    }
}

/// How Gufo's options size and complete a package: `sessions` rows, each
/// able to reach `max_context` (the package's context when zero), and the
/// files given for its vision or draft group.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoomOptions {
    pub model_path: String,
    pub sessions: usize,
    /// `--context`; zero is the package's own.
    pub max_context: u32,
    /// A disk cache tier is configured: checkpoints travel as images.
    pub disk_cache: bool,
    /// `--cache-ram-bytes` when set; zero lets the runner size its images.
    pub ram_cache_bytes: usize,
    /// `--mmproj`: replaces the card's vision file.
    pub vision_model_path: Option<PathBuf>,
    /// `--speculative`: a package without a drafter refuses it.
    pub speculative: SpeculativeBackend,
    /// `--speculative off` was given (`speculative` is then `Disabled`): a
    /// package with a drafter decodes without it; without the option it
    /// drafts.
    pub speculative_off: bool,
    /// The draft model, given by `speculative`'s draft option: replaces the
    /// card's draft file.
    pub draft_model: Option<PathBuf>,
}

/// Retained checkpoints by the ID their cache payload names, each with the
/// use clock when it was captured or last restored.
pub(crate) struct Checkpoints<C> {
    retained: HashMap<u64, (C, u64)>,
    next_id: u64,
    clock: u64,
}

impl<C> Default for Checkpoints<C> {
    fn default() -> Self {
        Self { retained: HashMap::new(), next_id: 1, clock: 0 }
    }
}

impl<C> Checkpoints<C> {
    /// Keeps a checkpoint a cache payload names; its ID (`Keep`).
    pub fn keep(&mut self, checkpoint: C) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.clock += 1;
        self.retained.insert(id, (checkpoint, self.clock));
        id
    }

    /// A checkpoint a restore is about to use: it becomes the most recently
    /// used (`Use`).
    pub fn use_checkpoint(&mut self, id: u64) -> Option<&C> {
        let (checkpoint, used) = self.retained.get_mut(&id)?;
        self.clock += 1;
        *used = self.clock;
        Some(checkpoint)
    }

    /// Takes out the least recently used one: captured or restored last
    /// longest ago.
    fn take_least_recent(&mut self) -> Option<C> {
        let (&id, _) = self.retained.iter().min_by_key(|(_, (_, used))| *used)?;
        self.take(id)
    }

    fn take(&mut self, id: u64) -> Option<C> {
        self.retained.remove(&id).map(|(checkpoint, _)| checkpoint)
    }

    fn drain(&mut self) -> Vec<C> {
        self.retained.drain().map(|(_, (checkpoint, _))| checkpoint).collect()
    }
}

/// What the model lock guards: the package handle, the checkpoints Gufo's
/// cache names, and the runner state Gufo serializes on the same mutex.
pub(crate) struct Inner<E: TextEmbed> {
    pub embed: E,
    pub checkpoints: Checkpoints<E::Checkpoint>,
    /// The package's reasoning close, learned from output when templates
    /// hide it.
    pub close_tokens: Vec<i32>,
    /// Whether recently prepared prompts end inside reasoning, by the
    /// SHA-256 of their chat body.
    pub recent_reasoning: Vec<([u8; 32], bool)>,
}

impl<E: TextEmbed> Inner<E> {
    /// Keeps a checkpoint a cache payload names; its ID.
    pub fn keep(&mut self, checkpoint: E::Checkpoint) -> u64 {
        self.checkpoints.keep(checkpoint)
    }

    /// Restores `row` from checkpoint `id`, which becomes the most recently
    /// used; false when it is gone or pool capacity is short. The runtime's
    /// result, for [`LoomModel::run`].
    pub fn restore(&mut self, row: u32, id: u64) -> gufo_loom_embed::Result<bool> {
        let Some(checkpoint) = self.checkpoints.use_checkpoint(id) else {
            return Ok(false);
        };
        self.embed.row_restore(row, checkpoint)
    }

    /// Releases the least recently used retained checkpoint, captured or
    /// restored last longest ago (its cache entry then misses); false when
    /// none is left. Used when the device pool cannot back a row. A prefix
    /// every request restores, such as a shared system prompt, stays
    /// (`ReleaseLeastRecent`).
    pub fn release_least_recent(&mut self) -> bool {
        let Some(checkpoint) = self.checkpoints.take_least_recent() else {
            return false;
        };
        self.embed.checkpoint_release(checkpoint);
        true
    }

    pub fn release(&mut self, id: u64) {
        if let Some(checkpoint) = self.checkpoints.take(id) {
            self.embed.checkpoint_release(checkpoint);
        }
    }
}

impl<E: TextEmbed> Drop for Inner<E> {
    fn drop(&mut self) {
        for checkpoint in self.checkpoints.drain() {
            self.embed.checkpoint_release(checkpoint);
        }
    }
}

/// Checkpoint IDs whose cache payloads are gone, released by the next
/// holder of the model lock (a payload may die while the lock is held).
#[derive(Default)]
pub(crate) struct Releases(Mutex<Vec<u64>>);

impl Releases {
    pub fn push(&self, id: u64) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push(id);
    }

    fn take(&self) -> Vec<u64> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// `what` failed: the runtime's message (`LoomModel::Check`).
pub(crate) fn check<T>(result: gufo_loom_embed::Result<T>, what: &str) -> Result<T> {
    result.map_err(|error| Error::runtime(format!("loom: {what}: {}", error.message())))
}

/// Loom refused the call before submitting any work: the status codes of
/// its plan and reservation checks. The model stays usable (`Refused`).
fn refused(error: &str) -> bool {
    ["INVALID_ARGUMENT", "OUT_OF_RANGE", "FAILED_PRECONDITION", "RESOURCE_EXHAUSTED"]
        .iter()
        .any(|code| error.contains(code))
}

/// One opened package; every Loom call is serialized on its lock.
pub struct LoomModel<E: TextEmbed> {
    // Dropped first: Loom closes the package before its private directory
    // goes.
    inner: Mutex<Inner<E>>,
    _package: Resolved,
    releases: Arc<Releases>,
    info: Info,
    draft_depth: u32,
    logits: LogitsInfo,
    chat_config: Option<Value>,
    extra_stops: Vec<i32>,
    fingerprint: String,
    /// A [`Self::run`] call failed: the model can no longer serve.
    failed: AtomicBool,
}

impl<E: TextEmbed> LoomModel<E> {
    /// Opens the package of `options` on `runtime`'s default device, the
    /// first AMD GPU, with the preset for that GPU.
    pub fn open<R: Runtime<Embed = E>>(runtime: &R, options: &LoomOptions) -> Result<Self> {
        let path = &options.model_path;
        let mut overrides = BTreeMap::new();
        if let Some(vision) = &options.vision_model_path {
            overrides.insert(
                "vision".to_owned(),
                Override { file: vision.clone(), option: "--mmproj".into() },
            );
        }
        if let Some(draft) = &options.draft_model {
            overrides.insert(
                "draft".to_owned(),
                Override { file: draft.clone(), option: options.speculative.draft_option().into() },
            );
        }
        // The preset follows the GPU Loom opens by default, as its driver
        // reports it.
        let gpu = match runtime.query_gpu() {
            Ok(gpu) => Gpu { target: gpu.target, memory_bytes: gpu.memory_bytes },
            Err(error) => {
                warn(&format!("cannot read the GPU from the Loom driver ({})", error.message()));
                Gpu::default()
            }
        };
        let package = package::resolve(path, &overrides, &gpu, gufo_loom_embed::HRX_LOOM)?;
        if !package.note.is_empty() {
            eprintln!("loom: {}", package.note);
        }
        if !package.warning.is_empty() {
            warn(&package.warning);
        }
        if package.overlay.is_some() {
            eprintln!("loom: parameter files found by origin in the model directory");
        }
        let mut open = OpenOptions {
            model_path: package.load_path.clone(),
            preset: package.preset.clone(),
            // Gufo sizes the pool in tokens (row_context), not bytes.
            memory_bytes: 0,
            rows: u32::try_from(options.sessions.max(1)).unwrap_or(u32::MAX),
            checkpoints: CHECKPOINTS as u32,
            // The logits capability whenever the package declares it.
            logits: declares_logits(Path::new(path)),
            // A disk tier stores checkpoint images, which need elastic state.
            elastic: options.disk_cache,
            // Every row's full context, committed at load: Gufo admits
            // requests per session, so the pool never refuses one it
            // admitted.
            row_context: if options.max_context != 0 {
                u64::from(options.max_context)
            } else {
                u64::from(u32::MAX)
            },
            span_capacity: 0,
        };
        let mut opened = runtime.open(&open);
        // Loom's compiler can reject a package's kernels at a small span
        // count that a wider one compiles (Qwen4 35B-A3B at 3 or 4 sessions:
        // TARGET/034 in head_q6_k_wmma_m32). One epoch never holds more
        // spans than rows, so more capacity only pads the per-span regions:
        // retry once with a multiple of 8.
        let rows = open.rows;
        let wider = rows.div_ceil(8) * 8;
        if let Err(error) = &opened
            && wider > rows
            && error.message().contains("TARGET/")
        {
            warn(&format!(
                "the package's kernels do not compile for {rows} sessions ({}); opening with \
                 room for {wider}",
                error.message()
            ));
            open.span_capacity = wider;
            opened = runtime.open(&open);
        }
        let mut embed = match opened {
            Ok(embed) => embed,
            Err(error) if open.logits => {
                // A package whose state cannot return rows still serves.
                eprintln!(
                    "loom: logits unavailable ({}); sampling stays on the device",
                    error.message()
                );
                open.logits = false;
                runtime
                    .open(&open)
                    .map_err(|error| Error::runtime(format!("loom: {}", error.message())))?
            }
            Err(error) => return Err(Error::runtime(format!("loom: {}", error.message()))),
        };
        let info = embed.info().clone();
        // Loom drafts with the package's drafter: speculation without one
        // would decode autoregressively, so it is refused rather than ignored.
        if options.speculative != SpeculativeBackend::Disabled && info.draft_depth == 0 {
            return Err(Error::runtime(format!(
                "loom: --speculative {} needs a drafter, and this package has none; give one \
                 with {}",
                options.speculative.name(),
                options.speculative.draft_option()
            )));
        }
        // --speculative off decodes without the package's drafter.
        let draft_depth = if options.speculative_off { 0 } else { info.draft_depth };
        if options.speculative_off && info.draft_depth != 0 {
            eprintln!("loom: --speculative off: decoding without the package's drafter");
        }
        let logits = embed.logits_info();
        Ok(Self {
            inner: Mutex::new(Inner {
                embed,
                checkpoints: Checkpoints::default(),
                close_tokens: Vec::new(),
                recent_reasoning: Vec::new(),
            }),
            chat_config: load_chat_config(Path::new(path)),
            extra_stops: load_extra_stops(Path::new(path)),
            fingerprint: package_fingerprint(Path::new(path), &package.preset),
            _package: package,
            releases: Arc::new(Releases::default()),
            info,
            draft_depth,
            logits,
            failed: AtomicBool::new(false),
        })
    }

    /// [`check`] for calls that run the text model's device work: row
    /// reservations and resets, epochs, logits, checkpoint pins and restores
    /// (`Run`). Checkpoint images and image projection keep `check`: they
    /// commit memory or run a separate component outside the model's
    /// epochs, so their failure does not show that the model failed. Loom
    /// refuses an invalid plan or a reservation with the codes [`refused`]
    /// lists; any other failure ends the model, which keeps the failed work
    /// for its destruction, so every later call fails too. The model then
    /// reports itself lost ([`Self::failed`]), and the server stops serving
    /// it, as loom-serve retires a failed registration. A failure reported
    /// with a refusal code (device memory exhausted during submitted work)
    /// still goes unnoticed: the runtime returns only the status text.
    pub(crate) fn run<T>(&self, result: gufo_loom_embed::Result<T>, what: &str) -> Result<T> {
        result.map_err(|error| {
            let error = error.message();
            if !refused(error) && !self.failed.swap(true, Ordering::AcqRel) {
                eprintln!(
                    "loom: error: the model failed ({what}: {error}); it cannot serve until \
                     restarted"
                );
            }
            Error::runtime(format!("loom: {what}: {error}"))
        })
    }

    /// A [`Self::run`] call failed: the model can no longer serve.
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// The model lock; checkpoints whose payloads died are released first.
    pub(crate) fn lock(&self) -> MutexGuard<'_, Inner<E>> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        for id in self.releases.take() {
            inner.release(id);
        }
        inner
    }

    pub(crate) fn releases(&self) -> &Arc<Releases> {
        &self.releases
    }

    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Verified tokens per drafted step: the package's, or zero when the
    /// package has no drafter or --speculative off turned it off.
    pub fn draft_depth(&self) -> u32 {
        self.draft_depth
    }

    /// Tokens beside the package's stop token that end a response
    /// (llm_config.json `extra_eos_ids`, as llama.cpp's end-of-generation
    /// tokens): Loom's sampler stops only at the stop token, so the runner
    /// ends the response at these itself. Gemma 4 writes `<|tool_response>`
    /// after its calls, then `<eos>` (`ExtraStop`).
    pub fn extra_stop(&self, id: i32) -> bool {
        self.extra_stops.contains(&id)
    }

    /// The logits capability of this load (`enabled`: rows can be read).
    pub fn logits(&self) -> &LogitsInfo {
        &self.logits
    }

    /// The package's chat dialect: the "chat" object of its
    /// llm_config.json, when it has one.
    pub fn chat_config(&self) -> Option<&Value> {
        self.chat_config.as_ref()
    }

    /// The package's manifest and programs (and the preset): persisted
    /// state is only valid for the same ones.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
}

/// A warning said once at load (`Host::Log` at warning level).
pub(crate) fn warn(message: &str) {
    eprintln!("loom: warning: {message}");
}

/// The "chat" object of the package's llm_config.json.
fn load_chat_config(path: &Path) -> Option<Value> {
    let manifest = manifest_path(path)?;
    let text = std::fs::read(manifest.parent()?.join("llm_config.json")).ok()?;
    let config = json::parse(&text).ok()?;
    config.find("chat").filter(|chat| chat.is_object()).cloned()
}

/// llm_config.json's `extra_eos_ids`; none without the file
/// (`LoadExtraStops`).
fn load_extra_stops(path: &Path) -> Vec<i32> {
    let config = manifest_path(path)
        .and_then(|manifest| std::fs::read(manifest.parent()?.join("llm_config.json")).ok())
        .and_then(|text| json::parse(&text).ok());
    let Some(extra) =
        config.as_ref().and_then(|c| c.find("extra_eos_ids")).filter(|e| e.is_array())
    else {
        return Vec::new();
    };
    extra.items().iter().filter(|id| id.is_number()).map(|id| id.as_size(0) as i32).collect()
}

/// The card declares `llm.logits` (the package carries the readback).
fn declares_logits(path: &Path) -> bool {
    manifest_path(path)
        .and_then(|manifest| std::fs::read(manifest).ok())
        .is_some_and(|text| text.windows(12).any(|window| window == b"\"llm.logits\""))
}

/// SHA-256 of the preset, model.json and the package's programs in path
/// order (`PackageFingerprint`).
fn package_fingerprint(path: &Path, preset: &str) -> String {
    let root = package::package_root(path);
    let mut programs: Vec<PathBuf> = std::fs::read_dir(root.join("program"))
        .map(|entries| {
            entries.flatten().map(|entry| entry.path()).filter(|path| path.is_file()).collect()
        })
        .unwrap_or_default();
    programs.sort();
    let mut hasher = Sha256::new();
    hasher.update(preset.as_bytes());
    for file in std::iter::once(root.join("model.json")).chain(programs) {
        hasher.update(std::fs::read(file).unwrap_or_default());
    }
    hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}
