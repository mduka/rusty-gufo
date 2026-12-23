//! The server's text adapters (Gufo #1536, #1978, `src/serving/text/text_lora.cpp`):
//! the registry of `--lora`, `--lora-scaled` and the steering files with
//! their default scales, a request's resolved selection, and the cache
//! inputs that keep an adapted request's prompt cache apart from stock and
//! from other selections. Each registered file logs one line once every
//! default is accepted (Gufo #2182).

use std::sync::{Arc, Mutex, MutexGuard};

use gufo_core::text::lora::{
    TEXT_LORA_MAX_RANK, TextAdapterKind, TextLoraOptions, TextLoraRegistration, TextLoraScale,
    TextLoraSelection, TextLoraTerm, plan_tags, text_lora_multiplier,
};
use gufo_core::text::{ContinuationInputPrefix, Error, PromptContext, Result, TextModelRunner};
use sha2::{Digest, Sha256};

/// The guarded value, also after a panic elsewhere held the lock.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A request's adapters as admitted (`ResolvedLora`): the nonzero scales by
/// ID, the selection a runner installs (`None` when every scale is zero),
/// and the bytes naming it in the prompt cache.
#[derive(Default)]
pub struct ResolvedLora {
    pub scales: Vec<TextLoraScale>,
    pub terms: Option<Arc<TextLoraSelection>>,
    pub identity: Vec<u8>,
}

/// A frozen selection (`LoraSnapshot`); `None` is stock.
pub type LoraSnapshot = Option<Arc<ResolvedLora>>;

/// One `GET /lora-adapters` entry (`LoraListing`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoraListing {
    pub id: usize,
    pub path: String,
    pub scale: f32,
    pub task_name: String,
    pub prompt_prefix: String,
    pub kind: TextAdapterKind,
}

struct Entry {
    path: String,
    registration: TextLoraRegistration,
}

/// The registered adapters and their default scales (`TextLoraRegistry`).
pub struct TextLoraRegistry {
    entries: Vec<Entry>,
    defaults: Mutex<LoraSnapshot>,
}

impl TextLoraRegistry {
    /// Registers `options`' files on `runner` in order; a runner without
    /// the capability fails on the first file, by its kind.
    pub fn new<R: TextModelRunner + ?Sized>(runner: &R, options: &TextLoraOptions) -> Result<Self> {
        let mut registry = Self { entries: Vec::new(), defaults: Mutex::new(None) };
        if options.files.is_empty() {
            return Ok(registry);
        }
        let Some(capability) = runner.text_lora() else {
            return Err(Error::invalid(options.unsupported().unwrap_or_default()));
        };
        let mut scales = Vec::with_capacity(options.files.len());
        for file in &options.files {
            let steering = file.kind != TextAdapterKind::Lora;
            let registered = if steering {
                capability.register_steering(&file.path, file.kind)?
            } else {
                capability.register(&file.path)?
            };
            let fingerprint = &registered.fingerprint;
            if fingerprint.len() != 64
                || !fingerprint.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                || registered.kind != file.kind
                || registered.ranks.is_empty() != steering
                || !registered.alpha.is_finite()
                || registered.ranks.iter().any(|&r| !(1..=TEXT_LORA_MAX_RANK).contains(&r))
            {
                return Err(Error::invalid(format!(
                    "{}: {}",
                    file.path,
                    if steering {
                        "invalid steering vector registration"
                    } else {
                        "invalid text LoRA registration"
                    }
                )));
            }
            for warning in &registered.warnings {
                crate::logging::warn(
                    "lora",
                    &format!("event=adapter_warning path={} detail={warning}", file.path),
                );
            }
            let scale = if options.init_without_apply { 0.0 } else { file.scale };
            scales.push(TextLoraScale { id: registry.entries.len(), scale });
            registry.entries.push(Entry { path: file.path.clone(), registration: registered });
        }
        *registry.defaults.get_mut().unwrap_or_else(|e| e.into_inner()) =
            registry.resolve(&scales)?;
        // Log only once every initial scale is accepted (Gufo #2182).
        for &TextLoraScale { id, scale } in &scales {
            let Entry { path, registration } = &registry.entries[id];
            let kind = match registration.kind {
                TextAdapterKind::Lora => "lora",
                TextAdapterKind::SteeringAblation => "steering steering=ablation",
                TextAdapterKind::SteeringAddition => "steering steering=addition",
            };
            let ranks = match (registration.ranks.iter().min(), registration.ranks.iter().max()) {
                (Some(low), Some(high)) => format!("{low}-{high}"),
                _ => String::new(),
            };
            crate::logging::info(
                "lora",
                &format!(
                    "event=adapter_registered id={id} path={path} kind={kind} fingerprint={} \
                     ranks={ranks} alpha={} scale={} task={}",
                    registration.fingerprint,
                    crate::metrics::format_general(f64::from(registration.alpha)),
                    crate::metrics::format_general(f64::from(scale)),
                    registration.task_name,
                ),
            );
        }
        Ok(registry)
    }

    /// The registry of `options`' files on a runner that serves `sessions`
    /// states (`InferenceBackend::load`): the runner fits its session
    /// resources once every registration and default validated, before a
    /// pool reads its claim. `None` without files.
    pub fn for_sessions<R: TextModelRunner + ?Sized>(
        runner: &R,
        options: &TextLoraOptions,
        sessions: usize,
    ) -> Result<Option<Arc<Self>>> {
        if !options.requested() {
            return Ok(None);
        }
        let registry = Self::new(runner, options)?;
        if let Some(capability) = runner.text_lora() {
            capability.finalize_registration(sessions)?;
        }
        Ok(Some(Arc::new(registry)))
    }

    /// Registered files (`size`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The selection of `input` (`Resolve`): IDs in registration order,
    /// zero scales dropped, each term's multipliers checked.
    fn resolve(&self, input: &[TextLoraScale]) -> Result<LoraSnapshot> {
        if input.len() > self.entries.len() {
            return Err(Error::invalid(format!(
                "lora entry {}: list exceeds registered adapter count",
                self.entries.len()
            )));
        }
        if self.entries.is_empty() {
            return Ok(None);
        }
        // The original index of each ID, for errors after reordering.
        let mut ordered = vec![input.len(); self.entries.len()];
        for (i, entry) in input.iter().enumerate() {
            let reject = |reason: &str| Error::invalid(format!("lora entry {i}: {reason}"));
            if entry.id >= self.entries.len() {
                return Err(reject("unknown id"));
            }
            if ordered[entry.id] != input.len() {
                return Err(reject("duplicate id"));
            }
            if !entry.scale.is_finite() {
                return Err(reject("scale must be finite"));
            }
            ordered[entry.id] = i;
        }
        let mut snapshot = ResolvedLora::default();
        let mut terms: Option<TextLoraSelection> = None;
        for (id, &index) in ordered.iter().enumerate() {
            if index == input.len() {
                continue;
            }
            let scale = input[index].scale;
            if scale == 0.0 {
                continue;
            }
            let registration = &self.entries[id].registration;
            // A steering term's coefficient is its scale; it has no ranks.
            let mut multipliers = Vec::with_capacity(registration.ranks.len());
            for &rank in &registration.ranks {
                multipliers.push(text_lora_multiplier(scale, registration.alpha, rank).map_err(
                    |e| Error::invalid(format!("lora entry {index} (id {id}): {}", e.message())),
                )?);
            }
            terms.get_or_insert_with(Vec::new).push(TextLoraTerm {
                handle: registration.handle.clone(),
                scale,
                multipliers,
            });
            snapshot.scales.push(TextLoraScale { id, scale });
            snapshot.identity.extend_from_slice(registration.fingerprint.as_bytes());
            snapshot.identity.extend_from_slice(&scale.to_bits().to_le_bytes());
        }
        snapshot.terms = terms.map(Arc::new);
        Ok(Some(Arc::new(snapshot)))
    }

    /// The selection a request runs (`Admit`): its own list when it names
    /// one, else the current defaults.
    pub fn admit(&self, input: &[TextLoraScale]) -> Result<LoraSnapshot> {
        if !input.is_empty() {
            return self.resolve(input);
        }
        if self.entries.is_empty() {
            return Ok(None);
        }
        Ok(lock(&self.defaults).clone())
    }

    /// Replaces every default scale (`Replace`, `POST /lora-adapters`);
    /// omitted IDs get zero, an invalid list changes nothing.
    pub fn replace(&self, input: &[TextLoraScale]) -> Result<()> {
        let next = self.resolve(input)?;
        *lock(&self.defaults) = next;
        Ok(())
    }

    /// The registered files with their default scales (`List`).
    pub fn list(&self) -> Vec<LoraListing> {
        let defaults = lock(&self.defaults).clone();
        let mut list: Vec<LoraListing> = self
            .entries
            .iter()
            .enumerate()
            .map(|(id, entry)| LoraListing {
                id,
                path: entry.path.clone(),
                scale: 0.0,
                task_name: entry.registration.task_name.clone(),
                prompt_prefix: entry.registration.prompt_prefix.clone(),
                kind: entry.registration.kind,
            })
            .collect();
        if let Some(defaults) = defaults {
            for scale in &defaults.scales {
                list[scale.id].scale = scale.scale;
            }
        }
        list
    }
}

/// An adapted request's cache inputs (`LoraCacheInputs`): the model
/// context's input identities hashed with the selection, and the selection,
/// which names the request's cache partition.
#[derive(Debug)]
pub struct LoraCacheInputs {
    selection: Vec<u8>,
    cache_identity: Vec<u8>,
    cache_prefixes: Vec<ContinuationInputPrefix>,
}

impl LoraCacheInputs {
    /// The cache input identity of the selection alone.
    pub fn selection(&self) -> &[u8] {
        &self.selection
    }
}

impl PromptContext for LoraCacheInputs {
    fn cache_identity(&self) -> &[u8] {
        &self.cache_identity
    }

    fn cache_prefixes(&self) -> &[ContinuationInputPrefix] {
        &self.cache_prefixes
    }
}

/// A request's adapter selection (`RequestLora`), made once at admission:
/// it keeps the host's cache inputs beside the model context, whose type
/// and prefill boundaries belong to the runner. The default is stock.
#[derive(Clone, Default)]
pub struct RequestLora {
    selection: LoraSnapshot,
    inputs: Option<Arc<LoraCacheInputs>>,
}

impl RequestLora {
    /// The selection `selection` with `context`'s identities hashed under
    /// its cache tag; stock without terms.
    pub fn new<C: PromptContext + ?Sized>(selection: LoraSnapshot, context: Option<&C>) -> Self {
        let Some(terms) = selection.as_ref().and_then(|s| s.terms.clone()) else {
            return Self { selection, inputs: None };
        };
        let identity = &selection.as_ref().map_or(&[][..], |s| &s.identity[..]);
        let tag = plan_tags(&terms).cache;
        let hash = |original: &[u8]| -> Vec<u8> {
            let mut hasher = Sha256::new();
            hasher.update(tag.as_bytes());
            hasher.update((original.len() as u64).to_le_bytes());
            hasher.update(original);
            hasher.update(identity);
            hasher.finalize().to_vec()
        };
        let own = hash(&[]);
        let (cache_identity, cache_prefixes) = match context {
            Some(context) => (
                hash(context.cache_identity()),
                context
                    .cache_prefixes()
                    .iter()
                    .map(|p| ContinuationInputPrefix {
                        token_count: p.token_count,
                        identity: hash(&p.identity),
                    })
                    .collect(),
            ),
            None => (own.clone(), Vec::new()),
        };
        let inputs = Arc::new(LoraCacheInputs { selection: own, cache_identity, cache_prefixes });
        Self { selection, inputs: Some(inputs) }
    }

    /// The selection's cache inputs (`Inputs`), `None` for stock: the cache
    /// then keys the prompt by its model context.
    pub fn inputs(&self) -> Option<&LoraCacheInputs> {
        self.inputs.as_deref()
    }

    /// Installs the selection, or stock, on a leased state (`Install`): a
    /// request without one is stock too and clears what an earlier request
    /// left on the reused state.
    pub fn install<R: TextModelRunner + ?Sized>(
        &self,
        runner: &R,
        state: &mut R::State,
    ) -> Result<()> {
        match runner.text_lora() {
            Some(capability) => {
                capability.install(state, self.selection.as_ref().and_then(|s| s.terms.clone()))
            }
            None => Ok(()),
        }
    }

    /// Whether the request runs adapters (`active`).
    pub fn active(&self) -> bool {
        self.inputs.is_some()
    }

    /// Whether two requests may share a pass (`Compatible`): the same
    /// snapshot or the same scales.
    pub fn compatible(&self, other: &RequestLora) -> bool {
        match (&self.selection, &other.selection) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.scales == b.scales,
            _ => false,
        }
    }

    /// The cache input identity of the selection alone, empty for stock
    /// (`Selection`): a prompt's without other inputs, and every
    /// boundary's before the first input with its own identity.
    pub fn selection(&self) -> &[u8] {
        self.inputs.as_ref().map_or(&[], |inputs| &inputs.selection)
    }

    /// The admitted snapshot.
    pub fn snapshot(&self) -> &LoraSnapshot {
        &self.selection
    }
}
