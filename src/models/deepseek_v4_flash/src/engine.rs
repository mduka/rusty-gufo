//! Loading the engine (`ds4_engine_open`): the process lock, the target
//! GGUF with its checks, the tokenizer, the device upload of every tensor
//! span, and the optional DSpark support model.

use std::fs::File;
use std::io::{Read, Seek, Write};
use std::os::fd::AsFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::Instant;

use gufo_deepseek_v4_flash_kernels::{
    Backend, F16Rows, F16WeightCopy, HashTable, Model as Mapping, Result as GpuResult,
};
use gufo_hip::CodeObjectLoad;
use rustix::fs::{FlockOperation, flock};

use crate::config;
use crate::dspark_model::DsparkModel;
use crate::gguf::{Model, TensorInfo, align_up};
use crate::graph::{
    BatchWorkspace, INDEXER_SCORE_BUDGET_BYTES, StatePolicy, Target, WorkspaceLease,
    demand_mapped_bytes,
};
use crate::shape::N_HASH_LAYER;
use crate::tokenizer::Vocab;
use crate::weights::Weights;

/// Largest upload span (`accelerator_rocm_preload_span_bytes`).
const MAX_SPAN: u64 = 1 << 30;
/// Tensors this close join one span, gap included.
const SPAN_GAP: u64 = 65536;

/// The upload spans of `model` (`accelerator_cache_model_tensor_spans`):
/// the sized tensors sorted by offset, neighbours at most 64 KiB apart
/// joined while the span stays within 1 GiB, and each span cut into 1 GiB
/// pieces.
pub fn upload_spans(model: &Model, f16_rows: &[F16Rows]) -> Vec<(u64, u64)> {
    let mut tensors: Vec<(u64, u64)> = model
        .tensors()
        .iter()
        .filter(|t| t.bytes != 0 && !f16_rows.iter().any(|r| r.offset == t.offset))
        .map(|t| (t.offset, t.offset + t.bytes))
        .collect();
    tensors.sort_unstable();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < tensors.len() {
        let (mut off, mut end) = tensors[i];
        i += 1;
        while i < tensors.len() && tensors[i].0 <= end + SPAN_GAP && tensors[i].1 - off <= MAX_SPAN
        {
            end = end.max(tensors[i].1);
            i += 1;
        }
        while off < end {
            let chunk_end = end.min(off + MAX_SPAN);
            spans.push((off, chunk_end - off));
            off = chunk_end;
        }
    }
    spans
}

/// The exclusive lock of `$DS4_LOCK_FILE` (default `/tmp/ds4.lock`) holding
/// this process's ID: one DeepSeek engine per machine, as in C++.
struct InstanceLock {
    _file: File,
}

impl InstanceLock {
    fn acquire() -> Result<Self, String> {
        let path = std::env::var_os("DS4_LOCK_FILE")
            .filter(|p| !p.is_empty())
            .unwrap_or_else(|| "/tmp/ds4.lock".into());
        let unavailable = || "DeepSeek instance lock unavailable".to_owned();
        let mut file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(&path)
            .map_err(|error| {
                eprintln!(
                    "ds4: failed to open lock file {}: {error}",
                    Path::new(&path).display()
                );
                unavailable()
            })?;
        if let Err(error) = flock(file.as_fd(), FlockOperation::NonBlockingLockExclusive) {
            if error == rustix::io::Errno::WOULDBLOCK {
                let mut owner = String::new();
                let _ = file.read_to_string(&mut owner);
                match owner.trim().parse::<i64>() {
                    Ok(pid) if pid > 0 => eprintln!(
                        "ds4: another ds4 process is already running (pid {pid}); refusing to start"
                    ),
                    _ => {
                        eprintln!("ds4: another ds4 process is already running; refusing to start")
                    }
                }
            } else {
                eprintln!(
                    "ds4: failed to lock {}: {error}",
                    Path::new(&path).display()
                );
            }
            return Err(unavailable());
        }
        let pid = std::process::id();
        if file.set_len(0).is_err() || file.rewind().is_err() || writeln!(file, "{pid}").is_err() {
            eprintln!(
                "ds4: failed to truncate lock file {}",
                Path::new(&path).display()
            );
            return Err(unavailable());
        }
        Ok(Self { _file: file })
    }
}

/// A loaded engine: the backend with the resident weights, the bound
/// target and support models, the tokenizer and the checked hash tables.
pub struct Engine {
    pub backend: Backend,
    pub model: Model,
    pub weights: Weights,
    /// Shared with tokenizing threads.
    pub vocab: std::sync::Arc<Vocab>,
    pub hash_tables: Vec<HashTable>,
    pub dspark: Option<DsparkModel>,
    /// Batch workspaces, the largest first; sessions lease them, and the
    /// engine lends a session's for each call.
    pub workspaces: Vec<BatchWorkspace>,
    /// The small workspace that stands in for a parked one
    /// (`engine->decode_workspace`), allocated at the first stop.
    decode_workspace: Option<BatchWorkspace>,
    parked: Option<ParkedWorkspace>,
    /// New sessions keep their compressed rows as before demand-mapped
    /// state accounting (`state_regions_off`): the managed-memory policy,
    /// nothing claimed.
    state_regions_off: bool,
    /// The indexer score budget of new sessions ([`StatePolicy`]).
    score_budget: u64,
    /// [`Engine::measure_session_state`]: the context and the bytes a
    /// session allocates whole.
    measured: Option<(u32, u64)>,
    _lock: InstanceLock,
}

/// The workspace of a prompt pass stopped between two layer groups, out of
/// its place in `workspaces` while the decode workspace stands in for it.
struct ParkedWorkspace {
    index: usize,
    workspace: BatchWorkspace,
    /// The stopped pass; once it is gone, the workspace returns.
    owner: Weak<()>,
}

impl Engine {
    /// How new sessions keep their compressed rows.
    pub(crate) fn state_policy(&self) -> StatePolicy {
        StatePolicy {
            regions: !self.state_regions_off,
            score_budget: self.score_budget,
        }
    }

    /// Whether new sessions keep their compressed rows in demand-mapped
    /// regions charged to their state account (`ds4_engine_state_regions`):
    /// the default where state is demand-mapped.
    pub fn state_regions(&self) -> bool {
        !self.state_regions_off && gufo_hip::vmm::demand_mapped()
    }

    /// New sessions keep their compressed rows as before this state
    /// accounting (`DisableStateRegions`): managed memory for very large
    /// caches, nothing claimed. For configurations the device cannot hold.
    pub fn disable_state_regions(&mut self) {
        self.state_regions_off = true;
    }

    /// Builds the F16 weight copies the prompt routes read, which the first
    /// prompt would otherwise allocate (gigabytes) inside its request
    /// (`BuildWeightCopies`). Call once every session exists, so sessions
    /// claim memory first.
    pub fn build_weight_copies(&self) {
        self.backend.build_q8_f16_weights();
    }

    /// The part of [`Engine::session_bytes`] a session maps only as it
    /// writes it, the compressed rows and the indexer score scratch at
    /// `context` (`DemandMappedBytes`); zero without state regions.
    pub fn demand_mapped_bytes(&self, context: u32) -> u64 {
        if self.state_regions() {
            demand_mapped_bytes(context)
        } else {
            0
        }
    }

    /// Creates and drops two sessions at `context` to measure what each
    /// allocates whole (`MeasureSessionState`): the first may create the
    /// shared batch workspace, which stays for the real sessions, so free
    /// memory excludes it afterwards; the second allocates only what every
    /// session does.
    pub fn measure_session_state(&mut self, speculative: bool, context: u32) -> GpuResult<()> {
        let first = self.create_session(context, speculative)?;
        let second = self.create_session(context, speculative)?;
        let fixed = second.fixed_bytes();
        let workspace = if first.created_workspace() {
            first.fixed_bytes().saturating_sub(fixed)
        } else {
            0
        };
        self.measured = Some((context, fixed));
        eprintln!(
            "ds4: event=session_state context={context} fixed_bytes={fixed} \
             demand_mapped_bytes={} workspace_bytes={workspace}",
            self.demand_mapped_bytes(context)
        );
        Ok(())
    }

    /// Worst-case device state of one session at `context` (`SessionBytes`),
    /// measured by [`Engine::measure_session_state`]: its whole allocations
    /// and its demand-mapped rows at full context. `None` when not measured
    /// at this context or without state regions.
    pub fn session_bytes(&self, context: u32) -> Option<u64> {
        match self.measured {
            Some((measured, fixed)) if measured == context && context != 0 => self
                .state_regions()
                .then(|| demand_mapped_bytes(context).saturating_add(fixed)),
            _ => None,
        }
    }

    /// Scores the indexer rows of new sessions' prompt chunks in slices once
    /// the score matrix passes `bytes`, for the tests that compare sliced
    /// and whole scoring (the default is [`INDEXER_SCORE_BUDGET_BYTES`]).
    #[doc(hidden)]
    pub fn set_indexer_score_budget(&mut self, bytes: u64) {
        self.score_budget = bytes.max(1);
    }

    /// What the graph encoders read.
    pub fn target(&self) -> Target<'_> {
        Target {
            b: &self.backend,
            weights: &self.weights,
            hash_tables: &self.hash_tables,
            dspark: self.dspark.as_ref(),
        }
    }

    /// What the graph encoders read, and every batch workspace, lent to one
    /// call.
    pub fn lend_all(&mut self) -> (Target<'_>, &mut [BatchWorkspace]) {
        self.settle_parked();
        let target = Target {
            b: &self.backend,
            weights: &self.weights,
            hash_tables: &self.hash_tables,
            dspark: self.dspark.as_ref(),
        };
        (target, &mut self.workspaces)
    }

    /// Parks the workspace `lease` names for a prompt pass stopped between
    /// two layer groups, until `owner` resumes it or is dropped
    /// (`rocm_graph_yield_prefill`): the pass keeps its rows there, and the
    /// sessions that share it decode through the small decode workspace
    /// meanwhile, batched and with DSpark too. One pass stops at a time.
    pub(crate) fn park_workspace(
        &mut self,
        lease: &WorkspaceLease,
        owner: Weak<()>,
    ) -> GpuResult<()> {
        self.settle_parked();
        if self.parked.is_some() {
            return Err(gufo_deepseek_v4_flash_kernels::Error {
                op: "parked workspace",
            });
        }
        let index = crate::graph::lent(&self.workspaces, lease)?;
        let mut decode = match self.decode_workspace.take() {
            Some(decode) => decode,
            None => {
                let decode = BatchWorkspace::alloc_decode(
                    &self.backend,
                    &self.weights,
                    self.dspark.as_ref().map(|d| d.block_size),
                )?;
                eprintln!(
                    "ds4: decodes between layer groups use a {}-row batch workspace",
                    decode.prefill_cap
                );
                decode
            }
        };
        decode.adopt_lease(&self.workspaces[index]);
        let workspace = std::mem::replace(&mut self.workspaces[index], decode);
        self.parked = Some(ParkedWorkspace {
            index,
            workspace,
            owner,
        });
        Ok(())
    }

    /// Returns the workspace `owner` parked to its place; false when
    /// `owner` parked none.
    pub(crate) fn unpark_workspace(&mut self, owner: &Arc<()>) -> bool {
        let owned = self
            .parked
            .as_ref()
            .is_some_and(|p| std::ptr::eq(p.owner.as_ptr(), Arc::as_ptr(owner)));
        if owned {
            self.restore_parked();
        }
        owned
    }

    /// Returns a parked workspace whose pass is gone (an invalidated or
    /// dropped session); true when a live pass still parks one.
    pub(crate) fn settle_parked(&mut self) -> bool {
        if self
            .parked
            .as_ref()
            .is_some_and(|p| p.owner.strong_count() == 0)
        {
            self.restore_parked();
        }
        self.parked.is_some()
    }

    fn restore_parked(&mut self) {
        if let Some(parked) = self.parked.take() {
            let mut decode =
                std::mem::replace(&mut self.workspaces[parked.index], parked.workspace);
            decode.drop_lease();
            self.decode_workspace = Some(decode);
        }
    }

    /// What the graph encoders read, and the batch workspace `lease` names,
    /// lent to one call.
    pub fn lend(&mut self, lease: &WorkspaceLease) -> GpuResult<(Target<'_>, &mut BatchWorkspace)> {
        let (target, workspaces) = self.lend_all();
        let index = crate::graph::lent(workspaces, lease)?;
        Ok((target, &mut workspaces[index]))
    }

    /// `Model::EncodeChat` with messages
    /// ([`crate::chat_template::encode_chat`]).
    pub fn encode_chat_messages(
        &self,
        messages: &[crate::chat_template::ChatMessage],
        tools: &[crate::chat_template::ChatTool],
        options: &crate::chat_template::ChatTemplateOptions,
    ) -> Vec<i32> {
        crate::chat_template::encode_chat(&self.vocab, messages, tools, options)
    }

    /// `ds4_engine_open`: refuses a second engine, parses and checks the
    /// GGUF, uploads every tensor span, then loads the support model.
    pub fn open(model_path: &Path, dspark_path: Option<&Path>) -> Result<Self, String> {
        let result = Self::open_locked(model_path, dspark_path);
        if let Err(error) = &result {
            eprintln!("ds4: model load failed: {error}");
        }
        result
    }

    fn open_locked(model_path: &Path, dspark_path: Option<&Path>) -> Result<Self, String> {
        let lock = InstanceLock::acquire()?;
        let model = Model::open(model_path)?;
        let vocab = std::sync::Arc::new(Vocab::load(&model)?);
        config::validate(&model)?;
        let weights = Weights::bind(&model)?;
        // The kernels' code objects load during the upload, not at their
        // first launches in the first request. They start once the artifact
        // passed its checks: a rejected one leaves the device untouched.
        let code_objects = CodeObjectLoad::start(gufo_deepseek_v4_flash_kernels::load_code_objects);
        let mut backend = Backend::init().map_err(|error| {
            eprintln!("ds4: ROCm backend unavailable; aborting startup");
            error.to_string()
        })?;
        // Sessions' compressed rows take pages as they are written, where
        // the device supports it (Gufo's demand-mapped state).
        gufo_hip::vmm::enable_demand_mapping();
        backend.set_model(model.map().clone()).map_err(|error| {
            eprintln!(
                "ds4: ROCm failed to map model views; aborting startup. This is commonly caused by insufficient memory or accelerator VM budget."
            );
            error.to_string()
        })?;
        let start = Instant::now();
        let f16_rows = f16_rows(&weights);
        let cached = backend
            .load_target_spans(&upload_spans(&model, &f16_rows), &f16_rows)
            .map_err(|error| {
                eprintln!("ds4: ROCm failed to prepare startup model cache");
                error.to_string()
            })?;
        if cached != 0 {
            eprintln!(
                "ds4: ROCm startup model cache prepared {:.2} GiB of tensor spans in {:.3}s",
                cached as f64 / 1073741824.0,
                start.elapsed().as_secs_f64()
            );
        }
        // The routed experts index the hash tables' expert IDs unchecked.
        let mut hash_tables = Vec::new();
        for layer in &weights.layers[..N_HASH_LAYER as usize] {
            let table = layer.ffn_gate_tid2eid.as_ref().ok_or(config::INVALID)?;
            hash_tables.push(
                backend
                    .hash_table(table.offset, table.dim[1] as u32)
                    .map_err(|_| {
                        eprintln!("ds4: hash routing table holds an expert ID outside the model");
                        config::INVALID.to_owned()
                    })?,
            );
        }
        // Attention output A and B and the shared-expert down projection run
        // through hipBLAS at prompt width on F16 copies of their Q8 weights,
        // with B read transposed. Registering every copy at load lets the
        // backend build the whole set at once.
        let copies: Vec<F16WeightCopy> = weights
            .layers
            .iter()
            .flat_map(|l| {
                [
                    f16_weight_copy(&l.attn_output_a, false),
                    f16_weight_copy(&l.attn_output_b, true),
                    f16_weight_copy(&l.ffn_down_shexp, false),
                ]
            })
            .collect();
        backend
            .register_q8_f16_weights(Mapping::Target, &copies)
            .map_err(|error| {
                eprintln!("ds4: ROCm failed to register F16 weight copies");
                error.to_string()
            })?;
        let dspark = match dspark_path {
            Some(path) => Some(load_dspark(&mut backend, path).inspect_err(|_| {
                eprintln!(
                    "ds4: failed to load DSpark support model {}",
                    path.display()
                );
            })?),
            None => None,
        };
        code_objects
            .wait()
            .map_err(|e| format!("DeepSeek V4 Flash kernel code objects: {e}"))?;
        Ok(Self {
            backend,
            model,
            weights,
            vocab,
            hash_tables,
            dspark,
            workspaces: Vec::new(),
            decode_workspace: None,
            parked: None,
            state_regions_off: false,
            score_budget: INDEXER_SCORE_BUDGET_BYTES,
            measured: None,
            _lock: lock,
        })
    }
}

/// `accelerator_f16_rows_tensors`: the F16 weights the GEMVs read row by
/// row, which the backend keeps with padded rows: the hyper-connection
/// mixes, the attention and indexer compressor projections, the indexer
/// query projection and the indexer weights.
fn f16_rows(weights: &Weights) -> Vec<F16Rows> {
    weights
        .layers
        .iter()
        .flat_map(|l| {
            [
                Some(&l.hc_attn_fn),
                Some(&l.hc_ffn_fn),
                l.attn_compressor_kv.as_ref(),
                l.attn_compressor_gate.as_ref(),
                l.indexer_compressor_kv.as_ref(),
                l.indexer_compressor_gate.as_ref(),
                l.indexer_attn_q_b.as_ref(),
                l.indexer_proj.as_ref(),
            ]
        })
        .flatten()
        .map(|t| F16Rows {
            offset: t.offset,
            in_dim: t.dim[0],
            out_dim: t.dim[1],
        })
        .collect()
}

/// `accelerator_f16_weight`: the F16 copy of a Q8_0 weight.
fn f16_weight_copy(t: &TensorInfo, transposed: bool) -> F16WeightCopy {
    F16WeightCopy {
        offset: t.offset,
        in_dim: t.dim[0],
        out_dim: t.dim[1],
        transposed,
    }
}

/// `ds4_dspark_open`: binds the support model and copies every tensor into
/// the backend's managed support arena, 256-byte aligned, and registers the
/// F16 copies of its shared experts.
fn load_dspark(backend: &mut Backend, path: &Path) -> Result<DsparkModel, String> {
    let result = (|| {
        let support = DsparkModel::bind(Model::open(path)?)?;
        let start = Instant::now();
        let m = &support.model;
        // Faults from the mapping would otherwise make the copy a long,
        // silent phase.
        let data = m.tensor_data_pos as usize..m.size() as usize;
        let _ = m.map().prefault(data);
        let total = m
            .tensors()
            .iter()
            .fold(0, |total, t| align_up(total, 256) + t.bytes);
        let ranges: Vec<(u64, u64, &str)> = m
            .tensors()
            .iter()
            .map(|t| (t.offset, t.bytes, "dspark_tensor"))
            .collect();
        backend
            .set_support(m.map().clone(), total, &ranges)
            .map_err(|_| {
                eprintln!(
                    "ds4: failed to reserve {:.2} GiB for the DSpark support model",
                    total as f64 / 1073741824.0
                );
                config::INVALID.to_owned()
            })?;
        // Support attention runs per session at block width, at most the
        // support block's rows, which stays on the Q8 kernels. Only the
        // shared expert, batched across sessions, reaches the F16 route.
        let copies: Vec<F16WeightCopy> = support
            .stages
            .iter()
            .map(|stage| f16_weight_copy(&stage.block.ffn_down_shexp, false))
            .collect();
        backend
            .register_q8_f16_weights(Mapping::Support, &copies)
            .map_err(|_| {
                eprintln!("ds4: failed to register DSpark F16 weight copies");
                config::INVALID.to_owned()
            })?;
        eprintln!(
            "ds4: DSpark support model cached {:.2} GiB of tensor spans in {:.3}s",
            total as f64 / 1073741824.0,
            start.elapsed().as_secs_f64()
        );
        eprintln!(
            "ds4: DSpark support model loaded stages={} block={} markov_rank={} noise_token={} target_layers={}",
            support.n_stages(),
            support.block_size,
            support.markov_rank,
            support.noise_token_id,
            support.target_layer_ids.len()
        );
        Ok(support)
    })();
    if let Err(error) = &result {
        eprintln!("ds4: DSpark load failed: {error}");
    }
    result
}
