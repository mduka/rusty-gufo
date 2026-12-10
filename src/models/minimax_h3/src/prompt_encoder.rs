//! The Qwen3-VL prompt encoder up to its layer 50 (`EncodePromptLayer50` and
//! the multimodal variant with keyframe rows): decoder layers streamed two at
//! a time with a prefetch thread, BF16 hipBLASLt plans (the first heuristic
//! result that fits the workspace).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/prompt_encoder.hip` (host
//! code only) and the encoder part of `prompt_encoder.hpp`; its kernels
//! (`prompt_encoder_ops.hip.hpp`) are the kernel crate's. Gufo adapted the
//! layer sequencing and tensor boundaries from antirez/h3.c's
//! `h3_text_encoder.c` at `8974cc05` (MIT).
//!
//! Owner: WP2 (prompt and vision); S1 adds the shared types and signatures.
//!
//! Weights: as Gufo on Linux, each page-aligned, merged file interval of a
//! layer's tensors is mapped on its own, prefaulted on the loading thread
//! and registered read-only with the device (`hipHostRegister`), which then
//! reads the weights through the page cache's mapping. Gufo's Windows path
//! (mapped pinned copies, `hipHostMallocMapped`) is not taken: with the
//! prefetch thread filling those copies, the encoder's output changed from
//! run to run now and then, for a reason not identified (not coherence:
//! `HIP_HOST_COHERENT=1` did not stop it; docs/development/models/minimax-h3/
//! EXPERIMENTS.md). The registration happens on the compute thread
//! ([`LoadedBatch::attach`]); Gufo registers on the loading thread.

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use gufo_hip::blas::{AlgoPolicy, BlasLt, Heuristic, Layout, MatmulShape, Op};
use gufo_hip::{
    Bf16, DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor,
    Event, Launch, LaunchError, MappedFile, Stream,
};
use gufo_minimax_h3_kernels as k;

use crate::presentation::build_keyframe_presentation;
use crate::runtime::{
    CancelCheck, DType, Error, ModelInventory, Phase, Result, TensorDescriptor, hip_error,
};
use crate::tokenizer::Tokenizer;
use crate::vision_tower::{KeyframeVision, encode_vision};

pub const LAYERS: usize = 50;
pub const HIDDEN_SIZE: usize = 5120;
pub const INTERMEDIATE_SIZE: usize = 25_600;
pub const QUERY_HEADS: usize = 64;
pub const KEY_VALUE_HEADS: usize = 8;
pub const HEAD_DIMENSION: usize = 128;
pub const VOCABULARY_SIZE: usize = 151_936;

const RMS_EPSILON: f32 = 1.0e-6;
const ROPE_THETA: f32 = 5_000_000.0;
/// `kMaximumPromptTokens`.
pub const MAXIMUM_PROMPT_TOKENS: usize = 4096;
/// `kGemmWorkspaceBytes`.
const GEMM_WORKSPACE_BYTES: usize = 64 << 20;
/// `kMaximumGemmAlgorithms`.
const MAXIMUM_GEMM_ALGORITHMS: usize = 16;
/// The dispatches Gufo counts per decoder layer.
const LAYER_DISPATCHES: u64 = 17;

/// `g_registered_host_bytes`.
static REGISTERED_HOST_BYTES: AtomicU64 = AtomicU64::new(0);
/// `g_prompt_encoder_active`.
static PROMPT_ENCODER_ACTIVE: AtomicBool = AtomicBool::new(false);

/// `PromptEncoderOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptEncoderOptions {
    /// Decoder layers to run: all 50 for generation, fewer for checks.
    pub layer_count: usize,
    pub prefetch_layers: bool,
    pub vision_inputs: bool,
    pub deepstack_inputs: bool,
}

impl Default for PromptEncoderOptions {
    fn default() -> Self {
        Self {
            layer_count: LAYERS,
            prefetch_layers: true,
            vision_inputs: false,
            deepstack_inputs: false,
        }
    }
}

/// `PromptEncoderLayerTelemetry`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PromptEncoderLayerTelemetry {
    pub layer: usize,
    pub weight_bytes: u64,
    pub load_ms: f64,
    pub prefetch_wait_ms: f64,
    pub submit_ms: f64,
    pub gpu_ms: f64,
    pub dispatches: u64,
}

/// `PromptEncoderTelemetry`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PromptEncoderTelemetry {
    pub layers: Vec<PromptEncoderLayerTelemetry>,
    pub embedding_weight_bytes: u64,
    pub activation_bytes: u64,
    pub peak_device_bytes: u64,
    pub peak_registered_host_bytes: u64,
    pub live_registered_host_bytes_after: u64,
    pub total_dispatches: u64,
}

/// The prompt's layer-50 hidden states (`PromptEmbedding`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptEmbedding {
    pub tokens: usize,
    pub width: usize,
    /// `tokens · width` BF16 bits.
    pub values: Vec<u16>,
    /// Each row's modality for the DiT's AdaLN table (1 text, 0 video);
    /// empty means all text (the text-only path). The keyframe presentation
    /// fills it: labels and prompt 1, vision blocks with both markers 0.
    pub tags: Vec<u8>,
}

/// `EncodePromptLayer50`: the token IDs through the first
/// `options.layer_count` decoder layers.
pub fn encode_prompt_layer50(
    inventory: &ModelInventory,
    token_ids: &[u32],
    options: &PromptEncoderOptions,
    cancel: CancelCheck<'_>,
    telemetry: &mut PromptEncoderTelemetry,
) -> Result<PromptEmbedding> {
    if options.vision_inputs || options.deepstack_inputs {
        return Err(Error::invalid(
            "MiniMax H3 initial prompt encoder is text-only; vision and deepstack inputs are \
             rejected",
        ));
    }
    encode_prompt_core(inventory, token_ids, options, None, cancel, telemetry)
}

/// `EncodePromptMultimodal`: the keyframe presentation of `prompt`
/// ([`crate::presentation`]) with the tower's embeddings in its vision rows,
/// deepstack taps added into language layers 0 to 2, and interleaved mRoPE
/// (equal to the text-only table wherever the three axes agree).
pub fn encode_prompt_multimodal(
    inventory: &ModelInventory,
    tokenizer: &Tokenizer,
    prompt: &str,
    keyframes: &[KeyframeVision],
    cancel: CancelCheck<'_>,
    telemetry: &mut PromptEncoderTelemetry,
) -> Result<PromptEmbedding> {
    *telemetry = PromptEncoderTelemetry::default();
    if keyframes.is_empty() {
        return Err(Error::invalid("MiniMax H3 multimodal prompt requires keyframes"));
    }
    // The presentation: "<Picture i>: " + vision_start / image_pad x N /
    // vision_end per keyframe, then the raw prompt.
    let grids: Vec<(i32, i32)> =
        keyframes.iter().map(|vision| (vision.grid_h, vision.grid_w)).collect();
    let presentation = build_keyframe_presentation(tokenizer, prompt, &grids)?;

    // Tower encodes, concatenated in presentation order; deepstack is laid
    // out [tap][row][width] to match the core's per-layer offset.
    let total_rows = presentation.image_rows.len();
    let mut all_embeddings = Vec::with_capacity(total_rows * HIDDEN_SIZE);
    let mut tap_buffers: [Vec<u16>; 3] = Default::default();
    for vision in keyframes {
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 multimodal prompt cancelled"));
        }
        let embedded = encode_vision(inventory, vision, true, cancel)?;
        // `static_cast<std::size_t>(grid_h / 2) * (grid_w / 2)`.
        let rows = (vision.grid_h / 2) as usize * (vision.grid_w / 2) as usize;
        if embedded.merged.len() != rows * HIDDEN_SIZE
            || embedded.deepstack.len() != 3 * rows * HIDDEN_SIZE
        {
            return Err(Error::runtime("MiniMax H3 vision tower output shape differs"));
        }
        all_embeddings.extend_from_slice(&embedded.merged);
        let tap_stride = rows * HIDDEN_SIZE;
        for (tap, buffer) in tap_buffers.iter_mut().enumerate() {
            buffer.extend_from_slice(&embedded.deepstack[tap * tap_stride..(tap + 1) * tap_stride]);
        }
    }
    let mut all_deep = Vec::with_capacity(3 * total_rows * HIDDEN_SIZE);
    for buffer in &tap_buffers {
        all_deep.extend_from_slice(buffer);
    }
    let vision = VisionInputs {
        rows: &presentation.image_rows,
        embeddings: &all_embeddings,
        deepstack: &all_deep,
        positions: &presentation.rope_positions,
    };
    let options = PromptEncoderOptions {
        layer_count: LAYERS,
        prefetch_layers: true,
        vision_inputs: true,
        deepstack_inputs: true,
    };
    let mut output = encode_prompt_core(
        inventory,
        &presentation.ids,
        &options,
        Some(&vision),
        cancel,
        telemetry,
    )?;
    output.tags = presentation.tags;
    Ok(output)
}

/// `PromptEncoderLiveRegisteredHostBytes`: the host bytes the encoder keeps
/// registered with the device now.
pub fn live_registered_host_bytes() -> u64 {
    REGISTERED_HOST_BYTES.load(Ordering::Acquire)
}

/// The FL2VA vision data of one multimodal prompt (`PromptVisionData`), on
/// the host: the core stages it on its stream.
struct VisionInputs<'a> {
    /// The image rows of the presentation.
    rows: &'a [u32],
    /// `[rows][5120]` BF16 bits.
    embeddings: &'a [u16],
    /// `3 · [rows][5120]` BF16 bits, tap-major.
    deepstack: &'a [u16],
    /// `[sequence][3]` (t, h, w).
    positions: &'a [i32],
}

/// The vision data on the device.
struct VisionDevice {
    row_count: usize,
    rows: Option<DeviceIndices>,
    embeddings: Option<DeviceBuffer<Bf16>>,
    deepstack: Option<DeviceBuffer<Bf16>>,
    positions: DeviceBuffer<i32>,
}

fn milliseconds(begin: Instant, end: Instant) -> f64 {
    end.duration_since(begin).as_secs_f64() * 1000.0
}

/// `PromptPhaseLease`: one encoder phase per process at a time.
struct PromptPhaseLease;

impl PromptPhaseLease {
    fn acquire() -> Result<Self> {
        PROMPT_ENCODER_ACTIVE
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| Self)
            .map_err(|_| Error::runtime("MiniMax H3 prompt encoder already has an active phase"))
    }
}

impl Drop for PromptPhaseLease {
    fn drop(&mut self) {
        PROMPT_ENCODER_ACTIVE.store(false, Ordering::Release);
    }
}

/// `ValidateTarget`: the device is an integrated gfx1151.
fn validate_target() -> Result<()> {
    let properties =
        gufo_hip::device_properties(0).map_err(|e| hip_error("hipGetDeviceProperties", e))?;
    if !properties.arch_name.starts_with("gfx1151") || !properties.integrated {
        return Err(Error::runtime(format!(
            "MiniMax H3 prompt encoder supports only integrated gfx1151 Strix Halo; detected {}",
            properties.arch_name
        )));
    }
    Ok(())
}

/// `FileInterval`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileInterval {
    shard: PathBuf,
    begin: u64,
    end: u64,
}

/// `BuildIntervals`: each tensor's range from its page start, sorted by
/// shard, begin and end, overlapping or touching ranges merged.
fn build_intervals(
    descriptors: &[&TensorDescriptor],
    page_size: u64,
) -> std::result::Result<Vec<FileInterval>, String> {
    let mut intervals = Vec::with_capacity(descriptors.len());
    for descriptor in descriptors {
        let end = descriptor
            .file_offset
            .checked_add(descriptor.payload_bytes)
            .ok_or_else(|| "H3 tensor mapping interval overflows".to_owned())?;
        intervals.push(FileInterval {
            shard: descriptor.shard.clone(),
            begin: (descriptor.file_offset / page_size) * page_size,
            end,
        });
    }
    intervals.sort_by(|left, right| {
        (&left.shard, left.begin, left.end).cmp(&(&right.shard, right.begin, right.end))
    });
    let mut merged: Vec<FileInterval> = Vec::new();
    for interval in intervals {
        match merged.last_mut() {
            Some(last) if last.shard == interval.shard && interval.begin <= last.end => {
                last.end = last.end.max(interval.end);
            }
            _ => merged.push(interval),
        }
    }
    Ok(merged)
}

/// `RequireTensor`: a prompt-encoder BF16 tensor of exactly `shape`.
fn require_tensor<'i>(
    inventory: &'i ModelInventory,
    name: &str,
    shape: &[u64],
) -> Result<&'i TensorDescriptor> {
    let descriptor = inventory
        .find_tensor(name)
        .ok_or_else(|| Error::runtime(format!("required H3 text tensor is absent: {name}")))?;
    if descriptor.phase != Phase::PromptEncoder
        || descriptor.dtype != DType::BFloat16
        || descriptor.shape != shape
    {
        return Err(Error::runtime(format!("H3 text tensor contract mismatch: {name}")));
    }
    Ok(descriptor)
}

/// The decoder layer tensors in Gufo's order, with their shapes.
const LAYER_TENSORS: [(&str, [u64; 2], usize); 11] = [
    ("input_layernorm.weight", [HIDDEN_SIZE as u64, 0], 1),
    ("self_attn.q_proj.weight", [(QUERY_HEADS * HEAD_DIMENSION) as u64, HIDDEN_SIZE as u64], 2),
    ("self_attn.k_proj.weight", [(KEY_VALUE_HEADS * HEAD_DIMENSION) as u64, HIDDEN_SIZE as u64], 2),
    ("self_attn.v_proj.weight", [(KEY_VALUE_HEADS * HEAD_DIMENSION) as u64, HIDDEN_SIZE as u64], 2),
    ("self_attn.q_norm.weight", [HEAD_DIMENSION as u64, 0], 1),
    ("self_attn.k_norm.weight", [HEAD_DIMENSION as u64, 0], 1),
    ("self_attn.o_proj.weight", [HIDDEN_SIZE as u64, (QUERY_HEADS * HEAD_DIMENSION) as u64], 2),
    ("post_attention_layernorm.weight", [HIDDEN_SIZE as u64, 0], 1),
    ("mlp.gate_proj.weight", [INTERMEDIATE_SIZE as u64, HIDDEN_SIZE as u64], 2),
    ("mlp.up_proj.weight", [INTERMEDIATE_SIZE as u64, HIDDEN_SIZE as u64], 2),
    ("mlp.down_proj.weight", [HIDDEN_SIZE as u64, INTERMEDIATE_SIZE as u64], 2),
];

fn layer_prefix(layer: usize) -> String {
    format!("model.language_model.layers.{layer}.")
}

/// `LayerDescriptors`.
fn layer_descriptors(inventory: &ModelInventory, layer: usize) -> Result<Vec<&TensorDescriptor>> {
    let prefix = layer_prefix(layer);
    LAYER_TENSORS
        .iter()
        .map(|(suffix, shape, rank)| {
            require_tensor(inventory, &format!("{prefix}{suffix}"), &shape[..*rank])
        })
        .collect()
}

/// One interval of a batch: its file mapping, then the device's view of it.
enum Pinned {
    /// Mapped and prefaulted on the loading thread.
    Host(Arc<MappedFile>),
    /// Registered with the device ([`LoadedBatch::attach`]); the view keeps
    /// the mapping and its registration.
    Device(DeviceTensor<u8>),
}

/// Where a tensor of a batch lies.
struct Placed {
    name: String,
    interval: usize,
    offset: usize,
    bytes: usize,
}

/// `LoadedBatch`: a batch's intervals in pinned host memory the device reads.
/// Dropping it releases the registered bytes of its intervals.
struct LoadedBatch {
    intervals: Vec<Pinned>,
    tensors: Vec<Placed>,
    /// The registered bytes of this batch (its intervals).
    registered_bytes: u64,
    bytes: u64,
    peak_registered_bytes: u64,
    load_ms: f64,
}

impl LoadedBatch {
    /// The intervals registered read-only with the device
    /// (`hipHostRegister`, `hipHostGetDevicePointer`).
    fn attach(&mut self, stream: &Stream) -> Result<()> {
        for pinned in std::mem::take(&mut self.intervals) {
            let view = match pinned {
                Pinned::Host(mapping) => mapping
                    .device_bytes(stream)
                    .map_err(|error| hip_error("hipHostRegister(mapped|readonly)", error))?,
                Pinned::Device(view) => view,
            };
            self.intervals.push(Pinned::Device(view));
        }
        Ok(())
    }

    /// `Find`: the tensor's BF16 elements, once attached.
    fn find(&self, name: &str) -> Option<DeviceSlice<'_, Bf16>> {
        let placed = self.tensors.iter().find(|placed| placed.name == name)?;
        let Pinned::Device(buffer) = &self.intervals[placed.interval] else { return None };
        buffer.slice(placed.offset..placed.offset + placed.bytes).cast::<Bf16>()
    }
}

impl Drop for LoadedBatch {
    fn drop(&mut self) {
        // The memory goes back (after the device's work) with the intervals.
        self.intervals.clear();
        REGISTERED_HOST_BYTES.fetch_sub(self.registered_bytes, Ordering::AcqRel);
    }
}

/// `MappedFile::OpenRange` and `PrefaultMappedRange`: `length` bytes of
/// `path` from the page-aligned `offset`, mapped and resident.
fn map_interval(path: &Path, offset: u64, length: usize) -> Result<Arc<MappedFile>> {
    let mapping = MappedFile::open_range(path, offset, length).map_err(|error| {
        Error::runtime(format!("cannot map H3 text shard {}: {error}", path.display()))
    })?;
    mapping.prefault(0..length).map_err(|error| {
        Error::runtime(format!("cannot read H3 text shard {}: {error}", path.display()))
    })?;
    Ok(mapping)
}

/// `LoadBatch`: maps and prefaults the tensors' merged page intervals. Runs
/// on the prefetch thread too; the registrations follow on the compute
/// stream ([`LoadedBatch::attach`]).
fn load_batch(
    inventory: &ModelInventory,
    descriptors: &[&TensorDescriptor],
    cancel: CancelCheck<'_>,
) -> Result<LoadedBatch> {
    let begin = Instant::now();
    if cancel.is_cancelled() {
        return Err(Error::runtime("MiniMax H3 prompt encoder cancelled during weight load"));
    }
    let page_size = rustix::param::page_size() as u64;
    let intervals = build_intervals(descriptors, page_size).map_err(|error| {
        Error::runtime(format!("MiniMax H3 prompt weight load failed: {error}"))
    })?;
    let mut batch = LoadedBatch {
        intervals: Vec::with_capacity(intervals.len()),
        tensors: Vec::with_capacity(descriptors.len()),
        registered_bytes: 0,
        bytes: 0,
        peak_registered_bytes: 0,
        load_ms: 0.0,
    };
    for interval in &intervals {
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 prompt encoder cancelled during file mapping"));
        }
        let path = inventory.model_root().join(&interval.shard);
        let Ok(length) = usize::try_from(interval.end - interval.begin) else {
            return Err(Error::runtime("H3 text mapping is too large"));
        };
        batch.intervals.push(Pinned::Host(map_interval(&path, interval.begin, length)?));
        let length = length as u64;
        batch.registered_bytes += length;
        let registered = REGISTERED_HOST_BYTES.fetch_add(length, Ordering::AcqRel) + length;
        batch.peak_registered_bytes = batch.peak_registered_bytes.max(registered);
    }
    for descriptor in descriptors {
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 prompt encoder cancelled during weight map"));
        }
        let Ok(bytes) = usize::try_from(descriptor.payload_bytes) else {
            return Err(Error::runtime("H3 text tensor is too large"));
        };
        let Some(index) = intervals.iter().position(|interval| {
            interval.shard == descriptor.shard
                && descriptor.file_offset >= interval.begin
                && descriptor.file_offset + descriptor.payload_bytes <= interval.end
        }) else {
            return Err(Error::runtime("H3 text tensor mapping was not found"));
        };
        batch.tensors.push(Placed {
            name: descriptor.name.clone(),
            interval: index,
            offset: (descriptor.file_offset - intervals[index].begin) as usize,
            bytes,
        });
        batch.bytes += descriptor.payload_bytes;
    }
    batch.load_ms = milliseconds(begin, Instant::now());
    Ok(batch)
}

/// Gufo's plan choice: the first heuristic result that succeeded and fits
/// the workspace; names stay unresolved (Gufo never resolves them).
struct FirstFitting {
    capacity: usize,
    /// hipBLASLt returned results for the shape.
    ranked: Cell<bool>,
}

impl AlgoPolicy for FirstFitting {
    fn requested(&self) -> usize {
        MAXIMUM_GEMM_ALGORITHMS
    }

    fn workspace_limit(&self) -> usize {
        self.capacity
    }

    fn choose(&self, ranked: &[Heuristic], workspace_capacity: usize) -> Option<usize> {
        self.ranked.set(!ranked.is_empty());
        ranked.iter().position(|result| result.is_usable(workspace_capacity))
    }

    fn resolve_names(&self) -> bool {
        false
    }
}

/// `Bf16Gemm`: `output[batch][rows] = weight[rows][columns] · input[batch][columns]`
/// on hipBLASLt, BF16 operands and output, F32 compute.
struct Bf16Gemm {
    blas: Option<BlasLt>,
    capacity: usize,
}

impl Bf16Gemm {
    fn new(stream: &Stream) -> Self {
        match BlasLt::new(stream, GEMM_WORKSPACE_BYTES) {
            Ok(blas) => Self { blas: Some(blas), capacity: GEMM_WORKSPACE_BYTES },
            // Gufo keeps the handle without a workspace when hipMalloc fails.
            Err(_) => Self { blas: BlasLt::new(stream, 0).ok(), capacity: 0 },
        }
    }

    fn workspace_bytes(&self) -> u64 {
        self.capacity as u64
    }

    #[allow(clippy::too_many_arguments, reason = "Gufo's `Run` parameters")]
    fn run(
        &mut self,
        stream: &Stream,
        weight: DeviceSlice<'_, Bf16>,
        input: DeviceSlice<'_, Bf16>,
        output: DeviceSliceMut<'_, Bf16>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let limit = u32::MAX as usize;
        let Some(blas) = self.blas.as_mut() else {
            return Err(Error::runtime("invalid hipBLASLt BF16 matmul dimensions"));
        };
        if batch == 0
            || rows == 0
            || columns == 0
            || batch > limit
            || rows > limit
            || columns > limit
        {
            return Err(Error::runtime("invalid hipBLASLt BF16 matmul dimensions"));
        }
        let shape = MatmulShape {
            trans_a: Some(Op::T),
            trans_b: None,
            a: Layout::new(columns, rows, columns),
            b: Layout::new(columns, batch, columns),
            c: Layout::new(rows, batch, rows),
            batch: None,
        };
        let policy = FirstFitting { capacity: self.capacity, ranked: Cell::new(false) };
        match blas.matmul::<Bf16, Bf16, Bf16>(stream, &shape, weight, input, output, &policy) {
            Ok(Launch::Launched) => Ok(()),
            Ok(Launch::Unsupported) if policy.ranked.get() => {
                Err(Error::runtime("hipBLASLt BF16 algorithms exceed workspace"))
            }
            Ok(Launch::Unsupported) => {
                Err(Error::runtime("hipBLASLt has no BF16 algorithm for H3 projection"))
            }
            Err(_) => Err(Error::runtime("hipBLASLt BF16 matmul dispatch failed")),
        }
    }
}

/// `Activations`.
struct Activations {
    ids: DeviceBuffer<u32>,
    hidden: DeviceBuffer<Bf16>,
    norm: DeviceBuffer<Bf16>,
    query: DeviceBuffer<Bf16>,
    key: DeviceBuffer<Bf16>,
    rope_cosine: DeviceBuffer<f32>,
    rope_sine: DeviceBuffer<f32>,
    value: DeviceBuffer<Bf16>,
    attention: DeviceBuffer<Bf16>,
    projection: DeviceBuffer<Bf16>,
    gate: DeviceBuffer<Bf16>,
    up: DeviceBuffer<Bf16>,
    mlp: DeviceBuffer<Bf16>,
}

fn byte_size<T: DeviceCopy>(buffer: &DeviceBuffer<T>) -> u64 {
    (buffer.len() * size_of::<T>()) as u64
}

impl Activations {
    /// `AllocateActivations`, in Gufo's order.
    fn allocate(stream: &Stream, tokens: usize) -> Result<Self> {
        fn allocate<T: DeviceCopy>(stream: &Stream, elements: usize) -> Result<DeviceBuffer<T>> {
            if elements > usize::MAX / size_of::<T>() {
                return Err(Error::runtime("H3 prompt activation size overflows"));
            }
            stream.alloc_persistent::<T>(elements).map_err(|error| hip_error("hipMalloc", error))
        }
        let half = HEAD_DIMENSION / 2;
        Ok(Self {
            ids: allocate(stream, tokens)?,
            hidden: allocate(stream, tokens * HIDDEN_SIZE)?,
            norm: allocate(stream, tokens * HIDDEN_SIZE)?,
            query: allocate(stream, tokens * QUERY_HEADS * HEAD_DIMENSION)?,
            key: allocate(stream, tokens * KEY_VALUE_HEADS * HEAD_DIMENSION)?,
            rope_cosine: allocate(stream, tokens * half)?,
            rope_sine: allocate(stream, tokens * half)?,
            value: allocate(stream, tokens * KEY_VALUE_HEADS * HEAD_DIMENSION)?,
            attention: allocate(stream, tokens * QUERY_HEADS * HEAD_DIMENSION)?,
            projection: allocate(stream, tokens * HIDDEN_SIZE)?,
            gate: allocate(stream, tokens * INTERMEDIATE_SIZE)?,
            up: allocate(stream, tokens * INTERMEDIATE_SIZE)?,
            mlp: allocate(stream, tokens * HIDDEN_SIZE)?,
        })
    }

    /// `Activations::Bytes`.
    fn bytes(&self) -> u64 {
        byte_size(&self.ids)
            + byte_size(&self.hidden)
            + byte_size(&self.norm)
            + byte_size(&self.query)
            + byte_size(&self.key)
            + byte_size(&self.rope_cosine)
            + byte_size(&self.rope_sine)
            + byte_size(&self.value)
            + byte_size(&self.attention)
            + byte_size(&self.projection)
            + byte_size(&self.gate)
            + byte_size(&self.up)
            + byte_size(&self.mlp)
    }
}

fn launched(result: std::result::Result<(), LaunchError>) -> Result<()> {
    result.map_err(|error| hip_error("H3 prompt encoder kernel launch", error))
}

/// `RunLayer`: one decoder layer in place on `activations.hidden`, timed
/// between two events.
fn run_layer(
    weights: &LoadedBatch,
    layer: usize,
    tokens: usize,
    gemm: &mut Bf16Gemm,
    a: &mut Activations,
    stream: &Stream,
    telemetry: &mut PromptEncoderLayerTelemetry,
) -> Result<()> {
    let prefix = layer_prefix(layer);
    let tensor = |suffix: &str| weights.find(&format!("{prefix}{suffix}"));
    let (
        Some(input_norm),
        Some(query_weight),
        Some(key_weight),
        Some(value_weight),
        Some(query_norm),
        Some(key_norm),
        Some(output_weight),
        Some(post_norm),
        Some(gate_weight),
        Some(up_weight),
        Some(down_weight),
    ) = (
        tensor("input_layernorm.weight"),
        tensor("self_attn.q_proj.weight"),
        tensor("self_attn.k_proj.weight"),
        tensor("self_attn.v_proj.weight"),
        tensor("self_attn.q_norm.weight"),
        tensor("self_attn.k_norm.weight"),
        tensor("self_attn.o_proj.weight"),
        tensor("post_attention_layernorm.weight"),
        tensor("mlp.gate_proj.weight"),
        tensor("mlp.up_proj.weight"),
        tensor("mlp.down_proj.weight"),
    )
    else {
        return Err(Error::runtime("loaded H3 text layer is incomplete"));
    };
    let (Ok(start_event), Ok(stop_event)) = (Event::timed(), Event::timed()) else {
        return Err(Error::runtime("cannot create H3 prompt encoder timing events"));
    };
    let submit_begin = Instant::now();
    let _ = stream.record(&start_event);
    let token_count = tokens as u32;
    let hidden = HIDDEN_SIZE as u32;
    launched(k::prompt_rms_norm(
        stream,
        a.hidden.as_slice(),
        input_norm,
        a.norm.as_mut_slice(),
        token_count,
        hidden,
        RMS_EPSILON,
    ))?;
    gemm.run(
        stream,
        query_weight,
        a.norm.as_slice(),
        a.query.as_mut_slice(),
        tokens,
        QUERY_HEADS * HEAD_DIMENSION,
        HIDDEN_SIZE,
    )?;
    gemm.run(
        stream,
        key_weight,
        a.norm.as_slice(),
        a.key.as_mut_slice(),
        tokens,
        KEY_VALUE_HEADS * HEAD_DIMENSION,
        HIDDEN_SIZE,
    )?;
    gemm.run(
        stream,
        value_weight,
        a.norm.as_slice(),
        a.value.as_mut_slice(),
        tokens,
        KEY_VALUE_HEADS * HEAD_DIMENSION,
        HIDDEN_SIZE,
    )?;
    launched(k::prompt_head_rms_norm(
        stream,
        a.query.as_mut_slice(),
        query_norm,
        token_count,
        QUERY_HEADS as u32,
        HEAD_DIMENSION as u32,
        RMS_EPSILON,
    ))?;
    launched(k::prompt_head_rms_norm(
        stream,
        a.key.as_mut_slice(),
        key_norm,
        token_count,
        KEY_VALUE_HEADS as u32,
        HEAD_DIMENSION as u32,
        RMS_EPSILON,
    ))?;
    launched(k::prompt_rope(
        stream,
        a.query.as_mut_slice(),
        a.key.as_mut_slice(),
        a.rope_cosine.as_slice(),
        a.rope_sine.as_slice(),
        token_count,
        QUERY_HEADS as u32,
        KEY_VALUE_HEADS as u32,
        HEAD_DIMENSION as u32,
    ))?;
    launched(k::prompt_causal_gqa(
        stream,
        a.query.as_slice(),
        a.key.as_slice(),
        a.value.as_slice(),
        a.attention.as_mut_slice(),
        token_count,
        QUERY_HEADS as u32,
        KEY_VALUE_HEADS as u32,
        HEAD_DIMENSION as u32,
        1.0 / (HEAD_DIMENSION as f32).sqrt(),
    ))?;
    gemm.run(
        stream,
        output_weight,
        a.attention.as_slice(),
        a.projection.as_mut_slice(),
        tokens,
        HIDDEN_SIZE,
        QUERY_HEADS * HEAD_DIMENSION,
    )?;
    launched(k::prompt_add_in_place(
        stream,
        a.projection.as_slice(),
        a.hidden.as_mut_slice(),
        tokens * HIDDEN_SIZE,
    ))?;
    launched(k::prompt_rms_norm(
        stream,
        a.hidden.as_slice(),
        post_norm,
        a.norm.as_mut_slice(),
        token_count,
        hidden,
        RMS_EPSILON,
    ))?;
    gemm.run(
        stream,
        gate_weight,
        a.norm.as_slice(),
        a.gate.as_mut_slice(),
        tokens,
        INTERMEDIATE_SIZE,
        HIDDEN_SIZE,
    )?;
    gemm.run(
        stream,
        up_weight,
        a.norm.as_slice(),
        a.up.as_mut_slice(),
        tokens,
        INTERMEDIATE_SIZE,
        HIDDEN_SIZE,
    )?;
    launched(k::prompt_swiglu_in_place(
        stream,
        a.up.as_slice(),
        a.gate.as_mut_slice(),
        tokens * INTERMEDIATE_SIZE,
    ))?;
    gemm.run(
        stream,
        down_weight,
        a.gate.as_slice(),
        a.mlp.as_mut_slice(),
        tokens,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
    )?;
    launched(k::prompt_add_in_place(
        stream,
        a.mlp.as_slice(),
        a.hidden.as_mut_slice(),
        tokens * HIDDEN_SIZE,
    ))?;
    let _ = stream.record(&stop_event);
    telemetry.submit_ms = milliseconds(submit_begin, Instant::now());
    stop_event.synchronize().map_err(|error| hip_error("H3 prompt encoder layer wait", error))?;
    let elapsed = Event::elapsed_ms(&start_event, &stop_event)
        .map_err(|_| Error::runtime("cannot read H3 prompt encoder GPU timing"))?;
    telemetry.gpu_ms = f64::from(elapsed);
    telemetry.dispatches = LAYER_DISPATCHES;
    Ok(())
}

fn to_bf16(values: &[u16]) -> Vec<Bf16> {
    values.iter().map(|&bits| Bf16(bits)).collect()
}

/// Stages the multimodal data on the compute stream (Gufo stages it with
/// synchronous copies before the core starts).
fn stage_vision(stream: &Stream, vision: &VisionInputs<'_>, tokens: usize) -> Result<VisionDevice> {
    let staging = |_| Error::runtime("MiniMax H3 multimodal device staging failed");
    let copying = |_| Error::runtime("MiniMax H3 multimodal staging copy failed");
    let row_count = vision.rows.len();
    let bound = u32::try_from(tokens)
        .map_err(|_| Error::runtime("invalid MiniMax H3 prompt encoder arguments"))?;
    let mut positions = stream.alloc_persistent::<i32>(vision.positions.len()).map_err(staging)?;
    let (rows, embeddings, deepstack) = if row_count == 0 {
        (None, None, None)
    } else {
        let mut rows = stream.alloc_indices(row_count, bound).map_err(staging)?;
        let mut embeddings =
            stream.alloc_persistent::<Bf16>(vision.embeddings.len()).map_err(staging)?;
        let mut deepstack =
            stream.alloc_persistent::<Bf16>(vision.deepstack.len()).map_err(staging)?;
        stream.upload_indices(vision.rows, &mut rows).map_err(copying)?;
        stream
            .upload_blocking(&to_bf16(vision.embeddings), embeddings.as_mut_slice())
            .map_err(copying)?;
        stream
            .upload_blocking(&to_bf16(vision.deepstack), deepstack.as_mut_slice())
            .map_err(copying)?;
        (Some(rows), Some(embeddings), Some(deepstack))
    };
    stream.upload_blocking(vision.positions, positions.as_mut_slice()).map_err(copying)?;
    Ok(VisionDevice { row_count, rows, embeddings, deepstack, positions })
}

/// `EncodePromptCore`.
fn encode_prompt_core(
    inventory: &ModelInventory,
    token_ids: &[u32],
    options: &PromptEncoderOptions,
    vision: Option<&VisionInputs<'_>>,
    cancel: CancelCheck<'_>,
    telemetry: &mut PromptEncoderTelemetry,
) -> Result<PromptEmbedding> {
    *telemetry = PromptEncoderTelemetry::default();
    if token_ids.len() > MAXIMUM_PROMPT_TOKENS {
        return Err(Error::invalid("MiniMax H3 prompt exceeds 4096 tokens"));
    }
    if token_ids.is_empty() || options.layer_count == 0 || options.layer_count > LAYERS {
        return Err(Error::invalid("invalid MiniMax H3 prompt encoder arguments"));
    }
    if token_ids.iter().any(|&token| token as usize >= VOCABULARY_SIZE) {
        return Err(Error::invalid("MiniMax H3 prompt token is outside the vocabulary"));
    }
    if cancel.is_cancelled() {
        return Err(Error::runtime("MiniMax H3 prompt encoder cancelled"));
    }
    let _phase_lease = PromptPhaseLease::acquire()?;
    validate_target()?;
    let tokens = token_ids.len();
    let token_count = tokens as u32;
    let stream = Stream::new().map_err(|error| hip_error("hipStreamCreateWithFlags", error))?;

    let mut activations = Activations::allocate(&stream, tokens)?;
    telemetry.activation_bytes = activations.bytes();
    let vision = vision.map(|vision| stage_vision(&stream, vision, tokens)).transpose()?;
    stream
        .upload(token_ids, activations.ids.as_mut_slice())
        .map_err(|error| hip_error("hipMemcpyAsync(prompt token IDs)", error))?;
    match &vision {
        None => launched(k::prompt_prepare_rope(
            &stream,
            activations.rope_cosine.as_mut_slice(),
            activations.rope_sine.as_mut_slice(),
            token_count,
            HEAD_DIMENSION as u32,
            ROPE_THETA,
        ))?,
        Some(vision) => launched(k::prompt_prepare_rope_multi(
            &stream,
            activations.rope_cosine.as_mut_slice(),
            activations.rope_sine.as_mut_slice(),
            vision.positions.as_slice(),
            token_count,
            HEAD_DIMENSION as u32,
            ROPE_THETA,
        ))?,
    }

    let embedding_descriptor = require_tensor(
        inventory,
        "model.language_model.embed_tokens.weight",
        &[VOCABULARY_SIZE as u64, HIDDEN_SIZE as u64],
    )?;
    let mut embedding = load_batch(inventory, &[embedding_descriptor], cancel)?;
    embedding.attach(&stream)?;
    telemetry.embedding_weight_bytes = embedding.bytes;
    telemetry.peak_registered_host_bytes =
        telemetry.peak_registered_host_bytes.max(embedding.peak_registered_bytes);
    telemetry.peak_device_bytes = telemetry.activation_bytes + embedding.bytes;
    let Some(embedding_weight) = embedding.find("model.language_model.embed_tokens.weight") else {
        return Err(Error::runtime("loaded H3 embedding tensor is absent"));
    };
    k::prompt_embedding(
        &stream,
        embedding_weight,
        activations.ids.as_slice(),
        activations.hidden.as_mut_slice(),
        token_count,
        VOCABULARY_SIZE as u32,
        HIDDEN_SIZE as u32,
    )
    .map_err(|error| hip_error("H3 embedding lookup", error))?;
    stream.synchronize().map_err(|error| hip_error("H3 embedding lookup", error))?;
    drop(embedding);
    if let Some(vision) = &vision
        && let (Some(rows), Some(embeddings)) = (&vision.rows, &vision.embeddings)
    {
        k::prompt_replace_rows(
            &stream,
            rows.view(),
            embeddings.as_slice(),
            activations.hidden.as_mut_slice(),
            vision.row_count as u32,
            HIDDEN_SIZE as u32,
            tokens,
        )
        .map_err(|_| Error::runtime("MiniMax H3 prompt encoder vision row splice failed"))?;
        stream.synchronize().map_err(|error| hip_error("H3 vision row splice", error))?;
    }

    let mut gemm = Bf16Gemm::new(&stream);
    telemetry.peak_device_bytes =
        telemetry.peak_device_bytes.max(telemetry.activation_bytes + gemm.workspace_bytes());

    let first_descriptors = layer_descriptors(inventory, 0)?;
    let load_start = Instant::now();
    let mut first = load_batch(inventory, &first_descriptors, cancel)?;
    first.attach(&stream)?;
    let mut current_wait_ms = milliseconds(load_start, Instant::now());
    let mut current = Some(first);

    let layer_count = options.layer_count;
    std::thread::scope(|scope| -> Result<()> {
        for layer in 0..layer_count {
            if cancel.is_cancelled() {
                return Err(Error::runtime("MiniMax H3 prompt encoder cancelled between layers"));
            }
            let mut next_load = None;
            if layer + 1 < layer_count && options.prefetch_layers {
                let next_descriptors = layer_descriptors(inventory, layer + 1)?;
                next_load =
                    Some(scope.spawn(move || load_batch(inventory, &next_descriptors, cancel)));
            }

            let batch = current.as_ref().expect("a loaded layer");
            let mut layer_telemetry = PromptEncoderLayerTelemetry {
                layer,
                weight_bytes: batch.bytes,
                load_ms: batch.load_ms,
                prefetch_wait_ms: current_wait_ms,
                ..PromptEncoderLayerTelemetry::default()
            };
            telemetry.peak_registered_host_bytes =
                telemetry.peak_registered_host_bytes.max(batch.peak_registered_bytes);
            telemetry.peak_device_bytes = telemetry
                .peak_device_bytes
                .max(telemetry.activation_bytes + gemm.workspace_bytes() + batch.bytes);
            // A failure here leaves the prefetch to the scope, which joins it.
            run_layer(
                batch,
                layer,
                tokens,
                &mut gemm,
                &mut activations,
                &stream,
                &mut layer_telemetry,
            )?;
            if let Some(vision) = &vision
                && layer < 3
                && let (Some(rows), Some(deepstack)) = (&vision.rows, &vision.deepstack)
            {
                // Qwen3-VL deepstack: the tower's taps (blocks 8, 16, 24) add
                // into the hidden state at language layers 0, 1, 2 on the
                // image rows.
                let tap = vision.row_count * HIDDEN_SIZE;
                k::prompt_add_rows(
                    &stream,
                    rows.view(),
                    deepstack.slice(layer * tap..(layer + 1) * tap),
                    activations.hidden.as_mut_slice(),
                    vision.row_count as u32,
                    HIDDEN_SIZE as u32,
                    tokens,
                )
                .map_err(|_| Error::runtime("MiniMax H3 prompt encoder deepstack add failed"))?;
            }
            telemetry.total_dispatches += layer_telemetry.dispatches;
            telemetry.layers.push(layer_telemetry);

            if layer + 1 >= layer_count {
                break;
            }
            let wait_begin = Instant::now();
            let next = match next_load {
                Some(handle) => handle.join().expect("the prompt encoder's prefetch panicked"),
                None => {
                    current = None;
                    let next_descriptors = layer_descriptors(inventory, layer + 1)?;
                    load_batch(inventory, &next_descriptors, cancel)
                }
            };
            current_wait_ms = milliseconds(wait_begin, Instant::now());
            let mut next = next?;
            next.attach(&stream)?;
            let old_bytes = current.as_ref().map_or(0, |batch| batch.bytes);
            telemetry.peak_device_bytes = telemetry
                .peak_device_bytes
                .max(telemetry.activation_bytes + gemm.workspace_bytes() + old_bytes + next.bytes);
            current = Some(next);
        }
        Ok(())
    })?;

    let mut host = vec![Bf16(0); tokens * HIDDEN_SIZE];
    stream
        .download_blocking(activations.hidden.as_slice(), &mut host)
        .map_err(|error| hip_error("hipMemcpy(H3 prompt output)", error))?;
    let output = PromptEmbedding {
        tokens,
        width: HIDDEN_SIZE,
        values: host.into_iter().map(|value| value.0).collect(),
        tags: Vec::new(),
    };
    drop(current);
    drop(gemm);
    drop(vision);
    drop(activations);
    drop(stream);
    telemetry.live_registered_host_bytes_after = live_registered_host_bytes();
    if telemetry.live_registered_host_bytes_after != 0 {
        return Err(Error::runtime("MiniMax H3 prompt encoder leaked registered host pages"));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(shard: &str, file_offset: u64, payload_bytes: u64) -> TensorDescriptor {
        TensorDescriptor {
            component: "text_encoder".to_owned(),
            name: format!("{shard}@{file_offset}"),
            dtype: DType::BFloat16,
            shape: vec![payload_bytes / 2],
            shard: PathBuf::from(shard),
            file_offset,
            payload_bytes,
            phase: Phase::PromptEncoder,
        }
    }

    #[test]
    fn intervals_start_at_pages_and_merge_per_shard() {
        let tensors = [
            descriptor("b.safetensors", 10_000, 100),
            descriptor("a.safetensors", 8_200, 4_000),
            descriptor("a.safetensors", 4_100, 50),
            descriptor("a.safetensors", 20_000, 10),
        ];
        let references: Vec<&TensorDescriptor> = tensors.iter().collect();
        let intervals = build_intervals(&references, 4096).unwrap();
        let interval =
            |shard: &str, begin, end| FileInterval { shard: PathBuf::from(shard), begin, end };
        assert_eq!(
            intervals,
            [
                // 4,096..4,150 and 8,192..12,200 touch neither; 8,192 starts
                // after 4,150, so they stay apart.
                interval("a.safetensors", 4096, 4150),
                interval("a.safetensors", 8192, 12_200),
                interval("a.safetensors", 16_384, 20_010),
                interval("b.safetensors", 8192, 10_100),
            ]
        );
        let touching = [descriptor("a.safetensors", 0, 4096), descriptor("a.safetensors", 4096, 8)];
        let references: Vec<&TensorDescriptor> = touching.iter().collect();
        assert_eq!(
            build_intervals(&references, 4096).unwrap(),
            [interval("a.safetensors", 0, 4104)]
        );
        let overflowing = [descriptor("a.safetensors", u64::MAX - 1, 4)];
        let references: Vec<&TensorDescriptor> = overflowing.iter().collect();
        assert_eq!(
            build_intervals(&references, 4096).unwrap_err(),
            "H3 tensor mapping interval overflows"
        );
    }

    #[test]
    fn layer_tensors_are_gufos() {
        let names: Vec<String> = LAYER_TENSORS
            .iter()
            .map(|(suffix, _, _)| format!("{}{suffix}", layer_prefix(7)))
            .collect();
        assert_eq!(names[0], "model.language_model.layers.7.input_layernorm.weight");
        assert_eq!(names[10], "model.language_model.layers.7.mlp.down_proj.weight");
        let shapes: Vec<&[u64]> =
            LAYER_TENSORS.iter().map(|(_, shape, rank)| &shape[..*rank]).collect();
        assert_eq!(shapes[1], [8192, 5120]);
        assert_eq!(shapes[2], [1024, 5120]);
        assert_eq!(shapes[4], [128]);
        assert_eq!(shapes[6], [5120, 8192]);
        assert_eq!(shapes[10], [5120, 25_600]);
    }

    #[test]
    fn arguments_are_checked_before_the_device() {
        let inventory = ModelInventory::default();
        let refused = |ids: &[u32], options: PromptEncoderOptions, cancel: CancelCheck<'_>| {
            let mut telemetry =
                PromptEncoderTelemetry { total_dispatches: 9, ..Default::default() };
            let error = encode_prompt_layer50(&inventory, ids, &options, cancel, &mut telemetry)
                .unwrap_err();
            (error.message().to_owned(), error.kind(), telemetry.total_dispatches)
        };
        let text = PromptEncoderOptions::default();
        let (message, kind, _) = refused(
            &[1],
            PromptEncoderOptions { deepstack_inputs: true, ..text },
            CancelCheck::NONE,
        );
        assert!(message.contains("text-only"), "{message}");
        assert_eq!(kind, crate::runtime::ErrorKind::InvalidArgument);
        assert_eq!(
            refused(&[1; MAXIMUM_PROMPT_TOKENS + 1], text, CancelCheck::NONE),
            (
                "MiniMax H3 prompt exceeds 4096 tokens".to_owned(),
                crate::runtime::ErrorKind::InvalidArgument,
                0
            )
        );
        for (ids, layer_count) in [(&[][..], 50), (&[1][..], 0), (&[1][..], 51)] {
            let (message, _, _) =
                refused(ids, PromptEncoderOptions { layer_count, ..text }, CancelCheck::NONE);
            assert_eq!(message, "invalid MiniMax H3 prompt encoder arguments");
        }
        let (message, _, _) = refused(&[1, VOCABULARY_SIZE as u32], text, CancelCheck::NONE);
        assert_eq!(message, "MiniMax H3 prompt token is outside the vocabulary");
        let stop = || true;
        let (message, kind, _) = refused(&[1], text, CancelCheck::new(&stop));
        assert_eq!(message, "MiniMax H3 prompt encoder cancelled");
        assert_eq!(kind, crate::runtime::ErrorKind::Runtime);

        let mut telemetry = PromptEncoderTelemetry { total_dispatches: 9, ..Default::default() };
        let error = encode_prompt_multimodal(
            &inventory,
            &Tokenizer::default(),
            "a fox",
            &[],
            CancelCheck::NONE,
            &mut telemetry,
        )
        .unwrap_err();
        assert_eq!(error.message(), "MiniMax H3 multimodal prompt requires keyframes");
        assert_eq!(telemetry, PromptEncoderTelemetry::default());
    }

    #[test]
    fn options_default_to_the_text_only_production_path() {
        let options = PromptEncoderOptions::default();
        assert_eq!(options.layer_count, 50);
        assert!(options.prefetch_layers && !options.vision_inputs && !options.deepstack_inputs);
        assert_eq!(live_registered_host_bytes(), 0);
    }
}
