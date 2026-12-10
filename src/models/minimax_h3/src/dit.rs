//! One DiT block (`DitBlockWorkspace`, `DitBlockSession`): loading and
//! packing its weights, BF16 rocBLAS plans with pinned solutions (the
//! library default where ROCm lacks one) and their two-execution byte check,
//! the native full-size path and both attention kernels. Blocks sharing a
//! workspace run one after another.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/dit.cpp`, `dit.hpp` and
//! `dit.hip` (host code only); its kernels (`dit_ops.hip.hpp`, `dense.hip`,
//! `attention.hip`) are the kernel crate's.
//!
//! Streams: gufo-hip buffers belong to the stream that allocated them, so the
//! workspace owns the one stream its blocks run on (Gufo gives each block a
//! stream of its own and sets the shared rocBLAS handle's stream per call).
//! The host paths lock the workspace; the device path
//! ([`DitBlockSession::run_prepared_device`]) runs under the caller's lock
//! ([`DitBlockWorkspace::lock`]), whose stream also holds the caller's
//! trunk and row map. A block's weights are immutable tensors, uploaded on a
//! stream of the block's own, so blocks still load concurrently.
//!
//! Owner: WP3 (DiT block); S1 adds the shared types and signatures.

mod gemm;
pub mod layout;

use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use gufo_hip::{
    Bf16, DeviceBuffer, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, Event,
    IndexSlice, MappedFile, Placement, Stream, WeightLoader,
};
use gufo_minimax_h3_kernels as kernels;

use self::gemm::{Bf16Gemm, Check};
use self::layout::{
    BlockGeometry, HEADS, MAXIMUM_ATTENTION_ROWS, MAXIMUM_SCALAR_ATTENTION_ROWS,
    SHORT_ATTENTION_ROWS, SILU_LOOKUP_ENTRIES, SharedWorkspaceLayout,
};
use crate::runtime::{
    CancelCheck, DType, Error, ModelInventory, Phase, Result, TensorDescriptor, hip_error,
};

pub const BLOCKS: usize = 50;
pub const HIDDEN_SIZE: usize = 5376;
pub const ATTENTION_HEADS: usize = 56;
pub const HEAD_DIMENSION: usize = 128;
pub const ATTENTION_WIDTH: usize = ATTENTION_HEADS * HEAD_DIMENSION;
pub const FEED_FORWARD_SIZE: usize = 14_336;
pub const ROPE_HALF: usize = 48;
pub const MODULATION_SLOTS: usize = 6;
pub const NORM_EPSILON: f32 = 1.0e-5;

/// `DitBlockWorkspaceOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DitBlockWorkspaceOptions {
    pub rows: usize,
    pub row_parallel_attention: bool,
}

impl Default for DitBlockWorkspaceOptions {
    fn default() -> Self {
        Self { rows: 0, row_parallel_attention: true }
    }
}

/// What blocks sharing a workspace share, behind its lock: the stream they
/// run on, the scratch of Gufo's layout, the RoPE tables, the SiLU table of
/// native blocks, the rocBLAS handle and its plans, and the row map of the
/// host paths.
struct WorkspaceState {
    stream: Stream,
    storage: DeviceBuffer<u8>,
    rope_cos: DeviceBuffer<Bf16>,
    rope_sin: DeviceBuffer<Bf16>,
    silu_lookup: Option<DeviceBuffer<f32>>,
    gemm: Option<Bf16Gemm>,
    rope_cos_host: Vec<u16>,
    rope_sin_host: Vec<u16>,
    rope_prepared: bool,
    /// The host paths' row map: Gufo copies it into the layout's row-map
    /// region; launchers take checked indices, so it lives beside it.
    row_map: Option<DeviceIndices>,
    accounting_claimed: bool,
}

/// The scratch and rocBLAS handle blocks share (`DitBlockWorkspace`). Blocks
/// that share one run one after another; independent runs need their own.
/// Blocks load concurrently.
pub struct DitBlockWorkspace {
    rows: usize,
    row_parallel_attention: bool,
    layout: SharedWorkspaceLayout,
    /// Device address of the QKV/FC1 region (`scratch_address`).
    scratch_address: usize,
    state: Mutex<WorkspaceState>,
}

/// A workspace's lock: the stream its blocks run on, for
/// [`DitBlockSession::run_prepared_device`]. The host paths of the sessions
/// sharing the workspace wait for it.
pub struct DitWorkspaceGuard<'a> {
    workspace: &'a DitBlockWorkspace,
    state: MutexGuard<'a, WorkspaceState>,
}

impl DitWorkspaceGuard<'_> {
    /// The stream the workspace's blocks run on: the device path's trunk,
    /// row map and work before and after the blocks belong to it.
    pub fn stream(&self) -> &Stream {
        &self.state.stream
    }

    /// [`DitBlockWorkspace::bytes`] under this lock.
    pub fn bytes(&self) -> u64 {
        DitBlockWorkspace::state_bytes(&self.state)
    }
}

/// `ValidateTarget`: an integrated gfx1151 (Gufo also checks 64 KiB of LDS
/// per block, which every gfx1151 has and gufo-hip does not report).
fn validate_target() -> Result<()> {
    let properties = gufo_hip::device_properties(0)
        .map_err(|error| hip_error("hipGetDeviceProperties", error))?;
    if !properties.arch_name.starts_with("gfx1151") || !properties.integrated {
        return Err(Error::runtime(format!(
            "MiniMax H3 DiT supports only integrated gfx1151 Strix Halo; detected {}",
            properties.arch_name
        )));
    }
    Ok(())
}

impl DitBlockWorkspace {
    /// `Create`.
    pub fn create(options: &DitBlockWorkspaceOptions) -> Result<Arc<Self>> {
        if options.rows == 0
            || options.rows > MAXIMUM_ATTENTION_ROWS
            || u32::try_from(options.rows).is_err()
        {
            return Err(Error::invalid("invalid MiniMax H3 shared DiT workspace options"));
        }
        validate_target()?;
        if !options.row_parallel_attention && options.rows > MAXIMUM_SCALAR_ATTENTION_ROWS {
            return Err(Error::invalid("MiniMax H3 scalar attention row limit exceeded"));
        }
        let layout = SharedWorkspaceLayout::new(options.rows)
            .filter(|layout| layout.bytes != 0)
            .ok_or_else(|| Error::runtime("MiniMax H3 shared DiT workspace size overflows"))?;
        let stream = Stream::new().map_err(|error| hip_error("hipStreamCreate", error))?;
        let gemm = (!layout::native_projections(options.rows)).then(|| Bf16Gemm::new(&stream));
        let malloc = |error| hip_error("hipMalloc", error);
        let storage = stream.alloc_persistent::<u8>(layout.bytes).map_err(malloc)?;
        let rope_elements = options.rows * ROPE_HALF;
        let rope_cos = stream.alloc_persistent::<Bf16>(rope_elements).map_err(malloc)?;
        let rope_sin = stream.alloc_persistent::<Bf16>(rope_elements).map_err(malloc)?;
        let silu_lookup = if layout::native_projections(options.rows) {
            let mut lookup = stream.alloc_persistent::<f32>(SILU_LOOKUP_ENTRIES).map_err(malloc)?;
            let initialize = "initialize H3 BF16 SiLU lookup";
            kernels::dit_bf16_silu_lookup(&stream, lookup.as_mut_slice())
                .map_err(|error| hip_error(initialize, error))?;
            stream.synchronize().map_err(|error| hip_error(initialize, error))?;
            Some(lookup)
        } else {
            None
        };
        let scratch_address = storage.as_slice().address() + layout.qkv_fc1.offset;
        Ok(Arc::new(Self {
            rows: options.rows,
            row_parallel_attention: options.row_parallel_attention,
            layout,
            scratch_address,
            state: Mutex::new(WorkspaceState {
                stream,
                storage,
                rope_cos,
                rope_sin,
                silu_lookup,
                gemm,
                rope_cos_host: Vec::new(),
                rope_sin_host: Vec::new(),
                rope_prepared: false,
                row_map: None,
                accounting_claimed: false,
            }),
        }))
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Device bytes of the workspace: the scratch, the RoPE and SiLU tables
    /// and the rocBLAS handle's device memory.
    pub fn bytes(&self) -> u64 {
        Self::state_bytes(&self.state.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn state_bytes(state: &WorkspaceState) -> u64 {
        let bf16 = size_of::<Bf16>() as u64;
        state.storage.len() as u64
            + (state.rope_cos.len() + state.rope_sin.len()) as u64 * bf16
            + state.silu_lookup.as_ref().map_or(0, |lookup| lookup.len() as u64 * 4)
            + state.gemm.as_ref().map_or(0, Bf16Gemm::workspace_bytes)
    }

    /// Takes the workspace's lock (see [`DitWorkspaceGuard`]). The host
    /// paths of its sessions must not run while the caller holds it.
    pub fn lock(&self) -> DitWorkspaceGuard<'_> {
        DitWorkspaceGuard {
            workspace: self,
            state: self.state.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }
}

/// `DitBlockOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DitBlockOptions {
    pub block_index: usize,
    pub rows: usize,
    pub modulation_rows: usize,
    pub row_parallel_attention: bool,
    /// Run each BF16 GEMM plan twice and compare the bytes before use.
    pub validate_gemm_plans: bool,
}

impl Default for DitBlockOptions {
    fn default() -> Self {
        Self {
            block_index: 0,
            rows: 0,
            modulation_rows: 0,
            row_parallel_attention: true,
            validate_gemm_plans: true,
        }
    }
}

/// A block's host inputs (`DitBlockInput`), BF16 bits.
#[derive(Debug, Clone, Copy)]
pub struct DitBlockInput<'a> {
    pub hidden: &'a [u16],
    pub modulation: &'a [u16],
    pub row_map: &'a [u32],
    pub rope_cos: &'a [u16],
    pub rope_sin: &'a [u16],
}

/// The inputs of a block whose constants are prepared
/// (`DitPreparedInput`).
#[derive(Debug, Clone, Copy)]
pub struct DitPreparedInput<'a> {
    pub hidden: &'a [u16],
    pub row_map: &'a [u32],
}

/// A block's intermediate tensors, kept by [`DitBlockSession::run`]
/// (`DitBlockRetained`), BF16 bits of `rows · width`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DitBlockRetained {
    pub rows: usize,
    pub width: usize,
    pub modulation_attention: Vec<u16>,
    pub attention_output: Vec<u16>,
    pub modulation_mlp: Vec<u16>,
    pub block_output: Vec<u16>,
}

/// `DitBlockTelemetry`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DitBlockTelemetry {
    pub weight_bytes: u64,
    pub activation_bytes: u64,
    /// The part of `activation_bytes` that is the GEMM workspace.
    pub gemm_workspace_bytes: u64,
    pub dispatches: u64,
    pub load_ms: f64,
    pub gpu_ms: f64,
    pub scratch_address: usize,
    pub attention_backend: String,
    pub first_non_finite: String,
}

/// A block's weights (`LoadedWeight`s): immutable device tensors, the
/// projections packed for native blocks.
struct BlockWeights {
    norm1: DeviceTensor<Bf16>,
    norm2: DeviceTensor<Bf16>,
    qkv: DeviceTensor<Bf16>,
    query_norm: DeviceTensor<Bf16>,
    key_norm: DeviceTensor<Bf16>,
    output: DeviceTensor<Bf16>,
    fc1: DeviceTensor<Bf16>,
    fc2: DeviceTensor<Bf16>,
}

/// One loaded DiT block (`DitBlockSession`).
pub struct DitBlockSession {
    block_index: usize,
    rows: usize,
    modulation_rows: usize,
    row_parallel_attention: bool,
    native_projections: bool,
    workspace: Arc<DitBlockWorkspace>,
    weights: BlockWeights,
    /// The block's modulation rows, on the workspace's stream.
    modulation: DeviceBuffer<Bf16>,
    start_event: Event,
    stop_event: Event,
    weight_bytes: u64,
    activation_bytes: u64,
    gemm_plan_validations: u64,
    load_ms: f64,
    constants_prepared: bool,
}

/// Where a run's trunk (its hidden input and block output) lives.
enum Trunk<'t> {
    /// The host paths: Gufo's hidden alias at the front of the activated
    /// region, which also takes the block output (see `DitBlockSession::run_block`).
    Workspace,
    /// The device path: the caller's trunk, read and overwritten in place.
    External(DeviceSliceMut<'t, Bf16>),
}

/// What a run copies back to the host (empty slices: not wanted).
struct HostOutputs<'a> {
    modulation_attention: &'a mut [u16],
    attention_output: &'a mut [u16],
    modulation_mlp: &'a mut [u16],
    block_output: &'a mut [u16],
}

/// Requires the descriptor of `name` with Gufo's dtype, shape and phase
/// (`RequireTensor`).
fn require_tensor<'i>(
    inventory: &'i ModelInventory,
    name: &str,
    shape: &[usize],
) -> Result<&'i TensorDescriptor> {
    let descriptor = inventory
        .find_tensor(name)
        .ok_or_else(|| Error::runtime(format!("MiniMax H3 DiT tensor is missing: {name}")))?;
    let same_shape = descriptor.shape.len() == shape.len()
        && descriptor.shape.iter().zip(shape).all(|(&have, &want)| have == want as u64);
    if descriptor.phase != Phase::DitCore || descriptor.dtype != DType::BFloat16 || !same_shape {
        return Err(Error::runtime(format!("MiniMax H3 DiT tensor contract differs: {name}")));
    }
    Ok(descriptor)
}

/// `LoadWeight`: one tensor into device memory of its own, read from its
/// shard on `stream` (gufo-hip's direct copy: parallel `pread` into pinned
/// staging, as Gufo reads 16 MiB chunks into its staging buffer).
fn load_weight(
    stream: &Stream,
    model_root: &std::path::Path,
    descriptor: &TensorDescriptor,
    cancel: CancelCheck<'_>,
) -> Result<DeviceTensor<Bf16>> {
    if cancel.is_cancelled() {
        return Err(Error::runtime("MiniMax H3 DiT weight load cancelled"));
    }
    let bytes = usize::try_from(descriptor.payload_bytes)
        .map_err(|_| Error::runtime("MiniMax H3 DiT weight exceeds addressable memory"))?;
    let offset = usize::try_from(descriptor.file_offset)
        .map_err(|_| Error::runtime("MiniMax H3 DiT weight exceeds addressable memory"))?;
    let path: PathBuf = model_root.join(&descriptor.shard);
    let file = MappedFile::open(&path).map_err(|error| {
        Error::runtime(format!("cannot open MiniMax H3 DiT shard {}: {error}", path.display()))
    })?;
    let copy = |error| hip_error("copy MiniMax H3 DiT weight", error);
    let mut loader = WeightLoader::new(stream, Placement::DirectCopy);
    let pending = loader.add::<Bf16>(&file, offset, bytes / 2).map_err(copy)?;
    let loaded = loader.finish().map_err(copy)?;
    Ok(loaded.get(pending))
}

/// The packed copy of a projection weight for native blocks
/// (`LaunchPackDense`, `LaunchPackFfnUpWeights`); the row-major one is
/// released when the caller drops it.
fn pack_weight(
    stream: &Stream,
    weight: &DeviceTensor<Bf16>,
    rows: usize,
    columns: usize,
    ffn_up: bool,
) -> Result<DeviceTensor<Bf16>> {
    let label = "pack H3 projection weights";
    let pack = |error: gufo_hip::HipError| hip_error(label, error);
    let mut packed = stream.alloc_persistent::<Bf16>(weight.len()).map_err(pack)?;
    if ffn_up {
        kernels::dit_pack_ffn_up_weights(stream, weight.view(), packed.as_mut_slice())
    } else {
        kernels::dit_pack_dense(
            stream,
            weight.view(),
            packed.as_mut_slice(),
            rows as u32,
            columns as u32,
        )
    }
    .map_err(|error| hip_error(label, error))?;
    packed.freeze(stream).map_err(pack)
}

/// A BF16 view of `range` (elements) of a byte region.
fn bf16_in<'a>(region: DeviceSlice<'a, u8>, range: Range<usize>) -> Result<DeviceSlice<'a, Bf16>> {
    region
        .cast::<Bf16>()
        .filter(|view| range.end <= view.len())
        .map(|view| view.range(range))
        .ok_or_else(|| Error::runtime("MiniMax H3 shared DiT workspace is undersized"))
}

/// A written BF16 view of `range` (elements) of a byte region.
fn bf16_out<'a>(
    region: DeviceSliceMut<'a, u8>,
    range: Range<usize>,
) -> Result<DeviceSliceMut<'a, Bf16>> {
    region
        .cast::<Bf16>()
        .filter(|view| range.end <= view.len())
        .map(|view| view.range(range))
        .ok_or_else(|| Error::runtime("MiniMax H3 shared DiT workspace is undersized"))
}

/// The written F32 normalization factors of `rows` rows.
fn f32_out(region: DeviceSliceMut<'_, u8>, rows: usize) -> Result<DeviceSliceMut<'_, f32>> {
    region
        .cast::<f32>()
        .filter(|view| rows <= view.len())
        .map(|view| view.range(0..rows))
        .ok_or_else(|| Error::runtime("MiniMax H3 shared DiT workspace is undersized"))
}

/// The scratch regions of Gufo's layout as disjoint views.
struct Regions<'a> {
    qkv_fc1: DeviceSliceMut<'a, u8>,
    activated: DeviceSliceMut<'a, u8>,
    query_modulation_mlp: DeviceSliceMut<'a, u8>,
    key_modulation_attention: DeviceSliceMut<'a, u8>,
    normalization: DeviceSliceMut<'a, u8>,
}

impl<'a> Regions<'a> {
    fn split(storage: DeviceSliceMut<'a, u8>, layout: &SharedWorkspaceLayout) -> Self {
        let (_, rest) = storage.split_at(layout.qkv_fc1.offset);
        let (qkv_fc1, rest) = rest.split_at(layout.qkv_fc1.bytes);
        let (_, rest) = rest.split_at(layout.activated.offset - layout.qkv_fc1.end());
        let (activated, rest) = rest.split_at(layout.activated.bytes);
        let (_, rest) = rest.split_at(layout.query_modulation_mlp.offset - layout.activated.end());
        let (query_modulation_mlp, rest) = rest.split_at(layout.query_modulation_mlp.bytes);
        let (_, rest) = rest
            .split_at(layout.key_modulation_attention.offset - layout.query_modulation_mlp.end());
        let (key_modulation_attention, rest) = rest.split_at(layout.key_modulation_attention.bytes);
        let (_, rest) =
            rest.split_at(layout.normalization.offset - layout.key_modulation_attention.end());
        let (normalization, _) = rest.split_at(layout.normalization.bytes);
        Self { qkv_fc1, activated, query_modulation_mlp, key_modulation_attention, normalization }
    }
}

impl DitBlockSession {
    /// `Create`: loads block `options.block_index`; `workspace` is shared
    /// with other blocks, or `None` for a workspace of its own.
    pub fn create(
        inventory: &ModelInventory,
        options: &DitBlockOptions,
        workspace: Option<Arc<DitBlockWorkspace>>,
        cancel: CancelCheck<'_>,
    ) -> Result<Self> {
        if options.block_index >= BLOCKS
            || options.rows == 0
            || options.rows > MAXIMUM_ATTENTION_ROWS
            || u32::try_from(options.rows).is_err()
            || options.modulation_rows == 0
            || u32::try_from(options.modulation_rows).is_err()
        {
            return Err(Error::invalid("invalid MiniMax H3 DiT block options"));
        }
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 DiT session creation cancelled"));
        }
        let native_projections = layout::native_projections(options.rows);
        validate_target()?;
        if !options.row_parallel_attention && options.rows > MAXIMUM_SCALAR_ATTENTION_ROWS {
            return Err(Error::invalid("MiniMax H3 scalar attention row limit exceeded"));
        }
        let workspace = match workspace {
            Some(workspace) => {
                if workspace.rows != options.rows
                    || workspace.row_parallel_attention != options.row_parallel_attention
                {
                    return Err(Error::invalid("MiniMax H3 shared DiT workspace contract differs"));
                }
                workspace
            }
            None => DitBlockWorkspace::create(&DitBlockWorkspaceOptions {
                rows: options.rows,
                row_parallel_attention: options.row_parallel_attention,
            })?,
        };
        let resources = |error| hip_error("create MiniMax H3 DiT resources", error);
        let upload = Stream::new().map_err(resources)?;
        let start_event = Event::timed().map_err(resources)?;
        let stop_event = Event::timed().map_err(resources)?;

        let prefix = format!("blocks.{}.", options.block_index);
        let tensor = |name: &str, shape: &[usize]| {
            require_tensor(inventory, &format!("{prefix}{name}"), shape)
        };
        let descriptors = [
            tensor("norm1.weight", &[HIDDEN_SIZE])?,
            tensor("norm2.weight", &[HIDDEN_SIZE])?,
            tensor("attn.qkv_proj.weight", &[ATTENTION_WIDTH * 3, HIDDEN_SIZE])?,
            tensor("attn.q_norm.weight", &[HEAD_DIMENSION])?,
            tensor("attn.k_norm.weight", &[HEAD_DIMENSION])?,
            tensor("attn.out_proj.weight", &[HIDDEN_SIZE, ATTENTION_WIDTH])?,
            tensor("mlp.fc1.weight", &[FEED_FORWARD_SIZE * 2, HIDDEN_SIZE])?,
            tensor("mlp.fc2.weight", &[HIDDEN_SIZE, FEED_FORWARD_SIZE])?,
        ];

        let load_begin = Instant::now();
        let mut weight_bytes = 0u64;
        let mut load = |descriptor: &TensorDescriptor| {
            let weight = load_weight(&upload, inventory.model_root(), descriptor, cancel)?;
            weight_bytes += descriptor.payload_bytes;
            Ok::<_, Error>(weight)
        };
        let [norm1, norm2, qkv, query_norm, key_norm, output, fc1, fc2] = descriptors;
        let norm1 = load(norm1)?;
        let norm2 = load(norm2)?;
        let mut qkv = load(qkv)?;
        let query_norm = load(query_norm)?;
        let key_norm = load(key_norm)?;
        let mut output = load(output)?;
        let mut fc1 = load(fc1)?;
        let mut fc2 = load(fc2)?;
        if native_projections {
            qkv = pack_weight(&upload, &qkv, ATTENTION_WIDTH * 3, HIDDEN_SIZE, false)?;
            output = pack_weight(&upload, &output, HIDDEN_SIZE, ATTENTION_WIDTH, false)?;
            fc1 = pack_weight(&upload, &fc1, FEED_FORWARD_SIZE * 2, HIDDEN_SIZE, true)?;
            fc2 = pack_weight(&upload, &fc2, HIDDEN_SIZE, FEED_FORWARD_SIZE, false)?;
        }
        let load_ms = load_begin.elapsed().as_secs_f64() * 1000.0;
        drop(upload);
        let weights = BlockWeights { norm1, norm2, qkv, query_norm, key_norm, output, fc1, fc2 };

        let geometry = BlockGeometry::new(options.rows, options.modulation_rows);
        if !geometry.fits(&workspace.layout) {
            return Err(Error::runtime("MiniMax H3 shared DiT workspace is undersized"));
        }
        // Weight uploads remain parallel; the shared handle's plan setup,
        // accounting and first-block validation are serialized.
        let mut guard = workspace.state.lock().unwrap_or_else(PoisonError::into_inner);
        let state = &mut *guard;
        let malloc = |error| hip_error("hipMalloc", error);
        let modulation =
            state.stream.alloc_persistent::<Bf16>(geometry.modulation).map_err(malloc)?;
        let mut activation_bytes = (geometry.modulation * 2) as u64;
        let validate = !native_projections && options.validate_gemm_plans;
        let mut check = if validate {
            let reference = state
                .stream
                .alloc_persistent::<Bf16>(geometry.fc1.max(geometry.qkv))
                .map_err(malloc)?;
            let first_mismatch = state.stream.alloc_persistent::<u64>(1).map_err(malloc)?;
            activation_bytes += (reference.len() * 2 + 8) as u64;
            Some((reference, first_mismatch))
        } else {
            None
        };
        if !state.accounting_claimed {
            state.accounting_claimed = true;
            activation_bytes += DitBlockWorkspace::state_bytes(state);
        }
        let mut session = Self {
            block_index: options.block_index,
            rows: options.rows,
            modulation_rows: options.modulation_rows,
            row_parallel_attention: options.row_parallel_attention,
            native_projections,
            workspace: Arc::clone(&workspace),
            weights,
            modulation,
            start_event,
            stop_event,
            weight_bytes,
            activation_bytes,
            gemm_plan_validations: 0,
            load_ms,
            constants_prepared: false,
        };
        if native_projections {
            drop(guard);
            return Ok(session);
        }
        let rows = options.rows;
        let orientations = [
            (ATTENTION_WIDTH * 3, HIDDEN_SIZE),
            (HIDDEN_SIZE, ATTENTION_WIDTH),
            (FEED_FORWARD_SIZE * 2, HIDDEN_SIZE),
            (HIDDEN_SIZE, FEED_FORWARD_SIZE),
        ];
        let gemm = state
            .gemm
            .as_mut()
            .ok_or_else(|| Error::runtime("invalid rocBLAS BF16 DiT matmul dimensions"))?;
        for (out_features, in_features) in orientations {
            gemm.prepare(rows, out_features, in_features)?;
        }
        if let Some((reference, first_mismatch)) = check.as_mut() {
            session.validate_gemm_plans(
                &state.stream,
                gemm,
                &mut state.storage,
                &workspace.layout,
                reference,
                first_mismatch,
            )?;
        } else {
            for (out_features, in_features) in orientations {
                gemm.trust_pinned_solution(rows, out_features, in_features)?;
            }
        }
        drop(check);
        drop(guard);
        Ok(session)
    }

    /// The byte check of the four orientations on Gufo's fill patterns, in
    /// Gufo's order (the activated fill overwrites the hidden one).
    fn validate_gemm_plans(
        &mut self,
        stream: &Stream,
        gemm: &mut Bf16Gemm,
        storage: &mut DeviceBuffer<u8>,
        layout: &SharedWorkspaceLayout,
        reference: &mut DeviceBuffer<Bf16>,
        first_mismatch: &mut DeviceBuffer<u64>,
    ) -> Result<()> {
        let geometry = BlockGeometry::new(self.rows, self.modulation_rows);
        let (rows, hidden, attention) = (self.rows, geometry.hidden, geometry.attention);
        let fill = |view: DeviceSliceMut<'_, Bf16>, elements: usize, seed: u32| {
            kernels::dit_fill_bf16_pattern(stream, view, elements, seed)
                .map_err(|error| hip_error("H3 DiT GEMM validation fill", error))
        };
        {
            // Gufo fills hidden (the activated region's head), attention
            // heads, MLP modulation, then all of activated.
            let r = Regions::split(storage.as_mut_slice(), layout);
            let mut activated = bf16_out(r.activated, 0..geometry.activated)?;
            fill(activated.reborrow().range(0..hidden), hidden, 0x16_9001)?;
            fill(bf16_out(r.qkv_fc1, 0..attention)?, attention, 0x16_9002)?;
            fill(bf16_out(r.query_modulation_mlp, 0..hidden)?, hidden, 0x16_9003)?;
            fill(activated, geometry.activated, 0x16_9004)?;
        }
        let w = &self.weights;
        {
            let r = Regions::split(storage.as_mut_slice(), layout);
            gemm.select_deterministic(
                stream,
                w.qkv.view(),
                bf16_in(r.activated.as_const(), 0..hidden)?,
                bf16_out(r.qkv_fc1, 0..geometry.qkv)?,
                check(reference, first_mismatch),
                rows,
                ATTENTION_WIDTH * 3,
                HIDDEN_SIZE,
            )?;
        }
        {
            let r = Regions::split(storage.as_mut_slice(), layout);
            let (heads, output) = bf16_out(r.qkv_fc1, 0..attention + hidden)?.split_at(attention);
            gemm.select_deterministic(
                stream,
                w.output.view(),
                heads.as_const(),
                output,
                check(reference, first_mismatch),
                rows,
                HIDDEN_SIZE,
                ATTENTION_WIDTH,
            )?;
        }
        {
            let r = Regions::split(storage.as_mut_slice(), layout);
            gemm.select_deterministic(
                stream,
                w.fc1.view(),
                bf16_in(r.query_modulation_mlp.as_const(), 0..hidden)?,
                bf16_out(r.qkv_fc1, 0..geometry.fc1)?,
                check(reference, first_mismatch),
                rows,
                FEED_FORWARD_SIZE * 2,
                HIDDEN_SIZE,
            )?;
        }
        {
            let r = Regions::split(storage.as_mut_slice(), layout);
            gemm.select_deterministic(
                stream,
                w.fc2.view(),
                bf16_in(r.activated.as_const(), 0..geometry.activated)?,
                bf16_out(r.qkv_fc1, 0..hidden)?,
                check(reference, first_mismatch),
                rows,
                HIDDEN_SIZE,
                FEED_FORWARD_SIZE,
            )?;
        }
        stream.synchronize().map_err(|error| hip_error("validate MiniMax H3 DiT GEMMs", error))?;
        self.gemm_plan_validations = 4;
        self.activation_bytes -= (reference.len() * 2 + first_mismatch.len() * 8) as u64;
        Ok(())
    }

    /// `PrepareConstants`: the block's modulation and RoPE tables (BF16
    /// bits) on the device.
    pub fn prepare_constants(
        &mut self,
        modulation: &[u16],
        rope_cos: &[u16],
        rope_sin: &[u16],
        cancel: CancelCheck<'_>,
    ) -> Result<()> {
        let modulation_elements = self.modulation_rows * MODULATION_SLOTS * HIDDEN_SIZE;
        let rope_elements = self.rows * ROPE_HALF;
        if modulation.len() != modulation_elements
            || rope_cos.len() != rope_elements
            || rope_sin.len() != rope_elements
        {
            return Err(Error::invalid("MiniMax H3 DiT constant tensor size differs from session"));
        }
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 DiT constant preparation cancelled"));
        }
        let workspace = Arc::clone(&self.workspace);
        let mut guard = workspace.state.lock().unwrap_or_else(PoisonError::into_inner);
        let state = &mut *guard;
        let stream = &state.stream;
        let modulation_view = self.modulation.as_mut_slice().cast::<u16>();
        upload(stream, modulation, modulation_view, "copy H3 DiT modulation constant")?;
        if state.rope_prepared {
            if state.rope_cos_host != rope_cos || state.rope_sin_host != rope_sin {
                return Err(Error::runtime("MiniMax H3 shared RoPE constants differ"));
            }
        } else {
            state.rope_cos_host = rope_cos.to_vec();
            state.rope_sin_host = rope_sin.to_vec();
            let cos = state.rope_cos.as_mut_slice().cast::<u16>();
            upload(stream, rope_cos, cos, "copy H3 DiT RoPE cosine constant")?;
            let sin = state.rope_sin.as_mut_slice().cast::<u16>();
            upload(stream, rope_sin, sin, "copy H3 DiT RoPE sine constant")?;
        }
        stream.synchronize().map_err(|error| hip_error("synchronize H3 DiT constants", error))?;
        state.rope_prepared = true;
        self.constants_prepared = true;
        Ok(())
    }

    /// `RunPrepared`: host input, host `output` of `rows · HIDDEN_SIZE`.
    pub fn run_prepared(
        &mut self,
        input: &DitPreparedInput<'_>,
        cancel: CancelCheck<'_>,
        output: &mut [u16],
        telemetry: &mut DitBlockTelemetry,
    ) -> Result<()> {
        self.run_host(
            input,
            cancel,
            HostOutputs {
                modulation_attention: &mut [],
                attention_output: &mut [],
                modulation_mlp: &mut [],
                block_output: output,
            },
            telemetry,
        )
    }

    /// `RunPreparedDevice`, the production path: enqueued on the workspace's
    /// stream (`workspace`, the caller's lock of this block's workspace)
    /// without synchronizing or copying activations through the host.
    /// `hidden` is the trunk, read and overwritten in place with the block
    /// output, as Gufo's denoiser passes it; `row_map` belongs to the
    /// workspace's stream too. `input_rms_prepared` says `hidden` holds the
    /// previous block's prepared RMS input; `output_rms_required` asks for
    /// this block's.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prepared_device(
        &mut self,
        workspace: &mut DitWorkspaceGuard<'_>,
        hidden: DeviceSliceMut<'_, Bf16>,
        row_map: IndexSlice<'_>,
        input_rms_prepared: bool,
        output_rms_required: bool,
        cancel: CancelCheck<'_>,
        telemetry: &mut DitBlockTelemetry,
    ) -> Result<()> {
        if !std::ptr::eq(workspace.workspace, &*self.workspace) {
            return Err(Error::invalid("invalid MiniMax H3 DiT device run arguments"));
        }
        if !self.constants_prepared {
            return Err(Error::runtime("MiniMax H3 DiT constants are not prepared"));
        }
        if hidden.len() < self.rows * HIDDEN_SIZE || row_map.len() < self.rows {
            return Err(Error::invalid("MiniMax H3 DiT prepared input size differs from session"));
        }
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 DiT block cancelled before submission"));
        }
        self.begin_telemetry(&workspace.state, telemetry);
        let state = &mut *workspace.state;
        self.run_block(
            state,
            Trunk::External(hidden),
            Some(row_map),
            input_rms_prepared,
            output_rms_required,
            None,
            telemetry,
        )
    }

    /// `Run`: prepares the constants of `input` and runs the block, keeping
    /// its intermediate tensors.
    pub fn run(
        &mut self,
        input: &DitBlockInput<'_>,
        cancel: CancelCheck<'_>,
        telemetry: &mut DitBlockTelemetry,
    ) -> Result<DitBlockRetained> {
        let hidden_elements = self.rows * HIDDEN_SIZE;
        if input.hidden.len() != hidden_elements || input.row_map.len() != self.rows {
            return Err(Error::invalid("MiniMax H3 DiT input tensor size differs from session"));
        }
        self.prepare_constants(input.modulation, input.rope_cos, input.rope_sin, cancel)?;
        let mut retained = DitBlockRetained {
            rows: self.rows,
            width: HIDDEN_SIZE,
            modulation_attention: vec![0; hidden_elements],
            attention_output: vec![0; hidden_elements],
            modulation_mlp: vec![0; hidden_elements],
            block_output: vec![0; hidden_elements],
        };
        self.run_host(
            &DitPreparedInput { hidden: input.hidden, row_map: input.row_map },
            cancel,
            HostOutputs {
                modulation_attention: &mut retained.modulation_attention,
                attention_output: &mut retained.attention_output,
                modulation_mlp: &mut retained.modulation_mlp,
                block_output: &mut retained.block_output,
            },
            telemetry,
        )?;
        Ok(retained)
    }

    /// `RunInternal` of the host paths.
    fn run_host(
        &mut self,
        input: &DitPreparedInput<'_>,
        cancel: CancelCheck<'_>,
        mut outputs: HostOutputs<'_>,
        telemetry: &mut DitBlockTelemetry,
    ) -> Result<()> {
        if !self.constants_prepared {
            return Err(Error::runtime("MiniMax H3 DiT constants are not prepared"));
        }
        let hidden_elements = self.rows * HIDDEN_SIZE;
        let valid_optional = |values: &[u16]| values.is_empty() || values.len() == hidden_elements;
        if input.hidden.len() != hidden_elements
            || input.row_map.len() != self.rows
            || outputs.block_output.len() != hidden_elements
            || !valid_optional(outputs.modulation_attention)
            || !valid_optional(outputs.attention_output)
            || !valid_optional(outputs.modulation_mlp)
        {
            return Err(Error::invalid("MiniMax H3 DiT prepared input size differs from session"));
        }
        if input.row_map.iter().any(|&row| row as usize >= self.modulation_rows) {
            return Err(Error::invalid("MiniMax H3 DiT row map exceeds modulation rows"));
        }
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 DiT block cancelled before submission"));
        }
        let workspace = Arc::clone(&self.workspace);
        let mut guard = workspace.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.begin_telemetry(&guard, telemetry);
        let state = &mut *guard;
        {
            let r = Regions::split(state.storage.as_mut_slice(), &workspace.layout);
            let hidden = bf16_out(r.activated, 0..hidden_elements)?.cast::<u16>();
            upload(&state.stream, input.hidden, hidden, "copy H3 DiT hidden")?;
        }
        let bound = self.modulation_rows as u32;
        let row_map = match state.row_map.take() {
            Some(indices) if indices.bound() == bound && indices.len() == self.rows => indices,
            _ => {
                let buffer = state
                    .stream
                    .alloc_persistent::<u32>(self.rows)
                    .map_err(|error| hip_error("hipMalloc", error))?;
                state
                    .stream
                    .zeroed_indices(buffer, bound)
                    .map_err(|error| hip_error("copy H3 DiT row map", error))?
            }
        };
        let row_map = state.row_map.insert(row_map);
        state
            .stream
            .upload_indices(input.row_map, row_map)
            .map_err(|error| hip_error("copy H3 DiT row map", error))?;
        state
            .stream
            .record(&self.start_event)
            .map_err(|_| Error::runtime("cannot record MiniMax H3 DiT start event"))?;
        self.run_block(state, Trunk::Workspace, None, false, false, Some(&mut outputs), telemetry)?;
        state
            .stream
            .record(&self.stop_event)
            .map_err(|_| Error::runtime("cannot record MiniMax H3 DiT stop event"))?;

        // Run() exposes row-major diagnostic tensors. Reuse dead QKV storage
        // to unpack only when that optional intermediate is requested.
        let rows = self.rows as u32;
        let stream = &state.stream;
        let r = Regions::split(state.storage.as_mut_slice(), &workspace.layout);
        if !outputs.modulation_mlp.is_empty() {
            let label = "read H3 DiT MLP modulation";
            let modulated = bf16_in(r.query_modulation_mlp.as_const(), 0..hidden_elements)?;
            if self.native_projections {
                let mut unpacked = bf16_out(r.qkv_fc1, 0..hidden_elements)?;
                kernels::dit_unpack_dense(
                    stream,
                    modulated,
                    unpacked.reborrow(),
                    rows,
                    HIDDEN_SIZE as u32,
                )
                .map_err(|error| hip_error("unpack H3 DiT MLP diagnostic", error))?;
                download(stream, unpacked.as_const().cast::<u16>(), outputs.modulation_mlp, label)?;
            } else {
                download(stream, modulated.cast::<u16>(), outputs.modulation_mlp, label)?;
            }
        }
        let block_output = bf16_in(r.activated.as_const(), 0..hidden_elements)?.cast::<u16>();
        download(stream, block_output, outputs.block_output, "read H3 DiT block output")?;
        stream
            .synchronize()
            .map_err(|error| hip_error("synchronize MiniMax H3 DiT block", error))?;
        telemetry.gpu_ms = f64::from(
            Event::elapsed_ms(&self.start_event, &self.stop_event)
                .map_err(|_| Error::runtime("cannot read MiniMax H3 DiT elapsed time"))?,
        );
        let retained: [(&str, &[u16]); 4] = [
            ("modulation_attention", outputs.modulation_attention),
            ("attention_output", outputs.attention_output),
            ("modulation_mlp", outputs.modulation_mlp),
            ("block_output", outputs.block_output),
        ];
        for (name, values) in retained {
            if values.is_empty() {
                continue;
            }
            telemetry.first_non_finite = layout::first_non_finite(name, values);
            if !telemetry.first_non_finite.is_empty() {
                return Err(Error::runtime(format!(
                    "MiniMax H3 DiT produced non-finite value at {}",
                    telemetry.first_non_finite
                )));
            }
        }
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 DiT block cancelled after completion"));
        }
        Ok(())
    }

    /// The telemetry a run starts from (`*telemetry = {}` and the session's
    /// sizes).
    fn begin_telemetry(&self, state: &WorkspaceState, telemetry: &mut DitBlockTelemetry) {
        *telemetry = DitBlockTelemetry {
            weight_bytes: self.weight_bytes,
            activation_bytes: self.activation_bytes,
            gemm_workspace_bytes: state.gemm.as_ref().map_or(0, Bf16Gemm::workspace_bytes),
            load_ms: self.load_ms,
            scratch_address: self.workspace.scratch_address,
            ..DitBlockTelemetry::default()
        };
    }

    /// The block's launches, in Gufo's order (`RunInternal`). Host runs keep
    /// the trunk in the activated region (Gufo's hidden alias) and write the
    /// block output there too, where Gufo writes it over the gated
    /// attention residual (the key/attention-modulation region): gufo-hip
    /// launchers take no in-place gate, and the activated region is dead
    /// once the feed-forward output exists. The values are the same.
    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        state: &mut WorkspaceState,
        mut trunk: Trunk<'_>,
        external_row_map: Option<IndexSlice<'_>>,
        input_rms_prepared: bool,
        output_rms_required: bool,
        mut outputs: Option<&mut HostOutputs<'_>>,
        telemetry: &mut DitBlockTelemetry,
    ) -> Result<()> {
        let WorkspaceState {
            stream, storage, rope_cos, rope_sin, silu_lookup, gemm, row_map, ..
        } = state;
        let stream: &Stream = stream;
        let layout = &self.workspace.layout;
        let geometry = BlockGeometry::new(self.rows, self.modulation_rows);
        let (hidden_elements, attention) = (geometry.hidden, geometry.attention);
        let rows = self.rows as u32;
        let (width, slots) = (HIDDEN_SIZE as u32, MODULATION_SLOTS as u32);
        let modulation_rows = self.modulation_rows;
        let row_map = match external_row_map {
            Some(row_map) => row_map,
            None => row_map
                .as_ref()
                .ok_or_else(|| Error::runtime("MiniMax H3 DiT row map is not prepared"))?
                .view(),
        };
        let modulation = self.modulation.as_slice();
        let w = &self.weights;
        let launch =
            |label: &'static str| move |error: gufo_hip::LaunchError| hip_error(label, error);
        let gemm_ref = gemm.as_ref();
        let blas =
            || gemm_ref.ok_or_else(|| Error::runtime("rocBLAS BF16 DiT solution was not pinned"));
        let mut storage = storage.as_mut_slice();
        // Fresh views of the scratch regions for each step.
        macro_rules! regions {
            () => {
                Regions::split(storage.reborrow(), layout)
            };
        }

        // Attention AdaLN.
        if self.native_projections {
            let r = regions!();
            let hidden = match &trunk {
                Trunk::Workspace => bf16_in(r.activated.as_const(), 0..hidden_elements)?,
                Trunk::External(hidden) => hidden.as_const(),
            };
            let mut normalization = f32_out(r.normalization, self.rows)?;
            if !input_rms_prepared {
                kernels::dit_attention_rms_inverse(
                    stream,
                    hidden,
                    normalization.reborrow(),
                    rows,
                    width,
                    NORM_EPSILON,
                )
                .map_err(launch("H3 DiT attention RMS"))?;
            }
            let mut packed = bf16_out(r.qkv_fc1, 0..hidden_elements)?;
            kernels::dit_packed_attention_ada_ln(
                stream,
                hidden,
                w.norm1.view(),
                modulation,
                row_map,
                normalization.as_const(),
                packed.reborrow(),
                rows,
                modulation_rows,
            )
            .map_err(launch("H3 DiT packed attention AdaLN"))?;
            if let Some(outputs) = outputs.as_deref_mut()
                && !outputs.modulation_attention.is_empty()
            {
                let mut unpacked = bf16_out(r.query_modulation_mlp, 0..hidden_elements)?;
                kernels::dit_unpack_dense(
                    stream,
                    packed.as_const(),
                    unpacked.reborrow(),
                    rows,
                    width,
                )
                .map_err(launch("snapshot H3 packed attention modulation"))?;
                download(
                    stream,
                    unpacked.as_const().cast::<u16>(),
                    outputs.modulation_attention,
                    "snapshot H3 packed attention modulation",
                )?;
            }
        } else {
            let r = regions!();
            let hidden = match &trunk {
                Trunk::Workspace => bf16_in(r.activated.as_const(), 0..hidden_elements)?,
                Trunk::External(hidden) => hidden.as_const(),
            };
            let mut normalization = f32_out(r.normalization, self.rows)?;
            let mut modulated = bf16_out(r.key_modulation_attention, 0..hidden_elements)?;
            if input_rms_prepared {
                kernels::dit_ada_ln_apply_prepared(
                    stream,
                    hidden,
                    w.norm1.view(),
                    modulation,
                    row_map,
                    normalization.as_const(),
                    modulated.reborrow(),
                    rows,
                    width,
                    slots,
                    0,
                    1,
                    modulation_rows,
                )
            } else {
                kernels::dit_ada_ln_split(
                    stream,
                    hidden,
                    w.norm1.view(),
                    modulation,
                    row_map,
                    normalization.reborrow(),
                    modulated.reborrow(),
                    rows,
                    width,
                    slots,
                    0,
                    1,
                    NORM_EPSILON,
                    modulation_rows,
                )
            }
            .map_err(launch("H3 DiT attention AdaLN"))?;
            if let Some(outputs) = outputs.as_deref_mut()
                && !outputs.modulation_attention.is_empty()
            {
                download(
                    stream,
                    modulated.as_const().cast::<u16>(),
                    outputs.modulation_attention,
                    "snapshot H3 DiT attention modulation",
                )?;
            }
        }

        // QKV projection, normalization and RoPE.
        let rope = (rope_cos.as_slice(), rope_sin.as_slice());
        if !self.native_projections {
            let r = regions!();
            blas()?.run(
                stream,
                w.qkv.view(),
                bf16_in(r.key_modulation_attention.as_const(), 0..hidden_elements)?,
                bf16_out(r.qkv_fc1, 0..geometry.qkv)?,
                self.rows,
                ATTENTION_WIDTH * 3,
                HIDDEN_SIZE,
            )?;
        }
        {
            let r = regions!();
            let query = bf16_out(r.query_modulation_mlp, 0..attention)?;
            let key = bf16_out(r.key_modulation_attention, 0..attention)?;
            let value = bf16_out(r.activated, 0..hidden_elements + geometry.value)?
                .split_at(hidden_elements)
                .1;
            if self.native_projections {
                kernels::dit_qkv(
                    stream,
                    w.qkv.view(),
                    bf16_in(r.qkv_fc1.as_const(), 0..hidden_elements)?,
                    w.query_norm.view(),
                    w.key_norm.view(),
                    rope.0,
                    rope.1,
                    query,
                    key,
                    value,
                    rows,
                )
                .map_err(launch("H3 fused QKV projection/norm/RoPE"))?;
            } else {
                kernels::dit_grouped_qkv_norm_rope(
                    stream,
                    bf16_in(r.qkv_fc1.as_const(), 0..geometry.qkv)?,
                    w.query_norm.view(),
                    w.key_norm.view(),
                    rope.0,
                    rope.1,
                    query,
                    key,
                    value,
                    rows,
                    HEADS,
                    HEAD_DIMENSION as u32,
                    ROPE_HALF as u32,
                    NORM_EPSILON,
                    self.row_parallel_attention || self.rows > SHORT_ATTENTION_ROWS,
                )
                .map_err(launch("H3 DiT grouped QKV norm/RoPE"))?;
            }
        }

        // Attention into the first plane of the QKV region.
        {
            let r = regions!();
            let query = bf16_in(r.query_modulation_mlp.as_const(), 0..attention)?;
            let key = bf16_in(r.key_modulation_attention.as_const(), 0..attention)?;
            let value =
                bf16_in(r.activated.as_const(), hidden_elements..hidden_elements + geometry.value)?;
            if self.native_projections {
                kernels::dit_projection_attention(
                    stream,
                    query,
                    key,
                    value,
                    bf16_out(r.qkv_fc1, 0..attention)?,
                    rows,
                    HEADS,
                )
            } else if self.row_parallel_attention {
                // QKV is dead after normalization. The attention result
                // occupies its first plane; pack V after that plane, leaving
                // source values and output disjoint.
                let (heads, packed) =
                    bf16_out(r.qkv_fc1, 0..attention + geometry.packed_values)?.split_at(attention);
                kernels::dit_wmma_attention(stream, query, key, value, heads, packed, rows, HEADS)
            } else {
                kernels::dit_full_attention(
                    stream,
                    query,
                    key,
                    value,
                    bf16_out(r.qkv_fc1, 0..attention)?,
                    rows,
                    HEADS,
                    HEAD_DIMENSION as u32,
                    1.0 / (HEAD_DIMENSION as f32).sqrt(),
                    false,
                )
            }
            .map_err(launch("H3 DiT full SDPA"))?;
        }

        // Attention output projection behind the attention plane.
        {
            let r = regions!();
            let (heads, mut projected) =
                bf16_out(r.qkv_fc1, 0..attention + hidden_elements)?.split_at(attention);
            if self.native_projections {
                kernels::dit_attention_output(
                    stream,
                    w.output.view(),
                    heads.as_const(),
                    projected.reborrow(),
                    rows,
                )
                .map_err(launch("H3 DiT attention output projection"))?;
            } else {
                blas()?.run(
                    stream,
                    w.output.view(),
                    heads.as_const(),
                    projected.reborrow(),
                    self.rows,
                    HIDDEN_SIZE,
                    ATTENTION_WIDTH,
                )?;
            }
            if let Some(outputs) = outputs
                && !outputs.attention_output.is_empty()
            {
                download(
                    stream,
                    projected.as_const().cast::<u16>(),
                    outputs.attention_output,
                    "snapshot H3 DiT attention output",
                )?;
            }
        }

        // Gated attention residual with the MLP's RMS factors.
        {
            let r = regions!();
            let hidden = match &trunk {
                Trunk::Workspace => bf16_in(r.activated.as_const(), 0..hidden_elements)?,
                Trunk::External(hidden) => hidden.as_const(),
            };
            kernels::dit_gate_rms_inverse(
                stream,
                hidden,
                bf16_in(r.qkv_fc1.as_const(), attention..attention + hidden_elements)?,
                modulation,
                row_map,
                bf16_out(r.key_modulation_attention, 0..hidden_elements)?,
                f32_out(r.normalization, self.rows)?,
                rows,
                width,
                slots,
                2,
                NORM_EPSILON,
                modulation_rows,
            )
            .map_err(launch("H3 DiT attention gated residual"))?;
        }

        // MLP AdaLN.
        {
            let r = regions!();
            let gated = bf16_in(r.key_modulation_attention.as_const(), 0..hidden_elements)?;
            let normalization =
                r.normalization.as_const().cast::<f32>().map(|view| view.range(0..self.rows));
            let normalization = normalization
                .ok_or_else(|| Error::runtime("MiniMax H3 shared DiT workspace is undersized"))?;
            let output = bf16_out(r.query_modulation_mlp, 0..hidden_elements)?;
            if self.native_projections {
                kernels::dit_packed_mlp_ada_ln(
                    stream,
                    gated,
                    w.norm2.view(),
                    modulation,
                    row_map,
                    normalization,
                    output,
                    rows,
                    modulation_rows,
                )
            } else {
                kernels::dit_ada_ln_apply_prepared(
                    stream,
                    gated,
                    w.norm2.view(),
                    modulation,
                    row_map,
                    normalization,
                    output,
                    rows,
                    width,
                    slots,
                    3,
                    4,
                    modulation_rows,
                )
            }
            .map_err(launch("H3 DiT MLP AdaLN"))?;
        }

        // Feed-forward up projection and SwiGLU.
        {
            let r = regions!();
            let modulated = bf16_in(r.query_modulation_mlp.as_const(), 0..hidden_elements)?;
            let activated = bf16_out(r.activated, 0..geometry.activated)?;
            if self.native_projections {
                // AdaLN and SwiGLU write directly in the native projection
                // layout. No full gate/up activation tensor or packing copy
                // is retained.
                let lookup = silu_lookup
                    .as_ref()
                    .ok_or_else(|| Error::runtime("H3 BF16 SiLU lookup is missing"))?;
                kernels::dit_ffn_up(
                    stream,
                    w.fc1.view(),
                    modulated,
                    activated,
                    lookup.as_slice(),
                    rows,
                )
                .map_err(launch("H3 DiT SwiGLU"))?;
            } else {
                let mut fc1 = bf16_out(r.qkv_fc1, 0..geometry.fc1)?;
                blas()?.run(
                    stream,
                    w.fc1.view(),
                    modulated,
                    fc1.reborrow(),
                    self.rows,
                    FEED_FORWARD_SIZE * 2,
                    HIDDEN_SIZE,
                )?;
                kernels::dit_swiglu(
                    stream,
                    fc1.as_const(),
                    activated,
                    rows,
                    FEED_FORWARD_SIZE as u32,
                )
                .map_err(launch("H3 DiT SwiGLU"))?;
            }
        }

        // Feed-forward down projection into the QKV region's head.
        {
            let r = regions!();
            let activated = bf16_in(r.activated.as_const(), 0..geometry.activated)?;
            let output = bf16_out(r.qkv_fc1, 0..hidden_elements)?;
            if self.native_projections {
                kernels::dit_ffn_down(stream, w.fc2.view(), activated, output, rows)
                    .map_err(launch("H3 DiT feed-forward output"))?;
            } else {
                blas()?.run(
                    stream,
                    w.fc2.view(),
                    activated,
                    output,
                    self.rows,
                    HIDDEN_SIZE,
                    FEED_FORWARD_SIZE,
                )?;
            }
        }

        // MLP gated residual into the trunk.
        {
            let r = regions!();
            let gated = bf16_in(r.key_modulation_attention.as_const(), 0..hidden_elements)?;
            let branch = bf16_in(r.qkv_fc1.as_const(), 0..hidden_elements)?;
            let target = match &mut trunk {
                Trunk::Workspace => bf16_out(r.activated, 0..hidden_elements)?,
                Trunk::External(hidden) => hidden.reborrow(),
            };
            if output_rms_required {
                kernels::dit_gate_rms_inverse(
                    stream,
                    gated,
                    branch,
                    modulation,
                    row_map,
                    target,
                    f32_out(r.normalization, self.rows)?,
                    rows,
                    width,
                    slots,
                    5,
                    NORM_EPSILON,
                    modulation_rows,
                )
            } else {
                kernels::dit_gate(
                    stream,
                    gated,
                    branch,
                    modulation,
                    row_map,
                    target,
                    rows,
                    width,
                    slots,
                    5,
                    modulation_rows,
                )
            }
            .map_err(launch("H3 DiT MLP gated residual"))?;
        }
        telemetry.dispatches = layout::dispatches(
            self.rows,
            self.row_parallel_attention,
            self.native_projections,
            input_rms_prepared,
        );
        telemetry.attention_backend =
            layout::attention_backend(self.row_parallel_attention).to_owned();
        Ok(())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn block_index(&self) -> usize {
        self.block_index
    }

    /// Device address of the shared QKV scratch (Gufo's `qkv` alias).
    pub fn scratch_address(&self) -> usize {
        self.workspace.scratch_address
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn activation_bytes(&self) -> u64 {
        self.activation_bytes
    }

    /// GEMM plans validated by the two-execution byte check.
    pub fn gemm_plan_validations(&self) -> u64 {
        self.gemm_plan_validations
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }
}

/// The byte check's scratch for one orientation.
fn check<'a>(
    reference: &'a mut DeviceBuffer<Bf16>,
    first_mismatch: &'a mut DeviceBuffer<u64>,
) -> Check<'a> {
    Check { reference: reference.as_mut_slice(), first_mismatch: first_mismatch.as_mut_slice() }
}

/// A host-to-device copy of BF16 bits into a view of the workspace's stream.
fn upload(
    stream: &Stream,
    host: &[u16],
    device: Option<DeviceSliceMut<'_, u16>>,
    label: &str,
) -> Result<()> {
    let device = device.ok_or_else(|| Error::runtime(format!("{label}: misaligned buffer")))?;
    if device.len() < host.len() {
        return Err(Error::runtime(format!("{label}: buffer too small")));
    }
    stream.upload(host, device.range(0..host.len())).map_err(|error| hip_error(label, error))
}

/// A device-to-host copy of BF16 bits.
fn download(
    stream: &Stream,
    device: Option<DeviceSlice<'_, u16>>,
    host: &mut [u16],
    label: &str,
) -> Result<()> {
    let device = device.ok_or_else(|| Error::runtime(format!("{label}: misaligned buffer")))?;
    if device.len() < host.len() {
        return Err(Error::runtime(format!("{label}: buffer too small")));
    }
    stream.download(device.range(0..host.len()), host).map_err(|error| hip_error(label, error))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gufo's denoiser loads blocks on worker threads and shares one
    /// workspace between them.
    #[test]
    fn sessions_move_between_threads_and_workspaces_are_shared() {
        fn send<T: Send>() {}
        fn shared<T: Send + Sync>() {}
        send::<DitBlockSession>();
        shared::<DitBlockWorkspace>();
        shared::<Arc<DitBlockWorkspace>>();
    }

    #[test]
    fn options_default_as_gufos() {
        assert_eq!(
            DitBlockWorkspaceOptions::default(),
            DitBlockWorkspaceOptions { rows: 0, row_parallel_attention: true }
        );
        let options = DitBlockOptions::default();
        assert_eq!((options.block_index, options.rows, options.modulation_rows), (0, 0, 0));
        assert!(options.row_parallel_attention && options.validate_gemm_plans);
    }
}
