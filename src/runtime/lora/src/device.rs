//! Device factors, steering directions and selection plans (Gufo #1536,
//! #1978, #2070; `src/runtime/lora/device_lora.{hpp,cpp}`, with the model
//! identity of `lora_leases.hpp`).
//!
//! A registration uploads its factors (or directions) into one exactly sized
//! allocation and freezes it, so every stream may read it and nothing writes
//! it again. Upstream's plans record a completion event per submission and
//! keep the previous plan retired until the next install, so that factor
//! memory outlives the kernels reading it. Neither is needed here: the
//! registry keeps every registration alive for the process, a frozen tensor
//! goes through gufo-hip's queue of deferred frees, which waits for the
//! device before it releases the memory, and the small-row scratch is the
//! caller's buffer, passed to each launch and ordered on its stream.

use std::any::Any;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use gufo_core::text::lora::{
    LoraNumerics, TEXT_LORA_MAX_RANK, TextAdapterKind, TextLoraHandle, TextLoraRegistration,
    TextLoraSelection, plan_tags,
};
use gufo_core::text::{Error, Result, host_snapshot_ceiling_bytes};
use gufo_hip::{
    DeviceBuffer, DeviceSlice, DeviceSliceMut, DeviceTensor, F16, HipError, IndexSlice,
    LaunchError, Stream,
};
use gufo_lora_kernels as kernels;
use sha2::{Digest, Sha256};

use crate::steering::{SteeringMode, read_steering_vector};
use crate::text_adapter::{TextAdapter, TextLayout, TextSite, read_text_adapter};

const _: () = assert!(kernels::LOW_RANK_MAX_RANK == TEXT_LORA_MAX_RANK);

/// One FP32 rank vector per verification row (up to eight chains of eight)
/// at the largest rank, 128 KiB (`kLoraScratchFloats`). A slot reserves this
/// even before its first adapter is registered.
pub const LORA_SCRATCH_FLOATS: usize = 64 * TEXT_LORA_MAX_RANK as usize;

/// [`LORA_SCRATCH_FLOATS`] in bytes (`kLoraScratchBytes`).
pub const LORA_SCRATCH_BYTES: usize = LORA_SCRATCH_FLOATS * size_of::<f32>();

/// How a pass applies low-rank updates (`LowRankRegime`). A short prefill
/// tail still uses the matrix regime; decode and verification use small
/// rows, also when several requests share a pass. Within a regime a row's
/// bits do not depend on the batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LowRankRegime {
    SmallRows,
    Matrix,
}

/// A loaded model's identity for its adapter registrations
/// (`DeviceLoraModel`). Each registration keeps it, so a model loaded later
/// has another one.
#[derive(Debug)]
pub struct DeviceLoraModel {
    id: Arc<()>,
}

impl DeviceLoraModel {
    pub fn new() -> Self {
        Self { id: Arc::new(()) }
    }
}

impl Default for DeviceLoraModel {
    fn default() -> Self {
        Self::new()
    }
}

/// One factor tensor in an adapter's storage (`LowRankFactor`): IEEE half or
/// float32, 16-byte aligned.
#[derive(Clone)]
pub struct LowRankFactor {
    bytes: DeviceTensor<u8>,
    half: bool,
}

impl LowRankFactor {
    /// Whether the factor is stored as IEEE half.
    pub fn is_half(&self) -> bool {
        self.half
    }

    /// Byte offset in the adapter's storage.
    pub fn offset(&self) -> usize {
        self.bytes.offset()
    }

    /// The half values; `None` for a float32 factor.
    pub fn half(&self) -> Option<DeviceSlice<'_, F16>> {
        if self.half { self.bytes.view().cast() } else { None }
    }

    /// The float32 values; `None` for a half factor.
    pub fn single(&self) -> Option<DeviceSlice<'_, f32>> {
        if self.half { None } else { self.bytes.view().cast() }
    }
}

/// A pair's factors (`DeviceLoraFactor`): `a` as [rank][inputs], `b` as
/// [outputs][rank], each once per expert of an expert stack; an embedding's
/// `a` is [inputs][rank], a row per token.
#[derive(Clone)]
pub struct DeviceLoraFactor {
    pub a: LowRankFactor,
    pub b: LowRankFactor,
    pub site: u32,
    pub inputs: u32,
    pub outputs: u32,
    pub rank: u32,
    /// Experts of an expert stack's factors, else 1 (the site's `experts`,
    /// which the launchers' extents need beside upstream's fields).
    pub experts: u32,
}

/// One layer's uploaded steering direction at one residual-write site
/// (`DeviceSteer`).
#[derive(Clone)]
pub struct DeviceSteer {
    direction: DeviceTensor<u8>,
    pub site: u32,
    pub width: u32,
    pub ablate: bool,
}

impl DeviceSteer {
    /// The direction's `width` values.
    pub fn direction(&self) -> Option<DeviceSlice<'_, f32>> {
        self.direction.view().cast()
    }
}

/// A layer's residual-write sites (`SteeringLayerSites`): ablation projects
/// every write, addition lands once on the layer's output write.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SteeringLayerSites {
    pub writes: Vec<u32>,
    pub output: u32,
}

/// A registered adapter's device memory (`DeviceLoraAdapter`): a LoRA
/// adapter's pairs or a steering vector's directions in one frozen
/// allocation.
pub struct DeviceLoraAdapter {
    model: Arc<()>,
    fingerprint: String,
    storage: DeviceTensor<u8>,
    bytes: usize,
    pairs: Vec<DeviceLoraFactor>,
    steers: Vec<DeviceSteer>,
    numerics: LoraNumerics,
}

impl DeviceLoraAdapter {
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// The bytes the factors or directions take, padding included.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The allocation every factor and direction lies in.
    pub fn storage(&self) -> &DeviceTensor<u8> {
        &self.storage
    }

    /// The pairs in the adapter's order; empty for a steering vector.
    pub fn pairs(&self) -> &[DeviceLoraFactor] {
        &self.pairs
    }

    /// A steering vector's directions; empty for a LoRA adapter.
    pub fn steers(&self) -> &[DeviceSteer] {
        &self.steers
    }
}

impl TextLoraHandle for DeviceLoraAdapter {
    fn numerics(&self) -> LoraNumerics {
        self.numerics
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Whether a factor's values can be stored as IEEE half (`FitsHalf`). F16
/// files stay exact. Overflow is refused, and rounding to zero is allowed
/// only for values at most 2^-11 times the tensor's peak magnitude (the half
/// rounding error bound at the peak). Magnitudes compare as bits, so no
/// floating-point mode can hide a nonzero factor.
fn fits_half(factor: &[f32]) -> bool {
    let (mut peak, mut flushed) = (0u32, 0u32);
    for &value in factor {
        let magnitude = value.to_bits() & 0x7FFF_FFFF;
        let half = F16::from_f32(value).0 & 0x7FFF;
        if half >= 0x7C00 {
            return false;
        }
        peak = peak.max(magnitude);
        if half == 0 {
            flushed = flushed.max(magnitude);
        }
    }
    // Subtract 11 from the exponent only for a normal result. Below that
    // range the peak itself would round to zero.
    flushed == 0 || ((peak >> 23) > 11 && flushed <= peak - (11 << 23))
}

/// Where one factor tensor lies in the adapter's storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Placement {
    offset: usize,
    half: bool,
}

/// The placements of `factors` in order, each half or float32
/// ([`fits_half`]) and 16-byte aligned, and the bytes they span; the index
/// of the first factor that does not fit the address space as the error.
fn place<'a>(
    factors: impl IntoIterator<Item = &'a [f32]>,
) -> std::result::Result<(Vec<Placement>, usize), usize> {
    let mut placements = Vec::new();
    let mut bytes = 0usize;
    for (index, factor) in factors.into_iter().enumerate() {
        let half = fits_half(factor);
        let width = if half { size_of::<u16>() } else { size_of::<f32>() };
        let span = bytes
            .checked_next_multiple_of(16)
            .and_then(|start| Some((start, start.checked_add(factor.len().checked_mul(width)?)?)));
        let Some((start, end)) = span else { return Err(index) };
        placements.push(Placement { offset: start, half });
        bytes = end;
    }
    Ok((placements, bytes))
}

/// Converts a factor's values to IEEE half in place, two to each leading
/// float's bits (the lower address first): the first `len / 2` floats then
/// hold the halves' bytes, and the odd last half, if any, is returned. Each
/// pair is read before its float is written, at or before the pair.
fn pack_halves(values: &mut [f32]) -> Option<F16> {
    let pairs = values.len() / 2;
    for j in 0..pairs {
        let low = F16::from_f32(values[2 * j]).0;
        let high = F16::from_f32(values[2 * j + 1]).0;
        values[j] = f32::from_bits(u32::from(low) | (u32::from(high) << 16));
    }
    (values.len() % 2 == 1).then(|| F16::from_f32(values[values.len() - 1]))
}

/// Adapter storage must fit free device memory and, on an integrated GPU, the
/// host snapshot ceiling that bounds what the shared memory pool takes
/// (`FitsDeviceUpload`). On Linux the admission memory is HIP's free memory
/// less what sessions were promised.
fn fits_device_upload(bytes: usize) -> Result<bool> {
    let Ok((free, _)) = gufo_hip::device_memory() else { return Ok(false) };
    let integrated = gufo_hip::device_properties(0)
        .map_err(|error| Error::runtime(error.to_string()))?
        .integrated;
    Ok(bytes <= free && (!integrated || bytes <= host_snapshot_ceiling_bytes()))
}

fn hip_error(path: &str) -> impl Fn(HipError) -> Error + '_ {
    move |error| Error::runtime(format!("{path}: {error}"))
}

/// `len` bytes of `storage` from `offset`.
fn part(storage: &DeviceTensor<u8>, offset: usize, len: usize) -> Result<DeviceTensor<u8>> {
    storage
        .tail(offset)
        .and_then(|tail| tail.head(len))
        .ok_or_else(|| Error::logic("adapter storage is smaller than its placements"))
}

/// Reads the adapter at `path` against `sites` and uploads its factors
/// (`RegisterDeviceLora`). Each site's dimensions must fit 32 bits and, but
/// for embeddings, its inputs come in fours.
pub fn register_device_lora(
    model: &DeviceLoraModel,
    stream: &Stream,
    path: &str,
    architecture: &str,
    sites: &[TextSite],
    unsupported_metadata: &[&str],
) -> Result<TextLoraRegistration> {
    for site in sites {
        if u32::try_from(site.inputs).is_err()
            || u32::try_from(site.outputs).is_err()
            || u32::try_from(site.experts).is_err()
            || (site.layout != TextLayout::Embedding && site.inputs % 4 != 0)
        {
            return Err(Error::invalid(format!(
                "{path}: {}: unsupported HIP factor dimensions",
                site.name
            )));
        }
    }
    let parsed = read_text_adapter(
        Path::new(path),
        architecture,
        sites,
        host_snapshot_ceiling_bytes(),
        unsupported_metadata,
    )
    .map_err(Error::invalid)?;
    upload_device_lora(model, stream, path, sites, parsed)
}

/// The second half of [`register_device_lora`], for an adapter already read
/// against sites that passed its dimension checks: the admission check and
/// the upload (`UploadDeviceLora`). Beyond bookkeeping it allocates no host
/// memory: half tensors are converted in place in `parsed`, which is
/// consumed.
pub fn upload_device_lora(
    model: &DeviceLoraModel,
    stream: &Stream,
    path: &str,
    sites: &[TextSite],
    mut parsed: TextAdapter,
) -> Result<TextLoraRegistration> {
    let site_of = |declaration: usize| {
        sites
            .get(declaration)
            .ok_or_else(|| Error::invalid(format!("{path}: a pair names an undeclared site")))
    };
    let (placements, bytes) =
        place(parsed.pairs.iter().flat_map(|pair| [pair.a.as_slice(), pair.b.as_slice()]))
            .map_err(|index| match site_of(parsed.pairs[index / 2].declaration) {
                Ok(site) => Error::invalid(format!("{path}: {}: upload too large", site.name)),
                Err(error) => error,
            })?;
    if !fits_device_upload(bytes)? {
        return Err(Error::runtime(format!(
            "{path}: insufficient memory to upload adapter factors"
        )));
    }
    let mut buffer = stream.alloc_persistent::<u8>(bytes).map_err(hip_error(path))?;
    // Uploads come from the parsed values, with no host buffer.
    let mut next = placements.iter();
    for pair in &mut parsed.pairs {
        for factor in [&mut pair.a, &mut pair.b] {
            let Some(&Placement { offset, half }) = next.next() else {
                return Err(Error::logic("a factor without a placement"));
            };
            upload_factor(stream, &mut buffer, offset, half, factor, path)?;
        }
    }
    let storage = buffer.freeze(stream).map_err(hip_error(path))?;
    let mut pairs = Vec::with_capacity(parsed.pairs.len());
    let mut numerics = LoraNumerics::Factors;
    let mut ranks = Vec::with_capacity(parsed.pairs.len());
    for (pair, [a, b]) in parsed.pairs.iter().zip(placements.as_chunks::<2>().0) {
        let site = site_of(pair.declaration)?;
        let stored = |placement: &Placement, count: usize| -> Result<LowRankFactor> {
            let width = if placement.half { size_of::<u16>() } else { size_of::<f32>() };
            Ok(LowRankFactor {
                bytes: part(&storage, placement.offset, count * width)?,
                half: placement.half,
            })
        };
        let dimension = |value: u64| {
            u32::try_from(value).map_err(|_| {
                Error::invalid(format!("{path}: {}: unsupported HIP factor dimensions", site.name))
            })
        };
        let stored_pair = DeviceLoraFactor {
            a: stored(a, pair.a.len())?,
            b: stored(b, pair.b.len())?,
            site: site.id,
            inputs: dimension(site.inputs)?,
            outputs: dimension(site.outputs)?,
            rank: pair.rank,
            experts: if site.layout == TextLayout::ExpertStack {
                dimension(site.experts)?
            } else {
                1
            },
        };
        if stored_pair.a.half
            && stored_pair.b.half
            && kernels::tile_shape(stored_pair.inputs, pair.rank)
        {
            match site.layout {
                TextLayout::ExpertStack => numerics = LoraNumerics::IndexedTile,
                TextLayout::Dense => numerics = numerics.max(LoraNumerics::DenseTile),
                TextLayout::Embedding => {}
            }
        }
        pairs.push(stored_pair);
        ranks.push(pair.rank);
    }
    let device = DeviceLoraAdapter {
        model: Arc::clone(&model.id),
        fingerprint: parsed.fingerprint.clone(),
        storage,
        bytes,
        pairs,
        steers: Vec::new(),
        numerics,
    };
    Ok(TextLoraRegistration {
        handle: Arc::new(device),
        fingerprint: parsed.fingerprint,
        task_name: parsed.task_name,
        prompt_prefix: parsed.prompt_prefix,
        alpha: parsed.alpha,
        ranks,
        kind: TextAdapterKind::Lora,
        warnings: Vec::new(),
    })
}

/// Copies one factor to `offset` of `buffer`: float32 values as they are,
/// half values converted in place into the front of `values`.
fn upload_factor(
    stream: &Stream,
    buffer: &mut DeviceBuffer<u8>,
    offset: usize,
    half: bool,
    values: &mut [f32],
    path: &str,
) -> Result<()> {
    let misplaced = || Error::logic("adapter factor placement is not aligned");
    let words = if half { values.len() / 2 } else { values.len() };
    let tail = if half { pack_halves(values) } else { None };
    if words != 0 {
        let end = offset + words * size_of::<f32>();
        let view = buffer.slice_mut(offset..end).cast::<f32>().ok_or_else(misplaced)?;
        stream.upload(&values[..words], view).map_err(hip_error(path))?;
    }
    if let Some(last) = tail {
        let at = offset + words * size_of::<f32>();
        let view =
            buffer.slice_mut(at..at + size_of::<u16>()).cast::<F16>().ok_or_else(misplaced)?;
        stream.upload(&[last], view).map_err(hip_error(path))?;
    }
    Ok(())
}

/// Reads a control-vector GGUF and uploads its FP32 directions
/// (`RegisterDeviceSteering`). `layers` holds each layer's sites in the
/// executor's steering-site numbering.
pub fn register_device_steering(
    model: &DeviceLoraModel,
    stream: &Stream,
    path: &str,
    architecture: &str,
    hidden: u64,
    layers: &[SteeringLayerSites],
    kind: TextAdapterKind,
) -> Result<TextLoraRegistration> {
    if kind == TextAdapterKind::Lora {
        return Err(Error::invalid(format!("{path}: not a steering vector kind")));
    }
    let unsupported = || Error::invalid(format!("{path}: unsupported steering dimensions"));
    let width = u32::try_from(hidden).map_err(|_| unsupported())?;
    let layer_count = u32::try_from(layers.len()).map_err(|_| unsupported())?;
    let ablate = kind == TextAdapterKind::SteeringAblation;
    let parsed = read_steering_vector(
        Path::new(path),
        architecture,
        hidden,
        layer_count,
        if ablate { SteeringMode::Ablation } else { SteeringMode::Addition },
        host_snapshot_ceiling_bytes(),
    )
    .map_err(Error::invalid)?;
    let row_bytes = (width as usize).checked_mul(size_of::<f32>()).ok_or_else(unsupported)?;
    let bytes = parsed.layers.len().checked_mul(row_bytes).ok_or_else(unsupported)?;
    if !fits_device_upload(bytes)? {
        return Err(Error::runtime(format!(
            "{path}: insufficient memory to upload steering vectors"
        )));
    }
    let mut buffer = stream.alloc_persistent::<u8>(bytes).map_err(hip_error(path))?;
    for (index, direction) in parsed.layers.iter().enumerate() {
        if direction.values.len() != width as usize {
            return Err(unsupported());
        }
        let at = index * row_bytes;
        let view = buffer
            .slice_mut(at..at + row_bytes)
            .cast::<f32>()
            .ok_or_else(|| Error::logic("steering direction is not aligned"))?;
        stream.upload(&direction.values, view).map_err(hip_error(path))?;
    }
    let storage = buffer.freeze(stream).map_err(hip_error(path))?;
    let mut steers = Vec::new();
    for (index, direction) in parsed.layers.iter().enumerate() {
        let sites = layers.get(direction.layer as usize).ok_or_else(unsupported)?;
        let direction = part(&storage, index * row_bytes, row_bytes)?;
        if ablate {
            for &site in &sites.writes {
                steers.push(DeviceSteer { direction: direction.clone(), site, width, ablate });
            }
        } else {
            steers.push(DeviceSteer { direction, site: sites.output, width, ablate });
        }
    }
    let device = DeviceLoraAdapter {
        model: Arc::clone(&model.id),
        fingerprint: parsed.fingerprint.clone(),
        storage,
        bytes,
        pairs: Vec::new(),
        steers,
        numerics: LoraNumerics::Factors,
    };
    Ok(TextLoraRegistration {
        handle: Arc::new(device),
        fingerprint: parsed.fingerprint,
        task_name: String::new(),
        prompt_prefix: String::new(),
        alpha: 0.0,
        ranks: Vec::new(),
        kind,
        warnings: parsed.warnings,
    })
}

/// One runner's resident adapter factors (`ResidentLoraFactors`).
#[derive(Default)]
pub struct ResidentLoraFactors {
    registering: Mutex<()>,
    factors: Mutex<Vec<Weak<dyn TextLoraHandle>>>,
}

impl ResidentLoraFactors {
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs one registration at a time, so each upload's memory check sees
    /// the factors uploaded before it (`Track`).
    pub fn track(
        &self,
        register: impl FnOnce() -> Result<TextLoraRegistration>,
    ) -> Result<TextLoraRegistration> {
        let _registering = self.registering.lock().unwrap_or_else(PoisonError::into_inner);
        let registration = register()?;
        let mut factors = self.factors.lock().unwrap_or_else(PoisonError::into_inner);
        factors.retain(|factor| factor.strong_count() > 0);
        factors.push(Arc::downgrade(&registration.handle));
        Ok(registration)
    }

    /// The device bytes of the live registrations (`Bytes`).
    pub fn bytes(&self) -> usize {
        let factors = self.factors.lock().unwrap_or_else(PoisonError::into_inner);
        factors
            .iter()
            .filter_map(Weak::upgrade)
            .map(|handle| {
                handle.as_any().downcast_ref::<DeviceLoraAdapter>().map_or(0, |a| a.bytes)
            })
            .sum()
    }
}

/// One steering term as a fused kernel takes it (`SteeringTerm`): a
/// direction of the row's width, its coefficient and its mode.
#[derive(Clone, Copy)]
pub struct SteeringTerm<'a> {
    pub v: DeviceSlice<'a, f32>,
    pub coefficient: f32,
    pub ablate: bool,
}

/// `count` rows `stride` elements apart (`SteeringRows` without routed
/// experts); each term steers the first `width` elements of a row, its
/// direction's width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SteeringRows {
    pub count: u32,
    pub stride: usize,
}

/// The routes of a pair-order expert update with expert runs
/// (`LowRankRoutes` with `LowRankRuns` and slots, as qwen4exp passes them):
/// each pair's expert (negative: an inactive slot) and optional weight, and
/// run e over entries [offsets[e], offsets[e + 1]) of `slots`, which name
/// their pairs (-1 pads each run to 16). The lengths of `experts` and
/// `slots` size the launch's buffers: capacities are fine.
#[derive(Clone, Copy)]
pub struct PairRuns<'a> {
    pub experts: IndexSlice<'a>,
    pub weights: Option<DeviceSlice<'a, f32>>,
    pub regime: LowRankRegime,
    pub offsets: IndexSlice<'a>,
    pub slots: IndexSlice<'a>,
}

/// An Inkling 2 MoE route (`moe_route` of its crate) for the pairs of one
/// prefill pass: the router's IDs of the `pairs` (token, slot) pairs and the
/// route words derived from exactly them with `tile`, whose buffer's bound
/// is `route_bound`.
#[derive(Clone, Copy)]
pub struct MoeRoute<'a> {
    pub experts: IndexSlice<'a>,
    pub route: IndexSlice<'a>,
    pub tile: u32,
    pub route_bound: usize,
}

/// One selected pair at a site (`DeviceLoraPlan::Update`).
#[derive(Clone)]
struct Update {
    factor: DeviceLoraFactor,
    multiplier: f32,
}

/// One selected steering term at a site (`DeviceLoraPlan::SteerUpdate`).
#[derive(Clone)]
struct SteerUpdate {
    direction: DeviceTensor<u8>,
    width: u32,
    coefficient: f32,
    ablate: bool,
}

impl SteerUpdate {
    fn term(&self) -> Option<SteeringTerm<'_>> {
        Some(SteeringTerm {
            v: self.direction.view().cast()?,
            coefficient: self.coefficient,
            ablate: self.ablate,
        })
    }
}

fn unaligned_direction() -> LaunchError {
    LaunchError::InvalidArgument { param: "v", reason: "steering direction is not aligned" }
}

/// A selection's updates at each site of one executor (`DeviceLoraPlan`).
pub struct DeviceLoraPlan {
    selection: Arc<TextLoraSelection>,
    identity: Vec<u8>,
    /// Updates at each physical site, in registration order.
    sites: Vec<Vec<Update>>,
    /// Steering terms at each steering site, in registration order; empty
    /// when the selection holds no steering vector.
    steers: Vec<Vec<SteerUpdate>>,
}

/// SHA-256 of the snapshot tag, then per term its adapter's fingerprint,
/// canonical scale and multipliers as native float bytes (`Install`).
/// Compatible plans compare coefficients numerically, so -0.0 hashes as 0.0.
fn plan_identity<'a>(
    tag: &str,
    terms: impl IntoIterator<Item = (&'a str, f32, &'a [f32])>,
) -> Vec<u8> {
    let canonical = |value: f32| if value == 0.0 { 0.0f32 } else { value }.to_ne_bytes();
    let mut hash = Sha256::new();
    hash.update(tag.as_bytes());
    for (fingerprint, scale, multipliers) in terms {
        hash.update(fingerprint.as_bytes());
        hash.update(canonical(scale));
        for &multiplier in multipliers {
            hash.update(canonical(multiplier));
        }
    }
    hash.finalize().to_vec()
}

/// FNV-1a over every steered site's terms: the site, the direction's device
/// address, its width, the coefficient and the mode, as native bytes
/// (`SteeringGraphIdentity`). The offset basis is upstream's, a digit short
/// of FNV's.
fn steering_identity(terms: impl IntoIterator<Item = (usize, usize, u32, f32, bool)>) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    let mut mix = |bytes: &[u8]| {
        for &byte in bytes {
            h ^= u64::from(byte);
            h = h.wrapping_mul(1_099_511_628_211);
        }
    };
    for (site, address, width, coefficient, ablate) in terms {
        mix(&site.to_ne_bytes());
        mix(&address.to_ne_bytes());
        mix(&width.to_ne_bytes());
        mix(&coefficient.to_ne_bytes());
        mix(&u32::from(ablate).to_ne_bytes());
    }
    h
}

fn rows_u32(rows: usize) -> Result<u32, LaunchError> {
    u32::try_from(rows).map_err(|_| LaunchError::ExtentOverflow { param: "rows" })
}

impl DeviceLoraPlan {
    /// Installs `selection` in `current` (`Install` without the retired
    /// plan, see the module documentation): `Ok(true)` when the plan
    /// changed. `None` or an empty selection installs stock; a selection
    /// compatible with the current plan keeps it. On error `current` is
    /// unchanged.
    pub fn install(
        current: &mut Option<DeviceLoraPlan>,
        model: &DeviceLoraModel,
        site_count: usize,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> Result<bool> {
        let same = match (&*current, &selection) {
            (None, None) => true,
            (Some(plan), Some(selection)) => Arc::ptr_eq(&plan.selection, selection),
            _ => false,
        };
        if same {
            return Ok(false);
        }
        let next = match selection {
            Some(selection) if !selection.is_empty() => {
                Some(Self::build(model, site_count, selection)?)
            }
            _ => None,
        };
        if Self::compatible(current.as_ref(), next.as_ref()) {
            return Ok(false);
        }
        *current = next;
        Ok(true)
    }

    fn build(
        model: &DeviceLoraModel,
        site_count: usize,
        selection: Arc<TextLoraSelection>,
    ) -> Result<Self> {
        let incompatible =
            || Error::invalid("LoRA selection is incompatible with the model executor");
        let mut sites: Vec<Vec<Update>> = vec![Vec::new(); site_count];
        let mut steers: Vec<Vec<SteerUpdate>> = Vec::new();
        let mut adapters = Vec::with_capacity(selection.len());
        for term in selection.iter() {
            let adapter = term
                .handle
                .as_any()
                .downcast_ref::<DeviceLoraAdapter>()
                .filter(|adapter| {
                    Arc::ptr_eq(&adapter.model, &model.id)
                        && term.multipliers.len() == adapter.pairs.len()
                })
                .ok_or_else(incompatible)?;
            for (pair, &multiplier) in adapter.pairs.iter().zip(&term.multipliers) {
                sites
                    .get_mut(pair.site as usize)
                    .ok_or_else(incompatible)?
                    .push(Update { factor: pair.clone(), multiplier });
            }
            for steer in &adapter.steers {
                let site = steer.site as usize;
                if steers.len() <= site {
                    steers.resize_with(site + 1, Vec::new);
                }
                steers[site].push(SteerUpdate {
                    direction: steer.direction.clone(),
                    width: steer.width,
                    coefficient: term.scale,
                    ablate: steer.ablate,
                });
            }
            adapters.push(adapter);
        }
        let identity = plan_identity(
            plan_tags(&selection).snapshot,
            selection.iter().zip(&adapters).map(|(term, adapter)| {
                (adapter.fingerprint.as_str(), term.scale, term.multipliers.as_slice())
            }),
        );
        Ok(Self { selection, identity, sites, steers })
    }

    /// Whether two plans run the same arithmetic (`Compatible`): both stock,
    /// or the same adapters of the same model, by handle or fingerprint, with
    /// equal coefficients in the same order.
    pub fn compatible(first: Option<&Self>, second: Option<&Self>) -> bool {
        let (Some(first), Some(second)) = (first, second) else {
            return first.is_none() && second.is_none();
        };
        if Arc::ptr_eq(&first.selection, &second.selection) {
            return true;
        }
        first.selection.len() == second.selection.len()
            && first.selection.iter().zip(second.selection.iter()).all(|(a, b)| {
                let same = Arc::ptr_eq(&a.handle, &b.handle)
                    || match (
                        a.handle.as_any().downcast_ref::<DeviceLoraAdapter>(),
                        b.handle.as_any().downcast_ref::<DeviceLoraAdapter>(),
                    ) {
                        (Some(x), Some(y)) => {
                            Arc::ptr_eq(&x.model, &y.model) && x.fingerprint == y.fingerprint
                        }
                        _ => false,
                    };
                same && a.scale == b.scale && a.multipliers == b.multipliers
            })
    }

    /// SHA-256 of the adapters and coefficients, equal for compatible
    /// selections.
    pub fn identity(&self) -> &[u8] {
        &self.identity
    }

    pub fn selection(&self) -> &Arc<TextLoraSelection> {
        &self.selection
    }

    /// Whether any pair updates `site`.
    pub fn has_updates(&self, site: usize) -> bool {
        self.sites.get(site).is_some_and(|updates| !updates.is_empty())
    }

    /// Adds the site's updates to `rows` rows of `y`, `pitch` floats apart
    /// (the site's outputs when `None`), from FP32 rows of `x` (`Add`).
    /// Small-row work above rank 4 takes `scratch` (rows * rank floats).
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, f32>,
        mut y: DeviceSliceMut<'_, f32>,
        rows: usize,
        regime: LowRankRegime,
        mut scratch: Option<DeviceSliceMut<'_, f32>>,
        pitch: Option<u32>,
    ) -> Result<(), LaunchError> {
        let rows = rows_u32(rows)?;
        for update in self.updates(site)? {
            if rows == 0 {
                break;
            }
            let f = &update.factor;
            kernels::low_rank_add(
                stream,
                x,
                f.a.half(),
                f.a.single(),
                f.b.half(),
                f.b.single(),
                update.multiplier,
                y.reborrow(),
                rows,
                f.inputs,
                f.outputs,
                f.rank,
                regime == LowRankRegime::Matrix,
                Self::scratch(&mut scratch, regime, f.rank),
                // The tile's block size by width, as `DeviceLoraPlan::Add`.
                0,
                pitch.unwrap_or(f.outputs),
            )?;
        }
        Ok(())
    }

    /// [`DeviceLoraPlan::add`] from IEEE half rows of `x` (`AddFp16`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_fp16(
        &self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, F16>,
        mut y: DeviceSliceMut<'_, f32>,
        rows: usize,
        regime: LowRankRegime,
        mut scratch: Option<DeviceSliceMut<'_, f32>>,
        pitch: Option<u32>,
    ) -> Result<(), LaunchError> {
        let rows = rows_u32(rows)?;
        for update in self.updates(site)? {
            if rows == 0 {
                break;
            }
            let f = &update.factor;
            kernels::low_rank_add_fp16(
                stream,
                x,
                f.a.half(),
                f.a.single(),
                f.b.half(),
                f.b.single(),
                update.multiplier,
                y.reborrow(),
                rows,
                f.inputs,
                f.outputs,
                f.rank,
                regime == LowRankRegime::Matrix,
                Self::scratch(&mut scratch, regime, f.rank),
                // The tile's block size by width, as `DeviceLoraPlan::Add`.
                0,
                pitch.unwrap_or(f.outputs),
            )?;
        }
        Ok(())
    }

    /// Adds the site's expert updates to `rows` F32 rows of `y` from the same
    /// rows of `x` (`AddIndexed` with routes `{experts, weights, nullptr}`):
    /// row r takes the factors of expert `experts[r]`, times `weights[r]`
    /// when given, and keeps its values for a negative expert.
    #[allow(clippy::too_many_arguments)]
    pub fn add_indexed(
        &self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, f32>,
        mut y: DeviceSliceMut<'_, f32>,
        rows: usize,
        experts: IndexSlice<'_>,
        weights: Option<DeviceSlice<'_, f32>>,
    ) -> Result<(), LaunchError> {
        let rows = rows_u32(rows)?;
        for update in self.updates(site)? {
            if rows == 0 {
                break;
            }
            let f = &update.factor;
            kernels::indexed_low_rank_add(
                stream,
                x,
                f.a.half(),
                f.a.single(),
                f.b.half(),
                f.b.single(),
                update.multiplier,
                y.reborrow(),
                rows,
                f.inputs,
                f.outputs,
                f.rank,
                experts,
                weights,
                f.experts,
            )?;
        }
        Ok(())
    }

    /// [`DeviceLoraPlan::add_indexed`] on IEEE half rows in pair order, with
    /// expert runs (`AddIndexedFp16` with slots): matrix work may take the
    /// F16 tile per run (Gufo #1964); each output rounds back to half once
    /// per term.
    pub fn add_indexed_fp16(
        &self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, F16>,
        mut y: DeviceSliceMut<'_, F16>,
        rows: usize,
        runs: &PairRuns<'_>,
    ) -> Result<(), LaunchError> {
        let rows = rows_u32(rows)?;
        let pairs = rows_u32(runs.experts.len())?;
        let slot_rows = rows_u32(runs.slots.len())?;
        for update in self.updates(site)? {
            if rows == 0 {
                break;
            }
            let f = &update.factor;
            kernels::indexed_low_rank_add_fp16(
                stream,
                x,
                f.a.half(),
                f.a.single(),
                f.b.half(),
                f.b.single(),
                update.multiplier,
                y.reborrow(),
                rows,
                f.inputs,
                f.outputs,
                f.rank,
                runs.experts,
                runs.weights,
                runs.regime == LowRankRegime::Matrix,
                runs.offsets,
                runs.slots,
                f.experts,
                pairs,
                slot_rows,
            )?;
        }
        Ok(())
    }

    /// The site's expert updates over an Inkling 2 MoE route
    /// (`AddIndexedFp16` with routes `{ids, nullptr, ws.pair, regime,
    /// {ws.goff, experts, nullptr}}`): `x` holds the pairs' half rows in the
    /// route's sorted order, `y` the unweighted half pair rows.
    #[allow(clippy::too_many_arguments)]
    pub fn add_indexed_fp16_route(
        &self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, F16>,
        mut y: DeviceSliceMut<'_, F16>,
        pairs: usize,
        route: &MoeRoute<'_>,
        regime: LowRankRegime,
    ) -> Result<(), LaunchError> {
        let pairs = rows_u32(pairs)?;
        for update in self.updates(site)? {
            if pairs == 0 {
                break;
            }
            let f = &update.factor;
            kernels::indexed_low_rank_add_fp16_route(
                stream,
                x,
                f.a.half(),
                f.a.single(),
                f.b.half(),
                f.b.single(),
                update.multiplier,
                y.reborrow(),
                pairs,
                f.inputs,
                f.outputs,
                f.rank,
                route.experts,
                regime == LowRankRegime::Matrix,
                route.route,
                route.tile,
                f.experts,
                route.route_bound,
            )?;
        }
        Ok(())
    }

    /// Adds the site's embedding updates to `rows` unnormalized embedding
    /// rows of `y`, row r from token `ids[r]` (`AddEmbedding`).
    pub fn add_embedding(
        &self,
        stream: &Stream,
        site: usize,
        ids: IndexSlice<'_>,
        mut y: DeviceSliceMut<'_, f32>,
        rows: usize,
    ) -> Result<(), LaunchError> {
        let rows = rows_u32(rows)?;
        for update in self.updates(site)? {
            if rows == 0 {
                break;
            }
            let f = &update.factor;
            kernels::embedding_low_rank_add(
                stream,
                ids,
                f.a.half(),
                f.a.single(),
                f.b.half(),
                f.b.single(),
                update.multiplier,
                y.reborrow(),
                rows,
                f.outputs,
                f.rank,
                f.inputs as usize,
            )?;
        }
        Ok(())
    }

    fn updates(&self, site: usize) -> Result<&[Update], LaunchError> {
        self.sites
            .get(site)
            .map(Vec::as_slice)
            .ok_or(LaunchError::InvalidArgument { param: "site", reason: "no such LoRA site" })
    }

    /// The scratch a launch reads: small rows above rank 4 only, so matrix
    /// work of any row count needs none.
    fn scratch<'s>(
        scratch: &'s mut Option<DeviceSliceMut<'_, f32>>,
        regime: LowRankRegime,
        rank: u32,
    ) -> Option<DeviceSliceMut<'s, f32>> {
        if regime == LowRankRegime::SmallRows && rank > kernels::LOW_RANK_CHUNK {
            scratch.as_mut().map(DeviceSliceMut::reborrow)
        } else {
            None
        }
    }

    /// Whether the selection steers any residual write (`Steering`). An
    /// executor then keeps every steered write materialized in its F32 (or
    /// FP16 row) buffer.
    pub fn steering(&self) -> bool {
        !self.steers.is_empty()
    }

    /// Whether the selection steers the writes of `site` (`Steers`).
    pub fn steers(&self, site: usize) -> bool {
        self.steers.get(site).is_some_and(|terms| !terms.is_empty())
    }

    /// Whether the selection only steers, with no LoRA update at any site
    /// (`SteeringOnly`). Such a plan runs the stock route with steering fused
    /// into the kernels that consume each write, and its decode steps can be
    /// captured.
    pub fn steering_only(&self) -> bool {
        self.steering() && self.sites.iter().all(Vec::is_empty)
    }

    /// Whether every steered site holds a single term (`OneSteerPerSite`,
    /// see [`DeviceLoraPlan::sole_steer`]).
    pub fn one_steer_per_site(&self) -> bool {
        self.steers.iter().all(|terms| terms.len() <= 1)
    }

    /// Applies the site's steering terms in place to `rows` rows of `y`
    /// (`Steer`).
    pub fn steer(
        &self,
        stream: &Stream,
        site: usize,
        mut y: DeviceSliceMut<'_, f32>,
        rows: SteeringRows,
    ) -> Result<(), LaunchError> {
        if !self.steers(site) || rows.count == 0 {
            return Ok(());
        }
        for term in &self.steers[site] {
            let t = term.term().ok_or_else(unaligned_direction)?;
            kernels::steer(
                stream,
                y.reborrow(),
                t.v,
                t.coefficient,
                t.ablate,
                rows.count,
                term.width,
                rows.stride,
            )?;
        }
        Ok(())
    }

    /// [`DeviceLoraPlan::steer`] on IEEE half rows (`SteerFp16`).
    pub fn steer_fp16(
        &self,
        stream: &Stream,
        site: usize,
        mut y: DeviceSliceMut<'_, F16>,
        rows: SteeringRows,
    ) -> Result<(), LaunchError> {
        if !self.steers(site) || rows.count == 0 {
            return Ok(());
        }
        for term in &self.steers[site] {
            let t = term.term().ok_or_else(unaligned_direction)?;
            kernels::steer_fp16(
                stream,
                y.reborrow(),
                t.v,
                t.coefficient,
                t.ablate,
                rows.count,
                term.width,
                rows.stride,
            )?;
        }
        Ok(())
    }

    /// [`DeviceLoraPlan::steer`] on routed F32 rows (`Steer` with
    /// `SteeringRows::experts`): row r keeps its values when `experts[r]`
    /// is negative.
    pub fn steer_routed(
        &self,
        stream: &Stream,
        site: usize,
        mut y: DeviceSliceMut<'_, f32>,
        rows: SteeringRows,
        experts: IndexSlice<'_>,
    ) -> Result<(), LaunchError> {
        if !self.steers(site) || rows.count == 0 {
            return Ok(());
        }
        for term in &self.steers[site] {
            let t = term.term().ok_or_else(unaligned_direction)?;
            kernels::steer_routed(
                stream,
                y.reborrow(),
                t.v,
                t.coefficient,
                t.ablate,
                rows.count,
                term.width,
                rows.stride,
                experts,
                experts.bound() as usize,
            )?;
        }
        Ok(())
    }

    /// [`DeviceLoraPlan::steer_routed`] on IEEE half rows (`SteerFp16`
    /// with `SteeringRows::experts`).
    pub fn steer_routed_fp16(
        &self,
        stream: &Stream,
        site: usize,
        mut y: DeviceSliceMut<'_, F16>,
        rows: SteeringRows,
        experts: IndexSlice<'_>,
    ) -> Result<(), LaunchError> {
        if !self.steers(site) || rows.count == 0 {
            return Ok(());
        }
        for term in &self.steers[site] {
            let t = term.term().ok_or_else(unaligned_direction)?;
            kernels::steer_routed_fp16(
                stream,
                y.reborrow(),
                t.v,
                t.coefficient,
                t.ablate,
                rows.count,
                term.width,
                rows.stride,
                experts,
                experts.bound() as usize,
            )?;
        }
        Ok(())
    }

    /// The site's last steering term, for a kernel that fuses it
    /// (`FuseSteer`). The earlier terms are applied in place to `y` first, so
    /// the fused kernel sees the same input as a final steer pass would.
    /// `None` when the site is not steered.
    pub fn fuse_steer<'p>(
        &'p self,
        stream: &Stream,
        site: usize,
        mut y: DeviceSliceMut<'_, f32>,
        rows: SteeringRows,
    ) -> Result<Option<SteeringTerm<'p>>, LaunchError> {
        let Some((last, earlier)) = self.steers.get(site).and_then(|terms| terms.split_last())
        else {
            return Ok(None);
        };
        if rows.count != 0 {
            for term in earlier {
                let t = term.term().ok_or_else(unaligned_direction)?;
                kernels::steer(
                    stream,
                    y.reborrow(),
                    t.v,
                    t.coefficient,
                    t.ablate,
                    rows.count,
                    term.width,
                    rows.stride,
                )?;
            }
        }
        last.term().map(Some).ok_or_else(unaligned_direction)
    }

    /// As [`DeviceLoraPlan::fuse_steer`], for a kernel that cannot reach the
    /// write before the earlier terms: the site's term when it holds exactly
    /// one, else none (`SoleSteer`).
    pub fn sole_steer(&self, site: usize) -> Option<SteeringTerm<'_>> {
        match self.steers.get(site).map(Vec::as_slice) {
            Some([term]) => term.term(),
            _ => None,
        }
    }

    /// `hidden += steer(update)` at `site`, fused into one pass per row
    /// (`SteerResidualAdd` with the residual in place); `Ok(false)` launches
    /// nothing when the site is not steered. The site's earlier terms are
    /// applied to `update` in place first.
    pub fn steer_residual_add(
        &self,
        stream: &Stream,
        site: usize,
        hidden: DeviceSliceMut<'_, f32>,
        mut update: DeviceSliceMut<'_, f32>,
        rows: SteeringRows,
    ) -> Result<bool, LaunchError> {
        let Some(term) = self.fuse_steer(stream, site, update.reborrow(), rows)? else {
            return Ok(false);
        };
        if rows.count != 0 {
            let width = u32::try_from(term.v.len())
                .map_err(|_| LaunchError::ExtentOverflow { param: "width" })?;
            kernels::steer_residual_add(
                stream,
                update.as_const(),
                hidden,
                term.v,
                term.coefficient,
                term.ablate,
                rows.count,
                width,
                rows.stride,
            )?;
        }
        Ok(true)
    }

    /// Names the device directions, coefficients and modes a captured graph
    /// bakes into its kernel arguments (`SteeringGraphIdentity`).
    pub fn steering_graph_identity(&self) -> u64 {
        steering_identity(self.steers.iter().enumerate().flat_map(|(site, terms)| {
            terms.iter().map(move |term| {
                (site, term.direction.view().address(), term.width, term.coefficient, term.ablate)
            })
        }))
    }
}

/// The steering scale of each of `rows` rows of `term`'s width into
/// `scales`, for a kernel that applies `y + scales[r] * v` itself
/// (`LaunchSteerRowScales`): row r is the slot-order sum of its `nsum`
/// consecutive sub-rows; addition writes the coefficient. No rows launch
/// nothing.
pub fn steer_row_scales(
    stream: &Stream,
    x: DeviceSlice<'_, f32>,
    nsum: u32,
    rows: u32,
    term: &SteeringTerm<'_>,
    scales: DeviceSliceMut<'_, f32>,
) -> Result<(), LaunchError> {
    if rows == 0 {
        return Ok(());
    }
    let width = rows_u32(term.v.len())?;
    kernels::steer_row_scales(
        stream,
        x,
        nsum,
        rows,
        width,
        term.v,
        term.coefficient,
        term.ablate,
        scales,
    )
}

/// [`steer_row_scales`] for routed rows (`LaunchSteerPairScales`): token
/// t's row is the weighted slot-order sum of its `slots` IEEE half pair
/// rows, as a MoE tail forms it.
pub fn steer_pair_scales(
    stream: &Stream,
    pairs: DeviceSlice<'_, F16>,
    weights: DeviceSlice<'_, f32>,
    slots: u32,
    tokens: u32,
    term: &SteeringTerm<'_>,
    scales: DeviceSliceMut<'_, f32>,
) -> Result<(), LaunchError> {
    if tokens == 0 {
        return Ok(());
    }
    let width = rows_u32(term.v.len())?;
    kernels::steer_pair_scales(
        stream,
        pairs,
        weights,
        slots,
        tokens,
        width,
        term.v,
        term.coefficient,
        term.ablate,
        scales,
    )
}

/// Marks each of `rows` rows whose `vocab` adapted logits hold a nonfinite
/// value by setting its token to `u32::MAX` (`CheckLoraLogits`): the same
/// checked token boundary as failed sampling. No rows launch nothing.
pub fn check_lora_logits(
    stream: &Stream,
    logits: DeviceSlice<'_, f32>,
    tokens: DeviceSliceMut<'_, u32>,
    rows: usize,
    vocab: usize,
) -> Result<(), LaunchError> {
    if rows == 0 || vocab == 0 {
        return Ok(());
    }
    kernels::check_lora_logits(stream, logits, tokens, rows, vocab)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halves(values: &[f32]) -> Vec<u16> {
        values.iter().map(|&v| F16::from_f32(v).0).collect()
    }

    #[test]
    fn exact_and_negligible_values_fit_half() {
        // With a peak of 1.5 * 2^-15 the cutoff is 1.5 * 2^-26
        // (CheckFactorStorage); 2^-25 is the tie that rounds to zero.
        let peak = 1.5 * 2f32.powi(-15);
        assert!(fits_half(&[2f32.powi(-26), -peak, 0.0, 0.0]));
        assert!(fits_half(&[-1.5 * 2f32.powi(-26), peak, 0.0, 0.0]));
        assert!(!fits_half(&[-2f32.powi(-25), peak, 0.0, 0.0]));
        assert!(fits_half(&[1.0]));
        // 65536 overflows half, whatever else the tensor holds.
        assert!(!fits_half(&[65536.0, 2f32.powi(-10), 0.0, 0.0]));
        assert!(fits_half(&[1024.0]));
        assert!(!fits_half(&[2f32.powi(64)]));
        // 2^-75 rounds to zero, and so does its own peak.
        assert!(!fits_half(&[2f32.powi(-75), 0.0]));
        // The smallest half subnormal stays; a float32 subnormal rounds to
        // zero beside no larger peak, compared as bits.
        assert!(fits_half(&[2f32.powi(-24), 0.0, 0.0, 0.0]));
        assert!(!fits_half(&[f32::from_bits(1 << 19), 0.0, 0.0, 0.0]));
        assert!(fits_half(&[]));
        assert!(!fits_half(&[f32::NAN]));
    }

    #[test]
    fn factors_pack_sixteen_byte_aligned_in_order() {
        // CheckFactorPacking: 4 + 3 halves, then pair 1's A after padding;
        // 56 bytes in all.
        let factors = [vec![1.0f32; 4], vec![1.0; 3], vec![1.0; 4], vec![1.0; 4]];
        let (placements, bytes) = place(factors.iter().map(Vec::as_slice)).unwrap();
        let offsets: Vec<_> = placements.iter().map(|p| (p.offset, p.half)).collect();
        assert_eq!(offsets, [(0, true), (16, true), (32, true), (48, true)]);
        assert_eq!(bytes, 56);
        let mixed = [vec![65536.0f32; 3], vec![0.5; 5]];
        let (placements, bytes) = place(mixed.iter().map(Vec::as_slice)).unwrap();
        assert_eq!(
            placements,
            [Placement { offset: 0, half: false }, Placement { offset: 16, half: true }]
        );
        assert_eq!(bytes, 26);
    }

    #[test]
    fn halves_pack_in_place_with_the_lower_address_first() {
        let source = [1.0f32, -2.0, 0.1, 65504.0, 2f32.powi(-24)];
        let mut values = source;
        let tail = pack_halves(&mut values);
        let expected = halves(&source);
        assert_eq!(values[0].to_bits(), u32::from(expected[0]) | u32::from(expected[1]) << 16);
        assert_eq!(values[1].to_bits(), u32::from(expected[2]) | u32::from(expected[3]) << 16);
        assert_eq!(tail, Some(F16(expected[4])));
        let mut even = [0.5f32, 0.25];
        assert_eq!(pack_halves(&mut even), None);
        assert_eq!(even[0].to_bits(), 0x3400_3800);
    }

    #[test]
    fn plan_identity_hashes_the_tag_fingerprints_and_canonical_coefficients() {
        // CheckPlanIdentity's layout, by hand.
        let fingerprint = "a".repeat(64);
        let mut hash = Sha256::new();
        hash.update(b"gufo-device-lora-f16-v2");
        hash.update(fingerprint.as_bytes());
        hash.update(0.5f32.to_ne_bytes());
        hash.update(2.0f32.to_ne_bytes());
        let expected = hash.finalize().to_vec();
        let multipliers = [2.0f32];
        assert_eq!(
            plan_identity(
                "gufo-device-lora-f16-v2",
                [(fingerprint.as_str(), 0.5, &multipliers[..])]
            ),
            expected
        );
        let zero = plan_identity("", [("f", 0.0, &[0.0f32][..])]);
        assert_eq!(plan_identity("", [("f", -0.0, &[-0.0f32][..])]), zero);
        assert_ne!(plan_identity("", [("f", 1.0, &[0.0f32][..])]), zero);
    }

    #[test]
    fn steering_identity_is_fnv1a_over_native_bytes() {
        assert_eq!(steering_identity([]), 1_469_598_103_934_665_603);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&3usize.to_ne_bytes());
        bytes.extend_from_slice(&0x1000usize.to_ne_bytes());
        bytes.extend_from_slice(&5120u32.to_ne_bytes());
        bytes.extend_from_slice(&0.75f32.to_ne_bytes());
        bytes.extend_from_slice(&1u32.to_ne_bytes());
        let mut h: u64 = 1_469_598_103_934_665_603;
        for byte in bytes {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
        assert_eq!(steering_identity([(3, 0x1000, 5120, 0.75, true)]), h);
        assert_ne!(steering_identity([(3, 0x1000, 5120, 0.75, false)]), h);
    }

    #[test]
    fn the_scratch_holds_sixty_four_rows_at_the_largest_rank() {
        assert_eq!(LORA_SCRATCH_FLOATS, 64 * 512);
        assert_eq!(LORA_SCRATCH_BYTES, 128 << 10);
    }
}
