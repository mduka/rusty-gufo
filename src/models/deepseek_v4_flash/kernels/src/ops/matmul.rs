//! Dense projections: the routing of `ds4_rocm_matmul.hip.hpp` over the
//! generated launchers of `launch.toml`, hipBLAS and hipBLASLt, with the
//! state the C++ runtime kept for them: one grow-only scratch, the F16
//! mirror of a published input and the Q8_0 to F16 weight copies.
//!
//! The routes keep decode's reduction order wherever a verified row must
//! reproduce autoregressive decode (narrow batches replay decode kernels),
//! and take batched kernels, MMQ or hipBLAS(Lt) for prompt chunks.

use std::cell::{Cell, RefCell, RefMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gufo_hip::blas::{AlgoPolicy, Heuristic, Layout, MatmulShape, Op};
use gufo_hip::{DeviceBuffer, DeviceSlice, DeviceSliceMut, F16 as Half, Launch};

use crate::backend::{Backend, BatchMode, Error, Model, Result};
use crate::generated;
use crate::tensor::{Input, Output};

use super::{F16, F32, Weight, ensure, launched, product, q8_act, q8_act_mut, typed, typed_mut};

/// Rows from which a batch is a prompt chunk (`DS4_ROCM_WIDE_PREFILL_ROWS`):
/// MMQ for every shape, hipBLASLt, the profiled algorithm choice.
const WIDE_PREFILL_ROWS: u32 = 64;

/// The first MMQ dense launch of the process says so, as the C++ runtime
/// did.
static MMQ_NOTICE: AtomicBool = AtomicBool::new(false);

/// `group_offsets` as the grouped launchers read it: `group_count + 1`
/// increasing token offsets from 0 to `n_tok`, an even count of 2 to 8
/// groups.
fn groups(op: &'static str, group_offsets: &[u32], n_tok: u64) -> Result<u32> {
    let count = group_offsets.len().saturating_sub(1);
    ensure(op, (2..=8).contains(&count) && count.is_multiple_of(2))?;
    ensure(
        op,
        group_offsets[0] == 0 && u64::from(group_offsets[count]) == n_tok,
    )?;
    ensure(op, group_offsets.windows(2).all(|w| w[0] < w[1]))?;
    Ok(count as u32)
}

/// A dimension the launchers take in 32 bits.
fn dim(op: &'static str, value: u64) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error { op })
}

/// The first `rows` rows of `width` values of `x`, or an error when `x` is
/// shorter.
fn rows<'a, T: gufo_hip::DeviceCopy>(
    op: &'static str,
    x: DeviceSlice<'a, T>,
    rows: u32,
    width: u32,
) -> Result<DeviceSlice<'a, T>> {
    let len = rows as usize * width as usize;
    ensure(op, len <= x.len())?;
    Ok(x.range(0..len))
}

/// [`rows`] of an output.
fn rows_mut<'a, T: gufo_hip::DeviceCopy>(
    op: &'static str,
    x: DeviceSliceMut<'a, T>,
    rows: u32,
    width: u32,
) -> Result<DeviceSliceMut<'a, T>> {
    let len = rows as usize * width as usize;
    ensure(op, len <= x.len())?;
    Ok(x.range(0..len))
}

/// DS4's hipBLASLt choice (`hipblaslt_gemm_plan_select`): on gfx1151 the
/// profiled candidate first (4 for prompt chunks, 5 and 6 for two
/// `in_dim == 4096` projections; narrow batches keep candidate 0, the
/// heuristic's own choice, which the retained trajectory was recorded
/// against), then every candidate in ranked order; the first usable one
/// that launches is installed, so timing never decides.
struct LtPolicy {
    preferred: Option<usize>,
}

impl LtPolicy {
    fn new(gfx1151: bool, out_dim: u32, n_tok: u32, in_dim: u32) -> Self {
        let preferred = if n_tok < WIDE_PREFILL_ROWS {
            0
        } else if in_dim == 4096 && out_dim == 256 {
            6
        } else if in_dim == 4096 && out_dim == 512 {
            5
        } else {
            4
        };
        Self {
            preferred: gfx1151.then_some(preferred),
        }
    }
}

impl AlgoPolicy for LtPolicy {
    fn choose(&self, _: &[Heuristic], _: usize) -> Option<usize> {
        None
    }

    fn resolve_names(&self) -> bool {
        false
    }

    fn trial_order(&self, ranked: &[Heuristic], _: usize) -> Option<Vec<usize>> {
        let preferred = self.preferred.filter(|&index| index < ranked.len());
        Some(preferred.into_iter().chain(0..ranked.len()).collect())
    }
}

/// The shape of `out (out_dim × n_tok) = Wᵀ x` for a row-major weight of
/// `out_dim` rows `w_stride` apart and `n_tok` rows of `x`, column-major
/// for BLAS. hipBLASLt plans are keyed by the shape, the weight's leading
/// dimension included.
fn projection_shape(out_dim: u32, n_tok: u32, in_dim: u32, w_stride: u32) -> MatmulShape {
    let (out_dim, n_tok, in_dim) = (out_dim as usize, n_tok as usize, in_dim as usize);
    MatmulShape {
        trans_a: Some(Op::T),
        trans_b: Some(Op::N),
        a: Layout::new(in_dim, out_dim, w_stride as usize),
        b: Layout::new(in_dim, n_tok, in_dim),
        c: Layout::new(out_dim, n_tok, out_dim),
        batch: None,
    }
}

/// A Q8_0 weight that the hipBLAS prefill routes read as an F16 copy
/// (`ds4_gpu_q8_f16_weight`): `out_dim` rows of `in_dim` values, or with
/// `transposed` the `out_dim`-major layout of attention output B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F16WeightCopy {
    pub offset: u64,
    pub in_dim: u64,
    pub out_dim: u64,
    pub transposed: bool,
}

/// Where a registered copy stands.
enum F16CopyState {
    /// Registered; the next lookup builds it.
    Pending,
    /// Built, in device memory or coarse-grain managed memory.
    Built(DeviceBuffer<Half>),
    /// Its build pass failed (or the tests disabled the copies): the Q8
    /// kernels serve its weight.
    Unavailable,
}

/// One registered copy, keyed by its model, offset and layout.
struct F16Copy {
    model: Model,
    offset: u64,
    transposed: bool,
    in_dim: u64,
    out_dim: u64,
    q8_bytes: u64,
    state: F16CopyState,
}

/// F16 copies of the Q8_0 weights that the hipBLAS prefill routes read
/// (`g_q8_f16_copies`). The engine registers the whole set when it loads a
/// model; the first lookup builds every registered copy in one pass, which
/// lets sessions created after load claim device memory first. Lookups
/// never allocate, so memory cannot run out partway through a prompt and
/// push later layers onto the Q8 kernels, whose arithmetic differs. A
/// failed pass keeps none of its copies. Entries never move, so an index a
/// lookup returned stays valid.
#[derive(Default)]
pub(crate) struct F16Weights {
    copies: Vec<F16Copy>,
    /// Registered copies not built yet (`g_q8_f16_pending`).
    pending: bool,
    mismatch_logged: bool,
}

impl F16Weights {
    fn find(&self, model: Model, offset: u64, transposed: bool) -> Option<usize> {
        self.copies
            .iter()
            .position(|c| c.model == model && c.offset == offset && c.transposed == transposed)
    }

    /// The values of entry `index`.
    pub(super) fn values(&self, index: usize) -> Option<DeviceSlice<'_, Half>> {
        match &self.copies.get(index)?.state {
            F16CopyState::Built(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    /// Frees every copy and keeps the Q8 kernels for all weights registered
    /// so far, as a failed build pass does; dropping a copy waits for the
    /// device.
    pub(crate) fn disable(&mut self) {
        for copy in &mut self.copies {
            copy.state = F16CopyState::Unavailable;
        }
        self.pending = false;
    }
}

/// The F16 copy of one published F32 input (`hip_f16_input_publish`), which
/// several projections of a layer share instead of converting it each.
#[derive(Default)]
pub(crate) struct F16Input {
    /// Grow-only; kept when the input is cleared.
    mirror: Option<DeviceBuffer<Half>>,
    /// The published input's device address and length.
    source: Option<(usize, usize)>,
}

impl F16Input {
    fn lookup(&self, x: DeviceSlice<'_, f32>) -> Option<DeviceSlice<'_, Half>> {
        let mirror = self.mirror.as_ref()?;
        (self.source == Some((x.address(), x.len()))).then(|| mirror.as_slice().range(0..x.len()))
    }
}

/// The projections' runtime state, which the C++ runtime kept in globals.
#[derive(Default)]
pub(crate) struct Projections {
    /// `hip_tmp_alloc`: replaced by a larger exact allocation when needed.
    scratch: RefCell<Option<DeviceBuffer<u8>>>,
    pub(crate) f16_weights: RefCell<F16Weights>,
    f16_input: RefCell<F16Input>,
    /// MMQ initialised on a gfx1151 (`g_rocm_mmq_ready`).
    pub(crate) mmq_ready: Cell<bool>,
    /// The device is a gfx1151 (`g_rocm_gfx1151`).
    pub(crate) gfx1151: Cell<bool>,
}

/// Activations of `n_tok` rows quantized into Q8_0 blocks in the scratch:
/// the int8 values, then 16-aligned the F32 scales.
pub(super) struct Quantized<'a> {
    pub(super) xq: DeviceSliceMut<'a, u8>,
    pub(super) xscale: DeviceSliceMut<'a, f32>,
}

impl Backend {
    /// Rows below which dense projections replay decode kernels per row
    /// (`ds4_rocm_dense_small_batch_rows`): flattened verification waves hold
    /// up to eight draft blocks.
    pub(super) fn small_batch_rows(&self) -> u32 {
        match self.batch_mode() {
            BatchMode::Off => 0,
            BatchMode::Verifier => 136,
            BatchMode::Support => 24,
        }
    }

    /// The scratch of at least `bytes` (`hip_tmp_alloc`); `None` after a
    /// reported allocation failure, which some routes step over.
    pub(super) fn scratch(&self, bytes: u64, what: &str) -> Option<RefMut<'_, DeviceBuffer<u8>>> {
        let mut slot = self.projections.scratch.borrow_mut();
        if slot.as_ref().is_none_or(|s| (s.len() as u64) < bytes) {
            *slot = None;
            match usize::try_from(bytes)
                .ok()
                .map(|len| self.stream().alloc_persistent::<u8>(len))
            {
                Some(Ok(buffer)) => *slot = Some(buffer),
                Some(Err(error)) => {
                    eprintln!(
                        "ds4: ROCm temp alloc failed for {what} ({:.2} MiB): {error}",
                        bytes as f64 / 1048576.0
                    );
                    return None;
                }
                None => return None,
            }
        }
        RefMut::filter_map(slot, Option::as_mut).ok()
    }

    /// Quantizes `n_tok` rows of `x` into `scratch` as Q8_0 blocks.
    pub(super) fn quantize<'s>(
        &self,
        op: &'static str,
        scratch: &'s mut DeviceBuffer<u8>,
        x: DeviceSlice<'_, f32>,
        in_dim: u32,
        n_tok: u32,
    ) -> Result<Quantized<'s>> {
        let blocks = u64::from(in_dim.div_ceil(32));
        let xq_bytes = product(op, &[u64::from(n_tok), blocks, 32])?;
        let scale_offset = xq_bytes.next_multiple_of(16);
        let bytes = scale_offset + u64::from(n_tok) * blocks * F32;
        ensure(op, bytes <= scratch.len() as u64)?;
        let (xq, xscale) = scratch
            .as_mut_slice()
            .range(0..bytes as usize)
            .split_at(scale_offset as usize);
        let mut q = Quantized {
            xq: xq.range(0..xq_bytes as usize),
            xscale: typed_mut(op, xscale)?,
        };
        launched(
            op,
            generated::quantize_q8_rows(
                self.stream(),
                q.xq.reborrow(),
                q.xscale.reborrow(),
                x,
                in_dim,
                n_tok,
            ),
        )?;
        Ok(q)
    }

    /// Scratch bytes of [`quantize`](Self::quantize) for `n_tok` rows.
    pub(super) fn quantized_bytes(op: &'static str, in_dim: u32, n_tok: u32) -> Result<u64> {
        let blocks = u64::from(in_dim.div_ceil(32));
        let xq = product(op, &[u64::from(n_tok), blocks, 32])?;
        Ok(xq.next_multiple_of(16) + u64::from(n_tok) * blocks * F32)
    }

    /// `ds4_gpu_register_q8_f16_weights`: registers F16 copies of Q8_0
    /// weights of `model`. The next lookup builds every registered copy in
    /// one pass, so they exist for all layers or for none. A copy registered
    /// before keeps its state.
    pub fn register_q8_f16_weights(&self, model: Model, weights: &[F16WeightCopy]) -> Result<()> {
        const OP: &str = "register q8 f16 weights";
        let size = self.mapped(model)?.bytes().len() as u64;
        let mut q8_bytes = Vec::with_capacity(weights.len());
        for w in weights {
            ensure(OP, w.in_dim != 0 && w.out_dim != 0)?;
            let bytes = product(OP, &[w.out_dim, w.in_dim.div_ceil(32), 34])?;
            product(OP, &[w.in_dim, w.out_dim, F16])?;
            ensure(OP, w.offset <= size && bytes <= size - w.offset)?;
            q8_bytes.push(bytes);
        }
        let mut cache = self.projections.f16_weights.borrow_mut();
        for (w, q8_bytes) in weights.iter().zip(q8_bytes) {
            match cache.find(model, w.offset, w.transposed) {
                Some(index) => {
                    let copy = &mut cache.copies[index];
                    if matches!(copy.state, F16CopyState::Unavailable) {
                        *copy = F16Copy {
                            in_dim: w.in_dim,
                            out_dim: w.out_dim,
                            q8_bytes,
                            state: F16CopyState::Pending,
                            ..*copy
                        };
                        cache.pending = true;
                    }
                }
                None => {
                    cache.copies.push(F16Copy {
                        model,
                        offset: w.offset,
                        transposed: w.transposed,
                        in_dim: w.in_dim,
                        out_dim: w.out_dim,
                        q8_bytes,
                        state: F16CopyState::Pending,
                    });
                    cache.pending = true;
                }
            }
        }
        Ok(())
    }

    /// `ds4_gpu_build_q8_f16_weights`: builds the registered copies now
    /// instead of at the first lookup. Called once the sessions exist, so
    /// they claim memory first and no request pays for the allocation.
    pub fn build_q8_f16_weights(&self) {
        let mut cache = self.projections.f16_weights.borrow_mut();
        if cache.pending {
            self.build_f16_weights(&mut cache);
        }
    }

    /// `hip_q8_f16_ptr`: the F16 copy of a Q8_0 weight (transposed for the
    /// rocWMMA output tile) as an index into the copies, building the
    /// registered copies first if any are pending; `None` for a weight
    /// without a built copy, which the Q8 kernels then serve.
    pub(super) fn f16_weight(
        &self,
        w: Weight,
        in_dim: u32,
        out_dim: u32,
        transposed: bool,
    ) -> Result<Option<usize>> {
        let mut cache = self.projections.f16_weights.borrow_mut();
        if cache.pending {
            self.build_f16_weights(&mut cache);
        }
        let Some(index) = cache.find(w.model, w.offset, transposed) else {
            return Ok(None);
        };
        let copy = &cache.copies[index];
        if copy.in_dim != u64::from(in_dim) || copy.out_dim != u64::from(out_dim) {
            if !cache.mismatch_logged {
                eprintln!(
                    "ds4: q8 fp16 weight copy at offset {} ({}) was registered as {} x {} but \
                     looked up as {in_dim} x {out_dim}; using q8 kernels for it",
                    copy.offset,
                    if transposed {
                        "transposed"
                    } else {
                        "row-major"
                    },
                    copy.in_dim,
                    copy.out_dim,
                );
                cache.mismatch_logged = true;
            }
            return Ok(None);
        }
        Ok(matches!(copy.state, F16CopyState::Built(_)).then_some(index))
    }

    /// `hip_q8_f16_cache_build`: builds every pending copy, each placed as
    /// `gufo::hip::AllocateDevice` places it (device memory while it fits
    /// above the dispatch reserve, else coarse-grain managed memory, the
    /// same DRAM on Strix Halo). A failure frees the whole pass, and the Q8
    /// kernels serve its weights for the rest of the process.
    fn build_f16_weights(&self, cache: &mut F16Weights) {
        cache.pending = false;
        let start = Instant::now();
        let pass: Vec<usize> = (0..cache.copies.len())
            .filter(|&i| matches!(cache.copies[i].state, F16CopyState::Pending))
            .collect();
        let (mut bytes, mut managed_bytes) = (0u64, 0u64);
        let mut failure = None;
        let mut failed_bytes = 0;
        for &index in &pass {
            let copy = &mut cache.copies[index];
            let weight = Weight {
                model: copy.model,
                offset: copy.offset,
            };
            let Ok(q8) = self.weight_bytes(weight, copy.q8_bytes) else {
                failure = Some("weights not resident");
                break;
            };
            let (Ok(in_dim), Ok(out_dim)) =
                (u32::try_from(copy.in_dim), u32::try_from(copy.out_dim))
            else {
                failure = Some("dequant launch failure");
                break;
            };
            let count = copy.in_dim * copy.out_dim;
            let out_bytes = count * F16;
            let Some((mut values, managed)) = usize::try_from(count)
                .ok()
                .and_then(|count| self.alloc_device_or_managed::<Half>(count).ok())
            else {
                failure = Some("allocation failure");
                failed_bytes = out_bytes;
                break;
            };
            let expanded = if copy.transposed {
                generated::dequant_q8_to_f16_transposed(
                    self.stream(),
                    values.as_mut_slice(),
                    q8,
                    in_dim,
                    out_dim,
                )
            } else {
                generated::dequant_q8_to_f16(
                    self.stream(),
                    values.as_mut_slice(),
                    q8,
                    in_dim,
                    out_dim,
                )
            };
            if let Err(error) = expanded {
                eprintln!("ds4: ROCm q8 fp16 dequant launch failed: {error}");
                failure = Some("dequant launch failure");
                break;
            }
            copy.state = F16CopyState::Built(values);
            bytes += out_bytes;
            if managed {
                managed_bytes += out_bytes;
            }
        }
        if failure.is_none()
            && let Err(error) = self.stream().synchronize()
        {
            eprintln!("ds4: ROCm q8 fp16 dequant failed: {error}");
            failure = Some("dequant failure");
        }
        if let Some(failure) = failure {
            for index in pass {
                cache.copies[index].state = F16CopyState::Unavailable;
            }
            eprintln!(
                "ds4: q8 fp16 weight cache unavailable after {failure} (request={:.2} MiB \
                 built={:.2} GiB); using q8 kernels for every layer",
                failed_bytes as f64 / 1048576.0,
                bytes as f64 / 1073741824.0,
            );
            return;
        }
        eprintln!(
            "ds4: q8 fp16 weight cache built {} copies, {:.2} GiB ({:.2} GiB device, {:.2} GiB \
             managed) in {:.3}s",
            pass.len(),
            bytes as f64 / 1073741824.0,
            (bytes - managed_bytes) as f64 / 1073741824.0,
            managed_bytes as f64 / 1073741824.0,
            start.elapsed().as_secs_f64(),
        );
    }

    /// `out = Wᵀ x` of an F16 weight and F16 rows through hipBLASLt (prompt
    /// chunks) or hipBLAS; the hipBLAS status on failure.
    fn gemm_f16<C: gufo_hip::blas::BlasElement>(
        &self,
        mut out: DeviceSliceMut<'_, C>,
        w: DeviceSlice<'_, Half>,
        w_stride: u32,
        xh: DeviceSlice<'_, Half>,
        in_dim: u32,
        out_dim: u32,
        n_tok: u32,
    ) -> std::result::Result<(), gufo_hip::LaunchError> {
        if n_tok >= WIDE_PREFILL_ROWS
            && let Some(lt) = self.blaslt.borrow_mut().as_mut()
        {
            let policy = LtPolicy::new(self.projections.gfx1151.get(), out_dim, n_tok, in_dim);
            let shape = projection_shape(out_dim, n_tok, in_dim, w_stride);
            // A failed hipBLASLt launch falls back to hipBLAS, as in C++.
            if let Ok(Launch::Launched) =
                lt.matmul(self.stream(), &shape, w, xh, out.reborrow(), &policy)
            {
                return Ok(());
            }
        }
        let (m, n, k) = (out_dim as usize, n_tok as usize, in_dim as usize);
        self.blas.gemm(
            self.stream(),
            Op::T,
            Op::N,
            m,
            n,
            k,
            w,
            w_stride as usize,
            xh,
            k,
            out,
            m,
        )
    }

    /// The F16 rows of `x`: the published mirror, or a conversion into the
    /// scratch; `None` when the scratch cannot hold them.
    fn with_f16_rows<T>(
        &self,
        op: &'static str,
        x: DeviceSlice<'_, f32>,
        what: &str,
        run: impl FnOnce(DeviceSlice<'_, Half>) -> Result<T>,
    ) -> Result<Option<T>> {
        let input = self.projections.f16_input.borrow();
        if let Some(xh) = input.lookup(x) {
            return run(xh).map(Some);
        }
        drop(input);
        let Some(mut scratch) = self.scratch(x.len() as u64 * F16, what) else {
            return Ok(None);
        };
        let mut xh = typed_mut::<Half>(op, scratch.as_mut_slice().range(0..x.len() * 2))?;
        launched(
            op,
            generated::convert_f32_to_f16(self.stream(), xh.reborrow(), x, x.len()),
        )?;
        run(xh.as_const()).map(Some)
    }

    /// `hip_matmul_q8_0_tensor_f16_gemm`: a Q8_0 projection through its
    /// registered F16 copy; `false` where it has none or BLAS fails.
    pub(super) fn q8_f16_gemm(
        &self,
        op: &'static str,
        out: DeviceSliceMut<'_, f32>,
        w: Weight,
        in_dim: u32,
        out_dim: u32,
        x: DeviceSlice<'_, f32>,
        n_tok: u32,
    ) -> Result<bool> {
        let Some(index) = self.f16_weight(w, in_dim, out_dim, false)? else {
            return Ok(false);
        };
        let gemm = self.with_f16_rows(op, x, "q8 f16 gemm activations", |xh| {
            let cache = self.projections.f16_weights.borrow();
            let values = cache.values(index).ok_or(Error { op })?;
            Ok(self.gemm_f16(out, values, in_dim, xh, in_dim, out_dim, n_tok))
        })?;
        match gemm {
            None => Ok(false),
            Some(Ok(())) => Ok(true),
            Some(Err(error)) => {
                eprintln!("ds4: hipBLAS q8 f16 matmul failed: {error}");
                Ok(false)
            }
        }
    }

    /// `hip_matmul_q8_0_tensor_labeled`: `out[t] = W x[t]` with a Q8_0
    /// weight.
    pub(super) fn q8_projection(
        &self,
        op: &'static str,
        out: DeviceSliceMut<'_, f32>,
        w: Weight,
        in_dim: u32,
        out_dim: u32,
        x: DeviceSlice<'_, f32>,
        n_tok: u32,
    ) -> Result<()> {
        ensure(op, in_dim != 0 && out_dim != 0 && n_tok != 0)?;
        let mut out = rows_mut(op, out, n_tok, out_dim)?;
        let x = rows(op, x, n_tok, in_dim)?;
        let small = self.small_batch_rows();
        // The shared expert's down projection: hipBLAS wins for prompt chunks
        // and loses badly for verification blocks (macro-tile padding).
        if n_tok > small
            && in_dim == 2048
            && out_dim == 4096
            && self.q8_f16_gemm(op, out.reborrow(), w, in_dim, out_dim, x, n_tok)?
        {
            return Ok(());
        }
        let blocks = u64::from(in_dim.div_ceil(32));
        let weight = self.weight_bytes(w, product(op, &[u64::from(out_dim), blocks, 34])?)?;
        let whole_blocks = in_dim.is_multiple_of(32);
        // Dense MMQ for prompt chunks, never for verification or support
        // batches, so a verified row keeps decode's order. Below 64 rows only
        // the Q-B projection (out_dim 32768): it improved pp32 throughput
        // while keeping the sequential greedy choice; the other families
        // changed that choice or gained nothing.
        if n_tok >= 32
            && (n_tok >= WIDE_PREFILL_ROWS || out_dim == 32768)
            && self.batch_mode() == BatchMode::Off
            && self.projections.mmq_ready.get()
            && whole_blocks
            && i32::try_from(in_dim).is_ok()
            && i32::try_from(out_dim).is_ok()
            && i32::try_from(n_tok).is_ok()
            && u64::from(n_tok) * u64::from(out_dim) < 1 << 31
        {
            let dense = generated::mmq_q8_dense(
                self.stream(),
                out.reborrow(),
                weight,
                x,
                in_dim,
                out_dim,
                n_tok,
            );
            if launched(op, dense)? == Launch::Launched {
                if !MMQ_NOTICE.swap(true, Ordering::Relaxed) {
                    eprintln!("ds4: ROCm dense Q8 prefill using native HIP MMQ");
                }
                return Ok(());
            }
        }
        if n_tok > 1 {
            if whole_blocks && out_dim >= 1024 && n_tok >= 256 {
                return launched(
                    op,
                    generated::matmul_q8_wmma(
                        self.stream(),
                        out,
                        weight,
                        x,
                        in_dim,
                        out_dim,
                        n_tok,
                    ),
                );
            }
            // Verification-block width: quantize once and reuse each weight
            // block across the batch in the decode kernel's order, which moves
            // the weights once and keeps every row bitwise equal to decode.
            if whole_blocks
                && n_tok <= small
                && (n_tok <= 16 || self.batch_mode() == BatchMode::Verifier)
                && let Some(mut scratch) = self.scratch(
                    Self::quantized_bytes(op, in_dim, n_tok)?,
                    "q8_0 narrow batch prequant",
                )
            {
                let q = self.quantize(op, &mut scratch, x, in_dim, n_tok)?;
                let (xq, xscale) = (q.xq.as_const(), q.xscale.as_const());
                let (rows, row_blocks) = (out_dim as usize, blocks as usize);
                for first in (0..n_tok).step_by(16) {
                    let count = (n_tok - first).min(16);
                    let (t0, t1) = (first as usize, (first + count) as usize);
                    let reuse = launched(
                        op,
                        generated::matmul_q8_preq_reuse(
                            self.stream(),
                            out.reborrow().range(t0 * rows..t1 * rows),
                            weight,
                            xq.range(t0 * row_blocks * 32..t1 * row_blocks * 32),
                            xscale.range(t0 * row_blocks..t1 * row_blocks),
                            in_dim,
                            out_dim,
                            count,
                            if count == 2 { 2 } else { 1 },
                        ),
                    )?;
                    ensure(op, reuse == Launch::Launched)?;
                }
                return Ok(());
            }
            if whole_blocks {
                return launched(
                    op,
                    generated::matmul_q8_sharedx(
                        self.stream(),
                        out,
                        weight,
                        x,
                        in_dim,
                        out_dim,
                        n_tok,
                    ),
                );
            }
            return launched(
                op,
                generated::matmul_q8_warp8(self.stream(), out, weight, x, in_dim, out_dim, n_tok),
            );
        }
        let Some(mut scratch) =
            self.scratch(Self::quantized_bytes(op, in_dim, 1)?, "q8_0 prequant")
        else {
            return Err(Error { op });
        };
        let q = self.quantize(op, &mut scratch, x, in_dim, 1)?;
        launched(
            op,
            generated::matmul_q8_preq_rows(
                self.stream(),
                out,
                weight,
                q.xq.as_const(),
                q.xscale.as_const(),
                in_dim,
                out_dim,
            ),
        )
    }

    /// `ds4_gpu_matmul_f16_tensor`: `out[t] = W x[t]` with an F16 weight.
    fn f16_projection(
        &self,
        op: &'static str,
        out: DeviceSliceMut<'_, f32>,
        w: Weight,
        in_dim: u32,
        out_dim: u32,
        x: DeviceSlice<'_, f32>,
        n_tok: u32,
    ) -> Result<()> {
        ensure(op, in_dim != 0 && out_dim != 0 && n_tok != 0)?;
        let mut out = rows_mut(op, out, n_tok, out_dim)?;
        let x = rows(op, x, n_tok, in_dim)?;
        let (weight, stride) = self.f16_matrix(op, w, in_dim, out_dim)?;
        let stream = self.stream();
        if self.batch_mode() == BatchMode::Support
            && (2..=8).contains(&n_tok)
            && in_dim == 16384
            && out_dim == 24
        {
            return launched(
                op,
                generated::matmul_f16_tiny_batch(
                    stream, out, weight, stride, x, in_dim, out_dim, n_tok,
                ),
            );
        }
        // The router projection (4096 to 256) is latency-bound and the
        // ordered 32-thread row kernel is at least as fast; the warp-row
        // kernel serves the compressor and indexer projections.
        let router = in_dim == 4096 && out_dim == 256;
        let warp_rows = !router && in_dim <= 8192;
        let small = self.small_batch_rows();
        if (2..=6).contains(&n_tok) && n_tok <= small && !warp_rows {
            return launched(
                op,
                generated::matmul_f16_ordered_reuse(
                    stream, out, weight, stride, x, in_dim, out_dim, n_tok,
                ),
            );
        }
        if n_tok == 8 && n_tok <= small && !warp_rows {
            let (rows, cols) = (out_dim as usize, in_dim as usize);
            for half in [0..4, 4..8] {
                launched(
                    op,
                    generated::matmul_f16_ordered_reuse(
                        stream,
                        out.reborrow().range(half.start * rows..half.end * rows),
                        weight,
                        stride,
                        x.range(half.start * cols..half.end * cols),
                        in_dim,
                        out_dim,
                        4,
                    ),
                )?;
            }
            return Ok(());
        }
        // A verification block replays the decode kernel per row: widening the
        // reduction across rows changes the accumulation order of the
        // 16384-wide hyper-connection projection, which flips the greedy
        // choice at the first verified row.
        if n_tok > 1 && n_tok <= small {
            let (rows, cols) = (out_dim as usize, in_dim as usize);
            for t in 0..n_tok as usize {
                self.f16_projection(
                    op,
                    out.reborrow().range(t * rows..(t + 1) * rows),
                    w,
                    in_dim,
                    out_dim,
                    x.range(t * cols..(t + 1) * cols),
                    1,
                )?;
            }
            return Ok(());
        }
        if n_tok > 1 {
            let gemm = self.with_f16_rows(op, x, "f16 gemm activations", |xh| {
                Ok(self.gemm_f16(out, weight, stride, xh, in_dim, out_dim, n_tok))
            })?;
            return match gemm {
                Some(Ok(())) => Ok(()),
                Some(Err(error)) => {
                    eprintln!("ds4: hipBLAS f16 matmul failed: {error}");
                    Err(Error { op })
                }
                None => Err(Error { op }),
            };
        }
        if warp_rows {
            return launched(
                op,
                generated::matmul_f16_warp_rows(stream, out, weight, stride, x, in_dim, out_dim),
            );
        }
        // Four-wide loads keep the FMA sequence of each of the 32 chunks;
        // aligned chunks avoid the scalar peel.
        if in_dim.is_multiple_of(128) {
            return launched(
                op,
                generated::matmul_f16_ordered_reuse(
                    stream, out, weight, stride, x, in_dim, out_dim, 1,
                ),
            );
        }
        launched(
            op,
            generated::matmul_f16_ordered_chunks(
                stream, out, weight, stride, x, in_dim, out_dim, 1,
            ),
        )
    }

    /// `hip_matmul_f16_f16_input_tensor`: an F16 projection of F16 rows
    /// through BLAS; `false` when BLAS fails.
    fn f16_half_projection(
        &self,
        op: &'static str,
        out: DeviceSliceMut<'_, f32>,
        w: Weight,
        in_dim: u32,
        out_dim: u32,
        xh: DeviceSlice<'_, Half>,
        n_tok: u32,
    ) -> Result<bool> {
        ensure(op, in_dim != 0 && out_dim != 0 && n_tok >= 2)?;
        let (weight, stride) = self.f16_matrix(op, w, in_dim, out_dim)?;
        Ok(self
            .gemm_f16(out, weight, stride, xh, in_dim, out_dim, n_tok)
            .is_ok())
    }

    /// `out[t] = W x[t]` with a Q8_0 weight of `out_dim` rows.
    pub fn matmul_q8_0(
        &self,
        out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        n_tok: u64,
    ) -> Result<()> {
        const OP: &str = "matmul q8_0";
        self.q8_projection(
            OP,
            typed_mut(OP, out.output())?,
            w,
            dim(OP, in_dim)?,
            dim(OP, out_dim)?,
            typed(OP, x.input())?,
            dim(OP, n_tok)?,
        )
    }

    /// `ds4_gpu_matmul_q8_0_preq_tensor`: the single-token projection of a
    /// Q8_0 activation row `xq8` ([`super::q8_0_act_bytes`]); launches
    /// exactly what [`Self::matmul_q8_0`] would after its quantize pass.
    pub fn matmul_q8_0_preq(
        &self,
        out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        xq8: &impl Input,
    ) -> Result<()> {
        const OP: &str = "matmul q8_0 preq";
        let (in_dim, out_dim) = (dim(OP, in_dim)?, dim(OP, out_dim)?);
        ensure(OP, in_dim != 0 && out_dim != 0)?;
        let blocks = u64::from(in_dim.div_ceil(32));
        let weight = self.weight_bytes(w, product(OP, &[u64::from(out_dim), blocks, 34])?)?;
        let (xq, xscale) = q8_act(OP, xq8.input(), blocks)?;
        launched(
            OP,
            generated::matmul_q8_preq_rows(
                self.stream(),
                typed_mut(OP, out.output())?,
                weight,
                xq,
                xscale,
                in_dim,
                out_dim,
            ),
        )
    }

    /// `ds4_gpu_matmul_q8_0_shared_input_tensor`: two
    /// [`Self::matmul_q8_0_preq`] projections of one row.
    pub fn matmul_q8_0_shared_input(
        &self,
        out0: &mut impl Output,
        w0: Weight,
        out0_dim: u64,
        out1: &mut impl Output,
        w1: Weight,
        out1_dim: u64,
        in_dim: u64,
        xq8: &impl Input,
    ) -> Result<()> {
        self.matmul_q8_0_preq(out0, w0, in_dim, out0_dim, xq8)?;
        self.matmul_q8_0_preq(out1, w1, in_dim, out1_dim, xq8)
    }

    /// The projection of token groups of verification blocks
    /// (`group_offsets`, see [`groups`]), each pair of groups read together.
    pub fn matmul_q8_0_group_pairs(
        &self,
        out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        n_tok: u64,
        group_offsets: &[u32],
    ) -> Result<()> {
        const OP: &str = "matmul q8_0 group pairs";
        ensure(OP, in_dim != 0 && in_dim.is_multiple_of(32) && out_dim != 0)?;
        let count = groups(OP, group_offsets, n_tok)?;
        let (in_dim, out_dim, n_tok) = (dim(OP, in_dim)?, dim(OP, out_dim)?, dim(OP, n_tok)?);
        let blocks = u64::from(in_dim / 32);
        let weight = self.weight_bytes(w, product(OP, &[u64::from(out_dim), blocks, 34])?)?;
        let sizes: Vec<u32> = group_offsets.windows(2).map(|g| g[1] - g[0]).collect();
        let equal = sizes[0] <= 6 && sizes.iter().all(|&rows| rows == sizes[0]);
        ensure(OP, equal || sizes.iter().all(|&rows| rows <= 6))?;
        let Some(mut scratch) = self.scratch(
            Self::quantized_bytes(OP, in_dim, n_tok)?,
            "q8_0 grouped-pair prequant",
        ) else {
            return Err(Error { op: OP });
        };
        let x = rows(OP, typed(OP, x.input())?, n_tok, in_dim)?;
        let q = self.quantize(OP, &mut scratch, x, in_dim, n_tok)?;
        let (xq, xscale) = (q.xq.as_const(), q.xscale.as_const());
        let stream = self.stream();
        if equal {
            let all_rows = generated::matmul_q8_preq_all_rows(
                stream,
                typed_mut(OP, out.output())?,
                weight,
                xq,
                xscale,
                in_dim,
                out_dim,
                n_tok,
            );
            if launched(OP, all_rows)? == Launch::Launched {
                return Ok(());
            }
            return launched(
                OP,
                generated::matmul_q8_preq_equal_group_pairs(
                    stream,
                    typed_mut(OP, out.output())?,
                    weight,
                    xq,
                    xscale,
                    in_dim,
                    out_dim,
                    sizes[0],
                    count / 2,
                ),
            );
        }
        for pair in 0..count as usize / 2 {
            launched(
                OP,
                generated::matmul_q8_preq_group_pair(
                    stream,
                    typed_mut(OP, out.output())?,
                    weight,
                    xq,
                    xscale,
                    in_dim,
                    out_dim,
                    group_offsets[2 * pair],
                    sizes[2 * pair],
                    sizes[2 * pair + 1],
                ),
            )?;
        }
        Ok(())
    }

    /// `out[t] = W x[t]` with an F16 weight.
    pub fn matmul_f16(
        &self,
        out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        n_tok: u64,
    ) -> Result<()> {
        const OP: &str = "matmul f16";
        self.f16_projection(
            OP,
            typed_mut(OP, out.output())?,
            w,
            dim(OP, in_dim)?,
            dim(OP, out_dim)?,
            typed(OP, x.input())?,
            dim(OP, n_tok)?,
        )
    }

    /// `out[t] = W x[t]` with an F16 weight for groups of rows
    /// (`group_offsets`, 2 to 8 groups, in pairs), each pair's rows read
    /// together: one launch for equal groups of at most six rows, else one per
    /// pair.
    pub fn matmul_f16_group_pairs(
        &self,
        out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        n_tok: u64,
        group_offsets: &[u32],
    ) -> Result<()> {
        const OP: &str = "matmul f16 group pairs";
        ensure(OP, w.offset.is_multiple_of(8))?;
        let count = groups(OP, group_offsets, n_tok)?;
        let in_dim = dim(OP, in_dim)?;
        let out_dim = dim(OP, out_dim)?;
        let (w, stride) = self.f16_matrix(OP, w, in_dim, out_dim)?;
        let sizes: Vec<u32> = group_offsets.windows(2).map(|g| g[1] - g[0]).collect();
        if sizes[0] <= 6 && sizes.iter().all(|&rows| rows == sizes[0]) {
            return launched(
                OP,
                generated::matmul_f16_equal_group_pairs(
                    self.stream(),
                    typed_mut(OP, out.output())?,
                    w,
                    stride,
                    typed(OP, x.input())?,
                    in_dim,
                    out_dim,
                    sizes[0],
                    count / 2,
                ),
            );
        }
        ensure(OP, sizes.iter().all(|&rows| rows <= 6))?;
        for pair in 0..count as usize / 2 {
            launched(
                OP,
                generated::matmul_f16_ragged_group_pair(
                    self.stream(),
                    typed_mut(OP, out.output())?,
                    w,
                    stride,
                    typed(OP, x.input())?,
                    in_dim,
                    out_dim,
                    group_offsets[2 * pair],
                    sizes[2 * pair],
                    sizes[2 * pair + 1],
                ),
            )?;
        }
        Ok(())
    }

    /// Two F16 projections of one input of equal shape. Verification
    /// batches project each row as decode does, so a verified row stores
    /// the compressor state a one-token decode stores
    /// (`hip_matmul_f16_pair_each_row_as_decode`); larger batches project
    /// each weight on its own.
    pub fn matmul_f16_pair(
        &self,
        out_a: &mut impl Output,
        out_b: &mut impl Output,
        w_a: Weight,
        w_b: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        n_tok: u64,
    ) -> Result<()> {
        const OP: &str = "matmul f16 pair";
        let (in_dim, out_dim, n_tok) = (dim(OP, in_dim)?, dim(OP, out_dim)?, dim(OP, n_tok)?);
        ensure(OP, in_dim != 0 && out_dim != 0 && n_tok != 0)?;
        let x = rows(OP, typed::<f32>(OP, x.input())?, n_tok, in_dim)?;
        let out_a = rows_mut(OP, typed_mut(OP, out_a.output())?, n_tok, out_dim)?;
        let out_b = rows_mut(OP, typed_mut(OP, out_b.output())?, n_tok, out_dim)?;
        if n_tok > 1 && n_tok <= self.small_batch_rows() {
            let (mut out_a, mut out_b) = (out_a, out_b);
            let (rows_in, rows_out) = (in_dim as usize, out_dim as usize);
            for t in 0..n_tok as usize {
                self.f16_pair_row(
                    out_a.reborrow().range(t * rows_out..(t + 1) * rows_out),
                    out_b.reborrow().range(t * rows_out..(t + 1) * rows_out),
                    w_a,
                    w_b,
                    in_dim,
                    out_dim,
                    x.range(t * rows_in..(t + 1) * rows_in),
                )?;
            }
            return Ok(());
        }
        if n_tok != 1 {
            self.f16_projection(OP, out_a, w_a, in_dim, out_dim, x, n_tok)?;
            return self.f16_projection(OP, out_b, w_b, in_dim, out_dim, x, n_tok);
        }
        self.f16_pair_row(out_a, out_b, w_a, w_b, in_dim, out_dim, x)
    }

    /// Both projections of one row with decode's pair kernel.
    fn f16_pair_row(
        &self,
        out_a: DeviceSliceMut<'_, f32>,
        out_b: DeviceSliceMut<'_, f32>,
        w_a: Weight,
        w_b: Weight,
        in_dim: u32,
        out_dim: u32,
        x: DeviceSlice<'_, f32>,
    ) -> Result<()> {
        const OP: &str = "matmul f16 pair";
        let (wa, stride) = self.f16_matrix(OP, w_a, in_dim, out_dim)?;
        let (wb, stride_b) = self.f16_matrix(OP, w_b, in_dim, out_dim)?;
        // `hip_f16_matrix_pair_stride`: both weights share one stride.
        if stride != stride_b {
            eprintln!(
                "ds4: ROCm f16_pair pairs F16 weights with row strides {stride} and {stride_b}"
            );
            return Err(Error { op: OP });
        }
        if in_dim <= 8192 {
            return launched(
                OP,
                generated::matmul_f16_pair_warp_rows(
                    self.stream(),
                    out_a,
                    out_b,
                    wa,
                    wb,
                    stride,
                    x,
                    in_dim,
                    out_dim,
                ),
            );
        }
        launched(
            OP,
            generated::matmul_f16_pair_ordered_chunks(
                self.stream(),
                out_a,
                out_b,
                wa,
                wb,
                stride,
                x,
                in_dim,
                out_dim,
            ),
        )
    }

    /// Two F16 projections of the same 2 to 8 rows.
    pub fn matmul_f16_pair_narrow(
        &self,
        out_a: &mut impl Output,
        out_b: &mut impl Output,
        w_a: Weight,
        w_b: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        n_tok: u64,
    ) -> Result<()> {
        const OP: &str = "matmul f16 pair narrow";
        ensure(
            OP,
            w_a.offset.is_multiple_of(8) && w_b.offset.is_multiple_of(8),
        )?;
        let (in_dim, out_dim) = (dim(OP, in_dim)?, dim(OP, out_dim)?);
        let (w_a, stride) = self.f16_matrix(OP, w_a, in_dim, out_dim)?;
        let (w_b, stride_b) = self.f16_matrix(OP, w_b, in_dim, out_dim)?;
        if stride != stride_b {
            eprintln!(
                "ds4: ROCm f16_pair_narrow pairs F16 weights with row strides {stride} and {stride_b}"
            );
            return Err(Error { op: OP });
        }
        launched(
            OP,
            generated::matmul_f16_pair_narrow(
                self.stream(),
                typed_mut(OP, out_a.output())?,
                typed_mut(OP, out_b.output())?,
                w_a,
                w_b,
                stride,
                typed(OP, x.input())?,
                in_dim,
                out_dim,
                dim(OP, n_tok)?,
            ),
        )
    }

    /// `out[t] = W x[t]` with an F32 weight: `hipblasSgemm` for batches.
    pub fn matmul_f32(
        &self,
        out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        n_tok: u64,
    ) -> Result<()> {
        const OP: &str = "matmul f32";
        let (in_dim, out_dim, n_tok) = (dim(OP, in_dim)?, dim(OP, out_dim)?, dim(OP, n_tok)?);
        ensure(OP, in_dim != 0 && out_dim != 0 && n_tok != 0)?;
        let bytes = product(OP, &[u64::from(out_dim), u64::from(in_dim), F32])?;
        let weight = typed::<f32>(OP, self.weight_bytes(w, bytes)?)?;
        let (out, x) = (typed_mut(OP, out.output())?, typed(OP, x.input())?);
        if n_tok > 1 {
            let (m, n, k) = (out_dim as usize, n_tok as usize, in_dim as usize);
            return self
                .blas
                .sgemm(
                    self.stream(),
                    Op::T,
                    Op::N,
                    m,
                    n,
                    k,
                    1.0,
                    weight,
                    k,
                    x,
                    k,
                    out,
                    m,
                )
                .map_err(|error| {
                    eprintln!("ds4: hipBLAS f32 matmul failed: {error}");
                    Error { op: OP }
                });
        }
        launched(
            OP,
            generated::matmul_f32_plain(self.stream(), out, weight, x, in_dim, out_dim, 1),
        )
    }

    /// An F16 projection of an F16 input of at least two rows through BLAS;
    /// `false` when BLAS fails, where the caller converts instead.
    pub fn matmul_f16_f16_input(
        &self,
        out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x_h: &impl Input,
        n_tok: u64,
    ) -> Result<bool> {
        const OP: &str = "matmul f16 f16 input";
        ensure(OP, w.offset.is_multiple_of(8))?;
        self.f16_half_projection(
            OP,
            typed_mut(OP, out.output())?,
            w,
            dim(OP, in_dim)?,
            dim(OP, out_dim)?,
            typed(OP, x_h.input())?,
            dim(OP, n_tok)?,
        )
    }

    /// Publishes an F16 mirror of the first `count` floats of `x` for the
    /// projections of this layer to share (`hip_f16_input_publish`); `false`
    /// when none could be made (not an error). The caller clears it at each
    /// layer boundary ([`Backend::clear_f16_input`]).
    pub fn publish_f16_input(&self, x: &impl Input, count: u64) -> bool {
        let mut input = self.projections.f16_input.borrow_mut();
        input.source = None;
        let Some(x) = x.input().cast::<f32>() else {
            return false;
        };
        let Some(count) = usize::try_from(count)
            .ok()
            .filter(|&c| c != 0 && c <= x.len())
        else {
            return false;
        };
        let x = x.range(0..count);
        if input.mirror.as_ref().is_none_or(|m| m.len() < count) {
            input.mirror = None;
            match self.stream().alloc_persistent::<Half>(count) {
                Ok(mirror) => input.mirror = Some(mirror),
                Err(error) => {
                    eprintln!("ds4: ROCm f16 input mirror alloc failed: {error}");
                    return false;
                }
            }
        }
        let Some(mirror) = input.mirror.as_mut() else {
            return false;
        };
        let converted = generated::convert_f32_to_f16(
            self.stream(),
            mirror.as_mut_slice().range(0..count),
            x,
            count,
        );
        if launched("publish f16 input", converted).is_err() {
            return false;
        }
        input.source = Some((x.address(), count));
        true
    }

    /// Withdraws the published F16 input.
    pub fn clear_f16_input(&self) {
        self.projections.f16_input.borrow_mut().source = None;
    }

    /// Two Q8_0 projections of one input (`ds4_gpu_matmul_q8_0_pair_tensor`):
    /// one quantization and paired kernels for decode and verification rows.
    fn q8_pair(
        &self,
        op: &'static str,
        out0: DeviceSliceMut<'_, f32>,
        out1: DeviceSliceMut<'_, f32>,
        w0: Weight,
        w1: Weight,
        in_dim: u32,
        out_dim: u32,
        x: DeviceSlice<'_, f32>,
        xq8: Option<DeviceSlice<'_, u8>>,
        n_tok: u32,
    ) -> Result<()> {
        ensure(op, in_dim != 0 && out_dim != 0 && n_tok != 0)?;
        let (mut out0, out1) = (
            rows_mut(op, out0, n_tok, out_dim)?,
            rows_mut(op, out1, n_tok, out_dim)?,
        );
        let x = rows(op, x, n_tok, in_dim)?;
        if n_tok > 1 && (n_tok > 136 || !in_dim.is_multiple_of(32)) {
            self.q8_projection(op, out0.reborrow(), w0, in_dim, out_dim, x, n_tok)?;
            return self.q8_projection(op, out1, w1, in_dim, out_dim, x, n_tok);
        }
        let bytes = product(
            op,
            &[u64::from(out_dim), u64::from(in_dim.div_ceil(32)), 34],
        )?;
        let (q8_0, q8_1) = (self.weight_bytes(w0, bytes)?, self.weight_bytes(w1, bytes)?);
        let launch = |xq: DeviceSlice<'_, u8>, xscale: DeviceSlice<'_, f32>| {
            if n_tok > 1 {
                return launched(
                    op,
                    generated::matmul_q8_pair_preq_reuse(
                        self.stream(),
                        out0,
                        out1,
                        q8_0,
                        q8_1,
                        xq,
                        xscale,
                        in_dim,
                        out_dim,
                        n_tok,
                    ),
                );
            }
            launched(
                op,
                generated::matmul_q8_pair_preq_rows(
                    self.stream(),
                    out0,
                    out1,
                    q8_0,
                    q8_1,
                    xq,
                    xscale,
                    in_dim,
                    out_dim,
                    out_dim,
                ),
            )
        };
        // A single row's Q8_0 form from its producer replaces the quantize
        // pass.
        if let Some(xq8) = xq8 {
            ensure(op, n_tok == 1)?;
            let (xq, xscale) = q8_act(op, xq8, u64::from(in_dim.div_ceil(32)))?;
            return launch(xq, xscale);
        }
        let Some(mut scratch) = self.scratch(
            Self::quantized_bytes(op, in_dim, n_tok)?,
            "q8_0 pair prequant",
        ) else {
            return Err(Error { op });
        };
        let q = self.quantize(op, &mut scratch, x, in_dim, n_tok)?;
        launch(q.xq.as_const(), q.xscale.as_const())
    }

    /// The shared expert's gate and up projections and
    /// `mid = swiglu(gate, up)`.
    pub fn shared_gate_up_swiglu_q8_0(
        &self,
        gate: &mut (impl Output + Input),
        up: &mut (impl Output + Input),
        mid: &mut impl Output,
        mid_q8: Option<&mut dyn Output>,
        w_gate: Weight,
        w_up: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        xq8: Option<&dyn Input>,
        clamp: f32,
        n_tok: u32,
    ) -> Result<()> {
        const OP: &str = "shared gate up swiglu q8_0";
        let n = u64::from(n_tok);
        let elements = dim(OP, product(OP, &[out_dim, n])?)?;
        self.q8_pair(
            OP,
            typed_mut(OP, gate.output())?,
            typed_mut(OP, up.output())?,
            w_gate,
            w_up,
            dim(OP, in_dim)?,
            dim(OP, out_dim)?,
            typed(OP, x.input())?,
            xq8.map(|xq8| xq8.input()),
            n_tok,
        )?;
        let Some(mid_q8) = mid_q8 else {
            return self.swiglu(mid, &*gate, &*up, elements, clamp, 1.0);
        };
        // The single row's Q8_0 form for the down projection.
        ensure(OP, n_tok == 1)?;
        let (q, q_scale) = q8_act_mut(OP, mid_q8.output(), u64::from(elements / 32))?;
        launched(
            OP,
            generated::swiglu_quantize_q8(
                self.stream(),
                typed_mut(OP, mid.output())?,
                q,
                q_scale,
                typed(OP, gate.input())?,
                typed(OP, up.input())?,
                elements,
                clamp,
                1.0,
            ),
        )
    }

    /// One row's Q8_0 projection into `block_out` (plus `block_add`),
    /// expanded into the hyper-connection streams.
    fn hc_expand(
        &self,
        op: &'static str,
        out_hc: &mut impl Output,
        block_out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        x_q8: Option<&dyn Input>,
        block_add: Option<&dyn Input>,
        residual_hc: &impl Input,
        split: &impl Input,
        n_embd: u32,
        n_hc: u32,
    ) -> Result<()> {
        ensure(op, out_dim == u64::from(n_embd))?;
        let in_dim = dim(op, in_dim)?;
        ensure(op, in_dim != 0 && n_embd != 0)?;
        let blocks = u64::from(in_dim.div_ceil(32));
        let bytes = product(op, &[u64::from(n_embd), blocks, 34])?;
        let weight = self.weight_bytes(w, bytes)?;
        let block_add = block_add.map(|add| typed(op, add.input())).transpose()?;
        let mut launch = |xq: DeviceSlice<'_, u8>, xscale: DeviceSlice<'_, f32>| {
            launched(
                op,
                generated::matmul_q8_hc_expand_preq_rows(
                    self.stream(),
                    typed_mut(op, out_hc.output())?,
                    typed_mut(op, block_out.output())?,
                    block_add,
                    typed(op, residual_hc.input())?,
                    typed(op, split.input())?,
                    weight,
                    xq,
                    xscale,
                    in_dim,
                    n_embd,
                    n_hc,
                ),
            )
        };
        // x's Q8_0 form from its producer replaces the quantize pass.
        if let Some(x_q8) = x_q8 {
            let (xq, xscale) = q8_act(op, x_q8.input(), blocks)?;
            return launch(xq, xscale);
        }
        let Some(mut scratch) = self.scratch(
            Self::quantized_bytes(op, in_dim, 1)?,
            "q8_0 hc expand prequant",
        ) else {
            return Err(Error { op });
        };
        let q = self.quantize(op, &mut scratch, typed(op, x.input())?, in_dim, 1)?;
        launch(q.xq.as_const(), q.xscale.as_const())
    }

    /// One token's projection `block_out = W x` expanded into the
    /// hyper-connection streams.
    pub fn matmul_q8_0_hc_expand(
        &self,
        out_hc: &mut impl Output,
        block_out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        x: &impl Input,
        x_q8: Option<&dyn Input>,
        residual_hc: &impl Input,
        split: &impl Input,
        n_embd: u32,
        n_hc: u32,
    ) -> Result<()> {
        self.hc_expand(
            "matmul q8_0 hc expand",
            out_hc,
            block_out,
            w,
            in_dim,
            out_dim,
            x,
            x_q8,
            None,
            residual_hc,
            split,
            n_embd,
            n_hc,
        )
    }

    /// The shared expert's down projection plus the routed output, expanded
    /// into the streams.
    pub fn shared_down_hc_expand_q8_0(
        &self,
        out_hc: &mut impl Output,
        shared_out: &mut impl Output,
        w: Weight,
        in_dim: u64,
        out_dim: u64,
        shared_mid: &impl Input,
        shared_mid_q8: Option<&dyn Input>,
        routed_out: &impl Input,
        residual_hc: &impl Input,
        split: &impl Input,
        n_embd: u32,
        n_hc: u32,
    ) -> Result<()> {
        self.hc_expand(
            "shared down hc expand q8_0",
            out_hc,
            shared_out,
            w,
            in_dim,
            out_dim,
            shared_mid,
            shared_mid_q8,
            Some(routed_out),
            residual_hc,
            split,
            n_embd,
            n_hc,
        )
    }
}
