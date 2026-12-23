//! The projection routes of `executor.cpp`: activation quantization for
//! the decode GEMVs, the dense Q8_0 routes (Q8_1 vector kernels, the F16
//! WMMA GEMM, W8A8 over tiled Q8 rows), the 16-bit projections (small
//! kernels, the unquantized F16 GEMM, hipBLASLt) and the routed experts.
//! Which route runs decides the arithmetic, so every choice follows the C++
//! executor exactly.

use gufo_formats::GgmlType;
use gufo_hip::blas::{AlgoPolicy, BlasLt, Heuristic, Layout, MatmulShape, Op};
use gufo_hip::{Bf16, DeviceSlice, DeviceSliceMut, F16, IndexSlice, Launch, LaunchError, Stream};
use gufo_lora::device::LowRankRegime;
use gufo_qwen4exp_kernels as k;

use crate::config::Config;
use crate::device::{DeviceModel, Matrix};
use crate::state::{DRAFT_HEAD_ROWS, Q8tKey, Stage, VEC_BATCH};

/// Wide dense Q8_0 projections take the F16 WMMA GEMM when its 256-row
/// tiles fill the device and the K sweep keeps the F16 rows cache-resident
/// (measured per shape in the C++ executor).
const DENSE_F16_MIN_ROWS: u32 = 2048;
const DENSE_F16_MAX_COLS: u32 = 2560;
/// Token rows per routed F16 expert tile: narrow for buckets of one or two
/// 16-row tiles, wide when the mean bucket fills most of one.
pub(crate) const ROUTED_TILE_ROWS_NARROW: u32 = 16;
pub(crate) const ROUTED_TILE_ROWS_WIDE: u32 = 48;

/// A forward's failure: a launch error kept intact (graph validation
/// recaptures on a mismatch), or a message.
#[derive(Debug)]
pub(crate) enum Error {
    Launch(LaunchError, &'static str),
    Other(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Launch(e, what) => write!(f, "{what}: {e}"),
            Self::Other(message) => f.write_str(message),
        }
    }
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self::Other(message.to_string())
    }
}

impl From<gufo_hip::HipError> for Error {
    fn from(e: gufo_hip::HipError) -> Self {
        Self::Launch(LaunchError::Hip(e), "HIP")
    }
}

impl From<LaunchError> for Error {
    fn from(e: LaunchError) -> Self {
        Self::Launch(e, "launch")
    }
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

pub(crate) fn launch_error(what: &'static str) -> impl Fn(LaunchError) -> Error {
    move |e| Error::Launch(e, what)
}

/// A launch whose `supported` result must be true.
pub(crate) fn launched(
    result: std::result::Result<Launch, LaunchError>,
    what: &'static str,
) -> Result<()> {
    match result {
        Ok(Launch::Launched) => Ok(()),
        Ok(Launch::Unsupported) => Err(Error::Other(what.to_string())),
        Err(e) => Err(Error::Launch(e, what)),
    }
}

/// The C++ hipBLASLt plan choice (`BlasLt::MakePlan`): 16 heuristic results
/// without workspace, the first valid, workspace-free one that
/// `matmulIsAlgoSupported` accepts, no solution-name lookup.
struct Qwen4expPlans;

impl AlgoPolicy for Qwen4expPlans {
    fn choose(&self, ranked: &[Heuristic], workspace_capacity: usize) -> Option<usize> {
        ranked.iter().position(|h| h.is_usable(workspace_capacity) && h.workspace_bytes == 0)
    }

    fn verify_supported(&self) -> bool {
        true
    }

    fn resolve_names(&self) -> bool {
        false
    }
}

/// The hyper-connection pairs of a known geometry, down [rank, 4 x hidden]
/// and up [4 x hidden, rank] (`IsHcPair`): a llama.cpp-converted BF16
/// checkpoint keeps both in BF16.
fn is_hc_pair(m: usize, k: usize) -> bool {
    crate::config::KNOWN_GEOMETRIES.iter().any(|g| {
        let (rank, hc_dim) = (g.hc_rank as usize, 4 * g.hidden as usize);
        (m == rank && k == hc_dim) || (m == hc_dim && k == rank)
    })
}

/// Routed tile hints derived from the expert counts of a tiled batch
/// (`RouteHints`), and the column-grid hints of the tiled tier.
#[derive(Default, Clone, Copy)]
pub(crate) struct Hints {
    /// 0: no readback yet.
    pub max_rows: u32,
    /// `tile_rows` tiles (narrow batches).
    pub n_tiles: u32,
    /// Wide batches' 128-token tiles, which serve the paired gate/up and
    /// the down projections.
    pub wide_tiles: u32,
    /// A narrower batch's 128-row tiles, after its `n_tiles`: the Q6_K down
    /// projection takes only the 128-row kernel, so a row's value does not
    /// depend on the pass width (`routed_down_tiles_`, Gufo #1712).
    pub down_tiles: u32,
    pub tile_rows: u32,
    pub tile_cols: u32,
}

/// State of the routes within one forward (the C++ executor's mutable
/// members).
#[derive(Default, Clone, Copy)]
pub(crate) struct Route {
    /// Prompt arithmetic at every chunk width (`prefill_phase`).
    pub prefill: bool,
    /// The last combine wrote the next mixer's norm as F16 and tiled Q8.
    pub xn_half: bool,
    /// The last combine also wrote its norm as Q8_1 rows into this `x_q8`
    /// slot, for the next mixer's decode GEMV.
    pub xn_q8: Option<usize>,
    /// The last mixer epilogue also wrote `mixed` as Q8_1 rows into this
    /// `x_q8` slot; every other write of `mixed` clears it.
    pub mixed_q8: Option<usize>,
    /// Partial sums per inject logit the last mixer left.
    pub inject_parts: u32,
    /// The MoE epilogue is left to the combine that follows.
    pub moe_pending: bool,
    /// Set around a decode pass's MoE whose combine joins the next fused
    /// mixer: its F32 epilogue may then run in that launch (Gufo #1459,
    /// `moe_defer_ok_`).
    pub moe_defer_ok: bool,
    /// The MoE left its F32 epilogue to the combine that follows
    /// (`moe_vec_pending_`).
    pub moe_vec_pending: bool,
    /// Set during a multi-session decode batch: its mixers of up to
    /// `FUSED_MIXER_ROWS` rows take the fused launch (`batch_mixer_rows_`,
    /// Gufo #2035).
    pub batch_mixer_rows: bool,
    /// A decode batch's MoE already wrote this chunk's gated expert rows
    /// (`gate_e`) and, with `down_ready`, their down projections (`down_e`)
    /// (`gated_ready_`, `down_ready_`, Gufo #2035).
    pub gated_ready: bool,
    pub down_ready: bool,
    /// Set before an attention-side combine whose FFN combine fuses the MoE
    /// epilogue: that combine may then leave its residual update to the
    /// next one (`res_deferred`), which rereads `block_out` and
    /// `hc_defer_w`.
    pub defer_residual: bool,
    pub res_deferred: bool,
    /// A wide prefill layer may keep its residual as BF16 (`res16`): the
    /// combines read and write it there, and any other reader first
    /// expands it (`ensure_res32`). `res16_live`: `res16`, not `res`, holds
    /// the residual (`res16_ok_`, `res16_live_`, Gufo #1754).
    pub res16_ok: bool,
    pub res16_live: bool,
    /// The address of the inject weights whose partials the last combine
    /// already wrote to `inject`: the following mixer skips its inject pass.
    pub inject_fused: Option<usize>,
    /// `shexp_half` holds the shared expert's F16 SwiGLU rows.
    pub shexp_half_ready: bool,
    pub hints: Hints,
    /// A decode combine left to the next mixer's single launch.
    pub pending_combine: Option<PendingCombine>,
    /// The steering site of the write in `block_out` the next combine reads,
    /// when the pass fuses its plan's steering into the combines
    /// (`steer_`, Gufo #2070); the combine takes it.
    pub steer: Option<usize>,
}

/// A decode combine left to the next mixer's one-launch `hc_mix_q8_fused`
/// (`PendingCombine`): which mixer it norms for and the rows it updates.
/// Nothing may read `res` or `xn` before that mixer runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct PendingCombine {
    /// Device addresses of the next mixer's norm (the combine's gamma) and
    /// down projection.
    pub norm: usize,
    pub down: usize,
    /// The pass row, the residual's element offset and the inject partials
    /// the combine reads.
    pub row: usize,
    pub res_at: usize,
    pub inject_at: usize,
    pub inject_parts: u32,
    pub n: u32,
    /// The `x_q8` slot claimed for the norm's Q8_1 rows.
    pub xn_slot: usize,
    /// `block_out` is the MoE epilogue's, still to be computed from its slot
    /// rows (Gufo #1459).
    pub moe: bool,
    /// The steering site of `block_out`'s write (`PendingCombine::steer`,
    /// Gufo #2070).
    pub steer: Option<usize>,
}

impl Route {
    pub fn matrix_rows(&self, rows: u32) -> bool {
        self.prefill || rows > VEC_BATCH
    }

    pub fn expert_matrix_rows(&self, rows: u32) -> bool {
        self.prefill || rows > 4 * VEC_BATCH
    }

    /// Prefill passes wider than a vector batch take the fused projections
    /// (`WideProjections`): they round like the separate projections and win
    /// from 9 rows up, while a shorter pass (a resumed tail) reads Q8_0
    /// weights faster through the separate ones. Every prefill pass, even a
    /// tail of a few rows, keeps the BF16 residual and the paired routed
    /// expert tiles, so a prompt split at any row gives the rows of one
    /// whole pass (Gufo #1863); decode and verification batches keep their
    /// single-token arithmetic.
    pub fn wide_projections(&self, rows: u32) -> bool {
        self.prefill && rows > VEC_BATCH
    }
}

/// An activation batch quantized once for the decode GEMVs: `slot` names the
/// Q8_1 staging buffer, `None` when the batch takes the tiled routes.
pub(crate) struct Q8Input<'a> {
    pub x: DeviceSlice<'a, f32>,
    pub slot: Option<usize>,
    pub n: u32,
    pub k: u32,
}

/// Everything the routes need besides the scratch they read and write.
pub(crate) struct Ctx<'e> {
    pub stream: &'e Stream,
    /// The side stream of the overlapped prefill passes.
    pub side: &'e crate::executor::Side,
    pub model: &'e DeviceModel,
    /// The model's operator table.
    pub ops: &'static gufo_qwen4exp_kernels::Qwen4expOps,
    pub blaslt: &'e mut BlasLt,
    pub stage: &'e mut Stage,
    pub route: &'e mut Route,
    /// The widest pass (`options_.max_batch`), which route choices compare
    /// a batch with.
    pub max_batch: u32,
    /// Rows of the row set in use (`scratch_rows_`): what its staging
    /// buffers hold.
    pub scratch_rows: u32,
    /// The YaRN constants of every rope launch.
    pub yarn: crate::rope_scaling::YarnRope,
    /// Decode passes overlap the shared expert with the routed experts
    /// (`decode_overlap_`).
    pub decode_overlap: bool,
    /// Decode passes read weights ahead into the last-level cache
    /// (`decode_prefetch_`).
    pub decode_prefetch: bool,
    /// The target pass's adapter plan and state (`pass_lora_`).
    pub lora: &'e mut crate::lora::PassAdapters,
}

fn cols(w: &Matrix) -> usize {
    w.cols as usize
}

fn rows(w: &Matrix) -> usize {
    w.rows as usize
}

impl Ctx<'_> {
    pub fn config(&self) -> &Config {
        &self.model.config
    }

    pub fn matrix_rows(&self, rows: u32) -> bool {
        self.route.matrix_rows(rows)
    }

    pub fn wide_projections(&self, rows: u32) -> bool {
        self.route.wide_projections(rows)
    }

    /// Quantizes `x` for the decode GEMVs; the tiled routes quantize per
    /// call. Two slots alternate, so an input stays valid across one other
    /// quantization.
    pub fn quantize<'a>(&mut self, x: DeviceSlice<'a, f32>, n: u32, k: u32) -> Result<Q8Input<'a>> {
        if self.matrix_rows(n) {
            return Ok(Q8Input { x, slot: None, n, k });
        }
        if let Some(q) = self.held_q8(self.route.mixed_q8, x, n, k) {
            return Ok(q);
        }
        let stream = self.stream;
        let (slot, rows_q8) = self.claim_q8(n, k);
        launched(
            k::mmq_quantize_q8_1(stream, x.range(0..n as usize * k as usize), rows_q8, n, k),
            "activation quantization failed",
        )?;
        Ok(self.record_q8(slot, x, n, k))
    }

    /// Whether `w` over `n` rows takes the Q8_0 decode GEMV, which reads the
    /// Q8_1 rows of its input.
    pub fn q8_vector(&self, w: &Matrix, n: u32) -> bool {
        w.format() == GgmlType::Q8_0 && !self.matrix_rows(n)
    }

    /// The next `x_q8` slot, sized for `n` rows of `k` values, for a kernel
    /// that writes Q8_1 rows; it holds nothing until `record_q8`.
    pub fn claim_q8(&mut self, n: u32, k: u32) -> (usize, DeviceSliceMut<'_, u8>) {
        let slot = self.stage.q8_slot;
        self.stage.q8_slot ^= 1;
        self.stage.q8_src[slot] = None;
        let bytes = k::q8_1_bytes(n as usize, k as usize);
        (slot, self.stage.x_q8[slot].slice_mut(0..bytes))
    }

    /// Records that `slot` holds the Q8_1 rows of `n` rows of `k` values of
    /// `x`.
    pub fn record_q8<'a>(
        &mut self,
        slot: usize,
        x: DeviceSlice<'a, f32>,
        n: u32,
        k: u32,
    ) -> Q8Input<'a> {
        self.stage.q8_src[slot] = Some((x.address(), n, k));
        Q8Input { x, slot: Some(slot), n, k }
    }

    /// The Q8_1 rows of `x` in `slot`, if it still holds them.
    pub fn held_q8<'a>(
        &self,
        slot: Option<usize>,
        x: DeviceSlice<'a, f32>,
        n: u32,
        k: u32,
    ) -> Option<Q8Input<'a>> {
        slot.filter(|&slot| self.stage.q8_src[slot] == Some((x.address(), n, k)))
            .map(|slot| Q8Input { x, slot: Some(slot), n, k })
    }

    /// `out = w . x` over a quantized input (`Dense(w, Q8Input)`).
    pub fn dense_q(
        &mut self,
        w: &Matrix,
        q: &Q8Input<'_>,
        out: DeviceSliceMut<'_, f32>,
    ) -> Result<()> {
        if w.format() == GgmlType::Q8_0
            && let Some(slot) = q.slot
        {
            if w.cols != q.k {
                return Err("quantized input width mismatch".into());
            }
            let bytes = k::q8_1_bytes(q.n as usize, q.k as usize);
            let out = out.range(0..q.n as usize * rows(w));
            return launched(
                k::mmq_q8_dense_vec(
                    self.stream,
                    w.view(),
                    self.stage.x_q8[slot].slice(0..bytes),
                    out,
                    w.rows,
                    q.n,
                    w.cols,
                ),
                "Q8_0 GEMV failed",
            );
        }
        self.dense(w, q.x, out, q.n)
    }

    /// Whether a wide dense Q8_0 projection takes the F16 WMMA GEMM.
    pub fn dense_f16_route(&self, w: &Matrix, n: u32) -> bool {
        w.format() == GgmlType::Q8_0
            && self.matrix_rows(n)
            && w.rows >= DENSE_F16_MIN_ROWS
            && w.cols <= DENSE_F16_MAX_COLS
            && w.cols as usize <= self.model.max_half_cols
    }

    /// F16 rows of `x` in `x_half`, unless it holds them already.
    pub fn prepare_half(&mut self, x: DeviceSlice<'_, f32>, rows: u32, cols: usize) -> Result<()> {
        let key = (x.address(), rows, cols, false);
        if self.stage.half_src == Some(key) {
            return Ok(());
        }
        let count = rows as usize * cols;
        k::narrow_f16(self.stream, x.range(0..count), self.stage.x_half.slice_mut(0..count), count)
            .map_err(launch_error("activation narrowing"))?;
        self.stage.half_src = Some(key);
        Ok(())
    }

    /// The Q6_K output head as the GGUF stores it when `w` is the model's
    /// output head and that is Q6_K (`DeviceModel::output_q6k`): every head
    /// row takes [`Ctx::head_q6k`] at any batch width.
    pub fn q6k_head(&self, w: &Matrix) -> Option<&'_ Matrix> {
        let head = &self.model.output;
        let q6k = self.model.output_q6k.as_ref()?;
        let same = w.view().bytes().address() == head.view().bytes().address()
            && (w.rows, w.cols, w.experts) == (head.rows, head.cols, head.experts);
        same.then_some(q6k)
    }

    /// The output head over its Q6_K rows on int8 WMMA, 32 rows per weight
    /// pass (`HeadQ6K`, Gufo #2018): every head row takes this one route at
    /// any width.
    fn head_q6k(
        &mut self,
        w: &Matrix,
        x: DeviceSlice<'_, f32>,
        mut out: DeviceSliceMut<'_, f32>,
        n: u32,
    ) -> Result<()> {
        let (m, kk) = (rows(w), cols(w));
        let mut r0 = 0;
        while r0 < n {
            let count = k::Q6K_HEAD_ROWS.min(n - r0);
            let src = x.range(r0 as usize * kk..(r0 + count) as usize * kk);
            let bytes = k::q8_1_bytes(count as usize, kk);
            let slot =
                if count <= VEC_BATCH { self.quantize(src, count, w.cols)?.slot } else { None };
            let dst = out.reborrow().range(r0 as usize * m..(r0 + count) as usize * m);
            let launch = match slot {
                Some(slot) => k::mmq_q6k_head(
                    self.stream,
                    w.view(),
                    self.stage.x_q8[slot].slice(0..bytes),
                    dst,
                    w.rows,
                    count,
                    w.cols,
                ),
                None => {
                    // Wide rows and prefill passes (which defer quantization
                    // to their tiled kernels) quantize into the head's own
                    // buffer.
                    launched(
                        k::mmq_quantize_q8_1(
                            self.stream,
                            src,
                            self.stage.head_q8.slice_mut(0..bytes),
                            count,
                            w.cols,
                        ),
                        "activation quantization failed",
                    )?;
                    k::mmq_q6k_head(
                        self.stream,
                        w.view(),
                        self.stage.head_q8.slice(0..bytes),
                        dst,
                        w.rows,
                        count,
                        w.cols,
                    )
                }
            };
            launched(launch, "Q6_K output head projection failed")?;
            r0 += count;
        }
        Ok(())
    }

    /// The target's output head (`TargetHead`, Gufo #2213): `rows` rows of
    /// the head mixer's output `x` projected into `logits` (a packed batch's
    /// through [`Ctx::dense_batch`]), then the pass's adapter update at the
    /// output head added to those FP32 logits with one decode row's
    /// arithmetic (`SmallRows`) at any width, so wide verification computes
    /// what decode does. The draft heads project through [`Ctx::dense`]
    /// directly and keep the stock head.
    pub fn target_head(
        &mut self,
        x: DeviceSlice<'_, f32>,
        mut logits: DeviceSliceMut<'_, f32>,
        rows: u32,
        packed: bool,
    ) -> Result<()> {
        let model = self.model;
        if packed {
            self.dense_batch(&model.output, x, logits.reborrow(), rows)?;
        } else {
            self.dense(&model.output, x, logits.reborrow(), rows)?;
        }
        let site = crate::lora::output_site(self.config().num_layers);
        self.lora
            .add(self.stream, site, x, logits, rows, LowRankRegime::SmallRows, None)
            .map_err(launch_error("output head adapter"))
    }

    /// `out[t] = w . x[t]` for `n` rows (`Dense(w, x, out, n)`).
    pub fn dense(
        &mut self,
        w: &Matrix,
        x: DeviceSlice<'_, f32>,
        mut out: DeviceSliceMut<'_, f32>,
        n: u32,
    ) -> Result<()> {
        if let Some(q6k) = self.q6k_head(w) {
            let q6k = q6k.clone();
            return self.head_q6k(&q6k, x, out, n);
        }
        let (m, kk) = (rows(w), cols(w));
        if w.format() == GgmlType::Q4K {
            // The draft head (`DeviceModel::set_draft_vocab`): the dense Q4_K
            // decode kernel at decode widths, which rounds every row like the
            // routed expert below at every width (Gufo #1397).
            if n <= VEC_BATCH && w.cols.is_multiple_of(256) && w.experts == 1 {
                let q = self.quantize(x, n, w.cols)?;
                let slot = q.slot.ok_or("Q4_K draft head projection failed")?;
                let bytes = k::q8_1_bytes(n as usize, kk);
                return launched(
                    k::mmq_q4k_dense_vec(
                        self.stream,
                        w.view(),
                        self.stage.x_q8[slot].slice(0..bytes),
                        out.range(0..n as usize * m),
                        w.rows,
                        n,
                        w.cols,
                    ),
                    "Q4_K draft head projection failed",
                );
            }
            // Otherwise as one routed expert: every row's logits are the same
            // at any batch width.
            if n > DRAFT_HEAD_ROWS || w.experts != 1 {
                return Err("Q4_K draft head projection failed".into());
            }
            let scratch_bytes = self.stage.mmq.len();
            return launched(
                k::mmq_moe_vec(
                    self.stream,
                    w.view(),
                    x.range(0..n as usize * kk),
                    self.stage.draft_head_ids.slice(0..n as usize),
                    out.range(0..n as usize * m),
                    w.rows,
                    w.cols,
                    n,
                    1,
                    1,
                    self.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                ),
                "Q4_K draft head projection failed",
            );
        }
        if w.format() == GgmlType::Q8_0 {
            if !self.matrix_rows(n) {
                let q = self.quantize(x, n, w.cols)?;
                return self.dense_q(w, &q, out);
            }
            // Wide batches: the F16 route for the shapes it wins, else the
            // int8 WMMA GEMM over tiled Q8 rows. Both staging buffers hold
            // the row set's rows; a wider call (the draft block folds its
            // streams into rows) runs in pieces.
            let f16 = self.dense_f16_route(w, n);
            let piece = self.scratch_rows;
            let mut r0 = 0;
            while r0 < n {
                let rows_now = piece.min(n - r0);
                let src = x.range(r0 as usize * kk..(r0 + rows_now) as usize * kk);
                let dst = out.reborrow().range(r0 as usize * m..(r0 + rows_now) as usize * m);
                if f16 {
                    self.prepare_half(src, rows_now, kk)?;
                    let half = self.stage.x_half.slice(0..rows_now as usize * kk);
                    launched(
                        k::dense_f16_gemm(
                            self.stream,
                            w.view(),
                            half,
                            dst,
                            rows_now as usize,
                            m,
                            kk,
                        ),
                        "dense F16 GEMM failed",
                    )?;
                } else {
                    let key = Q8tKey::tiled(src.address(), rows_now, kk);
                    let bytes = k::q8_tiled_bytes(rows_now as usize, kk);
                    if self.stage.q8t_src != Some(key) {
                        k::quantize_q8_tiled(
                            self.stream,
                            src,
                            self.stage.x_q8t.slice_mut(0..bytes),
                            rows_now as usize,
                            kk,
                        )
                        .map_err(launch_error("activation quantization"))?;
                        self.stage.q8t_src = Some(key);
                    }
                    launched(
                        k::w8a8_gemm(
                            self.stream,
                            w.view(),
                            self.stage.x_q8t.slice(0..bytes),
                            dst,
                            rows_now as usize,
                            m,
                            kk,
                        ),
                        "W8A8 GEMM failed",
                    )?;
                }
                r0 += piece;
            }
            return Ok(());
        }
        let x = x.range(0..n as usize * kk);
        let mut out = out.range(0..n as usize * m);
        if !self.matrix_rows(n) {
            // A BF16 projection's 12.25-bit copy: the same products from a
            // quarter fewer bytes (Gufo #2002).
            if self.small_gemm_c12(w, x, out.reborrow(), n)? {
                return Ok(());
            }
            return k::small_gemm(self.stream, w.view(), x, out, n, w.rows, w.cols)
                .map_err(launch_error("small projection"));
        }
        // Wide batches of the unquantized projections (router, alpha/beta,
        // indexer).
        let bf16 = match w.format() {
            GgmlType::Bf16 => true,
            GgmlType::F16 => false,
            _ => return Err("F32 projections of wide batches need hipBLAS SGEMM, which this port does not carry".into()),
        };
        let key = (x.address(), n, kk, bf16);
        let count = n as usize * kk;
        if self.stage.half_src != Some(key) {
            if bf16 {
                let target = self
                    .stage
                    .x_half
                    .slice_mut(0..count)
                    .cast::<Bf16>()
                    .ok_or("misaligned BF16 staging")?;
                k::narrow_bf16(self.stream, x, target, count)
                    .map_err(launch_error("activation narrowing"))?;
            } else {
                k::narrow_f16(self.stream, x, self.stage.x_half.slice_mut(0..count), count)
                    .map_err(launch_error("activation narrowing"))?;
            }
            self.stage.half_src = Some(key);
        }
        self.gemm_16(w, count, out, n, bf16)
    }

    /// `small_gemm` of `n` rows through `w`'s 12.25-bit copy
    /// (`SmallGemmC12`): false, launching nothing, without a copy or for a
    /// shape it does not take.
    pub fn small_gemm_c12(
        &self,
        w: &Matrix,
        x: DeviceSlice<'_, f32>,
        out: DeviceSliceMut<'_, f32>,
        n: u32,
    ) -> Result<bool> {
        let Some(c12) = &w.c12 else {
            return Ok(false);
        };
        let side = c12.side();
        let launch = k::small_gemm_c12(
            self.stream,
            c12.rows(),
            side,
            side.len(),
            w.format() == GgmlType::Bf16,
            x,
            out,
            n,
            w.rows,
            w.cols,
        )
        .map_err(launch_error("12.25-bit projection"))?;
        Ok(launch == Launch::Launched)
    }

    /// Row-major `out[n][m] = input[n][k] . weights[m][k]^T` over F16/BF16
    /// rows in `x_half` (`BlasLt::Gemm`).
    fn gemm_16(
        &mut self,
        w: &Matrix,
        count: usize,
        out: DeviceSliceMut<'_, f32>,
        n: u32,
        bf16: bool,
    ) -> Result<()> {
        let (m, kk) = (rows(w), cols(w));
        // Library edge tiles change the accumulation order when a token moves
        // within a batch; the router and recurrent gates keep one K reduction.
        // That holds for every F16 projection of the hidden row (router, GDN
        // alpha/beta at any expert count): library plans are chosen per token
        // count, so a row's logits would depend on its pass width
        // (`OwnF16`). The hidden widths are Flash-Next's 2560 and
        // Qwen4-35B-A3B's 2048 (`IsHiddenWidth`).
        let hidden_width = matches!(kk, 2560 | 2048);
        if !bf16 && hidden_width {
            let half = self.stage.x_half.slice(0..count);
            return launched(
                k::unquantized_f16_gemm(self.stream, w.view(), half, out, n as usize, m, kk),
                "unquantized F16 GEMM failed",
            );
        }
        // The indexer query and key projections (and a TP2 rank's halves),
        // the PLE key (4 x hidden) and value (hidden) projections, and the
        // hyper-connection pairs of a BF16 checkpoint sum in K order for
        // every token (`OwnBf16`): the library's MT32x32x64 kernel rotates
        // each 32-token tile's K loop by the tile's index, so a score
        // depended on the token's position modulo 128 in the chunk and a
        // top-k near-tie could pick another key, and the PLE rows on how
        // passes split a prompt (Gufo #1674, #1712).
        let own = (hidden_width && (matches!(m, 64 | 128 | 256 | 512) || m == 4 * kk || m == kk))
            || is_hc_pair(m, kk);
        if bf16 && own {
            let x =
                self.stage.x_half.slice(0..count).cast::<Bf16>().ok_or("misaligned BF16 rows")?;
            return launched(
                k::dense_bf16_gemm(self.stream, w.view(), x, out, n as usize, m, kk),
                "BF16 GEMM failed",
            );
        }
        let shape = MatmulShape {
            trans_a: Some(Op::T),
            trans_b: Some(Op::N),
            a: Layout::new(kk, m, kk),
            b: Layout::new(kk, n as usize, kk),
            c: Layout::new(m, n as usize, m),
            batch: None,
        };
        let weights = w.view().bytes().range(0..m * kk * 2);
        let result = if bf16 {
            let a = weights.cast::<Bf16>().ok_or("misaligned BF16 weights")?;
            let b =
                self.stage.x_half.slice(0..count).cast::<Bf16>().ok_or("misaligned BF16 rows")?;
            self.blaslt.matmul(self.stream, &shape, a, b, out, &Qwen4expPlans)
        } else {
            let a = weights.cast::<F16>().ok_or("misaligned F16 weights")?;
            let b = self.stage.x_half.slice(0..count);
            self.blaslt.matmul(self.stream, &shape, a, b, out, &Qwen4expPlans)
        };
        launched(result, "no workspace-free hipBLASLt kernel for the GEMM shape")
    }

    /// `out = (up . x) * silu(gate . x)` (`GatedDense`); `gate_scratch` is the
    /// C++ `shexp_gate`. With `down`, a wide batch leaves only the staged
    /// input form of that projection (F16 rows in `shexp_half` or tiled Q8
    /// rows in `x_q8t`); `out` then holds the gate projection. Returns the
    /// `x_q8` slot that holds the Q8_1 rows of `x`, if it quantized them.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_dense(
        &mut self,
        up: &Matrix,
        gate: &Matrix,
        x: DeviceSlice<'_, f32>,
        mut out: DeviceSliceMut<'_, f32>,
        mut gate_scratch: DeviceSliceMut<'_, f32>,
        shexp_half: Option<DeviceSliceMut<'_, F16>>,
        n: u32,
        down: Option<&Matrix>,
        inputs: crate::lora::SharedInputs,
    ) -> Result<Option<usize>> {
        // Decode and verification share one fused projection and activation.
        // A gate or up update lands before the activation, so such a layer
        // takes the separate projections in both (Gufo #2040).
        if !self.matrix_rows(n)
            && !inputs.any()
            && up.format() == GgmlType::Q8_0
            && gate.format() == GgmlType::Q8_0
            && up.rows == gate.rows
            && up.cols == gate.cols
        {
            let q = self.quantize(x, n, up.cols)?;
            let slot = q.slot.ok_or("gated projection without quantized rows")?;
            let bytes = k::q8_1_bytes(n as usize, up.cols as usize);
            let out = out.range(0..n as usize * rows(up));
            launched(
                k::mmq_q8_gated_dense_vec(
                    self.stream,
                    up.view(),
                    gate.view(),
                    self.stage.x_q8[slot].slice(0..bytes),
                    out,
                    up.rows,
                    n,
                    up.cols,
                ),
                "gated Q8_0 GEMV failed",
            )?;
            return Ok(Some(slot));
        }
        // Swiglu is in place over its first operand.
        self.dense(gate, x, out.reborrow(), n)?;
        self.dense(up, x, gate_scratch.reborrow(), n)?;
        let regime = crate::lora::regime(self.matrix_rows(n));
        if let Some(site) = inputs.gate {
            self.lora
                .add(self.stream, site, x, out.reborrow(), n, regime, None)
                .map_err(launch_error("shared expert gate adapter"))?;
        }
        if let Some(site) = inputs.up {
            self.lora
                .add(self.stream, site, x, gate_scratch.reborrow(), n, regime, None)
                .map_err(launch_error("shared expert up adapter"))?;
        }
        let count = n as usize * rows(up);
        if let Some(down) = down
            && down.cols == up.rows
            && self.matrix_rows(n)
            && n <= self.max_batch
        {
            if self.dense_f16_route(down, n) {
                // A private F16 buffer: `x_half` keeps the routed experts'
                // token rows.
                let shexp_half = shexp_half.ok_or("shared expert F16 rows missing")?;
                k::swiglu_half(
                    self.stream,
                    out.as_const().range(0..count),
                    gate_scratch.as_const().range(0..count),
                    shexp_half.range(0..count),
                    count,
                )
                .map_err(launch_error("SwiGLU"))?;
                self.route.shexp_half_ready = true;
                return Ok(None);
            }
            if down.format() == GgmlType::Q8_0 {
                let bytes = k::q8_tiled_bytes(n as usize, rows(up));
                let result = k::swiglu_q8_tiled(
                    self.stream,
                    out.as_const().range(0..count),
                    gate_scratch.as_const().range(0..count),
                    self.stage.x_q8t.slice_mut(0..bytes),
                    n as usize,
                    rows(up),
                )
                .map_err(launch_error("SwiGLU"))?;
                if result == Launch::Launched {
                    self.stage.q8t_src = Some(Q8tKey::tiled(out.address(), n, rows(up)));
                    return Ok(None);
                }
            }
        }
        k::swiglu(self.stream, out.range(0..count), gate_scratch.as_const().range(0..count), count)
            .map_err(launch_error("SwiGLU"))?;
        Ok(None)
    }

    /// The column-grid hints of the tiled tier: the largest bucket and the
    /// tile width fitted to the counts, or the token count with a tile near
    /// twice the mean bucket before any readback (`RoutedHints`).
    pub fn routed_hints(&self, w: &Matrix, n: u32) -> (u32, u32) {
        let h = &self.route.hints;
        if h.max_rows > 0 {
            return (h.max_rows, h.tile_cols);
        }
        (n, routed_tile_cols(n, self.config().num_experts_used, w.experts))
    }

    /// Routed projection `out[t][s] = W[ids[t][s]] . x[t]` (`Experts`).
    #[allow(clippy::too_many_arguments)]
    pub fn experts(
        &mut self,
        w: &Matrix,
        x: DeviceSlice<'_, f32>,
        ids: IndexSlice<'_>,
        out: DeviceSliceMut<'_, f32>,
        n_rows: u32,
        n_used: u32,
        n_tokens: u32,
    ) -> Result<()> {
        // The vector entries loop over column chunks, so the decode down
        // projection (top-k rows, one expert each) stays on them; verification
        // keeps the decode quantization even past 32 slot rows.
        let tiled = (self.route.prefill || n_rows > 4 * VEC_BATCH) && self.matrix_rows(n_tokens);
        let (m, kk) = (w.rows, w.cols);
        let x = x.range(0..n_rows as usize * cols(w));
        let out = out.range(0..(n_rows * n_used) as usize * rows(w));
        let scratch_bytes = self.stage.mmq.len();
        let result = if tiled {
            let (max_rows, tile_cols) = self.routed_hints(w, n_tokens);
            k::mmq_moe_tiled(
                self.stream,
                w.view(),
                x,
                ids,
                out,
                m,
                kk,
                n_rows,
                w.experts,
                n_used,
                max_rows,
                tile_cols,
                self.stage.mmq.as_mut_slice(),
                scratch_bytes,
            )
        } else {
            k::mmq_moe_vec(
                self.stream,
                w.view(),
                x,
                ids,
                out,
                m,
                kk,
                n_rows,
                w.experts,
                n_used,
                self.stage.mmq.as_mut_slice(),
                scratch_bytes,
            )
        };
        launched(result, "expert GEMM failed")
    }

    /// Routed gate/up projections followed by SwiGLU (`GatedExperts`); `up_e`
    /// takes the up projection when the two run separately. `x_q8` names an
    /// `x_q8` slot that may still hold the Q8_1 rows of `x` (the shared
    /// expert's): the vector projection then skips its own quantization.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_experts(
        &mut self,
        a: &Matrix,
        b: &Matrix,
        x: DeviceSlice<'_, f32>,
        ids: IndexSlice<'_>,
        mut out: DeviceSliceMut<'_, f32>,
        mut up_e: DeviceSliceMut<'_, f32>,
        n_tokens: u32,
        n_used: u32,
        x_q8: Option<usize>,
    ) -> Result<()> {
        let same_shape = a.format() == b.format()
            && a.rows == b.rows
            && a.cols == b.cols
            && a.experts == b.experts;
        let (m, kk) = (a.rows, a.cols);
        let count = (n_tokens * n_used) as usize * rows(a);
        let scratch_bytes = self.stage.mmq.len();
        let xs = x.range(0..n_tokens as usize * cols(a));
        if !self.matrix_rows(n_tokens)
            && n_used <= 32
            && same_shape
            && matches!(a.format(), GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
        {
            let result = match self.held_q8(x_q8, xs, n_tokens, kk).and_then(|q| q.slot) {
                Some(slot) => k::mmq_q8_moe_gated_vec(
                    self.stream,
                    a.view(),
                    b.view(),
                    self.stage.x_q8[slot].slice(0..k::q8_1_bytes(n_tokens as usize, kk as usize)),
                    ids,
                    out.range(0..count),
                    m,
                    kk,
                    n_tokens,
                    a.experts,
                    n_used,
                    self.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                ),
                None => k::mmq_moe_gated_vec(
                    self.stream,
                    a.view(),
                    b.view(),
                    xs,
                    ids,
                    out.range(0..count),
                    m,
                    kk,
                    n_tokens,
                    a.experts,
                    n_used,
                    self.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                ),
            };
            return launched(result, "gated expert vector projection failed");
        }
        if !self.route.expert_matrix_rows(n_tokens) && same_shape {
            launched(
                k::mmq_moe_vec_pair(
                    self.stream,
                    a.view(),
                    b.view(),
                    xs,
                    ids,
                    out.reborrow().range(0..count),
                    up_e.reborrow().range(0..count),
                    m,
                    kk,
                    n_tokens,
                    a.experts,
                    n_used,
                    self.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                ),
                "expert vector pair GEMM failed",
            )?;
        } else if same_shape && a.format() == GgmlType::Q4K {
            // The wide Q4_K path shares its gather and tiled quantization.
            let (max_rows, tile_cols) = self.routed_hints(a, n_tokens);
            launched(
                k::mmq_q4k_moe_pair_tiled(
                    self.stream,
                    a.view(),
                    b.view(),
                    xs,
                    ids,
                    out.reborrow().range(0..count),
                    up_e.reborrow().range(0..count),
                    m,
                    kk,
                    n_tokens,
                    a.experts,
                    n_used,
                    max_rows,
                    tile_cols,
                    self.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                ),
                "expert pair GEMM failed",
            )?;
        } else {
            self.experts(a, x, ids, out.reborrow(), n_tokens, n_used, n_tokens)?;
            self.experts(b, x, ids, up_e.reborrow(), n_tokens, n_used, n_tokens)?;
        }
        k::swiglu(self.stream, out.range(0..count), up_e.as_const().range(0..count), count)
            .map_err(launch_error("SwiGLU"))
    }
}

/// Column-tile width for the tiled routed GEMMs: the tile at or above twice
/// the mean bucket (`RoutedTileCols`).
pub(crate) fn routed_tile_cols(n_tokens: u32, n_used: u32, n_experts: u32) -> u32 {
    let mean = (n_tokens * n_used / n_experts.max(1)).max(1);
    let mut cols = 16;
    while cols < 80 {
        if cols >= 2 * mean {
            return cols;
        }
        cols += 16;
    }
    80
}

/// Token rows per routed F16 tile for `slots` assignments (`RoutedTileRows`).
pub(crate) fn routed_tile_rows(slots: usize, c: &Config) -> u32 {
    if slots >= 16 * c.num_experts as usize {
        ROUTED_TILE_ROWS_WIDE
    } else {
        ROUTED_TILE_ROWS_NARROW
    }
}

/// The error of a routed batch whose expert `counts` leave token slots
/// without an expert (`RouteHints`). Top-k over softmax probabilities picks
/// an expert for every slot unless a token's router logits are not finite:
/// then it picks none, and the expert GEMMs would run without that token
/// (or, for a whole pass, with no tiles at all). Names the cause rather than
/// a GEMM failure. `counts_tokens` are the token rows the counts cover: a
/// last-row catch-up reads the counts of the whole batch it follows.
pub(crate) fn unrouted_slots(
    counts: &[u32],
    n_tokens: u32,
    num_experts_used: u32,
    counts_tokens: u32,
) -> Option<String> {
    let routed: u64 = counts.iter().map(|&count| u64::from(count)).sum();
    let slots = u64::from(n_tokens) * u64::from(num_experts_used);
    (counts_tokens == n_tokens && routed != slots).then(|| {
        format!(
            "router selected no expert for {} of {slots} token slots: non-finite router logits",
            slots.wrapping_sub(routed)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::unrouted_slots;

    /// A batch whose slots all found an expert passes; one whose router
    /// logits were not finite for some tokens names them, also when no slot
    /// was routed; a catch-up row checks nothing against the counts of the
    /// batch it follows (Gufo #1399).
    #[test]
    fn unrouted_slots_name_non_finite_router_logits() {
        // 40 tokens, 8 experts each, over 4 experts.
        assert_eq!(unrouted_slots(&[100, 60, 0, 160], 40, 8, 40), None);
        assert_eq!(
            unrouted_slots(&[100, 60, 0, 152], 40, 8, 40).as_deref(),
            Some("router selected no expert for 8 of 320 token slots: non-finite router logits")
        );
        assert_eq!(
            unrouted_slots(&[0; 4], 40, 8, 40).as_deref(),
            Some("router selected no expert for 320 of 320 token slots: non-finite router logits")
        );
        assert_eq!(unrouted_slots(&[100, 60, 0, 152], 1, 8, 40), None);
        assert_eq!(unrouted_slots(&[3, 5], 1, 8, 1), None);
    }
}
