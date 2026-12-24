//! Independent sessions decoded together, a port of `batch.cpp`: the trunk
//! and the draft block share their projections across the sessions of a
//! batch while each keeps its private recurrent state, caches, positions
//! and the decode arithmetic of its own rows (at most eight). A wide copy
//! verification runs one session's longer chain the same way, in segments of
//! at most eight rows. Batches run eagerly: their shape changes with every
//! cohort.

use gufo_formats::GgmlType;
use gufo_hip::{DeviceCopy, DeviceSlice, DeviceSliceMut, DeviceTensor, Stream};
use gufo_lora::device::{DeviceLoraPlan, LowRankRegime};
use gufo_qwen4exp_kernels as k;

use crate::config::Config;
use crate::device::{Attention, Block, Linear, Matrix, Mixer, Moe};
use crate::executor::{
    Core, Executor, SEGMENT_ROWS, WIDE_ROWS, download_logits, verification_logits,
};
use crate::forward::{AttentionControl, Pass, at, at_mut};
use crate::lora::Slot;
use crate::mtp::{ARGMAX_PARTS, ArgmaxCandidate, MTP_CANDIDATES, MtpOutput};
use crate::ngram::{NgramGatherOwner, NgramHistory, hash_ngram_rows};
use crate::routes::{Ctx, Result, launch_error, launched};
use crate::state::{Q8tKey, ROLLBACK_ROWS, Session, WideSegment};

/// Sessions a batch holds.
pub const BATCH_SESSIONS: usize = 8;
/// Rows each session brings at most; also the vector kernels' width.
const DECODE_ROWS: u32 = 8;
/// The logit rows of the widest batched pass.
pub(crate) const MAX_BATCH_ROWS: u32 = BATCH_SESSIONS as u32 * DECODE_ROWS;
// A batched decode between a prefill pass's layer groups stays below the
// rows the pass parks.
const _: () = assert!(BATCH_SESSIONS * DECODE_ROWS as usize <= crate::executor::PARKED_ROWS);
// The output head's adapter update stages rows * rank floats of every packed
// head row in the adapter scratch (`TargetHead` in the SmallRows regime).
const _: () = assert!(
    BATCH_SESSIONS * DECODE_ROWS as usize * gufo_core::text::lora::TEXT_LORA_MAX_RANK as usize
        <= gufo_lora::device::LORA_SCRATCH_FLOATS
);

/// Whether the Q8_1 rows of `cols` values carry no padding blocks
/// (`UnpaddedQ8`): the producer kernels write them only then.
fn unpadded_q8(cols: u32) -> bool {
    cols.is_multiple_of(32) && k::q8_1_bytes(1, cols as usize) == cols as usize / 32 * 36
}

/// One session's chain in a trunk batch (`BatchItem`).
pub struct BatchItem<'a> {
    pub session: &'a mut Session,
    pub tokens: &'a [i32],
    /// Keeps rollback rows, as a verification forward does.
    pub speculative: bool,
}

/// One session's draft-block input (`MtpBatchItem`): kept trunk rows from
/// `hidden_row`, or with -1 (one token) the carried residual.
pub struct MtpBatchItem<'a> {
    pub session: &'a mut Session,
    pub tokens: &'a [i32],
    pub hidden_row: i32,
    /// Only the draft K/V is needed (no proposal follows): the residual is
    /// not kept.
    pub kv_only: bool,
}

/// One session's draft head (`MtpHeadItem`).
pub struct MtpHeadItem<'a> {
    pub session: &'a mut Session,
    pub output: MtpOutput<'a>,
}

/// Whether any session still runs; asks every one, as the C++ loop does.
/// Cancelled sessions keep their rows, so peers' arithmetic stays the same
/// (`AnyActive`).
fn any_active<'s>(sessions: impl Iterator<Item = &'s mut Session>) -> bool {
    sessions.fold(false, |active, s| active | !s.check_cancelled())
}

/// Disjoint views of `buffer` at ascending, non-overlapping element ranges.
fn split_rows<'a, T: DeviceCopy>(
    mut rest: DeviceSliceMut<'a, T>,
    ranges: &[(usize, usize)],
) -> Vec<DeviceSliceMut<'a, T>> {
    let mut out = Vec::with_capacity(ranges.len());
    let mut at = 0;
    for &(start, len) in ranges {
        let (_, tail) = rest.split_at(start - at);
        let (mine, tail) = tail.split_at(len);
        out.push(mine);
        rest = tail;
        at = start + len;
    }
    out
}

/// Moves `width` elements from `from * width` down to `to * width` (`to <
/// from`) within one buffer.
pub(crate) fn move_row(
    stream: &Stream,
    buffer: DeviceSliceMut<'_, f32>,
    width: usize,
    from: usize,
    to: usize,
) -> Result<()> {
    if from == to {
        return Ok(());
    }
    let (low, high) = buffer.split_at(from * width);
    stream.copy(high.as_const().range(0..width), low.range(to * width..(to + 1) * width))?;
    Ok(())
}

impl Ctx<'_> {
    /// Quantizes all rows of independent requests once into the idle
    /// prefill staging, unless it holds their Q8_1 rows already (written by
    /// their producer or an earlier projection); the vector kernels read
    /// only the rows of their tile, so a partial tile's padding stays
    /// unwritten (`QuantizeBatch`).
    fn quantize_batch(&mut self, x: DeviceSlice<'_, f32>, rows: u32, cols: u32) -> Result<()> {
        let key = Q8tKey::q8_1(x.address(), rows, cols as usize);
        if self.stage.q8t_src == Some(key) {
            return Ok(());
        }
        if !self.q8_1_rows_fit(rows, cols) {
            return Err("batched projection exceeds activation scratch".into());
        }
        self.stage.q8t_src = None;
        let used = k::q8_1_bytes(rows as usize, cols as usize);
        launched(
            k::mmq_quantize_q8_1(
                self.stream,
                x.range(0..rows as usize * cols as usize),
                self.stage.x_q8t.slice_mut(0..used),
                rows,
                cols,
            ),
            "batched activation quantization failed",
        )?;
        self.stage.q8t_src = Some(key);
        Ok(())
    }

    /// Whether `x_q8t` holds the Q8_1 rows of `rows` rows of `cols` values,
    /// padded to whole vector tiles (`Q8TiledBytes(scratch_rows_, ...)`).
    fn q8_1_rows_fit(&self, rows: u32, cols: u32) -> bool {
        let padded = rows.div_ceil(DECODE_ROWS) * DECODE_ROWS;
        k::q8_1_bytes(padded as usize, cols as usize) <= self.stage.x_q8t.len()
    }

    /// Rows of `cols`-wide activations the borrowed Q8 staging quantizes at
    /// once, in whole 32-row tiles (`Q8RowsThatFit`). A pass can hold more:
    /// the MTP in-pass prefill runs every HC stream of the prompt, 4 x 3,297
    /// rows at K = 2048 against a 4,224 x 4,096 staging.
    pub(crate) fn q8_rows_that_fit(&self, cols: u32) -> u32 {
        let (scratch_rows, max_cols) = (self.scratch_rows as usize, self.model.max_q8_cols);
        let cap = k::q8_tiled_bytes(scratch_rows, max_cols);
        let mut n = (scratch_rows * max_cols / cols as usize / 32 * 32) as u32;
        while n > 32 && k::q8_1_bytes(n as usize, cols as usize) > cap {
            n -= 32;
        }
        n.max(32)
    }

    /// `out[t] = w . x[t]` over the rows of several requests, each keeping
    /// its decode arithmetic (`DenseBatch`).
    pub fn dense_batch(
        &mut self,
        w: &Matrix,
        x: DeviceSlice<'_, f32>,
        mut out: DeviceSliceMut<'_, f32>,
        rows: u32,
    ) -> Result<()> {
        // The Q6_K output head takes its one route at every width.
        if rows <= DECODE_ROWS || self.q6k_head(w).is_some() {
            return self.dense(w, x, out, rows);
        }
        let (m, cols) = (w.rows as usize, w.cols as usize);
        if w.format() != GgmlType::Q8_0 {
            // A BF16 projection's 12.25-bit copy in groups of decode rows:
            // the decode GEMV's bytes and order for every row (Gufo #2002);
            // up to sixteen rows share one read of the copy (two tokens per
            // wave, Gufo #2035).
            if w.c12.is_some() {
                let mut done = true;
                let mut r0 = 0;
                while r0 < rows && done {
                    let n = (2 * DECODE_ROWS).min(rows - r0);
                    done = self.small_gemm_c12(
                        w,
                        x.range(r0 as usize * cols..(r0 + n) as usize * cols),
                        out.reborrow().range(r0 as usize * m..(r0 + n) as usize * m),
                        n,
                    )?;
                    r0 += n;
                }
                if done {
                    return Ok(());
                }
            }
            // The whole-pass route where it takes the shape: each row as its
            // own 1-8 row call computes it, and the small projections in
            // fuller blocks (Gufo #2018).
            let (x, mut out) = (x.range(0..rows as usize * cols), out.range(0..rows as usize * m));
            let whole = k::small_gemm_whole_rows(
                self.stream,
                w.view(),
                x,
                out.reborrow(),
                rows,
                w.rows,
                w.cols,
            )
            .map_err(launch_error("batched small GEMM"))?;
            if whole == gufo_hip::Launch::Launched {
                return Ok(());
            }
            return k::small_gemm(self.stream, w.view(), x, out, rows, w.rows, w.cols)
                .map_err(launch_error("batched small GEMM"));
        }
        // More rows than the staging quantizes at once: project them in
        // chunks that fit. Rows are independent, so the result is unchanged.
        let fit = self.q8_rows_that_fit(w.cols);
        if rows > fit {
            let mut r = 0;
            while r < rows {
                let n = fit.min(rows - r);
                self.dense_batch(
                    w,
                    x.range(r as usize * cols..(r + n) as usize * cols),
                    out.reborrow().range(r as usize * m..(r + n) as usize * m),
                    n,
                )?;
                r += fit;
            }
            return Ok(());
        }
        self.quantize_batch(x, rows, w.cols)?;
        let mut project = |ctx: &mut Self, first: u32, count: u32| -> Result<()> {
            let (a, b) = (
                k::q8_1_bytes(first as usize, cols),
                k::q8_1_bytes((first + count) as usize, cols),
            );
            launched(
                k::mmq_q8_dense_vec(
                    ctx.stream,
                    w.view(),
                    ctx.stage.x_q8t.slice(a..b),
                    out.reborrow().range(first as usize * m..(first + count) as usize * m),
                    w.rows,
                    count,
                    w.cols,
                ),
                "batched Q8 projection failed",
            )
        };
        // The HC mixer down projection: the vector kernel takes it whole
        // (`qwen4exp_mmq_q8_0_dense_vec_preq`'s [rank, 4 x hidden] routes).
        // Up to 32 rows take one launch: every width gives each row the
        // scalar projection's bytes (Gufo #2018).
        let hc_down = w.rows == self.config().hc_low_rank && w.cols == self.config().hc_dim();
        if hc_down {
            if rows <= 32 {
                return project(self, 0, rows);
            }
            let full = rows / DECODE_ROWS * DECODE_ROWS;
            project(self, 0, full)?;
            if full != rows {
                project(self, full, rows - full)?;
            }
            return Ok(());
        }
        // Every projection of at least 256 rows takes the integer matrix
        // tiles in one launch per 32 rows: 8-row launches re-read the
        // weights each time (2560 x 6144 at 24 rows: 118 against 174 us,
        // cold). Three matrix tiles help 33-48 rows of the wide K=hidden
        // projections; four tiles cost more than two 32-row launches. The
        // matrix tiles keep each row's vector arithmetic.
        let matrix = w.rows >= 256;
        let chunk = if !matrix {
            DECODE_ROWS
        } else if w.cols == self.config().hidden_size && w.rows >= 8192 && rows > 32 && rows <= 48 {
            48
        } else {
            32
        };
        // Whole 32-row groups in one launch: the matrix tiles keep each row's
        // arithmetic, and one launch reads the weights once.
        if chunk == 32 && rows >= 64 {
            let full = rows / 32 * 32;
            project(self, 0, full)?;
            if full != rows {
                project(self, full, rows - full)?;
            }
            return Ok(());
        }
        let mut r = 0;
        while r < rows {
            project(self, r, chunk.min(rows - r))?;
            r += chunk;
        }
        Ok(())
    }
}

impl Pass<'_> {
    /// The mixer of `m` over all rows with the scalar epilogue of a decode
    /// request (`HcMixBatch`); without `normed` its norm of `res` first.
    /// Every request holds at most eight rows, so each keeps its scalar
    /// epilogue and reductions however wide the batch is. The producers
    /// write the Q8_1 rows their Q8_0 projections read: up to eight rows in
    /// an `x_q8` slot, wider batches in `x_q8t`, which `quantize_batch` then
    /// reuses (the norm's rows from `combine_batch`, the activation's and
    /// the epilogue's from here).
    pub fn hc_mix_batch(
        &mut self,
        m: &Mixer,
        normed: bool,
        with_inject: bool,
        rows: u32,
    ) -> Result<()> {
        let c = self.ctx.config().clone();
        let w = self.w;
        let stream = self.ctx.stream;
        self.ctx.route.xn_half = false;
        // `mixed` is rewritten below.
        self.ctx.route.mixed_q8 = None;
        let xn_q8 = self.ctx.route.xn_q8.take().filter(|_| normed);
        if !normed {
            self.ctx.stage.q8t_src = None;
            k::rms_norm_rows(
                stream,
                at(&self.s.res, 0),
                m.norm.view(),
                at_mut(&mut self.s.xn, 0),
                rows,
                c.hc_dim(),
                c.hc_count,
                c.rms_eps,
            )
            .map_err(launch_error("mixer norm"))?;
        }
        match self
            .ctx
            .held_q8(xn_q8, at(&self.s.xn, 0), rows, m.down.cols)
            .filter(|_| rows <= DECODE_ROWS)
        {
            // The combine left the Q8_1 rows of the norm.
            Some(q) => self.ctx.dense_q(&m.down, &q, at_mut(&mut self.s.lo, 0))?,
            None => {
                self.ctx.dense_batch(&m.down, at(&self.s.xn, 0), at_mut(&mut self.s.lo, 0), rows)?
            }
        }
        let count = rows as usize * w.lo;
        let scale = 1.0 / c.hc_count as f32;
        // The activation writes the up projection's Q8_1 rows.
        let mut up_done = false;
        if m.up.format() == GgmlType::Q8_0
            && m.up.cols == c.hc_low_rank
            && m.up.cols.is_multiple_of(32)
        {
            if rows <= DECODE_ROWS {
                let (slot, rows_q8) = self.ctx.claim_q8(rows, m.up.cols);
                let launch = k::silu_scale_q8_1(
                    stream,
                    at_mut(&mut self.s.lo, 0).range(0..count),
                    scale,
                    rows_q8,
                    rows,
                    m.up.cols,
                )
                .map_err(launch_error("mixer activation"))?;
                if launch == gufo_hip::Launch::Launched {
                    let q = self.ctx.record_q8(slot, at(&self.s.lo, 0), rows, m.up.cols);
                    self.ctx.dense_q(&m.up, &q, self.s.phase.slice_mut(self.s.hc_gate.at(0)))?;
                    up_done = true;
                }
            } else if self.ctx.q8_1_rows_fit(rows, m.up.cols) {
                let bytes = k::q8_1_bytes(rows as usize, m.up.cols as usize);
                let launch = k::silu_scale_q8_1(
                    stream,
                    at_mut(&mut self.s.lo, 0).range(0..count),
                    scale,
                    self.ctx.stage.x_q8t.slice_mut(0..bytes),
                    rows,
                    m.up.cols,
                )
                .map_err(launch_error("mixer activation"))?;
                if launch == gufo_hip::Launch::Launched {
                    let lo = at(&self.s.lo, 0);
                    self.ctx.stage.q8t_src =
                        Some(Q8tKey::q8_1(lo.address(), rows, m.up.cols as usize));
                    self.ctx.dense_batch(
                        &m.up,
                        lo,
                        self.s.phase.slice_mut(self.s.hc_gate.at(0)),
                        rows,
                    )?;
                    up_done = true;
                }
            }
        }
        if !up_done {
            k::silu_scale(stream, at_mut(&mut self.s.lo, 0).range(0..count), scale, count)
                .map_err(launch_error("mixer activation"))?;
            self.ctx.dense_batch(
                &m.up,
                at(&self.s.lo, 0),
                self.s.phase.slice_mut(self.s.hc_gate.at(0)),
                rows,
            )?;
        }
        let inject_w = if with_inject { m.inject.as_ref() } else { None };
        let fused = inject_w.and_then(|i| i.floats());
        let separate_inject = inject_w.is_some() && fused.is_none();
        self.ctx.stage.q8t_src = None;
        self.ctx.stage.half_src = None;
        let hidden = c.hidden_size;
        let unpadded = unpadded_q8(hidden);
        let mut mixed_done = false;
        if unpadded && rows <= DECODE_ROWS {
            // Decode-sized projections read the epilogue's exact Q8_1 rows.
            let rows_slot = self.mix_rows(fused, 0, rows, hidden, c.hc_count)?;
            mixed_done = rows_slot.is_some();
            self.ctx.route.mixed_q8 = rows_slot;
        } else if unpadded && !separate_inject && self.ctx.q8_1_rows_fit(rows, hidden) {
            // Wider batches: the shared projections of `mixed` reuse these
            // rows; a separate inject projection would replace them first.
            let bytes = k::q8_1_bytes(rows as usize, hidden as usize);
            let (xn, gate) = (at(&self.s.xn, 0), self.s.phase.slice(self.s.hc_gate.at(0)));
            let mixed = at_mut(&mut self.s.mixed, 0);
            let rows_q8 = self.ctx.stage.x_q8t.slice_mut(0..bytes);
            let launch = match fused {
                Some(iw) => k::hc_mix_epilogue_inject_q8_1(
                    stream,
                    xn,
                    gate,
                    iw,
                    mixed,
                    at_mut(&mut self.s.inject, 0),
                    rows_q8,
                    rows,
                    hidden,
                    c.hc_count,
                ),
                None => k::hc_mix_epilogue_q8_1(
                    stream, xn, gate, mixed, rows_q8, rows, hidden, c.hc_count,
                ),
            }
            .map_err(launch_error("mixer epilogue"))?;
            if launch == gufo_hip::Launch::Launched {
                let mixed = at(&self.s.mixed, 0).address();
                self.ctx.stage.q8t_src = Some(Q8tKey::q8_1(mixed, rows, hidden as usize));
                mixed_done = true;
            }
        }
        if !mixed_done {
            let (xn, gate) = (at(&self.s.xn, 0), self.s.phase.slice(self.s.hc_gate.at(0)));
            let mixed = at_mut(&mut self.s.mixed, 0);
            match fused {
                Some(iw) => k::hc_mix_epilogue_inject(
                    stream,
                    xn,
                    gate,
                    iw,
                    mixed,
                    at_mut(&mut self.s.inject, 0),
                    rows,
                    hidden,
                    c.hc_count,
                ),
                None => k::hc_mix_epilogue(stream, xn, gate, mixed, rows, hidden, c.hc_count),
            }
            .map_err(launch_error("mixer epilogue"))?;
        }
        self.ctx.route.inject_parts = if fused.is_some() { k::inject_parts(hidden) } else { 1 };
        if let Some(iw) = inject_w.filter(|_| separate_inject) {
            self.ctx.dense_batch(iw, at(&self.s.xn, 0), at_mut(&mut self.s.inject, 0), rows)?;
        }
        Ok(())
    }

    /// Residual update with the decode arithmetic (`CombineBatch`). With
    /// `gamma` the norm also lands as Q8_1 rows for the next mixer's down
    /// projection: up to eight rows in an `x_q8` slot, wider batches in
    /// `x_q8t`.
    pub fn combine_batch(&mut self, gamma: Option<&DeviceTensor<f32>>, rows: u32) -> Result<()> {
        let c = self.ctx.config().clone();
        let stream = self.ctx.stream;
        let hc = c.hc_dim();
        // `xn` is rewritten below (`DropReadyQ8`).
        self.ctx.route.xn_q8 = None;
        self.ctx.route.mixed_q8 = None;
        self.ctx.route.pending_combine = None;
        self.ctx.stage.q8t_src = None;
        let parts = self.ctx.route.inject_parts;
        if let Some(gamma) = gamma.filter(|_| unpadded_q8(hc)) {
            if rows <= DECODE_ROWS {
                let (slot, rows_q8) = self.ctx.claim_q8(rows, hc);
                let launch = k::hc_combine_q8_1(
                    stream,
                    at_mut(&mut self.s.res, 0),
                    at(&self.s.block_out, 0),
                    at(&self.s.inject, 0),
                    parts,
                    gamma.view(),
                    at_mut(&mut self.s.xn, 0),
                    rows_q8,
                    rows,
                    c.hidden_size,
                    c.hc_count,
                    c.rms_eps,
                    None,
                    0.0,
                    false,
                )
                .map_err(launch_error("combine"))?;
                if launch == gufo_hip::Launch::Launched {
                    self.ctx.record_q8(slot, at(&self.s.xn, 0), rows, hc);
                    self.ctx.route.xn_q8 = Some(slot);
                    return Ok(());
                }
            } else if self.ctx.q8_1_rows_fit(rows, hc) {
                let bytes = k::q8_1_bytes(rows as usize, hc as usize);
                let launch = k::hc_combine_q8_1(
                    stream,
                    at_mut(&mut self.s.res, 0),
                    at(&self.s.block_out, 0),
                    at(&self.s.inject, 0),
                    parts,
                    gamma.view(),
                    at_mut(&mut self.s.xn, 0),
                    self.ctx.stage.x_q8t.slice_mut(0..bytes),
                    rows,
                    c.hidden_size,
                    c.hc_count,
                    c.rms_eps,
                    None,
                    0.0,
                    false,
                )
                .map_err(launch_error("combine"))?;
                if launch == gufo_hip::Launch::Launched {
                    let xn = at(&self.s.xn, 0).address();
                    self.ctx.stage.q8t_src = Some(Q8tKey::q8_1(xn, rows, hc as usize));
                    return Ok(());
                }
            }
        }
        k::hc_combine(
            stream,
            at_mut(&mut self.s.res, 0),
            at(&self.s.block_out, 0),
            at(&self.s.inject, 0),
            parts,
            gamma.map(DeviceTensor::view),
            at_mut(&mut self.s.xn, 0),
            rows,
            c.hidden_size,
            c.hc_count,
            c.rms_eps,
            true,
            None,
            0.0,
            false,
        )
        .map_err(launch_error("combine"))
    }

    /// The shared expert's gated projection over all rows into `shexp_up`
    /// (`GatedDenseBatch`).
    fn gated_dense_batch(&mut self, up: &Matrix, gate: &Matrix, rows: u32) -> Result<()> {
        // A gate or up update takes `gated_dense`'s separate projections, as
        // decode does (Gufo #2040).
        let inputs = self.shared_inputs();
        let q8 = !inputs.any()
            && up.format() == GgmlType::Q8_0
            && gate.format() == GgmlType::Q8_0
            && up.rows == gate.rows
            && up.cols == gate.cols;
        // More rows than the staging quantizes at once: chunks that fit
        // (`Q8RowsThatFit`), each with its own rows.
        let fit = if q8 { self.ctx.q8_rows_that_fit(up.cols) } else { rows };
        let mut first = 0;
        while first < rows {
            let n = fit.min(rows - first);
            self.gated_dense_rows(up, gate, q8, first, n, inputs)?;
            first += fit;
        }
        Ok(())
    }

    /// `gated_dense_batch` over rows `[first, first + rows)` of `mixed`.
    fn gated_dense_rows(
        &mut self,
        up: &Matrix,
        gate: &Matrix,
        q8: bool,
        first: u32,
        rows: u32,
        inputs: crate::lora::SharedInputs,
    ) -> Result<()> {
        let w = self.w;
        let cols = up.cols as usize;
        if q8 {
            let x = at(&self.s.mixed, first as usize * cols);
            self.ctx.quantize_batch(x, rows, up.cols)?;
        }
        let mut r = 0;
        while r < rows {
            let n = DECODE_ROWS.min(rows - r);
            let row = first + r;
            let out_at = row as usize * up.rows as usize;
            if q8 {
                let (a, b) =
                    (k::q8_1_bytes(r as usize, cols), k::q8_1_bytes((r + n) as usize, cols));
                launched(
                    k::mmq_q8_gated_dense_vec(
                        self.ctx.stream,
                        up.view(),
                        gate.view(),
                        self.ctx.stage.x_q8t.slice(a..b),
                        at_mut(&mut self.s.shexp_up, out_at)
                            .range(0..n as usize * up.rows as usize),
                        up.rows,
                        n,
                        up.cols,
                    ),
                    "batched gated Q8 projection failed",
                )?;
            } else {
                self.ctx.stage.q8t_src = None;
                self.ctx.stage.half_src = None;
                let (shexp_gate, shexp_up) = (&mut self.s.shexp_gate, &mut self.s.shexp_up);
                self.ctx.gated_dense(
                    up,
                    gate,
                    at(&self.s.mixed, row as usize * cols),
                    at_mut(shexp_up, out_at),
                    at_mut(shexp_gate, row as usize * w.shared_ff),
                    None,
                    n,
                    None,
                    inputs,
                )?;
                self.ctx.stage.q8t_src = None;
                self.ctx.stage.half_src = None;
            }
            r += DECODE_ROWS;
        }
        Ok(())
    }

    /// Router, shared and routed experts over all rows (`MoeBatch`),
    /// steered when the pass's plan steers.
    pub fn moe_batch(&mut self, m: &Moe, rows: u32) -> Result<()> {
        if rows <= DECODE_ROWS {
            return self.moe(m, rows, false);
        }
        self.moe_batch_rows(m, rows)?;
        self.steer_output(rows, true)
    }

    /// [`Pass::moe_batch`] past one chunk, without the steering.
    fn moe_batch_rows(&mut self, m: &Moe, rows: u32) -> Result<()> {
        let c = self.ctx.config().clone();
        let stream = self.ctx.stream;
        let used = c.num_experts_used;
        let slots = (rows * used) as usize;
        let (ff, hidden) = (c.expert_ff, c.hidden_size);
        // Q4_K and Q5_K (Gufo #1697: Qwen4's Q5_K layers, Flash-Next's layer
        // 2) take the wave32 split kernels past eight rows.
        let vec_experts = matches!(m.gate_exps.format(), GgmlType::Q4K | GgmlType::Q5K)
            && m.up_exps.format() == m.gate_exps.format();
        // The router, its selection and the routed kernels' groupings in one
        // launch when the experts take the vector route below (Gufo #2018,
        // `RouterBatch`).
        let (groups_len, order_len) = (k::route_groups_words(slots), k::route_order_words(slots));
        let routed = vec_experts
            && rows <= k::ROUTE_ROWS
            && m.router.rows == c.num_experts + 1
            && matches!(m.router.format(), GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
            && k::router_batch(
                stream,
                m.router.view(),
                at(&self.s.mixed, 0).range(0..(rows * m.router.cols) as usize),
                at_mut(&mut self.s.router, 0).range(0..(rows * m.router.rows) as usize),
                self.s.ids.slice_mut(0..slots),
                at_mut(&mut self.s.weights, 0),
                rows,
                m.router.rows,
                m.router.cols,
                c.num_experts,
                used,
                self.s.router_batch_state.as_mut_slice(),
                k::ROUTER_BATCH_STATE_WORDS,
                self.s.route_groups.slice_mut(0..groups_len),
                self.s.route_order.slice_mut(0..order_len),
            )
            .map_err(launch_error("batched router"))?
                == gufo_hip::Launch::Launched;
        if !routed {
            self.ctx.dense_batch(
                &m.router,
                at(&self.s.mixed, 0),
                at_mut(&mut self.s.router, 0),
                rows,
            )?;
            k::router_top_k(
                stream,
                at(&self.s.router, 0),
                c.num_experts + 1,
                self.s.ids.slice_mut(0..slots),
                at_mut(&mut self.s.weights, 0),
                rows,
                c.num_experts,
                used,
            )
            .map_err(launch_error("router"))?;
        }
        // The Q8_0 shared expert runs on the side stream beside the routed
        // experts, as in wide and prefill passes; batched passes are never
        // captured. It reads `mixed` and writes only its own scratch and
        // `x_q8t`, which the routed vector kernels below then do not read.
        // The epilogue waits for it (Gufo #2018).
        let overlap = [&m.shexp_gate, &m.shexp_up, &m.shexp_down]
            .iter()
            .all(|w| w.format() == GgmlType::Q8_0);
        let mixed_key = Q8tKey::q8_1(at(&self.s.mixed, 0).address(), rows, hidden as usize);
        // The Q8_1 rows of `mixed`, written before the fork (the mixer's
        // epilogue), feed the shared expert beside the routed gate/up; the
        // shared down projection then quantizes into its own buffer instead
        // of over them.
        let share_q8 = overlap
            && vec_experts
            && self.ctx.stage.q8t_src == Some(mixed_key)
            && m.shexp_up.cols == hidden
            && m.shexp_gate.cols == hidden
            && rows <= k::ROUTE_ROWS
            && k::q8_1_bytes(rows.div_ceil(DECODE_ROWS) as usize * 8, m.shexp_down.cols as usize)
                <= self.ctx.stage.moe_side_q8.len();
        let shared_lora = [Slot::SharedGate, Slot::SharedUp, Slot::SharedDown]
            .into_iter()
            .any(|slot| self.lora_at(slot).is_some());
        let fork = if overlap {
            let side = self.ctx.side;
            let fork = stream
                .fork(&side.stream, &side.start, &side.done)
                .map_err(|e| format!("side stream fork: {e}"))?;
            let stage = &self.ctx.stage;
            let (lent, own) = if share_q8 {
                (Some(stage.x_q8t.allocation()), stage.moe_side_q8.allocation())
            } else {
                (None, stage.x_q8t.allocation())
            };
            fork.lend(self.s.mixed.allocation())
                .and_then(|()| lent.map_or(Ok(()), |x_q8t| fork.lend(x_q8t)))
                .and_then(|()| {
                    [
                        self.s.shexp_up.allocation(),
                        self.s.shexp_gate.allocation(),
                        self.s.shexp_half.allocation(),
                        self.s.shexp_out.allocation(),
                        own,
                    ]
                    .into_iter()
                    // The shared expert's adapter updates take the rank
                    // scratch on the side.
                    .chain(shared_lora.then(|| self.ctx.lora.scratch_allocation()).flatten())
                    .try_for_each(|memory| fork.hand_over(memory))
                })
                .map_err(|e| format!("side stream fork: {e}"))?;
            self.ctx.stream = &side.stream;
            Some(fork)
        } else {
            None
        };
        let shared = self.shared_expert_batch(m, rows, share_q8, mixed_key);
        self.ctx.stream = stream;
        shared?;
        if vec_experts {
            // Expert weights shared across requests, with the scalar Q8
            // activations and reduction of each; the Q8_1 rows of `mixed`
            // its mixer left serve when still staged and not the side's.
            let scratch_bytes = self.ctx.stage.mmq.len();
            let mixed = at(&self.s.mixed, 0).range(0..rows as usize * hidden as usize);
            let staged = (fork.is_none() || share_q8) && self.ctx.stage.q8t_src == Some(mixed_key);
            let x_q8 = self.ctx.stage.x_q8t.slice(0..k::q8_1_bytes(rows as usize, hidden as usize));
            let mut gate_e =
                self.s.phase.slice_mut(self.s.gate_e.at(0)).range(0..slots * ff as usize);
            let ids = self.s.ids.slice(0..slots);
            let mut gated = gufo_hip::Launch::Unsupported;
            if routed {
                gated = k::mmq_moe_gated_vec_routed(
                    stream,
                    m.gate_exps.view(),
                    m.up_exps.view(),
                    mixed,
                    staged.then_some(x_q8),
                    ids,
                    self.s.route_groups.slice_mut(0..groups_len),
                    gate_e.reborrow(),
                    ff,
                    hidden,
                    rows,
                    c.num_experts,
                    used,
                    self.ctx.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                )
                .map_err(launch_error("batched routed vector projection"))?;
            }
            if gated != gufo_hip::Launch::Launched {
                let result = if staged {
                    k::mmq_q8_moe_gated_vec(
                        stream,
                        m.gate_exps.view(),
                        m.up_exps.view(),
                        x_q8,
                        ids,
                        gate_e,
                        ff,
                        hidden,
                        rows,
                        c.num_experts,
                        used,
                        self.ctx.stage.mmq.as_mut_slice(),
                        scratch_bytes,
                    )
                } else {
                    k::mmq_moe_gated_vec(
                        stream,
                        m.gate_exps.view(),
                        m.up_exps.view(),
                        mixed,
                        ids,
                        gate_e,
                        ff,
                        hidden,
                        rows,
                        c.num_experts,
                        used,
                        self.ctx.stage.mmq.as_mut_slice(),
                        scratch_bytes,
                    )
                };
                launched(result, "batched routed vector projection failed")?;
            }
            let routed_lora = self.lora_at(Slot::RoutedDown);
            let ([gate_e], [down_e]) =
                self.s.phase.views([self.s.gate_e.at(0)], [self.s.down_e.at(0)]);
            let (gate_e, mut down_e) =
                (gate_e.range(0..slots * ff as usize), down_e.range(0..slots * hidden as usize));
            let mut down = gufo_hip::Launch::Unsupported;
            if routed {
                down = k::mmq_moe_down_vec_routed(
                    stream,
                    m.down_exps.view(),
                    gate_e,
                    self.s.ids.slice(0..slots),
                    self.s.route_order.slice_mut(0..order_len),
                    down_e.reborrow(),
                    hidden,
                    ff,
                    slots as u32,
                    c.num_experts,
                    self.ctx.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                )
                .map_err(launch_error("batched routed down projection"))?;
            }
            if down != gufo_hip::Launch::Launched {
                launched(
                    k::mmq_moe_vec(
                        stream,
                        m.down_exps.view(),
                        gate_e,
                        self.s.ids.slice(0..slots),
                        down_e.reborrow(),
                        hidden,
                        ff,
                        slots as u32,
                        c.num_experts,
                        1,
                        self.ctx.stage.mmq.as_mut_slice(),
                        scratch_bytes,
                    ),
                    "batched routed vector projection failed",
                )?;
            }
            // The request adapter's routed-down term, over `gate_e` into
            // `down_e` by `ids` (Gufo #1681, #2018).
            if let Some(site) = routed_lora {
                self.ctx
                    .lora
                    .add_indexed(
                        stream,
                        site,
                        gate_e,
                        down_e,
                        slots as u32,
                        self.s.ids.slice(0..slots),
                    )
                    .map_err(launch_error("routed expert down adapter"))?;
            }
            if let Some(fork) = fork {
                fork.join().map_err(|e| format!("side stream join: {e}"))?;
            }
            return k::moe_epilogue(
                stream,
                self.s.phase.slice(self.s.down_e.at(0)),
                at(&self.s.weights, 0),
                at(&self.s.shexp_out, 0),
                at(&self.s.router, c.num_experts as usize),
                c.num_experts + 1,
                at_mut(&mut self.s.block_out, 0),
                rows,
                used,
                hidden,
            )
            .map_err(launch_error("MoE epilogue"));
        }
        if let Some(fork) = fork {
            fork.join().map_err(|e| format!("side stream join: {e}"))?;
        }
        // Q8_0 gate/up rows take one grouped launch for each two chunks: an
        // expert several of the sixteen rows route to is read once, and each
        // slot keeps its dot and reduction. Down and the epilogue stay per
        // chunk (Gufo #2035).
        let (gate, up, down) = (&m.gate_exps, &m.up_exps, &m.down_exps);
        let q8_pairs = gate.format() == GgmlType::Q8_0
            && up.format() == GgmlType::Q8_0
            && gate.rows == ff
            && up.rows == gate.rows
            && up.cols == gate.cols
            && up.experts == gate.experts
            && used <= 32;
        // Their down rows too (one run grouping over both chunks' slots),
        // unless a request adapter updates them per chunk (Gufo #1681).
        let q8_down =
            q8_pairs && down.cols == gate.rows && self.lora_at(Slot::RoutedDown).is_none();
        let scratch_bytes = self.ctx.stage.mmq.len();
        let w = self.w;
        let mut ready_next = false;
        let mut r = 0;
        while r < rows {
            self.row = r as usize;
            self.ctx.stage.q8t_src = None;
            self.ctx.stage.half_src = None;
            self.ctx.route.xn_half = false;
            self.ctx.route.moe_pending = false;
            let mut ready = std::mem::take(&mut ready_next);
            if q8_pairs && !ready && rows - r > DECODE_ROWS {
                let n = (2 * DECODE_ROWS).min(rows - r) as usize;
                let (ids_at, slots) = (r as usize * w.used, n * w.used);
                let ([], [gate_e]) =
                    self.s.phase.views([], [self.s.gate_e.at(ids_at * w.expert_ff)]);
                let paired = k::mmq_moe_gated_vec(
                    stream,
                    gate.view(),
                    up.view(),
                    at(&self.s.mixed, r as usize * w.hidden).range(0..n * w.hidden),
                    self.s.ids.slice(ids_at..ids_at + slots),
                    gate_e.range(0..slots * w.expert_ff),
                    ff,
                    hidden,
                    n as u32,
                    gate.experts,
                    used,
                    self.ctx.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                );
                let paired = launched(paired, "batched Q8_0 gated expert projection failed");
                let paired = paired.and_then(|()| {
                    if !q8_down {
                        return Ok(());
                    }
                    let ([gate_e], [down_e]) = self.s.phase.views(
                        [self.s.gate_e.at(ids_at * w.expert_ff)],
                        [self.s.down_e.at(ids_at * w.hidden)],
                    );
                    launched(
                        k::mmq_moe_vec(
                            stream,
                            down.view(),
                            gate_e.range(0..slots * w.expert_ff),
                            self.s.ids.slice(ids_at..ids_at + slots),
                            down_e.range(0..slots * w.hidden),
                            hidden,
                            ff,
                            slots as u32,
                            down.experts,
                            1,
                            self.ctx.stage.mmq.as_mut_slice(),
                            scratch_bytes,
                        ),
                        "batched routed down projection failed",
                    )
                });
                if let Err(e) = paired {
                    self.row = 0;
                    return Err(e);
                }
                ready = true;
                ready_next = true;
            }
            self.ctx.route.gated_ready = ready;
            self.ctx.route.down_ready = ready && q8_down;
            let result = self.moe_experts(m, DECODE_ROWS.min(rows - r), None, None);
            self.ctx.route.gated_ready = false;
            self.ctx.route.down_ready = false;
            self.row = 0;
            result?;
            r += DECODE_ROWS;
        }
        self.ctx.stage.q8t_src = None;
        self.ctx.stage.half_src = None;
        self.ctx.route.xn_half = false;
        self.ctx.route.moe_pending = false;
        Ok(())
    }

    /// The shared expert of a batch's MoE on `ctx.stream`. With `share_q8`
    /// its gate/up reads the staged Q8_1 rows of `mixed` (`mixed_key`) and
    /// its down projection quantizes into `moe_side_q8`, leaving them for
    /// the routed experts.
    fn shared_expert_batch(
        &mut self,
        m: &Moe,
        rows: u32,
        share_q8: bool,
        mixed_key: Q8tKey,
    ) -> Result<()> {
        self.gated_dense_batch(&m.shexp_up, &m.shexp_gate, rows)?;
        let stage = &mut self.ctx.stage;
        if share_q8 {
            std::mem::swap(&mut stage.x_q8t, &mut stage.moe_side_q8);
            stage.q8t_src = None;
        }
        let down = self.ctx.dense_batch(
            &m.shexp_down,
            at(&self.s.shexp_up, 0),
            at_mut(&mut self.s.shexp_out, 0),
            rows,
        );
        if share_q8 {
            // The rows of `mixed` in the shared buffer are untouched.
            let stage = &mut self.ctx.stage;
            std::mem::swap(&mut stage.x_q8t, &mut stage.moe_side_q8);
            stage.q8t_src = Some(mixed_key);
        }
        down?;
        // The request adapter's shared-down term runs on the shared expert's
        // stream: it reads and writes only the shared expert's rows (Gufo
        // #2018).
        if let Some(site) = self.lora_at(Slot::SharedDown) {
            self.ctx
                .lora
                .add(
                    self.ctx.stream,
                    site,
                    at(&self.s.shexp_up, 0),
                    at_mut(&mut self.s.shexp_out, 0),
                    rows,
                    LowRankRegime::SmallRows,
                    None,
                )
                .map_err(launch_error("shared expert down adapter"))?;
        }
        Ok(())
    }
}

impl Pass<'_> {
    /// A decode batch's PLE projections, norms and gate over all `rows` at
    /// once (`PleProjectRows`, Gufo #2018, #2035); each session's [`Pass::ple`]
    /// with `projected` then runs its own convolution. Only where each
    /// session's projection takes SmallGemm's whole-pass route or the 12.25-bit
    /// copy in groups of decode rows, whose per-row arithmetic is the same at
    /// any width; false, launching nothing, otherwise. The n-gram rows are in
    /// device memory already (the C++ copies them out of host-coherent
    /// memory first: the same floats).
    fn ple_project_rows(&mut self, p: &crate::device::Ple, rows: u32) -> Result<bool> {
        let dim = self.ctx.config().ple_embedding_dim();
        // A session's `dense_q` takes `small_gemm` for these at 1-8 rows
        // outside prefill; a Q8_0 projection keeps the per-session route.
        let small = |m: &Matrix| {
            matches!(m.format(), GgmlType::F32 | GgmlType::Bf16 | GgmlType::F16)
                && m.experts == 1
                && m.cols == dim
                && m.cols.is_multiple_of(512)
        };
        if self.ctx.route.prefill || rows > k::ROUTE_ROWS || !small(&p.key) || !small(&p.value) {
            return Ok(false);
        }
        let emb = at(&self.s.ple_emb, 0).range(0..rows as usize * dim as usize);
        let key = self.s.hc_gate.at(0);
        if !project_rows(&mut self.ctx, &p.key, emb, self.s.phase.slice_mut(key), rows)? {
            return Ok(false);
        }
        if !project_rows(&mut self.ctx, &p.value, emb, at_mut(&mut self.s.block_out, 0), rows)? {
            return Ok(false);
        }
        self.ple_gate_rows(p, rows)?;
        Ok(true)
    }
}

/// `rows` rows of `x` through `w` as each row's own 1-8 row `small_gemm`
/// computes it: the 12.25-bit copy in groups of decode rows (a session's own
/// decode projects them so), else the whole-pass route. False, launching
/// nothing, where neither takes the shape.
fn project_rows(
    ctx: &mut Ctx<'_>,
    w: &Matrix,
    x: DeviceSlice<'_, f32>,
    mut out: DeviceSliceMut<'_, f32>,
    rows: u32,
) -> Result<bool> {
    let (m, cols) = (w.rows as usize, w.cols as usize);
    if w.c12.is_some() {
        let mut done = true;
        let mut r0 = 0;
        while r0 < rows && done {
            let n = DECODE_ROWS.min(rows - r0);
            done = ctx.small_gemm_c12(
                w,
                x.range(r0 as usize * cols..(r0 + n) as usize * cols),
                out.reborrow().range(r0 as usize * m..(r0 + n) as usize * m),
                n,
            )?;
            r0 += n;
        }
        if done {
            return Ok(true);
        }
    }
    let launch = k::small_gemm_whole_rows(
        ctx.stream,
        w.view(),
        x.range(0..rows as usize * cols),
        out.range(0..rows as usize * m),
        rows,
        w.rows,
        w.cols,
    )
    .map_err(launch_error("batched PLE projection"))?;
    Ok(launch == gufo_hip::Launch::Launched)
}

/// A logit row whose download waits for [`Executor::flush_deferred_rows`]
/// (`StagingRow`), which hands it over under this name.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeferredRow(usize);

/// One-row logit downloads in flight between
/// [`Executor::begin_deferred_rows`] and [`Executor::flush_deferred_rows`]
/// (`deferred_rows_`): each in a pinned row of its own, so none waits for
/// another; the rows are allocated as a batch first needs them, one per
/// session at most.
#[derive(Default)]
pub(crate) struct DeferredRows {
    active: bool,
    /// Rows `rows[..staged]` hold this window's downloads.
    staged: usize,
    rows: Vec<gufo_hip::PinnedBuffer<f32>>,
}

impl DeferredRows {
    pub(crate) fn active(&self) -> bool {
        self.active
    }

    /// Enqueues the download of `row` into the next free pinned row; `None`
    /// outside the window or with every row taken.
    pub(crate) fn stage(
        &mut self,
        stream: &Stream,
        row: DeviceSlice<'_, f32>,
    ) -> std::result::Result<Option<DeferredRow>, String> {
        if !self.active || self.staged == BATCH_SESSIONS {
            return Ok(None);
        }
        let error = |e: gufo_hip::HipError| format!("deferred logit row: {e}");
        if self.rows.len() == self.staged {
            self.rows.push(gufo_hip::PinnedBuffer::zeroed(row.len()).map_err(error)?);
        }
        stream.download_async_front(row, &mut self.rows[self.staged]).map_err(error)?;
        self.staged += 1;
        Ok(Some(DeferredRow(self.staged - 1)))
    }
}

/// Bytes of one layer's batched GatedDeltaNet descriptors (eight of them).
const GDN_SLOT_BYTES: usize = 8 * 232;

/// A decode batch's GatedDeltaNet descriptors, one slot per layer in
/// host-mapped page-locked memory (`batch_gdn_host_`), and the fused
/// launch's counters, one zeroed block per request
/// (`gdn_batch_fused_state_`, Gufo #2035).
pub(crate) struct GdnBatchBuffers {
    slots: gufo_hip::DeviceBuffer<u8>,
    fused_state: gufo_hip::DeviceBuffer<u32>,
}

/// A decode batch's attention tables, one slot per layer in host-mapped
/// page-locked memory, and its rows' split partials, selection lists and
/// counts (`AllocateBatchAttention`).
pub(crate) struct AttentionBatchBuffers {
    tables: gufo_hip::DeviceBuffer<u8>,
    partials: gufo_hip::DeviceBuffer<f32>,
    lists: gufo_hip::DeviceBuffer<u32>,
    counts: gufo_hip::DeviceBuffer<u32>,
}

/// How a decode batch runs its attention layers together
/// (`ForwardBatchImpl`'s `batch_attention`): the sessions' common context
/// size, ring capacity and side of the token budget, and the indexer blocks
/// each pools.
struct AttentionBatchPlan {
    context: u32,
    capacity: u32,
    sparse: bool,
    pools: [u32; BATCH_SESSIONS],
    pool_grid: u32,
}

/// Whether a layer's weights and the geometry take the batched attention
/// launches (`BatchAttentionLayer`): the stacked projection with 256-wide
/// heads in groups of four per KV head, four indexer heads of 128 at ratio
/// 4 and unquantized indexer projections the whole-row GEMM takes.
fn batch_attention_layer(a: &Attention, c: &Config) -> bool {
    let whole = |m: &Matrix| {
        matches!(m.format(), GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
            && m.cols == c.hidden_size
            && m.cols.is_multiple_of(512)
    };
    let (heads, kv, d) = (c.num_heads, c.num_kv_heads, c.head_dim);
    a.qkv.as_ref().is_some_and(|qkv| qkv.rows >= 2 * (heads + kv) * d)
        && d == 256
        && c.rotary_dim != 0
        && c.rotary_dim <= d
        && c.rotary_dim.is_multiple_of(2)
        && kv != 0
        && heads.is_multiple_of(kv)
        && (heads / kv).is_multiple_of(4)
        && c.compress_ratio == 4
        && c.indexer_heads == 4
        && c.indexer_head_dim == 128
        && whole(&a.indexer_k)
        && whole(&a.indexer_q)
        && a.indexer_k.rows == c.indexer_head_dim
        && a.indexer_q.rows == c.indexer_heads * c.indexer_head_dim
}

impl Core {
    fn ensure_batch_gdn(&mut self, stream: &Stream) -> Result<()> {
        if self.batch_gdn.is_none() {
            let bytes = self.model.config.num_layers as usize * GDN_SLOT_BYTES;
            let host = gufo_hip::HostMemory::pinned(bytes, true)?;
            self.batch_gdn = Some(GdnBatchBuffers {
                slots: host.into_device(stream).map_err(|(_, e)| e)?,
                fused_state: crate::state::alloc::<u32>(
                    stream,
                    BATCH_SESSIONS * k::GDN_FUSED_STATE_WORDS,
                )?,
            });
        }
        Ok(())
    }

    fn ensure_attention_batch(&mut self, stream: &Stream) -> Result<()> {
        if self.attn_batch.is_some() {
            return Ok(());
        }
        let c = &self.model.config;
        let bytes = c.num_layers as usize * k::ATTENTION_BATCH_TABLE_BYTES;
        let host = gufo_hip::HostMemory::pinned(bytes, true)?;
        let tables = host.into_device(stream).map_err(|(_, e)| e)?;
        let rows = k::ATTENTION_BATCH_ROWS as usize;
        let partials = rows
            * c.num_heads as usize
            * crate::state::ATTN_SPLITS as usize
            * (c.head_dim as usize + 2);
        let budget = (c.indexer_top_k / c.compress_ratio) as usize;
        self.attn_batch = Some(AttentionBatchBuffers {
            tables,
            partials: stream.alloc_persistent::<f32>(partials)?,
            lists: stream.alloc_persistent::<u32>(rows * budget)?,
            counts: stream.alloc_persistent::<u32>(rows)?,
        });
        Ok(())
    }

    /// Plans a decode batch's attention as one launch per kernel when every
    /// session takes the per-session decode route's batched form: all past
    /// the token budget or all before it, unscaled rotary without image
    /// positions, one context size and ring capacity (Gufo #2018, #2035).
    fn plan_attention_batch(
        &mut self,
        stream: &Stream,
        items: &[BatchItem<'_>],
        b: &BatchBody,
    ) -> Result<Option<AttentionBatchPlan>> {
        let c = &self.model.config;
        let first = &items[0].session;
        let (context, capacity, sparse) = (first.max_context, first.index_capacity, b.sparse[0]);
        if items.len() < 2 || c.compress_ratio == 0 || b.rows > k::ATTENTION_BATCH_ROWS {
            return Ok(None);
        }
        let max_blocks = context.div_ceil(c.compress_ratio).div_ceil(32) * 32;
        if b.rows as usize * max_blocks as usize + k::SELECT_SCORE_EXTRA_FLOATS
            > self.s.scores.len()
        {
            return Ok(None);
        }
        let mut plan = AttentionBatchPlan {
            context,
            capacity,
            sparse,
            pools: [0; BATCH_SESSIONS],
            pool_grid: 0,
        };
        for (i, item) in items.iter().enumerate() {
            let s = &item.session;
            let yarn = if self.dynamic_yarn { s.yarn_rope.enabled } else { self.yarn.enabled };
            // A text session's image table (no images) rotates by the
            // physical position, as none does.
            let plain = s.vision.rope().is_none() || s.vision.layout().images.is_empty();
            if b.sparse[i] != sparse
                || s.max_context != context
                || s.index_capacity != capacity
                || yarn != 0
                || !plain
            {
                return Ok(None);
            }
            plan.pools[i] = b.complete[i].saturating_sub(s.blocks);
            plan.pool_grid = plan.pool_grid.max(plan.pools[i]);
        }
        self.ensure_attention_batch(stream)?;
        Ok(Some(plan))
    }

    /// One attention layer of every session of a decode batch in one launch
    /// per kernel (`BatchAttention`). False, launching nothing, when the
    /// launcher declines.
    fn attention_batch(
        &mut self,
        stream: &Stream,
        items: &mut [BatchItem<'_>],
        b: &BatchBody,
        a: &Attention,
        il: usize,
        plan: &AttentionBatchPlan,
    ) -> Result<bool> {
        let c = self.model.config.clone();
        let w = self.widths;
        let rows = b.rows;
        let qkv = a.qkv.as_ref().ok_or("batched attention without its stacked projection")?;
        let count = items.len();
        let (mut k_cache, mut v_cache, mut ring, mut blocks) = (
            Vec::with_capacity(count),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
        );
        let (mut start_pos, mut start_bound, mut first_block, mut first_bound) = (
            Vec::with_capacity(count),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
        );
        let mut n_tokens = Vec::with_capacity(count);
        for item in items.iter_mut() {
            let n = item.tokens.len() as u32;
            let Session { attention, control, .. } = &mut *item.session;
            let cache = attention[il].as_mut().ok_or("attention layer without caches")?;
            k_cache.push(cache.k_cache.as_mut_slice());
            v_cache.push(cache.v_cache.as_mut_slice());
            ring.push(cache.index_k.as_mut_slice());
            blocks.push(cache.block_k.as_mut_slice());
            let position = control.position(n).ok_or("position not uploaded")?.view();
            start_pos.push(position.values());
            start_bound.push(position.bound());
            let first = control.blocks().view();
            first_block.push(first.values());
            first_bound.push(first.bound());
            n_tokens.push(n);
        }
        let ratio = c.compress_ratio;
        let max_blocks = plan.context.div_ceil(ratio).div_ceil(32) * 32;
        let budget = c.indexer_top_k / ratio;
        let (heads, d, iheads, idim) =
            (c.num_heads as usize, c.head_dim as usize, c.indexer_heads, c.indexer_head_dim);
        let n = rows as usize;
        let buffers = self.attn_batch.as_mut().ok_or("batched attention buffers missing")?;
        let table_bytes = k::ATTENTION_BATCH_TABLE_BYTES;
        let ([qg], [q, gate, ik, iq, mask, ctx]) = self.s.phase.views(
            [self.s.qg.at(0)],
            [
                self.s.q.at(0),
                self.s.attn_gate.at(0),
                self.s.ik.at(0),
                self.s.iq.at(0),
                self.s.mask.at(0),
                self.s.ctx.at(0),
            ],
        );
        let qg_len = (n - 1) * qkv.rows as usize + 2 * (heads + c.num_kv_heads as usize) * d;
        let mask = mask
            .range(0..n * w.mask)
            .cast::<u32>()
            .ok_or("misaligned mask view")?
            .range(0..n * self.mask_words as usize);
        let launch = k::attention_batch(
            stream,
            buffers.tables.slice_mut(il * table_bytes..(il + 1) * table_bytes),
            &mut k_cache,
            &mut v_cache,
            &mut ring,
            &mut blocks,
            &start_pos,
            &start_bound,
            &first_block,
            &first_bound,
            &n_tokens,
            &plan.pools[..count],
            count as u32,
            qg.range(0..qg_len),
            qkv.rows,
            a.q_norm.view(),
            a.k_norm.view(),
            q.range(0..n * heads * d),
            gate.range(0..n * heads * d),
            at(&self.s.mixed, 0).range(0..n * w.hidden),
            a.indexer_k.view(),
            a.indexer_q.view(),
            ik.range(0..n * idim as usize),
            iq.range(0..n * (iheads * idim) as usize),
            a.indexer_q_norm.view(),
            a.indexer_k_norm.view(),
            mask,
            self.s.scores.as_mut_slice(),
            ctx.range(0..n * heads * d),
            buffers.partials.as_mut_slice(),
            buffers.lists.slice_mut(0..n * budget as usize),
            buffers.counts.slice_mut(0..n),
            rows,
            c.num_heads,
            c.num_kv_heads,
            c.head_dim,
            c.rotary_dim,
            c.rope_theta,
            c.rms_eps,
            c.hidden_size,
            ratio,
            iheads,
            idim,
            plan.capacity,
            plan.pool_grid,
            max_blocks,
            budget,
            c.indexer_top_k,
            self.mask_words,
            plan.sparse,
            plan.context,
        )
        .map_err(launch_error("batched attention"))?;
        let launched = launch == gufo_hip::Launch::Launched;
        self.attention_batches += u64::from(launched);
        Ok(launched)
    }

    fn ensure_batch_logits(&mut self, stream: &Stream) -> Result<()> {
        // Batched passes verify at most `max_speculative` rows per session;
        // an autoregressive session's grammar rows (`max_verify`) run alone
        // (`AllocateBatch`).
        if self.batch_logits.is_none() {
            let rows = BATCH_SESSIONS * DECODE_ROWS.min(self.options.max_speculative) as usize;
            self.batch_logits =
                Some(stream.alloc_persistent::<f32>(rows * self.model.config.vocab_size as usize)?);
        }
        Ok(())
    }
}

impl Executor {
    /// Packs independent decode chains for shared projections; every chain
    /// keeps its own state and the decode arithmetic (at most eight rows).
    /// Logit rows stay in batch order until [`Executor::select_batch_logits`]
    /// (`ForwardBatch`).
    pub fn forward_batch(
        &mut self,
        items: &mut [BatchItem<'_>],
    ) -> std::result::Result<(), String> {
        self.forward_rows(items, false)
    }

    /// Verifies one session's chain of up to [`Executor::max_copy_rows`]
    /// tokens in one pass (`ForwardWide`): the shared projections read their
    /// weights once for every row, while recurrent state, attention and the
    /// PLE convolution run as consecutive segments of at most
    /// [`SEGMENT_ROWS`] rows, so every row has the arithmetic of an ordinary
    /// verification. Logit rows are selected as after
    /// [`Executor::forward_batch`], and [`Executor::rollback`] cuts the chain
    /// back to any kept prefix.
    pub fn forward_wide(
        &mut self,
        session: &mut Session,
        tokens: &[i32],
    ) -> std::result::Result<(), String> {
        self.forward_rows(&mut [BatchItem { session, tokens, speculative: true }], true)
    }

    fn forward_rows(
        &mut self,
        items: &mut [BatchItem<'_>],
        wide: bool,
    ) -> std::result::Result<(), String> {
        // Batches run between passes, on the narrow row set.
        self.core.use_narrow();
        self.core.selected = None;
        self.core.copies.rows = 0;
        let c = self.config().clone();
        let options = self.core.options;
        if items.is_empty() || items.len() > BATCH_SESSIONS {
            return Err("decode batch must contain 1..8 sessions".into());
        }
        self.core.lora.failed_rows.clear();
        // One pass applies one adapter plan (Gufo #1538). Refuse a mix
        // before any pending recurrent rows are materialized.
        let first = items[0].session.lora.as_ref();
        if items.iter().any(|item| !DeviceLoraPlan::compatible(first, item.session.lora.as_ref())) {
            return Err("decode batch mixes adapter selections".into());
        }
        // Batched GatedDeltaNet launches chain each request's recurrent state
        // as the single-request decode route does (Gufo #1550's
        // `GdnBatchItem::ring`): they take the history a chained rollback
        // left first (Gufo passes its row to the launch) and keep the chain.
        // Every other pass reads the recurrent state as it is: each
        // session's chain is applied first (`MaterializeGdn`), and they
        // store theirs.
        let chain_gdn = items.len() > 1
            && c.ssm_head_dim == 128
            && c.ssm_conv_kernel == 4
            && self.core.chains_gdn;
        for item in items.iter_mut() {
            if chain_gdn {
                item.session.materialize_gdn_history(&self.stream, &c)?;
                item.session.ensure_gdn_ring(&self.stream, &c)?;
            } else {
                self.materialize_gdn(item.session)?;
            }
        }
        // Snapshots borrowing rows the batch writes copy them out first.
        for item in items.iter() {
            let mtp_position = item.session.mtp.as_ref().map_or(0, |m| m.position);
            item.session.preserve(item.session.position, mtp_position)?;
        }
        let mut offsets = [0u32; BATCH_SESSIONS];
        let mut sparse = [false; BATCH_SESSIONS];
        let mut complete = [0u32; BATCH_SESSIONS];
        let mut rows = 0u32;
        // A wide chain is one session's; the rows it keeps for the draft
        // block bound it too.
        let widest = if wide {
            let kept = items[0].session.kept_rows(&c);
            self.max_copy_rows().min(kept.unwrap_or(WIDE_ROWS))
        } else {
            DECODE_ROWS.min(options.max_speculative)
        };
        for (i, item) in items.iter().enumerate() {
            let n = item.tokens.len() as u32;
            let s = &item.session;
            if s.owner != self.id || n == 0 || n > widest || s.position + n > s.max_context {
                return Err("invalid session or chain in decode batch".into());
            }
            let mtp_end = match &s.mtp {
                Some(mtp) if s.mtp_enabled => mtp.position + n,
                _ => 0,
            };
            s.ensure_kv(s.position + n, mtp_end)?;
            if item.tokens.iter().any(|&t| t < 0 || t as u32 >= c.vocab_size) {
                return Err("token out of range".into());
            }
            offsets[i] = rows;
            rows += n;
            let end = s.position + n;
            sparse[i] = end > c.indexer_top_k;
            complete[i] = end / c.compress_ratio;
        }
        if rows > self.core.widths.scratch_rows as u32 {
            return Err("decode batch exceeds executor capacity".into());
        }
        if !any_active(items.iter_mut().map(|i| &mut *i.session)) {
            return Ok(());
        }
        // Pages of the rows the batch writes that a checkpoint or another
        // session shares become each session's own first (Gufo #1308's
        // `BeforeWrite`).
        for item in items.iter() {
            let s = &item.session;
            if s.cancelled() {
                continue;
            }
            let end = s.position + item.tokens.len() as u32;
            s.unshare_kv(
                false,
                s.position,
                end,
                s.position,
                s.blocks,
                end / c.compress_ratio,
                s.blocks,
            )?;
        }
        for item in items.iter_mut() {
            item.session.prepare_vision(item.tokens.len() as u32)?;
        }
        let limit = options.max_verify.min(ROLLBACK_ROWS + 1);
        for item in items.iter_mut() {
            if item.speculative {
                let n = item.tokens.len() as u32;
                let depth = n.min(SEGMENT_ROWS) - 1;
                item.session.ensure_rollback(&self.stream, &c, depth, limit)?;
            }
        }
        // A wide chain's later segments roll back through the executor's
        // rows (`EnsureWideSegments`).
        let mut segments = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let s = &item.session;
            let n = item.tokens.len() as u32;
            segments.extend(Segment::split(&c, i, offsets[i], (s.position, s.blocks), n));
        }
        if wide {
            let session = &mut *items[0].session;
            let kept = rows as usize - 1;
            if session.ngram_snapshots.len() < kept {
                session.ngram_snapshots.resize(kept, NgramHistory::default());
            }
            let copies = &mut self.core.copies;
            while copies.segments.len() + 1 < segments.len() {
                copies.segments.push(WideSegment::new(&self.stream, &c, session.max_context)?);
            }
            copies.passes += 1;
            session.copy_pass = copies.passes;
        }
        self.core.ensure_batch_logits(&self.stream).map_err(|e| e.to_string())?;
        if self.core.ple_pending {
            self.core.pass(&self.stream, 0).wait_ple().map_err(|e| e.to_string())?;
        }
        if let Some(ngram) = &self.core.ngram {
            self.core.prefetch.finish(ngram);
        }
        self.core.batch_rows = 0;
        let heads = c.ple_heads as usize;
        // Each session's rows, in batch order, count for it.
        let mut owners = Vec::with_capacity(items.len());
        let mut chains = [None; BATCH_SESSIONS];
        {
            let host = self.core.host.tokens.host_mut().map_err(|e| e.to_string())?;
            for (i, item) in items.iter_mut().enumerate() {
                let s = &mut *item.session;
                owners.push(NgramGatherOwner {
                    rows: item.tokens.len() * heads,
                    counters: std::sync::Arc::clone(&s.ngram_counters),
                });
                s.mutation_epoch += 1;
                s.spec_base = s.position;
                s.spec_tokens = if item.speculative { item.tokens.len() as u32 } else { 0 };
                if chain_gdn {
                    // Each request's chain words; a flush stores the
                    // rebuilt state first.
                    let mut chain = s.chain;
                    chains[i] = Some(chain.begin(item.tokens.len() as u32));
                } else {
                    // Its verification, if any, rolls back from the
                    // rollback rows.
                    s.chain.stored();
                }
                let at = offsets[i] as usize;
                for (slot, &t) in host[at..].iter_mut().zip(item.tokens) {
                    *slot = t as u32;
                }
                if c.ple_layer.is_some() {
                    for (t, token) in item.tokens.iter().enumerate() {
                        let row = (at + t) * heads;
                        hash_ngram_rows(
                            &c,
                            &mut s.ngram,
                            std::slice::from_ref(token),
                            &mut self.core.host.ple_rows[row..row + heads],
                        );
                        if item.speculative && t + 1 < item.tokens.len() {
                            s.ngram_snapshots[t] = s.ngram;
                        }
                    }
                }
            }
        }
        if c.ple_layer.is_some() {
            let ngram = self.core.ngram.as_ref().ok_or("n-gram table is not open")?;
            if !ngram.start_read(&self.core.host.ple_rows[..rows as usize * heads], &owners) {
                return Err("batched n-gram read could not start".into());
            }
            self.core.ple_pending = true;
        }
        let body = BatchBody { offsets, sparse, complete, rows, chains, segments };
        // The pass applies the first session's plan (`PassLora`), which the
        // others share; it goes back after.
        self.core.lora.lend(items[0].session.lora.take(), false);
        let mut later = std::mem::take(&mut self.core.copies.segments);
        let result = self.core.forward_batch_body(&self.stream, items, &body, &mut later);
        self.core.copies.segments = later;
        let drained = self.stream.synchronize();
        self.core.reset_route();
        // Each row whose adapted logits are not finite fails its own lane
        // (`ReadLoraStatus`, `SelectBatchLogits`).
        let status = match (&result, &drained, self.core.lora.plan.is_some()) {
            (Ok(()), Ok(()), true) => {
                let vocab = c.vocab_size;
                let Core { lora, batch_logits, .. } = &mut self.core;
                match batch_logits.as_ref() {
                    Some(logits) => {
                        let logits = logits.slice(0..(rows * vocab) as usize);
                        lora.nonfinite_rows(&self.stream, logits, rows, vocab).map(Some)
                    }
                    None => Err("batch logits missing".into()),
                }
            }
            _ => Ok(None),
        };
        items[0].session.lora = self.core.lora.take();
        result.map_err(|e| e.to_string())?;
        drained.map_err(|e| format!("batched forward: {e}"))?;
        if let Some(failed) = status? {
            // A wide verification belongs to one session.
            if wide && failed.contains(&true) {
                return Err(crate::lora::NONFINITE_LOGITS.into());
            }
            self.core.lora.failed_rows = failed;
        }
        for (i, item) in items.iter_mut().enumerate() {
            let s = &mut *item.session;
            if s.cancelled() {
                continue;
            }
            s.position += item.tokens.len() as u32;
            s.blocks = complete[i];
            if let Some(words) = chains[i] {
                let n = item.tokens.len() as u32;
                s.chain.begin(n);
                s.chain.end(words, n, item.speculative);
            }
        }
        self.core.batch_rows = rows;
        self.core.copies.rows = if wide { rows } else { 0 };
        Ok(())
    }

    /// Makes rows `offset..offset + rows` of the last batch the verification
    /// rows and copies them into `logits` when given (`SelectBatchLogits`).
    pub fn select_batch_logits(
        &mut self,
        offset: u32,
        rows: u32,
        logits: Option<&mut [f32]>,
    ) -> std::result::Result<(), String> {
        let batch_rows = self.core.batch_rows;
        let staged = self.core.options.max_logit_rows;
        if rows == 0
            || rows > staged.max(self.core.copies.rows)
            || offset > batch_rows
            || rows > batch_rows - offset
        {
            return Err("logit rows outside the completed decode batch".into());
        }
        // A failed lane's rows still occupy their place in the batch.
        let failed = &self.core.lora.failed_rows;
        if !failed.is_empty() && failed[offset as usize..(offset + rows) as usize].contains(&true) {
            return Err(crate::lora::NONFINITE_LOGITS.into());
        }
        self.core.selected = Some(offset);
        if let Some(logits) = logits {
            let vocab = self.config().vocab_size as usize;
            let count = rows as usize * vocab;
            let Core { s, host, selected, batch_logits, .. } = &mut self.core;
            let source =
                verification_logits(*selected, batch_logits, &s.logits, vocab as u32, count);
            // The batch has completed: the download waits for nothing. The
            // pinned staging holds `max_logit_rows` rows, so a wide
            // verification's come down in pieces.
            let piece = staged as usize * vocab;
            for (i, logits) in logits[..count].chunks_mut(piece).enumerate() {
                let rows = source.range(i * piece..i * piece + logits.len());
                download_logits(&self.stream, rows, host, logits)
                    .map_err(|e| format!("batched forward: {e}"))?;
            }
        }
        Ok(())
    }

    /// [`Executor::select_batch_logits`] of the one row at `offset`: between
    /// [`Executor::begin_deferred_rows`] and [`Executor::flush_deferred_rows`]
    /// its download waits for the flush (`SelectBatchLogits` while
    /// deferring, Gufo #2018); otherwise, or with every deferred row taken,
    /// it comes down into `logits` now and this returns `None`.
    pub fn select_batch_row(
        &mut self,
        offset: u32,
        logits: &mut [f32],
    ) -> std::result::Result<Option<DeferredRow>, String> {
        self.select_batch_logits(offset, 1, None)?;
        let vocab = self.config().vocab_size;
        let Core { s, selected, batch_logits, deferred, .. } = &mut self.core;
        let row = verification_logits(*selected, batch_logits, &s.logits, vocab, vocab as usize);
        if let Some(row) = deferred.stage(&self.stream, row)? {
            return Ok(Some(row));
        }
        self.select_batch_logits(offset, 1, Some(logits))?;
        Ok(None)
    }

    /// From here until [`Executor::flush_deferred_rows`], one-row downloads
    /// of [`Executor::select_batch_row`] and [`Executor::rollback_deferred`]
    /// stay in flight instead of synchronising the stream each
    /// (`BeginDeferredRows`). Their pinned rows are their own, so a
    /// download of several rows meanwhile overwrites none of them (Gufo
    /// #2029 waits for them there instead).
    pub fn begin_deferred_rows(&mut self) {
        self.core.deferred.active = true;
        self.core.deferred.staged = 0;
    }

    /// Ends the deferral: waits for the deferred rows and hands each to
    /// `deliver` (`FlushDeferredRows`).
    pub fn flush_deferred_rows(
        &mut self,
        mut deliver: impl FnMut(DeferredRow, &[f32]),
    ) -> std::result::Result<(), String> {
        let deferred = &mut self.core.deferred;
        deferred.active = false;
        let staged = std::mem::take(&mut deferred.staged);
        for (i, row) in deferred.rows[..staged].iter().enumerate() {
            let values = row.host().map_err(|e| format!("deferred logit rows: {e}"))?;
            deliver(DeferredRow(i), values);
        }
        Ok(())
    }

    /// The greedy token and its logit of the first `predictions.len()` rows
    /// of the last batch in one launch each and one download
    /// (`BatchGreedyPredictions`): [`Executor::greedy_mtp_predictions`]'
    /// unpenalized route over every row at once. A row's argmax (the lowest
    /// index among equal finite maxima) and its gathered logit do not
    /// depend on the other rows.
    pub fn batch_greedy_predictions(
        &mut self,
        predictions: &mut [ArgmaxCandidate],
    ) -> std::result::Result<(), String> {
        let rows = predictions.len();
        if rows == 0 || rows > self.core.batch_rows as usize || rows > ARGMAX_PARTS {
            return Err("invalid batched greedy verification request".into());
        }
        let vocab = self.config().vocab_size as usize;
        let core = &mut self.core;
        let logits = core.batch_logits.as_ref().ok_or("batched logits missing")?;
        let workspace = k::mtp_candidate_workspace(vocab as u32) as usize;
        let scratch = core
            .s
            .mtp_scratch_ids
            .slice_mut(0..workspace)
            .cast::<f32>()
            .ok_or("misaligned argmax scratch")?;
        gufo_qwen_kernels::batched_argmax(
            &self.stream,
            logits.slice(0..rows * vocab),
            core.s.mtp_ids.slice_mut(0..rows),
            rows,
            vocab,
            scratch,
            workspace,
        )
        .map_err(|e| format!("batched greedy predictions: {e}"))?;
        k::gather_argmax_candidates(
            &self.stream,
            logits.slice(0..rows * vocab),
            core.s.mtp_ids.slice(0..rows),
            core.s.mtp_argmax.slice_mut(0..rows * 8),
            rows as u32,
            vocab as u32,
        )
        .map_err(|e| format!("batched greedy predictions: {e}"))?;
        self.download_argmax(predictions)
            .map_err(|e| format!("batched greedy predictions download: {e}"))
    }

    /// Short predictor chains of independent sessions with shared
    /// projections and private caches, positions and carried hidden states
    /// (`MtpForwardBatch`).
    pub fn mtp_forward_batch(
        &mut self,
        items: &mut [MtpBatchItem<'_>],
    ) -> std::result::Result<(), String> {
        self.core.use_narrow();
        let c = self.config().clone();
        let options = self.core.options;
        if !self.has_mtp() || items.is_empty() || items.len() > BATCH_SESSIONS {
            return Err("invalid MTP body batch".into());
        }
        for item in items.iter() {
            let mtp_position = item.session.mtp.as_ref().map_or(0, |m| m.position);
            item.session.preserve(item.session.position, mtp_position)?;
        }
        let mut offsets = [0u32; BATCH_SESSIONS];
        let mut final_rows = [0u32; BATCH_SESSIONS];
        let mut rows = 0u32;
        for (i, item) in items.iter().enumerate() {
            let n = item.tokens.len() as u32;
            let s = &item.session;
            let position = s.mtp.as_ref().map_or(0, |m| m.position);
            if s.owner != self.id
                || !s.mtp_enabled
                || n == 0
                || n > DECODE_ROWS
                || (item.hidden_row < 0
                    && (n != 1
                        || !s.mtp.as_ref().is_some_and(|m| m.residual_valid)
                        || item.kv_only))
                || (item.hidden_row >= 0 && item.hidden_row as u32 + n > options.max_speculative)
                || position + n > s.max_context
            {
                return Err("invalid MTP body request".into());
            }
            s.ensure_kv(s.position, position + n)?;
            if item.tokens.iter().any(|&t| t < 0 || t as u32 >= c.vocab_size) {
                return Err("MTP token out of range".into());
            }
            offsets[i] = rows;
            rows += n;
            final_rows[i] = rows - 1;
        }
        if rows > self.core.widths.scratch_rows as u32 {
            return Err("MTP body batch exceeds executor capacity".into());
        }
        if !any_active(items.iter_mut().map(|i| &mut *i.session)) {
            return Ok(());
        }
        if items.len() == 1 {
            let item = &mut items[0];
            return self.mtp_forward(
                item.session,
                item.tokens,
                item.hidden_row,
                MtpOutput { kv_only: item.kv_only, ..MtpOutput::default() },
            );
        }
        // Pages of the draft rows the batch writes that a checkpoint shares
        // become each session's own first (Gufo #1308's `BeforeWrite`).
        for item in items.iter() {
            let s = &item.session;
            if s.cancelled() {
                continue;
            }
            let (position, blocks) = s.mtp.as_ref().map_or((0, 0), |m| (m.position, m.blocks));
            let end = position + item.tokens.len() as u32;
            s.unshare_kv(true, position, end, position, blocks, end / c.compress_ratio, blocks)?;
        }
        {
            let host = self.core.host.tokens.host_mut().map_err(|e| e.to_string())?;
            for (i, item) in items.iter().enumerate() {
                for (slot, &t) in host[offsets[i] as usize..].iter_mut().zip(item.tokens) {
                    *slot = t as u32;
                }
            }
        }
        let result = self.core.mtp_batch_body(&self.stream, items, &offsets, &final_rows, rows);
        let drained = self.stream.synchronize();
        self.core.reset_route();
        result.map_err(|e| e.to_string())?;
        drained.map_err(|e| format!("batched forward: {e}"))?;
        for item in items.iter_mut() {
            let s = &mut *item.session;
            if s.cancelled() {
                continue;
            }
            let mtp = s.mtp.as_mut().ok_or("no MTP block loaded")?;
            mtp.position += item.tokens.len() as u32;
            mtp.residual_valid = !item.kv_only;
            mtp.blocks = mtp.position / c.compress_ratio;
        }
        Ok(())
    }

    /// Projects each session's carried draft residual with shared weights
    /// (`MtpHeads`).
    pub fn mtp_heads(&mut self, items: &mut [MtpHeadItem<'_>]) -> std::result::Result<(), String> {
        self.core.use_narrow();
        self.core.selected = None;
        let c = self.config().clone();
        if !self.has_mtp()
            || items.is_empty()
            || items.len() > BATCH_SESSIONS
            || items.len() > self.core.options.max_batch as usize
        {
            return Err("invalid MTP head batch".into());
        }
        for item in items.iter() {
            let s = &item.session;
            if s.owner != self.id
                || !s.mtp_enabled
                || s.mtp.as_ref().is_none_or(|m| m.position == 0 || !m.residual_valid)
                || item.output.kv_only
                || (item.output.token.is_none() && item.output.candidates.is_none())
            {
                return Err("invalid MTP head request".into());
            }
        }
        if !any_active(items.iter_mut().map(|i| &mut *i.session)) {
            return Ok(());
        }
        let model = std::sync::Arc::clone(&self.core.model);
        let head = &model
            .mtp
            .as_ref()
            .and_then(|l| l.nextn.as_ref())
            .ok_or("MTP block without its projections")?
            .head;
        if items.len() > 1 {
            self.core.ensure_batch_logits(&self.stream).map_err(|e| e.to_string())?;
        }
        let n = items.len();
        let hc = c.hc_dim() as usize;
        let cols = c.hidden_size as usize;
        let vocab = c.vocab_size as usize;
        let count = vocab.min(MTP_CANDIDATES);
        let single = n == 1;
        // Each request keeps the head it chose. A small-head row's logits
        // are the prefix rows, then the table rows, `small` wide. Small-head
        // rows go through one projection over the shared prefix, then one
        // over each request's own table; the other rows go through the full
        // head together (Gufo #1694: a mixed batch used to send every row
        // through the full head and re-project each small-head row's prefix
        // alone).
        let draft = model.draft.as_ref();
        let prefix = draft.map_or(0, |d| d.prefix.rows as usize);
        let table_rows = |item: &MtpHeadItem<'_>| {
            item.session.mtp.as_ref().and_then(|m| m.draft.as_ref()).map_or(0, |t| t.table_rows)
                as usize
        };
        let mut uses = [false; BATCH_SESSIONS];
        let mut widest_table = 0;
        for (i, item) in items.iter().enumerate() {
            uses[i] = item.output.draft_subset && self.core.uses_draft_subset(item.session);
            if uses[i] {
                widest_table = widest_table.max(table_rows(item));
            }
        }
        // Small-head rows are `small` apart; each scores its own table's
        // width.
        let small = prefix + widest_table;
        let mut subset_rows = uses.iter().filter(|&&u| u).count();
        // The prefix projection lands in the buffer's tail, then moves to
        // its rows. The buffer holds `max_speculative` vocabulary rows per
        // session (`max_logit_rows` with MTP, at least two): room for tables
        // that hold every draft extension group, so a request keeps its head
        // whatever shares the batch (Gufo #1872).
        let capacity =
            BATCH_SESSIONS * DECODE_ROWS.min(self.core.options.max_speculative) as usize * vocab;
        if subset_rows != 0 && subset_rows * (small + prefix) + (n - subset_rows) * vocab > capacity
        {
            subset_rows = 0;
        }
        let mut slot = [0usize; BATCH_SESSIONS];
        let (mut a, mut b) = (0, subset_rows);
        for (i, slot) in slot.iter_mut().enumerate().take(n) {
            let next = if subset_rows != 0 && uses[i] { &mut a } else { &mut b };
            *slot = *next;
            *next += 1;
        }
        let in_subset = |i: usize| slot[i] < subset_rows;
        let own_rows: Vec<usize> = items.iter().map(table_rows).collect();
        let rows_of = |i: usize| if in_subset(i) { prefix + own_rows[i] } else { vocab };
        let logits_at = |i: usize| {
            if single {
                slot[i] * vocab
            } else if in_subset(i) {
                slot[i] * small
            } else {
                subset_rows * small + (slot[i] - subset_rows) * vocab
            }
        };
        let result = (|| -> Result<()> {
            let core = &mut self.core;
            let stream = &self.stream;
            core.reset_route();
            for (i, item) in items.iter().enumerate() {
                let mtp = item.session.mtp.as_ref().ok_or("no MTP block loaded")?;
                k::rms_norm_rows(
                    stream,
                    mtp.h.slice(0..hc),
                    head.norm.view(),
                    at_mut(&mut core.s.xn, slot[i] * hc),
                    1,
                    c.hc_dim(),
                    c.hc_count,
                    c.rms_eps,
                )
                .map_err(launch_error("draft head norm"))?;
            }
            if single {
                // One session keeps the single-row head (`MtpHead`).
                let mut pass = core.pass(stream, 0);
                pass.hc_mix(head, 0, true, false, 1, false, false)?;
                match (draft, items[0].session.mtp.as_ref().and_then(|m| m.draft.as_ref())) {
                    (Some(draft), Some(table)) if subset_rows == 1 => {
                        // `MtpHead`'s greedy sketch route (Gufo #1459).
                        let output = &items[0].output;
                        let sketch = output.token.is_some() && output.candidates.is_none();
                        pass.draft_logits(draft, table, 0, sketch)?;
                    }
                    _ => pass.ctx.dense(
                        &model.output,
                        at(&pass.s.mixed, 0),
                        at_mut(&mut pass.s.logits, 0),
                        1,
                    )?,
                }
            } else {
                let mut logits = core.batch_logits.take().ok_or("batch logits missing")?;
                let mut pass = core.pass(stream, 0);
                let result = (|| -> Result<()> {
                    pass.hc_mix_batch(head, true, false, n as u32)?;
                    let tables = |i: usize| {
                        items[i]
                            .session
                            .mtp
                            .as_ref()
                            .and_then(|m| m.draft.as_ref())
                            .ok_or("session without a draft table")
                    };
                    if subset_rows != 0 {
                        let draft = draft.ok_or("no small draft head")?;
                        let staged = capacity - subset_rows * prefix;
                        let out = staged..staged + subset_rows * prefix;
                        // Rows that only want a greedy token read the prefix
                        // through its two-bit sketch, as one-session drafts
                        // do (Gufo #2088).
                        let greedy = (0..n).filter(|&i| in_subset(i)).all(|i| {
                            items[i].output.candidates.is_none() && items[i].output.token.is_some()
                        });
                        let sketched = greedy
                            && pass.draft_sketch_rows(
                                draft,
                                subset_rows as u32,
                                logits.slice_mut(out.clone()),
                            )?;
                        if !sketched {
                            pass.ctx.dense_batch(
                                &draft.prefix,
                                at(&pass.s.mixed, 0),
                                logits.slice_mut(out),
                                subset_rows as u32,
                            )?;
                        }
                        // Out of the tail into rows of the small head's width.
                        let (tail, rows) =
                            (staged..staged + subset_rows * prefix, 0..subset_rows * small);
                        let ([from], [to]) = logits.views([tail], [rows]);
                        stream.copy_2d(from, prefix, to, small, prefix, subset_rows)?;
                        for i in (0..n).filter(|&i| in_subset(i)) {
                            let q = pass.ctx.quantize(
                                at(&pass.s.mixed, slot[i] * cols),
                                1,
                                cols as u32,
                            )?;
                            let at_row = logits_at(i) + prefix;
                            let table = tables(i)?;
                            crate::forward::draft_table_logits(
                                &mut pass.ctx,
                                draft,
                                table,
                                &q,
                                vocab as u32,
                                logits.slice_mut(at_row..at_row + table.table_rows as usize),
                            )?;
                        }
                    }
                    if subset_rows != n {
                        let full =
                            subset_rows * small..subset_rows * small + (n - subset_rows) * vocab;
                        pass.ctx.dense_batch(
                            &model.output,
                            at(&pass.s.mixed, subset_rows * cols),
                            logits.slice_mut(full),
                            (n - subset_rows) as u32,
                        )?;
                    }
                    Ok(())
                })();
                core.batch_logits = Some(logits);
                result?;
            }
            for (i, item) in items.iter_mut().enumerate() {
                if item.session.check_cancelled() {
                    continue;
                }
                let rows = rows_of(i);
                let at_row = logits_at(i);
                let logits = if single {
                    core.s.logits.slice(0..rows)
                } else {
                    core.batch_logits
                        .as_ref()
                        .ok_or("batch logits missing")?
                        .slice(at_row..at_row + rows)
                };
                let table = item
                    .session
                    .mtp
                    .as_ref()
                    .and_then(|m| m.draft.as_ref())
                    .filter(|_| in_subset(i));
                let remap = |ids: gufo_hip::DeviceSliceMut<'_, u32>, n: u32| -> Result<()> {
                    match table {
                        Some(table) => k::remap_draft_ids(
                            stream,
                            ids,
                            n,
                            prefix as u32,
                            table.ids.slice(0..table.table_rows as usize),
                            table.table_rows,
                            c.vocab_size,
                        )
                        .map_err(launch_error("draft ID remap")),
                        None => Ok(()),
                    }
                };
                if item.output.candidates.is_some() {
                    k::mtp_top_candidates(
                        stream,
                        logits,
                        core.s.mtp_ids.as_mut_slice(),
                        core.s.mtp_scratch_ids.as_mut_slice(),
                        rows as u32,
                        k::mtp_candidate_workspace(rows as u32),
                    )
                    .map_err(launch_error("draft candidates"))?;
                    remap(core.s.mtp_ids.slice_mut(0..count), count as u32)?;
                    stream.download_async(
                        core.s.mtp_ids.slice(0..MTP_CANDIDATES + count),
                        &mut core.host.draft_candidates[i],
                    )?;
                }
                if item.output.token.is_some() {
                    // The token and its confidence (float bits) land in
                    // mtp_token[0..2].
                    k::argmax(
                        stream,
                        logits,
                        core.s.mtp_argmax.slice_mut(0..64 * 8),
                        core.s.mtp_token.slice_mut(0..1),
                        1,
                        rows as u32,
                    )
                    .map_err(launch_error("draft argmax"))?;
                    let row = core
                        .s
                        .mtp_token
                        .slice_mut(0..2)
                        .cast::<u32>()
                        .ok_or("misaligned draft token")?;
                    k::argmax_confidence(stream, logits, row, rows as u32)
                        .map_err(launch_error("draft confidence"))?;
                    let token = core
                        .s
                        .mtp_token
                        .slice_mut(0..1)
                        .cast::<u32>()
                        .ok_or("misaligned draft token")?;
                    remap(token, 1)?;
                    stream.download_async(
                        core.s.mtp_token.slice(0..2),
                        &mut core.host.draft_tokens[i],
                    )?;
                }
            }
            Ok(())
        })();
        let drained = self.stream.synchronize();
        self.core.reset_route();
        result.map_err(|e| e.to_string())?;
        drained.map_err(|e| format!("batched forward: {e}"))?;
        for (i, item) in items.iter_mut().enumerate() {
            if item.session.cancelled() {
                continue;
            }
            if let Some(token) = item.output.token.as_deref_mut() {
                let words = self.core.host.draft_tokens[i].host().map_err(|e| e.to_string())?;
                *token = words[0];
                if let Some(confidence) = item.output.confidence.as_deref_mut() {
                    *confidence = f32::from_bits(words[1] as u32);
                }
            }
            if let Some(candidates) = item.output.candidates.as_deref_mut() {
                let words = self.core.host.draft_candidates[i].host().map_err(|e| e.to_string())?;
                candidates.size = count;
                candidates.ids.copy_from_slice(&words[..MTP_CANDIDATES]);
                for (logit, &bits) in candidates.logits.iter_mut().zip(&words[MTP_CANDIDATES..]) {
                    *logit = f32::from_bits(bits);
                }
            }
        }
        Ok(())
    }
}

/// The per-session shape of one trunk batch.
struct BatchBody {
    offsets: [u32; BATCH_SESSIONS],
    sparse: [bool; BATCH_SESSIONS],
    complete: [u32; BATCH_SESSIONS],
    rows: u32,
    /// Each session's chain words when the batch chains its recurrent
    /// state ([`crate::state::Session::chain`]'s `begin`).
    chains: [Option<[u32; 4]>; BATCH_SESSIONS],
    /// Every session's rows in batch order: one segment each, several in a
    /// wide copy verification.
    segments: Vec<Segment>,
}

/// Consecutive rows of one session in a trunk batch, `offset..offset +
/// count`: they start at position `start` with `blocks` pooled indexer
/// blocks, exactly as an ordinary pass of at most [`SEGMENT_ROWS`] rows.
struct Segment {
    item: usize,
    /// The segment's number within its session's rows.
    index: usize,
    offset: usize,
    count: u32,
    start: u32,
    blocks: u32,
    sparse: bool,
    /// The blocks complete at its end.
    complete: u32,
}

impl Segment {
    /// The segments of session `item`'s `n` rows at batch row `offset`, from
    /// position `start` with `blocks` pooled blocks.
    fn split(
        c: &Config,
        item: usize,
        offset: u32,
        (start, mut blocks): (u32, u32),
        n: u32,
    ) -> impl Iterator<Item = Self> {
        let (top_k, ratio) = (c.indexer_top_k, c.compress_ratio);
        (0..n).step_by(SEGMENT_ROWS as usize).enumerate().map(move |(index, first)| {
            let count = SEGMENT_ROWS.min(n - first);
            let end = start + first + count;
            let complete = end / ratio;
            let segment = Self {
                item,
                index,
                offset: (offset + first) as usize,
                count,
                start: start + first,
                blocks,
                sparse: end > top_k,
                complete,
            };
            blocks = complete;
            segment
        })
    }
}

impl Core {
    /// Everything a trunk batch enqueues after its host preparation.
    fn forward_batch_body(
        &mut self,
        stream: &Stream,
        items: &mut [BatchItem<'_>],
        b: &BatchBody,
        wide: &mut [WideSegment],
    ) -> Result<()> {
        if !any_active(items.iter_mut().map(|i| &mut *i.session)) {
            return Ok(());
        }
        let c = self.model.config.clone();
        let model = std::sync::Arc::clone(&self.model);
        let rows = b.rows;
        self.reset_route();
        // Mixers of up to FUSED_MIXER_ROWS rows take the fused launch
        // (`BatchMixerRows`); the forward's `reset_route` clears it.
        self.route.batch_mixer_rows = true;
        let batch_gdn = items.len() > 1 && c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4;
        if batch_gdn {
            self.ensure_batch_gdn(stream)?;
        }
        for seg in &b.segments {
            let s = &mut *items[seg.item].session;
            match seg.index.checked_sub(1) {
                None => {
                    s.control.set_position(stream, seg.count, seg.start)?;
                    s.control.set_blocks(stream, seg.blocks)?;
                }
                // Later segments read their own positions.
                Some(later) => wide[later].control.set(
                    stream,
                    &c,
                    s.max_context,
                    seg.count,
                    (seg.start, seg.blocks),
                )?,
            }
        }
        stream.upload_indices_async(&mut self.host.tokens, rows as usize, &mut self.s.tokens)?;
        let token_embd = &model.token_embd;
        k::embed_tokens(
            stream,
            token_embd.view(),
            self.s.tokens.slice(0..rows as usize),
            at_mut(&mut self.s.res, 0),
            rows,
            c.hidden_size,
            c.hc_count,
            token_embd.rows,
        )
        .map_err(launch_error("token embedding"))?;
        let hc_dim = (c.hidden_size * c.hc_count) as usize;
        for (item, &offset) in items.iter().zip(&b.offsets) {
            item.session
                .vision
                .inject(
                    stream,
                    at_mut(&mut self.s.res, offset as usize * hc_dim),
                    item.session.position,
                    item.tokens.len() as u32,
                    c.hidden_size,
                    c.hc_count,
                )
                .map_err(launch_error("image injection"))?;
        }
        let w = self.widths;
        let attention_plan = self.plan_attention_batch(stream, items, b)?;
        let mut normed = false;
        for il in 0..c.num_layers as usize {
            if !any_active(items.iter_mut().map(|i| &mut *i.session)) {
                return Ok(());
            }
            let layer = &model.layers[il];
            if c.is_ple_layer(il as u32) {
                let p = layer.ple.as_ref().ok_or("PLE layer without its weights")?;
                // The projections, norms and gate are per row: one launch
                // each over the whole batch where every session would take
                // the same per-row route alone; the convolution stays per
                // session (its history).
                let projected = {
                    let mut pass = self.pass(stream, 0);
                    pass.wait_ple()?;
                    pass.upload_ple(rows)?;
                    pass.ple_project_rows(p, rows)?
                };
                for seg in &b.segments {
                    let item = &mut items[seg.item];
                    let s = &mut *item.session;
                    if s.cancelled() {
                        continue;
                    }
                    let history = s.ple_history.as_mut().ok_or("PLE layer without its history")?;
                    let rollback = match seg.index.checked_sub(1) {
                        None => &mut s.rollback,
                        // The segment starts from the history the previous
                        // one left; a rollback to its first row needs it.
                        Some(later) => {
                            wide[later].start.keep_ple(stream, history)?;
                            &mut wide[later].rows
                        }
                    };
                    self.use_scratch();
                    let mut pass = self.pass(stream, seg.offset);
                    let n = seg.count;
                    pass.ple(p, history, rollback, n, item.speculative, true, projected)?;
                }
            }
            self.use_scratch();
            let mut pass = self.pass(stream, 0);
            pass.lora_layer = Some(il as u32);
            // The previous layer's MoE epilogue and combine may wait for
            // this mixer's fused launch (below), which warms the next
            // projection's rows as a single session's does (Gufo #2035).
            pass.mix_next = match &layer.block {
                Block::Linear(l) => l.ssm_in.as_ref(),
                Block::Attention(a) => a.qkv.as_ref(),
            };
            let mixed = if pass.ctx.route.pending_combine.is_some() {
                pass.hc_mix(&layer.hc_attn, 0, true, true, rows, false, false)
            } else {
                pass.hc_mix_batch(&layer.hc_attn, normed, true, rows)
            };
            pass.mix_next = None;
            mixed?;
            pass.capture_dflash(il as u32, rows, false, &[])?;
            match &layer.block {
                Block::Linear(l) => {
                    if let Some(ssm_in) = &l.ssm_in {
                        pass.ctx.dense_batch(
                            ssm_in,
                            at(&pass.s.mixed, 0),
                            pass.s.phase.slice_mut(pass.s.qkvz.at(0)),
                            rows,
                        )?;
                    } else {
                        let (qkv, gate) = (
                            l.qkv.as_ref().ok_or("missing SSM projection")?,
                            l.gate.as_ref().ok_or("missing SSM gate")?,
                        );
                        let (qkv_part, z_part) = pass
                            .s
                            .phase
                            .slice_mut(pass.s.qkvz.at(0))
                            .split_at(w.scratch_rows * w.channels);
                        pass.ctx.dense_batch(qkv, at(&pass.s.mixed, 0), qkv_part, rows)?;
                        pass.ctx.dense_batch(gate, at(&pass.s.mixed, 0), z_part, rows)?;
                    }
                    pass.ctx.dense_batch(
                        &l.alpha_beta,
                        at(&pass.s.mixed, 0),
                        pass.s.phase.slice_mut(pass.s.alpha_beta.at(0)),
                        rows,
                    )?;
                }
                Block::Attention(a) => match &a.qkv {
                    Some(qkv) => pass.ctx.dense_batch(
                        qkv,
                        at(&pass.s.mixed, 0),
                        pass.s.phase.slice_mut(pass.s.qg.at(0)),
                        rows,
                    )?,
                    // Separate projections: the query/gate rows keep their
                    // own stride, which each session's attention reads
                    // (`qg_at`).
                    None => {
                        let projections = [
                            (a.q.as_ref().ok_or("missing query projection")?, pass.s.qg),
                            (a.k.as_ref().ok_or("missing key projection")?, pass.s.k),
                            (a.v.as_ref().ok_or("missing value projection")?, pass.s.v),
                        ];
                        for (m, region) in projections {
                            let out = pass.s.phase.slice_mut(region.at(0));
                            pass.ctx.dense_batch(m, at(&pass.s.mixed, 0), out, rows)?;
                        }
                    }
                },
            }
            // The packed rows take their input updates once, before the
            // batched recurrence or any session's consumer reads them (Gufo
            // #2039).
            let (linear, stack) = match &layer.block {
                Block::Linear(l) => (true, l.ssm_in.as_ref()),
                Block::Attention(a) => (false, a.qkv.as_ref()),
            };
            pass.add_mixer_inputs(stack, linear, 0, rows, LowRankRegime::SmallRows)?;
            // The batched GatedDeltaNet's epilogue wrote the output
            // projection's Q8_1 rows (`gdn_q8`).
            let mut gdn_q8 = false;
            match &layer.block {
                Block::Linear(l) if batch_gdn => {
                    gdn_q8 = self.gdn_batch(stream, items, b, l, il)?
                }
                Block::Linear(l) => {
                    for seg in &b.segments {
                        let item = &mut items[seg.item];
                        let s = &mut *item.session;
                        let (n, r) = (seg.count, seg.offset);
                        if s.check_cancelled() {
                            stream.fill_bytes(
                                self.s
                                    .phase
                                    .slice_mut(self.s.gdn_out.at(r * w.value))
                                    .range(0..n as usize * w.value),
                                0,
                            )?;
                            continue;
                        }
                        self.use_scratch();
                        let state = s.linear[il].as_mut().ok_or("linear layer without state")?;
                        let rollback = match seg.index.checked_sub(1) {
                            None => &mut s.rollback,
                            // Its own rows snapshot the rows after its
                            // first; a rollback that keeps every row before
                            // it needs the state it starts from.
                            Some(later) => {
                                wide[later].start.keep_linear(stream, il, state)?;
                                &mut wide[later].rows
                            }
                        };
                        let mut pass = self.pass(stream, r);
                        pass.linear(
                            l,
                            state,
                            rollback,
                            il,
                            n,
                            item.speculative,
                            true,
                            false,
                            None,
                            None,
                        )?;
                    }
                }
                Block::Attention(a) => {
                    // A cancelled session leaves the batched launches to the
                    // per-session route, which zeroes its rows.
                    let batched = match &attention_plan {
                        Some(plan)
                            if batch_attention_layer(a, &c)
                                && items.iter_mut().all(|item| !item.session.check_cancelled()) =>
                        {
                            // The per-session route leaves the last
                            // session's rotary scaling.
                            if let Some(last) = items.last() {
                                self.use_yarn(&*last.session);
                            }
                            self.attention_batch(stream, items, b, a, il, plan)?
                        }
                        _ => false,
                    };
                    for seg in b.segments.iter().filter(|_| !batched) {
                        let s = &mut *items[seg.item].session;
                        let (n, r) = (seg.count, seg.offset);
                        if s.check_cancelled() {
                            stream.fill_bytes(
                                self.s
                                    .phase
                                    .slice_mut(self.s.ctx.at(r * w.q))
                                    .range(0..n as usize * w.q),
                                0,
                            )?;
                            continue;
                        }
                        self.use_yarn(s);
                        let (max_context, index_capacity) = (s.max_context, s.index_capacity);
                        let Session { attention, control, vision, .. } = s;
                        let cache =
                            attention[il].as_mut().ok_or("attention layer without caches")?;
                        let (position, blocks) = match seg.index.checked_sub(1) {
                            None => (control.position(n), control.blocks()),
                            Some(later) => {
                                let control = &wide[later].control;
                                (control.position(n), control.blocks())
                            }
                        };
                        let position = position.ok_or("position not uploaded")?;
                        let attention_control = AttentionControl {
                            position: position.view(),
                            first_block: blocks.view(),
                            start_pos: seg.start,
                            pool_grid: seg.complete.saturating_sub(seg.blocks),
                            max_context,
                            index_capacity,
                            sparse: seg.sparse,
                            rope: vision.rope(),
                        };
                        self.use_scratch();
                        let mut pass = self.pass(stream, r);
                        if a.qkv.is_none() {
                            pass.qg_at = Some(r * 2 * w.q);
                        }
                        pass.attention(a, cache, &attention_control, n, false, true, false, None)?;
                    }
                }
            }
            self.use_scratch();
            if gdn_q8 {
                let out = self.s.phase.slice(self.s.gdn_out.at(0));
                self.stage.q8t_src = Some(Q8tKey::q8_1(out.address(), rows, w.value));
            }
            let mut pass = self.pass(stream, 0);
            // The layer's sites take the pass's adapter plan.
            pass.lora_layer = Some(il as u32);
            let (out, x) = match &layer.block {
                Block::Linear(l) => (&l.out, pass.s.gdn_out),
                Block::Attention(a) => (&a.out, pass.s.ctx),
            };
            pass.ctx.dense_batch(
                out,
                pass.s.phase.slice(x.at(0)),
                at_mut(&mut pass.s.block_out, 0),
                rows,
            )?;
            // Every lane's F32 mixer rows, a cancelled lane's zeros included
            // (Gufo #1538).
            if let Some(site) = pass.lora_at(Slot::MixerOut) {
                pass.ctx
                    .lora
                    .add(
                        stream,
                        site,
                        pass.s.phase.slice(x.at(0)),
                        at_mut(&mut pass.s.block_out, 0),
                        rows,
                        LowRankRegime::SmallRows,
                        None,
                    )
                    .map_err(launch_error("mixer output adapter"))?;
            }
            pass.steer_output(rows, false)?;
            // This combine/mix pair has no residual reader in between:
            // decode-sized rows take the session route's single launch;
            // wider rows and deferred or other-format states keep the
            // batched path.
            if rows != 0
                && pass.fused_mixer(&layer.hc_ffn, rows)
                && pass.ctx.route.pending_combine.is_none()
                && !pass.ctx.route.res_deferred
                && !pass.ctx.route.defer_residual
                && !pass.ctx.route.moe_pending
            {
                pass.ctx.route.xn_q8 = None;
                pass.ctx.route.mixed_q8 = None;
                pass.combine(Some(&layer.hc_ffn.norm), Some(&layer.hc_ffn), rows, None, true)?;
                pass.mix_next = Some(&layer.moe.router);
                let mixed = pass.hc_mix(&layer.hc_ffn, 0, true, true, rows, false, false);
                pass.mix_next = None;
                mixed?;
            } else {
                pass.combine_batch(Some(&layer.hc_ffn.norm), rows)?;
                pass.hc_mix_batch(&layer.hc_ffn, true, true, rows)?;
            }
            // As a single session's decode: the MoE epilogue and the combine
            // run inside the next layer's fused attention mixer (Gufo #2035).
            let next_attn = (il + 1 < c.num_layers as usize && !c.is_ple_layer(il as u32 + 1))
                .then(|| &model.layers[il + 1].hc_attn);
            let fuse_attn = next_attn.is_some_and(|m| pass.fused_mixer(m, rows));
            pass.ctx.route.moe_defer_ok = fuse_attn;
            let moe = pass.moe_batch(&layer.moe, rows);
            pass.ctx.route.moe_defer_ok = false;
            if moe.is_err() {
                pass.ctx.route.moe_vec_pending = false;
            }
            moe?;
            let next_norm = if il + 1 < c.num_layers as usize {
                if c.is_ple_layer(il as u32 + 1) {
                    None
                } else {
                    Some(&model.layers[il + 1].hc_attn.norm)
                }
            } else {
                Some(&model.hc_head.norm)
            };
            // `UseScratch` keeps an epilogue the MoE left to the combine.
            let moe_vec = std::mem::take(&mut self.route.moe_vec_pending);
            self.use_scratch();
            self.route.moe_vec_pending = moe_vec;
            let mut pass = self.pass(stream, 0);
            let route = &pass.ctx.route;
            if fuse_attn
                && route.pending_combine.is_none()
                && !route.res_deferred
                && !route.defer_residual
                && !route.moe_pending
            {
                pass.ctx.route.xn_q8 = None;
                pass.ctx.route.mixed_q8 = None;
                pass.combine(next_norm, next_attn, rows, None, true)?;
            } else {
                if std::mem::take(&mut pass.ctx.route.moe_vec_pending) {
                    pass.pending_moe_epilogue(rows)?;
                }
                pass.combine_batch(next_norm, rows)?;
            }
            normed = next_norm.is_some();
        }
        let hc = w.hc;
        for (i, item) in items.iter_mut().enumerate() {
            let s = &mut *item.session;
            if s.cancelled() || !s.mtp_enabled {
                continue;
            }
            let n = item.tokens.len();
            let r = b.offsets[i] as usize;
            let mtp = s.mtp.as_mut().ok_or("no MTP block loaded")?;
            stream.copy(
                self.s.res.slice(r * hc..(r + n) * hc),
                mtp.target_hidden.slice_mut(0..n * hc),
            )?;
        }
        self.use_scratch();
        let vocab = c.vocab_size as usize;
        let mut logits = self.batch_logits.take().ok_or("batch logits missing")?;
        let mut pass = self.pass(stream, 0);
        let result = pass.hc_mix_batch(&model.hc_head, false, false, rows).and_then(|()| {
            pass.ctx.target_head(
                at(&pass.s.mixed, 0),
                logits.slice_mut(0..rows as usize * vocab),
                rows,
                true,
            )
        });
        self.batch_logits = Some(logits);
        result
    }

    /// The Gated DeltaNet of one linear layer for every active session in
    /// one fused launch (`GatedDeltaNetBatch`). True when its epilogue also
    /// wrote the batch's Q8_1 rows of `gdn_out` into `x_q8t` for the output
    /// projection (`gdn_q8`).
    fn gdn_batch(
        &mut self,
        stream: &Stream,
        items: &mut [BatchItem<'_>],
        b: &BatchBody,
        l: &Linear,
        il: usize,
    ) -> Result<bool> {
        let c = self.model.config.clone();
        let w = self.widths;
        let (channels, value) = (w.channels, w.value);
        let mut active = Vec::with_capacity(items.len());
        for (i, item) in items.iter_mut().enumerate() {
            let n = item.tokens.len();
            let r = b.offsets[i] as usize;
            if item.session.check_cancelled() {
                stream.fill_bytes(
                    self.s.phase.slice_mut(self.s.gdn_out.at(r * value)).range(0..n * value),
                    0,
                )?;
            } else {
                active.push(i);
            }
        }
        if active.is_empty() {
            return Ok(false);
        }
        let n_tokens: Vec<u32> = active.iter().map(|&i| items[i].tokens.len() as u32).collect();
        let starts: Vec<usize> = active.iter().map(|&i| b.offsets[i] as usize).collect();
        let rows = b.rows;
        // Every request's epilogue also writes its rows' Q8_1 rows where the
        // batched output projection quantizes them (`QuantizeBatch`'s bytes,
        // Gufo #2018).
        let q8 = active.len() == items.len()
            && rows > DECODE_ROWS
            && l.out.format() == GgmlType::Q8_0
            && l.out.cols as usize == value
            && unpadded_q8(value as u32)
            && {
                let pass = self.pass(stream, 0);
                rows <= pass.ctx.q8_rows_that_fit(value as u32)
                    && pass.ctx.q8_1_rows_fit(rows, value as u32)
            };
        let span = |width: usize| -> Vec<(usize, usize)> {
            starts.iter().zip(&n_tokens).map(|(&r, &n)| (r * width, n as usize * width)).collect()
        };
        // The stacked projection interleaves [qkv | z] per row; separate
        // projections keep z behind the qkv rows of the whole batch.
        let (stride, qkv_stride, z_stride, z_at, z_width) = match &l.ssm_in {
            Some(ssm_in) => (w.qkvz, ssm_in.rows, ssm_in.rows, channels, w.qkvz),
            None => (channels, channels as u32, value as u32, w.scratch_rows * channels, value),
        };
        let ([qkvz, alpha_beta], [conv_scratch, qn, kn, raw, out]) = self.s.phase.views(
            [self.s.qkvz.at(0), self.s.alpha_beta.at(0)],
            [
                self.s.conv_scratch.at(0),
                self.s.qn.at(0),
                self.s.kn.at(0),
                self.s.gdn_raw.at(0),
                self.s.gdn_out.at(0),
            ],
        );
        let qkv: Vec<DeviceSlice<'_, f32>> = starts
            .iter()
            .zip(&n_tokens)
            .map(|(&r, &n)| {
                let at = r * stride;
                qkvz.range(at..at + (n as usize - 1) * qkv_stride as usize + channels)
            })
            .collect();
        let z: Vec<DeviceSlice<'_, f32>> = starts
            .iter()
            .zip(&n_tokens)
            .map(|(&r, &n)| {
                let at = z_at + r * z_width;
                qkvz.range(at..at + (n as usize - 1) * z_stride as usize + value)
            })
            .collect();
        let alpha_beta: Vec<DeviceSlice<'_, f32>> = span(w.alpha_beta)
            .into_iter()
            .map(|(at, len)| alpha_beta.range(at..at + len))
            .collect();
        let mut conv_scratch = split_rows(conv_scratch, &span(channels));
        let mut qn = split_rows(qn, &span(w.key));
        let mut kn = split_rows(kn, &span(w.key));
        let mut raw = split_rows(raw, &span(value));
        let out_row: Vec<u32> = starts.iter().map(|&r| r as u32).collect();
        let mut conv_state = Vec::with_capacity(active.len());
        let mut state = Vec::with_capacity(active.len());
        let mut state_rows: [Vec<Option<DeviceSliceMut<'_, f32>>>; 7] = Default::default();
        let mut conv_rows: [Vec<Option<DeviceSliceMut<'_, f32>>>; 7] = Default::default();
        // A chained request's ring of this layer and its chain words.
        let mut ring = Vec::with_capacity(active.len());
        let (mut chain_start, mut chain_rows, mut chain_flush) =
            (Vec::new(), Vec::new(), Vec::new());
        let ring_len = crate::state::gdn_ring_floats(&c);
        let sessions = items
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| active.contains(i))
            .map(|(i, item)| (b.chains[i], &mut *item.session));
        for (slot, (words, s)) in sessions.enumerate() {
            let Session { linear, rollback, spec_tokens, gdn_ring, .. } = s;
            let ordinal_of = linear[..il].iter().flatten().count();
            let layer = linear[il].as_mut().ok_or("linear layer without state")?;
            conv_state.push(layer.conv_state.as_mut_slice());
            state.push(layer.state.as_mut_slice());
            match words {
                Some([_, start, rows, flush]) => {
                    let ordinal = ordinal_of;
                    let buffer = gdn_ring.as_mut().ok_or("chained batch without its ring")?;
                    ring.push(Some(buffer.slice_mut(ordinal * ring_len..(ordinal + 1) * ring_len)));
                    chain_start.push(start);
                    chain_rows.push(rows);
                    chain_flush.push(flush);
                }
                None => {
                    ring.push(None);
                    chain_start.push(0);
                    chain_rows.push(0);
                    chain_flush.push(0);
                }
            }
            // A verification forward keeps rows for its proper prefixes; a
            // chained one keeps only their convolution history (its update
            // rows stay in the ring).
            let saved = if *spec_tokens != 0 { n_tokens[slot] as usize - 1 } else { 0 };
            let mut rows = rollback.iter_mut();
            for r in 0..7 {
                match rows.next().filter(|_| r < saved) {
                    Some(row) => {
                        let (conv_at, state_at) =
                            row.layers[il].ok_or("rollback row of a linear layer")?;
                        let len = crate::state::gdn_rollback_row_floats(r as u32, &c);
                        let (conv, st) = row.buffer.as_mut_slice().split_at(state_at);
                        conv_rows[r].push(Some(conv.range(conv_at..state_at)));
                        state_rows[r].push(words.is_none().then(|| st.range(0..len)));
                    }
                    None => {
                        conv_rows[r].push(None);
                        state_rows[r].push(None);
                    }
                }
            }
        }
        let [s0, s1, s2, s3, s4, s5, s6] = &mut state_rows;
        let [c0, c1, c2, c3, c4, c5, c6] = &mut conv_rows;
        // This layer's slot: the previous batch synchronised the stream, so
        // no queued kernel still reads it.
        let gdn = self.batch_gdn.as_mut().ok_or("batched GatedDeltaNet descriptors missing")?;
        let slot = gdn.slots.slice_mut(il * GDN_SLOT_BYTES..(il + 1) * GDN_SLOT_BYTES);
        let out_q8 = q8.then(|| {
            let bytes = k::q8_1_bytes(rows as usize, value);
            self.stage.x_q8t.slice_mut(0..bytes)
        });
        launched(
            k::gated_delta_net_batch(
                stream,
                slot,
                &qkv,
                qkv_stride,
                &z,
                z_stride,
                &alpha_beta,
                l.conv1d.view(),
                l.a.view(),
                l.dt.view(),
                l.norm.view(),
                &mut conv_state,
                &mut conv_scratch,
                &mut qn,
                &mut kn,
                &mut raw,
                &mut state,
                out.range(0..rows as usize * value),
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                &mut ring,
                &chain_start,
                &chain_rows,
                &chain_flush,
                &n_tokens,
                n_tokens.len() as u32,
                c.ssm_num_k_heads,
                c.ssm_num_v_heads,
                c.rms_eps,
                &out_row,
                rows,
                out_q8,
                Some(gdn.fused_state.as_mut_slice()),
            ),
            "batched GatedDeltaNet launch failed",
        )?;
        Ok(q8)
    }

    /// Everything a draft batch enqueues after its host preparation.
    fn mtp_batch_body(
        &mut self,
        stream: &Stream,
        items: &mut [MtpBatchItem<'_>],
        offsets: &[u32; BATCH_SESSIONS],
        final_rows: &[u32; BATCH_SESSIONS],
        rows: u32,
    ) -> Result<()> {
        if !any_active(items.iter_mut().map(|i| &mut *i.session)) {
            return Ok(());
        }
        let c = self.model.config.clone();
        let model = std::sync::Arc::clone(&self.model);
        let l = model.mtp.as_ref().ok_or("no MTP block loaded")?;
        let nextn = l.nextn.as_ref().ok_or("MTP block without its projections")?;
        let Block::Attention(a) = &l.block else {
            return Err("the MTP block has no attention".into());
        };
        let w = self.widths;
        let hc = w.hc;
        let max_speculative = self.options.max_speculative;
        // Only K/V for every session (a copy or an ordinary target step):
        // the packed projection's K/V rows keep its arithmetic. Separate
        // projections (the model file's own block, whose Q5_K weights are
        // re-encoded as Q8_0) run the whole block, as `MtpForwardBatch`'s
        // `cache_only` does.
        let kv = match &a.qkv {
            Some(qkv) if items.iter().all(|i| i.kv_only) => Some(
                qkv.last_rows(2 * c.attention_kv_dim())
                    .ok_or("batched MTP cache projection failed")?,
            ),
            _ => None,
        };
        self.reset_route();
        stream.upload_indices_async(&mut self.host.tokens, rows as usize, &mut self.s.tokens)?;
        let token_embd = &model.token_embd;
        k::embed_tokens(
            stream,
            token_embd.view(),
            self.s.tokens.slice(0..rows as usize),
            at_mut(&mut self.s.mixed, 0),
            rows,
            c.hidden_size,
            1,
            token_embd.rows,
        )
        .map_err(launch_error("draft embedding"))?;
        k::rms_norm_rows_in_place(
            stream,
            nextn.enorm.view(),
            at_mut(&mut self.s.mixed, 0),
            rows,
            c.hidden_size,
            1,
            c.rms_eps,
        )
        .map_err(launch_error("draft embedding norm"))?;
        for (i, item) in items.iter_mut().enumerate() {
            let n = item.tokens.len() as u32;
            let s = &mut *item.session;
            let (position, blocks) = s.mtp.as_ref().map_or((0, 0), |m| (m.position, m.blocks));
            s.control.set_mtp_position(stream, n, position)?;
            s.control.set_hidden_row(stream, n, max_speculative, item.hidden_row)?;
            s.control.set_mtp_blocks(stream, blocks)?;
            let mtp = s.mtp.as_ref().ok_or("no MTP block loaded")?;
            let row = s.control.hidden_row(n, max_speculative).ok_or("hidden row not uploaded")?;
            let base = mtp.target_hidden.slice(0..max_speculative as usize * hc);
            let alt = if item.hidden_row < 0 {
                mtp.h.slice(0..hc)
            } else {
                base.range(0..n as usize * hc)
            };
            k::mtp_hidden(
                stream,
                base,
                alt,
                row.view(),
                at_mut(&mut self.s.xn, offsets[i] as usize * hc),
                n,
                c.hc_dim(),
                max_speculative,
            )
            .map_err(launch_error("draft hidden input"))?;
        }
        k::rms_norm_rows_in_place(
            stream,
            nextn.hnorm.view(),
            at_mut(&mut self.s.xn, 0),
            rows,
            c.hc_dim(),
            1,
            c.rms_eps,
        )
        .map_err(launch_error("draft hidden norm"))?;
        self.use_scratch();
        {
            let mut pass = self.pass(stream, 0);
            // The persistent draft K/V uses the same projections for every
            // prompt split, catch-up length and number of sessions.
            pass.ctx.dense_batch(
                &nextn.fc_embedding,
                at(&pass.s.mixed, 0),
                pass.s.phase.slice_mut(pass.s.qkvz.at(0)),
                rows,
            )?;
            pass.ctx.dense_batch(
                &nextn.fc_hidden,
                at(&pass.s.xn, 0),
                at_mut(&mut pass.s.res, 0),
                rows * c.hc_count,
            )?;
            k::mtp_add_embedding(
                stream,
                pass.s.phase.slice(pass.s.qkvz.at(0)),
                at_mut(&mut pass.s.res, 0),
                rows,
                c.hidden_size,
                c.hc_count,
            )
            .map_err(launch_error("draft embedding sum"))?;
            pass.hc_mix_batch(&l.hc_attn, false, kv.is_none(), rows)?;
            match &kv {
                Some(kv) => {
                    pass.ctx.dense_batch(
                        kv,
                        at(&pass.s.mixed, 0),
                        pass.s.phase.slice_mut(pass.s.qg.at(0)),
                        rows,
                    )?;
                    pass.ctx.dense_batch(
                        &a.indexer_k,
                        at(&pass.s.mixed, 0),
                        pass.s.phase.slice_mut(pass.s.ik.at(0)),
                        rows,
                    )?;
                }
                None => match &a.qkv {
                    Some(qkv) => pass.ctx.dense_batch(
                        qkv,
                        at(&pass.s.mixed, 0),
                        pass.s.phase.slice_mut(pass.s.qg.at(0)),
                        rows,
                    )?,
                    // Separate projections: the query/gate rows keep their
                    // own stride, which each session's attention reads
                    // (`qg_at`).
                    None => {
                        let projections = [
                            (a.q.as_ref().ok_or("missing query projection")?, pass.s.qg),
                            (a.k.as_ref().ok_or("missing key projection")?, pass.s.k),
                            (a.v.as_ref().ok_or("missing value projection")?, pass.s.v),
                        ];
                        for (m, region) in projections {
                            let out = pass.s.phase.slice_mut(region.at(0));
                            pass.ctx.dense_batch(m, at(&pass.s.mixed, 0), out, rows)?;
                        }
                    }
                },
            }
        }
        if let Some(kv) = &kv {
            // Stop before queries, attention, the output projection and the
            // FFN, whose residual would be discarded.
            let eps = c.rms_eps;
            for (i, item) in items.iter_mut().enumerate() {
                let n = item.tokens.len() as u32;
                let r = offsets[i] as usize;
                let s = &mut *item.session;
                if s.check_cancelled() {
                    continue;
                }
                s.mutation_epoch += 1;
                self.use_yarn(s);
                let (max_context, index_capacity) = (s.max_context, s.index_capacity);
                let Session { mtp, control, vision, .. } = s;
                let mtp = mtp.as_mut().ok_or("no MTP block loaded")?;
                mtp.residual_valid = false;
                let position = control.mtp_position(n).ok_or("draft position not uploaded")?;
                let ([qg], [q, gate]) = self.s.phase.views(
                    [self.s.qg.at(r * kv.rows as usize)],
                    [self.s.q.part(0..0), self.s.attn_gate.part(0..0)],
                );
                let prepared = k::prepare_attention(
                    stream,
                    qg,
                    kv.rows,
                    a.k_norm.view(),
                    a.k_norm.view(),
                    q,
                    gate,
                    mtp.attention.k_cache.as_mut_slice(),
                    mtp.attention.v_cache.as_mut_slice(),
                    n,
                    0,
                    c.num_kv_heads,
                    c.head_dim,
                    c.rotary_dim,
                    position.view(),
                    c.rope_theta,
                    eps,
                    vision.rope(),
                    false,
                    self.yarn.enabled,
                    self.yarn.low,
                    self.yarn.high,
                    self.yarn.inv_factor,
                    self.yarn.mscale,
                    max_context,
                )
                .map_err(launch_error("batched MTP cache projection"))?;
                if prepared != gufo_hip::Launch::Launched {
                    return Err("batched MTP cache projection failed".into());
                }
                let at_ik = r * c.indexer_head_dim as usize;
                k::store_rows(
                    stream,
                    self.s.phase.slice(self.s.ik.at(at_ik)),
                    mtp.attention.index_k.as_mut_slice(),
                    n,
                    c.indexer_head_dim,
                    position.view(),
                    index_capacity,
                    max_context,
                )
                .map_err(launch_error("indexer key store"))?;
                let pool = (mtp.position + n) / c.compress_ratio - mtp.blocks;
                k::pool_indexer_blocks(
                    stream,
                    mtp.attention.index_k.as_slice(),
                    a.indexer_k_norm.view(),
                    mtp.attention.block_k.as_mut_slice(),
                    control.mtp_blocks().view(),
                    position.view(),
                    n,
                    pool,
                    c.compress_ratio,
                    c.indexer_head_dim,
                    c.rotary_dim,
                    c.rope_theta,
                    eps,
                    index_capacity,
                    vision.rope(),
                    self.yarn.enabled,
                    self.yarn.low,
                    self.yarn.high,
                    self.yarn.inv_factor,
                    self.yarn.mscale,
                    max_context,
                )
                .map_err(launch_error("indexer pooling"))?;
            }
            return Ok(());
        }
        for (i, item) in items.iter_mut().enumerate() {
            let n = item.tokens.len() as u32;
            let r = offsets[i] as usize;
            let s = &mut *item.session;
            if s.check_cancelled() {
                stream.fill_bytes(
                    self.s.phase.slice_mut(self.s.ctx.at(r * w.q)).range(0..n as usize * w.q),
                    0,
                )?;
                continue;
            }
            s.mutation_epoch += 1;
            self.use_yarn(s);
            let (max_context, index_capacity) = (s.max_context, s.index_capacity);
            let Session { mtp, control, vision, .. } = s;
            let mtp = mtp.as_mut().ok_or("no MTP block loaded")?;
            mtp.residual_valid = false;
            let sparse = mtp.position + n > c.indexer_top_k;
            let complete = (mtp.position + n) / c.compress_ratio;
            let pool = complete.saturating_sub(mtp.blocks);
            let position = control.mtp_position(n).ok_or("draft position not uploaded")?;
            let attention_control = AttentionControl {
                position: position.view(),
                first_block: control.mtp_blocks().view(),
                start_pos: mtp.position,
                pool_grid: pool,
                max_context,
                index_capacity,
                sparse,
                rope: vision.rope(),
            };
            self.use_scratch();
            let mut pass = self.pass(stream, r);
            if a.qkv.is_none() {
                pass.qg_at = Some(r * 2 * w.q);
            }
            pass.attention(a, &mut mtp.attention, &attention_control, n, false, true, false, None)?;
        }
        // Attention kept every catch-up row; only each final residual feeds
        // the next proposal, so those rows move to the front before the
        // output projection and the FFN. A one-row tail in the eight-row
        // projection would round differently.
        let compact = rows > DECODE_ROWS && rows % DECODE_ROWS != 1;
        let parts = self.route.inject_parts as usize;
        let inject_width = c.hc_count as usize * parts;
        if compact {
            for (i, &from) in final_rows[..items.len()].iter().enumerate() {
                let from = from as usize;
                move_row(stream, self.s.res.as_mut_slice(), hc, from, i)?;
                move_row(stream, self.s.inject.as_mut_slice(), inject_width, from, i)?;
                let ([row], [compacted]) = self.s.phase.views(
                    [self.s.ctx.part(from * w.q..(from + 1) * w.q)],
                    [self.s.qg.part(i * w.q..(i + 1) * w.q)],
                );
                stream.copy(row, compacted)?;
            }
        }
        let tail_rows = if compact { items.len() as u32 } else { rows };
        self.use_scratch();
        {
            let mut pass = self.pass(stream, 0);
            let source = if compact {
                pass.s.phase.slice(pass.s.qg.at(0))
            } else {
                pass.s.phase.slice(pass.s.ctx.at(0))
            };
            pass.ctx.dense_batch(&a.out, source, at_mut(&mut pass.s.block_out, 0), tail_rows)?;
            pass.combine_batch(Some(&l.hc_ffn.norm), tail_rows)?;
            pass.hc_mix_batch(&l.hc_ffn, true, true, tail_rows)?;
        }
        if !any_active(items.iter_mut().map(|i| &mut *i.session)) {
            return Ok(());
        }
        {
            let mut pass = self.pass(stream, 0);
            pass.moe_batch(&l.moe, tail_rows)?;
            pass.combine_batch(None, tail_rows)?;
        }
        for (i, item) in items.iter_mut().enumerate() {
            let s = &mut *item.session;
            if s.check_cancelled() || item.kv_only {
                continue;
            }
            let row = if compact { i } else { final_rows[i] as usize };
            let mtp = s.mtp.as_mut().ok_or("no MTP block loaded")?;
            stream.copy(self.s.res.slice(row * hc..(row + 1) * hc), mtp.h.as_mut_slice())?;
        }
        Ok(())
    }
}
