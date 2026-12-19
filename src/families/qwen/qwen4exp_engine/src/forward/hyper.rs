//! Hyper-connections: the mixer over the residual streams, its rows, and
//! the combine after each block.

use std::ops::Range;

use gufo_hip::{Bf16, Stream};

use super::*;
use crate::routes::Route;

/// The residual rows a mixer reads: `res` from an element offset, or a
/// phase region the caller gathered them into (the head of a prefill pass
/// over its tail and its checkpoints' last rows, Gufo #1829).
#[derive(Clone)]
pub(crate) enum MixInput {
    Res(usize),
    Phase(Range<usize>),
}

impl Pass<'_> {
    /// The mixer of `m` over the residual rows at element `res_at`
    /// (`HcMix`). Without `normed` its grouped norm of res is computed here
    /// (F32); otherwise the previous combine produced it, as F16 plus tiled
    /// Q8 on the wide route or as F32 in `xn`. `with_inject` writes the
    /// inject logits (not for the head mixers). A decode batch's scalar
    /// epilogue also writes `mixed` as Q8_1 rows, which its projections read.
    /// `half_only` says every consumer reads the F16 rows: the fused
    /// wide projection then writes no F32 or Q8 copy of `mixed`; `no_f32`
    /// keeps its F16 and tiled Q8 copies but skips the F32 rows nothing
    /// reads.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix(
        &mut self,
        m: &Mixer,
        res_at: usize,
        normed: bool,
        with_inject: bool,
        n: u32,
        half_only: bool,
        no_f32: bool,
    ) -> Result<()> {
        self.hc_mix_from(m, MixInput::Res(res_at), normed, with_inject, n, half_only, no_f32)
    }

    /// [`Self::hc_mix`] over the rows of `input`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_from(
        &mut self,
        m: &Mixer,
        input: MixInput,
        normed: bool,
        with_inject: bool,
        n: u32,
        half_only: bool,
        no_f32: bool,
    ) -> Result<()> {
        if !normed {
            // The mixer's grouped norm reads the residual.
            self.ensure_res32(n)?;
        }
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        let eps = c.rms_eps;
        if let Some(p) = self.ctx.route.pending_combine.take() {
            if p.norm != m.norm.view().address()
                || p.down != m.down.view().bytes().address()
                || p.row != r
            {
                return Err("a decode combine was left to another mixer".into());
            }
            let xn_rows = (at(&self.s.xn, r * w.hc).address(), p.n, c.hc_dim());
            if self.ctx.stage.q8_src[p.xn_slot] != Some(xn_rows) {
                return Err("the norm's Q8_1 rows of a pending combine were replaced".into());
            }
            let same_rows = matches!(input, MixInput::Res(res_at) if res_at == p.res_at);
            // The combine, both projections, SiLU and the epilogue in one
            // launch. A model's table may decline a steered mix: the combine
            // and the mixer then run unfused, as without it (Gufo #2070).
            if normed
                && same_rows
                && p.n == n
                && !half_only
                && !no_f32
                && self.hc_mix_fused(m, p, with_inject)?
            {
                return Ok(());
            }
            // Another use of the mixer after all: run the combine that was
            // left, after the MoE epilogue it would have run.
            if p.moe {
                self.pending_moe_epilogue(p.n)?;
            }
            let (steer_v, steer_c, steer_a) = self.ctx.lora.fused_term(p.steer);
            launched(
                k::hc_combine_q8_1(
                    self.ctx.stream,
                    at_mut(&mut self.s.res, p.res_at),
                    at(&self.s.block_out, r * w.hidden),
                    at(&self.s.inject, p.inject_at),
                    p.inject_parts,
                    m.norm.view(),
                    at_mut(&mut self.s.xn, r * w.hc),
                    self.ctx.stage.x_q8[p.xn_slot].slice_mut(0..k::q8_1_bytes(p.n as usize, w.hc)),
                    p.n,
                    c.hidden_size,
                    c.hc_count,
                    eps,
                    steer_v,
                    steer_c,
                    steer_a,
                ),
                "combine failed",
            )?;
        }
        let xn_q8 = self.ctx.route.xn_q8.take();
        if !normed {
            self.ctx.route.xn_half = false;
            let residual = match &input {
                MixInput::Res(res_at) => at(&self.s.res, *res_at),
                MixInput::Phase(rows) => self.s.phase.slice(rows.clone()),
            };
            k::rms_norm_rows(
                self.ctx.stream,
                residual,
                m.norm.view(),
                at_mut(&mut self.s.xn, r * w.hc),
                n,
                c.hc_dim(),
                c.hc_count,
                eps,
            )
            .map_err(launch_error("mixer norm"))?;
        }
        let xn_half = self.ctx.route.xn_half;
        let extras =
            n <= self.ctx.max_batch && c.hidden_size as usize <= self.ctx.model.max_half_cols;
        let fused_projection = xn_half
            && n >= 96
            && extras
            && c.hc_count == 4
            && c.hidden_size.is_multiple_of(64)
            && c.hc_low_rank.is_multiple_of(64)
            && m.down.format() == GgmlType::Q8_0
            && m.down.rows == c.hc_low_rank
            && m.up.format() == GgmlType::Q8_0
            && m.up.rows == c.hc_dim()
            && m.up.cols == c.hc_low_rank;
        let q8t_bytes = k::q8_tiled_bytes(n as usize, w.hc);
        if fused_projection {
            // The up projection writes x_half; its input stays in hc_gate.
            launched(
                k::hc_down_f16_gemm(
                    self.ctx.stream,
                    m.down.view(),
                    at(&self.s.xn_q8t, 0).range(0..q8t_bytes),
                    half_mut(self.s.phase.slice_mut(self.s.hc_gate.at(r * w.hc)))?,
                    n,
                    c.hc_low_rank,
                    c.hc_dim(),
                ),
                "fused HC down projection failed",
            )?;
        } else {
            let lo = at_mut(&mut self.s.lo, r * w.lo);
            if xn_half {
                launched(
                    k::w8a8_gemm(
                        self.ctx.stream,
                        m.down.view(),
                        at(&self.s.xn_q8t, 0)
                            .range(0..k::q8_tiled_bytes(n as usize, m.down.cols as usize)),
                        lo.range(0..n as usize * w.lo),
                        n as usize,
                        m.down.rows as usize,
                        m.down.cols as usize,
                    ),
                    "W8A8 mixer down projection failed",
                )?;
            } else if let Some(q) =
                self.ctx.held_q8(xn_q8.filter(|_| normed), at(&self.s.xn, r * w.hc), n, m.down.cols)
            {
                // The combine left the Q8_1 rows of the norm.
                self.ctx.dense_q(&m.down, &q, lo)?;
            } else {
                self.ctx.dense(&m.down, at(&self.s.xn, r * w.hc), lo, n)?;
            }
            let count = n as usize * w.lo;
            let scale = 1.0 / c.hc_count as f32;
            // The activation writes the up projection's Q8_1 rows.
            let rows = if self.ctx.q8_vector(&m.up, n) && m.up.cols as usize == w.lo {
                let stream = self.ctx.stream;
                let (slot, rows_q8) = self.ctx.claim_q8(n, m.up.cols);
                let launch = k::silu_scale_q8_1(
                    stream,
                    at_mut(&mut self.s.lo, r * w.lo).range(0..count),
                    scale,
                    rows_q8,
                    n,
                    m.up.cols,
                )
                .map_err(launch_error("mixer activation"))?;
                (launch == gufo_hip::Launch::Launched).then_some(slot)
            } else {
                None
            };
            if let Some(slot) = rows {
                let q = self.ctx.record_q8(slot, at(&self.s.lo, r * w.lo), n, m.up.cols);
                self.ctx.dense_q(&m.up, &q, self.s.phase.slice_mut(self.s.hc_gate.at(r * w.hc)))?;
            } else {
                k::silu_scale(
                    self.ctx.stream,
                    at_mut(&mut self.s.lo, r * w.lo).range(0..count),
                    scale,
                    count,
                )
                .map_err(launch_error("mixer activation"))?;
                self.ctx.dense(
                    &m.up,
                    at(&self.s.lo, r * w.lo),
                    self.s.phase.slice_mut(self.s.hc_gate.at(r * w.hc)),
                    n,
                )?;
            }
        }
        let inject_w = if with_inject { m.inject.as_ref() } else { None };
        let fused_inject = inject_w.and_then(|i| i.floats());
        // The previous combine already wrote these partials from the same
        // norm.
        let inject_fused = self.ctx.route.inject_fused.take();
        let inject_done = self.inject_at.is_none()
            && fused_inject.is_some_and(|w| inject_fused == Some(w.address()));
        // A separate inject projection (BF16 or F16 rows) narrows its own
        // input into the cached half buffer: keep the full mixed row for the
        // projections that follow then, which narrow it again.
        let separate_inject = inject_w.is_some() && fused_inject.is_none();
        let half_only = half_only && fused_projection && extras && !separate_inject;
        let no_f32 = no_f32 && !separate_inject;
        let vectorized = xn_half
            || (self.ctx.matrix_rows(n) && c.hc_count == 4 && c.hidden_size.is_multiple_of(4));
        // `mixed` is rewritten: the input caches of it are stale.
        self.ctx.stage.q8t_src = None;
        self.ctx.stage.half_src = None;
        self.ctx.route.mixed_q8 = None;
        let hidden = c.hidden_size;
        let mixed_len = n as usize * w.hidden;
        let inject_at = self.inject_offset();
        let stream = self.ctx.stream;
        let rows_slot = if !xn_half && !vectorized && !self.ctx.matrix_rows(n) {
            self.mix_rows(fused_inject, inject_at, n, hidden, c.hc_count)?
        } else {
            None
        };
        if xn_half {
            let mixed_q8_bytes = k::q8_tiled_bytes(n as usize, w.hidden);
            let xn16 = at(&self.s.xn_half, r * w.hc);
            let mixed = at_mut(&mut self.s.mixed, r * w.hidden).range(0..mixed_len);
            let (half, q8) = if extras {
                (
                    Some(self.ctx.stage.x_half.slice_mut(0..mixed_len)),
                    (!half_only).then(|| self.ctx.stage.x_q8t.slice_mut(0..mixed_q8_bytes)),
                )
            } else {
                (None, None)
            };

            let inject = at_mut(&mut self.s.inject, inject_at);
            if fused_projection {
                let low_rank = self
                    .s
                    .phase
                    .slice(self.s.hc_gate.at(r * w.hc))
                    .cast::<F16>()
                    .ok_or("misaligned F16 view")?;
                let mixed = (!(half_only || no_f32)).then_some(mixed);
                let result = match fused_inject.filter(|_| !inject_done) {
                    Some(inject_w) => k::hc_mix_f16_gemm_inject(
                        stream,
                        m.up.view(),
                        low_rank,
                        xn16,
                        inject_w,
                        mixed,
                        half,
                        q8,
                        inject,
                        n,
                        hidden,
                        c.hc_low_rank,
                    ),
                    None => k::hc_mix_f16_gemm(
                        stream,
                        m.up.view(),
                        low_rank,
                        xn16,
                        mixed,
                        half,
                        q8,
                        n,
                        hidden,
                        c.hc_low_rank,
                    ),
                };
                launched(result, "fused HC projection failed")?;
            } else {
                let gate = self.s.phase.slice(self.s.hc_gate.at(r * w.hc));
                match fused_inject {
                    Some(inject_w) => k::hc_mix_epilogue_f16_inject(
                        stream, xn16, gate, inject_w, mixed, half, q8, inject, n, hidden,
                    ),
                    None => k::hc_mix_epilogue_f16(stream, xn16, gate, mixed, half, q8, n, hidden),
                }
                .map_err(launch_error("mixer epilogue"))?;
            }
            if extras {
                let address = self.s.mixed.slice(r * w.hidden..self.s.mixed.len()).address();
                self.ctx.stage.half_src = Some((address, n, w.hidden, false));
                if !half_only {
                    self.ctx.stage.q8t_src = Some(Q8tKey::tiled(address, n, w.hidden));
                }
            }
        } else if rows_slot.is_some() {
            self.ctx.route.mixed_q8 = rows_slot;
        } else {
            let xn = at(&self.s.xn, r * w.hc);
            let gate = self.s.phase.slice(self.s.hc_gate.at(r * w.hc));
            let mixed = at_mut(&mut self.s.mixed, r * w.hidden);
            let inject = at_mut(&mut self.s.inject, inject_at);
            let streams = c.hc_count;
            match (vectorized, fused_inject) {
                (true, Some(inject_w)) => k::hc_mix_epilogue_vec4_inject(
                    stream, xn, gate, inject_w, mixed, inject, n, hidden, streams,
                ),
                (true, None) => {
                    k::hc_mix_epilogue_vec4(stream, xn, gate, mixed, n, hidden, streams)
                }
                (false, Some(inject_w)) => k::hc_mix_epilogue_inject(
                    stream, xn, gate, inject_w, mixed, inject, n, hidden, streams,
                ),
                (false, None) => k::hc_mix_epilogue(stream, xn, gate, mixed, n, hidden, streams),
            }
            .map_err(launch_error("mixer epilogue"))?;
        }
        self.ctx.route.inject_parts = match (fused_inject.is_some(), vectorized) {
            (true, true) => k::inject_parts_vec4(hidden),
            (true, false) => k::inject_parts(hidden),
            (false, _) => 1,
        };
        if let Some(inject_w) = inject_w.filter(|_| separate_inject) {
            // A quantized inject projection (the draft block's) reads an F32
            // norm; on the wide route the combine only produced F16.
            if xn_half {
                let residual = match &input {
                    MixInput::Res(res_at) => at(&self.s.res, *res_at),
                    MixInput::Phase(rows) => self.s.phase.slice(rows.clone()),
                };
                k::rms_norm_rows(
                    stream,
                    residual,
                    m.norm.view(),
                    at_mut(&mut self.s.xn, r * w.hc),
                    n,
                    c.hc_dim(),
                    c.hc_count,
                    eps,
                )
                .map_err(launch_error("mixer norm"))?;
            }
            self.ctx.dense(
                inject_w,
                at(&self.s.xn, r * w.hc),
                at_mut(&mut self.s.inject, inject_at),
                n,
            )?;
        }
        Ok(())
    }

    /// Whether `hc_mix` runs a decode batch of `m` as one `hc_mix_q8_fused`
    /// launch: the model's geometry with Q8_0 projections only; a mixer in
    /// another format keeps the separate kernels (`FusedMixer`).
    pub(crate) fn fused_mixer(&self, m: &Mixer, n: u32) -> bool {
        let c = self.c();
        // A multi-session batch keeps every row's decode arithmetic up to
        // FUSED_MIXER_ROWS (its batched projections match the scalar rows);
        // at rank 320 (a second Q8 block per lane) the wider launches
        // measured slower (Gufo #2035).
        let limit = if self.ctx.route.batch_mixer_rows && c.hc_low_rank <= 256 {
            FUSED_MIXER_ROWS
        } else {
            VEC_BATCH
        };
        !self.ctx.route.prefill
            && n <= limit
            && c.hc_count == 4
            && matches!((c.hidden_size, c.hc_low_rank), (2560, 320) | (2048, 256))
            && m.down.format() == GgmlType::Q8_0
            && m.down.rows == c.hc_low_rank
            && m.down.cols == c.hc_dim()
            && m.up.format() == GgmlType::Q8_0
            && m.up.rows == c.hc_dim()
            && m.up.cols == c.hc_low_rank
    }

    /// The combine `p` left and the mixer `m` in one launch, with the
    /// outputs and Q8_1 rows of the separate kernels: `xn` and its rows in
    /// the slot the combine claimed, `lo`, and `mixed` with its rows in the
    /// next slot.
    /// Expands a live BF16 residual (`n` rows at this pass's row) back to
    /// `res` (`EnsureRes32`); nothing to do unless `res16` holds it.
    pub fn ensure_res32(&mut self, n: u32) -> Result<()> {
        let count = n as usize * self.c().hc_dim() as usize;
        expand_res16(
            self.ctx.stream,
            self.ctx.route,
            self.s.res16.as_ref(),
            &mut self.s.res,
            self.row * self.w.hc,
            count,
        )
    }

    /// The pending combine `p` and mixer `m` in one launch
    /// (`hc_mix_q8_fused`): false, with nothing launched, when the model's
    /// table declines a steered mix.
    fn hc_mix_fused(&mut self, m: &Mixer, p: PendingCombine, with_inject: bool) -> Result<bool> {
        let c = self.c().clone();
        let w = self.w;
        let r = p.row;
        let hidden = c.hidden_size;
        let inject_w = if with_inject { m.inject.as_ref() } else { None };
        let fused_inject = inject_w.and_then(|i| i.floats());
        // The combine claimed the norm's slot last: mixed takes the other.
        let mixed_slot = self.ctx.stage.q8_slot;
        if mixed_slot == p.xn_slot {
            return Err("the norm's Q8_1 rows of a pending combine were replaced".into());
        }
        self.ctx.stage.q8_slot ^= 1;
        self.ctx.stage.q8_src[mixed_slot] = None;
        let [first, second] = &mut self.ctx.stage.x_q8;
        let (xn_q8, mixed_q8) = if p.xn_slot == 0 { (first, second) } else { (second, first) };
        let lo_q8_cols = (k::q8_1_bytes(1, c.hc_low_rank as usize) / 36 * 32) as u32;
        let inject_len = p.n as usize
            * c.hc_count as usize
            * (p.inject_parts.max(k::inject_parts(hidden)) as usize);
        // Blocks left idle once the down tiles are done load the head of the
        // projection after this mixer (Gufo #1459, `HcFusedMix::next`).
        let next = self.mix_next.and_then(|next| prefetch_range(next, MIX_NEXT_BYTES));
        let next_bytes = next.as_ref().map_or(0, |next| next.len());
        // Past a vector batch the projections that follow quantize their own
        // input (Gufo #2035).
        let vec_rows = p.n <= VEC_BATCH;
        let mixed_q8 =
            vec_rows.then(|| mixed_q8.slice_mut(0..k::q8_1_bytes(p.n as usize, w.hidden)));
        let xn_q8 = xn_q8.slice_mut(0..k::q8_1_bytes(p.n as usize, w.hc));
        let stream = self.ctx.stream;
        let ops = self.ctx.ops;
        let (steer_v, steer_c, steer_a) = self.ctx.lora.fused_term(p.steer);
        let result = if p.moe {
            // The MoE epilogue the combine waits for, as the launch's first
            // phase (`HcFusedMix::moe_out`).
            let used = c.num_experts_used;
            let e1 = c.num_experts + 1;
            let slots = p.n as usize * used as usize * w.hidden;
            (ops.hc_mix_q8_fused_moe)(
                stream,
                m.down.view(),
                m.up.view(),
                at_mut(&mut self.s.res, p.res_at),
                at_mut(&mut self.s.block_out, r * w.hidden),
                at_mut(&mut self.s.inject, p.inject_at),
                p.inject_parts,
                m.norm.view(),
                at_mut(&mut self.s.xn, r * w.hc),
                xn_q8,
                at_mut(&mut self.s.lo, r * w.lo),
                self.s.lo_q8.as_mut_slice(),
                lo_q8_cols,
                fused_inject,
                at_mut(&mut self.s.mixed, r * w.hidden),
                mixed_q8,
                hidden,
                c.hc_count,
                c.hc_low_rank,
                c.rms_eps,
                1.0 / c.hc_count as f32,
                next,
                next_bytes,
                self.s.phase.slice(self.s.down_e.at(r * w.used * w.hidden)).range(0..slots),
                at(&self.s.weights, r * w.used),
                at(&self.s.shexp_out, r * w.hidden),
                at(&self.s.router, r * w.router + c.num_experts as usize),
                e1,
                used,
                self.s.hc_fused_state.as_mut_slice(),
                ops.hc_mix_q8_fused_state_words,
                p.n,
                steer_v,
                steer_c,
                steer_a,
                inject_len,
            )
        } else {
            (ops.hc_mix_q8_fused)(
                stream,
                m.down.view(),
                m.up.view(),
                at_mut(&mut self.s.res, p.res_at),
                at(&self.s.block_out, r * w.hidden),
                at_mut(&mut self.s.inject, p.inject_at),
                p.inject_parts,
                m.norm.view(),
                at_mut(&mut self.s.xn, r * w.hc),
                xn_q8,
                at_mut(&mut self.s.lo, r * w.lo),
                self.s.lo_q8.as_mut_slice(),
                lo_q8_cols,
                fused_inject,
                at_mut(&mut self.s.mixed, r * w.hidden),
                mixed_q8,
                hidden,
                c.hc_count,
                c.hc_low_rank,
                c.rms_eps,
                1.0 / c.hc_count as f32,
                next,
                next_bytes,
                self.s.hc_fused_state.as_mut_slice(),
                ops.hc_mix_q8_fused_state_words,
                p.n,
                steer_v,
                steer_c,
                steer_a,
                inject_len,
            )
        };
        if p.steer.is_some() && matches!(result, Ok(gufo_hip::Launch::Unsupported)) {
            // The norm's slot and its rows stay as the combine left them.
            self.ctx.stage.q8_slot = mixed_slot;
            return Ok(false);
        }
        launched(result, "fused HC mixer failed")?;
        self.ctx.route.xn_q8 = None;
        self.ctx.route.inject_fused = None;
        self.ctx.stage.q8t_src = None;
        self.ctx.stage.half_src = None;
        self.ctx.route.mixed_q8 = None;
        if vec_rows {
            self.ctx.record_q8(mixed_slot, at(&self.s.mixed, r * w.hidden), p.n, hidden);
            self.ctx.route.mixed_q8 = Some(mixed_slot);
        }
        self.ctx.route.inject_parts =
            if fused_inject.is_some() { k::inject_parts(hidden) } else { 1 };
        if let Some(inject_w) = inject_w.filter(|_| fused_inject.is_none()) {
            self.ctx.dense(
                inject_w,
                at(&self.s.xn, r * w.hc),
                at_mut(&mut self.s.inject, p.inject_at),
                p.n,
            )?;
        }
        Ok(true)
    }

    /// The decode mixer epilogue that also writes `mixed` as Q8_1 rows: their
    /// `x_q8` slot, or None (nothing launched) where the rows would be padded.
    pub(crate) fn mix_rows(
        &mut self,
        inject_w: Option<DeviceSlice<'_, f32>>,
        inject_at: usize,
        n: u32,
        hidden: u32,
        streams: u32,
    ) -> Result<Option<usize>> {
        let (r, w) = (self.row, self.w);
        let stream = self.ctx.stream;
        let (slot, rows_q8) = self.ctx.claim_q8(n, hidden);
        let xn = at(&self.s.xn, r * w.hc);
        let gate = self.s.phase.slice(self.s.hc_gate.at(r * w.hc));
        let mixed = at_mut(&mut self.s.mixed, r * w.hidden);
        let result = match inject_w {
            Some(inject_w) => k::hc_mix_epilogue_inject_q8_1(
                stream,
                xn,
                gate,
                inject_w,
                mixed,
                at_mut(&mut self.s.inject, inject_at),
                rows_q8,
                n,
                hidden,
                streams,
            ),
            None => k::hc_mix_epilogue_q8_1(stream, xn, gate, mixed, rows_q8, n, hidden, streams),
        }
        .map_err(launch_error("mixer epilogue"))?;
        if result != gufo_hip::Launch::Launched {
            return Ok(None);
        }
        self.ctx.record_q8(slot, at(&self.s.mixed, r * w.hidden), n, hidden);
        Ok(Some(slot))
    }

    /// Residual update by the block output, plus the next mixer's grouped
    /// norm (`gamma`); wide batches write it as F16 and tiled Q8
    /// (`Combine`). A pending MoE epilogue folds in here. `next` is the
    /// mixer that reads this norm: its decode GEMV then gets the norm's Q8_1
    /// rows from the combine. With `fuse`, that mixer's `hc_mix` follows
    /// with nothing reading `res` or `xn` in between, and a decode combine
    /// is left to its single launch (`route.pending_combine`). With the
    /// next mixer's F32 `inject_w`, a wide combine that defers or applies a
    /// deferred update also writes that mixer's inject partials
    /// (`route.inject_fused`).
    pub fn combine(
        &mut self,
        gamma: Option<&DeviceTensor<f32>>,
        next: Option<&Mixer>,
        n: u32,
        inject_w: Option<DeviceSlice<'_, f32>>,
        fuse: bool,
    ) -> Result<()> {
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        let stream = self.ctx.stream;
        // A decode batch's next mixer quantizes xn for its down projection:
        // the combine joins that mixer's single launch, which also runs the
        // F32 MoE epilogue the MoE left (Gufo #1459); otherwise that epilogue
        // runs first.
        let fuse_next = fuse
            && match (gamma, next) {
                (Some(gamma), Some(next)) => {
                    gamma.view().address() == next.norm.view().address()
                        && self.fused_mixer(next, n)
                }
                _ => false,
            };
        // The steering term of the write this combine reads (a pass that
        // fuses its steering, Gufo #2070).
        let steer = self.ctx.route.steer.take();
        let moe_vec = std::mem::take(&mut self.ctx.route.moe_vec_pending);
        if moe_vec && !fuse_next {
            self.pending_moe_epilogue(n)?;
        }
        let xn_half = !fuse_next && self.wide_mixer && self.ctx.matrix_rows(n) && gamma.is_some();
        self.ctx.route.xn_half = xn_half;
        self.ctx.route.xn_q8 = None;
        self.ctx.route.inject_fused = None;
        let parts = self.ctx.route.inject_parts;
        let inject_at = self.inject_offset();
        let inject_rows = k::inject_parts(c.hidden_size);
        let (hidden, streams, eps) = (c.hidden_size, c.hc_count, c.rms_eps);
        let q8t_bytes = k::q8_tiled_bytes(n as usize, w.hc);
        // The next mixer's inject pass reads only the F16 norm written here.
        let fused_inject = inject_w.filter(|_| xn_half && n >= 96);
        let defer = std::mem::take(&mut self.ctx.route.defer_residual);
        let mut deferred = std::mem::take(&mut self.ctx.route.res_deferred);
        let defer_at = r * streams as usize;
        if self.ctx.route.moe_pending {
            self.ctx.route.moe_pending = false;
            let used = c.num_experts_used;
            // The tiled expert path writes its F16 rows, slot-indexed within
            // the batch, from the start of down_e whatever the row offset.
            let down = self
                .s
                .phase
                .slice(self.s.down_e.at(0))
                .cast::<F16>()
                .ok_or("misaligned F16 view")?;
            let gate = at(&self.s.router, r * w.router + c.num_experts as usize);
            // A wide prefill layer's fused combine writes the residual as
            // BF16, reading it from there once it lives there.
            let res16_ok = self.ctx.route.res16_ok && self.s.res16.is_some();
            let res_rows = n as usize * w.hc;
            if !res16_ok {
                expand_res16(
                    stream,
                    self.ctx.route,
                    self.s.res16.as_ref(),
                    &mut self.s.res,
                    r * w.hc,
                    res_rows,
                )?;
            }
            let res16_in = self.ctx.route.res16_live;
            // Without a norm (the last layer's), the fused combine only
            // updates the residual.
            if self.wide_mixer && self.ctx.matrix_rows(n) {
                let (xn, xn_q8) = if xn_half {
                    (
                        Some(at_mut(&mut self.s.xn_half, r * w.hc)),
                        Some(at_mut(&mut self.s.xn_q8t, 0).range(0..q8t_bytes)),
                    )
                } else {
                    (None, None)
                };
                // The previous combine's deferred residual update comes first.
                let fused_w = fused_inject.filter(|_| deferred);
                let res16 = self.s.res16.as_mut().filter(|_| res16_ok).map(|b| at_mut(b, r * w.hc));
                let (steer_v, steer_c, steer_a) = self.ctx.lora.fused_term(steer);
                let fused = if deferred {
                    k::hc_combine_moe_f16_prior(
                        stream,
                        at_mut(&mut self.s.res, r * w.hc),
                        down,
                        at(&self.s.weights, r * w.used),
                        at(&self.s.shexp_out, r * w.hidden),
                        gate,
                        c.num_experts + 1,
                        used,
                        at_mut(&mut self.s.inject, inject_at),
                        parts,
                        gamma.map(DeviceTensor::view),
                        xn,
                        xn_q8,
                        n,
                        hidden,
                        streams,
                        eps,
                        at(&self.s.block_out, r * w.hidden),
                        at(&self.s.hc_defer_w, defer_at),
                        fused_w,
                        res16,
                        res16_in,
                        steer_v,
                        steer_c,
                        steer_a,
                        inject_rows,
                    )
                } else {
                    k::hc_combine_moe_f16(
                        stream,
                        at_mut(&mut self.s.res, r * w.hc),
                        down,
                        at(&self.s.weights, r * w.used),
                        at(&self.s.shexp_out, r * w.hidden),
                        gate,
                        c.num_experts + 1,
                        used,
                        at(&self.s.inject, inject_at),
                        parts,
                        gamma.map(DeviceTensor::view),
                        xn,
                        xn_q8,
                        n,
                        hidden,
                        streams,
                        eps,
                        res16,
                        res16_in,
                        steer_v,
                        steer_c,
                        steer_a,
                    )
                }
                .map_err(launch_error("fused MoE combine"))?;
                if fused == gufo_hip::Launch::Launched {
                    self.ctx.route.inject_fused = fused_w.map(|w| w.address());
                    if res16_ok {
                        self.ctx.route.res16_live = true;
                    }
                    return Ok(());
                }
            }
            expand_res16(
                stream,
                self.ctx.route,
                self.s.res16.as_ref(),
                &mut self.s.res,
                r * w.hc,
                res_rows,
            )?;
            if deferred {
                // Settle the update before the epilogue rewrites block_out.
                k::hc_apply_deferred(
                    stream,
                    at_mut(&mut self.s.res, r * w.hc),
                    at(&self.s.block_out, r * w.hidden),
                    at(&self.s.hc_defer_w, defer_at),
                    n,
                    hidden,
                )
                .map_err(launch_error("deferred residual update"))?;
                deferred = false;
            }
            k::moe_epilogue_vec4_f16(
                stream,
                down,
                at(&self.s.weights, r * w.used),
                at(&self.s.shexp_out, r * w.hidden),
                gate,
                c.num_experts + 1,
                at_mut(&mut self.s.block_out, r * w.hidden),
                n,
                used,
                hidden,
            )
            .map_err(launch_error("MoE epilogue"))?;
        }
        let defer_now = xn_half && defer && streams == 4;
        // A deferring F16 combine only reads the residual: it may stay BF16.
        let read16 = self.ctx.route.res16_live && !deferred && defer_now;
        if !read16 {
            self.ensure_res32(n)?;
        }
        if deferred {
            // Only a fused MoE combine follows a deferring one; settle the
            // update before anything else reads the residual.
            k::hc_apply_deferred(
                stream,
                at_mut(&mut self.s.res, r * w.hc),
                at(&self.s.block_out, r * w.hidden),
                at(&self.s.hc_defer_w, defer_at),
                n,
                hidden,
            )
            .map_err(launch_error("deferred residual update"))?;
        }
        if xn_half {
            let gamma = gamma.ok_or("combine without a norm")?;
            if defer_now {
                // The FFN combine that follows rereads this block output
                // (42 MB at 4,096 tokens) instead of this combine writing the
                // residual and the next reading it back (168 MB each).
                let res16 = self.s.res16.as_ref().filter(|_| read16).map(|b| at(b, r * w.hc));
                // A steered row is stored back for the combine that settles
                // the update.
                let (steer_v, steer_c, steer_a) = self.ctx.lora.fused_term(steer);
                let deferring = k::hc_combine_f16_deferred(
                    stream,
                    at_mut(&mut self.s.res, r * w.hc),
                    at_mut(&mut self.s.block_out, r * w.hidden),
                    at_mut(&mut self.s.inject, inject_at),
                    parts,
                    gamma.view(),
                    at_mut(&mut self.s.xn_half, r * w.hc),
                    Some(at_mut(&mut self.s.xn_q8t, 0).range(0..q8t_bytes)),
                    n,
                    hidden,
                    streams,
                    eps,
                    at_mut(&mut self.s.hc_defer_w, defer_at),
                    fused_inject,
                    res16,
                    steer_v,
                    steer_c,
                    steer_a,
                    inject_rows,
                )
                .map_err(launch_error("deferred combine"))?;
                if deferring == gufo_hip::Launch::Launched {
                    self.ctx.route.res_deferred = true;
                    self.ctx.route.inject_fused = fused_inject.map(|w| w.address());
                    return Ok(());
                }
            }
            let (steer_v, steer_c, steer_a) = self.ctx.lora.fused_term(steer);
            return k::hc_combine_f16(
                stream,
                at_mut(&mut self.s.res, r * w.hc),
                at(&self.s.block_out, r * w.hidden),
                at(&self.s.inject, inject_at),
                parts,
                gamma.view(),
                at_mut(&mut self.s.xn_half, r * w.hc),
                Some(at_mut(&mut self.s.xn_q8t, 0).range(0..q8t_bytes)),
                n,
                hidden,
                streams,
                eps,
                steer_v,
                steer_c,
                steer_a,
            )
            .map_err(launch_error("combine"));
        }
        // A decode batch's next mixer quantizes xn for its down projection:
        // the combine writes those rows as well, or joins that mixer's
        // single launch.
        if fuse_next && let (Some(gamma), Some(next)) = (gamma, next) {
            let (slot, _) = self.ctx.claim_q8(n, next.down.cols);
            self.ctx.record_q8(slot, at(&self.s.xn, r * w.hc), n, next.down.cols);
            self.ctx.route.xn_q8 = Some(slot);
            self.ctx.route.pending_combine = Some(PendingCombine {
                norm: gamma.view().address(),
                down: next.down.view().bytes().address(),
                row: r,
                res_at: r * w.hc,
                inject_at,
                inject_parts: parts,
                n,
                xn_slot: slot,
                moe: moe_vec,
                steer,
            });
            return Ok(());
        }
        if let (Some(gamma), Some(down)) = (gamma, next.map(|m| &m.down))
            && self.ctx.q8_vector(down, n)
            && down.cols == streams * hidden
        {
            let (slot, _) = self.ctx.claim_q8(n, down.cols);
            let rows_q8 = self.ctx.stage.x_q8[slot]
                .slice_mut(0..k::q8_1_bytes(n as usize, down.cols as usize));
            let (steer_v, steer_c, steer_a) = self.ctx.lora.fused_term(steer);
            let fused = k::hc_combine_q8_1(
                stream,
                at_mut(&mut self.s.res, r * w.hc),
                at(&self.s.block_out, r * w.hidden),
                at(&self.s.inject, inject_at),
                parts,
                gamma.view(),
                at_mut(&mut self.s.xn, r * w.hc),
                rows_q8,
                n,
                hidden,
                streams,
                eps,
                steer_v,
                steer_c,
                steer_a,
            )
            .map_err(launch_error("combine"))?;
            if fused == gufo_hip::Launch::Launched {
                self.ctx.record_q8(slot, at(&self.s.xn, r * w.hc), n, down.cols);
                self.ctx.route.xn_q8 = Some(slot);
                return Ok(());
            }
        }
        let (steer_v, steer_c, steer_a) = self.ctx.lora.fused_term(steer);
        k::hc_combine(
            stream,
            at_mut(&mut self.s.res, r * w.hc),
            at(&self.s.block_out, r * w.hidden),
            at(&self.s.inject, inject_at),
            parts,
            gamma.map(DeviceTensor::view),
            at_mut(&mut self.s.xn, r * w.hc),
            n,
            hidden,
            streams,
            eps,
            false,
            steer_v,
            steer_c,
            steer_a,
        )
        .map_err(launch_error("combine"))
    }
}

/// Expands a live BF16 residual (`count` values from element `at_row`) back
/// to `res` and marks it expanded (`EnsureRes32`); nothing to do unless
/// `res16` holds the residual (`route.res16_live`).
fn expand_res16(
    stream: &Stream,
    route: &mut Route,
    res16: Option<&DeviceBuffer<Bf16>>,
    res: &mut DeviceBuffer<f32>,
    at_row: usize,
    count: usize,
) -> Result<()> {
    if !std::mem::take(&mut route.res16_live) {
        return Ok(());
    }
    let res16 = res16.ok_or("a BF16 residual without its rows")?;
    k::expand_res16(
        stream,
        at(res16, at_row).range(0..count),
        at_mut(res, at_row).range(0..count),
        count,
    )
    .map_err(launch_error("BF16 residual expansion"))
}
