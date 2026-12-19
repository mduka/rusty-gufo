//! Gated DeltaNet, the linear-attention mixer.

use super::*;

/// Orders `stream` after `event` when dropped while one is set (`ZJoin`).
struct ZJoin<'a> {
    stream: &'a gufo_hip::Stream,
    event: Option<&'a gufo_hip::Event>,
}

impl Drop for ZJoin<'_> {
    fn drop(&mut self) {
        if let Some(event) = self.event {
            let _ = self.stream.wait_event(event);
        }
    }
}

/// What a chained pass's fused launch of one linear layer reads besides
/// its state (Gufo #1459's `GdnPending`): the session's pending-rollback and
/// chain words, the layer's ring of update rows and its rollback table.
pub(crate) struct GdnPending<'a> {
    pub keep: &'a DeviceIndices,
    pub chain: &'a DeviceIndices,
    pub ring: DeviceSliceMut<'a, f32>,
    pub table: DeviceSliceMut<'a, u8>,
}

impl Pass<'_> {
    /// Gated DeltaNet for one linear layer over `mixed` into `block_out`
    /// (`LinearAttention`). With the output projection, the decode weight
    /// prefetch reads it and `ffn_down`, the layer's FFN mixer down
    /// projection, once the input projections are queued. With `pending` the
    /// pass chains the layer's recurrent state (one fused launch).
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &mut self,
        l: &Linear,
        state: &mut LinearState,
        rows: &mut [RollbackRow],
        layer: usize,
        n: u32,
        speculative: bool,
        projections_ready: bool,
        project_output: bool,
        ffn_down: Option<&Matrix>,
        pending: Option<GdnPending<'_>>,
    ) -> Result<()> {
        self.linear_mixer(
            l,
            state,
            rows,
            layer,
            n,
            speculative,
            projections_ready,
            project_output,
            ffn_down,
            pending,
        )?;
        if project_output { self.steer_output(n, false) } else { Ok(()) }
    }

    /// The Gated DeltaNet of [`Pass::linear`] without the steering of its
    /// output (`DefaultLinearAttention`).
    #[allow(clippy::too_many_arguments)]
    fn linear_mixer(
        &mut self,
        l: &Linear,
        state: &mut LinearState,
        rows: &mut [RollbackRow],
        layer: usize,
        n: u32,
        speculative: bool,
        projections_ready: bool,
        project_output: bool,
        ffn_down: Option<&Matrix>,
        pending: Option<GdnPending<'_>>,
    ) -> Result<()> {
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        let stream = self.ctx.stream;
        let channels = c.ssm_conv_channels();
        let mut qkv_at = r * w.channels;
        let mut z_at = w.scratch_rows * w.channels + r * w.value;
        let mut qkv_stride = channels;
        let mut z_stride = c.ssm_value_dim();
        let mut convolved = false;
        // The pass rows of its in-pass checkpoints, ascending.
        let mut capture_tokens = [0u32; k::MAX_PASS_CHECKPOINTS];
        for (slot, checkpoint) in capture_tokens.iter_mut().zip(&self.checkpoints) {
            *slot = checkpoint.tokens;
        }
        let capture_count = self.checkpoints.len() as u32;
        // Until the gated DeltaNet queues its wait for the Z rows, every exit
        // orders the main stream after them: the side stream still writes
        // them (`ZJoin`).
        let mut z_join = ZJoin { stream, event: None };
        if let Some(ssm_in) = &l.ssm_in {
            // Wide prefill convolves q|k|v in the projection's LDS tile; the
            // raw boundary rows stay available for the rolling history.
            // Adapted input projections need the F32 rows the fused
            // convolution keeps in its tile (Gufo #2039).
            if !projections_ready
                && !speculative
                && self.ctx.wide_projections(n)
                && n <= self.ctx.max_batch
                && self.ctx.dense_f16_route(ssm_in, n)
                && !self.has_mixer_input_lora(true)
            {
                self.ctx.prepare_half(at(&self.s.mixed, r * w.hidden), n, ssm_in.cols as usize)?;
                let half = self.ctx.stage.x_half.slice(0..n as usize * ssm_in.cols as usize);
                let ([], [qkvz, conv_scratch]) =
                    self.s.phase.views([], [self.s.qkvz.at(r * w.qkvz), self.s.conv_scratch.at(0)]);
                // The Z rows feed only the output norm: the side stream
                // computes them beside the convolution boundary, the
                // alpha/beta GEMM and the recurrence; the epilogue waits for
                // them before it reads z. A capture keeps them on `stream`.
                let side = (!stream.is_recording()).then_some(self.ctx.side);
                let result = k::dense_f16_ssm_gemm(
                    stream,
                    ssm_in.view(),
                    half,
                    l.conv1d.view(),
                    state.conv_state.as_slice(),
                    qkvz,
                    conv_scratch,
                    n,
                    ssm_in.rows,
                    ssm_in.cols,
                    channels,
                    c.ssm_conv_kernel,
                    capture_tokens[0],
                    capture_tokens[1],
                    capture_tokens[2],
                    capture_tokens[3],
                    capture_count,
                    side.map(|side| &side.stream),
                    side.map(|side| &side.start),
                )
                .map_err(launch_error("fused SSM projection"))?;
                convolved = result == gufo_hip::Launch::Launched;
                if convolved && let Some(side) = side {
                    if let Err(error) = side.stream.record(&side.done) {
                        let _ = side.stream.synchronize();
                        return Err(format!("side stream join: {error}").into());
                    }
                    z_join.event = Some(&side.done);
                }
            }
            if !projections_ready && !convolved {
                self.ctx.dense(
                    ssm_in,
                    at(&self.s.mixed, r * w.hidden),
                    self.s.phase.slice_mut(self.s.qkvz.at(r * w.qkvz)),
                    n,
                )?;
            }
            qkv_at = r * w.qkvz;
            z_at = r * w.qkvz + channels as usize;
            qkv_stride = ssm_in.rows;
            z_stride = ssm_in.rows;
        } else if !projections_ready {
            let (qkv, gate) = (
                l.qkv.as_ref().ok_or("missing SSM projection")?,
                l.gate.as_ref().ok_or("missing SSM gate")?,
            );
            let x = at(&self.s.mixed, r * w.hidden);
            let q = self.ctx.quantize(x, n, c.hidden_size)?;
            let (qkv_part, z_part) =
                self.s.phase.slice_mut(self.s.qkvz.at(0)).split_at(w.scratch_rows * w.channels);
            self.ctx.dense_q(
                qkv,
                &q,
                qkv_part.range(r * w.channels..w.scratch_rows * w.channels),
            )?;
            let z_len = z_part.len();
            self.ctx.dense_q(gate, &q, z_part.range(r * w.value..z_len))?;
        }
        if !projections_ready && !convolved {
            self.add_mixer_inputs(l.ssm_in.as_ref(), true, r, n, self.lora_regime(n))?;
        }
        if project_output {
            self.prefetch(
                n,
                ffn_down.map(|down| (down, PREFETCH_MIXER_BYTES)),
                Some((&l.out, PREFETCH_OUTPUT_BYTES)),
            )?;
        }
        // An adapted output projection keeps rows the update reads: F32, or
        // contiguous F16 rows, never only tiled Q8 rows (Gufo #1538).
        let lora = if project_output { self.lora_at(Slot::MixerOut) } else { None };
        let regime = self.lora_regime(n);
        // One activation precision across prefill chunk boundaries.
        let tiled =
            self.ctx.matrix_rows(n) && l.out.format() == GgmlType::Q8_0 && n <= self.ctx.max_batch;
        let half_output = tiled && matches!((l.out.rows, l.out.cols), (2560, 6144) | (2048, 4096));
        // Wide prefill shifts successive F16 rows off the 12 KiB pitch; the
        // F32 scratch has room for the slightly padded rows.
        let half_stride =
            if half_output && lora.is_none() && n >= 1024 { l.out.cols + 32 } else { 0 };
        let row_split = self.ctx.matrix_rows(n) && !speculative;
        let (kh, vh, kernel, eps) =
            (c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_conv_kernel, c.rms_eps);
        // A decode pass runs as one launch (Gufo #1459, `GatedDeltaNet`'s
        // `fused_decode`: four taps, F32 rows, no in-pass checkpoint, no Z
        // wait), which also runs its alpha/beta projection (`GdnAlphaBeta`)
        // for the formats `small_gemm` takes; same bytes as the separate
        // launches.
        let fused = n <= VEC_BATCH
            && !row_split
            && !tiled
            && capture_count == 0
            && z_join.event.is_none()
            && !convolved
            && kernel == 4
            && channels.is_multiple_of(256)
            && vh <= 64;
        let ab = &l.alpha_beta;
        let project_inside = fused
            && !projections_ready
            && !self.ctx.matrix_rows(n)
            && ab.rows == 2 * vh
            && matches!(ab.format(), GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16);
        if !projections_ready && !project_inside {
            self.ctx.dense(
                ab,
                at(&self.s.mixed, r * w.hidden),
                self.s.phase.slice_mut(self.s.alpha_beta.at(r * w.alpha_beta)),
                n,
            )?;
        }
        let saved = if speculative { n.saturating_sub(1) as usize } else { 0 };
        // Only the fused launch reads and writes a chain; it takes every
        // rollback row, which the history word may name.
        if pending.is_some() && !fused {
            return Err("a chained pass needs the fused Gated DeltaNet launch".into());
        }
        let given = if pending.is_some() { rows.len() } else { saved };
        let (first, rest) =
            rows[..given].split_first_mut().map_or((None, &mut [][..]), |(f, r)| (Some(f), r));
        fn slices(
            row: &mut RollbackRow,
            layer: usize,
        ) -> (DeviceSliceMut<'_, f32>, DeviceSliceMut<'_, f32>) {
            let (conv_at, state_at) = row.layers[layer].expect("rollback row of a linear layer");
            let (conv, state) = row.buffer.as_mut_slice().split_at(state_at);
            (conv.range(conv_at..state_at), state)
        }
        let (conv_first, state_first) = match first {
            Some(row) => {
                let (conv, state) = slices(row, layer);
                (Some(conv), Some(state))
            }
            None => (None, None),
        };
        let mut conv_rest = Vec::with_capacity(rest.len());
        let mut state_rest = Vec::with_capacity(rest.len());
        for row in rest.iter_mut() {
            let (conv, state) = slices(row, layer);
            conv_rest.push(conv);
            state_rest.push(state);
        }
        let rest_count = conv_rest.len() as u32;
        // The recurrent state and history a pass ending at each checkpoint
        // leaves.
        let mut states = [None, None, None, None];
        let mut histories = [None, None, None, None];
        for ((state_slot, history_slot), checkpoint) in
            states.iter_mut().zip(histories.iter_mut()).zip(&mut self.checkpoints)
        {
            let (history, state) = checkpoint
                .storage
                .linear_mut(layer)
                .ok_or("checkpoint storage without this linear layer")?;
            *state_slot = Some(state);
            *history_slot = Some(history);
        }
        let [s0, s1, s2, s3] = states;
        let [h0, h1, h2, h3] = histories;
        let ([qkv, z], [alpha_beta, conv_scratch, qn, kn, raw, gdn_out]) = self.s.phase.views(
            [self.s.qkvz.at(qkv_at), self.s.qkvz.at(z_at)],
            [
                self.s.alpha_beta.at(r * w.alpha_beta),
                self.s.conv_scratch.at(0),
                self.s.qn.at(r * w.key),
                self.s.kn.at(r * w.key),
                self.s.gdn_raw.at(r * w.value),
                self.s.gdn_out.at(r * w.value),
            ],
        );
        let q8_bytes = k::q8_tiled_bytes(n as usize, w.value);
        // The decode output projection reads the epilogue's Q8_1 rows.
        let rows = project_output
            && !half_output
            && !tiled
            && self.ctx.q8_vector(&l.out, n)
            && l.out.cols as usize == w.value
            && l.out.cols.is_multiple_of(512);
        let mut rows_slot = None;
        if tiled && !half_output && lora.is_none() {
            // The tiled kernel below writes its output projection's rows over
            // `x_q8t`, with or without that projection.
            self.ctx.stage.q8t_src = None;
        }
        let result = if fused {
            let rows_q8 = rows.then(|| {
                let (slot, rows_q8) = self.ctx.claim_q8(n, l.out.cols);
                rows_slot = Some(slot);
                rows_q8
            });
            let mut states: [Option<DeviceSliceMut<'_, f32>>; ROLLBACK_ROWS as usize] =
                Default::default();
            let mut convs: [Option<DeviceSliceMut<'_, f32>>; ROLLBACK_ROWS as usize] =
                Default::default();
            states[0] = state_first;
            convs[0] = conv_first;
            for (i, (s, h)) in state_rest.into_iter().zip(conv_rest).enumerate() {
                states[i + 1] = Some(s);
                convs[i + 1] = Some(h);
            }
            let [s0, s1, s2, s3, s4, s5, s6] = states;
            let [h0, h1, h2, h3, h4, h5, h6] = convs;
            let x = at(&self.s.mixed, r * w.hidden);
            let fused_state = self.s.gdn_fused_state.as_mut_slice();
            let snapshot_rows = saved as u32;
            let result = match (pending, project_inside) {
                (Some(p), true) => k::gated_delta_net_fused_project_pending(
                    stream,
                    qkv,
                    qkv_stride,
                    z,
                    z_stride,
                    alpha_beta,
                    l.conv1d.view(),
                    l.a.view(),
                    l.dt.view(),
                    l.norm.view(),
                    state.conv_state.as_mut_slice(),
                    conv_scratch,
                    qn,
                    kn,
                    raw,
                    state.state.as_mut_slice(),
                    gdn_out,
                    rows_q8,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    h0,
                    h1,
                    h2,
                    h3,
                    h4,
                    h5,
                    h6,
                    snapshot_rows,
                    ab.view(),
                    x,
                    ab.cols,
                    p.keep.view(),
                    p.chain.view(),
                    Some(p.ring),
                    p.table,
                    given as u32,
                    n,
                    kh,
                    vh,
                    eps,
                    fused_state,
                    k::GDN_FUSED_STATE_WORDS,
                ),
                (Some(p), false) => k::gated_delta_net_fused_pending(
                    stream,
                    qkv,
                    qkv_stride,
                    z,
                    z_stride,
                    alpha_beta,
                    l.conv1d.view(),
                    l.a.view(),
                    l.dt.view(),
                    l.norm.view(),
                    state.conv_state.as_mut_slice(),
                    conv_scratch,
                    qn,
                    kn,
                    raw,
                    state.state.as_mut_slice(),
                    gdn_out,
                    rows_q8,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    h0,
                    h1,
                    h2,
                    h3,
                    h4,
                    h5,
                    h6,
                    snapshot_rows,
                    p.keep.view(),
                    p.chain.view(),
                    Some(p.ring),
                    p.table,
                    given as u32,
                    n,
                    kh,
                    vh,
                    eps,
                    fused_state,
                    k::GDN_FUSED_STATE_WORDS,
                ),
                (None, true) => k::gated_delta_net_fused_project(
                    stream,
                    qkv,
                    qkv_stride,
                    z,
                    z_stride,
                    alpha_beta,
                    l.conv1d.view(),
                    l.a.view(),
                    l.dt.view(),
                    l.norm.view(),
                    state.conv_state.as_mut_slice(),
                    conv_scratch,
                    qn,
                    kn,
                    raw,
                    state.state.as_mut_slice(),
                    gdn_out,
                    rows_q8,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    h0,
                    h1,
                    h2,
                    h3,
                    h4,
                    h5,
                    h6,
                    snapshot_rows,
                    ab.view(),
                    x,
                    ab.cols,
                    n,
                    kh,
                    vh,
                    eps,
                    fused_state,
                    k::GDN_FUSED_STATE_WORDS,
                ),
                (None, false) => k::gated_delta_net_fused(
                    stream,
                    qkv,
                    qkv_stride,
                    z,
                    z_stride,
                    alpha_beta,
                    l.conv1d.view(),
                    l.a.view(),
                    l.dt.view(),
                    l.norm.view(),
                    state.conv_state.as_mut_slice(),
                    conv_scratch,
                    qn,
                    kn,
                    raw,
                    state.state.as_mut_slice(),
                    gdn_out,
                    rows_q8,
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    s5,
                    s6,
                    h0,
                    h1,
                    h2,
                    h3,
                    h4,
                    h5,
                    h6,
                    snapshot_rows,
                    n,
                    kh,
                    vh,
                    eps,
                    fused_state,
                    k::GDN_FUSED_STATE_WORDS,
                ),
            };
            // The host checks above are the launch's own: it declines
            // nothing here.
            result
        } else if half_stride != 0 {
            k::gated_delta_net_half_strided(
                stream,
                qkv,
                qkv_stride,
                z,
                z_stride,
                alpha_beta.as_const(),
                l.conv1d.view(),
                l.a.view(),
                l.dt.view(),
                l.norm.view(),
                state.conv_state.as_mut_slice(),
                conv_scratch,
                qn,
                kn,
                raw,
                state.state.as_mut_slice(),
                half_mut(gdn_out)?,
                state_first,
                conv_first,
                &mut state_rest,
                &mut conv_rest,
                rest_count,
                n,
                kh,
                vh,
                kernel,
                row_split,
                convolved,
                eps,
                half_stride,
                s0,
                s1,
                s2,
                s3,
                h0,
                h1,
                h2,
                h3,
                capture_tokens[0],
                capture_tokens[1],
                capture_tokens[2],
                capture_tokens[3],
                capture_count,
                z_join.event,
            )
        } else if half_output {
            k::gated_delta_net_half(
                stream,
                qkv,
                qkv_stride,
                z,
                z_stride,
                alpha_beta.as_const(),
                l.conv1d.view(),
                l.a.view(),
                l.dt.view(),
                l.norm.view(),
                state.conv_state.as_mut_slice(),
                conv_scratch,
                qn,
                kn,
                raw,
                state.state.as_mut_slice(),
                half_mut(gdn_out)?,
                state_first,
                conv_first,
                &mut state_rest,
                &mut conv_rest,
                rest_count,
                n,
                kh,
                vh,
                kernel,
                row_split,
                convolved,
                eps,
                s0,
                s1,
                s2,
                s3,
                h0,
                h1,
                h2,
                h3,
                capture_tokens[0],
                capture_tokens[1],
                capture_tokens[2],
                capture_tokens[3],
                capture_count,
                z_join.event,
            )
        } else if tiled && lora.is_none() {
            k::gated_delta_net_q8(
                stream,
                qkv,
                qkv_stride,
                z,
                z_stride,
                alpha_beta.as_const(),
                l.conv1d.view(),
                l.a.view(),
                l.dt.view(),
                l.norm.view(),
                state.conv_state.as_mut_slice(),
                conv_scratch,
                qn,
                kn,
                raw,
                state.state.as_mut_slice(),
                self.ctx.stage.x_q8t.slice_mut(0..q8_bytes),
                state_first,
                conv_first,
                &mut state_rest,
                &mut conv_rest,
                rest_count,
                n,
                kh,
                vh,
                kernel,
                row_split,
                convolved,
                eps,
                s0,
                s1,
                s2,
                s3,
                h0,
                h1,
                h2,
                h3,
                capture_tokens[0],
                capture_tokens[1],
                capture_tokens[2],
                capture_tokens[3],
                capture_count,
                z_join.event,
            )
        } else if rows {
            let (slot, rows_q8) = self.ctx.claim_q8(n, l.out.cols);
            rows_slot = Some(slot);
            k::gated_delta_net_q8_1(
                stream,
                qkv,
                qkv_stride,
                z,
                z_stride,
                alpha_beta.as_const(),
                l.conv1d.view(),
                l.a.view(),
                l.dt.view(),
                l.norm.view(),
                state.conv_state.as_mut_slice(),
                conv_scratch,
                qn,
                kn,
                raw,
                state.state.as_mut_slice(),
                gdn_out,
                rows_q8,
                state_first,
                conv_first,
                &mut state_rest,
                &mut conv_rest,
                rest_count,
                n,
                kh,
                vh,
                kernel,
                row_split,
                convolved,
                eps,
                s0,
                s1,
                s2,
                s3,
                h0,
                h1,
                h2,
                h3,
                capture_tokens[0],
                capture_tokens[1],
                capture_tokens[2],
                capture_tokens[3],
                capture_count,
                z_join.event,
            )
        } else {
            k::gated_delta_net(
                stream,
                qkv,
                qkv_stride,
                z,
                z_stride,
                alpha_beta.as_const(),
                l.conv1d.view(),
                l.a.view(),
                l.dt.view(),
                l.norm.view(),
                state.conv_state.as_mut_slice(),
                conv_scratch,
                qn,
                kn,
                raw,
                state.state.as_mut_slice(),
                gdn_out,
                state_first,
                conv_first,
                &mut state_rest,
                &mut conv_rest,
                rest_count,
                n,
                kh,
                vh,
                kernel,
                row_split,
                convolved,
                eps,
                s0,
                s1,
                s2,
                s3,
                h0,
                h1,
                h2,
                h3,
                capture_tokens[0],
                capture_tokens[1],
                capture_tokens[2],
                capture_tokens[3],
                capture_count,
                z_join.event,
            )
        };
        launched(result, "gated DeltaNet failed")?;
        // The gated DeltaNet waited for the Z rows.
        z_join.event = None;
        if !project_output {
            return Ok(());
        }
        let mut out = at_mut(&mut self.s.block_out, r * w.hidden);
        if half_stride != 0 {
            let half = self
                .s
                .phase
                .slice(self.s.gdn_out.at(r * w.value))
                .cast::<F16>()
                .ok_or("misaligned F16 view")?;
            let stride = half_stride as usize;
            return launched(
                k::dense_f16_gemm_strided(
                    stream,
                    l.out.view(),
                    half.range(0..(n as usize - 1) * stride + l.out.cols as usize),
                    out.range(0..n as usize * w.hidden),
                    n as usize,
                    l.out.rows as usize,
                    l.out.cols as usize,
                    stride,
                ),
                "SSM output F16 GEMM failed",
            );
        }
        if half_output {
            let half = self
                .s
                .phase
                .slice(self.s.gdn_out.at(r * w.value))
                .cast::<F16>()
                .ok_or("misaligned F16 view")?;
            launched(
                k::dense_f16_gemm(
                    stream,
                    l.out.view(),
                    half.range(0..n as usize * w.value),
                    out.reborrow().range(0..n as usize * w.hidden),
                    n as usize,
                    l.out.rows as usize,
                    l.out.cols as usize,
                ),
                "SSM output F16 GEMM failed",
            )?;
            if let Some(site) = lora {
                self.ctx
                    .lora
                    .add_fp16(stream, site, half, out, n, regime, None)
                    .map_err(launch_error("SSM output adapter"))?;
            }
            return Ok(());
        }
        if tiled && lora.is_none() {
            return launched(
                k::w8a8_gemm(
                    stream,
                    l.out.view(),
                    self.ctx.stage.x_q8t.slice(0..q8_bytes),
                    out.range(0..n as usize * w.hidden),
                    n as usize,
                    l.out.rows as usize,
                    l.out.cols as usize,
                ),
                "W8A8 GEMM failed",
            );
        }
        let gdn_out = self.s.phase.slice(self.s.gdn_out.at(r * w.value));
        if let Some(slot) = rows_slot {
            let q = self.ctx.record_q8(slot, gdn_out, n, l.out.cols);
            self.ctx.dense_q(&l.out, &q, out.reborrow())?;
        } else {
            self.ctx.dense(&l.out, gdn_out, out.reborrow(), n)?;
        }
        if let Some(site) = lora {
            self.ctx
                .lora
                .add(stream, site, gdn_out, out, n, regime, None)
                .map_err(launch_error("SSM output adapter"))?;
        }
        Ok(())
    }
}
