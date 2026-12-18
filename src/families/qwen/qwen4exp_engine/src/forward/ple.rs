//! The per-layer embedding (PLE) injection, its upload and the draft
//! logits over the PLE table.

use super::*;

/// The logits of a session's draft table for the quantized row `q`
/// (`DraftTableLogits`): its own rows with empty slots at -infinity, then
/// the rows of the shared extension groups it holds, in group order
/// ([`crate::device::DraftExtensionRows`], Gufo #1872); `table_rows`
/// values in all.
pub(crate) fn draft_table_logits(
    ctx: &mut Ctx<'_>,
    head: &DraftHead,
    table: &DraftTable,
    q: &Q8Input<'_>,
    vocab: u32,
    mut out: DeviceSliceMut<'_, f32>,
) -> Result<()> {
    let slot = q.slot.ok_or("draft head without Q8_1 rows")?;
    let bytes = k::q8_1_bytes(1, q.k as usize);
    let own = head.table_rows();
    launched(
        k::mmq_q8_dense_vec(
            ctx.stream,
            QuantSlice::new(table.rows.as_slice(), GgmlType::Q8_0),
            ctx.stage.x_q8[slot].slice(0..bytes),
            out.reborrow().range(0..own as usize),
            own,
            1,
            q.k,
        ),
        "draft table GEMV failed",
    )?;
    k::mask_draft_logits(
        ctx.stream,
        out.reborrow().range(0..own as usize),
        table.ids.slice(0..own as usize),
        own,
        vocab,
    )
    .map_err(launch_error("draft table mask"))?;
    let Some(extension) = head.extension.as_ref().filter(|_| table.extension != 0) else {
        return Ok(());
    };
    let mut at = own as usize;
    extension.for_each_run(table.extension, |first, count| {
        let rows = extension.run(first, count).ok_or("draft extension rows")?;
        let out = out.reborrow().range(at..at + count as usize);
        if rows.format() == GgmlType::Q4K {
            ctx.dense(&rows, q.x, out, 1)?;
        } else {
            ctx.dense_q(&rows, q, out)?;
        }
        at += count as usize;
        Ok(())
    })
}

/// A mixer's F32 inject weights, which its combine can apply
/// (`InjectWeights`).
pub(crate) fn inject_weights(m: &Mixer) -> Option<DeviceSlice<'_, f32>> {
    m.inject.as_ref().and_then(Matrix::floats)
}

impl Pass<'_> {
    /// The PLE injection into the residual (`Ple`). `embeddings_ready`: the
    /// n-gram rows are in `ple_emb` already; otherwise this waits for the
    /// disk read and uploads them. `projected`: a decode batch projected,
    /// normed and gated these rows with every session's at once
    /// (`PleProjectRows`); this runs the convolution and injection only.
    #[allow(clippy::too_many_arguments)]
    pub fn ple(
        &mut self,
        p: &Ple,
        history: &mut DeviceBuffer<f32>,
        rows: &mut [RollbackRow],
        n: u32,
        speculative: bool,
        embeddings_ready: bool,
        projected: bool,
    ) -> Result<()> {
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        let stream = self.ctx.stream;
        if !embeddings_ready {
            self.wait_ple()?;
            self.upload_ple(n)?;
            // The table is free again: read the named successor's rows
            // during this pass. A pass that stops between layer groups starts
            // the read after its first stop, whose decodes would first wait
            // for it.
            if self.prefetch.defer_start {
                self.prefetch.start_deferred = self.prefetch.next.is_some();
            } else if let Some(ngram) = self.ngram {
                self.prefetch.start(ngram);
            }
        }
        let hc_dim = c.hc_dim();
        if !projected {
            let emb = at(&self.s.ple_emb, r * w.ple);
            let q = self.ctx.quantize(emb, n, c.ple_embedding_dim())?;
            self.ctx.dense_q(&p.key, &q, self.s.phase.slice_mut(self.s.hc_gate.at(r * w.hc)))?;
            self.ctx.dense_q(&p.value, &q, at_mut(&mut self.s.block_out, r * w.hidden))?;
            self.ple_gate_rows(p, n)?;
        }
        // Rows for the proper prefixes of a speculative batch only.
        let saved = if speculative { n.saturating_sub(1) as usize } else { 0 };
        let mut snapshots: Vec<DeviceSliceMut<'_, f32>> = rows[..saved]
            .iter_mut()
            .map(|row| {
                let at = row.ple.unwrap_or(0);
                let len = row.buffer.len();
                row.buffer.slice_mut(at..len)
            })
            .collect();
        // Each checkpoint's history, before the convolution advances it.
        for checkpoint in &mut self.checkpoints {
            let tokens = checkpoint.tokens;
            let destination =
                checkpoint.storage.ple_mut().ok_or("checkpoint storage without PLE history")?;
            k::history_prefix(
                stream,
                self.s.phase.slice(self.s.hc_gate.at(r * w.hc)),
                hc_dim,
                history.as_slice(),
                destination,
                tokens,
                hc_dim,
                c.ple_conv_history(),
            )
            .map_err(launch_error("checkpoint PLE history"))?;
        }
        launched(
            k::ple_conv(
                stream,
                self.s.phase.slice(self.s.hc_gate.at(r * w.hc)),
                p.conv1d.view(),
                history.as_mut_slice(),
                self.s.ple_history_scratch.as_mut_slice(),
                at_mut(&mut self.s.xn, r * w.hc),
                &mut snapshots,
                saved as u32,
                n,
                hc_dim,
                c.ple_conv_kernel,
                c.ple_ngram_size,
            ),
            "PLE convolution failed",
        )?;
        let count = n as usize * w.hc;
        k::ple_inject(
            stream,
            at_mut(&mut self.s.res, r * w.hc).range(0..count),
            self.s.phase.slice(self.s.qkvz.at(r * w.hc)).range(0..count),
            at(&self.s.xn, r * w.hc).range(0..count),
            count,
        )
        .map_err(launch_error("PLE inject"))
    }

    /// The PLE key and query norms, the gate and the convolution's input
    /// norm over `n` rows from this pass's row: the key projection in
    /// `hc_gate`, the value projection in `block_out`; the gated rows land
    /// in `qkvz` at the rows' HC stride, the convolution's input in
    /// `hc_gate`.
    pub(crate) fn ple_gate_rows(&mut self, p: &Ple, n: u32) -> Result<()> {
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        let stream = self.ctx.stream;
        let hc_dim = c.hc_dim();
        let (streams, eps) = (c.hc_count, c.rms_eps);
        let norm = |e| launch_error("PLE norm")(e);
        k::rms_norm_rows_in_place(
            stream,
            p.norm_key.view(),
            self.s.phase.slice_mut(self.s.hc_gate.at(r * w.hc)),
            n,
            hc_dim,
            streams,
            eps,
        )
        .map_err(norm)?;
        k::rms_norm_rows(
            stream,
            at(&self.s.res, r * w.hc),
            p.norm_query.view(),
            at_mut(&mut self.s.xn, r * w.hc),
            n,
            hc_dim,
            streams,
            eps,
        )
        .map_err(norm)?;
        let ([key], [gated]) =
            self.s.phase.views([self.s.hc_gate.at(r * w.hc)], [self.s.qkvz.at(r * w.hc)]);
        k::ple_gate(
            stream,
            key,
            at(&self.s.xn, r * w.hc),
            at(&self.s.block_out, r * w.hidden),
            gated,
            n,
            c.hidden_size,
            streams,
        )
        .map_err(launch_error("PLE gate"))?;
        let ([gated], [conv]) =
            self.s.phase.views([self.s.qkvz.at(r * w.hc)], [self.s.hc_gate.at(r * w.hc)]);
        k::rms_norm_rows(stream, gated, p.norm_conv.view(), conv, n, hc_dim, streams, eps)
            .map_err(norm)
    }

    /// Small-head draft logits of `mixed` row `row` into `logits` row
    /// `row` (rows of the small head's width): the prefix rows, then the
    /// session's table rows (`DraftLogits`). With `sketch` (a greedy draft:
    /// only its argmax and confidence are read), the prefix rows near the
    /// argmax are exact and the rest come from the head's two-bit sketch
    /// (Gufo #1459): the argmax is the dense head's, and the confidence gate
    /// sums sketch terms for the tail.
    pub fn draft_logits(
        &mut self,
        draft: &DraftHead,
        table: &DraftTable,
        row: usize,
        sketch: bool,
    ) -> Result<()> {
        let vocab = self.c().vocab_size;
        let cols = draft.prefix.cols;
        let prefix = draft.prefix.rows as usize;
        let small = prefix + table.table_rows as usize;
        let at_row = row * small;
        let x = at(&self.s.mixed, row * cols as usize);
        if let Some(s) = draft.sketch.as_ref().filter(|_| sketch && draft.requantized()) {
            let q = self.ctx.quantize(x, 1, cols)?;
            let slot = q.slot.ok_or("the draft head's input has no Q8_1 rows")?;
            let bytes = k::q8_1_bytes(1, cols as usize);
            launched(
                k::mmq_q4k_sketch_vec(
                    self.ctx.stream,
                    s.codes.view(),
                    s.scales.view(),
                    s.row_scales.view(),
                    draft.prefix.view(),
                    self.ctx.stage.x_q8[slot].slice(0..bytes),
                    self.s.logits.slice_mut(at_row..at_row + prefix),
                    self.s.draft_sketch_counters.as_mut_slice(),
                    draft.prefix.rows,
                    cols,
                    DRAFT_SKETCH_MARGIN,
                ),
                "Q4_K draft head sketch failed",
            )?;
            return draft_table_logits(
                &mut self.ctx,
                draft,
                table,
                &q,
                vocab,
                self.s.logits.slice_mut(at_row + prefix..at_row + small),
            );
        }
        if draft.requantized() {
            self.ctx.dense(
                &draft.prefix,
                x,
                self.s.logits.slice_mut(at_row..at_row + prefix),
                1,
            )?;
        }
        let q = self.ctx.quantize(x, 1, cols)?;
        if !draft.requantized() {
            self.ctx.dense_q(
                &draft.prefix,
                &q,
                self.s.logits.slice_mut(at_row..at_row + prefix),
            )?;
        }
        draft_table_logits(
            &mut self.ctx,
            draft,
            table,
            &q,
            vocab,
            self.s.logits.slice_mut(at_row + prefix..at_row + small),
        )
    }

    /// The Q4_K draft prefix's logits of the first `rows` (1-8) rows of
    /// `mixed`, greedy draft rows `prefix.rows` apart in `out`, through the
    /// head's two-bit sketch (`DraftSketchLogits`, Gufo #2088): each row as
    /// [`Self::draft_logits`]'s sketch route gives it. False, with nothing
    /// launched, for a head without a sketch or rows other than 2,048 wide.
    pub fn draft_sketch_rows(
        &mut self,
        draft: &DraftHead,
        rows: u32,
        out: DeviceSliceMut<'_, f32>,
    ) -> Result<bool> {
        let cols = draft.prefix.cols;
        let Some(s) = draft.sketch.as_ref().filter(|_| draft.requantized()) else {
            return Ok(false);
        };
        if cols != 2048 || rows == 0 || rows > k::Q4K_SKETCH_ROWS {
            return Ok(false);
        }
        let q = self.ctx.quantize(at(&self.s.mixed, 0), rows, cols)?;
        let slot = q.slot.ok_or("the draft head's input has no Q8_1 rows")?;
        let bytes = k::q8_1_bytes(rows as usize, cols as usize);
        launched(
            k::mmq_q4k_sketch_rows(
                self.ctx.stream,
                s.codes.view(),
                s.scales.view(),
                s.row_scales.view(),
                draft.prefix.view(),
                self.ctx.stage.x_q8[slot].slice(0..bytes),
                out,
                self.s.draft_sketch_counters.as_mut_slice(),
                draft.prefix.rows,
                rows,
                cols,
                draft.prefix.rows,
                DRAFT_SKETCH_MARGIN,
            ),
            "Q4_K draft head sketch failed",
        )?;
        Ok(true)
    }

    /// Waits for the n-gram rows (`WaitPle`).
    pub fn wait_ple(&mut self) -> Result<()> {
        let pending = std::mem::replace(self.ple_pending, false);
        let ngram = self.ngram.ok_or("n-gram table is not open")?;
        let ple = self.host.ple.as_mut().ok_or("n-gram rows without a PLE layer")?;
        let prefetch = &mut *self.prefetch;
        let ok = if pending && std::mem::take(&mut prefetch.claimed) {
            // Prefetched rows: still in the table, or complete beside it.
            if std::mem::take(&mut prefetch.pending) {
                ngram.wait_read(ple.host_mut()?)
            } else if std::mem::take(&mut prefetch.ready) {
                // Every n-gram head's row of every claimed token.
                let count = prefetch.tokens.len() * self.ctx.config().ple_embedding_dim() as usize;
                ple.host_mut()?[..count].copy_from_slice(&prefetch.rows[..count]);
                true
            } else {
                false
            }
        } else {
            pending && ngram.wait_read(ple.host_mut()?)
        };
        if !ok {
            return Err("n-gram table read failed".into());
        }
        Ok(())
    }

    /// Enqueues the upload of `n` rows of n-gram embeddings.
    pub fn upload_ple(&mut self, n: u32) -> Result<()> {
        let count = n as usize * self.w.ple;
        let at = self.row * self.w.ple;
        let ple = self.host.ple.as_mut().ok_or("n-gram rows without a PLE layer")?;
        self.ctx
            .stream
            .upload_async_front(ple, count, self.s.ple_emb.slice_mut(at..at + count))
            .map_err(|e| Error::Other(format!("n-gram upload: {e}")))
    }
}
