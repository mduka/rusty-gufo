//! The mixture of experts: routing, its hints, and the expert GEMMs.

use super::*;
use crate::lora::HalfRuns;

impl Pass<'_> {
    /// Router, shared expert and routed experts over `mixed` into
    /// `block_out` (`Moe`), steered when the pass's plan steers.
    pub fn moe(&mut self, m: &Moe, n: u32, last_only: bool) -> Result<()> {
        self.moe_ffn(m, n, last_only)?;
        self.steer_output(n, true)
    }

    /// [`Pass::moe`] without the steering of its output (`DefaultMoeFfn`).
    fn moe_ffn(&mut self, m: &Moe, n: u32, last_only: bool) -> Result<()> {
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        let stream = self.ctx.stream;
        let used = c.num_experts_used;
        let slots = (n * used) as usize;
        // Router logits and the shared-expert gate come out of one GEMM. A
        // decode pass projects and selects in one launch (Gufo #1459,
        // `RouterFusedKernel`), with the same bytes.
        let ids_at = r * w.used;
        let router = &m.router;
        let fused = !self.ctx.matrix_rows(n)
            && router.rows == c.num_experts + 1
            && matches!(router.format(), GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
            && k::router_fused(
                stream,
                router.view(),
                at(&self.s.mixed, r * w.hidden).range(0..(n * router.cols) as usize),
                at_mut(&mut self.s.router, r * w.router).range(0..(n * router.rows) as usize),
                self.s.ids.slice_mut(ids_at..ids_at + slots),
                at_mut(&mut self.s.weights, r * w.used),
                n,
                router.rows,
                router.cols,
                c.num_experts,
                used,
                self.s.router_fused_state.as_mut_slice(),
                k::ROUTER_FUSED_STATE_WORDS,
            )
            .map_err(launch_error("fused router"))?
                == gufo_hip::Launch::Launched;
        if !fused {
            self.ctx.dense(
                &m.router,
                at(&self.s.mixed, r * w.hidden),
                at_mut(&mut self.s.router, r * w.router),
                n,
            )?;
            k::router_top_k(
                stream,
                at(&self.s.router, r * w.router),
                c.num_experts + 1,
                self.s.ids.slice_mut(ids_at..ids_at + slots),
                at_mut(&mut self.s.weights, r * w.used),
                n,
                c.num_experts,
                used,
            )
            .map_err(launch_error("router"))?;
        }
        if self.ctx.route.expert_matrix_rows(n) {
            k::expert_counts(
                stream,
                self.s.ids.slice(ids_at..ids_at + slots),
                self.s.expert_counts.view_mut(),
                n,
                c.num_experts,
                used,
            )
            .map_err(launch_error("expert counts"))?;
            self.host.counts_tokens = n;
            stream.download_async(self.s.expert_counts.view().values(), &mut self.host.counts)?;
        }
        // The shared expert does not depend on routing: queued after the
        // count download, before the host prepares the routed dispatch. The
        // side stream runs it beside the routed experts; any gain depends on
        // the workload, as both read weights and can contend for memory
        // bandwidth. The shared expert writes its own scratch and may
        // quantize `mixed` into `x_q8t`: the fork hands those to the side, so
        // no main-stream work may use them before the epilogue joins it.
        // Only the Q8_0 shared expert overlaps: its kernels take the stream,
        // while the BF16, F16 and F32 routes go through BLAS handles bound to
        // the main stream. Inside a graph the side joins the capture through
        // the fork and leaves it at the join (`Stream::fork`).
        //
        // Decode passes (1 to 8 rows) overlap where the executor measured it
        // to pay for its joins (`decode_overlap`); the 9-32-row route stays
        // serial. Both streams may read the Q8_1 rows of `mixed` the mixer
        // left in an `x_q8` slot; the side quantizes into the other slots, and
        // the routed experts then quantize their input themselves.
        let decode = !self.ctx.route.expert_matrix_rows(n);
        let shared_rows = if decode {
            self.ctx
                .held_q8(self.ctx.route.mixed_q8, at(&self.s.mixed, r * w.hidden), n, c.hidden_size)
                .and_then(|q| q.slot)
                .filter(|&slot| self.ctx.stage.q8_slot != slot)
        } else {
            None
        };
        let overlap = (!decode || (self.ctx.decode_overlap && n <= VEC_BATCH))
            && !last_only
            && [&m.shexp_gate, &m.shexp_up, &m.shexp_down]
                .iter()
                .all(|w| w.format() == GgmlType::Q8_0);
        let shared_lora = [Slot::SharedGate, Slot::SharedUp, Slot::SharedDown]
            .into_iter()
            .any(|slot| self.lora_at(slot).is_some());
        let fork = if overlap {
            let side = self.ctx.side;
            let fork = stream
                .fork(&side.stream, &side.start, &side.done)
                .map_err(|e| format!("side stream fork: {e}"))?;
            let slots = &self.ctx.stage.x_q8;
            fork.lend(self.s.mixed.allocation())
                .and_then(|()| match shared_rows {
                    Some(slot) => fork.lend(slots[slot].allocation()),
                    None => Ok(()),
                })
                .and_then(|()| {
                    [
                        self.s.shexp_up.allocation(),
                        self.s.shexp_gate.allocation(),
                        self.s.shexp_half.allocation(),
                        self.s.shexp_out.allocation(),
                        self.ctx.stage.x_q8t.allocation(),
                    ]
                    .into_iter()
                    .chain(
                        (0..slots.len())
                            .filter(|&slot| decode && Some(slot) != shared_rows)
                            .map(|slot| slots[slot].allocation()),
                    )
                    // The shared expert's adapter updates take the rank
                    // scratch on the side; the routed experts use none.
                    .chain(shared_lora.then(|| self.ctx.lora.scratch_allocation()).flatten())
                    .try_for_each(|memory| fork.hand_over(memory))
                })
                .map_err(|e| format!("side stream fork: {e}"))?;
            self.ctx.stream = &side.stream;
            Some(fork)
        } else {
            None
        };
        let shared = self.shared_expert(m, n);
        self.ctx.stream = stream;
        // Beside the side's work the routed experts read only the rows both
        // streams share.
        let shared_q8 = shared?.filter(|&slot| fork.is_none() || shared_rows == Some(slot));
        if last_only
            && m.gate_exps.format() == GgmlType::Q8_0
            && m.up_exps.format() == GgmlType::Q8_0
            && m.down_exps.format() == GgmlType::Q8_0
        {
            // Catch-up keeps only the final row: its routed experts run with
            // the tiled arithmetic of a whole prompt batch.
            let (row, prefill) = (self.row, self.ctx.route.prefill);
            self.row = row + n as usize - 1;
            self.ctx.route.prefill = true;
            let result = self.moe_experts(m, 1, None, None);
            self.row = row;
            self.ctx.route.prefill = prefill;
            return result;
        }
        // The routed experts read the shared expert's Q8_1 rows of `mixed`.
        self.moe_experts(m, n, shared_q8, fork)
    }

    /// The shared expert of `moe` on `ctx.stream`; returns the `x_q8` slot
    /// that holds the Q8_1 rows of `mixed`, if it quantized them.
    fn shared_expert(&mut self, m: &Moe, n: u32) -> Result<Option<usize>> {
        let (r, w) = (self.row, self.w);
        self.ctx.route.shexp_half_ready = false;
        // The tiled Q8 SwiGLU keeps no rows an adapted down projection can
        // read (Gufo #1538).
        let lora = self.lora_at(Slot::SharedDown);
        let regime = self.lora_regime(n);
        let down =
            (lora.is_none() || self.ctx.dense_f16_route(&m.shexp_down, n)).then_some(&m.shexp_down);
        let inputs = self.shared_inputs();
        let shared_q8 = {
            let (shexp_gate, shexp_up) = (&mut self.s.shexp_gate, &mut self.s.shexp_up);
            self.ctx.gated_dense(
                &m.shexp_up,
                &m.shexp_gate,
                at(&self.s.mixed, r * w.hidden),
                at_mut(shexp_up, r * w.shared_ff),
                at_mut(shexp_gate, r * w.shared_ff),
                Some(at_mut(&mut self.s.shexp_half, r * w.shared_ff)),
                n,
                down,
                inputs,
            )?
        };
        let stream = self.ctx.stream;
        if std::mem::replace(&mut self.ctx.route.shexp_half_ready, false) {
            let rows = m.shexp_down.rows as usize;
            let half = at(&self.s.shexp_half, r * w.shared_ff).range(0..n as usize * w.shared_ff);
            let mut out = at_mut(&mut self.s.shexp_out, r * w.hidden);
            launched(
                k::dense_f16_gemm(
                    stream,
                    m.shexp_down.view(),
                    half,
                    out.reborrow().range(0..n as usize * rows),
                    n as usize,
                    rows,
                    m.shexp_down.cols as usize,
                ),
                "shared expert F16 GEMM failed",
            )?;
            if let Some(site) = lora {
                self.ctx
                    .lora
                    .add_fp16(stream, site, half, out, n, regime, None)
                    .map_err(launch_error("shared expert down adapter"))?;
            }
        } else {
            let x = at(&self.s.shexp_up, r * w.shared_ff);
            let mut out = at_mut(&mut self.s.shexp_out, r * w.hidden);
            self.ctx.dense(&m.shexp_down, x, out.reborrow(), n)?;
            if let Some(site) = lora {
                self.ctx
                    .lora
                    .add(stream, site, x, out, n, regime, None)
                    .map_err(launch_error("shared expert down adapter"))?;
            }
        }
        Ok(shared_q8)
    }

    /// Reads the counts of a tiled batch back and builds the routed tile
    /// maps (`RouteHints`). Tile heights are multiples of 16, so a bucket's
    /// tile count follows from its unpadded rows.
    pub(super) fn route_hints(&mut self, n: u32) -> Result<()> {
        let c = self.c().clone();
        let h = &mut self.ctx.route.hints;
        h.max_rows = 0;
        h.n_tiles = 0;
        h.wide_tiles = 0;
        h.down_tiles = 0;
        if !self.ctx.route.expert_matrix_rows(n) {
            return Ok(());
        }
        let counts: Vec<u32> = self.host.counts.host()?.to_vec();
        let tile_rows = routed_tile_rows((n * c.num_experts_used) as usize, &c);
        self.ctx.route.hints.tile_rows = tile_rows;
        if let Some(error) = unrouted_slots(&counts, n, c.num_experts_used, self.host.counts_tokens)
        {
            return Err(error.into());
        }
        let tiles = self.host.tiles.host_mut()?;
        let mut n_tiles = 0usize;
        let mut append = |tiles: &mut [u32], rows: u32| {
            for (e, &count) in counts.iter().enumerate() {
                for j in 0..count.div_ceil(rows) {
                    tiles[n_tiles] = e as u32 | (j << 16);
                    n_tiles += 1;
                }
            }
            n_tiles as u32
        };
        // Prefill passes of every width (Gufo #1863).
        let wide = self.ctx.route.prefill;
        let h = &mut self.ctx.route.hints;
        h.max_rows = counts.iter().copied().max().unwrap_or(0).max(1);
        if wide {
            // Prefill: one map of 128-token tiles serves the paired gate/up
            // and the down projections.
            h.wide_tiles = append(tiles, 128);
        } else {
            h.n_tiles = append(tiles, tile_rows);
            h.down_tiles = append(tiles, 128) - h.n_tiles;
        }
        let n_tiles = (h.n_tiles + h.wide_tiles + h.down_tiles) as usize;
        h.tile_cols = k::routed_tile_cols_for_counts(&counts);
        if n_tiles != 0 {
            self.ctx.stream.upload_indices_async(
                &mut self.host.tiles,
                n_tiles,
                &mut self.s.routed_tiles,
            )?;
        }
        Ok(())
    }

    /// Whether the routed experts take the F16 WMMA route, whose epilogue the
    /// following combine absorbs (`WmmaExperts`).
    pub fn wmma_experts(&self, m: &Moe, n: u32) -> bool {
        let c = self.c();
        let down = m.down_exps.format();
        self.ctx.route.expert_matrix_rows(n)
            && matches!(m.gate_exps.format(), GgmlType::Q4K | GgmlType::Q5K)
            && m.up_exps.format() == m.gate_exps.format()
            && matches!(down, GgmlType::Q5_1 | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
            && c.hidden_size.is_multiple_of(256)
            && c.expert_ff.is_multiple_of(64)
            && (down != GgmlType::Q6K || c.expert_ff.is_multiple_of(256))
    }

    /// The routed experts once router and shared expert are queued
    /// (`MoeExperts`); `x_q8` as for `Ctx::gated_experts`.
    pub fn moe_experts(
        &mut self,
        m: &Moe,
        n: u32,
        x_q8: Option<usize>,
        side: Option<Fork<'_>>,
    ) -> Result<()> {
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        let stream = self.ctx.stream;
        let used = c.num_experts_used;
        let slots = (n * used) as usize;
        if let Err(e) = self.route_hints(n) {
            let layers = &self.ctx.model.layers;
            return Err(match layers.iter().position(|l| std::ptr::eq(&l.moe, m)) {
                Some(index) => format!("{e} (layer {index})"),
                None => format!("{e} (MTP layer)"),
            }
            .into());
        }
        // Tiled batches: assignments compacted by expert into 16-row padded
        // buckets, token rows narrowed to F16 once, then the F16 matrix-core
        // GEMM per (expert, row tile).
        let wmma = self.wmma_experts(m, n);
        let ids_at = r * w.used;
        if wmma {
            let max_slots = w.scratch_rows * w.used;
            let compact = k::routed_compact_rows(max_slots, c.num_experts as usize);
            k::routed_compact(
                stream,
                self.s.ids.slice(ids_at..ids_at + slots),
                self.s.expert_counts.view(),
                self.s.routed_bounds.view_mut(),
                self.s.routed_cursors.as_mut_slice(),
                self.s.rows_token.slice_mut(0..compact),
                self.s.rows_slot.slice_mut(0..compact),
                n,
                used,
                c.num_experts,
                max_slots as u32,
            )
            .map_err(launch_error("routed compaction"))?;
            // The router's F16 GEMM (or the mixer) usually left the rows in
            // x_half already.
            self.ctx.prepare_half(at(&self.s.mixed, r * w.hidden), n, w.hidden)?;
            let h = self.ctx.route.hints;
            let hidden = w.hidden;
            let ff = w.expert_ff;
            let x_rows = w.scratch_rows;
            let (gated_ok, down_rows) = {
                let x_half = self.ctx.stage.x_half.slice(0..x_rows * hidden);
                let ([], [mut gate_e, up_half]) = self
                    .s
                    .phase
                    .views([], [self.s.gate_e.part(0..max_slots * ff), self.s.up_e.at(0)]);
                let up_half = up_half.cast::<F16>().ok_or("misaligned F16 view")?;
                let bounds = self.s.routed_bounds.view();
                let rows_token = self.s.rows_token.slice(0..compact);
                let rows_slot = self.s.rows_slot.slice(0..compact);
                // Prefill pairs the gate/up projections and applies SwiGLU
                // without materializing the gate; decode-time batches keep
                // separate projections.
                let gated = if h.wide_tiles != 0 {
                    let count = h.wide_tiles as usize;
                    launched(
                        k::routed_gated_f16_gemm(
                            stream,
                            m.gate_exps.view(),
                            m.up_exps.view(),
                            x_half,
                            self.s.routed_tiles.slice(0..count),
                            h.wide_tiles,
                            bounds,
                            rows_token,
                            rows_slot,
                            up_half.range(0..max_slots * ff),
                            ff,
                            hidden,
                            c.num_experts,
                            compact,
                            x_rows,
                            max_slots,
                        ),
                        "routed F16 gate/up GEMM failed",
                    )
                } else {
                    let count = h.n_tiles as usize;
                    launched(
                        k::routed_f16_gemm(
                            stream,
                            m.gate_exps.view(),
                            x_half,
                            self.s.routed_tiles.slice(0..count),
                            h.n_tiles,
                            h.tile_rows,
                            bounds,
                            rows_token,
                            rows_slot,
                            gate_e.reborrow(),
                            ff,
                            hidden,
                            c.num_experts,
                            compact,
                            x_rows,
                            max_slots,
                        ),
                        "routed F16 gate/up GEMM failed",
                    )
                    .and_then(|()| {
                        launched(
                            k::routed_f16_gemm_half(
                                stream,
                                m.up_exps.view(),
                                x_half,
                                self.s.routed_tiles.slice(0..count),
                                h.n_tiles,
                                h.tile_rows,
                                bounds,
                                rows_token,
                                rows_slot,
                                Some(gate_e.as_const()),
                                up_half.range(0..max_slots * ff),
                                ff,
                                hidden,
                                c.num_experts,
                                compact,
                                x_rows,
                                max_slots,
                            ),
                            "routed F16 gate/up GEMM failed",
                        )
                    })
                };
                (gated, compact)
            };
            gated_ok?;
            // Prefill takes the gate/up map's 128-token tiles: each wave
            // decodes its rows' weights once for up to 128 tokens. Q6_K rows
            // take the 128-row tiles at every width (`down_tiles`).
            let (at_tile, count, tile_rows) = if h.wide_tiles != 0 {
                (0, h.wide_tiles, 128)
            } else if m.down_exps.format() == GgmlType::Q6K {
                (h.n_tiles as usize, h.down_tiles, 128)
            } else {
                (0, h.n_tiles, h.tile_rows)
            };
            let ([up_half], [down]) =
                self.s.phase.views([self.s.up_e.at(0)], [self.s.down_e.at(0)]);
            let up_half = up_half.cast::<F16>().ok_or("misaligned F16 view")?;
            let down = down.cast::<F16>().ok_or("misaligned F16 view")?;
            launched(
                k::routed_f16_gemm_half(
                    stream,
                    m.down_exps.view(),
                    up_half.range(0..max_slots * ff),
                    self.s.routed_tiles.slice(at_tile..at_tile + count as usize),
                    count,
                    tile_rows,
                    self.s.routed_bounds.view(),
                    self.s.rows_slot.slice(0..down_rows),
                    self.s.rows_slot.slice(0..down_rows),
                    None,
                    down.range(0..max_slots * hidden),
                    hidden,
                    ff,
                    c.num_experts,
                    down_rows,
                    max_slots,
                    max_slots,
                ),
                "routed F16 down GEMM failed",
            )?;
            // Both GEMMs scattered their rows to (token, slot) order; an
            // adapted down projection updates each unweighted pair row,
            // which the epilogue weights with the base row (Gufo #1681,
            // #1964). Its runs name pairs below the row set's capacity, so
            // its rows span it as the GEMMs' do.
            if let Some(site) = self.lora_at(Slot::RoutedDown) {
                let regime = self.lora_regime(n);
                let ([up_half], [down]) =
                    self.s.phase.views([self.s.up_e.at(0)], [self.s.down_e.at(0)]);
                let up_half = up_half.cast::<F16>().ok_or("misaligned F16 view")?;
                let down = down.cast::<F16>().ok_or("misaligned F16 view")?;
                let pairs = self.s.ids.len();
                let runs = HalfRuns {
                    ids: &self.s.ids,
                    ids_at,
                    regime,
                    offsets: self.s.routed_bounds.view(),
                    slots: self.s.rows_slot.slice(0..down_rows),
                };
                self.ctx
                    .lora
                    .add_indexed_fp16(
                        stream,
                        site,
                        up_half.range(0..pairs * ff),
                        down.range(0..pairs * hidden),
                        slots as u32,
                        &runs,
                    )
                    .map_err(launch_error("routed expert down adapter"))?;
            }
        } else if let Some(slot) =
            (n == 1 && !self.ctx.route.gated_ready && fused_down_input(m, &c))
                .then(|| {
                    let x = at(&self.s.mixed, r * w.hidden).range(0..w.hidden);
                    self.ctx.held_q8(x_q8, x, 1, c.hidden_size).and_then(|q| q.slot)
                })
                .flatten()
        {
            // One token: the gated launch also quantizes the down input
            // (Gufo #1712).
            let (ff, hidden) = (w.expert_ff, w.hidden);
            let scratch_bytes = self.ctx.stage.mmq.len();
            let ([], [gate_e, down_e]) = self.s.phase.views(
                [],
                [self.s.gate_e.at(r * w.used * ff), self.s.down_e.at(r * w.used * hidden)],
            );
            launched(
                k::mmq_moe_gated_down_vec(
                    stream,
                    m.gate_exps.view(),
                    m.up_exps.view(),
                    self.ctx.stage.x_q8[slot].slice(0..k::q8_1_bytes(1, hidden)),
                    self.s.ids.slice(ids_at..ids_at + slots),
                    gate_e.range(0..used as usize * ff),
                    m.down_exps.view(),
                    down_e.range(0..used as usize * hidden),
                    c.expert_ff,
                    c.hidden_size,
                    c.num_experts,
                    used,
                    self.s.moe_down_q8_state.slice_mut(0..(used * c.expert_ff / 32) as usize),
                    self.ctx.stage.mmq.as_mut_slice(),
                    scratch_bytes,
                ),
                "routed expert vector projections failed",
            )?;
            self.add_routed_down(ids_at, slots)?;
        } else {
            let ([], [gate_e, up_e]) = self.s.phase.views(
                [],
                [
                    self.s.gate_e.at(r * w.used * w.expert_ff),
                    self.s.up_e.at(r * w.used * w.expert_ff),
                ],
            );
            if !self.ctx.route.gated_ready {
                self.ctx.gated_experts(
                    &m.gate_exps,
                    &m.up_exps,
                    at(&self.s.mixed, r * w.hidden),
                    self.s.ids.slice(ids_at..ids_at + slots),
                    gate_e,
                    up_e,
                    n,
                    used,
                    x_q8,
                )?;
            }
            // The down projection sees one (token, slot) row per expert ID.
            let ([gate_e], [down_e]) = self.s.phase.views(
                [self.s.gate_e.at(r * w.used * w.expert_ff)],
                [self.s.down_e.at(r * w.used * w.hidden)],
            );
            if !self.ctx.route.down_ready {
                self.ctx.experts(
                    &m.down_exps,
                    gate_e,
                    self.s.ids.slice(ids_at..ids_at + slots),
                    down_e,
                    slots as u32,
                    1,
                    n,
                )?;
            }
            self.add_routed_down(ids_at, slots)?;
        }
        let keeps = self.keeps_outputs();
        // The epilogue reads the shared expert's output (`JoinSide`).
        if let Some(fork) = side {
            fork.join().map_err(|e| format!("side stream join: {e}"))?;
        }
        let gate = at(&self.s.router, r * w.router + c.num_experts as usize);
        let weights = at(&self.s.weights, r * w.used);
        let shared = at(&self.s.shexp_out, r * w.hidden);
        let out = at_mut(&mut self.s.block_out, r * w.hidden);
        let (e1, hidden) = (c.num_experts + 1, c.hidden_size);
        if wmma && !keeps {
            // The combine that follows folds this epilogue in.
            self.ctx.route.moe_pending = true;
            return Ok(());
        }
        if wmma {
            // A steered write lands in `block_out` first (`KeepsOutputs`).
            let down = self.s.phase.slice(self.s.down_e.at(0)).cast::<F16>();
            let down = down.ok_or("misaligned F16 view")?;
            return k::moe_epilogue_vec4_f16(
                stream, down, weights, shared, gate, e1, out, n, used, hidden,
            )
            .map_err(launch_error("MoE epilogue"));
        }
        let down = self.s.phase.slice(self.s.down_e.at(r * w.used * w.hidden));
        if self.ctx.matrix_rows(n) {
            k::moe_epilogue_vec4(stream, down, weights, shared, gate, e1, out, n, used, hidden)
        } else if self.ctx.route.moe_defer_ok && used <= k::FUSED_MOE_SLOTS && !keeps {
            // The combine that follows computes it inside the next fused
            // mixer, or launches it there (Gufo #1459).
            self.ctx.route.moe_vec_pending = true;
            Ok(())
        } else {
            k::moe_epilogue(stream, down, weights, shared, gate, e1, out, n, used, hidden)
        }
        .map_err(launch_error("MoE epilogue"))
    }

    /// The routed down update of the F32 rows of `slots` (token, slot)
    /// pairs from `ids_at`: `gate_e`'s SwiGLU rows into `down_e`, each
    /// unweighted, as the epilogue weights it with the base row
    /// (`AddIndexed`, Gufo #1681).
    fn add_routed_down(&mut self, ids_at: usize, slots: usize) -> Result<()> {
        let Some(site) = self.lora_at(Slot::RoutedDown) else {
            return Ok(());
        };
        let (r, w) = (self.row, self.w);
        let ([gate_e], [down_e]) = self.s.phase.views(
            [self.s.gate_e.at(r * w.used * w.expert_ff)],
            [self.s.down_e.at(r * w.used * w.hidden)],
        );
        self.ctx
            .lora
            .add_indexed(
                self.ctx.stream,
                site,
                gate_e.range(0..slots * w.expert_ff),
                down_e.range(0..slots * w.hidden),
                slots as u32,
                self.s.ids.slice(ids_at..ids_at + slots),
            )
            .map_err(launch_error("routed expert down adapter"))
    }

    /// The F32 epilogue `moe` left to the combine, into `block_out`
    /// (`PendingMoeEpilogue`).
    pub(crate) fn pending_moe_epilogue(&mut self, n: u32) -> Result<()> {
        let c = self.c().clone();
        let (r, w) = (self.row, self.w);
        k::moe_epilogue(
            self.ctx.stream,
            self.s.phase.slice(self.s.down_e.at(r * w.used * w.hidden)),
            at(&self.s.weights, r * w.used),
            at(&self.s.shexp_out, r * w.hidden),
            at(&self.s.router, r * w.router + c.num_experts as usize),
            c.num_experts + 1,
            at_mut(&mut self.s.block_out, r * w.hidden),
            n,
            c.num_experts_used,
            c.hidden_size,
        )
        .map_err(launch_error("MoE epilogue"))
    }
}

/// Whether a one-token pass quantizes its down input in the gated launch
/// (`FusedDownInput`, Gufo #1712): gate and up of one shape, `expert_ff` a
/// multiple of 512 up to [`k::MOE_DOWN_Q8_ROWS`], 2 to 32 routed slots and
/// formats the launch decodes. Of those widths the launch's down view takes
/// 512 only (K 512 or 640, a `GGML_ASSERT` in `mmvq.hip.cpp`); Gufo admits
/// 1,024 too and aborts there, so `expert_ff` 1,024 takes two launches here.
fn fused_down_input(m: &Moe, c: &Config) -> bool {
    let (g, u, d) = (&m.gate_exps, &m.up_exps, &m.down_exps);
    g.format() == u.format()
        && g.rows == u.rows
        && g.cols == u.cols
        && g.experts == u.experts
        && g.rows == c.expert_ff
        && g.rows.is_multiple_of(512)
        && g.rows <= k::MOE_DOWN_Q8_ROWS
        && g.rows == 512
        && c.num_experts_used > 1
        && c.num_experts_used <= 32
        && d.cols == g.rows
        && matches!(g.format(), GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
        && matches!(d.format(), GgmlType::Q5_1 | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
}
