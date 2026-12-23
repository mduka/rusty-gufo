//! The layers of one forward, a port of the per-layer functions of
//! `executor.cpp`: hyper-connection mixers and combines, the PLE injection,
//! Gated DeltaNet, sparse attention and the mixture of experts. A pass
//! reads and writes the executor's scratch at a row offset (`RowScratch`),
//! so batched and draft forwards run the same code on their rows.

use gufo_formats::GgmlType;
use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSlice, DeviceSliceMut, DeviceTensor, F16, Fork,
    IndexSlice, QuantSlice, RowTable,
};
use gufo_lora::device::LowRankRegime;
use gufo_qwen4exp_kernels as k;

use crate::checkpoint::CheckpointStorage;
use crate::config::Config;
use crate::device::{Attention, DraftHead, Linear, Matrix, Mixer, Moe, Ple};
use crate::executor::{
    DRAFT_SKETCH_MARGIN, DflashCapture, MIX_NEXT_BYTES, PREFETCH_BLOCKS, PREFETCH_MIXER_BYTES,
    PREFETCH_OUTPUT_BYTES, PlePrefetch, Side,
};
use crate::lora::Slot;
use crate::ngram::NgramTable;
use crate::routes::{
    Ctx, Error, PendingCombine, Q8Input, Result, launch_error, launched, routed_tile_rows,
    unrouted_slots,
};
use crate::state::{
    ATTN_SPLITS, AttentionState, DraftTable, FUSED_MIXER_ROWS, Host, LinearState, Q8tKey,
    ROLLBACK_ROWS, RollbackRow, SELECT_CHUNK, SELECT_DEEP_ROWS, Scratch, VEC_BATCH,
};

mod attention;
mod hyper;
mod linear;
mod moe;
mod ple;

pub(crate) use attention::*;
pub(crate) use hyper::MixInput;
pub(crate) use linear::GdnPending;
pub(crate) use ple::*;

pub(crate) fn at<T: DeviceCopy>(b: &DeviceBuffer<T>, offset: usize) -> DeviceSlice<'_, T> {
    b.slice(offset..b.len())
}

pub(crate) fn at_mut<T: DeviceCopy>(
    b: &mut DeviceBuffer<T>,
    offset: usize,
) -> DeviceSliceMut<'_, T> {
    let len = b.len();
    b.slice_mut(offset..len)
}

fn half_mut(view: DeviceSliceMut<'_, f32>) -> Result<DeviceSliceMut<'_, F16>> {
    Ok(view.cast::<F16>().ok_or("misaligned F16 view")?)
}

/// The selection mask words of a phase region.
fn words(view: DeviceSlice<'_, f32>) -> Result<DeviceSlice<'_, u32>> {
    Ok(view.cast::<u32>().ok_or("misaligned mask view")?)
}

fn words_mut(view: DeviceSliceMut<'_, f32>) -> Result<DeviceSliceMut<'_, u32>> {
    Ok(view.cast::<u32>().ok_or("misaligned mask view")?)
}

/// Row widths of the scratch buffers, for row offsets.
#[derive(Clone, Copy)]
pub(crate) struct Widths {
    pub hc: usize,
    pub lo: usize,
    pub hidden: usize,
    /// Scalar inject partial sums per row (`RowScratch`).
    pub inject: usize,
    pub channels: usize,
    pub value: usize,
    pub qkvz: usize,
    pub alpha_beta: usize,
    pub key: usize,
    pub qg: usize,
    pub q: usize,
    pub kv: usize,
    pub iq: usize,
    pub ik: usize,
    pub mask: usize,
    pub router: usize,
    pub used: usize,
    pub expert_ff: usize,
    pub shared_ff: usize,
    pub ple: usize,
    /// Rows of the row set the scratch uses now (`scratch_rows_`): the
    /// narrow width, or the widest pass's while one runs. Its buffers hold
    /// this many rows, and the separate SSM projections keep z behind as
    /// many qkv rows.
    pub scratch_rows: usize,
}

impl Widths {
    pub fn new(c: &Config, mask_words: u32, scratch_rows: u32) -> Self {
        Self {
            hc: c.hc_dim() as usize,
            lo: c.hc_low_rank as usize,
            hidden: c.hidden_size as usize,
            inject: (c.hc_count * k::inject_parts(c.hidden_size)) as usize,
            channels: c.ssm_conv_channels() as usize,
            value: c.ssm_value_dim() as usize,
            qkvz: (c.ssm_conv_channels() + c.ssm_value_dim()) as usize,
            alpha_beta: 2 * c.ssm_num_v_heads as usize,
            key: c.ssm_key_dim() as usize,
            qg: (2 * c.attention_q_dim() + 2 * c.attention_kv_dim()) as usize,
            q: c.attention_q_dim() as usize,
            kv: c.attention_kv_dim() as usize,
            iq: (c.indexer_heads * c.indexer_head_dim) as usize,
            ik: c.indexer_head_dim as usize,
            mask: mask_words as usize,
            router: c.num_experts as usize + 1,
            used: c.num_experts_used as usize,
            expert_ff: c.expert_ff as usize,
            shared_ff: c.shared_expert_ff as usize,
            ple: c.ple_embedding_dim() as usize,
            scratch_rows: scratch_rows as usize,
        }
    }
}

/// One forward's view of the executor.
pub(crate) struct Pass<'e> {
    pub ctx: Ctx<'e>,
    pub s: &'e mut Scratch,
    pub host: &'e mut Host,
    pub ngram: Option<&'e NgramTable>,
    pub ple_pending: &'e mut bool,
    pub prefetch: &'e mut PlePrefetch,
    pub w: Widths,
    /// Row offset into the scratch (`RowScratch`).
    pub row: usize,
    /// Element offset of the inject partial sums when it differs from the
    /// scalar layout (the draft block's tail keeps its producer's stride).
    pub inject_at: Option<usize>,
    /// Element offset of the query/gate rows when separate attention
    /// projections of a batch left them at their own stride, `2 * q` per
    /// row, instead of the stacked projection's (`view.qg` of
    /// `MtpForwardBatch`).
    pub qg_at: Option<usize>,
    pub mask_words: u32,
    pub wide_mixer: bool,
    /// The prefill checkpoints the pass captures on its way, ascending.
    pub checkpoints: Vec<Checkpoint<'e>>,
    /// The body's decode weight prefetch ([`Pass::prefetch`]); `None` in
    /// bodies that read nothing ahead.
    pub weights_ahead: Option<&'e dyn PrefetchWeights>,
    /// The projection after the mixer `hc_mix` runs next, whose head a
    /// fused decode mixer's idle blocks load into the cache (Gufo #1459,
    /// `mix_next_`).
    pub mix_next: Option<&'e Matrix>,
    /// The DFlash2 feature rows the pass captures, `None` without a drafter.
    pub dflash: Option<&'e mut DflashCapture>,
    /// The trunk layer whose sites the layer functions apply the pass's
    /// adapter plan at (`LoraAt`'s layer); `None` for the draft block, the
    /// head and every pass that applies none.
    pub lora_layer: Option<u32>,
}

/// Queues reads of weight bytes beside the main stream.
pub(crate) trait PrefetchWeights {
    /// Reads `a` and `b` on the prefetch stream once the main stream reaches
    /// this point; nothing waits for them before the body ends.
    fn prefetch(&self, a: DeviceSlice<'_, u8>, b: Option<DeviceSlice<'_, u8>>) -> Result<()>;
}

/// The decode weight prefetch of one graph body (`Executor::Prefetch`,
/// `JoinPrefetch`): a read-only side stream that warms the last-level cache
/// (MALL) with the weights a later kernel of the pass reads, while short
/// latency-bound kernels leave DRAM idle. The first prefetch forks the side
/// stream, each later one orders it after the main stream's work so far,
/// and dropping this at the body's end orders the main stream after the
/// reads, so every pass, and every capture, ends with them joined. A fork
/// that fails skips the reads, as the C++ executor's failed event record
/// does; the values the kernels compute never depend on them.
pub(crate) struct DecodePrefetch<'s> {
    stream: &'s gufo_hip::Stream,
    side: &'s Side,
    fork: std::cell::RefCell<Option<Fork<'s>>>,
}

impl<'s> DecodePrefetch<'s> {
    pub fn new(stream: &'s gufo_hip::Stream, side: &'s Side) -> Self {
        Self { stream, side, fork: std::cell::RefCell::new(None) }
    }
}

impl PrefetchWeights for DecodePrefetch<'_> {
    fn prefetch(&self, a: DeviceSlice<'_, u8>, b: Option<DeviceSlice<'_, u8>>) -> Result<()> {
        let mut fork = self.fork.borrow_mut();
        let ordered = match fork.as_ref() {
            Some(fork) => fork.sync().is_ok(),
            None => match self.stream.fork(&self.side.stream, &self.side.start, &self.side.done) {
                Ok(started) => {
                    *fork = Some(started);
                    true
                }
                Err(_) => false,
            },
        };
        let Some(fork) = fork.as_ref().filter(|_| ordered) else {
            return Ok(());
        };
        let (a_bytes, b_bytes) = (a.len(), b.as_ref().map_or(0, DeviceSlice::len));
        // Misaligned ranges are not read (Unsupported).
        k::prefetch_ranges(fork.side(), a, a_bytes, b, b_bytes, None, 0, PREFETCH_BLOCKS)
            .map(|_| ())
            .map_err(launch_error("weight prefetch"))
    }
}

/// The first `bytes` of `w` the prefetch reads: at most its stored bytes
/// (`WeightBytes`, none for a format it skips), whole 16-byte words. Decode
/// widths read a projection's 12.25-bit copy (Gufo #2002).
pub(crate) fn prefetch_range(w: &Matrix, bytes: usize) -> Option<DeviceSlice<'_, u8>> {
    if let Some(c12) = &w.c12 {
        let rows = c12.rows();
        let bytes = bytes.min(rows.len()) / 16 * 16;
        return (bytes != 0).then(|| rows.range(0..bytes));
    }
    let n = w.rows as usize * w.cols as usize * w.experts as usize;
    let stored = match w.format() {
        GgmlType::Q8_0 => n / 32 * 34,
        GgmlType::F16 | GgmlType::Bf16 => n * 2,
        GgmlType::F32 => n * 4,
        _ => 0,
    };
    let bytes = bytes.min(stored) / 16 * 16;
    (bytes != 0).then(|| w.view().bytes().range(0..bytes))
}

/// A checkpoint after the first `tokens` rows of a prefill pass and the
/// storage its mutable state goes to (upstream `PrefillCheckpoint`).
pub(crate) struct Checkpoint<'e> {
    pub tokens: u32,
    pub storage: &'e mut CheckpointStorage,
}

impl Pass<'_> {
    fn c(&self) -> &Config {
        self.ctx.config()
    }

    /// The site of this trunk layer's `slot` projection when the pass's
    /// plan updates it (`LoraAt`): never the draft block's.
    pub(crate) fn lora_at(&self, slot: Slot) -> Option<usize> {
        let site = crate::lora::site(self.lora_layer?, slot);
        self.ctx.lora.updates(site).then_some(site)
    }

    /// The low-rank regime of a pass of `n` rows (`LoraRegime`).
    pub(crate) fn lora_regime(&self, n: u32) -> LowRankRegime {
        crate::lora::regime(self.ctx.matrix_rows(n))
    }

    /// Whether the pass's trunk writes land in `block_out` before their
    /// combines (`KeepsOutputs`): an eager steering plan's terms apply to
    /// them there, so no epilogue is left to a combine (Gufo #1978). A pass
    /// that fuses its steering keeps the stock route (Gufo #2070).
    pub(crate) fn keeps_outputs(&self) -> bool {
        self.ctx.lora.steering() && !self.ctx.lora.fuse_steer
    }

    /// Steers this trunk layer's `n`-row write in `block_out` from the
    /// pass row, its mixer's or its MoE's (`SteerOutput`); the draft block
    /// takes none. A pass that fuses its steering instead records the
    /// write's site for the combine that reads it (Gufo #2070).
    pub(crate) fn steer_output(&mut self, n: u32, moe: bool) -> Result<()> {
        if self.ctx.lora.fuse_steer {
            self.ctx.route.steer = self.lora_layer.map(|layer| crate::lora::steer_site(layer, moe));
            return Ok(());
        }
        let Some(layer) = self.lora_layer.filter(|_| self.ctx.lora.steering()) else {
            return Ok(());
        };
        let (r, w) = (self.row, self.w);
        let out = at_mut(&mut self.s.block_out, r * w.hidden);
        self.ctx
            .lora
            .steer(self.ctx.stream, crate::lora::steer_site(layer, moe), out, n, w.hidden)
            .map_err(launch_error("steering"))
    }

    /// The shared expert's gate and up sites the pass's plan updates
    /// (`HasSharedInputLora`).
    pub(crate) fn shared_inputs(&self) -> crate::lora::SharedInputs {
        crate::lora::SharedInputs {
            gate: self.lora_at(Slot::SharedGate),
            up: self.lora_at(Slot::SharedUp),
        }
    }

    /// Whether the pass's plan updates this layer's mixer inputs
    /// (`HasMixerInputLora`): the Gated DeltaNet QKV or gate of a `linear`
    /// layer, else attention Q, K or V. The fused routes that keep no F32
    /// projection rows then give way.
    pub(crate) fn has_mixer_input_lora(&self, linear: bool) -> bool {
        let slots: &[Slot] = if linear {
            &[Slot::SsmQkv, Slot::SsmGate]
        } else {
            &[Slot::AttnQ, Slot::AttnK, Slot::AttnV]
        };
        slots.iter().any(|&slot| self.lora_at(slot).is_some())
    }

    /// Adds the mixer input updates of `n` rows of `mixed` from row `r` to
    /// the rows their projections wrote (`AddMixerInputs`, Gufo #2039):
    /// each pair writes its own GGUF columns, at the pitch of the `stack`ed
    /// projection when the layer has one. A matrix pass whose stacked
    /// projection took the F16 route reads its F16 input rows.
    pub(crate) fn add_mixer_inputs(
        &mut self,
        stack: Option<&Matrix>,
        linear: bool,
        r: usize,
        n: u32,
        regime: LowRankRegime,
    ) -> Result<()> {
        if self.lora_layer.is_none() || self.ctx.lora.plan.is_none() {
            return Ok(());
        }
        let w = self.w;
        let (q2, kv) = (2 * w.q, w.kv);
        let targets = match (linear, stack.is_some()) {
            (true, true) => vec![
                (Slot::SsmQkv, self.s.qkvz.at(r * w.qkvz)),
                (Slot::SsmGate, self.s.qkvz.at(r * w.qkvz + w.channels)),
            ],
            (true, false) => vec![
                (Slot::SsmQkv, self.s.qkvz.at(r * w.channels)),
                (Slot::SsmGate, self.s.qkvz.at(w.scratch_rows * w.channels + r * w.value)),
            ],
            (false, true) => vec![
                (Slot::AttnQ, self.s.qg.at(r * w.qg)),
                (Slot::AttnK, self.s.qg.at(r * w.qg + q2)),
                (Slot::AttnV, self.s.qg.at(r * w.qg + q2 + kv)),
            ],
            (false, false) => vec![
                (Slot::AttnQ, self.s.qg.at(self.qg_at.unwrap_or(r * w.qg))),
                (Slot::AttnK, self.s.k.at(r * w.kv)),
                (Slot::AttnV, self.s.v.at(r * w.kv)),
            ],
        };
        let pitch = stack.map(|m| m.rows);
        let half = stack.filter(|m| {
            regime == LowRankRegime::Matrix
                && n as usize <= w.scratch_rows
                && self.ctx.dense_f16_route(m, n)
        });
        let x = at(&self.s.mixed, r * w.hidden);
        if let Some(m) = half {
            self.ctx.prepare_half(x, n, m.cols as usize)?;
        }
        let stream = self.ctx.stream;
        for (slot, range) in targets {
            let Some(site) = self.lora_at(slot) else {
                continue;
            };
            let out = self.s.phase.slice_mut(range);
            let added = match half {
                Some(m) => {
                    let half = self.ctx.stage.x_half.slice(0..n as usize * m.cols as usize);
                    self.ctx.lora.add_fp16(stream, site, half, out, n, regime, pitch)
                }
                None => self.ctx.lora.add(stream, site, x, out, n, regime, pitch),
            };
            added.map_err(launch_error("mixer input adapter"))?;
        }
        Ok(())
    }

    /// Captures layer `il`'s features of this `n`-row pass (the residual's
    /// stream mean or the mixer's mixed read) when `il` is a DFlash2 layer
    /// (`CaptureDflash`; after its attention mixer): a prompt pass's windows
    /// ending at its end and at each checkpoint (`checkpoints`: their rows),
    /// others all rows.
    pub fn capture_dflash(
        &mut self,
        il: u32,
        n: u32,
        prompt: bool,
        checkpoints: &[u32],
    ) -> Result<()> {
        let Some(capture) = self.dflash.as_deref() else {
            return Ok(());
        };
        if !capture.captures(il, n) {
            return Ok(());
        }
        // The stream mean reads the residual as F32; the mixed read is the
        // mixer's F32 output.
        if capture.reads_residual() {
            self.ensure_res32(n)?;
        }
        let Some(capture) = self.dflash.as_deref_mut() else {
            return Ok(());
        };
        let (res, mixed) = (self.s.res.as_slice(), self.s.mixed.as_slice());
        capture.capture(self.ctx.stream, res, mixed, il, n, prompt, checkpoints)
    }

    fn inject_offset(&self) -> usize {
        self.inject_at.unwrap_or(self.row * self.w.inject)
    }

    /// Reads the first bytes of up to two weights a later kernel of the pass
    /// reads into the last-level cache, beside the main stream
    /// (`Executor::Prefetch`): in decode passes of up to `VEC_BATCH` rows of
    /// a body that prefetches, and only with `decode_prefetch`. Each weight
    /// gives at most its stored bytes, whole 16-byte words.
    pub fn prefetch(
        &self,
        n: u32,
        a: Option<(&Matrix, usize)>,
        b: Option<(&Matrix, usize)>,
    ) -> Result<()> {
        let Some(ahead) = self.weights_ahead else {
            return Ok(());
        };
        if !self.ctx.decode_prefetch || self.ctx.route.prefill || n > VEC_BATCH {
            return Ok(());
        }
        let mut ranges =
            [a, b].into_iter().flatten().filter_map(|(w, bytes)| prefetch_range(w, bytes));
        match ranges.next() {
            Some(first) => ahead.prefetch(first, ranges.next()),
            None => Ok(()),
        }
    }
}
