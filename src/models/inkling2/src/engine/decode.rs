//! Decode and verification steps (`Engine::Impl::BuildDecode`, `DLayer`,
//! `DecodeN`, `VerifyN`, `CommitVerify`): the whole 48-visit step of up to
//! 64 rows as one graph per attention bucket and width. Every per-step value
//! is read from device memory: the tokens and positions, and each row's
//! slot entries and index in its session from the step's slot batch. With a
//! drafter the graph also copies each row's features into `d_feat`, and a
//! decode step or a commit injects the kept rows into the sessions' drafter
//! contexts.

use std::cell::RefCell;

use gufo_hip::{Bf16, DeviceBuffer, DeviceSlice, Event, Fork, LaunchError, SlotStep, Stream};
use gufo_inkling2_kernels as k;

use super::model::{Layer, Model, MoeFormat, Tensor};
use super::scratch::Decode;
use super::{
    CHUNK, CONV_CHANNELS, CONV_OFF_ATTN, CONV_OFF_FFN, EMBD, Engine, Error, FEATURE_FLOATS,
    GROUPED_BATCH_VERIFY_ROWS, GROUPED_VERIFY_ROWS, GraphKey, LinearSample, MAX_SPLIT,
    MMA_HEAD_ROWS, MMA_ROWS, PREFETCH_BLOCKS, Q, Result, S_CTL, S_IN, S_PROJ, Session,
    draft_target, feature_index, from, from_mut, launched,
};
use crate::drafter;

type LResult<T> = std::result::Result<T, LaunchError>;

const EXPERTS: u32 = k::sizes::EXPERTS;
const FF: usize = k::sizes::FF;
const VERIFY_ROWS: usize = k::sizes::VERIFY_ROWS;

/// The attention bucket of a step whose last position is `pos`: 2,048
/// positions, doubled until it holds `pos + 1` (`BucketCtx`).
pub(crate) fn bucket_ctx(pos: usize) -> u32 {
    let mut c = 2048usize;
    while c < pos + 1 {
        c *= 2;
    }
    c as u32
}

/// Where a decode step's logits go.
pub(crate) enum Output<'a> {
    /// Each session's host logits.
    Host,
    /// Each session's device logits (stale on the host); rows with
    /// `host[b]` also to the pinned step rows.
    Device { host: &'a [bool] },
}

/// What the step's graph body builds.
#[derive(Clone, Copy)]
struct Plan {
    nb: usize,
    ctx: u32,
    verify: bool,
    /// The verification rows are one session's.
    one_session: bool,
    prefetch: bool,
    /// A drafter is attached: the step copies its rows' features (`dsp`).
    features: bool,
}

/// Everything a step's body reads and writes: the graph's context.
struct Body<'a, 's> {
    m: &'a Model,
    d: &'a mut Decode,
    logits: &'a mut DeviceBuffer<f32>,
    step: &'a SlotStep<'s>,
    side: &'a Stream,
    pf_start: &'a Event,
    pf_done: &'a Event,
    plan: Plan,
}

/// The source of a deferred post-convolution and residual.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PendX {
    /// The attention output (`d_ao`).
    Ao,
    /// The eight per-pair expert outputs (`d_moe_part`), summed in slot order.
    MoePart,
    /// The generic expert kernels' sum (`d_moe`).
    Moe,
}

/// The post-convolution and residual of the last operation, deferred so
/// that the next mix can absorb it (`Pending`).
#[derive(Clone, Copy)]
struct Pending {
    x: PendX,
    layer: usize,
    /// The expert half's convolution (else the attention's).
    ffn: bool,
    visit: u32,
    /// The finished block this operation starts (`ca.blk`).
    blk: Option<usize>,
}

/// One body's bookkeeping (`d_visits`, `d_visit`, `nblk_alloc`, `d_states`,
/// `pend`).
struct Build {
    visits: Vec<(usize, bool)>,
    visit: usize,
    nblk: usize,
    states: Vec<usize>,
    pend: Option<Pending>,
}

/// The decode weight prefetch of one body (`Prefetch`, `PrefetchJoin`):
/// the first prefetch forks the side stream, each later one orders it after
/// the main stream's work so far, and the end of the body joins it.
struct Prefetcher<'s> {
    on: bool,
    stream: &'s Stream,
    side: &'s Stream,
    start: &'s Event,
    done: &'s Event,
    fork: RefCell<Option<Fork<'s>>>,
}

impl<'s> Prefetcher<'s> {
    fn touch(&self, ranges: &[DeviceSlice<'_, u8>]) -> LResult<()> {
        if !self.on || ranges.is_empty() {
            return Ok(());
        }
        let mut fork = self.fork.borrow_mut();
        match fork.as_ref() {
            Some(f) => f.sync()?,
            None => *fork = Some(self.stream.fork(self.side, self.start, self.done)?),
        }
        let Some(f) = fork.as_ref() else {
            return Ok(());
        };
        let bytes: Vec<usize> = ranges.iter().map(DeviceSlice::len).collect();
        // A range the kernel cannot read is skipped (Unsupported): the
        // prefetch never changes a value.
        let _ = k::touch(f.side(), ranges, &bytes, ranges.len() as u32, PREFETCH_BLOCKS)?;
        Ok(())
    }

    fn join(&self) -> LResult<()> {
        if let Some(f) = self.fork.borrow_mut().take() {
            f.join()?;
        }
        Ok(())
    }
}

fn bytes_of(t: &Tensor) -> DeviceSlice<'_, u8> {
    t.bytes.view()
}

fn half_bytes(t: &Option<gufo_hip::DeviceTensor<Bf16>>) -> Option<DeviceSlice<'_, u8>> {
    t.as_ref().and_then(|t| t.view().cast::<u8>())
}

fn missing(what: &'static str) -> LaunchError {
    LaunchError::InvalidArgument { param: what, reason: "a BF16 copy is missing" }
}

/// Which decode buffer a mix writes.
#[derive(Clone, Copy)]
enum MixTo {
    Inp,
    Mixed,
    H,
    Mixf,
}

impl Body<'_, '_> {
    fn eps(&self) -> f32 {
        self.m.config.rms_eps
    }

    fn nb(&self) -> usize {
        self.plan.nb
    }

    /// Runs a deferred post-convolution and residual on its own
    /// (`FlushPending`).
    fn flush(&mut self, b: &mut Build, s: &Stream) -> LResult<()> {
        let Some(p) = b.pend.take() else {
            return Ok(());
        };
        let nb = self.nb() as u32;
        let layer = &self.m.layers[p.layer];
        let (w, off) = if p.ffn {
            (layer.ffn_post_conv.f()?, CONV_OFF_FFN)
        } else {
            (layer.attn_post_conv.f()?, CONV_OFF_ATTN)
        };
        let scale = 1.0 / 5f32.sqrt();
        let d = &mut *self.d;
        let (x, parts) = match p.x {
            PendX::Ao => (d.ao.as_slice(), 1),
            PendX::MoePart => (d.moe_part.as_slice(), 8),
            PendX::Moe => (d.moe.as_slice(), 1),
        };
        let blk = match p.blk {
            Some(i) => Some(d.blk[i].as_mut_slice()),
            None => None,
        };
        let r = if self.plan.verify {
            let cap = from_mut(&mut d.vcap, p.visit as usize * CONV_CHANNELS * VERIFY_ROWS);
            k::conv_resid_verify(
                s,
                x,
                parts,
                w,
                off as u32,
                scale,
                d.cur.as_mut_slice(),
                blk,
                cap,
                self.step,
                p.visit,
                nb,
            )
        } else {
            k::conv_resid(
                s,
                x,
                parts,
                w,
                off as u32,
                scale,
                d.cur.as_mut_slice(),
                blk,
                self.step,
                p.visit,
                nb,
            )
        };
        launched(r, "conv_resid")
    }

    /// The attention-residual mix of the step's blocks and `cur` with `nq`
    /// queries into `to` (`DMix`); a one-query mix absorbs the deferred
    /// post-convolution.
    #[allow(clippy::too_many_arguments)]
    fn dmix(
        &mut self,
        b: &mut Build,
        s: &Stream,
        query: DeviceSlice<'_, f32>,
        nq: u32,
        to: MixTo,
        nw: [Option<DeviceSlice<'_, f32>>; 3],
        ostride: usize,
    ) -> LResult<()> {
        let nb = self.nb() as u32;
        let eps = self.eps();
        let ostride = if ostride == 0 { nq as usize * EMBD } else { ostride } as u32;
        if let Some(p) = b.pend.filter(|_| nq == 1) {
            b.pend = None;
            let layer = &self.m.layers[p.layer];
            let (w, off) = if p.ffn {
                (layer.ffn_post_conv.f()?, CONV_OFF_FFN)
            } else {
                (layer.attn_post_conv.f()?, CONV_OFF_ATTN)
            };
            let scale = 1.0 / 5f32.sqrt();
            // The states are the blocks before this operation's block, then
            // its block (when it starts one), then `cur`.
            let prefix: &[usize] = match p.blk {
                Some(blk) if b.states.last() == Some(&blk) => &b.states[..b.states.len() - 1],
                Some(_) => {
                    return Err(LaunchError::InvalidArgument {
                        param: "blk",
                        reason: "the deferred block is not the last state",
                    });
                }
                None => &b.states,
            };
            let d = &mut *self.d;
            let split = p.blk.unwrap_or(d.blk.len());
            if prefix.len() > 6 || prefix.iter().any(|&i| i >= split) {
                return Err(LaunchError::InvalidArgument {
                    param: "states",
                    reason: "more than six states before the block, or a later block",
                });
            }
            let (lo, hi) = d.blk.split_at_mut(split);
            let mut st: [Option<DeviceSlice<'_, f32>>; 6] = [None; 6];
            for (slot, &i) in st.iter_mut().zip(prefix) {
                *slot = Some(lo[i].as_slice());
            }
            let blk = p.blk.map(|_| hi[0].as_mut_slice());
            let (x, parts) = match p.x {
                PendX::Ao => (d.ao.as_slice(), 1),
                PendX::MoePart => (d.moe_part.as_slice(), 8),
                PendX::Moe => (d.moe.as_slice(), 1),
            };
            let out = match to {
                MixTo::Inp => d.inp.as_mut_slice(),
                MixTo::Mixed => d.mixed.as_mut_slice(),
                MixTo::H => d.h.as_mut_slice(),
                MixTo::Mixf => d.mixf.as_mut_slice(),
            };
            let [nw0, _, _] = nw;
            let r = if self.plan.verify {
                let cap = from_mut(&mut d.vcap, p.visit as usize * CONV_CHANNELS * VERIFY_ROWS);
                k::mix_conv_resid_verify(
                    s,
                    st[0],
                    st[1],
                    st[2],
                    st[3],
                    st[4],
                    st[5],
                    query,
                    out,
                    ostride,
                    nw0,
                    x,
                    parts,
                    w,
                    off as u32,
                    scale,
                    d.cur.as_mut_slice(),
                    blk,
                    cap,
                    self.step,
                    p.visit,
                    nb,
                    eps,
                )
            } else {
                k::mix_conv_resid(
                    s,
                    st[0],
                    st[1],
                    st[2],
                    st[3],
                    st[4],
                    st[5],
                    query,
                    out,
                    ostride,
                    nw0,
                    x,
                    parts,
                    w,
                    off as u32,
                    scale,
                    d.cur.as_mut_slice(),
                    blk,
                    self.step,
                    p.visit,
                    nb,
                    eps,
                )
            };
            return launched(r, "mix_conv_resid");
        }
        self.flush(b, s)?;
        let d = &mut *self.d;
        let mut states: Vec<DeviceSlice<'_, f32>> =
            b.states.iter().map(|&i| d.blk[i].as_slice()).collect();
        states.push(d.cur.as_slice());
        let out = match to {
            MixTo::Inp => d.inp.as_mut_slice(),
            MixTo::Mixed => d.mixed.as_mut_slice(),
            MixTo::H => d.h.as_mut_slice(),
            MixTo::Mixf => d.mixf.as_mut_slice(),
        };
        let [nw0, nw1, nw2] = nw;
        let r = k::mix(
            s,
            &states,
            states.len() as u32,
            query,
            nq,
            out,
            ostride,
            nw0,
            nw1,
            nw2,
            nb,
            eps,
        );
        launched(r, "mix")
    }

    /// A one-row generic GEMV (`GenericG`; steps of more rows are batch
    /// capable and never take it).
    fn generic(
        s: &Stream,
        w: &Tensor,
        x: DeviceSlice<'_, f32>,
        out: gufo_hip::DeviceSliceMut<'_, f32>,
    ) -> LResult<()> {
        k::gemm(
            s,
            w.q(),
            w.rows() as i32,
            w.cols() as i32,
            x,
            w.cols() as i32,
            out,
            w.rows() as i32,
            1,
        )
    }

    /// One visit (`DLayer`).
    #[allow(clippy::too_many_lines)]
    fn layer(
        &mut self,
        b: &mut Build,
        s: &Stream,
        pf: &Prefetcher<'_>,
        ip: usize,
        slot: usize,
        msg: Option<usize>,
    ) -> LResult<()> {
        let m = self.m;
        let c = &m.config;
        let l: &Layer = &m.layers[ip];
        let swa = !l.global;
        let nb = self.nb();
        let nbu = nb as u32;
        let eps = c.rms_eps;
        let visit = slot as u32;
        let core_len = c.core_len() as usize;

        // The visit before this one read q (and the controllers) beside its
        // expert input; the first one reads q now.
        let vi = b.visit;
        b.visit += 1;
        if l.proj {
            pf.touch(&[bytes_of(if vi == 0 { &l.attn_q } else { &l.attn_gate })])?;
        }
        // A. attention inputs
        let three = msg.is_some() || !swa;
        let mut normed = false;
        // The controllers' inputs: d_mixed (at 0, or 0/E/2E) when the mix
        // ran, else cur.
        let mut mixed_inputs = false;
        if let Some(arq) = &l.attn_res_query {
            let nq = if swa { 1 } else { 3 };
            if msg.is_none() {
                let nw = [
                    Some(l.input_norm(0)?.f()?),
                    if swa { None } else { Some(l.input_norm(1)?.f()?) },
                    if swa { None } else { Some(l.input_norm(2)?.f()?) },
                ];
                self.dmix(b, s, arq.f()?, nq, MixTo::Inp, nw, S_IN)?;
                normed = true;
            } else {
                self.dmix(b, s, arq.f()?, nq, MixTo::Mixed, [None; 3], S_IN)?;
                mixed_inputs = true;
            }
        } else {
            self.flush(b, s)?;
        }
        // The input of this visit, now that the mix applied the previous
        // visit's deferred residual.
        if self.plan.features
            && let Some(f) = feature_index(slot)
        {
            self.capture_feature(s, false, f)?;
        }
        let half = m.ctl_half;
        if let Some(msg_off) = msg {
            if !mixed_inputs {
                return Err(LaunchError::InvalidArgument {
                    param: "attn_res_query",
                    reason: "a message visit of a layer without the input mix",
                });
            }
            let ctls = l.controllers()?;
            let d = &mut *self.d;
            let x_step = if swa { 0 } else { EMBD as u32 };
            let mstride = (S_CTL * core_len) as u32;
            let msg_view = from(&d.msgs, msg_off);
            if half {
                let down = ctls[..3]
                    .iter()
                    .map(|c| c.down16.as_ref().map(|t| t.view()).ok_or_else(|| missing("down")))
                    .collect::<LResult<Vec<_>>>()?;
                launched(
                    k::ctl_gate_bf16(
                        s,
                        d.mixed.as_slice(),
                        x_step,
                        S_IN as u32,
                        msg_view,
                        mstride,
                        &down,
                        3,
                        d.g64.as_mut_slice(),
                        256,
                        nbu,
                        eps,
                    ),
                    "ctl_gate",
                )?;
            } else {
                let down = ctls[..3].iter().map(|c| c.down.f()).collect::<LResult<Vec<_>>>()?;
                launched(
                    k::ctl_gate(
                        s,
                        d.mixed.as_slice(),
                        x_step,
                        S_IN as u32,
                        msg_view,
                        mstride,
                        &down,
                        3,
                        d.g64.as_mut_slice(),
                        256,
                        nbu,
                        eps,
                    ),
                    "ctl_gate",
                )?;
            }
        }
        if !normed {
            let jobs = if three { 3 } else { 1 };
            let nw = (0..jobs)
                .map(|j| l.input_norm(j).and_then(Tensor::f))
                .collect::<LResult<Vec<_>>>()?;
            let d = &mut *self.d;
            if let Some(msg_off) = msg {
                // the controllers' outputs, normed in the same launch
                let ctls = l.controllers()?;
                let x_step = if swa { 0 } else { EMBD as u32 };
                let mstride = (S_CTL * core_len) as u32;
                let msg_view = from(&d.msgs, msg_off);
                if half {
                    let gain = ctls[..3]
                        .iter()
                        .map(|c| c.gain4.as_ref().map(|t| t.view()).ok_or_else(|| missing("gain")))
                        .collect::<LResult<Vec<_>>>()?;
                    let forget = ctls[..3]
                        .iter()
                        .map(|c| {
                            c.forget4.as_ref().map(|t| t.view()).ok_or_else(|| missing("forget"))
                        })
                        .collect::<LResult<Vec<_>>>()?;
                    launched(
                        k::ctl_apply_rms_bf16(
                            s,
                            d.mixed.as_slice(),
                            x_step,
                            S_IN as u32,
                            msg_view,
                            mstride,
                            d.g64.as_slice(),
                            256,
                            &gain,
                            &forget,
                            &nw,
                            3,
                            d.ctl.as_mut_slice(),
                            S_CTL as u32,
                            d.inp.as_mut_slice(),
                            S_IN as u32,
                            d.ccnt.as_mut_slice(),
                            nbu,
                            eps,
                        ),
                        "ctl_apply_rms",
                    )?;
                } else {
                    let gain = ctls[..3].iter().map(|c| c.gain.f()).collect::<LResult<Vec<_>>>()?;
                    let forget =
                        ctls[..3].iter().map(|c| c.forget.f()).collect::<LResult<Vec<_>>>()?;
                    launched(
                        k::ctl_apply_rms(
                            s,
                            d.mixed.as_slice(),
                            x_step,
                            S_IN as u32,
                            msg_view,
                            mstride,
                            d.g64.as_slice(),
                            256,
                            &gain,
                            &forget,
                            &nw,
                            3,
                            d.ctl.as_mut_slice(),
                            S_CTL as u32,
                            d.inp.as_mut_slice(),
                            S_IN as u32,
                            d.ccnt.as_mut_slice(),
                            nbu,
                            eps,
                        ),
                        "ctl_apply_rms",
                    )?;
                }
            } else {
                // The inputs are cur (the mix wrote no rows): layer 0.
                launched(
                    k::rms_jobs(
                        s,
                        d.cur.as_slice(),
                        EMBD as u32,
                        &nw,
                        jobs as u32,
                        d.inp.as_mut_slice(),
                        S_IN as u32,
                        nbu,
                        eps,
                    ),
                    "rms_jobs",
                )?;
            }
        }
        let (ik, iv) = if three { (EMBD, 2 * EMBD) } else { (0, 0) };

        // B. projections: Q [3072] | gate [3072] | rel [384] | K [1024] | V [1024]
        let fuse_tiny = l.tiny && l.proj;
        {
            let d = &mut *self.d;
            if l.proj {
                let ni = if three { 3 } else { 1 };
                if nb >= (if three { CHUNK } else { MMA_ROWS }) {
                    // one weight read for all rows, int8 WMMA
                    launched(
                        k::quant_rows(
                            s,
                            EMBD as u32,
                            d.inp.as_slice(),
                            ni,
                            S_IN as u32,
                            nbu,
                            d.qa.as_mut_slice(),
                            d.qs.as_mut_slice(),
                        ),
                        "quant_rows",
                    )?;
                    let r = match (fuse_tiny, swa) {
                        (false, _) => k::attn_proj_mma(
                            s,
                            l.attn_q.q(),
                            l.attn_gate.q(),
                            l.attn_rel.q(),
                            l.attn_k.q(),
                            l.attn_v.q(),
                            d.qa.as_slice(),
                            d.qs.as_slice(),
                            ni,
                            d.proj.as_mut_slice(),
                            S_PROJ as u32,
                            nbu,
                        ),
                        (true, true) => k::attn_proj_mma_window(
                            s,
                            l.attn_q.q(),
                            l.attn_gate.q(),
                            l.attn_rel.q(),
                            l.attn_k.q(),
                            l.attn_v.q(),
                            l.attn_sink_proj.q(),
                            d.qa.as_slice(),
                            d.qs.as_slice(),
                            d.inp.as_slice(),
                            ni,
                            S_IN as u32,
                            d.proj.as_mut_slice(),
                            S_PROJ as u32,
                            d.sink.as_mut_slice(),
                            24,
                            nbu,
                        ),
                        (true, false) => k::attn_proj_mma_global(
                            s,
                            l.attn_q.q(),
                            l.attn_gate.q(),
                            l.attn_rel.q(),
                            l.attn_k.q(),
                            l.attn_v.q(),
                            l.attn_sink_proj.q(),
                            tiny(&l.attn_k_conv_proj)?.q(),
                            tiny(&l.attn_v_conv_proj)?.q(),
                            d.qa.as_slice(),
                            d.qs.as_slice(),
                            d.inp.as_slice(),
                            ni,
                            S_IN as u32,
                            d.proj.as_mut_slice(),
                            S_PROJ as u32,
                            d.sink.as_mut_slice(),
                            24,
                            d.dyn_taps.as_mut_slice(),
                            64,
                            nbu,
                        ),
                    };
                    launched(r, "projection layout")?;
                } else {
                    for c0 in (0..nb).step_by(CHUNK) {
                        let rows = CHUNK.min(nb - c0) as u32;
                        let x = from(&d.inp, c0 * S_IN);
                        let y = from_mut(&mut d.proj, c0 * S_PROJ);
                        let r = match (fuse_tiny, swa) {
                            (false, _) => k::attn_proj(
                                s,
                                l.attn_q.q(),
                                l.attn_gate.q(),
                                l.attn_rel.q(),
                                l.attn_k.q(),
                                l.attn_v.q(),
                                x,
                                ni,
                                S_IN as u32,
                                y,
                                S_PROJ as u32,
                                rows,
                            ),
                            (true, true) => k::attn_proj_window(
                                s,
                                l.attn_q.q(),
                                l.attn_gate.q(),
                                l.attn_rel.q(),
                                l.attn_k.q(),
                                l.attn_v.q(),
                                l.attn_sink_proj.q(),
                                x,
                                ni,
                                S_IN as u32,
                                y,
                                S_PROJ as u32,
                                from_mut(&mut d.sink, c0 * 24),
                                24,
                                rows,
                            ),
                            (true, false) => k::attn_proj_global(
                                s,
                                l.attn_q.q(),
                                l.attn_gate.q(),
                                l.attn_rel.q(),
                                l.attn_k.q(),
                                l.attn_v.q(),
                                l.attn_sink_proj.q(),
                                tiny(&l.attn_k_conv_proj)?.q(),
                                tiny(&l.attn_v_conv_proj)?.q(),
                                x,
                                ni,
                                S_IN as u32,
                                y,
                                S_PROJ as u32,
                                from_mut(&mut d.sink, c0 * 24),
                                24,
                                from_mut(&mut d.dyn_taps, c0 * 64),
                                64,
                                rows,
                            ),
                        };
                        launched(r, "attn_proj")?;
                    }
                }
            } else {
                Self::generic(s, &l.attn_q, d.inp.as_slice(), d.proj.slice_mut(0..Q))?;
                Self::generic(s, &l.attn_gate, d.inp.as_slice(), from_mut(&mut d.proj, 3072))?;
                Self::generic(s, &l.attn_rel, d.inp.as_slice(), from_mut(&mut d.proj, 6144))?;
                Self::generic(s, &l.attn_k, from(&d.inp, ik), from_mut(&mut d.proj, 6528))?;
                Self::generic(s, &l.attn_v, from(&d.inp, iv), from_mut(&mut d.proj, 7552))?;
            }
            if fuse_tiny {
                // computed inside the projection launch
            } else if l.tiny {
                let ni = if three { 3 } else { 1 };
                let r = if swa {
                    k::tiny_window(
                        s,
                        l.attn_sink_proj.q(),
                        d.inp.as_slice(),
                        ni,
                        S_IN as u32,
                        d.sink.as_mut_slice(),
                        24,
                        nbu,
                    )
                } else {
                    k::tiny_global(
                        s,
                        l.attn_sink_proj.q(),
                        tiny(&l.attn_k_conv_proj)?.q(),
                        tiny(&l.attn_v_conv_proj)?.q(),
                        d.inp.as_slice(),
                        ni,
                        S_IN as u32,
                        d.sink.as_mut_slice(),
                        24,
                        d.dyn_taps.as_mut_slice(),
                        64,
                        nbu,
                    )
                };
                launched(r, "tiny")?;
            } else {
                Self::generic(s, &l.attn_sink_proj, d.inp.as_slice(), d.sink.as_mut_slice())?;
                if !swa {
                    Self::generic(
                        s,
                        tiny(&l.attn_k_conv_proj)?,
                        from(&d.inp, ik),
                        d.dyn_taps.as_mut_slice(),
                    )?;
                    Self::generic(
                        s,
                        tiny(&l.attn_v_conv_proj)?,
                        from(&d.inp, iv),
                        from_mut(&mut d.dyn_taps, 32),
                    )?;
                }
            }
        }
        // The output projection and the router, read during the attention
        // (skipped on deep global visits, where K/V traffic saturates DRAM
        // and evicts the cache).
        if l.oproj && (swa || self.plan.ctx < 8192) {
            let mut ranges = vec![bytes_of(&l.attn_output)];
            if half {
                ranges.push(half_bytes(&l.ffn_gate_inp16).ok_or_else(|| missing("router"))?);
            }
            pf.touch(&ranges)?;
        }

        // C. conv + clip + K/V write (in the attention launch for distinct
        // sessions' rows)
        let conv_scale = 1.0 / (((if swa { 1 } else { 2 }) * 4 + 1) as f32).sqrt();
        let (chunk, nsplit) = if swa {
            (128u32, 8u32)
        } else {
            let ctx = self.plan.ctx;
            let mut chunk = (ctx / 32).clamp(128, 2048);
            chunk = chunk.max((ctx / 256).div_ceil(64) * 64);
            (chunk, ctx.div_ceil(chunk))
        };
        let tau_floor = c.log_scale_floor as f32;
        {
            let step = self.step;
            let verify = self.plan.verify;
            let one = self.plan.one_session;
            let d = &mut *self.d;
            let pos = d.positions.slice(0..nb);
            if verify {
                let cap = from_mut(&mut d.vcap, slot * CONV_CHANNELS * VERIFY_ROWS);
                launched(
                    k::kv_prep(
                        s,
                        from(&d.proj, 6528),
                        S_PROJ as u32,
                        if swa { None } else { Some(d.dyn_taps.as_slice()) },
                        64,
                        l.attn_k_conv.f()?,
                        l.attn_v_conv.f()?,
                        pos,
                        conv_scale,
                        c.qk_clip,
                        eps,
                        cap,
                        step,
                        visit,
                        nbu,
                    ),
                    "kv_prep",
                )?;
            }
            // D. attention + gate
            let ws_tok = (MAX_SPLIT * 8 * 12) as u32;
            if !verify {
                launched(
                    k::kv_attn_decode(
                        s,
                        d.proj.as_slice(),
                        S_PROJ as u32,
                        if swa { None } else { Some(d.dyn_taps.as_slice()) },
                        64,
                        l.attn_k_conv.f()?,
                        l.attn_v_conv.f()?,
                        conv_scale,
                        eps,
                        l.attn_q_clip.f()?,
                        l.attn_rel_clip.f()?,
                        l.bt.view(),
                        d.sink.as_slice(),
                        d.positions.slice(0..nb),
                        d.ob.as_mut_slice(),
                        d.ws_o.as_mut_slice(),
                        d.ws_m.as_mut_slice(),
                        d.ws_l.as_mut_slice(),
                        ws_tok,
                        swa,
                        chunk,
                        nsplit,
                        c.qk_clip,
                        c.rel_clip,
                        tau_floor,
                        c.log_scale_alpha,
                        step,
                        visit,
                        nbu,
                    ),
                    "kv_attn_decode",
                )?;
            } else if !one && !swa {
                // Several sessions on a global visit: each session's rows
                // read its K/V once; the split workspace packed by the step's
                // splits holds kChunk * kMaxSplit / nsplit rows per launch.
                let ws_tok = nsplit * 8 * 12;
                let per = (CHUNK * MAX_SPLIT / (nsplit.max(1) as usize)).max(1);
                for c0 in (0..nb).step_by(per) {
                    let cn = per.min(nb - c0);
                    launched(
                        k::attn_decode_segs(
                            s,
                            from(&d.proj, c0 * S_PROJ),
                            S_PROJ as u32,
                            l.attn_q_clip.f()?,
                            l.attn_rel_clip.f()?,
                            l.bt.view(),
                            from(&d.sink, c0 * 24),
                            d.positions.slice(c0..c0 + cn),
                            from_mut(&mut d.ob, c0 * Q),
                            d.ws_o.as_mut_slice(),
                            d.ws_m.as_mut_slice(),
                            d.ws_l.as_mut_slice(),
                            ws_tok,
                            nsplit,
                            c.qk_clip,
                            c.rel_clip,
                            tau_floor,
                            c.log_scale_alpha,
                            step,
                            visit,
                            c0 as u32,
                            cn as u32,
                        ),
                        "attn_decode_segs",
                    )?;
                }
            } else {
                for c0 in (0..nb).step_by(CHUNK) {
                    let cn = CHUNK.min(nb - c0);
                    let r = if one && !swa && cn > 1 {
                        k::attn_decode_rows(
                            s,
                            from(&d.proj, c0 * S_PROJ),
                            S_PROJ as u32,
                            l.attn_q_clip.f()?,
                            l.attn_rel_clip.f()?,
                            l.bt.view(),
                            from(&d.sink, c0 * 24),
                            d.positions.slice(c0..c0 + cn),
                            from_mut(&mut d.ob, c0 * Q),
                            d.ws_o.as_mut_slice(),
                            d.ws_m.as_mut_slice(),
                            d.ws_l.as_mut_slice(),
                            ws_tok,
                            nsplit,
                            c.qk_clip,
                            c.rel_clip,
                            tau_floor,
                            c.log_scale_alpha,
                            step,
                            visit,
                            c0 as u32,
                            cn as u32,
                        )
                    } else {
                        k::attn_decode(
                            s,
                            from(&d.proj, c0 * S_PROJ),
                            S_PROJ as u32,
                            l.attn_q_clip.f()?,
                            l.attn_rel_clip.f()?,
                            l.bt.view(),
                            from(&d.sink, c0 * 24),
                            d.positions.slice(c0..c0 + cn),
                            from_mut(&mut d.ob, c0 * Q),
                            d.ws_o.as_mut_slice(),
                            d.ws_m.as_mut_slice(),
                            d.ws_l.as_mut_slice(),
                            ws_tok,
                            swa,
                            chunk,
                            nsplit,
                            c.qk_clip,
                            c.rel_clip,
                            tau_floor,
                            c.log_scale_alpha,
                            step,
                            visit,
                            c0 as u32,
                            cn as u32,
                        )
                    };
                    launched(r, "attn_decode")?;
                }
            }
            if l.oproj {
                if nb >= MMA_ROWS {
                    launched(
                        k::quant_rows(
                            s,
                            Q as u32,
                            d.ob.as_slice(),
                            1,
                            Q as u32,
                            nbu,
                            d.qa.as_mut_slice(),
                            d.qs.as_mut_slice(),
                        ),
                        "quant_rows",
                    )?;
                    launched(
                        k::gemv_mma(
                            s,
                            Q as u32,
                            l.attn_output.q(),
                            d.qa.as_slice(),
                            d.qs.as_slice(),
                            d.ao.as_mut_slice(),
                            EMBD as u32,
                            0.0,
                            nbu,
                        ),
                        "gemv_mma",
                    )?;
                } else {
                    for c0 in (0..nb).step_by(CHUNK) {
                        launched(
                            k::gemv_q8(
                                s,
                                Q as u32,
                                l.attn_output.q(),
                                from(&d.ob, c0 * Q),
                                from_mut(&mut d.ao, c0 * EMBD),
                                EMBD as u32,
                                0.0,
                                CHUNK.min(nb - c0) as u32,
                            ),
                            "gemv_q8",
                        )?;
                    }
                }
            } else {
                Self::generic(s, &l.attn_output, d.ob.as_slice(), d.ao.as_mut_slice())?;
            }
        }
        {
            let blk = if ip.is_multiple_of(c.attn_res_block as usize) {
                if b.nblk >= self.d.blk.len() {
                    return Err(LaunchError::InvalidArgument {
                        param: "blk",
                        reason: "too many blocks",
                    });
                }
                let i = b.nblk;
                b.nblk += 1;
                b.states.push(i);
                Some(i)
            } else {
                None
            };
            b.pend = Some(Pending { x: PendX::Ao, layer: ip, ffn: false, visit, blk });
        }

        // The next visit's q projection and attention-input controllers,
        // read while this visit's expert input and router run.
        if let Some(&(next, next_msg)) = b.visits.get(vi + 1)
            && m.layers[next].proj
        {
            let n = &m.layers[next];
            let mut ranges = vec![bytes_of(&n.attn_q)];
            if half && next_msg {
                for ctl in &n.controllers()?[..3] {
                    ranges.push(half_bytes(&ctl.down16).ok_or_else(|| missing("down"))?);
                    ranges.push(half_bytes(&ctl.gain4).ok_or_else(|| missing("gain"))?);
                    ranges.push(half_bytes(&ctl.forget4).ok_or_else(|| missing("forget"))?);
                }
            }
            pf.touch(&ranges)?;
        }
        // F. MoE input
        match msg {
            None => {
                self.dmix(
                    b,
                    s,
                    l.ffn_res_query.f()?,
                    1,
                    MixTo::H,
                    [Some(l.ffn_norm.f()?), None, None],
                    0,
                )?;
            }
            Some(msg_off) => {
                self.dmix(b, s, l.ffn_res_query.f()?, 1, MixTo::Mixf, [None; 3], 0)?;
                let ctl = &l.controllers()?[3];
                let d = &mut *self.d;
                let mstride = (S_CTL * core_len) as u32;
                let nw = [l.ffn_norm.f()?];
                if half {
                    let down = [ctl.down16.as_ref().ok_or_else(|| missing("down"))?.view()];
                    launched(
                        k::ctl_gate_bf16(
                            s,
                            d.mixf.as_slice(),
                            0,
                            EMBD as u32,
                            from(&d.msgs, msg_off + 3 * EMBD),
                            mstride,
                            &down,
                            1,
                            d.g64.as_mut_slice(),
                            256,
                            nbu,
                            eps,
                        ),
                        "ctl_gate",
                    )?;
                    let gain = [ctl.gain4.as_ref().ok_or_else(|| missing("gain"))?.view()];
                    let forget = [ctl.forget4.as_ref().ok_or_else(|| missing("forget"))?.view()];
                    launched(
                        k::ctl_apply_rms_bf16(
                            s,
                            d.mixf.as_slice(),
                            0,
                            EMBD as u32,
                            from(&d.msgs, msg_off + 3 * EMBD),
                            mstride,
                            d.g64.as_slice(),
                            256,
                            &gain,
                            &forget,
                            &nw,
                            1,
                            d.ctl.as_mut_slice(),
                            S_CTL as u32,
                            d.h.as_mut_slice(),
                            EMBD as u32,
                            d.ccnt.as_mut_slice(),
                            nbu,
                            eps,
                        ),
                        "ctl_apply_rms",
                    )?;
                } else {
                    let down = [ctl.down.f()?];
                    launched(
                        k::ctl_gate(
                            s,
                            d.mixf.as_slice(),
                            0,
                            EMBD as u32,
                            from(&d.msgs, msg_off + 3 * EMBD),
                            mstride,
                            &down,
                            1,
                            d.g64.as_mut_slice(),
                            256,
                            nbu,
                            eps,
                        ),
                        "ctl_gate",
                    )?;
                    let gain = [ctl.gain.f()?];
                    let forget = [ctl.forget.f()?];
                    launched(
                        k::ctl_apply_rms(
                            s,
                            d.mixf.as_slice(),
                            0,
                            EMBD as u32,
                            from(&d.msgs, msg_off + 3 * EMBD),
                            mstride,
                            d.g64.as_slice(),
                            256,
                            &gain,
                            &forget,
                            &nw,
                            1,
                            d.ctl.as_mut_slice(),
                            S_CTL as u32,
                            d.h.as_mut_slice(),
                            EMBD as u32,
                            d.ccnt.as_mut_slice(),
                            nbu,
                            eps,
                        ),
                        "ctl_apply_rms",
                    )?;
                }
            }
        }

        // G. MoE
        let rscale = c.expert_weights_scale;
        let (beta, lb) = (c.situ_beta, c.situ_linear_beta);
        let d = &mut *self.d;
        let pairs = 8 * nb;
        {
            let ids = d.ids8.slice_mut(0..pairs);
            let r = if half {
                let w = l.ffn_gate_inp16.as_ref().ok_or_else(|| missing("router"))?;
                k::router_bf16(
                    s,
                    w.view(),
                    l.exp_probs_b.f()?,
                    d.h.as_slice(),
                    d.rlog.as_mut_slice(),
                    d.counter.as_mut_slice(),
                    ids,
                    d.wts8.as_mut_slice(),
                    rscale,
                    nbu,
                )
            } else {
                k::router(
                    s,
                    l.ffn_gate_inp.f()?,
                    l.exp_probs_b.f()?,
                    d.h.as_slice(),
                    d.rlog.as_mut_slice(),
                    d.counter.as_mut_slice(),
                    ids,
                    d.wts8.as_mut_slice(),
                    rscale,
                    nbu,
                )
            };
            launched(r, "router")?;
        }
        let gscale = l.ffn_gate_up_scale.as_ref().map(Tensor::f).transpose()?;
        let dscale = l.ffn_down_scale.as_ref().map(Tensor::f).transpose()?;
        let grouped = nb >= CHUNK
            || (self.plan.verify
                && nb
                    >= if self.plan.one_session {
                        GROUPED_VERIFY_ROWS
                    } else {
                        GROUPED_BATCH_VERIFY_ROWS
                    });
        let mut x = PendX::MoePart;
        match l.moe {
            Some(fmt) if grouped => {
                // each used expert's weights read once for all its pairs
                let slots = EXPERTS.min(pairs as u32);
                let nvfp4 = fmt == MoeFormat::Nvfp4;
                let group_len = k::sizes::group_words(pairs);
                let group_bound = d.groups.bound() as usize;
                launched(
                    k::moe_route_group(
                        s,
                        d.ids8.slice(0..pairs),
                        d.groups.slice_mut(0..group_len),
                        pairs as u32,
                        EXPERTS,
                    ),
                    "moe_route_group",
                )?;
                launched(
                    k::moe_quant_grouped(
                        s,
                        nvfp4,
                        d.h.as_slice(),
                        nbu,
                        EMBD as u32,
                        d.qx.as_mut_slice(),
                    ),
                    "moe_quant_grouped",
                )?;
                launched(
                    k::moe_gu_grouped(
                        s,
                        l.ffn_gate_up_exps.q(),
                        gscale,
                        d.ids8.slice(0..pairs),
                        d.groups.slice(0..group_len),
                        d.qx.as_slice(),
                        d.act8.as_mut_slice(),
                        pairs as u32,
                        slots,
                        beta,
                        lb,
                        EXPERTS,
                        group_bound,
                    ),
                    "moe_gu_grouped",
                )?;
                launched(
                    k::moe_quant_grouped(
                        s,
                        nvfp4,
                        d.act8.as_slice(),
                        pairs as u32,
                        FF as u32,
                        d.qx.as_mut_slice(),
                    ),
                    "moe_quant_grouped",
                )?;
                launched(
                    k::moe_down_grouped(
                        s,
                        l.ffn_down_exps.q(),
                        dscale,
                        d.ids8.slice(0..pairs),
                        d.groups.slice(0..group_len),
                        d.qx.as_slice(),
                        d.wts8.as_slice(),
                        d.moe_part.as_mut_slice(),
                        pairs as u32,
                        slots,
                        EXPERTS,
                        group_bound,
                    ),
                    "moe_down_grouped",
                )?;
            }
            Some(fmt) => {
                // gate/up and down in one launch where the kernel takes the
                // format, else in two
                let fused = if fmt == MoeFormat::Nvfp4 {
                    k::moe_gu_down(
                        s,
                        l.ffn_gate_up_exps.q(),
                        gscale,
                        l.ffn_down_exps.q(),
                        dscale,
                        d.h.as_slice(),
                        d.ids8.slice(0..pairs),
                        d.wts8.as_slice(),
                        d.act8.as_mut_slice(),
                        d.moe_part.as_mut_slice(),
                        d.moe_cnt.as_mut_slice(),
                        beta,
                        lb,
                        nbu,
                        EXPERTS,
                    )? == gufo_hip::Launch::Launched
                } else {
                    false
                };
                if !fused {
                    launched(
                        k::moe_gu(
                            s,
                            l.ffn_gate_up_exps.q(),
                            gscale,
                            d.h.as_slice(),
                            d.ids8.slice(0..pairs),
                            d.act8.as_mut_slice(),
                            beta,
                            lb,
                            nbu,
                            EXPERTS,
                        ),
                        "moe_gu",
                    )?;
                    launched(
                        k::moe_down_e(
                            s,
                            l.ffn_down_exps.q(),
                            dscale,
                            d.act8.as_slice(),
                            d.ids8.slice(0..pairs),
                            d.wts8.as_slice(),
                            d.moe_part.as_mut_slice(),
                            nbu,
                            EXPERTS,
                        ),
                        "moe_down_e",
                    )?;
                }
            }
            None => {
                // generic kernels: one row's eight pairs
                x = PendX::Moe;
                k::route_build(
                    s,
                    d.ids8.slice(0..8),
                    8,
                    EXPERTS as i32,
                    d.g_off.view_mut(),
                    d.g_sorted.view_mut(),
                )?;
                k::moe_gemm(
                    s,
                    l.ffn_gate_up_exps.q(),
                    2 * FF as i32,
                    EMBD as i32,
                    EXPERTS as i32,
                    gscale,
                    d.h.as_slice(),
                    EMBD as i32,
                    8,
                    d.g_sorted.view(),
                    d.g_off.view(),
                    d.g_gu.as_mut_slice(),
                    2 * FF as i32,
                    8,
                )?;
                k::situ(s, d.g_gu.as_slice(), d.g_act.as_mut_slice(), FF as i32, 8, beta, lb)?;
                // gather_div 1: the reference's 0 (no gather) reads the same rows
                k::moe_gemm(
                    s,
                    l.ffn_down_exps.q(),
                    EMBD as i32,
                    FF as i32,
                    EXPERTS as i32,
                    dscale,
                    d.g_act.as_slice(),
                    FF as i32,
                    1,
                    d.g_sorted.view(),
                    d.g_off.view(),
                    d.g_ye.as_mut_slice(),
                    EMBD as i32,
                    8,
                )?;
                k::moe_combine(
                    s,
                    d.g_ye.as_slice(),
                    d.wts8.as_slice(),
                    d.moe.as_mut_slice(),
                    EMBD as i32,
                    1,
                    8,
                )?;
            }
        }
        b.pend = Some(Pending { x, layer: ip, ffn: true, visit, blk: None });
        Ok(())
    }

    /// The whole step (`BuildDecode`).
    fn build(&mut self, s: &Stream) -> LResult<()> {
        let m = self.m;
        let c = &m.config;
        let nb = self.nb();
        let nbu = nb as u32;
        let eps = c.rms_eps;
        let (cs, ce, n_phys) = (c.core_start as usize, c.core_end as usize, c.n_phys as usize);
        let core_len = c.core_len() as usize;
        let mut visits = Vec::with_capacity(c.n_visits as usize);
        visits.extend((0..cs).map(|ip| (ip, false)));
        for pass in 0..c.n_passes as usize {
            visits.extend((cs..ce).map(|ip| (ip, pass > 0)));
        }
        visits.extend((ce..n_phys).map(|ip| (ip, false)));
        let mut b = Build { visits, visit: 0, nblk: 0, states: Vec::with_capacity(16), pend: None };
        let pf = Prefetcher {
            on: self.plan.prefetch,
            stream: s,
            side: self.side,
            start: self.pf_start,
            done: self.pf_done,
            fork: RefCell::new(None),
        };
        let result = self.build_with(&mut b, s, &pf, nb, nbu, eps, cs, ce, n_phys, core_len);
        // A failed body still ends its fork.
        let joined = pf.join();
        result?;
        joined?;
        self.head(s)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with(
        &mut self,
        b: &mut Build,
        s: &Stream,
        pf: &Prefetcher<'_>,
        nb: usize,
        nbu: u32,
        eps: f32,
        cs: usize,
        ce: usize,
        n_phys: usize,
        core_len: usize,
    ) -> LResult<()> {
        let m = self.m;
        {
            let d = &mut *self.d;
            let embd = &m.token_embd;
            k::embed_rows(
                s,
                embd.q(),
                EMBD as i32,
                d.tokens.slice(0..nb),
                nbu as i32,
                d.cur.as_mut_slice(),
                EMBD as i32,
                d.tokens.bound() as usize,
            )?;
            k::rms_norm_in_place(
                s,
                EMBD as i32,
                Some(m.token_embd_norm.f()?),
                d.cur.as_mut_slice(),
                EMBD as i32,
                EMBD as i32,
                nbu as i32,
                eps,
                None,
            )?;
        }
        for ip in 0..cs {
            self.layer(b, s, pf, ip, ip, None)?;
        }
        self.flush(b, s)?;
        let rows = nb * EMBD;
        s.graph_copy(self.d.cur.slice(0..rows), self.d.prelude.slice_mut(0..rows))?;
        let prelude_n = b.states.len();
        let mut bank: Vec<usize> = Vec::new();
        for pass in 0..m.config.n_passes as usize {
            if pass > 0 {
                self.flush(b, s)?;
                bank = b.states[(prelude_n + 1).min(b.states.len())..].to_vec();
                let d = &mut *self.d;
                s.graph_copy(d.cur.slice(0..rows), d.bankout.slice_mut(0..rows))?;
                s.graph_copy(d.prelude.slice(0..rows), d.cur.slice_mut(0..rows))?;
                b.states.truncate(prelude_n);
            }
            for ip in cs..ce {
                if pass == 0 {
                    self.layer(b, s, pf, ip, ip, None)?;
                    continue;
                }
                if ip == cs {
                    // The messages of every core layer of this pass come
                    // from the same bank (the previous pass), so one launch
                    // mixes all of them: [token][core layer][4][2304].
                    let d = &mut *self.d;
                    let mut states: Vec<DeviceSlice<'_, f32>> =
                        bank.iter().map(|&i| d.blk[i].as_slice()).collect();
                    states.push(d.bankout.as_slice());
                    let nq = (4 * core_len) as u32;
                    launched(
                        k::mix(
                            s,
                            &states,
                            states.len() as u32,
                            m.msgq_all.view(),
                            nq,
                            d.msgs.as_mut_slice(),
                            nq * EMBD as u32,
                            None,
                            None,
                            None,
                            nbu,
                            eps,
                        ),
                        "mix",
                    )?;
                }
                let slot = n_phys + (pass - 1) * core_len + (ip - cs);
                self.layer(b, s, pf, ip, slot, Some((ip - cs) * S_CTL))?;
            }
        }
        for ip in ce..n_phys {
            self.layer(b, s, pf, ip, ip, None)?;
        }
        self.dmix(b, s, m.output_res_query.f()?, 1, MixTo::Mixf, [None; 3], 0)?;
        let d = &mut *self.d;
        k::rms_norm(
            s,
            d.mixf.as_slice(),
            EMBD as i32,
            Some(m.output_norm.f()?),
            Some(d.hn.as_mut_slice()),
            EMBD as i32,
            EMBD as i32,
            nbu as i32,
            eps,
            None,
        )?;
        if self.plan.features {
            self.capture_feature(s, true, 3)?;
        }
        Ok(())
    }

    /// Copies the step rows of `cur` (or, `hn`, of the final norm) into
    /// feature `f` of each row's features (`CaptureFeature` into `d_feat`).
    fn capture_feature(&mut self, s: &Stream, hn: bool, f: usize) -> LResult<()> {
        let nb = self.nb();
        let d = &mut *self.d;
        let src = if hn { d.hn.slice(0..nb * EMBD) } else { d.cur.slice(0..nb * EMBD) };
        s.graph_copy_2d(src, EMBD, from_mut(&mut d.feat, f * EMBD), FEATURE_FLOATS, EMBD, nb)
    }

    /// The LM head of the step's rows into the logits (after the prefetch
    /// joined).
    fn head(&mut self, s: &Stream) -> LResult<()> {
        let m = self.m;
        let c = &m.config;
        let nb = self.nb();
        let v = c.n_vocab_text as usize;
        let d = &mut *self.d;
        let logits = &mut *self.logits;
        if m.head_fast {
            if nb >= MMA_HEAD_ROWS {
                launched(
                    k::quant_rows(
                        s,
                        EMBD as u32,
                        d.hn.as_slice(),
                        1,
                        EMBD as u32,
                        nb as u32,
                        d.qa.as_mut_slice(),
                        d.qs.as_mut_slice(),
                    ),
                    "quant_rows",
                )?;
                launched(
                    k::gemv_mma(
                        s,
                        EMBD as u32,
                        m.output.q(),
                        d.qa.as_slice(),
                        d.qs.as_slice(),
                        logits.as_mut_slice(),
                        v as u32,
                        c.logit_softcap,
                        nb as u32,
                    ),
                    "gemv_mma",
                )?;
            } else {
                for c0 in (0..nb).step_by(CHUNK) {
                    launched(
                        k::gemv_q8(
                            s,
                            EMBD as u32,
                            m.output.q(),
                            from(&d.hn, c0 * EMBD),
                            from_mut(logits, c0 * v),
                            v as u32,
                            c.logit_softcap,
                            CHUNK.min(nb - c0) as u32,
                        ),
                        "gemv_q8",
                    )?;
                }
            }
        } else {
            k::gemm(
                s,
                m.output.q(),
                v as i32,
                EMBD as i32,
                d.hn.as_slice(),
                EMBD as i32,
                logits.as_mut_slice(),
                v as i32,
                1,
            )?;
            launched(k::softcap(s, logits.as_mut_slice(), v, c.logit_softcap), "softcap")?;
        }
        Ok(())
    }
}

fn tiny(t: &Option<Tensor>) -> LResult<&Tensor> {
    t.as_ref().ok_or(LaunchError::InvalidArgument {
        param: "conv_proj",
        reason: "a global layer without its tap projections",
    })
}

/// Uploads the step's tokens and positions to the fixed device inputs.
fn upload_step(e: &mut Engine, tokens: &[i32], positions: &[usize]) -> Result<()> {
    let d = &mut e.decode;
    let n = tokens.len();
    {
        let host = d.tokens_host.host_mut()?;
        for (h, &t) in host.iter_mut().zip(tokens) {
            *h = t as u32;
        }
    }
    {
        let host = d.positions_host.host_mut()?;
        for (h, &p) in host.iter_mut().zip(positions) {
            *h = u32::try_from(p)
                .map_err(|_| Error::Failed("inkling2: position out of range".into()))?;
        }
    }
    e.stream.upload_indices_async(&mut d.tokens_host, n, &mut d.tokens)?;
    e.stream.upload_indices_async(&mut d.positions_host, n, &mut d.positions)?;
    Ok(())
}

/// Runs the body of `plan` for the filled `step` through the engine's
/// graphs.
fn run_step(
    graphs: &mut gufo_hip::GraphCache<GraphKey>,
    stream: &Stream,
    mut body: Body<'_, '_>,
) -> Result<()> {
    let key = GraphKey {
        ctx: body.plan.ctx,
        rows: body.plan.nb as u32,
        verify: body.plan.verify,
        several: body.plan.verify && !body.plan.one_session,
        prefetch: body.plan.prefetch,
    };
    graphs.run(stream, key, |s| body.build(s))?;
    Ok(())
}

/// Fills the step outputs after the graph: argmax and linear samples of
/// the first `n` logits rows (`RowsArgmax`, `LaunchLinearSample`).
fn sample_rows(
    e: &mut Engine,
    n: usize,
    argmax: Option<&mut [i32]>,
    linear: Option<(&[LinearSample], &mut [i32])>,
) -> Result<()> {
    launch_samples(e, n, argmax.is_some(), linear.as_ref().map(|(l, _)| *l))?;
    finish_samples(e, n, argmax, linear.map(|(_, out)| out))
}

/// The launches of [`sample_rows`]: argmax and linear samples of the first
/// `n` logits rows and their copies to the host.
fn launch_samples(
    e: &mut Engine,
    n: usize,
    argmax: bool,
    linear: Option<&[LinearSample]>,
) -> Result<()> {
    let v = e.model.config.n_vocab_text as usize;
    let s = &e.stream;
    let d = &mut e.decode;
    let logits = e.logits.slice(0..n * v);
    if argmax {
        k::rows_argmax(
            s,
            logits,
            n as i32,
            v as i32,
            d.amax_ws.as_mut_slice(),
            d.amax.slice_mut(0..n),
        )?;
        s.download_async_front(d.amax.slice(0..n), &mut d.amax_host)?;
    }
    if let Some(linear) = linear {
        {
            let t = d.ls_temp_host.host_mut()?;
            for (h, l) in t.iter_mut().zip(linear.iter()) {
                *h = l.temperature;
            }
        }
        {
            let t = d.ls_minp_host.host_mut()?;
            for (h, l) in t.iter_mut().zip(linear.iter()) {
                *h = l.min_p;
            }
        }
        {
            let t = d.ls_u_host.host_mut()?;
            for (h, l) in t.iter_mut().zip(linear.iter()) {
                *h = l.u.to_bits();
            }
        }
        s.upload_async_front(&mut d.ls_temp_host, n, d.ls_temp.slice_mut(0..n))?;
        s.upload_async_front(&mut d.ls_minp_host, n, d.ls_minp.slice_mut(0..n))?;
        s.upload_async_front(&mut d.ls_u_host, n, d.ls_u.slice_mut(0..n))?;
        launched(
            k::rows_linear_sample(
                s,
                logits,
                n as u32,
                v as u32,
                d.ls_temp.slice(0..n),
                d.ls_minp.slice(0..n),
                d.ls_u.slice(0..n),
                d.ls_ws.as_mut_slice(),
                d.ls_out.slice_mut(0..n),
            ),
            "rows_linear_sample",
        )?;
        s.download_async_front(d.ls_out.slice(0..n), &mut d.ls_out_host)?;
    }
    Ok(())
}

/// The end of [`sample_rows`]: waits for the step and reads the samples.
fn finish_samples(
    e: &mut Engine,
    n: usize,
    argmax: Option<&mut [i32]>,
    linear: Option<&mut [i32]>,
) -> Result<()> {
    e.stream.synchronize()?;
    let d = &e.decode;
    if let Some(out) = argmax {
        out[..n].copy_from_slice(&d.amax_host.host()?[..n]);
    }
    if let Some(out) = linear {
        out[..n].copy_from_slice(&d.ls_out_host.host()?[..n]);
    }
    Ok(())
}

/// Injects step rows into the sessions' drafter contexts (`InjectRows`):
/// session `g`'s `rows[g].1` rows from step row `rows[g].0` at its position.
/// Nothing without a drafter.
fn inject_rows(
    e: &mut Engine,
    sessions: &mut [&mut Session],
    rows: &[(usize, usize)],
) -> Result<()> {
    let Engine { stream, model, decode, drafter, .. } = e;
    let Some(d) = drafter.as_mut() else {
        return Ok(());
    };
    let target = draft_target(model)?;
    let feat = &decode.feat;
    let mut list = Vec::with_capacity(sessions.len());
    for (s, &(row0, n)) in sessions.iter_mut().zip(rows) {
        let pos0 = s.pos;
        let Some(st) = s.draft.as_mut() else {
            return Err(Error::Failed("inkling2: a session without the drafter's context".into()));
        };
        list.push(drafter::Rows {
            st,
            feats: feat.slice(row0 * FEATURE_FLOATS..(row0 + n) * FEATURE_FLOATS),
            pos0,
            n,
        });
    }
    d.inject_rows(stream, &target, &mut list)
}

/// One decode step of `n` distinct sessions, one token each, as one graph
/// launch: the weights are read once for all of them (`DecodeN`).
pub(crate) fn decode_n(
    e: &mut Engine,
    sessions: &mut [&mut Session],
    tokens: &[i32],
    output: Output<'_>,
    argmax: Option<&mut [i32]>,
    linear: Option<(&[LinearSample], &mut [i32])>,
) -> Result<()> {
    let n = sessions.len();
    let positions: Vec<usize> = sessions.iter().map(|s| s.pos).collect();
    let maxpos = positions.iter().copied().max().unwrap_or(0);
    let ctx = bucket_ctx(maxpos);
    upload_step(e, tokens, &positions)?;
    {
        let Engine {
            stream,
            side,
            pf_start,
            pf_done,
            model,
            decode,
            logits,
            slots,
            graphs,
            decode_prefetch,
            drafter,
            ..
        } = e;
        let step = slots.fill(stream, sessions.iter_mut().map(|s| (&mut s.table, 1)))?;
        let plan = Plan {
            nb: n,
            ctx,
            verify: false,
            one_session: n == 1,
            prefetch: *decode_prefetch,
            features: drafter.is_some(),
        };
        let body = Body { m: model, d: decode, logits, step: &step, side, pf_start, pf_done, plan };
        run_step(graphs, stream, body)?;
    }
    let v = e.model.config.n_vocab_text as usize;
    match output {
        Output::Device { host } => {
            for (b, s) in sessions.iter_mut().enumerate() {
                e.stream.copy(e.logits.slice(b * v..(b + 1) * v), s.logits.as_mut_slice())?;
                s.logits_stale = true;
            }
            if host.iter().any(|&h| h) {
                let mut download = e.stream.begin_download(&mut e.decode.rows_host)?;
                for (b, _) in host.iter().enumerate().filter(|(_, h)| **h) {
                    download.copy_2d(e.logits.slice(b * v..(b + 1) * v), v, b * v, v, v, 1)?;
                }
                download.finish()?;
            }
        }
        Output::Host => {
            for (b, s) in sessions.iter_mut().enumerate() {
                s.host_logits.resize(v, 0.0);
                e.stream.download(e.logits.slice(b * v..(b + 1) * v), &mut s.host_logits)?;
                s.logits_stale = false;
            }
        }
    }
    let (samples, linear_out) = match linear {
        Some((l, out)) => (Some(l), Some(out)),
        None => (None, None),
    };
    launch_samples(e, n, argmax.is_some(), samples)?;
    let rows: Vec<(usize, usize)> = (0..n).map(|b| (b, 1)).collect();
    inject_rows(e, sessions, &rows)?;
    finish_samples(e, n, argmax, linear_out)?;
    for s in sessions.iter_mut() {
        s.pos += 1;
    }
    Ok(())
}

/// One verification step: for each of the distinct sessions, `counts[g]`
/// tokens at its next positions (rows of a session consecutive), every row
/// with the arithmetic of a one-token decode at its position; no session
/// advances (`VerifyN`).
pub(crate) fn verify_n(
    e: &mut Engine,
    sessions: &mut [&mut Session],
    counts: &[usize],
    tokens: &[i32],
    host_logits: bool,
    argmax: Option<&mut [i32]>,
    linear: Option<(&[LinearSample], &mut [i32])>,
) -> Result<()> {
    let mut positions = Vec::with_capacity(tokens.len());
    let mut maxpos = 0;
    for (s, &count) in sessions.iter().zip(counts) {
        if bucket_ctx(s.pos + count - 1) != bucket_ctx(s.pos) {
            return Err(Error::Failed("inkling2: verification crosses a bucket".into()));
        }
        positions.extend((0..count).map(|j| s.pos + j));
        maxpos = maxpos.max(s.pos + count - 1);
    }
    let n = positions.len();
    let ctx = bucket_ctx(maxpos);
    upload_step(e, tokens, &positions)?;
    {
        let Engine {
            stream,
            side,
            pf_start,
            pf_done,
            model,
            decode,
            logits,
            slots,
            graphs,
            decode_prefetch,
            drafter,
            ..
        } = e;
        let one = sessions.len() == 1;
        let step =
            slots.fill(stream, sessions.iter_mut().zip(counts).map(|(s, &c)| (&mut s.table, c)))?;
        let plan = Plan {
            nb: n,
            ctx,
            verify: true,
            one_session: one,
            prefetch: *decode_prefetch,
            features: drafter.is_some(),
        };
        let body = Body { m: model, d: decode, logits, step: &step, side, pf_start, pf_done, plan };
        run_step(graphs, stream, body)?;
    }
    if host_logits {
        let v = e.model.config.n_vocab_text as usize;
        e.stream.download_async_front(e.logits.slice(0..n * v), &mut e.decode.rows_host)?;
    }
    sample_rows(e, n, argmax, linear)
}

/// Keeps the first `keeps[g]` rows of each session's verification: the
/// captured convolution inputs become its histories (`CommitVerify`).
pub(crate) fn commit_verify(
    e: &mut Engine,
    sessions: &mut [&mut Session],
    keeps: &[usize],
) -> Result<()> {
    for (s, &keep) in sessions.iter_mut().zip(keeps) {
        let row0 = s.verify_row0 as u32;
        launched(
            k::commit_verify_conv(
                &e.stream,
                s.table.entries(),
                e.decode.vcap.as_slice(),
                keep as u32,
                row0,
            ),
            "commit_verify_conv",
        )?;
    }
    let rows: Vec<(usize, usize)> =
        sessions.iter().zip(keeps).map(|(s, &keep)| (s.verify_row0, keep)).collect();
    inject_rows(e, sessions, &rows)?;
    e.stream.synchronize()?;
    for (s, &keep) in sessions.iter_mut().zip(keeps) {
        s.pos += keep;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_double_from_2048() {
        assert_eq!(bucket_ctx(0), 2048);
        assert_eq!(bucket_ctx(2047), 2048);
        assert_eq!(bucket_ctx(2048), 4096);
        assert_eq!(bucket_ctx(100_000), 131_072);
    }
}
