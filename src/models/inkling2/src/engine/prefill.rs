//! Prefill (`Engine::Forward`, `Engine::Impl::Ubatch`, `Layer`, `Moe`,
//! `MaybeYield`, `CancelPoint`): the tokens in ubatches of up to 4,096, each
//! through the 48 visits, with yields to other sessions between layer
//! groups, cancellation points, in-pass checkpoints and the logits of the
//! rows the caller asks for. With a drafter, each ubatch also captures the
//! features of the rows the drafter takes and injects them at its end.

use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceSlice, DeviceSliceMut, Event, F16, Fork, LaunchError, Stream,
};
use gufo_inkling2_kernels as k;

use super::model::{Layer, Model, Tensor};
use super::scratch::{CP_CONV_FLOATS, Prefill, indices};
use super::{
    CONV_CHANNELS, CONV_OFF_ATTN, CONV_OFF_FFN, CONV_OFF_K, CONV_OFF_V, CheckpointStorage,
    DraftContext, EMBD, Engine, Error, FEATURE_FLOATS, FUSED_CTL_NORM_TOKENS, ForwardProgress,
    InputRows, KV, LOGIT_CHUNK, MAX_PASS_CHECKPOINTS, MID_VISIT_CANCEL_TOKENS, MSG_INV_TOKENS,
    PassCall, PrefillCheckpoint, Q, REL, Result, Session, Tap, WIDE_TILE_TOKENS, draft_target,
    feature_index, from, from_mut, launched, tail,
};
use crate::drafter::InjectCapture;

type LResult<T> = std::result::Result<T, LaunchError>;

const EXPERTS: u32 = k::sizes::EXPERTS;
const FF: usize = k::sizes::FF;
const HISTORY: usize = CONV_CHANNELS * 3;

/// A pass's layer groups and cancellation points (`YieldRun`).
pub(crate) struct Run {
    /// Layer groups the pass is split into (`PrefillYield::groups`).
    groups: usize,
    /// Visit units of the whole forward (48 per ubatch).
    total: usize,
    done: usize,
    /// The next group boundary.
    k: usize,
    /// Cancellation points passed.
    checks: usize,
}

/// The cancellation check of a call (`PrefillYield::cancelled`).
type Cancelled<'a> = Option<&'a dyn Fn() -> bool>;

/// One checkpoint of the running ubatch (`UbatchCheckpoint`).
struct UbatchCp {
    index: usize,
    position: usize,
    /// Tokens from the ubatch start (1..=T).
    local_t: usize,
    /// Its place in the checkpoint storage (interior checkpoints).
    slot: Option<usize>,
    logits: Vec<f32>,
    /// The drafter context at the checkpoint (with a drafter).
    draft: Option<DraftContext>,
}

/// The rows of a ubatch the drafter takes (`draft_from`, `draft_ranges`):
/// features are captured from row `from` on and the `ranges` (ascending,
/// within `[from, T)`) are injected; `from == T`: none.
struct UbDraft {
    from: usize,
    ranges: Vec<(usize, usize)>,
    /// The DFlash2 drafter's prefill features are F16 (`F16Features`).
    f16: bool,
}

/// The running ubatch (`T`, `pos0`, `nblocks` and the bank's size).
struct Ub {
    t: usize,
    pos0: usize,
    nblocks: usize,
    bank_n: usize,
    /// The double buffer of the visit's message inverse RMS (`msg_inv`).
    msg_inv: Option<usize>,
    /// The drafter's rows (with a drafter).
    draft: Option<UbDraft>,
}

impl Ub {
    /// Tokens per dense GEMM item: long ubatches use the 128-token kernel
    /// (`DenseTile`).
    fn tile(&self) -> u32 {
        if self.t >= WIDE_TILE_TOKENS { 128 } else { 64 }
    }

    /// The drafter's rows when the ubatch has any (`dsp && draft_from < T`).
    fn drafted(&self) -> Option<&UbDraft> {
        self.draft.as_ref().filter(|d| d.from < self.t)
    }
}

/// Captures `rows` rows of `src` as feature `f` of the prefill features
/// (`CaptureFeatureP`): an F32 copy (`CaptureFeature`), or for DFlash2 the
/// F16 conversion (`CvtF16Rows`).
fn capture_feature(
    s: &Stream,
    src: DeviceSlice<'_, f32>,
    rows: usize,
    f: usize,
    f16: bool,
    feat: Option<&mut DeviceBuffer<f32>>,
    feat16: Option<&mut DeviceBuffer<F16>>,
) -> LResult<()> {
    let missing = LaunchError::InvalidArgument {
        param: "feat",
        reason: "the drafter's features are missing",
    };
    if f16 {
        let h = feat16.ok_or(missing)?;
        k::cvt_f16_rows(
            s,
            src,
            rows as i32,
            EMBD as i32,
            from_mut(h, f * EMBD),
            FEATURE_FLOATS as i32,
        )
    } else {
        let dst = feat.ok_or(missing)?;
        s.copy_2d(src, EMBD, from_mut(dst, f * EMBD), FEATURE_FLOATS, EMBD, rows)?;
        Ok(())
    }
}

/// The checkpoint captures a visit writes: `(local_t, offset)` of each
/// interior checkpoint's histories in the storage.
struct Captures<'c> {
    store: Option<&'c mut DeviceBuffer<f32>>,
    cps: Vec<(usize, usize)>,
}

impl Captures<'_> {
    /// Captures the history `old` of `channels` channels at `conv_off` of
    /// visit slot `slot` after each checkpoint's tokens of `x`
    /// (`ConvStateCapture`, or `MoeTailStateCapture` with `pairs`).
    #[allow(clippy::too_many_arguments)]
    fn capture(
        &mut self,
        s: &Stream,
        x: DeviceSlice<'_, f32>,
        old: DeviceSlice<'_, f32>,
        slot: usize,
        conv_off: usize,
        channels: usize,
        pairs: bool,
    ) -> LResult<()> {
        let Some(store) = self.store.as_deref_mut() else {
            return Ok(());
        };
        for &(local_t, base) in &self.cps {
            let dst = from_mut(store, base + slot * HISTORY + conv_off * 3);
            if pairs {
                k::moe_tail_state_capture(s, x, old, dst, local_t as i32, channels as i32)?;
            } else {
                k::conv_state_capture(s, x, old, dst, local_t as i32, channels as i32)?;
            }
        }
        Ok(())
    }

    /// The K and V histories after each checkpoint's tokens, K then V per
    /// checkpoint, as Gufo launches them (`ConvStateCapture` twice).
    fn capture_kv(
        &mut self,
        s: &Stream,
        keys: (DeviceSlice<'_, f32>, DeviceSlice<'_, f32>),
        values: (DeviceSlice<'_, f32>, DeviceSlice<'_, f32>),
        slot: usize,
    ) -> LResult<()> {
        let Some(store) = self.store.as_deref_mut() else {
            return Ok(());
        };
        for &(local_t, base) in &self.cps {
            for ((x, old), conv_off) in [(keys, CONV_OFF_K), (values, CONV_OFF_V)] {
                let dst = from_mut(store, base + slot * HISTORY + conv_off * 3);
                k::conv_state_capture(s, x, old, dst, local_t as i32, KV as i32)?;
            }
        }
        Ok(())
    }
}

/// A launch's view of an attention input: cur, a slice of `mixed` at an
/// offset, a controller output or a normalised input, with its token
/// stride.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Src {
    Cur,
    Mixed(usize),
    Ctl(usize),
}

/// The view of `x` (borrowing only its buffer's field of `p`).
macro_rules! src {
    ($p:expr, $x:expr) => {
        match $x {
            Src::Cur => $p.cur.as_slice(),
            Src::Mixed(off) => from(&$p.mixed, off),
            Src::Ctl(j) => $p.ctl[j].as_slice(),
        }
    };
}

/// The prefill's side stream (`ps`) and its events: the fork and join of a
/// visit's small projections (`ev_fork`, `ev_join`), and the start and end
/// of the message mixes (`ev_bank`, `ev_msg` by parity).
pub(crate) struct SideStream {
    stream: Stream,
    fork: Event,
    join: Event,
    bank: Event,
    msg: [Event; 2],
}

impl SideStream {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {
            stream: Stream::new()?,
            fork: Event::new()?,
            join: Event::new()?,
            bank: Event::new()?,
            msg: [Event::new()?, Event::new()?],
        })
    }
}

/// The streams and events a pass launches on and waits for, borrowed apart
/// from the scratch: a fork of the side stream stays open from the visit
/// that mixes the next layer's messages to the next visit.
#[derive(Clone, Copy)]
struct Streams<'e> {
    s: &'e Stream,
    side: &'e SideStream,
    visits: &'e [Event; 2],
}

impl<'e> Streams<'e> {
    fn of(e: &'e Engine) -> Self {
        Self { s: &e.stream, side: &e.prefill_side, visits: &e.visit_events }
    }

    /// Both streams idle (`hipStreamSynchronize` of `s` and `ps`).
    fn synchronize(&self) -> Result<()> {
        self.s.synchronize()?;
        self.side.stream.synchronize()?;
        Ok(())
    }
}

/// The message mixes of core layer `il` for its visit, into the double
/// buffer of its parity, with their inverse RMS on long ubatches (the
/// `launch_msgs` of `Ubatch`): on the side stream after the main stream's
/// work so far (`ev_bank`). The fork ends where the visit waits for them
/// (`ev_msg`); until then the side reads the bank and writes the buffer.
fn launch_msgs<'e>(
    s: &'e Stream,
    side: &'e SideStream,
    m: &Model,
    p: &mut Prefill,
    ub: &Ub,
    il: usize,
) -> LResult<Fork<'e>> {
    let c = &m.config;
    let b = (il - c.core_start as usize) & 1;
    let fork = s.fork(&side.stream, &side.bank, &side.msg[b])?;
    let long = ub.t >= MSG_INV_TOKENS;
    for state in p.bank[..ub.bank_n].iter().chain([&p.bankout]) {
        fork.lend(state.allocation())?;
    }
    fork.hand_over(p.msgs[b].allocation())?;
    if long {
        fork.hand_over(p.minv[b].allocation())?;
    }
    let states: Vec<DeviceSlice<'_, f32>> =
        p.bank[..ub.bank_n].iter().chain([&p.bankout]).map(|x| x.as_slice()).collect();
    let query = m.msgq_all.slice((il - c.core_start as usize) * 4 * EMBD..m.msgq_all.len());
    let [m0, m1] = &mut p.msgs;
    let [i0, i1] = &mut p.minv;
    let (out, inv) = if b == 0 { (m0, i0) } else { (m1, i1) };
    let inv = long.then(|| inv.as_mut_slice());
    launched(
        k::mix_states(
            fork.side(),
            &states,
            states.len() as u32,
            query,
            4,
            EMBD as u32,
            ub.t as u32,
            out.as_mut_slice(),
            c.rms_eps,
            inv,
        ),
        "mix_states",
    )?;
    Ok(fork)
}

/// A dense GEMM over the ubatch's tokens and work items (`GemmDense`).
fn dense(
    s: &Stream,
    w: &Tensor,
    a: DeviceSlice<'_, F16>,
    out: DeviceSliceMut<'_, f32>,
    items: &gufo_hip::DeviceIndices,
    ub: &Ub,
) -> LResult<()> {
    let tile = ub.tile();
    let words = k::sizes::dense_item_words(ub.t, tile as usize);
    launched(
        k::gemm_dense(
            s,
            w.q(),
            w.rows(),
            w.cols(),
            a,
            out,
            items.slice(0..words),
            ub.t as u32,
            tile,
            items.bound() as usize,
        ),
        "gemm_dense",
    )
}

/// A generic GEMM over the ubatch (`G`).
#[allow(clippy::too_many_arguments)]
fn gemm(
    s: &Stream,
    w: &Tensor,
    x: DeviceSlice<'_, f32>,
    ldx: usize,
    out: DeviceSliceMut<'_, f32>,
    ldo: usize,
    t: usize,
    rows: Option<u32>,
) -> LResult<()> {
    let n = rows.unwrap_or(w.rows());
    k::gemm(s, w.q(), n as i32, w.cols() as i32, x, ldx as i32, out, ldo as i32, t as i32)
}

/// The work items of the ubatch's dense GEMMs (`UploadDenseItems`).
fn dense_items(s: &Stream, p: &mut Prefill, ub: &Ub) -> LResult<()> {
    let tile = ub.tile();
    let words = k::sizes::dense_item_words(ub.t, tile as usize);
    k::gemm_dense_items(s, p.items.slice_mut(0..words), ub.t as u32, tile)
}

/// The attention half of a visit: inputs, projections, attention, output
/// projection and its post-convolution (`Layer` A to E).
#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
fn attention(
    s: &Stream,
    side: &SideStream,
    m: &Model,
    p: &mut Prefill,
    ss: &mut Session,
    ub: &mut Ub,
    cap: &mut Captures<'_>,
    ip: usize,
    slot: usize,
    msg: Option<usize>,
) -> LResult<()> {
    let c = &m.config;
    let l: &Layer = &m.layers[ip];
    let swa = !l.global;
    let t = ub.t;
    let eps = c.rms_eps;
    let half = m.ctl_half;
    if let Some(d) = ub.drafted()
        && let Some(f) = feature_index(slot)
    {
        capture_feature(
            s,
            from(&p.cur, d.from * EMBD),
            t - d.from,
            f,
            d.f16,
            p.feat.as_mut(),
            p.feat16.as_mut(),
        )?;
    }

    // A. attention inputs
    let mut inp = [(Src::Cur, EMBD); 3];
    // the mix (or the controllers' apply) already wrote the normalised
    // inputs into `inp`
    let mut normed = false;
    let mut have16 = false;
    if let Some(arq) = &l.attn_res_query {
        let nq = if swa { 1 } else { 3 };
        let mut states: Vec<DeviceSlice<'_, f32>> =
            p.blocks[..ub.nblocks].iter().map(|b| b.as_slice()).collect();
        states.push(p.cur.as_slice());
        if msg.is_none() {
            let [o0, o1, o2] = &mut p.inp;
            let n = |j: usize| -> LResult<Option<DeviceSlice<'_, f32>>> {
                if j < nq { l.input_norm(j)?.f().map(Some) } else { Ok(None) }
            };
            launched(
                k::mix_rows(
                    s,
                    &states,
                    states.len() as u32,
                    arq.f()?,
                    nq as u32,
                    o0.as_mut_slice(),
                    (nq > 1).then(|| o1.as_mut_slice()),
                    (nq > 2).then(|| o2.as_mut_slice()),
                    l.proj.then(|| p.iq16.as_mut_slice()),
                    (l.proj && nq > 1).then(|| p.ik16.as_mut_slice()),
                    (l.proj && nq > 2).then(|| p.iv16.as_mut_slice()),
                    n(0)?,
                    n(1)?,
                    n(2)?,
                    t as u32,
                    eps,
                ),
                "mix_rows",
            )?;
            normed = true;
            have16 = l.proj;
        } else {
            // The controllers that follow read the mixes' inverse RMS
            // instead of re-reading the rows.
            launched(
                k::mix_states(
                    s,
                    &states,
                    states.len() as u32,
                    arq.f()?,
                    nq as u32,
                    EMBD as u32,
                    t as u32,
                    p.mixed.as_mut_slice(),
                    eps,
                    Some(p.xinv.as_mut_slice()),
                ),
                "mix_states",
            )?;
            for (j, x) in inp.iter_mut().enumerate() {
                *x = (Src::Mixed(if swa { 0 } else { j } * EMBD), nq * EMBD);
            }
        }
    }
    if let Some(b) = msg {
        let ctls = l.controllers()?;
        let (x0, ld) = inp[0];
        let x_step = match (inp[0].0, inp[1].0) {
            (Src::Mixed(a), Src::Mixed(b)) => (b - a) as u32,
            _ => 0,
        };
        // The controllers read the mixes (or cur), never a controller output.
        let x = match x0 {
            Src::Mixed(off) => from(&p.mixed, off),
            _ => p.cur.as_slice(),
        };
        let msg_view = p.msgs[b].as_slice();
        let minv = ub.msg_inv.map(|i| p.minv[i].as_slice());
        let xinv = Some(p.xinv.as_slice());
        let (g0, rest) = p.gate64.as_mut_slice().split_at(p.u * 64);
        let (g1, g2) = rest.split_at(p.u * 64);
        let mut g64 = [g0, g1, g2];
        // The input norms run inside the controllers' apply (same values).
        if half && l.proj && t >= FUSED_CTL_NORM_TOKENS {
            let bf = |f: fn(
                &super::model::Controller,
            ) -> &Option<gufo_hip::DeviceTensor<gufo_hip::Bf16>>| {
                ctls[..3]
                    .iter()
                    .map(|c| {
                        f(c).as_ref().map(|t| t.view()).ok_or(LaunchError::InvalidArgument {
                            param: "ctl",
                            reason: "a BF16 copy is missing",
                        })
                    })
                    .collect::<LResult<Vec<_>>>()
            };
            let down = bf(|c| &c.down16)?;
            let gain4 = bf(|c| &c.gain4)?;
            let forget4 = bf(|c| &c.forget4)?;
            let nw =
                (0..3).map(|j| l.input_norm(j).and_then(Tensor::f)).collect::<LResult<Vec<_>>>()?;
            let mut halves = [p.iq16.as_mut_slice(), p.ik16.as_mut_slice(), p.iv16.as_mut_slice()];
            let [o0, o1, o2] = &mut p.inp;
            // Only the sink projection reads an F32 window-layer input (q's).
            launched(
                k::ctl_prefill_norm(
                    s,
                    x,
                    x_step,
                    ld as u32,
                    msg_view,
                    (4 * EMBD) as u32,
                    minv,
                    xinv,
                    &down,
                    &gain4,
                    &forget4,
                    &nw,
                    &mut g64,
                    &mut halves,
                    3,
                    Some(o0.as_mut_slice()),
                    (!swa).then(|| o1.as_mut_slice()),
                    (!swa).then(|| o2.as_mut_slice()),
                    t as u32,
                    eps,
                ),
                "ctl_prefill_norm",
            )?;
            normed = true;
            have16 = true;
        } else {
            let [c0, c1, c2] = &mut p.ctl;
            let mut out = [c0.as_mut_slice(), c1.as_mut_slice(), c2.as_mut_slice()];
            let r = if half {
                let bf = |f: fn(
                    &super::model::Controller,
                )
                    -> &Option<gufo_hip::DeviceTensor<gufo_hip::Bf16>>| {
                    ctls[..3]
                        .iter()
                        .map(|c| {
                            f(c).as_ref().map(|t| t.view()).ok_or(LaunchError::InvalidArgument {
                                param: "ctl",
                                reason: "a BF16 copy is missing",
                            })
                        })
                        .collect::<LResult<Vec<_>>>()
                };
                k::ctl_prefill_bf16(
                    s,
                    x,
                    x_step,
                    ld as u32,
                    msg_view,
                    (4 * EMBD) as u32,
                    minv,
                    xinv,
                    &bf(|c| &c.down16)?,
                    &bf(|c| &c.gain16)?,
                    &bf(|c| &c.forget16)?,
                    &mut g64,
                    &mut out,
                    3,
                    t as u32,
                    eps,
                )
            } else {
                let f32s = |f: fn(&super::model::Controller) -> &Tensor| {
                    ctls[..3].iter().map(|c| f(c).f()).collect::<LResult<Vec<_>>>()
                };
                k::ctl_prefill(
                    s,
                    x,
                    x_step,
                    ld as u32,
                    msg_view,
                    (4 * EMBD) as u32,
                    minv,
                    xinv,
                    &f32s(|c| &c.down)?,
                    &f32s(|c| &c.gain)?,
                    &f32s(|c| &c.forget)?,
                    &mut g64,
                    &mut out,
                    3,
                    t as u32,
                    eps,
                )
            };
            launched(r, "ctl_prefill")?;
        }
        for (j, x) in inp.iter_mut().enumerate() {
            *x = (Src::Ctl(j), EMBD);
        }
    }
    // The F32 inputs of q, k and v: which normalised input each reads.
    let (iq, ik, iv): (usize, usize, usize);
    if normed && msg.is_some() {
        (iq, ik, iv) = (0, 1, 2);
    } else if normed {
        (iq, ik, iv) = if swa { (0, 0, 0) } else { (0, 1, 2) };
    } else if swa {
        let nw = l.input_norm(0)?.f()?;
        if msg.is_some() {
            // Only the sink projection reads an F32 window-layer input (q's).
            for (j, &(x, ld)) in inp.iter().enumerate() {
                let xv = src!(p, x);
                let out = p.inp[j].as_mut_slice();
                let out16 = match j {
                    0 => p.iq16.as_mut_slice(),
                    1 => p.ik16.as_mut_slice(),
                    _ => p.iv16.as_mut_slice(),
                };
                k::rms_norm(
                    s,
                    xv,
                    ld as i32,
                    Some(nw),
                    (!l.proj || j == 0).then_some(out),
                    EMBD as i32,
                    EMBD as i32,
                    t as i32,
                    eps,
                    l.proj.then_some(out16),
                )?;
            }
            have16 = l.proj;
            (iq, ik, iv) = (0, 1, 2);
        } else {
            let (x, ld) = inp[0];
            let xv = src!(p, x);
            k::rms_norm(
                s,
                xv,
                ld as i32,
                Some(nw),
                Some(p.inp[0].as_mut_slice()),
                EMBD as i32,
                EMBD as i32,
                t as i32,
                eps,
                l.proj.then(|| p.iq16.as_mut_slice()),
            )?;
            have16 = l.proj;
            (iq, ik, iv) = (0, 0, 0);
        }
    } else {
        for (j, &(x, ld)) in inp.iter().enumerate() {
            let xv = src!(p, x);
            let out = p.inp[j].as_mut_slice();
            let out16 = match j {
                0 => p.iq16.as_mut_slice(),
                1 => p.ik16.as_mut_slice(),
                _ => p.iv16.as_mut_slice(),
            };
            k::rms_norm(
                s,
                xv,
                ld as i32,
                Some(l.input_norm(j)?.f()?),
                Some(out),
                EMBD as i32,
                EMBD as i32,
                t as i32,
                eps,
                l.proj.then_some(out16),
            )?;
        }
        have16 = l.proj;
        (iq, ik, iv) = (0, 1, 2);
    }

    // B. projections
    let n = t * EMBD;
    if l.proj {
        if !have16 {
            k::cvt_f16(s, p.inp[iq].as_slice(), p.iq16.as_mut_slice(), n)?;
            if ik != iq {
                k::cvt_f16(s, p.inp[ik].as_slice(), p.ik16.as_mut_slice(), n)?;
            }
            if iv != iq && iv != ik {
                k::cvt_f16(s, p.inp[iv].as_slice(), p.iv16.as_mut_slice(), n)?;
            }
        }
        let a_q = p.iq16.as_slice();
        let a_k = if ik != iq { p.ik16.as_slice() } else { p.iq16.as_slice() };
        let a_v = if iv == iq {
            p.iq16.as_slice()
        } else if iv == ik {
            a_k
        } else {
            p.iv16.as_slice()
        };
        // q and gate fill the GPU; k, v, rel and the skinny projections
        // have few blocks each and run beside them on the side stream.
        let fork = s.fork(&side.stream, &side.fork, &side.join)?;
        let read = [&p.iq16, &p.ik16, &p.iv16].map(|x| x.allocation());
        for memory in read.into_iter().chain([p.items.view().values().allocation()]) {
            fork.lend(memory)?;
        }
        for memory in [&p.kb, &p.vb, &p.rb] {
            fork.hand_over(memory.allocation())?;
        }
        if l.tiny_pad() {
            for memory in &p.inp {
                fork.lend(memory.allocation())?;
            }
            for memory in [&p.sb, &p.dynk, &p.dynv] {
                fork.hand_over(memory.allocation())?;
            }
        }
        let ps = fork.side();
        dense(ps, &l.attn_k, a_k, p.kb.as_mut_slice(), &p.items, ub)?;
        dense(ps, &l.attn_v, a_v, p.vb.as_mut_slice(), &p.items, ub)?;
        dense(ps, &l.attn_rel, a_q, p.rb.as_mut_slice(), &p.items, ub)?;
        if l.tiny_pad() {
            skinny(ps, l, &p.inp, &mut p.sb, &mut p.dynk, &mut p.dynv, ub, swa, [iq, ik, iv])?;
        }
        dense(s, &l.attn_q, a_q, p.qb.as_mut_slice(), &p.items, ub)?;
        dense(s, &l.attn_gate, a_q, p.gb.as_mut_slice(), &p.items, ub)?;
        // (`ev_join`: recorded on the side after its launches, waited for
        // here)
        fork.join()?;
    } else {
        gemm(s, &l.attn_q, p.inp[iq].as_slice(), EMBD, p.qb.as_mut_slice(), Q, t, None)?;
        gemm(s, &l.attn_k, p.inp[ik].as_slice(), EMBD, p.kb.as_mut_slice(), KV, t, None)?;
        gemm(s, &l.attn_v, p.inp[iv].as_slice(), EMBD, p.vb.as_mut_slice(), KV, t, None)?;
        gemm(s, &l.attn_rel, p.inp[iq].as_slice(), EMBD, p.rb.as_mut_slice(), REL, t, None)?;
        gemm(s, &l.attn_gate, p.inp[iq].as_slice(), EMBD, p.gb.as_mut_slice(), Q, t, None)?;
    }
    if l.tiny_pad() {
        if !l.proj {
            skinny(s, l, &p.inp, &mut p.sb, &mut p.dynk, &mut p.dynv, ub, swa, [iq, ik, iv])?;
        }
    } else {
        gemm(s, &l.attn_sink_proj, p.inp[iq].as_slice(), EMBD, p.sb.as_mut_slice(), 24, t, None)?;
        if !swa {
            let (kc, vc) = (tap_proj(&l.attn_k_conv_proj)?, tap_proj(&l.attn_v_conv_proj)?);
            gemm(s, kc, p.inp[ik].as_slice(), EMBD, p.dynk.as_mut_slice(), 32, t, None)?;
            gemm(s, vc, p.inp[iv].as_slice(), EMBD, p.dynv.as_mut_slice(), 32, t, None)?;
        }
    }
    let conv_scale = 1.0 / (((if swa { 1 } else { 2 }) * 4 + 1) as f32).sqrt();

    // C/D. clips, K/V write, attention; the K/V short convolutions run
    // inside the cache write and the histories advance after it.
    {
        let cap_rows = ss.table.rows(slot);
        let views = ss.table.slot_mut(slot);
        launched(
            k::attn_prefill(
                s,
                t as u32,
                ub.pos0 as u32,
                cap_rows,
                swa,
                p.kb.as_slice(),
                p.vb.as_slice(),
                views.history.as_const(),
                l.attn_k_conv.f()?,
                l.attn_v_conv.f()?,
                (!swa).then(|| p.dynk.as_slice()),
                (!swa).then(|| p.dynv.as_slice()),
                conv_scale,
                p.qb.as_slice(),
                p.rb.as_slice(),
                l.attn_q_clip.f()?,
                l.attn_rel_clip.f()?,
                views.k,
                views.v,
                p.qn16.as_mut_slice(),
                p.rn.as_mut_slice(),
                l.bt.view(),
                p.sb.as_slice(),
                Some(p.gb.as_slice()),
                Some(p.ob.as_mut_slice()),
                l.oproj.then(|| p.ob16.as_mut_slice()),
                c.qk_clip,
                c.rel_clip,
                eps,
                c.log_scale_floor as f32,
                c.log_scale_alpha,
            ),
            "attn_prefill",
        )?;
    }
    {
        let hist = ss.table.history(slot);
        cap.capture_kv(
            s,
            (p.kb.as_slice(), tail(hist, CONV_OFF_K * 3)),
            (p.vb.as_slice(), tail(hist, CONV_OFF_V * 3)),
            slot,
        )?;
    }
    {
        let mut h = ss.table.slot_mut(slot).history;
        k::conv_state_update(
            s,
            p.kb.as_slice(),
            h.reborrow().range(CONV_OFF_K * 3..HISTORY),
            t as i32,
            KV as i32,
        )?;
        k::conv_state_update(
            s,
            p.vb.as_slice(),
            h.range(CONV_OFF_V * 3..HISTORY),
            t as i32,
            KV as i32,
        )?;
    }
    if l.oproj {
        dense(s, &l.attn_output, p.ob16.as_slice(), p.aop.as_mut_slice(), &p.items, ub)?;
    } else {
        gemm(s, &l.attn_output, p.ob.as_slice(), Q, p.aop.as_mut_slice(), EMBD, t, None)?;
    }
    // E. residual / block bookkeeping
    cap.capture(
        s,
        p.aop.as_slice(),
        tail(ss.table.history(slot), CONV_OFF_ATTN * 3),
        slot,
        CONV_OFF_ATTN,
        EMBD,
        false,
    )?;
    let scale = 1.0 / 5f32.sqrt();
    let hist = from_mut_hist(ss, slot, CONV_OFF_ATTN);
    if !ip.is_multiple_of(c.attn_res_block as usize) {
        k::conv_add(
            s,
            p.aop.as_slice(),
            hist,
            l.attn_post_conv.f()?,
            p.cur.as_mut_slice(),
            t as i32,
            EMBD as i32,
            scale,
        )?;
    } else {
        k::conv(
            s,
            p.aop.as_slice(),
            hist.as_const(),
            l.attn_post_conv.f()?,
            None,
            p.ao.as_mut_slice(),
            t as i32,
            EMBD as i32,
            128,
            scale,
        )?;
        k::conv_state_update(
            s,
            p.aop.as_slice(),
            from_mut_hist(ss, slot, CONV_OFF_ATTN),
            t as i32,
            EMBD as i32,
        )?;
        // The partial sum so far becomes a finished block; the next one
        // starts at the attention output. Nothing before this point writes
        // `cur`, so swapping buffers replaces two copies.
        let i = ub.nblocks;
        if i >= p.blocks.len() {
            return Err(LaunchError::InvalidArgument {
                param: "blocks",
                reason: "too many blocks",
            });
        }
        std::mem::swap(&mut p.cur, &mut p.blocks[i]);
        ub.nblocks += 1;
        std::mem::swap(&mut p.cur, &mut p.ao);
    }
    Ok(())
}

fn from_mut_hist(ss: &mut Session, slot: usize, conv_off: usize) -> DeviceSliceMut<'_, f32> {
    ss.table.slot_mut(slot).history.range(conv_off * 3..HISTORY)
}

fn tap_proj(t: &Option<Tensor>) -> LResult<&Tensor> {
    t.as_ref().ok_or(LaunchError::InvalidArgument {
        param: "conv_proj",
        reason: "a global layer without its tap projections",
    })
}

fn padded(x: &Option<gufo_hip::DeviceTensor<f32>>) -> LResult<DeviceSlice<'_, f32>> {
    x.as_ref()
        .map(|x| x.view())
        .ok_or(LaunchError::InvalidArgument { param: "tiny", reason: "padded copy missing" })
}

/// The sink and (global layers) dynamic-tap projections from the padded
/// F32 copies (`SkinnyProj`).
#[allow(clippy::too_many_arguments)]
fn skinny(
    s: &Stream,
    l: &Layer,
    inp: &[DeviceBuffer<f32>; 3],
    sb: &mut DeviceBuffer<f32>,
    dynk: &mut DeviceBuffer<f32>,
    dynv: &mut DeviceBuffer<f32>,
    ub: &Ub,
    swa: bool,
    [iq, ik, iv]: [usize; 3],
) -> LResult<()> {
    let t = ub.t as i32;
    let pad = padded;
    k::skinny_prefill(
        s,
        inp[iq].as_slice(),
        EMBD as i32,
        pad(&l.sink_f)?,
        24,
        sb.as_mut_slice(),
        24,
        t,
    )?;
    if !swa {
        k::skinny_prefill(
            s,
            inp[ik].as_slice(),
            EMBD as i32,
            pad(&l.kconv_f)?,
            32,
            dynk.as_mut_slice(),
            32,
            t,
        )?;
        k::skinny_prefill(
            s,
            inp[iv].as_slice(),
            EMBD as i32,
            pad(&l.vconv_f)?,
            32,
            dynv.as_mut_slice(),
            32,
            t,
        )?;
    }
    Ok(())
}

/// The expert half of a visit: input mix, controllers, norm, routed
/// experts and their post-convolution (`Layer` F and G, `Moe`). `next`:
/// the core layer whose messages are mixed beside the expert GEMM; the
/// mixes' fork is returned open.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn experts<'e>(
    s: &'e Stream,
    side: &'e SideStream,
    m: &Model,
    p: &mut Prefill,
    ss: &mut Session,
    ub: &mut Ub,
    cap: &mut Captures<'_>,
    ip: usize,
    slot: usize,
    msg: Option<usize>,
    next: Option<usize>,
) -> LResult<Option<Fork<'e>>> {
    let mut mixes = None;
    let c = &m.config;
    let l: &Layer = &m.layers[ip];
    let t = ub.t;
    let eps = c.rms_eps;
    let half = m.ctl_half;

    // F. MoE input
    let mut hin_ctl = false;
    let mut h_done = false;
    {
        let mut states: Vec<DeviceSlice<'_, f32>> =
            p.blocks[..ub.nblocks].iter().map(|b| b.as_slice()).collect();
        states.push(p.cur.as_slice());
        if msg.is_none() {
            launched(
                k::mix_rows(
                    s,
                    &states,
                    states.len() as u32,
                    l.ffn_res_query.f()?,
                    1,
                    p.h.as_mut_slice(),
                    None,
                    None,
                    l.moe.is_some().then(|| p.h16.as_mut_slice()),
                    None,
                    None,
                    Some(l.ffn_norm.f()?),
                    None,
                    None,
                    t as u32,
                    eps,
                ),
                "mix_rows",
            )?;
            h_done = true;
        } else {
            launched(
                k::mix_states(
                    s,
                    &states,
                    states.len() as u32,
                    l.ffn_res_query.f()?,
                    1,
                    EMBD as u32,
                    t as u32,
                    p.mixf.as_mut_slice(),
                    eps,
                    Some(p.xinv.as_mut_slice()),
                ),
                "mix_states",
            )?;
        }
    }
    if let Some(b) = msg {
        let ctl = &l.controllers()?[3];
        let msg_view = from(&p.msgs[b], 3 * EMBD);
        let minv = ub.msg_inv.map(|i| from(&p.minv[i], 3 * t));
        let xinv = Some(p.xinv.as_slice());
        let missing =
            || LaunchError::InvalidArgument { param: "ctl", reason: "a BF16 copy is missing" };
        let mut g64 = [p.gate64.slice_mut(0..p.u * 64)];
        if half && l.moe.is_some() && t >= FUSED_CTL_NORM_TOKENS {
            let down = [ctl.down16.as_ref().ok_or_else(missing)?.view()];
            let gain4 = [ctl.gain4.as_ref().ok_or_else(missing)?.view()];
            let forget4 = [ctl.forget4.as_ref().ok_or_else(missing)?.view()];
            let mut halves = [p.h16.as_mut_slice()];
            launched(
                k::ctl_prefill_norm(
                    s,
                    p.mixf.as_slice(),
                    0,
                    EMBD as u32,
                    msg_view,
                    (4 * EMBD) as u32,
                    minv,
                    xinv,
                    &down,
                    &gain4,
                    &forget4,
                    &[l.ffn_norm.f()?],
                    &mut g64,
                    &mut halves,
                    1,
                    Some(p.h.as_mut_slice()),
                    None,
                    None,
                    t as u32,
                    eps,
                ),
                "ctl_prefill_norm",
            )?;
            h_done = true;
        } else {
            let mut out = [p.ctl[0].as_mut_slice()];
            let r = if half {
                k::ctl_prefill_bf16(
                    s,
                    p.mixf.as_slice(),
                    0,
                    EMBD as u32,
                    msg_view,
                    (4 * EMBD) as u32,
                    minv,
                    xinv,
                    &[ctl.down16.as_ref().ok_or_else(missing)?.view()],
                    &[ctl.gain16.as_ref().ok_or_else(missing)?.view()],
                    &[ctl.forget16.as_ref().ok_or_else(missing)?.view()],
                    &mut g64,
                    &mut out,
                    1,
                    t as u32,
                    eps,
                )
            } else {
                k::ctl_prefill(
                    s,
                    p.mixf.as_slice(),
                    0,
                    EMBD as u32,
                    msg_view,
                    (4 * EMBD) as u32,
                    minv,
                    xinv,
                    &[ctl.down.f()?],
                    &[ctl.gain.f()?],
                    &[ctl.forget.f()?],
                    &mut g64,
                    &mut out,
                    1,
                    t as u32,
                    eps,
                )
            };
            launched(r, "ctl_prefill")?;
        }
        hin_ctl = true;
    }
    if !h_done {
        let hin = if hin_ctl { p.ctl[0].as_slice() } else { p.mixf.as_slice() };
        k::rms_norm(
            s,
            hin,
            EMBD as i32,
            Some(l.ffn_norm.f()?),
            Some(p.h.as_mut_slice()),
            EMBD as i32,
            EMBD as i32,
            t as i32,
            eps,
            l.moe.is_some().then(|| p.h16.as_mut_slice()),
        )?;
    }

    // G. MoE
    let rscale = c.expert_weights_scale;
    let (beta, lb) = (c.situ_beta, c.situ_linear_beta);
    if half {
        let w = l.ffn_gate_inp16.as_ref().ok_or(LaunchError::InvalidArgument {
            param: "router",
            reason: "a BF16 copy is missing",
        })?;
        launched(
            k::router_prefill_bf16(s, w.view(), p.h.as_slice(), p.rlog.as_mut_slice(), t as u32),
            "router_prefill",
        )?;
    } else {
        launched(
            k::router_prefill(
                s,
                l.ffn_gate_inp.f()?,
                p.h.as_slice(),
                p.rlog.as_mut_slice(),
                t as u32,
            ),
            "router_prefill",
        )?;
    }
    let pairs = t * 8;
    k::topk_prefill(
        s,
        p.rlog.as_slice(),
        l.exp_probs_b.f()?,
        p.ids.slice_mut(0..pairs),
        p.wts.as_mut_slice(),
        t as i32,
        rscale,
    )?;
    let gscale = l.ffn_gate_up_scale.as_ref().map(Tensor::f).transpose()?;
    let dscale = l.ffn_down_scale.as_ref().map(Tensor::f).transpose()?;
    let scale = 1.0 / 5f32.sqrt();
    if l.moe.is_some() {
        let tile = if t >= 512 { 128 } else { 32 };
        let words = k::sizes::route_words(pairs, tile as usize);
        let route_bound = p.route.bound() as usize;
        launched(
            k::moe_route(
                s,
                p.ids.slice(0..pairs),
                p.wts.as_slice(),
                p.route.slice_mut(0..words),
                p.posw.as_mut_slice(),
                pairs as u32,
                tile,
                EXPERTS,
            ),
            "moe_route",
        )?;
        // h's F16 copy is in h16; the next layer's messages are mixed beside
        // the gate/up GEMM on the side stream.
        if let Some(il) = next {
            mixes = Some(launch_msgs(s, side, m, p, ub, il)?);
        }
        launched(
            k::moe_gu_prefill(
                s,
                l.ffn_gate_up_exps.q(),
                gscale,
                p.h16.as_slice(),
                p.act16.as_mut_slice(),
                p.ids.slice(0..pairs),
                p.route.slice(0..words),
                pairs as u32,
                tile,
                beta,
                lb,
                EXPERTS,
                route_bound,
            ),
            "moe_gu_prefill",
        )?;
        // per-(token, slot) outputs go to `ye`, then are summed in slot
        // order (no F32 atomics: two identical prefills give identical bits)
        launched(
            k::moe_down_prefill(
                s,
                l.ffn_down_exps.q(),
                dscale,
                p.act16.as_slice(),
                p.ye.as_mut_slice(),
                p.ids.slice(0..pairs),
                p.route.slice(0..words),
                p.posw.as_slice(),
                pairs as u32,
                tile,
                EXPERTS,
                route_bound,
            ),
            "moe_down_prefill",
        )?;
        cap.capture(
            s,
            p.ye.as_slice(),
            tail(ss.table.history(slot), CONV_OFF_FFN * 3),
            slot,
            CONV_OFF_FFN,
            EMBD,
            true,
        )?;
        k::moe_tail(
            s,
            p.ye.as_slice(),
            from_mut_hist(ss, slot, CONV_OFF_FFN),
            l.ffn_post_conv.f()?,
            p.cur.as_mut_slice(),
            t as i32,
            EMBD as i32,
            scale,
        )?;
    } else {
        // The generic expert kernels. As in the C++, this path does not mix
        // the next layer's messages (`side` runs only beside the fast
        // kernels): the next visit waits for the last mix of its parity.
        let route = match p.generic_route.take() {
            Some(r) if r.0 == pairs => r,
            _ => (
                pairs,
                indices(s, 129, pairs as u32 + 1).map_err(to_launch)?,
                indices(s, pairs, pairs as u32).map_err(to_launch)?,
            ),
        };
        let (_, mut off, mut sorted) = route;
        let ff = FF as i32;
        let result = (|| -> LResult<()> {
            k::route_build(
                s,
                p.ids.slice(0..pairs),
                pairs as i32,
                EXPERTS as i32,
                off.slice_mut(0..129),
                sorted.slice_mut(0..pairs),
            )?;
            k::moe_gemm(
                s,
                l.ffn_gate_up_exps.q(),
                2 * ff,
                EMBD as i32,
                EXPERTS as i32,
                gscale,
                p.h.as_slice(),
                EMBD as i32,
                8,
                sorted.slice(0..pairs),
                off.slice(0..129),
                p.gu.as_mut_slice(),
                2 * ff,
                pairs as i32,
            )?;
            k::situ(s, p.gu.as_slice(), p.act.as_mut_slice(), ff, pairs as i32, beta, lb)?;
            // gather_div 1: the reference's 0 (no gather) reads the same rows
            k::moe_gemm(
                s,
                l.ffn_down_exps.q(),
                EMBD as i32,
                ff,
                EXPERTS as i32,
                dscale,
                p.act.as_slice(),
                ff,
                1,
                sorted.slice(0..pairs),
                off.slice(0..129),
                p.ye.as_mut_slice(),
                EMBD as i32,
                pairs as i32,
            )?;
            k::moe_combine(
                s,
                p.ye.as_slice(),
                p.wts.as_slice(),
                p.moe.as_mut_slice(),
                EMBD as i32,
                t as i32,
                8,
            )?;
            Ok(())
        })();
        p.generic_route = Some((pairs, off, sorted));
        result?;
        cap.capture(
            s,
            p.moe.as_slice(),
            tail(ss.table.history(slot), CONV_OFF_FFN * 3),
            slot,
            CONV_OFF_FFN,
            EMBD,
            false,
        )?;
        let hist = from_mut_hist(ss, slot, CONV_OFF_FFN);
        k::conv(
            s,
            p.moe.as_slice(),
            hist.as_const(),
            l.ffn_post_conv.f()?,
            None,
            p.ao.as_mut_slice(),
            t as i32,
            EMBD as i32,
            128,
            scale,
        )?;
        k::conv_state_update(
            s,
            p.moe.as_slice(),
            from_mut_hist(ss, slot, CONV_OFF_FFN),
            t as i32,
            EMBD as i32,
        )?;
        k::add_in_place(s, p.ao.as_slice(), p.cur.as_mut_slice(), (t * EMBD) as i32)?;
    }
    Ok(mixes)
}

fn to_launch(e: Error) -> LaunchError {
    let _ = e;
    LaunchError::InvalidArgument {
        param: "generic_route",
        reason: "cannot allocate the expert routing",
    }
}

/// A cancellation point (`CancelPoint`). Kernels run far behind their
/// launches: the launches stay one point ahead of the device, so a
/// cancellation stops the pass within about two points.
fn cancel_point(st: Streams<'_>, run: &mut Run, cancelled: Cancelled<'_>) -> Result<()> {
    let Some(cancelled) = cancelled else {
        return Ok(());
    };
    run.checks += 1;
    st.s.record(&st.visits[run.checks & 1])?;
    if run.checks >= 2 {
        st.visits[(run.checks - 1) & 1].synchronize()?;
    }
    if cancelled() {
        // No queued work of this pass may outlive it: the next forward
        // reuses the scratch (both streams).
        st.synchronize()?;
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// Called after every visit unit (`MaybeYield`): a cancellation point, and
/// whether the pass stops here, at a group boundary.
fn yield_point(st: Streams<'_>, run: &mut Run, cancelled: Cancelled<'_>) -> Result<bool> {
    run.done += 1;
    cancel_point(st, run, cancelled)?;
    let g = run.groups;
    if g < 2 || run.done >= run.total || run.k >= g {
        return Ok(false);
    }
    if run.done < (run.k * run.total).div_ceil(g) {
        return Ok(false);
    }
    while run.k < g && (run.k * run.total).div_ceil(g) <= run.done {
        run.k += 1;
    }
    Ok(true)
}

/// The live rows of a paused ubatch (`Spill`): its activations between two
/// visits (`spill_buf`) and its drafter features (`p_feat_spill`), in the
/// engine's spill areas when no other paused pass holds them, else in areas
/// of the pass's own.
pub(crate) struct Spilled {
    live: Vec<DeviceBuffer<f32>>,
    feat: Option<DeviceBuffer<f32>>,
    feat16: Option<DeviceBuffer<F16>>,
}

fn missing_features() -> Error {
    Error::Failed("inkling2: the drafter's features are missing".into())
}

/// Copies the live activations of the ubatch's rows, and its drafter
/// features, to a spill area (`Spill`): another session's prefill
/// overwrites the scratch while the pass is paused.
fn spill(s: &Stream, p: &mut Prefill, ub: &Ub) -> Result<Spilled> {
    let mut live = match p.spill.take() {
        Some(area) => area,
        None => Prefill::spill_area(s, p.u)?,
    };
    let rows = ub.t * EMBD;
    for (src, saved) in p.live_mut().into_iter().zip(live.iter_mut()) {
        s.copy(src.slice(0..rows), saved.slice_mut(0..rows))?;
    }
    let mut out = Spilled { live, feat: None, feat16: None };
    if let Some(d) = ub.drafted() {
        let n = (ub.t - d.from) * FEATURE_FLOATS;
        if d.f16 {
            let area = p.feat16_spill.take();
            out.feat16 = Some(spill_features(s, p.feat16.as_ref(), area, p.u, n)?);
        } else {
            let area = p.feat_spill.take();
            out.feat = Some(spill_features(s, p.feat.as_ref(), area, p.u, n)?);
        }
    }
    Ok(out)
}

/// The first `n` values of the features into `area` (made at the first
/// spill).
fn spill_features<T: DeviceCopy>(
    s: &Stream,
    live: Option<&DeviceBuffer<T>>,
    area: Option<DeviceBuffer<T>>,
    u: usize,
    n: usize,
) -> Result<DeviceBuffer<T>> {
    let live = live.ok_or_else(missing_features)?;
    let mut area = match area {
        Some(area) => area,
        None => super::scratch::alloc(s, u * FEATURE_FLOATS)?,
    };
    s.copy(live.slice(0..n), area.slice_mut(0..n))?;
    Ok(area)
}

/// Copies a paused ubatch's rows back (`Unspill`); its spill areas go back
/// to the engine where the engine's own are taken.
fn unspill(s: &Stream, p: &mut Prefill, ub: &Ub, area: Spilled) -> Result<()> {
    let rows = ub.t * EMBD;
    for (dst, saved) in p.live_mut().into_iter().zip(area.live.iter()) {
        s.copy(saved.slice(0..rows), dst.slice_mut(0..rows))?;
    }
    if let Some(d) = ub.drafted() {
        let n = (ub.t - d.from) * FEATURE_FLOATS;
        if d.f16 {
            let (Some(saved), Some(live)) = (area.feat16.as_ref(), p.feat16.as_mut()) else {
                return Err(missing_features());
            };
            s.copy(saved.slice(0..n), live.slice_mut(0..n))?;
        } else {
            let (Some(saved), Some(live)) = (area.feat.as_ref(), p.feat.as_mut()) else {
                return Err(missing_features());
            };
            s.copy(saved.slice(0..n), live.slice_mut(0..n))?;
        }
    }
    return_spill(p, area);
    Ok(())
}

/// Gives spill areas to the engine where its own are taken; the areas of a
/// pass paused inside another's pause go.
fn return_spill(p: &mut Prefill, area: Spilled) {
    let Spilled { live, feat, feat16 } = area;
    if p.spill.is_none() {
        p.spill = Some(live);
    }
    if p.feat_spill.is_none() {
        p.feat_spill = feat;
    }
    if p.feat16_spill.is_none() {
        p.feat16_spill = feat16;
    }
}

fn tap(s: &Stream, p: &Prefill, tap: &mut Option<Tap>, visit: usize, what: &str) -> Result<()> {
    let Some(tap) = tap.as_mut() else {
        return Ok(());
    };
    let mut row = vec![0f32; EMBD];
    s.synchronize()?;
    s.download(p.cur.slice(0..EMBD), &mut row)?;
    tap(visit, what, &row);
    Ok(())
}

/// One visit (`Layer`), with the cancellation point between its halves on
/// long ubatches. `next`: the core layer whose messages the visit mixes
/// beside its experts; their fork comes back open.
#[allow(clippy::too_many_arguments)]
fn layer<'e>(
    st: Streams<'e>,
    m: &Model,
    p: &mut Prefill,
    ss: &mut Session,
    ub: &mut Ub,
    run: &mut Run,
    cancelled: Cancelled<'_>,
    cap: &mut Captures<'_>,
    ip: usize,
    slot: usize,
    msg: Option<usize>,
    next: Option<usize>,
) -> Result<Option<Fork<'e>>> {
    attention(st.s, st.side, m, p, ss, ub, cap, ip, slot, msg)?;
    if ub.t > MID_VISIT_CANCEL_TOKENS {
        cancel_point(st, run, cancelled)?;
    }
    Ok(experts(st.s, st.side, m, p, ss, ub, cap, ip, slot, msg, next)?)
}

/// The running ubatch of a pass, between two of its visits (`Ubatch`'s
/// locals and the ubatch's part of `Forward`).
struct UbRun {
    ub: Ub,
    /// The ubatch's first token in the pass (`first_idx`), and whether it
    /// ends the pass.
    first: usize,
    last: bool,
    u_end: usize,
    cps: Vec<UbatchCp>,
    n_interior: usize,
    /// The interior checkpoints' device state: the engine's (`shared`,
    /// `cp_conv` and `cp_draft_f`), or (a pass inside another's pause, which
    /// holds them) the ubatch's own.
    store: Option<DeviceBuffer<f32>>,
    shared: bool,
    draft_store: Option<DeviceBuffer<f32>>,
    draft_shared: bool,
    /// The next visit, and the prelude's block count.
    next: usize,
    prelude_n: usize,
    /// While paused: the live rows, and the core layer whose messages the
    /// resume mixes again (another session may have used the buffers).
    spilled: Option<Spilled>,
    relaunch: Option<usize>,
}

/// A prefill pass between two of its layer groups (`Forward` inside its
/// `YieldRun`'s yield): everything it carries from one group to the next
/// that another session's work could reach is its own, in the session.
pub(crate) struct PausedPass {
    tokens: Vec<i32>,
    checkpoints: Vec<usize>,
    /// The interior checkpoints' storage stays with the caller
    /// ([`Engine::forward_through`]).
    keep: bool,
    run: Run,
    start_pos: usize,
    /// Tokens of the finished ubatches, and the next checkpoint.
    done: usize,
    next_cp: usize,
    ub: Option<UbRun>,
    kept: Option<CheckpointStorage>,
}

/// Checks a pass's input rows against its `n` tokens.
fn check_rows(rows: &[InputRows<'_>], n: usize) -> Result<()> {
    for r in rows {
        if r.first + r.count > n || r.rows.len() < r.count * EMBD {
            return Err(Error::Failed("inkling2: input rows outside the batch".into()));
        }
    }
    Ok(())
}

/// Starts a prefill of `tokens` split into `groups` layer groups
/// (`Engine::Forward` with its `PrefillYield`).
pub(crate) fn begin(
    e: &mut Engine,
    s: &mut Session,
    tokens: &[i32],
    groups: usize,
    checkpoints: &[usize],
    keep: bool,
    call: PassCall<'_>,
) -> Result<ForwardProgress> {
    if s.paused.is_some() {
        return Err(Error::Failed("inkling2: the session's prefill pass is paused".into()));
    }
    if s.pos + tokens.len() > e.max_context as usize {
        return Err(Error::Failed("inkling2: context exhausted".into()));
    }
    for &t in tokens {
        if t < 0 || t as u32 >= e.model.config.n_vocab_text {
            return Err(Error::Failed("inkling2: token id out of range".into()));
        }
    }
    if !checkpoints.is_empty() {
        if (call.on_checkpoint.is_none() && !keep) || checkpoints.len() > MAX_PASS_CHECKPOINTS {
            return Err(Error::Failed("inkling2: invalid in-pass checkpoints".into()));
        }
        for (i, &cp) in checkpoints.iter().enumerate() {
            if (i > 0 && cp <= checkpoints[i - 1])
                || !e.can_capture_in_pass(s.pos, tokens.len(), cp)
            {
                return Err(Error::Failed("inkling2: unsupported in-pass boundary".into()));
            }
        }
    }
    check_rows(call.rows, tokens.len())?;
    let ubatches = tokens.len().div_ceil(e.ubatch as usize);
    let pass = PausedPass {
        tokens: tokens.to_vec(),
        checkpoints: checkpoints.to_vec(),
        keep,
        run: Run { groups, total: ubatches * 48, done: 0, k: 1, checks: 0 },
        start_pos: s.pos,
        done: 0,
        next_cp: 0,
        ub: None,
        kept: None,
    };
    drive(e, s, Box::new(pass), call)
}

/// Runs the next layer groups of the session's paused pass.
pub(crate) fn resume(
    e: &mut Engine,
    s: &mut Session,
    call: PassCall<'_>,
) -> Result<ForwardProgress> {
    let Some(pass) = s.paused.take() else {
        return Err(Error::Failed("inkling2: the session has no paused prefill pass".into()));
    };
    if let Err(error) = check_rows(call.rows, pass.tokens.len()) {
        s.paused = Some(pass);
        return Err(error);
    }
    drive(e, s, pass, call)
}

/// Runs `pass` to its next stop: paused, it goes back into the session; a
/// failed or cancelled pass gives the engine's storage back (the session's
/// state is partly written: the caller resets or restores it).
fn drive(
    e: &mut Engine,
    s: &mut Session,
    mut pass: Box<PausedPass>,
    mut call: PassCall<'_>,
) -> Result<ForwardProgress> {
    match advance(e, s, &mut pass, &mut call) {
        Ok(true) => {
            s.paused = Some(pass);
            Ok(ForwardProgress::Paused)
        }
        Ok(false) => {
            let kept = pass.kept.take();
            if let Err(error) = e.stream.synchronize() {
                release(e, *pass);
                return Err(error.into());
            }
            Ok(ForwardProgress::Done(kept))
        }
        Err(error) => {
            release(e, *pass);
            Err(error)
        }
    }
}

/// Gives a pass's storage back to the engine where the engine's own is
/// taken: the checkpoint storage, the spill areas and kept checkpoints.
pub(crate) fn release(e: &mut Engine, pass: PausedPass) {
    if let Some(u) = pass.ub {
        give_back(&mut e.prefill, u.store, u.shared, u.draft_store, u.draft_shared);
        if let Some(area) = u.spilled {
            return_spill(&mut e.prefill, area);
        }
    }
    if let Some(kept) = pass.kept {
        e.return_checkpoint_storage(kept);
    }
}

/// The engine's checkpoint storage back after a ubatch that held it.
fn give_back(
    p: &mut Prefill,
    store: Option<DeviceBuffer<f32>>,
    shared: bool,
    draft_store: Option<DeviceBuffer<f32>>,
    draft_shared: bool,
) {
    if shared && p.cp_conv.is_none() {
        p.cp_conv = store;
    }
    if draft_shared && p.cp_draft_f.is_none() {
        p.cp_draft_f = draft_store;
    }
}

/// Runs the pass from where it stands (`Forward`'s loop): true when it
/// stopped at a group boundary, false at its end.
fn advance(
    e: &mut Engine,
    s: &mut Session,
    pass: &mut PausedPass,
    call: &mut PassCall<'_>,
) -> Result<bool> {
    loop {
        if pass.ub.is_none() {
            if pass.done >= pass.tokens.len() {
                return Ok(false);
            }
            start_ubatch(e, s, pass)?;
            let Some(u) = pass.ub.as_mut() else {
                return Err(Error::Failed("inkling2: the pass lost its ubatch".into()));
            };
            let (first, t) = (u.first, u.ub.t);
            s.before_write(s.pos, s.pos + t)?;
            embed(e, &mut u.ub, &pass.tokens[first..first + t], first, call.rows)?;
        }
        let Some(u) = pass.ub.as_mut() else {
            return Err(Error::Failed("inkling2: the pass lost its ubatch".into()));
        };
        if visits(e, s, u, &mut pass.run, call.cancelled)? {
            return Ok(true);
        }
        let Some(mut u) = pass.ub.take() else {
            return Err(Error::Failed("inkling2: the pass lost its ubatch".into()));
        };
        let ended = end_ubatch(e, s, &mut u, call);
        let published = ended.and_then(|()| publish(e, &u, call));
        // A caller that reads the interior checkpoints after the pass takes
        // their storage (an Inkling runner step stops at each boundary).
        if published.is_ok()
            && pass.keep
            && u.n_interior > 0
            && let Some(conv) = u.store.take()
        {
            let mut contexts = vec![None; u.n_interior];
            for cp in &u.cps {
                if let Some(i) = cp.slot {
                    contexts[i] = cp.draft;
                }
            }
            pass.kept =
                Some(CheckpointStorage { conv, draft_f: u.draft_store.take(), draft: contexts });
        }
        give_back(&mut e.prefill, u.store, u.shared, u.draft_store, u.draft_shared);
        published?;
        pass.done += u.ub.t;
        if pass.done < pass.tokens.len()
            && yield_point(Streams::of(e), &mut pass.run, call.cancelled)?
        {
            // between ubatches: nothing of the pass is live in the scratch
            Streams::of(e).synchronize()?;
            return Ok(true);
        }
    }
}

/// The next ubatch of the pass (`Forward`'s loop head): its checkpoints, the
/// drafter's rows and the checkpoints' storage, into `pass.ub`.
fn start_ubatch(e: &mut Engine, s: &Session, pass: &mut PausedPass) -> Result<()> {
    let tokens = pass.tokens.len();
    let checkpoints = &pass.checkpoints;
    let n = (e.ubatch as usize).min(tokens - pass.done);
    let u_start = s.pos;
    let u_end = u_start + n;
    // checkpoints at or after u_start
    let cp_from = pass.next_cp;
    let mut cps = Vec::new();
    let mut n_interior = 0;
    while pass.next_cp < checkpoints.len() && checkpoints[pass.next_cp] <= u_end {
        let pos = checkpoints[pass.next_cp];
        let slot = (pos < u_end).then(|| {
            n_interior += 1;
            n_interior - 1
        });
        cps.push(UbatchCp {
            index: pass.next_cp,
            position: pos,
            local_t: pos - u_start,
            slot,
            logits: Vec::new(),
            draft: None,
        });
        pass.next_cp += 1;
    }
    // The drafter's rows of this ubatch, and the drafter context at each
    // checkpoint (from the session's context before the ubatch).
    let draft = match (&e.drafter, s.draft.as_ref()) {
        (Some(d), Some(st)) => {
            let window = d.dflash2().then(|| d.window_rows());
            let ranges = draft_ranges(
                window,
                u_start,
                u_end,
                &checkpoints[cp_from..],
                pass.start_pos + tokens,
            );
            for cp in &mut cps {
                cp.draft = Some(DraftContext {
                    first: draft_first(&ranges, u_start, st.first, st.valid, cp.local_t - 1),
                    valid: cp.position,
                    f_pos: Some(cp.position - 1),
                });
            }
            Some(UbDraft { from: ranges.first().map_or(n, |r| r.0), ranges, f16: d.dflash2() })
        }
        (Some(_), None) => {
            return Err(Error::Failed("inkling2: a session without the drafter's context".into()));
        }
        (None, _) => None,
    };
    let has_draft = draft.is_some();
    let mut u = UbRun {
        ub: Ub { t: n, pos0: u_start, nblocks: 0, bank_n: 0, msg_inv: None, draft },
        first: pass.done,
        last: pass.done + n == tokens,
        u_end,
        cps,
        n_interior,
        store: None,
        shared: false,
        draft_store: None,
        draft_shared: false,
        next: 0,
        prelude_n: 0,
        spilled: None,
        relaunch: None,
    };
    if n_interior > 0 {
        // The interior checkpoints' device state: the engine's, or (a pass
        // inside another's pause) a buffer of this ubatch's own.
        match e.prefill.cp_conv.take() {
            Some(b) => (u.store, u.shared) = (Some(b), true),
            None => u.store = Some(super::scratch::alloc(&e.stream, n_interior * CP_CONV_FLOATS)?),
        }
        // With a drafter, their Markov vectors likewise (`cp_draft_f`).
        if has_draft {
            match e.prefill.cp_draft_f.take() {
                Some(b) => (u.draft_store, u.draft_shared) = (Some(b), true),
                None => match super::scratch::alloc(&e.stream, n_interior * EMBD) {
                    Ok(b) => u.draft_store = Some(b),
                    Err(error) => {
                        give_back(&mut e.prefill, u.store, u.shared, None, false);
                        return Err(error);
                    }
                },
            }
        }
    }
    pass.ub = Some(u);
    Ok(())
}

/// The ubatch's normed embeddings, image rows in place, and its dense GEMM
/// work items (the head of `Ubatch`).
fn embed(
    e: &mut Engine,
    ub: &mut Ub,
    tok: &[i32],
    first_idx: usize,
    rows: &[InputRows<'_>],
) -> Result<()> {
    let t = ub.t;
    let eps = e.model.config.rms_eps;
    let host: Vec<u32> = tok.iter().map(|&x| x as u32).collect();
    e.stream.upload_indices(&host, &mut e.prefill.tok)?;
    let (s, m, p) = (&e.stream, &e.model, &mut e.prefill);
    let vocab = p.tok.bound() as usize;
    k::embed_rows(
        s,
        m.token_embd.q(),
        EMBD as i32,
        p.tok.slice(0..t),
        t as i32,
        p.cur.as_mut_slice(),
        EMBD as i32,
        vocab,
    )?;
    k::rms_norm_in_place(
        s,
        EMBD as i32,
        Some(m.token_embd_norm.f()?),
        p.cur.as_mut_slice(),
        EMBD as i32,
        EMBD as i32,
        t as i32,
        eps,
        None,
    )?;
    // image rows replace the (normed) embeddings
    for r in rows {
        let lo = r.first.max(first_idx);
        let hi = (r.first + r.count).min(first_idx + t);
        if lo >= hi {
            continue;
        }
        s.copy(
            r.rows.range((lo - r.first) * EMBD..(hi - r.first) * EMBD),
            p.cur.slice_mut((lo - first_idx) * EMBD..(hi - first_idx) * EMBD),
        )?;
    }
    dense_items(s, p, ub)?;
    Ok(())
}

/// Where visit `v` of a ubatch stands: its physical layer, slot, the core
/// pass it belongs to (none: prelude or postlude) and, in a later core pass,
/// its message buffer and the layer whose messages it mixes beside its
/// experts.
struct VisitAt {
    ip: usize,
    slot: usize,
    pass: Option<usize>,
    msg: Option<usize>,
    side: Option<usize>,
}

fn visit_at(c: &crate::config::Inkling2Config, v: usize) -> VisitAt {
    let (cs, ce, n_phys) = (c.core_start as usize, c.core_end as usize, c.n_phys as usize);
    let core_len = c.core_len() as usize;
    let core_end = cs + c.n_passes as usize * core_len;
    if v < cs {
        return VisitAt { ip: v, slot: v, pass: None, msg: None, side: None };
    }
    if v >= core_end {
        let ip = ce + (v - core_end);
        return VisitAt { ip, slot: ip, pass: None, msg: None, side: None };
    }
    let pass = (v - cs) / core_len;
    let ip = cs + (v - cs) % core_len;
    if pass == 0 {
        return VisitAt { ip, slot: ip, pass: Some(0), msg: None, side: None };
    }
    let more = ip + 1 < ce;
    VisitAt {
        ip,
        slot: n_phys + (pass - 1) * core_len + (ip - cs),
        pass: Some(pass),
        msg: Some((ip - cs) & 1),
        side: more.then_some(ip + 1),
    }
}

/// The ubatch's visits from where it stands (the visit loops of `Ubatch`):
/// true when the pass stopped at a group boundary after a visit, its live
/// rows spilled and the device idle. A resume copies them back, makes the
/// dense work items again and mixes the next core layer's messages again
/// (`MaybeYield` returning true and its caller).
fn visits(
    e: &mut Engine,
    ss: &mut Session,
    u: &mut UbRun,
    run: &mut Run,
    cancelled: Cancelled<'_>,
) -> Result<bool> {
    let st = Streams { s: &e.stream, side: &e.prefill_side, visits: &e.visit_events };
    let (s, m, p, taps) = (st.s, &e.model, &mut e.prefill, &mut e.tap);
    let c = &m.config;
    let t = u.ub.t;
    // The open fork of the next core layer's message mixes (`launch_msgs`),
    // until its visit waits for them (`ev_msg`).
    let mut mixes: Option<(usize, Fork<'_>)> = None;
    if let Some(area) = u.spilled.take() {
        unspill(s, p, &u.ub, area)?;
        // The dense-GEMM work items are per ubatch and shared: another
        // session's forward replaced them.
        dense_items(s, p, &u.ub)?;
        // A yield lets other sessions reuse the message buffers.
        if let Some(il) = u.relaunch.take() {
            mixes = Some((il, launch_msgs(s, st.side, m, p, &u.ub, il)?));
        }
    }
    let interior: Vec<(usize, usize)> =
        u.cps.iter().filter_map(|cp| cp.slot.map(|i| (cp.local_t, i * CP_CONV_FLOATS))).collect();
    let mut cap = Captures { store: u.store.as_mut(), cps: interior };
    let (cs, ce, n_phys) = (c.core_start as usize, c.core_end as usize, c.n_phys as usize);
    let core_len = c.core_len() as usize;
    let core_end = cs + c.n_passes as usize * core_len;
    let n_visits = core_end + (n_phys - ce);
    while u.next < n_visits {
        let v = u.next;
        if v == cs {
            k::copy(s, p.cur.as_slice(), p.prelude.as_mut_slice(), (t * EMBD) as i32)?;
            u.prelude_n = u.ub.nblocks;
        }
        let at = visit_at(c, v);
        if let Some(pass) = at.pass
            && at.ip == cs
        {
            u.ub.bank_n = 0;
            if pass > 0 {
                // The previous pass's core blocks and end state become the
                // message bank (buffer swaps).
                for i in u.prelude_n + 1..u.ub.nblocks {
                    std::mem::swap(&mut p.blocks[i], &mut p.bank[u.ub.bank_n]);
                    u.ub.bank_n += 1;
                }
                std::mem::swap(&mut p.cur, &mut p.bankout);
                k::copy(s, p.prelude.as_slice(), p.cur.as_mut_slice(), (t * EMBD) as i32)?;
                u.ub.nblocks = u.prelude_n;
                // A layer's messages depend only on the bank: the next
                // layer's are mixed on the side stream while this layer runs
                // (two buffers).
                mixes = Some((cs, launch_msgs(s, st.side, m, p, &u.ub, cs)?));
            }
        }
        let next = if let Some(b) = at.msg {
            // The visit's messages (`hipStreamWaitEvent(s, ev_msg[b])`).
            match mixes.take() {
                Some((il, fork)) if il == at.ip => fork.join()?,
                Some(_) => {
                    return Err(Error::Failed("inkling2: message mixes of another layer".into()));
                }
                // Not mixed beside the generic experts: the last mix of the
                // parity, as in the C++.
                None => s.wait_event(&st.side.msg[b])?,
            }
            u.ub.msg_inv = (t >= MSG_INV_TOKENS).then_some(b);
            let next = layer(
                st,
                m,
                p,
                ss,
                &mut u.ub,
                run,
                cancelled,
                &mut cap,
                at.ip,
                at.slot,
                Some(b),
                at.side,
            );
            u.ub.msg_inv = None;
            next?
        } else {
            layer(st, m, p, ss, &mut u.ub, run, cancelled, &mut cap, at.ip, at.slot, None, None)?
        };
        if let (Some(il), Some(fork)) = (at.side, next) {
            mixes = Some((il, fork));
        }
        tap(s, p, taps, v, "l_out")?;
        u.next = v + 1;
        // (the last visit is followed by the head)
        let postlude = at.pass.is_none() && v >= cs;
        if (!postlude || u.next < 48) && yield_point(st, run, cancelled)? {
            u.relaunch = at.side.filter(|_| at.pass.is_some_and(|p| p > 0));
            u.spilled = Some(spill(s, p, &u.ub)?);
            // Nothing queued may run into the other sessions' work: both
            // streams drain, then the open mixes' fork ends without work
            // (the resume mixes them again).
            st.synchronize()?;
            if let Some((_, fork)) = mixes.take() {
                fork.join()?;
            }
            return Ok(true);
        }
    }
    Ok(false)
}

/// The end of a ubatch (`Ubatch` after its visits): the position advances,
/// and the output rows the drafter, the sink, the checkpoints or the pass's
/// end need: the attention-residual mix, norm, the drafter's features and
/// injection, and the LM head.
#[allow(clippy::too_many_lines)]
fn end_ubatch(
    e: &mut Engine,
    ss: &mut Session,
    u: &mut UbRun,
    call: &mut PassCall<'_>,
) -> Result<()> {
    let c = e.model.config.clone();
    let eps = c.rms_eps;
    let (ub, cps, first_idx, last) = (&u.ub, &mut u.cps, u.first, u.last);
    let t = ub.t;
    let sink = &mut call.sink;
    ss.pos += t;
    let has_interior = cps.iter().any(|cp| cp.local_t < t);
    let has_at_end = cps.iter().any(|cp| cp.local_t >= t);
    let inject = ub.drafted().is_some();
    if !last && sink.is_none() && !inject && cps.is_empty() {
        return Ok(());
    }
    // output: attention-residual mix, norm, LM head, soft cap; hn holds
    // rows [out_from, T)
    let need_all = sink.is_some() || has_interior;
    let draft_from = ub.drafted().map_or(t, |d| d.from);
    let out_from = if need_all {
        0
    } else if inject {
        draft_from
    } else {
        t - 1
    };
    let out_n = t - out_from;
    let v = c.n_vocab_text as usize;
    {
        let (s, m, p) = (&e.stream, &e.model, &mut e.prefill);
        let off = out_from * EMBD;
        let mut states: Vec<DeviceSlice<'_, f32>> =
            p.blocks[..ub.nblocks].iter().map(|b| from(b, off)).collect();
        states.push(from(&p.cur, off));
        launched(
            k::mix_states(
                s,
                &states,
                states.len() as u32,
                m.output_res_query.f()?,
                1,
                EMBD as u32,
                out_n as u32,
                p.mixf.as_mut_slice(),
                eps,
                None,
            ),
            "mix_states",
        )?;
        k::rms_norm(
            s,
            p.mixf.as_slice(),
            EMBD as i32,
            Some(m.output_norm.f()?),
            Some(p.hn.as_mut_slice()),
            EMBD as i32,
            EMBD as i32,
            out_n as i32,
            eps,
            None,
        )?;
    }
    if let Some(d) = ub.drafted() {
        {
            let (s, p) = (&e.stream, &mut e.prefill);
            capture_feature(
                s,
                from(&p.hn, (d.from - out_from) * EMBD),
                t - d.from,
                3,
                d.f16,
                p.feat.as_mut(),
                p.feat16.as_mut(),
            )?;
        }
        inject_ubatch(e, ss, ub, d, cps, has_interior, u.draft_store.as_mut())?;
        if !last && sink.is_none() && cps.is_empty() {
            return Ok(());
        }
    }
    // The LM head of `n` rows of `hn` (or of the packed rows in `mixf`).
    let chunk = |e: &mut Engine, packed: bool, row: usize, n: usize| -> Result<Vec<f32>> {
        let (s, m, p) = (&e.stream, &e.model, &e.prefill);
        let x = if packed { from(&p.mixf, row * EMBD) } else { from(&p.hn, row * EMBD) };
        gemm(s, &m.output, x, EMBD, e.logits.as_mut_slice(), v, n, Some(v as u32))?;
        launched(k::softcap(s, e.logits.as_mut_slice(), n * v, c.logit_softcap), "softcap")?;
        let mut host = vec![0f32; n * v];
        s.download(e.logits.slice(0..n * v), &mut host)?;
        Ok(host)
    };
    if let Some(sink) = sink.as_mut() {
        for a in (0..t).step_by(LOGIT_CHUNK) {
            let n = LOGIT_CHUNK.min(t - a);
            let host = chunk(e, false, a, n)?;
            sink(first_idx + a, n, &host);
            for cp in cps.iter_mut() {
                let r = cp.local_t - 1;
                if cp.local_t < t && r >= a && r < a + n {
                    cp.logits = host[(r - a) * v..(r - a + 1) * v].to_vec();
                }
            }
            if (last || has_at_end) && a + n == t {
                ss.host_logits = host[host.len() - v..].to_vec();
            }
            ss.logits_stale = false;
        }
    } else if has_interior {
        // Pack every interior checkpoint's final hidden row (and the ubatch
        // end row when needed) so the LM head weights are read once.
        let mut n_out = 0;
        let mut interior = Vec::new();
        {
            let (s, p) = (&e.stream, &mut e.prefill);
            for (i, cp) in cps.iter().enumerate() {
                if cp.local_t < t {
                    let r = cp.local_t - 1;
                    s.copy(
                        p.hn.slice(r * EMBD..(r + 1) * EMBD),
                        p.mixf.slice_mut(n_out * EMBD..(n_out + 1) * EMBD),
                    )?;
                    interior.push(i);
                    n_out += 1;
                }
            }
            if last || has_at_end {
                s.copy(
                    p.hn.slice((t - 1) * EMBD..t * EMBD),
                    p.mixf.slice_mut(n_out * EMBD..(n_out + 1) * EMBD),
                )?;
                n_out += 1;
            }
        }
        let host = chunk(e, true, 0, n_out)?;
        for (j, &i) in interior.iter().enumerate() {
            cps[i].logits = host[j * v..(j + 1) * v].to_vec();
        }
        if last || has_at_end {
            ss.host_logits = host[host.len() - v..].to_vec();
            ss.logits_stale = false;
        }
    } else {
        ss.host_logits = chunk(e, false, t - 1 - out_from, 1)?;
        ss.logits_stale = false;
    }
    Ok(())
}

/// Hands the ubatch's checkpoints to the call's consumer once the device
/// finished them (`Forward` after `Ubatch`); with the storage kept for the
/// caller, a call without a consumer publishes none.
fn publish(e: &mut Engine, u: &UbRun, call: &mut PassCall<'_>) -> Result<()> {
    if u.cps.is_empty() {
        return Ok(());
    }
    e.stream.synchronize()?;
    let Some(consumer) = call.on_checkpoint.as_mut() else {
        return Ok(());
    };
    for cp in &u.cps {
        let conv = match (cp.slot, u.store.as_ref()) {
            (Some(i), Some(b)) => Some(b.slice(i * CP_CONV_FLOATS..(i + 1) * CP_CONV_FLOATS)),
            _ => None,
        };
        let draft_f = match (cp.slot, u.draft_store.as_ref()) {
            (Some(i), Some(b)) => Some(b.slice(i * EMBD..(i + 1) * EMBD)),
            _ => None,
        };
        let public = PrefillCheckpoint {
            position: cp.position,
            valid_end: u.u_end,
            slot: cp.slot,
            conv,
            logits: &cp.logits,
            draft_f,
            draft_first: cp.draft.map_or(0, |d| d.first),
            draft_valid: cp.draft.map_or(0, |d| d.valid),
            draft_f_pos: cp.draft.and_then(|d| d.f_pos),
        };
        consumer(cp.index, &public)?;
    }
    Ok(())
}

/// Injects the ubatch's drafter rows into the session's drafter context
/// (the end of `Ubatch`): DFlash2's ranges through the F16 dense path
/// (`InjectPrefill16`), else every row from `draft_from` on (`Inject`), with
/// each interior checkpoint's Markov vector captured into its slot of
/// `draft_store`.
fn inject_ubatch(
    e: &mut Engine,
    ss: &mut Session,
    ub: &Ub,
    d: &UbDraft,
    cps: &[UbatchCp],
    has_interior: bool,
    draft_store: Option<&mut DeviceBuffer<f32>>,
) -> Result<()> {
    let Engine { stream, model, prefill, drafter, .. } = e;
    let (Some(dsp), Some(st)) = (drafter.as_mut(), ss.draft.as_mut()) else {
        return Err(Error::Failed("inkling2: a session without the drafter's context".into()));
    };
    let target = draft_target(model)?;
    let missing = || Error::Failed("inkling2: the drafter's features are missing".into());
    if d.f16 {
        let feats = prefill.feat16.as_ref().ok_or_else(missing)?;
        for &(a, b) in &d.ranges {
            dsp.inject_prefill16(
                stream,
                &target,
                st,
                feats.slice((a - d.from) * FEATURE_FLOATS..(b - d.from) * FEATURE_FLOATS),
                ub.pos0 + a,
                b - a,
            )?;
        }
        return Ok(());
    }
    let mut captures = Vec::new();
    if has_interior && draft_store.is_some() {
        for cp in cps {
            // row local_t - 1 at or after draft_from
            if let Some(slot) = cp.slot
                && cp.local_t > d.from
            {
                captures.push(InjectCapture { row: cp.local_t - 1 - d.from, slot });
            }
        }
    }
    let feats = prefill.feat.as_ref().ok_or_else(missing)?;
    let n = ub.t - d.from;
    dsp.inject(
        stream,
        &target,
        st,
        feats.slice(0..n * FEATURE_FLOATS),
        ub.pos0 + d.from,
        n,
        &captures,
        draft_store.map(|b| b.as_mut_slice()),
    )
}

/// The ubatch rows `[u_start, u_end)` of a pass the drafter takes
/// (`Engine::Forward`): DFlash2 reads only the rows within its window before
/// a checkpoint at or after the ubatch's start or the end of the pass at
/// `pass_end`, so the ubatch injects those ranges (merged, ascending; after
/// a skipped row the context restarts, and every window it is read through
/// is whole: the same drafts); other drafters take every row.
fn draft_ranges(
    dflash2_window: Option<usize>,
    u_start: usize,
    u_end: usize,
    checkpoints: &[usize],
    pass_end: usize,
) -> Vec<(usize, usize)> {
    let Some(win) = dflash2_window else {
        return vec![(0, u_end - u_start)];
    };
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut need = |end: usize| {
        if end <= u_start {
            return;
        }
        let a = u_start.max(end.saturating_sub(win)) - u_start;
        let b = u_end.min(end) - u_start;
        if a < b {
            ranges.push((a, b));
        }
    };
    for &c in checkpoints {
        need(c);
    }
    need(pass_end);
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for r in ranges {
        match merged.last_mut() {
            Some(last) if r.0 <= last.1 => last.1 = last.1.max(r.1),
            _ => merged.push(r),
        }
    }
    merged
}

/// The drafter context's first position at the end of the range holding
/// ubatch row `r` (`draft_first`): each range after a skipped row restarts
/// it; the first range continues the session's context `[first, valid)`
/// when that reaches the ubatch's start.
fn draft_first(
    ranges: &[(usize, usize)],
    u_start: usize,
    first: usize,
    valid: usize,
    r: usize,
) -> usize {
    for &(a, b) in ranges {
        if r < a || r >= b {
            continue;
        }
        if a > 0 || u_start > valid || u_start < first {
            return u_start + a;
        }
        return first;
    }
    u_start // not reached: a checkpoint's window is injected
}
