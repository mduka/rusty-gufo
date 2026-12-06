//! The engine's device scratch (`Engine::Impl`'s activations, `Init`,
//! `InitDecode`): the prefill ubatch's buffers, `[U][...]`, and the decode
//! step's, `[kMaxB][...]` (a step of `nb` rows uses the first `nb`).

use gufo_hip::{DeviceBuffer, DeviceCopy, DeviceIndices, F16, IndexSpec, PinnedBuffer, Stream};
use gufo_inkling2_kernels::sizes;

use super::{
    CONV_CHANNELS, EMBD, Error, FEATURE_FLOATS, KV, MAX_B, MAX_PASS_CHECKPOINTS, MAX_SPLIT, Q, REL,
    Result, S_CTL, S_IN, S_PROJ,
};

const FF: usize = sizes::FF;
const EXPERTS: u32 = sizes::EXPERTS;

pub(crate) fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    stream.alloc_persistent::<T>(len.max(1)).map_err(|e| {
        Error::Failed(format!(
            "inkling2: cannot allocate scratch ({} bytes of device memory): {e}",
            len * size_of::<T>()
        ))
    })
}

fn zeroed<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    let mut b = alloc::<T>(stream, len)?;
    stream.fill_bytes(b.as_mut_slice(), 0)?;
    Ok(b)
}

/// Signed (`int32`) indices below `bound`, zeroed.
pub(crate) fn indices(stream: &Stream, len: usize, bound: u32) -> Result<DeviceIndices> {
    let buffer = alloc::<u32>(stream, len)?;
    Ok(stream.zeroed_indices_with(buffer, IndexSpec::below(bound).signed())?)
}

fn pinned<T: DeviceCopy>(len: usize) -> Result<PinnedBuffer<T>> {
    PinnedBuffer::zeroed(len)
        .map_err(|e| Error::Failed(format!("inkling2: cannot allocate pinned memory: {e}")))
}

fn bufs<T: DeviceCopy, const N: usize>(
    stream: &Stream,
    len: usize,
) -> Result<[DeviceBuffer<T>; N]> {
    let v = (0..N).map(|_| alloc::<T>(stream, len)).collect::<Result<Vec<_>>>()?;
    v.try_into().map_err(|_| Error::Failed("inkling2: scratch".into()))
}

/// Floats of one visit's convolution histories in a checkpoint's capture
/// (`kCpConvFloats`, per checkpoint all 48 visits).
pub(crate) const CP_CONV_FLOATS: usize = sizes::VISITS * CONV_CHANNELS * 3;

/// The prefill ubatch's buffers (`[U][dim]` F32 unless noted). `cur`,
/// `prelude`, `bankout`, `blocks`, `bank` and `ao` trade places by buffer
/// swaps, as the C++ pointers do; spills and restores follow the swaps.
pub(crate) struct Prefill {
    pub u: usize,
    pub cur: DeviceBuffer<f32>,
    pub prelude: DeviceBuffer<f32>,
    pub bankout: DeviceBuffer<f32>,
    pub blocks: [DeviceBuffer<f32>; 6],
    pub bank: [DeviceBuffer<f32>; 4],
    /// F16 copies of the finished blocks, the bank and the bank's end state
    /// (`blocks16`, `bank16`, `bankout16`): the mixes read them instead.
    /// Swapped together with their F32 buffers; a resume makes them again.
    pub blocks16: [DeviceBuffer<F16>; 6],
    pub bank16: [DeviceBuffer<F16>; 4],
    pub bankout16: DeviceBuffer<F16>,
    pub ao: DeviceBuffer<f32>,
    /// `[U][3][2304]`
    pub mixed: DeviceBuffer<f32>,
    pub ctl: [DeviceBuffer<f32>; 3],
    /// The normalised attention inputs (`in`).
    pub inp: [DeviceBuffer<f32>; 3],
    /// The message mixes of a core visit, `[U][4][2304]`, double-buffered
    /// (`msgs`, `msgs_next`).
    pub msgs: [DeviceBuffer<f32>; 2],
    /// Their inverse RMS, `[4][U]`.
    pub minv: [DeviceBuffer<f32>; 2],
    /// `[3][U]`
    pub xinv: DeviceBuffer<f32>,
    /// `[3][U][64]`
    pub gate64: DeviceBuffer<f32>,
    pub qb: DeviceBuffer<f32>,
    pub kb: DeviceBuffer<f32>,
    pub vb: DeviceBuffer<f32>,
    pub rb: DeviceBuffer<f32>,
    pub gb: DeviceBuffer<f32>,
    pub sb: DeviceBuffer<f32>,
    pub ob: DeviceBuffer<f32>,
    pub aop: DeviceBuffer<f32>,
    pub h: DeviceBuffer<f32>,
    pub hn: DeviceBuffer<f32>,
    pub mixf: DeviceBuffer<f32>,
    pub rlog: DeviceBuffer<f32>,
    pub wts: DeviceBuffer<f32>,
    pub dynk: DeviceBuffer<f32>,
    pub dynv: DeviceBuffer<f32>,
    /// Per-(token, slot) expert outputs, `[U][8][2304]`: F16 rows without
    /// the routing weight from the fast kernels (in the first half), F32
    /// from the generic ones.
    pub ye: DeviceBuffer<f32>,
    pub ids: DeviceIndices,
    pub tok: DeviceIndices,
    /// The generic expert kernels' routing of the running ubatch's `p`
    /// pairs (`off_d`, `sorted_d`): their contracts bound the offsets by
    /// `p + 1` and the sorted pairs by `p` exactly, so they are made per pair
    /// count.
    pub generic_route: Option<(usize, DeviceIndices, DeviceIndices)>,
    // F16 activations and the fast prefill's scratch.
    pub iq16: DeviceBuffer<F16>,
    pub ik16: DeviceBuffer<F16>,
    pub iv16: DeviceBuffer<F16>,
    pub ob16: DeviceBuffer<F16>,
    pub h16: DeviceBuffer<F16>,
    pub act16: DeviceBuffer<F16>,
    pub qn16: DeviceBuffer<F16>,
    pub rn: DeviceBuffer<f32>,
    /// MoeRoute's index arrays (`mws`) and weights by sorted pair.
    pub route: DeviceIndices,
    pub posw: DeviceBuffer<f32>,
    /// The dense GEMMs' work items of the running ubatch.
    pub items: DeviceIndices,
    /// The generic expert kernels' gate/up and activation rows and their
    /// sum.
    pub gu: DeviceBuffer<f32>,
    pub act: DeviceBuffer<f32>,
    pub moe: DeviceBuffer<f32>,
    /// The convolution histories of up to [`MAX_PASS_CHECKPOINTS`] interior
    /// checkpoints (`cp_conv`), and whether a running prefill holds them.
    pub cp_conv: Option<DeviceBuffer<f32>>,
    /// The live activations around a yield (`spill_buf`), from the first one.
    pub spill: Option<Vec<DeviceBuffer<f32>>>,
    /// The drafter's features of the ubatch's rows from `draft_from` on,
    /// F16 `[U][4][2304]` (`p_feat16`, the dense injection GEMMs' input);
    /// made when the drafter attaches.
    pub feat16: Option<DeviceBuffer<F16>>,
    /// The features around a yield (`p_feat_spill`), from the first one.
    pub feat16_spill: Option<DeviceBuffer<F16>>,
    /// The (unused) Markov vectors of up to [`MAX_PASS_CHECKPOINTS`]
    /// interior checkpoints, `[slot][2304]` (`cp_draft_f`; with a drafter).
    pub cp_draft_f: Option<DeviceBuffer<f32>>,
}

impl Prefill {
    pub fn new(stream: &Stream, u: usize, vocab: u32, generic_moe: bool) -> Result<Self> {
        let e = EMBD;
        let pairs = u * 8;
        let generic_pairs = if generic_moe { pairs } else { 8 };
        Ok(Self {
            u,
            cur: alloc(stream, u * e)?,
            prelude: alloc(stream, u * e)?,
            bankout: alloc(stream, u * e)?,
            blocks: bufs(stream, u * e)?,
            bank: bufs(stream, u * e)?,
            blocks16: bufs(stream, u * e)?,
            bank16: bufs(stream, u * e)?,
            bankout16: alloc(stream, u * e)?,
            ao: alloc(stream, u * e)?,
            mixed: alloc(stream, u * 3 * e)?,
            ctl: bufs(stream, u * e)?,
            inp: bufs(stream, u * e)?,
            msgs: bufs(stream, u * 4 * e)?,
            minv: bufs(stream, u * 4)?,
            xinv: alloc(stream, u * 3)?,
            gate64: alloc(stream, u * 64 * 3)?,
            qb: alloc(stream, u * Q)?,
            kb: alloc(stream, u * KV)?,
            vb: alloc(stream, u * KV)?,
            rb: alloc(stream, u * REL)?,
            gb: alloc(stream, u * Q)?,
            sb: alloc(stream, u * 24)?,
            ob: alloc(stream, u * Q)?,
            aop: alloc(stream, u * e)?,
            h: alloc(stream, u * e)?,
            hn: alloc(stream, u * e)?,
            mixf: alloc(stream, u * e)?,
            rlog: alloc(stream, u * 128)?,
            wts: alloc(stream, u * 8)?,
            dynk: alloc(stream, u * 32)?,
            dynv: alloc(stream, u * 32)?,
            ye: alloc(stream, u * 8 * e)?,
            ids: indices(stream, pairs, EXPERTS)?,
            tok: indices(stream, u, vocab)?,
            generic_route: None,
            iq16: alloc(stream, u * e)?,
            ik16: alloc(stream, u * e)?,
            iv16: alloc(stream, u * e)?,
            ob16: alloc(stream, u * Q)?,
            h16: alloc(stream, u * e)?,
            act16: alloc(stream, pairs * FF)?,
            qn16: alloc(stream, u * Q)?,
            rn: alloc(stream, u * REL)?,
            route: indices(stream, sizes::route_words(pairs, 32), pairs as u32 + 129)?,
            posw: alloc(stream, pairs)?,
            items: indices(stream, sizes::dense_item_words(u, 64), u as u32 + 1)?,
            gu: alloc(stream, generic_pairs * 2 * FF)?,
            act: alloc(stream, generic_pairs * FF)?,
            moe: alloc(stream, if generic_moe { u } else { 1 } * e)?,
            cp_conv: Some(alloc(stream, MAX_PASS_CHECKPOINTS * CP_CONV_FLOATS)?),
            spill: None,
            feat16: None,
            feat16_spill: None,
            cp_draft_f: None,
        })
    }

    /// The spill area, made at the first yield (`EnsureSpill`).
    pub fn ensure_spill(&mut self, stream: &Stream) -> Result<()> {
        if self.spill.is_none() {
            self.spill = Some(Self::spill_area(stream, self.u)?);
        }
        Ok(())
    }

    /// A spill area for the 13 live buffers of a ubatch of up to `u` tokens
    /// (`spill_buf`).
    pub fn spill_area(stream: &Stream, u: usize) -> Result<Vec<DeviceBuffer<f32>>> {
        (0..13).map(|_| alloc(stream, u * EMBD)).collect()
    }

    /// The 13 buffers live between two visits of a ubatch (`LiveBufs`).
    pub fn live_mut(&mut self) -> [&mut DeviceBuffer<f32>; 13] {
        let [b0, b1, b2, b3, b4, b5] = &mut self.blocks;
        let [k0, k1, k2, k3] = &mut self.bank;
        [
            &mut self.cur,
            &mut self.prelude,
            &mut self.bankout,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            k0,
            k1,
            k2,
            k3,
        ]
    }
}

/// The decode step's buffers (`d_*`, `[kMaxB][...]`).
pub(crate) struct Decode {
    pub cur: DeviceBuffer<f32>,
    pub prelude: DeviceBuffer<f32>,
    pub bankout: DeviceBuffer<f32>,
    /// `[B][core layer][4][2304]` (token stride `kSCtl * CoreLen`).
    pub msgs: DeviceBuffer<f32>,
    pub mixed: DeviceBuffer<f32>,
    pub ctl: DeviceBuffer<f32>,
    pub inp: DeviceBuffer<f32>,
    pub g64: DeviceBuffer<f32>,
    pub proj: DeviceBuffer<f32>,
    pub sink: DeviceBuffer<f32>,
    pub dyn_taps: DeviceBuffer<f32>,
    pub ob: DeviceBuffer<f32>,
    pub ao: DeviceBuffer<f32>,
    pub h: DeviceBuffer<f32>,
    pub mixf: DeviceBuffer<f32>,
    pub hn: DeviceBuffer<f32>,
    pub moe: DeviceBuffer<f32>,
    pub rlog: DeviceBuffer<f32>,
    pub wts8: DeviceBuffer<f32>,
    pub act8: DeviceBuffer<f32>,
    pub ws_o: DeviceBuffer<f32>,
    pub ws_m: DeviceBuffer<f32>,
    pub ws_l: DeviceBuffer<f32>,
    /// The step's finished blocks, taken in order (`NewBlock`).
    pub blk: Vec<DeviceBuffer<f32>>,
    pub moe_part: DeviceBuffer<f32>,
    pub ids8: DeviceIndices,
    pub qa: DeviceBuffer<u8>,
    pub qs: DeviceBuffer<f32>,
    /// MoeRouteGroup's table (`d_groups`) and the grouped kernels' quantized
    /// inputs.
    pub groups: DeviceIndices,
    pub qx: DeviceBuffer<u8>,
    /// The step's tokens and positions (`d_step`'s first two planes; the
    /// third, each row's index in its session, is the slot batch's).
    pub tokens: DeviceIndices,
    pub positions: DeviceIndices,
    pub tokens_host: PinnedBuffer<u32>,
    pub positions_host: PinnedBuffer<u32>,
    /// `[48][kVerifyRows][6656]` convolution inputs of a verification.
    pub vcap: DeviceBuffer<f32>,
    pub amax_ws: DeviceBuffer<f32>,
    pub amax: DeviceBuffer<i32>,
    pub amax_host: PinnedBuffer<i32>,
    /// A step's logits on the host (`h_rows`, pinned `[B][vocab]`).
    pub rows_host: PinnedBuffer<f32>,
    pub ls_temp: DeviceBuffer<f32>,
    pub ls_minp: DeviceBuffer<f32>,
    pub ls_u: DeviceBuffer<u64>,
    pub ls_ws: DeviceBuffer<u64>,
    pub ls_out: DeviceBuffer<i32>,
    pub ls_temp_host: PinnedBuffer<f32>,
    pub ls_minp_host: PinnedBuffer<f32>,
    pub ls_u_host: PinnedBuffer<u64>,
    pub ls_out_host: PinnedBuffer<i32>,
    /// Zeroed once: the router's, the fused controller apply's and the
    /// fused expert kernel's counters.
    pub counter: DeviceBuffer<u32>,
    pub ccnt: DeviceBuffer<u32>,
    pub moe_cnt: DeviceBuffer<u32>,
    /// The generic expert kernels of one row (`off_d`, `sorted_d`, `gu`,
    /// `act`, `ye` of eight pairs).
    pub g_off: DeviceIndices,
    pub g_sorted: DeviceIndices,
    pub g_gu: DeviceBuffer<f32>,
    pub g_act: DeviceBuffer<f32>,
    pub g_ye: DeviceBuffer<f32>,
    /// The drafter's features of the step's rows, `[kMaxB][4][2304]`
    /// (`d_feat`; written while a drafter is attached).
    pub feat: DeviceBuffer<f32>,
}

impl Decode {
    pub fn new(stream: &Stream, core_len: usize, vocab: u32, embd_rows: u32) -> Result<Self> {
        let b = MAX_B;
        let e = EMBD;
        let chunk = super::CHUNK;
        Ok(Self {
            cur: alloc(stream, b * e)?,
            prelude: alloc(stream, b * e)?,
            bankout: alloc(stream, b * e)?,
            msgs: alloc(stream, b * S_CTL * core_len.max(1))?,
            mixed: alloc(stream, b * S_IN)?,
            ctl: alloc(stream, b * S_CTL)?,
            inp: alloc(stream, b * S_IN)?,
            g64: alloc(stream, b * 4 * 64)?,
            proj: alloc(stream, b * S_PROJ)?,
            sink: alloc(stream, b * 24)?,
            dyn_taps: alloc(stream, b * 64)?,
            ob: alloc(stream, b * Q)?,
            ao: alloc(stream, b * e)?,
            h: alloc(stream, b * e)?,
            mixf: alloc(stream, b * e)?,
            hn: alloc(stream, b * e)?,
            moe: alloc(stream, b * e)?,
            rlog: alloc(stream, b * 128)?,
            wts8: alloc(stream, b * 8)?,
            act8: alloc(stream, b * 8 * FF)?,
            ws_o: alloc(stream, chunk * MAX_SPLIT * 8 * 12 * 128)?,
            ws_m: alloc(stream, chunk * MAX_SPLIT * 8 * 12)?,
            ws_l: alloc(stream, chunk * MAX_SPLIT * 8 * 12)?,
            blk: (0..16).map(|_| alloc(stream, b * e)).collect::<Result<Vec<_>>>()?,
            moe_part: alloc(stream, b * 8 * e)?,
            ids8: indices(stream, b * 8, EXPERTS)?,
            qa: alloc(stream, b * 3 * sizes::QA_BYTES_2304)?,
            qs: alloc(stream, b * 3 * sizes::QS_FLOATS_2304)?,
            groups: indices(stream, sizes::group_words(b * 8), (b * 8) as u32 + 129)?,
            qx: alloc(stream, b * 8 * sizes::MOE_QUANT_BYTES_2304)?,
            tokens: indices(stream, b, embd_rows)?,
            positions: indices(stream, b, sizes::MAX_POSITION)?,
            tokens_host: pinned(b)?,
            positions_host: pinned(b)?,
            vcap: alloc(stream, sizes::VISITS * CONV_CHANNELS * sizes::VERIFY_ROWS)?,
            amax_ws: alloc(stream, b * 128)?,
            amax: alloc(stream, b)?,
            amax_host: pinned(b)?,
            rows_host: pinned(b * vocab as usize)?,
            ls_temp: alloc(stream, b)?,
            ls_minp: alloc(stream, b)?,
            ls_u: alloc(stream, b)?,
            ls_ws: alloc(stream, b * 129)?,
            ls_out: alloc(stream, b)?,
            ls_temp_host: pinned(b)?,
            ls_minp_host: pinned(b)?,
            ls_u_host: pinned(b)?,
            ls_out_host: pinned(b)?,
            counter: zeroed(stream, b)?,
            ccnt: zeroed(stream, b * 4)?,
            moe_cnt: zeroed(stream, 2 * b * 8)?,
            g_off: indices(stream, 129, 9)?,
            g_sorted: indices(stream, 8, 8)?,
            g_gu: alloc(stream, 8 * 2 * FF)?,
            g_act: alloc(stream, 8 * FF)?,
            g_ye: alloc(stream, 8 * e)?,
            feat: alloc(stream, b * FEATURE_FLOATS)?,
        })
    }
}
