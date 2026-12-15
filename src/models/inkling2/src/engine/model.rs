//! The device model the engine reads (`Engine::Impl::Init`, `InitDecode`):
//! every bound tensor resolved to its device bytes once, the BF16 copies of
//! the router and loop controllers (and the controllers' k-interleaved
//! copies) when they lose nothing, the F16 relative-bias tables, the padded
//! F32 copies of the sink and dynamic-tap projections, the message queries of
//! the core layers packed for one launch, and which layers the fast kernels
//! take (`LayerFast`).

use gufo_hip::{Bf16, DeviceSlice, DeviceTensor, F16, GgmlType, LaunchError, QuantSlice, Stream};
use gufo_inkling2_kernels as k;

use crate::config::Inkling2Config;
use crate::device_weights::DeviceWeights;
use crate::weights::{Inkling2Weights, LoopController, STREAMS, TensorRef};

use super::{EMBD, Error, Result};

/// A bound tensor on the device: its file bytes, type and shape.
#[derive(Clone)]
pub(crate) struct Tensor {
    pub bytes: DeviceTensor<u8>,
    pub ty: GgmlType,
    /// ggml order: `ne[0]` is the contiguous (input) dimension.
    pub ne: [u64; 3],
}

impl Tensor {
    /// The weights in their format, for the quant-checked launchers.
    pub fn q(&self) -> QuantSlice<'_> {
        QuantSlice::new(self.bytes.view(), self.ty)
    }

    /// The values of an F32 tensor (checked at load: [`Model::load`]
    /// refuses an F32 tensor that is not whole aligned values).
    pub fn f(&self) -> std::result::Result<DeviceSlice<'_, f32>, LaunchError> {
        self.bytes.view().cast::<f32>().ok_or(LaunchError::InvalidArgument {
            param: "weights",
            reason: "an F32 tensor is not whole aligned values",
        })
    }

    /// Output rows (`ne[1]`).
    pub fn rows(&self) -> u32 {
        self.ne[1] as u32
    }

    /// Input columns (`ne[0]`).
    pub fn cols(&self) -> u32 {
        self.ne[0] as u32
    }
}

/// The fast-kernel format of a layer's experts (`fs::kFmtQ8`,
/// `fs::kFmtNvfp4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeFormat {
    Q8,
    Nvfp4,
}

/// One loop controller (`LoopController`) with its decode copies: the
/// BF16 copies of down, gain and forget, and gain and forget k-interleaved
/// (`MakeHalf`, `MakeK4`), present exactly when [`Model::ctl_half`].
pub(crate) struct Controller {
    pub down: Tensor,
    pub gain: Tensor,
    pub forget: Tensor,
    pub down16: Option<DeviceTensor<Bf16>>,
    pub gain16: Option<DeviceTensor<Bf16>>,
    pub forget16: Option<DeviceTensor<Bf16>>,
    pub gain4: Option<DeviceTensor<Bf16>>,
    pub forget4: Option<DeviceTensor<Bf16>>,
}

/// One physical layer (`LayerWeights` resolved, with `LayerFast`).
pub(crate) struct Layer {
    pub global: bool,
    pub attn_norm: Option<Tensor>,
    pub attn_q_inp_norm: Option<Tensor>,
    pub attn_k_inp_norm: Option<Tensor>,
    pub attn_v_inp_norm: Option<Tensor>,
    pub attn_q: Tensor,
    pub attn_k: Tensor,
    pub attn_v: Tensor,
    pub attn_gate: Tensor,
    pub attn_output: Tensor,
    pub attn_rel: Tensor,
    pub attn_sink_proj: Tensor,
    pub attn_q_clip: Tensor,
    pub attn_rel_clip: Tensor,
    pub attn_k_conv: Tensor,
    pub attn_v_conv: Tensor,
    pub attn_k_conv_proj: Option<Tensor>,
    pub attn_v_conv_proj: Option<Tensor>,
    pub attn_post_conv: Tensor,
    pub ffn_post_conv: Tensor,
    pub attn_res_query: Option<Tensor>,
    pub ffn_res_query: Tensor,
    pub ffn_norm: Tensor,
    pub ffn_gate_inp: Tensor,
    /// The router's BF16 copy (with [`Model::ctl_half`]).
    pub ffn_gate_inp16: Option<DeviceTensor<Bf16>>,
    pub exp_probs_b: Tensor,
    pub ffn_gate_up_exps: Tensor,
    pub ffn_down_exps: Tensor,
    pub ffn_gate_up_scale: Option<Tensor>,
    pub ffn_down_scale: Option<Tensor>,
    /// Per stream (q, k, v, ffn) on core layers.
    pub loop_ctl: Option<[Controller; STREAMS]>,
    // LayerFast
    /// q, gate, rel, k and v are Q8_0 with K = 2304.
    pub proj: bool,
    /// attn_output is Q8_0, K = 3072.
    pub oproj: bool,
    /// The sink and dynamic-tap projections are F32, F16, BF16 or Q8_0 (the
    /// decode kernels read Q8_0 ones from their F32 copies).
    pub tiny: bool,
    pub moe: Option<MoeFormat>,
    /// F16 `[1024][16]` relative bias table.
    pub bt: DeviceTensor<F16>,
    /// F32 copies, padded to 64 rows, of the sink (24 rows) and the dynamic
    /// tap (32 rows each, global layers) projections, with `tiny`.
    pub sink_f: Option<DeviceTensor<f32>>,
    pub kconv_f: Option<DeviceTensor<f32>>,
    pub vconv_f: Option<DeviceTensor<f32>>,
}

impl Layer {
    /// The sink projection as the decode kernels read it ([`small`]).
    pub fn sink_w(&self) -> std::result::Result<QuantSlice<'_>, LaunchError> {
        small(&self.attn_sink_proj, &self.sink_f)
    }

    /// The K dynamic-tap projection of a global layer as the decode kernels
    /// read it ([`small`]).
    pub fn kconv_w(&self) -> std::result::Result<QuantSlice<'_>, LaunchError> {
        small(tap(&self.attn_k_conv_proj)?, &self.kconv_f)
    }

    /// The V dynamic-tap projection of a global layer as the decode kernels
    /// read it ([`small`]).
    pub fn vconv_w(&self) -> std::result::Result<QuantSlice<'_>, LaunchError> {
        small(tap(&self.attn_v_conv_proj)?, &self.vconv_f)
    }

    /// The input norm of attention input `j` (q, k, v): the window layers'
    /// one norm, or the global layers' per-input norms.
    pub fn input_norm(&self, j: usize) -> std::result::Result<&Tensor, LaunchError> {
        let t = if !self.global {
            &self.attn_norm
        } else {
            [&self.attn_q_inp_norm, &self.attn_k_inp_norm, &self.attn_v_inp_norm][j]
        };
        t.as_ref().ok_or(LaunchError::InvalidArgument {
            param: "attn_norm",
            reason: "the layer has no input norm",
        })
    }

    /// The controllers of a core layer.
    pub fn controllers(&self) -> std::result::Result<&[Controller; STREAMS], LaunchError> {
        self.loop_ctl.as_ref().ok_or(LaunchError::InvalidArgument {
            param: "loop_ctl",
            reason: "a message visit of a layer outside the core",
        })
    }

    /// The F32 tiny copies (`tiny_pad`).
    pub fn tiny_pad(&self) -> bool {
        self.sink_f.is_some()
    }
}

/// The device model.
pub(crate) struct Model {
    pub config: Inkling2Config,
    /// Every uploaded tensor, kept as the C++ keeps them (the views above
    /// hold only the allocations they read).
    pub _uploaded: DeviceWeights,
    pub token_embd: Tensor,
    pub token_embd_norm: Tensor,
    pub output: Tensor,
    pub output_norm: Tensor,
    pub output_res_query: Tensor,
    pub layers: Vec<Layer>,
    /// The message queries of the core layers, `[core layer][4][2304]`
    /// (`msgq_all`; layer `il`'s at `(il - core_start) * 4 * 2304`).
    pub msgq_all: DeviceTensor<f32>,
    /// Decode reads the router and loop controllers as BF16 copies
    /// (`ctl_half`).
    pub ctl_half: bool,
    /// The LM head is Q8_0 (`head_fast`).
    pub head_fast: bool,
}

/// The K or V dynamic-tap projection of a global layer.
pub(crate) fn tap(t: &Option<Tensor>) -> std::result::Result<&Tensor, LaunchError> {
    t.as_ref().ok_or(LaunchError::InvalidArgument {
        param: "conv_proj",
        reason: "a global layer without its tap projections",
    })
}

/// A sink or dynamic-tap projection as the decode kernels read it: Q8_0 rows
/// from their F32 copy (the decode kernels take F32, F16 or BF16 only).
fn small<'a>(
    t: &'a Tensor,
    f32: &'a Option<DeviceTensor<f32>>,
) -> std::result::Result<QuantSlice<'a>, LaunchError> {
    if t.ty != GgmlType::Q8_0 {
        return Ok(t.q());
    }
    f32.as_ref()
        .and_then(|x| x.view().cast::<u8>())
        .map(|bytes| QuantSlice::new(bytes, GgmlType::F32))
        .ok_or(LaunchError::InvalidArgument {
            param: "tiny",
            reason: "a Q8_0 projection without its F32 copy",
        })
}

fn error(what: &str, e: impl std::fmt::Display) -> Error {
    Error::Failed(format!("inkling2: {what}: {e}"))
}

/// The sink and convolution projections are widened to F32 at load
/// (`pad_rows_to_f32`): llama.cpp's converter writes them as Q8_0, Unsloth's
/// GGUFs as BF16.
fn is_small(t: &TensorRef) -> bool {
    matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0)
}

impl Model {
    /// Resolves `w` against the uploaded `weights` and makes the engine's
    /// device copies on `stream` (`Init`'s message queries, `InitDecode`).
    pub fn load(stream: &Stream, w: &Inkling2Weights, weights: DeviceWeights) -> Result<Self> {
        let c = w.config.clone();
        if c.n_embd as usize != EMBD
            || c.n_phys != 24
            || c.n_visits != 48
            || c.n_expert != k::sizes::EXPERTS
            || c.n_expert_used as usize != k::sizes::EXPERTS_USED
        {
            // The kernels' fixed geometry (RouterTopK, the generic top-k of
            // other expert counts, is not ported: Inkling 2 Mini has 128
            // experts, 8 per token).
            return Err(Error::Failed(
                "inkling2: the engine needs Inkling 2 Mini's geometry (2304 wide, 24 layers, \
                 128 experts, 8 per token)"
                    .into(),
            ));
        }
        let get = |t: &TensorRef| -> Result<Tensor> {
            let bytes = weights.get(t).map_err(Error::Failed)?;
            if t.ty == GgmlType::F32 && bytes.view().cast::<f32>().is_none() {
                return Err(Error::Failed("inkling2: an F32 tensor is misaligned".into()));
            }
            Ok(Tensor { bytes, ty: t.ty, ne: t.ne })
        };
        let opt = |t: &TensorRef| -> Result<Option<Tensor>> {
            if t.is_bound() && t.size_bytes != 0 { get(t).map(Some) } else { Ok(None) }
        };

        // Decode reads the router and loop-controller weights as BF16 when
        // that loses nothing (checkpoints store them in BF16; the GGUF widens
        // them to F32), otherwise as F32. Checked on the device so the host
        // mapping is not faulted back in.
        let mut ctl_half = true;
        {
            let mut flag = stream.alloc_persistent::<u32>(1).map_err(|e| error("bf16 flag", e))?;
            stream.fill_bytes(flag.as_mut_slice(), 0).map_err(|e| error("bf16 flag", e))?;
            // Ok(false): a tensor that is not F32 (no BF16 copies).
            let mut check = |t: &TensorRef| -> Result<bool> {
                if t.size_bytes == 0 {
                    return Ok(true);
                }
                if t.ty != GgmlType::F32 {
                    return Ok(false);
                }
                let x = get(t)?;
                k::check_bf16_exact(stream, x.f()?, t.size_bytes / 4, flag.as_mut_slice())?;
                Ok(true)
            };
            'layers: for l in &w.layers {
                let mut all = vec![&l.ffn_gate_inp];
                for ctl in &l.loop_ctl {
                    all.extend([&ctl.down, &ctl.gain, &ctl.forget]);
                }
                for t in all {
                    if !check(t)? {
                        ctl_half = false;
                        break 'layers;
                    }
                }
            }
            if ctl_half {
                let mut non_exact = [0u32];
                stream
                    .download(flag.as_slice(), &mut non_exact)
                    .map_err(|e| error("bf16 flag", e))?;
                ctl_half = non_exact[0] == 0;
            }
        }
        let half = |t: &TensorRef| -> Result<Option<DeviceTensor<Bf16>>> {
            if !ctl_half || t.size_bytes == 0 {
                return Ok(None);
            }
            let x = get(t)?;
            let n = t.size_bytes / 4;
            let mut d = stream.alloc_persistent::<Bf16>(n).map_err(|e| error("bf16 weights", e))?;
            k::f32_to_bf16(stream, x.f()?, d.as_mut_slice(), n)?;
            Ok(Some(d.freeze(stream).map_err(|e| error("bf16 weights", e))?))
        };
        let k4 = |t: &TensorRef| -> Result<Option<DeviceTensor<Bf16>>> {
            if !ctl_half || t.size_bytes == 0 {
                return Ok(None);
            }
            let x = get(t)?;
            let mut d = stream
                .alloc_persistent::<Bf16>(t.size_bytes / 4)
                .map_err(|e| error("ctl k4 weights", e))?;
            k::ctl_weights_k4(stream, x.f()?, d.as_mut_slice(), t.ne[1] as i32)?;
            Ok(Some(d.freeze(stream).map_err(|e| error("ctl k4 weights", e))?))
        };
        let controller = |c: &LoopController| -> Result<Controller> {
            Ok(Controller {
                down: get(&c.down)?,
                gain: get(&c.gain)?,
                forget: get(&c.forget)?,
                down16: half(&c.down)?,
                gain16: half(&c.gain)?,
                forget16: half(&c.forget)?,
                gain4: k4(&c.gain)?,
                forget4: k4(&c.forget)?,
            })
        };

        let ff = c.n_ff_expert;
        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            let q8 = |t: &TensorRef| t.ty == GgmlType::Q8_0;
            let proj = q8(&l.attn_q)
                && q8(&l.attn_k)
                && q8(&l.attn_v)
                && q8(&l.attn_gate)
                && q8(&l.attn_rel);
            let oproj = q8(&l.attn_output);
            let tiny = is_small(&l.attn_sink_proj)
                && (!l.is_global
                    || (is_small(&l.attn_k_conv_proj) && is_small(&l.attn_v_conv_proj)));
            let (tg, td) = (l.ffn_gate_up_exps.ty, l.ffn_down_exps.ty);
            let moe = match tg {
                _ if tg != td || ff != 1152 => None,
                GgmlType::Q8_0 => Some(MoeFormat::Q8),
                GgmlType::Nvfp4 => Some(MoeFormat::Nvfp4),
                _ => None,
            };
            // relative bias table: F32 [1024][16] -> F16
            let rel_bias = get(&l.attn_rel_bias)?;
            let mut bt =
                stream.alloc_persistent::<F16>(1024 * 16).map_err(|e| error("bias table", e))?;
            k::cvt_f16(stream, rel_bias.f()?, bt.as_mut_slice(), 1024 * 16)?;
            let bt = bt.freeze(stream).map_err(|e| error("bias table", e))?;
            let pad = |t: &TensorRef, rows: i32| -> Result<Option<DeviceTensor<f32>>> {
                if !tiny || !t.is_bound() {
                    return Ok(None);
                }
                let src = get(t)?;
                let mut d = stream
                    .alloc_persistent::<f32>(64 * EMBD)
                    .map_err(|e| error("padded weights", e))?;
                k::pad_rows_to_f32(stream, src.q(), rows, 64, EMBD as i32, d.as_mut_slice())?;
                Ok(Some(d.freeze(stream).map_err(|e| error("padded weights", e))?))
            };
            let sink_f = pad(&l.attn_sink_proj, 24)?;
            let (kconv_f, vconv_f) = if l.is_global {
                (pad(&l.attn_k_conv_proj, 32)?, pad(&l.attn_v_conv_proj, 32)?)
            } else {
                (None, None)
            };
            let loop_ctl = if l.is_core {
                let [q, kk, v, f] = &l.loop_ctl;
                Some([controller(q)?, controller(kk)?, controller(v)?, controller(f)?])
            } else {
                None
            };
            layers.push(Layer {
                global: l.is_global,
                attn_norm: opt(&l.attn_norm)?,
                attn_q_inp_norm: opt(&l.attn_q_inp_norm)?,
                attn_k_inp_norm: opt(&l.attn_k_inp_norm)?,
                attn_v_inp_norm: opt(&l.attn_v_inp_norm)?,
                attn_q: get(&l.attn_q)?,
                attn_k: get(&l.attn_k)?,
                attn_v: get(&l.attn_v)?,
                attn_gate: get(&l.attn_gate)?,
                attn_output: get(&l.attn_output)?,
                attn_rel: get(&l.attn_rel)?,
                attn_sink_proj: get(&l.attn_sink_proj)?,
                attn_q_clip: get(&l.attn_q_clip)?,
                attn_rel_clip: get(&l.attn_rel_clip)?,
                attn_k_conv: get(&l.attn_k_conv)?,
                attn_v_conv: get(&l.attn_v_conv)?,
                attn_k_conv_proj: opt(&l.attn_k_conv_proj)?,
                attn_v_conv_proj: opt(&l.attn_v_conv_proj)?,
                attn_post_conv: get(&l.attn_post_conv)?,
                ffn_post_conv: get(&l.ffn_post_conv)?,
                attn_res_query: opt(&l.attn_res_query)?,
                ffn_res_query: get(&l.ffn_res_query)?,
                ffn_norm: get(&l.ffn_norm)?,
                ffn_gate_inp: get(&l.ffn_gate_inp)?,
                ffn_gate_inp16: half(&l.ffn_gate_inp)?,
                exp_probs_b: get(&l.exp_probs_b)?,
                ffn_gate_up_exps: get(&l.ffn_gate_up_exps)?,
                ffn_down_exps: get(&l.ffn_down_exps)?,
                ffn_gate_up_scale: opt(&l.ffn_gate_up_scale)?,
                ffn_down_scale: opt(&l.ffn_down_scale)?,
                loop_ctl,
                proj,
                oproj,
                tiny,
                moe,
                bt,
                sink_f,
                kconv_f,
                vconv_f,
            });
        }

        // message queries of the core layers, [4][2304] each, one core layer
        // after the other (a decode pass mixes all of them in one launch)
        let core_len = c.core_len() as usize;
        let mut msgq = stream
            .alloc_persistent::<f32>(core_len.max(1) * 4 * EMBD)
            .map_err(|e| error("message queries", e))?;
        for il in c.core_start..c.core_end {
            let base = (il - c.core_start) as usize * 4 * EMBD;
            for st in 0..STREAMS {
                let q = get(&w.layers[il as usize].msg_query[st])?;
                let at = base + st * EMBD;
                stream
                    .copy(q.f()?.range(0..EMBD), msgq.slice_mut(at..at + EMBD))
                    .map_err(|e| error("msg query copy", e))?;
            }
        }
        let msgq_all = msgq.freeze(stream).map_err(|e| error("message queries", e))?;

        let model = Self {
            token_embd: get(&w.token_embd)?,
            token_embd_norm: get(&w.token_embd_norm)?,
            head_fast: w.output.ty == GgmlType::Q8_0,
            output: get(&w.output)?,
            output_norm: get(&w.output_norm)?,
            output_res_query: get(&w.output_res_query)?,
            layers,
            msgq_all,
            ctl_half,
            config: c,
            _uploaded: weights,
        };
        stream.synchronize().map_err(|e| error("init decode weights", e))?;
        Ok(model)
    }

    /// All 48 visits can run through the batched fast kernels, which steps
    /// of more than one row need (`BatchCapable`).
    pub fn batch_capable(&self) -> bool {
        self.head_fast && self.layers.iter().all(|f| f.proj && f.oproj && f.tiny && f.moe.is_some())
    }

    /// Whether any layer's prefill takes the generic expert kernels.
    pub fn generic_moe(&self) -> bool {
        self.layers.iter().any(|f| f.moe.is_none())
    }

    /// Whether a looped core layer before the last one takes the generic
    /// expert kernels, beside which the next layer's messages are mixed
    /// (`uses_generic_loop_messages`).
    pub fn generic_loop_messages(&self) -> bool {
        let c = &self.config;
        c.n_passes > 1
            && self.layers[c.core_start as usize..c.core_end as usize]
                .iter()
                .rev()
                .skip(1)
                .any(|f| f.moe.is_none())
    }

    /// The loop controllers' prefill inputs (the mixes of their visit and
    /// the messages) are F16 rows: every core visit takes the fused F16
    /// controllers (BF16 controller weights, the F16 projection and expert
    /// paths), the only readers of those rows (`Msg16`).
    pub fn msg16(&self) -> bool {
        let c = &self.config;
        self.ctl_half
            && self.layers[c.core_start as usize..c.core_end as usize]
                .iter()
                .all(|f| f.proj && f.moe.is_some())
    }
}
