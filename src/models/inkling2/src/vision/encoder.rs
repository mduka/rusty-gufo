//! The vision encoder on the device (`vision_encoder.hip`'s `VisionEncoder`
//! in its default fast mode): `Load` dequantises every linear weight to
//! binary16 rows of `k + 16` on the host and uploads them with the F32
//! norms, biases, embeddings and patch embedding; `Encode` plans the image,
//! uploads its pixels and runs `EncodeFast`'s launches in order with its
//! arguments through `gufo-inkling2-kernels`' `vision_*` launchers:
//!
//! patchify, patch embedding (FP32), class and position embeddings,
//! `pre_ln` in place, RoPE table; per block LN1 to binary16, the fused
//! Q | K | V GEMM (RoPE, Q scale and V^T in its epilogue), attention, the
//! output GEMM (`x += ls1 * ...`), LN2, the up GEMM (GELU to binary16) and
//! the down GEMM (`x += ls2 * ...`); then the 2 x 2 merge and the two
//! projector GEMMs (GELU between). The rows are the text model's input, not
//! normed, one per image token in raster order.

use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

use gufo_core::gguf::Gguf;
use gufo_core::image::Image;
use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceTensor, F16, HipError, Launch, LaunchError, MappedFile, Stream,
};
use gufo_inkling2_kernels as k;
use gufo_inkling2_kernels::vision::{
    EMBD, FFN, HEAD_DIM, KEY_TILE, LAYERS, MERGED, PATCH_ELEMS, POS_GRID, QKV, rope_rows,
};
use sha2::{Digest, Sha256};

use super::image::{ImagePlan, apply_plan, plan_image};
use super::image_cache::ImageRows;
use super::mmproj::{self, MmprojConfig, MmprojTensor, check_linear, dequant_f16, small_f32};

/// The 2-D RoPE base (`theta`).
const THETA: f32 = 10000.0;
/// Row strides of the binary16 activations: LN and attention output
/// (`ldx`), FFN hidden (`ldf`), merged tokens and projector hidden (`ldm`).
const LDX: usize = EMBD + 16;
const LDF: usize = FFN + 16;
const LDM: usize = MERGED + 16;
/// The prefix of [`VisionEncoder::identity`] (runner.cpp's
/// `vision_identity`).
const IDENTITY_PREFIX: &str = "inkling2-vision-v1:";

/// A binary16 linear weight: `n` rows of `k` values, `ld` values apart
/// (`DevLinear` of the fast mode; the pad is zero).
struct Linear {
    w: DeviceTensor<F16>,
    n: usize,
    k: usize,
    ld: usize,
}

/// One block's weights (`DevLayer`); the attention biases as one
/// `bq | bk | bv` vector.
struct Layer {
    ln1_w: DeviceTensor<f32>,
    ln1_b: DeviceTensor<f32>,
    ln2_w: DeviceTensor<f32>,
    ln2_b: DeviceTensor<f32>,
    ls1: DeviceTensor<f32>,
    ls2: DeviceTensor<f32>,
    bqkv: DeviceTensor<f32>,
    bo: DeviceTensor<f32>,
    b_up: DeviceTensor<f32>,
    b_down: DeviceTensor<f32>,
    qkv: Linear,
    o: Linear,
    up: Linear,
    down: Linear,
}

struct Weights {
    mean255: DeviceTensor<f32>,
    std255: DeviceTensor<f32>,
    cls: DeviceTensor<f32>,
    cls_pos: DeviceTensor<f32>,
    pos: DeviceTensor<f32>,
    pre_w: DeviceTensor<f32>,
    pre_b: DeviceTensor<f32>,
    /// `[1024][1200]` F32.
    patch: DeviceTensor<f32>,
    layers: Vec<Layer>,
    proj1: Linear,
    proj2: Linear,
    /// Absent in the released file.
    b_proj1: Option<DeviceTensor<f32>>,
    b_proj2: Option<DeviceTensor<f32>>,
}

/// The encode workspace (`Impl::Buf`s of the fast mode and `d_img`), grown
/// to the largest image seen and released by
/// [`VisionEncoder::release_workspace`]: the image, the residual stream `x`,
/// binary16 rows `xh` (LN output, attention output, merged tokens), Q, K and
/// V^T, `hh` (FFN and projector hidden), the patches, their embeddings and
/// the RoPE table.
#[derive(Default)]
struct Workspace {
    img: Option<DeviceBuffer<u8>>,
    x: Option<DeviceBuffer<f32>>,
    xh: Option<DeviceBuffer<F16>>,
    q16: Option<DeviceBuffer<F16>>,
    k16: Option<DeviceBuffer<F16>>,
    vt: Option<DeviceBuffer<F16>>,
    hh: Option<DeviceBuffer<F16>>,
    pf: Option<DeviceBuffer<f32>>,
    ef: Option<DeviceBuffer<f32>>,
    rp: Option<DeviceBuffer<f32>>,
}

impl Workspace {
    fn bytes(&self) -> usize {
        fn b<T: DeviceCopy>(x: &Option<DeviceBuffer<T>>) -> usize {
            x.as_ref().map_or(0, |x| x.len() * size_of::<T>())
        }
        b(&self.img)
            + b(&self.x)
            + b(&self.xh)
            + b(&self.q16)
            + b(&self.k16)
            + b(&self.vt)
            + b(&self.hh)
            + b(&self.pf)
            + b(&self.ef)
            + b(&self.rp)
    }
}

struct Device {
    stream: Stream,
    weights: Weights,
    ws: Workspace,
}

/// Inkling 2 Mini's vision encoder (`VisionEncoder`): loaded once, then one
/// encode at a time on its own stream.
pub struct VisionEncoder {
    config: MmprojConfig,
    identity: String,
    weight_bytes: usize,
    device: Mutex<Device>,
}

fn device(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn u(v: usize) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("size {v} exceeds the kernels' range"))
}

fn launched(result: Result<Launch, LaunchError>, what: &str) -> Result<(), String> {
    match result {
        Ok(Launch::Launched) => Ok(()),
        Ok(Launch::Unsupported) => Err(format!("{what}: unsupported geometry")),
        Err(e) => Err(format!("{what}: {e}")),
    }
}

/// `Upload`: `host` as an exactly sized immutable tensor.
fn upload<T: DeviceCopy>(
    stream: &Stream,
    host: &[T],
    bytes: &mut usize,
) -> Result<DeviceTensor<T>, String> {
    let mut b = stream.alloc_persistent::<T>(host.len()).map_err(device)?;
    stream.upload(host, b.as_mut_slice()).map_err(device)?;
    *bytes += size_of_val(host);
    b.freeze(stream).map_err(device)
}

/// Grows `slot` to at least `len` elements (`Grow`: the old buffer is freed
/// first).
fn grow<T: DeviceCopy>(
    stream: &Stream,
    slot: &mut Option<DeviceBuffer<T>>,
    len: usize,
) -> Result<(), HipError> {
    if slot.as_ref().is_some_and(|b| b.len() >= len) {
        return Ok(());
    }
    *slot = None;
    *slot = Some(stream.alloc_persistent(len.max(1))?);
    Ok(())
}

fn need<T: DeviceCopy>(slot: &mut Option<DeviceBuffer<T>>) -> Result<&mut DeviceBuffer<T>, String> {
    slot.as_mut().ok_or_else(|| "vision workspace missing".to_string())
}

/// The weights of a projector file (`Load`, fast mode), in the C++ order of
/// checks.
struct Loader<'a> {
    stream: &'a Stream,
    g: &'a Gguf<'a>,
    file: &'a [u8],
    bytes: usize,
}

impl<'a> Loader<'a> {
    fn find(&self, name: &str) -> Option<MmprojTensor<'a>> {
        MmprojTensor::find(self.g, self.file, name)
    }

    fn f32s(&mut self, host: &[f32]) -> Result<DeviceTensor<f32>, String> {
        upload(self.stream, host, &mut self.bytes)
    }

    /// `UploadF32`.
    fn small(&mut self, name: &str, expect: usize) -> Result<DeviceTensor<f32>, String> {
        let host = small_f32(self.find(name), expect)?;
        self.f32s(&host)
    }

    /// `UploadLinear` (fast mode): binary16 rows of `k + 16`.
    fn linear(&mut self, name: &str, n: usize, k: usize) -> Result<Linear, String> {
        let t = check_linear(self.find(name), n, k)?;
        let ld = k + 16;
        let mut h = vec![F16(0); n * ld];
        dequant_f16(&t, n, k, &mut h, ld);
        Ok(Linear { w: upload(self.stream, &h, &mut self.bytes)?, n, k, ld })
    }

    /// `UploadQkv`: Wq | Wk | Wv as one binary16 `[3 * 1024][1024 + 16]`.
    fn qkv(&mut self, prefix: &str) -> Result<Linear, String> {
        let ld = EMBD + 16;
        let mut h = vec![F16(0); QKV * ld];
        for (i, part) in ["attn_q", "attn_k", "attn_v"].into_iter().enumerate() {
            let t = self
                .find(&format!("{prefix}{part}.weight"))
                .filter(|t| {
                    t.dims == [EMBD as u64, EMBD as u64]
                        && mmproj::row_bytes(t.ty, EMBD) != 0
                        && t.data.len() >= EMBD * mmproj::row_bytes(t.ty, EMBD)
                })
                .ok_or("bad or missing attention q/k/v weight")?;
            dequant_f16(&t, EMBD, EMBD, &mut h[i * EMBD * ld..(i + 1) * EMBD * ld], ld);
        }
        Ok(Linear { w: upload(self.stream, &h, &mut self.bytes)?, n: QKV, k: EMBD, ld })
    }

    fn weights(&mut self, config: &MmprojConfig) -> Result<Weights, String> {
        let mean255 = self.f32s(&config.mean255)?;
        let std255 = self.f32s(&config.std255)?;
        let cls = self.small("v.class_embd", EMBD)?;
        let cls_pos = self.small("v.class_position_embd.weight", EMBD)?;
        let pos = self.small("v.position_embd.weight", POS_GRID * POS_GRID * EMBD)?;
        let pre_w = self.small("v.pre_ln.weight", EMBD)?;
        let pre_b = self.small("v.pre_ln.bias", EMBD)?;
        let patch = mmproj::patch_f32(self.find("v.patch_embd.weight"))?;
        let patch = self.f32s(&patch)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("v.blk.{i}.");
            let host =
                |l: &Self, n: &str, count: usize| small_f32(l.find(&format!("{p}{n}")), count);
            let ln1_w = self.small(&format!("{p}ln1.weight"), EMBD)?;
            let ln1_b = self.small(&format!("{p}ln1.bias"), EMBD)?;
            let ln2_w = self.small(&format!("{p}ln2.weight"), EMBD)?;
            let ln2_b = self.small(&format!("{p}ln2.bias"), EMBD)?;
            let ls1 = self.small(&format!("{p}ls1.weight"), EMBD)?;
            let ls2 = self.small(&format!("{p}ls2.weight"), EMBD)?;
            let mut bqkv = host(self, "attn_q.bias", EMBD)?;
            bqkv.extend(host(self, "attn_k.bias", EMBD)?);
            bqkv.extend(host(self, "attn_v.bias", EMBD)?);
            let bo = self.small(&format!("{p}attn_out.bias"), EMBD)?;
            let b_up = self.small(&format!("{p}ffn_up.bias"), FFN)?;
            let b_down = self.small(&format!("{p}ffn_down.bias"), EMBD)?;
            let qkv = self.qkv(&p)?;
            let bqkv = self.f32s(&bqkv)?;
            let o = self.linear(&format!("{p}attn_out.weight"), EMBD, EMBD)?;
            let up = self.linear(&format!("{p}ffn_up.weight"), FFN, EMBD)?;
            let down = self.linear(&format!("{p}ffn_down.weight"), EMBD, FFN)?;
            layers.push(Layer {
                ln1_w,
                ln1_b,
                ln2_w,
                ln2_b,
                ls1,
                ls2,
                bqkv,
                bo,
                b_up,
                b_down,
                qkv,
                o,
                up,
                down,
            });
        }
        let proj1 = self.linear("mm.1.weight", MERGED, MERGED)?;
        let proj2 = self.linear("mm.2.weight", config.proj_dim, MERGED)?;
        // Optional projector biases (absent in the shipped file).
        let b_proj1 = match self.find("mm.1.bias") {
            Some(_) => Some(self.small("mm.1.bias", MERGED)?),
            None => None,
        };
        let b_proj2 = match self.find("mm.2.bias") {
            Some(_) => Some(self.small("mm.2.bias", config.proj_dim)?),
            None => None,
        };
        Ok(Weights {
            mean255,
            std255,
            cls,
            cls_pos,
            pos,
            pre_w,
            pre_b,
            patch,
            layers,
            proj1,
            proj2,
            b_proj1,
            b_proj2,
        })
    }
}

impl VisionEncoder {
    /// Loads and uploads the projector file at `path` (`Load`, fast mode:
    /// about 0.65 GB of binary16 weights) and hashes it for
    /// [`Self::identity`] meanwhile. The error is the C++ message, which the
    /// runner reports as `inkling2: mmproj PATH: <message>`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let file =
            MappedFile::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let bytes = file.bytes();
        let g = Gguf::parse(bytes).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let config = mmproj::config(&g)?;
        std::thread::scope(|s| {
            let hash = s.spawn(|| {
                Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect::<String>()
            });
            let loaded = Stream::new().map_err(device).and_then(|stream| {
                let mut loader = Loader { stream: &stream, g: &g, file: bytes, bytes: 0 };
                let weights = loader.weights(&config)?;
                let weight_bytes = loader.bytes;
                Ok((stream, weights, weight_bytes))
            });
            let digest = hash.join().map_err(|_| "cannot hash the projector file".to_string())?;
            let (stream, weights, weight_bytes) = loaded?;
            Ok(Self {
                config,
                identity: format!("{IDENTITY_PREFIX}{digest}"),
                weight_bytes,
                device: Mutex::new(Device { stream, weights, ws: Workspace::default() }),
            })
        })
    }

    /// The text-model width the projector outputs (`embedding_dim`, 2304).
    pub fn embedding_dim(&self) -> usize {
        self.config.proj_dim
    }

    /// The projector's settings.
    pub fn config(&self) -> &MmprojConfig {
        &self.config
    }

    /// `inkling2-vision-v1:` and the lowercase hex SHA-256 of the file: the
    /// encoder's part of a prompt's cache identity.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Device bytes of the uploaded weights.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Device bytes of the current workspace (`device_bytes`: up to about
    /// 0.5 GiB for the largest images).
    pub fn workspace_bytes(&self) -> usize {
        self.lock().ws.bytes()
    }

    /// Frees the workspace an encode grew (`ReleaseWorkspace`); the next
    /// encode allocates it again.
    pub fn release_workspace(&self) {
        let ws = std::mem::take(&mut self.lock().ws);
        drop(ws);
    }

    /// Image tokens an image of `w` x `h` produces (`CountTokens`; no GPU
    /// work).
    pub fn count_tokens(w: usize, h: usize) -> usize {
        plan_image(w, h).n_tokens
    }

    fn lock(&self) -> MutexGuard<'_, Device> {
        self.device.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Encodes one RGB8 image (`Encode`): over-limit images are downscaled
    /// first. Returns once the rows are complete: `n_tokens` rows of
    /// [`Self::embedding_dim`] floats, raster order of the token grid.
    pub fn encode(&self, image: &Image) -> Result<ImageRows, String> {
        let (w, h) = (image.width as usize, image.height as usize);
        if w == 0 || h == 0 {
            return Err("empty image".into());
        }
        if image.pixels.len() != w * h * 3 {
            return Err("image pixels do not match its size".into());
        }
        let plan = plan_image(w, h);
        let scaled = apply_plan(image, &plan);
        let px = scaled.as_ref().unwrap_or(image);
        let mut dev = self.lock();
        encode_fast(&mut dev, &self.config, px, &plan)
    }
}

/// `Encode`'s upload and `EncodeFast` on the device's stream, then waits for
/// the rows.
fn encode_fast(
    dev: &mut Device,
    cfg: &MmprojConfig,
    px: &Image,
    plan: &ImagePlan,
) -> Result<ImageRows, String> {
    let Device { stream: s, weights: w, ws } = dev;
    let (iw, ih) = (px.width as usize, px.height as usize);
    let (gw, gh) = (plan.grid_w, plan.grid_h);
    let np = gw * gh;
    let n_pos = np + 1;
    let (tw, th, nt) = (plan.tok_w, plan.tok_h, plan.n_tokens);
    let ldvt = n_pos.div_ceil(KEY_TILE) * KEY_TILE;
    let pos_max = gw.max(gh) + 1;
    // The table rows the QKV epilogue reads (see the module notes); the
    // kernel writes Gufo's `pos_max`.
    let rope_rows = rope_rows(n_pos, gw).max(pos_max);
    let img_bytes = iw * ih * 3;
    grow(s, &mut ws.img, img_bytes).map_err(device)?;
    // Synchronous, so the caller may reuse the pixels right away.
    s.upload(&px.pixels, need(&mut ws.img)?.slice_mut(0..img_bytes)).map_err(device)?;
    grow(s, &mut ws.x, n_pos * EMBD).map_err(device)?;
    grow(s, &mut ws.xh, (n_pos * LDX).max(nt * LDM)).map_err(device)?;
    grow(s, &mut ws.q16, n_pos * EMBD).map_err(device)?;
    grow(s, &mut ws.k16, n_pos * EMBD).map_err(device)?;
    grow(s, &mut ws.vt, EMBD * ldvt).map_err(device)?;
    grow(s, &mut ws.hh, (n_pos * LDF).max(nt * LDM)).map_err(device)?;
    grow(s, &mut ws.pf, np * PATCH_ELEMS).map_err(device)?;
    grow(s, &mut ws.ef, np * EMBD).map_err(device)?;
    grow(s, &mut ws.rp, rope_rows * 32).map_err(device)?;
    let mut out = s.alloc_persistent::<f32>(nt * cfg.proj_dim).map_err(device)?;
    let Workspace { img, x, xh, q16, k16, vt, hh, pf, ef, rp } = ws;
    let (img, x, xh, q16, k16) = (need(img)?, need(x)?, need(xh)?, need(q16)?, need(k16)?);
    let (vt, hh, pf, ef, rp) = (need(vt)?, need(hh)?, need(pf)?, need(ef)?, need(rp)?);
    let (iw, ih, gw, gh, tw, th) = (u(iw)?, u(ih)?, u(gw)?, u(gh)?, u(tw)?, u(th)?);
    let (np, n_pos, nt, ldvt) = (u(np)?, u(n_pos)?, u(nt)?, u(ldvt)?);
    let (pos_max, rope_rows, proj_dim) = (u(pos_max)?, u(rope_rows)?, u(cfg.proj_dim)?);
    let (embd, ldx, ldf, ldm, pe) =
        (EMBD as u32, LDX as u32, LDF as u32, LDM as u32, PATCH_ELEMS as u32);
    let eps = cfg.eps;
    let lin = |l: &Linear| -> Result<(u32, u32, u32), String> { Ok((u(l.ld)?, u(l.n)?, u(l.k)?)) };

    launched(
        k::vision_patchify(
            s,
            img.as_slice(),
            iw,
            ih,
            gw,
            gh,
            w.mean255.view(),
            w.std255.view(),
            pf.as_mut_slice(),
        ),
        "patchify",
    )?;
    launched(
        k::vision_gemm_f32(
            s,
            pf.as_slice(),
            pe,
            w.patch.view(),
            pe,
            np,
            embd,
            pe,
            ef.as_mut_slice(),
            embd,
        ),
        "patch embedding",
    )?;
    launched(
        k::vision_embed(
            s,
            ef.as_slice(),
            w.cls.view(),
            w.cls_pos.view(),
            w.pos.view(),
            gw,
            gh,
            x.as_mut_slice(),
        ),
        "embeddings",
    )?;
    launched(
        k::vision_layer_norm_in_place(
            s,
            x.as_mut_slice(),
            w.pre_w.view(),
            w.pre_b.view(),
            n_pos,
            eps,
        ),
        "pre_ln",
    )?;
    launched(k::vision_rope_table(s, rp.as_mut_slice(), pos_max, THETA), "rope table")?;

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let qscale = scale * std::f32::consts::LOG2_E;
    for (il, l) in w.layers.iter().enumerate() {
        let at = |what: &str| format!("block {il} {what}");
        launched(
            k::vision_layer_norm_half(
                s,
                x.as_slice(),
                l.ln1_w.view(),
                l.ln1_b.view(),
                xh.as_mut_slice(),
                ldx,
                n_pos,
                eps,
            ),
            &at("ln1"),
        )?;
        let (qkv_ld, _, qkv_k) = lin(&l.qkv)?;
        launched(
            k::vision_gemm_qkv(
                s,
                xh.as_slice(),
                ldx,
                l.qkv.w.view(),
                qkv_ld,
                n_pos,
                qkv_k,
                l.bqkv.view(),
                q16.as_mut_slice(),
                k16.as_mut_slice(),
                vt.as_mut_slice(),
                ldvt,
                gw,
                qscale,
                rp.as_slice(),
                rope_rows,
            ),
            &at("qkv"),
        )?;
        launched(
            k::vision_attention(
                s,
                q16.as_slice(),
                k16.as_slice(),
                vt.as_slice(),
                ldvt,
                xh.as_mut_slice(),
                ldx,
                n_pos,
            ),
            &at("attention"),
        )?;
        let (o_ld, o_n, o_k) = lin(&l.o)?;
        launched(
            k::vision_gemm_res_scale(
                s,
                xh.as_slice(),
                ldx,
                l.o.w.view(),
                o_ld,
                n_pos,
                o_n,
                o_k,
                Some(l.bo.view()),
                l.ls1.view(),
                x.as_mut_slice(),
                embd,
            ),
            &at("attn_out"),
        )?;
        launched(
            k::vision_layer_norm_half(
                s,
                x.as_slice(),
                l.ln2_w.view(),
                l.ln2_b.view(),
                xh.as_mut_slice(),
                ldx,
                n_pos,
                eps,
            ),
            &at("ln2"),
        )?;
        let (up_ld, up_n, up_k) = lin(&l.up)?;
        launched(
            k::vision_gemm_gelu_half(
                s,
                xh.as_slice(),
                ldx,
                l.up.w.view(),
                up_ld,
                n_pos,
                up_n,
                up_k,
                Some(l.b_up.view()),
                hh.as_mut_slice(),
                ldf,
            ),
            &at("ffn_up"),
        )?;
        let (down_ld, down_n, down_k) = lin(&l.down)?;
        launched(
            k::vision_gemm_res_scale(
                s,
                hh.as_slice(),
                ldf,
                l.down.w.view(),
                down_ld,
                n_pos,
                down_n,
                down_k,
                Some(l.b_down.view()),
                l.ls2.view(),
                x.as_mut_slice(),
                embd,
            ),
            &at("ffn_down"),
        )?;
    }
    launched(k::vision_merge_half(s, x.as_slice(), gw, tw, th, xh.as_mut_slice(), ldm), "merge")?;
    let (p1_ld, p1_n, p1_k) = lin(&w.proj1)?;
    launched(
        k::vision_gemm_gelu_half(
            s,
            xh.as_slice(),
            ldm,
            w.proj1.w.view(),
            p1_ld,
            nt,
            p1_n,
            p1_k,
            w.b_proj1.as_ref().map(DeviceTensor::view),
            hh.as_mut_slice(),
            ldm,
        ),
        "mm.1",
    )?;
    let (p2_ld, p2_n, p2_k) = lin(&w.proj2)?;
    launched(
        k::vision_gemm_store(
            s,
            hh.as_slice(),
            ldm,
            w.proj2.w.view(),
            p2_ld,
            nt,
            p2_n,
            p2_k,
            w.b_proj2.as_ref().map(DeviceTensor::view),
            out.as_mut_slice(),
            proj_dim,
        ),
        "mm.2",
    )?;
    let rows = out.freeze(s).map_err(device)?;
    Ok(ImageRows {
        rows,
        count: plan.n_tokens,
        dim: cfg.proj_dim,
        tok_w: plan.tok_w,
        tok_h: plan.tok_h,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_query_scale_is_the_cpp_float() {
        // (1 / sqrt(64)) * 1.4426950408889634f, as EncodeFast computes it.
        let qscale = (1.0f32 / (HEAD_DIM as f32).sqrt()) * std::f32::consts::LOG2_E;
        assert_eq!(qscale.to_bits(), 0x3e38_aa3b);
    }

    #[test]
    fn workspace_strides_keep_rows_aligned() {
        for ld in [LDX, LDF, LDM, EMBD + 16, MERGED + 16] {
            assert_eq!(ld % 8, 0);
        }
    }
}
