//! The Inkling 2 projector file (`mmproj_gguf.{hpp,cpp}`) and the checks
//! `VisionEncoder::Load` makes of it: `clip.vision.*` hyper-parameters, the
//! normalisation, and tensors by name with their payload in the mapped file.
//! The host conversions of the upload (`UploadF32`, `DequantF16`,
//! `HalfToF`) are here too; messages are the C++'s.

use gufo_core::gguf::{Gguf, Tensor, Value};
use gufo_formats::GgmlType;
use gufo_hip::F16;
use gufo_inkling2_kernels::vision::{EMBD, FFN, HEADS, LAYERS, MERGE, PATCH};

/// The projector's settings (`VisionEncoder::Impl`): output width,
/// LayerNorm epsilon and the per-channel normalisation in 0..255 units.
#[derive(Debug, Clone, PartialEq)]
pub struct MmprojConfig {
    /// `clip.vision.projection_dim`: the text model's width (2304).
    pub proj_dim: usize,
    /// `clip.vision.attention.layer_norm_epsilon` (1e-5 when absent).
    pub eps: f32,
    /// `clip.vision.image_mean` and `image_std`, times 255.
    pub mean255: [f32; 3],
    pub std255: [f32; 3],
}

/// Checks the header of a projector file (`Load` up to the tensors).
pub fn config(g: &Gguf<'_>) -> Result<MmprojConfig, String> {
    if g.string("clip.vision.projector_type") != Some(b"inkling2v".as_slice()) {
        return Err("projector_type is not inkling2v".into());
    }
    let need = |key: &str, want: usize| g.u32(key).is_some_and(|v| v as usize == want);
    if !need("clip.vision.block_count", LAYERS)
        || !need("clip.vision.embedding_length", EMBD)
        || !need("clip.vision.attention.head_count", HEADS)
        || !need("clip.vision.feed_forward_length", FFN)
        || !need("clip.vision.patch_size", PATCH)
        || !need("clip.vision.spatial_merge_size", MERGE)
    {
        return Err("unexpected clip.vision hyper-parameters (want 23 layers, 1024, 16 heads, \
                    4096, patch 20, merge 2)"
            .into());
    }
    let proj_dim = g.u32("clip.vision.projection_dim").ok_or("missing projection_dim")? as usize;
    if proj_dim == 0 || !proj_dim.is_multiple_of(128) {
        return Err("projection_dim must be a positive multiple of 128".into());
    }
    let eps = g.f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5);
    let triple = |key: &str| match g.metadata(key) {
        // GetF32Array: the reader's doubles, converted to float.
        Some(Value::FloatArray(v)) if v.len() == 3 => {
            Some([v[0] as f32 * 255.0, v[1] as f32 * 255.0, v[2] as f32 * 255.0])
        }
        _ => None,
    };
    let (Some(mean255), Some(std255)) =
        (triple("clip.vision.image_mean"), triple("clip.vision.image_std"))
    else {
        return Err("missing image_mean/image_std".into());
    };
    Ok(MmprojConfig { proj_dim, eps, mean255, std255 })
}

/// A tensor of the projector file with its payload (`MmprojTensor`).
#[derive(Clone, Copy)]
pub struct MmprojTensor<'a> {
    pub name: &'a str,
    pub ty: GgmlType,
    /// GGML order: `dims[0]` is the contiguous (innermost) dimension.
    pub dims: &'a [u64],
    pub data: &'a [u8],
}

impl<'a> MmprojTensor<'a> {
    /// The tensor `name` of `g`, whose payload lies in `file` (`Find`).
    pub fn find(g: &'a Gguf<'a>, file: &'a [u8], name: &str) -> Option<Self> {
        let t: &'a Tensor<'a> = g.tensor(name)?;
        Some(Self {
            name: t.name,
            ty: t.ty,
            dims: &t.dims,
            data: file.get(t.offset..t.offset + t.bytes)?,
        })
    }

    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// Bytes of a row of `k` values (`RowBytesOf`); 0 for other types.
pub fn row_bytes(ty: GgmlType, k: usize) -> usize {
    match ty {
        GgmlType::F32 => k * 4,
        GgmlType::F16 | GgmlType::Bf16 => k * 2,
        GgmlType::Q8_0 => k / 32 * 34,
        _ => 0,
    }
}

/// `HalfToF`: binary16 bits to float (NaN as the canonical quiet NaN).
pub fn half_to_f(h: u16) -> f32 {
    let s = (h >> 15) & 1;
    let e = i32::from((h >> 10) & 31);
    let m = u32::from(h & 1023);
    // std::ldexp of an integer below 2^11: exact.
    let pow2 = |p: i32| f32::from_bits(((p + 127) as u32) << 23);
    let v = if e == 0 {
        m as f32 * pow2(-24)
    } else if e == 31 {
        if m != 0 { f32::NAN } else { f32::INFINITY }
    } else {
        (m | 1024) as f32 * pow2(e - 25)
    };
    if s != 0 { -v } else { v }
}

fn u16_at(data: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([data[2 * i], data[2 * i + 1]])
}

fn f32_at(data: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([data[4 * i], data[4 * i + 1], data[4 * i + 2], data[4 * i + 3]])
}

/// Value `i` of an F32, F16 or BF16 payload.
fn small_value(ty: GgmlType, data: &[u8], i: usize) -> f32 {
    match ty {
        GgmlType::F32 => f32_at(data, i),
        GgmlType::F16 => half_to_f(u16_at(data, i)),
        _ => f32::from_bits(u32::from(u16_at(data, i)) << 16),
    }
}

/// A small tensor of `expect` values as F32 (`UploadF32`'s host part).
pub fn small_f32(t: Option<MmprojTensor<'_>>, expect: usize) -> Result<Vec<f32>, String> {
    let t = t.ok_or("missing tensor")?;
    if t.elements() != expect as u64 {
        return Err(format!("bad shape: {}", t.name));
    }
    if !matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) {
        return Err(format!("unsupported small tensor type: {}", t.name));
    }
    if t.data.len() < row_bytes(t.ty, expect) {
        return Err(format!("bad shape: {}", t.name));
    }
    Ok((0..expect).map(|i| small_value(t.ty, t.data, i)).collect())
}

/// The patch embedding `[1024][1200]` as F32 (`Load`: kept F32, since
/// K = 1200 is not a multiple of 32).
pub fn patch_f32(t: Option<MmprojTensor<'_>>) -> Result<Vec<f32>, String> {
    let count = EMBD * 1200;
    let t = t.filter(|t| t.elements() == count as u64).ok_or("bad v.patch_embd.weight")?;
    if !matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
        || t.data.len() < row_bytes(t.ty, count)
    {
        return Err("unsupported patch_embd type".into());
    }
    Ok((0..count).map(|i| small_value(t.ty, t.data, i)).collect())
}

/// Checks a linear weight of `n` rows of `k` values (`UploadLinear`).
pub fn check_linear<'a>(
    t: Option<MmprojTensor<'a>>,
    n: usize,
    k: usize,
) -> Result<MmprojTensor<'a>, String> {
    let t = t.ok_or("missing linear tensor")?;
    if t.dims.len() != 2 || t.dims[0] != k as u64 || t.dims[1] != n as u64 {
        return Err(format!("bad shape: {}", t.name));
    }
    if row_bytes(t.ty, k) == 0
        || (t.ty == GgmlType::Q8_0 && !k.is_multiple_of(32))
        || !k.is_multiple_of(16)
    {
        return Err(format!("unsupported type/shape: {}", t.name));
    }
    if t.data.len() < n * row_bytes(t.ty, k) {
        return Err(format!("bad shape: {}", t.name));
    }
    Ok(t)
}

/// `DequantRow`: one row of `out.len()` values as binary16 (`(_Float16)v`:
/// Q8_0 rounds each `d * q` to 11 bits).
fn dequant_row(ty: GgmlType, row: &[u8], out: &mut [F16]) {
    for (c, o) in out.iter_mut().enumerate() {
        let v = match ty {
            GgmlType::Q8_0 => {
                let b = &row[c / 32 * 34..];
                half_to_f(u16::from_le_bytes([b[0], b[1]])) * f32::from(b[2 + c % 32] as i8)
            }
            _ => small_value(ty, row, c),
        };
        *o = F16::from_f32(v);
    }
}

/// `DequantF16`: the `n` rows of `t` (k values each, a checked linear) as
/// binary16 rows of stride `ldh` into `h` (`n * ldh` values; the `ldh - k`
/// pad values zero), split across up to 16 host threads.
pub fn dequant_f16(t: &MmprojTensor<'_>, n: usize, k: usize, h: &mut [F16], ldh: usize) {
    let rb = row_bytes(t.ty, k);
    let rows = |first: usize, out: &mut [F16]| {
        for (i, dst) in out.chunks_mut(ldh).enumerate() {
            let r = first + i;
            dequant_row(t.ty, &t.data[r * rb..(r + 1) * rb], &mut dst[..k]);
            dst[k..].fill(F16(0));
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 16);
    let per = n.div_ceil(threads).max(1);
    let h = &mut h[..n * ldh];
    std::thread::scope(|s| {
        let mut chunks = h.chunks_mut(per * ldh).enumerate();
        let first = chunks.next();
        for (i, chunk) in chunks {
            s.spawn(move || rows(i * per, chunk));
        }
        if let Some((_, chunk)) = first {
            rows(0, chunk);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_to_f_is_exact() {
        for bits in 0..=u16::MAX {
            let v = half_to_f(bits);
            let w = F16(bits).to_f32();
            if v.is_nan() {
                assert!(w.is_nan());
            } else {
                assert_eq!(v.to_bits(), w.to_bits(), "{bits:#06x}");
            }
        }
    }

    #[test]
    fn rows_dequantise_with_their_padding() {
        // Two Q8_0 rows of 32: scale 0.5 and 2, values q = i - 16.
        let mut data = Vec::new();
        for scale in [0x3800u16, 0x4000] {
            data.extend_from_slice(&scale.to_le_bytes());
            data.extend((0..32).map(|i| (i as i8 - 16) as u8));
        }
        let dims = [32u64, 2];
        let t = MmprojTensor { name: "w", ty: GgmlType::Q8_0, dims: &dims, data: &data };
        let t = check_linear(Some(t), 2, 32).expect("a valid linear");
        let mut h = vec![F16(0xffff); 2 * 48];
        dequant_f16(&t, 2, 32, &mut h, 48);
        for (r, scale) in [0.5f32, 2.0].into_iter().enumerate() {
            for c in 0..32 {
                assert_eq!(h[r * 48 + c], F16::from_f32(scale * (c as f32 - 16.0)));
            }
            assert!(h[r * 48 + 32..(r + 1) * 48].iter().all(|v| *v == F16(0)));
        }
        // BF16 to binary16: exact in range, infinity past 65504.
        let bf16 = [0x3f80u16, 0x3f81, 0xc2c8, 0x4780];
        let bytes: Vec<u8> = bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dims = [16u64, 1];
        let mut padded = bytes.clone();
        padded.resize(32, 0);
        let t = MmprojTensor { name: "b", ty: GgmlType::Bf16, dims: &dims, data: &padded };
        let mut h = vec![F16(0); 16];
        dequant_f16(&t, 1, 16, &mut h, 16);
        assert_eq!(&h[..4], &[F16(0x3c00), F16(0x3c08), F16(0xd640), F16(0x7c00)]);
    }

    #[test]
    fn linear_checks_name_the_tensor() {
        let data = vec![0u8; 64];
        let dims = [16u64, 2];
        let t = MmprojTensor {
            name: "v.blk.0.ffn_up.weight",
            ty: GgmlType::F16,
            dims: &dims,
            data: &data,
        };
        assert!(check_linear(Some(t), 2, 16).is_ok());
        assert_eq!(
            check_linear(Some(t), 3, 16).err().as_deref(),
            Some("bad shape: v.blk.0.ffn_up.weight")
        );
        let q8 = MmprojTensor { ty: GgmlType::Q8_0, ..t };
        assert_eq!(
            check_linear(Some(q8), 2, 16).err().as_deref(),
            Some("unsupported type/shape: v.blk.0.ffn_up.weight")
        );
        assert_eq!(check_linear(None, 2, 16).err().as_deref(), Some("missing linear tensor"));
        assert_eq!(small_f32(None, 4).err().as_deref(), Some("missing tensor"));
        let small = MmprojTensor { dims: &dims[..1], ..t };
        assert_eq!(small_f32(Some(small), 16).map(|v| v.len()), Ok(16));
    }
}
