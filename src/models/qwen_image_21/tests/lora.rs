//! The adapter parser on synthetic safetensors files
//! (`tests/models/qwen_image_21/lora_test.cpp`): layouts, scales, fused
//! modules, DoRA, diffs, metadata and every rejection; no device or
//! checkpoint.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use gufo_formats::dequant::f16_to_f32;
use gufo_qwen_image_21::lora::adapter::widen;
use gufo_qwen_image_21::lora::{Adapter, Dtype, Patch, Schema, Slice, load_adapter};

/// One synthetic tensor: element `i` holds `fill * ((i % 7) - 3)`.
#[derive(Clone)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
    dtype: &'static str,
    fill: f32,
}

fn tensor(name: &str, shape: &[usize]) -> Tensor {
    Tensor {
        name: name.to_owned(),
        shape: shape.to_vec(),
        dtype: "BF16",
        fill: 0.25,
    }
}

fn typed(name: &str, shape: &[usize], dtype: &'static str, fill: f32) -> Tensor {
    Tensor {
        dtype,
        fill,
        ..tensor(name, shape)
    }
}

fn value(tensor: &Tensor, i: usize) -> f32 {
    tensor.fill * ((i % 7) as i32 - 3) as f32
}

/// IEEE binary16 by definition (`FromHalf`).
fn from_half(bits: u16) -> f32 {
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f64::from(bits & 0x3ff);
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    if exponent == 0x1f {
        return if mantissa != 0.0 {
            f32::NAN
        } else {
            (sign * f64::INFINITY) as f32
        };
    }
    let magnitude = if exponent != 0 {
        (1024.0 + mantissa) * 2f64.powi(exponent - 25)
    } else {
        mantissa * 2f64.powi(-24)
    };
    (sign * magnitude) as f32
}

/// Exact for the fixture values (normal halves), infinity on overflow
/// (`ToHalf`).
fn to_half(value: f32) -> u16 {
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    if value == 0.0 {
        return sign;
    }
    if value.abs() >= 65520.0 {
        return sign | 0x7c00;
    }
    let bits = value.abs().to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    assert!((-14..=15).contains(&exponent) && bits & 0x1fff == 0);
    sign | (((exponent + 15) as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
}

/// A directory for this test binary's files, removed when it drops.
struct Directory(PathBuf);

impl Directory {
    fn new(name: &str) -> Self {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("gufo-lora-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    /// Tiny safetensors writer; `trim` drops payload bytes, `header_size`
    /// overrides the 8-byte length prefix.
    fn write_with(
        &self,
        file: &str,
        tensors: &[Tensor],
        metadata: &str,
        trim: usize,
        header_size: u64,
    ) -> PathBuf {
        let mut header = String::from("{");
        let mut payload = Vec::new();
        if !metadata.is_empty() {
            header += &format!("\"__metadata__\":{metadata}");
        }
        for tensor in tensors {
            let count: usize = tensor.shape.iter().product();
            let begin = payload.len();
            for i in 0..count {
                let value = value(tensor, i);
                match tensor.dtype {
                    "F32" => payload.extend_from_slice(&value.to_le_bytes()),
                    "F64" => payload.extend_from_slice(&f64::from(value).to_le_bytes()),
                    "F16" => payload.extend_from_slice(&to_half(value).to_le_bytes()),
                    _ => payload.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes()),
                }
            }
            if header.len() > 1 {
                header.push(',');
            }
            let shape: Vec<String> = tensor.shape.iter().map(usize::to_string).collect();
            header += &format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{begin},{}]}}",
                tensor.name,
                tensor.dtype,
                shape.join(","),
                payload.len()
            );
        }
        header.push('}');
        let size = if header_size != 0 {
            header_size
        } else {
            header.len() as u64
        };
        let mut out = size.to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload[..payload.len() - trim]);
        let path = self.0.join(file);
        std::fs::write(&path, out).unwrap();
        path
    }

    fn write(&self, file: &str, tensors: &[Tensor]) -> PathBuf {
        self.write_with(file, tensors, "", 0, 0)
    }

    fn write_meta(&self, file: &str, tensors: &[Tensor], metadata: &str) -> PathBuf {
        self.write_with(file, tensors, metadata, 0, 0)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The base shapes of a two-block model.
fn base(name: &str) -> Vec<usize> {
    let mut map: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for b in 0..2 {
        let p = format!("transformer.transformer_blocks.{b}");
        for m in ["to_q", "to_k", "to_v", "to_out.0"] {
            map.insert(format!("{p}.attn.{m}.weight"), vec![8, 8]);
        }
        map.insert(format!("{p}.attn.norm_q.weight"), vec![4]);
        map.insert(format!("{p}.attn.norm_k.weight"), vec![4]);
        map.insert(format!("{p}.img_mlp.gate_layer.weight"), vec![12, 8]);
        map.insert(format!("{p}.img_mlp.proj.weight"), vec![12, 8]);
        map.insert(format!("{p}.img_mlp.out.weight"), vec![8, 12]);
    }
    for (name, shape) in [
        ("img_in", vec![8, 4]),
        ("txt_in.in_layer", vec![8, 8]),
        ("txt_in.out_layer", vec![8, 8]),
        ("txt_in.text_norm", vec![8]),
        ("time_text_embed.timestep_embedder.linear_1", vec![8, 6]),
        ("time_text_embed.timestep_embedder.linear_2", vec![8, 8]),
        ("modulation.1", vec![32, 8]),
        ("norm_out.linear", vec![8, 8]),
        ("proj_out", vec![4, 8]),
    ] {
        map.insert(format!("transformer.{name}.weight"), shape);
    }
    map.get(name).cloned().unwrap_or_default()
}

fn load(path: &std::path::Path) -> Adapter {
    load_adapter(path, base).unwrap()
}

/// Low-rank pair of `module` `[out, in]` spelled with `down`/`up` suffixes.
fn pair(module: &str, down: &str, up: &str, rank: usize, out: usize, input: usize) -> Vec<Tensor> {
    vec![
        tensor(&format!("{module}{down}"), &[rank, input]),
        tensor(&format!("{module}{up}"), &[out, rank]),
    ]
}

fn pair_typed(
    module: &str,
    down: &str,
    up: &str,
    rank: usize,
    out: usize,
    input: usize,
    dtype: &'static str,
) -> Vec<Tensor> {
    pair(module, down, up, rank, out, input)
        .into_iter()
        .map(|t| Tensor { dtype, ..t })
        .collect()
}

fn join(parts: &[Vec<Tensor>]) -> Vec<Tensor> {
    parts.concat()
}

fn find<'a>(adapter: &'a Adapter, target: &str) -> &'a Patch {
    adapter
        .patches()
        .iter()
        .find(|patch| patch.target == target)
        .unwrap_or_else(|| panic!("missing patch {target}"))
}

fn rejects(path: &std::path::Path, expected: &str) {
    match load_adapter(path, base) {
        Ok(_) => panic!("accepted {}, expected {expected}", path.display()),
        Err(error) => assert!(
            error.message().contains(expected),
            "unexpected error: {} (expected {expected})",
            error.message()
        ),
    }
}

const Q: &str = "transformer_blocks.0.attn.to_q";
const Q_TARGET: &str = "transformer.transformer_blocks.0.attn.to_q.weight";

#[test]
fn half_conversion_of_every_bit_pattern() {
    for bits in 0..=u16::MAX {
        let value = widen(Dtype::F16, &bits.to_le_bytes())[0];
        let expected = from_half(bits);
        if expected.is_nan() {
            assert!(value.is_nan(), "{bits:#06x}");
        } else {
            assert_eq!(value.to_bits(), expected.to_bits(), "{bits:#06x}");
        }
        assert_eq!(value.to_bits(), f16_to_f32(bits).to_bits(), "{bits:#06x}");
    }
}

#[test]
fn layouts_prefixes_and_scales() {
    let dir = Directory::new("layouts");
    // PEFT with every prefix.
    for prefix in [
        "diffusion_model.",
        "transformer.",
        "base_model.model.",
        "diffusion_model.transformer.",
        "",
    ] {
        let adapter = load(&dir.write(
            "peft.safetensors",
            &pair(
                &format!("{prefix}{Q}"),
                ".lora_A.weight",
                ".lora_B.weight",
                2,
                8,
                8,
            ),
        ));
        assert_eq!(adapter.format(), "peft");
        assert_eq!(adapter.patches().len(), 1);
        let patch = &adapter.patches()[0];
        assert_eq!(patch.target, Q_TARGET);
        assert_eq!((patch.rows, patch.cols, patch.rank), (8, 8, 2));
        assert_eq!((patch.first_row, patch.scale), (0, 1.0));
        assert_eq!(patch.down.as_ref().unwrap().shape, [2, 8]);
        assert_eq!(patch.up.as_ref().unwrap().shape, [8, 2]);
        assert!(patch.diff.is_none() && patch.magnitude.is_none());
        let values = patch.down.as_ref().unwrap().floats(0, 16).unwrap();
        for (i, value) in values.iter().enumerate() {
            assert_eq!(*value, 0.25 * ((i % 7) as i32 - 3) as f32);
        }
        assert_eq!((adapter.min_rank(), adapter.max_rank()), (2, 2));
    }

    // Other layouts, one per file.
    for (down, up, format) in [
        (
            ".lora_A.default.weight",
            ".lora_B.default.weight",
            "peft-default",
        ),
        (".lora_A", ".lora_B", "peft-bare"),
        (".lora_down", ".lora_up", "down-up-bare"),
        (".lora.down.weight", ".lora.up.weight", "diffusers-legacy"),
        (".lora_down.weight", ".lora_up.weight", "down-up"),
    ] {
        let adapter = load(&dir.write(
            "layout.safetensors",
            &pair_typed(Q, down, up, 3, 8, 8, "F32"),
        ));
        assert_eq!(adapter.format(), format);
        assert_eq!(adapter.patches().len(), 1);
        assert_eq!(adapter.patches()[0].rank, 3);
        assert_eq!(
            adapter.patches()[0].down.as_ref().unwrap().dtype,
            Dtype::F32
        );
    }

    // Dotted lora_down/up + alpha (BF16 and F32 scalars).
    let mut tensors = join(&[
        pair(
            &format!("diffusion_model.{Q}"),
            ".lora_down.weight",
            ".lora_up.weight",
            4,
            8,
            8,
        ),
        pair(
            "diffusion_model.transformer_blocks.1.attn.to_k",
            ".lora_down.weight",
            ".lora_up.weight",
            2,
            8,
            8,
        ),
    ]);
    tensors.push(typed(
        &format!("diffusion_model.{Q}.alpha"),
        &[],
        "BF16",
        -2.0,
    ));
    tensors.push(typed(
        "diffusion_model.transformer_blocks.1.attn.to_k.alpha",
        &[1],
        "F32",
        -1.0,
    ));
    let adapter = load(&dir.write("alpha.safetensors", &tensors));
    assert_eq!(adapter.format(), "down-up+alpha");
    assert_eq!(find(&adapter, Q_TARGET).scale, 6.0 / 4.0);
    assert_eq!(
        find(
            &adapter,
            "transformer.transformer_blocks.1.attn.to_k.weight"
        )
        .scale,
        3.0 / 2.0
    );
    assert_eq!((adapter.min_rank(), adapter.max_rank()), (2, 4));
}

#[test]
fn kohya_fused_gate_up_and_global_modules() {
    let dir = Directory::new("kohya");
    let mut tensors = join(&[
        pair(
            "lora_unet_transformer_blocks_0_attn_to_out_0",
            ".lora_down.weight",
            ".lora_up.weight",
            2,
            8,
            8,
        ),
        pair(
            "lora_unet_transformer_blocks_1_img_mlp_gate_up",
            ".lora_down.weight",
            ".lora_up.weight",
            2,
            24,
            8,
        ),
        pair(
            "lora_unet_time_text_embed_timestep_embedder_linear_1",
            ".lora_down.weight",
            ".lora_up.weight",
            2,
            8,
            6,
        ),
    ]);
    tensors.push(typed(
        "lora_unet_transformer_blocks_1_img_mlp_gate_up.alpha",
        &[],
        "F32",
        -1.0,
    ));
    let adapter = load(&dir.write("kohya.safetensors", &tensors));
    assert_eq!(adapter.format(), "kohya+alpha+gate_up");
    assert_eq!(adapter.patches().len(), 4);
    let out = find(
        &adapter,
        "transformer.transformer_blocks.0.attn.to_out.0.weight",
    );
    assert_eq!((out.rank, out.scale), (2, 1.0));
    let gate = find(
        &adapter,
        "transformer.transformer_blocks.1.img_mlp.gate_layer.weight",
    );
    let proj = find(
        &adapter,
        "transformer.transformer_blocks.1.img_mlp.proj.weight",
    );
    assert_eq!((gate.rows, gate.cols, gate.first_row), (12, 8, 0));
    assert_eq!((proj.rows, proj.cols, proj.first_row), (12, 8, 12));
    assert_eq!((gate.scale, proj.scale), (1.5, 1.5));
    let (gate_up, proj_up) = (gate.up.as_ref().unwrap(), proj.up.as_ref().unwrap());
    assert!(gate_up.same_data(proj_up));
    assert_eq!(gate_up.shape, [24, 2]);
    let time = find(
        &adapter,
        "transformer.time_text_embed.timestep_embedder.linear_1.weight",
    );
    assert_eq!((time.rows, time.cols), (8, 6));
}

#[test]
fn diffs_dora_and_metadata() {
    let dir = Directory::new("diffs");
    // Diffs (2-D, 1-D) mixed with pairs of different ranks; F16 tensors.
    let mut tensors = join(&[
        pair_typed(
            "diffusion_model.modulation.1",
            ".lora_down.weight",
            ".lora_up.weight",
            3,
            32,
            8,
            "F16",
        ),
        pair_typed(
            "diffusion_model.norm_out.linear",
            ".lora_down.weight",
            ".lora_up.weight",
            1,
            8,
            8,
            "F16",
        ),
    ]);
    tensors.push(typed(
        "diffusion_model.modulation.1.alpha",
        &[],
        "F16",
        -1.0,
    ));
    tensors.push(typed("diffusion_model.img_in.diff", &[8, 4], "F16", 0.25));
    tensors.push(typed(
        "diffusion_model.transformer_blocks.0.attn.norm_q.diff",
        &[4],
        "F16",
        0.25,
    ));
    tensors.push(tensor("diffusion_model.txt_in.text_norm.diff", &[8]));
    let adapter = load(&dir.write("diff.safetensors", &tensors));
    assert_eq!(adapter.format(), "down-up+alpha+diff");
    assert_eq!(adapter.patches().len(), 5);
    let modulation = find(&adapter, "transformer.modulation.1.weight");
    assert_eq!((modulation.scale, modulation.rows), (1.0, 32));
    let img = find(&adapter, "transformer.img_in.weight");
    assert!(img.rank == 0 && img.diff.is_some() && img.down.is_none());
    assert_eq!((img.rows, img.cols, img.scale), (8, 4, 1.0));
    let norm = find(
        &adapter,
        "transformer.transformer_blocks.0.attn.norm_q.weight",
    );
    assert_eq!((norm.rows, norm.cols), (4, 1));
    let diff = norm.diff.as_ref().unwrap();
    assert_eq!(diff.shape.len(), 1);
    assert_eq!(diff.floats(1, 3).unwrap(), [-0.5, -0.25, 0.0]);
    assert!(diff.floats(2, 3).is_err());
    assert_eq!((adapter.min_rank(), adapter.max_rank()), (1, 3));

    // DoRA [out,1], including gate_up.
    let mut tensors = join(&[
        pair(Q, ".lora_A.weight", ".lora_B.weight", 2, 8, 8),
        pair(
            "transformer_blocks.0.img_mlp.gate_up",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            24,
            8,
        ),
    ]);
    tensors.push(tensor(&format!("{Q}.dora_scale"), &[8, 1]));
    tensors.push(tensor(
        "transformer_blocks.0.img_mlp.gate_up.dora_scale",
        &[24],
    ));
    let adapter = load(&dir.write("dora.safetensors", &tensors));
    assert_eq!(adapter.format(), "peft+dora+gate_up");
    assert_eq!(
        find(&adapter, Q_TARGET).magnitude.as_ref().unwrap().shape,
        [8, 1]
    );
    let proj = find(
        &adapter,
        "transformer.transformer_blocks.0.img_mlp.proj.weight",
    );
    assert!(proj.magnitude.is_some() && proj.first_row == 12);

    // diffusers metadata alpha, and rslora.
    let tensors = pair(Q, ".lora_A.weight", ".lora_B.weight", 4, 8, 8);
    let adapter = load(&dir.write_meta(
        "meta.safetensors",
        &tensors,
        r#"{"lora_adapter_metadata":"{\"transformer.lora_alpha\": 8, \"transformer.alpha_pattern\": {}, \"transformer.r\": 4}","ss_network_alpha":"1"}"#,
    ));
    assert_eq!(adapter.format(), "peft+metadata-alpha");
    assert_eq!(adapter.patches()[0].scale, 2.0);
    let rslora = load(&dir.write_meta(
        "rslora.safetensors",
        &tensors,
        r#"{"lora_adapter_metadata":"{\"lora_alpha\": 8, \"use_rslora\": true}"}"#,
    ));
    assert_eq!(rslora.patches()[0].scale, 4.0);
    // A module's .alpha wins over metadata.
    let mut with_alpha = tensors.clone();
    with_alpha.push(typed(&format!("{Q}.alpha"), &[], "F32", -1.0));
    let both = load(&dir.write_meta(
        "both.safetensors",
        &with_alpha,
        r#"{"lora_adapter_metadata":"{\"transformer.lora_alpha\": 8}"}"#,
    ));
    assert_eq!(both.format(), "peft+alpha");
    assert_eq!(both.patches()[0].scale, 0.75);

    // stable-diffusion.cpp's `.scale` is the scale itself and wins over
    // alpha.
    let mut tensors = pair(Q, ".lora_down.weight", ".lora_up.weight", 4, 8, 8);
    tensors.push(typed(&format!("{Q}.scale"), &[], "F32", -0.25));
    tensors.push(typed(&format!("{Q}.alpha"), &[], "F32", -2.0));
    let adapter = load(&dir.write("scale.safetensors", &tensors));
    assert_eq!(adapter.format(), "down-up+scale");
    assert_eq!(find(&adapter, Q_TARGET).scale, 0.75);
}

#[test]
fn rejections_name_the_offending_key() {
    let dir = Directory::new("rejections");
    // A file shorter than the header length prefix maps but is rejected.
    let short = dir.0.join("short.safetensors");
    std::fs::write(&short, b"abcd").unwrap();
    rejects(
        &short,
        "invalid safetensors file: shorter than the 8-byte header length",
    );

    let q = pair(Q, ".lora_A.weight", ".lora_B.weight", 2, 8, 8);
    let file = |tensors: &[Tensor]| dir.write("r.safetensors", tensors);
    let with_q = |extra: Vec<Tensor>| file(&join(&[q.clone(), extra]));
    rejects(
        &with_q(vec![tensor("lora_unet_x.lokr_w1", &[2, 2])]),
        "lora_unet_x.lokr_w1: LyCORIS",
    );
    rejects(
        &file(&pair(
            "lora_te1_text_model_encoder_layers_0_mlp_fc1",
            ".lora_down.weight",
            ".lora_up.weight",
            2,
            8,
            8,
        )),
        "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight: text-encoder",
    );
    rejects(
        &file(&pair(
            "transformer_blocks.2.attn.to_q",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            8,
            8,
        )),
        "transformer_blocks.2.attn.to_q.lora_A.weight: block 2 does not exist",
    );
    rejects(
        &file(&pair(
            "lora_unet_transformer_blocks_59_attn_to_q",
            ".lora_down.weight",
            ".lora_up.weight",
            2,
            8,
            8,
        )),
        "block 59 does not exist",
    );
    rejects(
        &file(&pair(
            "transformer_blocks.0.img_mod.1",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            8,
            8,
        )),
        "img_mod.1.lora_A.weight: not a Qwen-Image-2.1 transformer module",
    );
    rejects(
        &file(&pair(
            "diffusion_model.double_blocks.0.img_attn.qkv",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            8,
            8,
        )),
        "double_blocks.0.img_attn.qkv.lora_A.weight: not a Qwen-Image-2.1",
    );
    rejects(
        &with_q(vec![tensor(
            "transformer_blocks.0.attn.norm_q.weight",
            &[4],
        )]),
        "transformer_blocks.0.attn.norm_q.weight: unsupported adapter tensor (full replacement",
    );
    rejects(
        &file(&[
            tensor(&format!("{Q}.lora_A.weight"), &[2, 8, 1]),
            tensor(&format!("{Q}.lora_B.weight"), &[8, 2]),
        ]),
        "to_q.lora_A.weight: lora_down must be 2-D",
    );
    rejects(
        &with_q(vec![tensor("transformer_blocks.0.attn.to_k.diff_b", &[8])]),
        "to_k.diff_b: bias deltas",
    );
    rejects(
        &with_q(vec![tensor("transformer.crepa_projector.0.bias", &[8])]),
        "crepa_projector.0.bias: unsupported bias tensor",
    );
    rejects(
        &file(&pair(Q, ".lora_A.weight", ".lora_B.weight", 2, 8, 6)),
        "to_q.lora_B.weight: shape [8,2] x [2,6] does not match base",
    );
    rejects(
        &file(&[
            tensor(&format!("{Q}.lora_A.weight"), &[2, 8]),
            tensor(&format!("{Q}.lora_B.weight"), &[8, 3]),
        ]),
        "to_q.lora_B.weight: rank mismatch",
    );
    rejects(
        &file(&[tensor(&format!("{Q}.lora_A.weight"), &[2, 8])]),
        "to_q.lora_A.weight: lora_down without lora_up",
    );
    rejects(
        &with_q(vec![tensor("transformer_blocks.0.attn.to_k.alpha", &[])]),
        "to_k.alpha: alpha/dora_scale without a pair",
    );
    rejects(
        &with_q(vec![tensor(&format!("{Q}.dora_scale"), &[1, 8])]),
        "to_q.dora_scale: input-axis dora_scale is unsupported",
    );
    rejects(
        &with_q(vec![typed(
            "transformer_blocks.0.attn.to_k.diff",
            &[8, 8],
            "F32",
            f32::NAN,
        )]),
        "to_k.diff: non-finite value",
    );
    rejects(
        &with_q(vec![typed(&format!("{Q}.alpha"), &[], "F16", 1e30)]),
        "to_q.alpha: non-finite value",
    );
    rejects(
        &file(&[
            typed(&format!("{Q}.lora_A.weight"), &[2, 8], "F64", 0.25),
            tensor(&format!("{Q}.lora_B.weight"), &[8, 2]),
        ]),
        "to_q.lora_A.weight: unsupported adapter dtype F64",
    );
    // The reader accepts a tensor without elements; an adapter rejects it.
    rejects(
        &with_q(vec![tensor(
            "transformer_blocks.0.attn.to_k.lora_A.weight",
            &[0, 8],
        )]),
        "to_k.lora_A.weight: tensor has no elements",
    );
    rejects(
        &dir.write_with("r.safetensors", &q, "", 2, 0),
        "data_offsets end past the payload",
    );
    rejects(
        &dir.write_with("r.safetensors", &q, "", 0, 1 << 40),
        "invalid safetensors header: length is above 32 MiB",
    );
    rejects(
        &file(&pair(
            "transformer_blocks.0.img_mlp.gate_up",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            36,
            8,
        )),
        "gate_up.lora_B.weight: shape [36,2] x [2,8] does not match base [12,8] (fused gate_up \
         needs 2x rows)",
    );
    rejects(
        &with_q(pair(
            &format!("transformer.{Q}"),
            ".lora_A",
            ".lora_B",
            2,
            8,
            8,
        )),
        "transformer.transformer_blocks.0.attn.to_q.lora_A: duplicate adapter tensor",
    );
    rejects(
        &file(&join(&[
            pair(
                "transformer_blocks.0.img_mlp.gate_up",
                ".lora_A.weight",
                ".lora_B.weight",
                2,
                24,
                8,
            ),
            pair(
                "transformer_blocks.0.img_mlp.proj",
                ".lora_A.weight",
                ".lora_B.weight",
                2,
                12,
                8,
            ),
        ])),
        "img_mlp.proj.weight is patched by several modules",
    );
    rejects(
        &dir.write_meta(
            "r.safetensors",
            &q,
            r#"{"lora_adapter_metadata":"{\"transformer.alpha_pattern\": {\"to_q\": 4}}"}"#,
        ),
        "__metadata__: alpha_pattern is unsupported",
    );
    rejects(
        &with_q(vec![tensor(&format!("{Q}.diff"), &[8, 8])]),
        "to_q.diff: both a low-rank pair and a diff",
    );
    rejects(
        &file(&pair(
            "transformer_blocks.0.attn.norm_q",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            4,
            1,
        )),
        "norm_q.lora_A.weight: low-rank pair on a 1-D tensor",
    );
    rejects(
        &with_q(vec![tensor("transformer_blocks.0.attn.to_k.scale", &[])]),
        "to_k.scale: alpha/dora_scale without a pair",
    );
}

/// The shared parser with a fused-base schema (MiniMax H3 style): to_q/k/v
/// patch row thirds of one qkv tensor, and ff.net.0.proj stores [value,
/// gate] while the base stores [gate, value].
#[test]
fn fused_base_schema() {
    let dir = Directory::new("fused");
    let slice = |target: &str, base_row, rows| Slice {
        target: target.to_owned(),
        base_row,
        rows,
    };
    let schema = |modules: BTreeMap<String, Vec<Slice>>| Schema {
        base: Box::new(|name: &str| match name {
            "blocks.0.attn.qkv_proj.weight" => vec![24, 8],
            "blocks.0.mlp.fc1.weight" => vec![16, 8],
            _ => Vec::new(),
        }),
        modules,
        prefixes: vec!["diffusion_model.".to_owned()],
        unknown: None,
    };
    let mut modules = BTreeMap::new();
    modules.insert(
        "blocks.0.attn.to_q".to_owned(),
        vec![slice("blocks.0.attn.qkv_proj.weight", 0, 8)],
    );
    modules.insert(
        "blocks.0.attn.to_k".to_owned(),
        vec![slice("blocks.0.attn.qkv_proj.weight", 8, 8)],
    );
    modules.insert(
        "blocks.0.attn.to_v".to_owned(),
        vec![slice("blocks.0.attn.qkv_proj.weight", 16, 8)],
    );
    modules.insert(
        "blocks.0.ff.net.0.proj".to_owned(),
        vec![
            slice("blocks.0.mlp.fc1.weight", 8, 8),
            slice("blocks.0.mlp.fc1.weight", 0, 8),
        ],
    );
    let mut tensors = join(&[
        pair(
            "diffusion_model.blocks.0.attn.to_k",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            8,
            8,
        ),
        pair(
            "blocks.0.ff.net.0.proj",
            ".lora_A.weight",
            ".lora_B.weight",
            2,
            16,
            8,
        ),
    ]);
    tensors.push(tensor("blocks.0.attn.to_v.diff", &[8, 8]));
    tensors.push(tensor("blocks.0.ff.net.0.proj.dora_scale", &[16, 1]));
    let adapter = Adapter::load(
        &dir.write("fused.safetensors", &tensors),
        &schema(modules.clone()),
    )
    .unwrap();
    assert_eq!(adapter.format(), "peft+diff+dora+proj");
    let p = adapter.patches();
    assert_eq!(p.len(), 4);
    // Sorted by target, then base row.
    assert_eq!(p[0].target, "blocks.0.attn.qkv_proj.weight");
    assert_eq!(
        (p[0].base_row, p[0].rows, p[0].first_row, p[0].rank),
        (8, 8, 0, 2)
    );
    assert!(p[1].base_row == 16 && p[1].diff.is_some() && p[1].first_row == 0);
    assert_eq!(p[2].target, "blocks.0.mlp.fc1.weight");
    assert!(p[2].base_row == 0 && p[2].first_row == 8 && p[2].magnitude.is_some());
    assert_eq!((p[3].base_row, p[3].first_row, p[3].cols), (8, 0, 8));

    let rejects = |path: PathBuf, modules: BTreeMap<String, Vec<Slice>>, expected: &str| {
        let error = Adapter::load(&path, &schema(modules)).unwrap_err();
        assert!(
            error.message().contains(expected),
            "{} (expected {expected})",
            error.message()
        );
    };
    let mut overlap = modules.clone();
    overlap.insert(
        "blocks.0.attn.to_k".to_owned(),
        vec![slice("blocks.0.attn.qkv_proj.weight", 4, 8)],
    );
    rejects(
        dir.write(
            "overlap.safetensors",
            &join(&[
                pair("blocks.0.attn.to_q", ".lora_A", ".lora_B", 2, 8, 8),
                pair("blocks.0.attn.to_k", ".lora_A", ".lora_B", 2, 8, 8),
            ]),
        ),
        overlap,
        "qkv_proj.weight is patched by several modules",
    );
    rejects(
        dir.write(
            "unknown.safetensors",
            &pair("blocks.0.attn.to_out", ".lora_A", ".lora_B", 2, 8, 8),
        ),
        modules.clone(),
        "not a transformer module of this model",
    );
    rejects(
        dir.write(
            "rows.safetensors",
            &pair("blocks.0.ff.net.0.proj", ".lora_A", ".lora_B", 2, 8, 8),
        ),
        modules,
        "(fused proj needs 2x rows)",
    );
}
