//! The mmproj file (`VisionEncoder::Open`): its metadata and tensors are
//! those of NemoChonk Nano's projector, or it is refused. No device work.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_core::gguf::{Gguf, Tensor};
use gufo_formats::GgmlType;
use gufo_hip::MappedFile;

use super::image::{MAX_IMAGE_SIZE, PATCH_SIZE, SPATIAL_MERGE};

pub(super) const LAYERS: usize = 30;
pub(super) const HIDDEN: usize = 2048;
pub(super) const FFN: usize = 6144;
pub(super) const HEADS: usize = 16;
/// Values of a patch: its RGB pixels.
pub(super) const PATCH_DIM: usize = 3 * PATCH_SIZE * PATCH_SIZE;
/// Values of the patches an image token merges.
pub(super) const MERGE_DIM: usize = HIDDEN * SPATIAL_MERGE * SPATIAL_MERGE;
/// Values of an output row: the text model's embedding width.
pub(super) const OUT: usize = 3072;
const EPS: f32 = 1e-5;
pub(super) const ROPE_BASE: f32 = 10_000.0;

/// The F32 tensors the encoder takes as BF16, as the checkpoint holds them:
/// the GGUF widened them.
pub(super) const PATCH: &str = "v.patch_embd.weight";
pub(super) const MERGER: &str = "mm.patch_merger.weight";
pub(super) const PRE_NORM: &str = "v.pre_ln.weight";
pub(super) const OUT_NORM: &str = "mm.input_norm.weight";
pub(super) const ADAPTER_IN: &str = "mm.1.weight";
pub(super) const ADAPTER_OUT: &str = "mm.2.weight";
/// Of the file's tensors the only one that stays on the host: the text model
/// embeds `[IMG_BREAK]` itself.
const UNUSED: &str = "v.token_embd.img_break";

/// A tensor's name in block `layer`.
pub(super) fn layer_tensor(layer: usize, name: &str) -> String {
    format!("v.blk.{layer}.{name}.weight")
}

/// The checked mmproj, mapped.
pub struct Projector {
    path: PathBuf,
    file: Arc<MappedFile>,
}

impl Projector {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file =
            MappedFile::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let projector = Self { path: path.to_owned(), file };
        check(&projector.parse()?).map_err(|why| format!("{}{why}", path.display()))?;
        Ok(projector)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn parse(&self) -> Result<Gguf<'_>, String> {
        Gguf::parse(self.file.bytes())
            .map_err(|e| format!("cannot open {}: {e}", self.path.display()))
    }

    /// A checked tensor's bytes.
    pub(super) fn bytes(&self, gguf: &Gguf<'_>, name: &str) -> Result<&[u8], String> {
        gguf.tensor(name)
            .and_then(|tensor| self.file.bytes().get(tensor.offset..)?.get(..tensor.bytes))
            .ok_or_else(|| format!("invalid vision tensor {name}"))
    }
}

/// Device bytes of the file's tensors (`weight_bytes`, without the position
/// tables).
pub(super) fn tensor_bytes(gguf: &Gguf<'_>) -> usize {
    let bytes = |tensor: &Tensor<'_>| {
        let wide = tensor.ty == GgmlType::F32 && ![PATCH, MERGER].contains(&tensor.name);
        tensor.elements() as usize * if wide { size_of::<f32>() } else { 2 }
    };
    gguf.tensors().iter().filter(|tensor| tensor.name != UNUSED).map(bytes).sum()
}

/// Whether `gguf` is the projector; why not, as the path's continuation.
fn check(gguf: &Gguf<'_>) -> Result<(), String> {
    let is = |key: &str, value: &str| gguf.string(key) == Some(value.as_bytes());
    if !is("general.architecture", "clip")
        || !is("clip.projector_type", "pixtral")
        || gguf.bool("clip.has_vision_encoder") != Some(true)
    {
        return Err(" is not a Pixtral (clip) vision projector".into());
    }
    let sizes = [
        ("projection_dim", OUT),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", FFN),
        ("block_count", LAYERS),
        ("attention.head_count", HEADS),
        ("patch_size", PATCH_SIZE),
        ("image_size", MAX_IMAGE_SIZE),
        ("spatial_merge_size", SPATIAL_MERGE),
    ];
    let expected = |&(key, value): &(&str, usize)| {
        gguf.u64(&format!("clip.vision.{key}")) == Some(value as u64)
    };
    if !sizes.iter().all(expected) || gguf.bool("clip.use_silu") != Some(true) {
        return Err(" is not NemoChonk Nano's vision projector".into());
    }
    let eps = gguf.f32("clip.vision.attention.layer_norm_epsilon");
    if !eps.is_some_and(|eps| (eps - EPS).abs() <= 1e-9)
        || gguf.f32("clip.rope.freq_base") != Some(ROPE_BASE)
    {
        return Err(": unexpected epsilon or RoPE base".into());
    }
    let require = |name: &str, shape: &[usize], ty: GgmlType| {
        let matches = |tensor: &Tensor<'_>| {
            tensor.ty == ty && tensor.dims.iter().map(|&n| n as usize).eq(shape.iter().copied())
        };
        match gguf.tensor(name) {
            Some(tensor) if matches(tensor) => Ok(()),
            _ => Err(format!(": invalid vision tensor {name}")),
        }
    };
    use GgmlType::{Bf16, F32};
    for layer in 0..LAYERS {
        let layers: [(&str, &[usize], GgmlType); 9] = [
            ("attn_q", &[HIDDEN, HIDDEN], Bf16),
            ("attn_k", &[HIDDEN, HIDDEN], Bf16),
            ("attn_v", &[HIDDEN, HIDDEN], Bf16),
            ("attn_out", &[HIDDEN, HIDDEN], Bf16),
            ("ffn_gate", &[HIDDEN, FFN], Bf16),
            ("ffn_up", &[HIDDEN, FFN], Bf16),
            ("ffn_down", &[FFN, HIDDEN], Bf16),
            ("ln1", &[HIDDEN], F32),
            ("ln2", &[HIDDEN], F32),
        ];
        for (name, shape, ty) in layers {
            require(&layer_tensor(layer, name), shape, ty)?;
        }
    }
    require(PATCH, &[PATCH_SIZE, PATCH_SIZE, 3, HIDDEN], F32)?;
    require(PRE_NORM, &[HIDDEN], F32)?;
    require(OUT_NORM, &[HIDDEN], F32)?;
    require(MERGER, &[MERGE_DIM, HIDDEN], F32)?;
    require(ADAPTER_IN, &[HIDDEN, OUT], Bf16)?;
    require(ADAPTER_OUT, &[OUT, OUT], Bf16)?;
    // A projector with biases is another model.
    match gguf.tensors().iter().find(|tensor| tensor.name.contains(".bias")) {
        Some(tensor) => Err(format!(": unexpected tensor {}", tensor.name)),
        None => Ok(()),
    }
}
