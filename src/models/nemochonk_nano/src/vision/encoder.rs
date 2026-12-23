//! The image encoder on the device (`vision/nemochonk_vision_encoder.hip`):
//! a patch projection, 30 blocks of attention with 2-D RoPE and a gated MLP,
//! then the 2 x 2 merge and the adapter to the text model's width. BF16
//! throughout, as Mistral's vLLM fork runs it; products accumulate in FP32.

use std::sync::{Mutex, PoisonError};

use gufo_core::image::Image;
use gufo_hip::blas::{AlgoPolicy, Blas, BlasLt, Heuristic, Layout, MatmulShape, Op};
use gufo_hip::{Bf16, DeviceBuffer, DeviceSlice, DeviceSliceMut, Launch, Stream};
use gufo_nemochonk_nano_kernels as k;

use super::cache::ImageRows;
use super::image::{ImageGrid, MAX_IMAGE_SIZE, PATCH_SIZE, preprocess};
use super::projector::{
    self, ADAPTER_IN, ADAPTER_OUT, FFN, HEADS, HIDDEN, LAYERS, MERGE_DIM, MERGER, OUT, OUT_NORM,
    PATCH, PATCH_DIM, PRE_NORM, Projector, ROPE_BASE, layer_tensor,
};
use crate::error::{Error, Result, launched};

/// Rotary pairs of a head: half follow the patch's row, half its column.
const PAIRS: usize = HIDDEN / HEADS / 2;
/// Positions a side of the RoPE tables: patches of the largest image.
const POSITIONS: usize = MAX_IMAGE_SIZE / PATCH_SIZE;
/// Floats a position has in a table: 32 (cos, sin) pairs.
const POSITION_FLOATS: usize = PAIRS;
/// Patches a launch of the attention takes at a time.
const QUERY_TILE: usize = 128;

type Matrix = DeviceBuffer<Bf16>;

struct Layer {
    /// `[q | k | v][2048]`.
    qkv: Matrix,
    out: Matrix,
    /// `[gate | up][2048]`.
    gate_up: Matrix,
    down: Matrix,
    norm1: DeviceBuffer<f32>,
    norm2: DeviceBuffer<f32>,
}

struct Weights {
    patch: Matrix,
    pre_norm: DeviceBuffer<f32>,
    layers: Vec<Layer>,
    out_norm: DeviceBuffer<f32>,
    merger: Matrix,
    adapter_in: Matrix,
    adapter_out: Matrix,
    /// `[110][32]` (cos, sin) by patch row and by patch column.
    rope_rows: DeviceBuffer<f32>,
    rope_cols: DeviceBuffer<f32>,
}

/// The first of hipBLASLt's algorithms that needs no workspace: the same in
/// every process of a hipBLASLt build, so an image's rows do not change
/// between them. Timing the candidates gains about 10% but picks by noise.
struct FirstAlgorithm;

impl AlgoPolicy for FirstAlgorithm {
    fn choose(&self, ranked: &[Heuristic], capacity: usize) -> Option<usize> {
        ranked.iter().position(|result| result.is_usable(capacity))
    }

    fn resolve_names(&self) -> bool {
        false
    }
}

/// BF16 products: hipBLASLt runs these shapes at 33 to 41 TFLOPS where
/// hipBLAS reaches 20 to 27, which serves shapes hipBLASLt has no algorithm
/// for.
struct Products {
    lt: Option<BlasLt>,
    blas: Blas,
}

impl Products {
    /// `y[rows][out] = x[rows][in] W^T` for `w[out][in]` (`Gemm`).
    fn run(
        &mut self,
        stream: &Stream,
        w: &Matrix,
        x: DeviceSlice<'_, Bf16>,
        mut y: DeviceSliceMut<'_, Bf16>,
        (rows, out, input): (usize, usize, usize),
    ) -> Result<()> {
        let w = w.slice(0..out * input);
        if let Some(lt) = &mut self.lt {
            let shape = MatmulShape {
                trans_a: Some(Op::T),
                trans_b: None,
                a: Layout::new(input, out, input),
                b: Layout::new(input, rows, input),
                c: Layout::new(out, rows, out),
                batch: None,
            };
            let launch = lt.matmul(stream, &shape, w, x, y.reborrow(), &FirstAlgorithm)?;
            if launch == Launch::Launched {
                return Ok(());
            }
        }
        Ok(self.blas.gemm(stream, Op::T, Op::N, out, rows, input, w, input, x, input, y, out)?)
    }
}

struct Device {
    products: Products,
    weights: Weights,
    stream: Stream,
}

/// `VisionEncoder`: encodes one image at a time, on a stream of its own.
pub struct VisionEncoder {
    weight_bytes: usize,
    device: Mutex<Device>,
}

/// Values the buffers of one encode hold (`Scratch`).
struct Scratch {
    /// Patches, and whole query tiles of them.
    patches: usize,
    padded: usize,
    pixels: usize,
    hidden: usize,
    /// The input of a block's layers.
    norm: usize,
    /// The fused q, k and v, or gate and up; the adapter's rows.
    wide: usize,
    /// q, k and vt, one after the other.
    split: usize,
    /// The attention's output, the merged patches.
    attention: usize,
    merged: usize,
}

impl Scratch {
    fn new(grid: ImageGrid) -> Self {
        let (patches, merged) = (grid.patches(), grid.embeddings());
        let padded = patches.next_multiple_of(QUERY_TILE);
        Self {
            patches,
            padded,
            pixels: patches * PATCH_DIM,
            hidden: patches * HIDDEN,
            norm: patches * FFN,
            wide: patches * 2 * FFN,
            split: 3 * padded * HIDDEN,
            attention: patches * HIDDEN,
            merged: merged * HIDDEN,
        }
    }

    fn bytes(&self) -> usize {
        let halves =
            self.hidden + self.norm + self.wide + self.split + self.attention + self.merged;
        self.pixels * size_of::<f32>() + halves * size_of::<Bf16>()
    }
}

/// The projector's tensors on their way to the device.
struct Loader<'a> {
    projector: &'a Projector,
    gguf: gufo_core::gguf::Gguf<'a>,
    stream: &'a Stream,
}

impl Loader<'_> {
    fn bytes(&self, name: &str) -> Result<&[u8]> {
        self.projector.bytes(&self.gguf, name).map_err(Error::Failed)
    }

    /// BF16 tensors one after the other (`UploadBf16`).
    fn matrix(&self, names: &[&str]) -> Result<Matrix> {
        let parts = names.iter().map(|name| self.bytes(name)).collect::<Result<Vec<_>>>()?;
        let len = parts.iter().map(|part| part.len() / size_of::<Bf16>()).sum();
        let mut out = self.stream.alloc_persistent::<Bf16>(len)?;
        let mut at = 0;
        for part in parts {
            let end = at + part.len() / size_of::<Bf16>();
            self.stream.upload_bytes(part, out.slice_mut(at..end))?;
            at = end;
        }
        Ok(out)
    }

    /// An F32 tensor of BF16 values as BF16 (`NarrowF32`).
    fn narrowed(&self, name: &str) -> Result<Matrix> {
        let (values, _) = self.bytes(name)?.as_chunks::<4>();
        let values: Vec<Bf16> =
            values.iter().map(|&bytes| Bf16::from_f32(f32::from_le_bytes(bytes))).collect();
        self.upload(&values)
    }

    fn floats(&self, name: &str) -> Result<DeviceBuffer<f32>> {
        let bytes = self.bytes(name)?;
        let mut out = self.stream.alloc_persistent::<f32>(bytes.len() / size_of::<f32>())?;
        self.stream.upload_bytes(bytes, out.as_mut_slice())?;
        Ok(out)
    }

    fn upload<T: gufo_hip::DeviceCopy>(&self, values: &[T]) -> Result<DeviceBuffer<T>> {
        let mut out = self.stream.alloc_persistent::<T>(values.len())?;
        self.stream.upload(values, out.as_mut_slice())?;
        Ok(out)
    }

    fn layer(&self, layer: usize) -> Result<Layer> {
        let name = |name: &str| layer_tensor(layer, name);
        Ok(Layer {
            qkv: self.matrix(&[&name("attn_q"), &name("attn_k"), &name("attn_v")])?,
            out: self.matrix(&[&name("attn_out")])?,
            gate_up: self.matrix(&[&name("ffn_gate"), &name("ffn_up")])?,
            down: self.matrix(&[&name("ffn_down")])?,
            norm1: self.floats(&name("ln1"))?,
            norm2: self.floats(&name("ln2"))?,
        })
    }

    fn weights(&self) -> Result<Weights> {
        let layers = (0..LAYERS).map(|layer| self.layer(layer)).collect::<Result<_>>()?;
        let [rope_rows, rope_cols] = rope_tables();
        Ok(Weights {
            patch: self.narrowed(PATCH)?,
            pre_norm: self.floats(PRE_NORM)?,
            layers,
            out_norm: self.floats(OUT_NORM)?,
            merger: self.narrowed(MERGER)?,
            adapter_in: self.matrix(&[ADAPTER_IN])?,
            adapter_out: self.matrix(&[ADAPTER_OUT])?,
            rope_rows: self.upload(&rope_rows)?,
            rope_cols: self.upload(&rope_cols)?,
        })
    }
}

/// The (cos, sin) pairs of a patch's row and of its column, 32 a position
/// (`precompute_freqs_cis_2d`): rows take the even frequencies, columns the
/// odd ones.
fn rope_tables() -> [Vec<f32>; 2] {
    [0, 1].map(|first| {
        let frequency = |j: usize| {
            let exponent = (2 * (2 * j + first)) as f32 / (2 * PAIRS) as f32;
            1.0 / ROPE_BASE.powf(exponent)
        };
        let mut table = Vec::with_capacity(POSITIONS * POSITION_FLOATS);
        for position in 0..POSITIONS {
            for j in 0..PAIRS / 2 {
                let angle = position as f32 * frequency(j);
                table.extend([angle.cos(), angle.sin()]);
            }
        }
        table
    })
}

impl VisionEncoder {
    /// Copies the projector's weights to the device (`Upload`).
    pub fn new(projector: &Projector) -> Result<Self> {
        let stream = Stream::new()?;
        let products = Products {
            lt: BlasLt::new(&stream, 0).ok(),
            // The C++ handle keeps hipBLAS's default atomics mode.
            blas: Blas::with_default_atomics(&stream)?,
        };
        let gguf = projector.parse().map_err(Error::Failed)?;
        let tables = 2 * POSITIONS * POSITION_FLOATS * size_of::<f32>();
        let weight_bytes = projector::tensor_bytes(&gguf) + tables;
        let weights = Loader { projector, gguf, stream: &stream }.weights()?;
        Ok(Self { weight_bytes, device: Mutex::new(Device { products, weights, stream }) })
    }

    /// Device bytes of the weights.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Device bytes an encode of `grid` takes beside the weights
    /// (`ScratchBytes`).
    pub fn scratch_bytes(grid: ImageGrid) -> usize {
        Scratch::new(grid).bytes()
    }

    /// The rows of `image`, one per token of `grid` in reading order.
    pub fn encode(&self, image: &Image, grid: ImageGrid) -> Result<ImageRows> {
        self.encode_pixels(&preprocess(image, grid), grid)
    }

    /// The rows of preprocessed pixels, `[3][height][width]` (`Encode`).
    pub fn encode_pixels(&self, pixels: &[f32], grid: ImageGrid) -> Result<ImageRows> {
        let mut device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        device.encode(pixels, grid)
    }
}

impl Device {
    fn encode(&mut self, pixels: &[f32], grid: ImageGrid) -> Result<ImageRows> {
        let Self { products, weights: w, stream } = self;
        let stream = &*stream;
        let sizes = Scratch::new(grid);
        let (n, padded, merged) = (sizes.patches, sizes.padded, grid.embeddings());
        let (cols, rows) = (grid.patch_cols() as u32, grid.patch_rows() as u32);
        let count = n as u32;

        let mut px = stream.alloc_persistent::<f32>(sizes.pixels)?;
        let mut hidden = stream.alloc_persistent::<Bf16>(sizes.hidden)?;
        let mut norm = stream.alloc_persistent::<Bf16>(sizes.norm)?;
        let mut wide = stream.alloc_persistent::<Bf16>(sizes.wide)?;
        let mut split = stream.alloc_persistent::<Bf16>(sizes.split)?;
        let mut attention = stream.alloc_persistent::<Bf16>(sizes.attention)?;
        let mut merge = stream.alloc_persistent::<Bf16>(sizes.merged)?;
        let mut out = stream.alloc_persistent::<f32>(merged * OUT)?;

        stream.upload(pixels, px.as_mut_slice())?;
        // Keys past the patches are read, though masked.
        stream.fill_bytes(split.as_mut_slice(), 0)?;
        let row = |width: usize| 0..n * width;

        // The patch projection and the norms before the first block.
        let patches = norm.slice_mut(row(PATCH_DIM));
        launched(k::vision_patchify(stream, px.as_slice(), cols, rows, patches))?;
        let shape = (n, HIDDEN, PATCH_DIM);
        let x = norm.slice(row(PATCH_DIM));
        products.run(stream, &w.patch, x, attention.as_mut_slice(), shape)?;
        launched(k::vision_rms_norm(
            stream,
            attention.as_slice(),
            w.pre_norm.as_slice(),
            hidden.as_mut_slice(),
            count,
        ))?;
        let first = w.layers.first().map_or(&w.out_norm, |layer| &layer.norm1);
        launched(k::vision_rms_norm(
            stream,
            hidden.as_slice(),
            first.as_slice(),
            norm.slice_mut(row(HIDDEN)),
            count,
        ))?;

        for (il, layer) in w.layers.iter().enumerate() {
            // Attention of the normed rows in `norm`.
            let x = norm.slice(row(HIDDEN));
            let qkv = wide.slice_mut(row(3 * HIDDEN));
            products.run(stream, &layer.qkv, x, qkv, (n, 3 * HIDDEN, HIDDEN))?;
            let (mut q, kv) = split.as_mut_slice().split_at(padded * HIDDEN);
            let (mut key, mut vt) = kv.split_at(padded * HIDDEN);
            launched(k::vision_qkv_rope(
                stream,
                wide.slice(row(3 * HIDDEN)),
                w.rope_rows.slice(0..rows as usize * POSITION_FLOATS),
                w.rope_cols.slice(0..cols as usize * POSITION_FLOATS),
                cols,
                rows,
                padded as u32,
                q.reborrow(),
                key.reborrow(),
                vt.reborrow(),
            ))?;
            launched(k::vision_attention(
                stream,
                q.as_const(),
                key.as_const(),
                vt.as_const(),
                attention.as_mut_slice(),
                count,
                padded as u32,
            ))?;
            let y = norm.slice_mut(row(HIDDEN));
            products.run(stream, &layer.out, attention.as_slice(), y, (n, HIDDEN, HIDDEN))?;

            // The residual, then the gated MLP of its normed rows.
            launched(k::vision_add_rms_norm_in_place(
                stream,
                hidden.as_mut_slice(),
                norm.slice_mut(row(HIDDEN)),
                layer.norm2.as_slice(),
                count,
            ))?;
            let x = norm.slice(row(HIDDEN));
            products.run(stream, &layer.gate_up, x, wide.as_mut_slice(), (n, 2 * FFN, HIDDEN))?;
            launched(k::vision_silu_mul(stream, wide.as_slice(), norm.as_mut_slice(), count))?;
            let y = attention.as_mut_slice();
            products.run(stream, &layer.down, norm.as_slice(), y, (n, HIDDEN, FFN))?;

            // The residual and the next block's norm, after the last block
            // the projector's.
            let next = w.layers.get(il + 1).map_or(&w.out_norm, |layer| &layer.norm1);
            launched(k::vision_add_rms_norm(
                stream,
                hidden.as_mut_slice(),
                attention.as_slice(),
                next.as_slice(),
                norm.slice_mut(row(HIDDEN)),
                count,
            ))?;
        }

        // The patch merger and the adapter.
        let x = norm.slice(row(HIDDEN));
        launched(k::vision_merge(stream, x, cols, rows, attention.as_mut_slice()))?;
        let y = merge.as_mut_slice();
        products.run(stream, &w.merger, attention.as_slice(), y, (merged, HIDDEN, MERGE_DIM))?;
        let values = merged * OUT;
        let (mut inner, y) = wide.as_mut_slice().split_at(values);
        let mut y = y.range(0..values);
        let shape = (merged, OUT, HIDDEN);
        products.run(stream, &w.adapter_in, merge.as_slice(), inner.reborrow(), shape)?;
        launched(k::vision_gelu_tanh(stream, inner.reborrow(), values))?;
        let shape = (merged, OUT, OUT);
        products.run(stream, &w.adapter_out, inner.as_const(), y.reborrow(), shape)?;
        launched(k::vision_widen(stream, y.as_const(), out.as_mut_slice(), values))?;
        // Waits: the scratch goes now.
        Ok(ImageRows { rows: out.freeze(stream)?, grid })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_tables_hold_the_frequencies_in_turn() {
        let [rows, cols] = rope_tables();
        assert_eq!((rows.len(), cols.len()), (110 * 64, 110 * 64));
        assert_eq!(rows[..2], [1.0, 0.0]);
        // Position 1: the lowest pair of the rows turns by 1, that of the
        // columns by 10000^(-2 / 128).
        assert_eq!(rows[64..66], [1f32.cos(), 1f32.sin()]);
        let angle = 1.0 / 10_000f32.powf(2.0 / 128.0);
        assert_eq!(cols[64..66], [angle.cos(), angle.sin()]);
    }

    #[test]
    fn the_largest_image_takes_under_a_gibibyte() {
        let sizes = Scratch::new(ImageGrid::MAX);
        assert_eq!((sizes.patches, sizes.padded), (12_100, 12_160));
        assert_eq!(sizes.bytes(), 735_449_280);
    }
}
