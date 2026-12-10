//! The text refiner over the prompt encoder's layer 50: the condition
//! projection (5120 → 5376, BF16), two refiner blocks (RMSNorm, QKV with
//! per-head q/k RMSNorm and no RoPE, full non-causal attention, the output
//! projection, RMSNorm and a SwiGLU MLP, each with its residual) and the
//! final RMSNorm. Each block's weights are loaded for it and released after.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.hip`
//! (`RefinerWeights`, `LoadRefinerBlock`, `RefineText`).
//!
//! Owner: WP4 (denoiser).

use std::time::Instant;

use gufo_hip::{Bf16, DeviceBuffer, DeviceSlice, DeviceSliceMut};
use gufo_minimax_h3_kernels as kernels;

use super::weights::{TensorSpec, require_tensors};
use super::{Setup, TEXT_CONDITION_WIDTH, milliseconds};
use crate::dit::{
    ATTENTION_HEADS, ATTENTION_WIDTH, FEED_FORWARD_SIZE, HEAD_DIMENSION, HIDDEN_SIZE, NORM_EPSILON,
};
use crate::runtime::{DType, Error, Result, hip_error};

/// One refiner block's weights (`RefinerWeights`), BF16.
struct RefinerWeights {
    norm1: DeviceBuffer<Bf16>,
    norm2: DeviceBuffer<Bf16>,
    qkv: DeviceBuffer<Bf16>,
    query_norm: DeviceBuffer<Bf16>,
    key_norm: DeviceBuffer<Bf16>,
    output: DeviceBuffer<Bf16>,
    fc1: DeviceBuffer<Bf16>,
    fc2: DeviceBuffer<Bf16>,
}

/// The refiner's activations, BF16.
struct Activations {
    hidden: DeviceBuffer<Bf16>,
    norm: DeviceBuffer<Bf16>,
    qkv: DeviceBuffer<Bf16>,
    query: DeviceBuffer<Bf16>,
    key: DeviceBuffer<Bf16>,
    value: DeviceBuffer<Bf16>,
    heads: DeviceBuffer<Bf16>,
    branch: DeviceBuffer<Bf16>,
    fc1: DeviceBuffer<Bf16>,
    activated: DeviceBuffer<Bf16>,
}

impl Setup<'_> {
    /// `LoadRefinerBlock`: block `block`'s eight tensors.
    fn load_refiner_block(&mut self, block: usize) -> Result<RefinerWeights> {
        let prefix = format!("token_refiner.blocks.{block}.");
        let name = |suffix: &str| format!("{prefix}{suffix}");
        let tensors = require_tensors(
            self.inventory,
            [
                TensorSpec::owned(name("norm1.weight"), DType::BFloat16, &[HIDDEN_SIZE]),
                TensorSpec::owned(name("norm2.weight"), DType::BFloat16, &[HIDDEN_SIZE]),
                TensorSpec::owned(
                    name("attn.qkv_proj.weight"),
                    DType::BFloat16,
                    &[ATTENTION_WIDTH * 3, HIDDEN_SIZE],
                ),
                TensorSpec::owned(name("attn.q_norm.weight"), DType::BFloat16, &[HEAD_DIMENSION]),
                TensorSpec::owned(name("attn.k_norm.weight"), DType::BFloat16, &[HEAD_DIMENSION]),
                TensorSpec::owned(
                    name("attn.out_proj.weight"),
                    DType::BFloat16,
                    &[HIDDEN_SIZE, ATTENTION_WIDTH],
                ),
                TensorSpec::owned(
                    name("mlp.fc1.weight"),
                    DType::BFloat16,
                    &[FEED_FORWARD_SIZE * 2, HIDDEN_SIZE],
                ),
                TensorSpec::owned(
                    name("mlp.fc2.weight"),
                    DType::BFloat16,
                    &[HIDDEN_SIZE, FEED_FORWARD_SIZE],
                ),
            ],
        )?;
        // LoadRefinerBlock loads through LoadTensor directly; RefineText adds
        // the block's bytes to the cumulative allocations afterwards.
        let mut loaded = Vec::with_capacity(tensors.len());
        for descriptor in tensors {
            loaded.push(super::weights::load_tensor::<Bf16>(
                self.inventory,
                descriptor,
                self.stream,
                &mut self.staging,
                self.cancel,
            )?);
        }
        self.telemetry.cumulative_allocation_bytes +=
            tensors.iter().map(|descriptor| descriptor.payload_bytes).sum::<u64>();
        let mut loaded = loaded.into_iter();
        let mut next =
            || loaded.next().ok_or_else(|| Error::runtime("MiniMax H3 refiner block load"));
        Ok(RefinerWeights {
            norm1: next()?,
            norm2: next()?,
            qkv: next()?,
            query_norm: next()?,
            key_norm: next()?,
            output: next()?,
            fc1: next()?,
            fc2: next()?,
        })
    }

    /// One BF16 GEMM of a refiner block: block 0 validates each plan
    /// (`Select`), block 1 reuses it (`Run`).
    #[allow(clippy::too_many_arguments)]
    fn refiner_gemm(
        &mut self,
        select: bool,
        weight: DeviceSlice<'_, Bf16>,
        input: DeviceSlice<'_, Bf16>,
        output: DeviceSliceMut<'_, Bf16>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let stream = self.stream;
        let gemm = self.gemm()?;
        if select {
            gemm.select(stream, weight, input, output, batch, rows, columns)
        } else {
            gemm.run(stream, weight, input, output, batch, rows, columns)
        }
    }

    /// `RefineText`: the refined text rows (BF16 bits, `text_rows · 5376`).
    pub(super) fn refine_text(&mut self, rows: usize, conditioning: &[u16]) -> Result<Vec<u16>> {
        let begin = Instant::now();
        let hidden_elements = rows * HIDDEN_SIZE;
        let attention_elements = rows * ATTENTION_WIDTH;
        let [condition_weight, condition_bias, final_norm] = require_tensors(
            self.inventory,
            [
                TensorSpec::new(
                    "condition_proj.weight",
                    DType::BFloat16,
                    &[HIDDEN_SIZE, TEXT_CONDITION_WIDTH],
                ),
                TensorSpec::new("condition_proj.bias", DType::BFloat16, &[HIDDEN_SIZE]),
                TensorSpec::new("token_refiner.final_norm.weight", DType::BFloat16, &[HIDDEN_SIZE]),
            ],
        )?;
        let stream = self.stream;
        let alloc = |len: usize| {
            stream
                .alloc_persistent::<Bf16>(len)
                .map_err(|error| hip_error("hipMalloc MiniMax H3 denoiser", error))
        };
        let mut source = alloc(conditioning.len())?;
        let mut a = Activations {
            hidden: alloc(hidden_elements)?,
            norm: alloc(hidden_elements)?,
            qkv: alloc(attention_elements * 3)?,
            query: alloc(attention_elements)?,
            key: alloc(attention_elements)?,
            value: alloc(attention_elements)?,
            heads: alloc(attention_elements)?,
            branch: alloc(hidden_elements)?,
            fc1: alloc(rows * FEED_FORWARD_SIZE * 2)?,
            activated: alloc(rows * FEED_FORWARD_SIZE)?,
        };
        let condition_weight = self.load::<Bf16>(condition_weight)?;
        let condition_bias = self.load::<Bf16>(condition_bias)?;
        let final_norm = self.load::<Bf16>(final_norm)?;
        let source_bits = source
            .as_mut_slice()
            .cast::<u16>()
            .ok_or_else(|| Error::runtime("copy H3 text conditioning: BF16 is not 16-bit"))?;
        stream
            .upload(conditioning, source_bits)
            .map_err(|error| hip_error("copy H3 text conditioning", error))?;
        self.telemetry.cumulative_allocation_bytes += 2
            * (source.len()
                + a.hidden.len()
                + a.norm.len()
                + a.qkv.len()
                + a.query.len()
                + a.key.len()
                + a.value.len()
                + a.heads.len()
                + a.branch.len()
                + a.fc1.len()
                + a.activated.len()) as u64;

        kernels::dit_fill_bf16_pattern(stream, a.hidden.as_mut_slice(), hidden_elements, 0x17_0001)
            .map_err(|error| hip_error("fill H3 text refiner", error))?;
        self.refiner_gemm(
            true,
            condition_weight.as_slice(),
            source.as_slice(),
            a.hidden.as_mut_slice(),
            rows,
            HIDDEN_SIZE,
            TEXT_CONDITION_WIDTH,
        )?;
        kernels::dit_add_bias_bf16(
            stream,
            a.hidden.as_mut_slice(),
            condition_bias.as_slice(),
            rows as u32,
            HIDDEN_SIZE as u32,
        )
        .map_err(|error| hip_error("H3 condition projection bias", error))?;

        for block in 0..2 {
            if self.cancel.is_cancelled() {
                return Err(Error::runtime("MiniMax H3 text refinement cancelled"));
            }
            let weights = self.load_refiner_block(block)?;
            self.refiner_block(block == 0, rows, &weights, &mut a)?;
        }
        kernels::dit_rms_norm_in_place(
            stream,
            final_norm.as_slice(),
            a.hidden.as_mut_slice(),
            rows as u32,
            HIDDEN_SIZE as u32,
            NORM_EPSILON,
        )
        .map_err(|error| hip_error("H3 refiner final norm", error))?;
        let mut refined = vec![0u16; hidden_elements];
        let hidden_bits = a
            .hidden
            .as_slice()
            .cast::<u16>()
            .ok_or_else(|| Error::runtime("read H3 refined text: BF16 is not 16-bit"))?;
        stream
            .download(hidden_bits, &mut refined)
            .map_err(|error| hip_error("read H3 refined text", error))?;
        self.telemetry.text_refiner_ms = milliseconds(begin);
        Ok(refined)
    }

    /// One refiner block over `a.hidden`, in place.
    fn refiner_block(
        &mut self,
        select: bool,
        rows: usize,
        weights: &RefinerWeights,
        a: &mut Activations,
    ) -> Result<()> {
        let stream = self.stream;
        let elements = rows * HIDDEN_SIZE;
        kernels::dit_rms_norm(
            stream,
            a.hidden.as_slice(),
            weights.norm1.as_slice(),
            a.norm.as_mut_slice(),
            rows as u32,
            HIDDEN_SIZE as u32,
            NORM_EPSILON,
        )
        .map_err(|error| hip_error("H3 refiner attention norm", error))?;
        self.refiner_gemm(
            select,
            weights.qkv.as_slice(),
            a.norm.as_slice(),
            a.qkv.as_mut_slice(),
            rows,
            ATTENTION_WIDTH * 3,
            HIDDEN_SIZE,
        )?;
        let attention = (|| {
            kernels::dit_grouped_qkv_norm(
                stream,
                a.qkv.as_slice(),
                weights.query_norm.as_slice(),
                weights.key_norm.as_slice(),
                a.query.as_mut_slice(),
                a.key.as_mut_slice(),
                a.value.as_mut_slice(),
                rows as u32,
                ATTENTION_HEADS as u32,
                HEAD_DIMENSION as u32,
                NORM_EPSILON,
                false,
            )?;
            kernels::dit_full_attention(
                stream,
                a.query.as_slice(),
                a.key.as_slice(),
                a.value.as_slice(),
                a.heads.as_mut_slice(),
                rows as u32,
                ATTENTION_HEADS as u32,
                HEAD_DIMENSION as u32,
                1.0f32 / (HEAD_DIMENSION as f32).sqrt(),
                self.row_parallel_attention,
            )
        })();
        attention.map_err(|error| hip_error("H3 text refiner attention", error))?;
        self.refiner_gemm(
            select,
            weights.output.as_slice(),
            a.heads.as_slice(),
            a.branch.as_mut_slice(),
            rows,
            HIDDEN_SIZE,
            ATTENTION_WIDTH,
        )?;
        let residual = (|| {
            kernels::dit_add_subtract_in_place(
                stream,
                a.branch.as_slice(),
                a.hidden.as_mut_slice(),
                elements,
                false,
            )?;
            kernels::dit_rms_norm(
                stream,
                a.hidden.as_slice(),
                weights.norm2.as_slice(),
                a.norm.as_mut_slice(),
                rows as u32,
                HIDDEN_SIZE as u32,
                NORM_EPSILON,
            )
        })();
        residual.map_err(|error| hip_error("H3 refiner residual/norm", error))?;
        self.refiner_gemm(
            select,
            weights.fc1.as_slice(),
            a.norm.as_slice(),
            a.fc1.as_mut_slice(),
            rows,
            FEED_FORWARD_SIZE * 2,
            HIDDEN_SIZE,
        )?;
        kernels::dit_swiglu(
            stream,
            a.fc1.as_slice(),
            a.activated.as_mut_slice(),
            rows as u32,
            FEED_FORWARD_SIZE as u32,
        )
        .map_err(|error| hip_error("H3 refiner SwiGLU", error))?;
        self.refiner_gemm(
            select,
            weights.fc2.as_slice(),
            a.activated.as_slice(),
            a.branch.as_mut_slice(),
            rows,
            HIDDEN_SIZE,
            FEED_FORWARD_SIZE,
        )?;
        kernels::dit_add_subtract_in_place(
            stream,
            a.branch.as_slice(),
            a.hidden.as_mut_slice(),
            elements,
            false,
        )
        .map_err(|error| hip_error("H3 refiner MLP residual", error))
    }
}
