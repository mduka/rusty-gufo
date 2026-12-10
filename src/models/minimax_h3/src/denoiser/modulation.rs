//! The time embedding and the AdaLN modulation precompute (each projection
//! loaded and released in turn), with the gate scores that rank blocks for
//! thinning.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.cpp`
//! (`DenoiserGateScore`, `SelectGateRankedDenoiserBlocks`) and
//! `denoiser.hip` (`BuildTimeEmbedding`, `ComputeModulation`).
//!
//! Owner: WP4 (denoiser); S1 adds the public signatures, which
//! [`crate::denoiser`] re-exports.

use gufo_hip::{Bf16, DeviceBuffer};
use gufo_minimax_h3_kernels as kernels;

use super::Setup;
use super::weights::{TensorSpec, require_tensors};
use crate::dit::{BLOCKS, HIDDEN_SIZE};
use crate::runtime::{DType, Error, Result, hip_error};
use crate::sampling::{KEYFRAME_CONDITION_TIMESTEP, SigmaSchedule, TimeRowSchedule};

const GATE_MODALITIES: usize = 3;
const GATE_SLOTS: usize = 6;

/// The sinusoidal timestep features' width (`kTimeInputWidth`).
pub(super) const TIME_INPUT_WIDTH: usize = 256;
/// The timestep MLP's hidden width (`kTimeHiddenWidth`).
pub(super) const TIME_HIDDEN_WIDTH: usize = 5376;
/// The timestep embedding's width, the AdaLN projections' input
/// (`kTimeOutputWidth`).
pub(super) const TIME_OUTPUT_WIDTH: usize = 2688;

/// `DenoiserGateScore`: a block's gate score from its modulation table (BF16
/// bits) over `time_rows` rows: the mean absolute value of the attention and
/// MLP gates (slots 2 and 5) of every modality, summed in f64 in table
/// order.
pub fn gate_score(modulation: &[u16], time_rows: u32) -> Result<f64> {
    const VALUES_PER_ROW: usize = GATE_MODALITIES * GATE_SLOTS * HIDDEN_SIZE;
    let rows = time_rows as usize;
    if time_rows == 0
        || rows > usize::MAX / VALUES_PER_ROW
        || modulation.len() != rows * VALUES_PER_ROW
    {
        return Err(Error::invalid("invalid MiniMax H3 block modulation for gate scoring"));
    }
    let mut total = 0.0f64;
    let mut samples = 0usize;
    for row in 0..rows {
        for modality in 0..GATE_MODALITIES {
            for slot in [2usize, 5] {
                let base = (row * GATE_MODALITIES * GATE_SLOTS + modality * GATE_SLOTS + slot)
                    * HIDDEN_SIZE;
                for &bits in &modulation[base..base + HIDDEN_SIZE] {
                    let value = f32::from_bits(u32::from(bits) << 16);
                    if !value.is_finite() {
                        return Err(Error::runtime(
                            "non-finite MiniMax H3 AdaLN gate during block ranking",
                        ));
                    }
                    total += f64::from(value).abs();
                }
                samples += HIDDEN_SIZE;
            }
        }
    }
    Ok(total / samples as f64)
}

/// `SelectGateRankedDenoiserBlocks`: the indices of the `active_blocks`
/// blocks that run, chosen by their gate scores. Blocks 0, 1 and 49 always
/// run; of the others, the lowest scores are skipped, ranked by h3.c's
/// strict-less-than selection sort (its tie order, not a stable sort's).
pub fn select_gate_ranked_blocks(gate_scores: &[f64], active_blocks: i32) -> Result<Vec<usize>> {
    if gate_scores.len() != BLOCKS || active_blocks < 3 || active_blocks > BLOCKS as i32 {
        return Err(Error::invalid("invalid MiniMax H3 gate-ranked block selection"));
    }
    let mut ranked = Vec::with_capacity(BLOCKS - 3);
    for (block, &score) in gate_scores.iter().enumerate().take(BLOCKS - 1).skip(2) {
        if !score.is_finite() || score < 0.0 {
            return Err(Error::invalid("invalid MiniMax H3 AdaLN gate score"));
        }
        ranked.push((block, score));
    }
    for left in 0..ranked.len() {
        let mut least = left;
        for right in left + 1..ranked.len() {
            if ranked[right].1 < ranked[least].1 {
                least = right;
            }
        }
        ranked.swap(left, least);
    }
    let mut active = [true; BLOCKS];
    let skipped = BLOCKS - active_blocks as usize;
    for &(block, _) in &ranked[..skipped] {
        active[block] = false;
    }
    Ok((0..BLOCKS).filter(|&block| active[block]).collect())
}

/// The timestep of every modulation table row (`BuildTimeEmbedding`'s
/// `times`): `1 - sigma` of each step's video and audio rows, and for the
/// keyframe anchors' rows `std::max(1 - sigma_video, 0.999)`.
pub(super) fn row_timesteps(schedule: &SigmaSchedule, time_rows: &TimeRowSchedule) -> Vec<f32> {
    let mut times = vec![0.0f32; time_rows.time_rows as usize];
    for step in 0..schedule.evaluations().max(0) as usize {
        times[time_rows.video_rows[step] as usize] = 1.0 - schedule.video[step];
        times[time_rows.audio_rows[step] as usize] = 1.0 - schedule.audio[step];
    }
    for (index, &row) in time_rows.condition_rows.iter().enumerate() {
        let timestep = 1.0 - schedule.video[index];
        // std::max(a, b) is `a < b ? b : a`.
        times[row as usize] = if timestep < KEYFRAME_CONDITION_TIMESTEP {
            KEYFRAME_CONDITION_TIMESTEP
        } else {
            timestep
        };
    }
    times
}

/// The sinusoidal features of `times` (`BuildTimeEmbedding`'s `features`):
/// per row, `cos(t · f_i)` then `sin(t · f_i)` with
/// `f_i = exp(-ln(10000) · i / 128)`, every step in f32 as Gufo computes it.
pub(super) fn timestep_features(times: &[f32]) -> Vec<f32> {
    const HALF: usize = TIME_INPUT_WIDTH / 2;
    let mut features = vec![0.0f32; times.len() * TIME_INPUT_WIDTH];
    for (row, &time) in times.iter().enumerate() {
        let features = &mut features[row * TIME_INPUT_WIDTH..(row + 1) * TIME_INPUT_WIDTH];
        for index in 0..HALF {
            let frequency = (-(10000.0f32.ln()) * index as f32 / HALF as f32).exp();
            let angle = time * frequency;
            features[index] = angle.cos();
            features[HALF + index] = angle.sin();
        }
    }
    features
}

impl Setup<'_> {
    /// `BuildTimeEmbedding`: the timestep MLP (F32) over every table row,
    /// SiLU at its own precision, then BF16 (`time_rows · 2688`).
    pub(super) fn build_time_embedding(
        &mut self,
        schedule: &SigmaSchedule,
        time_rows: &TimeRowSchedule,
    ) -> Result<DeviceBuffer<Bf16>> {
        let [input_weight, input_bias, output_weight, output_bias] = require_tensors(
            self.inventory,
            [
                TensorSpec::new(
                    "time_embedder.proj_in.weight",
                    DType::Float32,
                    &[TIME_HIDDEN_WIDTH, TIME_INPUT_WIDTH],
                ),
                TensorSpec::new("time_embedder.proj_in.bias", DType::Float32, &[TIME_HIDDEN_WIDTH]),
                TensorSpec::new(
                    "time_embedder.proj_out.weight",
                    DType::Float32,
                    &[TIME_OUTPUT_WIDTH, TIME_HIDDEN_WIDTH],
                ),
                TensorSpec::new(
                    "time_embedder.proj_out.bias",
                    DType::Float32,
                    &[TIME_OUTPUT_WIDTH],
                ),
            ],
        )?;
        let rows = time_rows.time_rows as usize;
        let features = timestep_features(&row_timesteps(schedule, time_rows));
        let stream = self.stream;
        let alloc = |operation: &str, len: usize| {
            stream.alloc_persistent::<f32>(len).map_err(|error| hip_error(operation, error))
        };
        let mut input = alloc("hipMalloc MiniMax H3 denoiser", features.len())?;
        let mut hidden = alloc("hipMalloc MiniMax H3 denoiser", rows * TIME_HIDDEN_WIDTH)?;
        let mut activated = alloc("hipMalloc MiniMax H3 denoiser", rows * TIME_HIDDEN_WIDTH)?;
        let mut projected = alloc("hipMalloc MiniMax H3 denoiser", rows * TIME_OUTPUT_WIDTH)?;
        let mut output = stream
            .alloc_persistent::<Bf16>(rows * TIME_OUTPUT_WIDTH)
            .map_err(|error| hip_error("hipMalloc MiniMax H3 denoiser", error))?;
        let input_weight = self.load::<f32>(input_weight)?;
        let input_bias = self.load::<f32>(input_bias)?;
        let output_weight = self.load::<f32>(output_weight)?;
        let output_bias = self.load::<f32>(output_bias)?;
        stream
            .upload(&features, input.as_mut_slice())
            .map_err(|error| hip_error("copy H3 timestep features", error))?;
        self.telemetry.cumulative_allocation_bytes += 4
            * (input.len() + hidden.len() + activated.len() + projected.len()) as u64
            + 2 * output.len() as u64;
        let launched = (|| {
            kernels::dit_f32_projection(
                stream,
                input.as_slice(),
                input_weight.as_slice(),
                input_bias.as_slice(),
                hidden.as_mut_slice(),
                rows as u32,
                TIME_INPUT_WIDTH as u32,
                TIME_HIDDEN_WIDTH as u32,
            )?;
            kernels::dit_silu_f32(
                stream,
                hidden.as_slice(),
                activated.as_mut_slice(),
                rows * TIME_HIDDEN_WIDTH,
            )?;
            kernels::dit_f32_projection(
                stream,
                activated.as_slice(),
                output_weight.as_slice(),
                output_bias.as_slice(),
                projected.as_mut_slice(),
                rows as u32,
                TIME_HIDDEN_WIDTH as u32,
                TIME_OUTPUT_WIDTH as u32,
            )?;
            // The released timestep MLP is F32: each BF16 AdaLN projection
            // applies SiLU at the embedding's own precision and casts only
            // the activated result.
            let embedded = rows * TIME_OUTPUT_WIDTH;
            kernels::dit_silu_f32(
                stream,
                projected.as_slice(),
                hidden.slice_mut(0..embedded),
                embedded,
            )?;
            kernels::dit_f32_to_bf16(
                stream,
                hidden.slice(0..embedded),
                output.as_mut_slice(),
                embedded,
            )
        })();
        launched.map_err(|error| hip_error("H3 timestep embedding", error))?;
        stream
            .synchronize()
            .map_err(|error| hip_error("synchronize H3 timestep embedding", error))?;
        Ok(output)
    }

    /// `ComputeModulation`: `<prefix>.linear` (BF16, `output_width × 2688`)
    /// over the time embedding plus its bias, read back to the host. The
    /// projection's weights are loaded for this call and released after it.
    /// `select_plan` validates the GEMM plan (the first call of a shape).
    pub(super) fn compute_modulation(
        &mut self,
        prefix: &str,
        output_width: usize,
        time_embedding: &DeviceBuffer<Bf16>,
        select_plan: bool,
        time_rows: u32,
    ) -> Result<Vec<u16>> {
        let [weight, bias] = require_tensors(
            self.inventory,
            [
                TensorSpec::owned(
                    format!("{prefix}.linear.weight"),
                    DType::BFloat16,
                    &[output_width, TIME_OUTPUT_WIDTH],
                ),
                TensorSpec::owned(
                    format!("{prefix}.linear.bias"),
                    DType::BFloat16,
                    &[output_width],
                ),
            ],
        )?;
        let weight = self.load::<Bf16>(weight)?;
        let bias = self.load::<Bf16>(bias)?;
        let rows = time_rows as usize;
        let stream = self.stream;
        let mut output = stream
            .alloc_persistent::<Bf16>(rows * output_width)
            .map_err(|error| hip_error("hipMalloc MiniMax H3 denoiser", error))?;
        self.telemetry.cumulative_allocation_bytes += 2 * output.len() as u64;
        let gemm = self.gemm()?;
        if select_plan {
            gemm.select(
                stream,
                weight.as_slice(),
                time_embedding.as_slice(),
                output.as_mut_slice(),
                rows,
                output_width,
                TIME_OUTPUT_WIDTH,
            )?;
        } else {
            gemm.run(
                stream,
                weight.as_slice(),
                time_embedding.as_slice(),
                output.as_mut_slice(),
                rows,
                output_width,
                TIME_OUTPUT_WIDTH,
            )?;
        }
        kernels::dit_add_bias_bf16(
            stream,
            output.as_mut_slice(),
            bias.as_slice(),
            time_rows,
            output_width as u32,
        )
        .map_err(|error| hip_error("H3 AdaLN projection bias", error))?;
        let mut host = vec![0u16; output.len()];
        let bits = output
            .as_slice()
            .cast::<u16>()
            .ok_or_else(|| Error::runtime("read H3 AdaLN projection: BF16 is not 16-bit"))?;
        stream
            .download(bits, &mut host)
            .map_err(|error| hip_error("read H3 AdaLN projection", error))?;
        Ok(host)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schedule() -> (SigmaSchedule, TimeRowSchedule) {
        let schedule =
            SigmaSchedule { video: vec![1.0, 0.75, 0.25, 0.0], audio: vec![1.0, 0.5, 0.125, 0.0] };
        // Steps share a row where their timesteps agree; the anchors' rows
        // come last.
        let time_rows = TimeRowSchedule {
            video_rows: vec![0, 1, 2],
            audio_rows: vec![0, 3, 4],
            condition_rows: vec![5, 6, 7],
            time_rows: 8,
        };
        (schedule, time_rows)
    }

    #[test]
    fn row_timesteps_are_one_minus_sigma_with_the_anchor_floor() {
        let (schedule, mut time_rows) = schedule();
        let times = row_timesteps(&schedule, &time_rows);
        assert_eq!(times, [0.0, 0.25, 0.75, 0.5, 0.875, 0.999, 0.999, 0.999]);
        // An anchor keeps a later timestep above the floor (std::max).
        let late = SigmaSchedule { video: vec![0.0005, 0.0, 0.0, 0.0], ..schedule.clone() };
        assert_eq!(row_timesteps(&late, &time_rows)[5], 1.0 - 0.0005f32);
        time_rows.condition_rows.clear();
        time_rows.time_rows = 5;
        assert_eq!(row_timesteps(&schedule, &time_rows), [0.0, 0.25, 0.75, 0.5, 0.875]);
    }

    #[test]
    fn timestep_features_are_cosines_then_sines() {
        let times = [0.0f32, 0.5, 1.0];
        let features = timestep_features(&times);
        assert_eq!(features.len(), times.len() * TIME_INPUT_WIDTH);
        assert!(features[..128].iter().all(|&value| value == 1.0));
        assert!(features[128..256].iter().all(|&value| value == 0.0));
        for (row, &time) in times.iter().enumerate() {
            let row = &features[row * TIME_INPUT_WIDTH..(row + 1) * TIME_INPUT_WIDTH];
            for index in 0..128 {
                let angle = f64::from(time) * (-(10000f64.ln()) * index as f64 / 128.0).exp();
                let (cos, sin) = (row[index], row[128 + index]);
                assert!((f64::from(cos) - angle.cos()).abs() < 1.0e-6, "cos {time} {index}");
                assert!((f64::from(sin) - angle.sin()).abs() < 1.0e-6, "sin {time} {index}");
            }
        }
        // Frequency 0 of time 1: cos(1) and sin(1) in f32.
        assert_eq!(features[2 * TIME_INPUT_WIDTH], 1.0f32.cos());
        assert_eq!(features[2 * TIME_INPUT_WIDTH + 128], 1.0f32.sin());
    }
}
