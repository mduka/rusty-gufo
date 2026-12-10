//! The loaded denoiser of one request: creation, one forward pass over the
//! DiT blocks and the Euler loop with velocity reuse.
//!
//! Gufo runs the whole session on one stream that it passes to the blocks.
//! Here the blocks' shared workspace owns the stream they run on
//! ([`DitBlockWorkspace::lock`]), so the samples, the trunk, the row map,
//! the velocities and the F32 projection handle belong to it, and every
//! forward and Euler step holds its lock; creation's transient work (text
//! refinement, the modulation precompute, the weight uploads) runs on a
//! stream of its own, and the persistent head weights are frozen tensors
//! that any stream reads.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.hip`
//! (`DenoiserSession`, `Impl::AllocateIo`, `UploadLatents`,
//! `UploadConditionRows`, `ForwardDevice`, `PublishTelemetry`).
//!
//! Owner: WP4 (denoiser).

use std::sync::Arc;
use std::time::Instant;

use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, DeviceIndices, Launch, PinnedBuffer, Stream};
use gufo_minimax_h3_kernels as kernels;

use super::gemm::{Bf16Gemm, F32Gemm};
use super::heads::{HeadPass, Heads};
use super::weights::WEIGHT_STAGING_BYTES;
use super::{
    AUDIO_LATENT_CHANNELS, AUDIO_TRACKS, DenoiserConditioning, DenoiserOptions, DenoiserProgress,
    DenoiserTelemetry, DenoiserVelocity, Setup, TEXT_CONDITION_WIDTH, VIDEO_LATENT_CHANNELS,
    VIDEO_PATCH_WIDTH, milliseconds,
};
use crate::dit::{BLOCKS, DitBlockSession, DitBlockTelemetry, DitBlockWorkspace, HIDDEN_SIZE};
use crate::residency::ProcessFaults;
use crate::runtime::{CancelCheck, Error, ModelInventory, Result, hip_error};
use crate::sampling::{
    self, EulerStepPlan, GenerationGeometry, MAXIMUM_EVALUATIONS, PackedLayout, SigmaSchedule,
    TimeRowSchedule,
};

/// `kDitModalities`: each time row has a text, an audio and a video
/// modulation row.
const DIT_MODALITIES: usize = 3;

/// `IsFinite`: records the first non-finite value as `name[index]`.
fn check_finite(values: &[f32], name: &str, first_non_finite: &mut String) -> bool {
    match values.iter().position(|value| !value.is_finite()) {
        Some(index) => {
            *first_non_finite = format!("{name}[{index}]");
            false
        }
        None => true,
    }
}

/// `ValidateTarget`: the device must be an integrated gfx1151.
fn validate_target() -> Result<()> {
    let properties = gufo_hip::device_properties(0)
        .map_err(|error| hip_error("hipGetDeviceProperties", error))?;
    if !properties.arch_name.starts_with("gfx1151") || !properties.integrated {
        return Err(Error::runtime(format!(
            "MiniMax H3 denoising supports only integrated gfx1151 Gufo Halo; detected {}",
            properties.arch_name
        )));
    }
    Ok(())
}

fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>> {
    stream
        .alloc_persistent::<T>(len)
        .map_err(|error| hip_error("hipMalloc MiniMax H3 denoiser", error))
}

/// The session's inputs, outputs and trunk on the workspace's stream
/// (`AllocateIo`).
struct Io {
    video_sample: DeviceBuffer<f32>,
    audio_sample: DeviceBuffer<f32>,
    condition_sample: Option<DeviceBuffer<f32>>,
    projection_scratch: DeviceBuffer<f32>,
    /// The trunk: composed in place, then each block reads and overwrites it.
    hidden: DeviceBuffer<Bf16>,
    /// Each packed row's modulation row, below the blocks' modulation rows.
    block_row_map: DeviceIndices,
    video_velocity: DeviceBuffer<f32>,
    audio_velocity: DeviceBuffer<f32>,
    previous_video_velocity: Option<DeviceBuffer<f32>>,
    previous_audio_velocity: Option<DeviceBuffer<f32>>,
}

impl Io {
    fn allocate(
        stream: &Stream,
        geometry: &GenerationGeometry,
        layout: &PackedLayout,
        modulation_rows: usize,
        reuse_interval: i32,
    ) -> Result<Self> {
        let video_elements = VIDEO_LATENT_CHANNELS
            * geometry.temporal.video_latent_frames as usize
            * geometry.latent_height as usize
            * geometry.latent_width as usize;
        let audio_elements =
            AUDIO_LATENT_CHANNELS * AUDIO_TRACKS * geometry.temporal.audio_latent_frames as usize;
        let condition_elements = layout.video_condition_rows * VIDEO_PATCH_WIDTH;
        let hidden_elements = layout.rows() * HIDDEN_SIZE;
        let projection_rows = layout.video_target_rows.max(layout.audio_target_rows);
        let video_sample = alloc(stream, video_elements)?;
        let audio_sample = alloc(stream, audio_elements)?;
        let condition_sample =
            if condition_elements != 0 { Some(alloc(stream, condition_elements)?) } else { None };
        let projection_scratch = alloc(stream, projection_rows * HIDDEN_SIZE)?;
        let hidden = alloc(stream, hidden_elements)?;
        let bound = u32::try_from(modulation_rows)
            .ok()
            .filter(|&bound| bound != 0)
            .ok_or_else(|| Error::runtime("invalid MiniMax H3 modulation row count"))?;
        let block_row_map = stream
            .zeroed_indices(alloc(stream, layout.rows())?, bound)
            .map_err(|error| hip_error("hipMalloc MiniMax H3 denoiser", error))?;
        let video_velocity = alloc(stream, video_elements)?;
        let audio_velocity = alloc(stream, audio_elements)?;
        let (previous_video_velocity, previous_audio_velocity) = if reuse_interval > 1 {
            (Some(alloc(stream, video_elements)?), Some(alloc(stream, audio_elements)?))
        } else {
            (None, None)
        };
        Ok(Self {
            video_sample,
            audio_sample,
            condition_sample,
            projection_scratch,
            hidden,
            block_row_map,
            video_velocity,
            audio_velocity,
            previous_video_velocity,
            previous_audio_velocity,
        })
    }

    fn bytes(&self) -> u64 {
        let f32s = [
            Some(&self.video_sample),
            Some(&self.audio_sample),
            self.condition_sample.as_ref(),
            Some(&self.projection_scratch),
            Some(&self.video_velocity),
            Some(&self.audio_velocity),
            self.previous_video_velocity.as_ref(),
            self.previous_audio_velocity.as_ref(),
        ];
        let f32_elements: usize = f32s.iter().flatten().map(|buffer| buffer.len()).sum();
        4 * (f32_elements + self.block_row_map.len()) as u64 + 2 * self.hidden.len() as u64
    }
}

/// The loaded denoiser of one request (`DenoiserSession`): the refined text,
/// the modulation tables and the resident DiT core.
pub struct DenoiserSession {
    geometry: GenerationGeometry,
    layout: PackedLayout,
    schedule: SigmaSchedule,
    time_rows: TimeRowSchedule,
    euler_plan: Vec<EulerStepPlan>,
    row_maps: Vec<Vec<u32>>,
    refined_text: Vec<u16>,
    block0_modulation: Vec<u16>,
    video_rows_host: Vec<f32>,
    audio_rows_host: Vec<f32>,
    blocks: Vec<DitBlockSession>,
    forward_history: Vec<f64>,
    projection_gemm: F32Gemm,
    heads: Heads,
    io: Io,
    base_telemetry: DenoiserTelemetry,
    reuse_interval: i32,
    /// The blocks' shared workspace and its stream.
    workspace: Arc<DitBlockWorkspace>,
}

impl DenoiserSession {
    /// `Create`: refines the text, precomputes the modulation and loads the
    /// core.
    pub fn create(
        inventory: &ModelInventory,
        options: &DenoiserOptions,
        conditioning: &DenoiserConditioning<'_>,
        cancel: CancelCheck<'_>,
        telemetry: &mut DenoiserTelemetry,
    ) -> Result<Self> {
        let setup_begin = Instant::now();
        let faults_before = ProcessFaults::now();
        let text_rows = options.text_rows;
        if options.evaluations < 2
            || options.evaluations > MAXIMUM_EVALUATIONS
            || options.active_blocks < 3
            || options.active_blocks > BLOCKS as i32
            || options.reuse_interval < 1
            || options.reuse_interval > 32
            || text_rows == 0
            || text_rows.checked_mul(TEXT_CONDITION_WIDTH) != Some(conditioning.layer50.len())
            || (!conditioning.tags.is_empty() && conditioning.tags.len() != text_rows)
            || (!conditioning.anchor_temporal.is_empty()) != (options.condition_video_rows != 0)
            || options.condition_video_rows.checked_mul(VIDEO_PATCH_WIDTH)
                != Some(conditioning.condition_rows.len())
            || cancel.is_cancelled()
        {
            return Err(Error::invalid("invalid MiniMax H3 denoiser creation arguments"));
        }
        let conditioned = !conditioning.anchor_temporal.is_empty();
        let layout = if conditioned {
            sampling::build_keyframe_layout(
                text_rows,
                &options.geometry,
                conditioning.anchor_temporal,
            )
        } else {
            sampling::build_text_only_layout(text_rows, &options.geometry)
        };
        let schedule = sampling::build_serving_schedule(options.evaluations);
        // Gufo builds both before checking either; the later error wins.
        let (layout, schedule) = match (layout, schedule) {
            (_, Err(error)) | (Err(error), _) => return Err(error),
            (Ok(layout), Ok(schedule)) => (layout, schedule),
        };
        if conditioned && layout.video_condition_rows != options.condition_video_rows {
            return Err(Error::runtime("MiniMax H3 anchor rows differ from the packed layout"));
        }
        let time_rows = if conditioned {
            sampling::build_conditioned_time_row_schedule(&schedule)?
        } else {
            sampling::build_time_row_schedule(&schedule)?
        };
        let euler_plan = sampling::build_euler_plan(&schedule, options.reuse_interval)?;
        let text_tags = if conditioning.tags.is_empty() {
            vec![1u8; text_rows]
        } else {
            conditioning.tags.to_vec()
        };
        let row_maps = (0..options.evaluations)
            .map(|step| sampling::build_modulation_row_map(&time_rows, step, &layout, &text_tags))
            .collect::<Result<Vec<_>>>()?;
        validate_target()?;
        let resources = |error| hip_error("create MiniMax H3 denoiser resources", error);
        let setup_stream = Stream::new().map_err(resources)?;
        let staging = PinnedBuffer::<u8>::zeroed(WEIGHT_STAGING_BYTES).map_err(resources)?;
        let mut setup = Setup {
            inventory,
            stream: &setup_stream,
            staging,
            gemm: Some(Bf16Gemm::new(&setup_stream)),
            cancel,
            row_parallel_attention: options.row_parallel_attention,
            telemetry: DenoiserTelemetry {
                row_parallel_attention: options.row_parallel_attention,
                ..DenoiserTelemetry::default()
            },
        };
        let refined_text = setup.refine_text(layout.text_rows, conditioning.layer50)?;
        let built = setup.build_blocks(&layout, &schedule, &time_rows, options.active_blocks)?;
        let heads = setup.load_heads(&built.final_modulation)?;
        let mut base = std::mem::take(&mut setup.telemetry);
        // Text refinement and the modulation precompute are complete:
        // inference uses the blocks' shared handle and the F32 projection
        // handle, so the BF16 handle and the staging buffer go.
        drop(setup);
        drop(setup_stream);
        let workspace = built.workspace;
        let modulation_rows = time_rows.time_rows as usize * DIT_MODALITIES;
        let (projection_gemm, io) = {
            let guard = workspace.lock();
            let stream = guard.stream();
            let projection_gemm = F32Gemm::new(stream);
            let mut io = Io::allocate(
                stream,
                &options.geometry,
                &layout,
                modulation_rows,
                options.reuse_interval,
            )?;
            // Anchor rows are frozen for the whole Euler trajectory (updates
            // touch generated rows only), so they upload once.
            if let Some(condition_sample) = io.condition_sample.as_mut() {
                stream
                    .upload(conditioning.condition_rows, condition_sample.as_mut_slice())
                    .map_err(|error| hip_error("copy H3 keyframe anchor rows", error))?;
            }
            (projection_gemm, io)
        };
        let io_bytes = projection_gemm.workspace_bytes() + io.bytes();
        base.persistent_bytes = base.core_weight_bytes + heads.bytes() + io_bytes;
        base.cumulative_allocation_bytes += io_bytes;
        base.peak_live_bytes = base.persistent_bytes + base.scratch_bytes;
        base.scratch_address = built.blocks.first().map_or(0, DitBlockSession::scratch_address);
        let video_elements = io.video_sample.len();
        let audio_elements = io.audio_sample.len();
        let mut session = Self {
            geometry: options.geometry,
            layout,
            schedule,
            time_rows,
            euler_plan,
            row_maps,
            refined_text,
            block0_modulation: built.block0_modulation,
            video_rows_host: vec![0.0; video_elements],
            audio_rows_host: vec![0.0; audio_elements],
            blocks: built.blocks,
            forward_history: Vec::with_capacity(options.evaluations as usize + 16),
            projection_gemm,
            heads,
            io,
            base_telemetry: base,
            reuse_interval: options.reuse_interval,
            workspace,
        };
        session.base_telemetry.setup_ms = milliseconds(setup_begin);
        let faults_after = ProcessFaults::now();
        let base = &mut session.base_telemetry;
        base.minor_page_faults =
            faults_after.minor_page_faults.wrapping_sub(faults_before.minor_page_faults);
        base.major_page_faults =
            faults_after.major_page_faults.wrapping_sub(faults_before.major_page_faults);
        base.swap_bytes = faults_after.swap_bytes;
        session.publish(telemetry);
        Ok(session)
    }

    /// `PublishTelemetry`.
    fn publish(&self, telemetry: &mut DenoiserTelemetry) {
        *telemetry = self.base_telemetry.clone();
        telemetry.forward_ms.clone_from(&self.forward_history);
    }

    /// Adds a call's page faults since `before` and keeps the swap's high
    /// mark.
    fn count_faults(&mut self, before: &ProcessFaults) {
        let after = ProcessFaults::now();
        let telemetry = &mut self.base_telemetry;
        telemetry.minor_page_faults +=
            after.minor_page_faults.wrapping_sub(before.minor_page_faults);
        telemetry.major_page_faults +=
            after.major_page_faults.wrapping_sub(before.major_page_faults);
        telemetry.swap_bytes = telemetry.swap_bytes.max(after.swap_bytes);
    }

    /// `UploadLatents`: the latents patchified and packed into the samples.
    fn upload_latents(&mut self, video_latent: &[f32], audio_latent: &[f32]) -> Result<()> {
        let geometry = &self.geometry;
        sampling::patchify_video(
            video_latent,
            VIDEO_LATENT_CHANNELS as i32,
            geometry.temporal.video_latent_frames,
            geometry.latent_height,
            geometry.latent_width,
            &mut self.video_rows_host,
        )?;
        sampling::pack_audio(
            audio_latent,
            AUDIO_LATENT_CHANNELS as i32,
            geometry.temporal.audio_latent_frames,
            &mut self.audio_rows_host,
        )?;
        let guard = self.workspace.lock();
        let stream = guard.stream();
        stream
            .upload(&self.video_rows_host, self.io.video_sample.as_mut_slice())
            .map_err(|error| hip_error("copy H3 video latent", error))?;
        stream
            .upload(&self.audio_rows_host, self.io.audio_sample.as_mut_slice())
            .map_err(|error| hip_error("copy H3 audio latent", error))
    }

    /// `ForwardDevice`: one evaluation at `step` from the device samples
    /// into the device velocities; with `velocity`, read back and checked.
    fn forward_device(
        &mut self,
        step: i32,
        cancel: CancelCheck<'_>,
        mut velocity: Option<&mut DenoiserVelocity>,
    ) -> Result<()> {
        if step < 0 || step >= self.schedule.evaluations() {
            return Err(Error::invalid("MiniMax H3 denoiser step is out of range"));
        }
        if cancel.is_cancelled() {
            return Err(Error::runtime("MiniMax H3 denoiser cancelled before forward"));
        }
        let begin = Instant::now();
        let step_index = step as usize;
        let layout = &self.layout;
        let (text_rows, condition_rows) = (layout.text_rows, layout.video_condition_rows);
        let (audio_rows, video_rows) = (layout.audio_target_rows, layout.video_target_rows);
        let condition_offset = text_rows * HIDDEN_SIZE;
        let audio_offset = (text_rows + condition_rows) * HIDDEN_SIZE;
        let video_offset = (text_rows + condition_rows + audio_rows) * HIDDEN_SIZE;
        let mut guard = self.workspace.lock();
        let io = &mut self.io;
        let heads = &self.heads;
        let gemm = &self.projection_gemm;
        {
            let stream = guard.stream();
            // The token sequence is composed directly in the trunk.
            Heads::patch_projection(
                stream,
                gemm,
                [heads.video_patch_weight.view(), heads.video_patch_bias.view()],
                io.video_sample.as_slice(),
                &mut io.projection_scratch,
                (video_rows, VIDEO_PATCH_WIDTH),
                io.hidden.slice_mut(video_offset..video_offset + video_rows * HIDDEN_SIZE),
            )?;
            Heads::patch_projection(
                stream,
                gemm,
                [heads.audio_patch_weight.view(), heads.audio_patch_bias.view()],
                io.audio_sample.as_slice(),
                &mut io.projection_scratch,
                (audio_rows, AUDIO_LATENT_CHANNELS),
                io.hidden.slice_mut(audio_offset..audio_offset + audio_rows * HIDDEN_SIZE),
            )?;
            if let Some(condition_sample) = &io.condition_sample {
                // Anchors share the generated video's projection but never
                // receive velocity updates.
                Heads::patch_projection(
                    stream,
                    gemm,
                    [heads.video_patch_weight.view(), heads.video_patch_bias.view()],
                    condition_sample.as_slice(),
                    &mut io.projection_scratch,
                    (condition_rows, VIDEO_PATCH_WIDTH),
                    io.hidden.slice_mut(
                        condition_offset..condition_offset + condition_rows * HIDDEN_SIZE,
                    ),
                )?;
            }
            let text_bits = io
                .hidden
                .slice_mut(0..self.refined_text.len())
                .cast::<u16>()
                .ok_or_else(|| Error::runtime("copy H3 refined text: BF16 is not 16-bit"))?;
            stream
                .upload(&self.refined_text, text_bits)
                .map_err(|error| hip_error("copy H3 refined text", error))?;
            stream
                .upload_indices(&self.row_maps[step_index], &mut io.block_row_map)
                .map_err(|error| hip_error("copy H3 block row map", error))?;
        }

        // A block consumes its input before it writes its gated residual:
        // the trunk is carried in place.
        let mut block_dispatches = 0u64;
        let count = self.blocks.len();
        for (index, block) in self.blocks.iter_mut().enumerate() {
            if cancel.is_cancelled() {
                return Err(Error::runtime(format!(
                    "MiniMax H3 denoiser cancelled after block {index}"
                )));
            }
            let mut block_telemetry = DitBlockTelemetry::default();
            block.run_prepared_device(
                &mut guard,
                io.hidden.as_mut_slice(),
                io.block_row_map.view(),
                index != 0,
                index + 1 < count,
                cancel,
                &mut block_telemetry,
            )?;
            block_dispatches += block_telemetry.dispatches;
        }

        let stream = guard.stream();
        let modulation_rows = self.time_rows.time_rows as usize;
        heads.run_head(
            stream,
            gemm,
            &HeadPass {
                hidden: io.hidden.slice(audio_offset..audio_offset + audio_rows * HIDDEN_SIZE),
                modulation_row: self.time_rows.audio_rows[step_index],
                modulation_rows,
                rows: audio_rows,
                width: AUDIO_LATENT_CHANNELS,
                weight: heads.final_audio_weight.view(),
                bias: heads.final_audio_bias.view(),
                label: "H3 final audio normalization",
            },
            io.projection_scratch.slice_mut(0..audio_rows * HIDDEN_SIZE),
            io.audio_velocity.as_mut_slice(),
        )?;
        heads.run_head(
            stream,
            gemm,
            &HeadPass {
                hidden: io.hidden.slice(video_offset..video_offset + video_rows * HIDDEN_SIZE),
                modulation_row: self.time_rows.video_rows[step_index],
                modulation_rows,
                rows: video_rows,
                width: VIDEO_PATCH_WIDTH,
                weight: heads.final_video_weight.view(),
                bias: heads.final_video_bias.view(),
                label: "H3 final video normalization",
            },
            io.projection_scratch.slice_mut(0..video_rows * HIDDEN_SIZE),
            io.video_velocity.as_mut_slice(),
        )?;
        if let Some(velocity) = velocity.as_deref_mut() {
            if velocity.video.len() != io.video_velocity.len()
                || velocity.audio.len() != io.audio_velocity.len()
            {
                return Err(Error::runtime("MiniMax H3 velocity output shape differs"));
            }
            stream
                .download(io.video_velocity.as_slice(), &mut velocity.video)
                .map_err(|error| hip_error("read H3 video velocity", error))?;
            stream
                .download(io.audio_velocity.as_slice(), &mut velocity.audio)
                .map_err(|error| hip_error("read H3 audio velocity", error))?;
        }
        stream.synchronize().map_err(|error| hip_error("synchronize H3 full forward", error))?;
        drop(guard);
        if let Some(velocity) = velocity {
            let first = &mut self.base_telemetry.first_non_finite;
            if !check_finite(&velocity.video, "video_velocity", first)
                || !check_finite(&velocity.audio, "audio_velocity", first)
            {
                return Err(Error::runtime("MiniMax H3 forward produced non-finite velocity"));
            }
        }
        self.forward_history.push(milliseconds(begin));
        // Two patch projections and their casts; two final norms,
        // projections and biases. Copies are not model-kernel dispatches.
        self.base_telemetry.dispatches += 4 + block_dispatches + 6;
        Ok(())
    }

    /// `Forward`: the velocities at `step` for the given latents.
    pub fn forward(
        &mut self,
        step: i32,
        video_latent: &[f32],
        audio_latent: &[f32],
        cancel: CancelCheck<'_>,
        telemetry: &mut DenoiserTelemetry,
    ) -> Result<DenoiserVelocity> {
        let faults_before = ProcessFaults::now();
        let mut velocity = DenoiserVelocity {
            video: vec![0.0; self.io.video_velocity.len()],
            audio: vec![0.0; self.io.audio_velocity.len()],
        };
        self.upload_latents(video_latent, audio_latent)?;
        self.forward_device(step, cancel, Some(&mut velocity))?;
        std::mem::swap(&mut velocity.video, &mut self.video_rows_host);
        std::mem::swap(&mut velocity.audio, &mut self.audio_rows_host);
        let geometry = &self.geometry;
        sampling::unpatchify_video(
            &self.video_rows_host,
            VIDEO_LATENT_CHANNELS as i32,
            geometry.temporal.video_latent_frames,
            geometry.latent_height,
            geometry.latent_width,
            &mut velocity.video,
        )?;
        sampling::unpack_audio(
            &self.audio_rows_host,
            AUDIO_LATENT_CHANNELS as i32,
            geometry.temporal.audio_latent_frames,
            &mut velocity.audio,
        )?;
        self.count_faults(&faults_before);
        self.publish(telemetry);
        Ok(velocity)
    }

    /// Copies both velocities into their retained previous values.
    fn retain_velocities(&mut self, operations: [&str; 2]) -> Result<()> {
        let guard = self.workspace.lock();
        let io = &mut self.io;
        let pairs = [
            (&io.video_velocity, io.previous_video_velocity.as_mut(), operations[0]),
            (&io.audio_velocity, io.previous_audio_velocity.as_mut(), operations[1]),
        ];
        for (velocity, previous, operation) in pairs {
            let previous = previous
                .ok_or_else(|| Error::runtime(format!("{operation}: no previous velocity")))?;
            guard
                .stream()
                .copy(velocity.as_slice(), previous.as_mut_slice())
                .map_err(|error| hip_error(operation, error))?;
        }
        Ok(())
    }

    /// `Denoise` and `DenoiseWithProgress`: the Euler loop over the latents,
    /// in place. `progress` receives the completed and total steps after
    /// each step.
    pub fn denoise(
        &mut self,
        video_latent: &mut [f32],
        audio_latent: &mut [f32],
        cancel: CancelCheck<'_>,
        progress: DenoiserProgress<'_>,
        telemetry: &mut DenoiserTelemetry,
    ) -> Result<()> {
        let faults_before = ProcessFaults::now();
        self.upload_latents(video_latent, audio_latent)?;
        let evaluations = self.schedule.evaluations();
        let reuse = self.reuse_interval > 1;
        let mut sampler_ms = 0.0f64;
        let mut have_velocity = false;
        for step in 0..evaluations {
            let plan = self.euler_plan[step as usize];
            if plan.evaluate {
                if have_velocity && reuse {
                    self.retain_velocities([
                        "retain H3 previous video velocity",
                        "retain H3 previous audio velocity",
                    ])?;
                }
                self.forward_device(step, cancel, None)?;
                if !have_velocity && reuse {
                    self.retain_velocities([
                        "initialize H3 previous video velocity",
                        "initialize H3 previous audio velocity",
                    ])?;
                }
                have_velocity = true;
            }
            let sampler_begin = Instant::now();
            self.euler_step(&plan)?;
            sampler_ms += milliseconds(sampler_begin);
            self.base_telemetry.dispatches += 2;
            progress(step + 1, evaluations);
            if cancel.is_cancelled() {
                return Err(Error::runtime(format!(
                    "MiniMax H3 denoiser cancelled after step {}",
                    step + 1
                )));
            }
        }
        {
            let guard = self.workspace.lock();
            let stream = guard.stream();
            stream
                .download(self.io.video_sample.as_slice(), &mut self.video_rows_host)
                .map_err(|error| hip_error("read H3 final video latent", error))?;
            stream
                .download(self.io.audio_sample.as_slice(), &mut self.audio_rows_host)
                .map_err(|error| hip_error("read H3 final audio latent", error))?;
        }
        let geometry = &self.geometry;
        sampling::unpatchify_video(
            &self.video_rows_host,
            VIDEO_LATENT_CHANNELS as i32,
            geometry.temporal.video_latent_frames,
            geometry.latent_height,
            geometry.latent_width,
            video_latent,
        )?;
        sampling::unpack_audio(
            &self.audio_rows_host,
            AUDIO_LATENT_CHANNELS as i32,
            geometry.temporal.audio_latent_frames,
            audio_latent,
        )?;
        let first = &mut self.base_telemetry.first_non_finite;
        if !check_finite(video_latent, "video_latent", first)
            || !check_finite(audio_latent, "audio_latent", first)
        {
            return Err(Error::runtime("MiniMax H3 denoiser produced non-finite latent"));
        }
        self.base_telemetry.sampler_ms = sampler_ms;
        self.count_faults(&faults_before);
        self.publish(telemetry);
        Ok(())
    }

    /// One Euler step of both samples (`HipEulerUpdate` twice), then a
    /// synchronization. Without reuse, the previous velocity is the last.
    fn euler_step(&mut self, plan: &EulerStepPlan) -> Result<()> {
        let guard = self.workspace.lock();
        let stream = guard.stream();
        let io = &mut self.io;
        let reuse = self.reuse_interval > 1;
        let samples = [
            (
                &mut io.video_sample,
                &io.video_velocity,
                if reuse { io.previous_video_velocity.as_ref() } else { Some(&io.video_velocity) },
                [plan.video_sigma_from_timestep, plan.video_ratio, plan.video_extrapolation],
            ),
            (
                &mut io.audio_sample,
                &io.audio_velocity,
                if reuse { io.previous_audio_velocity.as_ref() } else { Some(&io.audio_velocity) },
                [plan.audio_sigma_from_timestep, plan.audio_ratio, plan.audio_extrapolation],
            ),
        ];
        for (sample, last, previous, [sigma_from_timestep, ratio, extrapolation]) in samples {
            let previous =
                previous.ok_or_else(|| Error::runtime("invalid MiniMax H3 HIP Euler update"))?;
            let elements = sample.len();
            let launched = kernels::euler_update(
                stream,
                sample.as_mut_slice(),
                elements,
                0,
                last.as_slice(),
                previous.as_slice(),
                last.len(),
                sigma_from_timestep,
                ratio,
                extrapolation,
            )
            .map_err(|error| hip_error("MiniMax H3 Euler kernel launch", error))?;
            if launched == Launch::Unsupported {
                return Err(Error::runtime("invalid MiniMax H3 HIP Euler update"));
            }
        }
        stream.synchronize().map_err(|error| hip_error("synchronize H3 Euler step", error))
    }

    pub fn geometry(&self) -> &GenerationGeometry {
        &self.geometry
    }

    pub fn layout(&self) -> &PackedLayout {
        &self.layout
    }

    pub fn schedule(&self) -> &SigmaSchedule {
        &self.schedule
    }

    /// Block 0's modulation table, BF16 bits.
    pub fn block0_modulation(&self) -> &[u16] {
        &self.block0_modulation
    }

    /// The text refiner's output, BF16 bits.
    pub fn refined_text(&self) -> &[u16] {
        &self.refined_text
    }
}
