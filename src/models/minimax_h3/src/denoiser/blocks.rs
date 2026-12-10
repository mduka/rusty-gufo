//! The DiT core of a session (`BuildBlocks`): the time embedding and RoPE
//! tables, every selected block's AdaLN modulation (each projection loaded
//! and released in turn), gate ranking when blocks are thinned, and the
//! blocks themselves. With all 50 blocks, two threads load the core while
//! this thread computes the modulation tables, as Gufo does.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.hip`
//! (`BuildBlocks`).
//!
//! Owner: WP4 (denoiser).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::heads::FINAL_MODULATION_SLOTS;
use super::modulation::{gate_score, select_gate_ranked_blocks};
use super::{Setup, milliseconds};
use crate::dit::{
    BLOCKS, DitBlockOptions, DitBlockSession, DitBlockWorkspace, DitBlockWorkspaceOptions,
    HIDDEN_SIZE, MODULATION_SLOTS,
};
use crate::runtime::{CancelCheck, Error, ModelInventory, Result};
use crate::sampling::{PackedLayout, SigmaSchedule, TimeRowSchedule};

/// `kDitModalities`: text, audio and video rows have their own modulation.
const DIT_MODALITIES: usize = 3;
/// `kBlockModulationWidth`.
const BLOCK_MODULATION_WIDTH: usize = DIT_MODALITIES * MODULATION_SLOTS * HIDDEN_SIZE;
/// `kFinalModulationWidth`.
const FINAL_MODULATION_WIDTH: usize = FINAL_MODULATION_SLOTS * HIDDEN_SIZE;
/// `kMaximumRetainedGateRankingBytes`: ranked tables kept on the host for
/// the blocks that run, instead of computing them again.
const MAXIMUM_RETAINED_GATE_RANKING_BYTES: usize = 512 << 20;

/// What [`Setup::build_blocks`] produces.
pub(super) struct BuiltBlocks {
    pub(super) blocks: Vec<DitBlockSession>,
    pub(super) block0_modulation: Vec<u16>,
    pub(super) final_modulation: Vec<u16>,
    /// The workspace the blocks share, whose stream runs every forward.
    pub(super) workspace: Arc<DitBlockWorkspace>,
}

/// One loader thread's blocks and counters (`WorkerResult`).
#[derive(Default)]
struct WorkerResult {
    sessions: Vec<(usize, DitBlockSession)>,
    weight_bytes: u64,
    scratch_bytes: u64,
    cumulative_allocation_bytes: u64,
    gemm_plan_validations: u64,
    error: Option<Error>,
}

/// The parallel core load (`CoreLoadResult`).
struct CoreLoadResult {
    sessions: Vec<Option<DitBlockSession>>,
    load_ms: f64,
    weight_bytes: u64,
    scratch_bytes: u64,
    cumulative_allocation_bytes: u64,
    gemm_plan_validations: u64,
    error: Option<Error>,
}

/// What a loader thread needs.
#[derive(Clone, Copy)]
struct CoreLoad<'a> {
    inventory: &'a ModelInventory,
    workspace: &'a Arc<DitBlockWorkspace>,
    cancel: CancelCheck<'a>,
    rows: usize,
    modulation_rows: usize,
    row_parallel_attention: bool,
}

impl CoreLoad<'_> {
    /// One loader: takes the next block until none is left, the load is
    /// cancelled or a block fails.
    fn worker(&self, next_block: &AtomicUsize) -> WorkerResult {
        let mut result = WorkerResult::default();
        result.sessions.reserve(BLOCKS / 2 + 1);
        loop {
            let block = next_block.fetch_add(1, Ordering::Relaxed);
            if block >= BLOCKS {
                break;
            }
            if self.cancel.is_cancelled() {
                result.error = Some(Error::runtime("MiniMax H3 core load cancelled"));
                break;
            }
            let options = DitBlockOptions {
                block_index: block,
                rows: self.rows,
                modulation_rows: self.modulation_rows,
                row_parallel_attention: self.row_parallel_attention,
                validate_gemm_plans: block == 0,
            };
            let session = match DitBlockSession::create(
                self.inventory,
                &options,
                Some(Arc::clone(self.workspace)),
                self.cancel,
            ) {
                Ok(session) => session,
                Err(error) => {
                    result.error = Some(error);
                    break;
                }
            };
            result.weight_bytes += session.weight_bytes();
            result.scratch_bytes += session.activation_bytes();
            result.gemm_plan_validations += session.gemm_plan_validations();
            result.cumulative_allocation_bytes +=
                session.weight_bytes() + session.activation_bytes();
            result.sessions.push((block, session));
        }
        result
    }

    /// Two loaders, the second on a thread of its own, merged in block
    /// order; the first loader's error wins.
    fn run(&self) -> CoreLoadResult {
        let begin = Instant::now();
        let next_block = AtomicUsize::new(0);
        let (first, second) = std::thread::scope(|scope| {
            let second = scope.spawn(|| self.worker(&next_block));
            let first = self.worker(&next_block);
            (first, second.join())
        });
        // A loader's panic is a bug: it propagates with its message.
        let second = second.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        let mut result = CoreLoadResult {
            sessions: (0..BLOCKS).map(|_| None).collect(),
            load_ms: 0.0,
            weight_bytes: 0,
            scratch_bytes: 0,
            cumulative_allocation_bytes: 0,
            gemm_plan_validations: 0,
            error: None,
        };
        for worker in [first, second] {
            if result.error.is_none() {
                result.error = worker.error;
            }
            result.weight_bytes += worker.weight_bytes;
            result.scratch_bytes += worker.scratch_bytes;
            result.cumulative_allocation_bytes += worker.cumulative_allocation_bytes;
            result.gemm_plan_validations += worker.gemm_plan_validations;
            for (block, session) in worker.sessions {
                result.sessions[block] = Some(session);
            }
        }
        result.load_ms = milliseconds(begin);
        result
    }
}

impl Setup<'_> {
    /// One block's modulation table, timed into the AdaLN precompute.
    fn block_modulation(
        &mut self,
        block: usize,
        time_embedding: &gufo_hip::DeviceBuffer<gufo_hip::Bf16>,
        select_plan: bool,
        time_rows: u32,
    ) -> Result<Vec<u16>> {
        let begin = Instant::now();
        let modulation = self.compute_modulation(
            &format!("blocks.{block}.adaln_proj"),
            BLOCK_MODULATION_WIDTH,
            time_embedding,
            select_plan,
            time_rows,
        )?;
        self.telemetry.adaln_precompute_ms += milliseconds(begin);
        Ok(modulation)
    }

    /// The final layer's modulation table (its plan always validated).
    fn final_modulation(
        &mut self,
        time_embedding: &gufo_hip::DeviceBuffer<gufo_hip::Bf16>,
        time_rows: u32,
    ) -> Result<Vec<u16>> {
        let begin = Instant::now();
        let modulation = self.compute_modulation(
            "final_layer.adaln_proj",
            FINAL_MODULATION_WIDTH,
            time_embedding,
            true,
            time_rows,
        )?;
        self.telemetry.adaln_precompute_ms += milliseconds(begin);
        Ok(modulation)
    }

    /// `BuildBlocks`.
    pub(super) fn build_blocks(
        &mut self,
        layout: &PackedLayout,
        schedule: &SigmaSchedule,
        time_rows: &TimeRowSchedule,
        active_blocks: i32,
    ) -> Result<BuiltBlocks> {
        let time_embedding = self.build_time_embedding(schedule, time_rows)?;
        let (rope_cos, rope_sin) = self.build_rope(layout)?;
        let workspace = DitBlockWorkspace::create(&DitBlockWorkspaceOptions {
            rows: layout.rows(),
            row_parallel_attention: self.row_parallel_attention,
        })?;
        let table_rows = time_rows.time_rows;
        let all_blocks = active_blocks == BLOCKS as i32;
        let mut ranked_modulations: Vec<Vec<u16>> = Vec::new();
        let selected_blocks = if all_blocks {
            (0..BLOCKS).collect::<Vec<_>>()
        } else {
            let mut gate_scores = vec![0.0f64; BLOCKS];
            let modulation_bytes = table_rows as usize * BLOCK_MODULATION_WIDTH * 2;
            let retain = modulation_bytes
                .checked_mul(BLOCKS - 3)
                .is_some_and(|bytes| bytes <= MAXIMUM_RETAINED_GATE_RANKING_BYTES);
            if retain {
                ranked_modulations.resize(BLOCKS, Vec::new());
            }
            for block in 2..BLOCKS - 1 {
                if self.cancel.is_cancelled() {
                    return Err(Error::runtime("MiniMax H3 gate ranking cancelled"));
                }
                let modulation =
                    self.block_modulation(block, &time_embedding, block == 2, table_rows)?;
                gate_scores[block] = gate_score(&modulation, table_rows)?;
                if retain {
                    ranked_modulations[block] = modulation;
                }
            }
            let selected = select_gate_ranked_blocks(&gate_scores, active_blocks)?;
            if retain {
                let mut selected_mask = [false; BLOCKS];
                for &block in &selected {
                    selected_mask[block] = true;
                }
                for block in 2..BLOCKS - 1 {
                    if !selected_mask[block] {
                        ranked_modulations[block] = Vec::new();
                    }
                }
            }
            selected
        };
        if all_blocks {
            return self.build_all_blocks(
                layout,
                time_rows,
                &time_embedding,
                &workspace,
                [&rope_cos, &rope_sin],
            );
        }

        let mut blocks = Vec::with_capacity(selected_blocks.len());
        let mut block0_modulation = Vec::new();
        for block in selected_blocks {
            if self.cancel.is_cancelled() {
                return Err(Error::runtime("MiniMax H3 core load cancelled"));
            }
            let modulation = match ranked_modulations.get_mut(block) {
                Some(retained) if !retained.is_empty() => std::mem::take(retained),
                // The full-core path never comes here, so no plan is
                // selected.
                _ => self.block_modulation(block, &time_embedding, false, table_rows)?,
            };
            if block == 0 {
                block0_modulation.clone_from(&modulation);
            }
            let load_begin = Instant::now();
            let options = DitBlockOptions {
                block_index: block,
                rows: layout.rows(),
                modulation_rows: table_rows as usize * DIT_MODALITIES,
                row_parallel_attention: self.row_parallel_attention,
                validate_gemm_plans: blocks.is_empty(),
            };
            let mut session = DitBlockSession::create(
                self.inventory,
                &options,
                Some(Arc::clone(&workspace)),
                self.cancel,
            )?;
            session.prepare_constants(&modulation, &rope_cos, &rope_sin, self.cancel)?;
            let telemetry = &mut self.telemetry;
            telemetry.core_load_ms += milliseconds(load_begin);
            telemetry.core_weight_bytes += session.weight_bytes();
            telemetry.scratch_bytes += session.activation_bytes();
            telemetry.core_gemm_plan_validations += session.gemm_plan_validations();
            telemetry.cumulative_allocation_bytes +=
                session.weight_bytes() + session.activation_bytes();
            blocks.push(session);
        }
        let final_modulation = self.final_modulation(&time_embedding, table_rows)?;
        Ok(BuiltBlocks {
            blocks,
            block0_modulation,
            final_modulation,
            workspace: Arc::clone(&workspace),
        })
    }

    /// The full core: two threads load the 50 blocks while this one computes
    /// every block's modulation and the final layer's, then each block
    /// receives its constants.
    fn build_all_blocks(
        &mut self,
        layout: &PackedLayout,
        time_rows: &TimeRowSchedule,
        time_embedding: &gufo_hip::DeviceBuffer<gufo_hip::Bf16>,
        workspace: &Arc<DitBlockWorkspace>,
        [rope_cos, rope_sin]: [&[u16]; 2],
    ) -> Result<BuiltBlocks> {
        let table_rows = time_rows.time_rows;
        let load = CoreLoad {
            inventory: self.inventory,
            workspace,
            cancel: self.cancel,
            rows: layout.rows(),
            modulation_rows: table_rows as usize * DIT_MODALITIES,
            row_parallel_attention: self.row_parallel_attention,
        };
        let (modulations, loaded) = std::thread::scope(|scope| {
            let core = scope.spawn(move || load.run());
            let modulations = (|| -> Result<(Vec<Vec<u16>>, Vec<u16>)> {
                let mut modulations = Vec::with_capacity(BLOCKS);
                for block in 0..BLOCKS {
                    if self.cancel.is_cancelled() {
                        return Err(Error::runtime("MiniMax H3 AdaLN precompute cancelled"));
                    }
                    modulations.push(self.block_modulation(
                        block,
                        time_embedding,
                        block == 0,
                        table_rows,
                    )?);
                }
                let final_modulation = self.final_modulation(time_embedding, table_rows)?;
                Ok((modulations, final_modulation))
            })();
            (modulations, core.join())
        });
        let (modulations, final_modulation) = modulations?;
        let loaded = loaded.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        let missing_block =
            loaded.sessions.len() != BLOCKS || loaded.sessions.iter().any(Option::is_none);
        if let Some(error) = loaded.error {
            return Err(error);
        }
        if missing_block {
            return Err(Error::runtime("MiniMax H3 core load did not return every block"));
        }
        let telemetry = &mut self.telemetry;
        telemetry.core_load_ms += loaded.load_ms;
        telemetry.core_weight_bytes += loaded.weight_bytes;
        telemetry.scratch_bytes += loaded.scratch_bytes;
        telemetry.core_gemm_plan_validations += loaded.gemm_plan_validations;
        telemetry.cumulative_allocation_bytes += loaded.cumulative_allocation_bytes;
        let mut blocks: Vec<DitBlockSession> = loaded.sessions.into_iter().flatten().collect();
        for (block, modulation) in blocks.iter_mut().zip(&modulations) {
            let prepare_begin = Instant::now();
            block.prepare_constants(modulation, rope_cos, rope_sin, self.cancel)?;
            self.telemetry.core_load_ms += milliseconds(prepare_begin);
        }
        let block0_modulation = modulations.into_iter().next().unwrap_or_default();
        Ok(BuiltBlocks {
            blocks,
            block0_modulation,
            final_modulation,
            workspace: Arc::clone(workspace),
        })
    }
}
