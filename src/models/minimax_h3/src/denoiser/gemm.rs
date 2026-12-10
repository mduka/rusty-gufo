//! The denoiser's rocBLAS GEMMs: BF16 with gfx1151's pinned solution and
//! the two-execution byte check of each plan (`Bf16Gemm`, the text refiner
//! and the AdaLN projections), and F32 with the standard algorithm
//! (`F32Gemm`, the patch projections and the output heads). Both compute
//! `output[batch][rows] = input[batch][columns] · weight[rows][columns]ᵀ`
//! in f32 on handles without atomics.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.hip`
//! (`Bf16Gemm`, `F32Gemm`).
//!
//! Owner: WP4 (denoiser).

use gufo_hip::blas::{BlasElement, GemmProblem, Op, RocBlas, RocblasAlgo, RocblasStatus};
use gufo_hip::{Bf16, DeviceSlice, DeviceSliceMut, LaunchError, Stream};
use gufo_minimax_h3_kernels as kernels;

use crate::runtime::{Error, Result, hip_error};

/// `kGfx1151RocblasBf16Solution`.
const GFX1151_ROCBLAS_BF16_SOLUTION: i32 = -1_162_085_109;

/// `rocblas_gemm_ex` with `op(A) = weightᵀ` (`rows × columns`, leading
/// dimension `columns`), `B = input` and `C = D = output`, alpha 1, beta 0.
#[allow(clippy::too_many_arguments)]
fn execute<T: BlasElement>(
    blas: &RocBlas,
    stream: &Stream,
    weight: DeviceSlice<'_, T>,
    input: DeviceSlice<'_, T>,
    output: DeviceSliceMut<'_, T>,
    batch: usize,
    rows: usize,
    columns: usize,
    algo: RocblasAlgo,
) -> std::result::Result<std::result::Result<(), RocblasStatus>, LaunchError> {
    let problem = GemmProblem { trans_a: Op::T, trans_b: Op::N, m: rows, n: batch, k: columns };
    blas.gemm_ex(stream, problem, weight, columns, input, columns, None, output, rows, algo)
}

/// A failed step of the plan check (`HipError("validate MiniMax H3 BF16
/// GEMM", status)`).
fn validate_error(error: impl std::fmt::Display) -> Error {
    hip_error("validate MiniMax H3 BF16 GEMM", error)
}

fn fits_rocblas_int(value: usize) -> bool {
    value != 0 && value <= i32::MAX as usize
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plan {
    batch: usize,
    rows: usize,
    columns: usize,
    selected: bool,
}

/// `Bf16Gemm`: BF16 operands and output, f32 compute, the pinned gfx1151
/// solution or, once rocBLAS refuses it, the library default; a shape runs
/// only after [`Bf16Gemm::select`] checked that two executions write the
/// same bytes.
pub(super) struct Bf16Gemm {
    blas: Option<RocBlas>,
    plans: Vec<Plan>,
    solution_index: i32,
}

impl Bf16Gemm {
    /// A handle on `stream`; a failed creation leaves none, and every call
    /// fails as Gufo's do with a null handle.
    pub(super) fn new(stream: &Stream) -> Self {
        Self {
            blas: RocBlas::new(stream).ok(),
            plans: Vec::with_capacity(8),
            solution_index: GFX1151_ROCBLAS_BF16_SOLUTION,
        }
    }

    fn find(&mut self, batch: usize, rows: usize, columns: usize) -> Option<&mut Plan> {
        self.plans
            .iter_mut()
            .find(|plan| plan.batch == batch && plan.rows == rows && plan.columns == columns)
    }

    /// `Select`: runs the GEMM with the current solution (falling back to
    /// the default when rocBLAS refuses the pinned one), then again, and
    /// compares the two outputs bit for bit (`LaunchFirstMismatch`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select(
        &mut self,
        stream: &Stream,
        weight: DeviceSlice<'_, Bf16>,
        input: DeviceSlice<'_, Bf16>,
        mut output: DeviceSliceMut<'_, Bf16>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let prepare_error = || Error::runtime("cannot prepare MiniMax H3 deterministic BF16 GEMM");
        if self.blas.is_none()
            || !fits_rocblas_int(batch)
            || !fits_rocblas_int(rows)
            || !fits_rocblas_int(columns)
        {
            return Err(prepare_error());
        }
        if self.find(batch, rows, columns).is_none() {
            self.plans.push(Plan { batch, rows, columns, selected: false });
        }
        let mut reference =
            stream.alloc_persistent::<Bf16>(batch * rows).map_err(|_| prepare_error())?;
        let mut first_mismatch = stream.alloc_persistent::<u64>(1).map_err(|_| prepare_error())?;
        let Some(blas) = &self.blas else { return Err(prepare_error()) };
        let run = |solution: i32, output: DeviceSliceMut<'_, Bf16>| {
            execute(
                blas,
                stream,
                weight,
                input,
                output,
                batch,
                rows,
                columns,
                RocblasAlgo::Solution(solution),
            )
            .map_err(|error| hip_error("MiniMax H3 BF16 GEMM", error))
        };
        if run(self.solution_index, output.reborrow())?.is_err() {
            // Solution indices belong to a rocBLAS database, not to a shape:
            // validate the current library's default when the database no
            // longer holds the pinned index (as the DiT GEMM does).
            self.solution_index = 0;
            if run(0, output.reborrow())?.is_err() {
                return Err(Error::runtime(
                    "pinned gfx1151 MiniMax H3 BF16 GEMM solution is unavailable",
                ));
            }
        }
        stream.copy(output.as_const(), reference.as_mut_slice()).map_err(validate_error)?;
        if run(self.solution_index, output.reborrow())?.is_err() {
            return Err(Error::runtime("validate MiniMax H3 BF16 GEMM: unknown error"));
        }
        stream.fill_bytes(first_mismatch.as_mut_slice(), 0xFF).map_err(validate_error)?;
        kernels::dit_first_mismatch(
            stream,
            reference.as_slice(),
            output.as_const(),
            batch * rows,
            first_mismatch.as_mut_slice(),
        )
        .map_err(validate_error)?;
        let mut mismatch = [0u64];
        stream.download(first_mismatch.as_slice(), &mut mismatch).map_err(validate_error)?;
        drop((reference, first_mismatch));
        if mismatch[0] != u64::MAX {
            return Err(Error::runtime("MiniMax H3 BF16 GEMM is not byte deterministic"));
        }
        if let Some(plan) = self.find(batch, rows, columns) {
            plan.selected = true;
        }
        Ok(())
    }

    /// `Run`: a shape [`Bf16Gemm::select`] validated.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &mut self,
        stream: &Stream,
        weight: DeviceSlice<'_, Bf16>,
        input: DeviceSlice<'_, Bf16>,
        output: DeviceSliceMut<'_, Bf16>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let selected = self.find(batch, rows, columns).is_some_and(|plan| plan.selected);
        let Some(blas) = self.blas.as_ref().filter(|_| selected) else {
            return Err(Error::runtime("MiniMax H3 BF16 GEMM plan is not selected"));
        };
        let algo = RocblasAlgo::Solution(self.solution_index);
        execute(blas, stream, weight, input, output, batch, rows, columns, algo)
            .map_err(|error| hip_error("MiniMax H3 BF16 GEMM", error))?
            .map_err(|status| {
                Error::runtime(format!("MiniMax H3 BF16 GEMM dispatch failed: {}", status.code))
            })
    }
}

/// `F32Gemm`: F32 operands, output and compute with the standard algorithm.
pub(super) struct F32Gemm {
    blas: Option<RocBlas>,
}

impl F32Gemm {
    pub(super) fn new(stream: &Stream) -> Self {
        Self { blas: RocBlas::new(stream).ok() }
    }

    /// `workspace_bytes`: rocBLAS's device memory of the handle now.
    pub(super) fn workspace_bytes(&self) -> u64 {
        self.blas.as_ref().and_then(|blas| blas.device_memory_size().ok()).unwrap_or(0) as u64
    }

    /// `Run`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        stream: &Stream,
        weight: DeviceSlice<'_, f32>,
        input: DeviceSlice<'_, f32>,
        output: DeviceSliceMut<'_, f32>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let Some(blas) = self.blas.as_ref().filter(|_| {
            fits_rocblas_int(batch) && fits_rocblas_int(rows) && fits_rocblas_int(columns)
        }) else {
            return Err(Error::runtime("invalid MiniMax H3 F32 projection GEMM"));
        };
        execute(blas, stream, weight, input, output, batch, rows, columns, RocblasAlgo::Standard)
            .map_err(|error| hip_error("MiniMax H3 F32 projection GEMM", error))?
            .map_err(|status| {
                Error::runtime(format!("MiniMax H3 F32 projection GEMM failed: {}", status.code))
            })
    }
}
