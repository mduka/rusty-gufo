//! `Bf16Gemm`: the BF16 rocBLAS GEMMs of the DiT block with pinned solution
//! indices, the library default where rocBLAS lacks one, and the
//! two-execution byte check that admits a plan.

use gufo_hip::blas::{GemmProblem, Op, RocBlas, RocblasAlgo, RocblasStatus};
use gufo_hip::{Bf16, DeviceSlice, DeviceSliceMut, Stream};
use gufo_minimax_h3_kernels as kernels;

use super::layout::pinned_bf16_solution;
use crate::runtime::{Error, Result, hip_error};

/// One GEMM orientation (`Plan`): `batch` input rows, `rows` output features,
/// `columns` input features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plan {
    batch: usize,
    rows: usize,
    columns: usize,
    solution_index: i32,
    selected: bool,
}

/// The workspace's rocBLAS handle and its plans. The handle is created as
/// Gufo creates it (atomics not allowed, rocBLAS's own device memory) on the
/// workspace's stream; Gufo sets the stream of the calling block before each
/// call instead.
pub(super) struct Bf16Gemm {
    handle: Option<RocBlas>,
    plans: Vec<Plan>,
}

/// Scratch of the byte check: a copy of the first output and the first
/// mismatching index.
pub(super) struct Check<'a> {
    pub reference: DeviceSliceMut<'a, Bf16>,
    pub first_mismatch: DeviceSliceMut<'a, u64>,
}

impl Bf16Gemm {
    /// `Bf16Gemm()`: a failed handle creation leaves the GEMM without a
    /// handle, whose plans are refused.
    pub fn new(stream: &Stream) -> Self {
        Self { handle: RocBlas::new(stream).ok(), plans: Vec::with_capacity(4) }
    }

    /// `workspace_bytes`: the device memory rocBLAS holds for the handle.
    pub fn workspace_bytes(&self) -> u64 {
        self.handle
            .as_ref()
            .and_then(|handle| handle.device_memory_size().ok())
            .map_or(0, |bytes| bytes as u64)
    }

    /// `Prepare`.
    pub fn prepare(&mut self, batch: usize, rows: usize, columns: usize) -> Result<()> {
        let limit = i32::MAX as usize;
        if self.handle.is_none()
            || batch == 0
            || rows == 0
            || columns == 0
            || batch > limit
            || rows > limit
            || columns > limit
        {
            return Err(Error::runtime("invalid rocBLAS BF16 DiT matmul dimensions"));
        }
        if self.find(batch, rows, columns).is_none() {
            self.plans.push(Plan {
                batch,
                rows,
                columns,
                solution_index: pinned_bf16_solution(batch, rows, columns),
                selected: false,
            });
        }
        Ok(())
    }

    /// `TrustPinnedSolution`.
    pub fn trust_pinned_solution(
        &mut self,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        self.prepare(batch, rows, columns)?;
        let plan = self
            .find(batch, rows, columns)
            .ok_or_else(|| Error::runtime("rocBLAS BF16 DiT plan lookup failed"))?;
        self.plans[plan].selected = true;
        Ok(())
    }

    /// `SelectDeterministic`: runs the plan's solution (the library default
    /// when rocBLAS refuses the pinned index), keeps the output, runs it
    /// again and admits the plan when both outputs are equal byte for byte.
    #[allow(clippy::too_many_arguments)]
    pub fn select_deterministic(
        &mut self,
        stream: &Stream,
        weight: DeviceSlice<'_, Bf16>,
        input: DeviceSlice<'_, Bf16>,
        mut output: DeviceSliceMut<'_, Bf16>,
        check: Check<'_>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        self.prepare(batch, rows, columns)
            .map_err(|_| Error::runtime("cannot prepare deterministic rocBLAS DiT solution"))?;
        let plan = self
            .find(batch, rows, columns)
            .ok_or_else(|| Error::runtime("rocBLAS BF16 DiT plan lookup failed"))?;
        let output_elements = batch * rows;
        let solution = self.plans[plan].solution_index;
        let first =
            self.execute(stream, weight, input, output.reborrow(), batch, rows, columns, solution)?;
        if first.is_err() {
            // Solution indices belong to a rocBLAS database, not to a matrix
            // shape. Validate the current library's default when that
            // database no longer contains the previously qualified index.
            self.plans[plan].solution_index = 0;
            if let Err(status) =
                self.execute(stream, weight, input, output.reborrow(), batch, rows, columns, 0)?
            {
                return Err(Error::runtime(format!(
                    "rocBLAS BF16 DiT solution is unavailable: {}",
                    status.code
                )));
            }
        }
        let solution = self.plans[plan].solution_index;
        let Check { mut reference, mut first_mismatch } = check;
        let validate = "validate pinned rocBLAS DiT solution";
        let output_view = output.as_const().range(0..output_elements);
        stream
            .copy(output_view, reference.reborrow().range(0..output_elements))
            .map_err(|error| hip_error(validate, error))?;
        if self
            .execute(stream, weight, input, output.reborrow(), batch, rows, columns, solution)?
            .is_err()
        {
            return Err(hip_error(validate, "unknown error"));
        }
        stream
            .fill_bytes(first_mismatch.reborrow(), 0xFF)
            .map_err(|error| hip_error(validate, error))?;
        kernels::dit_first_mismatch(
            stream,
            reference.as_const().range(0..output_elements),
            output.as_const().range(0..output_elements),
            output_elements,
            first_mismatch.reborrow(),
        )
        .map_err(|error| hip_error(validate, error))?;
        let mut host_mismatch = [0u64];
        stream
            .download(first_mismatch.as_const(), &mut host_mismatch)
            .map_err(|error| hip_error(validate, error))?;
        if host_mismatch[0] != u64::MAX {
            return Err(Error::runtime(
                "pinned gfx1151 rocBLAS BF16 DiT solution is not deterministic",
            ));
        }
        self.plans[plan].selected = true;
        Ok(())
    }

    /// `Run`: the GEMM with its admitted solution.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        stream: &Stream,
        weight: DeviceSlice<'_, Bf16>,
        input: DeviceSlice<'_, Bf16>,
        output: DeviceSliceMut<'_, Bf16>,
        batch: usize,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        let plan = self
            .find(batch, rows, columns)
            .map(|plan| self.plans[plan])
            .filter(|plan| plan.selected)
            .ok_or_else(|| Error::runtime("rocBLAS BF16 DiT solution was not pinned"))?;
        if let Err(status) =
            self.execute(stream, weight, input, output, batch, rows, columns, plan.solution_index)?
        {
            return Err(Error::runtime(format!(
                "rocBLAS BF16 DiT matmul dispatch failed: {}",
                status.code
            )));
        }
        Ok(())
    }

    fn find(&self, batch: usize, rows: usize, columns: usize) -> Option<usize> {
        self.plans
            .iter()
            .position(|plan| plan.batch == batch && plan.rows == rows && plan.columns == columns)
    }

    /// `Execute`: `output[batch][rows] = input[batch][columns] ·
    /// weight[rows][columns]ᵀ` (`rocblas_gemm_ex`, A = weight transposed,
    /// B = input, C = D = output, F32 compute). The inner result is
    /// rocBLAS's refusal; the outer one an argument gufo-hip refused.
    #[allow(clippy::too_many_arguments)]
    fn execute(
        &self,
        stream: &Stream,
        weight: DeviceSlice<'_, Bf16>,
        input: DeviceSlice<'_, Bf16>,
        output: DeviceSliceMut<'_, Bf16>,
        batch: usize,
        rows: usize,
        columns: usize,
        solution_index: i32,
    ) -> Result<std::result::Result<(), RocblasStatus>> {
        let handle = self
            .handle
            .as_ref()
            .ok_or_else(|| Error::runtime("invalid rocBLAS BF16 DiT matmul dimensions"))?;
        let problem = GemmProblem { trans_a: Op::T, trans_b: Op::N, m: rows, n: batch, k: columns };
        handle
            .gemm_ex(
                stream,
                problem,
                weight,
                columns,
                input,
                columns,
                None,
                output,
                rows,
                RocblasAlgo::Solution(solution_index),
            )
            .map_err(|error| hip_error("rocBLAS BF16 DiT matmul", error))
    }
}
