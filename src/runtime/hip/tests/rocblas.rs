//! rocBLAS through the shim, as MiniMax H3's C++ code calls it:
//! cargo test -p gufo-hip --features gpu --test rocblas

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::blas::{GemmProblem, Op, RocBlas, RocblasAlgo, Strides};
use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, ErrorKind, HipError, LaunchError, Stream};

/// Gufo's pinned gfx1151 BF16 solution of the DiT and denoiser GEMMs
/// (`kGfx1151RocblasBf16Solution`).
const BF16_SOLUTION: i32 = -1_162_085_109;
/// Gufo's pinned VisualVAE F32 solution (`kGfx1151RocblasF32CompactSolution`).
const F32_COMPACT_SOLUTION: i32 = -386;

fn device<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn host<T: DeviceCopy + Default>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut values = vec![T::default(); buffer.len()];
    stream.download(buffer.as_slice(), &mut values).unwrap();
    values
}

fn f32_values(len: usize, seed: u32) -> Vec<f32> {
    (0..len as u32)
        .map(|i| {
            let bits = i.wrapping_mul(2_654_435_761).wrapping_add(seed) >> 20;
            Bf16::from_f32(bits as f32 / 2048.0 - 1.0).to_f32()
        })
        .collect()
}

fn bf16(values: &[f32]) -> Vec<Bf16> {
    values.iter().map(|&value| Bf16::from_f32(value)).collect()
}

/// Gufo's projection: `out[batch][rows] = W[rows][columns] · in[batch][columns]`,
/// i.e. column-major `C (rows × batch) = W^T · X` with W stored
/// `columns × rows` (`rocblas_operation_transpose`, `none`).
fn projection(rows: usize, batch: usize, columns: usize) -> GemmProblem {
    GemmProblem { trans_a: Op::T, trans_b: Op::N, m: rows, n: batch, k: columns }
}

/// f64 reference of the projection.
fn reference(weight: &[f32], input: &[f32], rows: usize, batch: usize, columns: usize) -> Vec<f64> {
    (0..batch * rows)
        .map(|index| {
            let (b, r) = (index / rows, index % rows);
            (0..columns)
                .map(|i| f64::from(weight[r * columns + i]) * f64::from(input[b * columns + i]))
                .sum()
        })
        .collect()
}

fn assert_close(got: impl IntoIterator<Item = f32>, want: &[f64], tolerance: f64) {
    for (index, (got, &want)) in got.into_iter().zip(want).enumerate() {
        assert!(
            (f64::from(got) - want).abs() <= tolerance * want.abs().max(1.0),
            "element {index}: {got} against {want}"
        );
    }
}

/// The DiT's `Bf16Gemm`: the pinned solution, or the library default (0)
/// where rocBLAS refuses it, then two executions that must agree byte for
/// byte.
#[test]
fn a_pinned_bf16_solution_falls_back_and_repeats_bytes() {
    let stream = Stream::new().unwrap();
    let blas = RocBlas::new(&stream).unwrap();
    let (rows, batch, columns) = (96, 7, 256);
    let (w, x) = (f32_values(rows * columns, 1), f32_values(batch * columns, 7));
    let (weight, input) = (device(&stream, &bf16(&w)), device(&stream, &bf16(&x)));
    let mut output = stream.alloc::<Bf16>(batch * rows).unwrap();
    let problem = projection(rows, batch, columns);
    let run = |algo, output: &mut DeviceBuffer<Bf16>| {
        blas.gemm_ex(
            &stream,
            problem,
            weight.as_slice(),
            columns,
            input.as_slice(),
            columns,
            None,
            output.as_mut_slice(),
            rows,
            algo,
        )
        .unwrap()
    };
    let mut algo = RocblasAlgo::Solution(BF16_SOLUTION);
    if run(algo, &mut output).is_err() {
        algo = RocblasAlgo::Solution(0);
        run(algo, &mut output).unwrap();
    }
    let first = host(&stream, &output);
    assert_close(first.iter().map(|v| v.to_f32()), &reference(&w, &x, rows, batch, columns), 1e-2);
    run(algo, &mut output).unwrap();
    assert_eq!(host(&stream, &output), first);
    assert!(blas.device_memory_size().is_ok());
}

/// The vision tower's `Linear`: BF16 operands, F32 output, the standard
/// algorithm.
#[test]
fn bf16_operands_write_f32() {
    let stream = Stream::new().unwrap();
    let blas = RocBlas::new(&stream).unwrap();
    let (rows, batch, columns) = (48, 5, 128);
    let (w, x) = (f32_values(rows * columns, 3), f32_values(batch * columns, 5));
    let (weight, input) = (device(&stream, &bf16(&w)), device(&stream, &bf16(&x)));
    let mut output = stream.alloc::<f32>(batch * rows).unwrap();
    blas.gemm_ex(
        &stream,
        projection(rows, batch, columns),
        weight.as_slice(),
        columns,
        input.as_slice(),
        columns,
        None,
        output.as_mut_slice(),
        rows,
        RocblasAlgo::Standard,
    )
    .unwrap()
    .unwrap();
    assert_close(host(&stream, &output), &reference(&w, &x, rows, batch, columns), 1e-4);
}

/// F32 projections (denoiser, AudioVAE, encoder; the VisualVAE with its
/// pinned compact solution or the default): `gemm_ex` and `gemm_f32` give
/// the same bits for the standard algorithm, including a one-column GEMM.
#[test]
fn f32_projections_match_gemm_f32() {
    let stream = Stream::new().unwrap();
    let blas = RocBlas::new(&stream).unwrap();
    for (rows, batch, columns) in [(64, 9, 96), (64, 1, 96)] {
        let (w, x) = (f32_values(rows * columns, 11), f32_values(batch * columns, 13));
        let (weight, input) = (device(&stream, &w), device(&stream, &x));
        let problem = projection(rows, batch, columns);
        let mut ex = stream.alloc::<f32>(batch * rows).unwrap();
        blas.gemm_ex(
            &stream,
            problem,
            weight.as_slice(),
            columns,
            input.as_slice(),
            columns,
            None,
            ex.as_mut_slice(),
            rows,
            RocblasAlgo::Standard,
        )
        .unwrap()
        .unwrap();
        let mut f32_path = stream.alloc::<f32>(batch * rows).unwrap();
        blas.gemm_f32(
            &stream,
            Op::T,
            Op::N,
            rows,
            batch,
            columns,
            weight.as_slice(),
            columns,
            input.as_slice(),
            columns,
            None,
            f32_path.as_mut_slice(),
            rows,
        )
        .unwrap();
        let want = reference(&w, &x, rows, batch, columns);
        let got = host(&stream, &ex);
        assert_close(got.iter().copied(), &want, 1e-4);
        let bits = |values: Vec<f32>| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(got), bits(host(&stream, &f32_path)));

        let mut pinned = stream.alloc::<f32>(batch * rows).unwrap();
        let mut call = |algo| {
            blas.gemm_ex(
                &stream,
                problem,
                weight.as_slice(),
                columns,
                input.as_slice(),
                columns,
                None,
                pinned.as_mut_slice(),
                rows,
                algo,
            )
            .unwrap()
        };
        if call(RocblasAlgo::Solution(F32_COMPACT_SOLUTION)).is_err() {
            call(RocblasAlgo::Solution(0)).unwrap();
        }
        assert_close(host(&stream, &pinned), &want, 1e-4);
    }
}

/// A solution index the database lacks comes back as rocBLAS's status, and
/// the handle keeps working.
#[test]
fn an_unknown_solution_returns_its_status() {
    let stream = Stream::new().unwrap();
    let blas = RocBlas::new(&stream).unwrap();
    let (rows, batch, columns) = (32, 4, 64);
    let (w, x) = (f32_values(rows * columns, 17), f32_values(batch * columns, 19));
    let (weight, input) = (device(&stream, &w), device(&stream, &x));
    let mut output = stream.alloc::<f32>(batch * rows).unwrap();
    let mut call = |algo| {
        blas.gemm_ex(
            &stream,
            projection(rows, batch, columns),
            weight.as_slice(),
            columns,
            input.as_slice(),
            columns,
            None,
            output.as_mut_slice(),
            rows,
            algo,
        )
        .unwrap()
    };
    let status = call(RocblasAlgo::Solution(i32::MAX - 7)).unwrap_err();
    assert_ne!(status.code, 0);
    assert_eq!(status.operation, "rocblas_gemm_ex");
    let error = LaunchError::from(status);
    assert!(matches!(error, LaunchError::Hip(HipError { kind: ErrorKind::Blas, .. })), "{error}");
    call(RocblasAlgo::Standard).unwrap();
    assert_close(host(&stream, &output), &reference(&w, &x, rows, batch, columns), 1e-4);
}

/// The VisualVAE's attention: heads interleaved in one token row
/// (`lda = ldb = heads · dim`, head stride `dim`), scores scaled by alpha,
/// then values written back interleaved (output problems disjoint by rows).
#[test]
fn strided_batched_attention_with_interleaved_heads() {
    let stream = Stream::new().unwrap();
    let blas = RocBlas::new(&stream).unwrap();
    let (heads, dim, sequence, scale) = (3usize, 16usize, 10usize, 0.25f32);
    let width = heads * dim;
    let (q, k, v) = (
        f32_values(sequence * width, 23),
        f32_values(sequence * width, 29),
        f32_values(sequence * width, 31),
    );
    let (query, key, value) = (device(&stream, &q), device(&stream, &k), device(&stream, &v));
    let mut scores = stream.alloc::<f32>(heads * sequence * sequence).unwrap();
    blas.gemm_strided_batched_ex(
        &stream,
        GemmProblem { trans_a: Op::T, trans_b: Op::N, m: sequence, n: sequence, k: dim },
        scale,
        key.as_slice(),
        width,
        query.as_slice(),
        width,
        scores.as_mut_slice(),
        sequence,
        Strides { count: heads, a: dim, b: dim, c: sequence * sequence },
    )
    .unwrap()
    .unwrap();
    // scores[h][query][key] = scale · q[query][h] · k[key][h].
    let want: Vec<f64> = (0..heads * sequence * sequence)
        .map(|index| {
            let (h, rest) = (index / (sequence * sequence), index % (sequence * sequence));
            let (query_row, key_row) = (rest / sequence, rest % sequence);
            let dot: f64 = (0..dim)
                .map(|d| {
                    f64::from(q[query_row * width + h * dim + d])
                        * f64::from(k[key_row * width + h * dim + d])
                })
                .sum();
            f64::from(scale) * dot
        })
        .collect();
    let got = host(&stream, &scores);
    assert_close(got.iter().copied(), &want, 1e-4);

    let mut output = stream.alloc::<f32>(sequence * width).unwrap();
    blas.gemm_strided_batched_ex(
        &stream,
        GemmProblem { trans_a: Op::N, trans_b: Op::N, m: dim, n: sequence, k: sequence },
        1.0,
        value.as_slice(),
        width,
        scores.as_slice(),
        sequence,
        output.as_mut_slice(),
        width,
        Strides { count: heads, a: dim, b: sequence * sequence, c: dim },
    )
    .unwrap()
    .unwrap();
    // output[query][h][d] = Σ_key scores[h][query][key] · v[key][h][d].
    let want: Vec<f64> = (0..sequence * width)
        .map(|index| {
            let (query_row, rest) = (index / width, index % width);
            let (h, d) = (rest / dim, rest % dim);
            (0..sequence)
                .map(|key_row| {
                    f64::from(got[h * sequence * sequence + query_row * sequence + key_row])
                        * f64::from(v[key_row * width + h * dim + d])
                })
                .sum()
        })
        .collect();
    assert_close(host(&stream, &output), &want, 1e-4);
}

#[test]
fn extents_streams_and_overlaps_are_checked() {
    let stream = Stream::new().unwrap();
    let blas = RocBlas::new(&stream).unwrap();
    let (rows, batch, columns) = (32, 3, 64);
    let weight = device(&stream, &f32_values(rows * columns, 37));
    let input = device(&stream, &f32_values(batch * columns, 41));
    let problem = projection(rows, batch, columns);
    let mut short = stream.alloc::<f32>(batch * rows - 1).unwrap();
    let error = blas
        .gemm_ex(
            &stream,
            problem,
            weight.as_slice(),
            columns,
            input.as_slice(),
            columns,
            None,
            short.as_mut_slice(),
            rows,
            RocblasAlgo::Standard,
        )
        .unwrap_err();
    assert!(matches!(error, LaunchError::ExtentTooShort { param: "c", .. }), "{error}");
    let mut output = stream.alloc::<f32>(batch * rows).unwrap();
    let error = blas
        .gemm_ex(
            &stream,
            problem,
            weight.as_slice(),
            columns - 1,
            input.as_slice(),
            columns,
            None,
            output.as_mut_slice(),
            rows,
            RocblasAlgo::Standard,
        )
        .unwrap_err();
    assert!(matches!(error, LaunchError::InvalidArgument { param: "a", .. }), "{error}");
    let other = Stream::new().unwrap();
    let error = blas
        .gemm_ex(
            &other,
            problem,
            weight.as_slice(),
            columns,
            input.as_slice(),
            columns,
            None,
            output.as_mut_slice(),
            rows,
            RocblasAlgo::Standard,
        )
        .unwrap_err();
    assert!(
        matches!(error, LaunchError::Hip(HipError { kind: ErrorKind::Refused, .. })),
        "{error}"
    );
    let mut overlapping = stream.alloc::<f32>(2 * batch * rows).unwrap();
    let error = blas
        .gemm_strided_batched_ex(
            &stream,
            problem,
            1.0,
            weight.as_slice(),
            columns,
            input.as_slice(),
            columns,
            overlapping.as_mut_slice(),
            rows,
            Strides { count: 2, a: 0, b: 0, c: rows },
        )
        .unwrap_err();
    assert!(matches!(error, LaunchError::InvalidArgument { param: "c", .. }), "{error}");
}
