//! Low-rank updates against an FP64 oracle, the finite check of adapted
//! logits, and the device factors and plans (upstream
//! `tests/runtime/lora/low_rank_test.cpp` and the logits check of
//! `tests/support/lora_nonfinite.hpp`):
//! cargo test --profile gpu-test -p gufo-lora --features gpu --test low_rank
//!
//! Left out: Sum, whose launcher only DeepSeek V4.1 Flash uses. Indexed and
//! IndexedTile check the launchers the engines call: F32 rows in their own
//! order and IEEE half rows in pair order with runs; their compact row map
//! is Inkling 2's MoE route, checked with Inkling's kernels, and IndexedTile's
//! FP32-input runs have no caller and no launcher. Other differences from the
//! C++ checks: the tile's block size is the launcher's own choice, so Tile
//! compares rows alone with the whole and the shifted batch only; Rust code
//! cannot set x86 denormals-are-zero without `unsafe`, so FactorStorage and
//! the oracle see subnormals in the default mode (both compare bits, so the
//! mode cannot change them); UploadStaging checks every stored value but not
//! the host peak, which would need a counting allocator (`unsafe`); and
//! SlotScratch does not check that a switch leaves other streams running,
//! since an install touches no device state here.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::unwrap_used)]

#[path = "support/dense_lora_oracle.rs"]
mod oracle;

/// The FP64 oracle reads a float32 subnormal factor exactly
/// (`CheckOracleUnderDaz`, without the mode).
#[test]
fn the_oracle_widens_float32_subnormals_exactly() {
    let subnormal = f32::from_bits(1 << 19);
    assert_eq!(oracle::original_f32(&[subnormal])[0].to_bits(), 2f64.powi(-130).to_bits());
    assert_eq!(oracle::original_f32(&[-subnormal])[0], -(2f64.powi(-130)));
    assert_eq!(oracle::original_f32(&[1.5])[0], 1.5);
}

#[cfg(feature = "gpu")]
mod gpu {
    use std::sync::Arc;

    use gufo_core::GgmlType;
    use gufo_core::text::lora::{TextLoraSelection, TextLoraTerm, text_lora_multiplier};
    use gufo_hip::{
        DeviceBuffer, DeviceIndices, DeviceSlice, DeviceSliceMut, F16, IndexSlice, IndexSpec,
        LaunchError, Stream,
    };
    use gufo_lora::device::{
        DeviceLoraAdapter, DeviceLoraFactor, DeviceLoraModel, DeviceLoraPlan, LORA_SCRATCH_FLOATS,
        LowRankRegime, check_lora_logits, register_device_lora, upload_device_lora,
    };
    use gufo_lora::fixture::{
        DEFAULT_SEED, FactorFixture, TemporaryDirectory, text_lora_metadata, write_text_lora,
    };
    use gufo_lora::text_adapter::{TextAdapter, TextLayout, TextPair, TextSite, read_text_adapter};
    use gufo_lora_kernels as k;
    use sha2::{Digest, Sha256};

    use super::oracle::{self, bit_equal, download, upload};

    /// `v * 2^e`, rounded once.
    fn ldexp(v: f32, e: i32) -> f32 {
        (f64::from(v) * 2f64.powi(e)) as f32
    }

    /// 2^e as f32, subnormals included.
    fn exp2(e: i32) -> f32 {
        2f64.powi(e) as f32
    }

    /// Uniform in [-scale, scale) (the C++ test's `Generator`).
    struct Generator(u32);

    impl Generator {
        fn next(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            scale * ((self.0 >> 8) as f32 / 8_388_608.0 - 1.0)
        }
    }

    /// A factor in device storage: IEEE half, with the values rounded in
    /// place so a reference sees what the kernel reads, or float32
    /// (`Upload`).
    struct Factor {
        half: Option<DeviceBuffer<F16>>,
        single: Option<DeviceBuffer<f32>>,
    }

    impl Factor {
        fn upload(stream: &Stream, values: &mut [f32], half: bool) -> Self {
            if !half {
                return Self { half: None, single: Some(upload(stream, values)) };
            }
            let stored: Vec<F16> = values.iter().map(|&v| F16::from_f32(v)).collect();
            for (value, stored) in values.iter_mut().zip(&stored) {
                *value = stored.to_f32();
            }
            Self { half: Some(upload(stream, &stored)), single: None }
        }

        fn half(&self) -> Option<DeviceSlice<'_, F16>> {
            self.half.as_ref().map(DeviceBuffer::as_slice)
        }

        fn single(&self) -> Option<DeviceSlice<'_, f32>> {
            self.single.as_ref().map(DeviceBuffer::as_slice)
        }
    }

    /// The same rows as FP32 and as IEEE half.
    struct Input {
        x32: DeviceBuffer<f32>,
        x16: DeviceBuffer<F16>,
        inputs: usize,
    }

    impl Input {
        fn new(stream: &Stream, x: &[f32], x16: &[F16], inputs: usize) -> Self {
            Self { x32: upload(stream, x), x16: upload(stream, x16), inputs }
        }
    }

    /// One low-rank launch over `rows` rows of `input` from row `first`.
    fn launch(
        stream: &Stream,
        input: &Input,
        half: bool,
        first: usize,
        rows: usize,
        a: &Factor,
        b: &Factor,
        multiplier: f32,
        y: DeviceSliceMut<'_, f32>,
        outputs: u32,
        rank: u32,
        matrix: bool,
        scratch: Option<DeviceSliceMut<'_, f32>>,
        tile_threads: u32,
        pitch: u32,
    ) -> Result<(), LaunchError> {
        let range = first * input.inputs..(first + rows) * input.inputs;
        let (rows, inputs) = (rows as u32, input.inputs as u32);
        if half {
            k::low_rank_add_fp16(
                stream,
                input.x16.slice(range),
                a.half(),
                a.single(),
                b.half(),
                b.single(),
                multiplier,
                y,
                rows,
                inputs,
                outputs,
                rank,
                matrix,
                scratch,
                tile_threads,
                pitch,
            )
        } else {
            k::low_rank_add(
                stream,
                input.x32.slice(range),
                a.half(),
                a.single(),
                b.half(),
                b.single(),
                multiplier,
                y,
                rows,
                inputs,
                outputs,
                rank,
                matrix,
                scratch,
                tile_threads,
                pitch,
            )
        }
    }

    fn halves(x: &[f32]) -> (Vec<F16>, Vec<f32>) {
        let half: Vec<F16> = x.iter().map(|&v| F16::from_f32(v)).collect();
        let values = half.iter().map(|v| v.to_f32()).collect();
        (half, values)
    }

    /// Which bound `expect_dense` applies: float32 arithmetic, or the F16
    /// tile's with the input as F16 or FP32.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Bound {
        Float32,
        TileF16,
        TileFp32,
    }

    /// The bound of matrix work with half factors, as `LaunchLowRankAdd`
    /// routes it: the tile above rank 4 for widths that are a multiple of
    /// 16, except FP32 input wider than 2,048 below rank 16 (`MatrixBound`).
    fn matrix_bound(inputs: u32, rank: u32, half_input: bool) -> Bound {
        if rank <= 4
            || inputs == 0
            || !inputs.is_multiple_of(16)
            || (!half_input && inputs > 2048 && rank < 16)
        {
            return Bound::Float32;
        }
        if half_input { Bound::TileF16 } else { Bound::TileFp32 }
    }

    /// Checks y0 + m * B (A x) against FP64 with the site oracle's
    /// magnitude-weighted bound, 2 eps (|y0| + |expected|) + 1e-6 sum |m b a
    /// x|, and for the tile its slack (`ExpectDense`).
    fn expect_dense(
        x: &[f32],
        a: &[f32],
        b: &[f32],
        m: f64,
        initial: &[f32],
        got: &[f32],
        rows: usize,
        inputs: usize,
        outputs: usize,
        rank: usize,
        what: &str,
        kind: Bound,
    ) {
        expect_rows(x, a, b, m, initial, got, rows, inputs, outputs, rank, what, kind, false);
    }

    /// [`expect_dense`], with outputs rounded to IEEE half once when
    /// `half_output` (`ExpectDense`'s `half_output`): the bound then grows by
    /// half an ulp of the result, at least 2^-25.
    fn expect_rows(
        x: &[f32],
        a: &[f32],
        b: &[f32],
        m: f64,
        initial: &[f32],
        got: &[f32],
        rows: usize,
        inputs: usize,
        outputs: usize,
        rank: usize,
        what: &str,
        kind: Bound,
        half_output: bool,
    ) {
        let eps = f64::from(f32::EPSILON);
        let wide: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
        let mut w = vec![0.0f64; rank];
        for r in 0..rows {
            let row = oracle::shrink(
                &wide,
                &x[r * inputs..(r + 1) * inputs],
                rank,
                kind != Bound::TileFp32,
                false,
            );
            for o in 0..outputs {
                let (mut expected, mut bound) = (0.0f64, 0.0f64);
                for k in 0..rank {
                    w[k] = m * f64::from(b[o * rank + k]);
                    expected += w[k] * row.t[k];
                    bound += w[k].abs() * row.magnitude[k];
                }
                let at = r * outputs + o;
                let base = f64::from(initial[at]);
                let tile = if kind == Bound::Float32 {
                    0.0
                } else {
                    oracle::tile_slack(&row, &w, bound, inputs)
                };
                let mut tolerance =
                    2.0 * eps * (base.abs() + (base + expected).abs()) + 1e-6 * bound + tile;
                if half_output {
                    tolerance +=
                        2f64.powi(-25).max(2f64.powi(-11) * ((base + expected).abs() + tolerance));
                }
                assert!(
                    (f64::from(got[at]) - (base + expected)).abs() <= tolerance,
                    "{what}: incorrect update at row {r} output {o}: {} against {}",
                    got[at],
                    base + expected
                );
            }
        }
    }

    /// The dense site widths (in, out) the supported text models declare.
    const SITE_WIDTHS: [(u32, u32); 13] = [
        (6144, 2560),
        (640, 2560),
        (6144, 5120),
        (17408, 5120),
        (3072, 2304),
        (1152, 2304),
        (4096, 2048),
        (512, 2048),
        (5120, 48),
        (5120, 1024),
        (5120, 6144),
        (5120, 10240),
        (5120, 12288),
    ];

    /// Around the kernel's 4-wide rank chunk and the tile's 64-rank pass,
    /// and the largest rank.
    const SWEEP_RANKS: [u32; 11] = [1, 3, 4, 5, 8, 16, 64, 65, 128, 256, 512];

    /// Every real site width and ranks around the 4-wide chunk, against
    /// FP64, with both input types. Each row computed alone equals the same
    /// row inside any batch in the same regime, bit for bit
    /// (`CheckDenseSweep`).
    #[test]
    fn dense_sweep() {
        const ROWS: usize = 8;
        let stream = Stream::new().unwrap();
        let multiplier = 0.75f32;
        for (inputs, outputs) in SITE_WIDTHS {
            for rank in SWEEP_RANKS {
                let (n_in, n_out, n_rank) = (inputs as usize, outputs as usize, rank as usize);
                let shape = format!("{inputs}->{outputs} rank {rank}");
                let mut rng = Generator(
                    inputs
                        .wrapping_mul(131)
                        .wrapping_add(outputs.wrapping_mul(7))
                        .wrapping_add(rank),
                );
                let x: Vec<f32> = (0..ROWS * n_in).map(|_| rng.next(1.0)).collect();
                let initial: Vec<f32> = (0..ROWS * n_out).map(|_| rng.next(1.0)).collect();
                let a_scale = 1.0 / (inputs as f32).sqrt();
                let a_host: Vec<f32> = (0..n_rank * n_in).map(|_| rng.next(a_scale)).collect();
                let b_host: Vec<f32> = (0..n_out * n_rank).map(|_| rng.next(0.05)).collect();
                let (x16, x16_values) = halves(&x);
                let input = Input::new(&stream, &x, &x16, n_in);
                for half_factors in [true, false] {
                    for half in [false, true] {
                        // Rounding in Factor::upload changes these copies only.
                        let (mut a_values, mut b_values) = (a_host.clone(), b_host.clone());
                        let mut a = Factor::upload(&stream, &mut a_values, half_factors);
                        let mut b = Factor::upload(&stream, &mut b_values, half_factors);
                        let what = format!(
                            "{shape}{}{}",
                            if half { " F16" } else { " F32" },
                            if half_factors {
                                " input, F16 factors"
                            } else {
                                " input, FP32 factors"
                            }
                        );
                        let mut tmp = stream.alloc::<f32>(ROWS * n_rank).unwrap();
                        let mut batch = upload(&stream, &initial);
                        let mut single = upload(&stream, &initial);
                        let mut small_alone = Vec::new();
                        for regime in [LowRankRegime::SmallRows, LowRankRegime::Matrix] {
                            let small = regime == LowRankRegime::SmallRows;
                            let scratch = small && rank > 4;
                            let count = if small { ROWS } else { 3 };
                            stream.upload(&initial, single.as_mut_slice()).unwrap();
                            for r in 0..count {
                                launch(
                                    &stream,
                                    &input,
                                    half,
                                    r,
                                    1,
                                    &a,
                                    &b,
                                    multiplier,
                                    single.slice_mut(r * n_out..(r + 1) * n_out),
                                    outputs,
                                    rank,
                                    !small,
                                    scratch.then(|| tmp.as_mut_slice()),
                                    0,
                                    outputs,
                                )
                                .unwrap();
                            }
                            let mut alone = download(&stream, single.as_slice());
                            let bound = if small || !half_factors {
                                Bound::Float32
                            } else {
                                matrix_bound(inputs, rank, half)
                            };
                            expect_dense(
                                if half { &x16_values } else { &x },
                                &a_values,
                                &b_values,
                                f64::from(multiplier),
                                &initial,
                                &alone,
                                count,
                                n_in,
                                n_out,
                                n_rank,
                                &what,
                                bound,
                            );
                            for n in if small { 2 } else { count }..=count {
                                stream.upload(&initial, batch.as_mut_slice()).unwrap();
                                launch(
                                    &stream,
                                    &input,
                                    half,
                                    0,
                                    n,
                                    &a,
                                    &b,
                                    multiplier,
                                    batch.as_mut_slice(),
                                    outputs,
                                    rank,
                                    !small,
                                    scratch.then(|| tmp.as_mut_slice()),
                                    0,
                                    outputs,
                                )
                                .unwrap();
                                let got = download(&stream, batch.as_slice());
                                assert!(
                                    bit_equal(&got[..n * n_out], &alone[..n * n_out]),
                                    "{what}: a row alone differs in a batch of {n}"
                                );
                            }
                            if small {
                                small_alone = alone;
                                continue;
                            }
                            if bound != Bound::Float32 {
                                // Widen the same rounded factors to force the
                                // original matrix kernel. The tile is lossy and
                                // has its own FP64 check above.
                                a = Factor::upload(&stream, &mut a_values, false);
                                b = Factor::upload(&stream, &mut b_values, false);
                                stream.upload(&initial, single.as_mut_slice()).unwrap();
                                launch(
                                    &stream,
                                    &input,
                                    half,
                                    0,
                                    count,
                                    &a,
                                    &b,
                                    multiplier,
                                    single.as_mut_slice(),
                                    outputs,
                                    rank,
                                    true,
                                    None,
                                    0,
                                    outputs,
                                )
                                .unwrap();
                                alone = download(&stream, single.as_slice());
                            }
                            assert!(
                                bit_equal(&small_alone[..count * n_out], &alone[..count * n_out]),
                                "{what}: small-row and matrix updates differ"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The F16 tile at ranks taking each B load width (5 and 65: one half,
    /// 50 and 130: two, the others eight), in one to eight passes of 64
    /// ranks, a narrow and a wide input and an output count that is not a
    /// multiple of 16 (FP32 input at 6,144 and rank 5 takes the original
    /// kernel). Every row of 37 (two whole tiles and a tail of five)
    /// computed alone equals the same row in the whole batch and in a batch
    /// shifted by three rows (each row at two tile positions), and with
    /// every block size, bit for bit, and lies within its kernel's FP64 bound
    /// (`CheckTile`).
    #[test]
    fn tile() {
        const ROWS: usize = 37;
        let stream = Stream::new().unwrap();
        for (inputs, outputs) in [(80u32, 259u32), (6144, 2560)] {
            for rank in [5u32, 16, 50, 64, 65, 128, 130, 256, 512] {
                let (n_in, n_out, n_rank) = (inputs as usize, outputs as usize, rank as usize);
                let mut rng = Generator(inputs + rank);
                // Rows 2^-18 to 2^12 in size: a scale shared by a tile would
                // push the smaller rows' t below the half normal range.
                let x: Vec<f32> = (0..ROWS * n_in)
                    .map(|i| ldexp(rng.next(1.0), (i / n_in % 7) as i32 * 5 - 18))
                    .collect();
                let initial: Vec<f32> = (0..ROWS * n_out).map(|_| rng.next(1.0)).collect();
                let a_scale = 1.0 / (inputs as f32).sqrt();
                let mut a_values: Vec<f32> =
                    (0..n_rank * n_in).map(|_| rng.next(a_scale)).collect();
                let mut b_values: Vec<f32> = (0..n_out * n_rank).map(|_| rng.next(0.05)).collect();
                let (x16, x16_values) = halves(&x);
                let a = Factor::upload(&stream, &mut a_values, true);
                let b = Factor::upload(&stream, &mut b_values, true);
                let input = Input::new(&stream, &x, &x16, n_in);
                let mut y = upload(&stream, &initial);
                for half in [false, true] {
                    let bound = matrix_bound(inputs, rank, half);
                    let what = format!(
                        "{inputs}->{outputs} rank {rank}{} input{}",
                        if half { " F16" } else { " F32" },
                        if bound == Bound::Float32 { ", original kernel" } else { ", tile" }
                    );
                    let run =
                        |y: DeviceSliceMut<'_, f32>, first: usize, rows: usize, threads: u32| {
                            launch(
                                &stream, &input, half, first, rows, &a, &b, 0.75, y, outputs, rank,
                                true, None, threads, outputs,
                            )
                            .unwrap();
                        };
                    stream.upload(&initial, y.as_mut_slice()).unwrap();
                    for r in 0..ROWS {
                        run(y.slice_mut(r * n_out..(r + 1) * n_out), r, 1, 0);
                    }
                    let alone = download(&stream, y.as_slice());
                    expect_dense(
                        if half { &x16_values } else { &x },
                        &a_values,
                        &b_values,
                        0.75,
                        &initial,
                        &alone,
                        ROWS,
                        n_in,
                        n_out,
                        n_rank,
                        &what,
                        bound,
                    );
                    // Whole, shifted by three rows, and each block size.
                    for (first, threads) in [(0, 0), (3, 0), (0, 256), (0, 512), (0, 1024)] {
                        stream.upload(&initial, y.as_mut_slice()).unwrap();
                        run(y.slice_mut(first * n_out..ROWS * n_out), first, ROWS - first, threads);
                        let got = download(&stream, y.as_slice());
                        assert!(
                            bit_equal(&got[first * n_out..], &alone[first * n_out..]),
                            "{what}: a row alone differs from rows from {first} with {threads} \
                             threads"
                        );
                    }
                }
            }
        }
    }

    /// Activations above the half range and below its normal range, and
    /// rank vectors above and below them, stay finite and within the tile's
    /// bound: FP32 input is scaled per class before it becomes half, and t
    /// per row. Row 0 holds |x| up to 2^20, row 1 below 2^-22, row 2 both in
    /// different classes. Rank 0 of A follows the signs of rows 0 and 3, so
    /// their t reach about 2^27 and 2^22, and row 4's F16 input of at most
    /// 2^-22 keeps its t near 2^-20, below the half normal range
    /// (`CheckTileRange`).
    #[test]
    fn tile_range() {
        const IN: usize = 256;
        const OUT: usize = 48;
        const RANK: usize = 16;
        const ROWS: usize = 5;
        let stream = Stream::new().unwrap();
        let mut rng = Generator(97);
        let mut x = vec![0.0f32; ROWS * IN];
        let mut a_values = vec![0.0f32; RANK * IN];
        let initial = vec![0.0f32; ROWS * OUT];
        for i in 0..IN {
            let sign = if rng.next(1.0) < 0.0 { -1.0f32 } else { 1.0 };
            x[i] = sign * ldexp(1.0 + rng.next(1.0).abs(), 19);
            x[IN + i] = rng.next(exp2(-22));
            x[2 * IN + i] = if i < IN / 2 { rng.next(exp2(20)) } else { rng.next(exp2(-24)) };
            x[3 * IN + i] = sign * exp2(15);
            x[4 * IN + i] = rng.next(exp2(-22));
        }
        for k in 0..RANK {
            for i in 0..IN {
                a_values[k * IN + i] = if k == 0 {
                    if x[3 * IN + i] < 0.0 { -0.6875 } else { 0.6875 }
                } else {
                    rng.next(exp2(-12))
                };
            }
        }
        let mut b_values: Vec<f32> = (0..OUT * RANK).map(|_| rng.next(1.0)).collect();
        let (x16, x16_values) = halves(&x);
        let a = Factor::upload(&stream, &mut a_values, true);
        let b = Factor::upload(&stream, &mut b_values, true);
        let input = Input::new(&stream, &x, &x16, IN);
        let mut y = upload(&stream, &initial);
        // FP32 rows 0-2; F16 rows 3-4, whose input half holds exactly.
        let (o, r) = (OUT as u32, RANK as u32);
        launch(
            &stream,
            &input,
            false,
            0,
            3,
            &a,
            &b,
            0.75,
            y.as_mut_slice(),
            o,
            r,
            true,
            None,
            0,
            o,
        )
        .unwrap();
        launch(
            &stream,
            &input,
            true,
            3,
            2,
            &a,
            &b,
            0.75,
            y.slice_mut(3 * OUT..ROWS * OUT),
            o,
            r,
            true,
            None,
            0,
            o,
        )
        .unwrap();
        let got = download(&stream, y.as_slice());
        assert!(got.iter().all(|v| v.is_finite()), "the tile overflowed on extreme magnitudes");
        expect_dense(
            &x,
            &a_values,
            &b_values,
            0.75,
            &initial,
            &got,
            3,
            IN,
            OUT,
            RANK,
            "extreme FP32 input",
            Bound::TileFp32,
        );
        expect_dense(
            &x16_values[3 * IN..],
            &a_values,
            &b_values,
            0.75,
            &initial[3 * OUT..],
            &got[3 * OUT..],
            2,
            IN,
            OUT,
            RANK,
            "extreme rank vector",
            Bound::TileF16,
        );
    }

    /// Exact single-path updates: A and B are zero but for the listed
    /// entries, FP32 input, zero base. Returns y for the input rows of
    /// `inputs`, 16 outputs (`SinglePath`).
    fn single_path(
        stream: &Stream,
        inputs: usize,
        rank: usize,
        x: &[f32],
        multiplier: f32,
        a_at: &[(usize, usize)],
        b_at: &[(usize, usize, f32)],
    ) -> Vec<f32> {
        const OUT: usize = 16;
        let rows = x.len() / inputs;
        let mut a_values = vec![0.0f32; rank * inputs];
        let mut b_values = vec![0.0f32; OUT * rank];
        for &(k, i) in a_at {
            a_values[k * inputs + i] = 1.0;
        }
        for &(o, k, v) in b_at {
            b_values[o * rank + k] = v;
        }
        let a = Factor::upload(stream, &mut a_values, true);
        let b = Factor::upload(stream, &mut b_values, true);
        let input = Input::new(stream, x, &vec![F16(0); x.len()], inputs);
        let mut y = upload(stream, &vec![0.0f32; rows * OUT]);
        launch(
            stream,
            &input,
            false,
            0,
            rows,
            &a,
            &b,
            multiplier,
            y.as_mut_slice(),
            OUT as u32,
            rank as u32,
            true,
            None,
            0,
            OUT as u32,
        )
        .unwrap();
        download(stream, y.as_slice())
    }

    /// Exact answers at the routing boundary and the range limits. 1 +
    /// 2^-12 survives float32 arithmetic but rounds to 1 in half, which
    /// tells the tile from the original kernel: FP32 input of 6,144 takes
    /// the tile from rank 16, of 640 from rank 5. Multipliers outside the
    /// tile's window take the original kernel, a class keeps its own scale
    /// beside a far larger one, and infinite, zero, float32 subnormal and
    /// NaN rows keep their own results (`CheckTileExact`).
    #[test]
    fn tile_exact() {
        let stream = Stream::new().unwrap();
        let mut failed = Vec::new();
        let mut expect = |ok: bool, what: String| {
            if !ok {
                failed.push(what);
            }
        };
        let above = 1.0 + exp2(-12);
        for (inputs, rank, want) in
            [(6144, 15, above), (6144, 16, 1.0), (640, 4, above), (640, 5, 1.0)]
        {
            let mut x = vec![0.0f32; inputs];
            x[0] = above;
            expect(
                single_path(&stream, inputs, rank, &x, 1.0, &[(0, 0)], &[(0, 0, 1.0)])[0] == want,
                format!("width {inputs} rank {rank} took the wrong kernel"),
            );
        }
        const IN: usize = 128;
        const RANK: usize = 16;
        // Multipliers outside [2^-80, 2^24] take the original kernel and stay
        // exact: an update of 1 at 2^120, and 2^-44 at 2^-126 from t =
        // (2^120, 2^82), which the tile would overflow and flush.
        let mut one = vec![0.0f32; IN];
        one[0] = exp2(-120);
        expect(
            single_path(&stream, IN, RANK, &one, exp2(120), &[(0, 0)], &[(0, 0, 1.0)])[0] == 1.0,
            "an update of 1 at multiplier 2^120".into(),
        );
        let mut small = vec![0.0f32; IN];
        small[0] = exp2(120);
        small[1] = exp2(82);
        expect(
            single_path(&stream, IN, RANK, &small, exp2(-126), &[(0, 0), (1, 1)], &[(0, 1, 1.0)])
                [0]
                == exp2(-44),
            "an update of 2^-44 at multiplier 2^-126".into(),
        );
        // Class 1 alone feeds the update; class 0 holds a value 2^50 larger.
        let mut classes = vec![0.0f32; IN];
        let small_class = (1.0 + exp2(-10)) * exp2(-30);
        classes[0] = exp2(20);
        classes[16] = small_class;
        expect(
            single_path(&stream, IN, RANK, &classes, 1.0, &[(0, 16)], &[(0, 0, 1.0)])[0]
                == small_class,
            "a small class beside a large one".into(),
        );
        // Rows: infinity, zero, float32 subnormal, NaN, ordinary. Output 0
        // reads 2^-12 x[0] (2^-152 rounds to zero), output 1 half of x[0].
        // Nonfinite input reaches its own row's outputs only. Bits, not float
        // equality, so a flushed subnormal cannot pass for 2^-141.
        let mut rows = vec![0.0f32; 5 * IN];
        rows[0] = f32::INFINITY;
        rows[2 * IN] = exp2(-140);
        rows[3 * IN] = f32::NAN;
        rows[4 * IN] = 1.5;
        let got = single_path(
            &stream,
            IN,
            RANK,
            &rows,
            1.0,
            &[(0, 0)],
            &[(0, 0, exp2(-12)), (1, 0, 0.5)],
        );
        let bits = |i: usize| got[i].to_bits();
        expect(!got[0].is_finite() && !got[1].is_finite(), "the infinite row".into());
        expect(
            bits(16) == 0
                && bits(17) == 0
                && bits(32) == 0
                && bits(33) == exp2(-141).to_bits()
                && got[48].is_nan()
                && got[49].is_nan()
                && got[64] == 1.5 * exp2(-12)
                && got[65] == 0.75,
            "the zero, subnormal, NaN or ordinary row".into(),
        );
        assert!(failed.is_empty(), "incorrect exact tile updates: {}", failed.join("; "));
    }

    /// Cancellation in one rank sets the scale of another: rank 0's class
    /// partials are 2^37, 2^12, -2^37 and -2^12, so float32 accumulation
    /// leaves it at -4096 instead of 0, and rank 1's 2^-28 then rounds away
    /// in half. The tile bounds rank-vector rounding by the largest sum_i
    /// |a_ki x_i|, which covers this; the result stays finite and within it
    /// at each width (`CheckTileCancellation`).
    #[test]
    fn tile_cancellation() {
        const RANK: usize = 16;
        const OUT: usize = 16;
        let stream = Stream::new().unwrap();
        for inputs in [1024usize, 6144] {
            let c = inputs / 8;
            let mut x = vec![0.0f32; inputs];
            let mut a_values = vec![0.0f32; RANK * inputs];
            let mut b_values = vec![0.0f32; OUT * RANK];
            for i in 0..c {
                x[i] = exp2(15);
                x[2 * c + i] = -exp2(15);
                a_values[i] = exp2(15);
                a_values[2 * c + i] = exp2(15);
            }
            x[c] = exp2(12);
            x[3 * c] = -exp2(12);
            a_values[c] = 1.0;
            a_values[3 * c] = 1.0;
            x[4 * c] = exp2(-14);
            a_values[inputs + 4 * c] = exp2(-14);
            b_values[1] = exp2(8); // output 0 reads rank 1
            b_values[RANK] = exp2(8); // output 1 reads rank 0
            let (x16, _) = halves(&x);
            let a = Factor::upload(&stream, &mut a_values, true);
            let b = Factor::upload(&stream, &mut b_values, true);
            let input = Input::new(&stream, &x, &x16, inputs);
            let zeros = vec![0.0f32; OUT];
            let mut y = upload(&stream, &zeros);
            let (o, r) = (OUT as u32, RANK as u32);
            launch(
                &stream,
                &input,
                true,
                0,
                1,
                &a,
                &b,
                exp2(20),
                y.as_mut_slice(),
                o,
                r,
                true,
                None,
                0,
                o,
            )
            .unwrap();
            let got = download(&stream, y.as_slice());
            assert!(got.iter().all(|v| v.is_finite()), "cancellation made the tile nonfinite");
            expect_dense(
                &x,
                &a_values,
                &b_values,
                2f64.powi(20),
                &zeros,
                &got,
                1,
                inputs,
                OUT,
                RANK,
                &format!("cancellation at width {inputs}"),
                Bound::TileF16,
            );
        }
    }

    /// Matrix work the tile does not take keeps float32 arithmetic and batch
    /// invariance: a factor stored as float32 (either one) and an input
    /// width that is not a multiple of 16 (`CheckTileFallback`).
    #[test]
    fn tile_fallback() {
        const ROWS: usize = 20;
        const OUT: usize = 40;
        const RANK: usize = 16;
        let stream = Stream::new().unwrap();
        for (inputs, a_half, b_half) in
            [(68usize, true, true), (64, true, false), (64, false, true)]
        {
            let mut rng = Generator(inputs as u32 + u32::from(a_half) + 2 * u32::from(b_half));
            let mut fill = |len: usize| -> Vec<f32> { (0..len).map(|_| rng.next(1.0)).collect() };
            let x = fill(ROWS * inputs);
            let initial = fill(ROWS * OUT);
            let mut a_values = fill(RANK * inputs);
            let mut b_values = fill(OUT * RANK);
            let a = Factor::upload(&stream, &mut a_values, a_half);
            let b = Factor::upload(&stream, &mut b_values, b_half);
            let input = Input::new(&stream, &x, &vec![F16(0); x.len()], inputs);
            let mut y = upload(&stream, &initial);
            let mut single = upload(&stream, &initial);
            let (o, r) = (OUT as u32, RANK as u32);
            launch(
                &stream,
                &input,
                false,
                0,
                ROWS,
                &a,
                &b,
                0.75,
                y.as_mut_slice(),
                o,
                r,
                true,
                None,
                0,
                o,
            )
            .unwrap();
            for row in 0..ROWS {
                let y_row = single.slice_mut(row * OUT..(row + 1) * OUT);
                launch(&stream, &input, false, row, 1, &a, &b, 0.75, y_row, o, r, true, None, 0, o)
                    .unwrap();
            }
            let got = download(&stream, y.as_slice());
            let what = format!(
                "width {inputs}{} A, {} B",
                if a_half { " half" } else { " float32" },
                if b_half { "half" } else { "float32" }
            );
            assert!(
                bit_equal(&got, &download(&stream, single.as_slice())),
                "{what}: a row alone differs in a batch"
            );
            expect_dense(
                &x,
                &a_values,
                &b_values,
                0.75,
                &initial,
                &got,
                ROWS,
                inputs,
                OUT,
                RANK,
                &what,
                Bound::Float32,
            );
        }
    }

    /// The adapter of one dense site and its plan, with each factor stored
    /// as the registration chooses.
    fn single_site_plan(
        stream: &Stream,
        model: &DeviceLoraModel,
        inputs: u32,
        outputs: u32,
        rank: u32,
        a: Vec<f32>,
        b: Vec<f32>,
        multiplier: f32,
    ) -> (Arc<dyn gufo_core::text::lora::TextLoraHandle>, DeviceLoraPlan) {
        let sites = [TextSite {
            name: "a.weight".into(),
            id: 0,
            layout: TextLayout::Dense,
            inputs: inputs.into(),
            outputs: outputs.into(),
            experts: 1,
        }];
        let adapter = TextAdapter {
            fingerprint: "f".repeat(64),
            alpha: 1.0,
            pairs: vec![TextPair { declaration: 0, rank, a, b }],
            ..TextAdapter::default()
        };
        let registration = upload_device_lora(model, stream, "single", &sites, adapter).unwrap();
        let selection: Arc<TextLoraSelection> = Arc::new(vec![TextLoraTerm {
            handle: Arc::clone(&registration.handle),
            scale: 1.0,
            multipliers: vec![multiplier],
        }]);
        let mut plan = None;
        assert!(DeviceLoraPlan::install(&mut plan, model, 1, Some(selection)).unwrap());
        (registration.handle, plan.unwrap())
    }

    fn device_adapter(handle: &dyn gufo_core::text::lora::TextLoraHandle) -> &DeviceLoraAdapter {
        handle.as_any().downcast_ref::<DeviceLoraAdapter>().unwrap()
    }

    /// An update into a column slice of wider rows, starting at an unaligned
    /// column, takes the bits of the same update into contiguous rows and
    /// keeps every byte outside the slice. Rank 3 takes the original kernel
    /// in both regimes; above rank 4 small rows take the split kernels and
    /// matrix work the tile, with one-pass (5, 50, 64) and multi-pass (65,
    /// 130, 128) ranks at each B load width. Each of 37 rows (two tiles and a
    /// tail) written alone matches the batch. Through a plan's `add` and
    /// `add_fp16` (`CheckRowPitch`).
    #[test]
    fn row_pitch() {
        const IN: usize = 80;
        const OUT: usize = 67;
        const ROWS: usize = 37;
        const FIRST: usize = 5;
        const PITCH: usize = FIRST + OUT + 9;
        let stream = Stream::new().unwrap();
        let model = DeviceLoraModel::new();
        for rank in [3u32, 5, 50, 64, 65, 130, 128] {
            let n_rank = rank as usize;
            let mut rng = Generator(271 + rank);
            let x: Vec<f32> = (0..ROWS * IN).map(|_| rng.next(1.0)).collect();
            let wide: Vec<f32> = (0..ROWS * PITCH).map(|_| rng.next(1.0)).collect();
            let a_scale = 1.0 / (IN as f32).sqrt();
            let a_values: Vec<f32> = (0..n_rank * IN).map(|_| rng.next(a_scale)).collect();
            let b_values: Vec<f32> = (0..OUT * n_rank).map(|_| rng.next(0.05)).collect();
            let narrow: Vec<f32> = (0..ROWS)
                .flat_map(|r| wide[r * PITCH + FIRST..r * PITCH + FIRST + OUT].iter().copied())
                .collect();
            let (handle, plan) = single_site_plan(
                &stream, &model, IN as u32, OUT as u32, rank, a_values, b_values, 0.75,
            );
            let pair: &DeviceLoraFactor = &device_adapter(handle.as_ref()).pairs()[0];
            assert!(
                pair.a.is_half() && pair.b.is_half(),
                "rank {rank}: factors not stored as half"
            );
            let (x16, _) = halves(&x);
            let x32 = upload(&stream, &x);
            let x16 = upload(&stream, &x16);
            let mut tmp = stream.alloc::<f32>(ROWS * n_rank).unwrap();
            let mut contiguous = upload(&stream, &narrow);
            let mut sliced = upload(&stream, &wide);
            for half in [false, true] {
                for regime in [LowRankRegime::SmallRows, LowRankRegime::Matrix] {
                    let small = regime == LowRankRegime::SmallRows;
                    let what = format!(
                        "rank {rank}{} input, {}",
                        if half { " F16" } else { " F32" },
                        if small { "small rows" } else { "matrix work" }
                    );
                    let mut add = |row: usize,
                                   count: usize,
                                   y: DeviceSliceMut<'_, f32>,
                                   pitch: Option<u32>| {
                        let range = row * IN..(row + count) * IN;
                        let scratch = small.then(|| tmp.as_mut_slice());
                        if half {
                            plan.add_fp16(
                                &stream,
                                0,
                                x16.slice(range),
                                y,
                                count,
                                regime,
                                scratch,
                                pitch,
                            )
                        } else {
                            plan.add(&stream, 0, x32.slice(range), y, count, regime, scratch, pitch)
                        }
                        .unwrap();
                    };
                    stream.upload(&narrow, contiguous.as_mut_slice()).unwrap();
                    add(0, ROWS, contiguous.as_mut_slice(), None);
                    let want = download(&stream, contiguous.as_slice());
                    stream.upload(&wide, sliced.as_mut_slice()).unwrap();
                    add(0, ROWS, sliced.slice_mut(FIRST..ROWS * PITCH), Some(PITCH as u32));
                    let batch = download(&stream, sliced.as_slice());
                    stream.upload(&wide, sliced.as_mut_slice()).unwrap();
                    for r in 0..ROWS {
                        let y = sliced.slice_mut(r * PITCH + FIRST..ROWS * PITCH);
                        add(r, 1, y, Some(PITCH as u32));
                    }
                    let alone = download(&stream, sliced.as_slice());
                    for r in 0..ROWS {
                        for c in 0..PITCH {
                            let at = r * PITCH + c;
                            let inside = (FIRST..FIRST + OUT).contains(&c);
                            let expected =
                                if inside { want[r * OUT + c - FIRST] } else { wide[at] };
                            assert_eq!(
                                batch[at].to_bits(),
                                expected.to_bits(),
                                "{what}: {} at row {r} column {c}",
                                if inside {
                                    "a slice differs from contiguous rows"
                                } else {
                                    "a slice changed a column outside it"
                                }
                            );
                            assert_eq!(
                                alone[at].to_bits(),
                                batch[at].to_bits(),
                                "{what}: a sliced row alone differs in a batch at row {r} column {c}"
                            );
                        }
                    }
                }
            }
        }
        // A pitch below the output count would overlap rows, and each factor
        // takes exactly one of its forms.
        let zeros = upload(&stream, &[0.0f32; 16]);
        let mut y = upload(&stream, &[0.0f32; 16]);
        let factor = Some(zeros.as_slice());
        let overlapping = k::low_rank_add(
            &stream,
            zeros.as_slice(),
            None,
            factor,
            None,
            factor,
            1.0,
            y.as_mut_slice(),
            2,
            4,
            2,
            1,
            true,
            None,
            0,
            1,
        );
        assert!(
            matches!(overlapping, Err(LaunchError::Precondition { .. })),
            "a low-rank pitch below the output count passed: {overlapping:?}"
        );
        let missing = k::low_rank_add(
            &stream,
            zeros.as_slice(),
            None,
            None,
            None,
            factor,
            1.0,
            y.as_mut_slice(),
            2,
            4,
            2,
            1,
            true,
            None,
            0,
            2,
        );
        assert!(
            matches!(missing, Err(LaunchError::LauncherException { .. })),
            "a low-rank factor without storage passed: {missing:?}"
        );
    }

    /// Adapted logits with a nonfinite entry mark their row's token, and
    /// only theirs (`CheckLoraLogits` as `PoisonLogit` drives it).
    #[test]
    fn nonfinite_logits_mark_their_rows() {
        const ROWS: usize = 3;
        const VOCAB: usize = 1000;
        let stream = Stream::new().unwrap();
        let mut logits: Vec<f32> = (0..ROWS * VOCAB).map(|i| (i % 97) as f32 - 48.0).collect();
        let tokens = [7u32, 8, 9];
        let finite = upload(&stream, &logits);
        let mut marked = upload(&stream, &tokens);
        check_lora_logits(&stream, finite.as_slice(), marked.as_mut_slice(), ROWS, VOCAB).unwrap();
        assert_eq!(download(&stream, marked.as_slice()), tokens);
        logits[VOCAB] = f32::from_bits(u32::MAX);
        logits[3 * VOCAB - 1] = f32::INFINITY;
        let poisoned = upload(&stream, &logits);
        check_lora_logits(&stream, poisoned.as_slice(), marked.as_mut_slice(), ROWS, VOCAB)
            .unwrap();
        assert_eq!(download(&stream, marked.as_slice()), [7, u32::MAX, u32::MAX]);
        // No rows check nothing.
        check_lora_logits(&stream, poisoned.as_slice(), marked.as_mut_slice(), 0, VOCAB).unwrap();
    }

    fn site(name: &str, id: u32, layout: TextLayout, inputs: u64, outputs: u64) -> TextSite {
        TextSite { name: name.into(), id, layout, inputs, outputs, experts: 1 }
    }

    fn fixture(name: &str, dims: &[u64], ty: GgmlType, values: &[f32]) -> FactorFixture {
        FactorFixture { values: values.to_vec(), ..FactorFixture::typed(name, dims, ty) }
    }

    fn path_str(path: &std::path::Path) -> &str {
        path.to_str().unwrap()
    }

    /// Opposite mixed factor types and different shrink results exercise
    /// reuse of the same rank vector across sites and a high-rank, stock,
    /// high-rank switch. Site b at the largest rank fills the slot's scratch
    /// with 64 rows (`CheckSlotScratch`).
    #[test]
    fn slot_scratch() {
        const TOP: u64 = 512;
        const ROWS: usize = 64;
        let stream = Stream::new().unwrap();
        let dir = TemporaryDirectory::new("gufo-low-rank-test");
        let f32_type = GgmlType::F32;
        let factors = [
            fixture("a.weight.lora_a", &[4, 5], f32_type, &[65536.0]),
            fixture("a.weight.lora_b", &[5, 3], f32_type, &[1.0]),
            fixture("b.weight.lora_a", &[4, TOP], f32_type, &[1.0]),
            fixture("b.weight.lora_b", &[TOP, 3], f32_type, &[65536.0]),
        ];
        let sites = [
            site("a.weight", 0, TextLayout::Dense, 4, 3),
            site("b.weight", 1, TextLayout::Dense, 4, 3),
        ];
        let path = dir.path().join("split.gguf");
        write_text_lora(&path, &text_lora_metadata("test"), &factors, DEFAULT_SEED);
        let model = DeviceLoraModel::new();
        let registration =
            register_device_lora(&model, &stream, path_str(&path), "test", &sites, &[]).unwrap();
        let selection: Arc<TextLoraSelection> = Arc::new(vec![TextLoraTerm {
            handle: registration.handle,
            scale: 1.0,
            multipliers: vec![1.0, 1.0],
        }]);
        let mut scratch = stream.alloc::<f32>(LORA_SCRATCH_FLOATS).unwrap();
        let x = upload(&stream, &vec![0.25f32; ROWS * 4]);
        let mut y = upload(&stream, &vec![0.0f32; ROWS * 3]);
        let mut plan = None;
        let mut update = |plan: &Option<DeviceLoraPlan>| {
            let plan = plan.as_ref().unwrap();
            for site in 0..2 {
                plan.add(
                    &stream,
                    site,
                    x.as_slice(),
                    y.as_mut_slice(),
                    ROWS,
                    LowRankRegime::SmallRows,
                    Some(scratch.as_mut_slice()),
                    None,
                )
                .unwrap();
            }
        };
        let install = |plan: &mut Option<DeviceLoraPlan>, next: Option<Arc<TextLoraSelection>>| {
            DeviceLoraPlan::install(plan, &model, 2, next).unwrap()
        };
        assert!(install(&mut plan, Some(Arc::clone(&selection))) && plan.is_some());
        update(&plan);
        assert!(install(&mut plan, None) && plan.is_none(), "stock switch kept the LoRA plan");
        assert!(install(&mut plan, Some(selection)) && plan.is_some(), "LoRA reinstall failed");
        update(&plan);
        let expected = 2.0 * (5.0 + TOP as f32) * 65536.0;
        assert_eq!(
            download(&stream, y.as_slice()),
            vec![expected; ROWS * 3],
            "incorrect back-to-back site updates"
        );
    }

    /// Checks that `adapter` packs each factor 16-byte aligned at its stored
    /// size, in pair order (`CheckPacking`).
    fn check_packing(adapter: &DeviceLoraAdapter) -> &[DeviceLoraFactor] {
        let mut end = 0usize;
        for pair in adapter.pairs() {
            let a_count = pair.rank as usize * pair.inputs as usize;
            let b_count = pair.outputs as usize * pair.rank as usize;
            for (factor, count) in [(&pair.a, a_count), (&pair.b, b_count)] {
                let start = end.next_multiple_of(16);
                let stored = match (factor.half(), factor.single()) {
                    (Some(half), None) => half.len(),
                    (None, Some(single)) => single.len(),
                    _ => panic!("a factor without exactly one storage type"),
                };
                assert!(factor.offset() == start && stored == count, "incorrect factor placement");
                end = start + count * if factor.is_half() { 2 } else { 4 };
            }
        }
        assert_eq!(adapter.bytes(), end, "incorrect resident factor bytes");
        assert_eq!(adapter.storage().len(), end);
        adapter.pairs()
    }

    /// Packing of F16-exact factors: 4 + 3 halves, then pair 1's A after
    /// padding; 56 bytes in all (`CheckFactorPacking`).
    #[test]
    fn factor_packing() {
        let stream = Stream::new().unwrap();
        let dir = TemporaryDirectory::new("gufo-low-rank-test");
        let path = dir.path().join("packing.gguf");
        let mut metadata = text_lora_metadata("test");
        metadata.add_f32("adapter.lora.alpha", 1.0);
        let factors = [
            FactorFixture::new("a.weight.lora_a", &[4, 1]),
            FactorFixture::new("a.weight.lora_b", &[1, 3]),
            FactorFixture::new("b.weight.lora_a", &[4, 1]),
            FactorFixture::new("b.weight.lora_b", &[1, 4]),
        ];
        write_text_lora(&path, &metadata, &factors, DEFAULT_SEED);
        let sites = [
            site("a.weight", 0, TextLayout::Dense, 4, 3),
            site("b.weight", 1, TextLayout::Dense, 4, 4),
        ];
        let model = DeviceLoraModel::new();
        let registration =
            register_device_lora(&model, &stream, path_str(&path), "test", &sites, &[]).unwrap();
        let adapter = device_adapter(registration.handle.as_ref());
        let pairs = check_packing(adapter);
        assert!(
            pairs.len() == 2
                && adapter.bytes() == 56
                && pairs.iter().all(|p| p.a.is_half() && p.b.is_half()),
            "F16-exact factors were not stored as half"
        );
    }

    struct Case {
        name: &'static str,
        a: Vec<f32>,
        b: Vec<f32>,
        x: Vec<f32>,
        expected: f32,
        a_half: bool,
        b_half: bool,
    }

    /// Registers a file of `cases` (one site each, 4 -> 4 at rank 1), checks
    /// each pair's storage type and the update through an installed plan.
    fn check_storage(stream: &Stream, file: &str, alpha: f32, ty: GgmlType, cases: &[Case]) {
        let dir = TemporaryDirectory::new("gufo-low-rank-test");
        let path = dir.path().join(file);
        let mut metadata = text_lora_metadata("test");
        metadata.add_f32("adapter.lora.alpha", alpha);
        let mut factors = Vec::new();
        let mut sites = Vec::new();
        for (i, c) in cases.iter().enumerate() {
            let name = format!("{}.weight", c.name);
            factors.push(fixture(&format!("{name}.lora_a"), &[4, 1], ty, &c.a));
            factors.push(fixture(&format!("{name}.lora_b"), &[1, 4], ty, &c.b));
            sites.push(site(&name, i as u32, TextLayout::Dense, 4, 4));
        }
        write_text_lora(&path, &metadata, &factors, DEFAULT_SEED);
        let model = DeviceLoraModel::new();
        let registration =
            register_device_lora(&model, stream, path_str(&path), "test", &sites, &[]).unwrap();
        let adapter = device_adapter(registration.handle.as_ref());
        for pair in check_packing(adapter) {
            let c = &cases[pair.site as usize];
            assert!(
                pair.a.is_half() == c.a_half && pair.b.is_half() == c.b_half,
                "{}: incorrect factor storage type",
                c.name
            );
        }
        let multiplier = text_lora_multiplier(1.0, alpha, 1).unwrap();
        let selection: Arc<TextLoraSelection> = Arc::new(vec![TextLoraTerm {
            handle: Arc::clone(&registration.handle),
            scale: 1.0,
            multipliers: vec![multiplier; cases.len()],
        }]);
        let mut plan = None;
        DeviceLoraPlan::install(&mut plan, &model, cases.len(), Some(selection)).unwrap();
        let plan = plan.unwrap();
        for (site, c) in cases.iter().enumerate() {
            let x = upload(stream, &c.x);
            let mut y = upload(stream, &[0.0f32; 4]);
            plan.add(
                stream,
                site,
                x.as_slice(),
                y.as_mut_slice(),
                1,
                LowRankRegime::SmallRows,
                None,
                None,
            )
            .unwrap();
            assert!(
                bit_equal(&download(stream, y.as_slice()), &[c.expected; 4]),
                "{}: incorrect stored-factor update",
                c.name
            );
        }
    }

    /// The storage choice and the resulting update through an installed
    /// plan (`CheckFactorStorage`).
    #[test]
    fn factor_storage() {
        let stream = Stream::new().unwrap();
        let case = |name, a: &[f32], b: &[f32], x: &[f32], expected, a_half, b_half| Case {
            name,
            a: a.to_vec(),
            b: b.to_vec(),
            x: x.to_vec(),
            expected,
            a_half,
            b_half,
        };
        // With a peak of 1.5 * 2^-15 the cutoff is 1.5 * 2^-26. Each selected
        // value rounds to zero in half, including the 2^-25 tie.
        let peak = 1.5 * exp2(-15);
        let flush = [
            case(
                "below",
                &[exp2(-26), -peak, 0.0, 0.0],
                &[1.0],
                &[1.0, 0.0, 0.0, 0.0],
                0.0,
                true,
                true,
            ),
            case(
                "at",
                &[-1.5 * exp2(-26), peak, 0.0, 0.0],
                &[1.0],
                &[1.0, 0.0, 0.0, 0.0],
                0.0,
                true,
                true,
            ),
            case(
                "above",
                &[-exp2(-25), peak, 0.0, 0.0],
                &[1.0],
                &[1.0, 0.0, 0.0, 0.0],
                -exp2(-25),
                false,
                true,
            ),
        ];
        check_storage(&stream, "flush.gguf", 1.0, GgmlType::F32, &flush);
        // BF16: 65536 overflows half and would erase 2^-10 if scaled; 2^64
        // overflows; 2^-75 rounds to zero.
        let bf16 = [
            case(
                "mixed",
                &[65536.0, exp2(-10), 0.0, 0.0],
                &[1024.0],
                &[0.0, 1.0, 0.0, 0.0],
                1.0,
                false,
                true,
            ),
            case(
                "large",
                &[exp2(64), 0.0, 0.0, 0.0],
                &[exp2(64)],
                &[exp2(-8), 0.0, 0.0, 0.0],
                exp2(120),
                false,
                false,
            ),
            case(
                "small",
                &[exp2(-75), 0.0, 0.0, 0.0],
                &[exp2(-75)],
                &[exp2(30), 0.0, 0.0, 0.0],
                exp2(-120),
                false,
                false,
            ),
        ];
        check_storage(&stream, "bf16.gguf", 1.0, GgmlType::Bf16, &bf16);
        // F16 file with the smallest subnormal and a tiny multiplier: stored
        // as is.
        let f16 = [case(
            "subnormal",
            &[exp2(-24), 0.0, 0.0, 0.0],
            &[1.0],
            &[exp2(24), 0.0, 0.0, 0.0],
            exp2(-126),
            true,
            true,
        )];
        check_storage(&stream, "f16.gguf", exp2(-126), GgmlType::F16, &f16);
        // A float32 subnormal rounds to zero in half; the storage choice
        // still sees it as nonzero.
        let denormal = || {
            [case(
                "denormal",
                &[exp2(-130), 0.0, 0.0, 0.0],
                &[1024.0],
                &[exp2(120), 0.0, 0.0, 0.0],
                1.0,
                false,
                true,
            )]
        };
        check_storage(&stream, "denormal-f32.gguf", 1.0, GgmlType::F32, &denormal());
        check_storage(&stream, "denormal-bf16.gguf", 1.0, GgmlType::Bf16, &denormal());
    }

    /// After reading, registration's upload converts half tensors in place
    /// and copies float32 tensors from the parsed values. Expert stacks of
    /// 256 x 512 -> 2048 at rank 2, BF16, A and B in patterns of periods 3
    /// and 5 so a misplaced or repeated block shows: one stack stays float32
    /// (65536 overflows half), one is half (`CheckUploadStaging`, without
    /// the host peak).
    #[test]
    fn upload_staging() {
        let stream = Stream::new().unwrap();
        let dir = TemporaryDirectory::new("gufo-low-rank-test");
        let sites = [TextSite {
            name: "a.weight".into(),
            id: 0,
            layout: TextLayout::ExpertStack,
            inputs: 512,
            outputs: 2048,
            experts: 256,
        }];
        for half in [false, true] {
            let first = if half { 0.375f32 } else { 65536.0 };
            let a_values = [first, 1.0, -0.5];
            let b_values = [2.0f32, first, -1.0, 0.75, 0.125];
            let path = dir.path().join(if half { "staging-half.gguf" } else { "staging-f32.gguf" });
            let mut metadata = text_lora_metadata("test");
            metadata.add_f32("adapter.lora.alpha", 2.0);
            let factors = [
                fixture("a.weight.lora_a", &[512, 2, 256], GgmlType::Bf16, &a_values),
                fixture("a.weight.lora_b", &[2, 2048, 256], GgmlType::Bf16, &b_values),
            ];
            write_text_lora(&path, &metadata, &factors, DEFAULT_SEED);
            let parsed = read_text_adapter(&path, "test", &sites, usize::MAX, &[]).unwrap();
            let model = DeviceLoraModel::new();
            let registration =
                upload_device_lora(&model, &stream, path_str(&path), &sites, parsed).unwrap();
            let pair = &device_adapter(registration.handle.as_ref()).pairs()[0];
            assert!(
                pair.a.is_half() == half && pair.b.is_half() == half,
                "incorrect expert stack storage type"
            );
            // Every stored value, through either path.
            const A_COUNT: usize = 512 * 2 * 256;
            const B_COUNT: usize = 2 * 2048 * 256;
            for (factor, values, count) in
                [(&pair.a, &a_values[..], A_COUNT), (&pair.b, &b_values[..], B_COUNT)]
            {
                let got: Vec<f32> = if half {
                    download(&stream, factor.half().unwrap()).iter().map(|v| v.to_f32()).collect()
                } else {
                    download(&stream, factor.single().unwrap())
                };
                assert_eq!(got.len(), count);
                for (i, value) in got.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        values[i % values.len()].to_bits(),
                        "incorrect uploaded expert stack value at {i}"
                    );
                }
            }
        }
    }

    /// A plan keeps its earlier snapshot identity unless a registered pair
    /// can use the tile (`CheckPlanIdentity`).
    #[test]
    fn plan_identity() {
        let stream = Stream::new().unwrap();
        let model = DeviceLoraModel::new();
        // Hold the fingerprint and coefficients fixed to isolate the
        // numerics tag.
        let fingerprint = "a".repeat(64);
        let check = |layout: TextLayout, inputs: u32, rank: u32, a: f32, tag: &str| {
            let experts: u32 = if layout == TextLayout::ExpertStack { 2 } else { 1 };
            let sites = [TextSite {
                name: "a.weight".into(),
                id: 0,
                layout,
                inputs: inputs.into(),
                outputs: 8,
                experts: experts.into(),
            }];
            let count = |n: u32| (n * rank * experts) as usize;
            let adapter = TextAdapter {
                fingerprint: fingerprint.clone(),
                alpha: 1.0,
                pairs: vec![TextPair {
                    declaration: 0,
                    rank,
                    a: vec![a; count(inputs)],
                    b: vec![1.0; count(8)],
                }],
                ..TextAdapter::default()
            };
            let registration =
                upload_device_lora(&model, &stream, "identity", &sites, adapter).unwrap();
            let selection: Arc<TextLoraSelection> = Arc::new(vec![TextLoraTerm {
                handle: registration.handle,
                scale: 0.5,
                multipliers: vec![2.0],
            }]);
            let mut plan = None;
            DeviceLoraPlan::install(&mut plan, &model, 1, Some(selection)).unwrap();
            let mut hasher = Sha256::new();
            hasher.update(tag.as_bytes());
            hasher.update(fingerprint.as_bytes());
            for value in [0.5f32, 2.0] {
                hasher.update(value.to_ne_bytes());
            }
            assert_eq!(
                plan.unwrap().identity(),
                hasher.finalize().as_slice(),
                "incorrect LoRA snapshot identity: {layout:?} {inputs} rank {rank}"
            );
        };
        let v1 = "gufo-device-lora-f16-v1";
        check(TextLayout::Dense, 16, 4, 1.0, v1);
        check(TextLayout::Dense, 16, 5, 65536.0, v1);
        check(TextLayout::Dense, 12, 5, 1.0, v1);
        check(TextLayout::Embedding, 16, 5, 1.0, v1);
        check(TextLayout::ExpertStack, 16, 4, 1.0, v1);
        check(TextLayout::ExpertStack, 16, 5, 65536.0, v1);
        check(TextLayout::ExpertStack, 12, 5, 1.0, v1);
        check(TextLayout::ExpertStack, 16, 5, 1.0, "gufo-device-lora-f16-v3");
        check(TextLayout::Dense, 16, 5, 1.0, "gufo-device-lora-f16-v2");
        check(TextLayout::Dense, 16, 512, 1.0, "gufo-device-lora-f16-v2");
        check(TextLayout::ExpertStack, 16, 512, 1.0, "gufo-device-lora-f16-v3");
    }

    // --- Routed and embedding updates (`CheckIndexed`, `CheckEmbedding`,
    // `CheckIndexedTile`) ---

    /// Two experts at rank 5, which crosses the kernel's 4-wide rank chunk.
    /// Each expert's factors differ, and A ([rank][in]) and B ([out][rank])
    /// are not transposes of each other, so a wrong per-expert offset or
    /// layout changes the result.
    const IX_EXPERTS: usize = 2;
    const IX_RANK: usize = 5;
    const IX_IN: usize = 8;
    const IX_OUT: usize = 3;
    const IX_ROWS: usize = 4;
    const IX_MULTIPLIER: f32 = 2.0;

    /// Eighths from -0.75 to 0.75 (`Factor`).
    fn eighths(count: usize, salt: usize) -> Vec<f32> {
        (0..count).map(|i| (((i * 7 + salt) % 13) as i32 - 6) as f32 * 0.125).collect()
    }

    /// Signed device indices of `bound`, admitting -1 when `padded`.
    fn indices(stream: &Stream, values: &[i32], bound: u32, padded: bool) -> DeviceIndices {
        let spec = IndexSpec::below(bound).signed();
        let spec = if padded { spec.padded() } else { spec };
        let mut device = stream.alloc_indices_with(values.len(), spec).unwrap();
        let raw: Vec<u32> = values.iter().map(|&v| v as u32).collect();
        stream.upload_indices(&raw, &mut device).unwrap();
        device
    }

    /// FP64 reference: row r updates row r with its expert's factors, scaled
    /// by its weight; a negative expert keeps the row (`Reference` without a
    /// map).
    fn indexed_reference(
        x: &[f32],
        a: &[f32],
        b: &[f32],
        initial: &[f32],
        experts: &[i32],
        weights: Option<&[f32]>,
    ) -> Vec<f64> {
        let mut y: Vec<f64> = initial.iter().map(|&v| f64::from(v)).collect();
        for r in 0..IX_ROWS {
            let Ok(e) = usize::try_from(experts[r]) else { continue };
            let weight = weights.map_or(1.0, |w| f64::from(w[r]));
            let mut t = [0.0f64; IX_RANK];
            for (k, t) in t.iter_mut().enumerate() {
                for i in 0..IX_IN {
                    *t += f64::from(a[(e * IX_RANK + k) * IX_IN + i]) * f64::from(x[r * IX_IN + i]);
                }
            }
            for o in 0..IX_OUT {
                let mut acc = 0.0f64;
                for (k, t) in t.iter().enumerate() {
                    acc += f64::from(b[(e * IX_OUT + o) * IX_RANK + k]) * t;
                }
                y[r * IX_OUT + o] += weight * f64::from(IX_MULTIPLIER) * acc;
            }
        }
        y
    }

    fn expect_relative(got: &[f32], want: &[f64], relative: f64, what: &str) {
        for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert!(
                (f64::from(got) - want).abs() <= relative * want.abs().max(1.0),
                "incorrect indexed {what} update at {i}: {got} against {want}"
            );
        }
    }

    /// Per-expert factors, a weight per row and an inactive row, F32 rows
    /// weighted and unweighted (the decode and prefill routes) and IEEE half
    /// rows in pair order (rounded once per output), against FP64; both
    /// launchers refuse ranks 0 and 513 and inputs that are not a multiple
    /// of four (`CheckIndexed`). Upstream's F32 and F16 rows behind a compact
    /// map have no launcher of their own here: the map is Inkling's route
    /// (`indexed_low_rank_add_fp16_route`, its kernel tests).
    #[test]
    fn indexed() {
        let stream = Stream::new().unwrap();
        for half_factors in [true, false] {
            let input = eighths(IX_ROWS * IX_IN, 3);
            let initial: Vec<f32> = (0..IX_ROWS * IX_OUT).map(|i| 10.0 + i as f32).collect();
            let mut a_host = eighths(IX_EXPERTS * IX_RANK * IX_IN, 1);
            let mut b_host = eighths(IX_EXPERTS * IX_OUT * IX_RANK, 5);
            let a = Factor::upload(&stream, &mut a_host, half_factors);
            let b = Factor::upload(&stream, &mut b_host, half_factors);
            // Rows: expert 1, inactive, expert 0, expert 1.
            let experts_host = [1, -1, 0, 1];
            let weights_host = [0.5f32, 1.0, 2.0, -1.5];
            let experts = indices(&stream, &experts_host, IX_EXPERTS as u32, true);
            let weights = upload(&stream, &weights_host);
            let x = upload(&stream, &input);
            let shape = (IX_ROWS as u32, IX_IN as u32, IX_OUT as u32, IX_RANK as u32);
            let f32_add = |y: DeviceSliceMut<'_, f32>,
                           weights: Option<DeviceSlice<'_, f32>>,
                           (rows, inputs, rank): (u32, u32, u32)| {
                k::indexed_low_rank_add(
                    &stream,
                    x.as_slice(),
                    a.half(),
                    a.single(),
                    b.half(),
                    b.single(),
                    IX_MULTIPLIER,
                    y,
                    rows,
                    inputs,
                    shape.2,
                    rank,
                    experts.view(),
                    weights,
                    IX_EXPERTS as u32,
                )
            };
            // F32, weighted by the update (the decode's fused route).
            let mut y = upload(&stream, &initial);
            f32_add(y.as_mut_slice(), Some(weights.as_slice()), (shape.0, shape.1, shape.3))
                .unwrap();
            let weighted = indexed_reference(
                &input,
                &a_host,
                &b_host,
                &initial,
                &experts_host,
                Some(&weights_host),
            );
            expect_relative(&download(&stream, y.as_slice()), &weighted, 1e-5, "F32");
            // F32 weighted by the caller (prefill).
            let mut y = upload(&stream, &initial);
            f32_add(y.as_mut_slice(), None, (shape.0, shape.1, shape.3)).unwrap();
            let plain = indexed_reference(&input, &a_host, &b_host, &initial, &experts_host, None);
            expect_relative(&download(&stream, y.as_slice()), &plain, 1e-5, "unweighted F32");
            // IEEE half rows round each output; small rows read no runs.
            let (x16, _) = halves(&input);
            let x16 = upload(&stream, &x16);
            let (y16_host, _) = halves(&initial);
            let mut y16 = upload(&stream, &y16_host);
            let offsets = indices(&stream, &[0; IX_EXPERTS + 1], 17, false);
            let slots = indices(&stream, &[-1; 16], IX_ROWS as u32, true);
            let f16_add = |y: DeviceSliceMut<'_, F16>, inputs: u32, rank: u32| {
                k::indexed_low_rank_add_fp16(
                    &stream,
                    x16.as_slice(),
                    a.half(),
                    a.single(),
                    b.half(),
                    b.single(),
                    IX_MULTIPLIER,
                    y,
                    shape.0,
                    inputs,
                    shape.2,
                    rank,
                    experts.view(),
                    Some(weights.as_slice()),
                    false,
                    offsets.view(),
                    slots.view(),
                    IX_EXPERTS as u32,
                    shape.0,
                    16,
                )
            };
            f16_add(y16.as_mut_slice(), shape.1, shape.3).unwrap();
            let got: Vec<f32> =
                download(&stream, y16.as_slice()).iter().map(|v| v.to_f32()).collect();
            expect_relative(&got, &weighted, 2e-3, "F16");
            // The indexed launchers keep the rank and width limits.
            for (inputs, rank) in [(shape.1, 0), (shape.1, 513), (6, shape.3)] {
                let mut y = upload(&stream, &initial);
                assert!(
                    f32_add(y.as_mut_slice(), None, (shape.0, inputs, rank)).is_err(),
                    "indexed launch accepted inputs {inputs} at rank {rank}"
                );
                assert!(
                    f16_add(y16.as_mut_slice(), inputs, rank).is_err(),
                    "half indexed launch accepted inputs {inputs} at rank {rank}"
                );
            }
        }
    }

    /// Token rows of A ([vocab][rank]) through B into the unnormalized
    /// embeddings, exactly in small integers and at the largest rank, where
    /// eighths up to 0.75 keep every partial sum exact (`CheckEmbedding`).
    #[test]
    fn embedding() {
        let stream = Stream::new().unwrap();
        for half_factors in [true, false] {
            let tokens = indices(&stream, &[2, 0], 3, false);
            let mut a_host = vec![1.0f32, 2.0, 8.0, 8.0, -2.0, 3.0];
            let mut b_host = vec![1.0f32, 2.0, -1.0, 3.0];
            let a = Factor::upload(&stream, &mut a_host, half_factors);
            let b = Factor::upload(&stream, &mut b_host, half_factors);
            let mut y = upload(&stream, &[10.0f32, 11.0, 12.0, 13.0]);
            k::embedding_low_rank_add(
                &stream,
                tokens.view(),
                a.half(),
                a.single(),
                b.half(),
                b.single(),
                0.5,
                y.as_mut_slice(),
                2,
                2,
                2,
                3,
            )
            .unwrap();
            assert_eq!(download(&stream, y.as_slice()), [12.0, 16.5, 14.5, 15.5]);
            const RANK: usize = 512;
            const OUT: usize = 5;
            let mut a_max = eighths(3 * RANK, 2);
            let mut b_max = eighths(OUT * RANK, 9);
            let da = Factor::upload(&stream, &mut a_max, half_factors);
            let db = Factor::upload(&stream, &mut b_max, half_factors);
            let mut y_max = upload(&stream, &[1.0f32; 2 * OUT]);
            k::embedding_low_rank_add(
                &stream,
                tokens.view(),
                da.half(),
                da.single(),
                db.half(),
                db.single(),
                0.5,
                y_max.as_mut_slice(),
                2,
                OUT as u32,
                RANK as u32,
                3,
            )
            .unwrap();
            let got = download(&stream, y_max.as_slice());
            for r in 0..2 {
                let token = if r == 0 { 2 } else { 0 };
                for o in 0..OUT {
                    let acc: f64 = (0..RANK)
                        .map(|k| {
                            f64::from(a_max[token * RANK + k]) * f64::from(b_max[o * RANK + k])
                        })
                        .sum();
                    assert_eq!(
                        f64::from(got[r * OUT + o]),
                        1.0 + 0.5 * acc,
                        "incorrect rank-512 embedding update at row {r} output {o}"
                    );
                }
            }
        }
    }

    /// Two experts with runs of 19 and 34 pairs in pair order, each run
    /// padded to 16 slots: matrix work with runs takes the tile, whose rows
    /// change neither with their place in a run nor alone after an empty
    /// run, and small rows the original kernel, which must meet the float32
    /// bound; inactive pairs keep their rows; at ranks around the tile's
    /// 64-rank pass up to the largest (`CheckIndexedTile`, IEEE half
    /// input). Its FP32-input case has no launcher here (no caller adds F32
    /// rows by runs), and its compact form is Inkling's route (the kernel
    /// tests of `indexed_low_rank_add_fp16_route`).
    #[test]
    fn indexed_tile() {
        const IN: usize = 80;
        const OUT: usize = 67;
        const ROWS: usize = 53;
        let stream = Stream::new().unwrap();
        let round = |v: f32| F16::from_f32(v).to_f32();
        for rank in [5u32, 65, 128, 256, 512] {
            let n_rank = rank as usize;
            let mut rng = Generator(314 + rank);
            let mut a_host: Vec<f32> =
                (0..IX_EXPERTS * n_rank * IN).map(|_| rng.next(0.125)).collect();
            let mut b_host: Vec<f32> =
                (0..IX_EXPERTS * OUT * n_rank).map(|_| rng.next(0.25)).collect();
            let a = Factor::upload(&stream, &mut a_host, true);
            let b = Factor::upload(&stream, &mut b_host, true);
            let mut ids = vec![0i32; ROWS];
            let mut map = vec![0usize; ROWS];
            let mut x = vec![0.0f32; ROWS * IN];
            for i in 0..ROWS {
                let pair = (i * 13 + 22) % ROWS;
                map[i] = pair;
                ids[pair] = if i == 17 || i == 34 { -1 } else { i32::from(i >= 19) };
                for j in 0..IN {
                    x[pair * IN + j] = round(rng.next(ldexp(1.0, (i % 13) as i32 - 6)));
                }
            }
            let initial: Vec<f32> = (0..ROWS * OUT).map(|_| round(rng.next(1.0))).collect();
            let experts = indices(&stream, &ids, IX_EXPERTS as u32, true);
            let (x16, _) = halves(&x);
            let x16 = upload(&stream, &x16);
            let (y16, _) = halves(&initial);
            let run = |rows: usize,
                       x: DeviceSlice<'_, F16>,
                       experts: IndexSlice<'_>,
                       initial: &[F16],
                       matrix: bool,
                       offsets: &[i32],
                       slots: &[i32]| {
                let offsets = indices(&stream, offsets, slots.len() as u32 + 1, false);
                let slots = indices(&stream, slots, experts.len() as u32, true);
                let mut y = upload(&stream, initial);
                k::indexed_low_rank_add_fp16(
                    &stream,
                    x,
                    a.half(),
                    a.single(),
                    b.half(),
                    b.single(),
                    IX_MULTIPLIER,
                    y.as_mut_slice(),
                    rows as u32,
                    IN as u32,
                    OUT as u32,
                    rank,
                    experts,
                    None,
                    matrix,
                    offsets.view(),
                    slots.view(),
                    IX_EXPERTS as u32,
                    experts.len() as u32,
                    slots.len() as u32,
                )
                .unwrap();
                download(&stream, y.as_slice()).iter().map(|v| v.to_f32()).collect::<Vec<f32>>()
            };
            // Each run reversed, padded to 32 and 48 slots.
            let mut slots = vec![-1i32; 80];
            for (at, &pair) in map[..19].iter().rev().enumerate() {
                slots[at] = pair as i32;
            }
            for (at, &pair) in map[19..].iter().rev().enumerate() {
                slots[32 + at] = pair as i32;
            }
            let bounds = [0, 32, 80];
            let got = run(ROWS, x16.as_slice(), experts.view(), &y16, true, &bounds, &slots);
            let small = run(ROWS, x16.as_slice(), experts.view(), &y16, false, &bounds, &slots);
            assert!(
                !oracle::bit_equal(&small, &got),
                "rank {rank}: the indexed tile requires matrix work with runs"
            );
            // The same pairs in their own order, the padding first.
            let mut moved = vec![-1i32; 96];
            for (at, &pair) in map[..19].iter().enumerate() {
                moved[13 + at] = pair as i32;
            }
            for (at, &pair) in map[19..].iter().enumerate() {
                moved[32 + 30 + at] = pair as i32;
            }
            let shifted =
                run(ROWS, x16.as_slice(), experts.view(), &y16, true, &[0, 32, 96], &moved);
            assert!(
                oracle::bit_equal(&got, &shifted),
                "rank {rank}: an indexed row changed with its run position"
            );
            for i in 0..ROWS {
                let base = &initial[i * OUT..(i + 1) * OUT];
                let result = &got[i * OUT..(i + 1) * OUT];
                let Ok(e) = usize::try_from(ids[i]) else {
                    assert!(oracle::bit_equal(base, result), "inactive indexed row {i} changed");
                    continue;
                };
                let a_e = &a_host[e * n_rank * IN..(e + 1) * n_rank * IN];
                let b_e = &b_host[e * OUT * n_rank..(e + 1) * OUT * n_rank];
                let what = format!("rank {rank} indexed pair {i}");
                let row = &x[i * IN..(i + 1) * IN];
                let m = f64::from(IX_MULTIPLIER);
                expect_rows(
                    row,
                    a_e,
                    b_e,
                    m,
                    base,
                    result,
                    1,
                    IN,
                    OUT,
                    n_rank,
                    &what,
                    matrix_bound(IN as u32, rank, true),
                    true,
                );
                expect_rows(
                    row,
                    a_e,
                    b_e,
                    m,
                    base,
                    &small[i * OUT..(i + 1) * OUT],
                    1,
                    IN,
                    OUT,
                    n_rank,
                    &format!("{what}, original kernel"),
                    Bound::Float32,
                    true,
                );
            }
            // Pair 0 is in the second run: alone, after an empty run.
            let one = indices(&stream, &ids[..1], IX_EXPERTS as u32, true);
            let alone = run(1, x16.slice(0..IN), one.view(), &y16[..OUT], true, &[0, 0, 1], &[0]);
            assert!(
                oracle::bit_equal(&alone, &got[..OUT]),
                "rank {rank}: an indexed row changed alone"
            );
        }
    }
}
