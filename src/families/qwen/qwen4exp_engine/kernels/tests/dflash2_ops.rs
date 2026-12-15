//! The DFlash2 drafters' kernels (`rocm/dflash2.hip`, Gufo v0.42.0's
//! `dflash2_ops_test.cpp`) at each drafter shape: a context GEMV's rows do
//! not depend on the pass they come in (passes of up to eight rows and
//! row-invariant wider ones; the drafter's context passes and its batches
//! with a sampled session rely on it), top-k against a host sort, and the
//! target features (stream mean and mixed read). No model: random blocks,
//! activations and residuals:
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test dflash2_ops

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceCopy, F16, IndexSpec, Launch, Stream};
use gufo_qwen4exp_kernels::{self as k, dflash2 as d2};

/// A xorshift stream of uniforms in [0, 1) and normals.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Box-Muller.
    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

fn upload<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download<T: DeviceCopy + Default + Clone>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut host = vec![T::default(); buffer.len()];
    stream.download_blocking(buffer.as_slice(), &mut host).unwrap();
    host
}

/// Random K-quant blocks of ggml `ty` (12 Q4_K, 14 Q6_K) for an `m` x `k`
/// matrix, their scales finite.
fn random_blocks(ty: u32, m: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let (bytes, scale_at) = match ty {
        12 => (144, [0, 2].as_slice()),
        14 => (210, [208].as_slice()),
        _ => unreachable!(),
    };
    let blocks = m * k / 256;
    let mut w: Vec<u8> = (0..blocks * bytes).map(|_| rng.next() as u8).collect();
    for b in 0..blocks {
        for &at in scale_at {
            let d = F16::from_f32(0.002 + 0.01 * rng.uniform());
            w[b * bytes + at..b * bytes + at + 2].copy_from_slice(&d.0.to_le_bytes());
        }
    }
    w
}

/// Every drafter matrix's shape (rows x inputs), each once (`main`'s
/// list).
fn matrix_shapes() -> Vec<(usize, usize)> {
    let mut shapes = Vec::new();
    for d in d2::SHAPES {
        for t in [
            (d.conv_coef(), d.embd),
            (d.ff, d.embd),
            (d.embd, d.ff),
            (d.kv(), d.embd),
            (d.q(), d.embd),
            (d.embd, d.q()),
            (d2::RANK, d.embd),
            (d.embd, d.feat()),
        ] {
            if !shapes.contains(&t) {
                shapes.push(t);
            }
        }
    }
    shapes
}

/// `CheckGemvPasses`: GemvK of [`d2::MAX_GEMV_ROWS`] rows in passes of 8,
/// then in narrower passes and in wider row-invariant ones, up to whole and
/// partial groups of 64 along the grid (each pass list repeated until every
/// row is done, its last pass cut to the rows left); every row's outputs
/// match bitwise.
#[test]
fn context_rows_do_not_depend_on_their_pass() {
    let stream = Stream::new().unwrap();
    let mut rng = Rng(1234);
    const ROWS: usize = d2::MAX_GEMV_ROWS;
    for ty in [12u32, 14] {
        for (m, kk) in matrix_shapes() {
            let w = upload(&stream, &random_blocks(ty, m, kk, &mut rng));
            let x: Vec<F16> = (0..ROWS * kk).map(|_| F16::from_f32(rng.normal())).collect();
            let x = upload(&stream, &x);
            let blocks = ROWS.div_ceil(16) * (kk / 32);
            let mut qa = stream.alloc::<u8>(blocks * 512).unwrap();
            let mut qs = stream.alloc::<f32>(blocks * 16).unwrap();
            let mut xs = stream.alloc::<f32>(blocks * 16).unwrap();
            let mut run = |passes: &[usize]| {
                let mut y = stream.alloc::<f32>(ROWS * m).unwrap();
                let mut row = 0;
                while row < ROWS {
                    for &n in passes {
                        let n = n.min(ROWS - row);
                        if n == 0 {
                            break;
                        }
                        let launched = k::d2_gemv_k(
                            &stream,
                            ty,
                            1,
                            &[w.as_slice()],
                            &[m as u32],
                            kk as u32,
                            x.slice(row * kk..(row + n) * kk),
                            &mut [y.slice_mut(row * m..(row + n) * m)],
                            n as u32,
                            qa.as_mut_slice(),
                            qs.as_mut_slice(),
                            xs.as_mut_slice(),
                            None,
                            n > 8,
                        )
                        .unwrap();
                        assert_eq!(launched, Launch::Launched);
                        row += n;
                    }
                }
                download(&stream, &y)
            };
            let whole = run(&[8]);
            for passes in [
                &[1usize][..],
                &[3, 5],
                &[2, 6],
                &[14, 18],
                &[21, 43],
                &[7, 57],
                &[16],
                &[64],
                &[d2::MAX_GEMV_ROWS],
                &[100, 412],
                &[65, 447],
                &[200, 57, 255],
                &[128, 384],
            ] {
                let split = run(passes);
                let bad =
                    whole.iter().zip(&split).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(bad, 0, "type {ty} {m}x{kk} passes {passes:?}");
            }
        }
    }
}

/// `CheckTopK`: the 16 and 64 largest of random rows (values rounded to
/// 1/64 for ties) against a host sort, larger first, then lower id.
#[test]
fn top_k_matches_a_host_sort() {
    let stream = Stream::new().unwrap();
    let mut rng = Rng(99);
    let n = 248_320usize;
    for rows in [1usize, 8, 24] {
        let x: Vec<f32> = (0..rows * n).map(|_| (rng.normal() * 64.0).round() / 64.0).collect();
        let dx = upload(&stream, &x);
        let mut ws = stream.alloc::<f32>(rows * n.div_ceil(32)).unwrap();
        for kout in [d2::TOP_K, d2::SHORTLIST] {
            let mut vals = stream.alloc::<f32>(rows * kout).unwrap();
            let ids = stream.alloc::<u32>(rows * kout).unwrap();
            let mut ids =
                stream.zeroed_indices_with(ids, IndexSpec::below(n as u32).signed()).unwrap();
            let launched = k::d2_top_k(
                &stream,
                dx.as_slice(),
                n as u32,
                n as u32,
                rows as u32,
                ws.as_mut_slice(),
                vals.as_mut_slice(),
                ids.view_mut(),
                kout as u32,
            )
            .unwrap();
            assert_eq!(launched, Launch::Launched);
            let v = download(&stream, &vals);
            let mut id = vec![0u32; rows * kout];
            stream.download_blocking(ids.view().values(), &mut id).unwrap();
            for r in 0..rows {
                let xr = &x[r * n..(r + 1) * n];
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| xr[b].total_cmp(&xr[a]).then(a.cmp(&b)));
                for j in 0..kout {
                    let at = r * kout + j;
                    assert_eq!(id[at] as usize, order[j], "rows {rows} kout {kout} row {r}");
                    assert_eq!(v[at], xr[order[j]]);
                }
            }
        }
    }
}

/// `CheckFeature`: the target features of rows `[row0, row0 + n)`,
/// `hidden` wide, into slot `slot` of F16 feature rows: the mean of the
/// four streams of the residual rows (`HcMean`) or the mixed-read rows
/// themselves (`MixedFeature`); the other slots stay.
#[test]
fn features_are_the_stream_mean_or_the_mixed_read() {
    let stream = Stream::new().unwrap();
    let mut rng = Rng(5);
    for d in d2::SHAPES {
        for mixed in [false, true] {
            let (e, f) = (d.embd, d.feat());
            let (rows, row0, n, slot) = (13usize, 3usize, 9usize, 3usize);
            let streams = if mixed { 1 } else { 4 };
            let res: Vec<f32> = (0..rows * streams * e).map(|_| 2.0 * rng.normal()).collect();
            let dr = upload(&stream, &res);
            let mut out = upload(&stream, &vec![F16::from_f32(0.0); n * f]);
            let launched = if mixed {
                k::d2_mixed_feature(
                    &stream,
                    e as u32,
                    dr.as_slice(),
                    row0 as u32,
                    n as u32,
                    out.as_mut_slice(),
                    f as u32,
                    slot as u32,
                )
            } else {
                k::d2_hc_mean(
                    &stream,
                    e as u32,
                    dr.as_slice(),
                    row0 as u32,
                    n as u32,
                    out.as_mut_slice(),
                    f as u32,
                    slot as u32,
                )
            }
            .unwrap();
            assert_eq!(launched, Launch::Launched);
            let y = download(&stream, &out);
            let mut err = 0.0f64;
            for r in 0..n {
                for c in 0..e {
                    let m = (0..streams)
                        .map(|s| f64::from(res[((row0 + r) * streams + s) * e + c]))
                        .sum::<f64>()
                        / streams as f64;
                    let g = f64::from(y[r * f + slot * e + c].to_f32());
                    err = err.max((g - m).abs() / (1.0 + m.abs()));
                    assert_eq!(y[r * f + c].to_f32(), 0.0, "slot 0 untouched");
                }
            }
            assert!(err < 2e-3, "{e} wide, mixed {mixed}: {err:.3e}");
        }
    }
}
