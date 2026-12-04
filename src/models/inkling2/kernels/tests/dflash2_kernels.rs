//! The DFlash2 drafter's kernels on random data, no model needed (Gufo
//! v0.39.0's `tests/spec/dflash2_kernels_test.cpp`):
//! cargo test --profile gpu-test -p gufo-inkling2-kernels --features gpu --test dflash2_kernels
//!
//! Its int8 WMMA GEMVs (`d2_gemv_k`: Q4_K, Q6_K, Q2_K) and the prefill
//! injection's dense GEMM (`gemm_dense_k`) against a CPU decode of each
//! format, its draft-only Q8_0 -> Q2_K head copy against the Q8_0 rows, its
//! block attention against a CPU softmax and its top-k against a CPU sort.
//! The random streams are not the C++ test's mt19937; every check is a
//! tolerance or a relation that holds for data of the same distribution.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, F16, GgmlType, IndexSpec, Launch, QuantSlice, Stream,
};
use gufo_inkling2_kernels::{self as kernels, dflash2, sizes};

/// SplitMix64 with Box-Muller normals.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in [lo, hi).
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.uniform() as f32
    }

    /// Standard normal.
    fn normal(&mut self) -> f32 {
        let u1 = 1.0 - self.uniform();
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

fn upload<T: DeviceCopy>(stream: &Stream, values: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(values.len()).unwrap();
    stream.upload(values, buffer.as_mut_slice()).unwrap();
    buffer
}

fn zeros<T: DeviceCopy>(stream: &Stream, len: usize) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(len).unwrap();
    stream.fill_bytes(buffer.as_mut_slice(), 0).unwrap();
    buffer
}

fn download<T: DeviceCopy + Default + Clone>(
    stream: &Stream,
    buffer: &DeviceBuffer<T>,
    len: usize,
) -> Vec<T> {
    let mut host = vec![T::default(); len];
    stream.download(buffer.slice(0..len), &mut host).unwrap();
    host
}

/// `len` zeroed signed indices below `bound`.
fn indices(stream: &Stream, len: usize, bound: u32) -> DeviceIndices {
    stream.alloc_indices_with(len, IndexSpec::below(bound).signed()).unwrap()
}

fn h2f(bytes: &[u8]) -> f32 {
    F16(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}

fn f2h(value: f32, bytes: &mut [u8]) {
    bytes[..2].copy_from_slice(&F16::from_f32(value).0.to_le_bytes());
}

/// Bytes of a block of ggml type `ty` (8 Q8_0, 10 Q2_K, 12 Q4_K, 14 Q6_K).
fn block_bytes(ty: u32) -> usize {
    match ty {
        12 => 144,
        14 => 210,
        10 => 84,
        _ => 34,
    }
}

/// Values per block.
fn block_values(ty: u32) -> usize {
    if ty == 8 { 32 } else { 256 }
}

/// ggml's dequantization of one block.
fn decode(ty: u32, b: &[u8], y: &mut [f32]) {
    match ty {
        12 => {
            // Q4_K
            let (d, dmin) = (h2f(b), h2f(&b[2..]));
            let s = &b[4..16];
            let q = &b[16..];
            for j in 0..8 {
                let (sc, m) = if j < 4 {
                    (s[j] & 63, s[j + 4] & 63)
                } else {
                    (
                        (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4),
                        (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
                    )
                };
                for l in 0..32 {
                    let byte = q[32 * (j / 2) + l];
                    let nibble = if j % 2 == 1 { byte >> 4 } else { byte & 15 };
                    y[32 * j + l] = d * f32::from(sc) * f32::from(nibble) - dmin * f32::from(m);
                }
            }
        }
        14 => {
            // Q6_K
            let ql = &b[..128];
            let qh = &b[128..192];
            let sc = |i: usize| f32::from(b[192 + i] as i8);
            let d = h2f(&b[208..]);
            for n in 0..2 {
                for l in 0..32 {
                    let is = l / 16;
                    let h = i32::from(qh[32 * n + l]);
                    let lo = i32::from(ql[64 * n + l]);
                    let hi = i32::from(ql[64 * n + l + 32]);
                    let q1 = ((lo & 0xF) | ((h & 3) << 4)) - 32;
                    let q2 = ((hi & 0xF) | (((h >> 2) & 3) << 4)) - 32;
                    let q3 = ((lo >> 4) | (((h >> 4) & 3) << 4)) - 32;
                    let q4 = ((hi >> 4) | (((h >> 6) & 3) << 4)) - 32;
                    y[128 * n + l] = d * sc(8 * n + is) * q1 as f32;
                    y[128 * n + l + 32] = d * sc(8 * n + is + 2) * q2 as f32;
                    y[128 * n + l + 64] = d * sc(8 * n + is + 4) * q3 as f32;
                    y[128 * n + l + 96] = d * sc(8 * n + is + 6) * q4 as f32;
                }
            }
        }
        10 => {
            // Q2_K
            let sc = &b[..16];
            let q = &b[16..80];
            let (d, dmin) = (h2f(&b[80..]), h2f(&b[82..]));
            for (v, out) in y.iter_mut().enumerate().take(256) {
                let (n, j, l, g) = (v / 128, (v % 128) / 32, v % 32, v / 16);
                let qv = (q[32 * n + l] >> (2 * j)) & 3;
                *out = d * f32::from(sc[g] & 15) * f32::from(qv) - dmin * f32::from(sc[g] >> 4);
            }
        }
        _ => {
            // Q8_0
            let d = h2f(b);
            for (out, code) in y.iter_mut().zip(&b[2..34]) {
                *out = d * f32::from(*code as i8);
            }
        }
    }
}

/// Random blocks of `ty` with sane scales.
fn random_blocks(ty: u32, m: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    let bb = block_bytes(ty);
    let mut w: Vec<u8> =
        (0..m * (k / block_values(ty)) * bb).map(|_| rng.next_u64() as u8).collect();
    for block in w.chunks_exact_mut(bb) {
        if ty == 12 || ty == 10 {
            let at = if ty == 12 { 0 } else { 80 };
            f2h(rng.range(0.002, 0.02), &mut block[at..]);
            f2h(rng.range(0.002, 0.02), &mut block[at + 2..]);
        } else {
            f2h(rng.range(0.002, 0.02), &mut block[if ty == 14 { 208 } else { 0 }..]);
        }
    }
    w
}

/// Row-major Q2_K blocks <-> the drafter's tiled head layout (`d2_q8_to_q2k`).
fn tile_q2k(w: &[u8], m: usize, k: usize, untile: bool) -> Vec<u8> {
    let nsb = k / 256;
    let mut o = vec![0u8; w.len()];
    for r in 0..m {
        for sb in 0..nsb {
            let row = (r * nsb + sb) * 84;
            let tile = ((r / 16) * nsb + sb) * 16 * 84;
            let rr = r % 16;
            // offset in the tile
            let map = |at: usize| {
                if at < 16 {
                    1024 + (at / 8) * 128 + rr * 8 + at % 8
                } else if at < 80 {
                    ((at - 16) / 32) * 512 + rr * 32 + (at - 16) % 32
                } else {
                    1280 + rr * 4 + (at - 80)
                }
            };
            for at in 0..84 {
                if untile {
                    o[row + at] = w[tile + map(at)];
                } else {
                    o[tile + map(at)] = w[row + at];
                }
            }
        }
    }
    o
}

fn dequant(ty: u32, w: &[u8], m: usize, k: usize) -> Vec<f32> {
    let (bb, per) = (block_bytes(ty), block_values(ty));
    let mut y = vec![0f32; m * k];
    for (b, out) in y.chunks_exact_mut(per).enumerate() {
        decode(ty, &w[b * bb..(b + 1) * bb], out);
    }
    y
}

/// The double-precision product of the decoded weights [m][k] and the F16
/// activations [rows][k].
fn product(wf: &[f32], x: &[F16], m: usize, k: usize, rows: usize) -> Vec<f64> {
    let x: Vec<f64> = x.iter().map(|v| f64::from(v.to_f32())).collect();
    let mut reference = vec![0f64; rows * m];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for i in 0..m {
            let wr = &wf[i * k..(i + 1) * k];
            reference[r * m + i] = wr.iter().zip(xr).map(|(w, x)| f64::from(*w) * x).sum();
        }
    }
    reference
}

fn rel_err(a: &[f32], reference: &[f64]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (a, r) in a.iter().zip(reference) {
        num += (f64::from(*a) - r) * (f64::from(*a) - r);
        den += r * r;
    }
    (num / den).sqrt()
}

/// The GEMVs' int8 scratch (`D2::qa`, `qs`, `xs`, `xs16`).
struct Scratch {
    qa: DeviceBuffer<u8>,
    qs: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    xs16: DeviceBuffer<f32>,
}

impl Scratch {
    fn new(s: &Stream) -> Self {
        let (rows, k) = (dflash2::GEMV_ROWS, dflash2::GEMV_K);
        Self {
            qa: zeros(s, dflash2::quant_bytes(rows, k)),
            qs: zeros(s, dflash2::quant_scales(rows, k)),
            xs: zeros(s, dflash2::quant_scales(rows, k)),
            xs16: zeros(s, dflash2::quant_sums16(rows, k)),
        }
    }
}

/// `d2_gemv_k` of `ty` against the CPU product of the decoded weights and
/// the F16 activations; returns the relative error.
fn check_gemv(
    s: &Stream,
    ty: u32,
    m: usize,
    k: usize,
    rows: usize,
    rng: &mut Rng,
    sc: &mut Scratch,
) -> f64 {
    let w = random_blocks(ty, m, k, rng);
    let wf = dequant(ty, &w, m, k);
    let x: Vec<F16> = (0..rows * k).map(|_| F16::from_f32(rng.normal())).collect();
    let reference = product(&wf, &x, m, k, rows);
    let dw = upload(s, &if ty == 10 { tile_q2k(&w, m, k, false) } else { w });
    let dx = upload(s, &x);
    let mut dy = zeros::<f32>(s, rows * m);
    let launch = kernels::d2_gemv_k(
        s,
        ty,
        1,
        &[dw.as_slice()],
        &[m as u32],
        k as u32,
        dx.as_slice(),
        &mut [dy.as_mut_slice()],
        rows as u32,
        sc.qa.as_mut_slice(),
        sc.qs.as_mut_slice(),
        sc.xs.as_mut_slice(),
        Some(sc.xs16.as_mut_slice()),
    )
    .unwrap();
    assert_eq!(launch, Launch::Launched);
    rel_err(&download(s, &dy, rows * m), &reference)
}

/// `gemm_dense_k` of a K-quant `ty` against the CPU product of the decoded
/// weights and the F16 activations, in `tile`-row items; rows [off, rows)
/// of a second call from row `off` must equal the first call's bit for bit
/// (each row's arithmetic is its own). Returns the relative error and
/// whether the rows agree.
#[allow(clippy::too_many_arguments)]
fn check_dense(
    s: &Stream,
    ty: u32,
    m: usize,
    k: usize,
    rows: usize,
    tile: usize,
    off: usize,
    rng: &mut Rng,
) -> (f64, bool) {
    let w = random_blocks(ty, m, k, rng);
    let wf = dequant(ty, &w, m, k);
    let x: Vec<F16> = (0..rows * k).map(|_| F16::from_f32(rng.normal())).collect();
    let reference = product(&wf, &x, m, k, rows);
    let format = if ty == 12 { GgmlType::Q4K } else { GgmlType::Q6K };
    let dw = upload(s, &w);
    let dx = upload(s, &x);
    let mut dy = zeros::<f32>(s, rows * m);
    let mut dy2 = zeros::<f32>(s, rows * m);
    let mut items = indices(s, sizes::dense_item_words(rows, 64), rows as u32 + 1);
    let bound = items.bound() as usize;
    for (tokens, a, out) in [
        (rows, dx.as_slice(), dy.as_mut_slice()),
        (rows - off, dx.slice(off * k..rows * k), dy2.as_mut_slice()),
    ] {
        let words = sizes::dense_item_words(tokens, tile);
        kernels::gemm_dense_items(s, items.slice_mut(0..words), tokens as u32, tile as u32)
            .unwrap();
        let launch = kernels::gemm_dense_k(
            s,
            QuantSlice::new(dw.as_slice(), format),
            m as u32,
            k as u32,
            a,
            out,
            items.slice(0..words),
            tokens as u32,
            tile as u32,
            bound,
        )
        .unwrap();
        assert_eq!(launch, Launch::Launched);
    }
    let y = download(s, &dy, rows * m);
    let y2 = download(s, &dy2, rows * m);
    let same =
        y[off * m..].iter().zip(&y2[..(rows - off) * m]).all(|(a, b)| a.to_bits() == b.to_bits());
    (rel_err(&y, &reference), same)
}

/// `d2_attn` against double-precision attention of every block row over the
/// context rows [max(first, pos - window), pos) of the ring and the 8 block
/// rows (their K/V rounded to F16 like the cache); returns the largest error
/// relative to the row's largest output.
fn check_attn(s: &Stream, pos: usize, first: usize, cap: usize, rng: &mut Rng) -> f64 {
    use dflash2::{BLOCK as B, HEAD as D, KV, Q};
    let window = 2047;
    let q: Vec<f32> = (0..B * Q).map(|_| rng.normal()).collect();
    let kb: Vec<f32> = (0..B * KV).map(|_| rng.normal()).collect();
    let vb: Vec<f32> = (0..B * KV).map(|_| rng.normal()).collect();
    let kc: Vec<F16> = (0..cap * KV).map(|_| F16::from_f32(rng.normal())).collect();
    let vc: Vec<F16> = (0..cap * KV).map(|_| F16::from_f32(rng.normal())).collect();
    let lo = first.max(pos.saturating_sub(window));
    let nctx = pos - lo;
    let nkeys = nctx + B;
    let mut reference = vec![0f64; B * Q];
    for h in 0..dflash2::HEADS {
        let kvh = h / (dflash2::HEADS / dflash2::KV_HEADS);
        let key = |j: usize, d: usize, val: bool| -> f64 {
            if j < nctx {
                let c = (lo + j) % cap;
                f64::from(if val { &vc } else { &kc }[c * KV + kvh * D + d].to_f32())
            } else {
                let x = if val { &vb } else { &kb }[(j - nctx) * KV + kvh * D + d];
                f64::from(F16::from_f32(x).to_f32())
            }
        };
        for r in 0..B {
            let mut sc = vec![0f64; nkeys];
            let mut mx = -1e300f64;
            for (j, score) in sc.iter_mut().enumerate() {
                let mut a = 0f64;
                for d in 0..D {
                    a += f64::from(q[r * Q + h * D + d]) * key(j, d, false);
                }
                *score = a / (D as f64).sqrt();
                mx = mx.max(*score);
            }
            let mut z = 0f64;
            for x in &mut sc {
                *x = (*x - mx).exp();
                z += *x;
            }
            for d in 0..D {
                let o: f64 = sc.iter().enumerate().map(|(j, p)| p * key(j, d, true)).sum();
                reference[r * Q + h * D + d] = o / z;
            }
        }
    }
    let dq = upload(s, &q);
    let dk = upload(s, &kb);
    let dv = upload(s, &vb);
    let dkc = upload(s, &kc);
    let dvc = upload(s, &vc);
    let mut out = zeros::<F16>(s, B * Q);
    let mut ws = zeros::<f32>(s, dflash2::attn_ws_floats(dflash2::ATTN_SPLITS));
    let mut dpos = indices(s, 1, 1 << 30);
    s.upload_indices(&[pos as u32], &mut dpos).unwrap();
    let launch = kernels::d2_attn(
        s,
        dq.as_slice(),
        dk.as_slice(),
        dv.as_slice(),
        dkc.as_slice(),
        dvc.as_slice(),
        cap as u32,
        dpos.view(),
        window as u32,
        first as u32,
        ws.as_mut_slice(),
        Some(out.as_mut_slice()),
        dflash2::attn_splits(nkeys) as u32,
        None,
        None,
        None,
        0,
    )
    .unwrap();
    assert_eq!(launch, Launch::Launched);
    let y = download(s, &out, B * Q);
    let mut err = 0f64;
    for r in 0..B {
        let (mut big, mut e) = (0f64, 0f64);
        for i in 0..Q {
            let want = reference[r * Q + i];
            big = big.max(want.abs());
            e = e.max((f64::from(y[r * Q + i].to_f32()) - want).abs());
        }
        err = err.max(e / big);
    }
    err
}

/// `d2_top_k` (16 and `SHORTLIST`) of random rows against a CPU sort (larger
/// first, then lower id; values rounded to 1/64 for ties). Returns the
/// mismatches.
fn check_top_k(s: &Stream, rows: usize, n: usize, rng: &mut Rng) -> usize {
    // ties
    let x: Vec<f32> = (0..rows * n).map(|_| (rng.normal() * 64.0).round() / 64.0).collect();
    let dx = upload(s, &x);
    let mut ws = zeros::<f32>(s, dflash2::top_k_workspace(rows, n));
    let mut vals = zeros::<f32>(s, rows * dflash2::SHORTLIST);
    let mut ids = indices(s, rows * dflash2::SHORTLIST, n as u32);
    let mut bad = 0;
    for kout in [dflash2::TOP_K, dflash2::SHORTLIST] {
        let launch = kernels::d2_top_k(
            s,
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
        assert_eq!(launch, Launch::Launched);
        let v = download(s, &vals, rows * kout);
        let mut id = vec![0u32; rows * kout];
        s.download(ids.slice(0..rows * kout).values(), &mut id).unwrap();
        for r in 0..rows {
            let xr = &x[r * n..(r + 1) * n];
            // -0.0 and 0.0 tie, as in C++
            let order = |a: &usize, b: &usize| xr[*b].partial_cmp(&xr[*a]).unwrap().then(a.cmp(b));
            let mut o: Vec<usize> = (0..n).collect();
            o.select_nth_unstable_by(kout - 1, order);
            o[..kout].sort_by(order);
            for (j, want) in o[..kout].iter().enumerate() {
                let got = r * kout + j;
                bad += usize::from(id[got] as usize != *want || v[got] != xr[*want]);
            }
        }
    }
    bad
}

#[test]
fn drafter_gemvs_attention_and_top_k_match_their_references() {
    let stream = Stream::new().unwrap();
    let s = &stream;
    let mut rng = Rng(1234);
    let mut sc = Scratch::new(s);
    let mut failures = Vec::new();
    // int8 activations bound the agreement (one scale per 32 values)
    let shapes = [(576, 2304), (2304, 6912), (1024, 2304), (208, 2304)];
    for ty in [12u32, 14, 10] {
        for (m, k) in shapes {
            for rows in [1usize, 8, 40] {
                let e = check_gemv(s, ty, m, k, rows, &mut rng, &mut sc);
                println!("gemv type {ty} {m}x{k} rows {rows}: rel err {e:.2e}");
                if e >= 2e-2 {
                    failures.push(format!("gemv type {ty} {m}x{k} rows {rows}: {e:.3e}"));
                }
            }
        }
    }

    // the dense GEMM's F16 weights: one rounding per weight
    for ty in [12u32, 14] {
        for tile in [64usize, 128] {
            for (m, k) in [(1024, 2304), (2304, 9216)] {
                let (e, same) = check_dense(s, ty, m, k, 200, tile, 72, &mut rng);
                println!(
                    "dense type {ty} {m}x{k} rows 200 tile {tile}: rel err {e:.2e}{}",
                    if same { "" } else { " (rows differ)" }
                );
                if e >= 3e-3 || !same {
                    failures.push(format!("dense type {ty} {m}x{k} tile {tile}: {e:.3e}, {same}"));
                }
            }
        }
    }

    // The Q2_K head copy: close enough to the Q8_0 rows to rank candidates
    // (plain rounding of 2-bit values: about a third of each row's norm).
    {
        let (m, k) = (256usize, 2304usize);
        let mut q8 = vec![0u8; m * (k / 32) * 34];
        for block in q8.as_chunks_mut::<34>().0 {
            f2h(0.01, block);
            for code in &mut block[2..] {
                *code = (40.0 * rng.normal()).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
        let d8 = upload(s, &q8);
        let mut d2k = zeros::<u8>(s, dflash2::q2k_bytes(m, k));
        let launch = kernels::d2_q8_to_q2k(
            s,
            QuantSlice::new(d8.as_slice(), GgmlType::Q8_0),
            m as u32,
            k as u32,
            d2k.as_mut_slice(),
        )
        .unwrap();
        assert_eq!(launch, Launch::Launched);
        let q2 = download(s, &d2k, dflash2::q2k_bytes(m, k));
        let a = dequant(8, &q8, m, k);
        let b = dequant(10, &tile_q2k(&q2, m, k, true), m, k);
        let (mut num, mut den) = (0f64, 0f64);
        for (a, b) in a.iter().zip(&b) {
            num += f64::from((a - b) * (a - b));
            den += f64::from(a * a);
        }
        let e = (num / den).sqrt();
        println!("q8 -> q2_k head copy: rel err {e:.3}");
        if e >= 0.45 {
            failures.push(format!("q2_k copy rel err {e:.3}"));
        }
    }

    // attention: short context, a ring wrap, the full window, a late first row
    for (pos, first, cap) in [
        (0usize, 0usize, 6144usize),
        (37, 0, 6144),
        (700, 0, 6144),
        (5000, 0, 6144),
        (7000, 0, 6144),
        (7000, 6500, 6144),
    ] {
        let e = check_attn(s, pos, first, cap, &mut rng);
        println!("attn pos {pos} first {first}: max rel err {e:.2e}");
        if e >= 5e-3 {
            failures.push(format!("attn pos {pos} first {first}: {e:.3e}"));
        }
    }

    for rows in [1usize, 8, 24] {
        let bad = check_top_k(s, rows, 200_058, &mut rng);
        println!("topk rows {rows}: {bad} mismatches");
        if bad != 0 {
            failures.push(format!("topk rows {rows}: {bad} mismatches"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
