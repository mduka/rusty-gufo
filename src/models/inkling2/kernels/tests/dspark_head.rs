//! DSpark drafter kernels on random data, no model needed (Gufo v0.39.0's
//! `tests/spec/dspark_head_test.cpp`):
//! cargo test --profile gpu-test -p gufo-inkling2-kernels --features gpu --test dspark_head
//!
//! Block attention against a double-precision reference. The proposal
//! head's sketch route against the dense route, on random weights: every row
//! `dsp_rescore_argmax` rebuilds must equal the dense logit bit for bit,
//! every other row keeps its sketched logit, the argmax must match, and an
//! infinite margin must reproduce the dense head (token, confidence and
//! every logit). The random streams are not the C++ test's mt19937; every
//! check is a tolerance or a relation that holds for data of the same
//! distribution.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{
    DeviceBuffer, DeviceCopy, DeviceIndices, DeviceSliceMut, F16, GgmlType, IndexSpec, Launch,
    QuantSlice, Stream,
};
use gufo_inkling2_kernels::{self as k, dspark};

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

/// Signed indices below `bound` holding `values`.
fn indices(stream: &Stream, values: &[u32], len: usize, bound: u32) -> DeviceIndices {
    let mut buffer = stream.alloc_indices_with(len, IndexSpec::below(bound).signed()).unwrap();
    if !values.is_empty() {
        stream.upload_indices(values, &mut buffer).unwrap();
    }
    buffer
}

fn half(x: f32) -> F16 {
    F16::from_f32(x)
}

/// `count` consecutive views of `len` values.
fn chunks<T>(
    mut rest: DeviceSliceMut<'_, T>,
    len: usize,
    count: usize,
) -> Vec<DeviceSliceMut<'_, T>> {
    let mut views = Vec::with_capacity(count);
    for _ in 0..count {
        let (head, tail) = rest.split_at(len);
        views.push(head);
        rest = tail;
    }
    views
}

/// The block attention of every case and split count against a
/// double-precision softmax over the cache rows [lo, pos) and the 8 block
/// rows.
fn attention(s: &Stream, failures: &mut Vec<String>) {
    let mut g = Rng(7);
    // global and window layers, cache rings that wrap, splits of a few keys
    // and of many
    for (cap, pos, window, first) in [
        (4096usize, 0usize, 0usize, 0usize),
        (4096, 37, 0, 0),
        (4096, 2000, 0, 0),
        (4096, 2000, 0, 900),
        (1100, 3000, 1024, 0),
        (1100, 1050, 1024, 0),
    ] {
        let hk: Vec<F16> = (0..cap * 1024).map(|_| half(g.normal())).collect();
        let hv: Vec<F16> = (0..cap * 1024).map(|_| half(g.normal())).collect();
        let hq: Vec<f32> = (0..8 * 3072).map(|_| 2.0 * g.normal()).collect();
        let hkb: Vec<f32> = (0..8 * 1024).map(|_| half(g.normal()).to_f32()).collect();
        let hvb: Vec<f32> = (0..8 * 1024).map(|_| half(g.normal()).to_f32()).collect();
        let kc = upload(s, &hk);
        let vc = upload(s, &hv);
        let q = upload(s, &hq);
        let kb = upload(s, &hkb);
        let vb = upload(s, &hvb);
        let mut ws = zeros::<f32>(s, dspark::attn_ws_floats(dspark::ATTN_SPLITS));
        let mut out = zeros::<F16>(s, 8 * 3072);
        let d_pos = indices(s, &[pos as u32], 1, 1 << 30);
        let lo = first.max(if window > 0 { pos.saturating_sub(window) } else { 0 });
        // the reference of every head h and block row r
        let mut reference = vec![0f64; 8 * 3072];
        for h in 0..24 {
            let kvh = h / 3;
            for r in 0..8 {
                let query = &hq[r * 3072 + h * 128..r * 3072 + h * 128 + 128];
                let dot = |key: &[f64]| {
                    query.iter().zip(key).map(|(a, b)| f64::from(*a) * b).sum::<f64>()
                        / 128f64.sqrt()
                };
                // the cache rows of [lo, pos), then the block's 8 rows
                let mut keys: Vec<Vec<f64>> = Vec::new();
                let mut values: Vec<Vec<f64>> = Vec::new();
                for j in lo..pos {
                    let row = (j % cap) * 1024 + kvh * 128;
                    keys.push(hk[row..row + 128].iter().map(|x| f64::from(x.to_f32())).collect());
                    values.push(hv[row..row + 128].iter().map(|x| f64::from(x.to_f32())).collect());
                }
                for b in 0..8 {
                    let row = b * 1024 + kvh * 128;
                    keys.push(hkb[row..row + 128].iter().map(|x| f64::from(*x)).collect());
                    values.push(hvb[row..row + 128].iter().map(|x| f64::from(*x)).collect());
                }
                let scores: Vec<f64> = keys.iter().map(|key| dot(key)).collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut z = 0.0;
                let mut o = [0f64; 128];
                for (score, value) in scores.iter().zip(&values) {
                    let p = (score - max).exp();
                    z += p;
                    for (acc, v) in o.iter_mut().zip(value) {
                        *acc += p * v;
                    }
                }
                for (i, acc) in o.iter().enumerate() {
                    reference[r * 3072 + h * 128 + i] = acc / z;
                }
            }
        }
        let mut worst = 0f64;
        for nsplits in [2u32, 7, dspark::ATTN_SPLITS as u32] {
            let launch = k::dsp_attn(
                s,
                q.as_slice(),
                kb.as_slice(),
                vb.as_slice(),
                kc.as_slice(),
                vc.as_slice(),
                cap as u32,
                d_pos.view(),
                window as u32,
                first as u32,
                ws.as_mut_slice(),
                out.as_mut_slice(),
                nsplits,
                None,
                None,
                0,
            )
            .unwrap();
            assert_eq!(launch, Launch::Launched);
            let got = download(s, &out, 8 * 3072);
            for (want, got) in reference.iter().zip(&got) {
                worst = worst.max((want - f64::from(got.to_f32())).abs());
            }
        }
        println!(
            "attention cap {cap} pos {pos} window {window} first {first}: max error {worst:.2e}"
        );
        if worst >= 4e-3 {
            failures.push(format!(
                "attention cap {cap} pos {pos} window {window} first {first}: {worst:.3e}"
            ));
        }
    }
}

#[test]
fn block_attention_and_the_sketched_head_match_their_references() {
    let stream = Stream::new().unwrap();
    let s = &stream;
    let mut failures = Vec::new();
    attention(s, &mut failures);

    const R: usize = 4096;
    const K: usize = dspark::EMBD;
    const NB: usize = K / 32;
    let mut rng = Rng(1234);
    // Q8_0 head rows with per-block scales spread like a real LM head
    let mut head = vec![0u8; R * NB * 34];
    for block in head.as_chunks_mut::<34>().0 {
        let d = half(0.0004 * (0.4 * rng.normal()).exp());
        block[..2].copy_from_slice(&d.0.to_le_bytes());
        for code in &mut block[2..] {
            *code = (40.0 * rng.normal()).clamp(-127.0, 127.0).round() as i8 as u8;
        }
    }
    let pt: Vec<u8> = (0..256 * R)
        .map(|_| (30.0 * rng.normal()).clamp(-127.0, 127.0).round() as i8 as u8)
        .collect();
    let mut ps = vec![0f32; R];
    let mut cb = vec![0f32; R];
    for r in 0..R {
        ps[r] = 0.002 * (0.3 * rng.normal()).exp();
        cb[r] = 0.5 * rng.normal();
    }
    let d_head = upload(s, &head);
    let d_pt = upload(s, &pt);
    let d_ps = upload(s, &ps);
    let d_cb = upload(s, &cb);
    let q8 = || QuantSlice::new(d_head.as_slice(), GgmlType::Q8_0);
    let mut d_sketch = zeros::<u8>(s, dspark::sketch2_bytes(R));
    let built = k::dsp_build_sketch2(s, q8(), R as u32, d_sketch.as_mut_slice()).unwrap();
    assert_eq!(built, Launch::Launched);

    for nrows in [8usize, 16] {
        let x: Vec<F16> = (0..nrows * K).map(|_| half(40.0 * rng.normal())).collect();
        let d_x = upload(s, &x);
        let mut d_qa = zeros::<u8>(s, 64 * 9216);
        let mut d_qs = zeros::<f32>(s, 64 * 9216 / 32);
        let mut base_d = zeros::<f32>(s, nrows * R);
        let mut base_s = zeros::<f32>(s, nrows * R);
        let dense = k::dsp_gemv8(
            s,
            q8(),
            R as u32,
            K as u32,
            d_x.as_slice(),
            base_d.as_mut_slice(),
            nrows as u32,
            d_qa.as_mut_slice(),
            d_qs.as_mut_slice(),
        )
        .unwrap();
        let sketched = k::dsp_sketch_gemv(
            s,
            d_sketch.as_slice(),
            R as u32,
            d_x.as_slice(),
            base_s.as_mut_slice(),
            nrows as u32,
            d_qa.as_mut_slice(),
            d_qs.as_mut_slice(),
        )
        .unwrap();
        assert_eq!((dense, sketched), (Launch::Launched, Launch::Launched));
        {
            let bd = download(s, &base_d, nrows * R);
            let bs = download(s, &base_s, nrows * R);
            let err: f64 = bd.iter().zip(&bs).map(|(d, s)| f64::from((d - s).abs())).sum();
            let mag: f64 = bd.iter().map(|d| f64::from(d.abs())).sum();
            println!(
                "nrows {nrows}: mean |dense| {:.3}, mean sketch error {:.3}",
                mag / bd.len() as f64,
                err / bd.len() as f64
            );
        }
        for count in [1usize, 2] {
            for margin in [10f32, 40.0, f32::INFINITY] {
                // rows gr = 1, 1 + count (sessions of one batch share pt)
                let row_of = |c: usize| if nrows > 8 { 1 + 8 * c } else { 1 + c };
                let lat: Vec<f32> = (0..count * 1024).map(|_| rng.normal().tanh()).collect();
                let d_lat = upload(s, &lat);
                let mut ld = zeros::<f32>(s, count * R);
                let mut ls = zeros::<f32>(s, count * R);
                let mut lra = zeros::<f32>(s, count * R);
                let lats: Vec<_> =
                    (0..count).map(|c| d_lat.slice(c * 1024..c * 1024 + 256)).collect();
                let dense_base: Vec<_> =
                    (0..count).map(|c| base_d.slice(row_of(c) * R..(row_of(c) + 1) * R)).collect();
                let sketch_base: Vec<_> =
                    (0..count).map(|c| base_s.slice(row_of(c) * R..(row_of(c) + 1) * R)).collect();
                {
                    let mut out = chunks(ld.as_mut_slice(), R, count);
                    let mut acc: Vec<Option<DeviceSliceMut<'_, f32>>> =
                        (0..count).map(|_| None).collect();
                    let launch = k::dsp_lr_logits8_batch(
                        s,
                        d_pt.as_slice(),
                        d_ps.as_slice(),
                        d_cb.as_slice(),
                        &dense_base,
                        &lats,
                        &mut out,
                        &mut acc,
                        count as u32,
                        R as u32,
                    )
                    .unwrap();
                    assert_eq!(launch, Launch::Launched);
                }
                {
                    let mut out = chunks(ls.as_mut_slice(), R, count);
                    let mut acc: Vec<_> =
                        chunks(lra.as_mut_slice(), R, count).into_iter().map(Some).collect();
                    let launch = k::dsp_lr_logits8_batch(
                        s,
                        d_pt.as_slice(),
                        d_ps.as_slice(),
                        d_cb.as_slice(),
                        &sketch_base,
                        &lats,
                        &mut out,
                        &mut acc,
                        count as u32,
                        R as u32,
                    )
                    .unwrap();
                    assert_eq!(launch, Launch::Launched);
                }
                let dense = download(s, &ld, count * R);
                let sk = download(s, &ls, count * R);
                let mut ws = zeros::<f32>(s, dspark::COUPLED_WS);
                let mut wsm = zeros::<f32>(s, dspark::BLOCK_MAXIMA);
                let mut tok = zeros::<i32>(s, 16);
                let mut prev = indices(s, &[], 2, R as u32);
                let mut conf = zeros::<f32>(s, 16);
                for c in 0..count {
                    let gr = row_of(c);
                    let launch = k::dsp_argmax_index(
                        s,
                        ld.slice(c * R..(c + 1) * R),
                        R as u32,
                        ws.as_mut_slice(),
                        tok.as_mut_slice(),
                        0,
                        prev.slice_mut(0..1),
                        conf.as_mut_slice(),
                    )
                    .unwrap();
                    assert_eq!(launch, Launch::Launched);
                    for pass in 0..2u32 {
                        s.upload(&sk[c * R..(c + 1) * R], ls.slice_mut(c * R..(c + 1) * R))
                            .unwrap();
                        let launch = k::dsp_rescore_argmax_index(
                            s,
                            ls.slice_mut(c * R..(c + 1) * R),
                            R as u32,
                            q8(),
                            gr as u32,
                            d_qa.as_slice(),
                            d_qs.as_slice(),
                            lra.slice(c * R..(c + 1) * R),
                            d_ps.as_slice(),
                            d_cb.as_slice(),
                            margin,
                            wsm.as_mut_slice(),
                            ws.as_mut_slice(),
                            tok.as_mut_slice(),
                            1 + pass,
                            prev.slice_mut(1..2),
                            conf.as_mut_slice(),
                        )
                        .unwrap();
                        assert_eq!(launch, Launch::Launched);
                    }
                    s.synchronize().unwrap();
                    let t = download(s, &tok, 3);
                    let cf = download(s, &conf, 3);
                    let mut out = vec![0f32; R];
                    s.download(ls.slice(c * R..(c + 1) * R), &mut out).unwrap();
                    let sketch = &sk[c * R..(c + 1) * R];
                    let smax = sketch.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let (mut rescored, mut bad) = (0, 0);
                    for r in 0..R {
                        let sv = sketch[r];
                        let dv = dense[c * R + r];
                        let inside = sv >= smax - margin;
                        rescored += usize::from(inside);
                        if out[r].to_bits() != if inside { dv } else { sv }.to_bits() {
                            bad += 1;
                        }
                    }
                    println!(
                        "  nrows {nrows} count {count} row {gr} margin {margin}: {rescored} \
                         rescored, {bad} wrong, token {}/{}/{} conf {:.6}/{:.6}",
                        t[0], t[1], t[2], cf[0], cf[1]
                    );
                    let what = format!("nrows {nrows} count {count} row {gr} margin {margin}");
                    if bad != 0 {
                        failures.push(format!("{what}: rescored rows equal the dense logits"));
                    }
                    // random weights: the sketch error reaches ~30, so only
                    // wide margins must find the dense argmax
                    if margin >= 40.0 && t[1] != t[0] {
                        failures.push(format!("{what}: argmax matches the dense head"));
                    }
                    if t[1] != t[2] || cf[1].to_bits() != cf[2].to_bits() {
                        failures.push(format!("{what}: a second pass agrees"));
                    }
                    if margin.is_infinite() && cf[1].to_bits() != cf[0].to_bits() {
                        failures.push(format!("{what}: infinite margin reproduces the confidence"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
