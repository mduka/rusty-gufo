//! YaRN on the NEOX rotary: with the YaRN constants each pair's frequency
//! takes its ramp multiplier and cos/sin the attention factor, as a CPU
//! oracle computes them. Disabled constants keep the original instruction
//! sequence, which the Flash-Next forward fixtures check bit for bit.
//! Dynamic YaRN re-rotates cached keys from one factor to another
//! (`CheckRerotation` of `attention_ops_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next-kernels --features gpu --test rope_yarn

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{F16, IndexSpec, Stream};
use gufo_qwen38_flash_next_kernels as k;

const TOKENS: u32 = 5;
const HEADS: u32 = 3;
const D: u32 = 256;
const ROTARY: u32 = 64;
const THETA: f32 = 1e7;
const MAX_CONTEXT: u32 = 400_000;

/// A deterministic value in `[-scale, scale)`.
fn uniform(seed: &mut u32, scale: f32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ((*seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
}

/// The YaRN constants of factor 1.5625 over a 262144-token pretraining
/// context for this rotary dimension (`MakeYarnRope`).
struct Yarn {
    enabled: u32,
    low: f32,
    high: f32,
    inv_factor: f32,
    mscale: f32,
}

fn yarn(factor: f32) -> Yarn {
    let original = 262_144f64;
    let dim = |rotations: f64| {
        f64::from(ROTARY) * (original / (rotations * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * f64::from(THETA).ln())
    };
    Yarn {
        enabled: 1,
        low: dim(32.0).floor().max(0.0) as f32,
        high: dim(1.0).ceil().min(f64::from(ROTARY) - 1.0) as f32,
        inv_factor: 1.0 / factor,
        mscale: (0.1 * f64::from(factor).ln() + 1.0) as f32,
    }
}

fn rope(stream: &Stream, x: &[f32], start: u32, y: &Yarn) -> Vec<f32> {
    let mut buffer = stream.alloc::<f32>(x.len()).unwrap();
    stream.upload(x, buffer.as_mut_slice()).unwrap();
    let mut position = stream
        .alloc_indices_with(1, IndexSpec::below(MAX_CONTEXT - TOKENS + 1))
        .unwrap();
    stream.upload_indices(&[start], &mut position).unwrap();
    k::rope(
        stream,
        buffer.as_mut_slice(),
        TOKENS,
        HEADS,
        D,
        ROTARY,
        position.view(),
        THETA,
        None,
        y.enabled,
        y.low,
        y.high,
        y.inv_factor,
        y.mscale,
        MAX_CONTEXT,
    )
    .unwrap();
    let mut host = vec![0f32; x.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host
}

/// The rotation with the kernel's single-precision angle (a float
/// position times a float frequency) and double-precision sin and cos:
/// pair frequencies take the ramp multiplier, cos and sin the attention
/// factor.
fn oracle(x: &[f32], start: u32, y: &Yarn) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = ROTARY / 2;
    for t in 0..TOKENS {
        for h in 0..HEADS {
            let row = ((t * HEADS + h) * D) as usize;
            for i in 0..half {
                let mut freq = THETA.powf(-2.0 * i as f32 / ROTARY as f32);
                let mut scale = 1.0;
                if y.enabled != 0 {
                    let span = (y.high - y.low).max(0.001);
                    let ramp = ((i as f32 - y.low) / span).clamp(0.0, 1.0);
                    freq *= 1.0 - ramp * (1.0 - y.inv_factor);
                    scale = f64::from(y.mscale);
                }
                let angle = f64::from((start + t) as f32 * freq);
                let (s, c) = (angle.sin() * scale, angle.cos() * scale);
                let (a, b) = (
                    f64::from(x[row + i as usize]),
                    f64::from(x[row + (i + half) as usize]),
                );
                out[row + i as usize] = (a * c - b * s) as f32;
                out[row + (i + half) as usize] = (a * s + b * c) as f32;
            }
        }
    }
    out
}

#[test]
fn yarn_rotation_follows_the_oracle() {
    let stream = Stream::new().unwrap();
    let mut seed = 7;
    let x: Vec<f32> = (0..TOKENS * HEADS * D)
        .map(|_| uniform(&mut seed, 1.0))
        .collect();
    let off = Yarn {
        enabled: 0,
        low: 0.0,
        high: 0.0,
        inv_factor: 1.0,
        mscale: 1.0,
    };
    for start in [0u32, 1000, 20_000, 262_140, 300_000] {
        for (label, constants) in [("off", &off), ("1.5625", &yarn(1.5625)), ("3", &yarn(3.0))] {
            let got = rope(&stream, &x, start, constants);
            let want = oracle(&x, start, constants);
            // The device's powf and fast sincosf against the double oracle;
            // range reduction loses precision with the angle, the plain
            // rotation included, so far positions are only checked finite.
            for (index, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    g.is_finite() && (start > 20_000 || (g - w).abs() <= 1e-3),
                    "{label} start={start} index={index}: {g} vs {w}"
                );
            }
            // Dimensions past the rotary part pass through.
            for t in 0..TOKENS * HEADS {
                let row = (t * D) as usize;
                assert_eq!(
                    got[row + ROTARY as usize..row + D as usize],
                    x[row + ROTARY as usize..row + D as usize]
                );
            }
        }
        // A scaled rotation differs from the plain one.
        assert_ne!(
            rope(&stream, &x, start + 1, &yarn(1.5625)),
            rope(&stream, &x, start + 1, &off)
        );
    }
}

const KV_HEADS: u32 = 2;
const KV_WIDTH: u32 = KV_HEADS * D;

/// The constants of `factor`, disabled at 1.
fn yarn_or_off(factor: f32) -> Yarn {
    if factor == 1.0 {
        Yarn {
            enabled: 0,
            low: 0.0,
            high: 0.0,
            inv_factor: 1.0,
            mscale: 1.0,
        }
    } else {
        yarn(factor)
    }
}

/// `CheckRerotation`: keys written under `path[0]` and re-rotated through
/// every later factor must match keys written directly under the last one at
/// every position, past the native context too. The cache holds F16 keys, so
/// each re-rotation rounds once more than a direct write: a value may differ
/// by one F16 ulp of its pair's magnitude per hop. Dimensions past the
/// rotary ones keep their bits. From row `first` on, the last hop runs out of
/// place into a buffer of only those rows, as a cache copy does.
fn check_rerotation(stream: &Stream, path: &[f32], rows: u32, first: u32) {
    let count = (rows * KV_WIDTH) as usize;
    let mut seed = 0xC0FFEE;
    let values: Vec<f32> = (0..count).map(|_| uniform(&mut seed, 1.0)).collect();
    let mut source = stream.alloc::<f32>(count).unwrap();
    stream.upload(&values, source.as_mut_slice()).unwrap();
    let mut position = stream.alloc_indices_with(1, IndexSpec::below(1)).unwrap();
    stream.upload_indices(&[0], &mut position).unwrap();
    let mut work = stream.alloc::<f32>(count).unwrap();
    let mut write = |factor: f32| {
        let y = yarn_or_off(factor);
        stream.copy(source.as_slice(), work.as_mut_slice()).unwrap();
        k::rope(
            stream,
            work.as_mut_slice(),
            rows,
            KV_HEADS,
            D,
            ROTARY,
            position.view(),
            THETA,
            None,
            y.enabled,
            y.low,
            y.high,
            y.inv_factor,
            y.mscale,
            rows,
        )
        .unwrap();
        let mut cache = stream.alloc::<F16>(count).unwrap();
        k::store_kv(
            stream,
            work.as_slice(),
            cache.as_mut_slice(),
            rows,
            KV_WIDTH,
            position.view(),
            rows,
        )
        .unwrap();
        cache
    };
    let mut rotated = write(path[0]);
    let expected = write(path[path.len() - 1]);
    let rerotate = |keys: gufo_hip::DeviceSliceMut<'_, F16>, from: f32, to: f32| {
        let (a, b) = (yarn_or_off(from), yarn_or_off(to));
        k::rerotate_keys_in_place(
            stream,
            keys,
            0,
            rows,
            KV_HEADS,
            D,
            ROTARY,
            1,
            THETA,
            None,
            a.enabled,
            a.low,
            a.high,
            a.inv_factor,
            a.mscale,
            b.enabled,
            b.low,
            b.high,
            b.inv_factor,
            b.mscale,
        )
        .unwrap();
    };
    for hop in 1..path.len() - 1 {
        rerotate(rotated.as_mut_slice(), path[hop - 1], path[hop]);
    }
    let skipped = (first * KV_WIDTH) as usize;
    let mut last = stream.alloc::<F16>(count - skipped).unwrap();
    let (a, b) = (
        yarn_or_off(path[path.len() - 2]),
        yarn_or_off(path[path.len() - 1]),
    );
    k::rerotate_keys(
        stream,
        rotated.slice(skipped..count),
        last.as_mut_slice(),
        first,
        rows - first,
        KV_HEADS,
        D,
        ROTARY,
        1,
        THETA,
        None,
        a.enabled,
        a.low,
        a.high,
        a.inv_factor,
        a.mscale,
        b.enabled,
        b.low,
        b.high,
        b.inv_factor,
        b.mscale,
    )
    .unwrap();
    let mut got = vec![F16(0); count - skipped];
    stream.download(last.as_slice(), &mut got).unwrap();
    let mut want = vec![F16(0); count];
    stream.download(expected.as_slice(), &mut want).unwrap();
    let bound = (path.len() - 1) as f64;
    let mut worst = 0f64;
    for i in skipped..count {
        let dim = i % D as usize;
        let g = got[i - skipped];
        if dim >= ROTARY as usize {
            assert_eq!(g.0, want[i].0, "re-rotation changed a non-rotary dimension");
            continue;
        }
        let half = (ROTARY / 2) as usize;
        let lo = if dim < half { i } else { i - half };
        let magnitude = want[lo].to_f32().hypot(want[lo + half].to_f32());
        let exponent = magnitude.max(6.103_515_6e-5).log2().floor() as i32;
        let ulp = 2f32.powi((exponent - 10).max(-24));
        let error = f64::from((g.to_f32() - want[i].to_f32()).abs() / ulp);
        worst = worst.max(error);
        assert!(
            error <= bound,
            "re-rotated key differs from a direct write: position {} dim {dim}, {error} ulp",
            i / KV_WIDTH as usize
        );
    }
    println!(
        "dynamic YaRN re-rotation {} -> {} in {} hops over {rows} positions: within {worst} F16 ulp of each pair",
        path[0],
        path[path.len() - 1],
        path.len() - 1
    );
}

#[test]
fn rerotated_keys_match_keys_written_at_the_target_factor() {
    let stream = Stream::new().unwrap();
    check_rerotation(&stream, &[1.0, 2.0], 300_000, 0);
    check_rerotation(&stream, &[2.0, 4.0], 300_000, 0);
    check_rerotation(&stream, &[2.0, 1.0], 300_000, 0);
    check_rerotation(&stream, &[1.0, 2.0, 3.0, 3.875], 300_000, 0);
    check_rerotation(&stream, &[1.5625, 1.0], 300_000, 262_144);
    check_rerotation(&stream, &[1.0, 1.5625, 1.0, 1.5625], 300_000, 0);
}
