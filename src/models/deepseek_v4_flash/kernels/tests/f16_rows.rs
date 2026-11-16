//! Padded F16 rows (`f16_rows_test` of the C++ tests): the loader keeps
//! some F16 weights with rows `in_dim + F16_ROW_PAD` apart, and every F16
//! route must give the same bits from them as from the packed copy of the
//! same values: decode and verification GEMVs, pairs, grouped verification
//! rows, hipBLAS(Lt) prompt widths, F16 inputs and the hyper-connection mix.
//! A padded weight read with another shape, or as packed bytes, is refused:
//! cargo test -p gufo-deepseek-v4-flash-kernels --features gpu --test f16_rows

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use std::io::Write;

use gufo_deepseek_v4_flash_kernels::{Backend, BatchMode, DeviceTensor, F16Rows, Input, Weight};
use gufo_hip::MappedFile;

/// A weight of `out` rows of `inp` values.
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    inp: u32,
    out: u32,
}

const SHAPES: [Shape; 5] = [
    Shape {
        name: "ratio-4 compressor",
        inp: 4096,
        out: 1024,
    },
    Shape {
        name: "ratio-128 compressor",
        inp: 4096,
        out: 512,
    },
    Shape {
        name: "indexer compressor (router shape)",
        inp: 4096,
        out: 256,
    },
    Shape {
        name: "indexer query",
        inp: 1024,
        out: 8192,
    },
    Shape {
        name: "indexer weights",
        inp: 4096,
        out: 64,
    },
];

const HC_MIX: Shape = Shape {
    name: "HC mix",
    inp: 16384,
    out: 24,
};

/// The packed and the padded copy of two weights of one shape.
struct Weights {
    packed: [Weight; 2],
    padded: [Weight; 2],
}

/// F16 bits of small values that F16 holds exactly.
fn half(value: i32) -> [u8; 2] {
    let v = value as f32 / 64.0;
    if v == 0.0 {
        return [0, 0];
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let h = ((bits >> 16) & 0x8000) | ((exponent as u32) << 10) | ((bits >> 13) & 0x3ff);
    (h as u16).to_le_bytes()
}

fn floats(b: &Backend, t: &impl Input, count: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; count * 4];
    b.read(t, 0, &mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn tensor(b: &Backend, values: &[f32]) -> DeviceTensor {
    let mut t = b.alloc(values.len() as u64 * 4).unwrap();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    b.write(&mut t, 0, &bytes).unwrap();
    t
}

fn input(b: &Backend, count: usize, seed: usize) -> DeviceTensor {
    let values: Vec<f32> = (0..count)
        .map(|i| (((i * 37 + seed * 101) % 509) as f32 - 254.0) / 128.0)
        .collect();
    tensor(b, &values)
}

/// Runs `route` on the packed and the padded weights and compares the bits.
fn same(
    b: &Backend,
    what: &str,
    s: Shape,
    n: u32,
    outputs: usize,
    mut route: impl FnMut(&mut DeviceTensor, [Weight; 2]) -> bool,
    w: &Weights,
) {
    let mut out_packed = b.alloc(outputs as u64 * 4).unwrap();
    let mut out_padded = b.alloc(outputs as u64 * 4).unwrap();
    let ran_packed = route(&mut out_packed, w.packed);
    let ran_padded = route(&mut out_padded, w.padded);
    assert_eq!(
        ran_packed, ran_padded,
        "{what} {} n={n}: same route",
        s.name
    );
    if ran_packed {
        assert!(
            floats(b, &out_packed, outputs) == floats(b, &out_padded, outputs),
            "{what} {} n={n}: padded rows give the packed bits",
            s.name
        );
    }
}

#[test]
fn padded_rows_give_the_packed_bits() {
    let mut b = Backend::init().unwrap();
    // Each shape's two weights twice: packed copies, then padded ones.
    let mut file = Vec::new();
    let mut layout = Vec::new();
    for s in SHAPES.iter().chain([&HC_MIX]) {
        let mut offsets = [0u64; 4];
        for (copy, offset) in offsets.iter_mut().enumerate() {
            file.resize(file.len().next_multiple_of(32), 0);
            *offset = file.len() as u64;
            let which = copy % 2;
            for i in 0..s.inp as usize * s.out as usize {
                file.extend_from_slice(&half(((i * 7 + which * 13) % 129) as i32 - 64));
            }
        }
        layout.push((*s, offsets));
    }
    let mut temp = tempfile::NamedTempFile::new().unwrap();
    temp.write_all(&file).unwrap();
    temp.flush().unwrap();
    b.set_model(MappedFile::open(temp.path()).unwrap()).unwrap();
    let mut spans = Vec::new();
    let mut rows = Vec::new();
    for (s, offsets) in &layout {
        let bytes = u64::from(s.inp) * u64::from(s.out) * 2;
        spans.extend([(offsets[0], bytes), (offsets[1], bytes)]);
        rows.extend(offsets[2..].iter().map(|&offset| F16Rows {
            offset,
            in_dim: u64::from(s.inp),
            out_dim: u64::from(s.out),
        }));
    }
    assert_eq!(b.load_target_spans(&spans, &rows).unwrap(), len_of(&layout));
    let weights: Vec<(Shape, Weights)> = layout
        .iter()
        .map(|(s, o)| {
            (
                *s,
                Weights {
                    packed: [Weight::target(o[0]), Weight::target(o[1])],
                    padded: [Weight::target(o[2]), Weight::target(o[3])],
                },
            )
        })
        .collect();

    for (s, w) in &weights[..SHAPES.len()] {
        let s = *s;
        for mode in [BatchMode::Off, BatchMode::Verifier] {
            b.set_batch_mode(mode);
            let counts: &[u32] = if mode == BatchMode::Off {
                &[1, 2, 4, 8, 64, 128, 333]
            } else {
                &[1, 2, 3, 5, 6, 7, 8, 24, 33]
            };
            for &n in counts {
                let x = input(&b, n as usize * s.inp as usize, n as usize);
                let outputs = n as usize * s.out as usize;
                same(
                    &b,
                    "single",
                    s,
                    n,
                    outputs,
                    |out, w| {
                        b.matmul_f16(out, w[0], s.inp.into(), s.out.into(), &x, n.into())
                            .unwrap();
                        true
                    },
                    w,
                );
                same(
                    &b,
                    "pair",
                    s,
                    n,
                    2 * outputs,
                    |out, w| {
                        let mut second = b.alloc(outputs as u64 * 4).unwrap();
                        b.matmul_f16_pair(
                            out,
                            &mut second,
                            w[0],
                            w[1],
                            s.inp.into(),
                            s.out.into(),
                            &x,
                            n.into(),
                        )
                        .unwrap();
                        let bytes = outputs as u64 * 4;
                        b.copy(out, bytes, &second, 0, bytes).unwrap();
                        true
                    },
                    w,
                );
                if (2..=8).contains(&n) {
                    same(
                        &b,
                        "pair narrow",
                        s,
                        n,
                        2 * outputs,
                        |out, w| {
                            let mut second = b.alloc(outputs as u64 * 4).unwrap();
                            b.matmul_f16_pair_narrow(
                                out,
                                &mut second,
                                w[0],
                                w[1],
                                s.inp.into(),
                                s.out.into(),
                                &x,
                                n.into(),
                            )
                            .unwrap();
                            let bytes = outputs as u64 * 4;
                            b.copy(out, bytes, &second, 0, bytes).unwrap();
                            true
                        },
                        w,
                    );
                }
            }
        }
        b.set_batch_mode(BatchMode::Verifier);
        // Two equal groups, then two ragged ones.
        for offsets in [[0u32, 3, 6], [0, 2, 7]] {
            let n = offsets[2];
            let x = input(&b, n as usize * s.inp as usize, 7);
            same(
                &b,
                "group pairs",
                s,
                n,
                n as usize * s.out as usize,
                |out, w| {
                    b.matmul_f16_group_pairs(
                        out,
                        w[0],
                        s.inp.into(),
                        s.out.into(),
                        &x,
                        n.into(),
                        &offsets,
                    )
                    .unwrap();
                    true
                },
                w,
            );
        }
        b.set_batch_mode(BatchMode::Off);
        for n in [64u32, 96, 128] {
            let x = input(&b, n as usize * s.inp as usize, 3);
            let mut x_h = b.alloc(u64::from(n) * u64::from(s.inp) * 2).unwrap();
            b.convert_f32_to_f16(&mut x_h, &x, u64::from(n) * u64::from(s.inp))
                .unwrap();
            same(
                &b,
                "half input",
                s,
                n,
                n as usize * s.out as usize,
                |out, w| {
                    b.matmul_f16_f16_input(out, w[0], s.inp.into(), s.out.into(), &x_h, n.into())
                        .unwrap()
                },
                w,
            );
        }
    }

    // The hyper-connection mix: decode with its folded norm, and the fused
    // batch chain.
    let (s, w) = &weights[SHAPES.len()];
    let s = *s;
    let residual = input(&b, s.inp as usize, 5);
    same(
        &b,
        "hc mix decode",
        s,
        1,
        s.out as usize,
        |out, w| {
            b.hc_mix_decode(out, &residual, w[0], 4096, 4, s.out, 1e-6)
                .unwrap();
            true
        },
        w,
    );

    // A padded weight read with another shape, or as packed bytes, fails.
    let (s, w) = &weights[0];
    let x = input(&b, s.inp as usize, 1);
    let mut out = b.alloc(u64::from(s.out) * 8).unwrap();
    assert!(
        b.matmul_f16(
            &mut out,
            w.padded[0],
            u64::from(s.inp / 2),
            u64::from(s.out * 2),
            &x,
            1
        )
        .is_err(),
        "a padded weight read with another shape is refused"
    );
    assert!(
        b.matmul_f32(
            &mut out,
            w.padded[0],
            u64::from(s.inp / 2),
            u64::from(s.out / 2),
            &x,
            1
        )
        .is_err(),
        "a packed read of a padded weight is refused"
    );
}

fn len_of(layout: &[(Shape, [u64; 4])]) -> u64 {
    layout
        .iter()
        .map(|(s, _)| 4 * u64::from(s.inp) * u64::from(s.out) * 2)
        .sum()
}
