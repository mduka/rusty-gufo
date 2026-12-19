//! The lossless 12.25-bit copy of a BF16 projection (Gufo #2002,
//! `EncodeC12` and `C12Weights` in `rocm/kernels.hpp`), which decode rows
//! read instead of the BF16 rows (`SmallGemmC12`): the same products in the
//! same order from a quarter fewer bytes.
//!
//! Per row and 2048-weight chunk (or one 512-wide chunk): 2048 code bytes
//! (seven mantissa bits above the sign bit), 1024 bytes of 4-bit exponent
//! codes (byte 4g + i holds element 8g + i in the low nibble and 8g + i + 4
//! in the high one) and 64 block bytes. Element j of 32-wide block b has the
//! BF16 exponent h_b + code_j, h_b being the block byte. A block byte of 0
//! marks a block kept whole in the side table (32 values each), its index
//! in the block's first four code bytes.

/// Bytes per 32 weights (`kC12BlockBytes`).
pub const BLOCK_BYTES: usize = 49;
/// Block exponent bases the encoder keeps (`kC12MinBase`, `kC12MaxBase`).
pub const MIN_BASE: i32 = 89;
pub const MAX_BASE: i32 = 128;
/// Chunk width (`kC12ChunkK`) and the one narrow width (`kC12NarrowK`).
pub const CHUNK_K: usize = 2048;
pub const NARROW_K: usize = 512;

/// Bytes of the copy's rows for `rows` x `cols` weights.
pub const fn rows_bytes(rows: usize, cols: usize) -> usize {
    rows * cols / 32 * BLOCK_BYTES
}

/// Blocks the side table holds: 1 % of them and 16 more (`AddBf16C12`).
pub const fn side_capacity(rows: usize, cols: usize) -> usize {
    rows * cols / 32 / 100 + 16
}

/// Whether a BF16 projection keeps a copy: one matrix of whole 2048-wide
/// chunks and at least 1,024 rows (the PLE key and value; `Projection`).
pub const fn keeps_copy(rows: usize, cols: usize, experts: usize) -> bool {
    experts == 1 && cols.is_multiple_of(CHUNK_K) && rows >= 1024
}

/// The encoded copy: the rows, then the side table's values.
pub struct Encoded {
    pub rows: Vec<u8>,
    pub side: Vec<u16>,
}

/// One row's escaped blocks, as one encoding thread keeps them.
#[derive(Default)]
struct Local {
    side: Vec<u16>,
    /// Escape index bytes in the output, relative to the thread's rows.
    positions: Vec<usize>,
}

/// Encodes `rows` rows of `cols` little-endian BF16 values (`bf`) as
/// `EncodeC12` does with `values == bf` (a BF16 copy: escaped blocks keep
/// their BF16 values). `None` when more than [`side_capacity`] blocks need
/// the side table, or for a width it does not take.
pub fn encode_bf16(bf: &[u8], rows: usize, cols: usize) -> Option<Encoded> {
    if !(cols.is_multiple_of(CHUNK_K) || cols == NARROW_K) || bf.len() < rows * cols * 2 {
        return None;
    }
    let row_bytes = cols / 32 * BLOCK_BYTES;
    let chunk_k = cols.min(CHUNK_K);
    let value = |i: usize| u16::from_le_bytes([bf[2 * i], bf[2 * i + 1]]);
    let mut out = vec![0u8; rows * row_bytes];
    if rows == 0 {
        return Some(Encoded { rows: out, side: Vec::new() });
    }
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 32);
    let chunk = rows.div_ceil(workers);
    let mut local: Vec<Local> = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = out
            .chunks_mut(chunk * row_bytes)
            .enumerate()
            .map(|(w, part)| {
                scope.spawn(move || {
                    let mut l = Local::default();
                    for (i, row) in part.chunks_exact_mut(row_bytes).enumerate() {
                        let r = w * chunk + i;
                        for b0 in (0..cols).step_by(32) {
                            let k0 = b0 / chunk_k * chunk_k;
                            let inner = b0 - k0;
                            let c = k0 / 32 * BLOCK_BYTES;
                            let src = r * cols + b0;
                            let (mut emax, mut emin) = (0i32, 255i32);
                            for j in 0..32 {
                                let e = i32::from(value(src + j) >> 7 & 0xff);
                                emax = emax.max(e);
                                emin = emin.min(e);
                            }
                            let h = emax - 15;
                            if (MIN_BASE..=MAX_BASE).contains(&h) && emin >= h {
                                for j in 0..32 {
                                    let v = value(src + j);
                                    row[c + inner + j] = (((v & 0x7f) << 1) | (v >> 15)) as u8;
                                    let code = (i32::from(v >> 7 & 0xff) - h) as u8;
                                    row[c + chunk_k + (inner + j) / 8 * 4 + j % 4] |=
                                        code << (4 * ((j % 8) / 4));
                                }
                                row[c + chunk_k * 3 / 2 + inner / 32] = h as u8;
                            } else {
                                let index = (l.side.len() / 32) as u32;
                                l.side.extend((0..32).map(|j| value(src + j)));
                                row[c + inner..c + inner + 4].copy_from_slice(&index.to_le_bytes());
                                l.positions.push(i * row_bytes + c + inner);
                                row[c + chunk_k * 3 / 2 + inner / 32] = 0;
                            }
                        }
                    }
                    l
                })
            })
            .collect();
        local = handles.into_iter().map(|h| h.join().expect("C12 encoding thread")).collect();
    });
    // Each thread's table follows the earlier ones': its escape indices
    // move by the blocks before it, so the table is in row order.
    let capacity = side_capacity(rows, cols);
    let mut side = Vec::new();
    for (w, l) in local.into_iter().enumerate() {
        let base = (side.len() / 32) as u32;
        if side.len() / 32 + l.side.len() / 32 > capacity {
            return None;
        }
        let first = w * chunk * row_bytes;
        for pos in l.positions {
            let at = first + pos;
            let index = u32::from_le_bytes(out[at..at + 4].try_into().expect("four bytes")) + base;
            out[at..at + 4].copy_from_slice(&index.to_le_bytes());
        }
        side.extend_from_slice(&l.side);
    }
    Some(Encoded { rows: out, side })
}

/// The BF16 value of element `e` of row `r` of a copy (`cols` wide), as the
/// decode kernel reads it: a test oracle for [`encode_bf16`].
#[cfg(test)]
fn decode_bf16(copy: &Encoded, cols: usize, r: usize, e: usize) -> u16 {
    let row_bytes = cols / 32 * BLOCK_BYTES;
    let chunk_k = cols.min(CHUNK_K);
    let k0 = e / chunk_k * chunk_k;
    let i = e - k0;
    let c = &copy.rows[r * row_bytes + k0 / 32 * BLOCK_BYTES..];
    let h = c[chunk_k * 3 / 2 + i / 32];
    if h == 0 {
        let b = i / 32 * 32;
        let index = u32::from_le_bytes(c[b..b + 4].try_into().expect("four bytes")) as usize;
        return copy.side[index * 32 + i % 32];
    }
    let code = c[i];
    let nibble = c[chunk_k + i / 8 * 4 + i % 4] >> (4 * ((i % 8) / 4)) & 0xf;
    let exponent = u16::from(h) + u16::from(nibble);
    (u16::from(code & 1) << 15) | (exponent << 7) | u16::from(code >> 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// BF16 bits of sign, exponent and mantissa.
    fn bf(sign: u16, exponent: u16, mantissa: u16) -> u16 {
        sign << 15 | exponent << 7 | mantissa
    }

    #[test]
    fn every_value_decodes_to_its_bf16_bits() {
        let (rows, cols) = (3, 2 * CHUNK_K);
        // Exponents within 16 of each block's largest (kept), plus blocks
        // with a zero, a wide span and a base outside the kept range
        // (escaped).
        let values: Vec<u16> = (0..rows * cols)
            .map(|i| {
                let exponent = match i / 32 {
                    3 | 300 if i % 32 == 5 => 0,
                    4 => 100 + (i % 32) as u16,
                    5 => 150,
                    6 => 90,
                    // The kept extremes: bases 89 and 128.
                    7 => 104 - (i % 16) as u16,
                    8 => 143 - (i % 16) as u16,
                    _ => 120 - (i % 16) as u16,
                };
                bf((i % 3 == 0) as u16, exponent, (i * 37 % 128) as u16)
            })
            .collect();
        let copy = encode_bf16(&bytes(&values), rows, cols).expect("within the side capacity");
        assert_eq!(copy.rows.len(), rows_bytes(rows, cols));
        for r in 0..rows {
            for e in 0..cols {
                assert_eq!(decode_bf16(&copy, cols, r, e), values[r * cols + e], "{r} {e}");
            }
        }
        // Blocks 3 and 300 (a zero), 4 (32 exponents), 5 (base 135) and 6
        // (base 75) are escaped, in block order.
        assert_eq!(copy.side.len(), 5 * 32);
        assert_eq!(&copy.side[4 * 32..], &values[300 * 32..301 * 32]);
    }

    #[test]
    fn the_side_table_follows_row_order() {
        let (rows, cols) = (5, CHUNK_K);
        // One escaped block per row, at a different place in each.
        let values: Vec<u16> = (0..rows * cols)
            .map(|i| {
                let (r, b) = (i / cols, i % cols / 32);
                let exponent = if b == r * 3 { 0 } else { 110 };
                bf(0, exponent, (i % 128) as u16)
            })
            .collect();
        let copy = encode_bf16(&bytes(&values), rows, cols).expect("within the side capacity");
        let row_bytes = rows_bytes(1, cols);
        for r in 0..rows {
            let at = r * row_bytes + r * 3 * 32;
            let index = u32::from_le_bytes(copy.rows[at..at + 4].try_into().unwrap());
            assert_eq!(index as usize, r);
            assert_eq!(copy.rows[r * row_bytes + CHUNK_K * 3 / 2 + r * 3], 0);
            assert_eq!(&copy.side[r * 32..(r + 1) * 32], &values[r * cols + r * 96..][..32]);
        }
    }

    #[test]
    fn too_many_escaped_blocks_leave_no_copy() {
        let (rows, cols) = (1, CHUNK_K);
        // 64 blocks hold 16 + 0 escapes at most.
        let escaped = |n: usize| -> Vec<u16> {
            (0..rows * cols).map(|i| bf(0, if i / 32 < n { 0 } else { 110 }, 1)).collect()
        };
        assert_eq!(side_capacity(rows, cols), 16);
        assert!(encode_bf16(&bytes(&escaped(16)), rows, cols).is_some());
        assert!(encode_bf16(&bytes(&escaped(17)), rows, cols).is_none());
    }

    #[test]
    fn a_narrow_row_is_one_chunk() {
        let (rows, cols) = (2, NARROW_K);
        let values: Vec<u16> = (0..rows * cols).map(|i| bf(1, 118, (i % 128) as u16)).collect();
        let copy = encode_bf16(&bytes(&values), rows, cols).expect("kept");
        assert_eq!(copy.rows.len(), rows * 16 * BLOCK_BYTES);
        for e in 0..cols {
            assert_eq!(decode_bf16(&copy, cols, 1, e), values[cols + e]);
        }
        assert!(encode_bf16(&bytes(&values[..1024]), 1, 1024).is_none());
    }

    #[test]
    fn copies_are_kept_for_the_ple_projections() {
        // Qwen4's PLE key [8192 rows of 2048] and value [2048 of 2048]; the
        // indexer projections have 128 or 512 rows.
        assert!(keeps_copy(8192, 2048, 1));
        assert!(keeps_copy(2048, 2048, 1));
        assert!(!keeps_copy(512, 2048, 1));
        assert!(!keeps_copy(2048, 2560, 1));
        assert!(!keeps_copy(2048, 2048, 256));
        // 24.5 and 6.1 MiB of rows plus their side tables (Gufo: ~31 MiB).
        let total = |r: usize, c: usize| rows_bytes(r, c) + side_capacity(r, c) * 64;
        assert_eq!(total(8192, 2048) + total(2048, 2048), 32_534_016);
    }
}

/// The copy's GEMV against the BF16 rows' (`f16_projection_ops_test`'s
/// C12 cases): cargo test --profile gpu-test -p gufo-qwen4exp --features gpu c12
#[cfg(all(test, feature = "gpu"))]
mod gpu {
    #![allow(clippy::unwrap_used)]

    use gufo_formats::GgmlType;
    use gufo_hip::{Launch, QuantSlice, Stream};
    use gufo_qwen4exp_kernels as k;

    use super::*;

    fn next(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed
    }

    fn uniform(seed: &mut u32, scale: f32) -> f32 {
        ((next(seed) >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
    }

    #[test]
    fn decode_rows_of_the_copy_equal_the_bf16_rows() {
        let stream = Stream::new().unwrap();
        let mut seed = 2002;
        for (m, kk) in [(1030usize, 2048usize), (515, 8192)] {
            // Every 151st block holds a zero, which the copy keeps whole
            // (Gufo's C12Case escapes as often): under the side table's 1 %.
            let values: Vec<u16> = (0..m * kk)
                .map(|i| {
                    if i / 32 % 151 == 5 && i % 32 == 7 {
                        0
                    } else {
                        (uniform(&mut seed, 0.25).to_bits() >> 16) as u16
                    }
                })
                .collect();
            let bf: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let copy = encode_bf16(&bf, m, kk).unwrap();
            assert!(!copy.side.is_empty());
            let mut w = stream.alloc::<u8>(bf.len() + 4096).unwrap();
            stream.upload(&bf, w.slice_mut(0..bf.len())).unwrap();
            let mut rows = stream.alloc::<u8>(copy.rows.len()).unwrap();
            stream.upload(&copy.rows, rows.as_mut_slice()).unwrap();
            let side_bytes = side_capacity(m, kk) * 64;
            let side: Vec<u8> = copy.side.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut table = stream.alloc::<u8>(side_bytes).unwrap();
            stream.upload(&side, table.slice_mut(0..side.len())).unwrap();
            for n in 1..=8usize {
                let x: Vec<f32> = (0..n * kk).map(|_| uniform(&mut seed, 3.0)).collect();
                let mut input = stream.alloc::<f32>(n * kk).unwrap();
                stream.upload(&x, input.as_mut_slice()).unwrap();
                let mut want = stream.alloc::<f32>(n * m).unwrap();
                k::small_gemm(
                    &stream,
                    QuantSlice::new(w.slice(0..bf.len() + 4096), GgmlType::Bf16),
                    input.as_slice(),
                    want.as_mut_slice(),
                    n as u32,
                    m as u32,
                    kk as u32,
                )
                .unwrap();
                let mut got = stream.alloc::<f32>(n * m).unwrap();
                let launch = k::small_gemm_c12(
                    &stream,
                    rows.as_slice(),
                    table.as_slice(),
                    side_bytes,
                    true,
                    input.as_slice(),
                    got.as_mut_slice(),
                    n as u32,
                    m as u32,
                    kk as u32,
                )
                .unwrap();
                assert_eq!(launch, Launch::Launched);
                let (mut a, mut b) = (vec![0f32; n * m], vec![0f32; n * m]);
                stream.download_blocking(want.as_slice(), &mut a).unwrap();
                stream.download_blocking(got.as_slice(), &mut b).unwrap();
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a), bits(&b), "m {m} k {kk} rows {n}");
            }
        }
    }
}
