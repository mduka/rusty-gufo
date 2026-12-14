//! Host conversions of the upload (`device_model.cpp`, Gufo #1614): formats
//! the kernels do not decode, re-encoded as Q8_0 (`CopyAsQ8_0`), and small
//! 16-bit or Q5_K tensors widened to F32 (`UploadWidened`). The arithmetic
//! follows the C++ host code: `f32` operations in source order without
//! fused multiply-add, as the x86-64 build of `device_model.cpp` and
//! `ggml_dequant.cpp` runs them.

use gufo_formats::GgmlType;
use gufo_formats::dequant::{dequantize, f16_to_f32};
use gufo_hip::F16;

/// Values and bytes of a Q8_0 block.
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// The IQ4_NL code book (`kValuesIq4Nl`).
const IQ4_NL_VALUES: [i8; 16] =
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn half(bytes: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// Scale and minimum of sub-block `index` of a K-quant block
/// (`GetQ4ScaleMin`).
fn q4_scale_min(index: usize, packed: &[u8]) -> (u8, u8) {
    if index < 4 {
        (packed[index] & 0x3F, packed[index + 4] & 0x3F)
    } else {
        (
            (packed[index + 4] & 0x0F) | ((packed[index - 4] >> 6) << 4),
            (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
        )
    }
}

/// One Q5_K block (176 bytes: d, dmin, 12 scale bytes, 32 high-bit bytes,
/// 128 quant bytes; `Q5Value` of `DequantizeQ5_K`).
fn q5_k_block(block: &[u8], out: &mut [f32]) {
    let (d, dmin) = (half(block, 0), half(block, 2));
    let (scales, qh, qs) = (&block[4..16], &block[16..48], &block[48..176]);
    for (index, value) in out.iter_mut().enumerate().take(256) {
        let gg = index / 64;
        let wv = index % 64;
        let lane = wv % 32;
        let low_half = wv < 32;
        let qb = qs[gg * 32 + lane];
        let quant4 = if low_half { qb & 0x0F } else { qb >> 4 };
        let bit = 2 * gg + usize::from(!low_half);
        let quant = quant4 + if (qh[lane] >> bit) & 1 != 0 { 16 } else { 0 };
        let (sc, m) = q4_scale_min(2 * gg + usize::from(!low_half), scales);
        *value = d * f32::from(sc) * f32::from(quant) - dmin * f32::from(m);
    }
}

/// Dequantizes one row of `format` (Q5_K, Q6_K; `DequantizeQ5_K`,
/// `DequantizeQ6_K`) into `out`.
fn dequantize_row(format: GgmlType, row: &[u8], out: &mut [f32]) -> Option<()> {
    if format != GgmlType::Q5K {
        return dequantize(format, row, out);
    }
    let (elements, block_bytes) = format.block();
    if !out.len().is_multiple_of(elements) || row.len() < out.len() / elements * block_bytes {
        return None;
    }
    for (block, values) in row.chunks_exact(block_bytes).zip(out.chunks_exact_mut(elements)) {
        q5_k_block(block, values);
    }
    Some(())
}

/// `std::lround` of a float: half away from zero; NaN and values past the
/// `long` range give `LONG_MIN`, as the x86-64 conversion does.
fn lround(value: f32) -> i64 {
    if value.is_nan() || value.abs() >= 9_223_372_036_854_775_808.0 {
        i64::MIN
    } else {
        value.round() as i64
    }
}

/// One row of 32-value blocks as Q8_0: per block the largest magnitude over
/// 127 as the F16 scale, values times its reciprocal rounded to int8.
fn quantize_row(values: &[f32], out: &mut [u8]) {
    for (x, o) in
        values.as_chunks::<Q8_BLOCK>().0.iter().zip(out.as_chunks_mut::<Q8_BLOCK_BYTES>().0)
    {
        let mut amax = 0.0f32;
        for &v in x {
            // std::max(amax, std::fabs(v)).
            if amax < v.abs() {
                amax = v.abs();
            }
        }
        let scale = amax / 127.0;
        let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        o[..2].copy_from_slice(&F16::from_f32(scale).0.to_le_bytes());
        for (q, &v) in o[2..].iter_mut().zip(x) {
            // static_cast<std::int8_t>(std::lround(...)): the low byte.
            *q = lround(v * inverse) as i8 as u8;
        }
    }
}

/// One IQ4_NL row as Q8_0, exactly: both are 32-value blocks with one F16
/// scale, and the IQ4_NL code book is int8. A block's 16 bytes hold values
/// j (low nibble) and j + 16 (high nibble).
fn iq4_nl_row(row: &[u8], out: &mut [u8]) {
    for (q, o) in row.as_chunks::<18>().0.iter().zip(out.as_chunks_mut::<Q8_BLOCK_BYTES>().0) {
        o[..2].copy_from_slice(&q[..2]);
        for j in 0..16 {
            o[2 + j] = IQ4_NL_VALUES[usize::from(q[2 + j] & 0x0F)] as u8;
            o[2 + j + 16] = IQ4_NL_VALUES[usize::from(q[2 + j] >> 4)] as u8;
        }
    }
}

/// Whether [`to_q8_0`] re-encodes `format`.
pub fn reencodes(format: GgmlType) -> bool {
    matches!(format, GgmlType::Iq4Nl | GgmlType::Q6K | GgmlType::Q5K)
}

/// `rows` rows of `cols` values in `format` (IQ4_NL, Q6_K or Q5_K) as Q8_0
/// (`CopyAsQ8_0`): IQ4_NL exactly, Q6_K and Q5_K rounded once more. Rows are
/// independent; they are spread over the host's cores (load time, not a
/// numeric choice).
pub fn to_q8_0(
    format: GgmlType,
    encoded: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    if !reencodes(format) || !cols.is_multiple_of(format.block().0) {
        return Err(format!("no Q8_0 re-encoding of {} rows", format.name()));
    }
    let in_row = cols / format.block().0 * format.block().1;
    let out_row = cols / Q8_BLOCK * Q8_BLOCK_BYTES;
    if encoded.len() < rows * in_row {
        return Err("re-encoded tensor lies outside its file".into());
    }
    let mut host = vec![0u8; rows * out_row];
    if rows == 0 {
        return Ok(host);
    }
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 32);
    let chunk = rows.div_ceil(workers);
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for (index, out) in host.chunks_mut(chunk * out_row).enumerate() {
            let failed = &failed;
            scope.spawn(move || {
                let mut values = vec![0f32; cols];
                for (r, o) in out.chunks_exact_mut(out_row).enumerate() {
                    let row = index * chunk + r;
                    let input = &encoded[row * in_row..(row + 1) * in_row];
                    if format == GgmlType::Iq4Nl {
                        iq4_nl_row(input, o);
                    } else if dequantize_row(format, input, &mut values).is_some() {
                        quantize_row(&values, o);
                    } else {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
    });
    if failed.into_inner() {
        return Err(format!("cannot decode {} rows", format.name()));
    }
    Ok(host)
}

/// `count` values of a small tensor widened to F32 exactly (`UploadWidened`):
/// F16 and BF16 values, or Q5_K rows of `cols` values dequantized.
pub fn to_f32(
    format: GgmlType,
    encoded: &[u8],
    count: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    let mut host = vec![0f32; count];
    match format {
        GgmlType::F16 | GgmlType::Bf16 => {
            let bits = encoded.get(..count * 2).ok_or("widened tensor lies outside its file")?;
            for (value, b) in host.iter_mut().zip(bits.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*b);
                *value = if format == GgmlType::F16 {
                    f16_to_f32(bits)
                } else {
                    f32::from_bits(u32::from(bits) << 16)
                };
            }
        }
        GgmlType::Q5K => {
            let row_bytes = cols / 256 * 176;
            if cols == 0 || !count.is_multiple_of(cols) || !cols.is_multiple_of(256) {
                return Err("Q5_K rows must hold whole blocks".into());
            }
            for (r, out) in host.chunks_exact_mut(cols).enumerate() {
                let row = encoded
                    .get(r * row_bytes..(r + 1) * row_bytes)
                    .ok_or("widened tensor lies outside its file")?;
                dequantize_row(GgmlType::Q5K, row, out).ok_or("cannot decode Q5_K rows")?;
            }
        }
        other => return Err(format!("no F32 widening of {} tensors", other.name())),
    }
    Ok(host)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// IQ4_NL blocks become Q8_0 blocks of the same values: the scale is
    /// copied, each nibble becomes its code book entry.
    #[test]
    fn iq4_nl_reencodes_exactly() {
        let mut block = vec![0u8; 18];
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        block[2] = 0xF0;
        block[17] = 0x08;
        let q8 = to_q8_0(GgmlType::Iq4Nl, &block, 1, 32).unwrap();
        let mut expected = vec![0f32; 32];
        dequantize(GgmlType::Iq4Nl, &block, &mut expected).unwrap();
        let mut decoded = vec![0f32; 32];
        dequantize(GgmlType::Q8_0, &q8, &mut decoded).unwrap();
        assert_eq!(decoded, expected);
        assert_eq!(&q8[..2], &block[..2]);
    }

    /// Q6_K rows round once more: the block scale is the largest magnitude
    /// over 127, and every value rounds half away from zero.
    #[test]
    fn q6_k_requantizes_per_block() {
        // d = 1, scale 3 for the first 16 lanes: values 3 * (q - 32).
        let mut q6 = vec![0u8; 210];
        q6[0] = 1;
        q6[192] = 3;
        q6[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
        let mut values = vec![0f32; 256];
        dequantize(GgmlType::Q6K, &q6, &mut values).unwrap();
        let q8 = to_q8_0(GgmlType::Q6K, &q6, 1, 256).unwrap();
        assert_eq!(q8.len(), 8 * 34);
        let amax = values[..32].iter().fold(0f32, |a, v| a.max(v.abs()));
        let scale = amax / 127.0;
        assert_eq!(u16::from_le_bytes([q8[0], q8[1]]), F16::from_f32(scale).0);
        for (j, &v) in values[..32].iter().enumerate() {
            assert_eq!(q8[2 + j] as i8, (v * (1.0 / scale)).round() as i8, "value {j}");
        }
        // An all-zero block keeps a zero scale and zero codes.
        let zero = vec![0u8; 210];
        assert!(to_q8_0(GgmlType::Q6K, &zero, 1, 256).unwrap().iter().all(|&b| b == 0));
    }

    /// Q5_K values: d * sc * q - dmin * m with the high bit of each lane.
    #[test]
    fn q5_k_decodes_scales_minima_and_high_bits() {
        let mut q5 = vec![0u8; 176];
        q5[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q5[2..4].copy_from_slice(&0x3C00u16.to_le_bytes());
        q5[4] = 2; // sub-block 0 scale
        q5[8] = 1; // sub-block 0 minimum
        q5[16] = 0x01; // lane 0, bit 0: +16 in sub-block 0
        q5[48] = 0x07; // lane 0 low nibble 7
        let values = to_f32(GgmlType::Q5K, &q5, 256, 256).unwrap();
        assert_eq!(values[0], 2.0 * 23.0 - 1.0);
        // Sub-block 1 (high nibble 0, scale and minimum 0).
        assert_eq!(values[32], 0.0);
    }

    #[test]
    fn rounding_matches_lround() {
        assert_eq!(lround(2.5), 3);
        assert_eq!(lround(-2.5), -3);
        assert_eq!(lround(f32::NAN) as i8, 0);
        assert_eq!(lround(f32::INFINITY) as i8, 0);
    }

    #[test]
    fn half_formats_widen_exactly() {
        let bytes = [0x00u8, 0x3C, 0x80, 0xBF];
        assert_eq!(to_f32(GgmlType::F16, &bytes, 2, 2).unwrap(), [1.0, f16_to_f32(0xBF80)]);
        assert_eq!(
            to_f32(GgmlType::Bf16, &bytes, 2, 2).unwrap(),
            [f32::from_bits(0x3C00 << 16), -1.0]
        );
    }
}
