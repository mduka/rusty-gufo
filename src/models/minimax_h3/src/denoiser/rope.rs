//! The rotary tables of the packed sequence: per row, 16 frequencies for
//! each of the temporal, height and width axes (`kDitRopeHalf` = 48 BF16
//! cosines and sines).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/denoiser.hip`
//! (`BuildRope`, `ToBf16`).
//!
//! Owner: WP4 (denoiser).

use super::Setup;
use super::weights::{TensorSpec, read_tensor_host, require_tensors};
use crate::dit::ROPE_HALF;
use crate::runtime::{DType, Result};
use crate::sampling::PackedLayout;

/// `kRopeFrequencies`: the inverse frequencies of each axis.
pub(super) const ROPE_FREQUENCIES: usize = 16;

/// Gufo's host `ToBf16`: round to nearest even by adding `0x7FFF` and the
/// kept LSB to the bits (wrapping, without NaN handling).
pub(super) fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// `BuildRope`'s tables: for row `r`, axis `a` (temporal, height, width) and
/// frequency `f`, entry `r · 48 + a · 16 + f` holds the BF16 cosine and sine
/// of `f32(position_a) · inverse[f]`, in f32 as Gufo computes them.
pub(super) fn rope_tables(
    layout: &PackedLayout,
    inverse: &[f32; ROPE_FREQUENCIES],
) -> (Vec<u16>, Vec<u16>) {
    let mut cosine = vec![0u16; layout.rows() * ROPE_HALF];
    let mut sine = vec![0u16; layout.rows() * ROPE_HALF];
    for (row, position) in layout.positions.iter().enumerate() {
        let axes = [position.temporal, position.height, position.width];
        for (axis, &coordinate) in axes.iter().enumerate() {
            for (frequency, &inverse) in inverse.iter().enumerate() {
                let index = row * ROPE_HALF + axis * ROPE_FREQUENCIES + frequency;
                let angle = coordinate as f32 * inverse;
                cosine[index] = to_bf16(angle.cos());
                sine[index] = to_bf16(angle.sin());
            }
        }
    }
    (cosine, sine)
}

impl Setup<'_> {
    /// `BuildRope`: reads `rope.inv_freq` (F32, 16) and builds the tables.
    pub(super) fn build_rope(&self, layout: &PackedLayout) -> Result<(Vec<u16>, Vec<u16>)> {
        let [descriptor] = require_tensors(
            self.inventory,
            [TensorSpec::new("rope.inv_freq", DType::Float32, &[ROPE_FREQUENCIES])],
        )?;
        let mut bytes = [0u8; ROPE_FREQUENCIES * 4];
        read_tensor_host(self.inventory, descriptor, &mut bytes)?;
        let mut inverse = [0.0f32; ROPE_FREQUENCIES];
        for (value, bytes) in inverse.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
        }
        Ok(rope_tables(layout, &inverse))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::Position3D;

    #[test]
    fn bf16_rounding_is_gufos() {
        // Ties go to the even mantissa; anything above a tie rounds up, with
        // the carry into the exponent.
        assert_eq!(to_bf16(1.0), 0x3F80);
        assert_eq!(to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
        assert_eq!(to_bf16(f32::from_bits(0x3FFF_FFFF)), 0x4000);
        assert_eq!(to_bf16(-0.0), 0x8000);
        // No NaN handling: the bits are rounded like any other.
        assert_eq!(to_bf16(f32::from_bits(0x7FFF_FFFF)), 0x8000);
    }

    #[test]
    fn rope_tables_lay_out_rows_axes_and_frequencies() {
        let layout = PackedLayout {
            positions: vec![
                Position3D { temporal: 0.0, height: 0.0, width: 0.0 },
                Position3D { temporal: 2.5, height: -1.0, width: 7.0 },
                // An f64 position is rounded to f32 before the product.
                Position3D { temporal: 1.0 + 1.0e-12, height: 3.0, width: 0.5 },
            ],
            ..PackedLayout::default()
        };
        let mut inverse = [0.0f32; ROPE_FREQUENCIES];
        for (frequency, value) in inverse.iter_mut().enumerate() {
            *value = 1.0 / 10000.0f32.powf(frequency as f32 / ROPE_FREQUENCIES as f32);
        }
        let (cosine, sine) = rope_tables(&layout, &inverse);
        assert_eq!((cosine.len(), sine.len()), (3 * ROPE_HALF, 3 * ROPE_HALF));
        assert!(cosine[..ROPE_HALF].iter().all(|&value| value == 0x3F80));
        assert!(sine[..ROPE_HALF].iter().all(|&value| value == 0));
        for (row, position) in layout.positions.iter().enumerate() {
            for (axis, coordinate) in
                [position.temporal, position.height, position.width].into_iter().enumerate()
            {
                for (frequency, &inverse) in inverse.iter().enumerate() {
                    let angle = coordinate as f32 * inverse;
                    let index = row * ROPE_HALF + axis * ROPE_FREQUENCIES + frequency;
                    assert_eq!(cosine[index], to_bf16(angle.cos()), "cos {row} {axis} {frequency}");
                    assert_eq!(sine[index], to_bf16(angle.sin()), "sin {row} {axis} {frequency}");
                }
            }
        }
        // Row 1, height axis, frequency 0: cos(-1) and sin(-1).
        assert_eq!(cosine[ROPE_HALF + ROPE_FREQUENCIES], to_bf16(0.540_302_3));
        assert_eq!(sine[ROPE_HALF + ROPE_FREQUENCIES], to_bf16(-0.841_470_96));
    }
}
