//! The DiT block's host rules (`dit.hip`'s anonymous namespace): the row
//! limits, the BF16 rocBLAS solution pins, the shared workspace layout, the
//! aliases a block places in it, the dispatch count and the non-finite
//! report. Pure host logic, tested without a device.

use super::{ATTENTION_HEADS, ATTENTION_WIDTH, FEED_FORWARD_SIZE, HIDDEN_SIZE, MODULATION_SLOTS};

/// `kMaximumAttentionRows`.
pub const MAXIMUM_ATTENTION_ROWS: usize = 131_072;
/// `kMaximumScalarAttentionRows`: the scalar kernel keeps a row's scores in
/// 64 KiB of LDS.
pub const MAXIMUM_SCALAR_ATTENTION_ROWS: usize = 16_384;
/// `kShortAttentionRows`: above it the WMMA kernel takes two dispatches and
/// the grouped QKV kernel writes head-major for the scalar kernel too.
pub const SHORT_ATTENTION_ROWS: usize = 4_096;
/// From this many rows the block runs Gufo's native projections (packed
/// weights, fused QKV and FFN kernels) instead of rocBLAS.
pub const NATIVE_PROJECTION_ROWS: usize = 32_768;
/// `kGfx1151RocblasBf16Solution`: pinned by Gufo's byte-repeat validation on
/// gfx1151 with ROCm 7.2.3.
pub const GFX1151_ROCBLAS_BF16_SOLUTION: i32 = -1_162_085_109;
/// Entries of the BF16 SiLU table of the native FFN (one per bit pattern).
pub const SILU_LOOKUP_ENTRIES: usize = 1 << 16;
/// Alignment of the shared workspace's regions.
const REGION_ALIGNMENT: u128 = 256;

/// `PinnedBf16Solution`: the rocBLAS solution index of the BF16 GEMM of
/// `batch` input rows, `rows` output features and `columns` input features.
pub fn pinned_bf16_solution(batch: usize, rows: usize, columns: usize) -> i32 {
    if batch == 1872 {
        match (rows, columns) {
            (21_504, 5376) => return -1_162_085_131,
            (5376, 7168) => return -1_162_085_139,
            (28_672, 5376) => return -1_162_085_137,
            (5376, 14_336) => return -1_162_085_127,
            _ => {}
        }
    }
    GFX1151_ROCBLAS_BF16_SOLUTION
}

/// Whether a block of `rows` rows runs the native projections.
pub fn native_projections(rows: usize) -> bool {
    rows >= NATIVE_PROJECTION_ROWS
}

/// `WorkspaceRegion`: a byte range of the shared workspace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Region {
    pub offset: usize,
    pub bytes: usize,
}

impl Region {
    pub fn end(&self) -> usize {
        self.offset + self.bytes
    }
}

/// `SharedWorkspaceLayout`: the regions blocks sharing a workspace alias,
/// each 256-byte aligned, in Gufo's order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedWorkspaceLayout {
    pub row_map: Region,
    pub qkv_fc1: Region,
    pub activated: Region,
    pub query_modulation_mlp: Region,
    pub key_modulation_attention: Region,
    pub normalization: Region,
    pub bytes: usize,
}

impl SharedWorkspaceLayout {
    /// `MakeSharedWorkspaceLayout`: `None` when the size overflows.
    pub fn new(rows: usize) -> Option<Self> {
        let mut total: u128 = 0;
        let mut add = |bytes: u128| -> Option<Region> {
            total = (total + REGION_ALIGNMENT - 1) & !(REGION_ALIGNMENT - 1);
            let offset = total;
            total += bytes;
            Some(Region {
                offset: usize::try_from(offset).ok()?,
                bytes: usize::try_from(bytes).ok()?,
            })
        };
        let row_count = rows as u128;
        let attention = row_count * ATTENTION_WIDTH as u128;
        let activated = row_count * FEED_FORWARD_SIZE as u128;
        let row_map = add(row_count * 4)?;
        let qkv_fc1 = add(if rows >= NATIVE_PROJECTION_ROWS {
            attention + row_count * HIDDEN_SIZE as u128
        } else {
            (attention * 3).max(activated * 2)
        } * 2)?;
        let activated = add(activated * 2)?;
        let query_modulation_mlp = add(attention * 2)?;
        let key_modulation_attention = add(attention * 2)?;
        let normalization = add(row_count * 4)?;
        let bytes = usize::try_from(total).ok()?;
        Some(Self {
            row_map,
            qkv_fc1,
            activated,
            query_modulation_mlp,
            key_modulation_attention,
            normalization,
            bytes,
        })
    }
}

/// The element counts of one block's tensors (`DitBlockSession::Create`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockGeometry {
    pub rows: usize,
    pub native: bool,
    pub hidden: usize,
    pub attention: usize,
    pub qkv: usize,
    /// V: row-major for rocBLAS blocks, `[heads][128][roundUp(rows, 32)]`
    /// for native ones.
    pub value: usize,
    pub fc1: usize,
    pub activated: usize,
    pub modulation: usize,
    pub rope: usize,
    /// The WMMA kernel's packed values behind the first attention plane of
    /// the QKV region (`[heads][128][roundUp(rows, 32)]`).
    pub packed_values: usize,
}

impl BlockGeometry {
    pub fn new(rows: usize, modulation_rows: usize) -> Self {
        let native = native_projections(rows);
        let hidden = rows * HIDDEN_SIZE;
        let attention = rows * ATTENTION_WIDTH;
        let padded = rows.div_ceil(32) * 32 * ATTENTION_WIDTH;
        Self {
            rows,
            native,
            hidden,
            attention,
            qkv: if native { attention + hidden } else { attention * 3 },
            value: if native { padded } else { attention },
            fc1: if native { hidden } else { rows * FEED_FORWARD_SIZE * 2 },
            activated: rows * FEED_FORWARD_SIZE,
            modulation: modulation_rows * MODULATION_SLOTS * HIDDEN_SIZE,
            rope: rows * super::ROPE_HALF,
            packed_values: padded,
        }
    }

    /// The BF16 elements the block's aliases need in each region, as
    /// `alias_region` checks them: QKV/FC1, activated, query/MLP modulation
    /// and key/attention modulation.
    pub fn region_elements(&self) -> [usize; 4] {
        let qkv_fc1 = self
            .qkv
            .max(self.attention + self.hidden)
            .max(self.fc1)
            .max(if self.native { self.hidden } else { self.attention + self.packed_values });
        [
            qkv_fc1,
            (self.hidden + self.value).max(self.activated),
            self.attention.max(self.hidden),
            self.attention.max(self.hidden),
        ]
    }

    /// Whether `layout` holds every alias of the block (`alias_region`). The
    /// WMMA kernel's packed values are required whole by its launcher, where
    /// Gufo passes the pointer and the kernel leaves it untouched up to 4096
    /// rows; that needs at least 11 rows.
    pub fn fits(&self, layout: &SharedWorkspaceLayout) -> bool {
        let [qkv_fc1, activated, query, key] = self.region_elements();
        qkv_fc1 * 2 <= layout.qkv_fc1.bytes
            && activated * 2 <= layout.activated.bytes
            && query * 2 <= layout.query_modulation_mlp.bytes
            && key * 2 <= layout.key_modulation_attention.bytes
            && self.rows * 4 <= layout.normalization.bytes
            && self.rows * 4 <= layout.row_map.bytes
    }
}

/// `DitBlockTelemetry::dispatches` of one block.
pub fn dispatches(rows: usize, row_parallel: bool, native: bool, input_rms_prepared: bool) -> u64 {
    let attention: u64 = if row_parallel && rows > SHORT_ATTENTION_ROWS { 2 } else { 1 };
    let mut count =
        if input_rms_prepared { 10 } else { 11 } + attention - if native { 3 } else { 0 };
    if native && !rows.is_multiple_of(128) {
        // Attention output, FFN up/down tail tiles.
        count += 3;
    }
    count
}

/// `DitBlockTelemetry::attention_backend`.
pub fn attention_backend(row_parallel: bool) -> &'static str {
    if row_parallel { "hip_bf16_wmma_flash" } else { "scalar" }
}

/// `FindFirstNonFinite`: `name[index]=value` of the first BF16 value that is
/// not finite, with the value as `std::to_string(float)` spells it, or an
/// empty string.
pub fn first_non_finite(name: &str, values: &[u16]) -> String {
    for (index, &bits) in values.iter().enumerate() {
        let value = f32::from_bits(u32::from(bits) << 16);
        if !value.is_finite() {
            let spelled = match (value.is_nan(), value.is_sign_negative()) {
                (true, false) => "nan",
                (true, true) => "-nan",
                (false, false) => "inf",
                (false, true) => "-inf",
            };
            return format!("{name}[{index}]={spelled}");
        }
    }
    String::new()
}

/// The packed dense layout of `dit_pack_dense` (`[columns / 16][rows][16]`):
/// the packed index of row-major element (`row`, `column`) of a matrix with
/// `rows` rows.
pub fn packed_dense_index(rows: usize, row: usize, column: usize) -> usize {
    (column / 16) * rows * 16 + row * 16 + column % 16
}

/// The packed fused up weight of `dit_pack_ffn_up_weights`: gate rows
/// (`0..14336`) packed as one `[5376 / 16][14336][16]` matrix, then the up
/// rows (`14336..28672`) the same way.
pub fn packed_ffn_up_index(row: usize, column: usize) -> usize {
    let half = FEED_FORWARD_SIZE * HIDDEN_SIZE;
    (row / FEED_FORWARD_SIZE) * half
        + packed_dense_index(FEED_FORWARD_SIZE, row % FEED_FORWARD_SIZE, column)
}

/// The heads of the block: `ATTENTION_HEADS` as the launchers take it.
pub const HEADS: u32 = ATTENTION_HEADS as u32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solutions_are_gufos_pins() {
        assert_eq!(pinned_bf16_solution(1872, 21_504, 5376), -1_162_085_131);
        assert_eq!(pinned_bf16_solution(1872, 5376, 7168), -1_162_085_139);
        assert_eq!(pinned_bf16_solution(1872, 28_672, 5376), -1_162_085_137);
        assert_eq!(pinned_bf16_solution(1872, 5376, 14_336), -1_162_085_127);
        for (batch, rows, columns) in [
            (528, 21_504, 5376),
            (7136, 5376, 7168),
            (1872, 5376, 5376),
            (1873, 28_672, 5376),
            (37_716, 5376, 14_336),
        ] {
            assert_eq!(pinned_bf16_solution(batch, rows, columns), -1_162_085_109);
        }
    }

    #[test]
    fn native_projections_start_at_32768_rows() {
        assert!(!native_projections(32_767));
        assert!(native_projections(32_768));
        assert!(native_projections(37_716));
        assert!(!native_projections(7136));
    }

    /// Gufo's layout, computed by hand: 256-byte aligned regions of
    /// row_map (u32), QKV/FC1 (max(3 attention, 2 activated) BF16 below
    /// 32,768 rows, attention + hidden from there), activated, two attention
    /// planes and the F32 normalization factors.
    #[test]
    fn the_shared_layout_is_gufos() {
        let align = |value: usize| value.next_multiple_of(256);
        for rows in [1usize, 5, 528, 1872, 7136, 32_767, 32_768, 37_716, 131_072] {
            let layout = SharedWorkspaceLayout::new(rows).unwrap();
            let attention = rows * 7168 * 2;
            let activated = rows * 14_336 * 2;
            let qkv_fc1 = if rows >= 32_768 {
                attention + rows * 5376 * 2
            } else {
                (attention * 3).max(activated * 2)
            };
            let mut offset = 0;
            let mut expected = Vec::new();
            for bytes in [rows * 4, qkv_fc1, activated, attention, attention, rows * 4] {
                offset = align(offset);
                expected.push(Region { offset, bytes });
                offset += bytes;
            }
            assert_eq!(
                [
                    layout.row_map,
                    layout.qkv_fc1,
                    layout.activated,
                    layout.query_modulation_mlp,
                    layout.key_modulation_attention,
                    layout.normalization
                ]
                .to_vec(),
                expected,
                "rows {rows}"
            );
            assert_eq!(layout.bytes, offset, "rows {rows}");
        }
        // 1,872 rows: 2 activated planes (2 x 53,673,984 bytes) beat 3
        // attention planes; regions start 256-byte aligned.
        let layout = SharedWorkspaceLayout::new(1872).unwrap();
        assert_eq!(layout.qkv_fc1, Region { offset: 7680, bytes: 107_347_968 });
        assert_eq!(layout.bytes, 7680 + 107_347_968 + 53_673_984 + 2 * 26_836_992 + 7488);
    }

    #[test]
    fn the_layout_refuses_overflow() {
        assert!(SharedWorkspaceLayout::new(usize::MAX).is_none());
    }

    #[test]
    fn block_aliases_fit_the_shared_layout() {
        for rows in [11usize, 31, 32, 33, 528, 1872, 4096, 4097, 7136, 32_768, 37_716, 131_072] {
            let layout = SharedWorkspaceLayout::new(rows).unwrap();
            let geometry = BlockGeometry::new(rows, 6);
            assert!(geometry.fits(&layout), "rows {rows}");
            // A smaller workspace does not hold the block.
            if let Some(smaller) = SharedWorkspaceLayout::new(rows - 1) {
                assert!(!geometry.fits(&smaller), "rows {rows}");
            }
        }
        // Below 11 rows the WMMA kernel's packed values (32 padded rows)
        // overrun the rocBLAS QKV region.
        let geometry = BlockGeometry::new(10, 6);
        assert!(!geometry.fits(&SharedWorkspaceLayout::new(10).unwrap()));
    }

    #[test]
    fn geometry_is_gufos() {
        let blas = BlockGeometry::new(1872, 6);
        assert!(!blas.native);
        assert_eq!(blas.hidden, 1872 * 5376);
        assert_eq!(blas.qkv, 3 * 1872 * 7168);
        assert_eq!(blas.value, 1872 * 7168);
        assert_eq!(blas.fc1, 2 * 1872 * 14_336);
        assert_eq!(blas.modulation, 6 * 6 * 5376);
        assert_eq!(blas.rope, 1872 * 48);
        let native = BlockGeometry::new(37_716, 49);
        assert!(native.native);
        assert_eq!(native.qkv, 37_716 * (7168 + 5376));
        assert_eq!(native.value, 37_728 * 7168);
        assert_eq!(native.fc1, 37_716 * 5376);
        assert_eq!(native.modulation, 49 * 6 * 5376);
    }

    #[test]
    fn dispatches_are_gufos() {
        // rocBLAS blocks: AdaLN, QKV GEMM, norm/RoPE, attention, output GEMM,
        // gate, AdaLN, FC1 GEMM, SwiGLU, FC2 GEMM, gate.
        assert_eq!(dispatches(1872, true, false, false), 12);
        assert_eq!(dispatches(1872, true, false, true), 11);
        assert_eq!(dispatches(7136, true, false, false), 13);
        assert_eq!(dispatches(7136, false, false, false), 12);
        // Native blocks: three fewer launches, three tail tiles unless the
        // rows are a multiple of 128.
        assert_eq!(dispatches(37_716, true, true, false), 13);
        assert_eq!(dispatches(37_716, true, true, true), 12);
        assert_eq!(dispatches(32_768, true, true, false), 10);
    }

    #[test]
    fn backends_are_gufos() {
        assert_eq!(attention_backend(true), "hip_bf16_wmma_flash");
        assert_eq!(attention_backend(false), "scalar");
    }

    #[test]
    fn non_finite_values_read_as_gufos() {
        let one = 0x3F80;
        assert_eq!(first_non_finite("block_output", &[one, one]), "");
        assert_eq!(first_non_finite("block_output", &[one, 0x7F80]), "block_output[1]=inf");
        assert_eq!(first_non_finite("x", &[0xFF80]), "x[0]=-inf");
        assert_eq!(first_non_finite("x", &[one, one, 0x7FC0, 0x7F80]), "x[2]=nan");
        assert_eq!(first_non_finite("x", &[0xFFC0]), "x[0]=-nan");
    }

    #[test]
    fn packed_layouts_are_gufos() {
        // [columns / 16][rows][16].
        assert_eq!(packed_dense_index(70, 0, 0), 0);
        assert_eq!(packed_dense_index(70, 0, 15), 15);
        assert_eq!(packed_dense_index(70, 1, 0), 16);
        assert_eq!(packed_dense_index(70, 0, 16), 70 * 16);
        assert_eq!(packed_dense_index(70, 69, 127), 7 * 70 * 16 + 69 * 16 + 15);
        // Every element lands once.
        let (rows, columns) = (5, 64);
        let mut seen = vec![false; rows * columns];
        for row in 0..rows {
            for column in 0..columns {
                let index = packed_dense_index(rows, row, column);
                assert!(!seen[index]);
                seen[index] = true;
            }
        }
        // The fused up weight: gate rows, then up rows, each packed whole.
        assert_eq!(packed_ffn_up_index(0, 0), 0);
        assert_eq!(packed_ffn_up_index(14_336, 0), 14_336 * 5376);
        assert_eq!(packed_ffn_up_index(14_337, 17), 14_336 * 5376 + 14_336 * 16 + 16 + 1);
    }
}
