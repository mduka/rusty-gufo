//! Inkling 2 Mini kernels (Gufo v0.39.0's `src/models/inkling2/hip`). The
//! launchers are generated from `launch.toml`; the generated FFI calls are
//! the crate's only `unsafe`. [`sizes`] holds the kernels' fixed geometry and
//! the sizes of the scratch buffers the launch contracts take.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

pub use generated::*;

/// The vision encoder's fixed geometry (`vision/vision_encoder.hip`,
/// `vision/vision_image.hpp`) as its `vision_*` launchers take it.
pub mod vision {
    /// Hidden width of the encoder's rows, its heads and their width.
    pub const EMBD: usize = 1024;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = 64;
    /// FFN width and encoder blocks.
    pub const FFN: usize = 4096;
    pub const LAYERS: usize = 23;
    /// Patch side, values per patch (`kPatchElems`) and the 2 x 2 merge.
    pub const PATCH: usize = 20;
    pub const PATCH_ELEMS: usize = PATCH * PATCH * 3;
    pub const MERGE: usize = 2;
    /// Values of a merged token (the projector's input width).
    pub const MERGED: usize = MERGE * MERGE * EMBD;
    /// Side of the learned position table (`kPosGrid`).
    pub const POS_GRID: usize = 32;
    /// Rows of the fused Q | K | V projection.
    pub const QKV: usize = 3 * EMBD;
    /// The f16 GEMMs' column tile (N is a multiple) and K step.
    pub const GEMM_TILE: usize = 128;
    pub const GEMM_K_STEP: usize = 32;
    /// Keys per V^T row are a multiple of this attention tile.
    pub const KEY_TILE: usize = 128;

    /// Rows of the RoPE table `vision_gemm_qkv` reads for `m` rows of a grid
    /// `grid_w` patches wide: its epilogue reads the table for every row of
    /// its 128-row tiles (`((m + 127) / 128 * 128 - 2) / grid_w + 2` rows)
    /// and for columns up to `grid_w`. Gufo's table holds only the rows the
    /// image has (`max(gw, gh) + 1`); the rows past them are read but unused.
    pub const fn rope_rows(m: usize, grid_w: usize) -> usize {
        let tiles = m.div_ceil(GEMM_TILE) * GEMM_TILE;
        let rows = (tiles - 2) / grid_w + 2;
        if rows > grid_w + 1 { rows } else { grid_w + 1 }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn rope_rows_cover_the_tile_rows() {
            // 2 x 2 patches (n_pos 5): the first tile reads rows to 127.
            assert_eq!(super::rope_rows(5, 2), 65);
            assert_eq!(super::rope_rows(130, 16), 17);
            // 64 x 64 patches: the tile rows past the last row reach 66.
            assert_eq!(super::rope_rows(4097, 64), 67);
        }
    }
}

/// The kernels' fixed geometry (`hip/fast.hpp`, `engine.cpp`) and the sizes
/// of the scratch buffers the launch contracts describe.
pub mod sizes {
    /// Hidden width, attention widths and the relative-bias rows.
    pub const EMBD: usize = 2304;
    pub const Q: usize = 3072;
    pub const KV: usize = 1024;
    pub const REL: usize = 384;
    /// Values of the attention projections of one row: q, gate, rel, k, v
    /// (`kSProj`); q at 0, gate at 3072, rel at 6144, k at 6528, v at 7552.
    pub const PROJ: usize = 8576;
    /// Channels of a visit's short-convolution history (`[6656][3]` floats):
    /// K at 0, V at 1024, attention output at 2048, experts at 4352.
    pub const CONV_CHANNELS: usize = 6656;
    pub const CONV_FLOATS: usize = 3 * CONV_CHANNELS;
    pub const CONV_OFF_ATTN: u32 = 2048;
    pub const CONV_OFF_FFN: u32 = 2048 + 2304;
    /// Visits of a token: slots of a session's `gufo_hip::SlotTable` and
    /// entries per row of the step's `gufo_hip::SlotBatch`.
    pub const VISITS: usize = 48;
    /// Bytes of a K or V cache row of a slot and of its history.
    pub const SLOT_ROW_BYTES: usize = KV * 2;
    pub const HISTORY_BYTES: usize = CONV_FLOATS * 4;
    /// Experts, experts per token and their FFN width.
    pub const EXPERTS: u32 = 128;
    pub const EXPERTS_USED: usize = 8;
    pub const FF: usize = 1152;
    /// Rows of one decode or verification step (`kMaxB`) and of one
    /// session's verification (`kVerifyRows`).
    pub const MAX_ROWS: usize = 64;
    pub const VERIFY_ROWS: usize = 64;
    /// Most positions the decode kernels take (`row_chunk` doubles a bucket
    /// past the position).
    pub const MAX_POSITION: u32 = 1 << 30;
    /// Splits of one row in the decode attention workspaces: `ws_tok` is at
    /// least `ATTN_SPLIT_FLOATS * nsplit`.
    pub const ATTN_SPLIT_FLOATS: usize = 96;
    /// Bytes of a QuantRows vector (K = 2304) and its scales.
    pub const QA_BYTES_2304: usize = 4608;
    pub const QS_FLOATS_2304: usize = 288;
    /// Bytes per vector of MoeQuantGrouped's output (K = 2304 and 1152).
    pub const MOE_QUANT_BYTES_2304: usize = 5760;
    pub const MOE_QUANT_BYTES_1152: usize = 2880;
    /// Rows of the controller down matrix and gain/forget values
    /// (`[64][4608]`, `[2304][64]`).
    pub const CTL_DOWN: usize = 64 * 4608;
    pub const CTL_GAIN: usize = 2304 * 64;

    /// `i32` words of an expert-group table of `pairs` pairs
    /// (`moe_route_group`).
    pub const fn group_words(pairs: usize) -> usize {
        pairs + 3 * 128 + 1
    }

    /// Items of a prefill expert routing of `p` pairs in `tile`-pair items.
    pub const fn route_items(p: usize, tile: usize) -> usize {
        p.div_ceil(tile) + 128
    }

    /// `i32` words of `moe_route`'s index arrays (`MoeRouteWords`).
    pub const fn route_words(p: usize, tile: usize) -> usize {
        386 + 3 * route_items(p, tile) + 2 * p
    }

    /// `i32` words of the work items `gemm_dense_items` writes for
    /// `gemm_dense` over `tokens` rows.
    pub const fn dense_item_words(tokens: usize, tile: usize) -> usize {
        1 + 3 * tokens.div_ceil(tile)
    }

    /// Floats of `ws_m` / `ws_l` of a decode attention launch (`ws_o` holds
    /// 128 times as many).
    pub const fn attn_ws_floats(rows: usize, ws_tok: usize, nsplit: usize) -> usize {
        (rows - 1) * ws_tok + ATTN_SPLIT_FLOATS * nsplit - 9
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn sizes_match_the_cpp_layouts() {
            assert_eq!((SLOT_ROW_BYTES, HISTORY_BYTES), (2048, 79_872));
            assert_eq!(group_words(8), 393);
            // Engine::Impl::moe_max_items covers the items of a full ubatch.
            assert!(route_items(4096 * 8, 32) <= 4096 * 8 / 32 + 128 + 8);
            assert_eq!(route_words(64, 32), 386 + 3 * 130 + 128);
            assert_eq!(dense_item_words(4096, 64), 1 + 3 * 64);
            // The engine's split workspace: 8 rows of 256 splits.
            assert!(attn_ws_floats(8, 256 * 96, 256) <= 8 * 256 * 8 * 12);
        }
    }
}

/// The DSpark drafter's fixed geometry (`hip/dspark.hpp`, `dspark.cpp`) and
/// the scratch sizes its `dsp_*` launchers take.
pub mod dspark {
    /// Hidden width, attention widths, heads and the FFN width (`kEmbd`,
    /// `kQ`, `kKV`, `kHead`, `kHeads`, `kKvHeads`, `kFf`).
    pub const EMBD: usize = 2304;
    pub const Q: usize = 3072;
    pub const KV: usize = 1024;
    pub const HEAD: usize = 128;
    pub const HEADS: usize = 24;
    pub const KV_HEADS: usize = 8;
    pub const FF: usize = 9216;
    /// Markov rank and the joint projection's inputs (`kRank`, `kJoint`).
    pub const RANK: usize = 256;
    pub const JOINT: usize = 2 * RANK + 2 * EMBD;
    /// Block rows, feature rows per token and context layers (`kBlock`,
    /// `kFeat`, `kLayers`).
    pub const BLOCK: usize = 8;
    pub const FEAT: usize = 4;
    pub const LAYERS: usize = 3;
    /// Most splits of the block attention (`kAttnSplits`).
    pub const ATTN_SPLITS: usize = 32;
    /// Floats of a Markov step's joint scratch: 768 joint rows, then the
    /// latent.
    pub const MARKOV_JOINT: usize = 4 * RANK;
    /// Floats of the argmax workspace (128 blocks of 3), of the coupled
    /// sampler's (`3 * 128 + 1`) and of RescoreArgmax's block maxima.
    pub const ARGMAX_WS: usize = 384;
    pub const COUPLED_WS: usize = 3 * 128 + 1;
    pub const BLOCK_MAXIMA: usize = 128;
    /// Bytes of a Q8_0 row of 2304 values.
    pub const Q8_ROW_BYTES: usize = EMBD / 32 * 34;
    /// Bytes per row of the proposal head's two-bit sketch.
    pub const SKETCH_ROW_BYTES: usize = EMBD / 32 * 9 + 4;

    /// Bytes of the two-bit sketch of an `m`-row head (`Sketch2Bytes`).
    pub const fn sketch2_bytes(m: usize) -> usize {
        m * (EMBD / 32) * 9 + m * 4
    }

    /// Splits of the block attention over `nkeys` keys (context rows + 8),
    /// as `ProposeBatch` chooses them.
    pub const fn attn_splits(nkeys: usize) -> usize {
        let n = nkeys.div_ceil(128);
        if n < 2 {
            2
        } else if n > ATTN_SPLITS {
            ATTN_SPLITS
        } else {
            n
        }
    }

    /// Floats of the block attention's split workspace for `nsplits` splits.
    pub const fn attn_ws_floats(nsplits: usize) -> usize {
        HEADS * nsplits * BLOCK * (HEAD + 2)
    }

    /// Bytes of the int8 activation tiles (`qa`) of `rows` rows of `k`
    /// values: 16-row tiles of k / 32 blocks.
    pub const fn quant_bytes(rows: usize, k: usize) -> usize {
        rows.div_ceil(16) * (k / 32) * 512
    }

    /// Floats of their scales (`qs`).
    pub const fn quant_scales(rows: usize, k: usize) -> usize {
        rows.div_ceil(16) * (k / 32) * 16
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn geometry_matches_the_cpp_header() {
            assert_eq!(
                (EMBD, Q, KV, HEAD, HEADS, KV_HEADS, FF),
                (2304, 3072, 1024, 128, 24, 8, 9216)
            );
            assert_eq!((RANK, JOINT, BLOCK, FEAT, LAYERS), (256, 5120, 8, 4, 3));
            assert_eq!((ATTN_SPLITS, MARKOV_JOINT, COUPLED_WS), (32, 1024, 385));
            assert_eq!((Q8_ROW_BYTES, SKETCH_ROW_BYTES), (2448, 652));
            assert_eq!(sketch2_bytes(65536), 65536 * 652);
            assert_eq!(sketch2_bytes(16), 16 * 72 * 9 + 64);
            // ProposeBatch: clamp((nkeys + 127) / 128, 2, kAttnSplits).
            assert_eq!(
                [attn_splits(8), attn_splits(300), attn_splits(1032), attn_splits(9000)],
                [2, 3, 9, 32]
            );
            // Drafter::Impl::wsa.
            assert_eq!(attn_ws_floats(ATTN_SPLITS), 24 * 32 * 8 * 130);
            // Drafter::Impl::qa and qs: 8 sessions of 8 rows of up to 9216.
            assert_eq!(quant_bytes(64, 9216), 8 * 8 * 9216);
            assert_eq!(quant_scales(64, 9216), 8 * 8 * (9216 / 32));
            assert_eq!(quant_bytes(8, 2304), 72 * 512);
        }
    }
}

/// The DFlash2 drafter's fixed geometry (`hip/dflash2.hpp`, `dflash2.cpp`)
/// and the scratch sizes its `d2_*` launchers take.
pub mod dflash2 {
    /// Hidden width, attention widths, heads and the FFN width (`kEmbd`,
    /// `kQ`, `kKV`, `kHead`, `kHeads`, `kKvHeads`, `kFf`).
    pub const EMBD: usize = 2304;
    pub const Q: usize = 4096;
    pub const KV: usize = 1024;
    pub const HEAD: usize = 128;
    pub const HEADS: usize = 32;
    pub const KV_HEADS: usize = 8;
    pub const FF: usize = 6912;
    /// Block rows and context layers (`kBlock`; `Drafter::layers`).
    pub const BLOCK: usize = 8;
    pub const LAYERS: usize = 5;
    /// Convolution groups of 16 channels and the coefficients of a row
    /// (`kGroups`, `kConvCoef`: [side][tap][group]).
    pub const GROUPS: usize = 144;
    pub const CONV_COEF: usize = 2 * 2 * GROUPS;
    /// Candidates per proposal, selector rank, the fc input width and the
    /// shortlist rescored per draft row (`kTopK`, `kRank`, `kFeat`,
    /// `kShortlist`).
    pub const TOP_K: usize = 16;
    pub const RANK: usize = 256;
    pub const FEAT: usize = 4 * EMBD;
    pub const SHORTLIST: usize = 64;
    /// Most splits of the block attention, sequences of a selection and
    /// matrices of a K-quant GEMV (`kAttnSplits`, `kMaxSelect`,
    /// `kMaxGemvMats`).
    pub const ATTN_SPLITS: usize = 32;
    pub const MAX_SELECT: usize = 8;
    pub const MAX_GEMV_MATS: usize = 12;
    /// Context rows a layer keeps (`Drafter::kD2Window`); the block attends
    /// to the `WINDOW - 1` positions before it.
    pub const WINDOW: usize = 2048;
    /// Most proposals of a selected sequence (`SelectSeq::u`).
    pub const MAX_PROPOSALS: usize = 7;
    /// Rows of the GEMVs' int8 scratch and their widest input (`D2::qa`).
    pub const GEMV_ROWS: usize = 64;
    pub const GEMV_K: usize = 9216;

    /// Floats of the top-k workspace of `rows` rows of `n` logits
    /// (`TopKWorkspace`).
    pub const fn top_k_workspace(rows: usize, n: usize) -> usize {
        rows * n.div_ceil(32)
    }

    /// Splits of the block attention over `nkeys` keys (`AttnSplits`).
    pub const fn attn_splits(nkeys: usize) -> usize {
        let n = nkeys.div_ceil(128);
        if n < 2 {
            2
        } else if n > ATTN_SPLITS {
            ATTN_SPLITS
        } else {
            n
        }
    }

    /// Floats of the block attention's split workspace for `nsplits` splits.
    pub const fn attn_ws_floats(nsplits: usize) -> usize {
        HEADS * nsplits * BLOCK * (HEAD + 2)
    }

    /// Bytes of the int8 activation tiles (`qa`) of `rows` rows of `k`
    /// values: 16-row tiles of k / 32 blocks.
    pub const fn quant_bytes(rows: usize, k: usize) -> usize {
        rows.div_ceil(16) * (k / 32) * 512
    }

    /// Floats of their scales and block sums (`qs`, `xs`).
    pub const fn quant_scales(rows: usize, k: usize) -> usize {
        rows.div_ceil(16) * (k / 32) * 16
    }

    /// Floats of their 16-value sums (`xs16`, Q2_K's).
    pub const fn quant_sums16(rows: usize, k: usize) -> usize {
        rows.div_ceil(16) * (k / 32) * 32
    }

    /// Bytes per 256 values of the K-quant GEMV's ggml types (10 Q2_K, 12
    /// Q4_K, 14 Q6_K).
    pub const fn k_block_bytes(ggml_type: u32) -> Option<usize> {
        match ggml_type {
            10 => Some(84),
            12 => Some(144),
            14 => Some(210),
            _ => None,
        }
    }

    /// Bytes of the Q2_K copy of `rows` head rows of `k` values
    /// (`Q8ToQ2K`).
    pub const fn q2k_bytes(rows: usize, k: usize) -> usize {
        rows * (k / 256) * 84
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn geometry_matches_the_cpp_header() {
            assert_eq!(
                (EMBD, Q, KV, HEAD, HEADS, KV_HEADS, FF),
                (2304, 4096, 1024, 128, 32, 8, 6912)
            );
            assert_eq!((BLOCK, GROUPS, CONV_COEF, TOP_K, RANK, FEAT), (8, 144, 576, 16, 256, 9216));
            assert_eq!((SHORTLIST, ATTN_SPLITS, MAX_SELECT, MAX_GEMV_MATS), (64, 32, 8, 12));
            assert_eq!(top_k_workspace(24, 200_058), 24 * 6252);
            assert_eq!(top_k_workspace(1, 32), 1);
            // AttnSplits: clamp((nkeys + 127) / 128, 2, kAttnSplits).
            assert_eq!([attn_splits(8), attn_splits(708), attn_splits(2055)], [2, 6, 17]);
            assert_eq!(attn_splits(100_000), ATTN_SPLITS);
            // D2::wsa.
            assert_eq!(attn_ws_floats(ATTN_SPLITS), 32 * 32 * 8 * 130);
            // D2::qa, qs, xs and xs16: 64 rows of up to 9216.
            assert_eq!(quant_bytes(GEMV_ROWS, GEMV_K), 64 * 9216);
            assert_eq!(quant_scales(GEMV_ROWS, GEMV_K), 64 * 9216 / 32);
            assert_eq!(quant_sums16(GEMV_ROWS, GEMV_K), 64 * 9216 / 16);
            assert_eq!(
                [k_block_bytes(10), k_block_bytes(12), k_block_bytes(14)],
                [Some(84), Some(144), Some(210)]
            );
            // launch.toml's 84 + 57 u + 3 u^2 for u = (type - 10) / 2.
            for ggml_type in [10u32, 12, 14] {
                let u = ((ggml_type - 10) / 2) as usize;
                assert_eq!(k_block_bytes(ggml_type), Some(84 + 57 * u + 3 * u * u));
            }
            assert_eq!(k_block_bytes(8), None);
            // D2::head2: the text rows rounded up to 16.
            assert_eq!(q2k_bytes(200_064, 2304), 200_064 * 9 * 84);
        }
    }
}
