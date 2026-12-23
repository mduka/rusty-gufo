//! The kernels of the shared `qwen4exp` engine (Gufo #1628): Qwen3.8-Flash-Next
//! and Qwen4-35B-A3B run them at their own geometry. The launchers are
//! generated from `launch.toml`; the generated FFI calls are the crate's only
//! `unsafe`. The functions below size the buffers those launch contracts
//! describe, as the C++ host helpers of `kernels.hpp` and the quantized tier
//! do. Each model's per-launch operator table ([`Qwen4expOps`]) comes from
//! its own kernel crate.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

pub use generated::*;

mod chain;
mod ops;

pub use chain::{GdnChain, GdnChainApply};
pub use ops::{HcMixQ8Fused, HcMixQ8FusedMoe, Qwen4expOps};

/// Bytes of tiled Q8 activations of `batch` rows of `k` values: whole
/// 128-token macro tiles of 16-token, 32-value tiles of 576 bytes
/// (`Q8TiledBytes`).
pub const fn q8_tiled_bytes(batch: usize, k: usize) -> usize {
    batch.div_ceil(128) * 8 * (k / 32) * 576
}

/// Bytes of Q8_1 activations of the quantized tier: `n` rows padded to 512
/// values, 36 bytes per 32 (`qwen4exp_mmq_q8_1_bytes`).
pub const fn q8_1_bytes(n: usize, k: usize) -> usize {
    n * k.div_ceil(512) * 512 / 32 * 36
}

/// Partial sums per inject logit of the scalar mixer epilogue
/// (`HcInjectParts`).
pub const fn inject_parts(hidden: u32) -> u32 {
    hidden.div_ceil(256)
}

/// Partial sums per inject logit of the four-lane mixer epilogues
/// (`HcInjectPartsVec4`).
pub const fn inject_parts_vec4(hidden: u32) -> u32 {
    hidden.div_ceil(4).div_ceil(256)
}

/// `u32` words of `gated_delta_net_fused*`'s counters: three phase counters,
/// the exit and alpha/beta counters and the decays and betas of up to eight
/// rows of 64 value heads (`GdnFusedStateBytes() / 4`).
pub const GDN_FUSED_STATE_WORDS: usize = 5 + 8 * 2 * 64;

/// Most expert rows (`expert_ff`) the one-token gated-down launch serves
/// (`kMoeDownQ8Rows`), and the words of its zeroed group counters: 32 slots
/// of `MOE_DOWN_Q8_ROWS / 32` (`moe_down_q8_state_`, Gufo #1712).
pub const MOE_DOWN_Q8_ROWS: u32 = 1024;
pub const MOE_DOWN_Q8_STATE_WORDS: usize = 32 * (MOE_DOWN_Q8_ROWS as usize / 32);

/// Scratch of `mmq_moe_gated_down_vec`: the down input's Q8_1 rows, the
/// sorted IDs and each rank's slot.
pub const fn moe_gated_down_vec_scratch(n_used: usize, m: usize) -> usize {
    round_256(n_used * (m / 32) * 36 + 8 * n_used)
}

/// Floats `select_blocks` keeps after a pass's scores (`kSelectScoreExtraFloats`):
/// the matrix-core scorer's key magnitudes, for passes of more than eight
/// rows (Gufo #1928).
pub const SELECT_SCORE_EXTRA_FLOATS: usize = 128;

/// Complete blocks below which `select_blocks_deep` hands a row back
/// (`kSelectDeepMinBlocks`, Gufo #2250).
pub const SELECT_DEEP_MIN_BLOCKS: u32 = 16384;

/// Blocks `select_blocks_deep` keeps per row for its exact ranking, and the
/// key blocks it samples per launch (`kSelectDeepCandidates`,
/// `kSelectDeepSamples`).
pub const SELECT_DEEP_CANDIDATES: usize = 4096;
pub const SELECT_DEEP_SAMPLES: usize = 4096;

/// `u32` words of `select_blocks_deep`'s scratch for `n_tokens` rows
/// (`SelectDeepScratchBytes(n_tokens) / 4`): the 16-byte row states, each
/// row's candidates, the 128 key magnitudes, the sampled blocks, their F16
/// keys and each row's sample scores.
pub const fn select_deep_scratch_words(n_tokens: usize) -> usize {
    n_tokens * 4
        + n_tokens * SELECT_DEEP_CANDIDATES
        + 128
        + SELECT_DEEP_SAMPLES
        + SELECT_DEEP_SAMPLES * 128 / 2
        + n_tokens * SELECT_DEEP_SAMPLES
}

/// `u32` words of `router_fused`'s counters (`RouterFusedStateBytes() / 4`).
pub const ROUTER_FUSED_STATE_WORDS: usize = 2;

/// `u32` words of the sketched draft head's counters
/// (`qwen4exp_mmq_q4_K_sketch_counters()`, Gufo #2088): the one-row
/// launch's maximum and exit count, then one maximum per row of
/// `mmq_q4k_sketch_rows`, which takes at most `Q4K_SKETCH_ROWS` rows.
pub const Q4K_SKETCH_ROWS: u32 = 8;
pub const Q4K_SKETCH_COUNTERS: usize = 2 + Q4K_SKETCH_ROWS as usize;

/// `u32` words of `router_batch`'s counters (`RouterBatchStateBytes() / 4`,
/// Gufo #2018), and the most rows it routes (`kRouteRows`).
pub const ROUTER_BATCH_STATE_WORDS: usize = 3;
pub const ROUTE_ROWS: u32 = 64;

/// `i32` words of `router_batch`'s gate/up groups and of its down order for
/// `slots` (token, expert) slots (`route_groups_`, `route_order_`).
pub const fn route_groups_words(slots: usize) -> usize {
    2 + 2 * slots * 18
}
pub const fn route_order_words(slots: usize) -> usize {
    3 * slots + 1
}

/// Bytes of one layer's tables of `attention_batch` (64 rows of 16 bytes,
/// then eight sessions of 56), and the most rows and sessions they hold
/// (`kAttentionBatchRows`, `kAttentionBatchSessions`, Gufo #2018).
pub const ATTENTION_BATCH_TABLE_BYTES: usize = 64 * 16 + 8 * 56;
pub const ATTENTION_BATCH_ROWS: u32 = 64;

/// `u32` words of `indexer_decode_fused`'s counters
/// (`IndexerFusedStateBytes() / 4`).
pub const INDEXER_FUSED_STATE_WORDS: usize = 4;

/// Slots of a layer's chained update rows (`kGdnChainSlots`), and the most
/// rows a chain holds before a pass flushes it (`kGdnChainRows`); a pass of
/// up to eight rows writes after a full chain.
pub const GDN_CHAIN_SLOTS: u32 = 24;
pub const GDN_CHAIN_ROWS: u32 = 16;

/// Bytes of `gated_delta_net_fused_pending`'s rollback table
/// (`kGdnPendingTableWords` pointers).
pub const GDN_PENDING_TABLE_BYTES: usize = 8 * 31;

/// Most layers one `apply_gdn_chains` launch stores
/// (`GdnChainLayers::kMax`).
pub const GDN_CHAIN_LAYERS: u32 = 40;

/// Most routed slots `hc_mix_q8_fused_moe` sums (`kFusedMoeSlots`): 10, the
/// widest known geometry (8 and 10 routed experts per token, Gufo #1705).
pub const FUSED_MOE_SLOTS: u32 = 10;

/// Most checkpoints one prefill pass captures in place: the checkpoint slots
/// of `gated_delta_net*` and `dense_f16_ssm_gemm` (`kMaxPassCheckpoints`).
pub const MAX_PASS_CHECKPOINTS: usize = 4;

/// Compact routed rows of `slots` assignments with every expert's bucket
/// padded to 16 rows (`RoutedCompactRows`).
pub const fn routed_compact_rows(slots: usize, experts: usize) -> usize {
    slots + experts * 15
}

/// IDs in each of the two MTP candidate buffers
/// (`MtpCandidateWorkspaceSize`).
pub const fn mtp_candidate_workspace(vocab: u32) -> u32 {
    let tiles = vocab.div_ceil(1024);
    (if tiles > 2 { tiles } else { 2 }) * 64
}

/// Column-tile width for the tiled routed projections fitted to the expert
/// bucket sizes: the width among 16..=80 with the least padded work
/// (`qwen4exp_mmq_routed_tile_cols_for_counts`); 0 without experts.
pub fn routed_tile_cols_for_counts(counts: &[u32]) -> u32 {
    const PANEL: i64 = 16;
    if counts.is_empty() {
        return 0;
    }
    let mut best = (0u32, 0i64);
    for width in (16u32..=80).step_by(16) {
        let cost: i64 = counts
            .iter()
            .filter(|&&count| count != 0)
            // The C++ bucket count is unsigned 32-bit arithmetic.
            .map(|&count| {
                i64::from(count.wrapping_add(width - 1) / width) * (i64::from(width) + PANEL)
            })
            .sum();
        if best.0 == 0 || cost < best.1 {
            best = (width, cost);
        }
    }
    best.0
}

/// Rows of one WMMA output-head launch (`qwen4exp_mmq_q6_K_head_rows`,
/// `kQ6KHeadWmmaTokens`).
pub const Q6K_HEAD_ROWS: u32 = 32;

const fn round_256(bytes: usize) -> usize {
    bytes.div_ceil(256) * 256
}

/// Scratch of `mmq_moe_vec` and `mmq_moe_vec_pair`: the Q8_1 rows and the
/// down projection's route by expert (sorted ids, the slot of each rank and
/// the expert runs: 3 * n_tokens + 1 ints).
pub const fn moe_vec_scratch(n_tokens: usize, k: usize) -> usize {
    round_256(q8_1_bytes(n_tokens, k) + (3 * n_tokens + 1) * 4)
}

/// Scratch of `mmq_moe_gated_vec`: the Q8_1 rows and a bound on both
/// expert group layouts (over eight rows: two counters and two lists of
/// 72-byte groups, one entry per slot each).
pub const fn moe_gated_vec_scratch(n_tokens: usize, k: usize, n_used: usize) -> usize {
    let groups = 8 + 2 * n_tokens * n_used * 72 + n_tokens * n_used * (n_tokens + 1) * 4;
    round_256(q8_1_bytes(n_tokens, k) + groups)
}

/// Scratch of `mmq_moe_tiled` and `mmq_q4k_moe_pair_tiled`: two row maps,
/// the expert bounds and the gathered Q8_1 rows (144 bytes per 128 values)
/// with the widest column tile's padding.
pub const fn moe_tiled_scratch(
    n_tokens: usize,
    k: usize,
    n_experts: usize,
    n_used: usize,
) -> usize {
    let rows = n_tokens * n_used;
    round_256(rows * 4) * 2
        + round_256((n_experts + 1) * 4)
        + round_256(rows * (k.div_ceil(512) * 512) * 144 / 128 + 128 * 144)
}

/// The DFlash2 drafters' geometry (`rocm/dflash2_kernels.hpp`,
/// `dflash2.hpp`).
pub mod dflash2 {
    /// Head width, block rows and layers (`kHead`, `kBlock`,
    /// `Dflash2::kLayers`).
    pub const HEAD: usize = 128;
    pub const BLOCK: usize = 8;
    pub const LAYERS: usize = 5;
    /// Candidates per proposal, selector rank, target features and the
    /// shortlist rescored per draft row (`kTopK`, `kRank`, `kFeatures`,
    /// `kShortlist`).
    pub const TOP_K: usize = 16;
    pub const RANK: usize = 256;
    pub const FEATURES: usize = 5;
    pub const SHORTLIST: usize = 64;
    /// Most splits of the block attention, sequences of a batch and
    /// matrices of a K-quant GEMV (`kAttnSplits`, `kMaxSelect`,
    /// `kMaxGemvMats`).
    pub const ATTN_SPLITS: usize = 32;
    pub const MAX_SELECT: usize = 8;
    pub const MAX_GEMV_MATS: usize = 12;
    /// Head rows of a session's draft vocabulary table (`kTableRows`).
    pub const TABLE_ROWS: usize = 1024;
    /// Most proposals of a selected sequence (`SelectSeq::u`).
    pub const MAX_PROPOSALS: usize = 7;
    /// Most rows of a row-invariant Q4_K or Q6_K `d2_gemv_k` (context
    /// encoding; `kMaxGemvRows`), and of the GEMVs' int8 scratch; any other
    /// GEMV takes at most 64.
    pub const MAX_GEMV_ROWS: usize = 512;

    /// A drafter's widths (`d2::Shape`): the kernels are compiled for each
    /// of [`SHAPES`], and a launch takes its drafter's.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Shape {
        /// Hidden size: the target's.
        pub embd: usize,
        /// Query heads of [`HEAD`].
        pub heads: usize,
        /// KV heads of [`HEAD`].
        pub kv_heads: usize,
        /// FFN width.
        pub ff: usize,
    }

    impl Shape {
        pub const fn q(&self) -> usize {
            self.heads * HEAD
        }

        pub const fn kv(&self) -> usize {
            self.kv_heads * HEAD
        }

        /// Dynamic-convolution groups (16 channels each).
        pub const fn groups(&self) -> usize {
            self.embd / 16
        }

        /// Per-row dynamic-convolution coefficients: [side][tap][group].
        pub const fn conv_coef(&self) -> usize {
            2 * 2 * self.groups()
        }

        /// The fc input: [`FEATURES`] target features.
        pub const fn feat(&self) -> usize {
            FEATURES * self.embd
        }

        /// Floats of one session's split workspace for `nsplits` splits
        /// (`AttnWs` for all of them).
        pub const fn attn_ws_floats(&self, nsplits: usize) -> usize {
            self.heads * nsplits * BLOCK * (HEAD + 2)
        }

        /// Whether the kernels are compiled for this shape (`KnownShape`).
        pub fn known(&self) -> bool {
            SHAPES.contains(self)
        }
    }

    /// incoai's Qwen3.8 Flash-Next drafter (`kFlashNextShape`).
    pub const FLASH_NEXT_SHAPE: Shape = Shape { embd: 2560, heads: 32, kv_heads: 8, ff: 7680 };
    /// RadixArk's Qwen4-35B-A3B drafter (`kQwen4Shape`).
    pub const QWEN4_SHAPE: Shape = Shape { embd: 2048, heads: 16, kv_heads: 2, ff: 6144 };
    /// The shapes the kernels are compiled for (`kShapes`).
    pub const SHAPES: [Shape; 2] = [FLASH_NEXT_SHAPE, QWEN4_SHAPE];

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
            let (f, q) = (FLASH_NEXT_SHAPE, QWEN4_SHAPE);
            assert_eq!(
                (f.embd, f.q(), f.kv(), f.heads, f.kv_heads, f.ff),
                (2560, 4096, 1024, 32, 8, 7680)
            );
            assert_eq!((f.groups(), f.conv_coef(), f.feat()), (160, 640, 12800));
            assert_eq!(
                (q.embd, q.q(), q.kv(), q.heads, q.kv_heads, q.ff),
                (2048, 2048, 256, 16, 2, 6144)
            );
            assert_eq!((q.groups(), q.conv_coef(), q.feat()), (128, 512, 10240));
            assert!(f.known() && q.known());
            assert!(!Shape { ff: 7168, ..f }.known());
            // The kernels' tiling (the header's static_assert).
            for s in SHAPES {
                assert!(s.embd % 512 == 0 && s.ff % 256 == 0 && s.q() % 256 == 0);
                assert!(s.heads % 4 == 0 && (s.heads / 4) % s.kv_heads == 0);
            }
            assert_eq!((HEAD, BLOCK, TOP_K, RANK, FEATURES), (128, 8, 16, 256, 5));
            assert_eq!((SHORTLIST, ATTN_SPLITS, MAX_SELECT, MAX_GEMV_MATS), (64, 32, 8, 12));
            assert_eq!(top_k_workspace(56, 248_320), 56 * 7760);
            // AttnSplits: clamp((nkeys + 127) / 128, 2, kAttnSplits).
            assert_eq!([attn_splits(8), attn_splits(708), attn_splits(2055)], [2, 6, 17]);
            assert_eq!(attn_splits(100_000), ATTN_SPLITS);
            // dflash2.cpp's AttnWs(sh).
            assert_eq!(f.attn_ws_floats(ATTN_SPLITS), 32 * 32 * 8 * 130);
            assert_eq!(q.attn_ws_floats(ATTN_SPLITS), 16 * 32 * 8 * 130);
            // D.qa, qs, xs and xs16: kInjectRows (512) rows of up to feat().
            assert_eq!(quant_bytes(MAX_GEMV_ROWS, f.feat()), 512 * 12800);
            assert_eq!(quant_scales(MAX_GEMV_ROWS, f.feat()), 512 * 12800 / 32);
            assert_eq!(quant_sums16(MAX_GEMV_ROWS, f.feat()), 512 * 12800 / 16);
            assert_eq!(q2k_bytes(248_320, f.embd), 248_320 * 10 * 84);
            assert_eq!(q2k_bytes(248_320, q.embd), 248_320 * 8 * 84);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_the_cpp_helpers() {
        assert_eq!(q8_tiled_bytes(1, 2560), 8 * 80 * 576);
        assert_eq!(q8_tiled_bytes(129, 32), 16 * 576);
        assert_eq!(q8_1_bytes(8, 10240), 8 * 320 * 36);
        assert_eq!(q8_1_bytes(1, 640), 32 * 36);
        assert_eq!(inject_parts(2560), 10);
        assert_eq!(inject_parts_vec4(2560), 3);
        assert_eq!(inject_parts_vec4(10), 1);
        assert_eq!(routed_compact_rows(20480, 512), 20480 + 7680);
        assert_eq!(mtp_candidate_workspace(248_320), 243 * 64);
        assert_eq!(mtp_candidate_workspace(50), 128);
        // The launch contract's minimum for 12 rows of 10 experts.
        assert_eq!(moe_gated_vec_scratch(12, 2560, 10), 58_112);
        // Qwen4's decode down projection (eight slot rows of 512): the Q8_1
        // rows alone fill 4,608 bytes, and the route's pool takes them with
        // 100 bytes of slot maps and expert runs in one 256-byte-aligned
        // allocation.
        assert_eq!(moe_vec_scratch(8, 512), 4864);
        // Flash-Next's MTP verification down projection (8 rows of 10 slots
        // of 512): 80 Q8_1 rows and 241 route ints.
        assert_eq!(moe_vec_scratch(80, 512), 47_104);
        // SelectDeepScratchBytes(kSelectDeepRows), the C++ executor's prompt
        // allocation, and the launch contract's n_tokens * 8196 + 266368.
        assert_eq!(select_deep_scratch_words(1024) * 4, 34_636_288);
        assert_eq!(select_deep_scratch_words(3), 3 * 8196 + 266_368);
    }

    #[test]
    fn tile_width_minimises_padded_work() {
        assert_eq!(routed_tile_cols_for_counts(&[]), 0);
        // One row per expert: the narrowest tile.
        assert_eq!(routed_tile_cols_for_counts(&[1; 512]), 16);
        // 80-row buckets fit the widest tile exactly.
        assert_eq!(routed_tile_cols_for_counts(&[80, 0, 80]), 80);
        // 40 rows: 48 costs 64 per bucket, 16 costs 3 * 32 = 96.
        assert_eq!(routed_tile_cols_for_counts(&[40; 4]), 48);
    }
}
