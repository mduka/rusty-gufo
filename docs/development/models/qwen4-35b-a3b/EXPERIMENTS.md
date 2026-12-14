# Qwen4 35B-A3B: experiments

Nothing has been measured on the Rust engine yet. The engine shares
Flash-Next's ([experiments](../qwen3.8-flash-next/EXPERIMENTS.md)); what
applies to Flash-Next's kernels and scheduling applies here at Qwen4's
widths.

Gufo's experiments on its C++ engine (December 8, 2026,
[Gufo's record](https://github.com/gufo-org/gufo/blob/v0.41.0/docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md)).
The retained changes are in this port; the rejected and untried variants
are Gufo's measurements, not repeated here. The rows of UD-Q8_K_XL's F16
projection routes (Gufo #1679, #1702) are left out with that model's code.

| Change | Outcome in Gufo |
| --- | --- |
| WMMA causal attention for 16 heads (packed sparse rows: 4 queries × 8 heads) | pp2048 +10%, +18% at d8192 |
| Fused attention, SSM+conv, HC down and HC mix prefill GEMMs at Qwen4 widths | pp +7% |
| Q5_K in the 128-row routed down kernel (layers 0–15 left MMQ) | pp +15%; KL to F32 0.0348 → 0.0289 |
| One-launch decode HC mixer at rank 256 | tg +3.6–4.6% |
| F16 SSM output-projection route, four row tiles per token tile | pp +0.6–0.9% |
| Wave64 W8A8 kernel for the 2048×4096 output projections | Rejected: within noise |
| Native Q6_K output head | tg +3%; 1.78 vs 2.31 ms per 1–4 rows (8 rows: 2.52 vs 2.37) |
| Q6_K head GEMV loop unrolled eight blocks | Rejected: MTP 75 → 71 tok/s |
| All 32 HC-up row tiles of a token tile in launch order (from a fork) | Retained: pp2048 3306 → 3335–3423 across runs |
| MTP draft vocabulary of 65,536 rows instead of 98,304 (from a fork) | Rejected: 74.3 against 75.4 tok/s, same acceptance |
| MTP cost table replaced with measured Qwen4 rows | Rejected: 1.9–2.5× cheaper than the shipped Flash-Next rows, but no C1 decision changes (the gate ends the chain first) and the one C>1 width it flips costs 1.7% per user at C4 |
| `Q8_0` file against the `UD-Q4_K_XL` default, same tokenizer | Rejected: indistinguishable over 58,707 positions (pooled −0.09%, Q8 better in 50% of them) |
| `UD-IQ4_XS` expert and token-embedding support (7 files, 61 lines) | Rejected: AR decode +15%, pp2048 −30% because no paired IQ4_XS WMMA kernel exists; resident 29.8 vs 33.8 GiB; MTP unmeasured because prompt lookup dominated both arms |
| Branch verification of prompt-lookup copies beside the MTP chain | Rejected: attention takes one position, so a branch needs per-row rope and parent visibility; measured ceiling about 5% on agent text, under 1% on prose |
| `RmsNormCachedKernel<8>` and `<32>` for the 2,048- and 8,192-wide norms | Rejected: every load, gamma included, is issued before the sum instead of the plain loop's two passes (3.75 ms of `RmsNormKernel` in a 2,048-token prefill). Three alternating pairs, unprofiled: pp1024 3339-3347 vs 3340-3343, pp2048 3681-3696 vs 3682-3695, pp4096 3625-3640 vs 3613-3631; depth-0 decode 59.78-59.96 vs 59.96-60.06. No row moves outside the spread, and 4,096 tokens trends 0.4% down, so the two dispatches are not worth keeping. |
| Unrolling the attention projection's epilogue token loop (`#pragma unroll 1`, rotary frequency hoisted) | Rejected: the 15,524-instruction instantiation compiles to 2,594 with the loop wrapped, but the wrapped loop cannot overlap its stores with the next tile's transpose: three alternating pairs give pp4096 3625-3640 vs 3590-3605 (−1.1%), pp2048 3679-3694 vs 3666-3676 (−0.3%), pp1024 3338-3341 vs 3322-3328 (−0.4%). Hoisting only the rotary frequency, keeping the unrolled loop, still costs 0.4% at 4,096 tokens, so a 15,524-instruction kernel is faster here than its 2,594-instruction rewrite. |
| Eight iterations of loads in flight for short Q8_0 rows (`mul_mat_vec_q8_ahead<8>` for the 64 x 2048 recurrent gates) | Rejected: the width is a multiple of 2,048, so the existing dispatch took five steps. Four alternating pairs: depth-0 decode 59.93-59.99 vs 59.94-59.98, depth 8,192 57.36-57.40 vs 57.33-57.37. The projection costs 0.08 ms per token, so no step count is visible. |
| One K block per LDS stage for the wide SSM input projection (`kSsmConv`, `BK = 1`) | Not tried: `DenseF16GEMMKernel`'s fused convolution asserts `BM == 256 && BK == 2`, because it convolves the QKV rows inside the epilogue. Only the attention projection, which has no convolution, uses one block per stage. |
| Removing the `mul_mat_q<Q8_0, 32>` register spills (256 VGPRs, 24-58 spilled, 112-236 B scratch per lane) | Not tried: those instantiations live in the shared `mmq` template that the 9-48-token matrix route and every non-Qwen4 model still use; `Q8_0` routed experts no longer reach them after taking the paired F16 tile. Reshaping `mmq_y` needs its own qualification. |
| Fused F16 down projection for the prefill hyper-connections (`HcDownHalfGemm` reading the combine's F16 norm) with the combine skipping its tiled int8 norm | Rejected: the combine wrote both an F16 and a tiled int8 copy of the 2,048 x 8,192 norm (18.9 MB per combine, scattered four bytes at a time into tiles shared by 16 blocks), and the down projection read the int8 copy at 26.4 TOP/s. Taking the F16 rows instead costs 18% of the prefill: pp1024 3339 -> 2998, pp2048 3692 -> 3019, pp4096 3645 -> 2943 tok/s, and `--validate-prefill 1024` rmse rises 1.08 -> 1.24. The int8 tile is the cheaper operand for this shape. |
| Sparse attention union words halved (`kListCapacity` 4 x 512 -> 2 x 512), taking the kernel from 35,120 to 31,024 B of LDS | Rejected: the 4 KB bring the kernel under 32 KB, but selections past 1,024 words then take the non-compact walk that recomputes every word from the rows' masks: pp2048 at depth 8,192 3554-3571 -> 3541-3547 tok/s, at depth 32,768 3348-3357 -> 3307-3316. Greedy output is unchanged, so the walk is exact and simply slower than the LDS it replaced. |
| Z rows of the wide SSM projection taking the plain epilogue instead of the fused convolution's (`kSsmConv = false`, 24.5 KB of LDS instead of 36.8 KB) | Rejected: the Z tiles carry no convolution, so the fused path only passes them through, but the smaller stage does not buy co-residency with the recurrence: pp1024 3342-3344 -> 3337-3342, pp2048 3683-3691 -> 3679-3682, pp4096 3628-3641 -> 3604-3626 tok/s, `Q8_0` pp2048 1901 -> 1897-1900. Every row is unchanged (the same greedy hash). |
| `HcMixQ8FusedKernel` geometry guards: `kHeld` from the stream width, the rank-320 second Q8 block behind `if constexpr`, and a 10-slot MoE epilogue instead of a 16-slot one | **Retained (marginal)**: the Qwen4 instance declared and loaded Flash-Next's second block set at rank 256 (always inactive), held 10 elements per thread at hidden 2,048, and unrolled 16 MoE slots for 8 experts. VGPRs 141 -> 122 with no spills. Five alternating pairs, unprofiled: decode at depth 8,192 57.32-57.36 -> 57.42-57.47 tok/s (+0.15%), MTP decode at depth 0 83.47-83.58 -> 83.67-83.80 (+0.23%); both arms never overlap, so the direction is real but below the 1% gate. Depth 0 AR decode is 59.73-59.96 -> 59.87-60.09. Residency is still 2 workgroups per CU (122 VGPRs against a 120 threshold); loading 8 iterations ahead instead of 16 for one and two tokens gave 59.63 tok/s against 60.04 and was rejected. Greedy output is byte-identical. |
| Q6_K routed down experts kept as stored instead of re-encoded as Q8_0 (vector, MMQ and the 128-row F16 WMMA kernel at every pass width) | Retained: tg128 +1.2%, pp2048 flat, 5.3 GB less upload re-encoding (load 6.5 → 4.4 s); validate-prefill 2048 rmse 0.516 → 0.462 |
| One-token routed gate/up launch quantizes the down input (last block of each 32-row group) | Retained: tg +0.55%, output bit-identical |
| Same for the shared expert's gate/up → down | Rejected: −0.15% (the shared expert overlaps on the side stream) |
| Decode mixer's up-projection weights loaded before the combine finishes | Retained: 30.6 → 28.8 µs per launch on rotating weights; tg +0.13%, MTP +0.15%, Flash-Next +0.35%, bit-identical |
| Decode mixer: down rows warmed into the cache, deeper down prefetch, 12 waves per SIMD | Rejected: the warm-up delays the combine (31.2 µs); prefetch 8/16 −0.2 µs; occupancy 12 spills and loses 1.2 µs |
| MoE combine's residual loads hoisted before an unrolled expert sum (FMA chain spelled out) | Retained: pp2048 +0.3%, d8192 +0.25%, bit-identical (the plain unroll reassociated under fast-math) |
| Fused router builds the 2–8 row expert groups (no `group_moe_slots` launch) | Rejected: MTP −0.13%, bit-identical |
| One-token BF16 SmallGemm with two rows per wave, or 16-byte loads (PLE, indexer) | Rejected: tg −0.6% and −0.3% |
| Q5_K and Q6_K one-expert down rows (K 512): 2, 8 or 1 rows per wave instead of 4 | Rejected: 2 rows tg +0.12% but served MTP −0.8% (16–24 slot verification); 8 rows −0.8%; 1 row −0.7% with different rounding |
| Stacking the draft block's query, key and value rows (`Stack()` accepting single-expert `Q5_K`, re-encoded as one `Q8_0` tensor with the same bytes each part took alone) instead of leaving `attn_qkv` empty | **Retained**: the ud-Q4_K_XL draft block stores those rows as `Q5_K`, so `attn_qkv` stayed empty and `MtpBody`'s cache-only catch-up fell back to projecting query, gate, attention output and FFN rows whose results are discarded. Catch-up kernel time 27.91 -> 19.04 ms (dispatch count 261 -> 226; the attention, `UnpackQGate`, second `RopeKernel` and three `RoutedF16GEMMKernel` launches are gone, and `mul_mat_q8_decode_batch` drops from six to four). Unprofiled `gufo bench -p 2048 -n 128 -d 0 -r 2 --speculative mtp`, three alternating pairs: pp2048 3480/3482/3480 -> 3534/3531/3534 tok/s (+1.5%); decode and draft acceptance unchanged (72 cycles, 100 drafted, 56 accepted), greedy `output_sha256` identical at depth 0 for both checkpoints. The Q8_0 sidecar already stacked, and stays at 1830 tok/s. |
| BF16 hyper-connection pairs on `DenseBf16Gemm` (#1703) and two-step whole-row SmallGemm loads for 256-wide rows (#1704) | Kept, bit-identical, but inactive: since #1631 every checkpoint's BF16 HC mixers are re-encoded as Q8_0 |
| Decode mixer: each down tile loads its first iteration's weights before waiting for the combine | Retained: tg128 +0.2% (+0.3% at d8192), three pairs that never overlap; bit-identical; Flash-Next unchanged |
| Decode mixer: down loop double-buffered in registers | Rejected: neutral |
| Decode mixer phase order (instrumented, 4,000 launches): the combine's stores queue behind 2.2 MB of early up-weight loads (combine ends at 14 of 30 µs) | Rejected both fixes: up loads after the combine → combine 6.8 µs but launch 30.7 µs; no next-weight prefetch → launch −3 µs but tg lower |
| Routed MoE vector loop `#pragma unroll 4` | Rejected: tg −0.7%, and fast-math reassociates the sum (hash changes) |
| SSM projection GEMM (34 TFLOP/s; hipBLASLt BF16 reaches 20–25 on these shapes): WMMA low halves of all row tiles before the high halves; double-buffered activation LDS; 16-token epilogue tile (18 KB LDS) | Rejected: pp −1.5%, +0.1%, −1%; all bit-identical. 256 VGPRs, not LDS, bound occupancy |
| W8A8 narrow-output launches (HC down, m ≤ 512) with row blocks fastest | Rejected: ±0.5% |
| BF16 PLE key/value on the 16-step one-token SmallGemm path | Rejected: Q4 tg +0.2%, UD-Q8_K_XL −0.4% (key only as well); bit-identical |
| Wide prefill residual kept as BF16 between the combines (Loom's layout; `ModelTraits::bf16_prefill_residual`, Qwen4 only) | **Retained**: pp2048 3643 -> 3720 (+2.1%), pp8192 +2.1%, pp32768 +2.0%; UD-Q8_K_XL pp2048 2841 -> 2880. Against llama.cpp 1.1.1 on the CPU (10,230 rows): mean KL 0.016435 -> 0.016269, paired 95% interval [-0.00071, +0.00039]; NLL -0.0003 [-0.0036, +0.0030]; same top 94.77% -> 94.55%. `--validate-prefill 2048` rmse Q4 0.527 -> 0.442, UD-Q8_K_XL 0.609 -> 0.480. Flash-Next rmse rose 0.252 -> 0.282 with it, so Flash-Next keeps F32 |
| DFlash2 prompt injection: only the drafter ring's last 2,112 rows, 64 rows per GEMV launch (eight-wave Q4_K tiles that round each row as an 8-row launch) | **Retained**: served 8K prefill with the drafter 3326 -> 3354 tok/s; drafts, acceptance and text identical on 25 single-session requests |
| Sampled sessions share one DFlash2 drafter pass (row-invariant Q4_K, Q6_K and Q2_K launches) instead of drafting alone | **Retained**: every row rounds as in its session's own pass, so seeded requests replay the same text at 1-8 users. Sampled, thinking on: UD-Q4_K_XL C8 170.7 -> 183.0 tok/s, C4 157.0 -> 166.3; `Q8_0` C8 155.9 -> 165.3; C1 and greedy C8 unchanged. Drafter kernels 13.0 -> 5.3 ms per C8 round |
| Load-ahead of the SSM projection GEMM's B fragments (lo/hi halves rotated, `sched_barrier`) | Rejected: pp −3.5%; without the barriers the compiler restores the original schedule |
| F16 GEMM route for every Q8_0 projection of 512+ rows (shared expert, K/V) | Rejected: pp8192 −1.0%, pp32768 −0.6% |
| One Q6_K head launch per 16–32 verification rows instead of one per 8 (bit-identical) | Rejected: C8 DFlash2 248 -> 243 tok/s; past eight inputs the head is bound by input loads |
| PLE key/value projected once per batch instead of per session (SmallGemm grouped path, also with whole-step loads) | Rejected: C8 DFlash2 244 -> 239 tok/s |
| Chunked WY Gated DeltaNet prefill (32-token chunks, F16 WMMA for K S, Q S and the state update, F32 triangular solves) | Rejected: pp8192 3710 -> 3228; outputs off by 2% of RMS (sequential 1e-5) |

## Not tried yet

- The A/B comparison against Gufo v0.41.0's C++ build
  ([performance against Gufo](../../PARITY.md#performance-against-gufo)).
