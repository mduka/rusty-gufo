# Qwen3.8 Flash-Next experiments

What has been tried on this engine for Qwen3.8 Flash-Next, so that later
optimization rounds do not try it again. Above all it keeps what did not help
or made things worse, with the measurement and the reason; what the code
already does gets a line. Gufo's
[experiments](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md)
keep the same for its C++ engine, whose kernels this engine runs: read both
before an optimization round. Ideas not tried yet come last. The core and what
spans models are in [optimizations](../../OPTIMIZATIONS.md). The techniques
the decode work below found for other engines are there as well.

## Tried without gain

**G2. Graphs for batched decode and MTP** (Flash-Next,
`src/models/qwen38_flash_next/src/batch.rs`, `mtp.rs`; bit-exact; rejected
2026-10-05). Width-2 decode and the MTP draft and verify forwards run
eagerly in both engines: an MTP tg run issued 17,331 eager launches against
198 graph launches (C++ 14,643 eager launches). Graphs have nothing to win
here: with graphs disabled, AR decode (tg128, same build) ran 26.89 and
26.90 tok/s against 26.82 and 26.85 with them, because eager launches stay
ahead of the GPU; a decode step's `hipGraphLaunch` takes ~11 µs of host
time. The GPU idles about 9% of a decode token (37.4 ms period, ~34 ms of
kernels), almost all of it in the ~2 µs between the ~1,650 dependent
kernels of a step and ~0.23 ms at the token boundary; graphs shorten
neither, fewer and fused kernels would. Profiles taken with `rocprofv3
--kernel-trace` overstate host time: it intercepts every packet inside the
launch (a traced `hipGraphLaunch` took 7 to 8 ms) and starves the GPU at
places where an untraced run has no gap (F7).

**F7. Device stall after the PLE convolution** (closed 2026-10-05: a
profiler artifact). Kernel traces showed the GPU idle ~0.3 to 0.4 ms after
`PleConvKernel` in every decode step and ~0.7 ms per MTP cycle. The HSA
trace put the host inside the queue doorbell store of `hipGraphLaunch` for
0.8 to 0.9 ms meanwhile: `rocprofv3 --kernel-trace` processes the
intercepted packets there. GPU clock probes (`wall_clock64` into a ring,
without a profiler) time the PLE convolution block at a median 14.1 µs in
decode and 21.3 µs in MTP, its kernels and two probes included: there is
no stall.

**F1. Logits into host-visible memory** (bit-exact; measured on Flash-Next
2026-10-05). A kernel on the compute queue (`copy_f32`) writes the logit
rows into managed memory that the host reads after the stream, instead of
a copy-engine download that holds the process's single SDMA queue behind
each forward and makes a peer's snapshot copies wait; the workaround that
synchronised before downloads during captures is gone. `ab.py serve` (four
sessions, 8192 context, two runs of 4 ABBA rounds, outputs identical): c2
−0.59% [0.9915, 0.9987] and −0.53% [0.9873, 1.0012], c1, decode, TTFT and c4
level; `ab.py text` AR and MTP tg128 level. A device copy into the same
memory (`hipMemcpyAsync` device to device) still ran on the copy engine.
Dense Qwen could do the same. On ROCm 10.1 there is nothing left to gain: a
trace of Gufo's `main` (eddcfea6, 2026-11-01) shows its logits download
(`hipMemcpyAsync` into pinned memory) as a copy kernel,
`__amd_rocclr_copyBuffer`, on the queue of the forward's kernels (10.5 µs),
not on the copy engine.

**Snapshot settle and restore** (serving with MTP; 2026-11-01). A repeated
prompt restores its snapshot's frozen state (about 118 MB) from pageable host
memory in 3.5 to 4.6 ms, C++ from pinned memory in 2.2 to 2.8 ms
([results](../../PARITY.md#results)). Tried and dropped: settling the snapshot
into host memory at prefill start (the staged copy during the prefill added 6
to 10 ms of GPU wait); a pinned buffer allocated per settle (a 236 MB
`hipHostMalloc` per request, 35 to 55 ms more to the first token); batching
the restore's copies into one transfer (no gain: the pageable transfer
dominates, not its 87 synchronisations). Matching C++ needs pinned memory held
from load, which this engine does not reserve.

Gufo rejected two ideas on its own engine (December 2026, recorded with
#1833 and #1937):

- **Sampled DFlash2 proposals at half the request's temperature** (exact):
  C1 61.9 → 59.5 tok/s (−4.0%) with the incoai drafter: sharper proposals
  make the width policy verify more drafts than survive. On Qwen4 it gained
  only because it hid a miscalibrated prior.
- **Cooperative F16 `SmallGemm` for `k = 2560`** (Flash-Next's 16384 × 2560
  shape, 512-element chunks): 0.97–1.04×, slower at `n = 2, 4, 7` (nine
  barriers per row, 64 of 256 loader lanes busy), so the cooperative path
  takes only `k % 2048 == 0` and this shape keeps the earlier one.

## In the code

- **F8 and F9** (fewer and latency-bound decode kernels): Gufo's #518, in
  this tree since v0.23.0, lets the producers write the Q8_1 rows of the next
  decode GEMV, `qfn_mmq_moe_gated_vec_preq` reuses the shared expert's rows,
  and the HC combine, HC mix epilogue and `SmallGemm` issue their loads first.
  This engine's own versions had gained AR −1.7% and MTP −1.6% (F8), AR −5.5%
  and MTP −3.1% (F9) in October 2026; the bit-exact pitfalls they met are
  under transferable techniques in [optimizations](../../OPTIMIZATIONS.md).
  Gufo's #894 runs a decode batch's HC combine and Q8_0 mixer as one kernel
  (`hc_mix_q8_fused`, part of F11; with #969 also in jointly planned
  batches). F12, their serving measurement, is moot.
- **Decode shared-expert overlap** (Gufo's #1048 and #1112): decode passes
  of 1 to 8 rows run the shared expert on the side stream, inside the graph
  capture, where the executor measured it to pay for its fork and join at
  load (`calibrate_decode_overlap`, about 120 ms); upstream measured decode
  about 1.5% faster on Linux/ROCm 10.1.
- **Kernel code objects at load**: the load loads the code objects of the
  nine kernel sources on a helper thread while it reads the GGUF headers,
  instead of at their first launches in the first request (the quantized
  tier already resolved its decode functions at load). UD-Q4_K_XL, two clean
  rounds, first / later request: 3.5K tokens 1911 / 1892 ms (before 2153 /
  1993, Gufo 2258 / 2057), 270 tokens 325 / 296 ms (370 / 303, 356 / 401);
  loads 21 to 26 s on every side, bound by the disk.
- **Settled snapshots:** after 10 generated tokens a request's frozen
  snapshot state moves into pageable huge-page host memory on a thread, in
  16 MiB pieces (`SETTLE_AFTER_TOKENS` in `src/runner.rs`), and a serving
  restore keeps the MTP rollback rows and graphs (`restore_reusing_scratch`).
- **Decode weight prefetch** (Gufo's #1433 and #1453; exact, the reads only
  warm the 32 MiB MALL): in decode passes of one to eight rows a read-only
  stream beside the pass reads the first 12 MiB of each layer's output
  projection and 4 MiB of its FFN mixer's down projection once the input
  projections are queued, and the next layer's attention mixer down
  projection after the MoE, in 16 blocks; the body's end waits for the
  reads. Sparse attention reads nothing ahead: its KV and indexer reads
  need DRAM at deep contexts. Only where the executor chose the decode
  overlap, whose cross-stream dependencies it shares. Upstream measured
  tg128 30.5 → 31.2 tok/s (#1433) and tg64 at depth 16,384 29.32 → 29.67
  (#1453); 12 blocks instead of 40 lost 3.3% at depth 0. Not measured on
  this engine yet.
- **Batched verification rollback** (Gufo's #1433): one launch restores
  every linear layer's recurrent state and convolution history with the
  per-layer arithmetic (`restore_gdn_layers`), layer by layer only where
  that launch declines (misaligned rows, more than 40 layers). Since the
  chained state below, only verifications that stored their state (batched
  decode) restore it.
- **Fused decode launches** (Gufo's #1459; exact, `fused_decode.rs` and
  `hc_mix.rs` compare every byte with the launches they replace): a decode
  pass's Gated DeltaNet runs its convolution, norms, recurrence, epilogue
  and alpha/beta projection in one launch (`gated_delta_net_fused*`); the
  router projects and selects in one (`router_fused`); a sparse decode
  pass's indexer projections, key store, query norm and rotation and block
  pooling in one (`indexer_decode_fused`); the MoE's F32 epilogue runs as
  the first phase of the next layer's fused mixer when the combine joins it
  (`hc_mix_q8_fused_moe`), and the mixer's idle blocks load the first MiB of
  the projection after it (`MIX_NEXT_BYTES`). Upstream measured, per step,
  AR tg128 30.49 → 30.67 tok/s for the GDN launch, 30.89 → 30.96 for the
  router and the projection inside it, d4096 30.45 → 30.54 for the
  indexer, 31.35–31.38 → 31.53–31.56 for the MoE epilogue and 31.20 →
  31.39 for the mixer's next-projection loads (`gufo bench -p 128 -n 256
  -r 1`). Not measured on this engine yet.
- **Sketched greedy draft head and the lone-request gate** (Gufo's #1459;
  drafts and scheduling only, verified text unchanged): see
  [MTP](MTP.md). Upstream measured the head at 602 → 361 µs per draft, MTP
  71.27–71.29 → 72.19–72.25 tok/s (+1.3%), and the 0.75 gate MTP 73.41 →
  75.67 (+3.1%) with greedy hashes unchanged. Not measured on this engine yet.
- **Kernel changes taken with Gufo 0.39.0** (#1459, exact): non-temporal
  stores of the recurrent state, its first rollback row and the restored
  state; one-row HC down tiles with four iterations of loads in flight;
  `mul_mat_vec_q8_ahead` for one-row Q8_0 GEMVs (five iterations ahead at
  K 2560, four at K 6144), which the decode GEMV's dispatch selects by
  shape; the recurrence publishing its raw rows before its state stores.
  Upstream: AR +0.4%, +0.3% and +0.2%.
- **Deferred and chained recurrent state** (Gufo's #1459 `GdnChainWords`;
  exact, `fused_decode.rs` compares chained sequences, with readers between
  passes, against stored ones): decode passes of one to eight rows append
  their update rows to a 24-slot ring per linear layer instead of storing
  the 3.1 MB state, and the pass that would grow the chain past 16 rows
  stores it first; a verification's rollback drops its rejected rows from
  the chain and leaves the kept history to the next pass. Every other
  reader applies both first (`Session::materialize_gdn`, Gufo's
  `MaterializeGdn`): prefill, wide and checkpointed passes, batched decode,
  snapshot saves and cache captures (in `begin_capture`); restores and
  resets drop them. Gufo leaves the rollback of a wide copy verification,
  which stored its state, to the next pass (the `GdnPending` keep word);
  this engine restores it at once, and the word stays 0. Upstream
  measured MTP 70.61–70.68 → 71.23–71.28 tok/s for the deferred rollback,
  and AR 31.38–31.55 → 31.76–31.98 and MTP 72.02–72.27 → 72.96–73.45 for
  the chain. Not measured on this engine yet.
- **DFlash2 sampled prior** (Gufo's #1833; sampled widths only, greedy
  unchanged): Gufo measured the prior again at the default sampling with
  every draft verified (incoai drafter Q4_K_M, UD-Q4_K_XL, 12 calibration
  prompts with thinking on and off, 8,563 drafts). The last bin, where most
  sampled positions fall, keeps 88% of drafts, against the former prior's
  0.96. Upstream measured C1 decode 62.0 → 63.1 tok/s (+1.7%) and C4 97.7 →
  99.5 tok/s (+1.8%) over 12 prompts × 3 seeds × 768 tokens in alternating
  builds. Not measured on this engine yet.
- **Grammar-forced drafts** (Gufo's #1780 and #1855; exact for greedy
  requests): a constrained request's MTP chain or DFlash2 cycle appends the
  tokens its grammar forces, a greedy MTP chain puts them in place of a
  draft the grammar refuses, and without a drafter a greedy constrained
  request decoding alone verifies up to 8 of them per pass. Upstream
  measured them on Qwen4 ([its record](../qwen4-35b-a3b/EXPERIMENTS.md)).
  Not measured on this engine yet.
- **Multi-session decode batches** (Gufo's #2018 and #2035; exact): a
  decode batch routes, projects and attends for all its sessions in single
  launches, verifies its greedy chains with one argmax and syncs its logit
  rows once. Upstream measured Qwen4 with its MTP head (greedy, 512 tokens
  per user over 3K-token prompts) at +7.6% aggregate decode for one user,
  +7.8% for four and +10.4% for eight, and Flash-Next with the shared Q8_0
  MTP head at 50.0 → 55.5 tok/s for one user and 55.2 → 57.7 for two, with
  identical output ([Qwen4's record](../qwen4-35b-a3b/EXPERIMENTS.md)). The
  fused indexer on the side stream (#2088) is not taken yet. Not measured
  on this engine yet.
- **Text LoRA kernels** (Gufo's #1958, #1960, #1962, #1968; adapted
  requests only): upstream measured with F16 factors (hot
  `low_rank_bench`, gfx1151) the tiled F16 prefill update on 2,048 rows at
  rank 64, the mixer 2,009 → 420 µs and shared down 1,270 → 96 µs; the
  split decode update at rank 64, the mixer 38.11 → 7.40 µs per row (0.27
  µs more at rank 5); rank 512 in passes of 64 ranks, the mixer on 2,048
  rows 27.63 → 2.88 ms; and F16 factor storage, AR prefill −2.1% and decode
  −1.3% with a synthetic rank-64 adapter. Not measured on this engine yet.
- **Kept the n-gram reads buffered** (Gufo's #1459 `NgramTable::KeepWarm`
  not taken): upstream reads one page every 10 ms while decode gathers
  arrive, to keep the SSD out of its idle power state, but only for its
  `O_DIRECT` table; this engine reads through the page cache, where upstream
  starts no such reads either, and a long-lived timed wakeup costs GPU clock
  on Strix Halo.
- **One n-gram reader decodes a gather's rows in memory** (December 24; both
  models of the engine): the readers used to take the rows one by one, each
  behind the gather's lock, also those the row cache holds. A wide copy
  verification gathers hundreds of cached rows, so on Qwen4 35B-A3B a
  508-token copy took 264 ms of CPU time and 7,350 context switches in the
  readers. The first reader woken now decodes every cached row in one go and
  hands on only the rows to read (75 ms, 2,500 switches; Gufo, whose caller
  decodes them before the pass, about 50 ms). Gathers of 1,024 rows or more
  still share the decoding. Decode times did not change measurably.

## Not tried yet

Measured in October 2026 on an earlier build of this code (at Gufo v0.23.0), F10 and F11 on top of
its own F8 and F9 kernels: trace them again on the current tree before
working on them.

| ID | Optimization | Bits | Status | Expected gain |
| --- | --- | --- | --- | --- |
| G4 | GPU-side wait for the PLE rows | bit-exact | open | host wait before the suffix launch |
| F2 | MTP host time per cycle | bit-exact | open | ~0.1 to 0.3% |
| F3 | Preallocated rollback rows and control slots | bit-exact | open | 4.6 to 8.2 ms on first growth, 20 to 290 µs per new width |
| F4 | One copy less for the PLE rows | bit-exact | open | one host copy per token |
| F5 | Host allocations in the batched GatedDeltaNet path | bit-exact | open | ~64 `Vec`s per linear layer and step |
| F6 | Prefill kernels | changes bits | open | pp512 1026 against 1043 t/s (C++) |
| F10 | Quantizations after a GEMV, in the consuming GEMV | bit-exact | open | ~94 kernels per step, ~0.5% |
| F11 | Remaining short decode chains and small grids | bit-exact | open | ≤ 0.5 ms per token |

**G4. GPU-side wait for the PLE rows** (Flash-Next; bit-exact). The host
waits for the n-gram embedding rows before it launches the suffix graph;
the suffix could be launched first and wait on the device for the rows'
upload.

**F2. MTP host time per cycle** (bit-exact; ~0.1 to 0.3%). The n-gram hash
and read start (~40 µs), separate uploads of tokens and control words, two
waits after verification, and the 1 MB logits copy into `s.logits` (~50 µs;
lazy logits touch the runner, snapshots and the batch path).

**F3. Preallocated rollback rows and control slots** (bit-exact). The first
growth of the rollback pool to a new depth takes 4.6 to 8.2 ms (~75 MB per
row; C++ allocates per session), and each new draft width gets its own
pinned control slot (20 to 290 µs). Preallocation must respect the serve
memory gate and the rule not to reserve RAM.

**F4. PLE rows without the extra pinned copy** (`ngram.rs`; bit-exact).

**F5. Host allocations in batched GatedDeltaNet** (`batch.rs`; bit-exact).
About 40 `Vec`s per linear layer in the batch path and 24 pointer-array
`Vec`s in the generated wrapper, per step.

**F6. Prefill kernels** (changes bits). pp512 at depth 0 is 1026 against
1043 t/s (C++), deep prefill level: the kernels bound it.

**F10. Quantizations after a GEMV** (bit-exact; open). 94 of the 96
`quantize_q8_1` left per decode step follow a GEMV: the shared expert's
gated projection before its down projection, and the routed gate/up
projection before the routed down projection (inside `mmq_moe_vec`). A
Q8_1 block's 32 values come from several waves there, so the producer
cannot write the rows. The consuming GEMV could quantize its input itself,
each block redundantly with `StoreQ8_1`'s arithmetic (k = 640, cheap); at
F8's rate ~0.2 ms per token (~0.5%).

**F11. Remaining short decode chains and small grids** (bit-exact; open).
Per decode step: `SsmConv4` → `GdnPrep` (35 each, ~2.9 and ~1.4 µs) could
be one kernel; so could the small attention steps (`PrepareAttention`,
`StoreRows`, 12 each). `RouterTopK` (47 × 6.1 µs) runs one block per token
after the router GEMM. The register HC combine that ran four blocks per
token (93 × 5.2 µs) now runs inside the fused mixer kernel (Gufo's #894).
Together at most ~0.5 ms per token, measured before #894.
