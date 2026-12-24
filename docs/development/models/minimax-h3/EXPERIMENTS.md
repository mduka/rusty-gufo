# MiniMax H3 experiments

What has been tried on this engine for MiniMax H3, so that later rounds do
not try it again. Above all it keeps what did not work, with the
measurement and the reason. Gufo's
[experiments](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/minimax-h3/EXPERIMENTS.md),
[benchmarks](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/minimax-h3/BENCHMARKS.md)
and [ROCm 10.1 notes](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/minimax-h3/ROCM.md)
keep the same for its C++ engine, whose kernels, launch order and BLAS
plans this engine keeps: read them before an optimization round. Ideas not
tried yet come last. The core and what spans models are in
[optimizations](../../OPTIMIZATIONS.md).

Performance is not compared yet: no speed, load time or memory figure of
the Rust engine has been measured.

## Prompt encoder weights in pinned copies

December 9, 2026. Failed: results that differed from run to run; replaced
by Gufo's Linux path (`44e8f65`).

The first port read each decoder layer's weights into pinned host copies
(staging allocated with `hipHostMalloc`), which the device read in place:
the prefetch thread filled the next layers' copies while the compute
thread ran the current one, as Gufo does on Windows. With the prefetch
thread the prompt encoder's output changed from run to run and differed
from the C++ stages ([checks](CHECKS.md#with-the-checkpoint)):

- `p1k` with 4 layers differed from row 77 on: 2,237,855 of 5,703,680
  BF16 values of layer 50. `p60` with 50 layers differed from row 51 on,
  in one of three runs. `p6` (6 tokens) was always equal.
- The first suspicion: one GEMM result crossing a BF16 rounding boundary
  at that row, spread to every later row by causal attention.

Ruled out, one by one:

- The kernels as a difference to Gufo: its sources verbatim, with the
  instructions of the C++ build (`tools/bench/kernel-isa.py`). Both had the
  race.
- The hipBLASLt plans: the same library, 16 algorithms requested, a 64 MiB
  workspace and the first result that fits, as Gufo chooses them.
- The C++ build itself: `cpp_prompt_dump` of `p1k` with 4 layers, run
  twice, gave the stored stage's SHA-256 both times.
- Coherence of the host copies: with `HIP_HOST_COHERENT=1` the old path
  still failed 2 of 4 runs.

Without the prefetch thread the old path gave the same bits in 2 of 2
runs. The fix took Gufo's Linux path: each layer's merged, page-aligned
file interval is mapped read-only on its own (gufo-hip's
`MappedFile::open_range`), prefaulted on the loading thread and registered
with HIP as mapped, read-only host memory on the compute thread
(`MappedFile::device_bytes`), so the device reads the weights through the
page cache's mapping. Since then `p60` with 50 layers was equal in 4 of 4
runs and `prompt_model` passes 5/5. The old path was not the cause: the
[attention kernel's race](#a-race-in-the-prompt-encoders-attention), found
on December 24, gives the same picture, and the rows, the untouched `p6` and
the dependence on other work at the same time fit it. The pinned copies have
not been tried again since.

The same runs found a test error: `loading_without_the_prefetch_thread`
compared its peak device memory with the stage recorded with the prefetch
thread (2,018,586,648 bytes). The C++ build without it
(`cpp_prompt_dump --no-prefetch`) peaks at 1,556,909,080 bytes, as this
engine does, so the test now compares with the C++ build's own
`prompt/<name>-no-prefetch-L4` stages.

## A keyframe run that differed once

On December 11, 2026, in the night run after the full gate (main `0c8b20f`),
`e2e_model.rs` ran its three cases in one process: `dev` and `exact` equal
the C++ runs, but in `keyframe_dev_equals_the_cpp_cli` the first PPM frame
differs from the C++ run's from its first pixel on (byte 15, the header
equal; SHA-256 `d8ea70c0…` against `6428426f…`), so the generation itself
differed, not one frame. The same night, on the same build, the case
matched the C++ run five times: alone in a fresh process twice, after `dev`
in one process, and as the third case after `dev` and `exact` twice, the
order of the failed run. The keyframe path's component checks passed beside
it: the multimodal prompt over all fifty layers, the keyframe-conditioned
denoise, the VisualVAE stages, and in the gate the vision tower, the
keyframe encoder and the keyframe image processing. The host comparisons,
the tokenizer's included, pass too. On December 9 the three cases passed
with the earlier prompt-encoder weight path.

The failed run kept no outputs (the test writes to a temporary directory).
The likely cause is the [race in the prompt encoder's
attention](#a-race-in-the-prompt-encoders-attention) found on December 24,
which the keyframe prompt ran fifty times per generation.

## A race in the prompt encoder's attention

December 24, 2026. Found and fixed; Gufo v0.44.0 has it too.

`loading_without_the_prefetch_thread_gives_the_same_bits` failed once in a
full gate, with other bits for `p60`. Repeating it showed: a prompt encoded
alone was always equal; with `p6` and `p60` in turn 2 of 75 pairs differed,
and Gufo v0.41.0's encoder, built from its sources, differed in 9 of 150
encodings of `p60`. The first wrong row was always 32 or later.

- Copies of every intermediate result between the operations hid it (0 of 90
  rounds). Reading only the buffers a one-layer run leaves behind did not
  disturb it and showed the place: with bit-equal queries, keys and values,
  128 values of the attention differed, one head of one row.
- `GroupedCausalGqaKernel` reduces a row's maximum into `reductions[0]`,
  every thread reads it, and thread 0 then writes its partial sum into the
  same slot. No barrier separates the two, so when the workgroup's second
  wave (threads 32 to 63) is late, it subtracts the sum instead of the
  maximum. In rows of at most 32 keys that wave has nothing to add, hence the
  rows.
- With a barrier after the read, 0 of 1,160 encodings of `p60` differ, where
  9 of 550 did. `prompt_kernel.rs` repeats the kernel beside another stream's
  work: 6 to 10 of 800 launches were wrong without the barrier, 0 of 5,600
  with it.

A scan of all kernels for a shared slot read by every thread and written
again before the next barrier found the same gap in the fallback
`CausalGqaKernel`, the denoiser's `SoftmaxScoresToBf16SharedKernel` (more
than 2,048 rows), Qwen3-TTS's `LayerNormKernel`, and the Qwen family's
`AttentionHalfKernel`, `CausalSoftmaxKernel` and
`LinearSpeculativeSamplingKernel`. Each has the barrier now. Qwen3-ASR's
kernels already have it, in Gufo too.

## The C++ baseline

The C++ build of v0.40.0, `gufo video --preset dev --seed 42` with the fox
prompt and `--profile`, on December 7, 2026:

| Phase | Time |
| --- | --- |
| Inventory | 27 ms |
| Tokenizer | 110 ms |
| Prompt encoder | 81.1 s, of which 77.2 s waiting for the weight prefetch (48.8 GB read) and 0.7 s on the GPU |
| Denoiser setup | 25.6 s: the AdaLN precompute 24.3 s, beside it the core's load 19.7 s (38.5 GB) |
| Four evaluations | 3.5 s |
| VisualVAE | 11.9 s: load 7.0 s, decode 4.9 s |
| Total | 124 s; `dev` decodes no audio and writes no MP4 |

Peaks: 38.75 GB in the denoiser, 10.5 GB in the VisualVAE, 1.95 GB of
registered host memory in the prompt encoder; at most 36.95 GiB of GTT, no
swap. Most of the run waited for weights to arrive, so an A/B comparison
has to give both sides the same page cache state.

## Gufo's experiments

On its C++ engine, whose retained changes this port carries (Gufo's
record has the measurements):

| Change | Outcome in Gufo |
| --- | --- |
| Native long and short BF16 attention, fused QKV norm and RoPE, fused FFN gate/up with SwiGLU, native full-size projections from 32,768 rows, fused AdaLN with input packing, dead-activation reuse | Retained, byte-exact against its controls |
| Unfused native QKV and up projections; 16-wave attention | Rejected: rocBLAS won; 16 waves lost to eight |
| Per-tile V transpose, normalized-pair shuffles, extra softmax shortcuts | Rejected: no speed; the pair shuffles changed BF16 rounding |
| Wider attention tiles, 6 or 12 waves, query LDS, K/V prefetch | Rejected: none beat eight waves; twelve spilled; wider softmax tiles change rounding |
| Fused down projection with the gated residual; another up wave layout | Rejected: exact but slower |
| Extra BF16 probability refinement in short attention | Rejected: worse complete-forward error |
| DiT weights read in place from the mapping | Rejected: slower |
| Other softmax reductions | Rejected: quality failures |

## Not tried yet

- The A/B comparison against the C++ build of v0.40.0
  ([performance against Gufo](../../PARITY.md#performance-against-gufo)):
  `dev` and `exact` at 512², wall time, phase times and peaks.
- The MP4's writers wait in `poll` with a 50 ms timeout while `ffmpeg`'s
  pipe is full, as Gufo's; a cancellation descriptor in the poll set would
  end those timed wakeups. They happen only during the mux, while the GPU
  is idle.
