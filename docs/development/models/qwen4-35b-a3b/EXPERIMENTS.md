# Qwen4 35B-A3B: experiments

Nothing has been measured on the Rust engine yet. The engine shares
Flash-Next's ([experiments](../qwen3.8-flash-next/EXPERIMENTS.md)); what
applies to Flash-Next's kernels and scheduling applies here at Qwen4's
widths.

Gufo's experiments on its C++ engine (December 4, 2026,
[Gufo's record](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md)),
whose retained changes this port carries:

| Change | Outcome in Gufo |
| --- | --- |
| WMMA causal attention for 16 heads | pp2048 +10%, +18% at depth 8,192 |
| Fused attention, SSM+conv, HC down and HC mix prefill GEMMs at Qwen4 widths | pp +7% |
| Q5_K in the 128-row routed down kernel (layers 0–15) | pp +15%; KL to F32 0.0348 → 0.0289 |
| One-launch decode HC mixer at rank 256 | tg +3.6–4.6% |
| F16 SSM output-projection route, four row tiles per token tile | pp +0.6–0.9% |
| Native Q6_K output head | tg +3% |
| Wave64 W8A8 kernel for the 2048 x 4096 output projections | Rejected: within noise |
| Q6_K head GEMV loop unrolled eight blocks | Rejected: MTP 75 → 71 tok/s |
| MTP draft vocabulary of 65,536 rows instead of 98,304 | Rejected: 74.3 against 75.4 tok/s |

## Not tried yet

- The A/B comparison against Gufo v0.40.0's C++ build
  ([performance against Gufo](../../PARITY.md#performance-against-gufo)).
