# Qwen3-ASR experiments

What has been tried on this engine for Qwen3-ASR 1.7B, so that later
optimization rounds do not try it again. Above all it keeps what did not help
or made things worse, with the measurement and the reason; what the code
already does gets a line. Gufo's
[experiments](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3-asr/EXPERIMENTS.md)
keep the same for its C++ engine, whose kernels this engine runs: read both
before an optimization round. Ideas not tried yet come last. The core and what
spans models are in [optimizations](../../OPTIMIZATIONS.md).

## Tried without gain

Nothing on this engine yet. Gufo rejected one idea its port took over:

**Packed multi-slot prefill** (Gufo #1812; changes tokens). Prefilling the
prompts of several admitted pieces in one pass was 5.6 % faster at C=4 and
10 % at C=8, but the larger GEMM shapes round differently, so a piece's text
depended on its batch peers (a long recording's third piece flipped one
token). Each piece is prefilled alone; only the decode steps batch.

## Not tried yet

**A1. Lazy encoder upload** (Qwen3-ASR; bit-exact). C++ uploads the 24
encoder layers during the first request, Rust at load (serve load 415
against 346 ms); load plus first request take the same time.
