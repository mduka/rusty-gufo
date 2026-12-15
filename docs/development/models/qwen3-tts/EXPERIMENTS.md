# Qwen3-TTS experiments

What has been tried on this engine for Qwen3-TTS, so that later optimization
rounds do not try it again. Above all it keeps what did not help or made
things worse, with the measurement and the reason; what the code already does
gets a line. Gufo's
[experiments](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3-tts/EXPERIMENTS.md)
keep the same for its C++ engine, whose kernels this engine runs: read both
before an optimization round. Ideas not tried yet come last. The core and what
spans models are in [optimizations](../../OPTIMIZATIONS.md).

Nothing has been tried on this engine yet.

## Gufo's records taken over

Gufo v0.42.0 measured these on its C++ engine
([Gufo's record](https://github.com/gufo-org/gufo/blob/v0.42.0/docs/internal/models/qwen3-tts/EXPERIMENTS.md));
the retained ones are in this port, not measured on this engine yet:

- **Continuous batched talker and code predictor** (#1808; `B = 1..8`,
  byte-exact): one BF16 weight read per step serves up to 8 slots with the
  `B = 1` reduction order; 2.44–2.64× at `C = 4`, 3.13–3.43× at `C = 8`, no
  `C = 1` regression. Extra slots start compact from the prompt length, grow
  by device copies during decode and are freed when the worker goes idle.
- **Fused gate/up GEMV with SwiGLU** (#1794; `B = 1..4`, the grouped GEMV's
  per-row reduction, so codes and waveforms are identical): one launch and
  one FP32 gate/up round trip fewer; the grouped GEMV stays for `B > 4`.
- **Wave-shuffle softmax maximum in talker attention** (#1794; bit-exact,
  `fmaxf` does not depend on the order): attention kernels 2–3% faster.
- **Incremental causal convolution over the new rows only** (#1794): im2col
  starts at the history offset and kernel-1 convolutions skip it; the
  streamed waveform is exact.
- **Register cache for post-residual RMSNorm rows** (#1794; rejected): the
  runtime-indexed array spilled 48 B to scratch and made the kernel about 5%
  slower.

Gufo's NPU code predictor on four CPU threads (#1807) belongs to its NPU
path, which is not ported.
