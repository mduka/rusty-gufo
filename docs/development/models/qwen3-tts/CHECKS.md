# Qwen3-TTS 12Hz 1.7B: checks

`tests/parity.rs` holds the codec codes, samples and streamed chunks of
every variant (CustomVoice, VoiceDesign, Base) to the fixture
`tests/fixtures/qwen3-tts-parity.json`, which `record_fixture` wrote from
this engine on ROCm 10.1. The CustomVoice and VoiceDesign audio equals that
of Gufo v0.28.1's C++ build on the same ROCm in the
[A/B comparison](../../PARITY.md#performance-against-gufo); Base was not
part of it. The official
reference tooling stays in [`tests/models/qwen3_tts`](../../../../tests/models/qwen3_tts)
with the [intelligibility tool](../../../../tests/models/qwen3_tts/quality/README.md).
Base requires a reference WAV and its complete matching transcript.

Streamed requests emit chunks on Gufo v0.41.0's schedule (#1782: 2, 2, 4, 6
and 10 frames, then 16; before, 4 and then 16). The decoder's chunk
boundaries move with it, so the streamed chunks of the four `*_streamed`
cases change while their codes and every buffered case stay as they are. The
fixture's chunks are to be recorded again with `record_fixture` and checked
against the C++ build of v0.41.0 by the A/B workloads `tts-customvoice` and
`tts-voicedesign` (`tools/bench/ab-upstream.sh`), whose streamed PCM must be
identical on both sides.

The device code predictor and the talker's decode graphs (Gufo v0.42.0,
#1783) have the kernel equality tests of `gufo-qwen3-tts-kernels`
(`tests/operators.rs`: the indirect-position kernels against the direct
ones, the precomputed projected embeddings against the projection, the
device sampler against the host sampler and, for #1794, the fused SwiGLU
GEMV against the grouped GEMV and SwiGLU) and `tests/device_predictor.rs`: the
device frame equals the step-by-step trace, five greedy frames keep the
official reference's first codes and a second generation, replayed from the
captured graphs, repeats the first. With predictor sampling, a frame draws
one uniform per head even where a head keeps a single candidate, as Gufo
does; at the default top-k and top-p no head does, so the fixture stays.

```sh
cargo test --profile gpu-test -p gufo-qwen3-tts-kernels --features gpu
cargo test --profile gpu-test -p gufo-qwen3-tts --features gpu,models
QWEN3_TTS_REFERENCE_ROOT=/path/to/Qwen3-TTS \
QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  tools/audio/run_ref_tts.sh greedy
```

Use fixed-code waveform comparisons to isolate decoder error and natural-EOS
sampled speech for intelligibility. Run affected checks; do not relax thresholds.
