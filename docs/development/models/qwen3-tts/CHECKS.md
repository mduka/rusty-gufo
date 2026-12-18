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
cases changed while their codes and every buffered case stayed as they were,
and `record_fixture` recorded the chunks again. Recorded again with Gufo
v0.42.0's kernels, only the seeded instruct case changes (see below). The A/B
workloads `tts-customvoice` and `tts-voicedesign`
(`tools/bench/ab-upstream.sh`), whose streamed PCM must be identical on both
sides, are to check this against the C++ build of v0.43.0, whose eager
operators (#1233) give the 2048-wide residual RMSNorm a row kernel of the
same order.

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

Concurrent requests (Gufo v0.42.0, #1808) run on one batch worker. The
batched QK-norm/RoPE and attention launchers are held to the per-slot
launches bit for bit (`tests/operators.rs`, slots of different positions
and capacities). `tests/concurrent.rs` runs 2, 4 and 8 CustomVoice requests
at once, half of them joining a running batch and some streamed, and holds
each one's codes and samples to its run alone; it also cancels a request
waiting behind busy slots and lets a slot's cache grow past its first
capacity. `served_requests_match_the_fixture` in `tests/parity.rs` sends
every fixture case through the worker as a lone request. The A/B workload
`tts-customvoice-c8` streams eight requests at once beside the lone one and
requires every stream's PCM to equal the lone stream's.

The prompt-state caches (Gufo v0.43.0, #1781) replay only a whole,
bit-identical prompt. `tests/prefix_cache.rs` holds the host helpers to
Gufo's `prefix_cache_test.cpp` cases, `tests/operators.rs` the BF16 KV
snapshot kernels to a bit-exact round trip, and
`prompt_reuse_matches_cold_prefills` in `tests/device_predictor.rs`, greedy
and sampled, a prompt run after others, replayed in place and restored from
its snapshot to a fresh model's codes. The parity and concurrency tests
above run repeated prompts through the same caches.

```sh
cargo test --profile gpu-test -p gufo-qwen3-tts-kernels --features gpu
cargo test --profile gpu-test -p gufo-qwen3-tts --features gpu,models
QWEN3_TTS_REFERENCE_ROOT=/path/to/Qwen3-TTS \
QWEN3_TTS_MODEL_ROOT=/path/to/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  tools/audio/run_ref_tts.sh greedy
```

Use fixed-code waveform comparisons to isolate decoder error and natural-EOS
sampled speech for intelligibility. Run affected checks; do not relax thresholds.
