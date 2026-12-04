# DeepSeek V4 Flash Upstream

The model-private DeepSeek V4 Flash engine is adapted from DS4 commit
`84cc882352757baf628a1776badf7cc54d584e28`.

Only the model graph, GGUF/tokenizer support, request-session state, and ROCm
kernel dependency closure are retained. DS4 command-line, HTTP server, agent,
evaluation, and disk-cache frontends are intentionally excluded so Gufo owns
those product surfaces.

The imported backend was converted to native ROCm/HIP source names and APIs.
It does not call Qwen kernels or share Qwen tensor layouts, dispatch policies,
or mutable state.

## Integration Boundary

The host side is the Rust crate `gufo-deepseek-v4-flash` (`src/`): GGUF and
model data, tokenizer, chat template, weights, the ROCm graph executor,
request sessions, sampling, DSpark, snapshots and the serving runner, ported
from DS4's C++ runtime bit for bit ([relation to Gufo](../../../docs/development/PARITY.md)). The C++ runtime and its
`engine.hpp` API are gone; the parity fixtures were recorded against them
(`tests/reference/ds4_ref_dump.cpp`, built against a Gufo v0.23.0
checkout; `tests/fixtures/forward.json` and `chat_template.json` again
against v0.34.0).

- `kernels/rocm` owns every DeepSeek numerical kernel and ROCm dispatch rule,
  behind the C ABI of `resident_api.h`, which the kernel crate
  `gufo-deepseek-v4-flash-kernels` binds.
- `src` owns the host code and calls the kernels only through that ABI.

The model package intentionally duplicates numerical code instead of calling
Qwen kernels. A DeepSeek kernel change must not alter another model's output or
performance.

The standalone distributed, tensor-parallel, SSD weight streaming, multi-GPU
placement, CPU reference graph, MTP, steering, and DS4 frontend
implementations are not built or shipped. The production runtime has one
single-device resident ROCm route and one authoritative state layout.

## Gufo v0.34.0

The model package follows Gufo v0.34.0 (`2845939b`) for these upstream
changes; kernels are verbatim from that tree (host launch code aside, which
the adapters of `kernels/rocm/launch.hip.hpp` replace):

- #1065: float metadata compares within a relative 1e-6 of the constant.
- #946: `serve` without `--context` serves the GGUF's native context.
- #691: caller text that spells a control token stays text in chat prompts.
- #1045: the Q8 to F16 weight copies are registered at load and built in
  one pass, all or none.
- #897: decode producers write the Q8 forms of their rows, the query/KV
  norm, rotation, FP8 rounding and raw-cache store run fused, both
  compressors of a layer update in one launch, decode attention takes two
  launches, the F16 decode GEMVs read the row directly, the indexer scores
  32 keys per block, the IQ2 gate/up prefetches, whole compressor windows of
  unaligned resumed prefill pool in one replay; the core top-p sampler.
- #1062: eight F16 weight families keep padded rows, every F16 route takes
  the row stride; seeded indexer top-k to 65,536 keys; the router's
  thread-per-expert form; the HC split norm over sixteen blocks.
- #1106: the HC row norm folds into the mix projection; the Q8 HC-expand
  epilogue spreads over four lanes.
- #1105: DSpark verification projects both compressor pairs row by row with
  decode's pair kernel, so verified rows store the compressor state plain
  decoding stores (`tests/dspark_verify.rs`); the unused prompt-width
  hipBLAS pair route is gone.
- #1070: `ds4.target` gates on the official continuations of the pinned
  target file instead of the antirez/ds4 trajectory; wider 32-token
  conversational prefill limits; served DSpark compared with autoregressive
  serving.

- #1080: beside decoders, a prompt pass splits into up to 16 layer groups
  (profile: the full prefill pass, decode width 8). The pass returns
  between groups instead of calling back (`Session::begin_sync`,
  `resume_sync`, `Graph::run_prompt_pass`); while it waits, its workspace
  is parked in the engine and the sessions sharing it decode, batched and
  with DSpark, through a small decode workspace (C++'s re-binding).

- #1003, #1026: serving continues through the component cache
  (`src/continuation.rs`, C++'s layout, metadata bytes and identity, so the
  two share a disk cache directory): the tokens and the compressed
  attention and indexer rows are append rows that checkpoints inherit chunk
  by chunk; logits, metadata, per-layer windows and compressor frontiers
  and the DSpark windows stay private. The runner guards rows before every
  write (C++'s session hooks) and has no snapshot path left; the session
  payload (`Session::save_snapshot`) remains for the fixtures.

## Gufo v0.39.0

The kernels follow Gufo v0.39.0 for these changes:

- #1342: the IQ2_XXS gate and MoE kernels fold the seven sign bits with
  their parity (`v ^ (parity(v) << 7)`) instead of reading the
  `hip_ksigns_iq2xs` table, which held exactly that for each of its 128
  entries.
- #1406: the vendored MMQ tier keeps only what the runtime calls (dense
  Q8_0 and the paired IQ2_XXS MoE matmuls): `ds4_mmq_d2r`, `mmvq`, the
  plain Q8_1 and FP4 quantizers, `ds4_pool_get_stream` and the
  `ds4_hip_q8_fold_take_q81` stub are gone, as is the C ABI of the routes
  that used them. The profiling and trace hooks the commit removed from the
  C++ runtime were never ported.

## Update Policy

When updating the imported engine:

1. Record the new immutable upstream commit.
2. Import only code exercised by the single-device ROCm route for the
   supported artifact.
3. Preserve the ROCm-only source and naming contract.
4. Reapply model-private changes inside this directory, never in Qwen code;
   host changes go into the Rust crate.
5. Run the DeepSeek model tests (`tools/ds4/check.py`), the fast hardware
   suite, and the canonical gate before recording new performance.
