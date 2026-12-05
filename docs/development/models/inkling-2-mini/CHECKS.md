# Inkling 2 Mini: checks

The engine, drafters, vision encoder and serving runner run in Rust; the
device code is Gufo v0.39.0's ([UPSTREAM](../../../../src/models/inkling2/UPSTREAM.md)).
The C++ reference programs live in
[`src/models/inkling2/tests/reference`](../../../../src/models/inkling2/tests/reference)
(`build.sh` builds them against a v0.39.0 tree with its release preset):
Gufo's own teacher-forcing oracle (`tests/oracle/oracle.cpp`), `greedy.cpp`
and `vision_dump.cpp`.

## Host

The tokenizer, chat template, tool dialect and stream decoder against Gufo's
goldens (`text.rs`; `text_model.rs` with the released GGUF's tokenizer), the
probe, the weights' layout and the DSpark width policy (`dspark_policy.rs`,
bit-identical to the C++ policy over 200,000 random operations):

```sh
cargo test -p gufo-inkling2
cargo test -p gufo-inkling2 --features models --test text_model
```

## Kernels

The kernel crate's launchers keep Gufo's extents (`extents.rs`); the DSpark
head and the DFlash2 kernels against Gufo's kernel tests (`dspark_head.rs`,
`dflash2_kernels.rs`):

```sh
cargo test --profile gpu-test -p gufo-inkling2-kernels --features gpu
```

## Engine, cache, drafters and vision

With `GUFO_INKLING2_MODEL`, `GUFO_INKLING2_MMPROJ`,
`GUFO_INKLING2_DSPARK_MODEL` naming the files and the C++ fixtures in
`GUFO_INKLING2_ORACLE`, `GUFO_INKLING2_GREEDY` and `GUFO_INKLING2_VISION`:

- `engine_model.rs`: greedy tokens and the oracle's teacher-forced dumps
  (prefill, one-token decodes, the first row after each visit) equal the
  C++ build's; batched decodes, verification rows and cancellation keep the
  C++ engine's invariants.
- `cache_model.rs` (`tests/cache/cache_test.cpp`): chunk invariance,
  capture and restore through the host's inventory adapter (rows in
  256-row pieces, also from inside the guard of a prefill step), layered
  and nested paused prefills, in-pass checkpoints.
- `conformance.rs`: the engine through the host's conformance checks
  (`gufo-engine-runner`, feature `testing`), without a drafter, with DSpark
  and with DFlash2 (`GUFO_INKLING2_DFLASH_MODEL`): checkpoints of 3, 1,031,
  4,700 and 9,000 tokens (the last past the window rings' first lap)
  restore to the same components, frontier and greedy tokens, also from the
  global rows the adapter lends; a prefill in four layer groups equals an
  unsplit one; four sessions decoding together emit what each emits alone.
- `spec_model.rs` (`tests/spec/spec_test.cpp`): verification rows equal
  one-token decoding; speculative decoding equals plain decoding; batched
  proposals and verification equal lone ones.
- `vision_model.rs`: the encoder's rows equal the C++ rows bit for bit for
  every dump; the prompt path hands each prefill chunk its rows.
- `dspark_model.rs` (`GUFO_INKLING2_DSPARK_MODEL` the DSpark GGUF): mixed
  batches propose what each request proposes alone, `More` stops where it
  should, and a greedy request in a coupled batch drafts through the dense
  head what its sketch route drafts alone (#1500's promise, on real
  weights).
- `dflash2_model.rs` (`GUFO_INKLING2_DFLASH_MODEL`): speculative decoding
  with DFlash2 equals plain decoding; batches equal lone proposals; the
  Q8_0 head path; `More`.

```sh
cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models \
  --test engine_model --test cache_model --test conformance --test spec_model \
  --test vision_model --test dspark_model --test dflash2_model
```

## Results

2026-12-03, gfx1151, ROCm 10.1, against fixtures recorded from Gufo v0.39.0's
C++ build on the revisions of the [model page](../../../models/inkling-2-mini/README.md):

- Launch extents: all 132 launchers within their declared extents; the
  DSpark head and DFlash2 kernel tests pass.
- `engine_model`: greedy tokens (2,600-token prompt, 128 steps) equal the
  C++ engine's; the oracle's prefill, one-token decodes and the first row
  after each of the 48 visits are bit-identical (logits and top-64 order).
- `cache_model`: run-to-run noise is zero, so every comparison is
  bit-exact; 21 chunkings and two prefix restores equal one prefill; capture
  and restore (fresh and used slot), in-pass checkpoints (7 boundaries) and
  layered prefills pass.
- `vision_model`: the encoder's rows of every dump (WebP lossless and
  lossy, synthetic 640x480 and 2600x2600, 1024x768 at low detail) are
  bit-identical to the C++ rows.
- `spec_model`, `dspark_model`, `dflash2_model`: all pass.
- Serving: ten greedy requests (thinking on and off, streaming, WebP and
  PNG images at both details, required and automatic tool calls, a JSON
  schema, a multi-turn chat) give the C++ server's replies, reasoning, calls
  and token counts (`gufo serve llm --mmproj`, AR).
- Sampled serving: eight seeded requests at temperature 0.8 (plain, with
  logprobs, top-k, top-p and min-p) give the C++ server's tokens and
  logprobs, one after another and all at once (`--sessions 8`, one batched
  step), with AR, DFlash2 and DSpark.
