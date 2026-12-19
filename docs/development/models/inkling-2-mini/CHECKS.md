# Inkling 2 Mini: checks

The engine, drafter, vision encoder and serving runner run in Rust; the
device code is Gufo v0.43.0's: v0.40.0 removed the DSpark drafter (#1573)
and changed the prefill's arithmetic (#1589), v0.43.0 fuses steering vectors
into the post-convolutions (#2070), which stock steps call without them
([UPSTREAM](../../../../src/models/inkling2/UPSTREAM.md)).
The C++ reference programs live in
[`src/models/inkling2/tests/reference`](../../../../src/models/inkling2/tests/reference)
(`build.sh` builds them against a v0.43.0 tree with its release preset,
the tree the fixtures in use come from; see [Results](#results)):
Gufo's own teacher-forcing oracle (`tests/oracle/oracle.cpp`), `greedy.cpp`
and `vision_dump.cpp`.

## Host

The tokenizer, chat template, tool dialect and stream decoder against Gufo's
goldens (`text.rs`; `text_model.rs` with the released GGUF's tokenizer), the
probe, the weights' layout and the draft width policy (`draft_policy.rs`,
bit-identical to the C++ policy over 200,000 random operations):

```sh
cargo test -p gufo-inkling2
cargo test -p gufo-inkling2 --features models --test text_model
```

## Kernels

The kernel crate's launchers keep Gufo's extents (`extents.rs`); the DFlash2
kernels against Gufo's kernel tests (`dflash2_kernels.rs`):

```sh
cargo test --profile gpu-test -p gufo-inkling2-kernels --features gpu
```

Gufo #1618 (v0.41.0) widens Q8_0 sink and convolution projections to F32 at
load (`pad_rows_to_f32`, probed with Q8_0 rows too), so a GGUF from
llama.cpp's converter, which writes them as Q8_0, decodes sessions in
batches as one with BF16 ones does. Unsloth's GGUF stores them as BF16: its
path and fixtures do not change.

Routed down updates over the prefill's MoE route (`route_lora.rs`, Gufo
#1964) equal gufo-lora's launcher on the same rows in pair order, bit for
bit:

```sh
cargo test --profile gpu-test -p gufo-inkling2 --features gpu --test route_lora
```

## Engine, cache, drafter and vision

With `GUFO_INKLING2_MODEL`, `GUFO_INKLING2_MMPROJ`,
`GUFO_INKLING2_DFLASH_MODEL` naming the files and the C++ fixtures in
`GUFO_INKLING2_ORACLE`, `GUFO_INKLING2_GREEDY` and `GUFO_INKLING2_VISION`:

- `engine_model.rs`: greedy tokens and the oracle's teacher-forced dumps
  (prefill, one-token decodes, the first row after each visit) equal the
  C++ build's; batched decodes, verification rows and cancellation keep the
  C++ engine's invariants.
- `cache_model.rs` (`tests/cache/cache_test.cpp`): chunk invariance,
  capture and restore through the host's inventory adapter (rows in
  256-row pieces, also from inside the guard of a prefill step, on the
  streams of its transfer pool), layered and nested paused prefills,
  in-pass checkpoints, also of prefills under an expert adapter and under
  a fused ablation vector (Gufo #1964, #2070).
- `conformance.rs`: the engine through the host's conformance checks
  (`gufo-engine-runner`, feature `testing`), without a drafter and with
  DFlash2: checkpoints of 3, 1,031,
  4,700 and 9,000 tokens (the last past the window rings' first lap)
  restore to the same components, frontier and greedy tokens, also from the
  global rows the adapter lends; a prefill in four layer groups equals an
  unsplit one; four sessions decoding together emit what each emits alone.
- `spec_model.rs` (`tests/spec/spec_test.cpp`): verification rows equal
  one-token decoding; speculative decoding equals plain decoding; batched
  proposals and verification equal lone ones. Its ignored
  `generic_expert_prefill_equals_regenerated_loop_messages` (Gufo #1534's
  `--generic-loop`) needs `GUFO_INKLING2_GENERIC_LOOP_MODEL`: a copy of
  the GGUF whose blocks 10 and 20 exchanged the names of their
  `ffn_down_exps.weight`, with block 10's `ffn_down_exps.scale` renamed to
  block 20's (equal lengths: only header bytes change). Core layer 10 then
  takes the generic expert kernels, and an unpaused prefill must equal one
  paused after every visit. Run it alone
  (`--test spec_model -- --ignored`), as it loads its own engine.
- `vision_model.rs`: the encoder's rows equal the C++ rows bit for bit for
  every dump; the prompt path hands each prefill chunk its rows.
- `dflash2_model.rs`: speculative decoding
  with DFlash2 equals plain decoding; batches equal lone proposals; the
  Q8_0 head path; `More`.
- `text_lora.rs` (`text_lora_test.cpp` and the greedy runs of
  `dflash2_lora_test.cpp`; Gufo #1537, #1964, #1978, #2070): generated
  adapters over all 49 sites and an ablation vector change the prefill and
  decode logits repeatably; adapted batched decodes and verification rows
  equal lone decodes; prefills split at 511 or 512 tokens equal one call,
  stock, adapted and steered; sessions of different selections share no
  step;
  greedy DFlash2 under the adapters equals adapted decoding; steering alone
  runs the captured step with its terms fused, captured anew for another
  coefficient; stock logits return without the adapters; the runner passes
  the host's text adapter checks.

```sh
cargo test --profile gpu-test -p gufo-inkling2 --features gpu,models \
  --test engine_model --test cache_model --test conformance --test spec_model \
  --test vision_model --test dflash2_model --test text_lora
```

## Results

2026-12-18, gfx1151, ROCm 10.1, against fixtures recorded from Gufo
v0.43.0's C++ build, which equal the engine fixtures of v0.40.0 and the
vision dumps of v0.39.0 byte for byte, so v0.41.0 to v0.43.0 leave
Unsloth's GGUF where it was: the kernel crates (`gufo-lora-kernels`,
`gufo-inkling2-kernels`), gufo-lora's tests, `route_lora`,
`text_lora`, `cache_model` (with the adapted and steered in-pass
checkpoints), the library tests, `conformance`, `dflash2_model`,
`draft_policy`, `probe`, `spec_model`, `text_model`, `text`,
`weights_model`, `engine_model` and `vision_model` pass.

2026-12-19, against Gufo v0.43.0's release binary: `gufo prompt -s 42`, with
and without `--lora`, prints the C++ build's standard output. Both keep the
command line's sampling, greedy without `--temperature`: the model registers
no sampling defaults for `prompt` and `chat`.

Gufo #1589 changed the prefill's arithmetic (F16 copies of the finished
blocks, the messages and the expert rows, BF16 WMMA controllers, one-exp
tanh and SITU); the vision encoder did not change. The results below are
older, before #1589.

2026-12-03, gfx1151, ROCm 10.1, against fixtures recorded from Gufo v0.39.0's
C++ build on the revisions of the [model page](../../../models/inkling-2-mini/README.md),
before the DSpark drafter's removal (its checks are gone since):

- Launch extents: all 132 launchers within their declared extents (115
  since); the DSpark head and DFlash2 kernel tests pass.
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
