# NemoChonk Nano 95B-A7B: checks

The engine, the MTP head's drafts, the vision encoder and the serving runner
run in Rust; the device code is Gufo v0.44.0's
([UPSTREAM](../../../../src/models/nemochonk_nano/UPSTREAM.md)). The C++
reference programs live in
[`src/models/nemochonk_nano/tests/reference`](../../../../src/models/nemochonk_nano/tests/reference);
`build.sh UPSTREAM PROGRAM...` builds them, and Gufo's own tools, against a
v0.44.0 tree with its release preset. Every comparison is of bits: tokens,
hashes of logits, session states, pixels and encoder rows.

The tests read `GUFO_NEMOCHONK_NANO_MODEL` (the first of the two UD-Q4_K_XL
shards), `GUFO_NEMOCHONK_NANO_MTP_MODEL`, `GUFO_NEMOCHONK_NANO_MMPROJ` and
`GUFO_NEMOCHONK_NANO_FIXTURES`, the directory of the recorded fixtures
([recording](#recording-the-fixtures)). A missing one fails.

## Host

- `probe.rs`: the configuration and the tensors the loader binds, and what
  it refuses, on generated GGUF headers.
- `text.rs`: the chat template against Gufo's goldens, reasoning efforts,
  tool rounds, response formats, image placement, and the tool dialect's
  whole and streamed calls.
- The library's tests: the image preprocessing and its caches, the prompts'
  image identity, the drafts' lookup.
- `text_model.rs`: the released vocabulary's token ids equal those of Gufo's
  tokenizer tool on 13 texts, from CJK to invalid UTF-8, with and without
  control tokens.
- `weights_model.rs`: every tensor of the released files is bound, and no
  other is left.

```sh
cargo test -p gufo-nemochonk-nano
cargo test -p gufo-nemochonk-nano --features models --test text_model --test weights_model
```

## Kernels

The launchers keep the extents they declare (`extents.rs`):

```sh
cargo test --profile gpu-test -p gufo-nemochonk-nano-kernels --features gpu
```

## Engine, drafts, runner and images

- `engine_model.rs`: the calls of `engine_dump.cpp`: every row of a prompt
  pass, greedy steps, drafts of the MTP head with verifications and their
  rollback, branched verifications, batches of sessions, captures inside a
  wide pass, input rows in place of embeddings, and a context past the
  sparse attention's 2,048 keys. A cancelled pass leaves a session that only
  a reset revives.
- `rounds.rs`: the runner's rounds with drafts, step for step those of
  `rounds_dump.cpp` in 14 scenarios: greedy, sampled, filtered, penalized
  and observed requests, texts that repeat, the end of the context, and two
  or three requests together. Tokens, drafts, kept drafts, log
  probabilities and random states are equal. Greedy requests emit the same
  tokens in one-token steps, also under a grammar.
- `vision_model.rs`: what `vision_dump.cpp` makes of 13 synthetic images
  from 1 x 1 to 4,000 x 3,000 pixels and of PNG, JPEG and WebP files
  (transparent, palette, gray, rotated by EXIF): the pixels, the encoder's
  input and its rows; then four prompts with images, their tokens and image
  positions, and the answers with MTP. Prefills that pause between layer
  groups answer the same.
- `conformance.rs`: the engine through the host's conformance checks
  (`gufo-engine-runner`, feature `testing`), without and with the MTP head:
  checkpoints of 3, 1,031 and 5,000 tokens restore to the same components,
  frontier and greedy tokens; prefills in four and eight layer groups equal
  unsplit ones; four sessions decoding together emit what each emits alone.

Each test binary loads the model by itself, so run one at a time:

```sh
cargo test --profile gpu-test -p gufo-nemochonk-nano --features gpu,models \
  --test engine_model --test rounds --test vision_model --test conformance \
  -- --test-threads 1
```

## Recording the fixtures

```sh
cd <a scratch directory>
R=<rusty-gufo>/src/models/nemochonk_nano/tests/reference
$R/build.sh <gufo v0.44.0> nemochonk_tokenize_tool engine_dump rounds_dump vision_dump
./engine_dump "$MODEL" "$MTP" "$FIXTURES/engine/ids.txt" "$FIXTURES/engine"
./rounds_dump "$MODEL" "$MTP" "$FIXTURES/engine/ids.txt" "$FIXTURES/engine/rounds.txt"
./vision_dump "$MODEL" "$MTP" "$MMPROJ" "$FIXTURES/vision/images" "$FIXTURES/vision/vision.txt"
```

`engine/ids.txt` holds token ids of any long text, one per line, at least
72,000; `vision/images` at least three PNG, JPEG or WebP files. Every file
of `tokenizer` is a text (`NAME.txt`) with the ids the tool prints for it
(`NAME.ids`, and `NAME.no-special.ids` with `--no-special`).

## Results

2026-12-23, gfx1151, ROCm 10.1, on the revision of the
[model page](../../../models/nemochonk-nano/README.md):

- Against the fixtures recorded from Gufo v0.44.0's C++ build, every test
  above passes.
- One earlier run of `engine_model`'s `batches_match_cpp` failed: from the
  first joint step on, the third of three sessions (a 2,500-token prompt)
  had another recurrent state in block 2 and in the blocks after it, while
  blocks 0 and 1 and the other two sessions kept their bits. It has not come
  back in 11 further runs of the test or in 257 repetitions of the
  scenario, alone, beside other GPU processes and with a 70,000-token
  session, and its cause is not known. A failure here is worth keeping with
  its output.
- Against Gufo v0.44.0's release binary: `gufo prompt` and `gufo chat` with
  greedy and seeded sampling, reasoning efforts and MTP print the same
  standard output.
- `gufo serve llm` with images, without and with MTP: reasoning efforts,
  sampling presets, penalties, tools, JSON schemas, logprobs, retained and
  repeated prompts, two and four requests at once and a 72,000-token
  prompt give the same replies, token counts and bits of every log
  probability; `tools/serving/serve-diff.py` finds the same replies in its
  87 steps, and each server restores the other's disk cache.
- The functional suites of `nemochonk-nano/off` and `nemochonk-nano/mtp`
  ([functional tests](../../../../tests/functional/README.md)) pass.
