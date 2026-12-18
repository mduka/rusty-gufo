# Qwen3.8 27B: checks

Run only the affected [model suite](../../../../tools/qwen27b/check.py):

```sh
python3 tools/qwen27b/check.py fast
python3 tools/qwen27b/check.py kernels
python3 tools/qwen27b/check.py serving --model "$MODEL" --dflash-model "$DRAFT"
python3 tools/qwen27b/check.py model --model "$MODEL" --mtp-model "$MTP" \
  --dflash-model "$DRAFT" --mmproj "$MMPROJ"
```

The comparison against a BF16 reference GGUF (Gufo's
[quantization comparison](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-27b/QUALITY.md#quantization-comparison)) ran in the C++ test
`qwen27b_target_test`, which a Gufo v0.34.0 checkout keeps, on the
UD-Q8_K_XL and on the UD-Q4_K_XL of revision `4ca72078`, which Unsloth has
since replaced by `ce331efc` (Gufo #1167). The Rust engine reproduces the C++
logits bit for bit, so the recorded result stands for those files.

The 27B's decode, prefill, session, MTP and DFlash2 fixtures
(`src/models/qwen35/tests/fixtures`) come from Gufo v0.42.0's C++ build with
ROCm 10.1, on the UD-Q4_K_XL of `ce331efc` and the UD-Q8_K_XL of
`4ca72078`; each names its source. Against the v0.34.0 fixtures they
replace, the logits of decode steps from position 128 on changed with
#1912's matrix-core attention (the decode fixture's later steps and the
steps generated after each long prompt); the tokens, the prompts' own
logits and the session, MTP and DFlash2 fixtures did not.

[Draft oracle](../../../../tools/qwen27b/dflash_reference.py),
[vision oracle](../../../../tools/qwen27b/vision_reference.py) and
[vision serving checks](../../../../tools/qwen27b/vision_check.py) retain source
pins and compare operators, full logits, RNG, image/state isolation and replay.
Full logits stay outside Git. A missing-weight skip is not a pass.

## Draft lookup, penalties and verification schedules

Draft probabilities change where the request has numeric penalties or the
draft copies its prompt history; the target distribution, p/q acceptance and
residual correction do not. The Rust checks:

- Prompt lookup (`src/models/qwen35/tests/dflash.rs`): greedy copies open
  after 12 matching tokens only once adaptive neural acceptance has dropped,
  after 24 under the fixed policy, and replay after memory and persistent
  restore. Sampled copies need 24 generated tokens, report point mass and
  consume no draft RNG; a continuation crossing `<|im_end|>` selects an
  earlier source, while real thinking and tool tokens stay copyable. A new
  request cannot resume the previous answer's copy, a v3 payload restores
  without lookup state, and lookup positions beyond the restored history are
  refused. The shared index's source filter and resume requirement have
  their own tests (`gufo_core::prompt_lookup`); Flash-Next's default source
  selection is unchanged.
- Penalized cohorts: two to eight sessions at distinct positions,
  temperatures and fixed/adaptive policies, with repeat, frequency and
  presence penalties, keep each session's tokens, selector probabilities,
  draws and persistent state byte for byte against drafting alone, and some
  of them draft through the draft vocabulary.
- Draft vocabulary: blocks of two to eight sessions over the full head,
  every session's prefix-plus-table head or a mix equal each session's own
  block bit for bit (`src/models/qwen35/tests/dflash.rs`); the selector over
  the prefix and a table, gathered from full rows or scored on its own with
  empty slots, selects what the full-vocabulary selector selects with every
  other ID at -inf (`src/models/qwen/kernels/tests/dflash.rs`); the table's
  miss window and capacity follow `qwen_draft_vocab_test.cpp`
  (`src/models/qwen/src/draft_vocab.rs`).
- Wide verification (`src/models/qwen35/tests/verify.rs`): one pass of 64,
  20 and 9 rows behind 100 and 2,000 prompt tokens gives every row the
  predictions, logits and target features of consecutive eight-row
  verifications bit for bit, and decoding after keeping 1 to 63 rows equals
  decoding after the same cut-back ordinary verifications.
- Draft q (`src/models/qwen35/tests/sampling.rs`): eight penalty policies,
  including repeat-window expiry and negative penalties, match an
  independent CPU distribution conditional on the earlier drafts, and every
  draft lies inside its reported CDF. Bounded top-k candidates equal the
  full GPU sort and an independent stable CPU order for vocabularies of
  1,023 to 248,320 tokens, top counts 1 to 64, ties, signed zeros and
  nonfinite logits.
- Verification attention (`src/models/qwen/kernels/tests/attention.rs`): 1
  to 10 rows behind 100 to 3,000 cached tokens, below, across and beyond
  the 128-position split-K threshold, equal one decode per row bit for bit.
  From 128 positions decode and verification run on the matrix cores (Gufo
  #1912): for six (the 27B's 24/4) and eight (16/2) query heads per KV head,
  one to eleven rows at one and many key partitions, on both sides of a
  partition-size step and with peaked attention, every row equals the same
  position decoded alone over a cache holding other values past it, bit for
  bit, and each head agrees with an FP64 reference to FP16 precision
  (upstream `wmma_decode_ops_test.cpp`). The decode kernels, and the tiled
  and WMMA prefill attention, which take their scale from the head size
  since Gufo #1921, have the ISA of the C++ v0.42.0 build.
- Verification projections (`src/models/qwen/kernels/tests/small_batch.rs`):
  five-token IQ4_XS and three/four/eight-token Q4_K rows on the 27B gate/up
  and down shapes equal the decode GEMV byte for byte, with no write past
  their rows.
- Final prefill tile (`src/models/qwen35/tests/prefill.rs`, kernel test
  `attention.rs`): logits and continued cache state equal a forced
  full-layer capture for 2,048 rows at depth 0 and 1,025 rows behind 8,192
  cached tokens, with and without DFlash2 taps; the WMMA attention's
  retained rows equal the full call's bytes across packed head groups, and
  skipped rows stay untouched. The DFlash2 step fixtures hold.

The vision encoder's 29 stages, from the patches through its 27 blocks to the
embedding, equal Gufo v0.35.0's bit for bit, its fused attention (Gufo #1236)
included (`src/models/qwen35/tests/vision.rs` with `GUFO_VISION_DUMP` naming a
dump of `src/models/qwen/tests/reference/cpp_vision_dump.cpp`), and the fused
kernel has the ISA of the C++ v0.35.0 build.

The FP16 prefill GEMM (`src/models/qwen/hip/kernels/prefill_fp16.hip`) keeps
each A fragment in a struct of its own, as Gufo 0.39.0 does (#1410), so that
clang 24 does not extract the fragments from one wide vector; each WMMA takes
the operands it took before. Not rerun on the device since.

Snapshots keep only the images their context consumed, so a request that
appends an image restores the earlier checkpoint
(`src/models/qwen/src/vision/prompt.rs`). A prefill cancellation check that
never fires keeps the logits bit for bit; one that fires inside the layer
stack stops the prefill, and the reset session prefills exactly again
(`src/models/qwen35/tests/prefill.rs`).

Prefill rollback, as Gufo 0.34.0's (`CheckPrefillCancellation`), on the 27B
and the dense 0.8B:

- `tests/prefill.rs`: a step pinned at its start, which reads one recurrent
  buffer and writes the other, gives the token, logits and KV, conv and
  DeltaNet bytes of the same step in place, and so does a decode step after
  it, for 129 and 2,000 rows (the FP16 half prefill) from position 0 and
  behind 37 rows; a cancellation at the step's entry or inside its layer
  stack rolls back to the bytes before it.
- `tests/component_adapter.rs`: through the host's runner and inventory
  adapter, with AR and DFlash2, a 129-token step cancelled at its entry,
  inside its layer stack or while it waits between layer groups returns
  every component to its bytes from before the step, also with a pending
  token the step's first token does not match; run again, it leaves the
  bytes and the continuation of a slot that never saw the cancellation.
- `tests/layered_prefill.rs`: through the serving pool, a request cancelled
  between layer groups of its second 4,096-token pass keeps the first, and
  the prompt sent again continues there with the tokens and log
  probabilities of an uncancelled run, as does the kept prompt alone
  (`check_prefill_cancellation`).

The engine under the host's runner, AR and with DFlash2
(`tests/conformance.rs`, `GUFO_QWEN27B_MODEL` and `GUFO_QWEN27B_DFLASH`,
both required): checkpoints of 3, 1,031 and 4,700 tokens round-trip through
the inventory adapter, a 4,700-token prefill in four layer groups equals the
unsplit one, and four states decoding together emit what each emits alone
(`gufo_engine_runner::testing::conformance`); a greedy request under a JSON
schema emits the same tokens in wide steps, DFlash2's drafts and the
grammar's forced tokens verified in one pass, as in one-token steps
(`check_constrained_steps`, Gufo #1780). `tests/component_adapter.rs`
restores checkpoints at an inner boundary and at the prompt's end, with rows
copied or borrowed from the live slot, into fresh and used slots, also on the
copy engine, and continues with the tokens and log probabilities of the
uninterrupted run.

The disk cache's compatibility identity equals Gufo v0.43.0's goldens
(v0.42.0's) byte for byte (`src/models/qwen35/src/runner.rs`, goldens of
`continuation_identity_test.cpp` in `tests/fixtures/continuation_identity`).
Its `decode_attention` line (Gufo #1912) makes stored caches of the 27B and
of dense Qwen3.5 from earlier versions miss.

Text adapters (`tests/text_lora.rs`, the essentials of Gufo's
`text_lora_test.cpp`, Gufo #1536, #1978, #2036, #2037, #2070): two generated
adapters over all 496 declared sites (the mixer inputs and output, the FFN
gate, up and down) at ranks around the four-wide chunk change the prefill
and decode logits; batched decode and batched verification give each lane
its own bits, and stock lanes beside adapted ones are refused; an ablation
vector on every layer runs the captured decode step with its terms fused,
repeatably, and another coefficient captures the step anew; stock is stock
again afterwards; and the host's runner resets a populated slot whose
selection changes (`check_text_lora`). The shared low-rank and steering
kernels (gufo-lora against FP64 references, every tile size, the extents)
and the Qwen kernels of the adapted route (`swiglu_primal`,
`steering_norm`) have tests of their own. The K/V takes demand-mapped state
pages, so run the model's test with someone at the machine:

```sh
cargo test --profile gpu-test -p gufo-qwen35 --features gpu --test text_lora
cargo test --profile gpu-test -p gufo-lora-kernels --features gpu
cargo test --profile gpu-test -p gufo-lora --features gpu
cargo test --profile gpu-test -p gufo-qwen-kernels --features gpu \
  --test swiglu_primal --test steering_norm
```

In-pass prompt checkpoints, as Gufo 0.35.0's (`PrefillThrough`, Gufo #1224):

- `tests/in_pass.rs`, with AR and DFlash2, through the host's runner: a step
  of 2,558 tokens that ends a pass at 2,048 and 2,553 captures at each
  boundary, component by component, the bytes of a step that ends there,
  and its frontier and the greedy tokens after it equal those of the split
  steps; its five layer groups yield four times across the passes. A
  restored capture continues alike. A cancelled first pass rolls the step
  back, and a cancelled step keeps the token its frontier published, which
  a step of its own replays. Claims follow Gufo's rule: a boundary at most
  one 512-row unit before the end of a step of more than one unit, and none
  for a step that replays a published token. The host checks the claim
  again when a step begins, so Gufo's unclaimed five-row first pass is not
  run. A cancellation after a boundary does not stop the step: Gufo's step
  kept the passes before a cancelled later one, which a step of the host
  cannot report, so the passes after a boundary run without the request's
  cancellation check (at most one 512-row unit).
- `src/prefill_groups.rs`: the layer groups' placement over passes of
  different cost equals Gufo's `prefill_groups_test.cpp`, and the runner's
  unit is the scheduler's.
- `src/serving/tests/component_text_cache.rs`: a step whose later pass is
  cancelled keeps the prompt target it stopped at
  (`in_pass_prompt_target_survives_a_cancelled_later_pass`).
