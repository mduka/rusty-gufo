# Qwen3.8 Flash-Next: checks

The engine runs in Rust, on the `qwen4exp` engine it shares with
[Qwen4 35B-A3B](../qwen4-35b-a3b/CHECKS.md) (`gufo-qwen4exp`,
`src/families/qwen/qwen4exp_engine`, Gufo #1628). Its session, batch,
sampling, prefill, snapshot and serving checks live in
[`src/models/qwen38_flash_next/tests`](../../../../src/models/qwen38_flash_next/tests)
(`quality.rs`, `serving.rs`, `snapshot.rs`; `GUFO_FLASH_NEXT_QUALITY=batch`,
`prefill`, `cache` or `replay` selects a part of `quality.rs`), the engine's
unit checks (metadata at both geometries, n-gram hashing, reads and each
sequence's row counts, the MTP policy and proposal sampling, greedy
copies from the prompt's numbered lines (Gufo #2140), the routed batch's
report of non-finite router logits) next to its code. On the device,
the executor's `invalid_routing`
check (Gufo #1596's `--invalid-router-only`, on the artifact) refuses a
prefill whose first router holds a NaN before the expert GEMMs, returns from
it with no n-gram read pending, and the next prefill equals the controls bit
for bit; a routed batch whose last token alone has non-finite router logits
is refused too. In-pass prompt checkpoints (`checkpoint.rs`) equal passes
ending at their boundaries: one near a pass end, behind tails the selection
block alignment lengthens, and without device headroom for their storage;
with `--ignored` also several deep inside long passes at 32K context
(`CheckDeepPrefillCheckpoints`). One shape of
`in_pass_checkpoint_covers_every_shape` fails in both modes, as the same
shape of Gufo v0.42.0's `qwen38_flash_next_snapshot_test` does: a
2,051-token pass after a 4,095-token warm prefix, with its checkpoint seven
tokens before the end, gives other final logits than passes split at the
checkpoint. The checkpoint lies a multiple of four rows past the pass's
first sparse query, so the pass keeps its one attention launch (Gufo #1829);
with a launch per segment, as before Gufo #1829, every shape is bit-equal.
After a 4,096-token prefix the same shape is bit-equal too: only a pass that
starts off the four-token grid differs, and the server's prompt checkpoints,
on the grid or at the prompt's end, never take the single launch there.
The test stays as Gufo's until Gufo fixes it
([open work](../../PARITY.md#open-work)). Capacity-limited serving steps
from an unaligned frontier end on the selection block (`prefill_steps.rs`,
`CheckUnalignedContinuationPasses`). Batched chains, also wider than one
vector tile, equal their sessions' own forwards (`batch.rs`), through Gufo
#2018's and #2035's batched launches before the indexer's token budget and
past it, where the batched attention must have run, also with
separate attention projections, which a model file whose Q/K/V are not all
Q8_0 keeps (the stacked rows split for the test); three sessions draft
through an MTP block with separate projections in batches as in their own
steps, and its batched catch-up runs (the engine's library test
`separate_mtp_projections`, the shared drafter's rows split). Both batches
refused separate projections before, so every batch of such a model fell
back to one session at a time. A wide copy verification
(`wide_verification.rs`, the engine's part of Gufo's
`wide_verification_test`, on the model) gives every row of chains of 9 to 64
tokens the bits of consecutive verifications of at most eight, from short
prompts, across the indexer's token budget and past it; a rollback to any
kept prefix leaves their state, snapshot payload and next logits, and the
device selections of greedy, penalized and sampled rows equal the full rows'.
Requests that repeat a passage of their prompt, with MTP and with DFlash2,
verify it wide and decode the greedy tokens, plain and penalized, they decode
at the ordinary width. Compact sampled
verification under a grammar decides each row as its full row does
(`grammar_verification.rs`, on the model's rows; `verification.rs`, on
synthetic ones):

```sh
cargo test -p gufo-qwen4exp --lib
cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib invalid_routing::flash_next
cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib separate_mtp_projections
cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu \
  --test batch --test wide_verification
cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu \
  --test quality --test serving --test snapshot --test checkpoint -- --ignored --nocapture
```

The host's runner serves the engine of the extension API's LLM contract
(the engine's `src/llm_engine.rs`, with this model's traits). Its inventory
keeps C++'s component layout, metadata and compatibility identity (the
engine's `src/continuation.rs`; its unit checks, a unit
check of the inventory against the layout, and `continuation_identity.rs`
against C++'s goldens of v0.44.0): pooled indexer rows count the blocks
every pass completes, the raw indexer rows at most one incomplete block
(Gufo #2151), and the draft block's rows lag the trunk, the raw indexer
rings and the draft residual are assembled from pieces. On the artifact, `component_adapter.rs` ports
`continuation_adapter_test.cpp` through the host's runner and inventory
adapter:
- checkpoints captured byte for byte restore into another slot with the same
  bytes and the same continuation, including a wrapping raw indexer ring and
  mid-decode draft state;
- guards see borrowed rows intact before writes, resets and releases; a
  prefill whose earlier tokens differ from the state's is refused and the
  slot emptied;
- pending transfers and failed loads latch;
- a reassigned slot continues as a fresh one;
- in-pass checkpoints equal the native in-pass restore and split passes;
- keys keep the native rotation under dynamic YaRN, also in a capture of a
  session past the native context (ignored since Gufo #2151: the restored
  session then measures a mean logit distance of 0.71665 against the
  check's bound of 0.5, as Gufo v0.44.0's `continuation_adapter_test
  --yarn-only` does);
- under dynamic YaRN a drafterless session's grammar-forced spans stop at
  the level boundary and give the tokens and log probabilities of one-token
  steps (`CheckDynamicYarnForcedSpan`, Gufo #1855);
- image checkpoints restore only with their attachment;
- a DFlash2 snapshot captured while another session decodes holds the live
  drafter window and continues exactly, and the peer's steps succeed
  (`CheckPeerGraphCapture`, Gufo #1607; the drafter is
  `GUFO_FLASH_NEXT_DFLASH_MODEL`, else the pinned one in the Hugging Face
  cache).

`conformance.rs` runs the host's checks, autoregressive and with MTP: round
trips, refusals, lent rows, split prefills, and states decoding together
emit what each emits alone. A greedy request under a JSON schema emits the
same tokens in wide steps as in one-token steps, autoregressive (the
grammar's forced tokens), with MTP and with DFlash2
(`check_constrained_steps`, Gufo #1780, #1855).

```sh
cargo test -p gufo-qwen4exp --lib continuation
cargo test -p gufo-qwen4exp --lib llm_engine
cargo test -p gufo-qwen38-flash-next --test continuation_identity
cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu,models \
  --test component_adapter --test conformance -- --test-threads 1
```

Text adapters (`text_lora.rs`, the essentials of Gufo's
`tests/families/qwen/qwen4exp/text_lora_test.cpp`, Gufo #1538, #1978,
#2039, #2040, #2213, #2229): two generated adapters over every declared site, the
separate output head included, change the
prefill and decode logits repeatably, and a changed selection invalidates
the populated session while an equivalent one keeps its plan; batched
evaluation gives each lane's own bits, and adapted MTP and DFlash2 lanes
decode in batches the greedy tokens they decode alone; a stock lane beside
adapted ones is refused; a snapshot restores only under an equivalent
selection; an ablation vector, alone or with the adapters, changes the
logits repeatably and again with another coefficient, and passes the same
batch and draft checks; zero-B updates at every input site leave stock's
logits at 40 and 1,025 prompt rows and the next step's (`CheckZeroB`); the
vector's fused combines give the same logits alone (captured decode steps)
and beside those updates (`CheckSteeredInputs`, Gufo #2070), and that route
and the eager one of two terms at the MoE writes each give the C++
engine's logits of the same route; every dense site's pairs meet the FP64
oracle in both regimes and input types (`CheckSiteOracle`); a head-only
adapter at multiplier zero leaves the prompt and decode logits as stock's,
its decode update meets the FP64 oracle over the head's actual input row,
and its snapshot restores only under the same selection and scale
(`CheckHead`); stock is stock again after them; two identical greedy
DFlash2 requests in one batch, one on a slot whose calibration learned from
earlier traffic, emit the same tokens and draft and accept as many in every
call (Gufo #2229); and the host's runner resets a populated slot whose
selection changes (`check_text_lora`):

```sh
cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu --test text_lora \
  -- --test-threads 1
```

Gufo does not claim that the eager steering route has the fused route's
bits: it materializes and steers every write and leaves the deferred MoE
epilogues and residual updates off. The steering routes' logits therefore
come from the C++ engine, in `cpp-steering` of `GUFO_FLASH_NEXT_FIXTURES`
(default `target/flash-next`): write the control vectors, then run
`tests/reference/cpp_steering_dump.cpp`, built like the other C++ dumps
(`tests/reference/build.sh`), with `$M` the first trunk shard and `$MTP`
the MTP sidecar:

```sh
cargo test --profile gpu-test -p gufo-qwen38-flash-next --features gpu --test text_lora \
  -- --ignored record_steering_vectors
cd target/flash-next
../../src/models/qwen38_flash_next/tests/reference/build.sh $UPSTREAM cpp_steering_dump
./cpp_steering_dump $M $MTP cpp-steering cpp-steering
```

The shared kernel crate's GPU tests (`gufo-qwen4exp-kernels`) port the C++
operator checks of the routes this engine shares with Gufo, among them attention chains that cross the token
budget (`attention.rs`, `CheckBudgetRows`), the one-launch decode mixer
against the separate and the batched kernels, eager and replayed
(`hc_mix.rs`, `CheckFusedDecodeMixer`), and projection rows across pass
widths and launch groups (`projection.rs`, `CheckW8A8PassWidths`), up to
four checkpoints inside one Gated DeltaNet pass and the raw rows the fused
SSM projection keeps for them (`checkpoint.rs`), dynamic YaRN's key
re-rotation against keys written at the target factor (`rope_yarn.rs`,
`CheckRerotation`), every row of a routed gate/up batch over eight rows (the
wave32 expert groups) against the row projected alone with the contract's
exact scratch (`moe_gated.rs`), the dense Q4_K draft head against the
routed one bit for bit at every width from one to eight rows and every row
offset (`draft_head.rs`, Gufo #1397), and the one-launch verification
rollback of every linear layer against the per-layer restore at every kept
row count, and the decode weight prefetch on a forked stream
(`rollback.rs`), and the fused decode launches of Gufo #1459 against the
launches they replace, byte for byte: Gated DeltaNet at one to eight rows
with and without rollback rows and its alpha/beta projection inside
(`CheckFusedDecode`), a verification cut back and rebuilt by the next pass
(`CheckPendingRollback`), chained passes kept by the executor's chain
words (`GdnChain`), flushed, and applied before readers between them and at
the end, with and without rollback rows and alpha/beta projected or given
(`CheckChainedPasses`), the router (`CheckRouterFused`), the sparse
indexer, the sketched draft head's exact candidate rows, argmax and counters
(`CheckQ4KSketch`) (`fused_decode.rs`), the fused mixer with the MoE
epilogue as its first phase, and steered (`hc_mix.rs`), every combine with
its write's steering term against the standalone steer followed by the
unsteered combine, the deferring combine's stored-back row included
(`steered_combine.rs`, Gufo #2070; its ignored `fused_and_eager_layer_routes`
runs one layer on each steering route's kernels, asserts the FFN norm and
the residual after the MoE combine agree and reports the next mixer's norm,
where Gufo's routes differ), deep prompt selection with the rows it hands
back finished on the ordinary path, against the ordinary mask bit for bit
from just below its depth to a 1M-token context (`select_deep.rs`,
`CheckDeep`, Gufo #2250), and the DFlash2 drafters' kernels
at both drafters' widths: context GEMV rows against their pass split
(passes of up to eight rows, and row-invariant ones up to 64), top-k
against a host sort and the target features, stream mean and mixed read
(`dflash2_ops.rs`, part of Gufo v0.41.0's `dflash2_ops_test`):

This model's kernel crate holds its operator table, the fused decode mixer
at its geometry (`rocm/model_ops.hip.cpp`), and probes its launchers'
extents:

```sh
cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu
cargo test --profile gpu-test -p gufo-qwen38-flash-next-kernels --features gpu
```

The independent MTP audit against the CPU formulas
(`qwen38_flash_next_gpu_probe --mtp-audit`), the deep AR/MTP execution check
(`--execution-only 133120`), the scalar reference probe and the C++ operator
checks of the kernels went with the C++ engine; Gufo's
[quality report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-flash-next/QUALITY.md#reproduce) builds them with its
CMake presets, and scores its F32 reference fixtures with them.

The [vLLM](https://github.com/vllm-project/vllm/blob/751f6807d9cb3de50c27a5f27188c4fb04fe0e2b/vllm/models/qwen4_exp/amd/mtp.py)
and [SGLang](https://github.com/sgl-project/sglang/blob/993d1fccbaafe3e79d91567d2fc1d665cc94fa50/python/sglang/srt/models/qwen4_exp_mtp.py)
formulas supply independent predictor checks; pinned Transformers ignores MTP
weights. [Vision checks](../qwen3.8-27b/CHECKS.md).

## Tools and artifacts

Model tests are in `src/models/qwen38_flash_next/tests`, focused microbenchmarks in
`tools/qwen-flash`. [Quality](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-flash-next/QUALITY.md) summarizes qualification and focused checks.
Build a microbenchmark with
`tools/bench/build.sh tools/qwen-flash/projection_plans.hip`;
`dense_blaslt_sweep.hip` times hipBLASLt on the dense prefill shapes.
No historical logit dump is required. New retained result summaries belong in
`artifacts/`; generated traces stay in the ignored top-level `artifacts/` tree.
