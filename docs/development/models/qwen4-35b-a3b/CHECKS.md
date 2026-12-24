# Qwen4 35B-A3B: checks

The engine is the `qwen4exp` engine it shares with
[Flash-Next](../qwen3.8-flash-next/CHECKS.md) (`gufo-qwen4exp`,
`src/families/qwen/qwen4exp_engine`, Gufo #1628), generalized to Qwen4's
shapes and formats by Gufo #1614; this crate holds the model's traits, probe
and checks, which are Flash-Next's at this model's geometry, on its
artifact. The tests read the trunk, the MTP
file and the projector from `GUFO_QWEN4_MODEL`, `GUFO_QWEN4_MTP_MODEL` and
`GUFO_QWEN4_MMPROJ`, and RadixArk's DFlash2 drafter from
`GUFO_QWEN4_DFLASH_MODEL`, else from the pinned snapshots in the Hugging
Face cache ([model files](../../TESTING.md#model-files)).

## On the host

The unit checks: the metadata (both known geometries pass the engine's
checks; the model's traits refuse Flash-Next's as `unsupported Qwen4-35B-A3B
kernel geometry` when it loads), the probe
(`probe_test.cpp`: the 2048-wide geometry is claimed, Flash-Next's 2560-wide
one, an expert format the engine cannot load and another architecture are
not), the draft identity of the model file's own MTP block, the upload's
host re-encodings (IQ4_NL exactly; Q5_K and Q6_K rows dequantized and
quantized to Q8_0 with the C++ host arithmetic; F16 and BF16 widened
exactly), and Flash-Next's n-gram, MTP policy, continuation and inventory
checks, and the DFlash2 width policy at Qwen4's table (its long-run-rate
rule; `dflash2_policy`'s unit tests at a table's `long_run_rate`). The
compatibility identity is Qwen4's own, as Gufo v0.41.0's
`Qwen4expCompatibilityIdentity` writes it: state ABI
`qwen4-35b-a3b-rocm-session-v1`, model kind `qwen4-35b-a3b`, chat template
`qwen4-reasoning-compiled-v1` and the digest of Qwen4's official template.
Gufo keeps goldens for Flash-Next only; Qwen4's are those with these four
lines (`continuation_identity.rs`, which also checks the DFlash2 drafter's
identity lines, `draft_backend=qfn-dflash2-v1`, and their refusals):

```sh
cargo test -p gufo-qwen4exp --lib
cargo test -p gufo-qwen4-35b-a3b --lib
cargo test -p gufo-qwen4-35b-a3b --test continuation_identity
cargo test -p gufo-qwen4-35b-a3b --features models --test binding
```

`binding.rs` binds the two shards and both MTP blocks from their headers and
checks the probe and `resolve_mtp_path` on the artifact.

## On the device

The shared kernel crate's checks are Flash-Next's, with the one-launch
decode mixer at both geometries, each through its model's operator table,
against both routes and with the MoE epilogue (`hc_mix.rs`, the Qwen4 cases
of Gufo's `hc_mix_ops_test`), and every launcher's extents probed at both
geometries (`extents.rs`, from `launch.toml`); this model's kernel crate
holds its operator table and probes its launchers:

```sh
cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b-kernels --features gpu
```

On the artifact: the upload (`upload.rs`: weights kept as stored byte for
byte, the re-encoded ones at their Q8_0 size, the Q6_K head, the F16
stacks, the split MTP projection, and the Q8_0 embedding and head a DFlash2
drafter reads), the forward and session dumps of Gufo v0.44.0's C++ build
(`forward.rs`, `session.rs`, MTP and DFlash2 sessions), and Flash-Next's
model tests (`quality.rs`,
`serving.rs`, `snapshot.rs`, `checkpoint.rs`, `batch.rs`,
`component_adapter.rs`, `conformance.rs` and the rest), where they hold for
Qwen4 ([pass splits](#pass-splits-and-in-pass-checkpoints)):

```sh
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test upload
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu \
  --test forward --test session --test split_prefill -- --test-threads 1
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu,models \
  --test component_adapter --test conformance -- --test-threads 1
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu \
  --test quality --test serving --test snapshot --test checkpoint -- --ignored --nocapture
```

These tests draft through the MTP file, whose attention projections are
stacked. Since Gufo #1712 the model file's own MTP block stacks its Q5_K
query, key and value rows too, re-encoded as one Q8_0 tensor: a library
test decodes three sessions, sampled and greedy, through it in batches
against their own steps priced at the cohort width, and runs its batched
catch-up (the engine's library test). Separate MTP projections, which a
drafter whose Q/K/V are not all Q8_0 or Q5_K keeps, are Flash-Next's check
(`separate_mtp_projections`). The trunk's batch takes separate projections
the same way, which a model file whose Q/K/V are not all Q8_0 keeps:
`batch.rs` splits the stacked rows and its chains still equal their
sessions' own forwards bit for bit. Its chains of two sessions also run
Gufo #2018's and #2035's batched launches (attention, routed experts, PLE
rows, Gated DeltaNet, the fused mixer of up to 12 rows), before the
indexer's token budget and past it, where the batched attention must have
run (`Executor::attention_batches`). `wide_verification.rs` checks wide copy
verification as on
[Flash-Next](../qwen3.8-flash-next/CHECKS.md), with both drafters:

```sh
cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib own_mtp_block
cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib invalid_routing::qwen4
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu \
  --test batch --test wide_verification
```

`conformance.rs` also holds a greedy request under a JSON schema to the
tokens of one-token steps in wide steps, autoregressive (the grammar's
forced tokens), with MTP and with DFlash2 (`check_constrained_steps`, Gufo
#1780, #1855), as Flash-Next's does. `draft_vocab.rs` checks the MTP draft
table's script extensions (Gufo #1872): English text stays on the small
head while Thai text takes its script's extension rows, sampled
continuations replay exactly after a snapshot, whose table and extension
rebuild from the restored tokens, and a batch that mixes English and Thai
tables decodes, greedy and seeded sampled, what each session decodes alone.
The grouping and triggers (`script_extension.rs`, Gufo's
`script_extension_test`) and the table's extension groups
(`gufo-qwen`'s `draft_vocab.rs`, `CheckExtension`) have unit tests:

```sh
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu,models \
  --test conformance -- --test-threads 1
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test draft_vocab
cargo test -p gufo-qwen4exp --lib script_extension
cargo test -p gufo-qwen --lib draft_vocab
```

Text adapters (`text_lora.rs`, as Flash-Next's, Gufo #1681, #1964, #1978,
#2039, #2040, #2213, #2229): two generated adapters over every declared site, the
routed expert down stacks and the output head included, change the logits
repeatably, also of a
1,025-row prompt whose last layer runs a window past row 0; batched lanes
match their own bits and tokens, with MTP and with DFlash2; a stock lane
beside adapted ones is refused; snapshots restore only under their
selection; an ablation vector, alone or with the adapters, changes the
logits repeatably and again with another coefficient, and passes the same
batch and draft checks; zero-B input updates, the fused steering's routes,
the FP64 dense site oracle and the head-only adapter's checks as
Flash-Next's (Gufo #2070, #2213); identical greedy DFlash2 requests in
one batch keep one width as on Flash-Next (Gufo #2229); and the host's
runner resets a slot whose selection changes:

```sh
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test text_lora \
  -- --test-threads 1
```

Its steering routes' logits come from the C++ engine as Flash-Next's do,
in `cpp-steering` of `GUFO_QWEN4_FIXTURES`; here the eager route also keeps
the residual in F32 where the fused one keeps it in BF16 between a prefill
pass's combines:

```sh
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test text_lora \
  -- --ignored record_steering_vectors
cd target/qwen4-35b-a3b
../../src/models/qwen4_35b_a3b/tests/reference/build.sh $UPSTREAM cpp_steering_dump
./cpp_steering_dump $M $MTP cpp-steering cpp-steering
```

The forward and session tests read the C++ dumps from `GUFO_QWEN4_FIXTURES`
(default `target/qwen4-35b-a3b`; [local fixtures](../../TESTING.md#local-fixtures)):
the prompts from `tests/prompt_fixtures.rs`, then
`src/models/qwen4_35b_a3b/tests/reference/cpp_*.cpp` built against Gufo
v0.44.0 (`tests/reference/build.sh`), run in that directory with `$M` the
first trunk shard and `$MTP` the MTP file:

```sh
cargo test -p gufo-qwen4-35b-a3b --features models --test prompt_fixtures -- --ignored
cd target/qwen4-35b-a3b
../../src/models/qwen4_35b_a3b/tests/reference/build.sh $UPSTREAM cpp_forward_dump cpp_session_dump
./cpp_forward_dump $M prompt12.bin cpp-decode12 decode 8
./cpp_forward_dump $M prompt50.bin cpp-prefill50 prefill 8 4096 2048
./cpp_forward_dump $M prompt50.bin cpp-prefill50-b32 prefill 1 4096 32
./cpp_forward_dump $M prompt50.bin cpp-prefill50-b16 prefill 1 4096 16
./cpp_forward_dump $M prompt2600.bin cpp-prefill2600 prefill 8 4096 2048
./cpp_session_dump $M $MTP prompt2600.bin cpp-session-greedy2600 1 24 0 0
./cpp_session_dump $M $MTP prompt50.bin cpp-session-sampled50 1 24 0.8 42
./cpp_session_dump $M $MTP prompt50.bin cpp-batch-sampled50 4 16 0.8 7
./cpp_session_dump $M $MTP prompt50.bin cpp-batch-greedy50 3 16 0 0
```

The DFlash2 sessions of `session.rs` (`dflash2_sessions_match_the_cpp_engine`)
read the same tool's dumps with the drafter in place of the MTP file
(`$DFLASH`, RadixArk's drafter). A restored DFlash2 session starts its width
policy afresh, as Gufo's does (the calibration and long-run rate belong to
the session, not to its snapshot), so only the greedy one is decoded on,
comparing tokens rather than steps:

```sh
../../src/models/qwen4_35b_a3b/tests/reference/build.sh $UPSTREAM cpp_session_dump
./cpp_session_dump $M dflash2=$DFLASH prompt2600.bin cpp-dflash2-greedy2600 1 24 0 0
./cpp_session_dump $M dflash2=$DFLASH prompt50.bin cpp-dflash2-sampled50 1 24 0.8 42
./cpp_session_dump $M dflash2=$DFLASH prompt50.bin cpp-dflash2-batch-sampled50 4 16 0.8 7
./cpp_session_dump $M dflash2=$DFLASH prompt50.bin cpp-dflash2-batch-greedy50 3 16 0 0
```

The first run on the device (December 6, 2026, against Gufo v0.40.0)
passed the kernel crate, `binding.rs`, `upload.rs`, the forward and session
dumps bit for bit, `conformance.rs`, `batch.rs`, `borrowed.rs`,
`draft_vocab.rs`, `grammar_verification.rs`, `layered_prefill.rs`,
`penalty.rs`, `serving.rs`, `snapshot.rs`, `speed.rs`, `verification.rs`
and `vision.rs`. The checks of the next section, carried over from
Flash-Next, failed there and state Qwen4's contract. Gufo v0.41.0 changes
Qwen4's prompt logits (#1674, #1754) and its text (#1712); against its
dumps (December 11, 2026) every test of the crate passed, the forward and
session dumps bit for bit, and the next section's checks in the form Gufo
v0.41.0's own test gives them. Gufo v0.43.0 runs the Q6_K head on int8
WMMA at every row (#2018): against v0.42.0's, every logit dump of
v0.43.0's moves, by at most 9.5e-6, with the same argmax, and the token
and step files are equal. Against those dumps (December 18, 2026, on the
sync's engine before its text adapters) the three qwen4exp kernel crates
and this crate's tests passed, the forward and session dumps bit for bit.
Gufo v0.44.0's dumps (recorded December 22, 2026: forward, session,
batch, DFlash2 session and steering) equal v0.43.0's file for file but
for the snapshot and sync dumps, which carry #2151's payload v21; the
ordered sums of #2237 compile to the same arithmetic with ROCm 10.1.
Against them (December 22, 2026) the qwen4exp kernel crates and this
crate's tests passed, the ignored checkpoint, snapshot and serving checks
included.

## Pass splits and in-pass checkpoints

Up to Gufo v0.40.0, Qwen4's prefill depended on how passes split a short
prompt and on the in-pass checkpoint points; Flash-Next's did not. The BF16
PLE key and value projections took hipBLASLt, whose kernel follows the pass
width. Gufo #1674 routes them through the chunk-invariant `DenseBf16Gemm`
(`dense_bf16_gemm.rs`: a row's result at those shapes does not depend on
its place in the batch), and #1712 sends the Q6_K down experts to the 128-row kernel at
every pass width; Gufo then measured identical logits for passes of 2,048,
700, 512 and 333 rows. Since #1754 a pass wider than 8 rows keeps the
residual as BF16 between its combines, so up to v0.41.0 a narrower prompt
pass (the 2-row tail of the 50-token prompt in passes of 16) still rounded
otherwise. Since #1863 every prefill pass, of 8 rows or fewer too, takes
the BF16 residual, the paired 128-token expert tiles and the last layer's
final-query attention; only the fused projections stay above 8 rows.
`split_prefill.rs` (Gufo's `split_prefill_test`) syncs the two lighthouse
prompts in two passes split at every row and compares the final logits with
one whole-prompt pass bit for bit. Gufo runs none of the other checks below
on Qwen4.

The evidence against v0.40.0, which these checks were first written for:

- Gufo's executor (`cpp_forward_dump`) gave other logits for the 50-token
  prompt prefilled in passes of 64, 32 or 16 rows; for the 2,600-token
  prompt passes of 4,096, 2,048 and 1,024 rows gave the same. This engine
  matched each bit for bit (`forward.rs`, `cpp-prefill50-b32` and `-b16`,
  which v0.41.0's dumps record again).
- Gufo's own Flash-Next `continuation_adapter_test.cpp`, built for the
  `qwen4_35b_a3b` namespace, failed on Qwen4 as Flash-Next's checks here
  did: `--in-pass-only` passed the autoregressive and MTP in-pass cases at
  their points in the first rows, then gave the in-pass checkpoint at
  6,144 other bytes than a pass ending there, in the same components (1, 6
  to 11, 13 to 21 and on); `--yarn-only` measured a mean logit distance of
  0.68 after the dynamic YaRN restore, above its 0.5 bound ("restored
  session left its factor").

Against v0.41.0 the same program, Gufo v0.41.0's test with Qwen4's traits
and operator table (`ModelOptions::traits` and `ops`, as its
`flash_next_options.hpp` binds Flash-Next's), gives:

- `--yarn-only`: a mean logit distance of 0.453078, within the 0.5 bound;
  this engine measures the same.
- `--in-pass-only`: without device headroom, where each boundary ends a
  pass of its own, every in-pass case passes; with headroom the single
  in-pass checkpoints pass, and of several in one prompt the one five rows
  into the first pass has other bytes than a 5-row pass ending there,
  which keeps the F32 residual. The 90 components that differ are those
  this engine's differ in (1, 5 to 10, 12 to 20 and on).

Against v0.42.0 the same program, built from Gufo v0.42.0's test, gives:

- `--yarn-only`: a mean logit distance of 0.453078, as with v0.41.0.
- `--in-pass-only`: every autoregressive and MTP case passes, with and
  without device headroom; the in-pass checkpoint five rows into the first
  pass now has the bytes of a 5-row pass ending there.

So an in-pass checkpoint, or a prompt split elsewhere, leaves the state and
logits of one split there, as Flash-Next's does. The checks state what
holds:

- `checkpoint.rs`: an in-pass checkpoint has its claimed size, reports its
  capture time, restores byte for byte after a reset, and its borrowed and
  serialized forms resume the prompt and a sampled continuation alike;
  without device headroom the pass ends at the boundary, and the session
  matches one split there exactly. The deep checkpoints at 32K (ignored)
  are all returned, restore byte for byte and resume alike from either
  form.
- `component_adapter.rs`, in Flash-Next's form: a component checkpoint
  inside a pass has the bytes of the engine's own in-pass checkpoint and
  continues as it does; several points in one prompt (five rows into the
  first pass, four rows later, on a selection block, off the alignment)
  equal a reference split at every point and at the same pass ends, byte
  for byte, the live frontier is unchanged, and the unaligned one resumes
  as the split does. The dynamic YaRN restore keeps the cached keys in the
  native rotation row by row and stays within Flash-Next's bound of 0.5,
  as Gufo's does.
- `prefill_steps.rs`: capacity-limited steps end on the selection block;
  Flash-Next's comparison with one sync from the frontier is left out.
- `quality.rs` (ignored): Flash-Next's prefill chunk check is left out,
  and the MTP cache replay compares each prompt boundary with its own
  restore instead of the two boundaries with each other.

## Open gaps

- Flash-Next's forms of `prefill_steps.rs` and `quality.rs` (the
  comparison with one sync from the frontier, the prefill chunk check) have
  not been tried against v0.42.0, where Qwen4's prefill no longer depends on
  pass splits; Gufo runs neither on Qwen4.
- Gufo's operator checks of the WMMA causal attention at 16 heads
  (`attention_ops_test`) and of the routed pass routes at Qwen4's
  2048 x 512, top-8 shape (`routed_wmma_ops_test`) have no Rust counterpart;
  neither does Flash-Next's crate port those checks.
- Gufo's own measurements of the DFlash2 drafter's drafts (acceptance,
  rates) are not repeated here; its sessions (`session.rs`), its snapshot
  beside a peer's decode (`component_adapter.rs`) and its kernels at Qwen4's
  widths (`dflash2_ops.rs`) are checked on the device.
- Gufo's F32 reference probe, MTP audit and quality measurements went with
  the C++ engine ([quality](https://github.com/gufo-org/gufo/blob/v0.41.0/docs/internal/models/qwen4-35b-a3b/QUALITY.md)).
- Gufo's check that `RopeSinCos` gives `sincosf`'s bits (#1763,
  `attention_ops_test`) has no Rust counterpart; the ISA comparison with
  Gufo's build covers the kernels that call it.
