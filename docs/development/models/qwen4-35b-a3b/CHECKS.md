# Qwen4 35B-A3B: checks

The engine is the `qwen4exp` engine it shares with
[Flash-Next](../qwen3.8-flash-next/CHECKS.md) (`gufo-qwen4exp`,
`src/families/qwen/qwen4exp_engine`, Gufo #1628), generalized to Qwen4's
shapes and formats by Gufo #1614; this crate holds the model's traits, probe
and checks, which are Flash-Next's at this model's geometry, on its
artifact. The tests read the trunk, the MTP
file and the projector from `GUFO_QWEN4_MODEL`, `GUFO_QWEN4_MTP_MODEL` and
`GUFO_QWEN4_MMPROJ`, else from the pinned snapshot in the Hugging Face
cache ([model files](../../TESTING.md#model-files)).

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
checks. The compatibility identity keeps Flash-Next's bytes, as Gufo
v0.40.0's Qwen4 package writes them, against C++'s goldens
(`continuation_identity.rs`):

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
stacks, the split MTP projection, and DFlash2 refused on the uploaded
model), the forward and session dumps of Gufo v0.40.0's C++ build
(`forward.rs`, `session.rs`), and Flash-Next's model tests (`quality.rs`,
`serving.rs`, `snapshot.rs`, `checkpoint.rs`, `batch.rs`,
`component_adapter.rs`, `conformance.rs` and the rest), where they hold for
Qwen4 ([pass splits](#pass-splits-and-in-pass-checkpoints)):

```sh
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test upload
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu \
  --test forward --test session -- --test-threads 1
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu,models \
  --test component_adapter --test conformance -- --test-threads 1
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu \
  --test quality --test serving --test snapshot --test checkpoint -- --ignored --nocapture
```

These tests draft through the MTP file, whose attention projections are
stacked. The model file's own MTP block keeps them separate (Q5_K,
re-encoded as Q8_0): a library test decodes three sessions, sampled and
greedy, through it in batches against their own steps priced at the cohort
width, and runs its batched catch-up (the engine's library test), which
refused the separate
projections before, so that every batch fell back to one session at a time.
The trunk's batch takes separate projections the same way, which a model
file whose Q/K/V are not all Q8_0 keeps: `batch.rs` splits the stacked rows
and its chains still equal their sessions' own forwards bit for bit:

```sh
cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib own_mtp_block
cargo test --profile gpu-test -p gufo-qwen4exp --features gpu --lib invalid_routing::qwen4
cargo test --profile gpu-test -p gufo-qwen4-35b-a3b --features gpu --test batch
```

The forward and session tests read the C++ dumps from `GUFO_QWEN4_FIXTURES`
(default `target/qwen4-35b-a3b`; [local fixtures](../../TESTING.md#local-fixtures)):
the prompts from `tests/prompt_fixtures.rs`, then
`src/models/qwen4_35b_a3b/tests/reference/cpp_*.cpp` built against Gufo
v0.40.0 (`tests/reference/build.sh`), run in that directory with `$M` the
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

The first run on the device (December 6, 2026) passed the kernel crate,
`binding.rs`, `upload.rs`, the forward and session dumps bit for bit,
`conformance.rs`, `batch.rs`, `borrowed.rs`, `draft_vocab.rs`,
`grammar_verification.rs`, `layered_prefill.rs`, `penalty.rs`,
`serving.rs`, `snapshot.rs`, `speed.rs`, `verification.rs` and `vision.rs`.
The checks of the next section, carried over from Flash-Next, failed there
and now state Qwen4's contract; they have not run on the device in that
form yet.

## Pass splits and in-pass checkpoints

Qwen4's prefill depends on how passes split a short prompt and on the
in-pass checkpoint points, as Gufo's C++ executor's does; Flash-Next's does
not. The evidence:

- Gufo's executor (`cpp_forward_dump`, v0.40.0) gives other logits for the
  50-token prompt prefilled in passes of 64, 32 or 16 rows; for the
  2,600-token prompt passes of 4,096, 2,048 and 1,024 rows give the same.
  This engine matches each bit for bit (`forward.rs`, `cpp-prefill50-b32`
  and `-b16`).
- Gufo's own Flash-Next `continuation_adapter_test.cpp`, built for the
  `qwen4_35b_a3b` namespace, fails on Qwen4 as Flash-Next's checks here
  did: `--in-pass-only` passes the autoregressive and MTP in-pass cases at
  their points in the first rows, then gives the in-pass checkpoint at
  6,144 other bytes than a pass ending there, in the same components (1, 6
  to 11, 13 to 21 and on); `--yarn-only` measures a mean logit distance of
  0.68 after the dynamic YaRN restore, above its 0.5 bound ("restored
  session left its factor"). Gufo runs none of these checks on Qwen4.

So an in-pass checkpoint, or a prompt split elsewhere, can change later
tokens against an uncached run, as in Gufo. The checks state what holds:

- `checkpoint.rs`: an in-pass checkpoint has its claimed size, reports its
  capture time, restores byte for byte after a reset, and its borrowed and
  serialized forms resume the prompt and a sampled continuation alike;
  without device headroom the pass ends at the boundary, and the session
  matches one split there exactly. The deep checkpoints at 32K (ignored)
  are all returned, restore byte for byte and resume alike from either
  form.
- `component_adapter.rs`: a component checkpoint inside a pass has the
  bytes of the engine's own in-pass checkpoint and continues as it does;
  of several points in one prompt, all have the positions of a pass ending
  there and the two in the first rows its bytes, and the unaligned one
  restores into two slots and resumes alike. The dynamic YaRN restore keeps
  the cached keys in the native rotation row by row and gives Gufo's
  distance for Qwen4, 0.679465 (bit-equal to C++), instead of Flash-Next's
  bound of 0.5.
- `prefill_steps.rs`: capacity-limited steps end on the selection block;
  Flash-Next's comparison with one sync from the frontier is left out.
- `quality.rs` (ignored): Flash-Next's prefill chunk check is left out,
  and the MTP cache replay compares each prompt boundary with its own
  restore instead of the two boundaries with each other.

## Open gaps

- The checks of [pass splits](#pass-splits-and-in-pass-checkpoints) in
  their Qwen4 form await a run on the device.
- Gufo's operator checks of the WMMA causal attention at 16 heads
  (`attention_ops_test`) and of the routed pass routes at Qwen4's
  2048 x 512, top-8 shape (`routed_wmma_ops_test`) have no Rust counterpart;
  neither does Flash-Next's crate port those checks.
- Flash-Next's DFlash2 snapshot beside a peer's decode (Gufo #1607) has no
  counterpart: the model refuses DFlash2.
- Gufo's F32 reference probe, MTP audit and quality measurements went with
  the C++ engine ([quality](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/qwen4-35b-a3b/QUALITY.md)).
