# DeepSeek V4 Flash: checks

The checks run on the Rust engine (`tests/quality.rs`, `tests/serving.rs`
and the EOS boundary of `gufo-deepseek-v4-flash`, the sampled CLI chat of
`gufo`); the kernel operator oracles remain C++. Use the smallest affected
[maintained suite](../../../../tools/ds4/README.md):

```sh
tools/ds4/check.py fast
tools/ds4/check.py kernels
tools/ds4/check.py model --model "$MODEL" --dspark-model "$DSPARK"
```

Independent FP64 operators and exact sparse top-k checks supplement model/state
replay. The operator checks (`tests/models/deepseek_v4_flash/*.hip`) are
Gufo v0.34.0's, with the stripped launch helpers mirrored in the tests: the
two-launch decode attention, the seeded top-k to 65,536 keys and the
projections with padded F16 rows. Keep full-logit captures outside Git; do not relax quality gates.

Gufo 0.39.0's arithmetic IQ2_XXS sign fold (#1342) equals the removed
`hip_ksigns_iq2xs` table at all 128 indices, and folding a table byte
returns the byte, so the gate and MoE kernels read the same signs as
before; the MMQ code that #1406 removed was not reachable from the C ABI the
kernel crate binds.

`tests/quality.rs` gates the target as Gufo v0.34.0's `ds4.target` does: the
target file must be the pinned Flash 0731 one, and over the 100 official
continuations (2,313 teacher-forced tokens) the token-weighted NLL must be at
most 0.407 with at least 53 matching first tokens. The Rust engine scores
0.40262 and 59, the value Gufo reports for ROCm 10.1. `tests/dspark_verify.rs`
requires the DSpark target state (tokens, logits, raw and compressed rows,
compressor state) to equal AR's after every cycle; logits alone cannot show a
wrong indexer compressor row below about 2,048 tokens. `tests/layered_prefill.rs`
splits prompt passes into layer groups with other sessions decoding between
them, batched and with DSpark: the split pass leaves the unsplit pass's logits
and session state, and served tokens and log probabilities stay as they are
alone. Serving continues through the component cache: the adapter test
(`--lib continuation::gpu`) restores checkpoints captured and loaded in pieces
that straddle every tensor and ring boundary byte for byte and decodes on
exactly, autoregressive and with DSpark. `tests/state.rs` keeps the
compressed rows and the indexer score scratch in demand-mapped state (Gufo
0.36.0's #1264): the session's account covers the bytes a runner claims, and
the session computes the logits and greedy tokens of a 10K-token prompt bit
for bit as when reused, with the indexer scores taken in slices, unclaimed
and on managed memory. Gufo's
[quality report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/deepseek-v4-flash/QUALITY.md)
has the measured values and limits.

## Retained evidence

Gufo's [`artifacts/`](https://github.com/gufo-org/gufo/tree/v0.34.0/docs/internal/models/deepseek-v4-flash/artifacts)
retain controller calibration, sampling/qualification summaries and three
unresolved target-arithmetic audits. Maintained executable fixtures remain with
their tests.
