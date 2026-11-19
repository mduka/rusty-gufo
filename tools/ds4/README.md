# DS4 development tools

Run from the repository root. The `reference` suite also needs CMake and Ninja. Build, correctness, and benchmark requirements
are in [the DS4 benchmark README](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/deepseek-v4-flash/BENCHMARKS.md).

| Tool | Purpose |
| --- | --- |
| `tools/ds4/check.py fast` | CLI options, chat framing and its Hugging Face goldens, exact DSpark sampling, load failures, pinned dataset audit, and answer grading |
| `tools/ds4/check.py kernels` | Q8/IQ2/F16, attention and MMQ quantization oracles, complete official HC formulas, the compressor spans, router scores and the device Markov chain, and the Rust launcher probes; no model required |
| `tools/ds4/check.py reference --model "$MODEL" --upstream "$UPSTREAM" --output /tmp/ds4-reference` | Repeated AR scoring against 105 official continuations; independent full logits and 128 forced tokens at 0/4K/8K/12K/16K, with matched 2K/4K prefill calls |
| `tools/ds4/check.py reference --prefill-only --model "$MODEL" --upstream "$UPSTREAM" --output /tmp/ds4-prefill` | Same matched prefill grid and exact repeat check; skip continuation scoring and decode replay |
| `tools/ds4/check.py reference --prefill-only --narrow --model "$MODEL" --upstream "$UPSTREAM" --output /tmp/ds4-narrow` | Two historical quality regression points: 32-token prefill calls at 4K/12K, with the same independent logit limits and exact repeat check |
| `tools/ds4/check.py model --model "$MODEL" --dspark-model "$DSPARK"` | C++ parity of prefill, decode, batches, snapshots and DSpark; DSpark target state equal to AR after every cycle (`tests/dspark_verify.rs`); the QUALITY checks (`tests/quality.rs`, `tests/serving.rs`, the EOS boundary, the sampled CLI chat), including changing concurrency, snapshots through 16K, mixed sampling, and prefix/disk reuse |
| `tools/ds4/check.py all --model "$MODEL" --dspark-model "$DSPARK"` | The fast, kernel and model suites |
| `GUFO_DS4_QUALITY=indexer-boundary cargo test --profile gpu-test -p gufo-deepseek-v4-flash --features gpu,models --test quality -- --ignored --nocapture` | Focused DSpark C1 / AR C2 full-logit replay across the first sparse-indexer boundary (also `target`, `dspark`, `dspark-replay`, `wide-prefill`); `GUFO_DEEPSEEK_V4_FLASH_MODEL` and `GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL` override the artifacts |
| `tools/ds4/import-eval.py` | Rebuild pinned fixtures from an upstream checkout; default capability subset, `--suite official` for the 0731 continuations |
| `target/release/gufo eval --questions 75 --greedy --output /tmp/ds4-quality.json` | Pinned capability evaluation through the real HTTP server (add `--base-url`) |
| `target/release/gufo bench -c 1,2,4,6,8 -p 2048 -n 128 -d 0,4096,8192,12288,16384 -r 2 -v` | Release model sweep; per-request output hashes and draft counters (add model paths) |
| `tools/ds4/check.py benchmark --ar-log /tmp/ar.log --dspark-log /tmp/dspark.log --output /tmp/bench.json` | Check all 25 points and every member of both repeats; require repeated hashes/counters and matching AR/DSpark tokens |
| `target/release/gufo bench -c 1,2,4 -p 2048 -n 128 -d 0,4096,8192,12288,16384 -r 2 -v --temperature 0.6 --top-p 0.95 --seed 7` | Filtered sampled sweep; C1 retains AR seed identity, while C>1 uses exact probabilistic proposals |
| `tools/ds4/check.py benchmark --concurrency 1,2,4 --temperature 0.6 --top-p 0.95 --seed 7 --ar-log /tmp/ar-t06.log --dspark-log /tmp/dspark-t06.log --output /tmp/bench-t06.json` | Repeated output/counters, AR identity for point-mass cohorts, acceptance and proposal policy |
| `tools/serving/gufo-serving-bench.py` | Shared HTTP concurrency, scheduling, and acceptance measurement |
| `tools/bench/model-bench.py --model deepseek-v4-flash` | Retained HTTP tables; `server_metrics.py` reads antirez's existing pp/tg log timers |
| `tools/bench/speculative-corpus.py` | Shared AR/speculative text comparison on the fixed corpus |
| `tools/prof/prof.py` | Shared rocprofv3 capture, rollup, and A/B diff |

The attention oracle also supports isolated timing with the production
kernel. The operator checks build it into `target/hip-checks`:

```sh
tests/models/deepseek_v4_flash/run_operator_checks.sh
target/hip-checks/ds4_attention --benchmark
```

The reference suite requires a clean `antirez/ds4` checkout at
`6289c516273979173abbc062209a81dd3706b804`. The Gufo side is the Rust
`reference` example of `gufo-deepseek-v4-flash`, built in release. The suite
builds upstream with its test-only CMake adapter against the installed ROCm, leaving upstream model code unchanged. Each engine
runs separately. The new output directory retains manifests, scores, full
logits, actual prefill capacities, build/model identities, and `comparison.json`.
The full suite requires exact Gufo
repeats, the existing full-logit bounds, and no detected increase in 100-case
NLL (paired case bootstrap, 95% interval, seed 731; allowance of `5e-10` for
upstream's nine-decimal TSV rounding). The five smoke scores are
reported separately. Passing this finite sample cannot establish the absence
of every quality issue.
Antirez is an independent implementation, not an authoritative oracle. The
command reports threshold violations for investigation; retain the measurements
and resolve discrepancies against official formulas and task scores rather
than changing arithmetic merely to match Antirez.
For prefill investigations, `--prefill-only` keeps the same ten prompt/call-size
combinations and two Gufo repetitions. It omits the continuation/NLL gates and
after-decode vectors explicitly. Reports retain the existing raw-logit bounds
and add centered RMSE, Jensen–Shannon divergence (nats), maximum probability
difference, and top-token agreement; these diagnostics do not relax a gate.

Model inference timings always use the release `target/release/gufo`. Do not use
`gpu-test` or debug builds for performance claims. Temporary profiler traces
and experiment artifacts stay outside Git; retained experiment decisions belong
in the benchmark README. There are no production reference-route switches.

For HTTP A/B comparisons, use a fixed `--suite` corpus and a fresh server per
variant. The ordinary `--prompt` benchmark inserts a random nonce into the
prompt; separate invocations therefore cannot establish identical-input output
or acceptance comparisons. Report cache hits explicitly. Sampling contracts
and the retained confidence/proposal controls are in the
[DSpark sampling report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/deepseek-v4-flash/QUALITY.md).
