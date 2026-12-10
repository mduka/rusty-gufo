# Qwen3-Reranker-0.6B: checks

The reference is Gufo v0.40.0's `src/models/qwen3_reranker` (Gufo #1548) and
its rerank serving (Gufo #1443). The kernels in
[`src/models/qwen3_reranker/hip`](../../../../src/models/qwen3_reranker/hip)
are Gufo's, verbatim at Gufo's path; the forward pass
([`engine.rs`](../../../../src/models/qwen3_reranker/src/engine.rs)) issues
the same launches with the same arguments in the same order, and the attention
plan ([`plan.rs`](../../../../src/models/qwen3_reranker/src/plan.rs)) is
`rr_attn.hpp`'s host code ported to Rust, so the margins are meant to equal the
C++ build's bit for bit.

The checkpoint is `Qwen/Qwen3-Reranker-0.6B` at
`e61197ed45024b0ed8a2d74b80b4d909f1255473` (`models.lock.json`); the tests
read its directory from `GUFO_QWEN3_RERANKER_MODEL`, the variable Gufo's
devlab sets, and fail when it is unset. The golden sets in
[`tests/goldens`](../../../../src/models/qwen3_reranker/tests/goldens) are
Gufo's: 120, 320 and 7 pairs of passages from Gufo's documentation with the
token ids of Hugging Face's tokenizer and the margins of the official model in
float32, from Gufo's `reference/run_official.py` (not copied; it downloads the
model and runs transformers). Each set's `PROVENANCE.json` records its
sources and library versions.

```sh
cargo test -p gufo-qwen3-reranker                         # probe, config, template text, plan
GUFO_QWEN3_RERANKER_MODEL=<dir> cargo test -p gufo-qwen3-reranker --features models
GUFO_QWEN3_RERANKER_MODEL=<dir> cargo test -p gufo-core --features models --test qwen_tokenizer_json
cargo test --profile gpu-test -p gufo-qwen3-reranker-kernels --features gpu
GUFO_QWEN3_RERANKER_MODEL=<dir> cargo test --profile gpu-test -p gufo-qwen3-reranker --features gpu,models
```

| Test | What it checks | Gufo's |
| --- | --- | --- |
| `tests/probe.rs` | The probe claims the reranker checkpoint and nothing else; resolve refuses other shapes and a missing tokenizer.json; config.json's fields | `probe_test.cpp` |
| `tests/prompt.rs` | The template text and bodies against `render.json`; with the tokenizer the model card's suffix ids, every golden pair's ids, token count and truncation against Hugging Face, the shared head, control-token strings as text, the 8,192-token cap | `prompt_test.cpp` |
| `src/core/tests/qwen_tokenizer_json.rs` | The tokenizer.json path against Hugging Face's ids for the Qwen3 and Qwen3.5 splits, and the template's token counts | `tokenizer_test.cpp` (`TestQwen3SplitGoldens`) |
| `tests/engine.rs` | Every golden set within Gufo's tolerances of the float32 margins (every pair within 0.15, mean 0.030, p99 0.10, long pairs 0.10) and rank rules; the shared prefix, packing, document order, request splits, micro-batch budgets of 1,300 and 4,000 tokens, a key-slot budget of 2,048 and the untrimmed last layer all return the same bits; cancellation; the three cut 8,192-token pairs agree | `engine_test.cpp --full` |
| `tests/runner.rs` | The model of `gufo serve rerank`: scores are the sigmoid of the engine's margins with the shared head; over-length documents, truncation, the query that fills the pair, and refused parts | |
| `kernels/tests/extents.rs` | Every launcher's declared extents | |

The engine test runs Gufo's checks with `--full`, as its CTest does. The
upstream bench (`tests/bench/bench.cpp`) and profiling events are not ported.

## Against the C++ build

Gufo's tests compare against the float32 reference only; there are no
recorded outputs of its C++ build. The bit-for-bit comparison is between the
`serve rerank` responses of the two builds on the same requests: the score is
the f32 sigmoid of the margin, which the JSON carries as the shortest decimal
that reads back to the same float on both sides.

[`tools/models/qwen3_reranker/compare_servers.py`](../../../../tools/models/qwen3_reranker/compare_servers.py)
posts every query set of the golden sets, and a few requests in other forms
(reversed order, documents alone, the default instruction, `/v2/rerank`), to
two servers and compares the results score by score:

```sh
cargo build --release -p gufo
M=<model directory>
./target/release/gufo serve --port 8091 rerank --model "$M" &
<gufo-cpp-v0.40.0> serve --port 8092 rerank --model "$M" &
python3 tools/models/qwen3_reranker/compare_servers.py \
  --a http://127.0.0.1:8091 --b http://127.0.0.1:8092
```

On gfx1151 with ROCm 10.1 (2026-12-07) the extent probes, the engine and
runner tests passed, and the comparison found all 481 scores of the golden
query sets equal to the C++ build's as JSON text (0 requests differ); the
functional suite (`tests/functional/model_services.py rerank`) passed.

## Open

- No speed measurement; Gufo's
  [benchmarks](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/qwen3-reranker-0.6b/BENCHMARKS.md)
  measured its C++ engine (1.24 s for 40 documents of about 1,070 tokens over
  HTTP).
- The attention's tile table is checked on the host (`AttnPlan::check`)
  before its upload, not by the launch contract, which cannot bound plan data
  value by value.
