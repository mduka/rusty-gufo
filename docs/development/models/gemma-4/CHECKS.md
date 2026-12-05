# Gemma 4: checks

Tests (`GUFO_GEMMA4_MODEL` names the target, `GUFO_GEMMA4_MTP_MODEL` the
drafter, `GUFO_GEMMA4_MMPROJ` the vision sidecar; [testing](../../TESTING.md)):

```sh
cargo test -p gufo-gemma4                                          # CPU: config, tokenizer, template, draft policy, vision prompt
cargo test --profile gpu-test -p gufo-gemma4-kernels --features gpu # kernels against CPU evaluations
GUFO_GEMMA4_MODEL=$MODEL GUFO_GEMMA4_MTP_MODEL=$MTP \
  cargo test --profile gpu-test -p gufo-gemma4 --features gpu,models
GUFO_GEMMA4_MMPROJ=$MMPROJ cargo test --profile gpu-test -p gufo-gemma4 \
  --features gpu,models --test vision_encoder -- --ignored          # the released sidecar
```

The CPU tests compare the tokenizer with llama.cpp's and the chat template
with the Jinja template (27 golden renders, byte for byte). The kernel tests
check every kernel against a CPU evaluation within the extension's
tolerances, and the batch-invariant kernels bit for bit (`routing_nan_rows`
checks the routing's NaN hardening below); `tests/copy_runs.rs`
checks the cache's gather byte for byte in both directions, the runs
gufo-hip refuses, and that a launch reuses a pinned descriptor region only
after the gather that read it. `tests/gather.rs` checks the host's gather
queue with that kernel on a plain stream: a copy launches at once while
nothing is queued, joins the batch while the stream is busy, its lock is
held or a gather copies, and a wait launches the batch. The model tests
check the engine against the CPU reference (a port of the extension's,
bit-identical to it), multi-row forwards, prefix reuse and rewinds,
snapshots after the sliding ring wraps, lookahead, prefill weight copies,
MTP verification rows against single-token decoding, greedy MTP against
autoregressive decoding, siblings, batched against single sessions and MTP
cycles after a restore. `tests/component_adapter.rs` ports the extension's
`continuation_test.cpp`: checkpoints of the component cache restore into
another slot, into their own slot after its ring wrapped (private state in
pieces) and at a boundary inside the prompt over another frontier; each
restored slot recaptures to the same bytes and continues with the
uninterrupted run's tokens, log probabilities and logits, and MTP cycles
after a restore draft, accept and emit as before it. It also checks the
guarded ring evictions, a capture beside another slot's prefill, lookahead
stops, 1,024 image records and a refused 1,025th, and a completion that
outlives its slot. Its in-pass case drives steps as the pool does: a
checkpoint captured at a boundary inside a step (inside the first pass,
after a full pass, past the ring's wrap) holds the bytes of the session
synced there with the rest of the step as lookahead, at the positions
admission predicted; the step's end continues as that session does after
adopting the rest; the checkpoint restores alike into other slots; a plain
step's lookahead is adopted by the next step. `tests/serving.rs` serves a conversation longer than the
sliding ring behind the scheduled backend: its second turn continues from
the first turn's checkpoint in one step that captures its own checkpoint in
place, then from that RAM checkpoint after another conversation took the
session, and from disk in a new backend, each with the first run's tokens
and log probabilities, autoregressive and with the drafter.
`tests/conformance.rs` runs the engine through the host's conformance
checks (`gufo-engine-runner`, feature `testing`): checkpoints of 3, 1,031
and 4,700 tokens (window rows past the ring's first lap) captured in odd
pieces and restored in reverse order over a longer frontier give the same
components, frontier row and greedy tokens, incomplete and inconsistent
restores are refused, and four sessions decoding together emit what each
emits alone.

Against the C++ extension, `examples/gemma4_runtime_probe.rs` writes what a
probe built from the extension writes: the logits of every prompt row and a
continuation through `DecodeStep`. That probe is
[`tests/reference/runtime_probe.cpp`](../../../../src/models/gemma4/tests/reference/runtime_probe.cpp),
built in the extension's tree (`a31ce42`, on Gufo `0e2de43e`) with
`runtime-probe-hook.patch` as its header describes.
`examples/gemma4_vision_generate_probe.rs` does the same for the extension's
image probe: the resized pixels, a greedy
answer to an image question and the logits from the image's end on. On
Gemma 4 26B-A4B UD-Q4_K_M with its BF16 vision sidecar the two builds give
byte-identical logits and the same tokens:

| Case | Result |
| --- | --- |
| 27-token chat prompt, 64 greedy tokens | 7.1 million logits identical; same tokens |
| 4,114-token prompt past the sliding window and ring, 32 greedy tokens | 1.08 billion logits identical; same tokens |
| Prompt appended one token at a time; forwards of 7, 9 and 16 rows | identical |
| Q8_0 file: chat prompt, 48 greedy tokens; 9 rows | identical |
| MTP greedy, policies `fixed`, `calibrated` and `confidence` | same tokens and drafting statistics |
| Sampled (temperature 1, seed 7), without MTP and with MTP at top-k 0 and 64 | same tokens |
| Repetitive prompt (prompt lookup) | same tokens; 81 of 82 copies accepted in both |
| Image question, 64 greedy tokens: a 512×512 RGBA PNG (768×768, 256 soft tokens) and a 2048×1152 PNG (1056×576, 264 soft tokens) | same resized pixels and tokens; 21 million logits identical per image |

The vision encoder gives the extension encoder's embeddings bit for bit,
on the released sidecar and on a synthetic one with random weights. Every kernel the two builds share uses the same scratch memory
(`tools/ci/check-kernel-resources.py --compare`).

One deliberate deviation from the extension's kernels, a hardening:
`TopKRow` (`kernels/rocm/moe.hip.cpp`, in `TopKKernel` and
`RouteGroupedKernel`) selects a NaN logit as -inf, as Nemotron's router
does. For a token whose router logits are all NaN (any NaN in its residual
stream makes them all NaN), the extension's kernel finds no logit above -inf
and writes an expert ID out of range in every round: the expert count, where
the first padding lane wins the tie, or 0x7FFFFFFF with 256 experts.
`expert_scale`, the group table and the routed products then read, and the
prefill expert counts write, outside their buffers. A row with some finite
logits stays in range (once they are chosen, the tie picks a chosen expert
again). With the hardening a row without finite logits routes to the lowest
expert, so every ID stays below the expert count and the output stays
visibly NaN. Rows with at least as many finite logits as experts used, in
particular all rows without NaN, route exactly as before: the outputs above
do not change, and only the two routing kernels' code differs (a compare
and a select per logit). The routing launch contracts therefore hold for
any logits.

Speed in single runs, not a clean A/B measurement: autoregressive decoding
57.0 against 57.6 tokens/s, MTP decoding 137.6 against 137.4 tokens/s, a
4,114-token prefill 1.22 s against 1.21 s; the first prompt of a process is
about 20 ms slower and the first image encode about 40 ms slower
([experiments](EXPERIMENTS.md)).

Constrained output and tool calls share the core grammar, sampler and
parsers, which follow Gufo 0.34.0. The probes' Gufo (`0e2de43e`) has every
grammar change of that release but one: Gufo #1168 caps JSON numbers at 16
digits per part, so the two differ only where a constrained answer would
write a longer number. The extension's `4de6bc4`, which builds on Gufo
0.34.0, has that cap too.

The template and tool calls also follow the extension's `4de6bc4`: a number
in a tool call keeps the model's spelling (`9007199254740993`, `1.0`, `1E5`)
in the API's arguments and when the call is replayed in the history, where
the template prints it as Python reads JSON. The extension's checks of that
commit (`template_test.cpp`, `tool_syntax_test.cpp`, `text_contract_test.cpp`)
run in `tests/chat_template.rs` and gufo-serve's `openai_chat::gemma4_calls`
tests.
