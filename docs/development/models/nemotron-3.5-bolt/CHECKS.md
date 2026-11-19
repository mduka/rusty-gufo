# Nemotron 3.5 Bolt 74B-A9B: checks

Tests (`GUFO_NEMOTRON_BOLT_GGUF` names the trunk; the drafter and projector
are found beside it by NVIDIA's file names; [testing](../../TESTING.md)):

```sh
cargo test -p gufo-nemotron                                     # CPU: config, tokenizer, template, vision preprocessing
cargo test --profile gpu-test -p gufo-nemotron --features gpu   # kernels against CPU evaluations
GUFO_NEMOTRON_BOLT_GGUF=$MODEL \
  cargo test --profile gpu-test -p gufo-nemotron --features gpu,models
```

The CPU tests compare the tokenizer and the chat template with Hugging Face's
(golden fixtures from `tools/`), and the vision preprocessing with NVIDIA's
processor. The kernel tests check every kernel against a CPU evaluation of its
formula, the batched-row kernels bit for bit against the one-row kernels and
the expert products on BF16 activations bit for bit against the staged ones;
`routing_nan_rows` checks the router's NaN hardening below.
The model tests check one-token decoding against prefill, snapshots, device
logit heads, batched decoding of two to eight sessions (bit-identical to
decoding them one by one), draft-and-verify rounds against greedy decoding,
the runner (also two requests drafting in turn), and the vision encoder
against NVIDIA's float32 model (relative RMS 0.0007 to 0.0008 in FP16
operands).

The component cache and the layer-group prefill have their own model tests,
each with and without the drafter:

- `continuation`: the extension's `continuation_test.cpp`. Checkpoints of 3,
  100, 600, 1,031 and 2,500 tokens captured in odd pieces and restored in
  reverse order over a longer frontier give the source's state byte for byte,
  its logits and its greedy decoding; inconsistent, incomplete and snapshot
  restores are refused.
- `component_adapter`: checkpoints at a prompt boundary inside the prompt and
  at its end, through the cache's lineage, restore into a fresh slot and over
  other frontiers and continue with the tokens and log probabilities of the
  uninterrupted run.
- `layered_prefill`: through the serving pool, prompts split into 8 or 3
  layer groups while one or three requests decode in every yield give every
  token and log probability of their unsplit runs, and so do the decoders
  (`check_layered_prefill`); an image prompt whose encoder pauses between
  its blocks gives the outputs of its unsplit prefill. `runtime` checks the
  extension's `CheckLayerGroups` at the session level (four groups yield
  three times, bit-identical). A request cancelled inside its second pass
  keeps both passes (the step runs to its end, as the extension's
  `partial_prefill_retention`), and the prompt sent again continues there
  with the tokens and log probabilities of an uncancelled run, as does the
  kept prompt alone (`check_prefill_cancellation`).
- `allocations`: on sessions that ran every operation once, a second round
  of prefills (one chunk and two), one-token and summarized decoding, a
  verified block committed in part, a batched decode, a pass in layer
  groups, a restored snapshot's continuation and, with the drafter, a draft
  allocates and frees no device memory (`gufo_hip::thread_allocation_events`):
  as in the extension, a session's state, scratch and routing buffers are
  exactly sized `hipMalloc` memory allocated with it, and no pass returns
  memory to the stream-ordered pool while its kernels are queued.
- `disk_cache`: with the drafter, a pool's checkpoints go to disk; a pool
  started anew on the directory restores the whole prompt from disk and
  continues with the first run's tokens and log probabilities.
- `cpp_checkpoint` (ignored without `GUFO_NEMOTRON_CPP_CHECKPOINTS`): the
  extension adapter's captures, written by a small C++ probe on the
  reference build, equal this port's byte for byte with the same
  compatibility identities, and restore into a Rust slot.

Against the C++ extension, `examples/runtime_probe.rs` writes what the
extension's `nemotron_runtime_probe` writes: the logits of every prompt
position and a continuation, greedy or sampled, with or without LiLiCorr
(`--verify-sweep` times rounds by their length). On the extension's parity
prompts the two builds give bit-identical logits, the same tokens and, with
the drafter, the same rounds:

| Case | Logits compared | Differ | Generated tokens |
| --- | ---: | ---: | --- |
| 28-token prompt, 32 greedy tokens | 3.7 million | 0 | identical |
| 141-token prompt, 64 greedy tokens | 18.5 million | 0 | identical |
| 28 tokens appended one by one | 3.7 million | 0 | — |
| 40-token code prompt, 96 tokens with LiLiCorr | 5.2 million | 0 | identical; 15 rounds, 81 of 95 drafts accepted in both |
| 28-token prose prompt with LiLiCorr, to its end | 3.7 million | 0 | identical (37 tokens); 7 rounds, 30 of 44 drafts |
| The same two prompts sampled with LiLiCorr (temperature 1, top-p 0.95, seed 1) | 8.9 million | 0 | identical; 29 rounds, 99 of 160 drafts (code), 7 rounds, 32 of 42 (prose) |

Every kernel the two builds share uses the same scratch memory
(`tools/ci/check-kernel-resources.py --compare`).

One deliberate deviation from the extension's kernels, a hardening:
`RouterTopKKernel` (`kernels/rocm/kernels.hip`) selects a NaN score as
-inf. For a token whose router scores are all NaN (any NaN in its residual
stream makes them all NaN), the extension's kernel finds no score above
-inf and writes an expert ID out of range in every round: the expert count,
where the first padding lane wins the tie, or 0x7FFFFFFF with 512 experts.
The routed products then read, and the prefill route kernels write, outside
the expert weights and route buffers. A row with some finite scores stays in
range (once they are chosen, the tie picks a chosen expert again). With the
hardening a row without finite scores picks the lowest experts, so every ID
stays below the expert count and the output stays visibly NaN. Rows with
at least as many finite scores as experts used, in particular all rows
without NaN, route exactly as before: the outputs above do not change. The
routed products' launch contract therefore holds for any logits.

Speed, both builds' `gpu-test` probes in the order C++, Rust, Rust, C++
on an otherwise idle machine on the code prompt (`--generate 256
--verify-sweep 24`, greedy): LiLiCorr decoding 103.3 and 103.1 against 103.9
and 103.2 tokens/s; per call 27.9 against 28.0 ms for one token, 51.1
against 51.1 ms to verify eight, 10.8 against 10.7 to 11.0 ms for a draft.
Single runs of autoregressive decoding: 36.0 and 36.5 against 35.4 and
36.1 tokens/s; prefill is about 10 % slower ([experiments](EXPERIMENTS.md)).

The extension's quality report, benchmarks and tools are in
[gufo-extensions/nemotron](https://github.com/gufo-extensions/nemotron/tree/62f85dc).

Constrained output and tool calls share the core grammar, sampler and
parsers, which follow Gufo 0.34.0. The reference's Gufo (`0e2de43e`) has
every grammar change of that release but one: Gufo #1168 caps JSON numbers at
16 digits per part, so the two differ only where a constrained answer would
write a longer number.
