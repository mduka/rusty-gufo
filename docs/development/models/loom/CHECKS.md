# Loom packages: checks

`src/models/loom` (`gufo-loom`) serves loom-fun packages through the ordinary
text runner, as Gufo v0.36.0's `src/models/loom` does (Gufo #1315, from the
community loom-gufo-extension 0.3.6, with the provider hooks of #1303).
`src/models/loom/embed` (`gufo-loom-embed`) is the only `unsafe` of it: the
Loom runtime, `libloom_text_embed`, opened with `dlopen` when the first
package opens.

```
gufo serve llm --model loom-fun/<name>
 └─ server, scheduler, component cache, parsers        (rusty-gufo)
     └─ gufo-loom: LoomRunner (TextModelRunner) + LoomAdapter (cache)
         └─ gufo-loom-embed: TextEmbed over libloom_text_embed (C API)
             └─ the package's chat program, tokenizer, kernels and drafter
```

## How it maps to Gufo

| Gufo v0.36.0 | rusty-gufo |
| --- | --- |
| `loom_api.hpp` (symbol table, library search) | `gufo-loom-embed`: `runtime()`, `sys.rs`, `library.rs` |
| `embed/loom_text_embed.h` | copied verbatim to `src/models/loom/embed`; `layout.c` asserts every structure layout and function signature `sys.rs` declares (compiled by `build.rs`) |
| `loom_package.hpp` | `package.rs` |
| `loom_model.hpp` | `model.rs` (`LoomModel`, `probe`) |
| `loom_cache.hpp` | `cache.rs` (`LoomAdapter`, endpoint and image modes) and `state.rs` (the slot is the runner's state) |
| `loom_chat.{hpp,cpp}` | `chat.rs` |
| `loom_dialect.hpp` | `dialect.rs` |
| `loom_runner.cpp` | `runner.rs` |
| `loom_tool_scan.hpp` (Gufo v0.43.0, #2107) | `tool_scan.rs` |
| `ext::ToolDialect` registered by `loom_register`, named by `ToolDialectId` | `gufo_core::text::ToolDialect`, returned by `TextModelRunner::tool_dialect` with no registry; serving parses and constrains with it in place of `tool_format`'s dialect |
| `loom_source.hpp` | `source.rs`, registered in `src/cli/src/model.rs` |
| `TextModelRunner::ToolGrammarSyntax`, `ReasoningGrammarMarkers` (#1303) | `tool_grammar_syntax`, `reasoning_grammar_markers` of gufo-core's `TextModelRunner`, used by `ScheduledBackend::constrain` |
| `JsonConstraint::ToolSyntax`, `ValueSyntax`, `TaggedArguments` | the same types in `gufo_core::json_constraint`; `ToolFormat::syntax()` gives the built-in models' descriptors, and their grammars are built from them |
| `runner_cli.cpp` (#1303) | `src/cli/src/prompt/loom.rs`, `src/cli/src/bench/loom.rs` |
| `serving.hip: false` | `start_loom` in `src/cli/src/serve.rs`: no GGUF read, no `hipMemGetInfo` in the load log |

Every Loom call goes through `&mut` of the embed handle behind the model's
mutex, as the C API requires. Gufo's recursive mutex covers a cache payload
released inside a runner call; here a released payload queues its
checkpoint, which the next holder of the lock releases. A request, decoder
or checkpoint handle is freed only by its own model (`gufo-loom-embed`
refuses another model's handle).

## Tests

```sh
cargo test --profile gpu-test -p gufo-loom-embed   # library search, header constants, dlopen
cargo test --profile gpu-test -p gufo-loom         # no GPU, no Loom runtime
```

- `gufo-loom-embed`: the library search order, the header's ABI version and
  SDK, symbol resolution; `build.rs` fails when the header and the Rust
  declarations differ.
- `runner_tests` (upstream `runner_logits_test.cpp`, against `fake.rs`, a
  port of `fake_embed.cpp`): the device path without host needs, logprobs
  from the logit rows (greedy equal to the device), penalties and min-p on
  the host, seeded sampling, JSON schemas enforced from the logits, a
  required tool call in the package's native syntax, automatic tools on the
  device until the call marker, a package without a dialect (no tool
  grammar; a reasoning close other than `</think>` turns grammars off),
  hosted and device rows in one batch, each row's execution plan the
  width of the epoch it ran in (#1904), select/advance against the batch,
  the reasoning close from the template, the native grammars accepting
  the templates' own renderings (`qwen_xml`, `gemma4`), and `--speculative`
  refused by a package without a drafter (Gufo 0.39.0's #1374). From Gufo
  v0.43.0: a failed epoch leaves the model lost, a refusal does not
  (#2074); the prompt `/apply-template` returns (#2076); Qwen XML,
  Hermes, Gemma 4 and Inkling 2 calls streaming raw to the server's parser
  (#2075, #2107, #2112); the shared prefix new conversations repeat, after
  the leading system turns (#2080); copy drafts verified from repeated
  context and the gate that keeps them only where they pay (#2079,
  #2087); a span count the compiler rejects widened once (#2086); extra
  stops (#2106);
  `tool_choice: "none"` without tools in the prompt (#2111); checkpoints
  released least recently used first (#2113). From Gufo v0.44.0: parsed
  calls of any size, and withheld text no call took returned as content
  (#2208).
- `tool_scan::tests` (upstream `TestScannedGemma4`, `TestScannedInkling2`):
  the scanned dialects read every prefix of a call as one growing call,
  refuse malformed calls and write the package reader's calls back
  natively.
- `gufo`'s `prompt::tests` and `bench::tests` (upstream
  `text_cli_dispatch_test.cpp`, #1373 and #1374): `prompt`, `chat` and
  `bench` give a package the backend and the draft model of that backend's
  option, as `serve` does, and leave a missing draft model to it; the
  built-in models' drivers refuse one (`tests/text_cli_dispatch.rs`).
- `tests/package.rs` (upstream `package_test.cpp`): presets per GPU (a
  card without `chat` serves its first preset that is not another GPU's
  `chat-` one, #1906), installed and fetched layouts, option overrides,
  missing files, stale private directories (the `flock` owner lock, as
  Gufo's), linked directories, SDK series, unsafe card paths, probing, and
  loom-fun repositories resolved to models against a fake Hub.

## Against Gufo v0.44.0

The C++ build of v0.44.0 and rusty-gufo, both on a runtime built from
v0.44.0's embed sources (hrx-system v0.3.0), served
`loom-fun/unsloth-Qwen3.5-2B-loom` at `0cda9705` (Gufo's functional pin, SDK
0.3) one after the other on gfx1151, 2026-12-22:

- Gufo's conformance suite (`src/models/loom/tools/validation/conformance.py`
  of v0.44.0): 28 of its 29 checks pass on both sides, and the reasoning
  effort check fails on both.
- The same greedy requests (plain chat, thinking, automatic, required and
  no tool calls, a streamed call, `/apply-template`, two turns, two
  conversations sharing a prefix and two long prompts of about 18,000
  tokens), and four concurrent requests with `--sessions 4`, give the same
  outputs.
- Withheld tool syntax (#2208), a call marker in prose and a malformed
  call in requests without tools: the same content and warnings, four on
  each side.

## Against Gufo v0.36.0

`cpp/gufo-cpp-v0.36.0-loom` (Gufo v0.36.0 with Loom, runtime from
hrx-system 0cd370f2 = v0.2.0) and rusty-gufo served
`loom-fun/unsloth-Qwen3.5-2B-loom` (installed by Gufo's `gufo model
install`, preset `chat`, logits on, `qwen_xml`), one after the other on
gfx1151, 2026-11-23, with the same greedy requests: plain chat, thinking off,
automatic and required tool calls, a strict JSON schema, logprobs (top 2),
an image (96x64 PNG), thinking on alone, with tools and with a JSON object,
a streamed request with and without thinking, and a second turn served from
the prefix cache (twice). Content, reasoning, tool calls, finish reasons,
logprobs, prompt and completion tokens, reasoning tokens and cached tokens
are equal in every case (15/15):

- RAM cache (endpoint mode: device checkpoints).
- `--cache-disk`: the first server (image mode, checkpoints as host images)
  and a second one that restored them from disk (equal cached token counts).
- `--sessions 4` with four concurrent requests (batched epochs of width 4):
  each equals its serial output, on both.
- `gufo prompt`, `chat` and `bench` on the package directory: the same
  prompt output and statistics lines; Gufo's runner `chat` prints no
  responses (it waits without a token callback), rusty-gufo's does.

With `AMD_LOG_LEVEL=3`, neither server printed a HIP log line while serving
the package (`gufo diagnose` prints 19), so the Loom process makes no HIP
call. `gufo model list` shows the two installed packages as Gufo does.

`loom-fun/unsloth-Qwen3.8-27B-UD-Q4_K_XL` (smoke, rusty-gufo only): the
same requests complete, with reasoning, tool calls, the JSON schema, the
image and the cache reuse.

## Open

- Reasoning tokens are counted from token sequences, Gufo v0.36.0 counts
  them in the emitted text (`piece_ends`); equal on every comparison above.
- Loom SDK 0.3.0 (Gufo #1588): the runtime refuses packages of the 0.2
  series. `loom_text_embed.h` is Gufo v0.44.0's: ABI 2, with
  `loom_text_embed_verify_batch_drafts` (#2079) and
  `loom_text_embed_output_withheld` (#2208), which the runtime must export,
  and `options_ex.span_capacity` (#2086), all asserted by `layout.c`. The
  comparison against v0.36.0 ran on SDK 0.2.0, the one
  [against v0.44.0](#against-gufo-v0440) on a 0.3 package. Since v0.42.0
  those sources keep the whole sampling record when a request needs logits
  (#1606): a runtime built from earlier ones keeps 16 bytes of it, so a
  32-byte record's penalties and min-p are lost.
- Gufo v0.43.0's copy drafts and their gate (#2079, #2087), extra stops
  (#2106), the mixed host and device epoch (#2084), the shared prefix
  (#2080), grid captures on pass ends (#2089, `gufo-cache`'s planning
  tests) and the raw streaming of Gemma 4 and Inkling 2 calls (#2107,
  #2112), and Gufo v0.44.0's calls of any size (#2208), are checked
  against fakes only; its withheld text (#2208) also on the device, with a
  call marker in prose and a malformed call.
