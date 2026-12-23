# Loom packages

rusty-gufo serves the text models published by
[loom-fun](https://huggingface.co/loom-fun) on Hugging Face, using AMD's
[Loom](https://github.com/ROCm/hrx-system) kernels. They work with the same
APIs as the other models. Loom drives the GPU through its own driver
(libamdf over KFD) and needs no ROCm.

rusty-gufo runs them as Gufo v0.36.0 does (`src/models/loom`, which started
as the community loom-gufo-extension 0.3.6): the server, scheduler and
prompt cache are rusty-gufo's, while each package brings its chat program,
tokenizer, output parser, kernels and drafter, run by the Loom runtime
library `libloom_text_embed` ([verification](#verification)).

> **Experimental.** Loom support is new. Requests with tools or JSON schemas
> decode without the draft model, so they run slower.

## Supported models

Any loom-fun text package, including Qwen3, Qwen3.5, Qwen3.8, Gemma, gpt-oss,
Llama 3.2 and more. New packages work without an update of rusty-gufo, as
long as they are built for the runtime's Loom SDK series (0.3). Image
generation packages aren't supported.

## Run

```sh
gufo model install loom-fun/unsloth-Qwen3.5-2B-loom
GUFO_LOOM_LIBRARY=/path/to/libloom_text_embed.so \
  gufo serve llm --model loom-fun/unsloth-Qwen3.5-2B-loom
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-2B","messages":[{"role":"user","content":"Hello!"}]}'
```

`--model` takes the installed repository name or the package directory
(`gufo prompt`, `chat` and `bench` take it too). In requests, use the model
ID that `/v1/models` lists (here `Qwen/Qwen3.5-2B`). `gufo model update`,
`remove` and `verify` take the same repository name.

Useful options:

- `--sessions N` and `--context N`: how many requests run at once, and how
  long each can be (the package's own context by default). The KV pool holds
  every session's full context and is committed at load.
- `--cache-disk DIR`: keep the prompt cache across restarts (checkpoints
  then travel as host images).
- `--mmproj FILE` or a draft model option replaces the package's vision or
  draft file.
- `--speculative` drafts with the package's drafter, so it needs no draft
  model option; a package without a drafter refuses it instead of decoding
  without drafts.
- `--speculative off` (`gufo serve llm`): decode without the package's
  drafter. A package with one drafts by default.

A package with a drafter verifies proposals on the device. When a
response repeats an earlier stretch of its context (the prompt-lookup rules
of the built-in models), rusty-gufo proposes the copied tokens instead of
the drafter's; Loom verifies them as it verifies its own, so the output is
unchanged. The metrics count copied proposals as drafts, with `lookup` as
their subset. Whether copies pay depends on the package (they speed up
Qwen3.5's DFlash drafter, not Qwen4's MTP drafter), so the runner copies
only in epochs of one row and measures: runs of copying and drafting epochs
are compared by output tokens per millisecond, and copies back off where
they lose.

## The Loom runtime

The runtime library is not built by Cargo. Build it from hrx-system v0.3.0
(`e2c41a72`, the release loom-fun packages target, with Gufo v0.44.0's
`src/models/loom/embed` sources and `-DLOOM_IMPORT_CXX=ON`, which packages
with C++ program sources need), then let rusty-gufo find it. A runtime built
from earlier embed sources lacks `loom_text_embed_output_withheld` (Gufo
#2208) or `loom_text_embed_verify_batch_drafts` (Gufo #2079) and does not
load: build it again. When the hrx-system revision or the embed sources
change, build it again in an empty build directory: objects of the previous
revision would otherwise pass as up to date, or stay behind (Gufo #1675).
It is looked for, in order:

1. `GUFO_LOOM_LIBRARY`, a path to `libloom_text_embed.so`: tried alone when
   set (for development against a runtime outside the install layout).
2. `<prefix>/lib/gufo/libloom_text_embed.so` beside the binary's `bin`, the
   layout Gufo installs.
3. The runtime of the build: when a `loom-text-embed` pkg-config module was
   found while building (`PKG_CONFIG_PATH`), its library.
4. The loader's search path (`LD_LIBRARY_PATH`).

The library is opened when the first package opens, so `gufo` starts, and
serves every other model, without it.

## Platforms

Linux on the Strix Halo GPU (`gfx1151`); the runtime also supports other
AMD GPUs, for which the package's preset follows Gufo's choice (`chat` on
gfx1151, `chat-gfx1150`/`chat-gfx1152` on those APUs, `chat-r9700` or
`chat-16gb` on gfx1201). A package without a `chat` preset, whose presets
are named for its service (`vision-mtp`, `vision-mtp-32k`, ...), serves the
first one it lists that is not another GPU's `chat-` preset, with a warning.

- A Loom model and a HIP model can't share one `gufo serve`: libamdf and
  ROCm's runtime cannot share the GPU in one process, so a server that
  loads a Loom package makes no HIP call. Run them in separate servers.
- Loom streams the weights from disk through pinned staging buffers. The
  runtime raises the soft locked-memory limit (`ulimit -l`) to the hard one;
  since Loom 0.3.0 loading works under the default limit (often 8 MiB) too,
  and a higher limit gives staging more room. In a container, add
  `--security-opt seccomp=unconfined --ulimit memlock=-1`.

## Limits

- Strict tools, JSON schemas, logprobs, min-p and penalties need a package
  built with logits (`llm.logits`). Without them, requests are served
  unconstrained on the device sampler, and the log says so once per load,
  the first time a request needs them.
- Tool grammars follow the package's own call syntax (`chat.call_format` in
  its llm_config.json: Qwen XML, hermes, GLM, Gemma 4, harmony, Llama JSON,
  pythonic or Glimmer). With `tool_choice: "auto"`, harmony and Glimmer
  calls are not constrained, because their call headers start like an
  answer; `required` and named choices are. A package without tool calls
  serves tool requests unconstrained.
- Tool calls in Qwen XML, hermes, Gemma 4 and Inkling 2 syntax stream as
  the model writes them (argument deltas), read by rusty-gufo's parsers;
  calls in other formats arrive whole at the end of the response, as the
  package's output parser reads them, at any size. Text the package's
  reader held back as a call but its parser rejects or finds no call in (a
  call marker in prose, a malformed call) is returned as content, with a
  warning in the log; an unfinished call at the token limit is dropped.
- Greedy output can differ from loom-serve at near-ties, because Loom's
  results depend on batch shape.

## Verification

Unit tests run the runner against a fake runtime (host sampling, grammars,
batching) and the package layer against local package trees, without a GPU.
On the GPU, the same greedy requests against Gufo v0.36.0 built with Loom
give the same output ([checks](../../development/models/loom/CHECKS.md)).
