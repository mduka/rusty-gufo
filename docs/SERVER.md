# Server

`gufo serve` runs one model behind an OpenAI-compatible HTTP API, with the
llama.cpp server's extensions where clients rely on them. Compatibility is a
versioned contract: supported fields behave as documented, and unsupported
fields return explicit errors.

Chat Completions is the main API, including streaming, images and tools.
Responses supports text, images and function tools with optional streaming.
Anthropic Messages supports text, images and custom tools.
The reference protocols are:

- https://developers.openai.com/api/reference/resources/responses/methods/create/
- https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/
- https://developers.openai.com/api/reference/resources/models/methods/list/
- https://platform.claude.com/docs/en/api/handling-stop-reasons
- https://developers.openai.com/api/docs/guides/streaming-responses

The local server does not need to reproduce OpenAI-hosted storage, billing,
organization, or account behavior.

The only supported production platform is Linux x86-64 on Strix Halo.

Contents: [The executable and its models](#the-executable-and-its-models) · [Endpoints](#endpoints) · [Embeddings](#embeddings) · [Reranking](#reranking) · [Videos](#videos) · [OpenAI input token counts](#openai-input-token-counts) · [Responses API Subset](#responses-api-subset) · [Chat Completions Adapter](#chat-completions-adapter) · [Model Discovery](#model-discovery) · [Errors](#errors) · [Authentication and Exposure](#authentication-and-exposure) · [Lifecycle and limits](#lifecycle-and-limits) · [Metrics](#metrics) · [Troubleshooting logs](#troubleshooting-logs)

## The executable and its models

The deployed product is one `gufo` executable. Supported model graphs,
tokenizers and HIP kernels are compiled into it.

The executable provides subcommands rather than separate inference binaries:
`serve` (this page), `arbiter` ([sharing the GPU](ARBITER.md)), `prompt` and
`chat` (one prompt or an interactive conversation, loading the model in
their own process), `bench`, `eval`, `transcribe` (the Qwen3-ASR route of the
transcription endpoint), `video` (one MiniMax H3 video without the server)
and `diagnose`. Their options are in [command-line interface](CLI.md).

### Text serving

Requests share the loaded weights and tokenizer; each request leases a
preallocated session with its own KV, recurrent, graph, activation and logit
state.
`--model` names a GGUF file, or a model directory that a model claims: a
[Loom package](models/loom/README.md) (a directory with a Loom card,
`model.json`) is served on AMD Loom, whose kernels the package brings; that
server makes no HIP call, so a Loom package and a HIP model run in separate
servers. `--sessions N` controls the bounded execution session pool, not the number of
remembered conversations. Checkpoints have separate entry and memory limits;
see [KV cache](KV-CACHE.md#limits). The scheduler batches ready
requests when the model runner supports their execution mode.

Text serving defaults match llama.cpp for context and generation length:

| Setting | Default |
| --- | --- |
| `--context` | `0`: native context from model metadata, per session |
| `--enable-yarn` | Off; Flash-Next requires it for `--context` above 262144 |
| `--max-tokens` | `-1`: until EOS or remaining context is exhausted |
| `--sessions` | `1` |
| Thinking / reasoning effort | On for Qwen (`xhigh`), DeepSeek (`high`), Nemotron and NemoChonk Nano (`high`; it has no off switch); off for Gemma 4, whose template makes it opt-in |

Qwen chat prompts are bounded by the session context, not a fixed size: the
rendered template may use up to 128 bytes per context token (at least 1 MiB).

Clients can set a positive `max_tokens` / `max_completion_tokens` (Chat
Completions) or `max_output_tokens` (Responses). These include reasoning tokens.
Omitting the field uses the server default. A response cannot exceed remaining
context; exhaustion reports `length` or `incomplete`, without discarding earlier
conversation tokens. Reduce `--context` or `--sessions` if their state exceeds
available memory.

Text sampling follows each model's recommended defaults in `serve`, `prompt`
and `chat`. Explicit request values override explicit server options, which
otherwise inherit the effective thinking preset. Null request values inherit
where supported; explicit zero values, including `top_p: 0`, are preserved.
The startup sampling log reports server defaults; requests can override each
setting independently, including when changing thinking mode.

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash 0731 (agentic) | 1.0 | 0.95 | 0 | 0 |
| Qwen3.5, Qwen3.8 27B / Flash-Next, thinking | 1.0 | 0.95 | 20 | 0 |
| Qwen3.5, Qwen3.8 27B / Flash-Next, thinking off | 0.7 | 0.8 | 20 | 1.5 |
| Gemma 4 (Google's generation config) | 1.0 | 0.95 | 64 | 0 |
| Nemotron 3.5 Bolt (NVIDIA's recommendation) | 1.0 | 0.95 | 0 | 0 |
| NemoChonk Nano (the model card's, with min-p 0.005) | 1.0 | 1.0 | 0 | 0 |

Qwen3.6 35B-A3B has no defaults, as in its extension: without sampling
settings it decodes greedily. The defaults of Inkling 2 Mini (temperature 1,
no truncation) and of NemoChonk Nano apply to `serve` alone: their `prompt`
and `chat` keep the command line's sampling, greedy unless `--temperature`
is given, with or without adapters, as in Gufo: these commands take the
defaults of the model's provider, and theirs register none.
Min-p, but for NemoChonk Nano, and frequency penalty default to zero;
repetition penalty is 1.0.
AR and DFlash2/MTP/DSpark use the same target defaults.
Use `--temperature 0` or request `"temperature": 0` for greedy
output; `bench` remains greedy by default. Audio and image generation retain
their own settings.
Use `--think off` or request `"reasoning_effort": "none"` to disable thinking.
DeepSeek maps `minimal`/`low` to `low`, `medium`/`high`/`xhigh` to `high`,
and `max` to `max`.

Sources: [Qwen27B](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices),
[DeepSeek 0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/README.md),
[DeepSeek thinking defaults](https://api-docs.deepseek.com/guides/thinking_mode).
DeepSeek's 0.95 top-p is its agentic recommendation; neutral penalties and
disabled unspecified filters are the server's defaults.

```sh
cargo build --release -p gufo

./target/release/gufo serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 1 \
  llm \
  --model models/qwen.gguf \
  --context 4096
```

Cancellation preserves successfully executed state for continuation; failed
model operations invalidate mutable state.
Generation responses include:

```text
Server-Timing: ttft;dur=<milliseconds>, inter_token;dur=<milliseconds>
```

When `stream_options.include_usage` is enabled, the terminal Chat Completions
usage chunk also includes a namespaced `usage.gufo` object. It reports
privacy-safe scheduler and stage metrics used by
`tools/serving/gufo-serving-bench.py`: queue, prefill, decode, TTFT and ITL timing;
actual prefill work; cache use; logical concurrency; physical execution width;
and the executed plan. Prompts, generated text, local paths, request IDs, and
token IDs are excluded. `tools/serving/gufo-interface-bench.py` reads the same
metrics to separate connection, framing and token-arrival cost from generation.

DeepSeek V4 Flash batches up to eight active requests. Each request owns its
attention caches, compressor state, position, and sampling state. Dense and
expert projections share weight reads across the batch; one request uses the
single-session path.

With `--dspark-model <support.gguf>`, DSpark is selected automatically unless
`--speculative off` is explicit. Greedy and sampled requests keep independent
samplers, cache state and draft policies. C1 uses point-mass proposals and
retains seeded AR token identity; filtered sampled C>1 can use compact
probabilistic proposals with exact p/q acceptance and residual correction.
That route preserves the target distribution with its own seeded trace.
Request decoding leaves EOS and later speculative tokens out of the reusable
checkpoint. Fixed-length benchmarks may continue through EOS.
See the [DS4 benchmark and quality contract](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/deepseek-v4-flash/BENCHMARKS.md).

Qwen3.8-Flash-Next uses the same scheduler, with independent recurrent, KV,
indexer, sampling and MTP state per session. Prefix checkpoints retain complete
state; `--cache-disk` adds restart-safe reuse. MTP draft length adapts within the
configured ceiling. Sampled MTP proposals use p/q acceptance and residual
correction; greedy verification follows target argmax. Draft and verification
work can batch across ready requests. See the
[Flash-Next benchmark and quality contract](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-flash-next/BENCHMARKS.md).
Flash-Next's native context is 262144. `--context` above it requires
`--enable-yarn`, which enables YaRN up to factor context / 262144; the server
refuses to start without the flag, and the flag is an error at or below
262144. A session keeps the native rotation while it holds at most 262144
tokens and takes the smallest whole factor covering its positions past that,
re-rotating its cached keys when the factor changes; see the
[measurements](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323981940),
the
[opt-in proposal](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323982386),
the
[accuracy check](https://github.com/gufo-org/gufo/pull/350#issuecomment-6234093998)
and [Qwen3.8 Flash-Next](models/qwen3.8-flash-next/README.md) for the memory
cost.

Each model chooses its prefill chunk and declares a scheduling profile: the
prompt tokens one pass covers beside decoding requests, how many layer groups
such a pass may be split into, and how many requests one decode step between
groups may batch. A model that splits prompt passes by layers (Qwen3.8 27B,
dense Qwen3.5, Qwen3.8 Flash-Next, DeepSeek V4 Flash, Nemotron 3.5 Bolt,
Inkling 2 Mini and NemoChonk Nano) keeps its full pass width and runs a decode
round of the other requests between layer groups, so they keep decoding while
a long prompt prefills; the
groups take about 250 ms each, from the measured prefill rate, and a prompt
within 512 tokens runs unsplit unless its context is deep: once passes of a
few tokens have been timed at their depth, such a pass splits into groups of
about 250 ms of that time too. Gemma 4 and Qwen3.6 35B-A3B run unsplit
passes of 512 tokens beside decoders, as their extensions declare. A prompt
that one pass finishes goes before longer ones. A lone request keeps the
profile's pass width while another session is free, so a request arriving
during it waits for one such pass, and the model's own, possibly wider, pass
when every session is taken; beside a waiting short prompt or a pending
capture it stops after 512 tokens. `--prefill-chunk` is ignored with a warning.
`usage.gufo` reports `max_prefill_layer_groups` and `prefill_yield_rounds`
(the decode rounds other requests ran inside this prompt's passes, whose time
`prefill_ms` excludes).

Qwen image requests reuse decoded and resized RGB pixels using a fast lookup
hash and exact encoded-byte comparison under the preprocessing version and
whether the `low` dimension bound applies. `high`, `original`, and `auto` share
entries. Each loaded Qwen runner retains up to 128 MiB of encoded bytes and
resized pixel vectors combined, evicting least-recently-used images; entry
metadata is also bounded. `cache_prompt: false` bypasses this reuse as well as
continuation reuse.
Requests share immutable buffers, so eviction does not invalidate an in-flight
request. This CPU cache is separate from the RAM cache budget below and is not
written to disk. A resized 1920×1080 screenshot takes about 6 MiB of RGB storage,
plus its encoded bytes. The compressible test screenshots fit 21 entries in
this budget; larger encoded files reduce that count. Warm history still pays
for prompt rendering, tokenization and the existing pixel/position identity
hash; a new screenshot still needs vision encoding and prefill.

`--cache-ram-bytes 0` (the default) selects an automatic checkpoint budget capped
at 32 GiB and half the available host RAM after model/state allocation, respecting
container limits. Available RAM is `MemAvailable` minus the memory it counts
in CMA pages: `CmaFree` and the page cache the rest of the CMA area may hold
(at most `Active(file)` plus `Inactive(file)`). CMA pages, such as the
kernel's KHO scratch area on Ubuntu 26.04, only hold movable pages, not GPU
allocations, and reclaiming their page cache frees only CMA pages. The area is
`CmaTotal`, but KHO scratch is outside it, so the process takes the most
`CmaFree` it has seen as the area's size: page cache that fills the scratch
before the server sees it free still counts as available. A `CmaFree` above
`CmaTotal` in `/proc/meminfo` means the kernel keeps such a scratch area
(about 8.7 GiB on a 128 GiB Strix Halo); unless the host uses kexec handover,
booting with `kho=off` gives that memory back. 27B also checks HIP free
memory. A positive value sets a byte cap that may exceed the automatic budget,
up to `MemAvailable` minus the larger of those CMA pages and a 4 GiB host
reserve (within a container, its limit minus 4 GiB). The OS keeps its reserve
in the CMA pages, which the cache cannot pin, so the two are not subtracted
together. The startup line reports both as `automatic_bytes` and `max_bytes`.
In a container with a memory limit, the cache is budgeted against the room
under the limit, and session state against the GPU memory it uses, unless the
kernel charges GPU memory to the container.
`--cache-ram-reserve-bytes N` replaces the 4 GiB reserve with `N` everywhere it
applies: the explicit-cap ceiling, the shortfall that makes the cache release
memory and refuse new work, and the refusal message. With it set, the
automatic budget is that ceiling instead of half the available RAM, and the
32 GiB cap does not apply. The free-page growth floor uses the larger of 4 GiB
and `N`, so a smaller reserve never lets page creation force compaction.
The pinned disk staging buffer comes out of that ceiling, and `max_bytes`
excludes it.
The 128 checkpoint records are independent of `--sessions`; more than one can
belong to a conversation.
The cache pins pages for up to about 89% of its budget: before each prefill a
helper thread commits them until 512 MiB is free (1 GiB for dense Qwen and
DeepSeek V4 Flash, 2 GiB before 512 prompt tokens or more), and a capture that finds no free space commits more; the rest covers
cache metadata as it grows. Before readiness it commits the model's warm share of
them (`--cache-ram-warm-bytes`: 2 GiB for dense Qwen and DeepSeek V4 Flash, else 512 MiB), and free pages beyond that go back to the system
after 30 s without cache work. Growth stops early while the host would keep less than
its reserve available (4 GiB, or `--cache-ram-reserve-bytes`). The pages hold checkpoint state and rows, partial tails and
idle-session spill; there is no separate spill option.
Under pressure, optional copies give way before another conversation's last
useful checkpoint.

`--cache-ram-bytes off` keeps no RAM cache. The server retains and captures no
checkpoint in RAM and pins no cache memory, except up to 512 MiB of backing
that disk captures copy through when `--cache-disk` is set. Each session still
reuses its own live state, and `--cache-disk` keeps working, its checkpoints
going to disk alone. See [KV-CACHE.md](KV-CACHE.md#limits) for what off keeps
and drops.

Every text model continues through Gufo's component cache
([what a checkpoint holds](KV-CACHE.md#what-kv-cache-means-here)).
Qwen27B retains checkpoints in both AR and DFlash2 modes. A checkpoint
includes target KV and recurrent state, image-prefix identity, sampled frontier
and pending output tokens. DFlash2 also retains its independently positioned
ring KV, pending target features and draft controller state. MTP is
unsupported on Qwen27B.

On Qwen27B, the dense Qwen3.5, Qwen3.6 35B-A3B and Nemotron 3.5 Bolt, a
prompt cancelled during prefill keeps the passes it completed, as in Gufo
0.34.0: the prompt sent again continues after them. The Qwen models stop the
pass in progress between two layers and return to its start without copying
the state; Nemotron finishes it first.

Qwen3.8 Flash-Next captures the intermediate and prompt checkpoints a prefill
pass covers inside that pass, up to four per pass, instead of ending the pass
at each, and a cancelled prefill keeps the frontier it reached. A step that
ends at a checkpoint reads the n-gram rows of the tokens after it, so the next
step does not wait for them; the request log line reports the n-gram rows a
request gathered (`ngram_rows`, with `ngram_dedup_rows`, `ngram_cache_hits`
and `ngram_disk_reads`).

Qwen3.8 Flash-Next and Qwen4-35B-A3B read n-gram table rows from the model
file for every token. When the file sits on a spinning disk, or on storage
whose random reads take 2 ms or more (ZFS pools, network shares; probed with
up to 32 direct reads when the OS does not say), the server copies the table
into RAM at load if it fits beside every session at full context and the
host's free floor: 11 GiB for Qwen4-35B-A3B Q4, about 75 s from a disk. The
log line `event=ngram_table` shows the choice (`reason=solid_state`,
`unknown_storage`, `probe_fast`, `rotational`, `probe_slow`, or `no_room`
when it did not fit); a resident table's requests report no n-gram rows.
Moving the model to an SSD avoids both the copy and the slow reads.

Prompt reuse is enabled by default; how the cache finds, retains and
evicts that state is described in [the KV cache](KV-CACHE.md).
`cache_prompt: false` on
`/v1/chat/completions`, `/v1/responses`, `/v1/completions` or `/completion`
bypasses memory and disk lookup for that request; the result can still
populate the cache. `null` keeps the default, `true`. DeepSeek and Qwen tool
requests retain a checkpoint before the assistant-generation suffix, including
when a client drops the interrupted assistant and appends `"."` after a tool result. DeepSeek
also accounts for tokenization changes where adjacent user/tool turns join.
Qwen requests retain this checkpoint with thinking enabled or disabled.
Warm continuations preserve the reused frontier before prefill and save the
new stable boundary too. A second full-prompt checkpoint enables exact retries
without prefill; all copies share the same RAM cache budget.
Exact live continuations reuse generated tokens. The server reports cached
and newly processed tokens separately; resuming from the checkpoint processes
the short suffix. System instructions, tool definitions and image identities
must match the retained prefix.

`cache_persist: false` on the same endpoints keeps the request's own
checkpoints off [`--cache-disk`](KV-CACHE.md#the-disk-tier): they stay in RAM
and leave with RAM eviction or a restart. The request can still restore disk
checkpoints that other requests wrote, and a later request without the flag
that sends the same prefix can write its own. `null` keeps the default, `true`.
Each response echoes the value it applied as a top-level `cache_persist`
boolean, `true` by default, so a client can confirm that the server honoured
the flag. Streams carry it on the finishing chunk and the usage chunk (Chat and
text completions) or on the final `response` object (Responses), never on a
content delta.

`cache_capture: false` on the same endpoints reuses matching checkpoints but
keeps nothing new from the request in RAM or on disk, and no live frontier;
when memory is short it can still use up another conversation's in-memory
state. See [the cache reference](KV-CACHE.md#what-invalidates-reuse). `null`
keeps the default, `true`. A non-boolean returns 400: `invalid_cache_capture`
on Chat and Responses, `invalid_request` on the text completion endpoints, as
for `cache_persist`.

Qwen image identity is checked only for images consumed before each checkpoint.
Appending an image reuses the preceding text/image state in RAM or on disk;
changing, removing or moving an earlier image invalidates checkpoints after it.
New images get a checkpoint before assistant framing so later turns do not
encode or prefill them again.
With `preserve_thinking=false`, a new user turn removes reasoning from the
preceding tool cycle. The server retains the state before that cycle and processes
its changed suffix again.

A loaded Qwen vision sidecar is prepared while the model loads, before the RAM
cache is sized and before readiness: the server hashes the complete sidecar for image
cache identities and uploads the encoder weights, so neither happens in the
first image request and admission's free device memory already excludes them.
The weights stay resident even if no image arrives, including a sidecar
auto-discovered as `mmproj-BF16.gguf` in the model's directory or its parent.
The startup line `event=vision_prepared` reports `resident_bytes`,
`identity_ms` and `upload_ms`. Startup fails if the upload does not fit. Image
encoding scratch is still allocated per image.

`SIGINT` and `SIGTERM` cancel active requests and drain accepted disk writes
before exiting. `--cache-disk DIR` defaults to 8 GiB retained on disk.

`--cache-disk-bytes` counts every file the cache manages,
including temporary files of unfinished writes and files a crash left
unreferenced. Restarting with a lower budget removes those first, then the
oldest checkpoints by creation order, until the directory fits; use history does not
survive a restart. One server owns the directory: a second one fails
at startup, after loading its model but before committing its RAM budget, with
an ownership error naming the directory. The lock does not wait: a restarted
server fails if its predecessor is still draining disk writes when the new one
finishes loading its model.
Do not share a directory with another model server; the cache removes
their checkpoint and temporary files too, including writes in progress.
The directory uses Gufo 0.34.0's format, so a Gufo server of the same model
reads it too. Checkpoint files of earlier rusty-gufo releases (`*.kvc`) are
neither read nor removed; delete them by hand.
`--cache-disk-max-age` retires checkpoints not stored or restored within the
limit, at startup and while idle; see the
[cache reference](KV-CACHE.md#component-cache-budgets).
The server ignores `--cache-disk-staging-bytes` and logs
`event=option_ignored`. Writes and restores stream each checkpoint through an
internal 8 MiB pinned buffer of 1 MiB pieces: writes move one piece at a time,
restores read and check eight pieces in parallel while copying others out.
Remove the option from command lines.

### Hardware compute queues

The gfx1151 command processor keeps eight compute queues mapped at once,
counted across every process on the device. Past that total the firmware
scheduler time-slices them even when all of them are empty: the GPU then
reports a busy engine at its top shader clock and draws about 26 W above idle
for as long as the processes live. Queues are claimed on a process's first HIP
dispatch and never released — neither `hipStreamDestroy` nor `hipDeviceReset`
gives one back — so the count is fixed at startup, and the first dispatch costs
two queues whatever the configuration. Four HIP processes is therefore the
ceiling on one device, gufo or otherwise.

Each server reads the queues already in use from
`/sys/class/kfd/kfd/proc/*/queues/*/type`, which is world-readable and so
includes processes gufo does not own, then exports `GPU_MAX_HW_QUEUES` before
loading a model and logs a `queue_budget` event. That event is INFO-tier and
follows `--log-level` like the rest of the startup diagnostics; the
`queue_budget_exceeded` warning below is WARN-tier:

| Server | `GPU_MAX_HW_QUEUES` | Resident compute queues |
| --- | ---: | ---: |
| `serve llm` | 2 | 3 |
| `serve tts` | 1 | 2 |
| `serve asr` | 1 | 2 |
| `serve image`, `serve video`, `serve embedding` | runtime default | up to 5 |

Text and audio caps are measured to cost no throughput: `serve llm` is flat from
the runtime default down to a single queue at one and at four concurrent
requests, and both audio servers are flat within run-to-run noise. Image,
video and embedding are unmeasured, so they keep the runtime default
unless the device is too busy to hold it.

The cap is only ever lowered to fit the free slots, never raised to fill them,
so a server's throughput does not depend on the order the servers started. A
`GPU_MAX_HW_QUEUES` set by the operator is always left alone, but it is still
checked: a cap of N resolves to at most N + 1 resident queues, so a value that
will not fit is reported even though it is honoured. When a server cannot fit,
it logs a `queue_budget_exceeded` warning and starts anyway.

### Sharing the GPU with other servers

Servers on one device compete for it: beside text generation, streamed speech
falls below real time. With `--arbiter HOST:PORT` a server reports to a
`gufo arbiter`, which throttles text generation while a streamed TTS falls
behind; the text scheduler then pauses between steps for its grant. Without
the option nothing of this runs. [Sharing the GPU](ARBITER.md) describes the
rules, the protocol and the measurements.

### Reasoning controls

`--think auto` uses the model's default. Qwen27B and Flash-Next match the
official Jinja: thinking enabled, `xhigh` effort, prior reasoning preserved.
Use `--think off` or `chat_template_kwargs.enable_thinking=false` for direct
answers. DeepSeek defaults to thinking with `high` effort. Quality comparisons
must use the same reasoning mode and effort.

`--reasoning-budget N` caps reasoning at N tokens on Chat, Responses and
Messages requests, as in llama.cpp: `-1` (the default) is unlimited and `0`
ends reasoning at once. Chat and Responses override it per request with
`reasoning_budget_tokens` (`-1` keeps the server default), and Messages with
`thinking.budget_tokens` when `thinking.type` is `enabled`. Tokens are counted
from the reasoning start, including the newline after Qwen's `<think>`. Once
the budget is spent and the last token completes its UTF-8 character, the
model's reasoning end is forced: `\n</think>` for Qwen, `</think>` for DeepSeek.
For an ASCII Qwen response that reaches the cap, N generated reasoning tokens
precede `</think>`. A natural end can use fewer tokens, and completing a UTF-8
character can require more. A Qwen `<tool_call>` also ends reasoning, and with
structured output or tools so does the constraint grammar leaving reasoning (a
reasoning end written in ordinary text tokens, or a native call header), after
which the budget forces nothing into the answer. The budget covers the initial
reasoning phase. Later `<think>` spellings remain literal
answer or tool-argument data, consistent with the server's response framing.

Chat and Responses also accept llama.cpp's older `thinking_budget_tokens`
spelling for existing clients; a non-null `reasoning_budget_tokens` takes
precedence. Request budgets must fit a signed 32-bit integer; Messages budgets
must also be positive. The server does not automatically reserve part of
`max_tokens` for the answer: clients must set a smaller reasoning budget when
they need that room.

`--api-compat llama.cpp` follows llama.cpp where its request semantics differ
from the default (`--api-compat gufo`, Gufo's): Messages with `thinking.type` `enabled` and no `budget_tokens`
get a 10000-token budget, a Responses `reasoning` input item without readable
text is ignored, and the Responses `reasoning` object passes unknown members
while checking `summary` (`auto`, `concise` or `detailed`). The default,
`gufo`, keeps the server budget, accepts `reasoning` input items only in the
shape the server emits (encrypted content is rejected) and rejects `reasoning`
members other than `effort` and `summary`.

Keep `reasoning_effort` (Chat) or `output_config.effort` (Messages) consistent
across turns while thinking is enabled: Qwen and DeepSeek render the effort
instruction into the prompt, so changing it changes the prompt prefix and can
force a full conversation prefill.

`POST /v1/chat/completions` accepts top-level `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and Pi/llama.cpp-style
`chat_template_kwargs`:

```json
{
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high",
    "preserve_thinking": false
  }
}
```

Pi's native DeepSeek request shape is also accepted:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

`thinking.type` accepts `enabled` or `disabled`. DeepSeek also accepts
`thinking_mode` (`thinking`, `chat`, or `auto`) in `chat_template_kwargs`.
Conflicting controls return `invalid_reasoning`. In template kwargs,
`enable_thinking=false` suppresses the configured effort, matching Qwen's
Jinja; a non-off top-level `reasoning_effort` explicitly enables reasoning.
Generated reasoning is returned as `reasoning_content` in ordinary and
streaming Chat Completions responses. Per-model effort mappings and history
policies are documented in the model cards under `docs/models/`.

The server uses compiled model-specific formatters and validates recognized
artifact template hashes during model loading. It does not accept custom Jinja.

Pass the supported GGUF or safetensors directory through `--model`, with the
matching projector or speculative sidecar where needed. Loaders validate
tensor inventory, dimensions, quantization and tokenizer metadata. Model
artifacts supply weights and metadata; executable kernels and templates are
compiled into the binary. See [model cards](models/README.md) for concrete paths
and supported modes.

## Endpoints

### Text endpoints

A text server (`gufo serve llm`) answers:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models` (alias `/models`) | Loaded model aliases and capabilities ([model discovery](#model-discovery)) |
| `POST` | `/v1/chat/completions` | Chat, streaming, images, tools, structured output ([Chat Completions](#chat-completions-adapter)) |
| `POST` | `/v1/responses` | Text, images, function tools, structured output, streaming ([Responses](#responses-api-subset)) |
| `POST` | `/v1/messages` | Anthropic Messages: text, images, thinking and custom tools ([adapters](#responses-api-subset)) |
| `POST` | `/v1/completions`, `/completion` | Raw text completion (OpenAI legacy and llama.cpp forms) |
| `POST` | `/v1/chat/completions/input_tokens`, `/v1/responses/input_tokens`, `/v1/messages/count_tokens` | Input token counts without generation ([token counts](#openai-input-token-counts)) |
| `POST` | `/apply-template` | The rendered prompt of a Chat Completions body, as llama-server returns it |
| `POST` | `/tokenize`, `/detokenize` | llama-server's token IDs of raw text, and the text of token IDs ([tokenizing](#tokenizing)) |
| `GET`, `POST` | `/lora-adapters` | The registered text adapters and their default scales; `POST` replaces the defaults ([text adapters](#text-adapters)) |
| `GET` | `/props`, `/slots` (alias `/v1/slots`) | llama-server's server properties and per-session slots ([metrics](#metrics)) |
| `GET` | `/health` (aliases `/v1/health`, `/healthz`, `/`) | Process liveness and GPU context |
| `GET` | `/ready` (aliases `/v1/ready`, `/readyz`) | Model and backend readiness |
| `GET` | `/metrics` (alias `/v1/metrics`) | Prometheus-format operational metrics |
| `POST` | `/infill` | Not implemented: 501 |
| `POST` | `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` | 501 on a text server; `gufo serve rerank` serves them ([reranking](#reranking)) |

### Other model services

| Method | Path | Condition |
| --- | --- | --- |
| `POST` | `/v1/embeddings` | EmbeddingGemma 2 serving is configured with `gufo serve embedding`.  A text server answers 501, and other servers answer 404 |
| `POST` | `/embeddings`, `/embedding` | llama.cpp's non-OpenAI embeddings form, on the same `gufo serve embedding` process; other servers answer 404 |
| `POST` | `/v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `/v2/rerank` | `gufo serve rerank` (Qwen3-Reranker-0.6B). A text server answers 501, and other servers answer 404 |
| `POST` | `/v1/audio/transcriptions` | `gufo serve asr` (Qwen3-ASR, Nemotron 3.5 ASR) |
| `GET` | `/v1/realtime?intent=transcription` | `gufo serve asr`: OpenAI's realtime transcription WebSocket, live for Qwen3-ASR and Nemotron 3.5 ASR |
| `POST` | `/v1/audio/diarizations` | `gufo serve asr --diarization-model`: who talks when in an audio file (only in rusty-gufo) |
| `POST` | `/v1/audio/embeddings` | `gufo serve asr --speaker-model`: the prints of voices, for clients that compare them themselves (only in rusty-gufo) |
| `POST`, `GET` | `/v1/audio/known_speakers` | `gufo serve asr --diarization-model`: learn voices, list the sets of them (only in rusty-gufo) |
| `GET`, `DELETE` | `/v1/audio/known_speakers/{id}` | One set of known voices |
| `POST` | `/v1/audio/speech` | `gufo serve tts` (Qwen3-TTS, OmniVoice, VoxCPM2) |
| `GET` | `/v1/audio/speech/stream` | `gufo serve tts`: the vLLM-Omni incremental-text WebSocket |
| `GET` | `/v1/audio/voices` | `gufo serve tts`: the voices a request may name |
| `POST` | `/v1/images/generations`, `/v1/images/edits` | `gufo serve image` (Qwen-Image-2.1) |
| `POST` | `/sdapi/v1/txt2img`, `/sdapi/v1/img2img` | `gufo serve image`: the [A1111 image API](#a1111-image-api). A text server answers 501 |
| `GET` | `/sdapi/v1/loras` | `gufo serve image`: the `--lora` adapters, as stable-diffusion.cpp lists them. A text server answers 501 |
| `GET` | `/sdapi/v1/options`, `/sdapi/v1/sd-models`, `/sdapi/v1/samplers`, `/sdapi/v1/schedulers`, `/sdapi/v1/upscalers`, `/sdapi/v1/latent-upscale-modes`, `/sdapi/v1/progress` | `gufo serve image`: A1111 discovery |
| `POST` | `/sdapi/v1/options` | `gufo serve image`: accepts the served model as `sd_model_checkpoint` |
| `POST` | `/v1/videos` | `gufo serve video` (MiniMax H3): creates a job ([videos](#videos)). Other servers answer 503 |
| `GET` | `/v1/videos/{id}`, `/v1/videos/{id}/content` | `gufo serve video`: a job's status, and its video once completed |
| `DELETE` | `/v1/videos/{id}` | `gufo serve video`: cancels a job and deletes its files |

As in llama.cpp, vLLM, TEI and Ollama, these routes ignore request fields they
do not know, so a client that adds one still works. Known fields whose behavior
a route cannot provide, such as transcription logprobs or video reference
images, are refused with 400 rather than dropped.

Use `gufo serve image --model SNAPSHOT_DIR` for
[Qwen-Image-2.1](models/qwen-image-2.1/README.md) and its eight-step Turbo
checkpoint. Generation accepts JSON; editing accepts multipart PNG/JPEG
references. Both return base64 PNG data and work through llama-swap's image
routes. An omitted `steps` takes `--steps-default N` (2 to 100) when it is
given, else the checkpoint's default (40, Turbo 8). LoRA
adapters registered with `--lora NAME=PATH` are selected per request with the
`loras` field, which edit forms carry as JSON text; see
[LoRA adapters](models/qwen-image-2.1/README.md#lora-adapters).

Flat fields select classifier-free guidance and image to image on both
routes; edit forms send them as plain form fields, `guidance_scale` and
`strength` as JSON numbers:

| Field | Behavior |
| --- | --- |
| `negative_prompt` | Text the result moves away from, at most 64 KiB. Used only with a `guidance_scale` above 1 |
| `guidance_scale` | 0 to 100; omitted is the model default (1, unguided, for Qwen-Image-2.1 and Turbo). Above 1, every step runs the prompt and the negative prompt (empty when omitted) |
| `strength` | 0.01 to 1, default 1: the share of the `steps` schedule that denoises the start image (the last `steps × strength` steps). Below 1 requires a start image |
| `image` | Generations only: the start image, as base64 or a base64 data URL; URLs are not fetched |
| `mask` | Edits only: inpainting, an upload the size of the first image whose transparent pixels repaint; it counts toward the uploads' bytes and pixels. Qwen-Image-2.1 resizes it to the output size and repaints every 16 × 16 block holding a pixel with alpha below 128, at any `strength` (at 1 from pure noise); the rest of the start image is kept |

Below full strength or with a mask, the first image of an edit is the start
image and further images stay references. With `size` `auto`, a start image
keeps its own size on the 32-pixel grid, also at full strength. A model
without guidance, image to image or inpainting refuses a non-empty
`negative_prompt`, a `guidance_scale` above 1, a `strength` below 1 or a
`mask` with 400, as does a mask that repaints no pixel or no block. A request that
does not fit into the free GPU memory answers 503 `insufficient_gpu_memory`
and the server keeps serving; fewer or smaller reference images may fit. A
lost GPU context fails health and readiness with 503 `device_lost` and runs
the shutdown described under [Lifecycle and limits](#lifecycle-and-limits).
Each image logs an `event=generated` line with the mode (`generate`, `edit`,
`txt2img`, `img2img`), seed, size, reference count and steps, then
`init_image=WxH strength=S` with a start image and `guidance_scale=` (the
requested scale, else the one the model applied), then the phase timings.

Qwen3-TTS serving is enabled with a dedicated model process. All three 12Hz
1.7B variants are supported; the variant is detected from the checkpoint's
`tts_model_type` and determines both the advertised model id and the request
fields that are required:

```sh
./target/release/gufo serve --port 8080 tts \
  --model models/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

Start ASR separately with `gufo serve asr --model DIR`. Both speech
commands accept `--model`, `--context`, and `--served-model-name` (repeatable;
the first is primary), plus the shared HTTP options. Context defaults are 4096 for TTS and 1024 per chunk
for ASR. Route separate model processes through llama-swap when one public
API URL should offer both synthesis and transcription.

| Variant | Model id | Voices | Additional required fields |
| --- | --- | --- | --- |
| CustomVoice | `qwen3-tts-12hz-1.7b-customvoice` | `talker_config.spk_id` names | `voice` |
| VoiceDesign | `qwen3-tts-12hz-1.7b-voice-design` | `voice-design` | `instructions` |
| Base | `qwen3-tts-12hz-1.7b-base` | `voice-clone` | `reference_audio`, plus `reference_text` unless `voice_clone_mode` is `speaker_embedding_only` |

An [OmniVoice](models/omnivoice/README.md) model directory serves through the
same command: model id `omnivoice`, voices `auto` and `voice-design` plus any
presets, an automatic voice when a request names no voice, and optional
`instructions` and reference audio. So does [VoxCPM2](models/voxcpm2/README.md),
from its model directory or an audio.cpp GGUF file: model id `voxcpm2`, the
same voices and conditioning, and cloning with or without a transcript
(`voice_clone_mode: speaker_embedding_only` conditions on the recording
alone).

The service checks requests against what the loaded model supports (its TTS
conditioning capabilities): whether synthesis without a reference is
possible, whether `voice` is required and which voice a request without one
gets, whether reference audio is unsupported, optional or required, whether
presets apply, and whether `instructions` are unsupported, optional or
required. A Qwen3-TTS variant implies its row of the table below. Requests
with a field the model doesn't support are rejected (`unsupported_field`).

`GET /v1/audio/voices` lists the advertised voices. CustomVoice exposes the
speaker names in `talker_config.spk_id`, while VoiceDesign and Base expose a
single placeholder name because their timbre comes from `instructions` or
`reference_audio` per request.

A Base checkpoint can additionally advertise operator-registered named voices,
so clients select a speaker by name instead of uploading a reference clip on
every request:

```sh
./target/release/gufo serve tts \
  --model models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=voices/clear-english-voice.wav \
  --voice narrator_ita=voices/clear-italian-voice.wav
```

`--voice NAME=PATH` is repeatable. The reference transcript comes from
`--voice-text NAME=<transcript or path>`, which is also repeatable and may
appear before or after its matching `--voice`:

```sh
./target/release/gufo serve tts \
  --model models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=voices/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=voices/clear-english-voice.wav \
  --voice-text narrator_eng=voices/clear-english-voice.txt
```

A `--voice-text` value that names an existing file is read for its contents;
anything else is used as the transcript itself. Resolution order is
`--voice-text`, then a `.txt` sidecar beside the WAV
(`clear-english-voice.txt` for the example above), and with neither the preset
falls back to `speaker_embedding_only` cloning, which needs no transcript.

`--voice-lang NAME=LANGUAGE` binds a language to a voice. It supplies the
default when a request omits `language`, so a caller naming an Italian voice
does not have to repeat it -- without this the request would fall back to the
global `english` default and synthesize the voice in the wrong language. An
explicit request `language` still wins, so a voice can be driven in another
language deliberately.

A transcript that does not match its reference audio is worse than no
transcript: synthesis runs to the `max_new_tokens` cap, so a short input can
return several minutes of unusable audio. Preset names join
`voice-clone` in `/v1/audio/voices`, and a request naming a preset must not
also send `reference_audio`, `reference_text`, or `voice_clone_mode` --- the
preset already supplies them. Presets require a Base checkpoint; CustomVoice
selects a trained embedding and VoiceDesign is driven by `instructions`, so
neither has anything to apply them to. OmniVoice and VoxCPM2 accept presets
as well.

`POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`,
`speed`, `language`, `instructions`, `seed`, `max_new_tokens`, `greedy`,
`stream_format`, talker `temperature`/`top_k`/`top_p`/`repetition_penalty`, and
predictor `subtalker_dosample`/`subtalker_temperature`/`subtalker_top_k`/`subtalker_top_p`.
Base, OmniVoice and VoxCPM2 additionally accept `reference_audio`, `reference_text`, `voice_clone_mode`.
Unknown fields are ignored. `response_format` supports buffered `wav` and
streaming `pcm`; `stream_format: "sse"` emits OpenAI audio events with base64
PCM. `speed` supports `1.0` only; input is capped at 16384 UTF-8 bytes and
`max_new_tokens` at 8192 (default 3000). Output is mono 16-bit PCM at the
model's sample rate (24 kHz for Qwen3-TTS and OmniVoice, 48 kHz for
VoxCPM2), which the WebSocket's
`audio.start` events report. A synthesis result at another rate fails with
500 `invalid_audio`, buffered or streamed.

Speech requests take turns on the device in arrival order, except with
Qwen3-TTS on a GPU, which synthesizes up to 8 requests at once (half of
`--context` when that is smaller), one codec frame for all of them per step.
Each request produces the same audio as on its own. Up to 16 more wait for a
slot; a request beyond that fails with 500 `generation_failed` (`audio request
queue is full`). A waiting or running request whose client disconnects
leaves at its next frame.

`GET /v1/audio/speech/stream` upgrades to the vLLM-Omni incremental-text
WebSocket protocol. [TTS streaming examples](models/qwen3-tts/README.md#sampling-and-streaming)
cover per-session configuration, audio events and optional sentence/clause
segmentation. Output streaming does not change model prompt construction.
HTTP/1.1 streams use chunked transfer encoding; failed generation omits the
terminal chunk so clients can detect truncated audio. SSE also reports an error
event, while WebSocket speech reports an error without `audio.done`.

Qwen3-ASR serving uses its own model process:

```sh
./target/release/gufo serve asr \
  --model models/Qwen3-ASR-1.7B
```

`POST /v1/audio/transcriptions` accepts OpenAI-compatible multipart fields
`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, and
`max_tokens`, and `stream`. The native route is deterministic (`temperature=0`)
and supports `json`, `text`, `verbose_json` and `diarized_json`. `stream=true`
with JSON emits OpenAI transcript delta/done events. Long uploads are split
within model capacity; `max_tokens` applies per chunk. A request without
`max_tokens` (OpenAI clients omit it) gets the model's default budget, 256 for
Qwen3-ASR, as do realtime transcription turns; `max_tokens` is bounded by the
model's maximum, 512 for Qwen3-ASR. With `response_format=verbose_json`,
`timestamp_granularities[]=word` or `timestamp_granularities[]=segment`
selects one kind of timing; repeat the field to request both. Omitting it
keeps all available timings. The server returns only rows the model
supplies, and it still checks all timestamps and reports incomplete
alignment when one kind is selected. Other response formats refuse the
option (400 `unsupported_option`), and a value other than `word` or
`segment` is refused with 400 `invalid_timestamp_granularity`. Logprobs
(`include[]`) are refused; unknown fields are ignored. A field other than
`timestamp_granularities[]` that is given twice is refused with 400
`invalid_multipart`.
Serve decodes the `file` (WAV, FLAC, MP3, Ogg Vorbis or Opus, WebM Vorbis or
Opus, M4A/MP4 AAC, ALAC or Opus, raw AAC; up to 8 channels, 192 kHz and the
model's longest audio, 30 minutes for both models) and passes every model
mono audio at its input sample rate, so all ASR models take the same uploads.
The upload is resampled once, straight from its own rate. At 16 kHz, the rate
of both models, the model gets 16 kHz PCM; at any other rate, from 8 to
192 kHz, it gets a mono float32 WAV, so a 48 kHz upload sent to a 24 kHz model
keeps its 8 to 12 kHz band. A `file` that cannot
be decoded returns 400 `invalid_audio_input` before the model runs; a model
that rejects its audio does too. A model that rejects a prompt, language or
other request field as invalid gets 400 `invalid_transcription_request`
(neither model here reports one). An open stream sends the corresponding code
in an error event. Other failures return 500 `transcription_failed`.
A model's longest audio does not raise the request body limit or the
command line's 256 MiB file limit.

The default 128 MiB request body limit covers an hour of 16 kHz mono
PCM16 WAV (about 115 MB) or 128 kbit/s MP3 (about 58 MB). An hour of
24 kHz mono PCM16 WAV takes about 173 MB. Allow space for the multipart
fields as well as the recording. Larger requests get 413
`payload_too_large` before decoding. To raise the limit, here to 256 MiB:

```sh
./target/release/gufo serve --max-request-bytes 268435456 asr \
  --model models/Qwen3-ASR-1.7B
```

`response_format=diarized_json` returns speaker-labelled segments, as in
Gufo 0.44.0. Each `transcript.text.segment` has a string `id`, a `speaker`,
`text` and `start` and `end` times in seconds. Overlaps are preserved. When
the model gives speaker activity separately from aligned words, each
labelled word gets its own segment. Unlabelled speech stays in the full
transcript. The response reports `speaker_count`, the distinct labels on the
returned segments, and `diarization_status`: `complete` when all reported
speech rows have labels, `partial` for missing labels or unaligned words in
the word fallback, and `unavailable` when no transcript text could be
attributed. Silence with no rows has no status. `task`, `text`, `duration`,
`incomplete`, `timestamp_failure_reason`, `alignment_status` and
`unaligned_words` are kept from the typed result, and `usage` gives the
audio's duration in whole seconds. With `stream=true` the server sends the
text deltas, then the segment events after decoding and finally
`transcript.text.done` with the full result. Neither speech recognition model
labels speakers itself: without a diarization model beside it a transcript
comes back without speakers, with `segments: []`, `speaker_count` 0 and
`diarization_status: unavailable`.

`gufo serve asr --diarization-model DIR` loads
[Nemotron 3 Diarization](models/nemotron-3-diarization/README.md) beside
Nemotron 3.5 ASR and labels the segments of `diarized_json` with up to eight
speakers, `A` for the first to say a word, `B` for the second and so on
(only in rusty-gufo):

```sh
./target/release/gufo serve asr \
  --model models/nemotron-3.5-asr-streaming-0.6b \
  --diarization-model models/Nemotron-3-Diarization
curl -s localhost:8080/v1/audio/transcriptions \
  -F file=@meeting.wav -F response_format=diarized_json
```

Each word goes to the speaker who most likely says it, and a segment ends
with a sentence or where the speaker changes. Words said at the same time are
transcribed as one stream, so only one of the speakers gets them. The
diarization model runs after an upload's transcription and only for
`diarized_json`; `Server-Timing` reports its time as `diarization`. The
option needs a speech recognition model that times words, so `gufo serve`
refuses it with Qwen3-ASR.

Realtime transcription sessions then name the speakers too, in OpenAI's
`conversation.item.input_audio_transcription.segment` events:

```json
{"type":"conversation.item.input_audio_transcription.segment","item_id":"item_r1_1","content_index":0,"id":"seg_0","speaker":"A","text":"Kommst du morgen?","start":0.56,"end":1.84,"event_id":"event_r1_9"}
```

`start` and `end` are seconds from the beginning of the item's audio. The
segments of an item come in their order and before its `.completed`, whose
transcript and deltas stay as without the model. In a live session a segment
is sent while audio still arrives, once nothing later can change it: the
next one has begun, and the diarization model has heard about a second of
audio after the segment's last word. The other sessions send an item's
segments after its commit. As with the deltas, segments of audio that is
then discarded, by `input_audio_buffer.clear` or a failed live
transcription, are void: the next audio takes the item's id. A speaker keeps
their label for the whole connection, whoever commits the turns, or until
the client [clears the speakers](#clearing-the-speakers-of-a-session). An
item in which nobody seems to talk has no segments, and if the diarization
model fails, the session goes on without speakers
(`event=diarization_failed` in the log) until they are cleared. The server
can also [know voices](#known-speakers) by name.

`verbose_json`, the streamed `transcript.text.done` event and
`gufo transcribe --format json` (schema `gufo.transcription.v1`) carry the
model's typed result, as in Gufo 0.43.0:

- `duration`, and `segments` and `words`: start and end seconds from the
  beginning of the input, the text (`text` for a segment, `word` for a word)
  and an optional anonymous `speaker`; each segment has an integer `id`, its
  position. `segment_timestamp_source` and `word_timestamp_source` name the
  origin of the times: `native`, `forced_alignment` or `chunk_bounds`.
  Nemotron 3.5 ASR gives `native` times for words and sentences; Qwen3-ASR
  has no timing and returns `segments: []` and no `words`.
- `incomplete`, `alignment_status`, `unaligned_words` and
  `timestamp_failure_reason` when decoding or alignment did not finish.
- `inference_provenance`, the model's evidence of the backend and device that
  ran its encoder and decoder; `generated_tokens` when the model reports a
  count without token IDs; and `raw_model_text`, the decoder output, only when
  the model opts in (neither does).

The server never invents times or speakers. It clamps a bound at most 1 s
outside the audio to its start or end; any other invalid bound, an empty
speaker or a missing timestamp source keeps the transcript but drops every
time (`segments` empty, no `words`, `incomplete` true and
`timestamp_failure_reason` naming the first rejected row). When streaming, an
error event (`transcription_failed`) replaces `transcript.text.done` if the
final text revises a streamed prefix. The `X-Gufo-ASR-Backend` header,
buffered or streamed, and the command line's `backend` name the model's
backend, `native-hip` for both models.

`GET /v1/realtime?intent=transcription` upgrades to OpenAI's realtime
transcription WebSocket interface. [ASR streaming examples](models/qwen3-asr/README.md#streaming)
describe PCM format, append/commit/clear, event IDs and limits. Models with
live transcription stream text deltas while audio is still being appended,
when the session has no prompt and no language or English; the stream
receives that language. Other sessions transcribe each buffer after its
commit; committed 24 kHz buffers reach the model at its input sample rate as
uploads do, while live streams get the 24 kHz audio. The commit ends the
utterance with its last deltas and the transcript.
`turn_detection: {"type": "server_vad"}` lets the server find the turns,
for every model: `input_audio_buffer.speech_started` when 100 ms of speech
start a turn and `input_audio_buffer.speech_stopped` after its trailing
silence, then the commit, or `input_audio_buffer.cleared` when the turn held
less than 200 ms of speech (noise). Speech is 20 ms frames above -50 dBFS
and above the noise floor (the 10th percentile of the last three seconds) by
6 dB (`threshold` 0) to 30 dB (`threshold` 1, default 0.5);
`prefix_padding_ms` (default 300) keeps the audio before the start in the
utterance and `silence_duration_ms` (default 500) ends a turn.
`create_response` and `interrupt_response` are accepted and echoed;
`semantic_vad` is refused. WebSockets use
the same bearer authentication and connection limits as HTTP. Messages are
bounded to 4 MiB, queued input to 8 MiB/128 messages, and unconsumed output to
a five-second socket timeout. A connection on which neither side sends a
message for two minutes is closed with 1001. A client's WebSocket ping
counts as a message (in Gufo it does not), so a client that pings, as
Python's `websockets` does every 20 seconds by itself, keeps a silent session
open; browsers offer no ping, and there an event such as
`{"type":"session.update","session":{}}` does the same. Native generation
observes close/disconnect; no per-server streaming flag or extra model is
required.

The same command serves [Nemotron 3.5 ASR Streaming 0.6B](models/nemotron-3.5-asr/README.md)
when `--model` names its Hugging Face directory: model id
`nemotron-3.5-asr-streaming-0.6b`, the same multipart fields and response
formats, and the same realtime WebSocket. `language` also takes a locale or
an English name and may be left out for automatic detection, which
`verbose_json` reports. Uploads are decoded as for every model, up to 30
minutes of audio within `--max-request-bytes`; `prompt`
and `max_tokens` have no effect and `--context` is unused. `verbose_json`
gives the times of words and sentences, and `--diarization-model` adds
speakers to `diarized_json` and to realtime sessions. Realtime
sessions with the language unset or English and without a prompt are
transcribed live, text every 0.56 s while audio arrives; the others after
the commit, as in Gufo. `--live-delay LEVEL` changes the 0.56 s for the
server, and OpenAI's `delay` for one session (only in rusty-gufo): `minimal`
(0.08 s), `low` (0.32 s), `medium` (0.56 s), `high` or `xhigh` (both 1.12 s),
the longer the more accurate
([error rates](models/nemotron-3.5-asr/README.md#delay-of-live-transcription)).

```json
{"type":"session.update","session":{"audio":{"input":{"transcription":{"delay":"high"}}}}}
```

It applies from the next utterance on, and `session.updated` repeats it. An
unknown level, or a model without the choice such as Qwen3-ASR, gets an
`error` event, and the session stays as it was.

#### Known speakers

With a diarization model the server also learns voices from recordings and
then names them (only in rusty-gufo). `POST /v1/audio/known_speakers` takes
OpenAI's two parallel fields, a name and a recording each:

```sh
curl -s localhost:8080/v1/audio/known_speakers \
  -F 'known_speaker_names[]=Anna' -F 'known_speaker_references[]=@anna.wav' \
  -F 'known_speaker_names[]=Ben' -F 'known_speaker_references[]=@ben-1.wav' \
  -F 'known_speaker_names[]=Ben' -F 'known_speaker_references[]=@ben-2.wav'
```

```json
{"id":"spk_SSf6eAE8QNZHv1uGbkQeXg3v","object":"audio.known_speakers","created_at":1798185600,"speakers":[{"name":"Anna","speech_seconds":9.2},{"name":"Ben","speech_seconds":11.5}]}
```

A reference is an audio file, as `file` of a transcription takes it, or a
base64 data URL of one. A name given several times has several recordings;
up to 32 recordings are allowed, together as long as the model's longest
audio. About ten seconds of clear speech per voice are enough;
`speech_seconds` says how much the model heard. Voices it cannot tell apart
are refused with 400 `indistinct_known_speakers`, as is a recording without
speech: other or longer recordings often help.

The diarization model gives every voice the place of the most similar one it
has heard, so strangers sometimes get a known speaker's name, about one in
five with a short utterance. `gufo serve asr
--speaker-model DIR` loads a second model beside it, which compares the
voices themselves: [ReDimNet2+](models/redimnet2-plus/README.md) or
[TitaNet Large](models/titanet-large/README.md). With ReDimNet2+ about one in
twenty strangers then still gets a name, so a name alone should not unlock
anything. In return known speakers go unnamed more often, above all in
utterances of less than two or three seconds
([limits](models/redimnet2-plus/README.md#known-limits)). Requests and answers
keep their form. Without the option everything works as described, by the
diarization model alone.

The set can then be used by its ID, as often as wanted and by several
requests at once. Each starts from the set as it was learned, so what one
hears changes neither the set nor the others:

- `known_speakers=ID` in `/v1/audio/transcriptions` with
  `response_format=diarized_json` puts the names on the segments. Everyone
  else is `A`, `B` and so on. OpenAI's `known_speaker_names[]` and
  `known_speaker_references[]` in the same request do the same without a set.
- `/v1/realtime?intent=transcription&known_speakers=ID` starts a session
  that knows the speakers.
- `known_speakers=ID` in `/v1/audio/diarizations`, below.

`GET /v1/audio/known_speakers` lists the sets, `GET` with an ID returns one
and `DELETE` forgets it; sessions that started from it keep it until they
end. The server holds at most 64 sets (409 `too_many_known_speakers`), each
about 1 MB, in memory only: neither the recordings nor the sets are written
to disk, and none is left after a restart. An unknown ID is refused with 404
`known_speakers_not_found`, malformed names or references with 400
`invalid_known_speakers`, and without a diarization model everything here
answers 503 `diarization_service_unavailable`.

A set does not change. To add or remove a voice, learn a new set of the
recordings wanted and delete the old one.

`POST /v1/audio/diarizations` says who talks when in a `file`, without a
transcription and without a threshold:

```sh
curl -s localhost:8080/v1/audio/diarizations \
  -F file=@utterance.wav -F known_speakers=spk_SSf6eAE8QNZHv1uGbkQeXg3v
```

```json
{"object":"audio.diarization","duration":1.28,"frame_seconds":0.01,"known_speakers":[{"name":"Anna","channel":0},{"name":"Ben","channel":1}],"probabilities":[[0.0021,0.9713,0.0004,0,0,0,0,0]]}
```

`probabilities` has a row per `frame_seconds` of audio with the probability
that the speaker of each channel talks; several can at once. A speaker talks
where the value is above 0.5. The channels that belong to no known speaker
are strangers in the order they are heard. With `--speaker-model` the
channels in `known_speakers` are those whose voice is a known speaker's in
this file: one that a stranger got is missing, and a name can have two.
`Server-Timing` gives the times of `decode_audio` and `diarization`.

#### Voice prints

With `--speaker-model` the server also returns the prints themselves (only in
rusty-gufo), for a client that keeps its own voices and decides itself when
two are the same. `POST /v1/audio/embeddings` takes one or more `file` fields,
each an audio file as a transcription takes it, and answers in the form of
OpenAI's embeddings, in the order of the files:

```sh
curl -s localhost:8080/v1/audio/embeddings -F file=@anna.wav -F file=@who.wav
```

```json
{"object":"list","data":[{"object":"embedding","index":0,"embedding":[-0.0148,0.0329]},{"object":"embedding","index":1,"embedding":[-0.0819,-0.0999]}],"model":"redimnet2-plus"}
```

An `embedding` has 192 numbers, here cut to two, and length 1, so the cosine of
two is the sum of their products. `model` says which model made them: prints of
different models cannot be compared. For its own names the server takes a
cosine of 0.45 with ReDimNet2+ and of 0.42 with TitaNet Large as the same
voice, and as the print of a voice with several recordings their mean, scaled
to length 1. Which threshold suits depends on the microphones and on what a
wrong name costs: measure it with recordings from the place of use.

A print is made of the whole file as it is. Nothing looks for speech in it, so
silence, noise and other people's words count too, and a file without speech
gets a print as well: cut the clips to one person's words first. Audio under
two seconds says less about the voice; audio over ten seconds is heard in
parts, whose prints are averaged. The files of a
request can be as long together as the speech recognition model's longest
audio, and a form can have twelve fields. A file that cannot be read is
refused with 400 `invalid_audio_input` and its index, a request without a file
with 400 `missing_file`, and without the model the route answers 503
`speaker_prints_unavailable`. `Server-Timing` gives the times of
`decode_audio` and `embedding`.

#### Clearing the speakers of a session

The model has eight places for speakers. A session that hears more than that,
known ones included, gives a further voice the place of another, and so
possibly a known speaker's name. A session that stays open for hours or days
should therefore forget the strangers now and then, for example when a
conversation is over. A new connection does that too, as every session starts
from the set as it was learned; without one the client sends

```json
{"type":"speakers.clear"}
```

and from the next item on the session knows only the speakers it began with,
as they were learned; without known speakers it knows nobody. The answer is
`speakers.cleared`, with the ID of the set in `known_speakers` or `null`:

```json
{"type":"speakers.cleared","known_speakers":"spk_SSf6eAE8QNZHv1uGbkQeXg3v","event_id":"event_r1_12"}
```

With `"known_speakers":"ID"` in the event the session goes on with the voices
of another set, for example one without a voice that is no longer wanted, and
with `"known_speakers":null` with none. Clearing takes no noticeable time
and can come at any moment, also while audio arrives: an item being
transcribed live keeps the speakers it began with, and one transcribed after
its commit has those known at the commit. Afterwards the strangers' labels
begin with `A` again, so an `A` before and after it can be two people. The
connection, its other settings and the numbering of items and segments stay.

### A1111 image API

`gufo serve image` also speaks the AUTOMATIC1111 Stable Diffusion WebUI API
(`/sdapi/v1/*`) in the dialect of stable-diffusion.cpp's server, so A1111
clients such as Open WebUI (image engine "Automatic1111"), SillyTavern
("Stable Diffusion WebUI") and llama-swap setups written for sd.cpp work
unchanged. It has its own schema, responses and errors and shares only the
image service and its generation loop with the OpenAI routes. Neither API
reads the other's fields: `cfg_scale` or `lora` on `/v1/images/*`, and
`guidance_scale`, `loras`, `n` or `size` on `/sdapi/v1/*`, are unknown
fields and ignored.

`txt2img` and `img2img` take JSON. Defaults are the model's, not A1111's
processing defaults; `null` counts as omitted.

| Field | Behavior |
| --- | --- |
| `prompt` | Required; empty answers `400 {"error": "prompt required"}`. `<lora:...>` tags stay literal text |
| `negative_prompt` | Default `""`; forwarded |
| `cfg_scale` | Forwarded as given (A1111 clients send 7), 0 to 100. Omitted uses the model default (1, unguided, for Qwen-Image-2.1 and Turbo, so a negative prompt alone has no effect) |
| `steps` | 2 to 100; omitted uses `--steps-default`, else the checkpoint default (40; Turbo accepts only 8) |
| `seed` | Integer; negative or omitted is random. Batch images use consecutive seeds |
| `width`, `height` | Positive; multiples of 32, at most 4096 per side and 4.5 megapixels. `txt2img` default 1024 × 1024 |
| `batch_size` | Image count, 1 to 10 (default 1). `n_iter` is ignored |
| `lora` | Adapter list; see below |
| `init_images` | `img2img` only, required: the first entry, as base64 or a base64 data URL; URLs are not fetched |
| `denoising_strength` | `img2img` only: clamped to 0.01–1; omitted or negative is 0.75, as in sd.cpp and A1111. Ignored by `txt2img` |
| `mask` | `img2img` only: inpainting mask of the init image, as base64 or a base64 data URL, at its size. White (by luma) repaints, the rest is kept; init image and mask share the 32-megapixel budget; 400 if no pixel is repainted or the model does not declare inpainting |
| `inpainting_mask_invert` | `img2img` with `mask`: 1 repaints black instead, 0 (default) white |
| `sampler_name`, `scheduler`, `clip_skip`, `enable_hr`, `hr_*`, `alwayson_scripts`, `mask_blur`, `inpainting_fill`, `inpaint_full_res`, other fields | Ignored |

Without `width` and `height`, `img2img` uses the init image's size on the
32-pixel grid, scaled down to the size limits; one given side keeps its aspect
ratio. As in stable-diffusion.cpp, `steps` is the schedule length and
`denoising_strength` selects how much of it runs (the last `steps × strength`
steps), without A1111's step-count rewrite.

The response is `{"images": [base64 PNG, ...], "parameters": <request echo>,
"info": "<JSON string>"}`. `info` follows sd.cpp's `prepare_info_field`:
`prompt`, `negative_prompt`, `seed`, `cfg_scale`, `width`, `height`, `steps`,
`sampler_name` (`Euler`), `version` (`gufo`), `denoising_strength` for
`img2img`, and the per-image arrays `infotexts` (A1111 parameter text),
`all_prompts`, `all_negative_prompts`, `all_seeds` and `generation_info`
(`seed`, `steps_run`, `loras`, `total_ms`). An omitted `cfg_scale` reports the
scale the model applied, or `null` if the model does not report it; an
omitted `steps` reports `--steps-default` if set, else `null` below full
strength, where the schedule length is not visible to the server.

`lora` follows sd.cpp: `[{"path": ..., "multiplier": 1, "is_high_noise":
false}]`, where `path` is a `path` from `GET /sdapi/v1/loras`. An array
(including `[]`) replaces the `--lora-default` set; omitted or a non-array
value keeps it. Non-object entries are skipped; repeated paths sum their
multipliers. An unknown path answers `400 {"error": "invalid lora path:
..."}` and a missing one `lora.path required`. `is_high_noise` entries select
the second stage of two-stage models; single-stage Qwen-Image validates and
skips them. The usual bounds apply: at most 16 adapters and summed
multipliers at most 10 in magnitude.

Errors are `{"error": message}`: 400 for invalid requests, 405 for the wrong
method (also `POST /sdapi/v1/loras`), 404 for other `/sdapi/v1/` paths, 503
when the request does not fit into free GPU memory and 500 for generation
failures.

Discovery answers what A1111 clients read before generating:
`GET /sdapi/v1/options` returns `{"samples_format": "png",
"sd_model_checkpoint": <served model>}`; `POST` accepts the served model or an
alias as `sd_model_checkpoint` (400 otherwise), ignores other settings and
answers `null`. `sd-models` lists the served model (`title`, `model_name`,
`filename`, with `hash`, `sha256` and `config` null). `samplers`, `schedulers`
and `upscalers` list the single choice each (`Euler`, `default`, `None`) and
`latent-upscale-modes` is empty. `progress` reports no step progress or
preview: `state.job_count` counts generations running or waiting, so clients
that wait for an idle server do not wait forever.

Deliberate differences from stable-diffusion.cpp: no `sd_cpp_extra_args`,
`<lora:...>` tags, `extra_images`, highres fix, ADetailer, previews or
interrupt; masks repaint latent blocks (see the `mask` field of the OpenAI
routes) without `mask_blur`; samplers, schedulers and `clip_skip` are
ignored; an omitted
`cfg_scale` is the model's default instead of sd.cpp's engine-wide 7; URL init
images are never fetched (A1111's `api_enable_requests` setting has no
equivalent); `img2img` requires `init_images`; wrong field types answer 400
instead of 500; batch and adapter bounds are the OpenAI route's.

## Embeddings

EmbeddingGemma 2 (`google/embeddinggemma-2`) serves text, image, video and audio embeddings from its own model process.  It is a 768-dimension, BF16, 8192-token-context encoder:

```sh
./target/release/gufo serve --port 8080 embedding --model models/embeddinggemma-2
```

`--model` must name an EmbeddingGemma 2 checkpoint directory, and `--served-model-name` overrides the default model ID `embeddinggemma-2`.  The process refuses to start on any other directory.  There is no `--sessions` or `--context` option, because requests share one encoder.  Requests that wait for the device share batches of up to 8,192 tokens, except that a request with an image, video or audio runs in a batch of its own.  When the device is free, the oldest waiting request runs one batch for itself and the requests behind it.  The batch takes whole requests in arrival order until the next one does not fit or has an image, video or audio.  A lone request runs at once.  A request that fits in one batch never spans two.  A request larger than one batch is split, and after each of its batches it goes behind the requests that arrived meanwhile, so a short request waits for at most one batch of a long one.  Route this process through llama-swap when one public URL should offer embeddings alongside text, speech, or images.

`POST /v1/embeddings` follows the OpenAI request shape:

```json
{
  "model": "embeddinggemma-2",
  "input": ["task: search result | query: how do I cook rice?",
            "title: none | text: Rinse the rice, then simmer it covered."],
  "encoding_format": "float",
  "dimensions": 256
}
```

The response holds one embedding per input in request order:

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, "..."]},
    {"object": "embedding", "index": 1, "embedding": [0.0098, 0.0311, "..."]}
  ],
  "model": "embeddinggemma-2",
  "usage": {"prompt_tokens": 41, "total_tokens": 41}
}
```

- `input` is required.  It is a string or an array of 1 to 2048 strings or typed content objects.  The server rejects empty strings.  Token-array input, meaning integers or arrays of integers, is not supported and returns 400 `unsupported_input`, so send text.
- `model` is optional, and an empty name selects the served model.  Any other name must equal the served model ID, or the request returns 404 `model_not_found`.
- `encoding_format` is `float` by default or `base64`.  Base64 carries the little-endian float32 bytes of the vector, as OpenAI's SDKs expect.  The server writes floats with enough digits to round-trip a float32 exactly.
- `dimensions` is optional and must be 128, 256, 512, or 768, which is the default.  Any other value returns 400 `invalid_dimensions`.  A smaller value keeps the leading components of the normalized vector, which is Matryoshka truncation, and renormalizes them to unit length.
- `user` is accepted and ignored when it is a string, and a non-string `user` returns 400 `invalid_parameter_type`.
- `prompt_name` is optional; see task prefixes below.
- `video_options` optionally selects video FPS, frame cap, overflow strategy, timestamps and the per-frame vision budget (`max_soft_tokens`: 70, 140, 280, 560 or 1120; 140 is the default); see [video inputs](models/embeddinggemma-2/README.md#video).
- `mm_processor_kwargs` is optional, as in vLLM.  Its only key, `max_soft_tokens`, selects the image budget of the checkpoint's `Gemma4ImageProcessor` for every image of the request: 70, 140, 280 (the default), 560, or 1120 soft tokens.  Absent, null or empty `mm_processor_kwargs` keeps the default. Any other key or value returns 400 `invalid_mm_processor_kwargs`, and a non-object returns 400 `invalid_parameter_type`. Video frames keep their separate budget, `video_options.max_soft_tokens`. The 32-image request cap is a server resource limit across all inputs, independent of the selected budget; see [image limits and memory](models/embeddinggemma-2/README.md#images).
- `truncate` is optional and `false` by default; see the token limit below.  A non-boolean `truncate` returns 400 `invalid_parameter_type`.  As in llama.cpp, TEI and vLLM, the server ignores members it does not know.
- As in llama.cpp, `embd_normalize` and `content` are accepted here too; see the native route below.  A request with `content` and no `input` gets the native response.
- Every vector is mean-pooled and L2-normalized, so the dot product of two vectors is their cosine similarity.
- Each input may hold at most 8192 tokens, counting the `<bos>` and `<eos>` markers the tokenizer adds.  By default the server refuses longer inputs instead of truncating them, with 400 `context_length_exceeded`, and the message names the input index.  With `"truncate": true` it keeps the first 8190 tokens of each longer input between the markers instead; only `--max-request-bytes` then limits a text input's length.  An input with images, video or audio is truncated only when all of its media tokens fit in the kept tokens; otherwise it is still refused.  `usage.prompt_tokens` and `usage.total_tokens` count every token embedded for every input, markers included.
- Errors use the standard error object.  Other 400 codes are `too_many_videos`, `invalid_video_input`, `invalid_video_options`, `too_many_audio`, `invalid_audio_input`, `too_many_images`, `invalid_image_input`, `parse_error`, `invalid_request_body`, `missing_input`, `empty_input`, `too_many_inputs`, `invalid_encoding_format`, `invalid_mm_processor_kwargs`, and `invalid_parameter_type`.  A client disconnect returns 499 `cancelled`, and a request whose client disconnects before its next batch does not use the device again.  A failed encode returns 500 `embedding_failed` to every request with inputs in the failed batch.  A service that is not ready returns 503 `embedding_service_unavailable`.  A GPU failure that the device probe confirms returns 503 `device_lost` and shuts the server down as described under [Lifecycle and limits](#lifecycle-and-limits).  The usual authentication, `--max-request-bytes`, and request logging apply.

Typed items follow llama.cpp's form: `{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}},{"type":"text","text":"\n"}]}`. Each item produces one vector in the same space as text. Text parts retain their order and whitespace. PNG, JPEG and WebP use the existing image reader, including public-HTTPS checks and the shared 20 MiB / 15-second budget. Embeddings accept at most 32 images per request, 32 megapixels per image, and 32,768 pixels on either side. Image soft tokens and their markers count toward context and usage. A request with images runs in its own device batch, in arrival order, and its soft tokens count toward the 8,192-token batch. The first image request loads the vision weights in that batch. See [image embeddings](models/embeddinggemma-2/README.md#images) for exact preprocessing and index migration. Audio uses typed `input_audio` parts with raw base64, audio data URLs or public HTTPS URLs; WAV, FLAC, MP3, Ogg and WebM (Vorbis or Opus), M4A/MP4 (AAC, ALAC or Opus) and raw AAC are supported. Up to 32 clips of 30 seconds each share the image read budget. Actual subsampled audio tokens and their boundary markers count toward context and usage. See [audio embeddings](models/embeddinggemma-2/README.md#audio) for decoding, preprocessing, bounds and examples. Video uses typed `input_video` parts with raw base64, video data URLs or public HTTPS URLs, producing one jointly encoded vector per input. MP4/MOV and WebM/Matroska share the same media read budget. Defaults sample 1 FPS, uniformly capped at 32 frames with 140 soft tokens per frame; a request holds at most 64 selected frames and 8,960 video soft tokens. See [video embeddings](models/embeddinggemma-2/README.md#video) for `video_options`, timestamp framing, audio-track treatment and decoding limits.

**llama.cpp's `POST /embeddings`.** Clients written for llama-server's non-OpenAI route, such as Frigate 0.18's semantic search, can use `POST /embeddings` (or its older alias `POST /embedding`) on the same process.  It shares the model, tokenization, image reader, pooling, limits and errors of `/v1/embeddings`, and differs in two ways:

- The input is `input`, or llama.cpp's older `content` when `input` is absent.  Besides strings and typed content objects, an item may be `{"prompt_string": "...", "multimodal_data": ["<base64>", ...]}`: each `<__media__>` marker in the string stands for the next base64 file, in place.  As in llama.cpp, a file that starts like WAV, MP3 or FLAC is audio, as is Ogg here; anything else must be a PNG, JPEG or WebP image.  The number of markers must equal the number of files, or the request returns 400 `invalid_multimodal_data`.  The server always uses llama.cpp's default marker; it serves no `/props`, and clients such as Frigate fall back to that marker when `/props` is missing.
- The response is llama.cpp's bare array, one item per input in request order, with the pooled vector nested in a one-element list and no `model` or `usage`:

  ```json
  [{"index": 0, "embedding": [[0.0123, -0.0456, "..."]]}]
  ```

On both routes, `embd_normalize` is accepted only as `2`, the Euclidean default that every EmbeddingGemma 2 vector already has; other values return 400 `unsupported_embd_normalize`.  As in llama.cpp, the native form validates `encoding_format` but always returns floats.  `dimensions`, `mm_processor_kwargs`, `prompt_name`, `truncate` and `user` behave as on `/v1/embeddings`.  Token arrays and per-token (`--pooling none`) output stay unsupported, and unknown members are ignored.

**Task prefixes.** EmbeddingGemma 2 was trained with short task prefixes, and by default the server does not add them, so clients must.  Queries use `task: search result | query: {text}`, and documents use `title: none | text: {text}`, or `title: {title} | text: {text}` when a title is known.  Omitting the prefixes still works but lowers retrieval quality.  Embed a query and its documents with matching conventions.  A client that cannot change its input can send `"prompt_name"` with a name from the checkpoint's `config_sentence_transformers.json` `prompts` (for example `query` or `document`), and `--default-prompt-name NAME` applies one to requests that name none.  As the model card advises, the default skips inputs without text, so images and audio alone embed unprefixed; a requested `prompt_name` prefixes every input, as in sentence-transformers.  An empty `prompt_name` applies none, even with a default.  An unknown name returns 400 `invalid_prompt_name`, and an unknown `--default-prompt-name` fails startup.  `usage` counts the prompt's tokens.

## Reranking

`gufo serve rerank` scores documents against a query, so a search can reorder
its results before showing them or handing them to a language model. The
built-in model is [Qwen3-Reranker-0.6B](models/qwen3-reranker-0.6b/README.md)
(`Qwen/Qwen3-Reranker-0.6B`, the official BF16 safetensors):

```sh
./target/release/gufo serve --port 8080 rerank --model models/Qwen3-Reranker-0.6B
```

`--model` must name a Qwen3-Reranker-0.6B checkpoint directory; the process
refuses to start on any other directory. `--served-model-name` overrides the
model ID `qwen3-reranker-0.6b` and, repeated, adds aliases. The process takes
the shared server options but not `--sessions` or `--context`.

`POST /v1/rerank`, `/v1/reranking`, `/rerank` and `/reranking` (the routes
llama-server serves and llama-swap forwards) and Cohere's `/v2/rerank` (which
vLLM also serves, and where Cohere's SDK v2, LangChain's and LlamaIndex's
`CohereRerank` and LiteLLM's `cohere/` provider post) share one handler. The
server answers them before the route table, so a rerank-only server needs no
text backend. Without a rerank service a text server answers these routes
with 501, and other servers with 404. llama-swap does not route `/v2/rerank`
by model; give Cohere clients the base URL
`http://<llama-swap>/upstream/<model>`, which it forwards with the prefix
removed.

```sh
curl http://localhost:8080/v1/rerank -d '{
  "query": "capital of France",
  "documents": ["Paris is the capital of France.", "Bananas are yellow."],
  "top_n": 1
}'
```

```json
{"model": "qwen3-reranker-0.6b", "object": "list",
 "usage": {"prompt_tokens": 61, "total_tokens": 61},
 "results": [{"index": 0, "relevance_score": 0.99}]}
```

The response format is llama-server's; requests are checked more strictly
(see the table). A body with `texts` is the TEI form and is answered with a
bare array of `{"index", "score"}` objects, plus `text` when `return_text` is
true. Any other body is the Jina form and is answered as above. Both are
sorted by descending score, with equal scores in input order, and cut to
`top_n`. `usage` sums the tokens of every document scored, not only the ones
returned. Scores are written with enough digits to read back the same float.

| Field | Rule |
| --- | --- |
| `query` | Required. A string, a `{"text", "image"}` object or `{"content": [...]}`; empty is a 400 `empty_query` |
| `documents`, else `texts` | A non-empty array of strings, `{"text", "image"}` objects or `{"content": [...]}` objects, at most 2,048; more is a 400 `too_many_documents` |
| `text`, `image` | llama-server's object form: each a string or a non-empty array of strings, the images after the text. An image is a URL, a data URL or raw base64 |
| `content` | The typed parts of [embeddings](#embeddings), in order: `text`, `image_url`, `input_video` and `input_audio` (`data` or `url`), plus vLLM's `video_url` (`{"url"}`). Another type is a 400 `unsupported_input`; only empty text is a 400 `empty_input` |
| `top_n` | An integer from 0; defaults to the document count and is clamped to it. Negative is a 400 `invalid_top_n` |
| `return_text` | Read in the TEI form only |
| `return_documents` | Read in the Jina form only, default false as in llama-server. Each result then carries `document`: `{"text": ...}` for a string, the object as sent otherwise, as vLLM and Jina return it |
| `instruction` | The task of an instruction-following reranker; empty takes the model's default |
| `truncate` | `false` by default: a query and document over the model's limit is a 400 `context_length_exceeded` naming the document; `true` cuts the end of the document instead |
| `model` | Optional; empty, a served ID or alias, else 404 `model_not_found`. The response carries the primary ID |
| Any member other than `text`, `image` or `content` (such as `video`) in a query or document | 400 `unsupported_input`. Null members are ignored; `text` or `image` with `content` is a 400 |

As in llama.cpp, unknown request members are ignored. The service hands the
whole request to the model in one call, the query and each document as
ordered parts. Qwen3-Reranker reads text only: an image, audio or video part
is a 400 `unsupported_input` naming the input. Its scores are the model's
probability that a document meets the query, from 0 to 1, and a document's
score does not depend on the other documents of the request or their order;
the [model page](models/qwen3-reranker-0.6b/README.md) has the prompt, the
token limit and the instruction. Other errors: 400 `parse_error`,
`invalid_request_body`, `missing_query`, `invalid_documents`,
`invalid_parameter_type` and `invalid_input` (a query and instruction too
long to leave room for any document), 499 `cancelled` on a client
disconnect, 500 `rerank_failed`, 503 `rerank_service_unavailable` for a
service that is not ready and 503 `device_lost` after a GPU failure, which
shuts the server down as described under [Lifecycle and
limits](#lifecycle-and-limits). A model that returns the wrong number of
scores, or a non-finite one, is a 500. The usual authentication,
`--max-request-bytes` and request logging apply.

## Videos

`gufo serve video` generates [MiniMax H3](models/minimax-h3/README.md) videos
with sound from a prompt, optionally starting from a first frame, ending on a
last frame, or both:

```sh
./target/release/gufo serve --port 8080 video --model minimax-h3 \
  --root video-jobs --ttl 3600
```

`--model` must name the pinned FL2VA checkpoint: the process checks it against
the source manifest at startup and refuses to start on anything else.
`--root` holds the jobs' files, `--ttl` sets how long a finished job is kept,
and `--served-model-name` adds IDs that act as `minimax-h3`
([CLI](CLI.md#video)). The weights load for each job, so an idle server holds
no model memory.

Generation is asynchronous, as in OpenAI's video API:

1. `POST /v1/videos` creates a job and answers 202 with its status and a
   `Location: /v1/videos/{id}` header.
2. `GET /v1/videos/{id}` reports its status and progress.
3. `GET /v1/videos/{id}/content` downloads the MP4 once the job has
   completed, with HTTP range requests.
4. `DELETE /v1/videos/{id}` cancels the job at any stage and deletes its
   files.

Other methods on these paths return 405 `method_not_allowed`; there is no
job list, so `GET /v1/videos` is a 405 as well. A server without a video
service answers every video route with 503 `video_service_unavailable`.

```sh
curl http://127.0.0.1:8080/v1/videos -H 'Content-Type: application/json' -d '{
  "model": "minimax-h3",
  "prompt": "A red fox walking through snow",
  "size": "512x512",
  "seconds": 5,
  "gufo": {"seed": 42}
}'
```

```json
{"id": "video_3f9a0c51d2e84b7a6c1d0e9f", "object": "video",
 "schema": "gufo.video-api.v1", "created_at": 1796900000, "status": "queued",
 "progress": 0, "model": "minimax-h3", "size": "512x512", "seconds": "5",
 "output_format": "mp4", "completed_at": null, "expires_at": null,
 "error": null}
```

The body is JSON (`Content-Type: application/json`, or no content type) or
`multipart/form-data`, as OpenAI's video API takes it, in which the `gufo`
field carries its JSON object as text and keyframes come as file parts.
Another media type is a 415 `unsupported_media_type`. A form holds at most 16
fields, each name once, and file parts other than the keyframes read as empty
text. Unknown members are ignored.

| Field | Rule |
| --- | --- |
| `model` | Required. `minimax-h3`, a preset name (`minimax-h3-exact`, `minimax-h3-fast`, `minimax-h3-aggressive`, `minimax-h3-dev`, or `minimax-h3-fullres` for `exact-1344x768`) or a `--served-model-name` ID, which acts as `minimax-h3`; another is a 400 `invalid_model` |
| `prompt` | Required and non-empty, up to 4,096 tokens: a longer prompt fails the job rather than the request |
| `seconds` | Required, a number or a string: `1` (22 frames, a diagnostic length) or 5 to 14.375, rounded up to the frame counts the model supports at 24 frames per second (5 gives 124 frames, 10 gives 243, 14.375 the most, 345). Another value is a 400 `invalid_seconds` |
| `size` | `512x512` by default, or `1344x768`; `256x256` with `dev`. With `minimax-h3` or an alias and no `gufo.preset`, `1344x768` selects `exact-1344x768` and any other size `exact` |
| `first_frame`, `last_frame` | Optional keyframes: a file part, or a string holding a base64 PNG, JPEG or WebP `data:` URL, at most 20 MiB each. Remote URLs are not fetched. Anything else, an empty or larger image, or one that does not decode is a 400 `invalid_frame_image` |
| `gufo.preset` | `exact`, `exact-1344x768`, `fast`, `aggressive` or `dev`; another is a 400 `invalid_preset`. With a preset name as `model`, it must name that preset, else 400 `preset_model_mismatch` |
| `gufo.seed` | The noise seed, an integer from 0 to 2^53 − 1; 42 by default |
| `gufo.output_format` | `mp4` (default) or `ppm`. `ppm` needs `dev` and `size: "256x256"` and returns one frame; `mp4` refuses `dev`. Either mismatch is a 400 `invalid_output_format` |
| `gufo.selected_frame` | With `ppm`, the frame to return, by default the middle one |
| `gufo.frames` | Optional; must equal the frame count of `seconds`, else 400 `invalid_frames` |
| `input_reference`, `references` | Image and video references are not supported: 400 `unsupported_input_reference` |

`gufo` holds only these members; another member, or a `gufo` that is not an
object, is a 400 `invalid_strix_options`. MP4 jobs come in two sizes:
`512x512` with `exact`, `fast` or `aggressive`, and `1344x768` with
`exact-1344x768`; another combination is a 400 `invalid_video_request`.

With a keyframe, the preset sets the pixel budget and the first keyframe (or
a lone last one) the aspect ratio, between 1:4 and 4:1, so the video follows
the keyframe's shape instead of being squeezed into `size`. The job's `size`
stays as requested, and its `telemetry.json` records the canvas generated
([first and last frames](models/minimax-h3/README.md#first-and-last-frames)).
A keyframe outside 1:4 to 4:1 fails the job.

`GET /v1/videos/{id}` returns the job's status object, as above:

| Field | Meaning |
| --- | --- |
| `id` | `video_` and 24 hexadecimal digits |
| `status` | `queued`, `in_progress`, `completed`, `failed` or `cancelled` |
| `progress` | 0 while queued, 1 when the job starts, then by phase up to 99: the model check to 3, the prompt to 10, denoising to 80, the video decoder to 90 and the audio decoder to 97; 100 once completed |
| `model`, `size`, `seconds`, `output_format` | As requested; an alias reads `minimax-h3` |
| `created_at`, `completed_at`, `expires_at` | Unix seconds; the last two are `null` until the job ends |
| `error` | `null`, or the `code` and `message` of a job that did not complete: `generation_failed`, `storage_error` or `cancelled` |

A failed generation reports only `video generation failed`; the server log
names the reason (`event=backend_failed`).

`GET /v1/videos/{id}/content` returns the MP4 as `video/mp4`, or the PPM
frame as `image/x-portable-pixmap`, with `Content-Disposition: attachment;
filename="<id>.mp4"` (`.ppm`) and `Accept-Ranges: bytes`. One byte range
(`bytes=0-1023`, `bytes=1024-` or `bytes=-1024`) returns 206 with
`Content-Range`; several ranges, or one outside the file, return 416
`invalid_range` with `Content-Range: bytes */<size>`. A job that has not
completed returns 409 `video_not_ready`, failed and cancelled jobs included,
and an output file that has gone missing 503 `video_content_unavailable`.

`DELETE /v1/videos/{id}` takes a queued job out of the queue, or stops a
running one at its next step, and deletes the job's directory, keyframes
included. It answers `{"id": "<id>", "object": "video.deleted", "deleted":
true}`; the ID then returns 404 `video_not_found`, as unknown and malformed
IDs do.

One worker runs the jobs, one at a time, and one more job may wait; a request
beyond that is a 429 `video_queue_full` with `Retry-After: 1`. A job that
completed, failed or was cancelled expires `--ttl` seconds (3600 by default)
after it ended: the next request to a video route deletes its directory, and
its ID returns 404.

Each job keeps its files in `<root>/<id>/`: `job.json` (the status, schema
`gufo.video-job.v2`, with the SHA-256 of its keyframes), `parameters.json`
(the generation parameters with the prompt's SHA-256 and, for a job with
keyframes, the same `keyframes` member), `telemetry.json`
(timings, memory and the canvas generated), `output.mp4` or `output.ppm`, and
the keyframes as uploaded (`first_frame.img`, `last_frame.img`). The prompt is
never written to disk, and the server wipes its copy once generation has
taken it. At startup the server reads every job directory under `--root`:
completed jobs that have not expired and still have their output come back
with their status and download, also from `gufo.video-job.v1` files; queued,
running and failed jobs, expired ones and directories whose `job.json` does
not read are deleted, and so are half-written files, once every directory has
been judged: a model that fails while it checks a stored job stops the start
and deletes nothing. Directories whose names are not job IDs are left alone.

Other errors of `POST /v1/videos`: 400 `parse_error` (invalid JSON),
`invalid_body` (not an object), `invalid_multipart_form` (a bad boundary,
more than 16 fields, a repeated field, or a `gufo` field that is not a JSON
object), `invalid_parameter_type` (`model`, `prompt` or `size` not a string),
`missing_required_parameter` (no `model`, `prompt` or `seconds`),
`invalid_seed`, `invalid_selected_frame` and `invalid_frames` (also for
parameters the model cannot run); 413 `payload_too_large` for a body over
`--max-request-bytes`, 128 MiB by default, in which a base64 keyframe takes a
third more than its file; and 503 `video_service_unavailable` when the job's
files cannot be written. The usual authentication and request logging apply.

## Tokenizing

`POST /tokenize` takes llama-server's `{"content": "..."}` and returns
`{"tokens": [...]}`, the loaded model's token IDs for raw text: control-token
spellings become their special tokens and nothing is prepended, as `/completion`
tokenizes a prompt and as llama-server's defaults do (`add_special` false,
`parse_special` true). Those two fields are accepted only at their defaults;
other values return 400. With `"with_pieces": true` each entry is
`{"id": ID, "piece": TEXT}`, the piece an array of byte values when the token's
bytes are not UTF-8. `POST /detokenize` takes `{"tokens": [...]}` and returns
`{"content": "..."}`, the tokens' bytes with special tokens spelled out; bytes
that are not UTF-8 become U+FFFD. Nothing is prefilled or cached.

Tokenizing an `/apply-template` result counts the rendered text as a raw
prompt. It may differ from the Chat request's token count: literal control-token
spellings in message content stay text in Chat, and images expand to visual
tokens. For the Chat count, send the original request to
`/v1/chat/completions/input_tokens`.

## OpenAI input token counts

`POST /v1/chat/completions/input_tokens` and
`POST /v1/responses/input_tokens` accept the same request body and model
selection as their respective generation endpoints and return:

```json
{"object":"response.input_tokens","input_tokens":123}
```

Responses follows OpenAI's input-token-count response shape; Chat Completions
uses the equivalent llama-server extension. Counts include the model's chat
template, system/instructions, tools and tool history, reasoning settings,
structured-output instructions and supported image tokens. They describe the
complete prompt, independent of any cached prefix, and agree with Chat
`usage.prompt_tokens` or Responses `usage.input_tokens` for the same request.

Counting does not schedule inference, prefill or generation, and does not
update the continuation cache or generation metrics. It can count prompts
larger than the execution context so clients can decide how much to trim.
Image inputs still undergo the usual image loading and validation and may
populate the CPU image-preprocessing cache. Generation options are validated as
usual, but `stream: true` is accepted and still returns
one JSON count response. Output-token limits are not added to `input_tokens`.
Malformed requests return 400, a model that is not served returns 404, and a
backend without prompt-count support returns 501. As with generation, Responses
clients must supply the complete conversation; server-side history is not
resolved by these endpoints.

## Text adapters

On a model that applies them (dense Qwen,
[text adapters](models/qwen3.8-27b/README.md#text-adapters); Inkling 2 Mini,
[text adapters](models/inkling-2-mini/README.md#text-adapters);
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next/README.md#text-adapters) and
[Qwen4-35B-A3B](models/qwen4-35b-a3b/README.md#text-adapters)), the files of
`--lora`, `--lora-scaled`, `--steering-ablation` and `--steering-addition`
are registered when the model loads (Gufo #1536, #1537, #1978). `GET /lora-adapters`
returns them in ID order with `id`, configured `path`, current `scale`,
`task_name` and `prompt_prefix`; a control vector adds `"steering":
"ablation"` or `"addition"`, and its `scale` is its coefficient. POST an
array such as `[{"id":0,"scale":0.5}]` to the same route to replace every
default: omitted IDs get scale zero, an empty array clears them, and an
invalid entry rejects the whole replacement.

Chat Completions, Responses, `/v1/completions` and `/completion` accept the
same array in a request's `lora` field, and the input-token routes and
`/apply-template` validate it. An omitted, null or empty field takes the
defaults when the request is admitted; a nonempty one replaces them for that
request, and a registered ID at scale zero selects stock. Queued requests and
streams keep their selection. Anthropic Messages and its count route use the
defaults. Each of these answers 400 `invalid_lora`, in a request and in
`POST /lora-adapters`: an unknown ID or more entries than registered files,
an ID listed twice, an entry without a numeric `scale`, and a scale whose
effective multiplier (scale × alpha / rank) leaves float32 or rounds to zero.
On a model without adapters, any nonempty list is refused the same way.

Each selection caches prompts apart from stock and from every other
selection ([KV cache](KV-CACHE.md#what-invalidates-reuse)), while RAM, disk
and sessions stay shared as between conversations. Requests with different
selections never share a pass: while an adapted request decodes, a stock
request on the same server waits for that pass each round, so its wall
decode rate roughly halves, though its own `timings.predicted_per_second`
does not show the wait.

## Responses API Subset

`POST /v1/responses` accepts `model`, `input` as text or message arrays,
`instructions`, `max_output_tokens`, `stream`, `reasoning.effort`,
`text.format`, `tools`, `tool_choice`, `parallel_tool_calls`, `include`,
`top_logprobs`, and the shared
sampling controls. Message content supports
`input_text` and `input_image` with an `image_url` (HTTPS or a data URL).
Image uploads accept PNG, JPEG and WebP. Base64 data URLs also accept
`image/jpg`, mixed-case media types/`base64`, and parameters such as `name=`.
Clients supply the complete conversation, including prior `output` items of the server
when retaining reasoning. Replay `function_call` items with their `call_id`,
then supply `function_call_output` items using the same ID. Function tools use
the flat `{type:"function",name,parameters,strict}` shape. The Responses API
also defines hosted tool types (`web_search`, `file_search`, `code_interpreter`,
`mcp`, ...) that only OpenAI can execute; they are accepted and skipped so
the function tools still reach the model. A `namespace` entry is not hosted:
it groups client-executed function tools for organization only, and its
functions are flattened into the function list. Their `function_call` items
keep the plain `name` and add the owning `namespace`, so clients can route
them. Function names that collide across namespaces or with top-level
functions are rejected. Mid-conversation `system` and `developer` message
items are accepted as in Chat Completions. Standard Responses request fields
with
no native effect are accepted and ignored so conforming clients interoperate
(for example Codex): `reasoning.summary`, `text.verbosity`,
`client_metadata` and `prompt_cache_key`.
`include: ["message.output_text.logprobs"]` enables generated-token scores;
other string entries in `include` are accepted without native effect.
`store` and `background` must be false when present; server-side conversations
and `previous_response_id` remain unsupported.

Function-call output accepts either a text string or an array of `input_text`
and `input_image` parts. Images stay inside the corresponding tool result;
image-only output and interleaved text/images are supported. Historical
`custom_tool_call` items and their `custom_tool_call_output` use the same
association and output parts; the custom call's free-form `input` is retained
as literal tool-history data. This does not enable custom-tool generation.
Chat Completions also accepts `image_url` parts in `role:"tool"` content.
Existing text-string outputs keep their prompt representation. Images remain
unsupported in assistant/system/developer messages. Image resolution is
model-owned: `detail` accepts `auto`, `low`, `high` and `original`. For Qwen
models, `low` scales the image down to fit within 512 × 512 pixels and keeps its
aspect ratio, so it uses at most 256 merged image tokens. The model's
65,536-pixel minimum still applies, so a very small or very narrow image can be
enlarged, but `low` never uses more pixels than `auto`. The other values behave
as `auto` and use the model's full resolution range. A `low` request and an
`auto` request for the same image share the cached prefix when both resize it to
the same size. Otherwise they share only the prompt text before the image. File
IDs and `input_file` parts remain unsupported.

Responses report `incomplete` with reason `max_output_tokens` when generation
hits its limit. Otherwise they report `completed`. `stream: true` sends typed
SSE events with consecutive `sequence_number` values: lifecycle, output items,
text/reasoning deltas and terminal status. Local reasoning is exposed as
`reasoning` items with `summary_text` (by default, see below); visible answers
use `output_text`.
Disconnects cancel generation through the same scheduler as Chat Completions.

`--responses-reasoning-target` selects where a `reasoning` item carries the
raw reasoning text; no summary is generated in any target:

| Target | Item | Events |
| --- | --- | --- |
| `summary` (default) | one `summary_text` part in `summary` | `response.reasoning_summary_part.added`/`.done`, `response.reasoning_summary_text.delta`/`.done` |
| `reasoning-text` (OpenAI, llama.cpp) | one `reasoning_text` part in `content`, `summary: []`, empty `encrypted_content` | `response.content_part.added`/`.done`, `response.reasoning_text.delta`/`.done` |
| `reasoning` (Open Responses) | as `reasoning-text` | `response.content_part.added`/`.done`, `response.reasoning.delta`/`.done` |

Reasoning items in `input` become the thought of the assistant message that
follows them: the server reads their `reasoning_text` content, else their summary
text.

The official [OpenAI Python SDK](https://github.com/openai/openai-python) is
pinned in `tools/requirements.txt`. Use the model name from `/v1/models`
(for example, `qwen` with `--served-model-name qwen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for event in client.responses.create(
    model="qwen", input="Hello", store=False, stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.failed":
        raise RuntimeError(event.response.error.message)
```

The other compatibility routes are deliberately limited:

| Route | Supported request | Output limit |
| --- | --- | --- |
| `/v1/completions` | One prompt string, buffered or SSE completion | `max_tokens` |
| `/v1/messages` | Text, image, thinking and tool blocks, optional text system instructions and custom tools; buffered or SSE | `max_tokens` |
| `/completion` | One prompt string, non-streaming completion | `n_predict` |

All four routes validate the loaded model, positive integer limits and shared
sampling controls. `/completion` rejects streaming; all reject multiple
candidates. Streamed Messages send Anthropic SSE events: `message_start`,
`content_block_start`/`content_block_delta`/`content_block_stop` for
`thinking` (`thinking_delta`), `text` (`text_delta`) and `tool_use`
(`input_json_delta`) blocks, then `message_delta` with `stop_reason` and the
complete usage, and `message_stop`. `message_start` reports zero usage because
prompt accounting is final only at the end. A failure after the headers sends
an `error` event. A prompt that does not fit the context is refused with 400
`context_length_exceeded`; Messages words it as Anthropic does, `prompt is too
long: N tokens > M maximum`, where M is the context minus the one position
generation needs; clients such as Claude Code answer that message by
compacting the conversation. Responses and Messages honor the server's
thinking defaults. Messages accepts `thinking.type` (`enabled`, `adaptive` or
`disabled`); `adaptive` keeps the server's thinking default. With `enabled`,
`budget_tokens` caps the reasoning (see Reasoning controls), and the answer
follows. The effort stays the server's unless `output_config.effort`
sets it. Reasoning is returned as a `thinking` block
before the `text` block, with an empty `signature`, for every accepted
`thinking.display` (`summarized`, `omitted` or `updates`). Replay assistant
`thinking` blocks unchanged so later turns reuse the cached prompt.
`output_config.effort` (`low`, `medium`, `high`, `xhigh` or `max`) sets the
reasoning effort used while thinking is on; it never enables thinking. Other
`output_config` members are rejected. Messages maps custom `tools`
(`input_schema`) and `tool_choice` (`auto`, `any`, `tool`, `none`, with
`disable_parallel_tool_use`) onto the Chat tool path, so framing, schema
constraints and cache reuse match Chat Completions. Calls are returned as
`tool_use` blocks with `stop_reason: "tool_use"`; replay them unchanged with
the following `tool_result` blocks. Server tools such as `web_search` are
rejected. Messages accepts `image` blocks in user turns and in `tool_result`
content, with a `base64` source (PNG, JPEG or WebP) or an HTTPS `url` source,
under the same limits and model requirements as Chat Completions images;
images in assistant turns, `file` sources and `document` blocks are rejected.
Completions routes accept `stop`;
Messages accepts `stop_sequences`. Responses has no stop-sequence field.
`POST /v1/messages/count_tokens` accepts the same text, images, system, thinking and
tool history as Messages and returns `{"input_tokens": N}` after rendering the
model's chat template. `max_tokens` is optional; `stream: true` is rejected.
The count includes cached prompt tokens and does not generate, prefill or
change the conversation cache. Prompts may exceed the configured execution
context so clients can size them before trimming; generation still enforces
the context limit. Images use the same resizing and visual token expansion as
generation, without running the vision encoder; the matching projector must
be loaded. Models without image support reject image counts with 400.
Backends without chat counting support return 501. `/infill` still returns 501 because
suffix-conditioned infill is not implemented.

Raw Completions accepts `stream: true` and
`stream_options: {"include_usage": true}`. The final usage event reports prompt,
cached and completion token counts before the `[DONE]` sentinel. Local benchmark
clients can set `ignore_eos: true` to generate exactly `max_tokens`; context
capacity remains the hard limit. Chat Completions, Responses, Messages and
`/completion` reject `ignore_eos`: Raw Completions owns the fixed-length
contract. `GET /v1/models` reports that configured limit as `context_length` on
the loaded text model.

`ignore_eos` measures decode past the model's stop tokens, which speculative
backends do not accelerate: verification ends its accepted run at every EOS it
emits, so each crossing clips the draft window. Expect decode near the
autoregressive rate in that region, not the rate the same model reaches on an
ordinary continuation.

## Chat Completions Adapter

`POST /v1/chat/completions` accepts the common compatibility subset:

- `model`: optional. A missing or empty name selects the primary served ID,
  as in llama-server; another name returns 404 `model_not_found`
- `messages`: `system` and `developer` messages may appear at any position.
  Agent clients such as Codex send them mid-conversation after context
  compaction or when session settings change. DeepSeek renders them in place.
  Qwen's template accepts only one leading system turn, so Qwen models hoist
  them into it in their original relative order. That changes the prompt head:
  the request that introduces such a message is prefilled again, and later
  requests that keep it reuse the whole prompt
- `max_tokens` or `max_completion_tokens`
- `temperature`
- `top_p`
- `seed`
- `stop`: null, one string, or an array of up to four strings
- `stream`
- `stream_options.include_usage`
- `return_progress` (see [Prompt progress](#prompt-progress))
- `tools` and `tool_choice` when supported. Function tools accept the nested
  Chat Completions shape and the flat Responses-style `{type,name,parameters}`
  shape. Missing or null `parameters` become `{}`. `parametersJsonSchema` is
  accepted as an alias for `parameters`. Flat definitions retain all function
  fields, including `strict`. A function name holds 1-64 printable ASCII
  characters and may use any of them except a space, `<`, `>`, `"` and `\`,
  which frame a rendered call; dotted and namespaced names such as
  `github.create_issue` are accepted. OpenAI itself documents a narrower set
  for this field, so a name outside `[A-Za-z0-9_-]` is portable to gufo but not
  to every OpenAI-compatible service. Historical names in assistant
  `tool_calls` and Responses `function_call` items are preserved verbatim,
  including Unicode and names absent from the current tools. This does not
  authorize new calls to them. History still requires a non-empty string name and
  JSON-object arguments; embedded NUL names are unsupported. Malformed history
  and invalid declarations return 400 before generation.
- shared top-k, min-p, repeat, frequency and presence sampling controls

Streaming objects use `chat.completion.chunk` and end with the compatibility
sentinel expected by common clients. `usage` reports
`completion_tokens_details.reasoning_tokens`, the generated reasoning tokens
the completion count includes, beside `prompt_tokens_details.cached_tokens`.
They are counted in the text the response parsers read, without the
reasoning delimiters: from the reasoning the prompt opened, or a block the
output opens itself after blank text, to the close (or the end).

Generated tool-call arguments keep each number as the model wrote it, as
llama.cpp returns them: `1.0`, `1e5` and integers above 2^53 reach the client
unchanged. Replayed history arguments render into the prompt with the client's
spelling too, so a replayed call matches the tokens the model generated and
its cached turn is reused.

### Prompt progress

Streaming `/v1/chat/completions`, `/v1/completions` and `/v1/responses` requests accept
llama-server's `return_progress: true`. Before the first token, the stream
carries chunks with an empty delta (Chat) or empty text (Completions) and a
top-level `prompt_progress` object:

```json
{"prompt_progress": {"total": 4096, "cache": 1024, "processed": 2048, "time_ms": 850}}
```

`processed` includes cached tokens; a full cache hit reports `processed == total`.
`time_ms` measures prompt-processing wall time. Updates follow prefill chunks;
a slow client receives only the newest pending update. Responses uses
`response.in_progress` events. Omitted, false or null disables progress;
other non-boolean values return 400. Buffered requests ignore the flag.
Disabled progress adds no progress queue updates or consumer wakeups.

Frequency and presence penalties count every committed token generated in the
current request, excluding its prompt. Repetition penalties use `repeat_last_n`
and may include prompt tokens. Setting that window to zero disables only the
repetition penalty. Speculative rejection discards tentative counts; seeded
sampling replay retains independent request histories.

API ranges: temperature `[0, 2]`, top-p/min-p `[0, 1]`, frequency/presence
penalties `[-2, 2]`. Top-p zero keeps the highest-probability token (or
`min_keep` tokens). Setting temperature to zero retains configured penalties;
omitted controls keep their model/CLI defaults.

Tool calls are emitted only for declared functions when `tool_choice` allows
calling tools. With `auto`, ordinary text and reasoning remain allowed; once a
call starts, decoding constrains its name and argument format. As in llama.cpp,
a DeepSeek call block ends the output: parallel calls share one block, and no
text follows it. Other DeepSeek output, including client call markup written in
place of a native call, is returned as content. Non-strict tools
keep optional arguments optional. Open nested objects retain native syntax and
declared requirements/types, including nested fields; unsupported schema
keywords remain guidance. Unsupported property-admitting rules, including
conditional branches, leave those objects open without discarding declared
requirements. Union and untyped arguments keep the native syntax, as in
llama.cpp: when the union admits strings the value is raw text, and its typed
alternatives (such as `null` or an object) are tried before the string, so Qwen
cannot return the literal string `"null"` for a string/null union.
A model with a native call syntax (Qwen, DeepSeek, Gemma 4, Nemotron,
NemoChonk Nano) never switches to a JSON envelope, whatever the schema, strict
flag or tool choice: as in llama.cpp
`common/parsers/qwen3-coder.cpp` and `deepseek.cpp`, every call uses the chat
template's syntax and no instruction is added to the prompt. Native tags enforce
what they can carry. A string parameter whose `pattern` cannot be enforced is
raw text; other values follow the supported parts of their schema, or any JSON
value of their types when nothing can be enforced. Qwen tags carry no type, so
Qwen generates declared parameters only; DeepSeek's `string` flag also carries
wildcard fields. A value that must contain the native closing tag cannot be
written natively. Only runners without a native syntax use the JSON envelope.
Historical calls render typed argument values with the chat template's
`tojson` spelling (`", "` and `": "` separators, raw UTF-8), as llama.cpp's
Jinja runtime does. Cache reuse requires identical tokens; normalizing an
assistant's formatting can require replaying that suffix.
Constrained JSON keys follow schema order, with additional
keys last. Impossible strict schemas are rejected before generation.
`tool_choice: "required"` and named choices constrain decoding to a declared
call, with the same argument syntax as `auto`. Where
the backend cannot constrain sampling, an unmet `required` choice still returns
`tool_choice_unsatisfied` (HTTP 502, or an SSE error after streaming starts).
Stops and token limits terminate normally. Responses streams may retain a partial
call with `status: "incomplete"`; clients must execute only completed calls.
With no tools or `tool_choice:"none"`, tool markers are ordinary text and do
not interrupt reasoning or delay streaming. Once the history holds a call, a
request that allows none (no tools, as Open WebUI sends to end a tool loop, or
`tool_choice:"none"`) keeps its prompt, but the grammar bans the selected
dialect's call marker from the answer: a model primed by the earlier calls
answers in text instead of returning raw call markup as content. Reasoning may
still mention the marker.

Stop sequences match accepted output bytes, including reasoning and tool
markup, before streaming or response parsing. Partial prefixes are buffered;
matched sequences and subsequent text are excluded. OpenAI reports
`finish_reason: "stop"`; Messages reports `stop_reason: "stop_sequence"` and
the matched `stop_sequence`. EOS and length limits flush unmatched prefixes.
Interrupted tool calls are omitted; complete preceding calls are retained.
Usage includes the token completing the match. Each request has independent
matching state, including speculative batches; caches retain only correctly
labelled executed model state. Stops must be nonempty, at most 4 KiB each and
16 KiB combined. Messages allows up to 64 sequences.

Nullable Chat Completions defaults retain server settings, including sampling
and token limits. `logprobs: false`, empty `logit_bias`,
`response_format: {"type":"text"}` and `modalities: ["text"]` are accepted.
Token biases and audio output remain unsupported and return explicit errors.

### Generated-token log probabilities

Chat Completions accepts `logprobs: true` and an optional `top_logprobs`
integer from 0 to 20 (default 0). Each choice returns `logprobs.content`,
with `token`, `logprob`, UTF-8 `bytes`, and `top_logprobs` for each generated
token. Streaming choices carry the same metadata beside `delta`.

Raw Completions accepts an integer `logprobs` from 0 to 20. Its choices
return parallel `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset`
arrays. Offsets count Unicode characters and continue across streaming chunks.
Zero requests only the selected token. Omitted/null settings disable collection;
Chat also accepts `false`. Positive Chat `top_logprobs` requires `logprobs: true`.

Responses accepts `include: ["message.output_text.logprobs"]` with optional
`top_logprobs` from 0 to 20 (omitted/null defaults to 0). It returns scores on
each `output_text` content part and on streaming `response.output_text.delta`
and `response.output_text.done` events. Content parts include UTF-8 `bytes`;
text events carry `token`, `logprob`, and `top_logprobs`. Without the include
entry, collection stays disabled even when `top_logprobs` is set.

Responses scores only tokens contributing to visible output text. Reasoning,
tool arguments, hidden framing, and terminal stop tokens receive no text
scores. A token spanning visible text and hidden framing is reported once,
with its original token spelling, on the first text span it contributes to.
Tokens sharing a split UTF-8 character are retained together when that
character is emitted. Buffered results and completed streaming content parts
carry the same scores.

```json
{"model":"gufo","input":"Hello","include":["message.output_text.logprobs"],"top_logprobs":3}
```

The formats and candidate ordering follow [vLLM v0.32.0](https://github.com/vllm-project/vllm/tree/v0.32.0).
Values use the target
model's raw full-vocabulary log-softmax, before temperature, penalties,
constraints, or sampling filters. Speculative tokens use their target verifier
rows, including residual corrections. Values below -9999 are serialized as
-9999. Chat and Completions metadata includes sampled stop/control tokens even
when their text is hidden, so concatenating metadata tokens need not reproduce
visible content.
Existing usage accounting is unchanged.

Collection adds vocabulary transfers and CPU reduction only when requested.
Metadata counts toward streaming buffer limits but not `--max-output-bytes`,
which bounds generated text; `max_tokens` bounds its size. Prompt logprobs,
full-vocabulary output and token-ID extensions are not supported. For example:

```json
{"model":"gufo","messages":[{"role":"user","content":"Hello"}],"logprobs":true,"top_logprobs":3}
```

A buffered Chat choice contains metadata like this (with `top_logprobs: 0`):

```json
{"index":0,"message":{"role":"assistant","content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.5,"bytes":[72,105],"top_logprobs":[]}]},"finish_reason":"length"}
```

For streaming Completions:

```json
{"model":"gufo","prompt":"Hello","logprobs":3,"stream":true}
```

Each SSE payload's choice carries the arrays alongside its text, for example
with `logprobs: 0`:

```json
{"index":0,"text":"Hi","logprobs":{"tokens":["Hi"],"token_logprobs":[-0.5],"top_logprobs":[{"Hi":-0.5}],"text_offset":[0]},"finish_reason":null}
```

llama.cpp sampler fields that gufo does not implement (`mirostat`,
`mirostat_tau`, `mirostat_eta`, `typical_p`, `tfs_z`, `dynatemp_range`,
`dynatemp_exponent`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`,
`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` and
`dry_sequence_breakers`) are ignored when absent, `null` or set to a value that
leaves llama.cpp's sampler chain unchanged: `mirostat <= 0`,
`typical_p >= 1`, `dynatemp_range <= 0`, `top_n_sigma <= 0`, XTC with a
clamped probability of 0 or a clamped threshold above 0.5, DRY with
`dry_multiplier` or `dry_penalty_last_n` 0. `tfs_z` (llama.cpp no longer
has TFS), the Mirostat rates and `dynatemp_exponent` take any number. A value
that would activate one of these samplers returns `unsupported_sampling`; a
non-numeric value, a `dry_allowed_length` or `dry_penalty_last_n` outside
`[0, 2147483647]` or an empty `dry_sequence_breakers` returns
`invalid_sampling`.

### Structured output

Chat Completions accepts `response_format: {"type":"json_object"}` or
`{"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":…}}`.
Responses uses `text: {"format":{"type":"json_schema","name":"Reply","strict":true,"schema":…}}`.
The official SDK supports typed parsing and streaming through
`client.chat.completions.parse/stream(response_format=Model)` and
`client.responses.parse/stream(text_format=Model)`.

Constraints apply before target sampling in AR, DFlash2, MTP and DSpark, including
streaming, images and concurrent requests. Reasoning stays separate from JSON
and counts toward the output budget. Changing the schema changes the cache prefix.

Every schema and tool grammar uses one token vocabulary per loaded model.
The server prepares it automatically while the model loads, before readiness, and
every constrained request reuses it. This moves a one-time CPU cost from the
first constrained request to startup (Flash-Next: 248,320 tokens, about 30 ms).
The vocabulary stays resident even if no request is constrained. The startup
line `event=structured_output_prepared` reports `vocabulary_tokens`, `prepare_ms`
and `rss_delta_kib`. Runners without structured output skip preparation and
retain ordinary text serving; a vocabulary build error also skips it, and the
first constrained request reports the error. Grammars and their masks are
unchanged.

`</think>` ends reasoning before constrained JSON. Native tools also accept an
unquoted function header as the boundary when the model omits `</think>`.
Bare marker mentions and quoted examples remain reasoning; markers inside
arguments remain data. Buffered and streamed Chat Completions and Responses
use the same boundaries.

Parse the returned content: leading whitespace is valid JSON, and stops or token
limits can leave it incomplete. `finish_reason: "stop"` includes matched stop
sequences and does not guarantee complete JSON. Token limits return `"length"`
in Chat or `status: "incomplete"` with reason `max_output_tokens` in Responses.

Supported: objects, arrays, type unions (including nullable types),
`enum`/`const`, `anyOf`, a discriminated `oneOf`, recursive local
`$ref`/`$defs`, numeric bounds/`multipleOf`, string patterns/lengths/formats and
array length bounds. Formats include date/time, duration, email, hostname, IP
addresses and UUID. Annotations that do not constrain values (`$schema`,
`$comment`, `title`, `description`, `default`, `examples`, `deprecated`,
`readOnly`, `writeOnly` and OpenAPI's `discriminator`) are accepted and ignored,
including in strict schemas. A `oneOf` is accepted when it is discriminated: its
branches are objects that each require one property whose `const`/`enum` values
no other branch shares, as Pydantic writes unions. No value can then match two
branches, so it compiles as the same `anyOf`; any other `oneOf` is refused. As
in llama.cpp, a number has at most 16 digits before and 16 after its decimal
point, and an exponent at most 16 digits without leading zeros; bounds and
`multipleOf` values that need longer numbers widen the limit to one digit past
their own.

The root must resolve to an object (`"type": "object"` or `["object"]`), or to
an `anyOf` (or discriminated `oneOf`) whose every branch is an object, as agent
frameworks send one branch per tool; a branch without `type` takes the object
type of the root, and the root's shared properties come before the branch's. A
`const` or `enum` without `type` takes the types of its values, also in native
tool tags, and keywords of other types do not apply to it. As in llama.cpp, an
object that declares `properties` admits no other keys unless
`additionalProperties` is `true` or a schema for their values; extra keys then
follow the declared properties. An object without `properties` admits any keys
unless `additionalProperties` is `false`. Strict schemas require every property
(use null for optional values). Tool parameter schemas keep their separate rules
below. Unsupported keywords, external references and unusable cycles are
rejected. Schemas are limited to 2 MiB, 5,000 properties, 1,000 enum values and
120,000 characters in names and enum/const strings. Patterns use ECMA-262
Unicode semantics; lookbehind, backreferences, inline flags and unbounded
repetition of assertions are unsupported. Unicode property escapes cover the
General Categories, `Any`, `ASCII`, `Assigned` and the binary properties
Alphabetic, Lowercase, Uppercase, White_Space, ASCII_Hex_Digit, Hex_Digit,
Noncharacter_Code_Point, Join_Control, Regional_Indicator and
Pattern_White_Space; scripts, blocks and other properties are rejected (the
Gufo's C++ server resolves them through ICU).

Function `strict:true` constrains tool arguments independently of the response
schema. As in llama.cpp, a nested tool object that declares `properties`
without `additionalProperties` admits no other keys, and its members may come
in schema order or llama.cpp's order (required ones first, then the optional
ones in schema order). An array without `items` in a non-strict tool holds any
values and keeps the rest of the tool's schema. Chat Completions and Responses preserve the supplied parameter schema
when `strict` is omitted, `null` or `false`, matching llama.cpp's schema
handling. Optional fields stay optional; the server does not add them to `required`
or force the model to invent default values. To require every field, list them
in `required` and use `strict:true` with a closed object schema.
With `tool_choice: "auto"`, the model may call a tool or give a final answer;
the response schema constrains the latter. Use `"none"` for JSON answers only,
`"required"` to force a call, or select a named function.
`"required"` and a named function constrain decoding regardless of tool
strictness; `parallel_tool_calls:false` allows at most one call and constrains
it likewise. Interrupted calls are omitted.

References: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[function calling](https://developers.openai.com/api/docs/guides/function-calling),
[structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[JSON Schema patterns](https://json-schema.org/draft/2020-12/json-schema-validation#name-pattern)
and [llama.cpp grammar sampling](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/common/sampling.cpp).
Verify with `tests/functional/openai_sdk.py --suite tools`,
`--suite structured` or `--suite structured-limits`
(add `--vision` for an image-capable server).

## Model Discovery

`GET /v1/models` lists the configured text model and ready audio,
image, video, embedding and rerank services, one entry per served ID. Entries provide `id`, `object`, `created` and `owned_by`; the text
entry also provides `context_length` and `architecture.input_modalities`: `["text"]`
for text-only serving or `["text", "image"]` when a vision encoder is loaded.
Image support reflects the loaded projector, not the model name; launching a
vision-capable model without its projector advertises text only. Audio
and video entries describe their capability. Send the returned model ID in requests.
Every modality takes `--served-model-name` repeatedly: the first ID is
primary and the others are accepted aliases, so llama-swap `aliases:` entries
reach the process unchanged; a duplicate fails at startup. Text responses
report the ID the request named, other services their primary ID. Requests
naming another model get 404, except the audio and video routes, which answer
400 `invalid_model`. On text, embedding and rerank routes, a missing or empty
`model` selects the primary ID, as in llama-server. Besides its IDs, a Qwen3-TTS server also accepts
`qwen3-tts`, and a Qwen3-ASR server `qwen3-asr` and `qwen3-asr-1.7b`;
OmniVoice, VoxCPM2 and Nemotron ASR answer only to their IDs. A video server
lists `minimax-h3`, then its preset names `minimax-h3-exact`,
`minimax-h3-fast`, `minimax-h3-aggressive`, `minimax-h3-dev` and
`minimax-h3-fullres`, then the `--served-model-name` IDs, each with
`"capability": "video"`; all but `minimax-h3` carry `"root": "minimax-h3"`.
There the option adds aliases of `minimax-h3` rather than a primary ID, and a
job requested under an alias reports `minimax-h3`.

`GET /` answers like `/health`: 200 once the model is loaded, 503 while it
loads or after the GPU context was lost. llama-swap's Load button and its
`hooks.onStartup.preload` request the upstream root, and its readiness check
can use `/ready`:

```yaml
models:
  qwen:
    cmd: gufo serve --port ${PORT} llm --model /models/qwen.gguf --served-model-name qwen
    checkEndpoint: /ready
    healthCheckTimeout: 600
    aliases:
      - gpt-4o-mini
```

`aliases:` names reach the server under the alias; repeat
`--served-model-name` with them, or set `useModelName` so llama-swap sends the
primary ID instead.

While `gufo serve llm` loads, its 503 body reports the load stage, which
llama-swap v269 and later show; each new stage restarts the
`healthCheckTimeout` countdown. Set `healthCheckTimeout` to cover the longest
stage, usually loading the weights or walking the disk cache.

## Errors

Return an OpenAI-style error object:

```json
{
  "error": {
    "message": "Unsupported field: logit_bias",
    "type": "invalid_request_error",
    "param": "logit_bias",
    "code": "unsupported_parameter"
  }
}
```

Use appropriate HTTP status codes:

- `400` invalid request or unsupported field
- `401` missing or invalid configured API key
- `431` more than 100 request header fields
- `404` unknown model or endpoint object
- `409` incompatible session state
- `413` request or prompt too large
- `429` admission queue full or rate limit exceeded
- `499` internally recorded client cancellation
- `500` internal failure
- `503` model or backend unavailable, GPU context lost (`device_lost`),
  scheduler failed (`scheduler_failed`), a running request stopped so others
  sharing session state could continue (`memory_pressure`, retryable; see
  [shared session state](#shared-session-state)), or a host that other processes left
  more than 2 GiB short of its memory reserve (4 GiB, or
  `--cache-ram-reserve-bytes`; `insufficient_memory`,
  retryable, with the shortfall as `error.required_bytes`,
  `error.remaining_bytes` 0 and the same values under `usage.gufo`). While
  the server is idle and the host is short of its reserve, the RAM cache
  gives memory back until `MemAvailable` is 2 GiB above it, evicting
  checkpoints as needed (`event=host_pressure_release`); retry, or close the
  other program.
- `507` a prompt the shared session state can never hold
  (`insufficient_memory_permanent`, not retryable)

Generation stops at the request budget or context capacity and reports a
length finish reason when either limit is reached.

## Authentication and Exposure

The server binds to `127.0.0.1` by default. Set `--api-key` to require, as
llama-server does:

```text
Authorization: Bearer <local-token>
```

or, for Anthropic clients, `X-Api-Key: <local-token>`. When both are sent,
`Authorization` decides; each may appear once. A browser cannot set headers on
a WebSocket, so an upgrade may carry the key as the subprotocol
`openai-insecure-api-key.<local-token>` beside `realtime`, which the handshake
selects. Authentication covers every route, metrics, audio and images included,
except `GET /`, `/health`, `/v1/health` and `/healthz`, which stay public as in
llama-server so health probes and llama-swap's preload work with a key. CORS
preflight (`OPTIONS`) does not require credentials. Select the listen
address with `--host`; it must be a numeric IPv4 or IPv6 address, not a host
name. `--host ::` is dual-stack: it accepts IPv6 clients and IPv4 clients, and
an IPv4 client keeps its IPv4 address as its client ID. `--host ::1` accepts
only IPv6 loopback clients. TLS termination belongs in a reverse proxy.

Request bodies, prompts, generated text and credentials are not logged.

Tool definitions and generated tool calls are treated as data. `gufo`
never executes tools, shell commands, URLs, or generated code.

The HTTP transport uses a wildcard CORS origin on the answers its request
pipeline and its health path produce; the two immediate refusals, the
connection-limit 503 and the loading responder's 503, carry none. Every
`OPTIONS` preflight answers 204 and allows the headers its
`Access-Control-Request-Headers` names when each is a valid token (browser
OpenAI SDKs send `x-stainless-*`), with `Vary: Access-Control-Request-Headers`;
otherwise it allows `Content-Type, Authorization, X-Api-Key, Range`. One
listener and one API key serve inference and metrics.

`gufo eval` and `tools/serving/gufo-serving-bench.py` send `OPENAI_API_KEY`
as the bearer credential when it is set.

## Lifecycle and limits

Qwen image inputs have no fixed image-count cap. Their expanded tokens must fit
the model context; image-byte, pixel, request-body and read-time budgets still
apply to the submitted history, including base64 images.

The server keeps HTTP/1.1 connections open for sequential requests, so a
reverse proxy can reuse upstream connections. An HTTP/1.0 request without
`Connection: keep-alive`, or `Connection: close`, closes the connection after
its response. An idle connection closes after 5 seconds, after 100 requests,
or earlier when a new client needs its slot, so a pooled client should retry
a request that fails on a reused connection before any response arrives.

The HTTP transport bounds connection count and request-body size. The scheduler
bounds admission and output buffering and propagates client cancellation to
model runners. An in-flight GPU operation may finish before its request retires.
See [CLI.md](CLI.md) for supported configuration flags.

Admission groups text requests by client IP address across chat and
compatibility endpoints. The client is the socket peer, except that a loopback
peer is taken to be a reverse proxy on the same host: the client is then the
rightmost address in `X-Forwarded-For` that is not loopback, so chained local
proxies are skipped. Each proxy appends the address it received the connection
from, so entries a client wrote itself stay to the left and cannot select its
identity. Without the header, with only loopback entries, or when the rightmost
other entry is not an address, the peer stays the client. For any other peer
the header is ignored: clients behind a proxy on another host or behind NAT
share one quota. IPv4-mapped IPv6 addresses count as IPv4, and an IPv6 zone is
dropped. The client is chosen per request, so one proxy connection can carry
several clients. Local processes can set the header and choose their identity;
without it they share the loopback quota.

This trusts every loopback forwarder to append the address it received the
connection from. A forwarder that passes the client's header through unchanged
lets that client choose its identity: `ssh -L`, socat, stunnel, `kubectl
port-forward` and other TCP-level tunnels, HAProxy `option forwardfor if-none`,
and nginx without `proxy_set_header X-Forwarded-For
$proxy_add_x_forwarded_for;`. Such a client can take a fresh
`--max-pending-per-client` allowance per request, fill another client's
allowance by naming its address, and choose the address admission logs record.
`--max-pending` still bounds the queue, and `--api-key` is unaffected. llama-swap
and Caddy append the header by default.

Cancellation retains the last successfully executed conversation frontier,
on some models also a prompt's completed prefill passes
([text serving](#text-serving)), and the immutable prompt snapshot. It does
not execute a selected but unfinished token to populate the cache. A
cancellation that interrupts a decode step keeps neither the frontier nor
the prompt snapshot, as in Gufo: the interrupted step leaves the session's
state unusable, so only checkpoints published before it, such as the
prompt's stable boundary, serve the next request
([KV cache](KV-CACHE.md#finding-reuse)). A failed
model operation invalidates its mutable state; the prompt snapshot remains
available for safe replay. Image identity, positions and speculative state
participate in restoration and cache isolation.

`GET /health` reports process liveness. `GET /ready` returns 503 until a model
service is ready, then reports `status` and the active model. Both read the
recorded device state without performing GPU work on each poll.

A health poll that arrives with every connection lane busy
(`--max-connections`) is answered anyway, outside the request pipeline: the
transport reads just its request line, within 500 ms, and the same function
the dispatched route calls composes the reply, so a saturated server answers
a poller like an idle one. A poll is never admitted as a request and never
waits for a lane; up to eight such polls are answered at once. `GET /`,
`/health`, `/v1/health` and `/healthz` take that lane; `/ready` does not,
because readiness reads service state only the handler can see. The answer
carries `Content-Type` and the three `Access-Control-*` headers plus
`Content-Length` and `Connection: close`, but no `Date` or `X-Request-Id`,
which the pipeline adds. Any other request at the limit keeps the 503
`overloaded` refusal, written once its request line has been read or after
500 ms.

HTTP model replacement and persistent Responses conversations are not
implemented.

While `gufo serve llm` loads its model and walks the disk cache tier, the port
already answers every request, `/health` included, with 503 and
`Retry-After: 1`, as llama-server does. The body carries llama-server's error
object plus the load stage as top-level `progress` (0 to 1) and `message`:

```json
{"error":{"message":"Loading model","type":"unavailable_error","code":"loading"},"progress":0.05,"message":"Loading weights"}
```

The stages are `Opening model` (0), `Loading weights` (0.05) and
`Preparing sessions and cache` (0.9), which includes the disk-tier walk.
`progress` marks the stage, not a share of the remaining time. A refused connection therefore
means the process is not running; supervisors such as llama-swap, which treat
only a 200 health check as ready, keep waiting until the model is loaded. If
the address cannot be bound early, the port stays closed until the load ends.

A GPU reset (for example `amdgpu` recovering from a MES hang) permanently
invalidates the process's HIP context. The text scheduler checks it after five
seconds of continuous idle time, then every five seconds while idle. The probe
uses a preallocated four-byte buffer and private stream. Submission and polling
never wait for completion; an outstanding probe is reused. Arriving requests
interrupt the idle wait and execute without waiting for that probe. Active
inference performs no periodic device checks. On going idle and about once a
second while idle, the scheduler also lets the model return memory only
running work holds and checks the host's available memory (a
`/proc/meminfo` read).

After a generation failure the scheduler also runs a bounded device probe
(at most 5 s), before invalidating request state. Only a hard HIP error from
the probe, or a device fault that left one of the process's HIP streams
refusing all further work, marks the device lost. A probe still pending after
5 s may be queued behind long kernels, so it logs `event=device_probe_timeout`
and counts as usable. A usable device leaves the original failure unchanged. A
lost device logs
`event=device_lost remedy=restart reason=<driver error>` once and makes the
loss permanent for the process:

- the failing request reports `device_lost`: a 503 with
  `GPU context lost; restart required` and no `Retry-After` before the
  response starts, or the same code in the stream's terminal error event
  after it started. `/v1/responses` streams end with `response.failed`
  carrying the Responses `server_error` code, since that code enum is closed;
  the message names the device loss;
- `/health`, `/ready` and their aliases return 503 with
  `{"status":"device_lost","error":{...,"code":"device_lost"}}`;
- every text-backend `POST` route, including unimplemented stubs that would
  otherwise answer 501, returns 503 `device_lost` without reaching the device;
- `gufo serve embedding` probes the same way after a failed device batch. It
  logs `event=device_lost` once, and its failing and later `/v1/embeddings`
  requests return 503 `device_lost`;
- `gufo serve rerank` returns 503 `device_lost` from the request whose model
  reports a lost device, and from every later rerank request;
- `gufo serve` logs `event=device_lost_shutdown`, leaves the failed requests
  250 ms to send their answers, runs the `SIGTERM` shutdown and exits with
  status 75 (`EX_TEMPFAIL`), also when an external `SIGTERM` stops it after
  the loss. Teardown can block on the dead device, so the
  process exits with status 75 after 10 s regardless.

A panic on the scheduler thread (a bug, not a device fault) takes the same
path with its own code: it logs `event=scheduler_failed remedy=restart
reason=<panic message>`, every resident and queued request fails with 503
`scheduler_failed` (`text generation scheduler failed; restart required`,
no `Retry-After`), new submissions are refused, health and readiness report
`{"status":"scheduler_failed",...}`, and `gufo serve` logs
`event=scheduler_failed_shutdown` and exits with status 70 (`EX_SOFTWARE`),
after 10 s regardless.

A device call that never returns is a different failure: nothing fails, so
nothing is probed, and the server keeps answering `/health` and sending stream
heartbeats while generation has stopped. `--stall-timeout-ms MS` bounds that.
Progress means a request being admitted, a work unit starting, a pending
checkpoint capture completing or the idle wait returning. When the scheduler has work but none of those
happens for `MS`, it logs
`event=device_lost remedy=restart reason=scheduler made no progress for <MS> ms`
and follows the lost-device path above, including the exit with status 75 and
the `gufo_device_lost_total` increment. This covers a hang on the scheduler
thread, in a capture the scheduler is waiting for, and in the idle device
probe. Detection takes between `MS` and about 1.5 times `MS`. Requests already
in flight end when the process exits. The default, 0, disables the check;
other values must be at least 60000, because a deep checkpoint capture or a
post-failure device probe can legitimately hold progress for tens of seconds.
An idle server and a queued request never count as stalled. While any other
request is still progressing, a hung capture is not reported; it is once
nothing else can run. A disk-cache write that never completes is not detected
while generation continues.

Text streams defer HTTP headers until the scheduler admits the request and
starts its prompt, or until the request has waited five seconds in the queue,
whichever comes first. Chat's initial role and Responses lifecycle events are
sent with them. Failures before that point return a JSON error with an
appropriate 5xx status; device loss is 503 `device_lost`. Later failures, even
before the first token, use terminal SSE errors. Heartbeats begin once headers
commit, so long prefills and queue waits keep sending bytes. Explicit
`return_progress: true` sends headers immediately and adds live prefill
progress. A heartbeat is a `: ping` comment after 15 seconds without output;
llama-server's `--sse-ping-interval N` sets the seconds, and `-1` or `0`
disables heartbeats.

`/metrics` exposes `gufo_device_lost_total`, incremented once per confirmed
context loss, including idle detection. It stays unchanged for recoverable
errors and pending probes. The counter resets when the process restarts; the
fatal loss log and supervisor exit status remain useful when a metrics scrape
misses the brief period before exit.

`gufo diagnose` inspects system availability in a separate process. It cannot
validate the serving process's existing HIP context; use the serving health
endpoints and a supervisor restart policy for this failure mode.

The listener observes the sticky loss independently of response writes, so
a blocked streaming client cannot delay arming that watchdog. Failed resident
requests retain their state and snapshot workers until process exit, avoiding
HIP resets, frees and transfer joins on the lost context. The watchdog is armed
before logging or shutdown; the fatal exit bypasses model destructors and log
flushing. The operating system reclaims those resources.

Run the server under a supervisor that restarts on failure, such as systemd
`Restart=on-failure` or a container `restart: always`/`on-failure` policy;
a restart is the only recovery.

## Metrics

`/metrics` exposes total prompt/generated tokens and the latest prompt/decode
speeds. The token counters advance as each prefill chunk and generated token
executes, so their rates show live throughput; prompt tokens exclude cache
hits. `llamacpp:requests_processing` counts admitted requests, including cache
preparation and cleanup; `llamacpp:requests_deferred` counts requests waiting
for a session. The speed gauges retain the latest nonzero request rates.
`gufo_request_queue_seconds` and `gufo_time_to_first_token_seconds` are
histograms with buckets from 1 ms to 1,200 s. Both start at `request_start`,
when the HTTP handler hands the request to the backend. The scheduler
observes queue time once at admission by a session, including cache
preparation (state wait and cache restore), which is the `queue_ms` value in
the request log, and time to first token at the first generated token.
Requests that end before admission or before a token are not observed.
For each request that ends successfully, the scheduler also observes
`gufo_e2e_request_latency_seconds` (arrival to completion),
`gufo_request_prefill_time_seconds` and `gufo_request_decode_time_seconds`
(timed work), `gufo_request_prompt_tokens` (cached tokens included),
`gufo_request_generation_tokens`, `gufo_request_params_n` (always 1),
`gufo_request_params_max_tokens` (a positive requested `max_tokens` before
the context caps it) and, with at least two generated tokens,
`gufo_time_per_output_token_seconds` (their mean interval), and counts it in
`gufo_request_success_total{finished_reason="stop"|"length"}`.
`gufo_inter_token_latency_seconds` observes every interval between generated
tokens. At admission, `gufo_prompt_tokens_total` adds the whole prompt and,
unless `cache_prompt` is off, `gufo_prefix_cache_queries_total` the prompt
and `gufo_prefix_cache_hits_total` the tokens reused.
`gufo_request_preemptions_total` counts requests stopped to free shared
session state. These families follow Gufo 0.39.0, whose GPUStack dashboards
read them. `gufo_decode_batch_fallbacks_total` is rusty-gufo's own: it
counts batches of concurrent requests that the model decoded one request at
a time after the batch itself failed (Qwen4 35B-A3B and Qwen3.8 Flash-Next
report them; Gufo falls back silently). Each such batch also logs a
`[scheduler]` line with the reason at `--log-level debug`. The output stays
the same; only the decode is slower.

`gufo_decode_submission_rows` measures how full decode calls are (Gufo
#2129). The runner pool records one row for each single-request call
(`advance`, including serial fallback, or a multi-token `decode_step`) and
the number of submitted rows for each `advance_batch` or `decode_batch`
call. A multi-token row can accept several tokens. The histogram includes
calls that fail. It excludes requests cancelled before submission and
prefill. A plan may allow more rows, and the runner may split a batch
internally (`gufo_decode_batch_fallbacks_total`). Divide the increase in
`_sum` by the increase in `_count` over the same interval to get mean rows
per call.

When the scheduler finishes or cancels a request, whether or not the client
reads the result, it adds the request's cached prompt tokens
(`llamacpp:prompt_tokens_cached_total`), prefill and decode seconds
(`llamacpp:prompt_seconds_total`, `llamacpp:tokens_predicted_seconds_total`),
and raises `llamacpp:n_tokens_max` to its prompt plus generated tokens. A
request counts even if the client disconnects before reading it; requests that
fail in the scheduler, such as on a deadline or a runner error, add none of
these. Speculative verification rounds
(`llamacpp:spec_decode_num_drafts_total`), proposed and accepted draft tokens
(`llamacpp:spec_decode_num_draft_tokens_total`,
`llamacpp:spec_decode_num_accepted_tokens_total`) and proposed and accepted
prompt-lookup copies (`gufo_spec_lookup_tokens_total`,
`gufo_spec_lookup_accepted_tokens_total`) instead advance after each decode
step, like the token counters, so a failed request keeps the steps it ran
(Gufo #2203). llama-server adds its `spec_decode` counters only
when a request ends; the totals are the same once requests have finished.
Backends that do not run through the scheduler add them when the request
ends.
`llamacpp:kv_cache_usage_ratio` is the in-flight prompt and generated tokens
over sessions times context; retained cache entries are not counted.
While sessions share their state ([shared session state](#shared-session-state)),
`gufo_shared_state_bytes`, `gufo_shared_state_charged_bytes`,
`gufo_shared_state_reclaimable_bytes` and `gufo_shared_state_max_prompt_tokens`
report the shared state, what sessions are charged, what idle sessions and
mapped tails hold that reclaim could free, and the longest prompt it holds;
`gufo_shared_state_waits_total`, `gufo_shared_state_pauses_total` and
`gufo_shared_state_preemptions_total` count the requests that waited, paused
and were stopped with `memory_pressure`. Gufo's
`gufo_prompt_state_budget_bytes`, `gufo_prompt_state_reserved_bytes` and
`gufo_prompt_state_available_bytes` appear only for runners that claim host
prompt state, which only Gufo's extensions declare; rusty-gufo's runners
claim none, so the gauges never appear.
`Server-Timing`, generation `timings`, and Chat Completions `usage.gufo`
provide request-level measurements.

Each scheduled session also has its own counters, labelled `slot` with its
index in the session pool, the same `id` `/slots` reports:

| Family | Type | Meaning |
|---|---|---|
| `gufo_slot_prompt_tokens_total{slot}` | counter | Uncached prompt tokens prefilled by the session's requests. |
| `gufo_slot_prefill_seconds_total{slot}` | counter | Timed prefill work of the session's requests. |
| `gufo_slot_generated_tokens_total{slot}` | counter | Tokens generated by the session's requests. |
| `gufo_slot_decode_seconds_total{slot}` | counter | Timed decode work of the session's requests. |
| `gufo_slot_draft_tokens_total{slot}` | counter | Draft tokens the session's requests proposed. |
| `gufo_slot_draft_accepted_tokens_total{slot}` | counter | Draft tokens the session's requests accepted. |

`rate(gufo_slot_generated_tokens_total[1m]) /
rate(gufo_slot_decode_seconds_total[1m])` is each session's decode speed, and
`rate(gufo_slot_draft_accepted_tokens_total[1m]) /
rate(gufo_slot_draft_tokens_total[1m])` its current draft acceptance. The
scheduler creates the series for every session when it starts, so there is one
series per session index the process has run and no per-request label. A
model reload whose pool is no larger reuses the indices; a draining scheduler
and its replacement can both add to the same index. Idle sessions stop
advancing, and the counters reset only with the process.

The token counters advance exactly where `llamacpp:prompt_tokens_total`,
`llamacpp:tokens_predicted_total` and the two `spec_decode` token counters do,
so their sum over `slot` equals those counters for scheduled requests. Backends that do not run through the
scheduler add only to the aggregate counters. The seconds counters take the
request's own `timings.prompt_ms` and `timings.predicted_ms` as they grow:
after each prefill chunk and decode step, and once more when the request ends.
A step's time therefore follows the step's own rules:

- Prefill time is the chunk's wall time less the decode rounds the scheduler
  ran between its layer groups; those rounds count as their decoders' time.
- A batched decode step adds its whole wall time to every request in the batch,
  as the aggregate does, so the decode seconds of concurrent sessions add up to
  more than wall time and the per-slot rate is the speed each session sees.
- A speculative step's drafting and verification are decode time; its tokens
  are the accepted drafts and the verified token it publishes.
- Cache preparation, state waits and prompt snapshot capture are outside both.

When a request finishes or is cancelled its session counters hold the same
seconds the aggregate counters then add, so with no request in flight the sum
over `slot` equals `llamacpp:prompt_seconds_total` and
`llamacpp:tokens_predicted_seconds_total`. While requests run, the sum leads
the aggregate by their unfinished time. A request that fails keeps the seconds
it recorded, as both token counters keep its tokens, while the aggregate
seconds omit it.

The families live in a registry (gufo-metrics, Gufo 0.39.0's
`src/serving/metrics`) and render in registration order with
`Content-Type: text/plain; version=0.0.4`. Integer samples print as integers
and fractional ones with 17 significant digits, so 0.1 reads
`0.10000000000000001`. A histogram renders cumulative `_bucket{le="..."}`
lines with `_sum` and `_count`; its bounds and sum print in the shortest form
that reads back exactly, and a non-finite observation counts in `+Inf` and
`_count` but not in `_sum`. A scrape sets the gauges and renders them under
one mutex. [`metrics_golden.rs`](../src/serving/tests/metrics_golden.rs)
compares the text server's body with Gufo's golden byte for byte, without
rusty-gufo's own `gufo_decode_batch_fallbacks_total`, whose presence it checks
separately.

A process serves one model class, and `/metrics` (alias `/v1/metrics`)
answers from that class's registry: the text backend's, else the embedding
service's, else the ASR service's, else the rerank service's. Embedding, ASR
and rerank servers export no `llamacpp:*` family; servers without a registry,
such as the TTS, image and video servers, answer 404.
The embedding service owns its registry and records where calls reach the
service, so HTTP requests and direct callers count alike; the readiness and
device-lost gates (503) and the handler's 400 rejections of a malformed body
run before the service and count nowhere. A call counts once, as `ok`,
`invalid` (`InputTooLong`, `InvalidInput`, `InvalidAudioInput`,
`InvalidVideoInput`), `error` (`Failed`, a service that is not ready, or a
runner that panics), `cancelled` or `device_lost`. The service decides
whether a result is usable before it ends the call, so the status matches
the HTTP answer: after the runner reports `Ok` it still returns `Cancelled`
when the caller's cancellation check is true, and `Failed` when the batch
does not hold one non-empty finite embedding and one token count per input
or a requested `dimensions` prefix has no usable norm.

| Family | Type | Meaning |
|---|---|---|
| `gufo_embedding_requests_total{status}` | counter | Requests by outcome (`ok`, `error`, `invalid`, `cancelled`, `device_lost`) |
| `gufo_embedding_inputs_total{modality}` | counter | Input parts received before the runner runs, by `text`, `image`, `audio` or `video`; parts of a request that is then rejected still count |
| `gufo_embedding_input_tokens_total` | counter | Tokens embedded by successful requests, after truncation |
| `gufo_embedding_request_seconds` | histogram | Time from admission to the end of a request, in buckets from 5 ms to 30 s |
| `gufo_embedding_queue_seconds` | histogram | The model's reported queue wait (`EmbeddingBatch::queue_ms`): time the request spent blocked behind other requests inside the model, summed over every wait, in buckets from 1 ms to 1,200 s. EmbeddingGemma 2 counts each batch a split request waits for; time spent in a batch shared with other requests is not a wait. Observed for every outcome the model reports it on, and never for a model that does not, so the count shows how many requests reported. Unlike `gufo_request_queue_seconds`, it can include waits after work has started |
| `gufo_embedding_requests_in_flight` | gauge | Requests admitted and not yet finished |
| `gufo_device_lost_total` | counter | Confirmed GPU context losses, counted when the service first reports a lost device |

The ASR service owns its registry the same way and records in its
`transcribe` and where it creates live transcriptions, so the HTTP and
WebSocket paths count alike. A `transcribe` call counts once: `ok`,
`cancelled` when it fails and the caller's cancellation check is true
afterwards, `invalid` when it fails on undecodable audio or a request field
the model rejects, or `error`
otherwise, including a service that is not ready and a runner that panics.
The readiness gate (503) and the handlers' 400 rejections of a malformed
request run before the service and count nowhere. The ASR path does not
detect a lost device, so an ASR server exports no `gufo_device_lost_total`.

| Family | Type | Meaning |
|---|---|---|
| `gufo_asr_requests_total{status}` | counter | `transcribe` calls by `ok`, `error`, `cancelled` or `invalid` |
| `gufo_asr_audio_seconds_total{kind}` | counter | Seconds of audio transcribed: `batch` adds the audio of each successful call, `live` the samples of each push of a live transcription that succeeds |
| `gufo_asr_request_seconds` | histogram | Wall time from admission to the end of a call, queueing included, in buckets from 50 ms to 120 s |
| `gufo_asr_queue_seconds` | histogram | The model's reported queue wait (`timings.queue_ms`): time the call spent blocked behind other requests inside the model, summed over every wait, in buckets from 1 ms to 1,200 s. Qwen3-ASR counts its frontend admission and every per-chunk device turn, so the value includes waits between a request's own chunks. Observed for every outcome the model reports it on, and never for a model that does not (Nemotron ASR), so the count shows how many calls reported |
| `gufo_asr_real_time_factor` | histogram | Processing seconds per audio second of successful calls (the runner's `total_ms` less its `queue_ms` when `total_ms` is nonzero, or wall time otherwise; a model that reports no `queue_ms` counts its waits as processing), in buckets from 0.01 to 2 |
| `gufo_asr_requests_in_flight` | gauge | Calls admitted and not yet finished |
| `gufo_asr_live_sessions`, `gufo_asr_voice_sessions` | gauge | Open realtime sessions; voice conversations are not served here, so the voice gauge stays 0 |
| `gufo_asr_sessions_total{kind}` | counter | Realtime sessions opened, by `live` or `voice` |

The rerank service owns its registry the same way. The readiness and
device-lost gates (503) and the handler's 400 rejections of a malformed body
run before the service and count nowhere. A call counts once, as `ok`,
`invalid` (`InputTooLong`, `InvalidInput`, `UnsupportedInput`), `error`
(`Failed`, or a service that is not ready), `cancelled` or `device_lost`;
after the model reports `Ok` the call still returns `Cancelled` when the
caller's cancellation check is true, and `Failed` when the scores do not hold
one finite score and one token count per document.

| Family | Type | Meaning |
|---|---|---|
| `gufo_rerank_requests_total{status}` | counter | Requests by outcome (`ok`, `error`, `invalid`, `cancelled`, `device_lost`) |
| `gufo_rerank_documents_total` | counter | Documents received by the service, including those of a request it then rejects |
| `gufo_rerank_input_tokens_total` | counter | Tokens evaluated by successful requests, after truncation |
| `gufo_rerank_request_seconds` | histogram | Time from admission to the end of a request, in buckets from 5 ms to 30 s |
| `gufo_rerank_requests_in_flight` | gauge | Requests admitted and not yet finished |
| `gufo_device_lost_total` | counter | Confirmed GPU context losses, counted when the service first reports a lost device |

### Shared session state

With Qwen3.8 Flash-Next, Qwen3.8 27B and DeepSeek V4 Flash, sessions map their
K/V (or compressed rows) as rows are written. When the configured `--sessions`
do not all fit at full context, but the fixed state of every session does,
with room for one session's demand-mapped state at full context, the sessions
share the memory of those that fit less every session's fixed state, at least
one full context (`event=sessions_share_state` at load, with
`full_context_sessions` and `shared_state_bytes`); otherwise the load is
refused as before. Every other budget (the RAM cache, snapshots, scratch) then
sees what it would see with only the sessions that fit, or, when those leave
less than one full context beside every session's fixed state, the memory
left after the fixed state and one full context (Gufo #2114). For example,
`--sessions 2` loads where one session fits at full context, sharing one full
context, when the memory holds both sessions' fixed state beside it.

A request reserves its prompt plus up to 8,192 generated tokens before it
takes a session. A request that continues an idle session's live frontier
(with `cache_prompt`) reserves only what it adds to the state that frontier
already holds, and that session stays its own until the request takes it, so
a conversation over half the shared state continues without waiting (Gufo
#1716). When the shared state is short, the scheduler first unmaps pages
mapped past each session's need, then drops idle sessions' live frontiers,
cheapest to lose first and never the one the request continues; a frontier
that a disk write still reads goes last and stays for up to 30 s from its
capture (`event=state_reclaimed`). A request that still does not
fit waits in arrival order (`event=state_wait`, `event=state_wait_end`). A
decoding request claims 8,192 more tokens when fewer than 1,024 of its claim
remain, and pauses when it cannot (`event=state_paused`,
`event=state_resumed`); when every running request is paused, the most
recently admitted stops with 503 `memory_pressure`. A request's token limit
ends where the shared state ends, as at the context, and `/props` reports the
longest prompt as `max_prompt_tokens`; a longer prompt is refused with 507
`insufficient_memory_permanent`.

`GET /slots` (alias `/v1/slots`) lists one llama-server slot per `--sessions`
entry. A session is processing from admission, including cache preparation,
until the request ends, so the processing slots match
`llamacpp:requests_processing`; queued requests do not appear.
`id_task` is the request id, or -1 when idle. `n_prompt_tokens` is the whole
prompt, `n_prompt_tokens_cache` the tokens restored from cache, and
`n_prompt_tokens_processed` the uncached tokens prefilled so far, as in
`timings.prompt_n`. `next_token[0].n_decoded` counts generated tokens and
`n_remain` the remaining token budget. `prompt_ms` and `predicted_ms` are the
request's timed prefill and decode work so far, as its session's `/metrics`
counters have recorded it. `draft_rounds`, `draft_proposed` and
`draft_accepted` are the request's speculative verification rounds and
proposed and accepted draft tokens so far, updated after each decode step;
when the request ends they equal the `draft_rounds`, `draft_proposed` and
`draft_accepted` of its log line, and `timings.draft_rounds`, `draft_n` and
`draft_n_accepted`. They are Gufo fields (#2203); llama-server's `/slots` has
none. A long request whose acceptance stays far above the model's usual rate
is often repeating itself. Idle slots report zero counts and times and
`n_remain` -1. `task_id` and `state` (0 idle, 1 processing) remain for older
clients; `prompt` is always empty.
Slots and metrics are separate snapshots; requests can advance between polls.

`GET /props` reports what a text server runs, in llama-server's shape, so
llama-server tooling can record which model, build and settings answered it.
`?model=` is accepted and not required. `model_alias` is the served model
name, `model_path` is `--model`, `build_info`
the version and revision `gufo --version` prints, `total_slots` the
`--sessions` count, `default_generation_settings.n_ctx` the per-session context
and `default_generation_settings.params` the sampling a request without
sampling fields gets, with `n_predict` and `max_tokens` -1 when no default
limit is set. `modalities.vision` is true only when a vision encoder
loaded. While sessions share their state, `max_prompt_tokens` is the longest
prompt it holds ([shared session state](#shared-session-state)). Fields the
server cannot report are omitted rather than sent as zero.

`POST /apply-template` takes a Chat Completions body and returns
`{"prompt": "..."}`, the text the model's compiled chat template renders it
to, as llama-server's route does, so tooling can inspect, count or fingerprint
what a request becomes. `model` is optional. The server's `--think` and
`--reasoning-effort` defaults apply as in Chat, so a body that sets neither
shows what such requests run at; tool and response-format constraints add the
same text they add before generation. Nothing is tokenized, prefilled or
cached. An image renders as its single placeholder, not its expanded visual
tokens. `stream` is ignored, as in llama-server; template errors return 400
as in Chat, and backends that cannot render a template as text return 501.

Streaming terminal chunks always include llama.cpp-compatible `timings`, even
without `stream_options.include_usage`. `prompt_n` counts newly processed
tokens; `cache_n` counts reused tokens. llama-swap uses these fields on every
turn. Server-specific details stay in `usage.gufo`.

Not available: retained-cache KV metrics, an administrative reload or drain
interface, and in-process recovery after a device reset or suspend/resume.

## Troubleshooting logs

Server lifecycle and request logs go to stderr. Each request gets an
`X-Request-ID` response header matching its `request=rN` log entries. Inference
requests log receipt and completion; streaming completion is logged after the
stream ends. Successful health/metrics polls and video status polls
(`GET /v1/videos/{id}`) are quiet at the default level.

Set verbosity with `--log-level <error|warn|info|debug>` (default `info`);
`-v`/`--verbose` is shorthand for `--log-level=debug` and cannot combine with
the canonical spelling — passing both is a usage error rather than a precedence
to guess at. Each tier is a threshold, not only an addition:
`--log-level error` shows ERROR lines alone, so a 5xx response or stream
failure still logs while a 4xx refusal, which logs at WARN (a 429 admission
refusal included), is filtered out.

The threshold also covers the lifecycle lines. `event=listening` (the bound
address, auth mode and connection limits) and `event=shutdown_requested` (the
signal that asked for a stop) are INFO-tier, so `--log-level=warn` and
`--log-level=error` start and stop with no output at all. Keep the default
`info` for systemd units and CI that read the startup banner, or confirm boot
with `GET /health` or `GET /ready`.

The `debug` tier adds:

- the resolved server options as `event=options` before the model opens, with
  `api_key=set` rather than the key. This line and the `event=listening` banner
  are separate on purpose: the banner only appears once the model has loaded and
  the listener is accepting, so a load that fails or hangs leaves
  `event=options` as the sole record of what was asked for;
- completion logs for the polls that are quiet by default, and `event=received`
  for GET requests;
- scheduler decisions: `event=admitted` with the pending queue depth and the
  per-client depth the request joined, `event=admission_refused` naming the limit
  that rejected it and the client, and `event=backpressure` once per stream
  naming which output budget refused a token (`request_buffer` or
  `total_buffer`) with the byte counts;
- `event=frontier_aligned` when a re-tokenized prompt takes an idle live
  frontier's tokens for a previous answer, with the frontier's and the
  prompt's token counts.

Loader phases stay at INFO. The DeepSeek V4 Flash runtime writes its
informational startup lines (the ROCm model-cache and managed-KV lines, DSpark
attachment, the shared batch workspace, the measured session state
`event=session_state` and the `event=state_unclaimed` fallback) to stderr
directly, so
`--log-level=warn`/`error` does not suppress them.

Prompt text, message bodies and API keys stay unlogged at every level, and debug
lines use the same escaping and redaction as the rest of the log. Client
identity is the exception: scheduler admission lines name a client by its
address ([Lifecycle and limits](#lifecycle-and-limits)), so a public `--host` or
a local reverse proxy that sets `X-Forwarded-For` writes client IP addresses
into the debug tier.

Pass `--log-progress` to `gufo serve llm` to log each prefill chunk, each
50-token decode boundary, and the final decode remainder. Each line includes the
request ID, completed and total tokens, percentage, current speed and average
speed. Speculative requests also include accepted and proposed drafts. Progress
lines are INFO-tier: `--log-level=warn` or `--log-level=error` would discard
them, so the server rejects that combination at startup instead of ignoring the
flag.

Text completion logs include stop/length/cancellation, queue and first-token
latency, prefill/decode speed, execution width, memory/disk cache hits and reused
tokens, plus accepted/proposed drafts and acceptance percentage. These metrics
are logged even when a streaming client does not request a usage chunk.
Errors include a stable error code; disconnects and stream failures are marked.
On a cache miss, `cache_miss_reason` distinguishes a missing checkpoint, changed
token prefix, changed image input, and explicit cache bypass. Common-prefix and
nearest-checkpoint token counts report token agreement even when image
identity differs; matching image-placeholder tokens do not imply matching
pixels. Prompt text is not logged. Adding tools or editing system/developer
instructions near the beginning invalidates the later state: keep those inputs
stable during an agent conversation. A disconnected SSE stream may never
deliver its terminal usage chunk; proxy counters can then show zero despite
generated tokens.
The server's cancellation log retains the actual token counts.

Cache decisions are INFO lines starting with `schema=component-cache-v1`
([observing the cache](KV-CACHE.md#observing-it)); a disk directory over its
budget, a failed disk reclamation, a trimmed or limited RAM cache and the
ignored staging option produce warnings. The RAM cache budget is a cap:
backing is committed as captures and prefills need it.

Loading logs report elapsed time, model, context and session capacity,
speculative mode and memory. `rss_mib` is process resident memory;
`host_available_mib` is available system memory. At load completion,
`gpu_device_used_mib` is device-wide HIP usage. These overlap on unified memory
and must not be added together. A failed load adds `gpu_device_free_mib` and
`gpu_device_total_mib`, read after the partial upload is freed, and
`gtt_used_mib` and `gtt_total_mib`. The free value counts GPU memory held by
other processes, which `host_available_mib` can miss: a small free value with
plenty of host memory available means another GPU process holds the memory.
Where sessions map their state as rows are
written, the line also reports `state_reserved_mib` (promised to sessions at
full context), `state_mapped_mib`, `state_pooled_mib` (pages made ahead) and
`state_outstanding_mib` (promised but not committed, which budgets leave
out).
With disk caching enabled, loading hashes the full model files with SHA-256.
Digests are cached against the open file's identity, size and
modification/change timestamps; unchanged artifacts avoid another scan.
Startup qualification measures process launch through first prefill and first
token, including work deferred until the first request.

Audio summaries include model, duration and generation/transcription timings.
Video jobs log `event=queued`, `event=started` (preset, size, frames, steps,
seed and memory), `event=progress` for each phase at most every tenth of it
and `event=finished` (state, elapsed time, error code), each with `job=<id>`;
a failed generation adds `event=backend_failed` with its reason. The video
server's startup checks the model files; the weights load in the worker for
each job. The prompt is not logged.
Control characters are escaped in log lines.

