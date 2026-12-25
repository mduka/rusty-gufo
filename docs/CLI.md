# Command-Line Interface

The `gufo` executable provides terminal interfaces for:

- Interactive conversations.
- One-shot prompt testing.
- Piped and scripted generation.
- Benchmarking a model and evaluating a running OpenAI-compatible server.
- Checking the system the engine runs on.
- Downloading and checking model weights.

Terminal generation and HTTP serving share model runtimes, tokenizers, and
sampling. The HTTP scheduler also manages concurrent requests and persistent
prompt caching.

## Options by purpose

The options below are grouped by what they do. Each is a long option of the
commands it applies to (`gufo serve llm`, `prompt`, `chat`, `bench`);
`gufo <command> --help` lists exactly which command takes which, with its
default.

The supported model types are LLM, image, video, audio (TTS, ASR),
embeddings and reranking.
`gufo serve embedding` provides [EmbeddingGemma 2 embeddings](SERVER.md#embeddings)
of text, images, video and audio.
`gufo serve rerank` provides [Qwen3-Reranker-0.6B relevance scores](SERVER.md#reranking).
`gufo serve image` provides [Qwen-Image-2.1 generation and editing](models/qwen-image-2.1/README.md).
`gufo serve video` and `gufo video` provide [MiniMax H3 video generation](models/minimax-h3/README.md).

### LLM or text

**Model identity**

- `--served-model-name` — the name the server reports to clients (for example in
  `/v1/models`). In practice: what your client's "model" field should say.
  Purely cosmetic, it does not change which weights are loaded. Repeat it, in
  every modality, to accept further names: the first is primary, the others
  are aliases (each name once).

**Size and memory**

- `--context` — maximum context capacity; memory use depends on the model and
  the number of resident sessions.
- `--enable-yarn` — Qwen3.8-Flash-Next only: allow a `--context` above the native
  262144 tokens through YaRN. A session keeps the native rotation while it
  holds at most 262144 tokens, then takes the smallest whole factor covering
  its positions, up to `--context` / 262144. Required above 262144 and
  rejected at or below it.
- `--prefill-chunk` — deprecated and ignored with a warning; it will be
  removed. Every model declares how its prompt passes run beside decoding
  requests: a model that splits its passes by layers runs a decode round
  between layer groups, the others take passes of 512 tokens
  ([server](SERVER.md)).
- `--max-tokens` — maximum number of tokens a request may generate. In practice:
  stops a model that rambles forever.

**Sampling (how the next token is picked)**

- `--temperature` — randomness of the choice. Low (for example
  0.2) gives predictable, repetitive answers; high (1.0+) gives varied,
  creative ones. Greedy decoding is the low extreme. Unset sampling options
  follow the model's recommended preset for the thinking mode (Qwen3.8:
  1.0 / top-p 0.95 / top-k 20 with thinking, 0.7 / 0.8 / 20 with presence
  penalty 1.5 without); `bench` stays greedy, and so do `prompt` and `chat`
  on Inkling 2 Mini and NemoChonk Nano, whose temperature 1 applies to
  `serve` alone, as in Gufo
  ([sampling](models/inkling-2-mini/README.md#sampling-and-thinking)).
- `--top-p` — only consider the smallest set of tokens whose probabilities add
  up to P (nucleus sampling). In practice: a "keep only plausible tokens"
  filter; lower means safer output.
- `--top-k` — only consider the K most likely tokens. The same idea as `--top-p` but
  with a fixed count instead of a probability mass.
- `--min-p` — discard tokens whose probability is below a fraction of the best
  token's probability. A modern alternative to `--top-p`/`--top-k` that stays
  consistent across models.
- `--min-keep` — always keep at least N candidates after those filters. In
  practice: prevents the filters from ever leaving just one choice, so the
  sampler keeps working as intended.
- `--seed` — fixed random seed. Same seed plus same prompt gives the same output,
  which makes runs reproducible.
- `--repeat-penalty` — makes tokens that already appeared less likely. In
  practice: the anti-loop knob, stops "the the the the".
- `--repeat-last-n` — how far back the repeat penalty looks. Larger windows catch
  loops that build up over long outputs.
- `--frequency-penalty` — a penalty that grows the more often a token has already
  been used. Reduces word-for-word repetition.
- `--presence-penalty` — a flat penalty for any token used at least once. Pushes
  the model toward new words and topics even if it used each only once.

**Reasoning models**

- `--think` (`"on"` / `"off"` / `"auto"`) — whether the model produces its
  visible thinking before answering. In practice: off for quick chats, on
  for hard problems. Auto uses the model default: enabled for Qwen3.8 and
  DeepSeek V4 Flash.
- `--reasoning-effort` (`"auto"`, `"minimal"`, `"low"`, `"medium"`, `"high"`,
  `"xhigh"`, `"max"`) — model instructions controlling reasoning depth,
  not a token limit. Auto selects Qwen `xhigh` or DeepSeek `high`; more effort
  can increase response time and generated tokens.
- `--preserve-thinking` (`"on"` / `"off"` / `"auto"`) — whether earlier turns'
  thinking is kept in the conversation history. In practice: keeping it can
  help follow-up questions that build on the previous reasoning, at the cost
  of eating context.

**Prompt cache**

- `--cache-ram-bytes` — the RAM budget for retained conversation checkpoints;
  0 (the default) sizes it automatically, `off` keeps none. In practice: more
  RAM keeps more conversations ready to continue without prefilling them
  again ([limits](KV-CACHE.md#limits)).
- `--cache-ram-reserve-bytes` — RAM the cache leaves to the OS and other
  processes (default 4 GiB). In practice: when given, the automatic budget
  takes all free RAM above it instead of half (without the 32 GiB cap), and
  the cache gives memory back when other processes push free RAM below it.
- `--cache-ram-warm-bytes` — cache memory committed before the server is
  ready and kept when idle (by default the model's: 2 GiB for dense Qwen
  such as the 27B and for DeepSeek V4 Flash, 512 MiB for the others). In practice: the first
  requests, and requests after a pause, do not wait for the cache to grow; 0
  returns that memory to the system while the server is idle, and 2147483648
  matches Gufo's fixed 2 GiB.
- `--cache-disk` — enable an on-disk cache of computed prompt state, reused
  across requests and restarts. In practice: repeated or shared prompts get
  much faster; costs disk space. One server owns a directory at a time.
- `--cache-disk-bytes` — the maximum size of that cache on disk.
- `--cache-disk-max-age` — remove disk checkpoints that haven't been stored
  or restored for that long, at startup and while the server is idle: a whole
  number followed by `s`, `m`, `h` or `d`, such as `24h`. By default
  checkpoints stay until the space is needed. Checkpoints in RAM don't
  expire.
- `--cache-disk-staging-bytes` — ignored, with a warning: disk writes and
  restores stream every checkpoint through an internal 8 MiB buffer. Kept so
  existing command lines still start.

**Speculative decoding**

A draft model proposes tokens for the target model to verify. Greedy decoding
must reproduce the target's tokens; sampled decoding must preserve the target's
distribution, but need not match an autoregressive run's sequence for the same
seed. Speed depends on acceptance and verification cost.

- `--speculative` — `dflash2` for Qwen3.8 27B, Qwen3.8 Flash-Next, Qwen4
  35B-A3B, Inkling 2 Mini and for Nemotron 3.5 Bolt with its LiLiCorr drafter,
  `dspark` for DeepSeek V4 Flash, `mtp` for Flash-Next (DFlash2 is faster),
  Qwen4 35B-A3B, Gemma 4 and NemoChonk Nano, or
  `off`. Every mode works in `prompt`, `chat`, `bench` and
  HTTP serving. A Loom package drafts with its own drafter, so it needs no
  draft model option, and refuses `--speculative` without one.
- `--dflash-model` — path to the DFlash2 companion draft.
- `--dspark-model` — path to the DSpark support GGUF.
- Without `--speculative`, `--dspark-model` selects `dspark`, else
  `--dflash-model` selects `dflash2` (Gufo #1527); `--speculative off` or
  `none` decodes without drafts, also on a Loom package with a drafter of
  its own.
- `--mtp-model` — path to the MTP draft model (Flash-Next: the
  `mtp-...-shared-*.gguf` file). Omit it when the `--model` GGUF carries its
  own MTP block, as Qwen4 35B-A3B and Qwen3.6 35B-A3B do: the model then
  drafts from itself (Gufo #1853).
- `--draft-tokens`, `--min-draft-tokens`, `--draft-policy` — deprecated and
  ignored with a warning, as in Gufo: each model sets its own draft settings.
  Qwen3.8 27B, Flash-Next and Qwen4 35B-A3B draft adaptive DFlash2 blocks of
  up to 7 tokens, Flash-Next MTP
  and DeepSeek DSpark up to 7, Gemma 4 MTP up to 15 under its calibrated
  policy, Nemotron 3.5 Bolt fixed DFlash2 blocks of up to 7, and NemoChonk
  Nano up to 3 tokens from its MTP layer or 7 copied from the context.

**Text adapters**

`--lora PATH` (scale 1), `--lora-scaled PATH:SCALE`, `--steering-ablation
PATH:SCALE` and `--steering-addition PATH:SCALE` register GGUF LoRA adapters
and llama.cpp control vectors on `serve llm`, `prompt`, `chat` and `bench`
(Gufo #1536, #1978). Each takes CSV rows; IDs start at zero in argument order
across all four flags, and requests select a file by ID in their `lora` list
([server guide](SERVER.md#text-adapters)). A field ends at its last colon;
quote fields that contain commas. `--lora-init-without-apply` registers every
file at a zero default scale; alone it registers nothing. Each factor pair
may have rank 1 to 512.

Dense Qwen (Qwen3.8 27B and the dense Qwen3.5 models) applies them
([text adapters](models/qwen3.8-27b/README.md#text-adapters)); Inkling 2 Mini
accepts token embedding, attention output and routed expert down factors
and control vectors
([text adapters](models/inkling-2-mini/README.md#text-adapters), Gufo #1537,
#1978), and Qwen3.8-Flash-Next and Qwen4-35B-A3B apply them too
([Flash-Next](models/qwen3.8-flash-next/README.md#text-adapters),
[Qwen4](models/qwen4-35b-a3b/README.md#text-adapters)). For any other
model a command line with an adapter file fails to load with
`PATH: runner does not support text LoRA` (or `steering vectors`, for a
control vector named first), exit status 1, before its weights load; Gufo
loads the model first. `prompt`, `chat` and `bench` with adapters run the
server's backend in-process with one session, at `--context` (0: the model's
native context) for `prompt` and `chat` and the native context for `bench`;
requests take the default scales. That benchmark runs single-axis workloads
too, shows a rate without a timed interval as `n/a`, and fails when a run
takes other token counts than requested.

**Server limits (protecting the machine from clients)**

- `--max-pending` — maximum requests waiting in the queue for a session. Over
  the limit, clients are refused (`429`) rather than exhausting memory. `0`
  turns the queue off: when every session is busy, a request gets `429` at
  once, so a router can fail over.
- `--max-pending-per-client` — the same cap but per client IP. It defaults to
  `--max-pending` and is at most that; set it lower so one client cannot hog
  the whole queue. `0` lets a client run only on a free session. Behind a
  reverse proxy on the same host, the client is the address the proxy appends
  to `X-Forwarded-For`; a local forwarder that passes the header through
  unchanged, such as `ssh -L` or socat, lets clients choose it.
- `--request-timeout-ms` — requests are killed after this many milliseconds. In
  practice: prevents stuck requests from holding GPU sessions forever.
- `--stall-timeout-ms` — the server exits as `device_lost` when generation makes
  no progress for this many milliseconds, so the service manager restarts
  it. Off unless set; at least 60000.
- `--max-output-bytes` — maximum response size per request.
- `--max-buffered-output-bytes` — maximum generated-but-not-yet-delivered output
  buffered for one request; protects against slow clients.
- `--max-buffered-output-total` — the same buffer budget across all requests.

### Audio (TTS and ASR)

Use `gufo serve tts --model DIR --context 4096` for synthesis or
`gufo serve asr --model DIR --context 1024` for transcription. Each process
loads one checkpoint; llama-swap can route both services under one API URL.

`--context` reserves the model's token capacity. ASR applies that capacity
per audio chunk, so long files do not require one enormous context. The
standalone `gufo transcribe` command also uses `--model` and `--context`;
`--prompt` supplies optional transcription hints. It recognizes Qwen3-ASR
and Nemotron 3.5 ASR directories. `transcribe --live` feeds the audio in
100 ms pieces to models with live transcription (Qwen3-ASR and Nemotron 3.5
ASR) and prints text as it is decoded; `--format json` reports the
transcript and the slowest piece's delay (`gufo.live-transcription.v1`).
The stream takes `--language`, `--prompt` and `--max-tokens` (per piece),
which Qwen3-ASR applies and Nemotron 3.5 ASR ignores, and Ctrl-C stops it.
`--diarization-model DIR`, of `gufo serve asr` and `gufo transcribe`, loads
[Nemotron 3 Diarization](models/nemotron-3-diarization/README.md) beside a
model that times words, Nemotron 3.5 ASR, and labels the transcript with
speakers (only in rusty-gufo). With `--live` the text comes segment by
segment instead, a line per turn, and the report lists the `segments`.
`--speaker-model DIR`, of `gufo serve asr`, loads
[ReDimNet2+](models/redimnet2-plus/README.md) or
[TitaNet Large](models/titanet-large/README.md) beside the diarization model
and tells [known speakers](SERVER.md#known-speakers) from strangers by their voice;
`/v1/audio/embeddings` returns its [voice prints](SERVER.md#voice-prints)
(only in rusty-gufo).
`--live-delay LEVEL`, of `gufo serve asr` and `gufo transcribe --live`, says
how long live transcription waits for more audio before it writes text:
`minimal`, `low`, `medium` (the default), `high` or `xhigh`, for Nemotron 3.5
ASR 0.08 to 1.12 s, the longer the more accurate
([levels](models/nemotron-3.5-asr/README.md#delay-of-live-transcription);
only in rusty-gufo). Qwen3-ASR has no such choice and refuses it.

**Voices**

- `--voice`, `--voice-text`, `--voice-lang` — named voice presets built from reference WAVs. Each entry is
  either a bare reference WAV (its transcript is read from a `.txt` sidecar
  file beside it) or the `--voice` / `--voice-text` / `--voice-lang` triple:
  the reference WAV, its transcript (inline text or a path to a file holding
  it), and an optional default language for that voice. In practice: clients
  pick a voice by name in the request, for example `{"voice":
"narrator_ita"}`, without shipping audio; the optional language means the
  caller does not need to repeat it. Voices require a TTS checkpoint.

```sh
gufo serve tts \
  --model models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/audio/clear-english-voice.txt \
  --voice narrator_ita=/audio/clear-italian-voice.wav \
  --voice-text narrator_ita="Questo racconto e' cresciuto..." \
  --voice-lang narrator_ita=italian
```

### Embeddings

Use `gufo serve embedding --model DIR` to serve the EmbeddingGemma 2 embedding model, `google/embeddinggemma-2`, at `POST /v1/embeddings`.  The model has 768 dimensions, an 8192-token context, and BF16 weights.  The process loads one checkpoint and refuses to start when `DIR` is not an EmbeddingGemma 2 checkpoint.

- `--model` (`-m`) is the EmbeddingGemma 2 model directory
- `--served-model-name` is the model ID that clients send and `/v1/models` reports, `embeddinggemma-2` by default; repeat it to accept aliases, the first being primary
- `--default-prompt-name` names a prompt from the checkpoint's `config_sentence_transformers.json` that prefixes text inputs of requests without `prompt_name`; image-only and audio-only inputs stay unprefixed; none by default

The command takes the shared server options but not `--sessions` or `--context`, because concurrent text requests share device batches on one encoder and the model fixes the context window.  The [server guide](SERVER.md#embeddings) lists the request fields, the limits, and the task prefixes the model expects.

```sh
gufo serve --port 8080 embedding --model ./models/embeddinggemma-2
```

### Reranking

Use `gufo serve rerank --model DIR` to serve [Qwen3-Reranker-0.6B](models/qwen3-reranker-0.6b/README.md), `Qwen/Qwen3-Reranker-0.6B`, at `POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking` and `/v2/rerank`.  It scores each document against the query.  The process loads one checkpoint and refuses to start when `DIR` is not a Qwen3-Reranker-0.6B checkpoint.

- `--model` (`-m`) is the Qwen3-Reranker model directory
- `--served-model-name` is the model ID that clients send and `/v1/models` reports, `qwen3-reranker-0.6b` by default; repeat it to accept aliases, the first being primary

The command takes the shared server options but not `--sessions` or `--context`: the model packs the documents of a request into its own device batches and fixes the pair length.  The [server guide](SERVER.md#reranking) lists the request fields and errors.

```sh
gufo serve --port 8080 rerank --model ./models/Qwen3-Reranker-0.6B
```

### Images

Use `gufo serve image --model DIR` for [Qwen-Image-2.1](models/qwen-image-2.1/README.md) or its eight-step Turbo checkpoint.

- `--model` (`-m`) is the Diffusers model directory
- `--served-model-name` is the model ID, `Qwen-Image-2.1` by default; repeat it to accept aliases, the first being primary
- `--lora NAME=PATH` registers a LoRA adapter for the transformer at startup (repeatable); requests select it by name ([LoRA adapters](models/qwen-image-2.1/README.md#lora-adapters)). Names are 1 to 64 of `A-Z a-z 0-9 . _ -`; an adapter that does not fit the checkpoint stops startup
- `--lora-default NAME:SCALE` applies a registered adapter to requests that omit `loras` (repeatable, in order)
- `--steps-default N` sets the denoising steps of requests that omit `steps` (2 to 100; the checkpoint's own by default, Turbo accepts only 8)

```sh
gufo serve image --model "$MODEL_DIR" --lora voxel=/models/loras/voxel.safetensors \
  --lora-default voxel:0.8
```

### Video

Use `gufo serve video --model DIR` to serve
[MiniMax H3](models/minimax-h3/README.md) at `POST /v1/videos`, with each
job's status, download and deletion under `/v1/videos/{id}`. At startup the
process checks `DIR` against the pinned source manifest and refuses to start
when its files do not match the pinned FL2VA checkpoint's (`Error enabling
MiniMax H3 video service: ...`, status 1); the weights load for each job, so
an idle server holds no model memory.

- `--model` (`-m`) is the MiniMax H3 directory, the one that holds `FL2VA/`,
  or the installed ID `minimax-h3`; without it the command prints its usage
  and exits with status 2
- `--root DIR` is where jobs keep their files, `video-jobs` in the working
  directory by default; it is created when missing, and finished videos in it
  survive a restart
- `--ttl SEC` is how long a finished job and its files are kept, 3600 seconds
  by default; it must be positive
- `--manifest PATH` checks the model against a copy of the pinned source
  manifest instead of the one built into `gufo`; another manifest is refused
- `--served-model-name` adds a model ID that clients may send; repeat it for
  more. Every such ID acts as `minimax-h3`, which the server always accepts
  with its preset names (`minimax-h3-exact`, `-fast`, `-aggressive`, `-dev`,
  `-fullres`)

The command takes the shared server options. The server runs one job at a time
and queues one more, whatever `--sessions` says, and further requests get 429.
Keyframes sent with a request count toward `--max-request-bytes`, 128 MiB by
default. The [server guide](SERVER.md#videos) lists the request fields, the
job states and the errors.

```sh
gufo serve --port 8080 video --model minimax-h3 --root video-jobs --ttl 3600
```

### Server options (all modalities)

These apply to every modality, before or after the subcommand:

- `--host` / `port` — where to listen (`-i` / `-p`). In practice: set
  `--host 0.0.0.0` if you serve from inside a container, or the published
  port will not answer. Use `--host ::` to listen on IPv6 and IPv4 together.
- `--sessions` (`-j`) — preallocated GPU request sessions. In practice: more
  sessions means more requests can compute at once, at the cost of memory
  per session. Each session reserves memory for a full context; with Qwen3.8
  Flash-Next, Qwen3.8 27B and DeepSeek V4 Flash on Linux, more sessions than
  fit at full context share the memory of those that do: a request runs when
  its prompt and the first 8,192 generated tokens fit, and waits otherwise
  ([server guide](SERVER.md#shared-session-state)). This option applies to
  LLM serving; image and speech servers use their own bounded queues. The
  embedding server packs waiting text requests into shared device batches and
  runs each request with images in its own batch; the rerank server runs one
  request on the device at a time. `--max-connections` bounds the waiting
  requests. The video server runs one job and queues one more.
- `--max-connections` — maximum HTTP connections serving a request. In
  practice: clients beyond the limit are refused (503) instead of piling up.
  A connection stops counting once its response is fully written, so a client
  that reads its reply and reconnects immediately is not refused while the
  server is still closing the old connection. Connections that are only
  closing can briefly add to the count of open sockets. Idle kept-alive
  connections do not count either; at the limit the one idle longest is
  closed to admit a new client. A health poll (`GET /`, `/health`,
  `/v1/health`, `/healthz`) is still answered at the limit, so a supervisor
  does not read a busy server as a dead one.
- `--max-request-bytes` — maximum request body size, 128 MiB by default. The
  images of a chat request may read 3/4 of it, at least 20 MiB.
- `--api-key` — if set, requests require `Authorization: Bearer <key>` or, as
  llama-server accepts from Anthropic clients, `X-Api-Key: <key>`; a browser
  WebSocket may send it as the `openai-insecure-api-key.<key>` subprotocol.
  `GET /`, `/health`, `/v1/health` and `/healthz` stay public, as in
  llama-server, and so does browser CORS preflight (`OPTIONS`).
- `--sse-ping-interval` (`--sse-ping-interval <N>`, default 15) — seconds an SSE
  stream may stay silent before a `: ping` comment, as in llama-server; `-1`
  disables pings. In practice: keeps proxies and clients such as undici from
  dropping a stream during a long prefill or queue wait.
- `--log-level` (`--log-level <error|warn|info|debug>`, default `info`) — how much
  the server logs. In practice: `debug` is the level that explains a stalled
  client, because it also shows health polls, admission refusals with the limit
  that rejected them, and cache candidate decisions. `verbose` (`-v`) is
  shorthand for `--log-level=debug`; passing both is a usage error. The tier is
  a threshold all the way down, and the `event=listening` startup confirmation
  is INFO-tier, so `warn` and `error` boot and stop silently. Prompt text,
  message bodies and the API key are never logged at any level. Debug admission
  lines do name the client by the peer IP address of its connection. See
  [server logs](SERVER.md#troubleshooting-logs).
- `--arbiter` (`--arbiter <HOST:PORT>`) — report to a `gufo arbiter` and follow
  its GPU grants. In practice: start the TTS and the LLM of a voice assistant
  with the same `--arbiter`, and text generation yields the GPU while streamed
  speech falls behind. Without it a server runs alone, as before. See
  [sharing the GPU](ARBITER.md).

## Commands

| Command | Purpose |
| --- | --- |
| `gufo serve` | The OpenAI-compatible server, one model per process: `llm`, `tts`, `asr`, `embedding`, `rerank`, `image` or `video` ([server](SERVER.md)) |
| `gufo arbiter` | Shares the GPU between servers started with `--arbiter` ([sharing the GPU](ARBITER.md)) |
| `gufo chat` | An interactive conversation in the terminal |
| `gufo prompt` | One request, then exit |
| `gufo bench` | Prompt-processing and generation throughput, in llama-bench's table |
| `gufo eval` | The pinned DS4 capability questions against a running OpenAI-compatible server |
| `gufo transcribe` | Speech recognition of a WAV, FLAC, MP3, Ogg, WebM or M4A file with Qwen3-ASR 1.7B or Nemotron 3.5 ASR, also live |
| `gufo video` | One [MiniMax H3](models/minimax-h3/README.md) video from a prompt, written as an MP4 or as frames ([video generation](#video-generation)) |
| `gufo diagnose` | System, driver, memory and GPU checks |
| `gufo model` | Downloads, lists, updates, verifies and removes [model weights](#model-files) |

`gufo prompt` and `gufo chat` take `-c`/`--context` for the models without a
driver of their own, Inkling 2 Mini, NemoChonk Nano and Loom packages: the
session's context in tokens, the model's native context with 0 (the
default). The other models size their context themselves and refuse a
non-zero value with status 2.
`--image` files go with the prompt, or in `chat` with the first user turn; a
raw prompt (`--raw`) takes no images.

Every command takes `--help`; `gufo --version` prints the version. Unknown
options and invalid combinations return an error instead of being ignored.
The command lines are Gufo's, parsed as Gufo 0.41.0 parses them: help goes to
standard output, and a usage error names the option and exits with status 2.
The help of a command can name Gufo features this build does not have (CPU
execution, the speech and decision commands, extension models); such
command lines are refused with an error and status 2
([relation to Gufo](development/PARITY.md#not-carried-over)).

### Server mode

`gufo serve` takes the server options (host, port, limits, API key, logging),
then the model type and its options:

```sh
gufo serve --port 8080 llm --model models/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf
gufo serve --port 8081 tts --model models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator=voices/narrator.wav --voice-text narrator=voices/narrator.txt
gufo serve --port 8082 embedding --model models/embeddinggemma-2
gufo serve --port 8083 rerank --model models/Qwen3-Reranker-0.6B
gufo serve --port 8084 video --model models/MiniMax-H3
```

`gufo serve --help` lists the server options and `gufo serve llm --help` (or
`tts`, `asr`, `embedding`, `rerank`, `image`, `video`) those of a model type. The model pages
under [docs/models](models/README.md) give each model's command.

### Video generation

`gufo video` generates one [MiniMax H3](models/minimax-h3/README.md) video in
its own process, without the server. The prompt is the words after the
options, joined with spaces:

```sh
gufo video --model minimax-h3 --preset exact --frames 124 --output fox.mp4 \
  "A red fox walking through snow"
```

The preset sets the canvas, the frame count, the denoising steps and whether
an MP4 is written ([presets](models/minimax-h3/README.md#presets)); the
options below override it.

- `--model` (`-m`) — the MiniMax H3 directory or the installed ID
  `minimax-h3`. Required, as is the prompt.
- `--output` (`-o`) — the MP4 to write. Required unless the preset (`dev`) or
  `--no-mux` writes none.
- `--preset` — `exact` (default), `exact-1344x768`, `fast`, `aggressive` or
  `dev`.
- `--first-frame`, `--last-frame` — PNG, JPEG or WebP keyframes the video
  starts or ends on; the first one sets the aspect ratio
  ([first and last frames](models/minimax-h3/README.md#first-and-last-frames)).
- `--seed` — the noise seed, 42 by default.
- `--width`, `--height` — the canvas the model generates at: multiples of 32,
  with at most the area of the released rule's largest canvas, 1856 × 576.
- `--output-width`, `--output-height` — the MP4's size, even; the frames
  are scaled to it.
- `--frames` — the frame count, 22 + 17n up to 345, at 24 frames per second.
- `--steps` — the denoising steps, 2 to 1000.
- `--blocks` — the transformer blocks that run, 3 to 50.
- `--reuse` — runs the transformer on every Nth step only, and on the first
  and last, extrapolating the velocity in between; 1 (off) to 32.
- `--attention-kernel` — `row-parallel` (default) or `scalar`, a diagnostic.
- `--frames-dir` — writes the decoded frames there as `frame-NNNN.ppm`.
  Required when no MP4 is written (`dev`, `--no-mux`).
- `--selected-frames` — decodes only these frames: `first`, `middle`, `last`
  or frame indices, comma-separated. Needs `--no-mux`.
- `--no-mux` — writes no MP4. Needs `--frames-dir`.
- `--no-audio` — skips the audio decoder. Needs `--no-mux`.
- `--latents-dir` — writes the final F32 video and audio latents there with a
  `manifest.json`.
- `--manifest` — checks the model against a copy of the pinned source
  manifest instead of the built-in one.
- `--parameters` — the parameters report, written before the generation:
  preset, canvas, frames, steps, seed and the prompt's SHA-256, never the
  prompt. By default `<output>.parameters.json`, or
  `<frames-dir>.parameters.json` when no MP4 is written.
- `--report` — the timing and memory report, written after the generation,
  with the canvas actually generated. By default `<output>.telemetry.json` or
  `<frames-dir>.telemetry.json`.
- `--profile` — prints each phase's progress to standard error
  (`h3: denoiser 12/49`), then the timing and memory report.

The command exits with status 0 when the outputs and reports are written; 2
on a usage error, such as an unknown option or value, a missing model or
prompt, an unknown preset, an option without the one it needs (`--no-mux`
without `--frames-dir`) or parameters the model cannot run; 1 when the
generation fails (model files that do not match the manifest, a prompt over
4,096 tokens, a keyframe outside 1:4 to 4:1, no `ffmpeg`) or a report cannot
be written; and 130 when Ctrl+C cancels the generation, which stops at its
next step. A failed or cancelled generation
leaves no MP4 behind. MP4 output needs `ffmpeg` and `ffprobe`
([files](models/minimax-h3/README.md#files)).

### Benchmarks

`gufo bench` loads a model and prints llama-bench's table of prompt
processing (`pp`) and generation (`tg`) throughput, greedy by default:

```sh
gufo bench --model models/qwen3.5/Qwen3.5-4B-Q4_K_M.gguf -p 512,2048 -n 128 -r 3
```

`-p`, `-n` and `-d` set prompt lengths, generated tokens and the context
depth prepared before the timed region; `-r` repeats each point. The
speculative options of `prompt` apply, so `--speculative` measures a draft
mode. `--concurrency` above 1 (simultaneous requests) applies to DeepSeek V4
Flash only; every other model refuses it with exit status 2 before loading,
so measure its concurrent requests with the
[serving benchmark](development/PERFORMANCE.md#canonical-serving-benchmark) (Gufo #2224). The
[performance](PERFORMANCE.md) page lists current results.

### Evaluation

`gufo eval` sends the pinned DS4 capability questions to a running
OpenAI-compatible server and grades the answers:

```sh
gufo eval --base-url http://127.0.0.1:8080/v1 --questions 75 --greedy \
  --output eval.json
```

The result file is sanitized: the API key, the server address and home
directory paths are redacted. The questions come from the build's source
tree (`tests/fixtures/eval/antirez-ds4.json`) while it exists, otherwise from
`share/gufo/eval/antirez-ds4.json` two levels above the `gufo` executable
(`<prefix>/bin/gufo`), also when an ELF loader starts it, else from
`/usr/local/share/gufo/eval/antirez-ds4.json`, where the container image
installs them (Gufo #2215).

When a request fails before an HTTP status arrives, the report sets that
question's `execution.status` to `transport_error` and `execution.error_code`
to one of: `request_timeout`, `invalid_request`, `resolve_failed`,
`connect_failed`, `proxy_unsupported`, `proxy_failed`, `tls_failed`,
`certificate_invalid`, `tls_roots_unavailable`, `transfer_failed`,
`response_incomplete`, `protocol_error`, `response_too_large` or
`internal_error`. Redirects are not followed.

`gufo eval` uses [proxies and certificates](#proxies-and-certificates) as
the other commands do.

### Diagnose

`gufo diagnose` checks that the system can run the engine: the GPU and its
driver, the ROCm runtime the binary loads, access to `/dev/kfd` and
`/dev/dri`, memory, the GTT limit against RAM less 4 GiB
([memory settings](../README.md#memory-settings)), and the toolchain the
build pinned. `--json` writes the result in a fixed schema, `--section`
selects a part, and `--benchmark bandwidth` or `allocation` measures memory
bandwidth or HIP allocation. The GPU check names the product line: Strix
Halo or Gorgon Halo, which share the `gfx1151` target, by the CPU model,
else by the GPU's name (Gufo #2226).

With a second AMD GPU in the machine, such as an eGPU dock or a discrete
card, `gufo diagnose` reports the Strix Halo card rather than the first one
it finds. HIP numbers its devices in ROCr topology order, so the APU is not
necessarily device 0, which inference opens: the GPU check prints
`hipDeviceIndex` and warns when it is not 0; run with
`ROCR_VISIBLE_DEVICES=<index>`.

### Model files

Each model of the [model index](models/README.md) pins its weights by Hugging
Face revision, file size and SHA-256, as Gufo and its extensions pin them.
`gufo model` downloads those weights and checks each file:

```sh
gufo model list                   # every model and what is installed
gufo model install qwen3-asr      # download it
gufo transcribe --model qwen3-asr --audio speech.wav
gufo model update                 # move to the files the models pin now
gufo model verify                 # check the installed files' SHA-256
gufo model remove qwen3-asr
gufo model clean                  # list what no installed model needs
```

Models resolved at install time are named by their Hugging Face repository:
every loom-fun package installs with `gufo model install loom-fun/<NAME>`,
at the revision built for the Loom runtime's SDK, with the repositories of
its parameter files at the revisions its card pins
([Loom packages](models/loom/README.md)); `--model loom-fun/<NAME>` then
names it, and `prompt`, `chat`, `bench` and `serve llm` also take a package
directory.

Pass an installed model's ID to `--model` of any command; a path still works
for weights you download yourself, and an ID that is known but not installed
is an error. `install` also fetches a model's default companions, such as an
image projector or a draft model, and prints their paths for options such as
`--dflash-model`; `--component ROLE` adds an optional one. `gufo model list
--json` reports each model's components, sizes and installed path. The
commands, their messages and the store are Gufo's; Gufo's `list --registry`
is not offered, since every model is built in.

Downloads run over 16 parallel connections (`--connections`), resume after an
interruption and reuse files already in the Hugging Face cache. Models live in
`$GUFO_MODELS_DIR`, else `$XDG_DATA_HOME/gufo/models`
(`~/.local/share/gufo/models`), in the layout Gufo uses, so both can share
one directory; models that share a file store it once, and `remove` deletes
the files no other model uses.

`gufo model clean` lists what in the model directory no installed model
needs: unused files, partial downloads and leftovers of interrupted installs.
It deletes nothing until you add `--delete`, and even then it leaves to you any
entry `gufo model` did not write, such as weights you copied there. Hidden
entries are neither listed nor deleted.

```sh
gufo model clean                               # list
gufo model clean --keep qwen3-asr              # also list every other installed model
gufo model clean --keep qwen3-asr --delete     # delete what that lists
```

`--keep ID` takes an installed model or one rusty-gufo offers; repeat it for
each model. An ID that is neither makes the command fail without deleting
anything.

> **Warning:** the model directory may be shared with Gufo's C++ build or
> another installation. `--delete` judges that directory by what this
> installation knows: with `--keep` it removes every installed model you did
> not name, those the other installation installed included, and it deletes
> partial downloads of models only the other installation offers, such as an
> interrupted install of a Gufo extension's model. List first, or give each
> installation its own model directory (`GUFO_MODELS_DIR`).

A Hugging Face token is optional. Set `HF_TOKEN`, or run `hf auth login`, for
gated models and higher rate limits; it is sent only to Hugging Face, never to
the download servers it redirects to. `HF_ENDPOINT` selects a mirror; see
[proxies and certificates](#proxies-and-certificates).

## Proxies and certificates

`gufo eval` and `gufo model` read proxies as curl does: `http_proxy` for
`http://` servers (`HTTP_PROXY` is ignored), `https_proxy` or `HTTPS_PROXY`
for `https://` servers, then `all_proxy` or `ALL_PROXY`, and skip hosts
listed in `no_proxy` or `NO_PROXY`. `http://` and SOCKS5 proxies work: `socks5://`
resolves names locally and `socks5h://` leaves that to the proxy. SOCKS4 and
HTTPS proxies fail with `proxy_unsupported`. The server fetches image URLs
without a proxy.

HTTPS servers are verified against `NIX_SSL_CERT_FILE` when it is set,
otherwise `SSL_CERT_FILE` or `SSL_CERT_DIR`, otherwise the system's
certificates.
