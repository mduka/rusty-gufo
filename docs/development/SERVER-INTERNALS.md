# Server internals

How `gufo serve` is built inside and the rules its code follows. How to run
and use the server is in the user guide, [server](../SERVER.md).

## Rules

Diagnostic telemetry is limited to status, token counts, timing, and
cancellation state. It must not contain prompt text, model paths, machine
identity, request IDs, or token IDs.

The adapter must not implement a second inference path. It converts messages
into the same prompt and sampling structures used by `/v1/responses`.

## Transport

The transport is Gufo's `gufo-http-server` (`src/protocol/http_server`):
hyper's HTTP/1.1 server on a two-thread tokio runtime, with each request's
handler on a blocking thread, and a separate inference scheduler. A
connection that is reading a request, waiting for its handler or still
writing a streamed body counts toward `--max-connections`, and so does an
open WebSocket session; past the limit a new client gets 503 `overloaded`,
unless its request line, read within 500 ms, is a health poll: up to eight
such connections at a time are answered outside the tracker by a callback that
composes the dispatched route's own answer (Gufo #1791).
The CLI keeps HTTP/1.1 connections open for sequential requests, bounded by
5 seconds of idle time from the end of a response and 100 requests; HTTP/1.0
requests and `Connection: close` close after the response, and embedded
callers keep close-per-response by default (`HttpServerOptions::keep_alive`).
A connection waiting for its next request does not count toward the limit: at
the limit the server closes the one idle longest to admit a new client, and
one holding part of a pipelined next request counts but is held to the idle
limit. A stream that ends without its final chunk, a HEAD of a streamed
response, an upgrade and a refused request close their connection. A request
body or a response write that makes no progress for 120 seconds fails the
connection, which cancels its handler. Sockets disable Nagle (`TCP_NODELAY`);
streamed bodies pass through a channel of four chunks of at most 64 KiB,
and SSE streams idle for the heartbeat interval get a `: ping` comment.
Streamed Chat Completions serialize their chunk envelope once per response. A
WebSocket session in which neither side sent anything for 120 seconds closes
with 1001; its reader sleeps until that deadline instead of polling (Gufo
wakes every 500 ms), as timed wakeups cost GPU clock. For the same reason the
100 ms poll of the lost-device probe runs on its own thread with a timed wait
rather than as a tokio interval, which would wake the runtime's workers on
every tick; an idle server wakes about 12 times a second. hyper
writes header names in title case (`X-Request-Id`), chunk sizes in upper-case
hex and a `Date` header. Request heads are parsed by hyper with httparse as
RFC 9112 defines them: a token method, single spaces in the request line, an
origin-form target without control bytes in UTF-8, HTTP/1.0 or HTTP/1.1, and
header fields without control bytes. A bare LF ends a line, and empty lines
before the request line are ignored. Chunked bodies are decoded by hyper and
held to the request size limit while they are read (413 past it). Other
heads, transfer codings other than `chunked`, `Content-Length` beside
`Transfer-Encoding`, and `Content-Length` values that are not decimal digits
or disagree get 400; more than 100 header fields, llama-server's limit too, get 431. Multipart
form bodies, which the ASR, image-edit and video APIs take, are parsed by
gufo-http as RFC 7578 defines them: a `boundary` of 1 to 70 RFC 2046
characters, the last one not a space; parameters as RFC 9110 writes them
(quoted strings with escapes, case-insensitive names, each at most once, at
most 16 per header field), tolerating spaces around `=` and parameters
without a value; exactly one `form-data` `Content-Disposition` with a `name`
per part; part header lines ending in CRLF, at most 16 KiB and 16 fields per
part; the first boundary at the start of the body, a delimiter only where
optional spaces and tabs and CRLF follow it (or `--` followed by padding and
CRLF or EOF for the close delimiter). An epilogue after the final CRLF is
ignored. Each API sets its field limit (ASR 12, video 16, image 32) and
whether names must be unique (ASR and video). Chat
Completions and Responses support Server-Sent Events; socket closure
propagates cancellation to the scheduler. JSON parsing rejects duplicate keys,
invalid numbers and nesting beyond 128 containers.

Python may be used for development tools and API conformance tests, but it must
not be required to serve requests.

## Checks of the sampling defaults

The [functional suite](../../tests/functional/README.md) with
`--suite sampling-defaults --sampling-preset qwen38` (or
`deepseek4`, or `provider` for a model with its own defaults, which the
suite reads from `/props`) compares omitted and explicit settings, including
C2 replay.

## Cancellation and continuation check

For a focused cancellation check, run
`python3 tests/functional/continuation.py --output /tmp/cache-check.json`
against a private server named `cache-test` on port 5815.
It checks interruption during reasoning and visible output, with and without
reasoning replay, and greedy/seeded sampling. Use
`--tools --discard-assistant` to exercise interrupted agent tool turns; add
`--prefix-repetitions 5500` for a roughly 50K-token prefix.
For persistence, enable `--cache-disk` before the check, restart the same server,
and add `--restore /tmp/cache-check.json`.
Use `--image /path/to/image.png` for Qwen image conversations.
Add `--append-image` to introduce the image after a cached text turn, and
`--reasoning-effort high` to check a specific thinking effort.
Each case continues for a third turn; repeat `--case NAME` to select only the
cases needed for a change.
The check requires exact snapshot and matched-history replay in memory. After a
restart, sampled output may vary when a disk restore re-prefills a gap; greedy
and zero-prefill restores still require equality. The report separates successful
validation (`status`) from observed assistant-message equality (`exact`) and its
requirement (`exact_required`). The SDK conversation suite checks cache bypass.

## Process and state ownership

HTTP workers submit requests through `TextGenerationBackend`. The text
scheduler owns request state and serializes model execution. Model runners own
weights, tokenization, prefill/decode, speculative verification and the
component-cache adapter that describes their state; the cache owns every
execution slot ([KV cache internals](KV-CACHE-INTERNALS.md)). HTTP handlers do
not implement model kernels.

## Scheduling

One thread runs every work unit; `sched::Policy`
([`src/serving/src/sched`](../../src/serving/src/sched/policy.rs), Gufo's
`src/sched`) decides which, from the runner's `TextSchedulingProfile`
(`TextModelRunner::scheduling_profile`, required; `Policy::new` refuses a
profile with a zero field, so the scheduler does not start). Due decoders go
before more prefill. Beside decoders a prompt keeps the profile's pass width
and splits each pass into layer groups, as many as the measured prefill rate
needs for groups of about 250 ms, at most the profile's maximum and one per
prompt unit (`PREFILL_UNIT_TOKENS`, 512); a prompt within one unit runs
unsplit until passes of at most 16 tokens have been timed with their depth
(`PrefillRate::observe_context`, the median line through the last 16), and
then splits into groups of about 250 ms of the time such a pass spends on a
context as deep (Gufo #1299). Prompts prefill shortest remaining first
(`Policy::next_prefill`, Gufo #1861): one that a unit finishes goes first, then
one that waited while others prefilled twice its remaining tokens
(`PREFILL_AGING`), then the shortest; ties go to the earlier arrival. Qwen3.8
27B, dense Qwen3.5, Qwen3.8 Flash-Next, DeepSeek V4 Flash, Nemotron 3.5 Bolt,
Inkling 2 Mini and NemoChonk Nano split their passes; Gemma 4 and Qwen3.6
35B-A3B declare one group of 512 tokens. A
lone prompt keeps the profile's pass width while a free session could admit
an arrival (`WorkQueues::admission_open`), so the arrival waits for one such
pass; with every session taken it runs whole. It stops after each unit while
another short prompt or a capture waits. A runner without `incremental_prefill` prefills every prompt
whole, in one unsplit pass. Under a GPU-share grant (`--arbiter`), a lone
prompt of a splitting runner pauses between its layer groups, and one of an
unsplit profile stops after each unit.

Between two groups the pass returns: `TextModelRunner::begin_prefill` and
`resume_prefill` give `TextPrefillProgress::Paused`, the runner holds the rest
of the pass in the request's state, and the pool
(`PoolRequest::prefill_layered`) calls the scheduler's decode round, which
steps every decoder once, in batches of at most the profile's width, and
admits or prefills nothing. Because the runner has returned, it holds no lock
or scratch borrow while others decode; whatever a stopped pass carries from
one layer to the next that a decode step could overwrite, it owns (the 27B:
the first 64 residual rows of its shared scratch). Every layer keeps the
arithmetic of an unsplit pass: `gufo_serve::layered_prefill` checks a
runner on real weights against lone runs, token and log probability.

In the pool's request logic (`src/serving/src/pool/component.rs`, Gufo
v0.34.0's) a runner with `in_pass_checkpoint` captures the
planned intermediate checkpoints and prompt targets a step covers inside its
passes instead of ending a pass at each (Gufo #963), up to
`max_in_pass_checkpoints` per step. The pool names them in
`TextPrefillPass::boundaries`; the runner returns
`TextPrefillProgress::Boundary(index)` while its state reads as that
boundary, the lease captures it and drains its transfers, and
`resume_prefill` goes on. Layer-group pauses and boundaries may follow each
other within one step. Every step also carries the prompt tokens up to the
next frontier (`lookahead`, so Flash-Next reads their n-gram rows during the
step that ends at a cache boundary) and the whole prompt's end
(`prompt_end`, #1069). A runner with `partial_prefill_retention` keeps a
cancelled prefill's frontier live, and a step it would otherwise cut short
runs to its end without the cancellation check; one with `prefill_rollback`
may instead return `TextPrefillProgress::Interrupted` after rolling a
cancelled step back to its start. The request log line reports the n-gram
rows a request gathered (`ngram_rows`, `TextModelRunner::ngram_rows`).

Under a GPU-share grant ([arbiter](../ARBITER.md)) the scheduler pauses after
every work unit; a prompt alone then still takes its full pass, split into
layer groups with a pause between them, so no output changes. Runners
whose profile has one layer group stop after each 512-token unit instead.

## Internal request model

Text endpoints use `ChatRequest` and `SamplingConfig` at the
[backend boundary](../../src/serving/src/backend.rs).
Chat messages retain roles, reasoning, tool calls and image content until the
model's tokenizer and template turn them into model input. The scheduler owns
request limits, cancellation, cache accounting and completion state.

## Image serving

`gufo serve image` has two API layers over one service, as Gufo's
`image_service`, `image_api` and `sdapi`. The
[image service](../../src/serving/src/image_service.rs) holds the request
type, the request decoding (`decode_image_request`), the host bounds every
API applies (`validate_image_request`), the capability checks
(`ImageService::validate`), the adapter registry, the generation gate and the
generation loop (`generate_images`: opaque compositing, PNG encoding, the
seed advancing by one per image and the `event=generated` log line with its
mode). `decode_image_request` reads the bodies of both layers with
[gufo-image-request](../../src/protocol/image_request/src/lib.rs), Gufo
0.39.0's decoder: `/v1/images/generations`, multipart `/v1/images/edits`
(uploads decoded as they arrive), and `/sdapi/v1/txt2img` and `img2img` in
stable-diffusion.cpp's dialect, each with its own checks and messages; the
service implements the decoder's host (model IDs, the codec, the adapters)
and applies its defaults. The [OpenAI layer](../../src/serving/src/image_api.rs)
and the [A1111 layer](../../src/serving/src/sdapi.rs) keep the methods,
content types, error shapes and responses, and never translate fields
between the two schemas. A transparent background frames the prompt after
the checks, as Gufo's Qwen-Image provider does. The HTTP server sends every
`/sdapi/v1/` path of an image server to the A1111 layer; a text server keeps
its 501 stubs.

The model is a loaded model of the image contract
([gufo-ext-image](../../src/ext/image/src/lib.rs), Gufo's `ImageRunner`),
which the CLI loads and hands over: its generation, adapter registry and
PNG/JPEG codec, with its log lines (the memory events of large requests)
going to the `image` log. The service serves the operator's model ID, else
the model's, accepts the names the model declares, and admits one
generation at a time unless the model admits requests itself.
`ImageCapabilities` has Gufo's `guidance` and `image_to_image` flags only
(every model here takes edits and transparent backgrounds); a model
without them makes the service refuse a non-empty negative prompt, a scale
above 1 and a strength below 1 with Gufo's 400 messages. Model failures are
an `ImageError`: `Failed` maps by its kind (invalid argument 400, else 500),
`Resource` is Gufo's `ImageResourceError` (the request does not fit into
the free device memory) and answers 503 `insufficient_gpu_memory` on the
OpenAI routes and `{"error": ...}` with 503 on the A1111 routes. The
model's lost-device report feeds the server's fatal failure check like the
embedding service's, so health and readiness answer 503 `device_lost` and
the shutdown hook runs once. The service counts the generations that wait
for or hold the model for `/sdapi/v1/progress`.

Formatting follows the C++ streams: the `event=generated` timings,
`strength=` and the A1111 `Steps:` text are `std::ostream` doubles (six
significant digits); `guidance_scale=`, `CFG scale:` and `Denoising
strength:` are `std::to_chars` shortest text, and scales listed as JSON
numbers are the double that shortest float text spells (0.8, not
0.800000011920929). `info` is a JSON string whose members keep Gufo's order.

## Video serving

`gufo serve video` runs a video job service and `/v1/videos` that behave
as Gufo v0.41.0's. The job service is Gufo's Rust crate
[gufo-video-jobs](../../src/serving/vision/video_jobs/src/lib.rs) (Gufo
#1598) with the server as its host
([video_jobs.rs](../../src/serving/src/video_jobs.rs), as Gufo's C++
service is), and the [API](../../src/serving/src/video_api.rs) is
rusty-gufo's port of Gufo's, over a loaded model of the video contract
([gufo-ext-video](../../src/ext/video/src/lib.rs)), which the CLI creates
(MiniMax H3) and hands over with the model's `resolve` as a hook. The host
resolves the model root against its source manifest before the service
starts; the service recovers the completed jobs of its storage root and
starts one worker thread (`video-jobs`, with an 8 MiB stack, since the
model generates on it); it admits one job beside the running one and
refuses more as a full queue. The host keeps the model, the clock, job IDs
and each job's prompt and parameters, which the service holds as an opaque
payload; a panic of the model in a call into the service fails that call
without changing anything and is then resumed, as Gufo rethrows a provider
hook's exception. The API decodes `POST /v1/videos` with
[gufo-video-request](../../src/protocol/video_request/src/lib.rs), Gufo's
Rust decoder: the server implements its host (model names and aliases,
durations through the model, keyframes from a `data:` URL through
`image_url`'s reader or from an upload, each at most 20 MiB and decoded
once as PNG, JPEG or WebP to check it), and applies the preset and
output-format checks after it, through the model.

A job is a directory of the storage root named by its ID. Admission writes
the keyframe anchors there first (`first_frame.img`, `last_frame.img`) with
their SHA-256, then `job.json` (schema `gufo.video-job.v2`, whose
`keyframes` member carries that provenance; recovery also reads v1); a job
that cannot stage its anchors is refused and its directory removed. The
queued payload keeps the prompt but no keyframe bytes. The worker writes
`parameters.json` (the model's report with the prompt's SHA-256 and, for a
job with keyframes, `job.json`'s `keyframes` member spliced in last; a job
whose report cannot be made fails with `storage_error` and does not run),
moves the prompt into the generation request, wipes the payload's copy, and
calls the model's `generate` with the job's cancellation flag as the check
and a progress callback that maps each phase to a range of `progress`
(inventory 1 to 3, prompt 3 to 10, denoiser 10 to 80, VisualVAE 80 to 90,
AudioVAE 90 to 97, media 97 to 99). A finished job keeps `output.mp4`, or for the `dev` preset
the selected PPM frame as `output.ppm`, and `telemetry.json`; content is
served only from a regular file inside the storage root. Every transition
is written to `job.json` atomically (a partial file and a rename). Deletion
sets the job's flag, which the model polls, and removes the directory at
once for a queued job, or after the generation returns for the running one;
expired jobs are swept on each request; a job deleted while its
parameters report fails leaves no directory behind. Log lines go to the
`video` log: `event=queued`, `started`, `progress` (per phase and tenth),
`backend_failed`, `telemetry_failed` (telemetry the model could not make,
which fails the job) and `finished`; `started`, `progress` and `finished`
carry the memory status.

## Focused checks

- `cargo test -p gufo-core --lib json`: number precision, Unicode escapes,
  malformed input and depth limits.
- `cargo test -p gufo-serve --test http_server --test http_logging`: transport
  framing, authentication, compatibility validation, sampling forwarding,
  request logs at the default and debug tiers, and streaming failures without
  loading a model.
- `cargo test -p gufo --test serve` and
  `python3 tests/cli/serve_test.py target/gpu-test/gufo`: executable help,
  argument wiring and rejected configurations, including that `--log-level`
  and `-v` change the emitted log rather than only parsing.
- `cargo test -p gufo-serve --test openai_chat`: chat parsing, streaming,
  images, tools and sampling controls.
- `cargo test -p gufo-serve --test image_api --test sdapi`: the OpenAI and
  A1111 image APIs with a recording runner and a fake codec (Gufo's
  `model_test.cpp` HTTP cases and `sdapi_test.cpp`), image-server routing and
  the lost-device report.
- `cargo test -p gufo-serve --test rerank_api --test rerank_http`: the rerank
  routes, service and metrics with fake models (Gufo's `rerank_api_test.cpp`
  and the `TestRerankService` cases of `http_server_test.cpp`).
- `cargo test -p gufo-serve --test video_api --test video_jobs --test
  video_request` and `cargo test -p gufo-video-jobs -p gufo-video-request
  -p gufo-ext-video`: the video API, job service and request decoder with a
  fake model (Gufo's `video_api_test.cpp`, `video_jobs_test.cpp` and
  `video_request_test.cpp`, the last against a frozen copy of the handler
  the decoder replaced), and the job service's own tests with a host fake.
- `cargo test -p gufo-serve --lib sched` and `--test scheduler`: the
  work-unit policy (Gufo's `policy_test.cpp`) and the scheduler with a fake
  runner, layer-split passes included.
- Per-model serving tests: greedy/sampled decoding, batching, cache reuse and
  cancellation. Use the affected model's benchmark README for commands and limits.

For session-boundary changes, also run a six-turn conversation: remember a fact,
force one token-limit stop, recall the fact, update it and recall the update.
Compare greedy AR/speculative token traces and repeat each sampled mode with the
same seed. Mix EOS and token-limit stops rather than testing only fixed-length
generation. This is a session/replay check, not a capability or distribution test.

2026-09-19: six-turn greedy AR/speculative traces matched for DS4/DSpark,
Flash-Next/MTP and Qwen27B Q4/Q8 with the Q4 DFlash2 draft. Speculative runs
repeated exactly at temperature 0.6, seed 7, with a 32-token turn limit.
Two simultaneous Qwen27B Q4/DFlash2 HTTP conversations also retained independent
facts through six turns, with streaming and memory-cache reuse.

DSpark's short boundary check is available without the complete serving suite:

```sh
# Set GUFO_DEEPSEEK_V4_FLASH_MODEL and GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL first.
cargo test --profile gpu-test -p gufo-deepseek-v4-flash --features gpu,models \
  --lib eos -- --ignored
```
