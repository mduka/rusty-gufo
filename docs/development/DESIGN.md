# Design

rusty-gufo's host code is Rust; its GPU kernels stay HIP. This page explains
why, how the workspace is laid out and built, and the safety model that
keeps the HIP boundary sound. How the code relates to Gufo, the C++ engine
whose kernels it uses, and how it is measured against Gufo's C++ build is in
[relation to Gufo](PARITY.md).

## Why Rust

This project is developed with coding agents, as Gufo is; the repository carries instructions
([AGENTS.md](../../AGENTS.md)) and skills for them. In C++, a lifetime, aliasing
or thread-safety mistake compiles and shows up later as memory corruption,
a wrong token or a hang under load. The Rust compiler rejects those mistakes
before anything runs, with the line at fault, which an agent can act on; a
corruption at runtime names nothing. rusty-gufo keeps the kernels of Gufo's
C++ engine and implements the host code anew:

| Stays HIP/C++ | Rust |
| --- | --- |
| `__global__` kernels | Engines, weight loading, sessions, KV and snapshot management |
| Launchers: grid and block choice, template dispatch, geometry checks | Server, scheduler, continuation cache, CLI, `eval` |
| Adapted llama.cpp MMQ sources | GGUF, sampling, tokenizers, quantization, diagnostics |
| | hipBLAS/hipBLASLt plan selection, HIP graphs, streams, allocation |

What it buys:

- **Hand-written `unsafe` lives in three crates.** It is confined to
  `gufo-hip` (the GPU), `gufo-ffmpeg` (the FFmpeg calls of video
  decoding and the pipe handoff to the `ffmpeg` program of MP4 output) and
  `gufo-loom-embed` (the calls into the Loom runtime), apart
  from the kernel build script's jobserver handoff and Gufo's libopus calls
  in `gufo-audio-decode`'s `opus.rs`; kernel
  crates allow `unsafe` only in their generated launcher module, every other
  crate forbids it, and `tools/ci/check-unsafe.py` enforces that.
- **Kernel launches are checked before they are enqueued.** Each launcher's
  contract (`launch.toml`) declares the extent of every buffer, the stream it
  must belong to and the bounds of every index buffer; a buffer one element
  short, from another stream or aliased as input and output is refused (the
  last at compile time).
- **Graph replays cannot touch freed or replaced memory.** A captured graph
  holds every allocation it uses, and every replay is validated against the
  launches that captured it.
- **One build system.** Cargo builds the one `gufo` binary, without CMake
  or Nix. Production dependencies are small and mostly pure Rust (PNG, JPEG
  and WebP decoding, Unicode normalization, rustls).

Kernels, launch geometry and arithmetic order are Gufo's, so outputs are
bit-identical to the C++ engine wherever the C++ path is deterministic, and
speed, load time and memory are checked against it
([performance against Gufo](PARITY.md#performance-against-gufo)). Built with
the same ROCm, every device function the Rust binary shares with Gufo's
C++ build has the same instructions and resources
(`tools/bench/kernel-isa.py`; llama.cpp's abort stubs aside, which print
their source path). The HIP sources differ from Gufo's only in host
code: the C++ launchers that Rust replaces are gone, adapters give the
launcher contract its flat signatures, and the two vendored quantized-GEMM
tiers take the caller's scratch (Flash-Next) and the engine's own stream
(DeepSeek), see
[implemented differently](PARITY.md#implemented-differently).

## Workspace

| Crate | Path | Role |
| --- | --- | --- |
| `gufo` | `src/cli` | The binary: every command and the model bindings of `serve` |
| `gufo-cli` | `src/cli/dispatch` | Gufo's command lines at Gufo's path, without its C ABI: every command line parsed with clap into a typed request and dispatched to the host the binary implements; rusty-gufo's own options and `gufo arbiter` in `src/rusty_gufo.rs` |
| `gufo-serve` | `src/serving` | HTTP server, APIs, scheduler, runner pool, the continuation cache's serving side, the TTS, ASR, embedding, rerank and image services and the video job service over `gufo-ext-tts`, `gufo-ext-asr`, `gufo-ext-embedding`, `gufo-ext-rerank`, `gufo-ext-image` and `gufo-ext-video` models; no HIP |
| `gufo-cache` | `src/runtime/cache` | Gufo's component cache: checkpoints, retention, prefix index, disk tier ([internals](KV-CACHE-INTERNALS.md)) |
| `gufo-mem` | `src/runtime/mem` | Gufo's demand-mapped state memory, without HIP: the state ledger and host floors, state declarations, session accounts under the promise cap, the remap barrier, regions and the page pool over a device backend (gufo-hip's `vmm`), pages shared with checkpoints (the park, restores by mapping, page copies behind the barrier), the RAM cache's lendable range and the pool's lending, the page split of pitched copies over regions, the scratch arena of wide passes, and the traits that backend implements |
| `gufo-core` | `src/core` | GGUF, tokenizers, sampling, grammars, the text runner interface |
| `gufo-audio-decode`, `gufo-base64`, `gufo-gguf`, `gufo-jpeg-decode`, `gufo-json`, `gufo-png`, `gufo-resample`, `gufo-safetensors`, `gufo-tokenizer-json`, `gufo-wav-decode` (`src/formats/<component>`); `gufo-chat-request`, `gufo-chat-response`, `gufo-embedding-request`, `gufo-http`, `gufo-http-client`, `gufo-http-server`, `gufo-image-request`, `gufo-speech-request`, `gufo-realtime-voice`, `gufo-speech-stream`, `gufo-video-request`, `gufo-websocket` (`src/protocol/<component>`); `gufo-generation-parse` (`src/serving/text/generation_parse`); `gufo-metrics` (`src/serving/metrics`); `gufo-video-jobs` (`src/serving/vision/video_jobs`); `gufo-sha1` (`src/platform/sha1`); `gufo-cache-manifest` (`src/runtime/cache/cache_manifest`); `gufo-json-schema` (`src/runtime/constraint/json_schema`) | Gufo's layout | Gufo's Rust components at Gufo's paths: their inner modules verbatim, a safe Rust interface instead of the C ABI |
| `gufo-eval` | `src/tooling/eval` | `gufo eval` against an OpenAI-compatible server |
| `gufo-ext-llm` | `src/ext/llm` | The extension API's LLM contract (prototype): an engine's forward pass over an inventoried state (append, window and private components, on the device or the host), its tokenizer, prompt format and image input, the logit head the host's sampler asks for, speculation rounds over lanes that draw with the host's sampler, and its text adapters (`EngineLora`) |
| `gufo-engine-runner` | `src/ext/engine_runner` | The host side of an LLM engine: the text runner over it (prefill steps with layer groups, lookahead and in-pass boundaries, image encoding, selection, batching, rounds in turn, shared rounds or shared passes) and the component-cache adapter derived from its inventory, with settled or gathered copies or append rows lent at fixed device addresses |
| `gufo-ext-tts` | `src/ext/tts` | The extension API's speech synthesis contract (prototype): a loaded model declares its model ID, sample rate, conditioning and voices and synthesizes one request per call; prepared reference voices for the models; no HIP |
| `gufo-ext-asr` | `src/ext/asr` | The extension API's speech recognition contract (prototype): a loaded model declares its model ID and whether it admits requests itself, transcribes one request per call and may transcribe live while audio arrives; no HIP |
| `gufo-ext-embedding` | `src/ext/embedding` | The extension API's embedding contract (prototype): a loaded model declares its model ID and whether it admits requests itself and embeds one request's text, image, video and audio inputs per call, reading their media through the host; no HIP |
| `gufo-ext-rerank` | `src/ext/rerank` | The extension API's rerank contract (prototype): a loaded model declares its model ID and scores one request's documents against its query per call, owning the template, tokenization, truncation and batching; the host keeps the routes, `top_n`, sorting and `usage`; no HIP |
| `gufo-ext-image` | `src/ext/image` | The extension API's image generation contract (prototype): a loaded model declares its model ID, whether it admits requests itself and its capabilities, generates one image per call, registers LoRA adapters, reports a lost device and decodes and encodes the images of requests and results; no HIP |
| `gufo-ext-video` | `src/ext/video` | The extension API's video generation contract (prototype): a loaded model declares its model ID and aliases, resolves presets and durations, checks parameters, writes the parameters and telemetry reports and generates one video per call, polling the host's cancellation check and reporting its progress; the host keeps request decoding, the job queue, keyframe staging and the HTTP API; no HIP |
| `gufo-extension-manager` | `src/ext/extension_manager` | Gufo's `gufo model` in Rust at Gufo's path, without its C ABI and the extension commands: the catalog of pinned weights, the store, install, update, remove, verify, list and `--model <ID>`, over a host trait |
| `gufo-model` | `src/cli/model` | `gufo model`'s host: the built-in catalog (each model crate's `models.json` and `models.lock.json`), console, store lock, SHA-256, Hugging Face downloads, model sources; host-only |
| `gufo-formats` | `src/runtime/quant` | GGML storage formats and block geometry |
| `gufo-hip` | `src/runtime/hip` | Streams, memory, graphs, weights, BLAS: the hand-written `unsafe` of the GPU |
| `gufo-ffmpeg` | `src/ffmpeg` | Video decoding through FFmpeg, loaded on the first video, and MP4 output through the `ffmpeg` and `ffprobe` programs: the `unsafe` of the FFmpeg calls and of the pipe handoff to the `ffmpeg` child |
| `gufo-loom-embed` | `src/models/loom/embed` | The Loom runtime (`libloom_text_embed`), loaded when the first Loom package opens: the `unsafe` of its C API, behind a safe trait |
| `gufo-kernel-build` | `src/kernel_build` | `launch.toml` to C++ shim and Rust wrappers, `hipcc` |
| `gufo-cli-kernels` | `src/cli/kernels` | The binary's own kernels (the allocation benchmark of `gufo diagnose`) |
| `gufo-lora`, `gufo-lora-kernels` | `src/runtime/lora` | Request-scoped text adapters (Gufo #1536, #1978): the GGUF LoRA and control-vector readers, the device factors and selection plans, and the low-rank and steering kernels (Gufo's sources verbatim) the adapted engines share |
| `gufo-hip-smoke` | `src/runtime/hip/smoke` | Starts the HIP runtime as a `gufo` executable does; the template for executables' build scripts |
| `gufo-<model>`, `gufo-<model>-kernels` | `src/models/<model>` | A model's engine (`#![forbid(unsafe_code)]`) and its kernels with their contract |
| `gufo-qwen4exp`, `gufo-qwen4exp-kernels` | `src/families/qwen/qwen4exp_engine` | The `qwen4exp` engine Qwen3.8-Flash-Next and Qwen4-35B-A3B share (Gufo #1628) and its kernels, at Gufo's `src/families/qwen` paths; each model's crate passes its traits and its kernel crate's operator table |

The models are `qwen35` (the `qwen35` architecture: Qwen3.8 27B and the
dense Qwen3.5 family), `qwen38_flash_next` and `qwen4_35b_a3b` (on the
shared `qwen4exp` engine), `deepseek_v4_flash`,
`qwen35moe` (Qwen3.6 35B-A3B), `qwen3_asr`, `qwen3_tts`, `qwen_image_21`,
`embedding_gemma2`, `qwen3_reranker` (Qwen3-Reranker-0.6B), `minimax_h3`
(MiniMax H3), `gemma4`, `inkling2` (Inkling 2 Mini), `nemochonk_nano`
(NemoChonk Nano 95B-A7B, Mistral 5), `nemotron` (Nemotron 3.5 Bolt),
`nemotron_asr` (Nemotron 3.5 ASR), `nemotron_diarization` (Nemotron 3
Diarization, which labels the words of a speech recognition model),
`redimnet2` (ReDimNet2+, which tells its known speakers from strangers and
uses the matrix products of the one and the attention of the other),
`titanet` (TitaNet Large, the alternative to it, which shares its checkpoint
reader and what surrounds the network),
`omnivoice`, `voxcpm` (VoxCPM2) and `loom` (loom-fun packages, on the Loom runtime instead of HIP kernels). Each
implements its capability's contract (`gufo-ext-llm`, `gufo-ext-tts`,
`gufo-ext-asr`, `gufo-ext-embedding`, `gufo-ext-rerank`, `gufo-ext-image`,
`gufo-ext-video`) but `loom`: a
Loom row's checkpoints are pins inside the Loom runtime, not bytes an
engine's inventory could name, so it implements the text runner interface of
`gufo-core` itself.
`qwen`
holds what the Qwen language models share: the chat template, the vision
encoder and the kernel crate over Gufo's Qwen family HIP sources, which stay
at Gufo v0.28.1's `src/models/qwen` paths (Gufo 0.34.0 moved them to
`src/families/qwen`). The `qwen4exp` engine is Gufo #1628's at Gufo's
`src/families/qwen/qwen4exp_{engine,kernels,mmq,model}` paths: one engine
and one kernel crate, the shapes that differ between its models
(`config::Geometry`) compile-time arguments of the kernels, each model's
instantiations of them its operator table (`Qwen4expOps`, its kernel
crate's `rocm/model_ops.hip.cpp`), and what else differs at runtime its
traits (`model_traits::ModelTraits`: names, continuation identity, chat
dialect, MTP costs, MTP block); a model's crate keeps its traits, probe,
manifests and checks. The BF16 eager operators of Gufo #1233 (the Qwen3
decoder operators of Qwen3-TTS and the fused attention of Qwen-Image-2.1) sit
at Gufo's `src/families/qwen/eager` paths; the kernel crate of the model that
uses a source compiles it.
Model code, kernels, tests and numerical contracts stay together, and no
model calls another model's kernels (the Qwen language models share
`gufo-qwen-kernels`, the `qwen4exp` models `gufo-qwen4exp-kernels`), so a
kernel change cannot alter another model's output or speed unless it is
one of these shared kernels.

## Extension contracts

Gufo draws its extension boundary at the runner: a text extension
implements `TextModelRunner` (47 virtual methods) and its own
`cache::Adapter` (captures, restores, guards, lent rows, failed-load
latches), and the core schedules steps over it. rusty-gufo draws it one level
lower. A language model implements the **engine contract** of `gufo-ext-llm`:
the forward pass over a state it declares as an `Inventory` (append, window
and private components, where their bytes live and how they move), its
tokenizer, prompt format and speculation rounds; eleven methods of `Engine`
and ten of `EngineState` have no default. `gufo-engine-runner` derives the
rest once for every engine: the text runner (prefill steps, layer groups,
in-pass boundaries, selection with the host's sampler, batching) and the
component-cache adapter (fences, settled or gathered copies, lent rows,
restore checks). The other capabilities have contracts of their own without
HIP (`gufo-ext-tts`, `-asr`, `-embedding`, `-rerank`, `-image`, `-video`).

What the lower boundary gains:

- **Less code per model.** Moving the language models onto the engine
  contract removed between 13 % (Inkling 2 Mini) and 55 % (Gemma 4 54 %,
  Nemotron 3.5 Bolt 55 %) of each model's runner and adapter code; the host
  runner holds about 4,250 lines once.
- **Cache rules in one place.** Gufo states most adapter rules in prose (the
  source stays immutable until a transfer settles, the guard outlives the
  slot, failed loads latch) and each extension implements them again. Here
  the host implements them once, and a fix reaches every engine: removing the
  host's wrapped-row streams cut Inkling's and Gemma 4's host memory by
  256 MiB each.
- **Types instead of conventions.** States, slots and prompt contexts are
  associated types instead of `dynamic_cast` targets, batches borrow each
  state mutably once, errors are `Result`s instead of out-pointers, and a
  pass returns `Paused` or `Boundary` instead of calling back into the
  scheduler; model crates forbid `unsafe`.
- **One behaviour and one conformance suite** (the `testing` feature of
  `gufo-engine-runner`) for sampling, cancellation, lending and captures.

What it costs:

- **The contract has to express every model.** Four contract rounds were
  needed, and each model brought something the host could not yet say:
  executor-owned checkpoint storage and YaRN key conversion (Flash-Next),
  head-major MTP rows (Qwen3.6), calls that end with the device finished
  (DeepSeek V4 Flash).
- **A generic host loses tricks a hand-written adapter had.** The serving
  A/B of every model against the old runners found five regressions, all
  fixed before merging: cohorts split by captures under the model lock
  (Qwen 27B, Qwen3.6 with MTP), synchronous boundary captures (Flash-Next
  time to first token), 32 HIP streams held for wrapped window rows
  (Inkling 2 Mini, Gemma 4: +256 MiB) and a second tokenizer copy (Qwen:
  +26 MiB).
- **Coupling.** A host change reaches every engine, where a change to one
  of Gufo's adapters reaches one model.
- **Registration is not built yet.** Gufo discovers extensions through
  `extension.json`, pins official ones in a lock, rejects colliding keys,
  lists extensions in `gufo diagnose` and installs loadable modules; the
  `gufo` binary still binds its models explicitly.

The rules that follow from this:

1. The engine contract is the default. A model implements `gufo-core`'s text
   runner interface itself only for a stated reason, as `loom` does.
2. The contract grows by general concepts that any engine may use
   (`Storage::Planes`, `Engine::with_engine_pieces`,
   `EngineInfo::calls_end_settled`), never by one model's flag.
3. When a model's speed or memory depends on something the host cannot
   express, the contract gains that concept; the host does not special-case
   the model.
4. A change to `gufo-ext-llm` or `gufo-engine-runner` runs the GPU checks of
   every engine whose path it changes and a serving A/B
   (`tools/bench/ab.py`) of those engines against the previous binary, for
   speed and memory.
5. Next comes registration: built-in extensions found by their crate
   metadata and registered by generated code, then loadable modules as a
   proof of concept.

The video contract (`gufo-ext-video`) is Gufo's `VideoProvider` and
`VideoRunner` as one trait, `VideoModel`: the model resolves presets and
durations, checks parameters and writes the parameters and telemetry
reports, which the job service in `gufo-serve` asks it for (the service
keeps Gufo's request rules: model names, sizes and output formats), and the
binary hands the service the model's `resolve` as a hook that checks the
model root before the server admits requests. Errors are `Result`s instead
of `std::string*` out-parameters. Cancellation is the host's check itself
(a `Fn() -> bool` that helper threads of the model may call too), which the
model polls where Gufo reads its `CancellationToken`; Gufo's provider sets
that token from a watcher thread that polls the host's check every 10 ms,
and here no thread wakes while the GPU works.

## Safety model

### `unsafe` policy

- Workspace lints: `unsafe_op_in_unsafe_fn = "deny"`,
  `clippy::undocumented_unsafe_blocks = "deny"` and `clippy::unwrap_used =
  "deny"` (tests may opt out).
- `#![forbid(unsafe_code)]` in every crate except `gufo-hip`,
  `gufo-ffmpeg`, `gufo-loom-embed`, `gufo-kernel-build`, `gufo-audio-decode`
  and the kernel crates. Kernel crates
  deny it with one `#[allow(unsafe_code)]` on their generated module;
  `gufo-kernel-build` denies it except for the build-time jobserver handoff.
- `gufo-audio-decode` denies it except in `src/opus.rs`, Gufo's file
  verbatim: Opus packets go to libopus's multistream decoder (linked, as in
  Gufo). The decoder state has one owner, destroyed
  once on drop; a packet's length and the output buffer's capacity are
  passed with it, and libopus writes no more than that capacity.
- `gufo-ffmpeg` holds the FFmpeg boundary of video embeddings: `dlopen` of
  libavformat, libavcodec, libavutil and libswscale on the first video, the
  calls, and FFmpeg's IO and interrupt callbacks into the decoder. Struct
  fields go through a C shim compiled against the build's headers
  (`src/ffmpeg/shim/fields.c`), so no Rust code assumes FFmpeg's layouts, and
  libraries of another major version than the headers are refused. Its MP4
  output (`mux`) loads no library: it starts the `ffmpeg` program with
  `std::process`, and its one `unsafe` is the `pre_exec` hook in which the
  forked child clears close-on-exec on the audio pipe's read end (an
  async-signal-safe `fcntl`), so no other spawn in the process inherits it.
- `gufo-loom-embed` holds the boundary of the Loom runtime: `dlopen` of
  `libloom_text_embed` when the first package opens, and its C API (upstream's
  `loom_text_embed.h`, copied verbatim). `layout.c`, compiled by its build
  script against that header, asserts every structure layout and function
  signature the Rust side declares. The crate denies `unsafe` outside its
  three FFI modules; every call takes `&mut` of the model handle, a request,
  decoder or checkpoint handle is accepted only by its own model and freed
  only by it (a dropped handle waits for the model's next call), and output
  counts are never trusted beyond the buffer passed.
- Changes to `src/runtime/hip/`, `src/ffmpeg/`, `src/models/loom/embed/` and
  `src/formats/audio_decode/src/opus.rs` need human review: that is where a
  mistake becomes memory corruption.

A safe launch wrapper is only as sound as its contract, so the **trusted
base** is `gufo-hip`, `gufo-kernel-build`, every `launch.toml` (a wrong
extent compiles and lets a kernel overrun a buffer that passed the check),
the C++ launchers and kernels behind them, the BLAS, device-property,
pointer-attribute and copy-engine shims in `src/runtime/hip/shim/`, `gufo-ffmpeg`
with its field shim, and `gufo-loom-embed` with its layout checks. Changes
there get the same
review as `unsafe` code. Every launcher declares `probes`: the generated
test runs each with buffers of exactly the declared extent and a 4,096-element
guard region, and fails when a kernel writes into the guard. Probes catch
extents too small for what a kernel writes, not for what it reads; those
remain a review item.

### `gufo-hip`

- `Stream`: `Send`, not `Sync`, so launch order is program order. After a
  sticky device fault the stream is poisoned and every further operation
  fails fast; the owning engine is recreated. While a poisoned stream lives,
  `DeviceProbe` reports the context as lost, so a server whose engine is not
  recreated exits for its supervisor instead of failing every request.
- `DeviceBuffer<T>`: the single owner of mutable memory of one stream, freed
  in stream order. `DeviceTensor<T>`: immutable memory readable on every
  stream (weights). `DeviceSlice`/`DeviceSliceMut`: borrowed views with
  length and allocation; read-only arguments accept tensors and buffers of
  the launch stream, written arguments only buffers of the launch stream.
- `Stream::alloc_persistent` sizes long-lived memory exactly; the stream
  pool behind `Stream::alloc` rounds up by up to 128 MiB.
- `DeviceIndices`: `u32` values within a bound fixed at allocation, written
  only by a checked host upload or by kernels whose contract guarantees the
  bound, so a kernel that indexes a table with them cannot be handed an
  out-of-range index.
- `PinnedBuffer<T>`: host memory for asynchronous copies whose host view
  waits for the last copy, so host code can neither read a half-transferred
  buffer nor overwrite one the DMA engine still reads.
- Frees that synchronise the device, and frees on a capturing stream, go
  through a queue that drains only while no stream captures; otherwise a
  free on one thread would invalidate a capture on another. Allocations
  that synchronise the device and the creation of hipBLASLt handles, whose
  synchronous `hipMemset` HIP refuses during any capture in the process,
  wait until no stream captures.
- `GraphCache`: the first call runs eagerly, the second captures, later calls
  replay. A graph retains every allocation it captured, so it never writes
  freed memory; a replaced buffer is detected before replay and recaptured;
  allocation or synchronisation during capture keeps that key eager. Every
  replay re-runs the body record-only and compares buffers, lengths, scalars
  and launch order with the capture (about 160 ns per launch, while the
  device executes the graph); a mismatch fails the step and demotes the key
  to eager execution. Per-step values therefore live in device buffers. A
  `Stream::fork` inside the body joins its side stream to the capture until
  the fork ends: the side's launches are retained and compared like the
  parent's, each with the stream it went to. They take only memory of the
  capturing stream (handed over or lent) and immutable memory, since
  replays run in that stream's order; and as HIP keeps capturing the side
  until the capture ends, the side refuses work outside a fork until then.
  Forks onto different sides may run at once, and `Fork::sync` orders a
  side's later work after the parent's work so far without ending the fork
  (Flash-Next's decode weight prefetch keeps one fork for a whole body).
- Weights: `MappedFile` (read-only mmap) and `WeightLoader` with the
  placements `DirectCopy` (O_DIRECT reads through pinned staging),
  `CachedCopy` (device copies from the registered mapping into exactly sized
  arenas), `Map` (the registered mapping itself) and `HostCopy` (a
  huge-page copy, registered read-only). Tensors exist only after `finish()`,
  so no stream reads a weight still being copied. `MappedFile::open_range`
  maps one page-aligned interval of a file, and `device_bytes` registers a
  mapping read-only for the device for as long as a view of it lives
  (MiniMax H3's prompt encoder, as Gufo's `OpenRange`).
- BLAS: `Blas` (hipBLAS) and `BlasLt` (hipBLASLt with per-shape plans and
  workspace) behind `src/runtime/hip/shim/blas.cpp`, whose `static_assert`s check
  every call and struct against the installed ROCm headers. Operands are
  checked like launch arguments; the model's `AlgoPolicy` chooses the
  algorithm, since that decides the accumulation order. `RocBlas` calls
  rocBLAS's `gemm_ex` and `gemm_strided_batched_ex` with BF16 or F32
  operands and F32 compute, with the standard algorithm or a pinned
  solution index whose refusal returns rocBLAS's status, so the caller can
  fall back as Gufo's MiniMax H3 code does.
- Cache transfers (feature `cache`): `cache_backing.rs` with pinned pages,
  transfer streams and Gufo's snapshot copy, whose kernel is copied verbatim
  into `src/runtime/hip/shim/snapshot_copy.hip` behind a C launcher; the transfer
  stream calls it only for ranges inside one registration and one device
  allocation, 16-byte aligned and at least 4 KiB long. Rows a slot lends to
  the cache (`DeviceRows`) need a `Settled` proof, a host synchronization of
  their stream after their writers; lent ranges of one allocation join, a
  joined range covering only lent bytes. A gather batch on a stream of its
  own takes memory of another stream only behind a `StreamFence` of that
  stream, which its stream waits for GPU side (`CopyRuns::download_fenced`).
  Interleaved transfers copy head-major planes to token-major rows and back
  with one `hipMemcpy2DAsync` per plane, after checking that every plane and
  the host range hold the same whole rows.
- Copy engine (feature `cache`): `copy_engine.rs` over
  `src/runtime/hip/shim/copy_engine.cpp`, Gufo's HSA copy engine compiled against
  the installed ROCr headers, with ROCr resolved by `dlopen(RTLD_NOLOAD)`
  from the runtime HIP loaded (never a second one); none where the runtime,
  the device's agents or an SDMA engine is missing. A transfer pool may give
  each lease a fence on it: a lease acquired on the engine copies settled
  restores there wherever HIP reports both sides in the engine's reach
  (device memory, registered pages whose alias is their own address), the
  rest on its stream; its drains and completion wait for the fence, and the
  lease keeps the copies' memory until then.
- State memory: `vmm.rs` holds the virtual memory primitives behind
  gufo-mem's `StateBackend` (the region and page-pool policy is gufo-mem's,
  safe): `PhysicalPage` (one 2 MiB `hipMemCreate` page, released on drop),
  `VirtualRange` (a `hipMemAddressReserve` range that owns the pages mapped
  into it, so no page is released while mapped; it maps and unmaps only
  whole pages inside itself), the clear of recycled pages on a stream of its
  own, and checking copies that only reach mapped, accessible pages. A
  region without demand mapping is an exact allocation of its home stream,
  cleared and synchronized before it is returned. As Gufo's, a range maps
  an address that lost its page again (a trimmed region growing back) and
  frees its addresses when it ends; the device may reach the old page
  through such an address until the remap barrier ran, which gufo-mem's
  region runs before the rows are used. The driver may also hand a range
  given back to the next reservation in the process: a range raises
  gufo-mem's stamp of ranges given back (`address_space`, which only rises)
  to its last unmap before it frees its addresses, and a region, a scratch
  arena, the park and the RAM cache's lendable range reserved before a
  barrier ran since settle, or note a remap, before the device uses pages
  mapped there.
  The barrier's kernel-read probes (`remap_probe.rs` over the two kernels of
  `src/runtime/hip/shim/remap_probe.hip`, built with `gpu`) run as the GPU tests
  `tests/remap_probes.rs` and show whether the barrier holds on a host.
  The barrier's device drain (`hipDeviceSynchronize`) and its flush run
  under the deferred queue's gate, since a device synchronisation during
  another thread's graph capture invalidates it; on a thread that captures
  itself the drain is refused and the settle settles nothing, so no
  remapped row is used until a later settle outside a capture.
  Instead of Gufo's idle time the barrier has `vmm::flush_translations`
  flush the process's GPU translations through the kernel driver (it frees
  the 4 MiB block the previous flush allocated and allocates the next),
  since another process keeping the GPU busy stops the idle time from
  dropping them; the flush alone reaches kernels and the copy engine, and a
  settle takes 0.07 ms instead of 0.48 ms. When
  three attempts 1 ms apart fail, the settle fails as a refused drain does:
  nothing is clean, the callers publish no remapped row, and a component
  cache capture fails without evicting anything (Gufo #1429).
  Demand mapping itself is off until `vmm::enable_demand_mapping()`, which
  the Qwen3.8 27B and dense Qwen3.5 model, the DeepSeek V4 Flash engine and
  the Qwen3.8 Flash-Next model call at load.
  `device_memory()` leaves out the state promised but not mapped yet
  (`device_memory_raw()` is the device's own figure). A session's declared
  state (`vmm::SessionState`) becomes device buffers of its home stream: a
  region's buffer is the only handle to the region's addresses and spans
  the whole declared context, but only rows the model backed through
  `DeviceBuffer::state_region` before a launch have pages (a read past them
  faults the device). The region goes with its last holder (captured graphs
  included, and the page pool's thread or an account's trim through
  `StateBackend::release_region`) through the queue of deferred frees, after
  a device synchronisation outside any capture, because unmapping waits for
  the device; the copies still queued into its pages are dropped first,
  outside that queue's gate: a settle that took some launches them no more,
  and only those it launched already are waited for (Gufo #1562).
- Shared state pages (Gufo #1308, #1429): a page another address maps
  (gufo-mem's `SharedPage`: the RAM cache's park, a session that restored
  the checkpoint, a copy's scratch alias) gets a handle of its own
  (`PhysicalPage::share`), so the driver releases it only once no address
  maps it, whatever the pool does with it. The process's park
  (`vmm::state_park`, where the cache may hold device pages) is installed
  as gufo-mem's shared-rows factory; its sweep and its release of free
  pages unmap or release pages, so they run with no graph capture in the
  process. The copies and clears that follow the remap barrier
  (`StateBackend::fix_pages`) run on the backend's stream with every range
  they reach locked until it has finished, and only into mapped, accessible
  pages. As of Gufo #1562 the threads of a process share the pool without
  racing or stalling: a write takes the scratch aliases of a copy run at
  once and, past its first settle, waits up to `PagePool::ALIAS_WAIT`
  (250 ms for the whole write) for other threads to give theirs back or
  queue them, then runs shorter, as it does where the driver refused an
  alias's unmap; it queues its copies and clears only once the device may
  reach their pages. A settle waits for another thread's only where that one
  may run its own work, a remap is pending or an alias waits to be unmapped,
  and launches what it took as one `fix_pages` batch under the pool's
  `launch` lock, so a region that cancels taken work waits only for work
  already launched; `settle_barrier` (maps, the park, cache captures) runs
  the barrier alone. Remap-barrier holds belong to their thread and count,
  in 64 fixed places. A scratch alias's unmap of one page (`StateBackend::unmap_page`)
  counts a page the driver says has nothing mapped any more as unmapped:
  `hipMemUnmap` and `hipMemGetAccess` both answer `hipErrorInvalidValue`
  there on ROCm 10.1 (Gufo #1531; the unit test `vmm::tests` checks those
  answers). The GPU tests read and write regions and the park through the
  probe kernels (`remap_probe::kernel_fill`, `kernel_sample`). Transfer
  leases bracket their stream and copy-engine work for the barrier
  (`RemapBarrier::enter` when work is submitted, `leave` once it is drained
  or, without engine copies, once its completion is recorded), as Gufo's.
- RAM cache on state pages: `lendable.rs` holds the view behind gufo-mem's
  `LendingRange` (which pages are committed and lent is gufo-mem's):
  a reserved range whose pages are mapped for the device and, from their
  exported dma-buf, for the CPU at the same address (`mmap` with
  `MAP_FIXED` over the runtime's own reservation, checked in
  `/proc/self/maps` first to be an anonymous inaccessible mapping; faulted
  in; `PROT_NONE` back when the range ends, through the queue of deferred
  frees after a device synchronisation), and the cache memory over it. A
  page whose CPU mapping fails stays mapped for the device at its address
  for good instead of being unmapped beside running work. Under host
  pressure the cache gives whole free pages back (`LendableView::decommit`,
  Gufo #1275: the CPU view first, then the device mapping, with no graph
  capture running; a page whose unmap fails gets its CPU view back or stays
  retired), and growth maps new pages at those addresses later; gufo-mem's
  range notes the remap and the cache's allocation settles the barrier
  before the device writes there. The view keeps host references
  sound by itself: the host and cache transfers reach a page only under an
  access that requires it mapped and not lent, a page is lent (its second
  `PhysicalPage` handle mapped into a session's region, where the device
  writes it) only while no access uses it, and it comes back only after the
  region unmapped it. Lending is probed once (`vmm::lending_supported`: the
  GPU heap covers host memory and pages export); pool pages are then
  created exportable. The view never frees its addresses (it lives as long
  as the cache).
- Pass scratch: `scratch_arena.rs` holds the primitives behind gufo-mem's
  `ScratchArena` (Gufo #1265; which pages are resident, when transient pages
  map, the remap barrier and the holds of running passes are gufo-mem's):
  a reserved range whose runs of pages are each one `hipMemCreate`
  allocation with the state pool's page properties, mapped with device
  access only over pages not mapped already, and device buffers over the
  carved pieces (`scratch_arena::take`), which never share a byte. The
  transient runs are unmapped with no graph capture running, after a
  device synchronisation; an arena exists only where state is
  demand-mapped. A buffer spans its widest size, but only mapped pages have
  memory: its owner uses it only while it holds the transient pages (or
  made them resident). The arena goes with its last buffer through the
  queue of deferred frees and keeps its addresses reserved, since the
  device may still hold translations of them to the freed pages.

### `launch.toml`

One file per kernel crate declares its launchers; the build generates a C++
shim and a Rust wrapper for each. A launcher is a non-template C++ function
`LaunchX(pointers..., scalars..., hipStream_t) -> void | bool`, where `false`
means "geometry unsupported, nothing enqueued".

```toml
[[launcher]]
name = "text_swiglu"
cpp = "LaunchTextSwiGLU"
returns = "void"                       # or "supported" (bool)
params = [
  { name = "gate", kind = "in", elem = "f32", len = "count" },
  { name = "up", kind = "in", elem = "f32", len = "count" },
  { name = "output", kind = "out", elem = "bf16", len = "count" },
  { name = "count", kind = "scalar", type = "usize" },
]
probes = [{ count = 257 }]
```

- Parameter kinds: `in`, `inout`, `out` (device views), `indices` and
  `indices_out` (bounded `u32` buffers), `scalar`, `quant` (GGML-quantized
  weights checked against their format and block size), `format`, `const`,
  `alias` and `stream`. `len` expressions use integers, scalar parameters,
  `+ - * / %` and parentheses, all overflow-checked; `requires` adds
  relations no extent expresses; `contract_only` scalars size extents
  without being C++ arguments; `host_visible` marks a buffer the C++
  launcher writes from the host, which must be memory the host addresses at
  its device address. `copy_runs` passes a gather batch that gufo-hip
  checked run by run (`cache_backing::CopyRuns`, device or registered host
  memory, 16-byte aligned) through a host header, outside graph captures;
  the kernel reads the batch's descriptors in place from pinned host
  memory that gufo-hip writes only while no gather reads it.
- Slot tables (Gufo's `SlotEntry` tables of per-slot K/V caches and
  histories): `slot_table` passes one session's `gufo_hip::SlotTable`,
  which owns the buffers its entries name and records their byte extents;
  `slot_step` passes a step of a `gufo_hip::SlotBatch` (each row's session
  entries at a fixed address, written by one stream-ordered copy from a
  pinned shadow) at entry `entry` of row `first`, and `slot_rows` its rows'
  indices within their sessions. The wrapper checks the rows, the table
  stride, the `row_bytes`/`history_bytes` the kernel touches and, with
  `sessions`, how rows map to sessions; it records the batch only, so a
  graph captured on one step replays on another.
- `indices_out` with a `tag` and no `derived_from` marks values computed
  from the launch's geometry alone (dense GEMM work items); an `indices`
  parameter with `produced_by` and the same `tag` takes only what that
  launcher last wrote to exactly its range. A launch that wrote nothing
  (declined, failed or threw) leaves its kernel-written indices without a
  derivation.
- The shim `static_assert`s the launcher's exact function-pointer type (any
  drift in constness, width or order fails the build), converts exceptions
  to a status so nothing unwinds into Rust, and reads `hipGetLastError()`.
- The Rust wrapper checks streams, extents, index bounds and requirements,
  records the launch for graph capture and validation, then calls the shim.
  The checked path costs the same host time per launch as a direct C++
  `<<<>>>` launch (about 1.9 µs).
- Template dispatch stays inside C++; adapters (`adapters.hip` in a kernel
  crate) flatten what the contract cannot describe directly.
- Code objects: every source is its own translation unit with its own code
  object, which HIP loads onto the device at the first launch of any of its
  kernels. The build compiles each source inside a generated unit that
  includes it unchanged and appends an empty anchor kernel,
  `gufo_<library>_anchor_<index>`, with an accessor for its host handle;
  the source's kernels keep their instructions. The generated
  `load_code_objects()` looks every anchor up (`hipGetFuncBySymbol`), which
  loads all of the crate's code objects; model loaders run it on a helper
  thread at the start of the load, while the model file is parsed
  (`gufo_hip::CodeObjectLoad`), so the first request launches only loaded
  kernels.

## Build

Linux x86-64 on Strix Halo (`gfx1151`) only; see the
[README](../../README.md#build-from-source) for the prerequisites.

- `cargo build --release -p gufo` builds `target/release/gufo`; each kernel
  crate's `build.rs` is `gufo_kernel_build::compile_kernels("launch.toml")`.
- Rust code compiles for x86-64-v3 plus PCLMULQDQ (`.cargo/config.toml`);
  cargo's rustc wrapper, `tools/cargo/rustc-wrapper.sh`, compiles
  symphonia-bundle-flac without SLP vectorization of horizontal reductions
  ([optimizations](OPTIMIZATIONS.md), B3). The C++ host code of the kernel
  crates and gufo-ffmpeg's shim keep baseline x86-64: Rust flags do not
  reach them.
- One ROCm prefix supplies compiler, headers and runtime: `$ROCM_PATH`, else
  `/opt/rocm/core`, else `/usr`. The binary's RUNPATH points to its `lib`, and
  `gufo-hip` refuses to run when another HIP runtime was loaded (the
  distribution and AMD runtimes share the soname `libamdhip64.so.7`). Every
  crate producing an executable calls `gufo_kernel_build::link_hip_runtime()`.
- Kernels compile with `--offload-arch=gfx1151 -O2 -g -DNDEBUG -fPIC -Wall
  -Wextra` (Gufo's release flags) plus each source's `std`, `flags` and
  `defines`; `hipcc` gets the prefix's `--rocm-path` and include directory and
  `--gcc-install-dir` of the linker driver, so ROCm's clang uses the GCC whose
  `libstdc++` the link takes. Each source compiles inside its generated unit
  (`OUT_DIR/units/<index>-<file>.hip`: the source, then its anchor kernel;
  [`launch.toml`](#launchtoml)).
- Kernel objects are keyed by compiler identity and command line and rebuilt
  when a file of their depfile changes; `hipcc` runs in parallel within
  Cargo's jobserver.
- `GUFO_RELEASE_VERSION` and `GUFO_REVISION` set what `gufo --version`
  prints.
- `gufo-hip`'s `build.rs` refuses a ROCm release other than the qualified
  10.1.0 unless `GUFO_ALLOW_UNQUALIFIED_ROCM=1` is set: the release's compiler
  fixes the kernels' instructions and its libraries choose the GEMM
  solutions, so output tokens are checked against Gufo only on it.
- The Python tools install into a virtual environment from
  `tools/requirements.txt`; the benchmark references build with
  `tools/bench/build-reference.sh`.

## Tests and the gate

The gate (`tools/ci/check-rust.sh`), the test tiers and what they need are
described in [testing](TESTING.md).
