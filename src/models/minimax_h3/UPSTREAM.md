# MiniMax H3 upstream

The crate ports Gufo
[v0.40.0](https://github.com/gufo-org/gufo/releases/tag/v0.40.0)'s
`src/models/minimax_h3` (`37f2000f`) for the pinned checkpoint
[`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe)
at `42ed227ee7df40d41602854ae760620d6eb651fe` (FL2VA, BF16 and F32
safetensors). Its reference is the C++ build of v0.40.0 on ROCm 10.1, whose
outputs the tests compare bit for bit with dumps of that build
([checks](../../../docs/development/models/minimax-h3/CHECKS.md)).

Gufo adapted the geometry, scheduling, sampler, tokenizer, the prompt
encoder's layer sequencing and the kernels' operation boundaries from
[antirez/h3.c](https://github.com/antirez/h3.c) at `8974cc05` (MIT, with
ccv's BSD-3-Clause attribution), and the short attention's softmax order
from Composable Kernel (MIT); their notices are in
[THIRD_PARTY_NOTICES](../../../THIRD_PARTY_NOTICES.md) and the files that
carry them keep their headers.

## Data

| File | From Gufo | Use |
| --- | --- | --- |
| `MINIMAX_H3_FL2VA_BF16.source-manifest.json` | byte for byte (SHA-256 `00a83367b87017f1f3d5547a963b20567a46d7aea44f0aac495c816147720d89`) | embedded (`SOURCE_MANIFEST`), where Gufo installs it as data |
| `models.lock.json` | byte for byte (SHA-256 `b6a88bda8e0997fd240e7f009a55e71ef72cca1ea787c5b21e94f77973bc8b4e`) | `MODEL_LOCK` |
| `models.json` | `extension.json`'s `schema`, `name`, `version` and `models` | `MODEL_MANIFEST` |

## Device code

At Gufo's paths in this directory, so their `#include` lines stay as they
are; built by `kernels/` (`gufo-minimax-h3-kernels`, `kernels/launch.toml`).

| Gufo file | Here |
| --- | --- |
| `prompt_encoder_ops.hip.hpp`, `dit_ops.hip.hpp`, `video_vae_ops.hip.hpp`, `video_vae_encoder_ops.hip.hpp`, `audio_vae_ops.hip.hpp` | byte for byte; each compiled once by its adapter (`kernels/adapters_prompt_encoder.hip`, `adapters_dit.hip`, `adapters_video_vae.hip`, `adapters_vae_encoder.hip`, `adapters_audio_vae.hip`), whose out-of-line launchers forward to Gufo's `inline` ones |
| `attention.hip`, `attention.hip.hpp`, `dense.hip`, `dense.hip.hpp`, `sampling.hip` | byte for byte; `sampling.hip`'s `HipEulerUpdate` through `kernels/adapters_sampling.hip` |
| `dit.hpp`, `audio_vae.hpp`, `runtime.hpp`, `sampling.hpp`, `vision_tower.hpp`, `video_vae_encoder.hpp`, `video_vae.hpp` | byte for byte (included by device code) |
| `vision_tower.hip` | lines 1-388 (includes, helpers, the ten kernels, `Grid`), 466-468 and 1084-1086 (the closing namespaces and `#endif`), each verbatim; launched through `kernels/adapters_vision.hip` with the grids of its host code |
| `video_vae_encoder.hip` | lines 1-152 (includes, helpers, `AddBiasKernel` and `LaunchAddBias`), 275 and 918-920 (the closing namespaces and `#endif`), each verbatim; through `kernels/adapters_vae_encoder.hip` |
| `include/gufo/ext/platform/mapped_file.hpp`, `include/gufo/ext/experimental/rocblas_gemm.hpp` and the Gufo headers they include (`src/platform/os/mapped_file.hpp`, `src/platform/os/rocblas_kernels.hpp`, `src/runtime/hip/rocblas_gemm.hpp`) | byte for byte under `kernels/include` at their Gufo paths, reached by `-Iinclude` (`runtime.hpp` and the trimmed files include them) |

Every MiniMax function of the kernel crate has the instructions and
resources of Gufo v0.40.0's C++ build on ROCm 10.1
(`tools/bench/kernel-isa.py`: 109 functions, all identical; no kernel uses
scratch, as in the C++ build).

## Host code

Rust under `src/`; each module's documentation names its Gufo files.

| Gufo file | Here |
| --- | --- |
| `runtime.cpp`, `runtime_hip.cpp`, `runtime.hpp` | `src/runtime.rs`, `src/residency.rs` |
| `tokenizer.cpp`, `tokenizer.hpp` | `src/tokenizer.rs` |
| `sampling.cpp`, `sampling.hpp` | `src/sampling.rs` |
| `prompt_encoder.cpp`, `prompt_encoder.hpp`, `prompt_encoder.hip` (host) | `src/presentation.rs`, `src/prompt_encoder.rs` |
| `vision_tower.hip` (host), `vision_tower.hpp` | `src/vision_tower.rs` |
| `image_processor.cpp`, `image_processor.hpp` | `src/image_processor.rs` |
| `dit.cpp`, `dit.hpp`, `dit.hip` (host) | `src/dit.rs`, `src/dit/` |
| `denoiser.cpp`, `denoiser.hpp`, `denoiser.hip` (host) | `src/denoiser.rs`, `src/denoiser/` |
| `conditioning.cpp`, `conditioning.hpp` | `src/conditioning.rs` |
| `video_vae_encoder.cpp`, `video_vae_encoder.hpp`, `video_vae_encoder.hip` (host) | `src/video_vae_encoder.rs` |
| `video_vae.cpp`, `video_vae.hpp`, `video_vae.hip` (host) | `src/video_vae.rs`, `src/video_vae/` |
| `audio_vae.cpp`, `audio_vae.hpp`, `audio_vae.hip` (host) | `src/audio_vae.rs` |
| `generation.cpp`, `generation.hpp` | `src/generation.rs`, `src/presets.rs`, `src/diagnostics.rs` |
| `media.cpp`, `media.hpp` | `src/media.rs`; the `ffmpeg` child process in `gufo-ffmpeg` |
| `provider.cpp`, `extension.cpp`, `probe.hpp`, `extension.json` | `src/video_model.rs`, `models.json` |
| `json.cpp`, `json.hpp` | not carried: `gufo-json` |
| `extension.cmake`, `library.json` | not carried: Cargo |

Outside this directory: Gufo's `src/ext/video.hpp` is `gufo-ext-video`
(`src/ext/video`), its `src/protocol/video_request` is
`gufo-video-request` at the same path, its `src/cli/video/video.cpp` is
`src/cli/src/video.rs`, and its `RunMediaMux` and `RunCapture`
(`src/platform/os/process_posix.cpp`) are `gufo-ffmpeg`'s `mux`. Its
`src/serving/vision/video_jobs`, which v0.41.0 moved to Rust (#1598), is
`gufo-video-jobs` at the same path, without its C interface and C++
service, whose host part is `gufo-serve`'s `video_jobs.rs`; its
`src/serving/api/video_api.cpp` is not carried as a file: `gufo-serve`'s
`video_api.rs` follows its behaviour.

## Differences from Gufo

The launches, their arguments and their order, the BLAS calls with their
pinned solutions, fallbacks and byte checks, and the host arithmetic are
Gufo's. What differs, with the details in each module's documentation:

- Cancellation is the host's check, polled where Gufo reads its
  `CancellationToken`; Gufo's provider and `gufo video` set that token
  from threads that poll every 10 ms, which are not carried.
- The source manifest is embedded (`SOURCE_MANIFEST`), where Gufo installs
  it as data; `GUFO_H3_SOURCE_MANIFEST` and `--manifest` name another copy.
- A DiT workspace owns the one stream its blocks run on, since gufo-hip
  buffers belong to the stream that allocated them; Gufo gives each block a
  stream and sets the shared rocBLAS handle's stream per call. Each block
  still uploads its weights on a stream of its own, so blocks load
  concurrently (`src/dit.rs`).
- A block run from the host keeps its output in the dead activated region,
  where Gufo writes it over the gated attention residual: the launchers
  have no in-place gate. The values are the same.
- The prompt encoder maps, prefaults and registers each layer interval as
  Gufo does on Linux (`MappedFile::open_range`, `device_bytes`), but
  registers it on the compute thread, where Gufo registers on the loading
  thread.
- Three softmax kernels have a barrier Gufo's lack, between the threads'
  read of a row's maximum and the slot's next value: `CausalGqaKernel` and
  `GroupedCausalGqaKernel` (`prompt_encoder_ops.hip.hpp`) and
  `SoftmaxScoresToBf16SharedKernel` (`dit_ops.hip.hpp`). Without it an
  attention head is wrong now and then
  ([experiments](../../../docs/development/models/minimax-h3/EXPERIMENTS.md#a-race-in-the-prompt-encoders-attention)).
- The phase residency's mapped mode, which no component uses, registers a
  shard's whole mapping once instead of each page-aligned range of it
  (`src/residency.rs`); every component loads through device copies, as in
  Gufo.
- The pipeline fills its telemetry as the phases complete, so a failed or
  cancelled generation's telemetry holds what ran; Gufo returns it on
  success only (`src/generation.rs`).

## Not carried

- `json.cpp` (gufo-json reads the configurations and the manifest),
  `extension.cmake` and `library.json` (Cargo builds the crate).
- Gufo's `tools/h3` (the manifest tool, the quality and oracle scripts) and
  `tests/fixtures/minimax_h3` (teacher fixtures, the quality contract and
  the 512² keyframe PNG): the tests compare with the C++ build instead, and
  read the PNG from a Gufo checkout (`GUFO_H3_KEYFRAME_512`).
- The C++ tests' teacher comparisons (`--real`, the oracles): see the
  [checks](../../../docs/development/models/minimax-h3/CHECKS.md).

## Reference programs

`tests/reference/cpp_{host,prompt,keyframe,block,denoiser,vae}_dump.cpp`
link against Gufo v0.40.0's release build (`tests/reference/build.sh`,
which takes the flags of its `minimax_h3/generation.cpp` and the link line
of its `gufo` binary) and write the stages the Rust tests compare with,
through `h3_dump.hpp`. Cargo builds none of them.
