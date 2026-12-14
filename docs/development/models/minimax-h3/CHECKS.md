# MiniMax H3: checks

The reference is Gufo v0.40.0's `src/models/minimax_h3` (`37f2000f`) on
`MiniMaxAI/MiniMax-H3` at `42ed227ee7df40d41602854ae760620d6eb651fe` (FL2VA,
BF16 and F32 safetensors). Its device code is Gufo's, verbatim at Gufo's
paths in [`src/models/minimax_h3`](../../../../src/models/minimax_h3) and
compiled by the kernel crate (`gufo-minimax-h3-kernels`); the host code is
Rust and makes the same launches and rocBLAS and hipBLASLt calls, with the
same arguments and pinned solutions, in the same order
([UPSTREAM](../../../../src/models/minimax_h3/UPSTREAM.md)). Every tensor,
from the token IDs to the decoded frames and the PCM, is therefore meant to
equal the C++ build's bit for bit, and the tests compare them so.

Gufo's own tests compare its components with Diffusers and transformers
teachers within tolerances
([quality](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/minimax-h3/QUALITY.md)).
Here each component is compared with the C++ build of v0.40.0 exactly,
through the dumps of the programs in
[`tests/reference`](../../../../src/models/minimax_h3/tests/reference)
([recording](#recording-the-c-dumps)); Gufo's teacher fixtures
(`tests/fixtures/minimax_h3`), its quality contract and its Python oracles
(`tools/h3`) are not carried.

## What the tests read

| Variable | Meaning |
| --- | --- |
| `GUFO_H3_MODEL_ROOT` | The MiniMax-H3 snapshot that holds `FL2VA/` (Gufo's name). No default: a test that needs it fails and says what to set |
| `GUFO_H3_SOURCE_MANIFEST` | The source manifest the root is inspected against; by default the one the crate embeds, Gufo's file byte for byte |
| `GUFO_MINIMAX_H3_FIXTURES` | The C++ dumps, one directory per stage ([recording](#recording-the-c-dumps)); default `target/minimax-h3` of the workspace |
| `GUFO_MINIMAX_H3_PROMPT_STAGES` | The prompts `prompt_model.rs` compares, comma-separated (default `p6,p60,p1k`) |
| `GUFO_MINIMAX_H3_PROMPT_LAYERS` | The layers of its test that runs by default (default 4) |
| `GUFO_MINIMAX_H3_KEYFRAME_STAGE` | The `keyframe/` stage of the vision, multimodal prompt, image processor and presentation tests (default `dev-first-last`) |
| `GUFO_H3_KEYFRAME_512` | Gufo's `tests/fixtures/minimax_h3/video-vae-encoder-keyframe-512.png` of a v0.40.0 checkout: the first frame of the keyframe end-to-end test |
| `GUFO_FFMPEG`, `GUFO_FFPROBE` | The `ffmpeg` and `ffprobe` programs of the MP4 tests, as in Gufo (default: from `PATH`) |

The dumps are read by one reader (`tests/dumps`), which checks each
tensor's byte count and SHA-256 against its stage's `index.json`. A missing
checkpoint, stage or gfx1151 fails the test with what to set or record: a
missing fixture is not a pass. The MP4 tests (`media.rs`) are the
exception ([open](#open)).

## On the host

```sh
cargo test -p gufo-minimax-h3
GUFO_H3_MODEL_ROOT=<snapshot> cargo test -p gufo-minimax-h3 --features models
```

The second line adds the comparisons with the C++ build's host dump (stage
`host`, which `cpp_host_dump` writes on the CPU without weights) and the
checkpoint's tokenizer.

| Test | What it checks | Gufo's |
| --- | --- | --- |
| `runtime.rs` | Inspection of synthetic roots against a source manifest, phase classification, device-copy and mapped residency over a counting fake backend, transactional failure injection, cancellation, one phase at a time; the embedded manifest is the pinned one | `minimax_h3_runtime_test.cpp`, without `TestStrictJson` (gufo-json replaces `json.cpp`) |
| `sampling.rs` | Geometry and the released canvas rule, sigma schedules and time rows, packed layouts and row maps with their SHA-256 goldens, patchify and audio packing, `NormalRng` and the initial noise, reuse selections, Euler plans, keyframe anchors | `minimax_h3_sampling_test.cpp` |
| `tokenizer.rs` | A byte-level tokenizer.json written by the test (NFC, merges, added tokens, the empty prompt, refusals); with `models` the checkpoint's `FL2VA/tokenizer/tokenizer.json` against Gufo's goldens | `minimax_h3_tokenizer_test.cpp` |
| `generation.rs` | Durations on the 24 fps grid, the frozen presets, the parameters and telemetry reports byte for byte, the keyframe canvas, the request checks before any model work, atomic frame and latent dumps | `minimax_h3_generation_test.cpp` |
| `vae_plans.rs` | Decoder tile and chunk plans, frame recipes, stitching, encoder tile plans, keyframe noise mixing; with `models` the host dump's decoder plans of every preset, encoder axes and plans, stitching over the 1344x768 grid, keyframe normalization, mixing and condition rows, bit for bit | `minimax_h3_video_vae_test.cpp` |
| `denoiser_host.rs` | Gate scores and the gate-ranked block selection; with `models` the host dump's whole set | `TestGateRankedBlocks` of `minimax_h3_generation_test.cpp` |
| `media.rs` | The MP4 through `ffmpeg` and `ffprobe`: bounded concurrent RGB24 and PCM streaming, the delivery contract, cancellation before and during the mux, failing programs that leave earlier output alone | `minimax_h3_media_test.cpp` |
| `host_dump.rs` (`models`) | The host dump bit for bit: the tokenizer corpus (IDs, decoded text, errors, added tokens), every preset's geometry, schedules, time rows, Euler and reuse plans, text-only layouts for 6, 60 and 1,000 text rows, every step's row map, the initial noise for seeds 0, 42 and 2^63, the keyframe cases' anchors, layouts, row maps and noise, `NormalRng`, and the checkpoint's inventory | |
| `host_dump_pipeline.rs` (`models`) | The host dump byte for byte: preset aliases, parameters, selected frames, validity, the parameters and telemetry reports, keyframe parameters, durations, the PPM frames and the latents' manifest | |
| `image_processor.rs` (`models`) | `PrepareKeyframe`'s stretched and cover-cropped canvases and `BuildKeyframeVision`'s rows for Gufo's 512² keyframe as the C++ build decoded it and six synthetic sizes, and the refused canvas, byte for byte | |
| `presentation.rs` (`models`) | Gufo's presentation invariants (order, modality tags, `<\|image_pad\|>` expansion, the mRoPE cursor) and the host dump's presentations | `minimax_h3_presentation_test.cpp` |

## Kernels

```sh
cargo test --profile gpu-test -p gufo-minimax-h3-kernels --features gpu
cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu \
  --test dit_kernel --test prompt_kernel --test audio_kernel --test sampling_kernel
```

| Test | What it checks | Gufo's |
| --- | --- | --- |
| `kernels/tests/extents.rs` | The probes of the 97 launchers in `kernels/launch.toml`, each with buffers of exactly the declared extent | |
| `dit_kernel.rs` | The DiT kernels with Gufo's inputs, references and tolerances; Gufo's in-place gate checks compare the out-of-place outputs, since the launchers have no in-place gate, and the lookup SwiGLU, whose test-only kernel has no launcher, is compared with `LaunchSwiGlu` bit for bit | `minimax_h3_dit_hip_test.hip --analytic` and `--ops` |
| `prompt_kernel.rs` | Residual add, SwiGLU, row RMSNorm, per-head RMSNorm with RoPE and causal grouped-query attention against host references; no registered host pages are left behind | `minimax_h3_prompt_encoder_hip_test.hip --analytic` |
| `audio_kernel.rs` | Weight norm, Conv1d, alias-free SnakeBeta of a signal and of silence, clipping, ConvTranspose1d | `minimax_h3_audio_vae_hip_test --primitives` |
| `sampling_kernel.rs` | The device Euler update (`HipEulerUpdate`) against its host arithmetic bit for bit, and the arguments it refuses | `minimax_h3_sampling_hip_test.hip` |

Built with ROCm 10.1, every MiniMax function of the kernel crate has the
instructions and resources of the C++ build's (`tools/bench/kernel-isa.py`
against Gufo v0.40.0's binary), and none uses scratch.

## With the checkpoint

Every model test binary runs its tests one at a time (a `SERIAL` lock).
The tests that run by default load at most a few GiB:

```sh
export GUFO_H3_MODEL_ROOT=<snapshot>
cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models \
  --test runtime_hip --test audio_model --test vae_encoder_model \
  --test vision_model --test dit_model --test prompt_model \
  --test image_processor --test presentation
```

The ignored ones load the whole prompt encoder (about 50 GB read), the
VisualVAE (9.7 GiB) or the DiT core (37 GiB): run them on demand, one
binary at a time, on an otherwise idle machine:

```sh
cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models \
  --test prompt_model -- --ignored
cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models \
  --test dit_model -- --ignored
cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models \
  --test video_vae_model -- --ignored
cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models \
  --test denoiser_model -- --ignored --test-threads 1
GUFO_H3_KEYFRAME_512=<png> cargo test --profile gpu-test -p gufo-minimax-h3 \
  --features gpu,models --test e2e_model -- --ignored --test-threads 1
```

| Test | What it checks against the C++ build | Ignored |
| --- | --- | --- |
| `runtime_hip.rs` | Inspecting the root reads no payload; the AudioVAE phase loads in both residency modes and reports its load time and memory (Gufo's `minimax_h3_runtime_hip_test.cpp`) | |
| `audio_model.rs` | The AudioVAE decodes every `vae/` stage with `audio_pcm` from its final latents to the same PCM; a cancelled creation and a cancelled decode fail, and a decode counts at least 300 dispatches (Gufo's `--real` checks); about 1 GiB | |
| `vae_encoder_model.rs` | Of every `keyframe/` stage that ran the encoder: the ImageNet-normalized input, the moments, the first tile's trace (`conv_in`, `down.0` to `down.5`, `norm_out`, `pre_quant`, `moments`) and `EncodeKeyframeLatent`'s anchor; about 1.5 GiB | |
| `vision_model.rs` | The patch builder, the tower's merged output and its three deepstack taps, the same output without taps, a cancelled request; 2 to 3 GiB | |
| `dit_model.rs` | Blocks 0 and 49 at 528, 1,872 and 7,136 rows with both attention kernels (`row_parallel`, `scalar`): `Run`'s retained attention modulation, attention output, MLP modulation and block output, `RunPrepared`'s output, the backend, dispatches, GEMM plan validations and byte counts; the device path on a shared workspace at 1,872 rows | At 37,716 rows (blocks 0 and 49, and the device path of block 49): several GiB of activations |
| `prompt_model.rs` | Four layers (`GUFO_MINIMAX_H3_PROMPT_LAYERS`) of every prompt stage with the prefetch thread, and without it against the C++ build's own run without it (`-no-prefetch` stages), with the stage's layer count, dispatches and byte counts; vision options refused on the text path | All 50 layers, and the multimodal prompt of a keyframe stage |
| `image_processor.rs`, `presentation.rs` | The keyframe stage's canvases, vision rows and presentation (their `gpu,models` tests) | |
| `video_vae_model.rs` | `Decode` and `DecodeSelected` of every `vae/` stage from the final latents it read: the F32 frames and their indices | Yes |
| `denoiser_model.rs` | Each `denoiser/` stage from its own inputs (layer 50, tags, parameters, geometry, initial noise, keyframe anchors): the refined text, block 0's modulation, the layout's SHA-256 and row counts, `Forward(0)`'s video and audio velocities, `Denoise`'s final latents; `dev`, `exact-3`, `fast` (thinned blocks, reuse) and `dev-keyframe` | Yes |
| `e2e_model.rs` | The model of `gufo video` against the C++ `gufo video` runs `cli/dev`, `cli/dev-keyframe` and `cli/exact` (512², 49 evaluations, MP4): the PPM frames, the final latents and the parameters report byte for byte, the telemetry report by its keys and deterministic values, the MP4 by the stream facts `ffprobe` reports | Yes |

Gufo's real-weight checks of the vision tower, VAE encoder, prompt
encoder, denoiser and VisualVAE compare with its teacher fixtures within
tolerances; these tests compare with the C++ build instead. The block
inputs are Gufo's synthetic block profile (`ProfileBlock` of
`minimax_h3_dit_hip_test.hip`), which `cpp_block_dump` records with the
outputs.

## Serving and the command line

```sh
cargo test -p gufo-ext-video -p gufo-video-request -p gufo-video-jobs
cargo test -p gufo-serve --test video_api --test video_jobs --test video_request
cargo test -p gufo --test cli_parity
```

- `gufo-video-request`: Gufo v0.40.0's decoder tests, verbatim without the
  C ABI and the allocator test.
- `gufo-video-jobs`: Gufo v0.41.0's job service tests with a host fake
  (admission, the worker's outcomes, deletion, expiry, recovery, payload
  release, failing host callbacks), verbatim.
- `src/serving/tests/video_request.rs`: the server's request decoding
  through gufo-video-request against a frozen copy of the handler it
  replaced (`video_api_reference`), as Gufo's `video_request_test.cpp`
  does: seeded valid bodies, mutations and edge cases as JSON and as
  multipart forms (drawn with the shared `mt19937_64`, so not the C++
  test's bodies), 2,485 cases with 0 differences.
- `video_api.rs`, `video_jobs.rs`: Gufo's `video_api_test.cpp` and
  `video_jobs_test.cpp` (v0.41.0's, through the job service's host) with a
  fake model (`fake_video`) in place of the registered provider, which
  panics where Gufo's provider hooks throw, and cases of their own for
  keyframe staging with its SHA-256, `job.json` v2 and its recovery, model
  aliases and the `resolve` hook.
- `cli_parity.rs`: the help texts of `gufo video` and `gufo serve video`
  among Gufo's goldens, and `gufo_video_cases`: 20 invocations refused by
  the checks after the parser (`src/cli/tests/fixtures/video_cli_cases.json`,
  written from Gufo's `video.cpp`; replayed against the C++ build on
  December 6, 2026: exit status, standard output and error all equal).

## Recording the C++ dumps

`tests/reference/build.sh` builds the six programs against a Gufo v0.40.0
tree built with its release preset (`$UPSTREAM`, [the C++
reference](../../PARITY.md#the-c-reference)), with the flags of its
`minimax_h3/generation.cpp` and the link line of its `gufo` binary. Each
program writes its stages under `$GUFO_MINIMAX_H3_FIXTURES` (else
`target/minimax-h3` of the current directory), the index last; each file's
header gives its arguments. From the workspace, with `$M` the snapshot,
`$CPP` the C++ build's `gufo` and `$PNG512` Gufo's 512² keyframe:

```sh
export GUFO_MINIMAX_H3_FIXTURES=$PWD/target/minimax-h3
F=$GUFO_MINIMAX_H3_FIXTURES B=$GUFO_MINIMAX_H3_FIXTURES/build
mkdir -p $B && (cd $B && ../../../src/models/minimax_h3/tests/reference/build.sh $UPSTREAM)
cd $F
$B/cpp_host_dump $M                                       # host (CPU only)
printf '%s' 'A red fox walking through snow' > p6.txt     # likewise p60.txt, p1k.txt
$B/cpp_prompt_dump $M p6 p6.txt                           # prompt/p6-L50
$B/cpp_prompt_dump $M p6 p6.txt --layers 4                # prompt/p6-L4
$B/cpp_prompt_dump $M p6-no-prefetch p6.txt --layers 4 --no-prefetch
$B/cpp_block_dump $M 0,49 528,1872,7136 row_parallel,scalar
$B/cpp_block_dump $M 0,49 37716 row_parallel              # the ignored block tests
$B/cpp_denoiser_dump $M dev dev prompt/p6-L50
$B/cpp_denoiser_dump $M exact-3 exact prompt/p6-L50 --steps 3
$B/cpp_denoiser_dump $M fast fast prompt/p6-L50
$B/cpp_vae_dump $M dev dev denoiser/dev --video both --audio
$B/cpp_vae_dump $M exact-3 exact denoiser/exact-3 --video selected --audio
$B/cpp_keyframe_dump $M dev-first-last dev p6.txt \
  --first $PNG512 --last host/keyframe-1664x928.png
$B/cpp_keyframe_dump $M exact-first-last exact p6.txt \
  --first $PNG512 --last host/keyframe-1664x928.png
$B/cpp_keyframe_dump $M exact-last-1664 exact p6.txt \
  --last host/keyframe-1664x928.png --no-multimodal
$B/cpp_denoiser_dump $M dev-keyframe dev keyframe/dev-first-last --keyframes
$B/cpp_vae_dump $M dev-keyframe dev denoiser/dev-keyframe --video selected
for c in dev dev-keyframe exact fast; do mkdir -p cli/$c; done
$CPP video --model $M --preset dev --seed 42 --frames-dir cli/dev/frames \
  --latents-dir cli/dev/latents --report cli/dev/report.json \
  --parameters cli/dev/parameters.json 'A red fox walking through snow'
$B/cpp_vae_dump $M dev-cli dev cli/dev/latents --video selected
```

`p60` and `p1k` are prompts of 57 and about 1,100 tokens (any will do: the
tests read each stage's own IDs); run the prompt dumps for each of `p6`,
`p60` and `p1k`. The other CLI cases are the same `gufo video` command
with `--first-frame $PNG512 --last-frame host/keyframe-1664x928.png`
(`dev-keyframe`), with `--preset exact --output cli/exact/video.mp4` and the
frames (`exact`), and with `--preset fast --output cli/fast/video.mp4`
without frames (`fast`). The end-to-end tests use the fox prompt and seed
42. The stages hold about 5 GB; recording them took about half an hour on
a gfx1151 (December 7, 2026), the denoiser and CLI stages at up to 37 GiB of
GTT.

## Results

On a gfx1151 with ROCm 10.1, against the stages recorded from the C++ build
of v0.40.0 on December 7, 2026. Update a row's result and date when its
tests run again.

| Test | Result | Date |
| --- | --- | --- |
| `extents.rs` (kernel crate) | 1/1; passes in the full gate | 2026-12-11 |
| `sampling_kernel.rs` | 2/2; passes in the full gate | 2026-12-11 |
| `audio_kernel.rs` | 1/1; passes in the full gate | 2026-12-11 |
| `prompt_kernel.rs` | 5/5; passes in the full gate | 2026-12-11 |
| `dit_kernel.rs` (`--analytic` and `--ops`) | 14/14; passes in the full gate | 2026-12-11 |
| `audio_model.rs` | 2/2; passes in the full gate | 2026-12-11 |
| `vae_encoder_model.rs` | 2/2; passes in the full gate | 2026-12-11 |
| `vision_model.rs` | 4/4; passes in the full gate | 2026-12-11 |
| `dit_model.rs` at 528, 1,872 and 7,136 rows and the device path | 13/13 (766 s); passes in the full gate | 2026-12-11 |
| `dit_model.rs` at 37,716 rows (ignored) | 3/3 (16 s), against the stages recorded the same night | 2026-12-11 |
| `video_vae_model.rs` (ignored) | 1/1 (80 s) | 2026-12-11 |
| `denoiser_model.rs` (ignored) | 4/4; the keyframe-conditioned case again 1/1 | 2026-12-09, 2026-12-11 |
| `prompt_model.rs` (with the ignored ones) | 5/5, since the fix of its weight path (`44e8f65`, [experiments](EXPERIMENTS.md#prompt-encoder-weights-in-pinned-copies)); the full gate and the ignored two (90 s) again | 2026-12-11 |
| `e2e_model.rs` (ignored) | 3/3 (300 s) in two processes, `dev` and the keyframe case together, and the keyframe case alone twice; once, the keyframe case differed from the C++ run ([experiments](EXPERIMENTS.md#a-keyframe-run-that-differed-once)) | 2026-12-11 |
| `runtime_hip.rs`; the `gpu,models` tests of `image_processor.rs` and `presentation.rs` | Pass in the full gate | 2026-12-11 |

On the host (December 6, 2026), every comparison with the host dump is
equal (`host_dump.rs`, `host_dump_pipeline.rs`, `image_processor.rs`,
`presentation.rs`, `vae_plans.rs`, `denoiser_host.rs`), and the serving,
request and command-line checks above pass.

## Open

- The keyframe end-to-end case differed from the C++ run once in six runs
  ([experiments](EXPERIMENTS.md#a-keyframe-run-that-differed-once)): the
  cause is not found.
- `exact-1344x768` runs nowhere: its 49 evaluations at 37,716 rows take
  about 75 minutes of denoising alone, so the full resolution rests on the
  block tests at 7,136 and 37,716 rows. The `aggressive` preset has no
  device run either; its schedules and plans are in the host dump. The
  `cli/fast` run is recorded, but no end-to-end test compares it (the
  `fast` denoiser is compared).
- The RoPE and timestep tables are private to Gufo's `denoiser.hip` and not
  dumped; the refined text, block 0's modulation and `Forward(0)` check
  them. The keyframe-conditioned denoise is recorded for `dev` only.
- The MP4's bytes are not compared, only its stream facts: the encoder is
  the `ffmpeg` program of the machine. `media.rs` prints a skip and passes
  without `ffmpeg`, as Gufo's test exits 77, where the repository's rule
  wants a missing program to fail.
- `gufo serve video` has no functional suite: the job service and API are
  checked with a fake model only.
- Speed, load time and memory are not compared with the C++ build yet
  ([experiments](EXPERIMENTS.md)).
