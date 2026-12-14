# MiniMax H3

MiniMax H3 generates short videos with sound from a text prompt. rusty-gufo
runs the FL2VA path of
[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) from its
BF16 and F32 safetensors, with Gufo v0.40.0's engine and kernels, through
`gufo video` and `gufo serve video`, and writes an MP4: H.264 at 24 frames
per second with stereo AAC sound at 32 kHz.

A video can also start from a first frame, end on a last frame, or both.
Image references, reference videos (Ref2VA) and 2K regeneration are not
supported.

Speed: not measured on rusty-gufo yet ([verification](#verification)) ·
Quality: [Gufo's quality report](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/minimax-h3/QUALITY.md),
which applies because the frames and sound are Gufo's.

## Files

The weights use the **MiniMax H3 Community License Agreement**, separate from
rusty-gufo's license; accept it on the model's Hugging Face page before you
download them, and read the
[third-party notices](../../../THIRD_PARTY_NOTICES.md). rusty-gufo ships no H3
weights or tokenizer.

| Item | Pinned identity |
| --- | --- |
| MiniMaxAI/MiniMax-H3, FL2VA | revision `42ed227ee7df40d41602854ae760620d6eb651fe` |
| Source manifest SHA-256 | `00a83367b87017f1f3d5547a963b20567a46d7aea44f0aac495c816147720d89` |
| License, August 2, 2026, SHA-256 | `59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44` |

```sh
./target/release/gufo model install minimax-h3
```

`gufo model install` fetches the FL2VA files at the pinned revision, about
144 GB, and verifies each file's SHA-256
([model files](../../CLI.md#model-files)); Hugging Face gives them to an
account that accepted the license, so set `HF_TOKEN` or run `hf auth login`
first. `--model minimax-h3` then names the installed directory.

The `hf` tool gives the same directory:

```sh
hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include LICENSE README.md model_index.json "FL2VA/**" \
  --local-dir models/MiniMax-H3
jq -r '.files[] | "\(.sha256)  \(.path)"' \
  src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json \
  | (cd models/MiniMax-H3 && sha256sum --check --quiet)
```

The check runs from a rusty-gufo source checkout, compares every file with
the pinned source manifest and executes no code from the download; pass the
directory as `--model models/MiniMax-H3`. `gufo` carries the same manifest
built in and checks the model against it whenever it loads the model: the
safetensors indexes, and each shard's size and header with its tensor names,
dtypes, shapes and offsets. Missing or partial shards, and shards laid out
otherwise than the pinned revision's, are refused before any weight loads.
This check reads no payload, so only the SHA-256 checks above, or `gufo model
verify` for an installed model, find changed bytes. GGUF, converted and
quantized files are not supported.

MP4 output needs the `ffmpeg` (with libx264) and `ffprobe` programs on `PATH`,
or named by `GUFO_FFMPEG` and `GUFO_FFPROBE`; the
[container](../../../README.md#container) has them. The `dev` preset writes
PPM frames and needs neither.

## Presets

| Preset | Canvas → output | Frames in `gufo video` | Speed and quality |
| --- | --- | ---: | --- |
| `exact` | 512 × 512 | 22 | The released schedule: 49 denoising steps over all 50 transformer blocks |
| `exact-1344x768` | 1344 × 768 | 124 | The released schedule at full resolution |
| `fast` | 384 × 384 → 512 × 512 | 22 | 19 steps over 45 blocks; the transformer runs on every second step and the velocity is extrapolated in between; approximate |
| `aggressive` | 320 × 320 → 512 × 512 | 22 | Like `fast` over 40 blocks, running on every third step; approximate |
| `dev` | 256 × 256 | 22 | Four steps, no audio and no MP4: frames 0, 11 and 21 as PPM files, for checking a setup |

At 24 frames per second, 22 frames last 0.9 seconds and 124 frames five. The
server takes the length from a request's `seconds`; `gufo video` takes the
preset's unless `--frames` sets it. The command-line options that override a
preset are in the [CLI guide](../../CLI.md#video-generation).

## Run

Check a setup with the `dev` preset, which writes three frames:

```sh
./target/release/gufo video --model minimax-h3 \
  --preset dev --seed 42 --frames-dir h3-preview --profile \
  "A red fox walking through snow"
```

It writes `h3-preview/frame-0000.ppm`, `frame-0011.ppm` and `frame-0021.ppm`,
with the reports `h3-preview.parameters.json` and `h3-preview.telemetry.json`
beside the directory. `--profile` prints each phase's progress to standard
error and the timing and memory report at the end.

Five seconds at 512 × 512:

```sh
./target/release/gufo video --model minimax-h3 \
  --preset exact --frames 124 --output fox.mp4 \
  "A red fox walking through snow"
```

`--preset exact-1344x768 --output fox.mp4` gives five seconds at full
resolution. The reports go to `fox.mp4.parameters.json` and
`fox.mp4.telemetry.json`; the parameters report keeps the prompt's SHA-256,
never the prompt.

Start a video server:

```sh
./target/release/gufo serve --port 8080 video \
  --model minimax-h3 --root video-jobs --ttl 3600
```

`POST /v1/videos` takes JSON or multipart form data and returns a job:

```sh
id=$(curl -sS http://127.0.0.1:8080/v1/videos \
  -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3","prompt":"A red fox walking through snow",
       "size":"512x512","seconds":5,"gufo":{"seed":42}}' | jq -r .id)
curl -sS http://127.0.0.1:8080/v1/videos/$id                 # status, progress
curl -sS -o fox.mp4 http://127.0.0.1:8080/v1/videos/$id/content
```

The server checks the model directory against the manifest at startup and
loads the weights for each job, so it holds no model memory while idle. The
[server guide](../../SERVER.md#videos) gives the request fields, the job
status, downloads, cancellation, expiry and errors.

## First and last frames

Pass `--first-frame FILE`, `--last-frame FILE` or both to `gufo video`, or
`first_frame` and `last_frame` to `POST /v1/videos` as multipart file parts or
base64 `data:` URLs. The server never fetches remote URLs. PNG, JPEG and WebP
files up to 20 MiB work; PNG and JPEG files are turned as their EXIF
orientation says.

The first frame (or a lone last frame) sets the video's aspect ratio, between
1:4 and 4:1; the preset sets its size: the short edge and pixel count of its
canvas, with both sides rounded to multiples of 32. A 1664 × 928 frame gives a
1376 × 768 video with `exact-1344x768` and 672 × 384 with `exact`; `fast` and
`aggressive` scale their output as they do without a frame. The first frame
is stretched onto that canvas, which only absorbs the rounding, and a last
frame next to a first one is cropped to fit. With `dev`, frames far from
square are refused because the canvas would fall below the vision encoder's
65,536 pixels. `fast` and `aggressive` follow the frames less closely than
`exact`.

The telemetry report gives the canvas that was generated; the parameters
report and the server's job status keep the requested preset and `size`. A
frame outside 1:4 to 4:1 fails the generation: `gufo video` exits with status
1, and a server job ends `failed`.

## Limits

- Strix Halo (`gfx1151`) only: the kernels use its matrix instructions.
- Over HTTP, `size` is `512x512` (`exact`, `fast`, `aggressive`) or
  `1344x768` (`exact-1344x768`). `seconds` is 1, or 5 to 14.375; the server
  rounds up to the frame counts the model supports (5 seconds gives 124
  frames, 14.375 the most, 345). `dev` needs `size: "256x256"` and
  `gufo.output_format: "ppm"`, and returns one frame.
- `gufo video --frames` takes 22 + 17n frames, up to 345.
- The prompt can be up to 4,096 tokens.
- The server runs one video at a time and queues one more; further requests
  get HTTP 429.
- Finished videos are deleted `--ttl` seconds after they end, 3600 by
  default; they survive a server restart until then, while queued and running
  jobs do not.

`DELETE /v1/videos/{id}` cancels a job at any stage and deletes its files.
Saved job status holds no prompt, and the job's parameters report only its
SHA-256.

The engine is the Rust crate
[`src/models/minimax_h3`](../../../src/models/minimax_h3) over Gufo's HIP
kernels in its `kernels` crate; the job service is Gufo's Rust crate
`gufo-video-jobs`, which `gufo-serve` hosts and serves over HTTP through the
`gufo-ext-video` contract. The
[pinned sources](../../../src/models/minimax_h3/UPSTREAM.md) list what comes
from Gufo.

## Verification

The engine keeps Gufo v0.40.0's kernels verbatim and its numerical contract,
so a request is meant to give the C++ build's latents, frames and sound bit
for bit. The end-to-end checks run Gufo's command-line cases (`dev`, `dev`
with a first and a last frame, `exact`) and compare the PPM frames, the final
latents and the parameters report with the C++ build's byte for byte, and the
MP4 by the stream facts `ffprobe` reports, since the encoder's bytes are not
part of the contract. They and the component checks are listed in
[MiniMax H3 checks](../../development/models/minimax-h3/CHECKS.md).
