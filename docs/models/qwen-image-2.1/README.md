# Qwen-Image-2.1

Speed: [performance](../../PERFORMANCE.md#qwen-image-21) · Quality:
[Gufo's quality report](https://github.com/gufo-org/gufo/blob/v0.35.0/docs/internal/models/qwen-image-2.1/QUALITY.md),
which applies because the images are Gufo's ([verification](#verification)).

Native HIP image generation and editing on AMD Strix Halo (`gfx1151`). Loads
BF16 safetensors directly; Python is not needed for inference. The checkpoint
contains a diffusion transformer, Qwen3-VL prompt encoder and RGBA VAE. The
same engine runs the eight-step [Turbo checkpoint](#qwen-image-21-turbo),
merges [LoRA adapters](#lora-adapters) per request, and runs true
classifier-free guidance and image to image. Besides the OpenAI Images API it
serves the [A1111 API](../../SERVER.md#a1111-image-api) that Open WebUI and
SillyTavern speak.

Weights use the **non-commercial Qwen Research License**, separate from rusty-gufo's
license. See the [pinned sources and model contract](../../../src/models/qwen_image_21/UPSTREAM.md).

Download about 33.1 GB and start the server:

```sh
./target/release/gufo model install qwen-image-2.1
./target/release/gufo serve image --model qwen-image-2.1 \
  --served-model-name Qwen-Image-2.1 --port 8080
```

`gufo model install` fetches the checkpoint at the checked revision
(`b3179ad3`) and verifies each file's SHA-256 ([model files](../../CLI.md#model-files));
`MODEL_DIR=$(hf download Qwen/Qwen-Image-2.1 --revision
b3179ad355be050328e483a9dfdd9e60cd62adfa)` gives the same directory to pass as
`--model "$MODEL_DIR"`.

Generate an image:

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen-Image-2.1","prompt":"A red ceramic teapot on a wooden table",
       "size":"1024x1024","seed":42}' > response.json
```

Edit with multiple references, in the order they are uploaded. For a single
reference, keep just one `image[]` field:

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/images/edits \
  -F model=Qwen-Image-2.1 \
  -F 'image[]=@object.png' -F 'image[]=@room.png' \
  -F 'prompt=Place the object from the first image in the room from the second image' \
  -F size=1024x1024 -F seed=42 > response.json
```

Both use the OpenAI Images response format. Save the first PNG:

```sh
jq -r '.data[0].b64_json' response.json | base64 --decode > output.png
```

| Setting | Behavior |
| --- | --- |
| `size` | Default `auto`: 1024² generation; reference aspect ratio for edits. Explicit sides must be multiples of 32, at most 4096 per side and 4.5 megapixels total, which covers every [recommended aspect ratio](https://huggingface.co/Qwen/Qwen-Image-2.1#supported-aspect-ratios). |
| `seed`, `steps` | Seeded replay within the same build and request configuration. The default is the checkpoint's: 40 steps (range 2–100; fewer steps change quality), Turbo 8 (only 8); `gufo serve image --steps-default N` changes the default. |
| `n` | 1–10 outputs with independent seeds; requests execute serially on the GPU. |
| References | Up to 10 PNG/JPEG/WebP uploads, 20 MiB encoded and 32 megapixels combined; the HTTP body limit (`--max-request-bytes`, 128 MiB by default) also applies. |
| `background` | `auto`, `transparent`, or `opaque` (composite over white). |
| `negative_prompt` | Text the image should move away from, used when `guidance_scale` is above 1. |
| `guidance_scale` | 0 to 100, default 1 (off). Above 1 turns on true classifier-free guidance; each step runs twice, so it takes about twice as long. Without `negative_prompt`, the negative side is an empty prompt. |
| `strength` | 0.01 to 1 (the default). Below 1, as Diffusers' image to image, only the last `steps` × `strength` steps run, from the noised start image. With `size` `auto`, the output keeps the start image's size, rounded to multiples of 32. |
| `image` | Start image of a JSON generation: base64 PNG or JPEG, or a `data:` URL. URLs are not fetched. |
| `mask` | Edits only: a PNG the size of the first image. rusty-gufo resizes it to the output size and repaints every 16 × 16 block holding a pixel with alpha below 128; the rest is kept, at any `strength` (at 1 from pure noise). A mask that repaints no block is refused. Describe the whole new image; upload the image twice to also keep it as a reference. |

Edit noise combines `seed` with the resized reference pixels, image to image
and inpainting noise also with the resized start image. The same edit replays exactly,
including after restarting the server, while editing an image with its
generation seed does not reuse its original noise.

Each condition row (text token, or a quarter of a reference image token)
keeps its keys and values for every step. A request with more condition rows
than one megapixel reference brings (about 6,144) releases the text encoder
until the next request, fills those caches before the first step in chunks,
and is refused with HTTP 503 `insufficient_gpu_memory` when the free GPU
memory cannot hold them; fewer or smaller references fit. The next request
then loads the text encoder again (16 GB).

The official repository recommends 2048²; rusty-gufo follows the pinned Diffusers
1024² default. Set `size` explicitly for larger output. Output is PNG/base64;
URL output, streaming and `input_fidelity` are unsupported.
OpenAI SDK clients use the local `/v1` base URL; `seed`, `steps`,
`negative_prompt`, `guidance_scale` and `strength` are extensions supplied
through `extra_body` (both endpoints). Below full `strength` or with a `mask`,
an edit's first image is the start image and further images stay references.
Unknown fields are ignored. The A1111 `img2img` route takes a `mask` too
(white repaints, `inpainting_mask_invert` swaps the sides).

For llama-swap, add this model and send the same requests to the proxy:

```yaml
models:
  Qwen-Image-2.1:
    cmd: >
      /path/to/gufo serve image --model "$MODEL_DIR"
      --served-model-name Qwen-Image-2.1 --port ${PORT}
```

For larger uploads, raise `--max-request-bytes` (128 MiB by default) and the
proxy's body limit.
`/health`, `/ready` and `/v1/models` are available.

## Qwen-Image-2.1-Turbo

Turbo is a separately trained checkpoint (about 32.5 GB, same license) with a
fixed eight-step schedule: its `model_index.json` lists eight `sample_sigmas`,
which replace the base model's dynamic shift. It runs on the same server, API
and editing paths:

```sh
./target/release/gufo model install qwen-image-2.1-turbo
./target/release/gufo serve image --model qwen-image-2.1-turbo \
  --served-model-name Qwen-Image-2.1-Turbo --port 8080
```

Omit `steps` or pass `8`; any other value, also from `--steps-default`,
returns HTTP 400.

With the `hf` tool: `hf download Qwen/Qwen-Image-2.1-Turbo --revision
fc13ba1986fcb905854dc8de2f52eee395f49b5b --exclude 'assets/*'`.

Omit `steps` or pass `8`; any other value returns HTTP 400. Its loader also
reads a single safetensors file per component and the combined
`processor/processor_config.json`, which the Turbo snapshot uses for its text
encoder and processor.

## LoRA adapters

Register LoRA safetensors published for `Qwen/Qwen-Image-2.1` at startup and
select them per request by name:

```sh
./target/release/gufo serve image --model "$MODEL_DIR" \
  --lora voxel=/models/loras/Qwen-Image-2.1-Voxel-Style-3000.safetensors \
  --lora fix=/models/loras/qwen-image-2.1-fix-1.0-comfy.safetensors \
  --lora-default fix:0.8
```

`--lora NAME=PATH` (repeatable; names of 1–64 characters `A-Z a-z 0-9 . _ -`)
parses every file against the transformer at startup; an unsupported file
stops the server with `<file>: <tensor>: <reason>`. `--lora-default
NAME:SCALE` (repeatable) lists the adapters applied, in order, to requests
that omit `loras`.

Generation JSON and edit forms accept `loras`, applied in order (in a
multipart form the field value is this JSON text):

```json
{"model": "Qwen-Image-2.1", "prompt": "A small cottage beside a lake at sunset",
 "size": "1024x1024", "seed": 7,
 "loras": [{"name": "voxel", "scale": 0.8}, {"name": "fix"}]}
```

Omitting `loras` applies the `--lora-default` set; `[]` applies none. Each
entry names a registered adapter (never a path) and an optional `scale`
(default 1, at most 10 in magnitude; 0 skips the entry); up to 16 entries,
each name once. Seeded replay needs the same seed and the same `loras` list
in the same order.

The A1111 routes select adapters by their listed `path` in a `lora` array
(`[{"path": ..., "multiplier": ...}]`, stable-diffusion.cpp's form).
`GET /sdapi/v1/loras` lists the registered adapters in registration order, in
the Automatic1111 and stable-diffusion.cpp shape plus the scales in use:

```json
[{"name": "style", "alias": "style", "path": "style.safetensors",
  "display_path": "style.safetensors",
  "metadata": {"format": "peft+alpha", "targets": 224, "rank": "16-16"},
  "default_scale": 0.5, "active_scale": 0.8}]
```

`path` is the file name, or `NAME/<file name>` when several adapters share a
file name (`display_path` then shows the path given to `--lora`). `targets`
counts the base weights the adapter patches. `active_scale` is the scale
merged into the weights now (none while a switch runs or after a failed one),
`default_scale` the `--lora-default` one.

| Layout (any of the prefixes `diffusion_model.`, `transformer.`, `base_model.model.`, `diffusion_model.transformer.` or none) | Example |
| --- | --- |
| PEFT `X.lora_A.weight` / `X.lora_B.weight`, optional `X.alpha` | Most adapters |
| DiffSynth `X.lora_A.default.weight` / `X.lora_B.default.weight` | `prithivMLmods/Qwen-Image-2.1-*` |
| Bare `X.lora_A` / `X.lora_B` and `X.lora_down` / `X.lora_up` | `Haverbex/Qwen-Image-2.1-UltraFast` |
| `X.lora_down.weight` / `X.lora_up.weight` + `X.alpha` (ComfyUI) | `t8star/*-comfy` |
| Diffusers `X.lora.down.weight` / `X.lora.up.weight` | `lightx2v/Qwen-Image-2.1-Lightning` |
| Kohya `lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight` + `.alpha` | ComfyUI-fused exports |
| Fused `img_mlp.gate_up` pairs (rows: `gate_layer`, then `proj`) | `Danrisi/samsung_qwen2.1` |
| Full deltas `X.diff`, including 1-D norm weights, mixed with pairs of any rank | `nynxz/Qwen-Image-2.1` |
| DoRA `X.dora_scale` on the output axis | `e-n-v-y/Qwen-Image-2.1-Fix` |

A pair's scale is `alpha / rank`, with `alpha` from `X.alpha`, else from the
Diffusers `lora_adapter_metadata` (`lora_alpha`; rsLoRA `alpha / sqrt(rank)`),
else `alpha = rank`; a one-element `X.scale` tensor (stable-diffusion.cpp) is
the scale itself and wins over `X.alpha`. Refused, naming the first offending
tensor: other architectures (Qwen-Image 1.x/Edit with 60 blocks, Flux,
SD/SDXL), text-encoder adapters, LyCORIS LoHa/LoKr/OFT/LoCon, bias deltas,
full replacement weights, input-axis DoRA and dtypes other than BF16, F16 and
F32. Semantics follow
[ComfyUI](../../../src/models/qwen_image_21/UPSTREAM.md#lora-adapters).

Each patched weight is merged in FP32 from its uploaded BF16 copy, the
adapters in request order, and rounded to BF16 once. When the selected set
changes, the weights whose terms change are rebuilt from the checkpoint
before the request starts (never by subtraction), so returning to an earlier
set or to none is bit-identical; the request log reports the switch as
`lora_ms`, which `total_ms` includes. Kernels, step time and resident weight
memory are the base model's, and without `--lora` generation is unchanged.


## Verification

Every observed tensor and the image of the parity cases match fixtures
recorded from Gufo's C++ engine bit for bit, guided, image to image,
inpainting and multi-reference requests included, as does the PNG decoding
of the image inputs. Against Gufo 0.35.0's C++ server, Turbo generations
and edits, guided and image to image requests, A1111 requests, and
generations and edits with the published DoRA adapter
`e-n-v-y/Qwen-Image-2.1-Fix` give the same pixels for the same seeds, and
merged LoRA weights equal the C++ engine's bit for bit on synthetic adapters
that cover every merge path. The checks are listed in
[Qwen-Image-2.1 checks](../../development/models/qwen-image-2.1/CHECKS.md).
