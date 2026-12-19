# Qwen3.8 27B

Dense text/image model on gfx1151. Production target GGUFs are **UD-Q4_K_XL**
(16.45 GiB weights) and **UD-Q8_K_XL** (29.30 GiB); request state and an optional
draft/projector need additional memory. BF16 targets are reference-only.

Speed: [performance](../../PERFORMANCE.md#qwen38-27b) · Quality:
[Gufo's quality report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-27b/QUALITY.md),
which applies because the outputs are Gufo's ([verification](#verification)).

## Load and run

```sh
./target/release/gufo model install qwen27-q4    # or qwen27-q8
MODEL=qwen27-q4
DRAFT=~/.local/share/gufo/models/qwen27-q4/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
./target/release/gufo chat --model "$MODEL"
./target/release/gufo serve llm --model "$MODEL" --speculative dflash2 \
  --dflash-model "$DRAFT" --sessions 2 --context 32768
```

`gufo model install` fetches the target, the BF16 image projector and the
DFlash2 draft at the revisions below, verifies their SHA-256 and prints the
paths of the draft and the projector ([model files](../../CLI.md#model-files)).
`qwen27-q8` pins the UD-Q8_K_XL of revision `ce331efc`, as Gufo does; the
checks use that of revision `4ca72078`. With the `hf` tool:

```sh
hf download unsloth/Qwen3.8-27B-GGUF \
  --revision ce331efc48d5722b4b8041f72793e530eae18d9b \
  Qwen3.8-27B-UD-Q4_K_XL.gguf mmproj-BF16.gguf \
  --local-dir models/qwen3.8-27b
hf download z-lab/Qwen3.8-27B-DFlash2-GGUF \
  --revision 2d9571f8ce46e151f61c6499c99dee6079e1d610 \
  Qwen3.8-27B-DFlash2-Q4_K_M.gguf --local-dir models/qwen3.8-27b
MODEL=models/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf
DRAFT=models/qwen3.8-27b/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
./target/release/gufo chat --model "$MODEL"
./target/release/gufo serve llm --model "$MODEL" --speculative dflash2 \
  --dflash-model "$DRAFT" --sessions 2 --context 32768
```

Substitute `Qwen3.8-27B-UD-Q8_K_XL.gguf` for Q8, at revision
`4ca720788d1e01f1bff70c033e0d0028fd02e502`, which the checks use. Targets and
drafts need not have matching precision. Use the Q4_K_M DFlash2 draft with either target.

| Mode | Selection | Behavior |
| --- | --- | --- |
| AR | No speculative option | Target-only generation. |
| DFlash2 | `--speculative dflash2 --dflash-model PATH` | Adaptive blocks of up to 7 proposals. |

The DFlash2 block head scores the target head's first 98,304 rows plus a
per-request table of 1,024 rows (the special tokens, then the request's own
rarer tokens) while the request's recent tokens stay in that vocabulary;
verification still covers the full vocabulary, so greedy output is unchanged.

In `serve`, a request decoding alone can verify a prompt-lookup copy wider
than the DFlash2 block: greedy requests, and sampled ones without a seed.
Copy-only steps start at the ordinary eight rows; two whole copies in a row at
the current width double it, up to 64 rows, and any rejected copy returns it
to eight. The wide pass shares every projection across its rows and runs
attention in eight-row segments, so each row's logits and DFlash2 target
features equal those of consecutive ordinary verifications. Rollback replays
the captured recurrent inputs of every kept row, so the session's SSM replay
ring grows from 16 to 64 rows (about 91 MiB) on first use; the resource claim
includes it, and the load narrows the widest pass when the configured
sessions would not fit. When more than eight rows are kept, the draft injects
all but the last at once, so snapshots and batched steps still hold at most
eight pending rows. Seeded sampled requests and batched steps keep the
ordinary width.

A request cancelled during its prompt keeps the 4,096-token prefill passes it
completed, in AR and DFlash2: the pass in progress stops between two layers
and returns to its start, so the prompt sent again continues after the last
completed one (as in Gufo 0.34.0). Each session holds a second recurrent
state for this (about 159 MB), which its resource claim includes.

Greedy speculation must match AR. Sampled modes preserve the target policy,
but AR and speculation need not share the same-seed sequence. See the
[quality contract](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-27b/QUALITY.md). Thinking/template controls and HTTP
sampling defaults are described in [the server guide](../../SERVER.md#reasoning-controls).

## Text adapters

Load a GGUF LoRA with `gufo serve llm --model "$MODEL" --lora adapter.gguf`,
or a llama.cpp control vector with `--steering-ablation PATH:SCALE` or
`--steering-addition PATH:SCALE` (Gufo #1536, #1978). Add
`--lora-init-without-apply` to start with stock defaults; a request then
selects the first file with `"lora":[{"id":0,"scale":1}]`. Several files may
update the same projection; they apply in registration order. Request and
default scales, and how selections share the cache and passes, are in the
[server guide](../../SERVER.md#text-adapters).

Both Q4 and Q8 accept dense factors for attention (`attn_q`, `attn_k`,
`attn_v`, `attn_output`), recurrent layers (`attn_qkv`, `attn_gate`,
`ssm_alpha`, `ssm_beta`, `ssm_out`) and the FFN (`ffn_gate`, `ffn_up`,
`ffn_down`), at ranks 1 to 512. Gate and up updates apply before SwiGLU;
a layer with either runs those projections apart from the activation. Use the
base GGUF's tensor layout, as in llama.cpp: in `attn_q` each head's query and
output gate are interleaved, and the recurrent value heads keep the ordinary
converter's tiled order. Files that target other tensors are refused, and so
are Hadamard-folded checkpoints, whose residual basis is rotated.

Ablation removes each layer's unit direction from both of its residual
writes (attention or recurrent output and FFN down); addition adds the scaled
vector to the FFN down write, which matches llama.cpp `--control-vector`.

Each registered file holds its factors in device memory, even at scale zero.
A factor tensor that fits F16 is rounded to it (ties to even), so adapted
output can differ slightly from FP32 factors; F16 files are stored exactly.
Adapted requests run eagerly; a selection of steering vectors alone keeps the
captured decode step with its terms baked in, captured apart from stock. The
DFlash2 drafter keeps its own weights and the adapted target verifies its
blocks. Without a registered adapter, a server reserves nothing for them;
the first LoRA file adds a 128 KiB rank scratch that every session shares
(Gufo reserves it in every session).

## Images

Use the matching `mmproj-BF16.gguf` beside the target or pass `--mmproj PATH`.
`prompt` and `chat` upload vision weights with the first image; `serve`
prepares them before it reports ready. Repeat `--image` in `prompt` or `chat`; chat
attaches them to the first user turn. Images count toward context capacity.

```sh
./target/release/gufo prompt --model "$MODEL" --image photo.jpg \
  --prompt "Describe this image." --temperature 0
```

Send an image to the server:

```python
import base64, json, urllib.request
image = base64.b64encode(open("photo.jpg", "rb").read()).decode()
body = {"model": "vision-test", "temperature": 0, "max_tokens": 64,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}},
            {"type": "text", "text": "Describe this image."}]}]}
request = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
print(urllib.request.urlopen(request).read().decode())
```

Start that server with `--served-model-name vision-test`. Ordered text/image
parts, multiple images and later turns work with AR/DFlash2 and caches.
PNG/JPEG data URLs and public HTTPS are supported; the images of a request
share 3/4 of `--max-request-bytes` (96 MiB by default, at least 20 MiB) and 15
seconds of downloading. Each image is capped at 20 MiB and 32 megapixels;
private/loopback/link-local destinations are rejected.
Official dynamic resizing allows 64–16384 merged image tokens. `detail: low`
scales the image down to fit within 512 × 512 pixels and keeps its aspect ratio,
so it uses at most 256 merged image tokens and never more than `auto`.
`detail: high`, `original`, and `auto` use the full range, and `auto` is the
default.

Image numbering is off by default; `--add-vision-id` or
`chat_template_kwargs: {"add_vision_id": true}` adds `Picture N:` prefixes.
Cache identity includes processed pixels, placement, preprocessing version and
projector contents. See [vision checks and limits](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-27b/QUALITY.md#vision).


## Verification

Prefill and greedy generation reproduce the logits of Gufo v0.34.0's C++
build bit for bit, and every workload of the
[A/B comparison](../../development/PARITY.md#performance-against-gufo)
(autoregressive, DFlash2, serving, sampled) gave the same outputs on both
builds. The checks are listed in
[Qwen3.8 27B checks](../../development/models/qwen3.8-27b/CHECKS.md).
