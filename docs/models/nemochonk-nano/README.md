# NemoChonk Nano 95B-A7B (Mistral 5)

Mistral's 95B mixture-of-experts model with 7B active parameters, also
called Mistral 5, that reads text and images and writes text, on gfx1151.
Supported target: Unsloth's `UD-Q4_K_XL` GGUF of the Preview release, whose
experts keep the MXFP4 format. Optional MTP layer for speculative decoding;
optional BF16 vision projector.

## Files

All files come from `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` at
`25d0e9572ce7fec24a70273d1b1e745f5f052290`:

| File | Needed for |
| --- | --- |
| `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` and `-00002-of-00002.gguf` | Text |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` | MTP |
| `mmproj-BF16.gguf` | Images |

```sh
gufo model install nemochonk-nano-95b-a7b-q4
```

Install fetches every file (53 GB for the model, 3.5 GB for the MTP layer,
3.4 GB for the projector), with their SHA-256 checked
([model files](../../CLI.md#model-files)), and prints each file's path. Pass
the first of the two model files to `--model`; the second is found beside
it.

## Run

```sh
MODEL=.../UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
./target/release/gufo chat --model "$MODEL"
./target/release/gufo serve llm --model "$MODEL" --mmproj .../mmproj-BF16.gguf \
  --speculative mtp --mtp-model .../mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

Requests name the model `nemochonk-nano-95b-a7b-q4`. Without `--context`, a
session gets the model's native context of 1,048,576 tokens; its attention
rows are mapped only as a conversation grows.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | The model produces one token per step. |
| MTP | `--speculative mtp --mtp-model PATH` | The model's extra layer proposes up to three tokens, a further one only after one it gives at least 0.7; one step checks them. Where the context repeats an earlier passage, up to seven tokens are copied from there instead. |

At temperature 0, MTP gives exactly AR's tokens; it changes only the speed.
Sampled answers follow the same distribution, but the same seed gives
different text with and without MTP. Requests decoding together
(`--sessions` above 1) share one step; when more than two decode at once,
the step drafts nothing and runs each request's token, which is faster for
that many. Other drafters are refused.

## Images

`--mmproj` loads the vision projector; without it, requests with images are
refused. User messages and tool results take PNG, JPEG and WebP images;
images in system or assistant messages are refused. Each image is read at
its own size, scaled down to fit 1,540 x 1,540 pixels (`detail` is
ignored), and costs one token per 28 x 28 pixels plus one per row: a 1,540
x 1,000 image takes 2,016 tokens. Transparent pixels are read over white.

An image is encoded when a prefill first reaches it, and its rows are kept
for later requests with the same file (256 MiB, about seven of the largest
images). A prompt's cache identity covers the projector and every image's
position, size and bytes, so a cached prefix is reused only with the same
images in the same places. `gufo prompt` and `gufo chat` load `--mmproj` but
refuse `--image`, as for the other models without a driver of their own:
send images through `gufo serve`.

## Sampling and thinking

The server's defaults are the model card's: temperature 1 and min-p 0.005,
no top-k or top-p truncation, at every effort. Requests can override each
value. `gufo prompt` and `gufo chat` keep the command line's sampling
instead, greedy unless `--temperature` is given, as in Gufo: the model
registers no sampling defaults for these commands.

The model decides on its own whether to think before it answers, and can
think again mid-answer. `reasoning_effort`
([reasoning controls](../../SERVER.md#reasoning-controls)) says how much:

| Effort | `none`, `minimal`, `low` | `medium`, `high` | `xhigh`, `max` |
| --- | --- | --- | --- |
| Level | `low` | `high` | `max` |

Without an effort the level is `high`. Thinking can't be switched off:
`none` and `enable_thinking: false` ask for `low`, and the reply may still
carry `reasoning_content`.

A `response_format` also reaches the model's chat template, which writes the
schema into the prompt's settings, beside the grammar that enforces it.

## Limits

- `gufo prompt` and `gufo chat` take no `--image`.
- No text adapters: `--lora`, `--steering-ablation` and
  `--steering-addition` are refused.

## Verification

The engine, its drafts, the vision encoder and the prompts are checked
against dumps of Gufo v0.44.0's C++ build on the revision above; the checks
are listed in
[NemoChonk Nano checks](../../development/models/nemochonk-nano/CHECKS.md).
