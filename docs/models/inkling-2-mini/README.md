# Inkling 2 Mini

Thinking Machines' 26B mixture-of-experts model that reads text and images
and writes text, on gfx1151. Supported target: Unsloth's
`Inkling-2-Mini-UD-Q4_K_XL.gguf`, which keeps the checkpoint's native NVFP4
experts. Optional BF16 vision projector; optional DFlash2 or DSpark
drafter.

## Files

| File | Repository and revision | Needed for |
| --- | --- | --- |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | `unsloth/Inkling-2-Mini-GGUF` at `8078d149286eec7193795413b9e0643da6d11fa1` | Text |
| `mmproj-BF16.gguf` | the same | Images |
| `Inkling-2-Mini-DFlash2-Q4_K_M.gguf` | `gufo-org/Inkling-2-Mini-DFlash2-GGUF` at `96e03104870e60b3ac1220ed24150bba9c4eb5a6` | DFlash2 |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | `unsloth/Inkling-2-Mini-GGUF` at `8078d149286eec7193795413b9e0643da6d11fa1` | DSpark |

```sh
gufo model install inkling-2-mini
```

Install fetches every file but the DSpark drafter, with their SHA-256
checked ([model files](../../CLI.md#model-files)); add `--component dspark`
for it. It prints each file's path.

## Run

```sh
MODEL=.../Inkling-2-Mini-UD-Q4_K_XL.gguf
./target/release/gufo chat --model "$MODEL"
./target/release/gufo serve llm --model "$MODEL" --mmproj .../mmproj-BF16.gguf \
  --speculative dflash2 --dflash-model .../Inkling-2-Mini-DFlash2-Q4_K_M.gguf
```

Requests name the model `inkling-2-mini`. Without `--context`, a session
gets the model's native context of 1,048,576 tokens; the state of the eight
full-attention layer visits takes 32 KiB per token and is mapped only as a
conversation grows.

## Images

`--mmproj` loads the vision projector; without it, requests with images are
refused. PNG, JPEG and WebP images work; `detail: "low"` caps the longer
side at 512 pixels. Each image becomes one placeholder token per encoder
row; its rows are encoded when a prefill first reaches it and kept for
later requests with the same pixels. A prompt's cache identity covers the
projector and every image's position and pixels, so a cached prefix is
reused only with the same images in the same places. `gufo prompt` and
`gufo chat` load `--mmproj` but refuse `--image` (Gufo's runner commands
drop it): send images through `gufo serve`.

## Decoding modes

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | The model produces one token per step. |
| DFlash2 | `--speculative dflash2 --dflash-model PATH` | incoai's DFlash2 drafter proposes seven tokens in one pass, choosing a path through its 16 best candidates per position; one step checks them and keeps those the model agrees with. |
| DSpark | `--speculative dspark --dspark-model PATH` | The model's own drafter proposes up to seven tokens (fewer when it is unsure); the step that checks them is the same. |

Both drafters return exactly AR's tokens, greedy or sampled; they change
only the speed. Requests decoding together (`--sessions` above 1) draft
together and are checked in one shared step. Both also propose copies of
earlier text, up to 64 tokens per step, reported in `timings` as
`lookup_n` / `lookup_n_accepted`.

## Sampling and thinking

The defaults are the upstream `generation_config.json`'s: temperature 1 and
no top-k, top-p or min-p truncation. Requests can override each value.

Thinking is on by default at effort `high`. `reasoning_effort` and
`chat_template_kwargs.enable_thinking` follow the
[reasoning controls](../../SERVER.md#reasoning-controls); each effort
selects the chat template's level:

| Effort | `none` | `minimal` | `low` | `medium` | `high` | `xhigh`, `max` |
| --- | --- | --- | --- | --- | --- | --- |
| Level | 0 | 0.1 | 0.2 | 0.7 | 0.9 | 0.99 |

Inkling can't switch thinking off: at level 0 it still usually writes a
short thought, and the reply may carry `reasoning_content`. The model can
think again mid-answer: Responses and Messages return one item or block per
thought and answer text, in order; Chat Completions joins the thoughts in
`reasoning_content`. To keep the conversation cached, send them back in
order.

`tool_choice: "required"`, named functions and `response_format` let the
model think first, then force the call or the JSON; a required call gets
one thought. Tool arguments are generated with their keys in sorted order,
the order the template declares tools and re-renders calls in. A grammar
sees each token's own bytes: `<|content_thinking|>` opens the thought and
`<|end_message|><|message_model|><|content_text|>` precedes the answer.

## Limits

- `gufo prompt` and `gufo chat` take no `--image`.

## Verification

The engine, vision encoder and drafters are checked against dumps of Gufo
v0.39.0's C++ build on the revisions above; the checks are listed in
[Inkling 2 Mini checks](../../development/models/inkling-2-mini/CHECKS.md).
