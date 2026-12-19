# Inkling 2 Mini

Thinking Machines' 26B mixture-of-experts model that reads text and images
and writes text, on gfx1151. Supported target: Unsloth's
`Inkling-2-Mini-UD-Q4_K_XL.gguf`, which keeps the checkpoint's native NVFP4
experts. Optional BF16 vision projector; optional DFlash2 drafter.

## Files

| File | Repository and revision | Needed for |
| --- | --- | --- |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | `unsloth/Inkling-2-Mini-GGUF` at `8078d149286eec7193795413b9e0643da6d11fa1` | Text |
| `mmproj-BF16.gguf` | the same | Images |
| `Inkling-2-Mini-DFlash2-Q4_K_M.gguf` | `gufo-org/Inkling-2-Mini-DFlash2-GGUF` at `96e03104870e60b3ac1220ed24150bba9c4eb5a6` | DFlash2 |

```sh
gufo model install inkling-2-mini
```

Install fetches every file, with their SHA-256 checked
([model files](../../CLI.md#model-files)), and prints each file's path.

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

## Text adapters

Load a GGUF LoRA with `gufo serve llm --model "$MODEL" --lora adapter.gguf`,
or a llama.cpp control vector with `--steering-ablation PATH:SCALE` or
`--steering-addition PATH:SCALE` (Gufo #1537, #1978); add
`--lora-init-without-apply` to start with stock defaults,
and a request then selects the first file with `"lora":[{"id":0,"scale":1}]`
([server guide](../../SERVER.md#text-adapters)). Inkling accepts
`token_embd.weight`, `blk.N.attn_output.weight` and
`blk.N.ffn_down_exps.weight` for physical blocks 0 to 23, at ranks 1 to 512;
files that target other tensors are refused. Core blocks use their factors
on all three passes. The target applies embedding updates before
normalization and substitutes projected image rows afterward. Ablation
removes the scaled component along each block's unit direction from its
attention and expert writes on every pass; addition adds the scaled vector
to its attention write.

Adapted requests run eagerly. A selection of steering vectors alone, one
per block, keeps the captured decode step, with its terms fused into the
post-convolutions that read each write (captured apart from stock), and
fuses them the same way in prefill (Gufo #2070). Requests decode together
only with the same selection. In prefill, attention output pairs above
rank 4 and routed expert down pairs use F16 matrix products with float32
accumulation when both factors are stored as F16, the experts' per expert
run (Gufo #1964); decode and the embedding keep float32 arithmetic. A step
whose adapted logits are not finite fails with "adapted target produced
nonfinite logits": in a step of several requests only the affected ones
fail, and their state starts again; a prompt pass fails its request.
DFlash2 keeps its own weights and drafts from the adapted target's
features, which verifies its proposals; each selection keeps its own draft
statistics, for the four most recent selections. Without a registered
adapter a server reserves nothing for them; the first file adds a 128 KiB
rank scratch that every session shares (Gufo reserves it in every session)
and 25 KiB of steering scales.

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

DFlash2 returns exactly AR's tokens, greedy or sampled; it changes only
the speed. Requests decoding together (`--sessions` above 1) draft
together and are checked in one shared step. It also proposes copies of
earlier text, up to 64 tokens per step, reported in `timings` as
`lookup_n` / `lookup_n_accepted`.

The model's own DSpark drafter (Unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf`) no longer runs, as in Gufo #1573:
`--speculative dspark`, `--dspark-model` and a DSpark GGUF as
`--dflash-model` are refused. Gufo measured DFlash2 16% faster on a mix of
14 short prompts; only on questions about a pasted source file of about
10,000 tokens was DSpark faster, by 5 to 12%.

## Sampling and thinking

The server's defaults are the upstream `generation_config.json`'s:
temperature 1 and no top-k, top-p or min-p truncation. Requests can override
each value. `gufo prompt` and `gufo chat` keep the command line's sampling
instead, greedy unless `--temperature` is given, with or without adapters,
as in Gufo: the model registers no sampling defaults for these commands.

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

The engine, vision encoder and drafter are checked against dumps of Gufo
v0.40.0's C++ build on the revisions above; the checks are listed in
[Inkling 2 Mini checks](../../development/models/inkling-2-mini/CHECKS.md).
