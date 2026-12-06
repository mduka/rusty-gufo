# Qwen4 35B-A3B

Qwen's mixture-of-experts model that reads text and images and writes text,
on gfx1151: 40 layers, a 2048-wide stream and 256 experts, 8 of them per
token. It is a `qwen4exp` GGUF, the architecture of
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md), and runs on its own
copy of that engine (`src/models/qwen4_35b_a3b`). Supported target:
Unsloth's UD-Q4_K_XL GGUF (two shards), with the model's own MTP head or the
separate Q8_0 MTP file; optional BF16 vision projector.

## Files

| File | Repository and revision | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two shards) | `unsloth/Qwen4-35B-A3B-GGUF` at `85a51187d937d87d799be9a10fa30732ee31432c` | Text, and the model's MTP head |
| `mmproj-BF16.gguf` | the same | Images |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | the same | A separate MTP head (optional) |

```sh
gufo model install qwen4-35b-a3b-q4
```

Install fetches the shards and the projector, with their SHA-256 checked
([model files](../../CLI.md#model-files)); add `--component mtp` for the
separate 2.0 GB MTP head. Or download them:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf" \
  --local-dir models/qwen4-35b-a3b
```

## Run

Pass the model ID, or the path of the first shard; the loader finds the
other. The weights carry the model's MTP head (`blk.40`), so
`gufo serve llm --speculative mtp` needs no other file:

```sh
MODEL=models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
./target/release/gufo chat --model "$MODEL"
./target/release/gufo serve llm --model "$MODEL" --speculative mtp \
  --sessions 2 --context 32768
```

`gufo bench`, `gufo prompt` and `gufo chat` take the head from
`--mtp-model`: pass the first shard to use the model's own, or the separate
file.

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | One token per step. |
| MTP | `--speculative mtp`, optionally `--mtp-model PATH` | Adaptive MTP proposes 1–7 tokens; the model verifies them in one pass. |

The model checks every drafted token over its full vocabulary: greedy output
with MTP is byte-identical to AR, and sampled output keeps the model's
distribution. MTP also proposes copies of earlier text (prompt lookup), as
on [Flash-Next](../qwen3.8-flash-next/README.md#load-and-run). The
built-in head is Q5_K in the GGUF and is converted to Q8_0 at load, so both
heads cost the same per draft; Gufo measured the built-in one at 82.1 tok/s
with 56% of its drafts kept, the separate file at 75.9 tok/s and 51% (Gufo's
`gufo bench -p 2048 -n 128` on Strix Halo, December 4, 2026). Qwen4 has no
DFlash2 drafter: `--speculative dflash2` is refused when the model loads
(the drafter reads Flash-Next's 2560-wide embedding).

Other formats of the Unsloth mix are converted at load as well: the IQ4_NL
embedding, the Q6_K experts of layers 16–39 and the Q6_K output head become
Q8_0 (the head is also kept as Q6_K, which every head projection reads), and
the F16 PLE convolution taps become F32.

## Thinking and chat format

Qwen4's chat format is its own (`encoding_qwen4.py`): the reasoning effort is
`low`, `high` (the default) or `xhigh`, and turning thinking off sets it to
`off`. `--reasoning-effort minimal` and `low` map to `low`, `medium` and
`high` to `high`, higher efforts to `xhigh`; the
[reasoning controls](../../SERVER.md#reasoning-controls) apply. Think blocks
are tight (`<think>…</think>`, no padding newline), which the reasoning
budget's forced end follows. Requests name the model by the GGUF's
`general.name`.

The native context is the GGUF's `qwen4exp.context_length`; a larger
`--context` needs `--enable-yarn`, as on
[Flash-Next](../qwen3.8-flash-next/README.md#load-and-run).

## Images

Use this model's `mmproj-BF16.gguf`, discovered beside the target or
selected with `--mmproj`. CLI and HTTP requests use the
[same image interface](../qwen3.8-27b/README.md#images) as the other Qwen
models, in both decoding modes.

## Verification

The engine is Flash-Next's with Qwen4's shapes and formats (Gufo #1614); the
outputs are to equal Gufo v0.40.0's C++ build token for token. The checks,
including the comparisons with that build, are listed in
[Qwen4 35B-A3B checks](../../development/models/qwen4-35b-a3b/CHECKS.md).
Gufo's quality notes for its C++ engine (KL against an F32 reference and
llama.cpp) are in its
[quality report](https://github.com/gufo-org/gufo/blob/v0.40.0/docs/internal/models/qwen4-35b-a3b/QUALITY.md).
