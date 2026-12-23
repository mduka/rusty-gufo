# Qwen4 35B-A3B

Qwen's mixture-of-experts model that reads text and images and writes text,
on gfx1151: 40 layers, a 2048-wide stream and 256 experts, 8 of them per
token. It is a `qwen4exp` GGUF, the architecture of
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md), and runs on its own
copy of that engine (`src/models/qwen4_35b_a3b`). Supported target:
Unsloth's UD-Q4_K_XL GGUF (two shards), with RadixArk's DFlash2 drafter, the
model's own MTP head or the separate Q8_0 MTP file; optional BF16 vision
projector.

## Files

| File | Repository and revision | Needed for |
| --- | --- | --- |
| `UD-Q4_K_XL/*` (two shards) | `unsloth/Qwen4-35B-A3B-GGUF` at `400b9113d44de8dfb8541a690aebbeaf8f597d3b` | Text, and the model's MTP head |
| `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` at `66d7eb473e4a26ce6331e7cf78a2551b439e341a` | DFlash2 |
| `mmproj-BF16.gguf` | `unsloth/Qwen4-35B-A3B-GGUF` at `400b9113d44de8dfb8541a690aebbeaf8f597d3b` | Images |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | the same | A separate MTP head (optional) |

```sh
gufo model install qwen4-35b-a3b-q4
```

Install fetches the shards, the 240 MB DFlash2 drafter and the projector,
with their SHA-256 checked ([model files](../../CLI.md#model-files)); add
`--component mtp` for the separate 2.0 GB MTP head. Or download them:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 400b9113d44de8dfb8541a690aebbeaf8f597d3b \
  --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf" \
  --local-dir models/qwen4-35b-a3b
hf download gufo-org/Qwen4-35B-A3B-DFlash2-GGUF \
  --revision 66d7eb473e4a26ce6331e7cf78a2551b439e341a \
  --include "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf" \
  --local-dir models/qwen4-35b-a3b
```

## Run

Pass the model ID, or the path of the first shard; the loader finds the
other. The weights carry the model's MTP head (`blk.40`), so
`gufo serve llm --speculative mtp` needs no other file:

```sh
MODEL=models/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
DFLASH=models/qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf
./target/release/gufo chat --model "$MODEL" --dflash-model "$DFLASH"
./target/release/gufo serve llm --model "$MODEL" --speculative dflash2 \
  --dflash-model "$DFLASH" --sessions 2 --context 32768
./target/release/gufo serve llm --model "$MODEL" --speculative mtp \
  --sessions 2 --context 32768
```

`gufo bench`, `gufo prompt` and `gufo chat` draft from the model's own head
too when `--mtp-model` is omitted; `--mtp-model` names a separate file.

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | One token per step. |
| DFlash2 | `--speculative dflash2 --dflash-model PATH` | RadixArk's drafter proposes seven tokens in one pass from the model's hidden states; the model verifies the prefix that is likely to pay off. |
| MTP | `--speculative mtp`, optionally `--mtp-model PATH` | Adaptive MTP proposes 1–7 tokens; the model verifies them in one pass. |

The model checks every drafted token over its full vocabulary: greedy output
with MTP or DFlash2 is byte-identical to AR, and sampled output keeps the
model's distribution. MTP also proposes copies of earlier text (prompt lookup), as
on [Flash-Next](../qwen3.8-flash-next/README.md#load-and-run). The
built-in head is Q5_K in the GGUF and is converted to Q8_0 at load, so both
heads cost the same per draft; Gufo measured the built-in one at 82.1 tok/s
with 56% of its drafts kept, the separate file at 75.9 tok/s and 51% (Gufo's
`gufo bench -p 2048 -n 128` on Strix Halo, December 4, 2026).

DFlash2 works as on [Flash-Next](../qwen3.8-flash-next/README.md#load-and-run),
with RadixArk's drafter (converted and quantized to Q4_K_M by Gufo): it reads
the mixed hyper-connection reads of the five layers its GGUF names (20, 24,
28, 32 and 36), its block rows attend causally, and a request's verified
width maximises its long-run tokens per millisecond from Qwen4's own cost
table. Requests decoding together share one drafter pass, sampled ones too.
A session's drafter state takes a fixed 27 MiB, whatever the context.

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

## Text adapters

Load a GGUF LoRA with `gufo serve llm --model "$MODEL" --lora adapter.gguf`
and select it per request with `"lora":[{"id":0,"scale":1}]`
([server guide](../../SERVER.md#text-adapters); Gufo #1681, #1964, #2039,
#2040). The 40 trunk layers accept pairs on `attn_q` (query and gate
interleaved by head), `attn_k`, `attn_v` and `attn_output` for full
attention, `attn_qkv_gate` and `ssm_out` for GDN, `ffn_gate_shexp`,
`ffn_up_shexp` and `ffn_down_shexp` for the shared expert, and
`ffn_down_exps` for the routed experts. The fused GDN pair spans the whole
12,288-column row in file order. A separate `output.weight` takes a dense
pair from hidden width to vocabulary size (Gufo #2213): the target adds the
update to its FP32 logits before sampling or saving a checkpoint, and packed
verification uses the arithmetic of single-token decode. Separate
`attn_qkv` and `attn_gate` pairs, alpha and beta, routed expert gate and up
pairs, a tied head and MTP targets fail the registration, and so do Prism
(Hadamard-folded) bases.

Control vectors register with `--steering-ablation PATH:SCALE` or
`--steering-addition PATH:SCALE` (Gufo #1978): ablation removes each trunk
layer's unit direction from both of its residual writes (mixer output and
MoE output), addition adds the scaled vector to the MoE write. A
single-session pass applies each write's term in the combine that reads the
write (Gufo #2070), bit for bit the separate steer; a selection that only
steers keeps the captured decode graphs, one set per selection's terms.
Batched passes, and selections with more than one term at a write, steer
the written rows before the combines read them, so such a pass leaves no
MoE epilogue to a combine.

Input updates run before Q/K normalization, RoPE and K/V storage, or before
the GDN convolution and recurrence; only layers with one leave the fused
prefill projections. Packed verification updates the whole batch's rows once
before any session reads them. Shared gate and up updates land before
SwiGLU. A routed down update adds to each (token, slot) row before the
epilogue weights it. The MTP block and the DFlash2 drafter keep their
weights and the adapted target verifies their drafts; targets under LoRA
files run without decode graphs, and requests with different selections
decode in separate passes. Each registered file keeps its factors in device memory;
the first adds a 128 KiB rank scratch that every session shares, and the
first LoRA file the widest pass's routed expert IDs (4 bytes per token and
slot), which a routed down update of a row window past the first row reads.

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
