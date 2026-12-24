# Qwen3.8 Flash-Next

Hybrid recurrent/QSA mixture-of-experts text/image model on gfx1151.
Supported target: `unsloth/Qwen3.8-Flash-Next-GGUF`, **UD-Q4_K_XL** (four shards).
Optional DFlash2 drafter (incoai's, recommended) or shared-Q8 MTP predictor;
optional BF16 vision projector.
Original unquantized-model and GGUF-conversion parity remain unqualified.

Speed: [performance](../../PERFORMANCE.md#qwen38-flash-next) · Quality:
[Gufo's quality report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-flash-next/QUALITY.md),
which applies because the outputs are Gufo's ([verification](#verification)).

## Load and run

```sh
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision d96201194f103c906994f283f504209dc8d2a10c \
  --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf" \
  --local-dir models/qwen3.8-flash-next
hf download incoai/Qwen3.8-Flash-Next-DFlash2-GGUF \
  --revision 4f5a39be8f0a9e9a573ac9824251830a8f4096d9 \
  --include "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf" \
  --local-dir models/qwen3.8-flash-next
MODEL=models/qwen3.8-flash-next/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
DFLASH=models/qwen3.8-flash-next/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf
./target/release/gufo chat --model "$MODEL" --dflash-model "$DFLASH"
./target/release/gufo serve llm --model "$MODEL" --speculative dflash2 \
  --dflash-model "$DFLASH" --sessions 2 --context 32768
```

With the MTP head instead (`MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` of
the first repository):

```sh
MTP=models/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
./target/release/gufo serve llm --model "$MODEL" --speculative mtp \
  --mtp-model "$MTP" --sessions 2 --context 32768
```

`gufo model install flash-next-q4` installs the shards, the DFlash2 drafter
and the projector of Gufo's pins instead, the same revisions, with their
SHA-256 checked ([model files](../../CLI.md#model-files)); add
`--component mtp` for the 2.6 GB MTP head. Pass `--model flash-next-q4` and
the drafter path it prints.

The loader discovers the remaining shards. Omit the speculative options for
AR; AR sessions allocate no drafter state even if a shared model has one
loaded. The MTP and DFlash2 drafters are exclusive.

| Mode | Options | What happens |
| --- | --- | --- |
| AR | none | One token per step. |
| DFlash2 (recommended) | `--speculative dflash2 --dflash-model PATH` | A small drafter proposes seven tokens in one pass from the target's hidden states (layers 6, 16, 26, 36 and 46); the target verifies the prefix that is likely to pay off. |
| MTP | `--speculative mtp --mtp-model PATH` | Adaptive MTP proposes 1–7 tokens; the target verifies them in one pass. |

DFlash2 always proposes a whole block of seven tokens (about a fourteenth of
a decode step) and then verifies only the prefix that is likely to be kept:
it learns from each request's outcomes how often its proposals at each
confidence are accepted. Requests decoding together share one drafter
pass (a sampled request's drafts round as when it drafts alone, so a seeded
request replays), and the verified rows go to the greedy requests most
likely to keep them. In tool calls and JSON it drafts only tokens the grammar admits. A
session's drafter state takes a fixed 62 MiB, whatever the context; its
context window (the last 2048 positions) is part of the session's cached
checkpoints, so a request continuing from the cache drafts at once.

Both modes also propose copies of earlier text of the session (prompt
lookup), with one to eight sessions, which speeds up answers that repeat
code, tool output or a previous reply. A request decoding alone, greedy or
sampled without a seed, verifies up to 64 copied tokens in one pass. The target verifies every draft over
its full vocabulary: greedy output with MTP or DFlash2 is byte-identical to
autoregressive decoding, and sampled output keeps the target distribution
(block verification over each cycle's drafts), although a seeded sampled
stream differs from one without drafts because the random draws fall at
other points. A seeded request repeats its text in either mode, whether or
not its prompt comes from the cache and whatever else decodes beside it.
Timings report `lookup_n` / `lookup_n_accepted`; how the drafter chooses its
vocabulary, copies and widths is described in the
[MTP notes](../../development/models/qwen3.8-flash-next/MTP.md).

Gufo measured on December 1, 2026, on eight chat prompts with thinking on,
DFlash2 decoding 5% faster than MTP for one greedy user, 11% faster with
default sampling and 10–22% faster for four or eight users; on a 30K shared
context it matches MTP, and MTP stays ahead on follow-up turns that rework
earlier answers (Gufo #1550).

The official template defaults to thinking on, `xhigh` effort and preserving
prior reasoning. Use the [reasoning controls](../../SERVER.md#reasoning-controls)
for explicit effort/thinking overrides. Native context is 262144. A larger
context needs YaRN and `--enable-yarn`: `gufo serve llm` refuses to start
with `--context` above 262144 without it, and `gufo bench`, which has no
`--enable-yarn`, stays within the native context. With the flag, the largest
factor is context / 262144 (`--context 409600` gives 1.5625). The flag is an
error at or below 262144, where it would have no effect. A session keeps the
native rotation while it holds at most 262144 tokens, so short requests are
unchanged by the flag; past that it takes the smallest whole factor covering
its positions (2, 3, ...), capped at the largest, and its cached attention
and indexer keys are re-rotated when the factor changes. The factor changes
the output distribution more as it grows; in the first measurements of a
fixed factor, multiple-choice accuracy moved within noise at factors 1.5625
to 3.875. See the
[measurements](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323981940),
the
[opt-in proposal](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323982386)
and the
[accuracy check](https://github.com/gufo-org/gufo/pull/350#issuecomment-6234093998).
No GGUF key enables YaRN.
Prefill chunks whose visible context exceeds 262144 tokens use the per-token
attention kernel rather than the fused WMMA kernel. Memory grows with used
context and selected rollback depth (about 27.5 KiB per context token with
MTP, measured on gfx1151); admission reserves the configured capacity before
creating sessions.

## Text adapters

Load a GGUF LoRA with `gufo serve llm --model "$MODEL" --lora adapter.gguf`
(Gufo #1538). Add `--lora-init-without-apply` to start with stock defaults; a
request then selects the first file with `"lora":[{"id":0,"scale":1}]`
([server guide](../../SERVER.md#text-adapters)). Use the base GGUF's tensor
names and row order (Gufo #1538, #2039, #2040). Flash-Next accepts dense
factors for `attn_q` (each head's query and output gate interleaved),
`attn_k`, `attn_v` and `attn_output` on full-attention layers, `attn_qkv`,
`attn_gate` and `ssm_out` on GDN layers, and `ffn_gate_shexp`,
`ffn_up_shexp` and `ffn_down_shexp` on all 48 trunk layers; gate and up
updates apply before SwiGLU. The language model head takes a dense pair on
`output.weight` when it is separate from `token_embd.weight` (Gufo #2213):
the update adds to the FP32 logits before sampling or a checkpoint, and
packed verification uses the arithmetic of single-token decode. A file that
targets other tensors, GDN alpha or beta, any routed expert and a tied head
included, is refused whole, and so are Prism (Hadamard-folded) bases and
adapters whose metadata declares that basis.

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

The MTP head and the DFlash2 drafter keep their original weights; the
adapted target verifies their proposals, so greedy output still equals AR.
Targets under LoRA files run without decode graphs, and requests with
different selections decode in separate passes. A snapshot taken under a selection
restores only under an equivalent one. Each registered file keeps its
factors in device memory, even at scale zero; the first file adds a 128 KiB
rank scratch that every session shares (Gufo reserves it in every session).

## Images

Use this model's `mmproj-BF16.gguf`, discovered beside the target or selected
with `--mmproj`. PNG/JPEG CLI and HTTP requests use the
[same image interface](../qwen3.8-27b/README.md#images), with every decoding
mode. Image state participates
in prefill, decoding, verification, multi-turn reuse and disk cache identity.
The predictor embeds shifted text IDs; visual information comes from target
hidden states and mRoPE. Image snapshots require matching prompt attachment.

## Verification

The session and forward tests match dumps of Gufo v0.39.0's C++ build on the
revision above (`d9620119`, Unsloth's Dynamic 3.1 re-upload of 2026-11-04,
which Gufo's guide pins since Gufo #1031); the
[A/B comparison](../../development/PARITY.md#performance-against-gufo)
compares the builds' outputs and speed per workload. The checks are listed
in [Qwen3.8 Flash-Next checks](../../development/models/qwen3.8-flash-next/CHECKS.md).
