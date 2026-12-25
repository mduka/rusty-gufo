# Models: development

Per model, what is checked against its C++ reference and what has been tried
to make it faster. How to use a model is on its page under
[docs/models](../../models/README.md).

| Model | Package | Reference | Checks | Experiments |
| --- | --- | --- | --- | --- |
| Qwen3.8 27B | `src/models/qwen35` | Gufo v0.42.0 (text adapters of v0.43.0) | [checks](qwen3.8-27b/CHECKS.md) | [experiments](qwen3.8-27b/EXPERIMENTS.md) |
| Qwen3.5 (dense) | `src/models/qwen35` | Gufo v0.42.0 (0.8B and 2B token fixtures; kernels of v0.42.0, text adapters of v0.43.0) | [checks](qwen3.5/CHECKS.md) | [experiments](qwen3.5/EXPERIMENTS.md) |
| Qwen3.6 35B-A3B | `src/models/qwen35moe` | strycast-qwen35moe-gufo-extension `4882b7a` | [checks](qwen3.6-35b-a3b/CHECKS.md) | [experiments](qwen3.6-35b-a3b/EXPERIMENTS.md) |
| Qwen3.8 Flash-Next | `src/models/qwen38_flash_next`, engine `src/families/qwen/qwen4exp_engine` | Gufo v0.44.0 | [checks](qwen3.8-flash-next/CHECKS.md), [MTP notes](qwen3.8-flash-next/MTP.md) | [experiments](qwen3.8-flash-next/EXPERIMENTS.md) |
| Qwen4 35B-A3B | `src/models/qwen4_35b_a3b`, engine `src/families/qwen/qwen4exp_engine` | Gufo v0.44.0 | [checks](qwen4-35b-a3b/CHECKS.md) | [experiments](qwen4-35b-a3b/EXPERIMENTS.md) |
| DeepSeek V4 Flash | `src/models/deepseek_v4_flash` | Gufo v0.34.0 | [checks](deepseek-v4-flash/CHECKS.md) | [experiments](deepseek-v4-flash/EXPERIMENTS.md) |
| Gemma 4 | `src/models/gemma4` | gemma4-gufo-extension `4de6bc4` (engine of `a31ce42`) | [checks](gemma-4/CHECKS.md) | [experiments](gemma-4/EXPERIMENTS.md) |
| Nemotron 3.5 Bolt | `src/models/nemotron` | gufo-extensions/nemotron `62f85dc` | [checks](nemotron-3.5-bolt/CHECKS.md) | [experiments](nemotron-3.5-bolt/EXPERIMENTS.md) |
| Inkling 2 Mini | `src/models/inkling2` | Gufo v0.43.0 | [checks](inkling-2-mini/CHECKS.md) | |
| NemoChonk Nano 95B-A7B (Mistral 5) | `src/models/nemochonk_nano` | Gufo v0.44.0 | [checks](nemochonk-nano/CHECKS.md) | |
| Qwen3-ASR 1.7B | `src/models/qwen3_asr` | Gufo v0.42.0 (timed results of v0.43.0) | [checks](qwen3-asr/CHECKS.md) | [experiments](qwen3-asr/EXPERIMENTS.md) |
| Qwen3-TTS 1.7B | `src/models/qwen3_tts` | Gufo v0.43.0 | [checks](qwen3-tts/CHECKS.md) | [experiments](qwen3-tts/EXPERIMENTS.md) |
| OmniVoice | `src/models/omnivoice` | gufo-extensions/omnivoice `4bf376c` | [checks](omnivoice/CHECKS.md) | [experiments](omnivoice/EXPERIMENTS.md) |
| VoxCPM2 | `src/models/voxcpm` | gufo-extensions/voxcpm `0941cd1` | [checks](voxcpm2/CHECKS.md) | [experiments](voxcpm2/EXPERIMENTS.md) |
| Nemotron 3.5 ASR Streaming 0.6B | `src/models/nemotron_asr` | gufo-extensions/nemotron_asr `c256b69` (0.1.2) | [checks](nemotron-3.5-asr/CHECKS.md) | [experiments](nemotron-3.5-asr/EXPERIMENTS.md) |
| Nemotron 3 Diarization | `src/models/nemotron_diarization` | Hugging Face transformers 5.27.1 | [checks](nemotron-3-diarization/CHECKS.md) | [experiments](nemotron-3-diarization/EXPERIMENTS.md) |
| ReDimNet2+ | `src/models/redimnet2` | The authors' PyTorch network | [checks](redimnet2-plus/CHECKS.md) | [experiments](redimnet2-plus/EXPERIMENTS.md) |
| TitaNet Large | `src/models/titanet` | NVIDIA NeMo 3.1.0 | [checks](titanet-large/CHECKS.md) | [experiments](titanet-large/EXPERIMENTS.md) |
| EmbeddingGemma 2 | `src/models/embedding_gemma2` | Gufo v0.34.0 | [checks](embeddinggemma-2/CHECKS.md) | [experiments](embeddinggemma-2/EXPERIMENTS.md) |
| Qwen3-Reranker-0.6B | `src/models/qwen3_reranker` | Gufo v0.40.0 | [checks](qwen3-reranker-0.6b/CHECKS.md) | [experiments](qwen3-reranker-0.6b/EXPERIMENTS.md) |
| Qwen-Image-2.1 | `src/models/qwen_image_21` | Gufo v0.34.0 (inpainting of v0.43.0) | [checks](qwen-image-2.1/CHECKS.md) | [experiments](qwen-image-2.1/EXPERIMENTS.md) |
| MiniMax H3 | `src/models/minimax_h3` | Gufo v0.40.0 | [checks](minimax-h3/CHECKS.md) | [experiments](minimax-h3/EXPERIMENTS.md) |
| Loom packages | `src/models/loom` | Gufo v0.36.0 (`src/models/loom`), with v0.44.0's changes | [checks](loom/CHECKS.md) | [experiments](loom/EXPERIMENTS.md) |

The extensions are built on the Gufo revisions [relation to Gufo](../PARITY.md)
names; it explains the references and the equivalence rule.

- `CHECKS.md`: the tests and comparisons that tie the model to its reference,
  how to run them, their results and the open gaps.
- `EXPERIMENTS.md`: what has been tried for the model, above all what did not
  help, so that later optimization rounds do not try it again; ideas not
  tried yet come last. The core and what spans models are in
  [optimizations](../OPTIMIZATIONS.md).

Gufo's own benchmark, quality and experiment records measured its C++ engine;
they stay in Gufo's repository (`docs/internal/models` at v0.34.0) and in the
extensions' repositories, and are linked from the pages here. Measurements of rusty-gufo
go to [performance](../../PERFORMANCE.md) ([benchmarking](../BENCHMARKING.md)).
Gufo's records of its component cache (`src/cache`) describe the C++ engine;
rusty-gufo ports that cache, so they describe its policies, not its timings
([differences](../PARITY.md#implemented-differently)).

Keep executable fixtures with their tests. New logit/trace dumps and local
profiles belong in the ignored top-level `artifacts/`; commit only
independent reference evidence a maintained check needs.

Checks distinguish agreement with an independent model implementation from
consistency between execution modes. Greedy speculative decoding reproduces
autoregressive decoding; sampled speculation can use different random draws.
Seeded replay is checked within the same execution configuration. For
numerical comparisons, lower KL divergence, total variation, relative L2 and
word-error rate are better; higher cosine similarity and image PSNR are
better. These bounded checks are not broad capability or perceptual scores.
