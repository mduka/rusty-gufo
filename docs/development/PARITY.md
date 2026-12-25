# Relation to Gufo

rusty-gufo is a Rust engine on a common base with
[Gufo](https://github.com/gufo-org/gufo), the C++ inference engine for the
same hardware. Its host code (engines, server, scheduler, CLI and the HIP
runtime layer) is a new implementation in Rust; its GPU kernels are the HIP
sources of Gufo and of the C++ extensions for Gufo that brought Qwen3.6
35B-A3B, Gemma 4, Nemotron 3.5 Bolt, Nemotron 3.5 ASR, OmniVoice and
VoxCPM2. It does not follow Gufo release by release. The C++ builds below stay the references
for inference; everything around inference is free to change.

| Models | Reference |
| --- | --- |
| Qwen3.8 Flash-Next | Gufo [v0.44.0](https://github.com/gufo-org/gufo/releases/tag/v0.44.0) (`6162ae2b`) on Unsloth's upload of 2026-11-04 (`d9620119`) and incoai's DFlash2 upload (`4f5a39be`), on the qwen4exp engine it shares with Qwen4 35B-A3B, whose kernels are v0.44.0's (#2227, #2237, #2250, #2251: with ROCm 10.1 the same arithmetic as v0.43.0's): Flash-Next's stock arithmetic is v0.42.0's by Gufo's account (its head is Q8_0), its decode batches run v0.43.0's batched launches (#2018, #2035), and since v0.44.0 every pass pools the indexer blocks it completes, which shrinks its checkpoints and makes the snapshot payload version 21 without changing logits (#2151). Its forward, session, batch, DFlash2 session and steering fixtures are recorded from the C++ build of v0.44.0, whose logit, token, step and steering dumps equal v0.43.0's file for file; only the snapshot and sync dumps change, with #2151. v0.43.0's equal v0.42.0's but for one greedy MTP batch (`cpp-batch-greedy50`), whose first session's tokens v0.43.0's batched decode changes from the 22nd on, and its DFlash2 sessions follow v0.42.0's sampled priors, long-run rate and drafter rounding (#1833, #1836, #1928, #1954). Running this model's tests on the device against v0.44.0's fixtures is still to do. Its grammar-forced drafts are v0.42.0's (#1780, #1855): a greedy constrained request gives the tokens of one-token steps, autoregressive, with MTP and with DFlash2 (`check_constrained_steps`); no fixture records a constrained request. Its text adapters and control vectors are v0.43.0's (#1538, #1945, #1978, #2039, #2040, #2070) with v0.44.0's output head site (#2213), and its drafts copy numbered prompt lines and keep identical DFlash2 requests in lockstep as v0.44.0's do (#2140, #2229), which changes drafts, not tokens ([checks](models/qwen3.8-flash-next/CHECKS.md)) |
| Qwen4 35B-A3B | Gufo [v0.44.0](https://github.com/gufo-org/gufo/releases/tag/v0.44.0) (`6162ae2b`) on Unsloth's upload `400b9113` (Qwen's December 7 MTP update) and Gufo's DFlash2 upload (`66d7eb47`), on the qwen4exp engine, whose kernels are v0.44.0's (#2227, #2237, #2250, #2251); its forward, session, batch, DFlash2 session and steering fixtures are recorded from the C++ build of v0.44.0, whose logit, token, step, statistics and steering dumps equal v0.43.0's file for file (with ROCm 10.1 #2237 keeps the arithmetic) and whose snapshot and sync dumps carry #2151's version 21 payload. Since v0.43.0 its Q6_K output head runs on int8 WMMA at every row (#2018): every logit dump differs from v0.42.0's, by at most 9.5e-6, with the same argmax, tokens and steps. Since v0.42.0 prefill passes of 8 rows or fewer take the wide passes' arithmetic (#1863: the 50-token prompt in passes of 16 rows changes its logits, not its greedy token) and the DFlash2 sessions change as Flash-Next's do. Its grammar-forced drafts are Flash-Next's, and its MTP draft table takes the script extensions of v0.42.0 (#1872), which change proposals only. Its drafts take v0.44.0's numbered prompt lines and DFlash2 lockstep as Flash-Next's (#2140, #2229). Its text adapters and control vectors are v0.43.0's (#1681, #1964, #1978, #2039, #2040, #2070) with v0.44.0's output head site (#2213), not yet compared with the C++ build ([checks](models/qwen4-35b-a3b/CHECKS.md)) |
| Qwen3.8 27B | Gufo [v0.42.0](https://github.com/gufo-org/gufo/releases/tag/v0.42.0) (`4c07096a`) on Unsloth's UD-Q4_K_XL `ce331efc` and UD-Q8_K_XL `4ca72078`, with the decode, prefill, session, MTP and DFlash2 fixtures recorded from the C++ build of v0.42.0, whose matrix-core decode and verification attention (#1912) changes the logits of decode steps from position 128 on, with the same tokens on the recorded prompts; the session, MTP and DFlash2 fixtures equal v0.34.0's. Its DFlash2 proposals take the grammar's forced tokens as v0.42.0's do (#1780), and a greedy constrained request gives the tokens of one-token steps (`check_constrained_steps`). Gufo v0.43.0 (`b4ffa663`) keeps its stock kernels and adds text adapters and control vectors (#1536, #1958, #1960, #1962, #1968, #2036, #2037, #2038, #1978, #2070), which this engine takes; their outputs are still to be compared with the C++ build of v0.43.0 ([checks](models/qwen3.8-27b/CHECKS.md)) |
| DeepSeek V4 Flash | Gufo [v0.39.0](https://github.com/gufo-org/gufo/releases/tag/v0.39.0) (`ca42c176`), with the token fixtures recorded from earlier releases, which its kernels still give; A/B runs against the C++ build of v0.36.0 gave the same outputs |
| Qwen3-ASR | Gufo [v0.42.0](https://github.com/gufo-org/gufo/releases/tag/v0.42.0) (`4c07096a`) for its batched decoding and live transcription (#1812: the batched GEMV, QK-norm/RoPE and attention kernels and a captured decode step), with the offline transcripts of v0.34.0 (`2845939b`), which v0.42.0 keeps: a piece decoded beside others has the tokens it has alone. Its timed result (#1869) and input sample rate (#1870) are v0.43.0's, which change no transcript of this 16 kHz model, and its transcription API v0.44.0's (#2123, #2124, #2147: timestamp selection, `diarized_json` and the 400 for request fields the model rejects), which changes none either ([checks](models/qwen3-asr/CHECKS.md)) |
| EmbeddingGemma 2 | Gufo [v0.34.0](https://github.com/gufo-org/gufo/releases/tag/v0.34.0) (`2845939b`), its audio inputs decoded by Gufo v0.42.0's decoder (Opus through libopus, M4A/MP4 and raw AAC through symphonia, #1966) |
| Qwen3-TTS | Gufo [v0.43.0](https://github.com/gufo-org/gufo/releases/tag/v0.43.0) (`b4ffa663`) for its prompt-state caches (#1781) and its operators at the Qwen family's eager paths (#1233), whose 2048-wide residual RMSNorm takes a row kernel of the same order; v0.42.0 (`4c07096a`) for its device code predictor and sampler and its decode graphs (#1783), fused kernels and incremental convolutions (#1794) and batched requests (#1808). At the default sampling the codes and buffered audio are v0.34.0's (`2845939b`), which v0.42.0 keeps, and streamed audio comes in the chunks of v0.41.0 (Gufo #1782: 2, 2, 4, 6 and 10 frames, then 16); where a predictor head keeps one candidate, v0.42.0's sampler still draws for it, and seeded codes follow v0.42.0 (the fixture's instruct case). The fixture is recorded from this engine; its PCM is to be checked against the C++ build of v0.43.0 by the A/B workloads ([checks](models/qwen3-tts/CHECKS.md)) |
| Qwen-Image-2.1 with LoRA adapters, Qwen-Image-2.1-Turbo | Gufo [v0.35.0](https://github.com/gufo-org/gufo/releases/tag/v0.35.0) (`0260e116`) for its fixtures, with v0.39.0's convolution kernel (#1410), with which they still hold, and its fused attention at v0.43.0's eager path (#1233); inpainting is v0.43.0's (#2081): the parity fixture is recorded again from the C++ build of v0.43.0 with the masked cases, and its earlier cases keep their records ([checks](models/qwen-image-2.1/CHECKS.md)) |
| Dense Qwen3.5 | Gufo [v0.42.0](https://github.com/gufo-org/gufo/releases/tag/v0.42.0) (`4c07096a`) for the 0.8B and 2B token fixtures, recorded again from its C++ build with the tokens and logits they had; the 4B and 9B fixtures come from an earlier C++ build and last ran with the kernels of v0.34.0. It runs the Qwen3.8 27B's kernels of v0.42.0, whose matrix-core decode attention takes six or eight query heads per KV head, not its four, and the 27B's text adapters of v0.43.0, which no run on a dense Qwen3.5 model has checked yet ([checks](models/qwen3.5/CHECKS.md)) |
| Gemma 4 | [gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension) `4de6bc4`, built on Gufo 0.34.0 (`2845939b`); its engine and kernels equal `a31ce42`'s, whose build on Gufo `0e2de43e` the logit checks ran against |
| Nemotron 3.5 Bolt | [gufo-extensions/nemotron](https://github.com/gufo-extensions/nemotron) `62f85dc`, built on Gufo `0e2de43e` |
| OmniVoice | [gufo-extensions/omnivoice](https://github.com/gufo-extensions/omnivoice) `4bf376c`, built on Gufo `0e2de43e` |
| VoxCPM2 | [gufo-extensions/voxcpm](https://github.com/gufo-extensions/voxcpm) `0941cd1`, built on Gufo 0.34.0 (`2845939b`) |
| Nemotron 3.5 ASR Streaming 0.6B | [gufo-extensions/nemotron_asr](https://github.com/gufo-extensions/nemotron_asr) `c256b69` (0.1.2), built on Gufo 0.34.0 (`2845939b`) |
| Nemotron 3 Diarization | None in C++: Hugging Face transformers 5.27.1's `Nemotron3DiarizationForAudioFrameClassification` in float32 on the CPU, on NVIDIA's upload `52a43267`. Its kernels are rusty-gufo's own, so its probabilities are checked within limits, not bit for bit ([checks](models/nemotron-3-diarization/CHECKS.md)) |
| ReDimNet2+ | None in C++: the authors' PyTorch network in float32 on the CPU, on LAB260's upload `8c27e712`. Its kernels are rusty-gufo's own beside Nemotron 3.5 ASR's matrix products and Nemotron 3 Diarization's attention, so its prints are checked within limits, not bit for bit ([checks](models/redimnet2-plus/CHECKS.md)) |
| TitaNet Large | None in C++: NVIDIA NeMo 3.1.0's `EncDecSpeakerLabelModel` in float32 on the CPU, on NVIDIA's upload `0dc382f4`. Its kernels are rusty-gufo's own beside Nemotron 3.5 ASR's front end and matrix products, so its prints are checked within limits, not bit for bit ([checks](models/titanet-large/CHECKS.md)) |
| Qwen3.6 35B-A3B | [strycast-qwen35moe-gufo-extension](https://github.com/slimsami/strycast-qwen35moe-gufo-extension) `4882b7a`, built on Gufo `0fb50ce4`; for images with its vision gate opened to width 2048 and Gufo v0.35.0's fused vision attention (Gufo #1236) in its encoder |
| Inkling 2 Mini | Gufo [v0.43.0](https://github.com/gufo-org/gufo/releases/tag/v0.43.0) (`b4ffa663`) on Unsloth's upload `8078d149` and gufo-org's DFlash2 upload `96e03104`, with the engine, vision encoder and drafter fixtures recorded from the C++ build of v0.43.0, which equal v0.40.0's engine fixtures and v0.39.0's vision dumps byte for byte. Its device code is v0.43.0's: with v0.41.0's batched Q8_0 sink and convolution projections (#1618), v0.42.0's loop messages after the generic expert kernels (#1534), which Unsloth's GGUF does not take, and v0.43.0's steered post-convolutions (#2070), which stock steps run without a term. Its text adapters and control vectors are v0.43.0's (#1537, #1957, #1960, #1962, #1964, #1968, #1978, #2070) ([checks](models/inkling-2-mini/CHECKS.md)) |
| NemoChonk Nano 95B-A7B (Mistral 5) | Gufo [v0.44.0](https://github.com/gufo-org/gufo/releases/tag/v0.44.0) (`6162ae2b`) on Unsloth's upload `25d0e957`, with the engine, rounds, vision and tokenizer fixtures recorded from the C++ build of v0.44.0 (#2176, #2234 to #2236, #2240, #2242 to #2244, #2246, #2248) ([checks](models/nemochonk-nano/CHECKS.md)) |
| Loom packages (loom-fun) | Gufo [v0.36.0](https://github.com/gufo-org/gufo/releases/tag/v0.36.0) (`4a7d8c6d`) built with Loom (`src/models/loom`), on the Loom runtime of hrx-system v0.2.0 (`0cd370f2`); no kernels of its own: the package's kernels run in that runtime ([checks](models/loom/CHECKS.md)); Gufo v0.39.0 changed only Inkling 2's tool calls and the draft options here (#1347, #1373, #1374), v0.40.0 moved to the runtime of hrx-system v0.3.0 (#1588), v0.42.0 builds it from embed sources that keep a preset's whole sampling record when a request needs logits (#1606), serves a card's first preset that is not another GPU's when it has no `chat` preset (#1906) and decodes without the package's drafter under an explicit `--speculative off` (#1907), and v0.43.0 (`b4ffa663`) verifies copy drafts through its embed sources' `loom_text_embed_verify_batch_drafts` (#2079, #2087), streams raw tool calls (#2075, #2107, #2112), stops at a package's extra stop tokens, renders no tools for `tool_choice: none` and returns the package's rendering of a prompt (#2076, #2106, #2111), runs mixed epochs (#2084), keeps the shared prefix and grid captures at pass ends (#2080, #2089) and changes its failure, logging, reopening and checkpoint release (#2074, #2077, #2086, #2113), and v0.44.0 (`6162ae2b`) returns withheld tool syntax its parser rejects or finds no call in as content and keeps parsed calls of any size, through its embed sources' `loom_text_embed_output_withheld` (#2208). rusty-gufo follows them; against the C++ build of v0.44.0, both on a runtime from its embed sources and `loom-fun/unsloth-Qwen3.5-2B-loom` at `0cda9705`, the conformance suite, the Loom case set and a withheld-syntax probe give the same results ([against v0.44.0](#against-gufo-v0440)) |
| Qwen3-Reranker-0.6B | Gufo [v0.40.0](https://github.com/gufo-org/gufo/releases/tag/v0.40.0) (`37f2000f`) on Qwen's upload `e61197ed`, with Gufo's golden sets (Hugging Face token ids and float32 margins); the comparison of `serve rerank` responses with the C++ build of v0.40.0 is described in its [checks](models/qwen3-reranker-0.6b/CHECKS.md#against-the-c-build) |
| MiniMax H3 | Gufo [v0.40.0](https://github.com/gufo-org/gufo/releases/tag/v0.40.0) (`37f2000f`) on MiniMax's FL2VA BF16 checkpoint `MiniMaxAI/MiniMax-H3` at `42ed227e`, with every component's fixtures (prompt encoder, vision tower, VisualVAE encoder, DiT blocks, denoiser, VisualVAE, AudioVAE and `gufo video` runs) recorded from the C++ build of v0.40.0 by the dump programs in `src/models/minimax_h3/tests/reference` ([checks](models/minimax-h3/CHECKS.md)) |

1. **Inference stays equivalent.** From the same inputs, every model produces
   the same output tokens as the C++ build of its reference with the same
   ROCm, greedy and with a fixed seed. For models without text tokens, the
   data before the encoder counts: audio codes, image and video latents and
   frames, embedding vectors. The kernels are the reference's HIP sources at
   its paths; fixtures recorded from the C++ build and A/B runs against it
   ([the C++ reference](#the-c-reference)) check them. Each model's checks
   are listed in its `CHECKS.md` ([models](models/README.md)).
2. **The rest may differ.** A response may order its JSON members
   differently, other encoders may write audio, images and video, and crates
   may replace hand-written infrastructure such as the HTTP server or JSON.
   JSON that reaches the prompt or a grammar keeps its member order and
   spelling: chat templates render tool schemas into the prompt, and the
   grammar compiler follows a schema's member order.
3. **Speed, load time and memory** stay at least as good as the reference's,
   by the gates of [Performance against Gufo](#performance-against-gufo).
4. **Gufo's later changes** are taken one by one where they help. A kernel
   change from a later release moves the reference: its fixtures are recorded
   again from a C++ build of that release. A release that leaves a model's
   kernels and arithmetic unchanged moves its reference with the fixtures it
   has (EmbeddingGemma 2 at v0.34.0, whose new audio decoder was checked
   against v0.34.0; Qwen3-ASR's offline transcripts and Qwen3-TTS's codes at
   the default sampling, which v0.42.0 keeps from v0.34.0). HIP and C++ sources
   keep Gufo's paths, except the Qwen family's shared sources, which keep
   v0.28.1's `src/models/qwen` paths where Gufo 0.34.0 moved them to
   `src/families/qwen`, as do the comments that cite them; the `qwen4exp`
   engine Flash-Next and Qwen4 share keeps Gufo #1628's
   `src/families/qwen/qwen4exp_*` paths, and the BF16 eager operators of
   Qwen3-TTS and Qwen-Image-2.1 take Gufo #1233's `src/families/qwen/eager`
   paths, compiled by the kernel crate of each model that uses them (Gufo's
   `blas.cpp` there stays Rust in Qwen-Image's runtime). Comments that
   cite a C++ file (`src/cli/serve/openai_chat.cpp`,
   `tests/cli/http_server_test.cpp`) mean the reference's tree: Gufo v0.34.0,
   where `git show v0.34.0:<path>` in a Gufo clone finds them, or for the
   Qwen3.6 35B-A3B, Gemma 4, Nemotron, Nemotron 3.5 ASR, OmniVoice and
   VoxCPM2 packages the extension at the commit above.

## Differences from Gufo

Against Gufo v0.44.0, and for inference against each model's reference above, for users and contributors alike. Everything not listed behaves as Gufo does.

### Not carried over

| Gufo feature | Status |
| --- | --- |
| `serve llm --trace` (request and reply content to a JSONL file) | Not ported, by decision: it writes client content to disk. The option parses as Gufo's and is refused after the parser (exit status 2). |
| `prompt`/`chat --cpu` (CPU fallback) | Not ported: text models run on the GPU only. The option parses as Gufo's and is refused after the parser (exit status 2). |
| `bench --enable-yarn` | Not ported: `gufo bench` measures the native context; `serve llm --enable-yarn` exists. The option parses as Gufo's and is refused after the parser (exit status 2). |
| Dense Qwen with F32 or Q8_K projections, or with other head and state shapes (Gufo's hipBLAS/hipBLASLt projection routes, unfused QK-norm/RoPE, baseline prefill attention and plain recurrence) | Not ported: no published checkpoint needs them, and loading refuses such files. Both sides refuse F16 projections. |
| `tune_hipblaslt` and its plan database (`GUFO_HIPBLASLT_PLAN_CACHE`), `gufo-kernel-bench` | Not ported: tools outside `gufo`. Plans are chosen per shape at run time, as Gufo does without a database. |
| Windows support (Gufo's `src/core/platform` layer, Windows builds and their workflows, Gufo #775, Gufo #805, Gufo #872, Gufo #1410, #2245) | Not ported: Rust uses the standard library and `gufo-hip`, not Gufo's platform layer. |
| Gufo 0.34.0's extension system: models as extensions in and out of tree, loadable extension modules and `gufo extension` (Gufo #911, Gufo #1077), `diagnose --section extensions`, and the extension seams of later releases: the hidden-state layers of #2001, the text adapter coverage of qwen4exp's custom stages (#2058, #2067), the shared vendored CMake projects of #2063, v0.44.0's experimental header of Qwen4's traits and HIP operators (#2122), its CMake policy for extension snapshots (#2125), NemoChonk's entry in `extensions.lock` (#2245) and its extension change notes (`include/gufo/ext/changes/0.3`) | Not ported: every model is a crate of this workspace, built into `gufo`. What the change notes announce to extensions is the crates' own interface here: `TranscriptionError::invalid_request` (#2147), `GgmlType::Mxfp4` and `ValueSyntax::any_order_root` (#2176). |
| The extension side of `gufo model` (Gufo #1203, #1287, #1522): models of installed extensions, `gufo model list --registry` with the models of reviewed registry extensions, the NixOS model sync | Not ported: there are no installed or registry extensions, and no Nix packaging. The catalog does not read the extension store, and `--registry` is an unexpected argument that the usage does not name (the `rusty-gufo:` lines of gufo-extension-manager's `model/catalog.rs` and `model/mod.rs`). `gufo model list --json` keeps the fields (`extensionStatus` is always `built-in`). |
| The Nix flake (package, development shell and reference packages), its ROCr queue-memory patch and the Devlab CI workflows | Not ported: Cargo builds the binary against the installed ROCm, the Python tools install from `tools/requirements.txt`, the benchmark references build with `tools/bench/build-reference.sh`, and hosted CI runs the ROCm-free checks. A ROCm built with Gufo's [queue-memory patch](https://github.com/gufo-org/gufo/blob/v0.27.0/.devops/nix/patches/rocr-fixed-cwsr-rocm10.patch) keeps the same protection against queue evictions during host memory compaction. |
| Gufo 0.34.0's spoken conversations on `/v1/realtime` (without `intent`) and their browser page `GET /voice`, decision models (`gufo serve decision`, `POST /v1/systemone`, `gufo decide`), `gufo speak`, and `--mmproj` for speech models (Gufo #942) | Not ported: extension contracts that no model here implements. Live transcription and server turn detection (`server_vad`) of the same change are ported; gufo-realtime-voice holds Gufo 0.43.0's conversation session verbatim beside the transcription session the server runs. Gufo #1870 hands committed buffers to the model at its input sample rate in realtime transcription only, as conversations' speech recognition has no counterpart. |
| Flash-Next n-gram table keep-warm reads (Gufo #1459, `NgramTable::KeepWarm`) | Not ported: since Gufo #1671 Gufo's rows, like this engine's, read through the page cache, and Gufo keeps a device warm only through a second `O_DIRECT` handle; they would add a timed wakeup, which costs GPU clock on Strix Halo. |
| Gufo 0.42.0's experimental media capabilities (Gufo #1832): music and sound effects, image and video upscaling, frame interpolation and 3D generation through extension providers (`/v1/audio/music`, `/v1/audio/sound-effects`, `/v1/images/upscale`, `/v1/videos/upscale`, `/v1/videos/interpolate`, `/v1/3d/generations`), with v0.44.0's media job IDs chosen by the client (#2134) | Not ported: extension contracts that no model here implements. `gufo serve audio-generation`, `frame-postprocess` and `object-generation` parse as Gufo's and end in its refusal without a provider (exit status 2); the `gufo serve` overview does not list them. |
| YuE2 3B music generation (Gufo #1233): `gufo serve audio-generation --model yue2-3b` with its `POST /v1/audio/music` jobs, the model's catalog entries with the components #1233 installs into a subdirectory of the model, and the functional suite `music_service.py` | Deferred, by decision: it is a provider of the experimental media capabilities above, which are not ported, and its 7.8 GB of weights are licensed CC BY-NC 4.0. `gufo serve audio-generation` stays refused. #1233's move of the Qwen family's BF16 eager operators, which Qwen3-TTS and Qwen-Image-2.1 use, is ported. |
| TP=2 across two hosts (Gufo #1841, #1842, #1850, #1851, #1988, #1989, #2046, #2054, #2093, #2095, #2099's shared hunks, #2060's pair measurements, and of v0.44.0 #2133, #2139, #2142, #2146, #2154, #2193, #2210, #2212, #2214, #2218, #2232): `serve llm`'s Tensor Parallel options `--tp-world-size`, `--tp-rank`, `--tp-bind`, `--tp-peer`, `--tp-token-file`, `--tp-transport`, `--tp-rdma-device`, `--tp-rdma-port` and `--tp-gid-index`, the gufo-tp-wire control protocol, the RDMA leaf with `gufo diagnose --section rdma` and the `rdma` check of `all` and `inventory`, model_bench's pair arm (`--tp-peer-host`, `--tp-bind`, `--tp-arg`, target `gufo-tp2`), and v0.44.0's pairing of USB4 RDMA devices by cable with the RDMA control transport by default (#2210, #2214, #2232), batch engines in the handshake (#2154), rank 0's automatic cache within rank 1's ceiling (#2212, a host-budget seam that is unset on one host), the NixOS module and driver fork of the USB4 link (#2142, #2133), DeepSeek V4.1 Flash's shared expert split between the ranks and images on a pair (#2139, #2218) and the pair benchmarks with `model_bench/tp2.py` (#2193) | Not ported, by decision: rusty-gufo runs on one machine, where a pair can be neither used nor tested. The options are not registered, so each is an unexpected argument (exit status 2) and the `serve llm` help has no Tensor Parallel section; `--section` lists no `rdma`, `--section rdma` is an unknown section (exit status 2), and `all` and `inventory` run no `rdma` check. The TP shapes in Gufo v0.44.0's qwen4exp kernel copies are built but never launched. |
| Strix Point (gfx1150) builds (Gufo #682): the second kernel target, its runtime architecture checks and widened device guards, and the product names `gufo diagnose` gives gfx1150 devices (Strix Point, Gorgon Point; #2226) | Not ported: the kernels are built for gfx1151 only; ROCm 10.1 here ships hipBLASLt and rocBLAS kernels for gfx1151 alone, and no gfx1150 device is at hand to check outputs against Gufo's. What does not depend on the target is ported: `gufo diagnose` picks the RDNA 3.5 card when another AMD GPU is enumerated first, reports `hipDeviceIndex` and lower-case PCI ids and names a gfx1151 device Strix Halo or Gorgon Halo (#2226), `tools/ci/check-kernel-resources.py --arch` selects one target's code objects, the help, banner and video texts say "AMD RDNA 3.5", and the qwen4exp kernels carry Gufo's widened guards with their v0.44.0 sources. |
| The XDNA NPU (Gufo's `src/platform/npu`, the Qwen3 NPU decoder and prefill, the NPU paths of Qwen3-TTS, Qwen3-ASR and EmbeddingGemma 2, `diagnose --section npu`) and its v0.42.0 and v0.43.0 changes (#1793, #1800, #1801, #1806, #1807, #1811, #1830, #1983, #2083, the NPU attention of #1799 and the NPU paths of #1781) | Not ported: rusty-gufo runs its models on the GPU, and the NPU designs need an IRON (mlir-aie) build and XRT. `diagnose --section npu` parses as Gufo's and is refused after the parser. |
| DeepSeek V4.1 Flash (Gufo #1640 of v0.41.0 and its later changes up to v0.44.0: the SSD expert stream store, the Engram rows, the 1214 release with its Q2 and Q4 quants, its chat templates and tokenizer, DSpark batches and its text adapters, #2092; in v0.44.0 its chained decode launches and LDS chunk permutation (#2137, #2138), the expert store's model-neutral setup, ClassLRU cycle shift and dedicated memory on Windows (#2225, #2230, #2187), its pre-tokenization like `tokenizer.json` (#2228), the ranked router test of #2247 and its benchmark records (#2189, #2219, #2233)) | Deferred to a step of its own, by decision (Gufo 0.41.0 sync): its smallest quant takes 280 GiB, more than the 128 GiB and 192 GiB targets hold, so its routed experts stream from the SSD through a store rusty-gufo does not have yet. rusty-gufo keeps DeepSeek V4 Flash, which Gufo 0.41.0 removed (#1715), at its v0.39.0 reference. Of the DeepSeek V4.1 Flash commits only the shared parts are ported: the host budget's CMA page cache (#2102), the cache's capture-boundary hook (#2047, the position itself by default) and #2228's functional-suite hunks (the image-count order and the reasoning budgets keyed on its `deepseek41` preset, with #1640's preset budgets), which stay inert until the model lands. DeepSeek V4 Flash is the model whose `bench` measures `--concurrency` above 1 (#2224), in the place of DeepSeek V4.1 Flash's `bench_concurrency`. |
| Keyed tag closers for tool-call arguments (Gufo #2016: `TaggedArguments`' `value_close_prefix` and `value_close_suffix`, which end a declared key's value at a closer of its own, such as `</city>`) | Not ported, by decision: only the out-of-tree MiniMax-M3.1 extension declares them, and no model here does, so constrained and parsed tool calls are the same. #2185's `xml_item` spellings of tagged values, which build on them (`TaggedArguments::xml_item`, the server's `json_tool_tags` with `PlanXmlValue` and the grammar's `MayBeString`), are left out with them; its schema-typed values for untyped dialects are ported ([untyped tagged values](#implemented-differently)). |
| The fused decode indexer on the side stream (Gufo #2088): where the decode overlap holds, Gufo runs it beside the attention projections inside the captured graph | Not ported yet: its key and query rows are regions of the pass's phase buffer, which the main stream writes at the same time, while gufo-hip lends a side stream whole allocations; the port needs buffers of their own for them, which change the single-session attention route. The indexer runs on the main stream with the same outputs: a gap in speed only. |
| Ending reasoning at a runner's compact tool-call header (Gufo #2184: a runner whose Qwen call spelling opens with `<tool_call><function=` ends reasoning there in the parsers) | Not ported, by decision: only the out-of-tree MiMo extension writes that header; no built-in or Loom syntax does, so reasoning ends where it did. |
| Gufo 0.44.0's benchmark tooling (#2149, #2152, #2157, #2158, #2161, #2164, #2166 to #2169, #2171, #2175, #2201, #2204): results unified across categories (gufo-benchmarks/2), raw evidence out of the repository, `tools/bench/bench-model.py`, companion models, extension releases and their CI freshness gates | Not carried over, by decision: it serves Gufo's published benchmark results. rusty-gufo's gates are `tools/bench/ab.py` and `ab-upstream.sh`, and `tools/gufo/model_bench` stays the copy adapted from v0.43.0; it takes the measurement fixes (a warm-up for every depth and concurrency level #2161, one server and cached prefix across single-user depths #2167, prefixes sized with `/tokenize` #2168, multi-user levels on one server #2169, the depth grid to 1,000,000 tokens #2166) when the `benchmark-model` skill is next used. |

### Implemented differently

| Area | Rust |
| --- | --- |
| `gufo model` (Gufo #1203, #1522, #1582, #1590, #1788, #1880, #1975, #2100) | Gufo v0.43.0's Rust implementation, `gufo model clean` and the install rollback through `_<id>.staging` and `.<id>.previous` (#1975) included, without the catalog components of #1233 that install into a subdirectory of the model (YuE2's, [not carried over](#not-carried-over)), gufo-extension-manager at Gufo's path (`src/ext/extension_manager`, without its C ABI, `gufo extension` and the extension registry's transfers `transfer/registry.rs` and `transfer/metadata.rs`): its clap command line (`cli.rs`; help on stdout, usage errors with exit status 2), commands, messages, store layout (`installed.json`, `blobs/`, hard-linked model directories, `downloads/`) and `--model <ID>` resolution, verbatim but for the lines marked `rusty-gufo:`. Its host, C in Gufo (`src/ext/extension_manager/src/abi/host.rs` over `src/ext/extension_host/extension_host.cpp`), is gufo-model; the callbacks only `gufo extension` uses answer an internal error. The catalog is embedded per model crate: the "models" entries and `models.lock.json` of Gufo v0.36.0's built-in extensions and of the gufo-extensions releases for Nemotron 3.5 Bolt, Nemotron 3.5 ASR, OmniVoice and VoxCPM2, under their extension names, handed over as Gufo's generated `BuiltinModelCatalog`. Downloads are gufo-model's port of the same downloader rather than Gufo's `transfer/{download,hub,sha256}.rs`, which read the Hub settings from the process environment where gufo-model takes them from the environment it is handed (its tests change them in process) and hash through gufo-crypto: one worker thread per transfer over `gufo-http-client`, as Gufo's (#1546), with Gufo 0.40.0's behaviour (a repository without an owner reuses its own Hugging Face cache entry, a copy does not replace what a failed reflink left) v0.42.0's (a cached blob staged beside the part file and renamed over it only when complete, #1883; a symlinked blob linked through its target, #1908) and v0.43.0's (the free space checked before part files are created, and a failed call's fresh part files removed, #2100); their requests and results equal Gufo's download golden (`tests/ext/extension_manager/http_client_expected.json`, unchanged since v0.39.0; `src/cli/model/tests/http_client_golden.rs`). Ranges are written as they arrive, where Gufo buffers 8 MiB under the part file's lock; "cannot write" and "cannot open" errors keep the system's reason, and an unreadable `HF_TOKEN` file counts as no token. `installed.json` entries whose file paths, digests or entries would leave the store are refused (Gufo checks the IDs only), and a model source's repositories must be `<owner>/<name>` and its LFS digests 64 hex digits (Gufo checks for a '/' and the length). Tests that need a store run in a child process with `GUFO_MODELS_DIR` set, since setting the variable in the test process needs `unsafe`. `gufo help model` prints the usage (Gufo has no such help topic). |
| Command lines (Gufo #1580, #1585, #1590) | Gufo v0.44.0's Rust command lines, gufo-cli at Gufo's path (`src/cli/dispatch`), every module verbatim but for the lines marked `rusty-gufo:`, without its C ABI (`abi.rs`, `parse_abi.rs`, `values.rs`, `include/gufo/cli.h`, and each module's `#[repr(C)]` mirror with its conversions): clap parses every command line from its bytes, prints help on standard output and a usage error with exit status 2, as Gufo does. The binary is the host (`src/cli/src/host.rs`): it makes the checks Gufo's C++ host makes after the parser, in its order, and runs rusty-gufo's commands. rusty-gufo's own options are registered by `src/cli/dispatch/src/rusty_gufo.rs`: the server options under Gufo's `Server` heading, `--cache-ram-warm-bytes` under `Cache`, `--api-compat` and `--responses-reasoning-target` under a heading `API` of their own, where clap prints each help on a line of its own (under `Reasoning Defaults` it would do so for every option there), and `gufo arbiter`. The top-level help and `gufo serve --help` list only what rusty-gufo serves; every other help text is Gufo's, so it also names what rusty-gufo does not port: `gufo speak`, `decide` and `extension`, `gufo serve decision`, the media modalities `gufo serve audio-generation`, `frame-postprocess` and `object-generation`, `--cpu`, `bench --enable-yarn`, `serve llm --trace`, `--mmproj` of `transcribe`, `serve tts` and `serve asr`, `diagnose --section npu` and `extensions`, and extension models' artifacts. Those command lines parse as Gufo's and are refused after the parser with `Error: ... (docs/development/PARITY.md)` and exit status 2, `--mmproj` of `transcribe` once the audio is read, as Gufo refuses a model without a projector; the media modalities end in Gufo's own refusal without a provider ([not carried over](#not-carried-over)). An adapter file for a model without text adapters ends in Gufo's load error of a runner without them, before the model loads ([text adapters](#implemented-differently)). Gufo v0.44.0's TP=2 options (`serve llm --tp-*`, the help's Tensor Parallel section, as #2210, #2214 and #2232 changed them) are not registered and `diagnose --section rdma` is an unknown section, so both are usage errors (exit status 2); the dispatch modules leave their lines out at lines marked `rusty-gufo:`. DeepSeek V4 Flash, which Gufo 0.41.0 removed (Gufo #1715), keeps Gufo 0.40.0's wording in `bench --concurrency` (help and error) and `serve llm --dspark-model`, and its driver is the one that measures `--concurrency` above 1, which every other model refuses with Gufo #2224's message and exit status 2; rusty-gufo's Gemma 4 and Nemotron drivers keep refusals of their own, which that check now always precedes. `src/cli/tests/cli_parity.rs` replays Gufo 0.44.0's goldens with rusty-gufo's help edits and replies; Gufo's `serve` cases past the parser were recorded from its v0.39.0 C++ host, and its `gufo video` cases past the parser were written from v0.40.0's `video.cpp` and replayed against its C++ build. |
| `gufo eval` (Gufo #1580) | Gufo v0.40.0's Rust command, gufo-eval at Gufo's path (`src/tooling/eval`), verbatim with its tests: clap's help and usage errors, the requests, grading, report and exit codes. The pinned questions are read at run time from the source tree's `tests/fixtures/eval/antirez-ds4.json` (Gufo's path), else from `share/gufo/eval/antirez-ds4.json` two levels above the executable, also when an ELF loader starts it (Gufo #2215), else from `/usr/local/share/gufo/eval/antirez-ds4.json`, where the container image installs them, as Gufo's build points its `GUFO_EVAL_SOURCE_DATA` and `GUFO_EVAL_INSTALLED_DATA` at the source tree and the install prefix. #2215's lookup of `gufo video`'s default data has no counterpart: MiniMax H3's source manifest is embedded in the binary. |
| GGUF headers (Gufo #1261, #1535, #2176) | Gufo 0.42.0's reader (`gufo-gguf`) with its descriptor budget and messages, which name the tensor a rejection is about, over the mapped file. The storage types this build sizes are the C++ core's of v0.44.0, MXFP4 (type 39) included (#2176), and NVFP4, which the Nemotron extension sizes. Every tensor must have a storage type this build sizes and a UTF-8 name: Gufo also opens a file with other tensors for its extensions and refuses it, with the same message, once no extension takes the model, and accepts any bytes as a name. |
| Conversation cache | Gufo 0.34.0's component cache (`gufo-cache`), with its policies, logs, `usage.gufo.component_cache` report and disk format, for every text model; each model's adapter has its C++ adapter's components and identity. In Rust the adapter's slot is the runner's state, and the pool's in-pass captures stop the step at each boundary (`TextPrefillProgress::Boundary`) instead of calling back into the cache from inside the runner. A runner guards the rows a step may write once, before the step, where Gufo's hooks guard at each write. |
| Component-cache backing | Pinned 64 KiB pages in segments of at least 128 MiB, committed ahead of each prefill on a helper thread until 2 GiB (prompts of at least 512 tokens) or the model's short target are free (1 GiB for dense Qwen and DeepSeek V4 Flash, 512 MiB for the others; Gufo: 2 GiB or 1 GiB), or by a capture that finds no free space. Before readiness the server commits free warm backing of `--cache-ram-warm-bytes`, by default the model's (2 GiB for dense Qwen and DeepSeek V4 Flash, 512 MiB for the others; Gufo commits a fixed 2 GiB), and after 30 s without cache work free segments beyond it go back to the system (Gufo keeps what it committed until exit). The backing events (`backing_prepared`, `backing_grown`, `backing_released`, `backing_limited`) and `transfer_resources` reach the server log for every model; Gufo's Flash-Next routes them to its log, its other runners pass no-op log hooks. Pages HIP refuses to register are used pageable. Not ported: the io_uring long-term page pin (`long_term_pinned_bytes` stays 0). |
| RAM cache on state pages (Gufo #1251, #1272, #1275) | Where sessions map their state as rows are written and the GPU heap covers host memory, the cache's segments take state pages the CPU maps at their GPU address and lends whole free pages to sessions at the host floor, as Gufo's. Under host pressure whole free state pages go back to the driver first, then pinned segments, and growth commits the state pages again at their addresses behind the remap barrier, as Gufo's; pinned segments given back leave the pool and come back as new segments (Gufo keeps their blocks reserved and recommits them first), and relief stops evicting once nothing it can give back is left. Transfers to and from state pages take the stream path as for registered pinned pages, the snapshot kernel at the pages' own address (their device alias, as Gufo's `CopySnapshot` finds it) where its alignment and size rule holds and `hipMemcpyAsync` otherwise, never Gemma 4's gather. |
| Shared session state (Gufo #1258, #1264, #1974, #2114) | As Gufo's, for Qwen3.8 27B, Flash-Next and DeepSeek V4 Flash: sessions that do not all fit at full context share the demand-mapped state of those that do, requests reserve their tokens and wait in arrival order, reclaim trims tails and drops idle frontiers (disk writes reading rows in place last, up to 30 s), decoders claim ahead, pause, and the youngest is stopped with 503 `memory_pressure`; 507 `insufficient_memory_permanent`, `/props` `max_prompt_tokens` and `/metrics` `gufo_shared_state_*` as Gufo's, and admission counts paused requests against the sessions, as Gufo's does since #1974. The load narrows wide copy verification until the sessions fit, as Gufo's. The 27B and dense Qwen3.5 share one activation scratch and one DFlash2 drafter per model where Gufo builds an executor arena (about 2.3 GB of prompt-batch scratch at 4,096 rows, its own BLAS handles) and a draft backend per session, so a session claims less here: near the boundary one more session can fit at full context (where Gufo would already share state), the RAM admission's host term is higher by those allocations, and a load creates its sessions in microseconds, before the state-page pool's 8 GiB warm-up has run, where Gufo's slower session creation lets the pool refill it between sessions (a four-session 27B DFlash2 load ends with about 6 GiB pooled here and about 21 GiB in Gufo; the same requests get the same replies). |
| Barriers in softmax and norm kernels | Seven kernels have a barrier that Gufo's lack, marked `rusty-gufo` in the source: MiniMax H3's `CausalGqaKernel`, `GroupedCausalGqaKernel` and `SoftmaxScoresToBf16SharedKernel`, Qwen3-TTS's `LayerNormKernel`, and the Qwen family's `AttentionHalfKernel`, `CausalSoftmaxKernel` and `LinearSpeculativeSamplingKernel`. The threads of a workgroup read a reduced value from a slot that thread 0 writes next, and a late wave can read the new value. In MiniMax H3's prompt encoder one attention head was wrong in 9 of 550 encodings, and in 9 of 150 of Gufo's build ([experiments](models/minimax-h3/EXPERIMENTS.md#a-race-in-the-prompt-encoders-attention)). Every other result keeps its bits. |
| Sticky HIP faults | A HIP stream refuses all work after an error that leaves its context unusable (214, 700, 702, 710, 719, 999), and the device probe reports the context as lost while such a stream lives, so the server answers 503 `device_lost` and exits with status 75 for its supervisor. Gufo's streams keep no such state: its server carries on when the probe's own copy still succeeds. Errors of a call alone leave both serving. After any loss `gufo serve` waits 250 ms before the shutdown, so the requests that failed with the device get their answers; Gufo raises `SIGTERM` before it sends the answer, which closes the connection first when the shutdown wins. |
| Remap barrier (Gufo #1308) | As Gufo's, a settle waits for the device; instead of keeping it idle for 400 us it has the kernel driver flush the process's GPU translations (it frees the 4 MiB block the previous flush allocated and allocates the next) and fails, settling nothing, when three attempts fail, as Gufo #1429 does (Gufo 0.36.0 waits for the idle time only; Gufo 0.38.0 flushes as well and, since Gufo #1455, skips the idle time where the flush runs, as here). The flush alone reaches every remapped address for kernels and the copy engine, quiet and beside another process (`remap_probes`), so a settle takes 0.07 ms instead of 0.48 ms with the idle time (gfx1151, 2,000 settles each). A region whose growth met a failed settle keeps the pages it mapped, unpublished, and owes their barrier and clear to its next call, and so after a failed access change or clear (owing the access too); Gufo #1429 and #1531 give back every page the device may not use yet. Its device synchronisation waits until no graph capture runs (a synchronisation invalidates another thread's capture), and a settle on a thread that captures settles nothing, so the remapped rows stay unpublished until a later settle; Gufo synchronises regardless. Gufo's idle time does not reach them while another process keeps the GPU busy (its own `idle2.hip` on gfx1151: 20 of 100 remaps new, the other 80 still old after 500 ms; with the flush 100 of 100), a gap of in-tree amdgpu drivers before Linux commit 566ed98e48be. The barrier's kernel-read probes are GPU tests (`gufo-hip --test remap_probes`). |
| Address reuse (Gufo #1544) | As Gufo's: the driver may hand a range given back to the next reservation in the process, so gufo-mem's `address_space` keeps one stamp of the ranges given back, which only rises; gufo-hip's ranges raise it to their last unmap before they free their addresses. A region created before a barrier ran since settles first, a scratch arena settles before the first pages it maps there (resident or transient), the park notes a remap for a page at a new chunk and the lendable range for the first page it commits. `PagePark::park` runs a barrier still pending before it returns the page, since the cache reads payloads on other threads, and refuses the page when that barrier fails. Rust's scratch arenas and lendable ranges keep their addresses for the process (Gufo's give them back), and Gufo's expert stream store has no Rust counterpart. GPU tests: `gufo-hip --test address_reuse`. |
| Threads sharing the page pool (Gufo #1562) | As Gufo's: remap-barrier holds belong to their thread and count (`release` ends one, a settle or `release_all` all of this thread's, another thread's calls none; a thread that holds itself waits only for another thread's settle; 64 fixed places, a 65th holder waits for one); `PagePool::aliases_for_copy` takes a copy run's scratch aliases at once and, past its first settle, waits up to `PagePool::ALIAS_WAIT` (250 ms, one budget per write) for other threads to give theirs back or queue them, then takes those free, so runs shorten instead of failing, as they do around stuck aliases (`copy_run_limit`); an alias dropped unqueued is given back (`CopySource`); a rewrite queues its copies and clears only after its access change; a settle that cannot take the settle lock returns at once when it has no work of its own, no remap pending and no alias to unmap, and a later settle of an alias request waits for another thread's only while the request's wait lasts and some alias is free; a region that unmaps pages cancels the work a running settle took into them and waits only for work it launched; `settle_barrier` runs the barrier alone and none of the queued work; `settle_remaps` ends this thread's holds also when another thread's barrier answered them; a write that fails ends its holds. Rust launches a settle's copies as one `fix_pages` batch under a `launch` lock, and a region that cancels launched work waits for that lock (Gufo synchronises the pool's stream); the settle lock is a flag and condition variable, so the bounded wait does not poll (Gufo's timed mutex); `count_fixups` notifies alias waiters only while some wait. Gufo's `AllocatesNothing` and `AllocationFailureTakesNoAlias` have no Rust counterpart: a counting allocator needs `unsafe` gufo-mem may not hold, and Rust aborts on a failed allocation. Host tests: `gufo-mem --test shared_pages` (the fault and sharing tests on the fake backend), `--test remap_barrier`; GPU: `gufo-hip --test state_region`. |
| Shared state pages (Gufo #1308, #1429) | As Gufo's: a checkpoint keeps the session pages its rows live in, mapped a second time in the park; a restore maps the pages the checkpoint fills completely; a session that writes shared rows replaces those pages first, copied through scratch aliases or cleared after the remap barrier; queued copies survive a failed barrier and are dropped for pages a region unmaps. Every address that maps a page holds its own handle, so the driver releases a page only once nothing maps it. A replacement whose map fails makes the pages that did map accessible and gives back a run whose access change fails (Gufo #1531 gives the whole run back after either), and a park sweep keeps addresses the driver refused to unmap for the next sweep (Gufo marks them free). As Gufo #1531: a restore gives back the pages whose access change failed; a copy or clear that fails fails the next `settle_remaps` of the thread that queued it, whichever call ran it, while a map's or write's own settle (`settle_barrier`) and the cache's report only the barrier; a scratch alias whose unmap the driver refused is not handed out again, and keeps its page from the pool, until a settle that runs work, `unmap_done_aliases` or `release_free` unmaps it, and one the driver says has nothing mapped any more after a run's failed unmap is free. The pool tells its threads' queued work apart by an id instead of its address, since tests drop pools. The regions' registry (`Region::Find`) is the page pool's. The park's sweep and its release of free pages wait until no graph capture runs, and a region handed to the deferred frees first drops the copies queued into it, since a settle holding them may wait for that queue's gate. Transfer streams and copy-engine copies enter the barrier's bracket as Gufo's; Gemma 4's gathers and Flash-Next's snapshot settling (ordinary memory, no demand-mapped state) stay outside it, which the translation flush tolerates. The cache side is Gufo's: for an adapter that sets `Capabilities::shared_restore`, captures keep completed rows in their pages, charged like copies within the RAM budget beside the pool's blocks; RAM restores name their unborrowed chunks to `begin_shared_restore` and load the rest; disk writes copy parked rows to staging on the copy engine, else through their stream; prefill starts and idle periods sweep the park, and host-pressure relief gives the state pool's free pages back before pinned segments. Gufo's Flash-Next opts in where the park exists; on the host's runner, whose inventory adapter has no shared restores yet (missing in the extension API's LLM contract), its restores copy every row, which its loads and its validation back. Its K/V writers (passes, batched decode, the predictor, rollbacks, the YaRN re-rotation, snapshot restores) still replace shared pages first, with Gufo's ranges; the prefill pass copies out borrowing snapshots before the replacement, as Rust's batch and predictor paths do (Gufo's `Forward` replaces first). The predictor's rewind replaces no pages ahead (Gufo's `MtpRewind` calls `BeforeWrite`); the next predictor pass replaces the pages it writes. |
| Component-cache transfers | Flash-Next creates `sessions + 1` native transfer streams shared by `18 * sessions + 1` leases, each fenced by its own event, and other models 64 exclusive streams, as Gufo's; in a shared pool a transfer ordered against an execution stream runs on that stream (Gufo's `BindTo`) instead of a shared stream joined to it by events, so a shared stream carries only copies that wait for nothing but earlier copies; a failure quarantines the shared stream with all its leases, and a shared pool exhausted after a quarantine hands out a stream that refuses every transfer (Gufo throws). Copies of an idle slot are settled copies on the cache's transfer streams without the model lock, as Gufo's. Flash-Next converts keys back to the native rotation on the model's stream and reads them on the host, and the host's runner orders rows lent by another slot after the model's stream; captures of the host's runner wait for the state's capture fences, events recorded after each runner call on the model's stream and the draft's (Qwen), so they wait for that session's work alone, as Gufo synchronizes the session's own stream, and DeepSeek V4 Flash's calls end settled; the Qwen3.6 MTP rows, head-major on the device, copy with one strided copy per head (`Storage::Planes`), as Gufo's. DeepSeek V4 Flash's calls end with the device finished (`EngineInfo::calls_end_settled`), so its captures and restores copy without the model lock or a synchronization, as Gufo's. Copies then run on a transfer stream with nothing ordered behind them. Rows lent to a checkpoint are settled when lent (one host synchronization per capture, or per borrow outside one) instead of a synchronization per borrow, and lent chunks of one slot join into one copy at restore, as Gufo's. Their restores run on the model's stream as Gufo's `BindTo`; Flash-Next converts keys back to the native rotation into device staging and reads that on the host synchronously, where Gufo's conversion kernel writes the registered pages through their alias; Gemma 4 captures wait for the model stream's earlier work, also another session's prefill, where the extension waits only for that session's writes. |
| In-place disk write wait (Gufo #1480, #1482) | A cold acquire waits for the pending disk writes that read its slot in place on a condition variable that each finished write notifies, instead of polling every 10 ms, as timed wakeups cost GPU clock. It checks the request's cancellation when it starts and whenever it wakes: at a finished write and, beside running decoders, after their decode round once the request is cancelled. An inline wait, with nothing running or a limit below one decode round, notices a cancellation only when a write finishes or its limit (at most 5 s) runs out; Gufo notices it within 10 ms. When a write settles, the wait rechecks the rest at once and sleeps to the possibly earlier deadline (Gufo #1482), where Gufo applies an earlier deadline at its next 10 ms poll. |
| Persistence writer's preservation wait (Gufo #1549) | The writer runs the oldest job whose sources are preserved and dependencies written, as Gufo's. While every such job waits for slot preservation, it sleeps until a slot announces a preservation transition (rows preserved or retired, a failed idle copy, a slot reset or destruction) or the queue changes, through one process-wide notification (`slot::wait_for_preservation`), instead of polling every 1 ms and backing off to 16 ms, as timed wakeups cost GPU clock. A transition in any slot wakes it to recheck. `StreamedStore::write`, given a borrowed source still in its slot, sleeps on the same notification or a stop request where Gufo pauses 1 ms per check. |
| Cache waits without polling | Gufo's cache polls where nothing notifies: its stop-aware waits check the stop token every 1 ms, a disk write waits for the staging lease checking its token every 2 ms, asks the model whether it is idle every 2 ms while it yields and retries the disk store's I/O lock every 1 ms, and with the RAM cache off a capture waiting for staged backing retries every 20 ms. Here each sleeps until notified, as timed wakeups cost GPU clock: a stop request runs the wakes that waits register on the token for as long as they block (as `condition_variable_any` registers a stop callback), the staging lease and the I/O lock announce each release, the server announces every change that may leave the model idle for the writer (a slot no longer busy, an acquire waiting for its writes), and the ledger announces each release of backing, after which the capture retries (Gufo's write completion wakes it before the job releases its backing). Deadlines stay: a write yields at most 500 ms, a capture waits at most 20 s. Stops and releases take effect at once rather than at the next poll. |
| Double-buffered disk writes (Gufo #1549) | A streamed payload's two lanes are written by a scoped helper thread started for that payload, where Gufo keeps one helper thread for the whole publication; a publication of several large streamed payloads starts one thread per payload. |
| Disk eviction scores and orphan sweeps (Gufo #1576) | As Gufo's: each catalog record caches the payload bytes it alone references, which move with a file's sole ownership as references join and leave, and orphan reclamation removes each file with the status its directory listing observed instead of a second stat. The full recomputation of the score exists only with the `testing` feature, where `records_for_testing` asserts that it equals the cached one, as Gufo's debug builds do. |
| Disk store claim index (Gufo #1593) | As Gufo's: the store keeps one row per payload file its entries reference, with the geometry, digest and owner count every owner shares, charged to the ledger and hashed as Gufo's `KeyHash`; publication attests reuse and validates its candidate against the rows, registers its claims once its payloads are durable and rolls them back when it fails, retirement unlinks the files whose last owner it was, and recovery rebuilds the rows from the entries that survive validation. `check_claims_for_testing` (a `testing`-feature method) returns a logic error where Gufo's `CheckClaimsForTesting` throws; Gufo's extension SDK note for that hook has no counterpart, since no extension sees gufo-cache. |
| Resumed disk conversations (Gufo #1605) | As Gufo's: tracking a publication lends it the reuse of its nearest tracked prefix of the same input or lineage, unless another conversation's checkpoint (generated frontiers aside) leaves its path at or below that prefix; a `touch` replaces the loan with a read, and admission still keeps a just-published ancestor whose only reuse is lent. |
| GPU-visible host buffers | Host staging, executor and upload buffers are `hipHostMalloc` memory, and the component-cache backing registers anonymous pages. Not ported: Gufo #1249, which allocates these buffers as anonymous pages pinned long-term through io_uring (`IORING_REGISTER_BUFFERS`) before registering them, keeping them out of page compaction, and falls back to `hipHostMalloc` when the pin fails (low `RLIMIT_MEMLOCK`); rusty-gufo always takes that fallback. |
| State-page reclaim brake (Gufo #1363) | As Gufo's: once reclaim made pages from the page cache, a refault window of up to 600 s watches the host's workingset refaults, and refaults of a quarter of the bytes reclaimed (32 to 512 MiB) stop reclaim for 60 s, drop the warm-up target and give back the pages made beyond the high watermark. Gufo's pool thread checks the window on a 250 ms timer while it is open; here it is checked, at most every 250 ms, at the wakes the pool thread already has (its one-second idle wait among them) and at each lender's reclaim, since timed wakeups cost GPU clock, so on an idle pool the brake can engage up to about a second later than Gufo's. |
| Disk cache startup listing (Gufo #1934) | As Gufo's: opening the store lists each managed directory once, counts the managed bytes and observes every dependency from that listing, and the first sweep removes only the orphans it named (up to 65,536) unless a publication, retirement or reference rejection came first. Each entry is stat'd on the listing thread; Gufo stats a listing in batches of 16,384 entries across up to eight threads (from 1,024 entries on), which shortens the start over a cache of many files. |
| Host memory budget (Gufo #2066, #2102, #2165) | As Gufo's `ext::host_budget`, in gufo-core (`text/host_budget.rs`): the page cache in CMA pages, the cgroup and GTT terms (no GTT term where `/proc/meminfo` is the host's and the GPU heap does not cover host memory, #2165), the measured GTT charge and their log fields. The charge's baseline sample is taken when `gufo serve` starts loading a text model; `prompt`, `chat` and `bench`, which use no cache ceiling, take none. |
| Weight upload staging failures (Gufo #1844) | As Gufo's, a failed staging allocation names the call that failed (the stream, or the host buffer of its size) with the HIP error; Gufo also names the staging slot, which `HipError`'s fixed operation text leaves out. |
| Wide prefill scratch release (Gufo #1928) | As Gufo's, a qwen4exp wide prefill set maps the narrowest width that fits, and the allocations of the pages it gives back are freed on a thread of the arena (Gufo measured about 7 ms for a 4.6 GiB set). That thread frees them only while no graph capture runs (the deferred queue's gate, as every free that may synchronise the device), so a capture that begins meanwhile waits for it; Gufo frees them beside captures. |
| Device in the cache identity (Gufo #1854) | As Gufo's rule: `device_arch=<gcnArchName without features>` closes the identity on every device but gfx1151, `unknown` when the device query failed. gufo-serve links no HIP, so the binary records the device's architecture once before it builds its text caches, where Gufo reads HIP's current device for each cache. This build runs on gfx1151 only, so the line appears only after a failed query. |
| Graph instantiation (Gufo #1935) | Gufo queries the null stream after each `hipGraphInstantiate`, because ROCm 10.1 and 10.2 leave the null stream's fence dirty and every later call on a blocking stream then enqueues a system-scope marker first. rusty-gufo creates every stream non-blocking, so it makes no such query. |
| Speech request waits (Gufo #1808, #1812) | A Qwen3-TTS or Qwen3-ASR request that waits for its batch worker sleeps until the worker wakes it after a step (Qwen3-TTS also after an admission) and checks its cancellation then; Gufo's callers wake every 10 ms (TTS) or 5 ms (ASR) to check, and timed wakeups cost GPU clock. A cancelled request is seen at the worker's next step instead. |
| Flash-Next n-gram rows across cache checkpoints | A step ending at a cache boundary reads the n-gram rows of the host's lookahead; the next step uses them only if it takes exactly those tokens, where Gufo also accepts a common prefix. Otherwise it reads them again. |
| Image sessions and HIP graphs | Graph keys carry whether a session has an image RoPE table, so text graphs survive an image's arrival and image graphs are captured once per shape. |
| Flash-Next quantized-GEMM scratch | Each routed call of the vendored tier allocates from scratch the executor passes (`qfn_mmq_set_scratch`), so a captured graph keeps memory that cannot be freed under it; Gufo's tier grows one arena per stream in blocks (Gufo #740). |
| Flash-Next chained recurrent state (Gufo #1459) | As Gufo's: decode passes chain the Gated DeltaNet state in a ring per layer, a chained verification's rollback shortens the chain, and every other reader applies it first. The pending-rollback word stays 0: Gufo sets it after a wide copy verification and lets the next pass restore the kept row's state, where the rollback here restores it at once, with the same state. Readers that only see the session (`Snapshotter` captures, the inventory adapter's private reads) refuse a chain still to apply instead of applying it: `Adapter::begin_capture` takes the slot mutably and the engine's state applies the chain there (`EngineState::prepare_capture`), as Gufo's `CaptureState` does, and `Model::save_snapshot` and `Model::snapshot` take the session mutably. As Gufo's, the ring and the rollback tables come with a session's first chained pass and are not counted in its state bytes. A geometry the fused launch does not take stores the state every pass. |
| qwen4exp DFlash2 drafters (Gufo #1550, #1660) | As Gufo's: device code, launch order, host arithmetic, width policy, grammar fit and block verification, for Flash-Next's and Qwen4's drafters. A session's proposal passes replay HIP graphs kept with the session's drafter state, up to 32 shapes per session, the first run of a shape eager and the second captured, as this repository's graph caches do; Gufo keeps 32 proposal graphs over all sessions and captures a shape at its first run (Gufo #1787). The disk cache's identity records `draft_max_tokens` 7 for DFlash2, the block the drafter proposes, where Gufo records the configured draft limit (7 unless set). A session's draft vocabulary table lives on the host and each proposal uploads its sessions' tables into one device buffer, where Gufo keeps one table per session on the device; the selector's candidate ids reach the codebook gathers and `Select` through a bound (an id outside the vocabulary reads row 0; a row with fewer than 16 non-NaN rescored values would give Gufo's `DequantRows256` id 0x7fffffff, which finite activations never produce). A session's drafter state is one allocation per ring, and DFlash2 sessions declare no MTP state (Gufo's declare the draft block's state unused, so the Rust state claim is that much smaller). The cached window's header is written in front of the restore buffer when a capture starts, and a capture of the live window waits for the session's last context rows on their fence, as Gufo #1607's `AwaitStored`. Gufo's captures run beside other sessions' passes, so #1607 also applies a parked session's recurrent chain on a stream of its own (`MaterializeGdnBeside`); here a capture prepares under the model's lock, which a pass recording a decode graph holds, and applies the chain on the model's stream. Batched decode chains the recurrent state as Gufo's batched `GatedDeltaNet` does; the convolution history a chained rollback left is copied into the session's history before the batch, where Gufo's launch reads it from the rollback row (`GdnBatchItem::conv_history`): the same values. |
| Flash-Next and Qwen4 35B-A3B wide prefill passes (Gufo #1265, #1274) | A prompt pass with no decoder beside it takes up to 14,336 rows on a second set of the row buffers in a scratch arena, mapped only while the host can spare it and released at the next decode step or at idle, as Gufo's; the conditions, pass widths, cache plans and outputs are Gufo's. On the host's runner a step's end is set before its in-pass boundaries are (`Engine::step_end`), so a step with boundaries that does not finish the prompt ends at the chunk, 128 rows before Gufo's `StepThrough` end; aligned step ends continue the prompt exactly (`prefill_steps.rs`). The wide set also holds the quantized tier's scratch and the device copy of the n-gram rows, so it maps about 0.6 GiB more than Gufo's 4.6 GiB and needs that much more free memory to be taken; Gufo's tier keeps the block it grew for a wide pass resident afterwards. The index buffers of the wide set are resident, zeroed device memory (about 2 MiB). A wide pass split into layer groups puts the narrow set back while it waits, so decoders between groups run on that set and their graphs, and the idle release runs without the model lock, refused while a pass holds the wide set. The arena keeps its addresses reserved when its model goes. |
| Qwen4 35B-A3B engine (Gufo #1614) | A copy of this repository's Flash-Next engine with Gufo's Qwen4 changes (shapes, kernels, upload, probe, MTP block of the model file, chat dialect), so Flash-Next's rows above apply to it too (`q4n_mmq_set_scratch` for its quantized-GEMM scratch). Gufo's Qwen4 package branched before Flash-Next's #1601 and #1607: the greedy copy stops at the committed history, as Gufo's Qwen4 does, and #1607's fence wait for the DFlash2 window, which Gufo v0.41.0's shared engine has for both models, applies to Qwen4's drafter too. The HTTP runner keeps Flash-Next's load checks (chat template, draft limit) and messages, with Gufo's Qwen4 messages for the speculative backends and the MTP block. |
| Qwen4 35B-A3B upload re-encoding (Gufo #1614, #2002) | `CopyAsQ8_0`, `UploadWidened` and the lossless 12.25-bit copy of the BF16 PLE key and value (`EncodeC12`, #2002) on the host in Rust: single-precision operations in the C++ order without fused multiply-add, rounding half away from zero and to-nearest-even F16 scales as the x86-64 build of `device_model.cpp` computes them, rows spread over up to 32 threads; Q5_K rows are dequantized by the crate's own port of `DequantizeQ5_K`. The resident-byte count and the decode staging width follow the C++ upload, the Q5_K MTP projection's included. The 12.25-bit copy is allocated once its encoding fits, where Gufo allocates it first; UD-Q8_K_XL's F16 projections, which take such copies in Gufo, are not ported. |
| Qwen4 35B-A3B and Flash-Next probes | Each claims only its own width (Gufo's `ProbeQwen4Gguf`, `ProbeFlashNextGguf`); the Qwen4 probe also checks the trunk's expert formats over all shards, as Gufo's, while Flash-Next's still checks only the architecture and width. |
| Qwen4 35B-A3B pass splits and in-pass checkpoints (Gufo #1863) | As Gufo's: since v0.42.0 every Qwen4 prefill pass, also one of 8 rows or fewer, keeps the BF16 residual, the paired 128-token expert tiles and the last layer's final-query attention, so a prompt split at any row gives the logits of one pass (`split_prefill.rs`, Gufo's `split_prefill_test`) and an in-pass checkpoint the state of a split there. Gufo v0.42.0's own Flash-Next `continuation_adapter_test.cpp`, bound to Qwen4's traits and operator table, passes every in-pass case on Qwen4, with a dynamic YaRN restore distance of 0.453078, as this engine's; `component_adapter.rs` takes Flash-Next's strict form. Flash-Next's forms of `prefill_steps.rs` and `quality.rs` are still left out ([checks](models/qwen4-35b-a3b/CHECKS.md#pass-splits-and-in-pass-checkpoints)). |
| qwen4exp one-token gated-down launch (Gufo #1712) | As Gufo's for an `expert_ff` of 512 (Qwen4-35B-A3B). Gufo's `FusedDownInput` also admits 1,024 expert rows, whose down view `mul_mat_vec_moe_dispatch` stops with a `GGML_ASSERT` (it takes K 512 or 640); here such a model takes the two launches instead, and the launcher's contract (`launch.toml`) is `m == 512`. No supported model has 1,024 expert rows. |
| qwen4exp decode batches (Gufo #2018, #2029, #2035, #2088) | As Gufo's: the router, routed expert, attention, PLE, Gated DeltaNet and fused-mixer batches, the batched greedy predictions and MTP sketch rows, and the Q8_0 shared expert on the side stream, each row as its session's own forward computes it. A lane's one-row and frontier logits wait in pinned rows of their own (at most eight of about 1 MB, allocated at the first batch), where Gufo stages them in rows of its logits buffer, which #2029 copies out before a lane's bulk download reuses it; the batched attention's session tables are host-mapped, one per layer, where Gufo stages them and copies them once per pass; and the batched attention is counted (`Executor::attention_batches`) instead of reported on standard error. Identical greedy DFlash2 requests in one batch are planned as one, at the first one's calibration (#2229); its device check makes the two slots' calibrations differ by a 64-token decode on one of them, where Gufo's sets one to distrust its drafts (`DistrustAdaptedDrafts`), a weaker check. |
| qwen4exp deep block selection (Gufo #2250) | As Gufo's: a prompt pass wider than eight rows whose context reaches 16,384 blocks of the 4 × 128 indexer selects its rows 1,024 at a time with `SelectBlocksDeep`, without the score matrix, and finishes the rows it hands back on the ordinary path, and an executor whose context capacity reaches that depth allocates the 34.6 MB scratch when it is created. `select_blocks`' launcher passes the two trailing parameters #2250 adds (the deep rows and their key maxima) as fixed null pointers, since without row states `SelectBlocks` reads no key magnitudes; the deep pass and its hand-backs take adapters of their own (`SelectBlocksDeepScratch`, and `SelectBlocksDeepRows`, which computes `SelectDeepLayout` in C++), both refusing a scratch smaller than `SelectDeepScratchBytes`. |
| qwen4exp numbered prompt lines (Gufo #2140) | As Gufo's: greedy copies also match a view of the prompt's numbered lines without their numbers, rebuilt from the session's tokens. The view's text is encoded again as Gufo's tokenizer encodes any string without special tokens: gufo-core's Qwen encoder, which took UTF-8 text only, gained a byte-level form that keeps ill-formed UTF-8 as it is and normalizes only the valid runs between, as ICU's normalizer does, and splits stray bytes as `DecodeUtf8` reads them. |
| qwen4exp n-gram table on slow storage (Gufo #1901) | As Gufo's: the storage classification (sysfs, device-mapper and btrfs members, an `O_DIRECT` probe of up to 32 reads), the placement and `event=ngram_table`, which the server logs, as the engine has no logger. A resident table keeps the file open with its 8 MiB row cache, which Gufo frees; its requests report no n-gram rows, as Gufo's. Gufo's change stops its keep-warm reader, which this engine never had. |
| DeepSeek V4 Flash quantized-GEMM scratch | The vendored tier reuses its persistent scratch on the engine's stream; Gufo's C++ engine runs on the legacy stream, the only one where the tier reuses it. |
| Dense Qwen weights on the device (Gufo #708, Gufo #794) | A whole-file device image, filled through eight pinned staging buffers that drop the mapping's pages as they go; when the image would leave the device heap less than its dispatch reserve, or its allocation fails, the file falls back to a registered host copy. Gufo falls back to its per-tensor weight upload. |
| Qwen-Image weight upload (Gufo #830) | `gufo_hip::FileUpload` owns each destination buffer from `copy` until `finish` hands it back, so no safe caller can reach memory a reader thread is still filling. The reader count, staging size, queue bound and the overlap of staging and copying are Gufo's `WeightUpload`. |
| Video embedding input (Gufo #869) | The same FFmpeg libraries, loaded the same way on the first video; `gufo-ffmpeg` reaches struct fields through a C shim built against the build's headers and refuses libraries of another major version, where a mismatch would be undefined behaviour in C++. |
| Rerank capability (Gufo #1443) | The contract is a crate of its own, `gufo-ext-rerank` (`RerankModel` for `RerankRunner`), and the service, routes and metrics are Gufo v0.40.0's in `gufo-serve`. There is no extension registry: the binary lists its reranking providers (probe, resolve, load) itself, as it binds every model, and `RerankRunnerOptions`' provider options are not carried, since Qwen3-Reranker declares none. |
| Qwen3-Reranker-0.6B engine (Gufo #1548) | The launches, their arguments and their order are Gufo v0.40.0's, over its kernels verbatim; `engine.cpp`, `runner.cpp` and the attention plan of `rr_attn.hpp` (`BuildPlan`, `BuildRowSlots`) are Rust. The launch contract cannot bound the plan's tile table value by value, so the engine checks every tile against the rows and key tiles of its launch before the upload (`AttnPlan::check`). Each micro-batch's index tables are allocated with the batch's exact bounds and uploaded one by one, where Gufo grows its buffers once and waits once. A HIP error that poisons the stream also counts as a lost device. The model's bench (`tests/bench/bench.cpp`) and its profiling events are not ported. |
| Video capability (Gufo #931) | The contract is a crate of its own, `gufo-ext-video` (`VideoModel`: Gufo's `VideoProvider` with its `VideoRunner`), and the job service's host and the API live in `gufo-serve`. There is no extension registry: the binary binds MiniMax H3 (probe, resolve, load) itself, as it binds every model. Cancellation is the host's check, which the model polls where Gufo reads its `CancellationToken`: Gufo's provider sets that token from a thread that polls the host's check every 10 ms, and `gufo video` from a SIGINT watcher thread that polls every 10 ms; here no thread wakes while the GPU works. |
| Video job service (Gufo #931, #967, #968, #998, #1176, #1526, #1598) | Gufo v0.41.0's `src/serving/vision/video_jobs` at Gufo's path (`gufo-video-jobs`): every module and its tests verbatim but for the lines marked `rusty-gufo:` (the helpers only its C interface used, and sha2 0.10 for the keyframes' SHA-256 where gufo-crypto wraps sha2 0.11), without the C interface (`ffi.rs`, `include/gufo/video_jobs.h`) and Gufo's C++ service on top of it (`cpp/`). `src/serving/src/video_jobs.rs` is the host, as that C++ service is: the model's presets, durations, checks, reports and generation through `gufo-ext-video`, the prompt kept and wiped as Gufo's payload, model aliases in requests and `/v1/models`, and Gufo's messages, codes and log lines. A panic of the model or the clock in a callback during a call into the service is what an exception of a provider hook is in Gufo: the service changes nothing, and the call resumes the panic once it returns (`gufo serve video` reports one at startup as Gufo reports the exception); on the worker the service handles it as Gufo's does: a report or telemetry the model cannot make fails the job with `storage_error`, a failed clock gives way to the system's. The API (`video_api.rs`) stays rusty-gufo's port of Gufo's `video_api.cpp`: unknown request members ignored, keyframes checked at admission. Job IDs come from the standard library's randomly keyed hasher where Gufo reads `std::random_device`. `gufo serve video` has no refusal for a build without HIP, since the binary is always built with HIP, and `--manifest` is optional: without it the model checks the root against the source manifest it embeds. Gufo's `video_jobs_reference_test.cpp`, which compares the crate with the frozen C++ service it replaced, is not ported; `video_jobs_test.cpp` is (`src/serving/tests/video_jobs.rs`, through the host). |
| Video request decoding (Gufo #1176, #1526) | Gufo v0.40.0's `src/protocol/video_request` at Gufo's path (`gufo-video-request`): its decoder, checks, check order, messages and tests verbatim without the C ABI (`include/`, `gufo_video_decode`, the `#[repr(C)]` types, the `c_abi` test and the `tests/no_memory.rs` allocator test); the server implements its `Host` trait in Rust. The server keeps the accepted strings as Rust `String`s, so form bytes that are not UTF-8 become U+FFFD where Gufo keeps them, and a data URL that is not UTF-8 "could not be read". `src/serving/tests/video_request.rs` compares the decoder with a frozen copy of the handler it replaced (`video_api_reference`), as Gufo's `video_request_test.cpp` does, on bodies drawn with rusty-gufo's shared `mt19937_64` instead of libstdc++'s `mt19937`. |
| MiniMax H3 MP4 output | As Gufo's: the `ffmpeg` program as a child process with RGB24 on its standard input and F32 PCM on a second pipe, Gufo's arguments, bounded cancellable writes of both streams, a partial file renamed when done and `ffprobe`'s delivery check (`gufo-ffmpeg`'s `mux`, over `std::process`). The audio pipe reaches the child through a `pre_exec` hook, `gufo-ffmpeg`'s one `unsafe` outside the FFmpeg libraries. The container image installs the `ffmpeg` program. |
| MiniMax H3 engine | The launches, their arguments and their order, the rocBLAS and hipBLASLt calls with Gufo's pinned solutions, fallbacks and byte checks, and the host arithmetic are Gufo v0.40.0's, over its device code verbatim. A DiT workspace owns the one stream its blocks run on, where Gufo gives each block a stream of its own and sets the shared rocBLAS handle's stream per call, since gufo-hip buffers belong to the stream that allocated them; the blocks still load their weights concurrently, on streams of their own. A block run from the host writes its output into the dead activated region, where Gufo writes it over the gated attention residual (no launcher gates in place); the values are the same. The prompt encoder maps, prefaults and registers each layer's file interval as Gufo does on Linux, but registers it on the compute thread, where Gufo registers it on the loading thread ([experiments](models/minimax-h3/EXPERIMENTS.md#prompt-encoder-weights-in-pinned-copies)). The source manifest is embedded in the binary, where Gufo installs it as data; `--manifest` and `GUFO_H3_SOURCE_MANIFEST` name another copy. The pipeline fills its telemetry as the phases complete, so a failed or cancelled generation's telemetry holds what ran, where Gufo returns it on success only. The crate's module documentation and [UPSTREAM](../../src/models/minimax_h3/UPSTREAM.md) list the details. |
| Inkling 2 Mini | The launches, their arguments and their order are Gufo v0.40.0's, with v0.41.0's batched Q8_0 projections (#1618), v0.42.0's loop messages after the generic expert kernels (#1534) and v0.43.0's text adapters and steered post-convolutions (#1537, #1964, #1978, #2070); the prefill's side stream is a fork of the main stream with the same events. A prefill split into layer groups returns to the scheduler between groups, where Gufo calls back into the host: the paused pass keeps its spilled activations, drafter features and checkpoint storage, and its in-pass checkpoints reach the cache after its last group, where Gufo's consumer reads each inside the pass. Graphs are captured at a shape's second step (Gufo: the first), and the decode prefetch calibration keeps the losing layout's graph. The DFlash2 drafter bounds its candidate ids in one extra launch (`d2_bound_ids`: an id outside the vocabulary reads row 0), where Gufo's gathers read them unbounded. Host selections run on scoped threads per step instead of a pool that stays up. `gufo prompt` and `gufo chat` refuse `--image`, which Gufo's runner commands drop. The crate's module documentation lists the details. |
| NemoChonk Nano 95B-A7B | The launches, their arguments and their order are Gufo v0.44.0's, over its kernels verbatim. A prefill split into layer groups returns to the scheduler between groups, where Gufo calls back into the host inside the pass; its in-pass checkpoints reach the cache after its last group. One prompt pass runs at a time, and a second is refused while it is paused. A decode or a verification of one session takes the path of several, with the same bytes. The snapshots a verification rolls back to are made for as many sessions as verify together, where Gufo makes eight at the first, and the MTP block computes in the trunk's update buffers instead of two of its own. The scratch of passes above 4,096 rows exists only where memory is demand-mapped; Gufo allocates it whole elsewhere. The projector is checked before the model loads, where Gufo opens it afterwards. `gufo prompt` and `gufo chat` refuse `--image`, which Gufo's runner commands drop. [UPSTREAM](../../src/models/nemochonk_nano/UPSTREAM.md) maps the files. |
| Text adapters (Gufo #1535 to #1538, #1681, #1945, #1957, #1958, #1960, #1962, #1964, #1968, #1978, #2036 to #2040, #2070, #2182, #2213) | As Gufo's: the GGUF LoRA and control-vector readers, the registry of `--lora`, `--lora-scaled`, `--steering-ablation`, `--steering-addition` and `--lora-init-without-apply`, `/lora-adapters` and a request's `lora`, the prompt cache's partitions per selection, passes grouped by selection, each model's sites and routes (on qwen4exp also a separate output head, whose drafters' heads stay stock, #2213), the registration log line (#2182), the low-rank and steering kernels verbatim in gufo-lora at Gufo's `src/runtime/lora`, and the steered instantiations of the engines' kernels, captured into graphs of their own for selections of control vectors alone. A command line that names an adapter file for a model without text adapters fails with Gufo's message before the model loads; Gufo's host refuses it once the runner has loaded. The rank scratch (128 KiB at rank 512) and, on Inkling 2 Mini, 25 KiB of steering scales and status words are allocated once per model when the first file registers and shared by its sessions; Gufo reserves the scratch in every session, adapters or not, and counts it at admission. Factor bytes are not in the model's resource claim, where Gufo adds them to `resident_weights_bytes`, which its serving does not read. An adapted step finds nonfinite logits through a status buffer of its own, where Gufo reuses its token words, and a fused steering step checks them after its graph replay; the requests it fails are Gufo's. The launchers refuse misaligned rows and a site outside the plan, which Gufo's run unchecked, and half factors are packed in place. A selection partition's metadata charge in the cache's byte counters differs from Gufo's by a few bytes (one `Arc` for two `shared_ptr`s). Not ported: the adapter coverage of qwen4exp's custom stages (#2058, #2067; no custom stages here) with the hook-input oracle and #1945's oracle fix that need them, DeepSeek V4.1 Flash's `LaunchLowRankSum` (#2092), and of Gufo's tests the poisoned-logit seam, the sampled DFlash2 runs with a real adapter, `RunnerBatches`, the white-box mixer-input, shared-input and routed oracles, `StockChargesMeetAFixedBudget`, the allocation counts and a few cache fault and ledger-pressure cases, of #2213's the MTP head check (the draft heads are stock by construction), `CheckPacked`'s zero-B case, the tied-head refusal on the device (a host test refuses it), the short pass of `CheckPrefillBoundaries` and `ReadFloatFactor`'s BF16 case, and #2231's seeded DFlash2 lanes past their stop tokens (no adapted batch lane here is seeded). |
| Generated-token logprobs (Gufo #814) | Streaming buffer limits count the logprob records at Rust struct sizes, a few bytes apart from C++. Requests that select the unmodified argmax verify in the batched path, which Gufo also uses unless batched verification is off. |
| DFlash2 prompt features | The 27B target captures prompt features into one pinned buffer per model, which grows to the longest prompt and serves every session; Gufo pins about 400 MiB of host memory per session at startup. The cache does not charge the buffer, so `slot_pinned_bytes` reports 0. |
| Message text that spells a control token | Tokenized as text by whole message span; Gufo decides per tokenized slice, so a prompt slice that cuts such a span can tokenize differently (and reuse less cache). |
| Responses reasoning | Trimmed like the chat completion's reasoning, as llama.cpp does; Gufo keeps the newline before `</think>`. |
| Parsed JSON numbers | Keep the token read only when the canonical spelling would differ (not for integers of at most 15 digits), so arrays of token IDs allocate nothing per number; Gufo keeps every token. What is written is the same. |
| Deprecated draft options | `serve` warns after the command line parsed; Gufo warns before it checks the rest, so its warning also precedes a usage error. |
| A stream cancelled before any output | Still commits its empty response (logged as `disconnected` once the client is gone); Gufo writes nothing and logs `completed`. |
| Range errors | Bounds print as integers, without `std::to_string`'s decimals. |
| HTTP transport (Gufo #1366, #1419, #1487, #1791) | Gufo 0.42.0's `gufo-http-server` (hyper over tokio), with its lane for health polls at the connection limit (#1791), without its C ABI: handlers, and the liveness callback that answers those polls, are Rust closures with owned requests instead of C callbacks with pointer views, and the crate has no `unsafe` (SIGPIPE stays ignored by the Rust runtime, interface indexes come from sysfs instead of `if_nametoindex`, no Windows branch). A WebSocket reader sleeps until the session's idle deadline where Gufo's wakes every 500 ms, so a silent session closes at 120 s instead of up to 0.5 s later, and a client's ping counts as activity, which keeps a session open through long silences; Gufo answers it but closes all the same. The 100 ms device-loss poll runs on its own thread with a timed wait, where Gufo's tokio interval also wakes the runtime's workers on every tick (about 40 instead of 10 idle wakeups a second). SIGINT and SIGTERM reach a thread blocked on signal-hook's iterator, where Gufo's watcher polls every 50 ms. Request IDs count per server, Gufo's per process. A handler panic answers 500 `unknown server error`, as Gufo's dispatcher answers an exception that is not a `std::exception`. |
| Unicode property escapes in schema patterns | General categories and the binary properties listed under [structured output](../SERVER.md#structured-output) are accepted; scripts, blocks and other properties are rejected, where Gufo resolves them through ICU. |
| Untyped tagged dialect values (Gufo #2185) | As Gufo's: gufo-generation-parse at v0.44.0, whose tagged values carry no type when a registered dialect opens raw and typed values alike, so that each declared value reads as its schema says (`untyped_values`). No dialect registered here has such a syntax: Loom's glm and atem formats, whose native syntax does, are not scanned as they stream, and their calls reach the server as JSON markup written from the package reader's parsed calls, so no tool call changes. The parser's tagged corpus cases run through Gufo's test scanner (`ScanTaggedToolCalls`), ported into the tests as a dialect whose value openers are all equal. Gufo's split of `json_constraint_reasoning.cpp` moves code that has no counterpart here. |
| Loom provider (Gufo #1315, #1303) | A built-in model crate (`gufo-loom`) instead of an extension: no extension manifest or `serving.hip` metadata; a server that loads a Loom package makes no HIP call, as Gufo's, and unlike Gufo's (#1396) not even to report device memory when the load fails: its `load_failed` line carries only the GTT counters. The runtime is loaded through `gufo-loom-embed`, the crate that holds every call into it; besides Gufo's places it honours `GUFO_LOOM_LIBRARY` ([Loom packages](../models/loom/README.md#the-loom-runtime)). Checkpoints whose cache payloads die inside a runner call are released by the next holder of the model lock (Gufo's mutex is recursive). Gufo's runner `chat` prints no responses; rusty-gufo's does. Since Gufo v0.43.0 the runner names its tool-call dialect through `TextModelRunner::tool_dialect` (`gufo_core::text::ToolDialect`, whose scanned calls are gufo-generation-parse's types), where Gufo registers the `loom-gemma4` and `loom-inkling2` dialects by name (#2107, #2112); Gufo's generic scanner is `tool_scan.rs`. The binding's own argument checks answer with Loom's refusal codes, so they never mark the model lost (#2074), while a failed mixed epoch (#2084) marks it lost at once, where Gufo's check does not; the log says the model cannot serve until restarted. The copy gate (#2087) sits under a lock of the runner instead of the model's. |
| A panic on the scheduler thread | Fails resident and queued requests with 503 `scheduler_failed` and exits with status 70 ([lifecycle](../SERVER.md#lifecycle-and-limits)); Gufo terminates. |
| Structured-output vocabulary at startup | A build failure does not stop the server; the first constrained request builds it again and reports the error. Gufo fails startup. |
| DeepSeek V4 Flash startup lines | Written to stderr directly, so `--log-level` does not filter them. |
| Prompt passes beside decoders (Gufo #1039, #1175) | The same scheduling decisions as Gufo 0.35.0: every runner declares a scheduling profile (a required `TextModelRunner::scheduling_profile`, checked at load as Gufo does), keeps its full pass width and splits each pass into the profile's layer groups, with a decode round between them. The pass returns to the scheduler between groups instead of calling it back, and Qwen3.8 27B and dense Qwen3.5, which share one activation scratch per model where Gufo has one per session, park the first 64 residual rows meanwhile (the most any decode step writes there), Flash-Next parks the first 64 rows of the buffers its pass carries into the next layer, as Gufo does, and DeepSeek V4 Flash parks the paused pass's workspace and lends the other sessions a decode workspace, as Gufo binds its `decode_workspace`; the outputs are the same bits. Nemotron 3.5 Bolt splits as its extension does. Gemma 4 declares its extension's profile (`40c573f`: unsplit passes of up to 512 tokens, decode steps of up to eight sessions between passes); Qwen3.6 35B-A3B, whose extension (Strycast `4882b7a`) declares none and would be refused by Gufo 0.35.0, declares unsplit 512-token passes with one session per decode step. |
| Dense Qwen3.5 prefill attention (16/4 and 8/2 heads) | The WMMA attention of the Qwen3.8 27B, instantiated for these head counts, at any prompt length; Gufo runs `LaunchBatchedAttention`, which holds a row's scores in LDS up to 16,128 positions. The logits differ in the last bits (FP16 queries and probabilities); the checked prompts give Gufo's tokens but for one near tie of the two best logits ([Qwen3.5 checks](models/qwen3.5/CHECKS.md)). Long prompts prefill many times faster. |
| Nemotron 3.5 Bolt expert routing with NaN logits | A hardening of the extension's `RouterTopKKernel`: a NaN selection score counts as -inf, so a token whose router logits are all NaN routes to the lowest experts where the extension writes an expert ID out of range (the expert count, or 0x7FFFFFFF with 512 experts), which its routed products read and its prefill route kernels write out of bounds. Rows with at least as many finite scores as experts used route as before; the output of a NaN row stays NaN ([Nemotron checks](models/nemotron-3.5-bolt/CHECKS.md)). |
| Gemma 4 expert routing with NaN logits | The same hardening of the extension's `TopKRow` (`TopKKernel`, `RouteGroupedKernel`): a NaN logit counts as -inf, so a token whose router logits are all NaN routes to the lowest expert where the extension writes an expert ID out of range (the expert count, or 0x7FFFFFFF with 256 experts), at which `expert_scale`, the group table and the routed products read and the prefill expert counts write out of bounds. Rows with at least as many finite logits as experts used route as before; the output of a NaN row stays NaN ([Gemma 4 checks](models/gemma-4/CHECKS.md)). |
| Flash-Next in-pass checkpoints with `--enable-yarn` (Gufo #905, #963) | A checkpoint's snapshot header records the YaRN factor its session's keys are rotated with. Gufo 0.34.0 writes the factor of the checkpoint view, which `MakePrefillCheckpoint` leaves at 1, so restoring an in-pass checkpoint of a session past 262,144 tokens re-rotates keys that are already scaled. Within the native context both write 1 and the payloads are the same bytes. |
| Qwen3.6 35B-A3B images (Gufo #1236) | The shared Qwen vision encoder runs Gufo v0.35.0's fused attention for Qwen3.8 27B, Flash-Next and Qwen3.6 35B-A3B alike. The extension's vendored encoder still has Gufo's earlier hipBLAS attention, so image embeddings, and with them some image-prompt tokens, differ from the extension's own build; the image fixtures come from the extension with Gufo's change applied to its encoder ([checks](models/qwen3.6-35b-a3b/CHECKS.md)). |
| Image capabilities (Gufo #1050, #1212) | The image service declares two capabilities, guidance and image to image, and refuses a request that needs a missing one with Gufo's HTTP 400 messages; Qwen-Image-2.1 declares both. Gufo's edits and transparent-background flags are not ported: the only image runner supports both. |
| Qwen-Image memory log lines (Gufo #1212) | Gufo's engine logs `event=memory_check` before a large request's condition caches fill and `event=memory_exhausted` when a step finds less than 512 MiB free. The model crate has no logger, so the server logs the same lines when the request ends, before the image's `event=generated` line or with the 503. The Debug-level `event=memory phase=...` lines are not written. Free memory is `hipMemGetInfo`'s; Gufo's Windows DXGI segment accounting is not ported. |
| EmbeddingGemma 2 audio projections (Gufo #1410) | hipBLAS `sgemm`, as in Gufo 0.34.0, which rocBLAS runs in place. Gufo 0.39.0 calls `rocblas_gemm_ex` instead, so that on Windows, whose rocBLAS lacks its own GEMV kernels, a one-token clip can pass a separate C (`BetaZeroGemmC`); on Linux it passes C = D. Not compared against a Gufo 0.39.0 build. |
| Gemma 4's options in the help (Gufo #1518) | `--draft-calibration`, `--draft-trace`, `--prefill-weights` and `--image-tokens` are listed under `Provider options:`, each description ending in `(gemma4)`, as Gufo lists the options of the installed Gemma 4 extension; Gemma 4 is built in, so the block is always there. Gufo's CLI goldens leave that block out of the help texts, and so does `src/cli/tests/cli_parity.rs`. |
| Log lines before `gufo serve`'s usage errors | Gufo prepares the server options before the checks that follow its parser, so an invocation refused there (no `--model`, invalid limits) first logs `[gpu] event=queue_budget` and any `event=deprecated_option` warnings. rusty-gufo checks the whole command line first and logs these lines when a valid invocation starts; the errors and exit codes are Gufo's. Gufo's own comment applies the queue plan only once the invocation is valid, and the lines carry the time and the machine's GPU census, so `serve_cli_cases.json` is recorded without them. |
| Speech model names | A TTS or ASR server accepts `qwen3-tts`, or `qwen3-asr` and `qwen3-asr-1.7b`, only when the loaded model declares them (Qwen3-TTS, Qwen3-ASR); Gufo accepts them whatever speech model is loaded. |
| Repeated transcription fields (Gufo #2124) | As Gufo's, `timestamp_granularities[]` may repeat and any other multipart field given twice is refused with 400 `invalid_multipart`. Field names are compared after a lossy UTF-8 conversion, so two names that are not UTF-8 and convert to the same text are refused here, where Gufo, comparing their bytes, ignores them as unknown fields. |

### Only in rusty-gufo

| Option | Meaning |
| --- | --- |
| `--api-compat gufo\|llama.cpp` | Request semantics where Gufo and llama.cpp differ; `gufo` (the default) is Gufo's ([server](../SERVER.md)). |
| `--responses-reasoning-target summary\|reasoning-text\|reasoning` | Where `/v1/responses` puts the raw reasoning; `summary` (the default) is Gufo's. |
| `--sse-ping-interval N` | llama-server's SSE keep-alive interval; Gufo keeps streams alive at a fixed interval. |
| `--cache-ram-warm-bytes N` | Cache backing committed before the server is ready and kept when idle, by default the model's ([component-cache backing](#implemented-differently)); Gufo commits 2 GiB at load and keeps all it commits. Until the Gufo 0.41.0 sync it was spelled `--cache-ram-reserve-bytes`, which Gufo 0.41.0 gave the host RAM reserve (Gufo #1736). |
| `--api-key KEY` | API-key authentication as in llama-server: `Authorization: Bearer` or `X-Api-Key`, or on a WebSocket upgrade the `openai-insecure-api-key.KEY` subprotocol, on every route but `GET /`, `/health`, `/v1/health` and `/healthz`. Gufo 0.34.0 removed it (Gufo #967). |
| `gufo arbiter`, `--arbiter HOST:PORT` | GPU sharing between servers: text generation yields while a streamed TTS falls behind real time ([sharing the GPU](../ARBITER.md)); a TTS server that synthesizes several requests at once (Qwen3-TTS, Gufo #1808) follows one playback buffer per stream and reports the least. Under a grant, a model whose scheduling profile splits passes by layers pauses between the layer groups of its full-width passes, so its outputs stay those of an unthrottled server; one with unsplit passes (Gemma 4, Qwen3.6 35B-A3B) stops after each 512-token unit, as for a waiting short prompt. |
| `--diarization-model DIR` of `serve asr` and `transcribe` | Nemotron 3 Diarization beside Nemotron 3.5 ASR labels the words and segments of `diarized_json` and `gufo transcribe`, also with `--live`, and sends a realtime session's segments as OpenAI's `conversation.item.input_audio_transcription.segment` events, with speakers ([model](../models/nemotron-3-diarization/README.md)); Gufo takes labels only from the speech recognition model itself, and its realtime sessions have none. |
| `/v1/audio/known_speakers`, `/v1/audio/diarizations`, `known_speakers` of transcriptions and realtime sessions, the realtime event `speakers.clear` | Voices learned from recordings and named in transcripts, who talks when without a transcript, and a session that forgets the other speakers ([known speakers](../SERVER.md#known-speakers)). `diarized_json` also takes OpenAI's `known_speaker_names[]` and `known_speaker_references[]`, which Gufo ignores as unknown fields. |
| `--speaker-model DIR` of `serve asr` | ReDimNet2+ or TitaNet Large tells known speakers from strangers by their voice ([ReDimNet2+](../models/redimnet2-plus/README.md), [TitaNet Large](../models/titanet-large/README.md)); without it the diarization model gives every voice the name of the most similar one it knows. `/v1/audio/embeddings` returns its prints ([voice prints](../SERVER.md#voice-prints)). |
| `--live-delay LEVEL` of `serve asr` and `transcribe --live`, `delay` of a realtime transcription session | How much audio a live transcription of Nemotron 3.5 ASR hears before it writes text, in OpenAI's levels ([levels](../models/nemotron-3.5-asr/README.md#delay-of-live-transcription)); Gufo always takes 0.56 s, the default here, and refuses a session's `delay` as an unknown field. |
| Times of Nemotron 3.5 ASR's words and sentences | `verbose_json` and `gufo transcribe --format json` report them from the frames the decoder emitted the tokens at; the extension reports none, so its answers have `segments: []` and no `words`. |
| `POST /detokenize`, `/tokenize` with `with_pieces` | llama-server's token text routes ([tokenizing](../SERVER.md#tokenizing)); Gufo serves `/tokenize` only, without pieces. |


## Performance against Gufo

A/B runs of `target/release/gufo` against a C++ build of v0.28.1 with the
same ROCm 10.1 runtime (`tools/bench/ab.py`; `tools/bench/ab-upstream.sh`
runs every workload below, with the models named in its header). A
workload runs as whole runs of one binary, the C++ build twice and then
Rust twice; the C++ runs stay the baseline for later candidates while the
reference and the toolchain stay the same. A side whose two runs spread
more than a warning level, or a Rust verdict that warns or fails, gets a
third run, and a third Rust run a third C++ run, so both sides choose from
three. Of three runs each metric counts the two better ones: a disturbance
(other load, heat, a cold page cache, another process's memory) only makes
a run slower or bigger. A side whose two better runs still differ by more
than a failure threshold gets a fourth run; if they still do, the workload
gets no verdict until the cause is found. Each run records the GPU
temperature, load average, available memory and other GPU processes at its
start and end. An interleaved re-check is recommended when a warning
remains and every Rust run is worse than every C++ run.
Rust must be no slower than C++ in prompt processing and generation within
1%, with a warning above 0.5%, and take no more peak memory than the
smaller of 1% and 256 MiB more, with a warning as soon as it takes measurably
more; each of these verdicts uses the bootstrapped 95% interval of the ratio
of a Rust run's rounds to the pooled C++ rounds (its upper bound for the
limits, its lower bound for the memory warning). Slowdowns below 1% are
often within the spread of the runs, and Gufo's C++ is tuned to its last
fraction of a percent; a time warning is examined when it holds across runs
and clearly exceeds the spread of the C++ runs. Memory weighs more than
speed: memory one model leaves free serves the others running beside it, so
within the 1% limits 0.1% less memory counts for more than 0.1% faster
prompt processing or generation. A server's aggregate time per generated
token with several concurrent requests (c4) passes when its median ratio is
at most 3% slower and warns above 1.5%: how the scheduler interleaves four
requests' prefills and decode steps, and whether speculative rounds share a
pass, depends on timing, so the rounds of one run fall into two modes on
both sides and the interval spans several percent even when the medians
agree; one request at a time (c1) keeps the 1% gate. Serve workloads also
report, without a gate, the memory a server keeps after 40 s without
requests, once per run.
Load time passes when the median
ratio is at most 10% slower and warns above 5%: a server loads its model
once and then serves many requests, the load depends on the SSD and the page
cache, and load time may be traded for faster prefill, decode or time to
first token. Peak memory is
everything a run takes from the machine: host memory the kernel cannot
reclaim, which on the APU includes the GTT, plus VRAM. Free pages parked on
the kernel's per-CPU lists count as free: MemAvailable leaves them out, and
DeepSeek V4 Flash's Rust load left up to 1 GB there for seconds, which read
as 0.3 to 0.7 GiB more than Gufo while its GTT, anonymous memory and slab
were equal or smaller (2026-12-04). Device memory (VRAM
plus GTT) is reported but not judged, as both sides keep some buffers in
different places: C++ commits 2 GiB of pinned cache backing at load and
keeps all it commits, Rust commits the model's warm backing at load (2 GiB for
dense Qwen and DeepSeek V4 Flash, 512 MiB for the others) and returns free backing beyond it when
idle ([component-cache backing](#implemented-differently)). Rust's text
servers therefore run with `--cache-ram-warm-bytes 2147483648`, Gufo's
2 GiB, for every model (`tools/bench/ab-upstream.sh`,
`CANDIDATE_SERVE_ARGS`): with 512 MiB each new server grows its backing
during its first requests, which cost the 27B with DFlash2 1.1 to 1.7% in
time to first token and 1.2 to 2.0% at concurrency 4, against −0.4 to +0.9%
and +0.5 to +1.8% with 2 GiB (2026-11-28/29). DeepSeek V4 Flash with DSpark
grows a segment inside every request and lost 2.3% in time to first token
against Gufo in paired rounds, 0.2 to 1.7% with 2 GiB, four concurrent
requests even (2026-11-29). Both default to 2 GiB; the other models keep
512 MiB, so an idle server holds less pinned
memory (Gemma 4 lost 5% on its first request after a pause to a larger
grow-ahead in 0.35).

### Against Gufo v0.44.0

The sync with Gufo v0.44.0 moves the references of Qwen4 35B-A3B and
Flash-Next, Loom packages, the transcription API, the command lines and the
serving metrics to the C++ build of v0.44.0 (`6162ae2b`); the other engines
keep the references their sections name, as Gufo 0.44.0 does not change
them. Checked without running rusty-gufo on the device:

- The qwen4exp kernels, compiled against the CMake objects of C++ v0.44.0:
  of 1,200 functions both builds have, 1,199 are identical, and the other
  is llama.cpp's abort stub, which prints its source path. Between C++
  v0.43.0 and v0.44.0, #2237's ordered sums compile to the same arithmetic
  with ROCm 10.1, #2227 changes only register allocation, #2250 adds
  kernels and leaves the others equal, and #2251 moves code.
- The fixtures recorded from C++ v0.44.0 (forward, session, batch,
  DFlash2 session, steering): Qwen4's logit, token, step, statistics and
  steering dumps and Flash-Next's logit, token, step and steering dumps
  equal v0.43.0's; only the snapshot and sync dumps differ, by #2151's
  payload v21.
- Gufo's cache sources are unchanged since v0.43.0: 46,844 cache events
  replayed in 9 configurations give identical decisions, and only the
  opaque chunk ids differ in one of them, because Gufo spends ids on a
  capture it retries after running out of memory.
- The metrics exposition equals v0.44.0's golden byte for byte.

On the device (2026-12-22), against the C++ build of v0.44.0:

- Loom, with a runtime from v0.44.0's embed sources and
  `loom-fun/unsloth-Qwen3.5-2B-loom` at `0cda9705`: the conformance suite
  passes 28 checks and fails the same reasoning-effort check on both
  sides, and the Loom requests, also from four concurrent sessions, and a
  withheld-syntax probe (four warnings on each side) give the same results
  ([checks](models/loom/CHECKS.md#against-gufo-v0440)).
- Speech recognition: the ASR device tests and `model_services.py` pass
  (11 of 11 on both sides, also with Nemotron 3.5 ASR), and
  `tools/serving/serve-diff.py --asr` finds its 62 records, the new cases
  included, equal; their log lines differed, as rusty-gufo's completion
  lines of 4xx and 5xx answers carried no `error_code=` then.
- Command lines: `--speculative off` and `none` turn Inkling 2 Mini's
  DFlash2 drafting off on both sides, with the same outputs (the Loom
  package at hand has no drafter), `--reasoning-effort` reaches the
  templates, an adapted run with it is refused identically, and `bench
  --concurrency 2` exits with status 2 and the same message (Qwen3.8 27B),
  while DeepSeek V4 Flash measures.
- `pi_agent.py` (3 of 3), `openai_sdk.py`'s prefill scheduling and logprobs
  cases, `gufo diagnose` and the device probe pass. `device_loss.py` passes
  7 of 10 cases, as before the sync: rusty-gufo treats HIP error 719, which
  the recoverable and probe-timeout cases injected then, as sticky, and the
  blocked-writer-watchdog case fails on C++ too.
- Flash-Next's dynamic YaRN restore check (`component_adapter.rs`, Gufo's
  `CheckDynamicYarn`) measures a mean logit distance of 0.71665 since
  #2151, above its bound of 0.5, and Gufo v0.44.0's own
  `continuation_adapter_test --yarn-only` measures the same and fails with
  the same message; the check is ignored here. Qwen4's form measures
  0.4799 (0.4531 before #2151) and stays active.

- Qwen4 35B-A3B: the qwen4exp kernel crates' tests, the extents of the
  deep-selection launches included, and the model crate's tests against its
  v0.44.0 fixtures pass. `borrowed.rs` checks device exhaustion
  with a capture of 33 tokens, here and for Flash-Next: since #2151 one of
  32 tokens reuses a released block, and Gufo v0.44.0's own
  `CheckDeviceExhaustion`, which captures 32, fails.
- Qwen4's functional suites with the drafter off, with MTP and with
  DFlash2: the cases that fail fail on C++ too, with identical requests and
  replies. A prompt of 76,758 tokens, past the deep-selection threshold,
  gives the same tokens and log probabilities bit for bit; its usage
  reports a widest prefill step of 14,208 tokens where Gufo's reports
  14,336 ([wide prefill passes](#implemented-differently)).
- Qwen4's cache suites with `--cache-disk`: 16 of 16 cases pass on both
  sides in three runs, with identical requests; a prefix that concurrent
  requests share is published and restored after a restart at the same
  3,196 tokens (#2238); entries written before payload v21 miss on both
  sides (#2151).
- `/metrics` and `/slots` with MTP and DFlash2 (#2129, #2203): the
  per-slot draft counters add up to the totals on both sides. The counts
  themselves differed from Gufo's on copied numbered lines, which this
  engine did not verify in wide passes yet (#1459, #2140).
- Qwen4's adapters over HTTP, one of them targeting `output.weight`
  (#2213), with MTP and DFlash2, and `steering_batches`: tokens and log
  probability bits equal Gufo's.
- Flash-Next: its device tests against the v0.44.0 fixtures pass, but for
  the dynamic YaRN check above and the ignored
  `in_pass_checkpoint_covers_every_shape`, which failed before the sync and
  whose counterpart fails in Gufo v0.44.0's `snapshot_test`
  ([checks](models/qwen3.8-flash-next/CHECKS.md)).
- Flash-Next's functional suites with the drafter off, with MTP and with
  DFlash2: all 53 suites of each mode pass.

A/B runs against the C++ build of v0.44.0 (`ab-upstream.sh`, 2026-12-22 to 24;
rusty-gufo over Gufo, so below 1 is faster or smaller; every invocation's
outputs equal):

| Workload | Prefill per token | Decode per token | Memory | Verdict |
| --- | --- | --- | --- | --- |
| `q4-ar` | 0.999 | 0.998 | 0.960 | pass |
| `q4-mtp` | 1.003 | 1.004 | 0.976 | pass |
| `q4-dflash2` | 0.995 | 1.003 | 0.962 | pass |
| `q4-ar-d64k` | 1.003 | 0.999 | 0.984 | pass |
| `q27-q4-ar` | 1.002 | 1.003 | 0.999 | pass |
| `fn-ar` | 0.997 | 0.998 | 0.994 | pass |
| `fn-mtp` | 0.999 | 1.005 | 0.994 | none: Gufo's load times differ too much between runs |
| `fn-dflash2` | 0.999 | 1.003 | 0.994 | pass |
| `fn-ar-d32k` | 1.002 | 1.001 | 1.001 | pass |

| Workload | First token | Per output token, alone | Per output token, four at once (Thai, mixed scripts: eight) | Memory | Verdict |
| --- | --- | --- | --- | --- | --- |
| `serve-q4-mtp-t08` | 0.991 | 0.982 | 0.980 | 0.964 | pass |
| `serve-q4-mtp-json` | 1.001 | 1.003 | 0.996 | 0.953 | pass |
| `serve-q4-ar-json` | 0.994 | 1.004 | 0.988 | 0.949 | pass |
| `serve-q4-mtp-thai` | 0.992 | 1.000 | 0.985 | 0.969 | pass |
| `serve-q4-mtp-scripts` | 0.992 | 0.999 | 0.991 | 0.975 | pass |
| `serve-fn-mtp` | 0.998 | 0.999 | 1.006 | 0.989 | pass |
| `serve-fn-mtp-t08` | 0.995 | 0.988 | 0.969 | 0.992 | pass |
| `serve-fn-mtp-json` | 0.997 | 1.003 | 0.899 | 0.986 | pass |
| `serve-nemochonk-ar` | 1.001 | 1.001 | 0.999 | 0.995 | pass |
| `serve-nemochonk-mtp` | 1.005 | 1.002 | 0.964 | 0.977 | pass, with a warning: first token up to 1.007 |
| `serve-nemochonk-mtp-t08` | 0.995 | 0.968 | 0.965 | 0.977 | pass |
| `serve-q4-ar-mixed` | 1.001 | 1.000 | – | 0.976 | fail: first token of the shortest prompt in a burst, 1.038 |
| `serve-q4-ar-prefix-disk` | 0.995 | 1.007 | – | 0.975 | pass, with a warning: a lone request 1.007, its decoding 1.008 |
| `serve-q4-mtp-lines` | 1.008 | 1.006 | 0.980 | 0.974 | fail: copies of numbered lines, alone (decoding 1.011) |
| `serve-fn-mtp-lines` | 1.078 | 1.007 | 0.987 | 0.991 | fail: first token of a lone request |

- `fn-ar-d32k` takes about 0.1 GiB more than Gufo in every run, within the
  gate's 256 MiB.
- `serve-q4-ar-mixed`: v0.43.0's runs gave the same 1.040 for that prompt;
  the longer prompts of the burst get their first token 1 to 2 % sooner
  than Gufo's.
- `serve-q4-ar-prefix-disk` ran again once disk writes went out of their
  pinned staging, as Gufo's; copying each piece into a second host buffer
  first, a lone request's first token took 1.019 and its output tokens 1.009
  of Gufo's time. In the bursts the first tokens come 1 to 4 % sooner. What
  is left of the decoding ([open work](#open-work)) is not there without a
  disk tier.
- `serve-q4-mtp-lines` and `serve-fn-mtp-lines` were measured with wide copy
  verification, which came after the sync; before it, a lone request of the
  former decoded at 1.8 times Gufo's time per token. `q4-ar`, `q4-mtp`,
  `fn-dflash2`, `serve-fn-mtp` and `serve-q4-ar-mixed` ran again with it and
  gave the ratios above within 0.003, `serve-fn-mtp` 0.990 with four
  requests; `fn-dflash2` got no verdict, as our load times differed too much
  between runs.
- What is left of both comes from the GPU's power boost: for about six
  seconds of requests after a load the GPU draws up to 117 W, then about
  90 W, and a pass takes about 6 % longer. A request of these workloads takes
  1.5 to 3 seconds, so the boost ends within the three counted ones. This
  engine's load has a burst of host work on 32 threads in its last two
  seconds, Gufo's has none there, though both loads take the same energy; the
  boost then ends about 0.3 s sooner here, and the request it ends in counts
  as slower. In alternating runs of both servers the other counted requests
  decode within 0.4 % of Gufo's time on both models; on Qwen4 they take 1.000
  to 1.002 of it when 15 s pass between load and first request, and 0.999 to
  1.003 in a longer series past the boost. The warm-up request, which is not
  counted, decodes 0.3 to 1.3 % slower than Gufo's; its cause is open. Earlier
  the same day `serve-fn-mtp-lines` passed (0.998, 0.999, 0.987 and 0.991),
  and that build and the measured one take the same time in alternating runs.
- Cold prompts of about 90 and 460 tokens, with and without a capture, get
  their first token within 0.6 % of Gufo's or sooner.

`asr` passes: 0.951 of Gufo's time per request, 0.955 of its memory.

The workloads of v0.43.0 carry over, the C++ side built from v0.44.0; what
the sync changes in them:

- `q4-*`, `fn-*`, `serve-q4-*` and `serve-fn-mtp*`: the qwen4exp kernels
  (#2227, #2237, #2251), the checkpoints of every pass (#2151, whose
  smaller private state leaves the cache room for more of them), and the
  drafting of greedy requests that copy numbered lines (#2140) or decode
  identical DFlash2 requests in one batch (#2229), on both sides.
- Engines the sync does not change keep their v0.43.0 workloads; one
  control (`q27-q4-ar`) shows that Gufo's v0.44.0 build of such an engine
  still matches.
- New workloads:
  - `q4-ar-d64k` (#2250): Qwen4's bench, 512 prompt tokens and 64
    generated at a depth of 65,536 tokens (a context of 66,049), where
    every pass of the prompt row reaches past 16,384 indexer blocks and
    selects its blocks without the score matrix.
  - `serve-q4-ar-prefix-disk` (#2238 and the time to the first token of
    back-to-back requests): `serve-q4-ar-mixed` with a disk tier and a
    shared prefix. Every conversation opens with the same system message
    of about 4,400 tokens, and each server keeps its `--cache-disk` in a
    new directory that `ab.py` removes when the server stops. After the
    warmup request each request restores the message and prefills only its
    own turn, one after the other and in the mixed bursts, while the disk
    tier writes; the restored token counts must be equal on both sides.
  - `serve-q4-mtp-lines` (#2140): greedy MTP replies, alone and four at
    once, that copy a 55-line file shown with `cat -n` line numbers. A
    request decoding alone verifies them in passes of up to 64 rows
    (#1459). `serve-fn-mtp-lines` is the same on Flash-Next.

### Against Gufo v0.43.0

The sync with Gufo v0.43.0 moves the references of Qwen4 35B-A3B,
Flash-Next, Inkling 2 Mini and Qwen3-TTS to the C++ build of v0.43.0 and
adds its text adapters to the 27B and dense Qwen3.5. In A/B runs against
the C++ build of v0.43.0 (2026-12-19 to 21) `q4-ar`, `q4-mtp`,
`q4-dflash2`, `fn-ar`, `fn-mtp`, `q27-q4-ar`, `serve-fn-mtp-json`,
`serve-inkling-ar`, `tts-customvoice`, `asr` and `image` passed. The others
failed on the time to the first token alone: `serve-q4-ar-mixed` on the
shortest prompt of a burst (1.040) and, as `serve-q4-mtp-t08` and
`serve-fn-mtp-t08`, on the upper bound of a lone request's interval (medians
1.005, 0.999 and 1.007). The workloads of v0.42.0 carry over, the C++ side
built from v0.43.0; what the sync changes in them:

- `q4-*` and `serve-q4-*`: Qwen4's int8 WMMA head (#2018) and its 12.25-bit
  PLE copy (#2002, 31 MiB more on both sides). The concurrent levels of the
  Qwen4 and Flash-Next serve workloads (`c4`, and `c8` of
  `serve-q4-mtp-thai` and the `serve-q4-mtp-scripts` pair): the batched
  decode launches (#2018, #2035), whose fused indexer runs on the main
  stream here ([not carried over](#not-carried-over)).
- Serve workloads whose requests carry a long system prompt or tools: a
  first conversation's prefill ends a pass where its system turns end
  (#1672), on both sides.
- `tts-*`: the eager operators' row kernel (#1233), whose PCM must stay
  equal, and the prompt-state caches (#1781), up to 112 MiB more device
  memory on both sides; `asr` and `asr-c8`: the timed result (#1869).
- Every text server: on a host with page cache in CMA pages (as this host's
  KHO scratch), the automatic RAM-cache budget shrinks on both sides
  (#2102), so a candidate compares only against a baseline of the same
  release.

No workload covers text adapters or control vectors yet (adapted against
stock, and adapted against the C++ build with the same files), nor
Qwen-Image's inpainting or Loom packages, whose runtime both sides take
from v0.43.0's embed sources.

### Against Gufo v0.42.0

The sync with Gufo v0.42.0 moves the references of Qwen3.8 27B, Flash-Next,
Qwen4 35B-A3B, Qwen3-TTS and Qwen3-ASR to the C++ build of v0.42.0. Its A/B
runs against that build are still to be made, so this section claims no
speed or memory figure yet; the numbers are to be measured. The workloads
(`tools/bench/ab-upstream.sh`):

- `q27-q4-ar`, whose reference moves with #1912; `q4-ar`, `q4-mtp`,
  `q4-dflash2` (Qwen4's bench with its DFlash2 drafter) and
  `serve-q4-mtp-t08`; `fn-ar`, `fn-mtp`, `fn-dflash2` and
  `serve-fn-mtp-t08`.
- `serve-q4-ar-json` (no drafter: #1855's verification of forced spans),
  `serve-q4-mtp-json`, `serve-fn-mtp-json` and `serve-q27-dflash2-json`
  (#1780): one greedy routing reply under a strict JSON schema whose keys
  and enum strings the grammar forces, thinking off.
- `serve-q4-mtp-thai`, `serve-q4-mtp-scripts` (Thai, Russian and Czech
  paragraphs) and `serve-q4-mtp-scripts-t08` (seeded at temperature 0.8,
  where the draft table shapes the sampled text), at concurrency 1 and 8
  (#1872).
- `serve-q4-ar-mixed` (#1861): bursts of prompts of about 8,200, 1,550, 400
  and 60 tokens sent together, each length's time to the first token.
- `tts-customvoice`, `tts-voicedesign`, `tts-customvoice-c8` (eight
  concurrent streams, each with the lone stream's PCM, #1808) and
  `tts-customvoice-instruct` (the parity case `custom_instruct_streamed`
  against C++ by its PCM, #1783 and its device sampler's draw).
- `asr`, and `asr-c8` (#1812): eight identical transcriptions at once
  through `gufo serve asr`, each equal to the lone one.

### Against Gufo v0.36.0

The sync with Gufo v0.36.0 was checked against the C++ build of v0.36.0
with a reduced set of workloads, not with the full table below, which
follows with the next sync: on 2026-11-27/28 after the state-memory changes
and on 2026-11-30 after the shared state pages, in the balanced power
profile. Every invocation gave the same outputs on both sides, and load time
and peak memory pass their gates (the 27B server loads 25% faster and takes
21% less memory). Flash-Next prefills a 12,288-token prompt in one pass
within 0.3% of C++ (`fn-ar-p12k`, the order of the runs) and serves with MTP
at least as fast: 3 to 9% faster decoding in two series, about 1% sooner to
the first token, even at concurrency 4. DeepSeek V4 Flash prefills 2.4 to
2.9% faster (`ds-ar`) and with DSpark decodes 1.1 to 1.2% and at
concurrency 4 1.5% faster; its time to first token varies between runs on
both sides (−1.1 to +2.7%). Serving the 27B with DFlash2 stays 0.4 to 1.1%
slower to the first token and 0.3 to 0.8% at concurrency 4. The 27B's
functional cache suites show two differences:

- A request admitted while the disk writer evicts checkpoints waits for the
  eviction, which holds the cache lock for about 20 ms per 131 files (the
  manifest and directory syncs and the unlinks), and so spends 11 to 60 ms
  longer in the queue than with Gufo, whose logs show the same eviction
  after the admission. Gufo 0.37.0 and 0.38.0 rework this path.
- When a request's first decode step waits for the rest of another
  session's prefill pass, which ran ahead while the request captured its
  prompt, Rust counts that wait (about 150 ms) in the request's
  `usage.gufo.decode_ms` and `timings.predicted_ms`; Gufo captures on a
  thread of its own and counts most of it as the capture's wait. The
  requests' wall times stay within 1% of Gufo's.

### Results

Measured on 2026-11-04 and 05 on a Radeon 8060S (gfx1151) with 128 GiB and
ROCm 10.1, 4 to 8 rounds per run, with the code of release 0.1.0 before
Gemma 4, Nemotron 3.5 Bolt and OmniVoice were added (they do not touch these
workloads). Each cell
gives, per Rust run, the median ratio Rust/C++ as a change in percent (bold
where that run fails the gate), and in brackets the highest upper bound of
the runs' 95% intervals. These runs were judged with the earlier load gate
(the upper bound within 5%), and Rust served with its default warm backing.

| Workload | Request | Gated stages | Load | Memory | Device memory | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| q27-q4-ar | −0.08 / −0.04 (≤ +0.04) | pp **+0.68** / **+0.56** (≤ +1.19) | +0.58 / +1.30 (≤ +2.23) | +0.19 / +0.11 (≤ +0.81) | −0.37 | FAIL (0 of 2) |
| q27-q4-dflash2 | +0.01 / +0.05 (≤ +0.11) | pp **+1.09** / **+1.20** (≤ +1.38) | +0.92 / +1.71 (≤ +2.85) | −0.18 / −0.30 (≤ +0.39) | −0.34 | FAIL (0 of 2) |
| q27-q8-ar | ±0.00 / ±0.00 (≤ +0.14) | pp −0.97 / −0.51 (≤ −0.18) | +0.57 / +0.55 (≤ +1.40) | +0.08 / +0.17 (≤ +0.56) | −0.22 | PASS (2 of 2) |
| q27-q8-dflash2 | −0.02 / ±0.00 (≤ +0.04) | pp −0.26 / −0.14 (≤ +0.38) | +1.36 / +1.52 (≤ +2.58) | −0.13 / −0.07 (≤ +0.21) | −0.20 | PASS (2 of 2) |
| q27-q4-ar-d32k | −0.05 / ±0.00 (≤ +0.09) | pp −0.06 / ±0.00 (≤ +0.11) | +2.34 / +1.65 (≤ +3.46) | −0.38 / −0.32 (≤ −0.11) | −0.30 | PASS (2 of 2) |
| fn-ar | −0.39 / −0.42 / −0.39 (≤ −0.20) | pp +0.04 / −0.04 / −0.04 (≤ +0.15) | **+9.49** / −0.25 / **+3.10** (≤ +20.66) | −0.36 / −0.29 / −0.38 (≤ −0.27) | −0.52 | FAIL (1 of 3) |
| fn-mtp | −3.62 / −3.62 (≤ −1.06) | pp +0.03 / +0.02 (≤ +0.16) | −3.27 / −3.64 (≤ +4.92) | −0.49 / −0.51 (≤ −0.42) | −0.53 | PASS (2 of 2) |
| fn-ar-d32k | −0.19 / −0.24 (≤ −0.17) | pp −0.03 / +0.06 (≤ +0.15) | **+2.82** / **+0.79** (≤ +22.65) | −0.19 / −0.16 (≤ −0.12) | −0.38 | FAIL (0 of 2) |
| ds-ar | −0.09 / −0.06 (≤ −0.03) | pp −1.26 / −1.68 (≤ −0.26) | **−2.23** / **−1.16** (≤ +18.94) | −0.04 / −0.04 (≤ +0.03) | −0.09 | FAIL (0 of 2) |
| ds-dspark | −1.44 / −1.44 / −1.44 (≤ −1.39) | pp ±0.00 / −0.08 / +0.10 (≤ +0.26) | −3.87 / **−2.45** / −3.99 (≤ +5.18) | −0.04 / −0.05 / −0.04 (≤ −0.02) | −0.08 | PASS (2 of 3) |
| serve-q27-dflash2 | −0.16 / ±0.00 (≤ +0.19) | c1 −0.16 / ±0.00 (≤ +0.19); c4 +0.04 / +0.24 (≤ +0.37); TTFT +0.12 / +0.27 (≤ +0.44); decode −0.25 / −0.02 (≤ +0.12) | −26.18 / −25.57 (≤ −24.29) | −27.91 / −27.91 (≤ −27.56) | −9.37 | PASS (2 of 2) |
| serve-fn-mtp | −0.38 / −0.36 / −0.36 (≤ −0.23) | c1 −0.38 / −0.36 / −0.36 (≤ −0.23); c4 **−0.18** / **+0.45** / **−0.03** (≤ +2.53); TTFT −0.03 / +0.03 / −0.03 (≤ +0.20); decode −0.39 / −0.36 / −0.37 (≤ −0.24) | **−0.39** / **−0.21** / **+3.93** (≤ +13.75) | −1.04 / −1.04 / −1.01 (≤ −0.91) | +0.98 | FAIL (0 of 3) |
| serve-ds-dspark | **−0.91** / −0.75 / −0.80 (≤ +3.15) | c1 **−0.91** / −0.75 / −0.80 (≤ +3.15); c4 **+3.13** / **−0.03** / −1.18 (≤ +7.48); TTFT **−0.77** / −0.45 / −0.45 (≤ +3.34); decode **−0.83** / −0.70 / −0.78 (≤ +3.24) | **+10.79** / **+5.63** / **−0.27** (≤ +17.36) | +0.20 / +0.08 / +0.14 (≤ +0.35) | +0.03 | FAIL (0 of 3) |
| serve-q27-dflash2-t08 | +0.14 / +0.30 (≤ +0.46) | c1 +0.14 / +0.30 (≤ +0.46); c4 **+0.49** / **+0.84** (≤ +1.17); TTFT **+0.44** / **+0.58** (≤ +0.76); decode +0.07 / +0.26 (≤ +0.38) | −27.40 / −27.88 (≤ −26.98) | −27.43 / −27.44 (≤ −27.21) | −9.33 | FAIL (0 of 2) |
| serve-fn-mtp-t08 | −0.70 / −0.73 (≤ −0.53) | c1 −0.70 / −0.73 (≤ −0.53); c4 **+0.22** / **−0.16** (≤ +2.34); TTFT +0.11 / +0.20 (≤ +0.32); decode −0.81 / −0.85 (≤ −0.62) | **+2.37** / **+6.94** (≤ +18.97) | −0.98 / −0.98 (≤ −0.91) | +0.98 | FAIL (0 of 2) |
| serve-ds-dspark-t08 | −1.13 / −1.10 / −1.11 (≤ −0.89) | c1 −1.13 / −1.10 / −1.11 (≤ −0.89); c4 **+1.23** / −1.14 / −1.12 (≤ +3.49); TTFT −0.69 / −0.73 / −0.78 (≤ −0.13); decode −1.31 / −1.26 / −1.29 (≤ −1.16) | **−0.19** / −0.15 / **−0.24** (≤ +14.33) | +0.16 / +0.31 / +0.06 (≤ +0.35) | +0.12 | FAIL (1 of 3) |
| asr | −4.31 / −4.37 / −4.40 (≤ −4.28) | – | **+1.28** / −9.95 / −6.14 (≤ +6.45) | −4.59 / −4.75 / −4.34 (≤ −1.19) | +0.04 | PASS (2 of 3) |
| tts-customvoice | −4.78 / −3.53 / −3.34 (≤ −2.17) | first audio −2.82 / −2.48 / −2.50 (≤ −1.81); streamed −3.60 / −3.50 / −3.52 (≤ −3.40) | **+4.82** / +3.20 / **+3.14** (≤ +8.01) | **−0.09** / **−0.51** / **−0.50** (≤ +1.52) | ±0.00 | FAIL (0 of 3) |
| tts-voicedesign | −3.07 / −2.95 / −4.14 (≤ −2.64) | first audio −2.31 / −2.10 / −2.21 (≤ −1.60); streamed −3.48 / −3.54 / −3.45 (≤ −2.77) | **+15.39** / −1.57 / **+19.97** (≤ +29.14) | **+0.51** / **+0.16** / **+0.34** (≤ +2.54) | ±0.00 | FAIL (0 of 3) |
| image | −0.56 / −0.20 / −0.53 (≤ +0.06) | denoise −0.35 / +0.03 / −0.32 (≤ +0.27); prompt −4.94 / −5.17 / −5.30 (≤ −4.59); VAE −0.92 / −0.86 / −0.94 (≤ −0.34) | −16.32 / **−8.17** / **−0.33** (≤ +10.01) | −0.08 / −0.02 / +0.08 (≤ +0.53) | ±0.00 | FAIL (1 of 3) |
| embedding | −1.63 / −1.26 / −1.58 (≤ −0.31) | single **−1.39** / **−0.22** / **+0.93** (≤ +5.23) | −0.13 / −1.47 / −0.13 (≤ +0.15) | **+0.62** / **+0.20** / **+0.72** (≤ +2.20) | ±0.00 | FAIL (0 of 3) |

The text workloads (`gufo bench`) prefill 512 prompt tokens and generate
128 (64 after 32,768 tokens of context for `d32k`) on Qwen3.8 27B
(UD-Q4_K_XL, UD-Q8_K_XL; autoregressive or with the DFlash2 draft),
Flash-Next (UD-Q4_K_XL; autoregressive or with MTP) and DeepSeek V4 Flash
(IQ2XXS; autoregressive or with DSpark); `pp` is prefill time per token. The serving workloads run the HTTP server at concurrency 1 and 4
(`c1`, `c4`: time per output token); those named `t08` sample at temperature
0.8 with a fixed seed and without top-k. Speech, image and embedding requests
go through their servers: an English recording, the CustomVoice and
VoiceDesign checkpoints, eight steps at 1024×1024, and EmbeddingGemma 2 with
a batch of 32 inputs of about 512 tokens (the request) and one short input
(`single`).

Every invocation of every workload gave the same outputs on both sides.
Image and video embeddings, which these workloads do not cover, take one of
two values per server process at some budgets on both sides: the BLAS plan of
a shape is chosen by timing at its first call, so C++ differs from C++ as
often as from Rust (up to 3e-4 per element, a cosine of at least 0.999997).

Seven workloads pass. Rust needs less memory in every run of 14 of 21
workloads, 28% less when serving the 27B with DFlash2 (see
[DFlash2 prompt features](#implemented-differently)). Most failures have
causes that are not Rust's. Of the alternating rounds cited here, q27-q4-ar,
the first 27B prefill number and the first sampled 27B numbers ran with that
build; the others ran with earlier builds that differ only in the host
sampler and in the waits after host copies, which measure the same:

- **Gufo's speech loaders.** Since v0.27.0, the TTS and ASR loads drop
  the checkpoint's pages after the upload
  ([#845](https://github.com/gufo-org/gufo/pull/845)), so every load reads
  the files again and its peak memory varies with what the kernel has
  reclaimed. The C++ builds of v0.23.0 and v0.27.0 measured in alternating
  rounds load the CustomVoice checkpoint in 615 and 1,644 ms, with a peak of
  6.47–6.49 and 6.48–6.75 GiB. In alternating rounds against v0.28.1, the peak
  spreads over 6.35–6.96 GiB on C++ and 6.49–6.81 GiB on Rust, so the median
  ratios of +1.0 and +1.9% have intervals that reach below 1; per process,
  Rust holds about 19 MiB (+0.3%) more. The load takes +3.3% on CustomVoice,
  one step of the harness's 50 ms poll, and +1.3% (≤ +3.2) on VoiceDesign.
- **Machine state.** Decoding the large models alternates between fast and
  slow rounds on both sides, and slow rounds follow slow loads: with
  80 to 100 GiB of weights on a 128 GiB machine, the kernel reclaims and swaps
  while a round runs. The Flash-Next and DeepSeek workloads fail only through
  this spread: load intervals reach +23%, `c4` intervals +7.5%, and in one
  serve-ds-dspark run the request and decode intervals +3.2%. Their request and
  decode medians lie below C++'s in every run.
- **Run order.** The APU runs at its power limit, so a hotter GPU clocks
  lower and a run that follows other runs is slower; the Rust runs of a
  workload follow its C++ runs. Measured in alternating rounds (ABBA, 8
  rounds per side), q27-q4-ar's prefill is +0.04% (≤ +0.56).
- **Load time.** Loads of the large models take 20 to 25 s on both sides,
  from round to round. The image workload's load median lies below C++'s in
  every run, its interval reaches +10%.

Rust is slower than C++ here, and the causes are open:

- **27B DFlash2 prefill:** +0.47% (≤ +0.56) in alternating rounds, +0.38 and
  +0.63% in two earlier series (+0.62% at v0.27.0). Over 21 repetitions per
  run the hot gap is +0.19% (419.24 against 420.02 tokens per second), and from
  a GPU cooled to 45 °C before each run, in swapped order, Rust leads by 0.15%
  (468.42 against 467.71). Prefill moves far more with temperature than
  between the binaries: 468 tokens per second at 45 to 57 °C, 420 at 80 °C.
  Ruled out: bench arguments, the waits after host copies (a build without
  them measures the same), CPU time per prefill, clocks and power. AB and BA
  rounds show the same gap, so it is not the later slot running hotter.
  Generation is 0.16% ahead in the same rounds.
- **27B DFlash2 serving, the first token:** about 4 ms. +0.32% (≤ +0.59;
  1,331.6 against 1,327.2 ms) sampled in alternating rounds, +0.40% greedy, and
  +0.32% from a cooled GPU. Greedy `c1` and `c4` take +0.2% hot and +0.07 to
  +0.09% cooled. Sampled, decoding is equal (+0.05%) and `c4` takes +0.28%
  (≤ +0.70), +0.51% (≤ +0.89) in the series before.
- **Embedding, one request:** +0.60% over 200 requests per server (5.871
  against 5.836 ms, 35 µs), and +1.63% (≤ +2.78) for three requests right
  after a batch, over 24 rounds, where latency varies by about 15% from
  request to request. The batch request is 0.82% faster and memory is +0.29%
  (≤ +1.45) in the same rounds.
- **Flash-Next serving, a repeated prompt** (against v0.27.0, below): +1.4
  to +1.7 ms to the first token, +0.5 to +1.4% to the tenth. Here the cause
  is known. The restore copies the snapshot's frozen state (about 118 MB) from
  pageable host memory (the continuation cache rusty-gufo had before it took
  Gufo's component cache), which
  takes 3.5 to 4.6 ms; C++ copies it from the pinned host memory it commits at
  load, in 2.2 to 2.8 ms. Matching that needs pinned memory held for the
  cache, and Rust reserves no host memory up front. Pinning a buffer for each
  capture instead costs 35 to 55 ms to the first token, and batching the
  restore's copies gains nothing, as the transfer from pageable memory
  dominates.

Sampling without top-k is new in this comparison: per verified token the host
normalises a target distribution over the whole vocabulary, and per rejected
draft it draws from the residual. Flash-Next with MTP took 20.34 ms per token
against C++'s 19.56 (+4%), with identical outputs, while top-k 40 was equal
(20.79 ms on both). `src/core/src/sampling.rs` now divides in pairs, hashes a
token ID with one multiplication and filters non-candidates before the lookup.
Against the same C++ source in a microbenchmark, the distribution takes 1.37
against 1.47 ms and the residual draw 0.77 against 0.75 ms, and
`serve-fn-mtp-t08` decodes 0.8% and `serve-ds-dspark-t08` 1.3% faster than
C++.

Against v0.27.0 on 2026-11-01, Flash-Next serving with MTP was measured from a
GPU cooled to 45 °C, alternating and in swapped order, with the snapshot
handling of the continuation cache rusty-gufo had then: time to the
first and the tenth streamed token at concurrency 1, four servers per side. A
new 443-token prompt takes 440.7 to 440.9 and 571.6 to 572.4 ms against C++'s
441.0 to 442.8 and 572.8 to 575.0 ms (one server per side, whose first requests
ran in the slow machine state, left out). The second turn of a conversation
(568 tokens cached, 29 prefilled) takes 132.6 to 133.1 and 326.3 to 330.9 ms
against 134.7 to 137.0 and 329.8 to 332.2 ms, the third 136.6 to 139.0 and
269.3 to 271.0 ms against 138.5 to 142.1 and 272.1 to 275.9 ms. An exactly
repeated prompt restores its snapshot from host memory and takes 6.7 to 6.9 and
132.7 to 133.5 ms against 5.2 to 5.3 and 131.6 to 132.0 ms.

### The C++ reference

Build the reference from Gufo's release tag in a directory of its own,
against the same ROCm prefix as `target/release/gufo`. With a
distribution ROCm and a newer GCC installed beside it, the release preset
alone yields a mixed binary, so the HIP compilations get the prefix's
include directory (`/usr/include/hip` shadows it otherwise) and the GCC
whose `libstdc++` headers the C++ files use, and the binary's RUNPATH is
set to the prefix:

```sh
R=/opt/rocm/core-10.1 G=/usr/lib/gcc/x86_64-linux-gnu/15
git clone --branch v0.28.1 --depth 1 https://github.com/gufo-org/gufo.git \
  target/upstream-v0.28.1/src
cd target/upstream-v0.28.1/src
cmake --preset release -DCMAKE_PREFIX_PATH=$R \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$R -isystem $R/include --gcc-install-dir=$G"
cmake --build --preset release
cp build/release/gufo ../gufo-cpp
patchelf --set-rpath $R/lib:$G ../gufo-cpp
ldd ../gufo-cpp | grep -E 'amdhip64|hipblas|rocblas'   # every one from $R
```

`tools/bench/kernel-isa.py ../gufo-cpp target/release/gufo` compares the
device code of the two builds function by function: with the same ROCm,
every function both have must have the same instructions. Each side also
holds a few template variants the other does not instantiate (the C++
launchers instantiate some no path launches).

`ab.py` refuses to compare binaries that resolve different `libamdhip64`
libraries and records both binaries' hashes, the runtime, the GPU DPM level
and the CPU governor. `gufo diagnose` prints the toolchain the build pinned,
not the runtime it loads; check that with `ldd`.

## Open work

- **Conversation cache:** in alternating runs of the `cache`, `cache-growth`
  and `cache-concurrency` suites against Gufo 0.34.0 on the Qwen3.8 27B with
  two sessions, outputs equal and the cache decides the same, but Rust's
  captures take 25–31 % longer (about 11.7 ms against 8.6 ms), its RAM
  restores 7–10 % longer (61 % under concurrency, 11.4 ms against 7.0 ms) and
  the first token of a restoring request comes 1.2 % later. Gemma 4's
  per-session copy fences and
  the Flash-Next adapter's transfer-lifetime fault cases and
  `CheckLearnedDraftPolicy` are not ported.
- **27B DFlash2, short replies:** two requests that arrive together and end
  within a speculative cycle or two run one after the other
  (`serial-fallback`), where C++ verifies them in one batch, with the same
  texts and about the same total time. The width check of the `batch` suite
  therefore fails on the 27B with DFlash2; earlier builds of this code did the
  same.
- **Flash-Next in-pass checkpoints (Gufo #1829):** a checkpoint a multiple
  of four rows into a pass that starts off the four-token grid (after a
  4,095-token warm prefix) keeps the pass's one attention launch, and the
  logits after it differ from those of passes split there. Gufo v0.42.0 does
  the same, and its own snapshot test fails on that shape as ours does
  ([checks](models/qwen3.8-flash-next/CHECKS.md)). Only the session API
  reaches it: the server's prompt checkpoints lie on the grid or at the
  prompt's end. Outputs equal C++; the fix follows Gufo's.
- **Gufo 0.43.0 and 0.44.0 on the device:** adapted and steered outputs
  against the C++ build with the same files, with `steering_batches.py`, on
  the 27B, Inkling 2 Mini and Flash-Next, a first adapted run on a dense
  Qwen3.5 model and `gufo prompt
  --lora` end to end on the other models (Inkling 2 Mini's prints the C++
  build's output); the
  functional cache, tools and streaming suites (#1672, #1974, #2023, #2025,
  #2238, `--cache-disk-max-age`) with a `pi_agent.py` replay; a load in a
  memory-limited container (#2066).
- **A/B workloads of Gufo 0.43.0 and 0.44.0:** `tools/bench/ab-upstream.sh`
  has none yet for text adapters and control vectors (adapted against
  stock, and against the C++ build with the same files), Qwen-Image's
  inpainting or Loom packages on a runtime from v0.44.0's embed sources
  ([against v0.44.0](#against-gufo-v0440),
  [against v0.43.0](#against-gufo-v0430)).
- **Disk tier beside a lone request:** with `--cache-disk`, a lone request's
  decode takes 0.8 % longer than Gufo's (`serve-q4-ar-prefix-disk`), though
  both sides write the same checkpoints. rusty-gufo starts the writer's
  helper thread for each payload, Gufo one for a publication; whether that
  costs the time is not measured.
- **qwen4exp batches:** the fused indexer on the side stream (Gufo #2088)
  waits for buffers of its own ([not carried over](#not-carried-over)), and
  no model test runs Q8_0 experts, so the batches' Q8_0 expert pairs
  (#2035) rest on Gufo's claim and their launch extents.
- **Performance gaps:** the open causes under [results](#results); also the
  17 MiB of additional anonymous memory in the speech servers.
- **Small dense Qwen:** decode stays 0.2 to 0.4% behind C++ below the 9B
  ([27B experiments](models/qwen3.8-27b/EXPERIMENTS.md), Q8); Flash-Next's
  bit-exact follow-ups F10 and F11 are in its
  [experiments](models/qwen3.8-flash-next/EXPERIMENTS.md).
- **References:** the 27B BF16 comparison as a Rust test (Gufo's
  `qwen27b_target_test`), Flash-Next's independent MTP audit and deep
  execution check (`--mtp-audit`, `--execution-only`), Flash-Next's F32
  reference fixtures with their GPU probe and scorer (Gufo #758), Flash-Next's
  operator chains `hc_route_ops_test` and `routed_wmma_ops_test` and the
  m=17 split of `blaslt_ops_test` (the C++ session fixtures cover these routes
  end to end), the two disabled DeepSeek baseline checks and the `reference`
  suite of `tools/ds4/check.py`.
- **Freeing shared tensors:** the last drop of an immutable tensor waits for
  the whole device (not during a graph capture). Swapping models at run time
  would need it to wait for the tensor's actual users instead.
- **Dependencies:** `tools/ci/check-dependencies.py` checks the crate
  inventory against [third-party notices](../../THIRD_PARTY_NOTICES.md) and
  hosted CI the policy of [`deny.toml`](../../deny.toml); generated crate
  licences (`cargo-about`) are open.
- **Responses reasoning:** `--responses-reasoning-target` picks one target.
  Several at once, none (which needs `encrypted_content` for tool loops) and
  generated summaries for `reasoning.summary` are ideas.
- **MiniMax H3:** the A/B against the C++ build, the 37,716-row block
  fixtures, a functional suite for `serve video` and the other gaps in its
  [checks](models/minimax-h3/CHECKS.md#open).
- **Images on Qwen3.5 0.8B and 2B:** their `mmproj` carries another vision
  tower (12 layers of width 768), which Gufo does not take either.
