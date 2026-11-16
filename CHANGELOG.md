# Changelog

Notable user-facing changes are recorded here. Versions follow
[Semantic Versioning](https://semver.org/).

## Unreleased

* Nemotron 3.5 ASR Streaming 0.6B (NVIDIA) speech recognition in 40
  languages through `gufo serve asr`, from the Nemotron ASR extension for
  Gufo: language detection or a requested language, WAV uploads of any
  sample rate up to four hours long, text streamed pass by pass, live
  transcription on the realtime WebSocket (text every 0.56 s while audio
  arrives) and `gufo transcribe`, `--live` included.
* The realtime transcription WebSocket finds turns itself with
  `turn_detection: {"type": "server_vad"}`, as in Gufo 0.34.0.
* VoxCPM2 (OpenBMB) text-to-speech in 30 languages through `gufo serve
  tts`, from the VoxCPM extension for Gufo: an automatic voice, voice design
  and style from `instructions`, and cloning with or without a transcript;
  from the Hugging Face directory or one of audio.cpp's GGUFs (BF16, Q8_0
  kept 8-bit on the GPU), 48 kHz output streamed patch by patch.
* Constrained tools and structured output follow Gufo 0.34.0 and llama.cpp:
  general type unions, annotation keywords such as `$schema` (also in strict
  schemas), arrays without `items`, closed nested tool objects in schema or
  llama.cpp order, and numbers of at most 16 digits per part. A reasoning
  budget ends when the grammar leaves reasoning. Tool-call numbers keep the
  model's spelling, in replies and in replayed history.
* Serving: `/tokenize` and `/detokenize` (llama-server's, `with_pieces`
  included), `completion_tokens_details.reasoning_tokens`, `GET /` as health,
  `--served-model-name` aliases in every modality, unknown request fields
  ignored on the embeddings, audio, image and video routes, and with
  `--api-key` the health routes public and `X-Api-Key` accepted, as in
  llama-server.
* Qwen-Image-2.1 LoRA adapters, as in Gufo 0.34.0: `serve image --lora
  NAME=PATH` and `--lora-default NAME:SCALE`, a `loras` list per request
  (PEFT, DiffSynth, ComfyUI, Diffusers and kohya layouts, `.diff` deltas,
  DoRA) and `GET /sdapi/v1/loras`, and the eight-step Qwen-Image-2.1-Turbo
  checkpoint; an omitted `steps` takes the checkpoint's default.
* Beside decoding requests, Qwen3.8 27B and dense Qwen3.5 prompts keep
  their full prefill pass and split it by layers, with a decode round for
  the other requests between layer groups, as in Gufo 0.34.0; `usage.gufo`
  reports `max_prefill_layer_groups` and `prefill_yield_rounds`, and
  `--prefill-chunk` no longer applies to these models (a warning says so).
  Under an arbiter grant they pause between layer groups instead of
  prefilling bounded chunks, so TTS pressure no longer changes their output.
* **Breaking:** request heads are parsed per RFC 9112 (httparse): double
  spaces in the request line or control bytes in fields get 400, more than 100
  header fields 431. `--draft-tokens`, `--min-draft-tokens` and
  `--draft-policy` are deprecated and ignored with a warning: each model sets
  its draft settings, as in Gufo.
* The dense Qwen3.5 models prefill their attention on the matrix cores (the
  Qwen3.8 27B's WMMA kernel): long prompts many times faster; logits no
  longer bit-identical to Gufo's, the same tokens on the checked prompts but
  for one near tie.
* **Breaking:** every text model continues conversations through Gufo
  0.34.0's component cache: checkpoints share the rows they have in common,
  `usage.gufo.component_cache` reports each request's reuse and captures,
  and the cache logs `schema=component-cache-v1` lines. The disk directory
  takes Gufo 0.34.0's format, which Gufo servers of the same model read too,
  and belongs to one server at a time; checkpoint files of 0.1.0 (`*.kvc`)
  are neither read nor removed. Nemotron 3.5 Bolt gains a disk tier.
  `--cache-disk-staging-bytes` is ignored with a warning, and `usage.gufo`
  drops `cache_shared_prefix_snapshots`, `cache_shared_prefix_bytes` and
  `cache_shared_prefix_ms`.

## 0.1.0 (2026-11-12)

The first release: an AI engine in Rust for AMD Strix Halo (`gfx1151`) on a
common base with [Gufo](https://github.com/gufo-org/gufo). Its host code is new;
its GPU kernels are those of Gufo v0.28.1 and of the C++ extensions for Gufo,
and every model's outputs equal those of the C++ build it comes from, bit for
bit on that build's deterministic paths
([relation to Gufo](docs/development/PARITY.md)).

### Features

* Engines, server, scheduler, CLI and the HIP runtime layer written in Rust,
  built as one Cargo workspace into one `gufo` binary.
* Text models: Qwen3.8 27B (Q4/Q8, images, autoregressive, DFlash2), the dense
  Qwen3.5 0.8B to 9B (text), Qwen3.8 Flash-Next (Q4, images, autoregressive,
  MTP) and DeepSeek V4 Flash (autoregressive, DSpark).
* Gemma 4 (26B-A4B, 31B, 31B QAT) with MTP drafting, prompt lookup, image
  input and native tool calls, from Francesco Moca's Gemma 4 extension for
  Gufo ([Gemma 4](docs/models/gemma-4/README.md)); only 26B-A4B is checked.
* Qwen3.6 35B-A3B with MTP and DFlash2 drafting, batched decoding and image
  input, from the Qwen3.6 35B-A3B extension for Gufo, generated from Strycast
  ([Qwen3.6 35B-A3B](docs/models/qwen3.6-35b-a3b/README.md)).
* Nemotron 3.5 Bolt 74B-A9B with LiLiCorr drafting (adaptive draft lengths,
  concurrent requests drafting in turn), batched decoding and image input,
  from the Nemotron extension for Gufo
  ([Nemotron 3.5 Bolt](docs/models/nemotron-3.5-bolt/README.md)).
* Speech, embedding and image models: Qwen3-ASR 1.7B, Qwen3-TTS 1.7B,
  OmniVoice with an automatic voice, voice design and voice cloning in 646
  languages (from the OmniVoice extension for Gufo), EmbeddingGemma 2 (text,
  image, video and audio embeddings) and Qwen-Image-2.1.
* OpenAI-compatible HTTP APIs (Chat Completions, Completions, Responses,
  Embeddings, audio speech and transcriptions, images), the Anthropic
  Messages API, sentence-wise speech streaming and realtime transcription over
  WebSocket, and the llama.cpp server's extensions ([server](docs/SERVER.md)).
* `gufo arbiter`: servers share one GPU so that streamed speech stays in real
  time while a language model generates ([sharing the GPU](docs/ARBITER.md)).
* Video inputs decoded by FFmpeg, whose libraries load on the first video
  request.

### Not included

* From Gufo v0.28.1: MiniMax H3 video generation, Windows support, the
  `serve llm --trace` content log, the CPU fallback of `prompt` and `chat`,
  and `bench --enable-yarn`
  ([differences from Gufo](docs/development/PARITY.md#differences-from-gufo)).
