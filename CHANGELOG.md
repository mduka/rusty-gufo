# Changelog

Notable user-facing changes are recorded here. Versions follow
[Semantic Versioning](https://semver.org/).

## Unreleased

* Speaker labels for transcripts: `gufo serve asr --diarization-model DIR`
  loads Nemotron 3 Diarization beside Nemotron 3.5 ASR, and
  `response_format=diarized_json` then returns the segments of up to eight
  speakers, `A`, `B` and so on, buffered or streamed; `gufo transcribe
  --diarization-model DIR` prints a line per turn and reports the labels
  with `--format json` (`gufo model install nemotron-3-diarization`).
  Realtime transcription sessions send
  `conversation.item.input_audio_transcription.segment` events with one label
  per speaker for the whole connection, live sessions while audio still
  arrives, and `gufo transcribe --live` prints its text the same way. Words
  said at the same time stay with one speaker
  ([Nemotron 3 Diarization](docs/models/nemotron-3-diarization/README.md)).
* Known voices: `POST /v1/audio/known_speakers` learns them from recordings,
  and transcripts (`known_speakers=ID` or OpenAI's `known_speaker_names[]`
  and `known_speaker_references[]` with `diarized_json`) and realtime
  sessions (`&known_speakers=ID`) then use their names instead of `A` and
  `B`. `POST /v1/audio/diarizations` answers who talks when in an audio file,
  without a transcription. The event `speakers.clear` makes a running
  realtime session forget everyone else it has heard, or go on with other
  known voices, without a new connection
  ([known speakers](docs/SERVER.md#known-speakers)).
* `gufo serve asr --speaker-model DIR` loads ReDimNet2+ or TitaNet Large
  beside the diarization model and tells known voices from strangers by their
  sound, whom the diarization model alone often gives a known name (`gufo
  model install redimnet2-plus` or `titanet-large`,
  [ReDimNet2+](docs/models/redimnet2-plus/README.md),
  [TitaNet Large](docs/models/titanet-large/README.md)).
  `POST /v1/audio/embeddings` returns the prints of voices, 192 numbers each,
  to clients that compare them themselves
  ([voice prints](docs/SERVER.md#voice-prints)).
* Nemotron 3.5 ASR computes its log-mel features in less than half the time,
  and the matrix products of live transcription wait less for memory; the
  texts are the same ([times](docs/PERFORMANCE.md#nemotron-35-asr)).
* A client's WebSocket ping keeps its connection open: realtime and speech
  sessions on which nobody spoke for two minutes were closed with 1001 even
  when the client pinged ([realtime sessions](docs/SERVER.md#other-model-services)).
* The delay of Nemotron 3.5 ASR's live transcription can be chosen, 0.08 to
  1.12 s, the longer the more accurate: `--live-delay LEVEL` of `gufo serve
  asr` and `gufo transcribe --live`, and OpenAI's `delay` of a realtime
  session. The default stays 0.56 s
  ([levels](docs/models/nemotron-3.5-asr/README.md#delay-of-live-transcription)).
* Nemotron 3.5 ASR reports when each word and each sentence is said:
  `verbose_json` has `segments` and `words` with `native` times, where it
  had `segments: []` and no `words`, and so has `gufo transcribe --format
  json`.
* NemoChonk Nano 95B-A7B, also called Mistral 5, as in Gufo 0.44.0 (#2176):
  Unsloth's two-shard UD-Q4_K_XL GGUF in `prompt`, `chat`, `bench` and
  `serve llm` (`gufo model install nemochonk-nano-95b-a7b-q4`), with a
  native context of 1,048,576 tokens; speculative decoding from its MTP
  layer and from repeated passages with `--speculative mtp --mtp-model`,
  and images in user messages and tool results with `--mmproj` (#2242).
  `serve` samples at the model card's temperature 1 and min-p 0.005.
  Tokens, drafts, encoder rows and answers equal the C++ build's
  ([NemoChonk Nano](docs/models/nemochonk-nano/README.md)).
* Qwen4 35B-A3B and Qwen3.8 Flash-Next verify long copies in wide passes, as
  in Gufo (#1459, #2140): a request decoding alone, greedy or sampled without
  a seed, with MTP or DFlash2, checks up to 64 tokens copied from its context
  in one pass instead of eight, once two whole copies in a row held, and a
  rejected copy returns it to eight. Greedy tokens do not change; the steps
  and drafts of such requests do. The first wide pass allocates its rollback
  state, which the load counts, and with sessions that leave less memory the
  load narrows the pass instead of refusing them.
* The log line of a request answered with a 4xx or 5xx status names its
  `error_code=`, as in Gufo; it was missing on every route whose answer is
  sent whole.
* After a HIP fault that leaves a stream refusing all further work on a device
  that still answers the health probe, `gufo serve llm` reports the device as
  lost (503 `device_lost` on requests, `/health` and `/ready`) and exits with
  status 75 for its supervisor. Until now `/health` stayed 200 while every
  request failed for good.
* After a lost device `gufo serve` waits 250 ms before it shuts down, so the
  requests that failed with it receive their 503 or terminal error event. The
  shutdown could close their connections first.
* MiniMax H3's prompt encoder gives the same bits every time: its attention
  kernel lacked a barrier, so one head of one row could be wrong (9 of 550
  encodings of a 57-token prompt). Six more kernels of MiniMax H3, Qwen3-TTS
  and the Qwen models had the same gap, with no wrong result seen.
* `event=persistence_incomplete`, logged when a queued write of the disk
  cache does not complete, always names its `reason` (`superseded`,
  `retired`, `dependency_lost`, `stopped` or `failed` with the `error`)
  instead of `retired` alone ([KV cache](docs/KV-CACHE.md)).
* Sampling takes less host time per token under `min_p` without top-k and
  top-p, with penalties, and in requests with `logprobs`; tokens and log
  probabilities do not change.
* **Breaking:** Qwen4 35B-A3B and Qwen3.8 Flash-Next pool the indexer blocks
  each pass completes, also before the indexer's token budget, as in Gufo
  0.44.0 (#2151), so a cache checkpoint keeps at most the three raw indexer
  rows of an unfinished block instead of up to 2,048: a Flash-Next
  checkpoint holds 119,050,400 bytes of private state instead of
  131,614,880 (119,420,576 instead of 133,032,096 with MTP), Qwen4's shrink
  alike, and the cache keeps more of them in the same budget. Their snapshot
  payload becomes version 21 (`payload_layout=qfn-rocm-session-snapshot-v21`
  in the disk cache's compatibility identity), so disk checkpoints stored by
  earlier versions for these models no longer restore and are computed
  again. Outputs do not change.
* Qwen4 35B-A3B and Qwen3.8 Flash-Next run their shared engine's kernels of
  Gufo 0.44.0 (#2227, #2237, #2251) with the same outputs: the ordered sums
  of #2237 compile to the same arithmetic with ROCm 10.1. From 16,384
  indexer blocks of context (64K tokens), prompt passes wider than eight
  rows select their attention blocks without a score matrix, with the same
  masks, which Gufo measured up to 32% faster at 1M tokens (#2250); an
  executor whose context reaches that depth holds 34.6 MB of GPU scratch
  for it. Greedy speculative requests also copy from the prompt's numbered
  lines (`cat -n`, `00001|` and `1→` tool output) without their line
  numbers, so an answer that rewrites such a file copies across its lines,
  and sampled verification with `top_k` 0 finds the proposal's support by
  binary search, faster with the same draws (#2140). Identical greedy
  DFlash2 requests decoding in one batch keep one draft width and stay in
  lockstep (#2229). Tokens do not change; the drafts, steps and acceptance
  of greedy speculative requests that copy numbered lines do.
* Text adapters on Qwen4 35B-A3B and Qwen3.8 Flash-Next may target a
  separate `output.weight`, as in Gufo 0.44.0 (#2213): the dense pair adds
  its update to the target's FP32 logits before sampling or a checkpoint,
  while the MTP and DFlash2 drafters' heads stay stock. Such files were
  refused whole before; a file that targets a tied head (no `output.weight`,
  the embedding reused) still is (`output.weight has no declared site`).
  `serve llm` logs each registered adapter once every initial scale is
  accepted (#2182): `[lora] event=adapter_registered` with its `id`,
  `path`, `kind` (`lora`, or `steering` with `steering=ablation` or
  `addition`), `fingerprint`, `ranks`, `alpha`, `scale` and `task`.
* Transcriptions follow Gufo 0.44.0 (#2123, #2124, #2147). `verbose_json`
  takes `timestamp_granularities[]` (`word`, `segment`, or both by
  repeating the field) and returns only the selected rows, where every value
  was refused with 400 `unsupported_option`; other formats refuse the field
  with 400 `unsupported_option` (`timestamp_granularities[] requires
  verbose_json`), and an unknown value answers 400
  `invalid_timestamp_granularity`. `response_format=diarized_json` returns
  speaker-labelled `transcript.text.segment` rows with `speaker_count` and
  `diarization_status`, buffered, or streamed after the text deltas;
  neither Qwen3-ASR nor Nemotron 3.5 ASR labels speakers itself, so without
  a diarization model their transcripts report `segments: []` and
  `diarization_status: unavailable`.
  A prompt, language or other field the model rejects answers 400
  `invalid_transcription_request`, also as a stream's error event, and
  counts as `invalid` in `gufo_asr_requests_total`. Messages change:
  `response_format must be json, text, verbose_json, or diarized_json`,
  `streaming transcription requires json or diarized_json`, `transcription
  supports temperature 0 only` (was `native Qwen3-ASR supports temperature
  0 only`), and a model directory no speech recognition model claims is
  refused at startup with `no ASR provider recognized the model for <id>`
  (was `Qwen3-ASR service requires the supported 1.7B model`). The server
  guide gives the hour of audio the 128 MiB request body limit holds.
  Transcripts do not change.
* Serving follows Gufo 0.44.0: `/slots` reports the running request's
  `draft_rounds`, `draft_proposed` and `draft_accepted`, updated after each
  decode step, and `/metrics` counts each session's proposed and accepted
  draft tokens (`gufo_slot_draft_tokens_total`,
  `gufo_slot_draft_accepted_tokens_total`, #2203) and the rows of each
  runner decode call (the `gufo_decode_submission_rows` histogram, #2129).
  The aggregate draft and prompt-lookup counters
  (`llamacpp:spec_decode_num_drafts_total`, the two `spec_decode` token
  counters and `gufo_spec_lookup_*`) advance after each decode step instead
  of when the request ends, so a failed or cancelled request keeps the
  steps it ran; llama-server adds them at the end, and the totals agree
  once requests have finished (#2203). A prompt target that a concurrent
  request shares is kept as a learned branch point, so the disk step writes
  it and a later branch restores it after a restart (#2238). Under a cgroup
  limit with the host's `/proc/meminfo` (a systemd scope, a Kubernetes
  pod), free GTT no longer bounds the host caches when the GPU heap does
  not cover host memory, where they are pinned host memory GTT does not
  count (#2165).
* Command lines follow Gufo 0.44.0: `gufo bench --concurrency` above 1 is
  refused before loading with exit status 2 and one message for every model
  but DeepSeek V4 Flash (`Error: <provider> bench supports --concurrency 1
  only; use the serving benchmark for concurrent requests`), also for Loom
  packages, Inkling 2 Mini and adapted runs, which ignored it, in place of
  the models' own refusals with exit status 1 (#2224). `prompt` and `chat`
  on a Loom package, Inkling 2 Mini or an adapted run take
  `--reasoning-effort` and `--preserve-thinking` as the other models do, and
  `--reasoning-effort` accepts `xhigh` and `max` (#2190); `--speculative
  off` or `none` turns off a Loom package's own drafter in `prompt`, `chat`
  and `bench`, where it kept drafting (#2191); and a Loom package's
  benchmark builds a long prompt with a few dozen token counts instead of
  one per phrase (#2195). `gufo diagnose` names a gfx1151 GPU Strix Halo or
  Gorgon Halo by the CPU model, else by the GPU's name (#2226); `gufo eval`
  also finds its questions in `share/gufo/eval` two levels above the
  executable, also when an ELF loader starts it (#2215); and the device
  probe copies one device word into another instead of a memset, which HIP
  stages through a CPU mapping that a GPU reset breaks (#2131).
* A Qwen3.8 GGUF carrying Qwen's official template of 2026-11-07
  (Qwen3.8-27B at `37561816`, Flash-Next at `812d96e1`), which only adds
  `{% generation %}` markers, loads with the compiled Qwen3.8 formatter, as
  in Gufo 0.44.0 (#2183). A registered tool dialect whose tagged values
  carry no type has them typed by the tool's schema, as llama.cpp's
  MiniMax-M3 parser does (#2185); no model here uses it yet, so no tool
  call changes.
* Sampling a whole-row distribution (temperature and min-p only, as sampled
  verification takes it) finds its maximum in eight chains and skips zero
  weights, in 13% of the time under min-p over a 262,144-token vocabulary
  and 72% without, with the same draws, as in Gufo 0.44.0 (#2176).
* The functional suites take Gufo 0.44.0's `logprobs.py` and
  `prefill_scheduling.py` for models that reason with thinking off
  (#2176) and its DeepSeek V4.1 Flash hunks of `messages_count_tokens.py`,
  `openai_sdk.py` and `reasoning_budget.py`, which no preset here takes yet
  (#2228).
* Qwen4 35B-A3B, Qwen3.8 Flash-Next and Loom packages follow Gufo 0.44.0's
  C++ build where it changed them, and the speech recognition servers its
  transcription API ([relation to Gufo](docs/development/PARITY.md)). Not
  ported: Gufo 0.44.0's changes to DeepSeek V4.1 Flash, TP=2 and the
  extension system, its benchmark tooling (gufo-benchmarks/2,
  `bench-model.py`), the end of reasoning at a runner's compact tool-call
  header (#2184, MiMo's) and the `xml_item` values of #2185, which build on
  the keyed tag closers left out with 0.43.0, nor #2226's names of gfx1150
  devices.
* **Breaking:** text LoRA adapters and control vectors, as in Gufo 0.43.0
  (#1535 to #1538, #1681, #1945, #1957, #1958, #1960, #1962, #1964, #1968,
  #1978, #2036 to #2040, #2070), on Qwen3.8 27B and the dense Qwen3.5
  models, Inkling 2 Mini, Qwen3.8 Flash-Next and Qwen4 35B-A3B: `--lora PATH`
  and `--lora-scaled PATH:SCALE` register GGUF LoRA adapters of rank 1 to
  512, `--steering-ablation PATH:SCALE` and `--steering-addition PATH:SCALE`
  llama.cpp control vectors, on `serve llm`, `prompt`, `chat` and `bench`,
  and `--lora-init-without-apply` registers them at scale zero. A request's
  `lora` list selects adapters by ID and scale on chat completions,
  responses, `/v1/completions` and `/completion` instead of being ignored
  (token counts and `/apply-template` validate it); `GET /lora-adapters`
  lists the files and `POST` replaces their default scales; an invalid list
  answers 400 `invalid_lora`. Each model takes the tensors its page names
  ([server guide](docs/SERVER.md#text-adapters)). Each selection caches its
  prompts apart from stock and from other selections, and requests of
  different selections never share a pass. Adapted requests run eagerly,
  while a selection of control vectors alone keeps the captured decode
  graphs with its terms fused; MTP and DFlash2 drafters keep their weights
  and the adapted target verifies their drafts. Stock requests keep their
  kernels, graphs and outputs, and a server without adapters reserves
  nothing for them; the first adapter adds a 128 KiB rank scratch per
  model. Other models refuse an adapter file before they load (`PATH:
  runner does not support text LoRA`, or `steering vectors`, exit status
  1). With adapters, `prompt`, `chat` and `bench` run the server's backend
  in-process with one session, and `prompt` and `chat` fill the options
  left unset from the sampling the model recommends for these commands, as
  without adapters (none on Inkling 2 Mini, which stays greedy unless
  `--temperature` is given).
* The load line of a 27B or dense Qwen3.5 server decoding with DFlash2
  names its draft policy (`draft_policy=adaptive`) between `draft_limit`
  and `disk_cache`, as Gufo's does from its provider's speculative defaults.
* **Breaking:** transcriptions carry Gufo 0.43.0's timed result (#1869):
  `verbose_json`, the streamed `transcript.text.done` event and `gufo
  transcribe --format json`, whose schema is now `gufo.transcription.v1`
  (was `gufo.qwen3-asr.transcription.v1`) with the model's `backend` and
  without `generated_ids` (the count stays in `generated_tokens`), report
  `duration`, and timed `segments` and `words` with optional speakers, their
  timestamp sources, alignment status and the model's inference provenance
  where a model provides them; Qwen3-ASR and Nemotron 3.5 ASR give no times
  (`segments: []`). Responses name the backend in `X-Gufo-ASR-Backend`. A
  request without `max_tokens`, and `gufo transcribe` without
  `--max-tokens`, takes the model's default budget (256 for Qwen3-ASR), and
  a stream whose final text revises its streamed prefix ends with a
  `transcription_failed` error event. Uploads and committed realtime
  buffers reach the model at its input sample rate (#1870), and an upload
  that cannot be resampled answers 400 `invalid_audio_input`; both models
  take 16 kHz, so their transcripts do not change.
* **Breaking:** the Loom runtime must be built again from Gufo 0.44.0's
  embed sources (hrx-system v0.3.0 stays): a runtime without
  `loom_text_embed_verify_batch_drafts` (#2079) or
  `loom_text_embed_output_withheld` (#2208) no longer loads. Loom packages
  follow Gufo 0.44.0: text the package's reader withheld as a tool call but
  its parser rejects or finds no call in (a call marker in prose, a
  malformed call) is returned as content, with a warning in the log, and
  parsed calls of any size reach the client, where calls over 64 KiB were
  lost; a call cut by the token limit is still dropped (#2208). They follow
  Gufo 0.43.0 too: tool calls in Qwen XML, hermes, Gemma 4 and
  Inkling 2 syntax stream as argument deltas, read by rusty-gufo's parsers
  (#2075, #2107, #2112); `tool_choice: none` renders no tools into the
  prompt (#2111); a package's `extra_eos_ids` end a response (#2106);
  `/apply-template` returns the package's rendering (#2076); a package with
  a drafter verifies tokens copied from the request's context in place of
  its drafter's proposals while that pays (#2079, #2087); host-sampled and
  device rows of an undrafted batch run in one epoch (#2084); a package
  whose kernels do not compile for the session count reopens once with
  spans for a multiple of 8 sessions (#2086); the prompt cache keeps a
  checkpoint where new conversations diverge after the system turns and
  tools (#2080), plans grid captures at pass ends (#2089) and releases the
  least recently used checkpoint first (#2113); a model whose device work
  fails reports itself lost until a restart (#2074); and the log says once
  per load when a package cannot enforce a request's format, tool choice or
  sampling controls (#2077). Outputs can change at near-ties as Gufo's do,
  since Loom's results depend on the batch and pass shapes.
* Qwen4 35B-A3B and Qwen3.8 Flash-Next run their shared engine's kernels of
  Gufo 0.43.0 (#2002, #2018, #2029, #2035, #2088). A decode batch of several
  sessions runs its attention (when every session is past the indexer's
  2,048-token budget, or every one before it), its routed experts of 9 to
  64 rows with the shared expert beside them, its PLE projections, Gated
  DeltaNet, greedy verification and logit downloads in single launches, and
  Qwen4's batches of up to 12 rows take the fused HC mixer; each session
  still decodes what it decodes alone, and a batch's greedy MTP drafts now
  equal a lone session's (#2088). Qwen4's Q6_K output head runs on int8
  WMMA at every row (#2018), so its logits change by up to about 1e-5 as
  Gufo's do (the recorded prompts keep their tokens). Qwen4 keeps a
  lossless 12.25-bit copy of its BF16 PLE key and value for decoding (#2002,
  31 MiB of GPU memory), and after each captured one-token step and each
  lone session's DFlash2 proposal the next step's first-layer weights are
  read ahead (#2035). A DFlash2 drafter of Qwen4's shape whose GGUF omits
  `dflash.target_feature` (Unsloth's) reads the target layers' mixed
  reads, as RadixArk's checkpoint does, and the server logs each drafter's
  settings and defaulted keys as `event=dflash2_load` (#2110).
* On a spinning disk, or storage whose random reads take 2 ms or more,
  Qwen4 35B-A3B and Qwen3.8 Flash-Next read their n-gram table into RAM at
  load when it fits beside every session and the host's free floor (11 GiB
  for Qwen4's Q4, about 75 s from a disk), logged as `event=ngram_table`, as
  in Gufo 0.43.0 (#1901); on an SSD nothing changes. An MTP draft block in a
  format the drafter cannot run points at `--mtp-model` and the model's Q8_0
  sidecar (#2034), and a model file the disk cache cannot identify reports
  a failed model identity (#2046).
* Qwen-Image-2.1 inpaints, as in Gufo 0.43.0 (#2081): `/v1/images/edits`
  takes a `mask` upload the size of the first image, whose transparent
  pixels repaint, and sdapi `img2img` a `mask` whose white pixels repaint
  (`inpainting_mask_invert` swaps the sides). Every 16 × 16 block that
  holds a repainted pixel is denoised, at any `strength`, and the rest of
  the start image is kept; a mask that repaints nothing answers 400.
  Images without a mask are unchanged; sdapi masks were refused before.
* Qwen3-TTS skips the talker prefill of a prompt identical to a recent one
  (the same text, voice, instruction and reference), replayed from the last
  prompt's state or restored from one of 4 BF16 snapshots of up to 256
  positions (at most 28 MiB each, 112 MiB of GPU memory in all while the
  model is loaded), and keeps the features of the 8 and the decoder states
  of the 4 most recent references, as in Gufo 0.43.0 (#1781); the audio is
  unchanged.
* The prompt cache follows Gufo 0.43.0: a Qwen prompt's first conversation
  keeps a checkpoint where its leading system turns and tools end, when
  that lies at least 512 tokens past the reused prefix, so the next
  conversation restores the whole system message (#1672); `serve llm
  --cache-disk-max-age DURATION` (such as `24h`) retires disk checkpoints
  not stored or restored for that long, at startup and while idle (#2061;
  their use records grow to 48 bytes, and the older ones still read); a
  conversation's first prompt checkpoint is no longer coalesced away before
  it reaches disk (#2025); a failed streamed disk write no longer refuses
  every later one until a restart (#1973); `event=capture_refused` adds
  `backing_surrendered_bytes` and `backing_capacity_bytes` (#1995); and
  `event=persistence_refused reason=min_step` moves to the debug level
  (#2120).
* Host memory follows Gufo 0.43.0: page cache in CMA pages, such as the
  kernel's KHO scratch area, counts as unavailable beside `CmaFree`, which
  lowers the automatic RAM-cache budget on such hosts (#2102); under a
  cgroup v2 memory limit the ceiling is the smallest of a host, a cgroup
  and a GTT term, session state coming off the cgroup's room only while the
  kernel charges GPU memory there, and `event=ram_admission` itemizes them
  (#2066); and sessions that do not all fit at full context share state
  once every session's fixed state and one full context fit, so `--sessions
  2` loads where one session fits at full context (#2114).
* `--max-request-bytes` defaults to 128 MiB for every modality (it was
  8 MiB, and 32 MiB for `serve image`), and the images of a chat, Responses
  or Messages request may take 3/4 of it, at least 20 MiB, while one
  fetched image stays within 20 MiB, as in Gufo 0.43.0 (#2021). `/metrics`
  counts each session's prefilled and generated tokens and its timed
  prefill and decode seconds (`gufo_slot_*`, labelled `slot`), and `/slots`
  reports the running request's `prompt_ms` and `predicted_ms` (#1969).
  Decoders paused for shared session state count as residents at admission
  (#1974).
* Tool calls follow Gufo 0.43.0: an unconstrained compact Qwen call whose
  value opens with a newline ends at the first `</parameter>` followed by
  `</function>` or `<parameter=`, as vLLM, SGLang and llama.cpp read it,
  instead of running into a later call (#2023); a streamed Qwen call marker
  inside an unclosed quote no longer publishes a later call under its index
  (#1974); a response-format or tool grammar reused within 16 lookups stays
  cached (#1976); and a GGUF whose `tokenizer.ggml.pre` is `qwen2` or
  `qwen3` takes the Qwen3 pre-tokenizer split (#1970).
* `gufo model`, `gufo diagnose` and model_bench follow Gufo 0.43.0: `gufo
  model install` stages a model in `_<id>.staging` and keeps the old
  directory as `.<id>.previous` until `installed.json` is written,
  restoring both when that write fails (#1975), and downloads check the
  free space before they create part files and remove a failed call's
  fresh ones (#2100). `gufo diagnose` warns when the BIOS of an RDNA 3.5 APU
  reserves more than 1.5 GiB of GPU memory, before any `amdgpu.gttsize`
  advice, and reports `vramBytes` (#2115), the cgroup memory limit and,
  under LXCFS, the NUMA nodes' RAM (#2066). `model_bench run
  --artifact-target NAME` stores results under another target, and `--mode
  ar` on a speculative-only table first measures each workload's C1
  autoregressive control (#2060).
* The functional suites take Gufo 0.43.0's `steering_batches.py` (#1978),
  the image suite's inpainting case (#2081), `embedding_video.py`'s
  oversized body (#2021) and the runner's `--log-level debug` for the cache
  suite (#2120); `music_service.py` stays out with YuE2.
* Qwen3.8 27B, the dense Qwen3.5 models, Qwen3.8 Flash-Next, Qwen4 35B-A3B,
  Inkling 2 Mini, Qwen3-TTS, Qwen3-ASR, Qwen-Image-2.1 and Loom packages
  follow Gufo 0.43.0's C++ build where it changed them
  ([relation to Gufo](docs/development/PARITY.md)). Not ported: Gufo
  0.43.0's YuE2 music generation (deferred with the experimental media
  capabilities it needs), DeepSeek V4.1 Flash (a step of its own), TP=2
  across two hosts (its `serve llm --tp-*` options and `diagnose --section
  rdma` are usage errors here), keyed tag closers for tool arguments
  (#2016) and the NPU, nor Gufo 0.42.0's experimental media capabilities
  and Strix Point (gfx1150) builds.
* **Breaking:** `gufo` links libopus, as Gufo does: building needs its
  development files (`libopus-dev`) and running needs the library
  (`libopus0`; the container image ships it). Audio inputs decode as in
  Gufo 0.42.0 (#1118, #1419, #1966): Ogg, WebM and MP4/M4A Opus through
  libopus, and AAC-LC, ALAC and raw AAC (ADTS) in MP4/M4A through symphonia,
  for `gufo serve asr`, `gufo transcribe` (also `--live`) and EmbeddingGemma
  2's audio, to Gufo's samples bit for bit. M4A plays its edit list, so the
  encoder's priming and padding are dropped; HE-AAC decodes its AAC-LC core,
  and AAC with more than two channels isn't supported. Opus, M4A and AAC
  were refused before.
* **Breaking:** Qwen3.8 27B decodes and verifies drafts on the matrix cores
  from 128 positions on, as in Gufo 0.42.0 (#1912): the logits of those
  steps change as Gufo's do, while the recorded prompts keep their tokens.
  The disk cache's compatibility identity gains a `decode_attention` line,
  so disk checkpoints stored by earlier versions for Qwen3.8 27B and the
  dense Qwen3.5 no longer restore and are computed again; the dense Qwen3.5
  models compute as before.
* Qwen3-TTS synthesizes up to 8 requests at once on the GPU (half of
  `--context` when that is smaller), as in Gufo 0.42.0 (#1808): they advance
  one codec frame per step together, and each gets the audio it would get
  alone, streamed or buffered. Up to 16 more wait for a slot; beyond that a
  request fails with 500 `generation_failed` (`audio request queue is
  full`). The caches of the extra requests are freed when the server is
  idle, and a waiting or running request whose client disconnects leaves at
  its next frame. Under `--arbiter`, each streamed request keeps a playback
  buffer of its own and the least of them sets the pressure on text
  generation, so one stream that lags throttles it while others are ahead.
* Qwen3-TTS predicts each frame's codes in one captured graph, with
  precomputed projected embeddings and a sampler on the device, runs its
  talker's decode steps as graphs, and takes Gufo 0.42.0's fused and
  incremental kernels (#1783, #1794). The device sampler draws for every
  predictor head of a frame, also one with a single candidate left, so
  seeded requests whose `subtalker_top_k` or `subtalker_top_p` leaves one
  code get other codes than before, as with Gufo 0.42.0; at the default
  sampling the codes and audio are unchanged.
* Qwen3-ASR transcribes live and in batches, as in Gufo 0.42.0 (#1812):
  realtime transcription sessions without a prompt, in English or with
  automatic detection, send each word as a delta while audio arrives, once
  two decodes agree on it, so deltas can come before the commit; `gufo
  transcribe --live` streams Qwen3-ASR too, with its `--language`,
  `--prompt` and `--max-tokens` (per piece). The pieces of concurrent
  requests and of one long recording decode together in up to eight slots,
  each to the text it has alone; every extra slot holds up to 224 MiB of
  GPU memory at the default `--context`, freed when the server is idle. Up
  to four requests prepare their audio at once instead of two.
* Qwen4 35B-A3B and Qwen3.8 Flash-Next run their shared engine's kernels of
  Gufo 0.42.0 (#1822, #1829, #1928, #1937, #1954). Every Qwen4 prefill pass,
  also one of 8 rows or fewer, takes the wide passes' arithmetic, so a
  prompt gives the same logits however its passes split, and the logits of
  short prompts and resumed tails change as Gufo's do (#1863). Sampled
  DFlash2 widths read priors measured at the default sampling, a cycle that
  verified no draft counts in the long-run rate, and the drafter's context
  rows round as Gufo's, so seeded sampled DFlash2 text changes as Gufo's
  does (#1833, #1836, #1928, #1954). Once a sampled request closed its
  reasoning, prompt lookup copies from that reasoning (#1814). Wide prefill
  scratch maps only the width a pass needs (#1928).
* Constrained requests (a `json_schema` response format or a tool grammar)
  draft the tokens their grammar forces, as in Gufo 0.42.0 (#1780, #1855):
  Qwen4 35B-A3B and Qwen3.8 Flash-Next verify them after their MTP or
  DFlash2 drafts, a greedy MTP chain also puts them in place of a draft the
  grammar refuses, Qwen3.8 27B's DFlash2 proposes them too, and without a
  drafter a greedy constrained request decoding alone verifies up to 8 of
  them in one pass. Greedy output is unchanged; seeded sampled constrained
  text with MTP or DFlash2 can change as Gufo's does, since the grammar's
  tokens become proposals of their own. Flash-Next and Qwen4 sessions
  without a drafter count 7 rollback rows at admission, allocated with
  their first forced span, and the load logs
  `event=runner_capability constrained_multi_token_decode=on`.
* Qwen4 35B-A3B's MTP drafts score the tokens of the scripts a request
  writes, as in Gufo 0.42.0 (#1872): once a reply writes a letter of a
  script (for Latin, one outside ASCII), its draft table takes that
  script's tokens above the 98,304-token prefix, from 148,649 head rows the
  load gathers once on the GPU (an estimated 163 MiB). Greedy output is
  unchanged; seeded sampled MTP text in such languages can change as
  Gufo's does.
* `--speculative mtp` without `--mtp-model` drafts from the `--model` GGUF's
  own MTP block when it carries one, as Qwen3.6 35B-A3B's and Qwen4
  35B-A3B's do, in `prompt`, `chat`, `bench` and `serve llm`, as in Gufo
  0.42.0 (#1853); it was refused before. Qwen3.8 27B's MTP drafter refuses
  a block with Q8_0 attention, which Unsloth's UD-Q4_K_XL carries
  (`Unsupported Qwen MTP tensor type for blk.64.attn_k.weight: Q8_0`), as
  Gufo 0.42.0's does.
* `cache_capture: false` on chat completions, responses, `/v1/completions`
  and `/completion` reuses matching RAM and disk checkpoints but keeps
  nothing new from the request and no live frontier, as in Gufo 0.42.0
  (#1773) ([what invalidates reuse](docs/KV-CACHE.md#what-invalidates-reuse));
  a value that is not a boolean is refused with 400 `invalid_cache_capture`
  (`invalid_request` on the completion endpoints).
* Concurrent prompts prefill shortest remaining first, as in Gufo 0.42.0
  (#1861): a prompt one 512-token unit finishes goes first, then one that
  has waited while others prefilled twice its remaining tokens, then the
  shortest, ties to the earlier arrival. On models whose prefill depends on
  how passes split, concurrent requests' outputs may differ as arrival
  timing already let them.
* `serve image --steps-default N` (2 to 100) gives image generations, edits
  and sdapi requests without `steps` that many denoising steps, reported in
  the sdapi info, as in Gufo 0.42.0 (#1860); Turbo accepts only 8.
* `gufo diagnose` reports the Strix Halo card when another AMD GPU is
  enumerated first, with its PCI ids in lower case and the HIP device
  matched by PCI slot as `hipDeviceIndex`, warning when inference would open
  another device; help, banner and video texts say "AMD RDNA 3.5", as in
  Gufo 0.42.0 (#682). This build still targets gfx1151 only.
* A health poll (`GET /`, `/health`, `/v1/health`, `/healthz`) is answered
  while every connection lane is busy (#1791), and a CORS preflight allows
  the headers its `Access-Control-Request-Headers` names (#1837), as in
  Gufo 0.42.0. `gufo serve` prints its banner after its options parse, so
  help and usage errors come without it (#1891).
* Tool calls and reasoning follow Gufo 0.42.0: in tool-only mode a run of
  client tool envelopes streams as content as the final reply keeps it
  (#1838), and the stream parser does less work per byte (#1884, #1885); a
  reasoning block the prompt already closed no longer seeds the reasoning
  budget (#1876); historical tool and parameter names that spell a control
  token reach the model as text (#1881); a raw-string delimiter longer than
  256 bytes no longer wraps its match count (#1882); and tokenizer.json
  files whose ByteLevel stages are wrapped in a `Sequence` load (#1777).
* The prompt cache and memory follow Gufo 0.42.0: a conversation a turn
  continued from the cache outlives newer short checkpoints under RAM
  pressure, and a retry copy keeps its protection only once a restore used
  it (#1938); opening a disk cache lists its directories once and the first
  sweep removes only the orphans that listing found (#1934); a stale
  use-history flush no longer writes onto a republished checkpoint (#1886);
  `event=capture_refused` names the backing committed and the reserve that
  stopped it (#1903); reclaiming state pages stops for 60 s once the host
  reads back a quarter of the page cache it evicted (#1363); and
  `--cache-ram-reserve-bytes` takes its whole range without wrapping the
  free floor (#1894). The cache identity names the GPU architecture on any
  device but gfx1151, where stored checkpoints keep restoring, and startup
  logs it as `event=device_identity` (#1854).
* Fixes from Gufo 0.42.0: an empty `GPU_MAX_HW_QUEUES` no longer counts as
  set (#1893); a request timeout past the clock's range sets no deadline
  instead of overflowing (#1889); hipBLASLt planning on several threads at
  once no longer races in rocBLASLt's shared plan map (#1865); a failed
  weight upload staging allocation names the call and the HIP error
  (#1844); GGUF header rejections name the tensor at fault (#1535);
  `transcribe --live` reads every container offline transcription reads
  (#1890); a video job with keyframes records them in `parameters.json`
  (#1944).
* `gufo model` follows Gufo 0.42.0: a Hugging Face cache blob is staged
  beside the partial download and replaces it only when complete, so a
  failed reuse keeps the part and its progress (#1883), a symlinked blob is
  linked through its target (#1908), and lock file sizes are read exactly
  (#1880).
* Loom packages follow Gufo 0.42.0: an explicit `--speculative off` decodes
  a package without its drafter (#1907), a card without a `chat` preset
  serves its first preset that is not another GPU's (#1906), and a runtime
  built from Gufo 0.42.0's embed sources or later keeps a preset's
  penalties and min-p when a request needs logits (#1606). Inkling
  2 Mini GGUFs whose looped layers take the generic expert kernels mix the
  next layer's loop messages as the fast kernels do, and their output
  changes as Gufo's does (#1534); Unsloth's GGUF is unchanged.
* The serving benchmarks follow Gufo 0.42.0 (#1878, #1887, #1892), and the
  functional suites take its changes to `cache_rotation.py` (#1863),
  `tts_service.py` (#1799), `service_phases.py` (#1812) and, for
  grammar-forced tokens, `logprobs.py`, `metrics.py`, `openai_sdk.py`,
  `run.py` and `test_runner.py` (#1855): a drafterless run accepts drafts
  only from a server whose load logged `constrained_multi_token_decode=on`.
  The runner's own tests expect `cache_depth.py`'s prompts as Gufo 0.41.0's
  do, which the 0.41.0 sync had missed.
* `serve llm --cache-ram-reserve-bytes N` is Gufo 0.41.0's (#1736): the RAM
  the cache leaves to the OS and other processes (default 4 GiB). When it is
  given, the automatic RAM-cache budget takes all free RAM above it instead
  of half, without the 32 GiB cap, and the cache gives memory back when
  other processes push free RAM below it. rusty-gufo's own option of that
  name, the cache backing committed before readiness and kept when idle, is
  now `--cache-ram-warm-bytes`, with the same meaning and defaults: command
  lines that set it must use the new spelling.
* `gufo model clean` lists what in the model directory no installed model
  needs (unused files, partial downloads, leftovers of interrupted installs;
  with `--keep ID` also every other installed model) and deletes it only
  with `--delete`, as in Gufo 0.41.0 (#1788). A model directory shared with
  Gufo's C++ build can lose models and partial downloads that only that
  build knows: list first ([model files](docs/CLI.md#model-files)).
* `prompt` and `chat` take `-c`/`--context N` (Gufo #1690): Inkling 2 Mini
  and Loom packages run one session of N tokens, the models with a driver of
  their own refuse a non-zero value. Their runner commands send `--image`
  files with the first user turn (#1639), and `--raw` refuses `--image` only.
* A chat completion without a `model`, or with an empty one, is served by
  the primary served name instead of failing with 400 `missing_model`, and
  an empty `model` counts as missing on the other routes, as llama-server
  does (Gufo #1727).
* Behind a reverse proxy on the loopback interface, the per-client queue
  limits count the client named by `X-Forwarded-For` (Gufo #1735).
* The `/metrics` of ASR and embedding servers export the time requests wait
  for the model (`gufo_asr_queue_seconds`, `gufo_embedding_queue_seconds`),
  and the ASR real-time factor leaves that wait out (Gufo #1729).
* Tool calls and reasoning parse and stream as in Gufo 0.41.0: a call glued
  to a closing code fence parses (#1687), reasoning after the first tool
  call streams with repeating reasoning markup (#1664), call markup in a
  quote that a streamed piece closes only at its end is no longer streamed
  as content (#1584), and a DeepSeek V4 Flash argument marked
  `string="true"` whose schema's `const` or `enum` lists its JSON value takes
  that JSON type (#1715).
* Qwen4 35B-A3B pairs the images of tool results with their placeholders in
  the order its template renders the results (Gufo #1742), and the chat
  template of ggml-org's Qwen4 GGUF selects the Qwen4 encoding (#1648).
* Command-line fixes from Gufo 0.41.0: `--mtp-model` explains Qwen4's
  embedded MTP weights (#1637); the Inkling 2 and Loom benches run prompt
  sizes or generation lengths alone (#1684); a whole-number `PORT` outside
  the port range is refused even beyond 32 bits (#1738); the startup banner
  follows the parsed `--json` mode (#1748) and recognizes every UTF-8
  spelling of the locale's codeset (#1753); `--max-pending` values near the
  integer maximum no longer overflow (#1682).
* `gufo serve video` runs its jobs on Gufo 0.41.0's Rust job service
  (#1598), with its fixes: a job deleted while its parameters report fails
  leaves no directory behind, a report or telemetry the model cannot make
  fails the job with `storage_error` instead of stopping the worker, a model
  that fails while restart recovery checks a stored job stops the start and
  keeps every job, progress no longer overflows for very large phase totals,
  the worker generates on an 8 MiB stack, and storage errors no longer end
  in ` (os error N)`.
* Streamed Qwen3-TTS speech starts sooner, as in Gufo 0.41.0 (#1782): the
  first chunk is sent after 2 codec frames (160 ms of audio) instead of 4,
  and the chunks grow through 2, 4, 6 and 10 frames to 16, so playback that
  starts with the first chunk no longer stalls before the second. The
  streamed samples change with the decoder's chunk boundaries; the codes and
  buffered audio do not.
* Inkling 2 Mini GGUFs whose sink and convolution projections are Q8_0, as
  llama.cpp's converter writes them, read those projections as F32 copies
  and decode concurrent sessions in one batch, as in Gufo 0.41.0 (#1618);
  they ran one session at a time on the generic kernels before, and their
  output changes as Gufo's does. Unsloth's GGUF is unchanged.
* Qwen4 35B-A3B and Qwen3.8 Flash-Next run on one shared engine, as in
  Gufo 0.41.0 (#1628), with Gufo's changes to it (#1655, #1674, #1688,
  #1694 to #1697, #1705, #1712, #1754, #1759, #1763, #1771): Qwen4's prompt
  logits and text change as Gufo's do; Flash-Next's text does not change.
  `gufo model install qwen4-35b-a3b-q4` installs Unsloth's upload with
  Qwen's updated MTP weights (revision 400b9113).
* Qwen4 35B-A3B drafts with RadixArk's DFlash2 drafter
  (`--speculative dflash2`), which `gufo model install qwen4-35b-a3b-q4`
  installs from gufo-org's GGUF, as in Gufo 0.41.0 (#1660, #1755). Both
  models' drafters read their shape from the GGUF, the sampled sessions of a
  batch share one drafter pass (#1775), and a session replays its proposals
  from captured graphs (#1787). A DFlash2 session's disk cache is keyed by
  its drafter, so conversations that DFlash2 sessions cached before are
  computed again.
* MiniMax H3 video generation (FL2VA BF16), as in Gufo 0.40.0:
  `gufo video` renders a prompt, optionally anchored on a first and last
  frame (`--first-frame`, `--last-frame`), with Gufo's presets, to an MP4
  through the `ffmpeg` program or to PPM frames and latents, and
  `gufo serve video` serves it as jobs at `/v1/videos` (JSON or multipart
  requests with keyframe anchors, status, download, cancellation and
  recovery after a restart). `gufo model install minimax-h3` fetches the
  weights; the container image now includes `ffmpeg`.
* Qwen3-Reranker-0.6B (Qwen) and `gufo serve rerank`, as in Gufo 0.40.0
  (#1443, #1548): the official BF16 safetensors
  (`gufo model install qwen3-reranker-0.6b`) score text documents against a
  query at `POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking` and
  `/v2/rerank`, with an optional `instruction`, `top_n` and `truncate`; a
  document's score is the same bits whatever else the request holds. The
  Qwen tokenizer also loads a Hugging Face `tokenizer.json` (#1359, #1442).
* Qwen4 35B-A3B and Qwen3.8 Flash-Next decode and draft concurrent sessions
  in one batch whatever their attention projections are stored as, as Gufo
  does: separate projections (Qwen4's own MTP block, or a model file whose
  projections are not all Q8_0) made every batch fall back to one session
  at a time, and four sampled Qwen4 sessions were 49 % slower per token than
  Gufo's C++ build. A batch that still fails and falls back is no longer
  silent: `/metrics` counts it (`gufo_decode_batch_fallbacks_total`) and
  `--log-level debug` logs the reason.
* A conversation whose streamed reply was cancelled during a speculative step
  (MTP or DFlash2, as with Qwen4 35B-A3B and Qwen3.8 Flash-Next) keeps its
  cached prefix for the next request, as in Gufo: the cancelled step no
  longer discards the checkpoints that share the session's rows. As in Gufo
  (#573), a request cancelled inside a decode step keeps no checkpoint of
  its own beyond those its prefill published: the interrupted step leaves
  its state unusable, so neither its reply's frontier nor its complete
  prompt is kept (after a cancelled MTP tool stream, the next request
  restores 560 tokens, as Gufo's does, not the 568 of that prompt's end).
* llama.cpp-style `timings` carry the component cache's report
  (`timings.component_cache`) again, as Gufo's do.
* Qwen4 35B-A3B (Qwen), as in Gufo 0.40.0 (#1614, #1624): Unsloth's
  UD-Q4_K_XL GGUF through `prompt`, `chat`, `bench` and `serve llm`
  (`gufo model install qwen4-35b-a3b-q4`), images with `--mmproj`, MTP
  drafting from the model's own head or the separate MTP file, Qwen4's chat
  encoding with its reasoning efforts and tools, and its tokenizer, which
  normalises nothing and takes a piece that is a vocabulary entry whole.
* Qwen3.8 Flash-Next drafts with incoai's DFlash2 drafter
  (`--speculative dflash2 --dflash-model FILE`), as in Gufo 0.40.0 (#1550),
  and a greedy copy continues past the committed history (#1601). A
  Flash-Next or Qwen4 load is reported on standard error as Gufo does
  (`Model loaded in N ms (success).`), not among the generated text.
* Every command line is parsed as in Gufo 0.44.0 (#1580, #1585, #1590): help
  comes from clap (an about line, usage, then the options under their
  headings) on standard output, and an unknown or invalid option is a usage
  error that names it and exits with status 2. Gufo's commands and options
  rusty-gufo does not implement (`speak`, `decide`, `extension`,
  `serve decision`, `serve audio-generation`, `serve frame-postprocess`,
  `serve object-generation`, `--cpu`, `bench --enable-yarn`,
  `serve llm --trace`) parse as Gufo's and are then refused with status 2;
  Gufo's TP=2 options (`serve llm --tp-*`) are not registered, and
  `diagnose --section rdma` is an unknown section.
* The Loom runtime is hrx-system v0.3.0, as in Gufo 0.40.0 (#1588): packages
  built for Loom SDK 0.3 serve, those of the 0.2 series are refused (install
  the package again for the new runtime), and loading no longer needs a
  raised locked-memory limit.
* A resumed conversation keeps its newest disk checkpoint over the one it was
  restored from (Gufo #1605).
* Speech servers answer to `qwen3-tts`, `qwen3-asr` and `qwen3-asr-1.7b`
  only when Qwen3-TTS or Qwen3-ASR is loaded; OmniVoice, VoxCPM2 and
  Nemotron ASR refuse these names with 400 `invalid_model` instead of
  serving the request.
* `gufo model`, as in Gufo 0.39.0 (#1522): `list`, `install <ID>`, `update`,
  `remove` and `verify` the weights every model pins by Hugging Face revision,
  size and SHA-256, downloaded over parallel, resumable connections with the
  Hugging Face cache reused; `--model <ID>` then names an installed model in
  every command.
* Inkling 2 Mini (Thinking Machines), as in Gufo 0.39.0: Unsloth's
  UD-Q4_K_XL GGUF with its native NVFP4 experts through `prompt`, `chat`,
  `bench` and `serve llm` (`gufo model install inkling-2-mini`), images with
  `--mmproj` in `serve`, the DFlash2 drafter (the DSpark drafter removed as
  in Gufo #1573), the native context
  of 1,048,576 tokens mapped as a conversation grows, repeated thoughts,
  thinking levels per reasoning effort and its tool-call dialect; long
  prefills pause between layer groups so other sessions keep decoding, and
  run in passes of up to 6,144 tokens with Gufo #1589's faster kernels
  (256-token tiles, fused loop controllers, F16 intermediate rows). `serve`
  samples at the model's temperature 1 by default, while `prompt` and
  `chat` keep the command line's sampling, greedy unless `--temperature` is
  given, as Gufo's do.
* With reasoning off, a model whose prompt leaves the choice to it (a Loom
  package that reports the automatic output state) may still think before
  constrained output, and a reasoning budget waits for its start tag, as in
  Gufo 0.39.0 (#1340).
* Loom packages, as in Gufo 0.36.0 (experimental): the loom-fun text
  packages on Hugging Face (Qwen3, Qwen3.5, Qwen3.8, Gemma, gpt-oss, Llama
  3.2 and more) run on AMD's Loom runtime, which drives the GPU through its
  own driver and needs no ROCm. `gufo model install loom-fun/<NAME>`
  installs a package at the revision built for the runtime's SDK, and
  `prompt`, `chat`, `bench` and `serve llm` take that name or a package
  directory as `--model`; the runtime library (`libloom_text_embed`, built
  from hrx-system v0.3.0) is found through `GUFO_LOOM_LIBRARY`, Gufo's
  install layout or the loader's path. Tool calls follow each package's own
  syntax (Qwen XML, hermes, GLM, Gemma 4, harmony, Llama JSON, pythonic or
  Glimmer or Inkling 2), with grammars built from Gufo 0.36.0's tool-syntax
  descriptors, keyword arguments and call lists included; harmony, Glimmer
  and Inkling 2 calls are constrained only for `required` or a named tool
  choice (Gufo #1347). A Loom package and
  a HIP model run in separate servers.
* Nemotron 3.5 ASR Streaming 0.6B (NVIDIA) speech recognition in 40
  languages through `gufo serve asr`, from the Nemotron ASR extension for
  Gufo: language detection or a requested language, uploads decoded as for
  every ASR model (up to 30 minutes), text streamed pass by pass, live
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
* Image requests take Gufo 0.35.0's flat `negative_prompt`, `guidance_scale`
  and `strength` fields and a JSON `image` start image (base64 or a data
  URL, never fetched) on `/v1/images/generations` and `/v1/images/edits`;
  below full strength an edit's first image is the start image, and with
  `size` `auto` a start image keeps its size on the 32-pixel grid. A request
  that does not fit into the free GPU memory answers 503
  `insufficient_gpu_memory`, a lost GPU context fails health with 503
  `device_lost`, and `event=generated` lines name the start image, strength
  and guidance scale.
* **Breaking:** `gufo serve image` speaks the A1111 Stable Diffusion WebUI
  API in stable-diffusion.cpp's dialect, as Gufo 0.35.0: `/sdapi/v1/txt2img`
  and `/sdapi/v1/img2img` with `cfg_scale`, `denoising_strength`,
  `batch_size` and `lora` lists, and the discovery routes `options`,
  `sd-models`, `samplers`, `schedulers`, `upscalers`, `latent-upscale-modes`
  and `progress`, so Open WebUI and SillyTavern work unchanged. A non-GET
  `/sdapi/v1/loras` now answers 405 with `{"error": ...}` instead of 400 with
  the OpenAI error object.
* Qwen-Image-2.1 and its Turbo checkpoint run true classifier-free guidance
  (`guidance_scale` above 1: a second, negative pass per step that reuses the
  reference images' condition rows), image to image (`strength` below 1: the
  tail of the schedule from the noised start image), and edits with several
  megapixel references: above about one megapixel of references the text
  encoder leaves the GPU until the next request and the condition caches fill
  in 4096-row chunks before the first step, with the 503 when they cannot
  fit. Images equal Gufo 0.35.0's bit for bit. `gufo serve image` accepts
  32 MiB request bodies by default.
* Beside decoding requests, Qwen3.8 27B, dense Qwen3.5, Qwen3.8 Flash-Next,
  DeepSeek V4 Flash and Nemotron 3.5 Bolt prompts keep their full prefill
  pass and split it by layers, with a decode round for the other requests
  between layer groups, as in Gufo 0.34.0 and the Nemotron extension;
  `usage.gufo` reports `max_prefill_layer_groups` and `prefill_yield_rounds`,
  and `--prefill-chunk` no longer applies to these models (a warning says
  so). Under an arbiter grant they pause between layer groups instead of
  prefilling bounded chunks, so TTS pressure no longer changes their output.
* A cancelled prompt keeps its completed part for the next request on
  Qwen3.8 27B, dense Qwen3.5, Qwen3.6 35B-A3B and Nemotron 3.5 Bolt, as in
  Gufo 0.34.0: the prefill passes it finished stay in the session, so the
  prompt sent again continues after them. The Qwen models stop the pass in
  progress between two layers and return to its start without a copy;
  Nemotron finishes it. Autoregressive Qwen sessions now also hold the
  second recurrent state this needs (about 159 MB per session on the 27B),
  as in Gufo; outputs are unchanged.
* Audio inputs decode as in Gufo 0.34.0 (symphonia), to Gufo's samples bit
  for bit: EmbeddingGemma 2 takes WAV (A-law, µ-law and ADPCM included),
  FLAC, MP3 and Ogg Vorbis, and its resampled audio now embeds as Gufo's
  does; Ogg Opus is refused, as for Nemotron 3.5 ASR uploads.
  `video_options.max_soft_tokens` sets EmbeddingGemma 2's video budget per
  request, and PNG inputs follow Gufo 0.34.0: animated PNGs read as their
  default image, malformed palettes are refused.
* Qwen3.8 27B follows Gufo 0.34.0: its UD-Q4_K_XL is Unsloth's re-quantized
  revision `ce331efc`, with other outputs than the earlier file; DFlash2
  drafts score a vocabulary prefix and a per-request table (greedy output
  unchanged, seeded sampled DFlash2 output changes); a long prompt-lookup
  copy verifies in one pass of up to 64 rows; the K-quant and IQ4 decode
  kernels, which the dense Qwen3.5 share, are faster.
* Qwen3.8 Flash-Next follows Gufo 0.34.0: with `--enable-yarn` a session
  keeps the native rotation up to 262,144 tokens and beyond takes the
  smallest YaRN factor that covers it; a prompt prefilled in several passes
  gives the outputs of one pass, and verification rows before the 2,048-key
  budget those of plain decoding; up to four prompt checkpoints land inside
  a prefill pass; decoding overlaps the shared expert with the routed experts, more
  kernels are fused, and GGUFs with Q8_0 PLE n-gram tables load.
* DeepSeek V4 Flash follows Gufo 0.34.0: `serve llm` without `--context`
  gives each session the GGUF's native context, message text that spells a
  control token reaches the model as text, and decoding takes fewer, fused
  launches.
* Qwen3.8 Flash-Next prompts prefilled beside decoding requests could give
  other outputs than Gufo's: a pass whose n-gram rows another session's
  decode had waited for read stale rows for all but the first head. Fixed;
  the bug was in 0.1.0.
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
  `cache_shared_prefix_ms`. The cache's pinned host memory grows ahead of
  each prefill from free backing committed before readiness
  (`--cache-ram-warm-bytes`: by default Gufo's 2 GiB for Qwen3.8 27B, the
  dense Qwen3.5 and DeepSeek V4 Flash, which saves a freshly started server
  1 to 2% in time to first token, and 512 MiB for the other models), and
  what checkpoints do not use beyond that goes back to the system
  after 30 s without cache work. Ahead of a prompt under 512 tokens it grows
  until 1 GiB is free for those three models, as in Gufo, and 512 MiB for
  the others; ahead of longer prompts 2 GiB.
* **Breaking:** the binary targets x86-64-v3 with PCLMULQDQ, which every
  Strix Halo has, and does not run on older x86-64 CPUs; host-side image
  resizing, JSON escaping, base64 and the disk cache's CRC-64 run faster.
* Qwen prompts tokenize about ten times faster, ahead of Gufo 0.34.0 (a
  3,300-token chat in 0.15 ms instead of 1.9 ms): added tokens are found with
  memchr, long spans reuse the tokens of repeated words as Gufo does, ASCII
  characters are classified by table, and text already in NFC is not
  normalised again. The tokens are unchanged.
* Nemotron 3.5 Bolt beside other GPU work could give corrupted outputs and
  GPU memory faults (since 0.1.0): session state and pass scratch came from
  the stream-ordered memory pool and were allocated within passes. They are
  now allocated up front as in the Nemotron extension, batched decoding
  gives every row launch its own table slot, and a token whose router
  logits are NaN no longer routes to an expert ID out of range. Outputs are
  unchanged.
* Gemma 4 cache restores are faster than Gufo's (a 255 MB restore 1.3 ms
  quicker than before): cache copies gather from pinned descriptors and
  launch early, as in the Gemma 4 extension, and the logits go back in one
  pass. A server with a component cache no longer crashes as it exits.
* Gemma 4 prompts tokenize faster, ahead of Gufo 0.34.0 with the Gemma 4
  extension (a 3,300-token chat in 0.03 ms instead of 0.75 ms, the extension
  0.61 ms; 8-64 KiB of Markdown 1.5-2 times faster): special tokens are found
  with memchr, valid UTF-8 is not decoded and encoded again, a short line
  repeated within a message reuses its tokens, and the merge buffers are kept
  from line to line. The tokens are unchanged.
* The first request after loading Gemma 4 or Qwen3.8 27B no longer waits for
  kernel code: the load brings the kernels' code objects onto the GPU (for
  Gemma 4 also rocBLAS's router GEMM), and the cache's pinned memory fills in
  64 KiB pieces as in Gufo 0.34.0. Gemma 4 26B-A4B's first request takes
  777 instead of 1,071 ms at 2.7K tokens (Gufo 796 ms) and 101 instead of
  314 ms at 190 tokens (Gufo 145 ms); load times are unchanged.
* The first request after loading Qwen3.6 35B-A3B, Qwen3.8 Flash-Next,
  Nemotron 3.5 Bolt or DeepSeek V4 Flash no longer waits for kernel code
  either; for Qwen3.6 and Nemotron the load also runs rocBLAS's router
  products once. First requests at about 3.5K tokens: Qwen3.6 1,051 instead
  of 1,328 ms, Nemotron 3,377 instead of 3,681 ms, Flash-Next 1,911 instead
  of 2,153 ms. Qwen3.6 loads about 0.1 s longer, as long as Gufo's
  extension; the other load times are unchanged.
* Gemma 4 decodes as fast as Gufo 0.34.0 with the Gemma 4 extension (0.7 %
  faster than before): each layer routes a decode step's experts in one
  launch, as the extension does.
* A Gemma 4 token whose router logits are NaN no longer routes to an expert
  ID out of range, where the Gemma 4 extension reads and writes outside its
  buffers. Outputs are unchanged.
* **Breaking:** multipart form bodies of `/v1/audio/transcriptions`,
  `/v1/images/edits` and `/v1/videos` are read per RFC 7578, as in Gufo
  0.35.0, by one parser. Forms as clients send them read as before; a
  preamble, bare LF line ends, a repeated `Content-Disposition`, header
  lines without a colon, a boundary that is not 1-70 RFC 2046 characters
  and a close delimiter followed by more than blanks and a line end are
  refused with 400, and some 400 messages changed. Quoted parameters may
  hold `;` and escapes, the media type ignores case, and an epilogue after
  the close delimiter's line is ignored.
* A server whose port is taken says so: `bind() failed on HOST:PORT (error
  98): the port is already in use, another server (gufo?) listens on it`.
* JPEG inputs decode through Gufo 0.36.0's decoder, so their pixels, and the
  outputs on them, are Gufo's. A JPEG that ends before its EOI marker is
  refused with 400 `invalid JPEG image`, as arithmetic-coded and lossless
  JPEG files already were.
* GGUF headers, JSON, JSON Schema patterns and disk cache manifests are read
  by Gufo 0.36.0's Rust components, with Gufo's limits and messages: a GGUF
  header beyond the 128 MiB descriptor limit names that limit, and a
  `split.count` of 0 reads as one file, as llama.cpp reads it.
* Serving follows Gufo 0.36.0: HTTP/1.1 connections stay open for
  sequential requests (until 5 s idle or 100 requests, or until a new client
  needs the slot, since idle connections do not count toward
  `--max-connections`), and SSE frames go out with Nagle off. While `gufo serve llm` loads, its 503 body reports the load stage as
  `progress` and `message`, which llama-swap v269 and later show. A prompt
  prefilling alone takes the pass width the model uses beside decoders while
  a session is free, so a request arriving meanwhile waits for one such pass
  only. `completion_tokens_details.reasoning_tokens` counts the reasoning in
  the text the response parsers read, without its delimiters.
* Qwen3-ASR takes FLAC, MP3 and Ogg Vorbis uploads besides WAV, in `gufo
  serve asr` and `gufo transcribe`, as in Gufo 0.36.0 (Ogg Opus is refused;
  WAV reads as before), and an upload it cannot decode answers 400
  `invalid_audio_input` instead of 500 `transcription_failed`. Qwen-Image-2.1
  sizes may reach 4.5 megapixels instead of 4, which covers every
  recommended aspect ratio, and `gufo diagnose` reports the compute units
  `rocminfo` counts, not HIP's count, which halves them in WGP mode.
* The prompt cache keeps what Gufo 0.36.0 keeps: a system prompt shared by
  short requests is learned as a branch point from 192 common tokens, one
  grid checkpoint of a long document reaches disk so another question about
  it restores it after a restart, a new short conversation keeps its
  checkpoint for a sixteenth of the RAM budget, queued turn ends reach disk
  unless the write queue is full, and a full cache ledger no longer fails the
  reply.
* Disk checkpoints restore as in Gufo 0.36.0: eight readers read and check
  the files in parallel through an 8 MiB staging buffer, a request whose
  checkpoint is only on disk has it read into the page cache while other
  requests run, restores and disk writes take transfer streams of their own,
  and a disk restore commits its capture's backing before it starts.
* A request whose checkpoint is restored while others decode copies it
  beside them on the GPU's copy engine, as in Gufo 0.36.0, where the model's
  restores have one, and a short pass deep in a long context splits into
  layer groups, so decoders keep stepping through both.
* Qwen3.8 27B and the dense Qwen3.5 back a session's attention K/V with GPU
  memory page by page as its rows are written, as in Gufo 0.36.0, instead of
  holding the whole context from the start; snapshot copies split where the
  pages are mapped, as in Gufo's fix after 0.36.0. Qwen3.8 Flash-Next does
  the same with its K/V, and DeepSeek V4 Flash with its compressed attention
  and indexer rows, as in Gufo 0.36.0.
* The RAM cache of Qwen3.8 27B, the dense Qwen3.5, Flash-Next and DeepSeek
  V4 Flash may hold checkpoints in session state that is promised but not
  written yet, on GPU pages the CPU maps too, as in Gufo 0.36.0: a session
  that needs such a page while free memory is at its floor borrows it back
  from the cache, which evicts checkpoints for it. Host budgets leave the
  promised state out, and the load line reports it (`state_*_mib`).
* With Qwen3.8 27B, Flash-Next and DeepSeek V4 Flash, `--sessions` that do
  not all fit at full context share the memory of those that do, as in Gufo
  0.36.0 (`event=sessions_share_state` at load), where the load was refused
  before: a request runs once its prompt and up to 8,192 generated tokens
  fit, idle sessions giving up their live conversations for it, cheapest to
  lose first; otherwise it waits in arrival order. A decoding request that
  cannot claim more pauses until it can; when all are paused, the most
  recently admitted stops with 503 `memory_pressure` (retryable). A prompt
  the shared state can never hold is refused with 507
  `insufficient_memory_permanent`; `/props` reports the longest it holds as
  `max_prompt_tokens`, and `/metrics` adds `gufo_shared_state_*`.
* When other processes leave the host short of its 4 GiB memory reserve, an
  idle server's RAM cache gives memory back until `MemAvailable` is 2 GiB
  above the reserve, its free state pages first and evicting checkpoints as
  needed (`event=host_pressure_release`), and new text requests answer 503
  `insufficient_memory` (retryable, the shortfall as `error.required_bytes`)
  while the host is more than 2 GiB short, as in Gufo 0.36.0. An explicit
  `--cache-ram-bytes` may take up to `MemAvailable` less the larger of
  `CmaFree` and 4 GiB.
* Qwen3.8 Flash-Next checkpoints in the RAM cache keep the session pages
  their K/V rows live in instead of copies, and a restore maps those pages
  into the session instead of copying the rows back, as in Gufo 0.36.0; a
  session copies a shared page before it writes there. `event=acquire` and
  `usage.gufo.component_cache` report the `remapped_bytes` a restore took
  without a copy, and `event=row_storage` at startup whether checkpoints
  share pages. Wherever session or cache memory is mapped again at an
  address, the GPU's address translations are flushed before the GPU uses
  it, as Gufo does since 0.38.0 (Gufo #1429), so the new pages are seen
  even while another process keeps the GPU busy, which Gufo 0.36.0's idle
  wait does not ensure.
* Qwen3.8 Flash-Next decodes with Gufo 0.36.0's MoE, quantizer and MTP
  draft-head kernels and their host side: batched decoding reuses rows
  already quantized, and MTP drafts under a grammar are verified with the
  cached token masks on the GPU, downloading only the row a check needs.
* Qwen3.8 Flash-Next prefills a prompt with nothing decoding beside it and
  no session free for another request in passes of up to 14,336 tokens
  instead of 4,224 when the host has the memory, as in Gufo 0.36.0 (served prompts of 28K to 85K tokens 2 to 7%
  faster there). Their scratch is mapped only while such passes run and
  goes back at the next decode step or once the server is idle.
* A Qwen3.8 Flash-Next stream whose client disconnects keeps what it decoded
  live for the next request, as Gufo's does: a disconnect seen while a
  replayed decoding step was being checked failed that step after it had
  run, and the session's state was dropped.
* **Breaking:** `gufo serve` runs on Gufo 0.39.0's HTTP transport, hyper
  over tokio (Gufo #1366): chunked request bodies are accepted and held to
  `--max-request-bytes` while they arrive (413 past it), refusals carry the
  CORS headers and a request ID, header names go out in title case
  (`X-Request-Id`) with a `Date` header, and a connection counts toward
  `--max-connections` while it reads a request, waits for its handler or
  streams a body, as does an open WebSocket session (past the limit 503
  `overloaded`). A request body or response write without progress for
  120 s fails its connection, and a WebSocket session with nothing sent
  either way for 120 s closes with 1001.
* **Breaking:** `gufo model` downloads, `gufo eval` and the image, audio and
  video URLs a request names go through Gufo 0.39.0's HTTP client (hyper and
  rustls, Gufo #1542, #1546) instead of ureq. Proxies are read as curl reads
  them (`http_proxy`, `https_proxy` or `HTTPS_PROXY`, `all_proxy`,
  `no_proxy`; `HTTP_PROXY` is ignored; HTTP and SOCKS5 proxies), HTTPS
  servers are verified against `SSL_CERT_FILE`, `SSL_CERT_DIR` or the
  system's certificates instead of built-in roots, and `gufo eval` reports a
  request that failed before a status as `transport_error` with the
  client's `error_code`. Media URLs are fetched without a proxy, over HTTPS
  only and through at most three redirects; a status from 400 on is refused
  before its body, and a loopback address gets the ordinary refusal.
* **Breaking:** `gufo serve asr` decodes uploads itself for every ASR model,
  as Gufo 0.39.0 does (Gufo #1419): WAV, FLAC, MP3, Ogg Vorbis or WebM Vorbis
  with up to 8 channels, 192 kHz and 30 minutes, resampled to 16 kHz before
  the model runs, an undecodable file 400 `invalid_audio_input`. Nemotron 3.5
  ASR uploads are thus limited to 30 minutes; `gufo transcribe` still takes
  four hours. Audio inputs elsewhere also take WebM Vorbis; Opus stays
  refused.
* **Breaking:** the CLI's help texts, usage errors and exit codes are Gufo
  0.39.0's (Gufo #1518): `gufo bench` takes the model only as `--model`,
  `prompt` and `chat` accept `--speculative none` and no longer take `-d`
  (the deprecated `--draft-tokens`), and the `GUFO_HOST` and `GUFO_PORT`
  aliases of `--host` and `--port` are gone (Gufo #1406). A built-in model
  given `--speculative` without its draft model is refused before it loads
  (Gufo #1374), and a Loom package drafts with its own drafter (Gufo #1373).
  Without `--speculative`, `--dflash-model` alone now selects DFlash2, as
  `--dspark-model` selects DSpark (Gufo #1527).
  The `--model` help of `gufo transcribe`, `serve asr` and `serve tts` names
  the speech models built into gufo where Gufo's names an extension model's
  artifact.
* **Breaking:** Chat Completions, Responses and Messages requests are decoded
  and their replies and streams encoded by Gufo 0.39.0's Rust components
  (Gufo #1380, #1381, #1398). Responses and Messages refuse
  `chat_template_kwargs` and Messages refuses `redacted_thinking` blocks, as
  Gufo does; a Responses reasoning item with an empty summary replays as an
  empty thought; response, message, reasoning and call IDs carry 20 random
  characters instead of 12; and a generation error's body names the
  required and remaining bytes where known.
* Chat requests follow Gufo 0.39.0's fixes: a `response_format` whose root
  is an `anyOf` of objects or a discriminated `oneOf`, and a `const` or
  `enum` without `type` (Gufo #1439); native tool schemas honour required
  alternatives (Gufo #1343) and recursive schema checks are bounded (Gufo
  #1387, #1388); null compatibility flags read as unset (Gufo #1462);
  Messages takes `tool_reference` results and tools that change mid-session
  (Gufo #1404) and words an over-long prompt as Anthropic does, `prompt is
  too long: N tokens > M maximum` (Gufo #1438), which clients such as Claude
  Code answer by compacting; once the history holds a call, a request that
  allows none bans the call marker from the answer (Gufo #1440); and a
  deferred token is advanced before a multi-token decode step (Gufo #1369).
* `/metrics` follows Gufo 0.39.0: the text server's families in Gufo's
  order with the request queue and first-token histograms (Gufo #1411,
  #1430) and the request latency, token, finish-reason, prefix-cache and
  preemption families GPUStack's dashboards read (Gufo #1521); embedding
  servers export `gufo_embedding_*` (Gufo #1416) and ASR servers
  `gufo_asr_*` (Gufo #1456).
* `gufo diagnose` warns when the GTT limit is below RAM less 4 GiB, and a
  failed load logs the GPU's free and total memory and the GTT in use, as in
  Gufo 0.39.0 (Gufo #1396); the README describes the memory settings.
* The prompt cache follows Gufo 0.39.0: disk checkpoint metadata is held to
  the larger of a 32nd of the disk budget and 16 MiB, evicting the oldest
  checkpoints first (Gufo #1471); disk writes batch their syncs and
  double-buffer, captures inherit the chunks of queued writes, and disk
  maintenance and orphan cleanup scale with the operation instead of the
  cache (Gufo #1472, #1549, #1551); the next turn waits for a deeper pending
  write of its conversation and a branch switch for another conversation's
  writes 1.5 s at most (Gufo #1480, #1482); over-budget conversation
  captures evict superseded prefixes to be admitted (Gufo #1479), every
  refused capture names its reason (Gufo #1478), and a restore keeps its
  checkpoint out of state-page sheds (Gufo #1444).
* A failed map, copy or unmap of session state pages no longer leaves a page
  that cannot be used, as in Gufo 0.39.0 (Gufo #1531), and a request whose
  decode step found its prompt capture still running decodes again as due
  once the capture resumes (Gufo #1486).
* Qwen3.8 Flash-Next follows Gufo 0.39.0 and is checked on Unsloth's
  Dynamic 3.1 upload of 2026-11-04 (`d9620119`), the revision `gufo model`
  installs: single-user decoding is faster with fused Gated DeltaNet, router
  and indexer launches, chained recurrent state writes, a sketched draft
  head and an MTP gate for a lone request (Gufo #1459), decode weights are
  prefetched into the GPU's cache and rollbacks are batched (Gufo #1433,
  #1453), a lone MTP draft rounds like a batched one again (Gufo #1397), and
  non-finite router logits are reported as such (Gufo #1399). Its outputs
  equal Gufo 0.39.0's on the checked prompts.
* Safetensors headers and tokenizer.json files are read, and PNG outputs
  encoded, by Gufo's Rust components with Gufo's limits and messages (Gufo
  #1390, #1393, #1400). The serving benchmark tools follow Gufo 0.39.0.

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
