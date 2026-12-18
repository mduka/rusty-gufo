# Qwen3-TTS 12Hz 1.7B

Native gfx1151 speech synthesis from BF16 safetensors, with an F32 waveform
decoder. Checkpoint configuration selects the variant; 0.6B, 25Hz and GGUF
checkpoints are unsupported. Official Python is an offline oracle only.

Speed: [performance](../../PERFORMANCE.md#qwen3-tts) · Quality:
[Gufo's quality report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3-tts/QUALITY.md),
which applies because the speech codes are Gufo's ([verification](#verification)).

## Modes

| Checkpoint suffix | HTTP model ID | Conditioning |
| --- | --- | --- |
| `CustomVoice` | `qwen3-tts-12hz-1.7b-customvoice` | `voice`: checkpoint speaker name. |
| `VoiceDesign` | `qwen3-tts-12hz-1.7b-voice-design` | `instructions`: voice description. |
| `Base` | `qwen3-tts-12hz-1.7b-base` | Reference audio and transcript (ICL), or `voice_clone_mode: "speaker_embedding_only"`. |

```sh
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --revision fd4b254389122332181a7c3db7f27e918eec64e3 \
  --local-dir models/Qwen3-TTS-12Hz-1.7B-Base
./target/release/gufo serve tts \
  --model models/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator=reference.wav --voice-text narrator=reference.txt
```

`gufo model install qwen3-tts` installs the Base variant's files at this
revision ([model files](../../CLI.md#model-files)). Substitute `CustomVoice`
or `VoiceDesign` in the download and model directory for those variants; reference-voice options apply to Base. `--voice NAME=WAV`
registers a reusable clone. `--voice-text` supplies a transcript (text or file),
otherwise a sibling `.txt` is used; absent text selects speaker-only cloning.
`--voice-lang NAME=LANGUAGE` sets that voice's default language.

```sh
curl -sS http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-12hz-1.7b-base","voice":"narrator","input":"Hello from Gufo."}' \
  --output speech.wav
```

`GET /v1/audio/voices` lists usable voices. Base also accepts per-request
`reference_audio` and `reference_text`; see [the audio API](../../SERVER.md#other-model-services)
for formats, limits and language/sampling controls. Use `--context` to set token capacity and `--served-model-name` to select
the public model ID. ASR runs separately with `gufo serve asr`; llama-swap
can expose both processes under one API URL.
Repeated Base requests reuse the same reference's encoder features and exact
waveform-decoder state: the features of the 8 most recent references (up to
64 MiB of reference audio) and the decoder states of the 4 most recent
reference prefixes are retained. A prompt identical to a recent one (same
text, voice, instruction and reference) skips its talker prefill: the talker
keeps the last prompt's state and BF16 snapshots of up to 4 recent prompts
of up to 256 positions (at most 28 MiB each, 112 MiB in all, held while the
model is loaded). This preserves generated audio and reduces warm latency.

Concurrent requests share the GPU: up to 8 (or half of `--context`, if
smaller) advance one codec frame per step together, and each produces the
audio it would alone, streamed or buffered. A lone request runs the
single-request kernels, as before. Every request beyond the first holds a
talker cache of its own, 224 KiB per position, from 128 positions (28 MiB)
upward, doubling as its audio grows, plus a code predictor cache (0.6 MiB)
and a waveform decoder history of its own; the server frees them when no
request is left. Up to 16 requests wait for a slot (see
[the audio API](../../SERVER.md#other-model-services)).

## Sampling and streaming

Default sampling follows the checkpoint: top-k 50, top-p 1, temperature 0.9
for both talker and predictor, and repetition penalty 1.05. Request controls:

| Talker | Predictor |
| --- | --- |
| `temperature`, `top_k`, `top_p` | `subtalker_temperature`, `subtalker_top_k`, `subtalker_top_p` |
| `greedy: true` disables sampling in both | `subtalker_dosample` can override predictor sampling |

`top_k: 0` disables that filter. `seed` controls request-local replay;
`repetition_penalty` applies to the talker's generated codec tokens.
Greedy generation can fail to reach EOS; bound diagnostic requests with
`max_new_tokens`. Read the [quality limits](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3-tts/QUALITY.md#known-limitations).

WAV is buffered so its length header is correct. To receive audio as it is
generated, request `response_format: "pcm"`:

```sh
curl -N http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","voice":"narrator","input":"Hello from Gufo.","response_format":"pcm"}' \
  --output speech.pcm
```

PCM is signed little-endian 16-bit mono at 24 kHz. The first chunk is sent
once 2 codec frames (160 ms of audio) are generated; the chunks then grow
through 2, 4, 6 and 10 frames to 16 frames (1.28 s), as in Gufo 0.41.0
(#1782), so playback can start early and the later, larger chunks keep up
with it. `stream_format: "sse"`
instead emits OpenAI `speech.audio.delta` events containing base64 `audio`,
then `speech.audio.done`; SSE requires PCM. This streams the same generation
as a complete-text request, without sentence splitting or a server flag.

For text arriving from an LLM, connect a WebSocket to
`/v1/audio/speech/stream` and send the vLLM-Omni speech protocol:

```jsonl
{"type":"session.config","model":"qwen3-tts","voice":"narrator","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"}
{"type":"input.text","text":"Hello from Gufo. "}
{"type":"input.text","text":"This text arrived later."}
{"type":"input.done"}
```

Each segment produces `audio.start`, binary PCM frames and `audio.done`.
`session.done` finishes the utterance; the connection accepts another one.
`session.close` closes it. Base also accepts `ref_audio`, `ref_text` and
`x_vector_only_mode` in this protocol, or a registered voice as above.

`split_granularity` defaults to `none`, buffering text until `input.done`.
`sentence` or `clause` starts generation earlier at text boundaries, independent
of packet sizes. Splitting changes future context and can change prosody; it
does not promise the same audio as synthesizing the complete text. Timestamps,
VAD and forced alignment are not loaded. Slow/disconnected consumers cancel
generation; waiting requests are bounded and cancellable.


## Verification

Both workloads of the
[A/B comparison](../../development/PARITY.md#performance-against-gufo)
(CustomVoice, VoiceDesign) gave the same audio as Gufo v0.28.1's C++ build,
and a parity test holds every variant's codes and samples to recorded
values. The checks are listed in
[Qwen3-TTS 12Hz 1.7B checks](../../development/models/qwen3-tts/CHECKS.md).
