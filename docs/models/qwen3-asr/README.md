# Qwen3-ASR 1.7B

Native BF16 safetensors speech recognition on gfx1151. The 1.7B checkpoint is
supported; 0.6B, forced alignment and audio GGUFs are unsupported. Python runs
only offline reference checks. Generation is deterministic greedy decoding.

Speed: [performance](../../PERFORMANCE.md#qwen3-asr) · Quality:
[Gufo's quality report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3-asr/QUALITY.md),
which applies because the transcriptions are Gufo's ([verification](#verification)).

```sh
./target/release/gufo model install qwen3-asr
./target/release/gufo transcribe --model qwen3-asr --audio speech.wav
./target/release/gufo serve asr --model qwen3-asr
```

`gufo model install` fetches the checkpoint at the checked revision
(`7278e1e7`) and verifies each file's SHA-256 ([model files](../../CLI.md#model-files)).
`hf download Qwen/Qwen3-ASR-1.7B --revision
7278e1e70fe206f11671096ffdd38061171dd6e5 --local-dir models/Qwen3-ASR-1.7B`
gives the same directory to pass as `--model`.

```sh
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F model=qwen3-asr-1.7b -F response_format=json
```

Inputs: WAV, FLAC, MP3, Ogg (Vorbis or Opus), WebM (Vorbis or Opus, as
browsers record), M4A/MP4 (AAC, ALAC or Opus; Signal and iPhone voice notes
are M4A) and raw AAC (ADTS) files, up to eight channels and 192 kHz. M4A
plays its edit list, so the encoder's priming and padding are dropped as
FFmpeg drops them. HE-AAC files decode their AAC-LC core only, and AAC with
more than two channels isn't supported. PCM16/24/32 and float32 WAV go
through Gufo's strict WAV reader exactly as before the other formats were
accepted; the other inputs through the shared audio decoder, mixed to mono
while decoding. The frontend mixes to mono and uses windowed-sinc resampling
to 16 kHz; the server decodes and resamples uploads the same way for every
ASR model before Qwen3-ASR sees them. A recording can be up to 30 minutes
long; HTTP request-byte limits and the CLI's 256-MiB input limit still apply.
The server answers an upload it cannot decode with 400 `invalid_audio_input`.
`GET /metrics` returns Prometheus `gufo_asr_*` metrics: requests by outcome,
audio seconds transcribed, request latency, real-time factor, requests in
flight and open live sessions ([metrics](../../SERVER.md#metrics)).
HTTP supports `json`, `text`, `verbose_json` and `diarized_json` (without
speaker labels: a transcript reports `diarization_status: unavailable`, and
`--diarization-model` needs a model that times words),
optional `language` and `prompt`, and temperature zero. Long recordings are
split at low-energy boundaries
within the configured context capacity, then transcribed and merged. CLI
`--max-tokens` and HTTP `max_tokens` limit output **per chunk**; increasing the
recording length does not require increasing model capacity.

## Streaming

For an uploaded file, add `-F stream=true -F response_format=json`. The server
emits OpenAI `transcript.text.delta` events while decoding, followed by
`transcript.text.done`. This retains the same transcript as buffered execution.

For microphone input, connect a WebSocket to `/v1/realtime?intent=transcription`:

```jsonl
{"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"qwen3-asr-1.7b","language":"en"},"turn_detection":null}}}}
{"type":"input_audio_buffer.append","audio":"<base64 PCM16 audio>"}
{"type":"input_audio_buffer.commit"}
```

Send mono PCM16 at 24 kHz; the server resamples to 16 kHz. Append messages can arrive
continuously. Commit an utterance when it is complete;
`input_audio_buffer.clear` discards uncommitted audio. Each buffer is limited
to 120 seconds, with a 100-ms minimum for commit, and further utterances
reuse the connection.

Text arrives while you speak: `conversation.item.input_audio_transcription.delta`
events carry each word once two decodes of the growing utterance agree on it,
so they can come before `input_audio_buffer.committed` and the identified
conversation item. The rest follows the commit, then `.completed` with the
whole transcript. An utterance longer than one piece is split where a file
would be split, and the text near a split is sent once the split is made. A
word already sent isn't revised, so the transcript can differ slightly from
transcribing the same audio as a file. With a `prompt`, or a `language` other
than English, each utterance is transcribed after its commit instead.
`gufo transcribe --live` streams a file the same way. Qwen3-ASR returns no
timestamps and does no forced alignment.

The client commits the turns, or the server finds them with
`turn_detection: {"type":"server_vad"}` in `session.update`
([server](../../SERVER.md#other-model-services)), which commits each turn after its
trailing silence.

Up to four requests prepare audio at the same time. The GPU decodes up to
eight pieces together, from different requests or from one long recording,
and each piece's text is the same as when it runs alone. Each extra piece
decoded at once holds up to 224 MiB of GPU memory at the default `--context`
(1024), freed when the server goes idle. Cancelling a request removes its
queued pieces. `--context` controls capacity per chunk; `--served-model-name`
sets the public model ID. TTS runs separately with `gufo serve tts`.
See [server limits](../../SERVER.md) and [quality gaps](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3-asr/QUALITY.md).


## Verification

The transcriptions equal those of Gufo v0.28.1's C++ build in the
[A/B comparison](../../development/PARITY.md#performance-against-gufo), and
the tests check the front end and transcription against fixtures from the C++
engine and the official Qwen3-ASR runtime. The checks are listed in
[Qwen3-ASR 1.7B checks](../../development/models/qwen3-asr/CHECKS.md).
