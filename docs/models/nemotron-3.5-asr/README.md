# Nemotron 3.5 ASR Streaming 0.6B

[Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
is NVIDIA's multilingual streaming speech recognition model (40 languages,
punctuation and capitalization). The encoder turns 16 kHz audio into
128-band log-mel features, subsamples them eight times to one frame per
80 ms and runs 24 cache-aware FastConformer layers whose attention sees 56
frames back and a fixed lookahead of 0, 3, 6 or 13 frames ahead. The audio
is encoded in chunks of lookahead + 1 frames; each chunk reuses the cached
attention keys and convolution states of the ones before it, so a chunk is
never computed twice. A one-hot language prompt (a locale or automatic
detection) is projected into the encoder output, and an RNN-T prediction
network (two LSTM layers) and joint network emit the text greedily, up to
ten tokens per frame.

rusty-gufo runs it with the HIP kernels of the
[Nemotron ASR extension for Gufo](https://github.com/gufo-extensions/nemotron_asr)
(C++, commit `c256b69`, version 0.1.2) and its own host code
([verification](#verification)). Every matrix product, the attention's
included, runs on the matrix cores with float16 operands and float32 sums;
the subsampling's and the prompt projector's activations are float16 too
(saturated at 65504), while the encoder's activations, norms, caches and
the LSTM state stay float32 (1.5 GB of GPU memory in all).

Speed: [performance](../../PERFORMANCE.md#nemotron-35-asr) · Quality: [the extension's
quality report](https://github.com/gufo-extensions/nemotron_asr/blob/c256b69/docs/models/nemotron-3.5-asr/QUALITY.md).

## Model

| Model ID | Files | Inputs |
| --- | --- | --- |
| `nemotron-3.5-asr-streaming-0.6b` | The Hugging Face directory [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/ea30d66debe3740a08b573244286791d423d6b3e) | WAV, FLAC, MP3, Ogg, WebM and M4A uploads, PCM from the realtime WebSocket |

| File | Repository | Size | Checked |
| --- | --- | --- | --- |
| `config.json`, `processor_config.json`, `tokenizer.json`, `model.safetensors` (float32) | [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/ea30d66debe3740a08b573244286791d423d6b3e) | 2.38 GiB | Yes |
| `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf`, the `.nemo` archive | the same | | Not supported |

The weights aren't part of this repository. NVIDIA publishes them under the
[OpenMDW-1.1](https://openmdw.ai/license/1-1/) license.
`gufo model install nemotron-3.5-asr` downloads these four files at the
checked revision and checks their SHA-256; `--model nemotron-3.5-asr` then
names the installed directory ([model files](../../CLI.md#model-files)).

## Use

```sh
hf download nvidia/nemotron-3.5-asr-streaming-0.6b \
  --revision ea30d66debe3740a08b573244286791d423d6b3e \
  config.json processor_config.json tokenizer.json model.safetensors \
  --local-dir models/nemotron-3.5-asr-streaming-0.6b
./target/release/gufo serve asr --model models/nemotron-3.5-asr-streaming-0.6b
curl -s localhost:8080/v1/audio/transcriptions -F file=@talk.wav -F language=de
```

`gufo serve asr` and `gufo transcribe` recognize the directory by its
`config.json` and `processor_config.json`; the same commands run Qwen3-ASR.
`gufo transcribe --live talk.wav` feeds the recording in 100 ms pieces to a
live transcription and prints the text as it arrives.

- `language` takes a code (`de`), a locale (`de-DE`), an English name
  (`German`) or nothing for automatic detection; other values are rejected.
  `verbose_json` reports the detected language.
- `verbose_json` gives the times of the words and of the segments, which are
  sentences, also ended by a pause of two seconds
  (`timestamp_granularities[]` selects one kind). A word lasts from the
  encoder frame that emitted its first token to the end of its last token's,
  in steps of 80 ms. The Gufo extension reports no times.
- `response_format=diarized_json`, realtime sessions and `gufo transcribe`
  label the segments with speakers when `--diarization-model` names
  [Nemotron 3 Diarization](../nemotron-3-diarization/README.md).
- The server decodes uploads as for every ASR model, as Gufo does: WAV,
  FLAC, MP3, Ogg (Vorbis or Opus), WebM (Vorbis or Opus), M4A/MP4 (AAC, ALAC
  or Opus) or raw AAC with up to eight channels, 192 kHz and 30 minutes,
  mixed to mono and resampled to 16 kHz with the windowed-sinc resampler
  Qwen3-ASR uses. `gufo transcribe` decodes the file as the extension does:
  WAV (integer PCM, float, A-law, µ-law, IMA or Microsoft ADPCM), FLAC, MP3
  (MPEG audio layers I to III), Ogg or WebM (Vorbis or Opus), M4A/MP4 (AAC,
  ALAC or Opus) or raw AAC at any sample rate with up to eight channels and
  four hours, through Gufo's audio decoder and resampler. Recordings are
  transcribed at the widest lookahead (1.12 s), the most accurate, in passes
  of up to 16 chunks (18 s of audio). The server accepts request bodies up
  to 128 MiB by default, about an hour of 16 kHz mono 16-bit WAV; raise
  `--max-request-bytes` for larger uploads.
- `stream=true` sends the text pass by pass, in passes of about 4.5 s of
  audio.
- `prompt` is ignored: the model has no text context. `max_tokens` has no
  effect, and `temperature` must be 0 (decoding is greedy).
- The end of an utterance is transcribed as the reference's offline
  transcription ends it: the last chunk holds only the frames that exist, so
  the last sentence keeps its punctuation.
- The realtime WebSocket (`GET /v1/realtime?intent=transcription`,
  [Qwen3-ASR's streaming examples](../qwen3-asr/README.md#streaming))
  transcribes live: text deltas arrive while audio is appended, every
  0.56 s by default ([delay](#delay-of-live-transcription); passes of up to
  4.5 s), with automatic language detection; the commit ends the utterance
  with its last deltas and the transcript. The 24 kHz audio is resampled with the extension's streaming
  resampler, the same samples in any split. Sessions with another language
  or a `prompt` are transcribed after each commit instead, at lookahead 13
  (24 kHz resampled by the server's windowed-sinc resampler, Qwen3-ASR's
  front end), as in Gufo. `turn_detection: {"type": "server_vad"}` lets the
  server find and commit the turns ([server](../../SERVER.md#other-model-services)).

## Delay of live transcription

A live transcription hears a chunk of audio in full before it writes the
chunk's text, and the longer the chunk, the more the model knows of what
follows a word. rusty-gufo lets the server, a session and `gufo transcribe`
choose the length, in the levels of OpenAI's `delay`; Gufo's is always 0.56 s.

| Level | Chunk | Lookahead | Word error rate, German | Average, 19 locales |
| --- | ---: | ---: | ---: | ---: |
| `minimal` | 0.08 s | 0 | 9.90% | 11.14% |
| `low` | 0.32 s | 3 | 8.87% | 10.05% |
| `medium` (default) | 0.56 s | 6 | 8.58% | 9.63% |
| `high`, `xhigh` | 1.12 s | 13 | 8.22% | 9.21% |

The error rates are NVIDIA's, from the
[model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
(FLEURS, automatic language detection, the locales it calls
transcription-ready), not measured with rusty-gufo.

- `gufo serve asr --live-delay high` sets the level of the sessions that
  name none.
- A realtime session names its own with
  `{"type":"session.update","session":{"audio":{"input":{"transcription":{"delay":"high"}}}}}`,
  before the first audio of an utterance ([server](../../SERVER.md#other-model-services)).
- `gufo transcribe --live --live-delay high talk.wav` does the same for one
  recording.

The chunk delays the deltas while someone speaks. The end of an utterance
doesn't wait for a full chunk, so the transcript follows the commit about as
soon at every level. Uploads, and sessions transcribed after the commit,
always use the longest chunk.

## Known limits

- **Live sessions:** the language is detected; a session language other than
  English, or a prompt, turns live transcription off, as in Gufo. Each
  utterance holds at most 120 seconds.
- Word times are those of the decoder, not of an aligner: they are exact to
  a frame of 80 ms at best.
- Encoder passes of concurrent requests take turns on the GPU in arrival
  order.
- Tested on Strix Halo (`gfx1151`) only.

## Verification

The token IDs, the log-mel features and every checked activation equal
those of the extension's C++ build bit for bit: the features of both test
clips, the encoder's chunks, the prediction and joint networks, and 16
offline transcriptions (two clips, the clip's language and automatic
detection, four lookaheads). Over HTTP, rusty-gufo and Gufo 0.34.0 with the
extension answer WAV uploads identically, buffered and streamed, also for a
48 kHz stereo recording; both clips as FLAC, MP3 and Ogg Vorbis transcribe
to the extension's text, and the decoder gives Gufo's samples bit for bit for
every format it reads. Live realtime sessions send the extension's text
deltas push by push, with server turn detection too, and `gufo transcribe
--live` prints its text; the streaming resampler gives its samples bit for
bit. Against transformers in float32, the tests keep the
extension's limits and its 16/16 identical transcriptions. The speed matches
the C++ build's. The checks are listed in
[Nemotron 3.5 ASR checks](../../development/models/nemotron-3.5-asr/CHECKS.md).
