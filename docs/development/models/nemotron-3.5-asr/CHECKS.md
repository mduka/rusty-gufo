# Nemotron 3.5 ASR: checks

Tests (`GUFO_NEMOTRON_ASR_MODEL` names the Hugging Face directory;
[testing](../../TESTING.md)):

```sh
cargo test -p gufo-nemotron-asr                                   # CPU: configuration, languages, transcripts, features
cargo test --profile gpu-test -p gufo-nemotron-asr-kernels --features gpu   # launcher extents
GUFO_NEMOTRON_ASR_MODEL=models/nemotron-3.5-asr-streaming-0.6b \
  cargo test --profile gpu-test -p gufo-nemotron-asr --features gpu,models
cargo test --profile gpu-test -p gufo-serve --test audio_websocket   # realtime: server_vad, live sessions (fake stream)
GUFO_NEMOTRON_ASR_MODEL=models/nemotron-3.5-asr-streaming-0.6b \
  cargo test --profile gpu-test -p gufo --features gpu --test transcribe
```

The tests are those of the extension, plus a bit-for-bit comparison with
its C++ build:

- `host`: the configuration parser, the language prompts, the transcript
  cleaning and the live sessions' resampler (lengths, any split, a tone's
  amplitude and phase, and its output against the C++ resampler's by hash:
  a tone from 24, 44.1 and 8 kHz, both clips to 24 kHz and back); with
  `models`, the released checkpoint's configuration.
- `features`: the log-mel front end against transformers' feature extractor
  (`golden.safetensors`), every frame of both clips, the audio pushed in
  pieces of 1 and 997 samples and whole, within 1e-4 of the range (5.9e-4
  of 16.6, as in the extension's report); every split gives the same bits.
- `tokenizer` (`models`): the 16 reference runs' token IDs to raw and clean
  transcripts.
- `model` (`gpu`, `models`): the encoder outputs of the first three chunks
  (subsampled and encoder output within 2e-3, projection within 1e-2: the
  subsampling's activations and every matrix are float16), the
  prediction network's start state (5e-4) and the joint's first logits
  (2e-3) against transformers in float32; the token IDs, transcripts, chunk
  and frame counts of all 16 reference runs (both clips, the clip's language
  and automatic detection, lookaheads 0, 3, 6 and 13) with the audio pushed
  in random pieces; and the same encoder outputs, logits and start state,
  and every run's token IDs and the prediction network's final output,
  against the C++ build bit for bit (each clip pushed at once). Live
  sessions as the C++ runner test checks them (16 and 24 kHz in random
  pieces: the deltas add up to the transcript, at 16 kHz the reference's
  lookahead-6 automatic run; at each level of `--live-delay` the reference's
  automatic run at that lookahead), and their text deltas push by push against
  Gufo 0.34.0's realtime WebSocket with the extension
  (`live_reference.json`: `english.wav` in pieces of 100 and 500 ms,
  `german.wav` in pieces of 37 ms, at 24 kHz).
- `audio_websocket` (gufo-serve): the voice activity detector (the C++
  test's cases without the guard of spoken conversations); live sessions
  against a fake stream (the session is gufo-realtime-voice's, Gufo
  0.39.0's): `turn_detection` settings and their errors, deltas
  while appending, the commit's last delta and transcript, clear, the delay
  of the session and of the server and its errors,
  `server_vad` committing a turn and dropping a 140 ms burst as noise, and
  another language falling back to transcription after the commit.
- `transcribe` (gufo, `gpu`): `gufo transcribe` on `english.wav`, offline
  (the C++ report's text, language and counts) and `--live` as text and
  JSON report.
- The kernel crate's extents test probes every launcher of `launch.toml`.

## The reference

The reference is the C++ extension
[gufo-extensions/nemotron_asr](https://github.com/gufo-extensions/nemotron_asr)
at commit `c256b69` (version 0.1.2: float16 subsampling and projections,
matrix-core attention over groups of chunks, position reads kept inside the
table), built into Gufo 0.34.0 (`2845939b`) with ROCm 10.1
(the `gpu-test` preset) and run on ROCm 10.1's runtime libraries. Two
development tools on top of it write its outputs as raw float32: one for the
decoded samples, the mel filters and the features of both clips, one for
the model's outputs, which
`src/models/nemotron_asr/tools/reference/pack_cxx_reference.py` packs into
`tests/fixtures/cxx_reference.safetensors`. Two runs of the C++ tool in
separate processes gave the same bytes.

| Case | Result |
| --- | --- |
| Decoded samples, mel filters, features of both clips (pushed in pieces of 997 samples, then ended) | Identical bytes |
| Encoder: subsampled, encoder and projected outputs of three chunks, both clips, lookahead 13 | Identical |
| Prediction network's start state, joint logits of the first frame | Identical |
| 16 transcriptions (both clips, two language settings, four lookaheads): token IDs and the prediction network's final output | Identical |
| `gufo serve asr` against Gufo 0.34.0's: `english.wav` (JSON), `german.wav` with `language=de` (`verbose_json`) and `language=German` (text), `english.wav` streamed, a 48 kHz stereo copy of `english.wav` (mixing and resampling), an unknown language | Identical responses, streamed deltas and error |
| `nemotron_asr_transcribe` against `examples/transcribe.rs`: both clips as WAV, FLAC, MP3 and Ogg Vorbis at 16 kHz (made with FFmpeg 8.0.1) | Identical text, language and token counts |
| Upload decoding (`gufo-audio-decode`) against Gufo 0.34.0's `core::DecodeAudio` and `core::Resample`: every codec it reads, mixed down and resampled to 16 kHz ([`cpp_parity.rs`](../../../../src/formats/audio_decode/tests/cpp_parity.rs)) | Identical samples |
| The live sessions' resampler against `resampler.cpp` (`tools/reference/resample_clips.cpp`, built with Gufo's flags): a tone from 24, 44.1 and 8 kHz, both clips to 24 kHz and back in pieces | Identical samples |
| `/v1/realtime?intent=transcription` against Gufo 0.34.0's with the extension, nine sessions recorded push by push (`tools/reference/realtime_reference.py`): live without a language and with `English`, in pieces of 37, 100 and 500 ms; `language=de` and a `prompt`, transcribed after the commit; `server_vad` with default and tuned settings over both clips with pauses, live and with `language=de` | Identical events: each push's deltas, the VAD events and their times, commits and transcripts |
| The same nine sessions after the transcription protocol moved to Gufo 0.39.0's gufo-realtime-voice (#1519) against the build before it, both clips made 24 kHz by FFmpeg | Identical events and `transcription_complete` log lines |
| `gufo serve asr` uploads after serve decodes and resamples them for every model (#1419) against the build before it: `english.wav` (JSON), its 48 kHz stereo copy and an MP3 of it, `german.wav` with `language=de` and streamed | Identical transcripts; an undecodable upload now returns 400 `invalid_audio_input` instead of 500 `transcription_failed`, as in Gufo 0.39.0 |
| `gufo transcribe --live` (text and JSON) on both clips at 16 kHz, `english.wav` at 24 kHz mono and 48 kHz stereo float, `german.wav` at 44.1 kHz; `gufo transcribe --format json` on both clips | Identical text; identical reports apart from timings (and `generated_ids`, which only rusty-gufo's had then) |
| `gufo transcribe --format json` on both clips against Gufo v0.43.0's release binary (`gufo.transcription.v1`, #1869), after rusty-gufo's report dropped `generated_ids` | No field differs apart from timings |

Speed: the extension's development driver (`nemotron_asr_transcribe`)
against `examples/transcribe.rs` built with `--release`, the same model,
alternating rounds under `machine-lock perf` (Balanced profile), medians of
the repeated runs:

| Audio | C++ | Rust |
| --- | ---: | ---: |
| `english.wav`, 10.08 s | 22.5 ms | 22.1 ms |
| The same at lookahead 0 (127 chunks of one frame) | 22.2 ms | 21.8 ms |
| 308.7 s recording (the two clips with 1 s pauses, repeated) | 0.519 s | 0.510 s |
| The same, pushed in pieces of 560 ms | 3.03 s | 3.02 s |

The encoder takes the same time on both; the decoder is 2 to 6 % faster in
Rust and the features 5 to 8 % faster at the same position in a round
(the CPU's clock falls during a round in both builds, which blurs the
medians of the features). The C++ side is the `gpu-test` build
(RelWithDebInfo); its kernels carry the extension's `-O3`, as the Rust
build's do. Over HTTP (version 0.1.1), with both servers up and the
requests alternating, the 10 s clip took 24.2 ms in C++ and 23.4 ms in
Rust and the 308.7 s recording the same (median ratio of the pairs 1.002);
separate rounds of ten requests each drift by up to 15 % as the machine
warms.

Version 0.1.1 was first published as `0823ee4`, which this port followed
at first, then amended to `d3c4e4c`: attention blocks take as many whole
chunks as fit in 16 queries (lookaheads 0, 3 and 6), chunks may exceed 16
frames, float16 activations saturate, and the prompt projector's second
product writes float16 directly. At lookaheads 0 and 3 its groups of 16
queries read up to two rows before and after the position table (sized
for chunks of 14 frames); the C++ model tool faulted on it while
`model_test` passed. Version 0.1.2 (`c256b69`) clamps those reads, whose
terms are never used. Every output compared here is the same at `0823ee4`
and `c256b69`, and the 10 s clip and the recording took the same time.
The extents test probes the grouped chunks and chunks of 28 frames.

Before version 0.1.1 (`d54c7da`: float32 subsampling and projections through
`hipblasSgemm`, attention on the vector units) the same comparison gave
25.0 against 24.6 ms and 0.630 against 0.625 s, bit-identical as well.

```sh
cargo run --release -p gufo-nemotron-asr --example transcribe -- \
  MODEL AUDIO [--language L] [--lookahead N] [--repeat N] [--push MS]
```

## Not covered

The live sessions' speed was not measured against C++ (`gufo transcribe
--live` reports the slowest piece's delay: about 11 ms on both sides for
100 ms pieces, on a busy machine). Concurrent requests were
not compared beyond the FIFO gate between their encoder passes. Gufo's
functional ASR suite did not run against rusty-gufo.

The extension's quality report (word error rates, the float32 comparison),
its benchmarks against audio.cpp and its reference script are in
[gufo-extensions/nemotron_asr](https://github.com/gufo-extensions/nemotron_asr/tree/c256b69/docs/models/nemotron-3.5-asr).
