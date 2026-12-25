# Nemotron 3 Diarization: checks

Tests (`GUFO_NEMOTRON_DIARIZATION_MODEL` names the Hugging Face directory;
[testing](../../TESTING.md)):

```sh
cargo test -p gufo-nemotron-diarization                           # CPU: configuration, speaker cache, turns
cargo test --profile gpu-test -p gufo-nemotron-diarization-kernels --features gpu   # launcher extents
GUFO_NEMOTRON_DIARIZATION_MODEL=models/Nemotron-3-Diarization \
  cargo test --profile gpu-test -p gufo-nemotron-diarization --features gpu,models
cargo test -p gufo-serve --lib speakers                           # words to speakers
cargo test -p gufo-serve --test asr_speakers                      # diarized_json over a fake model
cargo test -p gufo-serve --test known_speakers                    # known voices and diarizations over fake models
cargo test -p gufo-serve --test audio_websocket                   # realtime segments over fake models
cargo test -p gufo-realtime-voice segments                        # the segment events of a session
```

- `host`: the released checkpoint's configuration is supported and others
  are refused with the reason; the speaker cache, fed random frames and
  probabilities over eight passes, keeps the reference's rows, order and
  silence rows, before and after its compression.
- `model` (`gpu`, `models`): the probabilities of 33.5 s of audio with two
  speakers, as a whole recording and in low-latency streaming, against
  transformers (mean difference below 1e-3, none above 0.1, at most 4 of
  26,800 decisions at the threshold 0.5 on the other side); the speakers
  found are the clips' and nobody else; a stream gives the same bits in any
  split; a live stream goes on with the same bits after its rest was asked
  for; sessions started from the speakers another one heard
  (`Session::with_speakers`) give both voices the places they had there,
  alone and in any order, and leave that state as it is; voices heard as a
  whole recording are known to live streams and other recordings, from a
  second of speech; audio shorter than a frame, silence and cancellation.
- `speakers` and `asr_speakers` (gufo-serve): which speaker a word gets,
  where segments split, which formats run the model, the buffered and
  streamed answers, silence, failures and the refusal of a model without
  word times. In 200 random conversations the segments a live item sends
  bit by bit are those of the whole item, and none is taken back.
- `audio_websocket` and `segments`: which segments come before the commit
  and which after it, labels and ids over several items of a connection,
  items transcribed after their commit, and a session that goes on without
  speakers when the diarization model fails; a session with known voices,
  one that has more speakers than the model has places, and `speakers.clear`
  with the same set, another, a deleted one and none, between items and
  within one.
- `known_speakers`: learning, listing and deleting sets, recordings that are
  refused and why, the probabilities of a diarization with a set, with the
  recordings in the request and without, names in buffered and streamed
  transcripts, and a server without a diarization model.
- The kernel crate's extents test probes every launcher of `launch.toml`.

## The reference

There is no C++ implementation in Gufo or its extensions. The reference is
Hugging Face transformers 5.27.1,
`Nemotron3DiarizationForAudioFrameClassification` with its feature extractor,
in float32 on the CPU, on `nvidia/Nemotron-3-Diarization` at `52a43267`;
`src/models/nemotron_diarization/tools/reference/golden.py` records the
fixture. The GPU model multiplies with float16 operands and float32 sums, so
its probabilities are close to the reference's and not equal to them; its
own are the same bits in every run.

## Results

December 24, 2026, on gfx1151. The tests above pass. Over HTTP
(`gufo serve asr` with Nemotron 3.5 ASR and `response_format=diarized_json`),
on the repository's English and German clips put one after the other:

- 33.5 s with four turns: two speakers, all 7 segments with the right one,
  the streamed segments equal to the buffered ones.
- 603.4 s with the same two voices: two speakers, all 131 segments with the
  right one.
- The transcript's text is the one without a diarization model, and
  `verbose_json` names no speakers.
- With Qwen3-ASR `gufo serve asr --diarization-model` refuses to start, as
  that model times no words.

Over `/v1/realtime`, the 33.5 s recording:

- Fed as one utterance at twice real time: two speakers, all 8 segments with
  the right one, 7 of them before the commit, 1.3 to 3.2 s of audio after
  their last word. The transcript is the one without a diarization model.
- As four utterances and with server turn detection (five turns, three of
  them with both voices), live and transcribed after the commit (`language`
  `de`): both voices keep their labels in every turn.
- `gufo transcribe --live` prints the same segments.

Known voices, December 25, 2026, over HTTP with three voices of Qwen3-TTS,
each learned from two recordings, about 20 s together:

- Single utterances of 0.8 to 6 s: all 18 of known voices right; 13 of 36 of
  others had a known voice's channel, which prints of the voices prevent
  ([ReDimNet2+](../redimnet2-plus/CHECKS.md)).
- In a realtime session the known voices keep their names after 18 strangers
  and after `speakers.clear`, which takes less than a millisecond; with
  another set the voice it lacks has a letter, and without a set all have.
- 64 sets take 26 MB of host memory; a 65th is refused.

Not checked: people talking at the same time, and
recordings with noise or distant microphones. The clips have two clean
voices with pauses between the turns.
