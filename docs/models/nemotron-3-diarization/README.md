# Nemotron 3 Diarization

[Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
is NVIDIA's speaker diarization model: for every 10 ms of a recording it
gives the probability that each of up to eight speakers talks, the speakers
in the order they are first heard. It turns 16 kHz audio into the same
128-band log-mel features as Nemotron 3.5 ASR, stacks eight of them to one
row per 80 ms and runs 31 Transformer layers over a window: a cache of the
speakers' clearest rows, the last rows heard and the new ones with some
audio after them. A convolution brings the rows back to 10 ms.

In rusty-gufo it stands beside a speech recognition model and says who speaks
each word of a transcript. Neither Gufo nor its extensions have it: the port
and its HIP kernels are rusty-gufo's own, checked against Hugging Face
transformers ([verification](#verification)).

## Model

| Model ID | Files | Inputs |
| --- | --- | --- |
| `nemotron-3-diarization` | The Hugging Face directory [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) | The audio of a transcription |

| File | Repository | Size | Checked |
| --- | --- | --- | --- |
| `config.json`, `processor_config.json`, `model.safetensors` (float32) | [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization/tree/52a432672732425e4c19765b9fec9b5810e6f4ba) | 0.37 GiB | Yes |
| The `.nemo` archive | the same | | Not supported |

The weights aren't part of this repository. NVIDIA publishes them under the
[OpenMDW-1.1](https://openmdw.ai/license/1-1/) license.
`gufo model install nemotron-3-diarization` downloads these files at the
checked revision and checks their SHA-256; `--diarization-model
nemotron-3-diarization` then names the installed directory
([model files](../../CLI.md#model-files)).

## Use

```sh
hf download nvidia/Nemotron-3-Diarization \
  --revision 52a432672732425e4c19765b9fec9b5810e6f4ba \
  config.json processor_config.json model.safetensors \
  --local-dir models/Nemotron-3-Diarization
./target/release/gufo serve asr \
  --model models/nemotron-3.5-asr-streaming-0.6b \
  --diarization-model models/Nemotron-3-Diarization
curl -s localhost:8080/v1/audio/transcriptions \
  -F file=@meeting.wav -F response_format=diarized_json
```

`gufo transcribe --diarization-model DIR` prints a line per turn,
`A: ...`, and `--format json` reports the labelled words and segments; with
`--live` the segments come while the recording is fed. Realtime sessions
(`/v1/realtime?intent=transcription`) send each segment with its speaker as
an event ([server](../../SERVER.md#other-model-services)).

- The speech recognition model has to time its words, so the option works with
  [Nemotron 3.5 ASR](../nemotron-3.5-asr/README.md) and is refused with
  Qwen3-ASR.
- Speakers are anonymous: `A` is the first to say a word, `B` the second and
  so on. The labels hold within one recording or one realtime connection.
- The server can learn voices from recordings and then use their names, in
  transcripts, in realtime sessions and to say who talks in a single
  utterance ([known speakers](../../SERVER.md#known-speakers)). A stranger
  can get a known speaker's name;
  [ReDimNet2+](../redimnet2-plus/README.md) beside the model prevents most of
  that.
- Each word goes to one speaker, the likeliest given its neighbours, so that a
  short doubt inside a sentence does not change the speaker. A segment ends
  with a sentence, a pause of two seconds or a change of the speaker.
- The model runs over whole recordings, 27 s of new audio at a time, after
  the transcription, for `response_format=diarized_json` only.
- Realtime sessions and `--live` use the model's low-latency windows: 0.72 s
  of new audio at a time, decided at most 1.04 s after it is heard. A
  segment is reported once the next one has begun, or with the end of the
  utterance, and doesn't change afterwards.

## Known limits

- **Speech at the same time:** the diarization model hears both speakers, but
  the transcript is one stream of words, so one of them gets the words that
  were recognized and what the other said may be missing.
- In realtime sessions the first words of a voice are judged before the
  model has heard more of it, so a recording labelled as a whole can differ.
- At most eight speakers, known ones included; the model gives a ninth the
  place of another. What it keeps of them does not grow: 21 s of their
  clearest speech together, however long a session lasts. A session that
  stays open long should
  [clear its speakers](../../SERVER.md#clearing-the-speakers-of-a-session)
  now and then.
- Tested on Strix Halo (`gfx1151`) only.

## Verification

The probabilities follow transformers' in float32 on the CPU, for a whole
recording and in low-latency streaming, and the speaker cache keeps the same
rows. The checks and their limits are listed in
[Nemotron 3 Diarization checks](../../development/models/nemotron-3-diarization/CHECKS.md).
