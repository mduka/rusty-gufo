# ReDimNet2+

[ReDimNet2+](https://huggingface.co/lab260/redimnet2-plus) by LAB260 turns a
recording of a voice into 192 numbers, its print. The prints of two
recordings point the same way when the same person speaks, whatever they say:
their cosine says how alike the voices are. It is the ReDimNet2-B6 network of
ID R&D and Palabra AI, trained further for telephone codecs, noise and
reverberation: 72 log-mel bands go through six stages, each a row of
convolutions over time and frequency and a small Transformer over time, and
an attentive pooling over the whole recording.

In rusty-gufo it stands beside
[Nemotron 3 Diarization](../nemotron-3-diarization/README.md) and tells
[known speakers](../../SERVER.md#known-speakers) from strangers. The
diarization model says who talks when and gives every voice the place of the
most similar one it has heard, so a stranger can end up in a known speaker's;
the print of what was said tells the two apart. Neither Gufo nor its
extensions have the model: the port and its HIP kernels are rusty-gufo's own,
checked against the authors' network ([verification](#verification)).

## Model

| Model ID | Files | Inputs |
| --- | --- | --- |
| `redimnet2-plus` | The Hugging Face directory [`lab260/redimnet2-plus`](https://huggingface.co/lab260/redimnet2-plus/tree/8c27e7129ed1f532062e82f507c172ef70a4cfe5) | The audio of a transcription or diarization, or files to `/v1/audio/embeddings` |

| File | Repository | Size | Checked |
| --- | --- | --- | --- |
| `config.json`, `pytorch_model_fsdp.bin` (float32) | [`lab260/redimnet2-plus`](https://huggingface.co/lab260/redimnet2-plus/tree/8c27e7129ed1f532062e82f507c172ef70a4cfe5) | 0.09 GiB | Yes |

The weights aren't part of this repository. LAB260 publishes them under the
Apache 2.0 license. The file is a PyTorch checkpoint, which rusty-gufo reads
itself: it takes the tensors and runs none of the code such a file can hold.
`gufo model install redimnet2-plus` downloads these files at the checked
revision and checks their SHA-256; `--speaker-model redimnet2-plus` then names
the installed directory ([model files](../../CLI.md#model-files)).

## Use

```sh
hf download lab260/redimnet2-plus \
  --revision 8c27e7129ed1f532062e82f507c172ef70a4cfe5 \
  config.json pytorch_model_fsdp.bin \
  --local-dir models/redimnet2-plus
./target/release/gufo serve asr \
  --model models/nemotron-3.5-asr-streaming-0.6b \
  --diarization-model models/Nemotron-3-Diarization \
  --speaker-model models/redimnet2-plus
```

Requests for transcriptions and diarizations stay as they are. With the model
the server

- makes a print of every recording a voice is learned from and keeps their
  mean with the set. A recording needs half a second of clear speech;
- names a turn by the print of up to five seconds of it, in which nobody else
  talks. It has a known speaker's name when the prints have a cosine of at
  least 0.45, or 0.40 where the diarization model heard that speaker too, and
  a letter otherwise;
- lists in `known_speakers` of `/v1/audio/diarizations` only the channels
  with the voice of a known speaker, judged by up to 30 seconds of each;
- returns the print of a whole audio file from
  [`/v1/audio/embeddings`](../../SERVER.md#voice-prints), for clients that
  compare voices themselves.

## Known limits

- A turn with less than half a second of clear speech is too short for a
  print: the diarization model decides about it, as without the model.
- A known speaker who says little may go unrecognized and gets a letter. With
  clean synthetic voices that was about one in twenty utterances of one to
  six seconds; with people on a cordless headset one in twenty from 2.5 s on,
  but four in ten between 1.5 and 2.5 s and nearly all shorter ones
  ([measurements](../../development/models/redimnet2-plus/EXPERIMENTS.md)).
- A similar voice can still pass for a known one, in both measurements for
  about one in twenty utterances of strangers. The name in a transcript is
  a convenience and no proof of identity: a recording of the person passes
  too.
- The command `gufo transcribe` knows no speakers and so has no use for the
  model.
- Tested on Strix Halo (`gfx1151`) only.

## Verification

The prints follow the authors' network in float32 on the CPU: for three
recordings of 2.5 to 10 seconds the cosine of the two is above 0.99999. The
checks and their limits are listed in
[ReDimNet2+ checks](../../development/models/redimnet2-plus/CHECKS.md).
