# TitaNet Large

[TitaNet Large](https://huggingface.co/nvidia/speakerverification_en_titanet_large)
by NVIDIA turns a recording of a voice into 192 numbers, its print. The
prints of two recordings point the same way when the same person speaks,
whatever they say: their cosine says how alike the voices are. 80 log-mel
bands go through five blocks of convolutions over time, each with a gate per
channel that hears the whole recording, and an attentive pooling over all of
it: 23 million parameters, trained on English speech from telephones,
interviews and audiobooks.

In rusty-gufo it is the alternative to
[ReDimNet2+](../redimnet2-plus/README.md) beside
[Nemotron 3 Diarization](../nemotron-3-diarization/README.md): the diarization
model says who talks when, and the print of what was said tells
[known speakers](../../SERVER.md#known-speakers) from strangers. A server
loads one of the two. Neither Gufo nor its extensions have the model: the
port and its HIP kernels are rusty-gufo's own, checked against NVIDIA NeMo
([verification](#verification)).

## Model

| Model ID | Files | Inputs |
| --- | --- | --- |
| `titanet-large` | The Hugging Face directory [`nvidia/speakerverification_en_titanet_large`](https://huggingface.co/nvidia/speakerverification_en_titanet_large/tree/0dc382f40121a5fbd34db10a2bb04d826c2be6a8) | The audio of a transcription or diarization, or files to `/v1/audio/embeddings` |

| File | Repository | Size | Checked |
| --- | --- | --- | --- |
| `speakerverification_en_titanet_large.nemo` (float32) | [`nvidia/speakerverification_en_titanet_large`](https://huggingface.co/nvidia/speakerverification_en_titanet_large/tree/0dc382f40121a5fbd34db10a2bb04d826c2be6a8) | 0.09 GiB | Yes |

The weights aren't part of this repository. NVIDIA publishes them under
CC-BY-4.0, which asks for attribution. The file is NeMo's archive of a
configuration and a PyTorch checkpoint, which rusty-gufo reads itself: it
takes the tensors and runs none of the code such a file can hold. ONNX
exports of the model are not supported. `gufo model install titanet-large`
downloads the file at the checked revision and checks its SHA-256;
`--speaker-model titanet-large` then names the installed directory
([model files](../../CLI.md#model-files)).

## Use

```sh
hf download nvidia/speakerverification_en_titanet_large \
  --revision 0dc382f40121a5fbd34db10a2bb04d826c2be6a8 \
  speakerverification_en_titanet_large.nemo \
  --local-dir models/titanet-large
./target/release/gufo serve asr \
  --model models/nemotron-3.5-asr-streaming-0.6b \
  --diarization-model models/Nemotron-3-Diarization \
  --speaker-model models/titanet-large
```

The server tells the two models apart by the directory's files. It uses
TitaNet Large in the same places as ReDimNet2+
([use](../redimnet2-plus/README.md#use)), with a threshold of its own. The
prints of the two models cannot be compared with each other: a client that
keeps prints makes them anew after a change of the model.

## Known limits

- Beside the limits of [ReDimNet2+](../redimnet2-plus/README.md#known-limits),
  which hold here too, it was slightly worse on the same clean synthetic
  voices: it named 93 instead of 94 of 100 utterances of known speakers right
  and 5.4 instead of 4.6 of 100 by strangers wrong
  ([measurements](../../development/models/titanet-large/EXPERIMENTS.md)). It
  is less often deceived by a known voice that is played faster or slower.
- It was trained on English. The measurements here are with German.
- Tested on Strix Halo (`gfx1151`) only.

## Verification

The prints follow NVIDIA's network in float32 on the CPU: for three recordings
of 2.5 to 10 seconds the cosine of the two is above 0.99999. The checks and
their limits are listed in
[TitaNet Large checks](../../development/models/titanet-large/CHECKS.md).
