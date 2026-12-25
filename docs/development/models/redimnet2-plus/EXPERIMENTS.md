# ReDimNet2+ experiments

## When a voice is a known speaker's

December 25, 2026. Seven realtime-like sessions (`low_latency`), each with
three known voices of the nine of Qwen3-TTS, learned from about 20 s each. After
0, 6 and 24 turns of strangers, each followed by one of a known speaker,
every voice said six utterances of 0.8 to 6 s: 378 by known speakers, 2268
by others, who are the other six voices at three speeds. A print is made of
the frames in which only the utterance's channel talks. "Same channel" is
what counts beside the cosine when the diarization model heard that known
speaker too.

| Rule | Known speakers named right | Named as another | Strangers with a known name |
| --- | --- | --- | --- |
| Diarization model alone | 97.4 % | 1.9 % | 18.9 % |
| Cosine 0.35 | 97.6 % | 0.3 % | 18.3 % |
| Cosine 0.40 | 94.7 % | 0.3 % | 7.5 % |
| Cosine 0.40, same channel 0.10 | 98.4 % | 0.8 % | 12.9 % |
| Cosine 0.45 | 87.8 % | 0.3 % | 3.9 % |
| **Cosine 0.45, same channel 0.05** | **94.2 %** | **0.3 %** | **4.6 %** |
| Cosine 0.45, same channel 0.10 | 96.6 % | 0.3 % | 7.4 % |

The rule chosen loses 3 of 100 utterances of known speakers and keeps three
quarters of the strangers' from getting a name. Of the 4.6 %, 2.7 are
utterances with less than half a second of clear speech, which the
diarization model decides alone.

- **Starting without the known speakers in the diarization model**, so that
  prints alone name them, would allow more than eight. It named 85.4 % right
  at 0.45 (91.8 % at 0.40) and 1.3 % of the strangers wrong (4.9 %). As the
  session hears more voices, known speakers no longer have a channel of their
  own and their utterances get worse: 96.0, 90.5 and 88.9 % at 0.40 after 0,
  6 and 24 strangers. Not taken.
- **A threshold that rises with the length** (0.40 below 2 s, 0.45 above, same
  channel 0.05) named 97.1 % right and 7.7 % of the strangers wrong, about
  what 0.45 with 0.10 gives.
- **A known voice played faster or slower** by a sixth passes for the speaker
  in 35 % of the utterances, by the diarization model alone in 23 %. A print
  is made to survive such changes; this is no protection against imitation.

## People instead of synthetic voices

December 25, 2026, measured by a user of the server through
`/v1/audio/diarizations`, not with this repository's tools: people on a DECT
headset, five recordings of 3 to 10 s per known speaker, a request per
utterance, the name that of the channel that talks longest.

| Utterances | Right name |
| --- | --- |
| 351 of known speakers, some of them noise or bystanders | 68.4 %, one with another known name |
| of these below 1.5 s | 4 % |
| 1.5 to 2.5 s | 60 % |
| from 2.5 s | 94 % |

14 of 294 utterances by strangers (4.8 %) got a known name, as with the
synthetic voices.
[TitaNet Large](../titanet-large/EXPERIMENTS.md#people-instead-of-synthetic-voices)
at a threshold of its own named 67.0 % and none of the strangers' on the same
clips. Whether ReDimNet2+ does as well
at a higher threshold is open: the server reports no cosines.

## How much speech a print needs

On the CPU, with the reference, the same nine voices and prints of single
clips at a cosine of 0.40: the first 1.0 s of an utterance named 81 % of the
known speakers' and no stranger's, the first 0.6 s 54 % and none. A print of
less than half a second is therefore not made. A voice is learned as the mean
of one print per recording; one print of the joined recordings and the mean
over windows of 3 or 6 s were no better.

## Kernels that waited for memory

December 25, 2026. A profile of 3 s of audio: 7.9 ms on the GPU, 39 % of it in
the depthwise convolutions, though their data needs less than half that time
at 240 GB/s. A block of threads computed one cell, so every value was read
nine times and every weight once per cell, and most threads waited. The new
kernels ask for all they need before the first sum and share it between
neighbours; every sum keeps its order, and the outputs are the same bits. Old
and new kernels on the same random data, 296 frames:

| Kernel | Change | Before | After |
| --- | --- | --- | --- |
| Depthwise convolution, 72 bins x 192 channels | A block per 9 bins of a frame | 208 µs | 101 µs |
| The same with scaled float16 input | The same | 177 µs | 44 µs |
| Patches, 72 x 192 | A block per 9 patches of a row | 126 µs | 25 µs |
| Sum of 7 sources | Pairs of columns, 4 rows a block, all sources asked for at once | 83 µs | 23 µs |
| Means and deviations over time | 16 rows asked for at once | 95 µs | 24 µs |
| Attentive pooling | The same | 102 µs | 36 µs |
| Matrix product 4608 -> 192 of 74 rows | 4 blocks of columns asked for at once | 48 µs | 22 µs |

The last one is Nemotron 3.5 ASR's kernel for few rows
([its experiments](../nemotron-3.5-asr/EXPERIMENTS.md#asking-for-more-blocks-at-once)).
The first stage has one source and now takes it as it is. On the CPU, the
spectra of four frames are computed side by side (2.4 times faster) and the
last matrix sums all outputs side by side (9 times). A print of 3 s takes 5.7
instead of 9.2 ms.

Beside Qwen4 35B-A3B writing text, a diarization with prints takes 47, 58 and
75 ms for clips of 1.5, 3 and 6 s, and 61, 76 and 114 ms with the old kernels:
medians of 30 rounds in turn. An earlier comparison, with nine processes on
the GPU, ended after four rounds because it stopped answering: more than twice
what it holds ([limit](../../../SERVER.md#hardware-compute-queues)). With three
processes, 2122 requests in a minute beside the text model all succeeded.

## Not tried yet

- A depthwise convolution inside the matrix product behind it, which would
  save writing and reading its output: for 3 s of audio a third of the memory
  traffic of the residual blocks, which now take most of the time.

- Letters by the voice too, so that a stranger who comes back after many
  others keeps their letter.
- Comparing a print with those of many other voices (score normalization),
  which usually separates similar voices better; it needs recordings of them.
- Several turns in one pass of the network. A transcript of many short turns
  waits for one pass each.
