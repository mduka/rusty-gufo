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
synthetic voices. TitaNet Large at a threshold of its own named 67.0 % and
none of the strangers' on the same clips. Whether ReDimNet2+ does as well
at a higher threshold is open: the server reports no cosines.

## How much speech a print needs

On the CPU, with the reference, the same nine voices and prints of single
clips at a cosine of 0.40: the first 1.0 s of an utterance named 81 % of the
known speakers' and no stranger's, the first 0.6 s 54 % and none. A print of
less than half a second is therefore not made. A voice is learned as the mean
of one print per recording; one print of the joined recordings and the mean
over windows of 3 or 6 s were no better.

## Not tried yet

- Letters by the voice too, so that a stranger who comes back after many
  others keeps their letter.
- Comparing a print with those of many other voices (score normalization),
  which usually separates similar voices better; it needs recordings of them.
- Several turns in one pass of the network. A transcript of many short turns
  waits for one pass each.
