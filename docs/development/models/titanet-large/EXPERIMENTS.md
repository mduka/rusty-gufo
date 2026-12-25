# TitaNet Large experiments

## When a voice is a known speaker's

December 25, 2026. The same 2646 utterances as for
[ReDimNet2+](../redimnet2-plus/EXPERIMENTS.md#when-a-voice-is-a-known-speakers):
378 by known speakers and 2268 by strangers, in seven sessions with three known
voices each. "Same channel" is what counts beside the cosine when the
diarization model heard that known speaker too.

| Rule | Known speakers named right | Named as another | Strangers with a known name |
| --- | --- | --- | --- |
| Diarization model alone | 97.4 % | 1.9 % | 18.9 % |
| Cosine 0.35 | 93.1 % | 1.3 % | 8.7 % |
| Cosine 0.40, same channel 0.05 | 93.1 % | 1.1 % | 6.5 % |
| Cosine 0.42 | 83.9 % | 0.8 % | 4.4 % |
| **Cosine 0.42, same channel 0.05** | **93.1 %** | **1.1 %** | **5.4 %** |
| Cosine 0.42, same channel 0.10 | 95.5 % | 1.1 % | 6.9 % |
| Cosine 0.45, same channel 0.05 | 84.9 % | 0.5 % | 3.9 % |
| Cosine 0.45, same channel 0.10 | 93.1 % | 0.8 % | 5.3 % |
| ReDimNet2+ as the server uses it | 94.2 % | 0.3 % | 4.6 % |

The rule chosen is the highest threshold before many known speakers lose their
name: one of the voices lies just below 0.44. ReDimNet2+ is slightly better in
all three columns.

TitaNet Large is much better in one: a known voice played faster or slower by a
sixth passes for the speaker in 8 % of the utterances, with ReDimNet2+ in 35 %
and by the diarization model alone in 23 %.

## People instead of synthetic voices

December 25, 2026, measured by a user of the server on 351 utterances of known
speakers and 294 of strangers on a DECT headset, with another runtime
(sherpa-onnx, on the CPU) and a threshold of 0.42 on the cosine alone. It named
67.0 % of the known speakers' utterances right and none of the strangers'.
[ReDimNet2+](../redimnet2-plus/EXPERIMENTS.md#people-instead-of-synthetic-voices)
in this server named 68.4 % and 4.8 %. The two rules differ, so this compares
two setups and not only two models.

The same user then compared the prints of both models from this server
(`/v1/audio/embeddings`) by one rule, the highest cosine to any of five
recordings per speaker, on the same 351 utterances and 669 of strangers:

| Threshold | ReDimNet2+: known, strangers named | TitaNet Large: known, strangers named |
| --- | --- | --- |
| 0.40 | 68.4 %, 14 | 67.2 %, 16 |
| 0.42 | | 67.0 %, 7 |
| 0.44 | | 64.7 %, 0 |
| 0.45 | 67.5 %, 5 | 64.4 %, 0 |
| 0.48 | 66.1 %, 0 | |
| 0.50 | 64.4 %, 0 | 59.5 %, 0 |

The two are level there. This server's prints and sherpa-onnx's of the same
clip differ, the more the shorter and quieter it is (median cosine 0.68 below
1.5 s, 0.97 from 2.5 s). The front end here is not the reason: for speech of
1.2, 2 and 4 s at -25, -47 and -54 dBFS NeMo's network gives the same print for
its frames as for NeMo's own (cosine 1.000000). Taking at least 1.19e-7 for
every energy, as Kaldi does, instead of adding 2^-24 lowers it to 0.96 to 0.99
at the two quiet levels.

## Kernels that ask for everything first

December 25, 2026, before the first release, as for
[ReDimNet2+](../redimnet2-plus/EXPERIMENTS.md#kernels-that-waited-for-memory).
A block of the convolution over time computed one row and now computes 8, a
kernel for each number of taps; it reads the rows they share once, and all of
them before the first sum. The gate takes the means from a kernel that
computes no deviations, and the statistics ask for 16 rows at once. Old and
new kernels on the same random data, 300 frames: 756 µs before and 201 µs
after, for all of them together. A print of 3 s takes 1.4 ms in the process
and, over HTTP, 1.6 instead of 3.1 ms.

The kernels give the same numbers, but the prints changed in the seventh digit
(1 - cosine up to 2.4e-7). With one tap, the last layer, the compiler now
drops the addition to 0, so a negative weight times 0 stays -0 and is no longer
+0. The matrix cores do not ignore that: on random float16 data with a third
of zeros, half of these turned into -0 changed 79 % of the results of
`v_wmma_f32_16x16x16_f16`, the same input twice none. Neither variant is closer
to the reference. When outputs must keep their bits, compare zeros with their
signs.

## How much speech a print needs

On the CPU, with the reference: a clip of less than two seconds that is
repeated up to two thirds of a second or more gives no better print than the
clip alone, unlike with ReDimNet2+. Only clips under half a second are
repeated. The mean of the prints of parts of ten seconds is as good as the
print of the whole recording.
