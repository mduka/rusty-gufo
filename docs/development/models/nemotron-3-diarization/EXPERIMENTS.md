# Nemotron 3 Diarization experiments

## How exact the word times are

December 24, 2026. Labels come from Nemotron 3.5 ASR's word times, so these
were compared with the audio. The RNN-T decoder emits a word's first token
after it has heard some of the word: after a pause, words start 0.1 to 0.37 s
later than the voice does (nine turns and sentences of the 33.5 s
recording), while the ends lie within about 0.04 s. The labels are right all
the same, because a word's probability is averaged over the time it does
cover. Moving the starts forward was not tried: a fixed shift would reach
into the speaker before when two turns follow without a pause.

## Known voices among many strangers

December 25, 2026. Seven sessions with the low-latency windows, each started
from three known voices of the nine of Qwen3-TTS, learned from about 20 s
each. Strangers, the other voices and all nine at two further speeds, spoke
15 to 30 s each, every one followed by a short utterance of a known speaker.
In between every voice was judged by short utterances, in a copy of the
session:

| Turns of strangers before | Channels in use | Known voices right | Strangers on a known voice's channel |
| --- | --- | --- | --- |
| 0 | 3.0 | 99 % | 20 % |
| 2 | 4.6 | 98 % | 11 % |
| 6 | 8.0 | 97 % | 16 % |
| 24 | 8.0 | 96 % | 19 % |
| 96 (0.65 h) | 8.0 | 87 % | 23 % |

Known voices keep their channel for long, but not for good, which is what
`speakers.clear` is for. A stranger is on a known voice's channel in one of
five short utterances from the beginning, as the model gives every voice the
channel of the most similar one. Prints of the voices tell most of them apart
([ReDimNet2+](../redimnet2-plus/EXPERIMENTS.md)).

## Not tried yet

- A masked transcription per active speaker (`masked_asr` of NVIDIA's
  integration guide), which would give words said at the same time to both
  speakers.
- Bigger windows for the items of a realtime session that are transcribed
  after their commit. They run the low-latency windows of the session's one
  stream, about 10 ms per 0.72 s of audio, where a whole recording takes 27 s
  at a time ([speed](../../../PERFORMANCE.md#nemotron-3-diarization)).
