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

## Not tried yet

- A masked transcription per active speaker (`masked_asr` of NVIDIA's
  integration guide), which would give words said at the same time to both
  speakers.
- Bigger windows for the items of a realtime session that are transcribed
  after their commit. They run the low-latency windows of the session's one
  stream, about 10 ms per 0.72 s of audio, where a whole recording takes 27 s
  at a time ([speed](../../../PERFORMANCE.md#nemotron-3-diarization)).
