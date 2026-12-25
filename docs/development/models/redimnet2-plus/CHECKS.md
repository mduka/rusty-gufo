# ReDimNet2+: checks

Tests (`GUFO_REDIMNET2_MODEL` names the Hugging Face directory;
[testing](../../TESTING.md)):

```sh
cargo test -p gufo-redimnet2                                      # CPU: checkpoint, configuration, front end
cargo test --profile gpu-test -p gufo-redimnet2-kernels --features gpu   # launcher extents
GUFO_REDIMNET2_MODEL=models/redimnet2-plus \
  cargo test --profile gpu-test -p gufo-redimnet2 --features gpu,models
cargo test -p gufo-serve --lib voices                             # prints to known speakers
cargo test -p gufo-serve --lib speakers                           # turns of transcripts and live items
cargo test -p gufo-serve --test known_speakers                    # the server's answers over fake models
```

- `host`: the reader of PyTorch checkpoints gives the tensors `torch.save`
  wrote, in the shapes asked for, and refuses other types, tensors whose rows
  are not in order, and every damaged copy of the file without a panic; the
  released configuration is supported and others are refused with the reason;
  the log-mel frames are the authors' (largest difference below 2e-3).
- `model` (`gpu`, `models`): the network's output for 2.5, 6 and 10 s of
  audio against the reference (cosine above 0.99999, no value further off
  than 0.02 where values reach 3.8 to 5.2); two clips of one voice are alike and
  two voices are not; prints have length 1 for any length of audio, also from
  several threads, where they repeat bit for bit; empty audio and
  cancellation end with an error.
- `voices` and `speakers` (gufo-serve): which frames of a turn a print hears,
  how much the diarization model counts beside it, the mean of the
  recordings, turns too short for a print, and the names of live segments in
  an item so long that its first audio is no longer kept.
- `known_speakers`: a stranger whom the diarization model takes for a known
  speaker has the name without prints and none with them, in a diarization
  and a transcript; recordings too short for a print are refused.
  `/v1/audio/embeddings` returns a print per file in their order, names the
  file it cannot read, and answers 503 without the model.
- The kernel crate's extents test probes every launcher of `launch.toml`.

## The reference

There is no C++ implementation in Gufo or its extensions. The reference is
the authors' PyTorch network (`redimnet2`, MIT) in float32 on the CPU, on
`lab260/redimnet2-plus` at `8c27e712`, whose configuration names the variant
only; the stages are those the weights have.
`src/models/redimnet2/tools/reference/golden.py` records the fixture. The GPU
model multiplies with float16 operands and float32 sums, so its prints are
close to the reference's and not equal to them; its own are the same bits in
every run.

The checkpoint also holds the front end's window and mel filters, rounded to
bfloat16, which PyTorch loads over the exact ones. rusty-gufo computes the
exact ones, and the reference does too. On the test recordings the prints of
the two have a mean cosine of 0.9999, the least 0.9977 for clips of 0.6 s,
and tell the same voices apart.

## Results

December 25, 2026, on gfx1151. The tests above pass; the prints have a cosine
of 1.000000 with the reference's, the largest difference is 0.003. Over HTTP
(`gufo serve asr` with Nemotron 3.5 ASR, Nemotron 3 Diarization and three
known voices, each learned from two recordings, about 20 s together):

- 54 utterances of 0.8 to 6 s by nine voices: 2 of 36 by strangers got a
  known name, without prints 13; 16 of 18 by known speakers got theirs,
  without prints 18.
- A conversation of five turns with a stranger: every segment has the right
  name, the stranger's a letter, with a set and with OpenAI's fields from its
  SDK.
- In a realtime session the known voices keep their names after 18 strangers,
  after `speakers.clear`, and after a change to another set, where the voice
  that is not in it gets a letter.
- `/v1/audio/embeddings`: the prints of the three reference recordings, sent
  as PCM16 WAV files, have a cosine of 0.9999998 with the reference's. 72
  clips of nine voices get the same bits alone, four requests at a time and
  twelve files in one request.

All voices are synthetic, from Qwen3-TTS, and clean. People on a headset were
measured [separately](EXPERIMENTS.md#people-instead-of-synthetic-voices). Not
checked: rooms, distant microphones and people talking at the same time.
