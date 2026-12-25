# TitaNet Large: checks

Tests (`GUFO_TITANET_MODEL` names the Hugging Face directory;
[testing](../../TESTING.md)):

```sh
cargo test -p gufo-titanet                                        # CPU: front end
cargo test -p gufo-redimnet2 --test host                          # CPU: the reader of checkpoints and NeMo's archives
cargo test --profile gpu-test -p gufo-titanet-kernels --features gpu   # launcher extents
GUFO_TITANET_MODEL=models/titanet-large \
  cargo test --profile gpu-test -p gufo-titanet --features gpu,models
```

- `host`: the front end's frames are NeMo's (largest difference below 2e-3),
  one per 10 ms. The checkpoint reader takes a state dict out of a tar archive
  and refuses archives without it or cut short.
- `model` (`gpu`, `models`): the network's output for 2.5, 6 and 10 s of
  audio against the reference; two clips of one voice are alike and two voices
  are not; prints have length 1 for any length of audio, also from several
  threads, where they repeat bit for bit; empty audio and cancellation end
  with an error.
- What the server does with prints is checked with fake models, for every
  model of prints at once
  ([ReDimNet2+](../redimnet2-plus/CHECKS.md)).
- The kernel crate's extents test probes every launcher of `launch.toml`.

## The reference

There is no C++ implementation in Gufo or its extensions. The reference is
NVIDIA NeMo 3.1.0's `EncDecSpeakerLabelModel` in float32 on the CPU, on
`nvidia/speakerverification_en_titanet_large` at `0dc382f4`.
`src/models/titanet/tools/reference/golden.py` records the fixture. NeMo fills
a recording up to a multiple of 16 frames and masks these in every layer; the
port computes the recording's own frames only, which is the same. The GPU
model multiplies with float16 operands and float32 sums, so its prints are
close to the reference's and not equal to them.
