# ReDimNet2+ test fixtures

| File | Recorded by | Contents |
| --- | --- | --- |
| `config.json` | The checkpoint's own (`lab260/redimnet2-plus`, revision `8c27e712`) | |
| `golden.safetensors` | [`golden.py`](../../tools/reference/golden.py) (the authors' network, float32 on the CPU, the same revision) | The front end's frames of 2.5 s of audio, and the network's output for these, 6 s and 10 s |
| `checkpoint.bin`, `transposed.bin` | the same script | Small state dicts as `torch.save` writes them, with the kinds of tensors a model has and one whose rows are not in order |

The audio is the two clips of the Nemotron ASR tests
([fixtures](../../../nemotron_asr/tests/fixtures/README.md)). None of the
files contains weights; the outputs derive from LAB260's checkpoint (Apache
2.0).
