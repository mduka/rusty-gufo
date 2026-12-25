# TitaNet Large test fixtures

| File | Recorded by | Contents |
| --- | --- | --- |
| `golden.safetensors` | [`golden.py`](../../tools/reference/golden.py) (NVIDIA NeMo 3.1.0, float32 on the CPU, `nvidia/speakerverification_en_titanet_large` at `0dc382f4`) | The front end's frames of 2.5 s of audio, and the network's output for these, 6 s and 10 s |

The audio is the two clips of the Nemotron ASR tests
([fixtures](../../../nemotron_asr/tests/fixtures/README.md)). The file
contains no weights; the outputs derive from NVIDIA's checkpoint (CC-BY-4.0).
