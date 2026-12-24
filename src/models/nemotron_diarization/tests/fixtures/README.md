# Nemotron 3 Diarization test fixtures

| File | Recorded by | Contents |
| --- | --- | --- |
| `config.json`, `processor_config.json` | The checkpoint's own (`nvidia/Nemotron-3-Diarization`, revision `52a43267`) | |
| `golden.safetensors` | [`golden.py`](../../tools/reference/golden.py) (transformers 5.27.1, float32 on the CPU, the same revision) | The logits of 33.5 s of audio with two speakers, as a whole recording and in low-latency streaming; a small speaker cache fed random frames |

The audio is the two clips of the Nemotron ASR tests
([fixtures](../../../nemotron_asr/tests/fixtures/README.md)), each twice in
turn with 0.3 s of silence after each. None of the files contains weights; the
logits derive from NVIDIA's checkpoint (OpenMDW-1.1).
