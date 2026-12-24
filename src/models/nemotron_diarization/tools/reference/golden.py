"""Reference outputs of transformers for tests/fixtures/golden.safetensors.

    python golden.py MODEL_DIR OUTPUT

needs transformers >= 5.27, torch, soundfile and safetensors. The audio is the
two clips of the Nemotron ASR tests, English and German, each twice in turn
with 0.3 s of silence after each: two speakers, 33.5 s. The model runs in
float32 on the CPU over the frames of the complete 10 ms steps:

- offline: a whole recording's logits;
- low_latency: the logits of a stream in passes of 9 + 4 frames;
- cache.*: a small speaker cache fed random frames and probabilities, and its
  frames and FIFO after every pass.
"""

import pathlib
import sys

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from transformers.models.nemotron3_diarization.configuration_nemotron3_diarization import (
    Nemotron3DiarizationStreamingConfig,
)
from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import (
    Nemotron3DiarizationSpeakerCache,
)

RATE = 16000
CLIPS = pathlib.Path(__file__).parents[3] / "nemotron_asr/tests/fixtures"


def audio():
    parts = []
    for name in ["english", "german"] * 2:
        samples, rate = sf.read(CLIPS / f"{name}.wav", dtype="float32")
        assert rate == RATE and samples.ndim == 1
        parts += [samples, np.zeros(int(0.3 * RATE), np.float32)]
    return np.concatenate(parts)


def model_outputs(root, samples):
    processor = AutoProcessor.from_pretrained(root)
    model = AutoModelForAudioFrameClassification.from_pretrained(root, dtype=torch.float32).eval()
    features = processor(samples, sampling_rate=RATE)["input_features"][:, : len(samples) // 160]
    offline = model(input_features=features).logits[0]
    chunk, lookahead = processor.streaming_modes["low_latency"]
    factor = processor.subsampling_factor
    cache, logits, at = None, [], 0
    while at < features.shape[1]:
        end = at + (chunk + lookahead) * factor
        last = end > features.shape[1]
        step = model(
            input_features=features[:, at:end],
            speaker_cache=cache,
            num_lookahead_frames=0 if last else lookahead,
        )
        cache = step.speaker_cache
        logits.append(step.logits[0])
        at = features.shape[1] if last else at + chunk * factor
    return {"offline": offline, "low_latency": torch.cat(logits)}


def cache_run():
    generator = torch.Generator().manual_seed(7)
    speakers, length, hidden, factor = 3, 24, 2, 2
    policy = Nemotron3DiarizationStreamingConfig(
        num_speakers=speakers, speaker_cache_length=length, subsampling_factor=factor
    )
    cache = Nemotron3DiarizationSpeakerCache(policy, fifo_length=10, speaker_cache_update_period=12)
    silence = torch.full((hidden,), -1.0)
    out = {}
    for index in range(8):
        chunk = torch.rand(1, 9, hidden, generator=generator)
        rows = torch.cat([cache.get_embeds(chunk), chunk], dim=1)
        # One speaker talks per frame, sometimes a second one.
        logits = torch.randn(1, rows.shape[1], speakers, generator=generator) - 2
        talking = torch.randint(speakers, (1, rows.shape[1], 1), generator=generator)
        logits.scatter_add_(2, talking, torch.full(talking.shape, 5.0))
        logits = logits.repeat_interleave(factor, dim=1)
        cache.update(rows, logits, silence, 9)
        out[f"cache.{index}.chunk"] = chunk[0]
        out[f"cache.{index}.probabilities"] = logits[0, ::factor].sigmoid()
        out[f"cache.{index}.embeds"] = cache.embeds[0, : cache.num_cache_frames].clone()
        out[f"cache.{index}.fifo"] = cache.fifo[0, : cache.num_fifo_frames].clone()
        print(index, cache.num_cache_frames, cache.num_fifo_frames, cache.is_compressed)
    return out


def main():
    root, output = sys.argv[1:]
    torch.set_num_threads(4)
    with torch.inference_mode():
        tensors = model_outputs(root, audio()) | cache_run()
    save_file({name: value.contiguous().clone() for name, value in tensors.items()}, output)


if __name__ == "__main__":
    main()
