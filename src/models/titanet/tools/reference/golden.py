"""Reference outputs of NVIDIA NeMo for tests/fixtures.

    python golden.py MODEL.nemo OUTPUT_DIR

Needs nemo_toolkit[asr] 3.1.0. The network runs in float32 on the CPU over the
two clips of the Nemotron ASR tests and the first 2.5 s of the English one.
Writes golden.safetensors: the front end's frames of the short clip and the
output for each.
"""

import pathlib
import sys
import wave

import numpy as np
import torch
from nemo.collections.asr.models import EncDecSpeakerLabelModel
from safetensors.torch import save_file

CLIPS = pathlib.Path(__file__).parents[3] / "nemotron_asr/tests/fixtures"


def main():
    file, output = sys.argv[1], pathlib.Path(sys.argv[2])
    torch.set_num_threads(4)
    model = EncDecSpeakerLabelModel.restore_from(file, map_location="cpu").eval()
    clips = {}
    for name in ("english", "german"):
        with wave.open(str(CLIPS / f"{name}.wav")) as clip:
            assert clip.getparams()[:3] == (1, 2, 16000)
            samples = np.frombuffer(clip.readframes(clip.getnframes()), np.int16)
        clips[name] = torch.from_numpy(samples.astype(np.float32) / 32768)
    clips["short"] = clips["english"][:40000]
    tensors = {}
    with torch.inference_mode():
        for name, samples in clips.items():
            # A recording is at most ten seconds long here.
            samples = samples[None, :160000]
            length = torch.tensor([samples.shape[1]])
            if name == "short":
                frames, count = model.preprocessor(input_signal=samples, length=length)
                tensors["short.features"] = frames[0, :, : count[0]].T
            _, print_ = model(input_signal=samples, input_signal_length=length)
            tensors[f"{name}.print"] = print_[0]
    save_file({name: value.contiguous().clone() for name, value in tensors.items()},
              output / "golden.safetensors")


if __name__ == "__main__":
    main()
