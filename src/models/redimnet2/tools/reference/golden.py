"""Reference outputs of the authors' network for tests/fixtures.

    python golden.py CODE_DIR MODEL_DIR OUTPUT_DIR

CODE_DIR holds the authors' `redimnet2` package (MIT, https://github.com/PalabraAI/redimnet2);
needs torch, scipy and safetensors. The network runs in float32 on
the CPU over the two clips of the Nemotron ASR tests and the first 2.5 s of
the English one, with the front end as the code computes it: the checkpoint's
copy of its tables is rounded to bfloat16. Writes

- golden.safetensors: the front end's frames of the short clip and the output
  for each;
- checkpoint.bin: a small state dict as `torch.save` writes it, with the kinds
  of tensors the model's has.
"""

import collections
import copy
import pathlib
import sys
import types
import wave

import numpy as np
import torch
from safetensors.torch import save_file

CLIPS = pathlib.Path(__file__).parents[3] / "nemotron_asr/tests/fixtures"
PREFIX = "_orig_mod.encoder.model."
KERNEL = [(3, 3)]


def network(code, root):
    # Only other front ends of the package need torchaudio.
    for name in ("torchaudio", "torchaudio.transforms", "torchaudio.functional"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.path.insert(0, code)
    from redimnet2.redimnet2 import ReDimNet2Wrap

    # The checkpoint's config.json names the variant only and a wrong number
    # of mel filters; the weights load strictly with these.
    model = ReDimNet2Wrap(
        F=72,
        C=64,
        causal="none",
        block_1d_type="conv+att",
        block_2d_type="basic_resnet",
        compress_tconvs=True,
        embed_dim=192,
        emb_bn=False,
        feat_type="tf",
        fm_weigthing_type="NC",
        global_context_att=True,
        group_divisor=1,
        hop_length=160,
        out_channels=224,
        pooling_func="ASTP",
        return_2d_output=True,
        spec_in_channels=1,
        spec_params=dict(do_preemph=True, do_spec_aug=False, norm_signal=False),
        stages_setup=[
            ((1, 1), 3, 3, KERNEL, 64),
            ((2, 1), 4, 2, KERNEL, 64),
            ((1, 2), 5, 2, KERNEL, 48),
            ((2, 1), 5, 1, KERNEL, 48),
            ((1, 2), 4, 0.75, KERNEL, 32),
            ((2, 1), 3, 0.5, KERNEL, 24),
        ],
    ).eval()
    front_end = copy.deepcopy(model.spec)
    state = torch.load(
        pathlib.Path(root) / "pytorch_model_fsdp.bin", map_location="cpu", weights_only=True
    )
    state = {k[len(PREFIX) :]: v for k, v in state.items() if k.startswith(PREFIX)}
    model.load_state_dict(state, strict=True)
    model.spec = front_end
    return model


def checkpoint():
    shared = torch.arange(12, dtype=torch.float32)
    module = torch.nn.Linear(3, 2, bias=False)
    module.weight.data = torch.tensor([[1.5, -2.0, 0.25], [3.0, 4.0, -0.5]])
    state = collections.OrderedDict(module.state_dict())
    state["view"] = shared[4:10].reshape(2, 3)
    state["half"] = torch.ones(2, dtype=torch.bfloat16)
    state["steps"] = torch.tensor(7)
    state["scalar"] = torch.tensor(0.5)
    # Tensors of a wrapped model carry an attribute.
    for value in state.values():
        value._has_been_cloned = True
    return state


def main():
    code, root, output = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
    torch.set_num_threads(4)
    model = network(code, root)
    clips = {}
    for name in ("english", "german"):
        with wave.open(str(CLIPS / f"{name}.wav")) as file:
            assert file.getparams()[:3] == (1, 2, 16000)
            samples = np.frombuffer(file.readframes(file.getnframes()), np.int16)
        clips[name] = torch.from_numpy(samples.astype(np.float32) / 32768)
    clips["short"] = clips["english"][:40000]
    tensors = {}
    with torch.inference_mode():
        tensors["short.features"] = model.spec(clips["short"][None])[0].T
        for name, samples in clips.items():
            # A recording is at most ten seconds long here.
            tensors[f"{name}.print"] = model(samples[None, :160000])[0]
    save_file({name: value.contiguous().clone() for name, value in tensors.items()},
              output / "golden.safetensors")
    torch.save(checkpoint(), output / "checkpoint.bin")
    transposed = collections.OrderedDict(weight=torch.ones(2, 3).T)
    torch.save(transposed, output / "transposed.bin")


if __name__ == "__main__":
    main()
