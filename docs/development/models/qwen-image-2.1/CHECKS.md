# Qwen-Image-2.1: checks

The Rust engine (`src/models/qwen_image_21`) reproduces the C++ engine bit
for bit: every observed tensor and image of `tests/parity.rs` and the PNG
decoding of `tests/decode.rs` match fixtures recorded from C++.

```sh
cargo test --profile gpu-test -p gufo-qwen-image-21 --features gpu,models
```

The model tests need the checkpoints (Qwen-Image-2.1 about 33 GB, run peak
near 40 GB; `tests/checkpoints.rs` also Qwen-Image-2.1-Turbo at
`fc13ba1986fcb905854dc8de2f52eee395f49b5b`, 32.5 GB, and the adapter
`e-n-v-y/Qwen-Image-2.1-Fix` at `5b2c7be6ced92cc2e09f9309ad00567b3a3bb6ce`)
and fail without them.

| Check | Test | Without device or weights |
| --- | --- | --- |
| Base model bit for bit against C++ | `tests/parity.rs` | No |
| Turbo schedule and step resolution (Gufo #784) | `tests/units.rs` `turbo_schedule_comes_from_the_checkpoint` | Yes |
| Turbo layout: one safetensors file per component, `processor_config.json` | `tests/weights.rs` `turbo_layout_loads_single_files_and_the_combined_processor` | Yes |
| LoRA parser on synthetic files (Gufo's `lora_test.cpp`) | `tests/lora.rs` | Yes |
| Low-rank and DoRA operators against an FP64 oracle (Gufo's `kernel_test.hip` `LoraMerge`) | `tests/lora_kernel.rs` | Device only |
| Merged weights against Gufo 0.34.0's `lora_dump` on two synthetic adapters | `tests/lora_merge.rs` `merged_weights_match_cpp_lora_dump` | No |
| Adapter switches rebuild from the checkpoint (`lora_dump --switch-check`) | `tests/lora_merge.rs` `adapter_switches_rebuild_from_the_checkpoint` | No |
| Turbo generations, and base generations with a published DoRA adapter (scales 0.8, 1, −0.5, the default set, switching back to none), against Gufo 0.34.0's server | `tests/checkpoints.rs` | No |
| Request, `loras` field, `/sdapi/v1/loras` and Turbo step contracts | `src/cli/serve/tests/image_api.rs` | Yes |

The synthetic adapters of `tests/lora_merge.rs` cover every merge path:
low-rank pairs of ranks 1 to 16 (`hipblasSgemm` without atomics), 2-D and
1-D `.diff` deltas (`hipblasSaxpy`), DoRA (the `Dora` kernel) at strength 1
and below, a fused `img_mlp.gate_up` with DoRA, `.alpha`, `.scale` and
metadata scales, BF16, F16 and F32 tensors, packed and unpacked targets. The
test's header gives the commands that record `tests/fixtures/lora-merge.json`
from the C++ tool.

`tests/fixtures/qwen-image-0.34.json` holds the generation cases of an HTTP
comparison (2026-11-15) of Gufo 0.34.0's release server with `gufo serve
image`, request for request; its tools, cases and the C++ PNGs are in the
local reference fixtures (`qwen-image-0.34`). All 18 requests gave the same
pixels (decoded RGBA), errors, `/sdapi/v1/loras` listings and request-log
fields:

- Turbo: 1024² with the default steps, 512×768 transparent with `n=2`,
  768×512 opaque, an edit of one reference, an edit of an original plus a
  mask at automatic size, `steps: 40` refused, an adapter and back;
- base with `e-n-v-y/Qwen-Image-2.1-Fix` (DoRA, fused `gate_up`, 154 targets,
  registered with `--lora-default fix:0.6`): no adapter, scales 0.8, 1 and
  −0.5, the default set, the listing, back to none (the first image again),
  an edit with the adapter and a 1024² generation.

Not checked: merges of the other published layouts Gufo qualified
(`prithivMLmods/Qwen-Image-2.1-Voxel-Style`, `Danrisi/samsung_qwen2.1`,
`nynxz/Qwen-Image-2.1`, `lightx2v/Qwen-Image-2.1-Lightning` and others);
their merge paths are covered by the synthetic adapters.

Gufo's [quality report](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen-image-2.1/QUALITY.md#reproduce) compares its
engine with Diffusers through its C++ probe and
`tools/models/qwen_image_21/reference.py`, with teacher forcing or complete
trajectories. The probe is kept as
[`cpp_probe.cpp`](../../../../src/models/qwen_image_21/tests/reference/cpp_probe.cpp),
whose header gives the build and the comparison commands.
