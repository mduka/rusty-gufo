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
| Base model bit for bit against C++ v0.35.0: generations, edits of one and two references (the two-reference cases through the chunked condition prefill), true CFG with and without a negative prompt (every tensor of both passes), a guided one-reference and a guided two-reference edit (shared condition rows, three key segments), image to image with and without references | `tests/parity.rs` | No |
| Guidance and strength contracts: `StrengthTail` sizes, Turbo truncation, the start image's noise seed, `ResolveGuidance`, invalid requests | `tests/units.rs` | Yes |
| Inpainting (Gufo #2081) bit for bit against C++ v0.43.0: a mask at full strength on a start image of another size (`inpaint`) and below full strength (`inpaint-img2img`), both recorded into `qwen-image-parity.json` from the v0.43.0 build of `tests/reference/cpp_reference.cpp`; the 13 earlier cases kept their records | `tests/parity.rs` | No |
| Inpainting masks: the start image's size, the 16 × 16 token grid after the Lanczos resize, the threshold and the refusals (Gufo's `model_test.cpp`) | `tests/units.rs` `inpainting_masks` | Yes |
| Segmented attention over three head-major key segments with padded strides equals the contiguous kernel bit for bit, masked and unmasked (Gufo's `kernel_test.hip` `Fused`) | `tests/attention_kernel.rs` | Device only |
| Turbo schedule and step resolution (Gufo #784) | `tests/units.rs` `turbo_schedule_comes_from_the_checkpoint` | Yes |
| Turbo layout: one safetensors file per component, `processor_config.json` | `tests/weights.rs` `turbo_layout_loads_single_files_and_the_combined_processor` | Yes |
| LoRA parser on synthetic files (Gufo's `lora_test.cpp`) | `tests/lora.rs` | Yes |
| Low-rank and DoRA operators against an FP64 oracle (Gufo's `kernel_test.hip` `LoraMerge`) | `tests/lora_kernel.rs` | Device only |
| Merged weights against Gufo 0.34.0's `lora_dump` on two synthetic adapters | `tests/lora_merge.rs` `merged_weights_match_cpp_lora_dump` | No |
| Adapter switches rebuild from the checkpoint (`lora_dump --switch-check`) | `tests/lora_merge.rs` `adapter_switches_rebuild_from_the_checkpoint` | No |
| Turbo generations, and base generations with a published DoRA adapter (scales 0.8, 1, −0.5, the default set, switching back to none), guided, image to image and two-reference edits, against Gufo 0.35.0's server | `tests/checkpoints.rs` | No |
| A large request beyond the free device memory is refused (the 503) before its caches fill and leaves the model usable | `tests/memory.rs` | No |
| Request, `loras` field, flat guidance and strength fields, start images, edit masks, capability refusals, the 503, `/sdapi/v1/loras` and Turbo step contracts, the served model ID and the generation gate, on a fake model of `gufo-ext-image` | `src/serving/tests/image_api.rs` | Yes |
| A1111 routes, `img2img` masks included (Gufo's `sdapi_test.cpp`) | `src/serving/tests/sdapi.rs` | Yes |
| The request decoder against frozen copies of the handlers it replaced, over seeded, mutated and edge bodies under three settings (Gufo's `image_request_test.cpp`) | `src/serving/tests/image_request.rs` | Yes |
| The decoder's own edges (Gufo's crate tests without the C ABI) | `src/protocol/image_request/src/tests.rs` | Yes |

The synthetic adapters of `tests/lora_merge.rs` cover every merge path:
low-rank pairs of ranks 1 to 16 (`hipblasSgemm` without atomics), 2-D and
1-D `.diff` deltas (`hipblasSaxpy`), DoRA (the `Dora` kernel) at strength 1
and below, a fused `img_mlp.gate_up` with DoRA, `.alpha`, `.scale` and
metadata scales, BF16, F16 and F32 tensors, packed and unpacked targets. The
test's header gives the commands that record `tests/fixtures/lora-merge.json`
from the C++ tool.

`tests/fixtures/qwen-image-0.35.json` holds the replayable cases of an HTTP
comparison (2026-11-19) of Gufo 0.35.0's release server with `gufo serve
image`, request for request: generations, and edits of synthetic patterns.
Its tools, cases and the C++ PNGs are in the local reference fixtures
(`qwen-image-0.35`). All 59 requests gave the same
pixels (decoded RGBA), statuses, error texts, response bodies (A1111 `info`
apart from its timings) and request-log fields (`event=generated`,
`event=lora_registered`, `event=memory_check`):

- Turbo: 1024² with the default steps, 512×768 transparent with `n=2`,
  768×512 opaque, an edit of one reference, an edit of an original plus a
  mask at automatic size (two references, so through the chunked condition
  prefill) unguided and guided, `steps: 40` refused, an adapter and back,
  true CFG, image to image at strength 0.5 (four of the eight steps), an
  edit below full strength, A1111 txt2img and img2img;
- base with `e-n-v-y/Qwen-Image-2.1-Fix` (DoRA, fused `gate_up`, 154 targets,
  registered with `--lora-default fix:0.6`): no adapter, scales 0.8, 1 and
  −0.5, the default set, the listing, back to none, an edit with the adapter
  and a 1024² generation; true CFG with
  and without a negative prompt and a negative prompt alone (unguided),
  image to image with an explicit and an automatic size, guided image to
  image with the default adapter, guided and unguided two-reference edits,
  an edit below full strength with a further reference, a guided
  one-reference edit; the A1111 routes: txt2img (equal to the OpenAI
  generation), a guided batch, img2img with the default and an explicit
  strength and an adapter by listed path, the discovery routes, `options`
  set and refused, and the error bodies (no prompt, `mask`, an unknown
  adapter path, an unknown route, `POST /sdapi/v1/loras`); invalid
  `strength`, `image` and `guidance_scale` on `/v1/images/generations`.

The 18 requests repeated from the comparison with Gufo 0.34.0 (2026-11-15,
local reference fixtures `qwen-image-0.34`) give Gufo 0.34.0's pixels on
both servers.

The packed 3x3 convolution (`src/models/qwen_image_21/hip/convolution.hip`)
keeps each weight fragment in a struct of its own, as Gufo 0.39.0 does
(#1410), so that clang 24 does not rebuild the fragments' register halves on
every load; each WMMA takes the operands it took before. Every case of
`tests/parity.rs` passes with it, the masked ones of v0.43.0 included.

Not checked: merges of the other published layouts Gufo qualified
(`prithivMLmods/Qwen-Image-2.1-Voxel-Style`, `Danrisi/samsung_qwen2.1`,
`nynxz/Qwen-Image-2.1`, `lightx2v/Qwen-Image-2.1-Lightning` and others);
their merge paths are covered by the synthetic adapters.

Gufo's [quality report](https://github.com/gufo-org/gufo/blob/v0.36.0/docs/internal/models/qwen-image-2.1/QUALITY.md#reproduce) compares its
engine with Diffusers through its C++ probe and
`tools/models/qwen_image_21/reference.py`, with teacher forcing or complete
trajectories, also for true CFG, image to image and multi-reference edits.
The probe is kept as Gufo v0.36.0's
[`cpp_probe.cpp`](../../../../src/models/qwen_image_21/tests/reference/cpp_probe.cpp),
whose header gives the build and the comparison commands, and the script as
v0.36.0's `reference.py`.
