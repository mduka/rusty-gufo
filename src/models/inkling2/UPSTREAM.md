# Inkling 2 Mini upstream

The crate ports Gufo v0.39.0's `src/models/inkling2` (`ca42c176`), which
Gufo imported from `headbouyJB/inkling2-gufo` 0.1.2
(`8bb6cd5`, MIT, [LICENSE.inkling2](LICENSE.inkling2)); the material
that code took from llama.cpp is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Device code

- `hip/` (`kernels`, `fast`, `dspark`, `dflash2`, `.hip` and `.hpp`):
  Gufo's files byte for byte.
- `vision/vision_image.hpp`: Gufo's file byte for byte.
- `vision/vision_encoder.hip`: Gufo's file up to its host part, the kernels
  verbatim. The host driver (`VisionEncoder::Impl`, from `---- host` on)
  and the includes only it needed (`mmproj_gguf.hpp`,
  `vision_encoder.hpp`, the standard library headers) are gone: the driver
  is Rust (`src/vision`). A header comment names the change; the compiled
  kernels are identical (`tools/bench/kernel-isa.py`).
- `vision/vision_encoder.hpp`, `vision/vision_image.cpp`,
  `vision/mmproj_gguf.{cpp,hpp}`: host code, ported to Rust
  (`src/vision/{encoder,image,mmproj}.rs`) and not carried.
- `kernels/adapters*.hip`: rusty-gufo's flat launch adapters, which build
  the argument structs of Gufo's kernels and launch them with Gufo's grids,
  in Gufo's order, from the launchers `kernels/launch.toml` generates.
  They add one launch Gufo does not make: `d2_bound_ids` maps a DFlash2
  candidate id outside the vocabulary to 0 before the codebook gathers
  read it (Gufo reads row 0x7fffffff when a row has fewer than 16 non-NaN
  values); with finite logits the drafts are Gufo's.

## Host code

Everything under `src/` is Rust: the tokenizer, chat template and tool
dialect (`src/text`), configuration, probe, weights and state layout, the
engine (`src/engine`), the drafters (`src/drafter`), the DSpark width
policy, the vision encoder and projector (`src/vision`), the serving runner
and the cache adapter. Each file names the C++ file it ports. Where the
port behaves differently is listed at the top of `src/runner.rs` and in
[PARITY](../../../docs/development/PARITY.md).
