# Inkling 2 Mini upstream

The crate ports Gufo v0.40.0's `src/models/inkling2` (`37f2000f`), which
changed it after v0.39.0 (`ca42c176`) in two commits: #1573 (`f7bd605e`:
the DSpark drafter removed, DFlash2 the only drafter, the shared Q8_0
kernels in `hip/q8_ops`) and #1589 (`223dd019`: prefill passes of up to
6,144 tokens, 256-token tiles, fused loop controllers and F16 intermediate
rows). Gufo imported the directory from `headbouyJB/inkling2-gufo` 0.1.2
(`8bb6cd5`, MIT, [LICENSE.inkling2](LICENSE.inkling2)); the material
that code took from llama.cpp is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Device code

- `hip/` (`kernels`, `fast`, `q8_ops`, `dflash2`, `.hip` and `.hpp`):
  Gufo v0.43.0's files byte for byte. After v0.40.0, `fast` changed in
  #1618 (`f51d1c48`: `PadRowsToF32` widens Q8_0 rows, so the decode
  kernels read Q8_0 sink and convolution projections from their F32
  copies), and `fast` and `kernels` in #2070 (steering vectors fused into
  the post-convolutions: `ConvResidArgs::steer_*`, `ConvResidSteerScales`,
  and the steered `Conv`, `ConvStateUpdate`, `ConvStateCapture`, `ConvAdd`,
  `MoeTail` and `MoeTailStateCapture`).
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
  values); with finite logits the drafts are Gufo's. The dense GEMMs' work
  items come from the device (`GemmDenseItems`: `DenseItemsOf`, and for
  256-token items, which it refuses, an adapter kernel with its
  arithmetic) where Gufo uploads them from the host; the values are the
  same.

## Host code

Everything under `src/` is Rust: the tokenizer, chat template and tool
dialect (`src/text`), configuration, probe, weights and state layout, the
engine (`src/engine`), the drafter (`src/drafter`), the draft width
policy, the vision encoder and projector (`src/vision`), the serving runner
and the cache adapter. Each file names the C++ file it ports. Where the
port behaves differently is listed at the top of `src/runner.rs` and in
[PARITY](../../../docs/development/PARITY.md). The engine has v0.42.0's
#1534 (`7c576ce3`): a looped core layer on the generic expert kernels
mixes the next layer's messages beside them, and the checkpoints'
identity then says `generic_loop_messages=2` (Unsloth's UD-Q4_K_XL takes
the fast kernels in every layer: neither changes for it). #1589's transfer leases
(`SessionStateAccess` queuing the cache's copies on its lease) have no
counterpart here: the host's inventory adapter moves every component, on
the streams of its transfer pool.
