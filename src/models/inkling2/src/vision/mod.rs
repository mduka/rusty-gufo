//! Image input (`vision/`, `image_cache.hpp` and the image part of
//! `runner.cpp`): the BF16 vision projector (`mmproj-BF16.gguf`,
//! `clip.vision.projector_type` `inkling2v`) encodes an RGB image into rows
//! of the text model's width that replace the embeddings of the prompt's
//! image placeholder tokens.
//!
//! - [`image`]: the token grid of an image, the over-limit downscale and the
//!   low-detail shrink (`vision_image.{hpp,cpp}`).
//! - [`mmproj`]: the projector file and its hyper-parameters
//!   (`mmproj_gguf.{hpp,cpp}`, `VisionEncoder::Load`'s checks).
//! - [`encoder`]: the encoder on the device (`vision_encoder.hip`'s
//!   `VisionEncoder` and its fast path, `EncodeFast`), launching Gufo's
//!   kernels through `gufo-inkling2-kernels`' `vision_*` launchers in the
//!   C++ order with the C++ arguments.
//! - [`image_cache`]: decoded images and encoder rows reused across requests
//!   (`ImageCache`).
//! - [`prompt`]: what the runner does with a request's images
//!   (`PreparePrompt`, `EnsureRows`, the prefill's `InputRows`).
//!
//! Where this port differs from Gufo:
//!
//! - Gufo's test-only exact mode (`Load(..., exact_reference = true)`: the
//!   file's weight types, FP32 GEMMs and attention, Q8_0 activation
//!   emulation, stage taps) is not ported; the runner never uses it.
//! - The projector's output rows go straight into an exact allocation that
//!   becomes the image's rows (an immutable tensor every stream reads), where
//!   C++ writes a workspace buffer and the runner copies it into rows of
//!   their own: the same values without the copy.
//! - The RoPE table's workspace holds the rows the QKV epilogue reads for
//!   every row of its 128-row tiles (`gufo_inkling2_kernels::vision::rope_rows`);
//!   C++ sizes it for the image's positions only and reads past it for the
//!   rows it then discards. The kernel computes the same table rows.
//! - The encoder owns its stream; `encode` waits for the image upload and
//!   for the rows, as C++ `Encode` plus the runner's copy do.

pub mod encoder;
pub mod image;
pub mod image_cache;
pub mod mmproj;
pub mod prompt;

pub use encoder::VisionEncoder;
pub use image::{ImagePlan, plan_image, shrink_to_fit};
pub use image_cache::{DecodedImage, ImageCache, ImageDigest, ImageRows};
pub use prompt::{PromptImage, Vision};
