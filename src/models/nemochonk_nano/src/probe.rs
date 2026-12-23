//! Model detection (`nemochonk_probe.{hpp,cpp}`): strict and without a GPU.
//! A GGUF is a NemoChonk trunk only when its hyper-parameters, tensors,
//! shapes and types are all the ones the loader binds (Unsloth's UD-Q4_K_XL
//! layout: MXFP4 experts, Q8_0 projections).

use std::path::Path;

use gufo_core::gguf::Gguf;

use crate::gguf_files::GgufFiles;
use crate::weights::TrunkWeights;

/// Whether the loader accepts the trunk whose headers are `shards`, or why
/// not (`ProbeNemoChonkGguf`).
pub fn probe_nemochonk_gguf(shards: &[Gguf<'_>]) -> Result<(), String> {
    TrunkWeights::bind(shards).map(|_| ())
}

/// Whether `model_root` is a NemoChonk trunk GGUF, all its shards present
/// (`ProbeNemoChonk`).
pub fn probe_nemochonk(model_root: &Path) -> bool {
    model_root.is_file()
        && GgufFiles::open(model_root)
            .and_then(|files| probe_nemochonk_gguf(&files.parse()?))
            .is_ok()
}
