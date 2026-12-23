//! The probe and the tensor tables on the released files. Only their headers
//! are read, through a mapping; no device is needed.
//!
//! `cargo test -p gufo-nemochonk-nano --features models --test weights_model`,
//! with `GUFO_NEMOCHONK_NANO_MODEL` naming the trunk's first shard and
//! `GUFO_NEMOCHONK_NANO_MTP_MODEL` the MTP sidecar; without them the tests
//! fail, since a missing model is not a pass.

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "common/bound.rs"]
mod bound;
mod common;

use std::collections::HashSet;

use bound::{mtp_bound, trunk_bound};
use common::model_path;
use gufo_core::gguf::Gguf;
use gufo_nemochonk_nano::config::{Config, Ffn, Mixer};
use gufo_nemochonk_nano::gguf_files::GgufFiles;
use gufo_nemochonk_nano::probe::probe_nemochonk;
use gufo_nemochonk_nano::weights::{MtpWeights, TensorRef, TrunkWeights};

fn open(name: &str) -> GgufFiles {
    GgufFiles::open(&model_path(name)).unwrap()
}

/// The names of the files' tensors that `bound` does not hold; each bound
/// tensor is a tensor of the files, once.
fn unbound<'a>(files: &GgufFiles, shards: &[Gguf<'a>], bound: &[TensorRef]) -> Vec<&'a str> {
    let places: HashSet<_> = bound.iter().map(|t| (t.shard, t.offset, t.size_bytes)).collect();
    assert_eq!(places.len(), bound.len());
    for tensor in bound {
        assert!(tensor.offset + tensor.size_bytes <= files.files()[tensor.shard].bytes().len());
    }
    let mut found = 0;
    let mut rest = Vec::new();
    for (shard, gguf) in shards.iter().enumerate() {
        for tensor in gguf.tensors() {
            if places.contains(&(shard, tensor.offset, tensor.bytes)) {
                found += 1;
            } else {
                rest.push(tensor.name);
            }
        }
    }
    assert_eq!(found, bound.len());
    rest
}

#[test]
fn trunk() {
    let path = model_path("GUFO_NEMOCHONK_NANO_MODEL");
    assert!(probe_nemochonk(&path));
    let files = open("GUFO_NEMOCHONK_NANO_MODEL");
    let shards = files.parse().unwrap();
    assert_eq!(shards.iter().map(|gguf| gguf.tensors().len()).collect::<Vec<_>>(), [952, 96]);
    let weights = TrunkWeights::bind(&shards).unwrap();
    let Config { n_layers, context_length, rms_eps, ln_eps, expert_weights_scale, .. } =
        weights.config;
    assert_eq!((n_layers, context_length), (40, 1_048_576));
    assert_eq!((rms_eps, ln_eps, expert_weights_scale), (1e-5, 1e-6, 3.16));
    let of = |select: fn(&(usize, &gufo_nemochonk_nano::config::BlockKind)) -> bool| {
        let blocks = weights.config.blocks.iter().enumerate();
        blocks.filter(select).map(|(index, _)| index).collect::<Vec<_>>()
    };
    assert_eq!(of(|(_, block)| block.mixer == Mixer::Mqa), [3, 7, 12, 17, 22, 27, 32, 36]);
    assert_eq!(of(|(_, block)| block.ffn == Ffn::Dense), [0, 1, 38, 39]);
    assert_eq!(of(|(_, block)| block.ffn == Ffn::None).len(), 8);
    assert_eq!(unbound(&files, &shards, &trunk_bound(&weights)), [""; 0]);
}

#[test]
fn mtp_sidecar() {
    let path = model_path("GUFO_NEMOCHONK_NANO_MTP_MODEL");
    assert!(!probe_nemochonk(&path), "the sidecar is no trunk");
    let trunk = open("GUFO_NEMOCHONK_NANO_MODEL");
    let config = Config::from_gguf(&trunk.parse().unwrap()[0]).unwrap();
    let files = open("GUFO_NEMOCHONK_NANO_MTP_MODEL");
    let shards = files.parse().unwrap();
    assert_eq!(
        TrunkWeights::bind(&shards).unwrap_err(),
        "nemochonk: this GGUF carries MTP layers; pass it as --mtp-model"
    );
    let weights = MtpWeights::bind(&shards, &config).unwrap();
    // The trunk's embedding and head, which the engine takes from the trunk.
    let mut rest = unbound(&files, &shards, &mtp_bound(&weights));
    rest.sort_unstable();
    assert_eq!(rest, ["output.weight", "token_embd.weight"]);
}
