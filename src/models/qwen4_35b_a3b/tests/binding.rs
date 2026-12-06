//! Binds the local artifacts' tensors (headers only):
//! cargo test -p gufo-qwen4-35b-a3b --features models

#![cfg(feature = "models")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;

use common::{mtp_path, trunk_path};
use gufo_qwen4_35b_a3b::runner::{resolve_mtp_path, supports};
use gufo_qwen4_35b_a3b::weights::{GgufFiles, MixerKind, ModelTensors, MtpTensors};

#[test]
fn the_split_trunk_and_the_mtp_sidecar_bind() {
    // A later shard opens the whole set.
    let trunk = PathBuf::from(trunk_path().to_string_lossy().replace("-00001-of-", "-00002-of-"));
    if !trunk.exists() {
        eprintln!("skipped: {} not found", trunk.display());
        return;
    }
    let files = GgufFiles::open(&trunk).unwrap();
    assert_eq!(files.paths.len(), 2);
    assert!(files.paths[0].to_str().unwrap().ends_with("-00001-of-00002.gguf"));
    let shards = files.parse().unwrap();
    let model = ModelTensors::bind(&shards).unwrap();
    let c = &model.config;
    assert_eq!((c.num_layers, c.hidden_size, c.hc_dim()), (40, 2048, 8192));
    assert_eq!(model.layers.len(), 40);
    let linear = model.layers.iter().filter(|l| matches!(l.mixer, MixerKind::Linear(_))).count();
    assert_eq!(linear, 30);
    if let Some(layer) = c.ple_layer {
        assert!(model.layers[layer as usize].ple.is_some());
        assert!(model.ple_table.is_some());
    }
    let ple_layers = model.layers.iter().filter(|l| l.ple.is_some()).count();
    assert_eq!(ple_layers, usize::from(c.ple_layer.is_some()));

    // The probe claims this artifact.
    assert!(supports(&trunk_path()));

    // The MTP block: the sidecar's, and the model file's own when it
    // carries one (`ResolveMtpPath`).
    let mtp_files = GgufFiles::open(&mtp_path()).unwrap();
    let mtp = MtpTensors::bind(&mtp_files.parse().unwrap(), c).unwrap();
    assert!(mtp.block.nextn.is_some());
    assert_eq!(resolve_mtp_path(&trunk_path(), Some(&mtp_path())), Some(mtp_path()));
    match resolve_mtp_path(&trunk_path(), None) {
        Some(own) => {
            assert_eq!(own, trunk_path());
            let own = MtpTensors::bind(&shards, c).unwrap();
            assert!(own.block.nextn.is_some());
        }
        None => assert_eq!(c.nextn_layers, 0),
    }
}
