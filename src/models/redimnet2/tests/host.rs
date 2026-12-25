//! The checkpoint reader, the configuration and the front end, without a
//! device:
//! cargo test -p gufo-redimnet2 --test host

#![allow(clippy::unwrap_used)]

mod support;

use gufo_redimnet2::checkpoint::Checkpoint;
use gufo_redimnet2::config;
use gufo_redimnet2::features::{BINS, Features, frames};

#[test]
fn a_state_dict_gives_its_float32_tensors() {
    let checkpoint = Checkpoint::open(&support::fixture("checkpoint.bin")).unwrap();
    let weight = checkpoint.values("weight", &[2, 3]).unwrap();
    assert_eq!(weight, [1.5, -2.0, 0.25, 3.0, 4.0, -0.5]);
    // A part of a longer storage.
    let view = checkpoint.values("view", &[2, 3]).unwrap();
    assert_eq!(view, [4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    assert_eq!(checkpoint.values("scalar", &[]).unwrap(), [0.5]);
    let refused = |name: &str, shape: &[usize]| checkpoint.values(name, shape).unwrap_err();
    assert_eq!(refused("weight", &[3, 2]), "weight is [2, 3], expected [3, 2]");
    let transposed = Checkpoint::open(&support::fixture("transposed.bin")).unwrap();
    let error = transposed.values("weight", &[3, 2]).unwrap_err();
    assert_eq!(error, "weight does not hold its rows in order");
    // Other types and names are not there.
    for name in ["half", "steps", "other"] {
        assert_eq!(refused(name, &[2]), format!("the model lacks a float32 {name}"));
    }
}

/// NeMo's archive: a tar file with a state dict in it.
#[test]
fn a_state_dict_is_read_from_a_tar_archive() {
    let whole = std::fs::read(support::fixture("checkpoint.bin")).unwrap();
    let member = |name: &str, content: &[u8]| {
        let mut block = vec![0u8; 512];
        block[..name.len()].copy_from_slice(name.as_bytes());
        block[124..135].copy_from_slice(format!("{:011o}", content.len()).as_bytes());
        block[257..263].copy_from_slice(b"ustar\0");
        block.extend(content);
        block.resize(block.len().next_multiple_of(512), 0);
        block
    };
    let path = std::env::temp_dir().join(format!("gufo-redimnet2-{}.nemo", std::process::id()));
    let open = |archive: &[u8], name: &str| {
        std::fs::write(&path, archive).unwrap();
        Checkpoint::open_packed(&path, name)
            .map_err(|error| error.split_once(": ").unwrap().1.to_owned())
    };
    let end = [0; 1024];
    for name in ["weights.ckpt", "./weights.ckpt"] {
        let archive =
            [&member("config.yaml", b"model: 1")[..], &member(name, &whole), &end].concat();
        let checkpoint = open(&archive, "weights.ckpt").unwrap();
        let weight = checkpoint.values("weight", &[2, 3]).unwrap();
        assert_eq!(weight, [1.5, -2.0, 0.25, 3.0, 4.0, -0.5]);
        let refused = |archive: &[u8], name: &str| open(archive, name).err().unwrap();
        assert_eq!(refused(&archive, "other.ckpt"), "the archive has no other.ckpt");
        assert_eq!(refused(&whole, "weights.ckpt"), "the archive has no weights.ckpt");
        for len in (1..archive.len() - 1536).step_by(97) {
            refused(&archive[..len], "weights.ckpt");
        }
    }
    std::fs::remove_file(&path).unwrap();
}

/// Whatever a file holds, the reader answers with an error at most.
#[test]
fn damaged_checkpoints_are_refused() {
    let whole = std::fs::read(support::fixture("checkpoint.bin")).unwrap();
    let path = std::env::temp_dir().join(format!("gufo-redimnet2-{}.bin", std::process::id()));
    let open = |bytes: &[u8]| {
        std::fs::write(&path, bytes).unwrap();
        Checkpoint::open(&path).map(|_| ())
    };
    open(&whole).unwrap();
    for len in (1..whole.len()).step_by(7) {
        open(&whole[..len]).unwrap_err();
    }
    let mut refused = 0;
    for at in 0..whole.len() {
        for value in [0, 0xFF, whole[at] ^ 1] {
            let mut bytes = whole.clone();
            bytes[at] = value;
            refused += usize::from(open(&bytes).is_err());
        }
    }
    assert!(refused > whole.len() / 4, "{refused}");
    // A call of anything a state dict does not call.
    let name = b"_rebuild_tensor_v2";
    let at = whole.windows(name.len()).position(|bytes| bytes == name).unwrap();
    let mut bytes = whole;
    bytes[at..at + name.len()].copy_from_slice(b"_rebuild_tensor_v3");
    let error = open(&bytes).unwrap_err();
    std::fs::remove_file(&path).unwrap();
    let expected = "the pickle calls torch._utils _rebuild_tensor_v3, which a state dict does not";
    assert!(error.ends_with(expected), "{error}");
}

#[test]
fn the_checkpoints_configuration_is_supported() {
    let text = std::fs::read_to_string(support::fixture("config.json")).unwrap();
    config::check(&text).unwrap();
    let refused = |from: &str, to: &str| {
        let changed = text.replace(from, to);
        assert_ne!(changed, text, "{from}");
        config::check(&changed).unwrap_err()
    };
    let error = refused("\"model_type\": \"redimnet2\"", "\"model_type\": \"redimnet\"");
    assert_eq!(error, "config.json model_type is not redimnet2");
    let error = refused("\"b6\"", "\"b3\"");
    assert_eq!(error, "ReDimNet2 variant \"b3\" is not supported, only b6");
    let error = refused("\"embed_dim\": 192", "\"embed_dim\": 256");
    assert_eq!(error, "config.json embed_dim is 256, expected 192");
}

#[test]
fn the_front_end_matches_the_reference() {
    let samples = support::clip("short");
    let actual = Features::default().compute(&samples);
    let expected = support::golden("short.features");
    assert_eq!((actual.len(), frames(samples.len())), (expected.len(), expected.len() / BINS));
    let largest = actual.iter().zip(&expected).map(|(a, e)| (a - e).abs()).fold(0.0, f32::max);
    println!("largest difference {largest:.2e}");
    assert!(largest < 2e-3, "{largest}");

    assert_eq!([239, 240, 399, 400].map(frames), [0, 1, 1, 2]);
    assert!(Features::default().compute(&samples[..100]).is_empty());
    // Silence has the same value everywhere, so nothing is left of it.
    assert!(Features::default().compute(&[0.0; 1600]).iter().all(|value| value.abs() < 1e-5));
}
