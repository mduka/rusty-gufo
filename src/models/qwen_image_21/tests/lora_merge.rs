//! LoRA merges into the checkpoint's transformer weights against the C++
//! engine: two synthetic adapters cover every merge path (low-rank pairs of
//! ranks 1 to 16 through `hipblasSgemm`, `.diff` deltas of 2-D and 1-D
//! weights through `hipblasSaxpy`, DoRA through the `Dora` kernel, a fused
//! `img_mlp.gate_up` with DoRA, `.alpha`/`.scale`/metadata scales, BF16,
//! F16 and F32 tensors, packed and unpacked targets).
//!
//! `merged_weights_match_cpp_lora_dump` compares the SHA-256 of every merged
//! weight (row-major FP32 of the BF16 result) with
//! `tests/fixtures/lora-merge.json`, recorded from Gufo v0.34.0's
//! `tools/models/qwen_image_21/lora_dump.cpp` on the same files:
//!
//! ```sh
//! # The adapters, written by this test:
//! QWEN_IMAGE_LORA_DIR=$DIR cargo test --profile gpu-test -p gufo-qwen-image-21 \
//!   --features gpu,models --test lora_merge -- --ignored write_synthetic_adapters
//! # The C++ dumps (lora_dump built against the v0.34.0 tree like
//! # cpp/dump-0.34/build.sh builds the other tools, linking
//! # libgufo_qwen_image_21{,_hip}.a; both scripts are kept in
//! # the local reference fixtures, qwen-image-0.34/lora-merge), one directory per
//! # case of tests/fixtures/lora-merge.json, with the --tensor list of
//! # TENSORS below:
//! lora_dump $MODEL $DUMPS/paths-0.7 --lora paths=$DIR/paths.safetensors --scale 0.7 \
//!   --tensor transformer.img_in.weight ...
//! # The fixture from the dumps:
//! QWEN_IMAGE_LORA_DUMPS=$DUMPS cargo test ... --test lora_merge -- --ignored record_cpp_fixture
//! ```
//!
//! `adapter_switches_rebuild_from_the_checkpoint` follows the tool's
//! `--switch-check`: switching between adapter sets rebuilds the changed
//! targets from the checkpoint, so every set reproduces its weights exactly.
//!
//! cargo test --profile gpu-test -p gufo-qwen-image-21 --features gpu,models --test lora_merge

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use gufo_core::json::{self, Value};
use gufo_qwen_image_21::lora::{Adapter, Term, load_adapter};
use gufo_qwen_image_21::runtime::{Matrix, Runtime};
use gufo_qwen_image_21::weights::Weights;
use sha2::{Digest, Sha256};

/// One checkpoint transformer (about 14 GiB) on the device at a time.
static DEVICE: Mutex<()> = Mutex::new(());

/// `splitmix64`: the deterministic source of every synthetic value.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// How a synthetic tensor's elements are drawn.
#[derive(Clone, Copy)]
enum Fill {
    /// `±2^e · 1.m` with `e` in `low..=high`, from the hash.
    Random { low: i32, high: i32 },
    /// Positive, in [0.5, 2), with seven mantissa bits (DoRA magnitudes).
    Magnitude,
    /// One value.
    Constant(f32),
}

struct Tensor {
    name: String,
    shape: Vec<usize>,
    dtype: &'static str,
    fill: Fill,
}

fn tensor(name: &str, shape: &[usize], dtype: &'static str, fill: Fill) -> Tensor {
    Tensor {
        name: name.to_owned(),
        shape: shape.to_vec(),
        dtype,
        fill,
    }
}

/// Element `i` of `tensor`, exactly representable in its dtype.
fn value(tensor: &Tensor, seed: u64, i: usize) -> f32 {
    let h = mix(seed ^ mix(i as u64));
    match tensor.fill {
        Fill::Constant(value) => value,
        Fill::Magnitude => {
            let mantissa = 1.0 + ((h >> 20) & 0x7f) as f32 / 128.0;
            mantissa * if h & 2 == 0 { 0.5 } else { 1.0 }
        }
        Fill::Random { low, high } => {
            let span = (high - low + 1) as u64;
            let exponent = low + ((h >> 8) % span) as i32;
            // Seven mantissa bits fit BF16; F16 and F32 hold them too.
            let mantissa = 1.0 + ((h >> 20) & 0x7f) as f32 / 128.0;
            let sign = if h & 1 == 0 { 1.0 } else { -1.0 };
            sign * mantissa * 2f32.powi(exponent)
        }
    }
}

fn encode(value: f32, dtype: &str) -> Vec<u8> {
    match dtype {
        "F32" => value.to_le_bytes().to_vec(),
        "BF16" => {
            let bits = value.to_bits();
            assert_eq!(bits & 0xffff, 0, "{value} is not a BF16 value");
            ((bits >> 16) as u16).to_le_bytes().to_vec()
        }
        _ => {
            // F16: normal values with at most ten mantissa bits.
            let bits = value.to_bits();
            let exponent = ((bits >> 23) & 0xff) as i32 - 127;
            assert!((-14..=15).contains(&exponent) && bits & 0x1fff == 0);
            let half = ((bits >> 16) & 0x8000) as u16
                | (((exponent + 15) as u16) << 10)
                | ((bits >> 13) & 0x3ff) as u16;
            half.to_le_bytes().to_vec()
        }
    }
}

/// A safetensors file of `tensors` (in order) with optional metadata.
fn write_adapter(path: &Path, tensors: &[Tensor], seed: u64, metadata: &str) {
    let mut header = String::from("{");
    if !metadata.is_empty() {
        header += &format!("\"__metadata__\":{metadata}");
    }
    let mut payload = Vec::new();
    for (index, tensor) in tensors.iter().enumerate() {
        let begin = payload.len();
        let count: usize = tensor.shape.iter().product();
        for i in 0..count {
            payload.extend(encode(
                value(tensor, seed ^ ((index as u64) << 32), i),
                tensor.dtype,
            ));
        }
        if header.len() > 1 {
            header.push(',');
        }
        let shape: Vec<String> = tensor.shape.iter().map(usize::to_string).collect();
        header += &format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{begin},{}]}}",
            tensor.name,
            tensor.dtype,
            shape.join(","),
            payload.len()
        );
    }
    header.push('}');
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&payload);
    std::fs::write(path, out).unwrap();
}

const SMALL: Fill = Fill::Random { low: -9, high: -5 };

/// `paths`: one module per merge path. `overlap`: shares block 0's to_q
/// with `paths` and patches weights `paths` does not.
fn write_synthetic(dir: &Path) -> [(&'static str, PathBuf); 2] {
    std::fs::create_dir_all(dir).unwrap();
    let paths = dir.join("paths.safetensors");
    let b = "transformer_blocks.";
    write_adapter(
        &paths,
        &[
            // PEFT pair, BF16, rank 16, alpha 8 (scale 0.5); packed target.
            tensor(
                &format!("{b}0.attn.to_q.lora_A.weight"),
                &[16, 4096],
                "BF16",
                SMALL,
            ),
            tensor(
                &format!("{b}0.attn.to_q.lora_B.weight"),
                &[4096, 16],
                "BF16",
                SMALL,
            ),
            tensor(
                &format!("{b}0.attn.to_q.alpha"),
                &[],
                "F32",
                Fill::Constant(8.0),
            ),
            // DoRA, F32, rank 4, metadata alpha 2 (scale 0.5).
            tensor(
                &format!("{b}1.attn.to_k.lora_A.weight"),
                &[4, 4096],
                "F32",
                SMALL,
            ),
            tensor(
                &format!("{b}1.attn.to_k.lora_B.weight"),
                &[4096, 4],
                "F32",
                SMALL,
            ),
            tensor(
                &format!("{b}1.attn.to_k.dora_scale"),
                &[4096, 1],
                "F32",
                Fill::Magnitude,
            ),
            // Fused gate_up with DoRA, F16, rank 8.
            tensor(
                &format!("{b}2.img_mlp.gate_up.lora_A.weight"),
                &[8, 4096],
                "F16",
                SMALL,
            ),
            tensor(
                &format!("{b}2.img_mlp.gate_up.lora_B.weight"),
                &[24576, 8],
                "F16",
                SMALL,
            ),
            tensor(
                &format!("{b}2.img_mlp.gate_up.dora_scale"),
                &[24576],
                "F16",
                Fill::Magnitude,
            ),
            // kohya pair, BF16, rank 1, BF16 alpha 0.5.
            tensor(
                "lora_unet_transformer_blocks_3_img_mlp_out.lora_down.weight",
                &[1, 12288],
                "BF16",
                SMALL,
            ),
            tensor(
                "lora_unet_transformer_blocks_3_img_mlp_out.lora_up.weight",
                &[4096, 1],
                "BF16",
                SMALL,
            ),
            tensor(
                "lora_unet_transformer_blocks_3_img_mlp_out.alpha",
                &[],
                "BF16",
                Fill::Constant(0.5),
            ),
            // Diffs: 2-D F32, 1-D BF16 and F16.
            tensor("diffusion_model.img_in.diff", &[4096, 64], "F32", SMALL),
            tensor(&format!("{b}0.attn.norm_q.diff"), &[128], "BF16", SMALL),
            tensor("txt_in.text_norm.diff", &[4096], "F16", SMALL),
            // `.scale` itself, rank 2, packed 64-row output projection.
            tensor("proj_out.lora_down.weight", &[2, 4096], "BF16", SMALL),
            tensor("proj_out.lora_up.weight", &[64, 2], "BF16", SMALL),
            tensor("proj_out.scale", &[], "F32", Fill::Constant(0.3)),
            // Metadata alpha, F16 rank 4 and BF16 rank 2.
            tensor(
                "time_text_embed.timestep_embedder.linear_1.lora_A.weight",
                &[4, 256],
                "F16",
                SMALL,
            ),
            tensor(
                "time_text_embed.timestep_embedder.linear_1.lora_B.weight",
                &[4096, 4],
                "F16",
                SMALL,
            ),
            tensor("modulation.1.lora_A.weight", &[2, 4096], "BF16", SMALL),
            tensor("modulation.1.lora_B.weight", &[16384, 2], "BF16", SMALL),
        ],
        1,
        r#"{"lora_adapter_metadata":"{\"lora_alpha\": 2}"}"#,
    );
    let overlap = dir.join("overlap.safetensors");
    write_adapter(
        &overlap,
        &[
            tensor(
                &format!("{b}0.attn.to_q.lora_A.weight"),
                &[4, 4096],
                "BF16",
                SMALL,
            ),
            tensor(
                &format!("{b}0.attn.to_q.lora_B.weight"),
                &[4096, 4],
                "BF16",
                SMALL,
            ),
            tensor(
                &format!("{b}0.attn.to_v.lora_A.weight"),
                &[4, 4096],
                "BF16",
                SMALL,
            ),
            tensor(
                &format!("{b}0.attn.to_v.lora_B.weight"),
                &[4096, 4],
                "BF16",
                SMALL,
            ),
            tensor(&format!("{b}0.attn.norm_k.diff"), &[128], "F32", SMALL),
        ],
        2,
        "",
    );
    [("paths", paths), ("overlap", overlap)]
}

/// The patched targets of `paths` and one unpatched control, as the
/// `--tensor` list of the C++ dumps.
const TENSORS: [&str; 12] = [
    "transformer.img_in.weight",
    "transformer.modulation.1.weight",
    "transformer.proj_out.weight",
    "transformer.time_text_embed.timestep_embedder.linear_1.weight",
    "transformer.transformer_blocks.0.attn.norm_q.weight",
    "transformer.transformer_blocks.0.attn.to_q.weight",
    "transformer.transformer_blocks.0.attn.to_v.weight",
    "transformer.transformer_blocks.1.attn.to_k.weight",
    "transformer.transformer_blocks.2.img_mlp.gate_layer.weight",
    "transformer.transformer_blocks.2.img_mlp.proj.weight",
    "transformer.transformer_blocks.3.img_mlp.out.weight",
    "transformer.txt_in.text_norm.weight",
];

fn load(weights: &Weights, path: &Path) -> Arc<Adapter> {
    Arc::new(
        load_adapter(path, |name| {
            weights
                .get(name)
                .map(|w| w.shape.clone())
                .unwrap_or_default()
        })
        .unwrap(),
    )
}

/// `Select`: every patch of `adapters` with its strength, in order.
fn terms(adapters: &[(&Arc<Adapter>, f32)]) -> BTreeMap<String, Vec<Term>> {
    let mut terms: BTreeMap<String, Vec<Term>> = BTreeMap::new();
    for (adapter, strength) in adapters {
        for (patch, p) in adapter.patches().iter().enumerate() {
            terms.entry(p.target.clone()).or_default().push(Term {
                adapter: Arc::clone(adapter),
                patch,
                strength: *strength,
            });
        }
    }
    terms
}

/// `Switch`: drop, rebuild the changed targets; the number rebuilt.
fn switch(rt: &mut Runtime, weights: &Weights, terms: BTreeMap<String, Vec<Term>>) -> usize {
    let names = rt.set_loras(terms);
    for name in &names {
        rt.weight(weights, name).unwrap();
    }
    rt.synchronize().unwrap();
    names.len()
}

/// Row-major values: packed weights store 16-column panels, each row-major.
fn unpacked(rt: &mut Runtime, matrix: &Matrix) -> Vec<f32> {
    let values = rt.download(matrix).unwrap();
    if !matrix.packed {
        return values;
    }
    let (rows, cols) = (matrix.rows, matrix.cols);
    let mut result = vec![0.0f32; values.len()];
    for r in 0..rows {
        for c in 0..cols {
            result[r * cols + c] = values[c / 16 * rows * 16 + r * 16 + c % 16];
        }
    }
    result
}

fn sha256(values: &[f32]) -> String {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_le_bytes());
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn hashes(
    rt: &mut Runtime,
    weights: &Weights,
    names: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    names
        .iter()
        .map(|name| {
            let matrix = rt.weight(weights, name).unwrap();
            (name.clone(), sha256(&unpacked(rt, &matrix)))
        })
        .collect()
}

fn scratch(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()))
}

fn fixture_path() -> PathBuf {
    common::fixture("lora-merge.json")
}

#[test]
#[ignore = "writes the synthetic adapters to QWEN_IMAGE_LORA_DIR for the C++ lora_dump"]
fn write_synthetic_adapters() {
    let dir = PathBuf::from(std::env::var_os("QWEN_IMAGE_LORA_DIR").unwrap());
    for (name, path) in write_synthetic(&dir) {
        println!("{name}={}", path.display());
    }
}

#[test]
#[ignore = "writes tests/fixtures/lora-merge.json from the C++ dumps in QWEN_IMAGE_LORA_DUMPS"]
fn record_cpp_fixture() {
    let dumps = PathBuf::from(std::env::var_os("QWEN_IMAGE_LORA_DUMPS").unwrap());
    let mut cases = Vec::new();
    for (adapter, scale) in [("paths", 0.7), ("paths", 1.0)] {
        let directory = dumps.join(format!("{adapter}-{scale:?}"));
        let index = json::parse(&std::fs::read(directory.join("index.json")).unwrap()).unwrap();
        let mut tensors = Vec::new();
        for (name, shape) in index.members() {
            let bytes = std::fs::read(directory.join(format!("{name}.f32"))).unwrap();
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            tensors.push(Value::from(vec![
                Value::from(name.as_str()),
                shape.items()[0].clone(),
                shape.items()[1].clone(),
                Value::from(sha256(&values).as_str()),
            ]));
        }
        cases.push(
            Value::object()
                .with("adapter", adapter)
                .with("scale", scale)
                .with("tensors", Value::from(tensors)),
        );
    }
    let fixture = Value::object()
        .with(
            "comment",
            "SHA-256 of the row-major FP32 values of each merged BF16 weight, from Gufo \
             v0.34.0's tools/models/qwen_image_21/lora_dump.cpp on the synthetic adapters \
             of tests/lora_merge.rs over Qwen/Qwen-Image-2.1 b3179ad.",
        )
        .with("cases", Value::from(cases));
    std::fs::write(fixture_path(), fixture.dump().unwrap() + "\n").unwrap();
}

#[test]
fn merged_weights_match_cpp_lora_dump() {
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let weights = Weights::load(&common::model_root()).unwrap();
    let dir = scratch("gufo-image-lora-merge");
    let adapters = write_synthetic(&dir);
    let paths = load(&weights, &adapters[0].1);
    assert_eq!(
        paths.format(),
        "peft+kohya+down-up+alpha+scale+metadata-alpha+diff+dora+gate_up"
    );
    let fixture = json::parse(&std::fs::read(fixture_path()).unwrap()).unwrap();
    for case in fixture.find("cases").unwrap().items() {
        assert_eq!(case.member_str("adapter", ""), "paths");
        let scale = case.member_double("scale", 0.0) as f32;
        let mut rt = Runtime::new().unwrap();
        rt.set_loras(terms(&[(&paths, scale)]));
        let mut mismatches = Vec::new();
        for entry in case.find("tensors").unwrap().items() {
            let entry = entry.items();
            let name = entry[0].str();
            let matrix = rt.weight(&weights, name).unwrap();
            assert_eq!(
                (matrix.rows as f64, matrix.cols as f64),
                (entry[1].as_double(0.0), entry[2].as_double(0.0)),
                "{name}"
            );
            if sha256(&unpacked(&mut rt, &matrix)) != entry[3].str() {
                mismatches.push(name.to_owned());
            }
        }
        assert!(mismatches.is_empty(), "scale {scale}: {mismatches:?}");
        assert_eq!(case.find("tensors").unwrap().len(), TENSORS.len());
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn adapter_switches_rebuild_from_the_checkpoint() {
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let weights = Weights::load(&common::model_root()).unwrap();
    let dir = scratch("gufo-image-lora-switch");
    let [(_, a), (_, b)] = write_synthetic(&dir);
    let (a, b) = (load(&weights, &a), load(&weights, &b));
    let strength = 0.7;
    let targets = |adapter: &Adapter| -> BTreeSet<String> {
        adapter.patches().iter().map(|p| p.target.clone()).collect()
    };
    let (targets_a, targets_b) = (targets(&a), targets(&b));
    let names: BTreeSet<String> = targets_a.union(&targets_b).cloned().collect();
    let only_a: BTreeSet<String> = targets_a.difference(&targets_b).cloned().collect();
    let base = {
        let mut fresh = Runtime::new().unwrap();
        hashes(&mut fresh, &weights, &names)
    };
    let same = |actual: &BTreeMap<String, String>,
                expected: &BTreeMap<String, String>,
                set: &BTreeSet<String>| {
        set.iter()
            .filter(|name| actual[*name] != expected[*name])
            .count()
    };
    let mut rt = Runtime::new().unwrap();
    // A cold runtime builds every adapter target during the switch.
    assert_eq!(
        switch(&mut rt, &weights, terms(&[(&a, strength)])),
        targets_a.len()
    );
    let with_a = hashes(&mut rt, &weights, &names);
    switch(&mut rt, &weights, terms(&[(&b, strength)]));
    let with_b = hashes(&mut rt, &weights, &names);
    assert!(
        targets_b.iter().all(|name| with_b[name] != base[name]),
        "every target of B changes"
    );
    switch(&mut rt, &weights, terms(&[(&a, strength)]));
    let again = hashes(&mut rt, &weights, &names);
    // Adding B to A rebuilds only B's targets; A-only weights stay.
    let mut both = terms(&[(&a, strength)]);
    for (target, terms) in terms(&[(&b, strength)]) {
        both.entry(target).or_default().extend(terms);
    }
    assert_eq!(switch(&mut rt, &weights, both), targets_b.len());
    let with_ab = hashes(&mut rt, &weights, &names);
    switch(&mut rt, &weights, BTreeMap::new());
    let none = hashes(&mut rt, &weights, &names);
    assert_eq!(
        same(&with_b, &base, &only_a),
        0,
        "B restores A-only targets"
    );
    assert_eq!(same(&again, &with_a, &names), 0, "A, B, A is identical");
    assert_eq!(
        same(&with_ab, &with_a, &only_a),
        0,
        "A+B keeps A-only targets"
    );
    assert_eq!(
        same(&none, &base, &names),
        0,
        "none matches a fresh runtime"
    );
    // The shared target merges both adapters' terms in order.
    let shared = "transformer.transformer_blocks.0.attn.to_q.weight";
    assert!(with_ab[shared] != with_a[shared] && with_ab[shared] != with_b[shared]);
    let _ = std::fs::remove_dir_all(dir);
}
