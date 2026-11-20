//! Generations of Gufo 0.35.0's image server on Qwen-Image-2.1-Turbo and on
//! the base model with a published DoRA adapter, guided, image to image and
//! multi-reference requests included, replayed through [`Model::generate`]:
//! the RGBA SHA-256 of every image must equal the C++ server's
//! (`tests/fixtures/qwen-image-0.35.json`).
//!
//! The fixture holds the replayable cases of an HTTP comparison of the C++
//! v0.35.0 release server with `gufo serve image` (generations, and edits of
//! synthetic patterns; the comparison also covered edits of files and the
//! A1111 routes), kept with the C++ PNGs in the local reference fixtures
//! (`qwen-image-0.35`).
//! The checkpoints (`QWEN_IMAGE_21_TURBO_ROOT`, else the pinned Turbo
//! snapshot in the Hugging Face cache) and the adapter
//! (`QWEN_IMAGE_21_LORA`, else `e-n-v-y/Qwen-Image-2.1-Fix` at 5b2c7be6 in
//! the cache) must be local; the tests fail without them.
//!
//! cargo test --profile gpu-test -p gufo-qwen-image-21 --features gpu,models --test checkpoints

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use gufo_core::json::{self, Value};
use gufo_qwen_image_21::{Image, Lora, Model, Request};
use sha2::{Digest, Sha256};

/// One checkpoint (about 31 GiB) on the device at a time.
static DEVICE: Mutex<()> = Mutex::new(());

fn hub(relative: &str) -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap())
        .join(".cache/huggingface/hub")
        .join(relative)
}

fn turbo_root() -> PathBuf {
    std::env::var_os("QWEN_IMAGE_21_TURBO_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            hub("models--Qwen--Qwen-Image-2.1-Turbo/snapshots/\
                 fc13ba1986fcb905854dc8de2f52eee395f49b5b")
        })
}

fn adapter() -> PathBuf {
    std::env::var_os("QWEN_IMAGE_21_LORA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            hub("models--e-n-v-y--Qwen-Image-2.1-Fix/snapshots/\
                 5b2c7be6ced92cc2e09f9309ad00567b3a3bb6ce/qwen-image-2.1-fix-1.0-comfy.safetensors")
        })
}

fn cases(model: &str) -> Vec<Value> {
    let fixture =
        json::parse(&std::fs::read(common::fixture("qwen-image-0.35.json")).unwrap()).unwrap();
    fixture
        .find("generations")
        .unwrap()
        .items()
        .iter()
        .filter(|case| case.member_str("model", "") == model)
        .cloned()
        .collect()
}

/// A synthetic pattern image of the fixture.
fn pattern(image: &Value) -> Image {
    common::pattern(
        image.member_double("width", 0.0) as i32,
        image.member_double("height", 0.0) as i32,
        image.member_double("pattern", 0.0) as u32,
    )
}

/// Runs the cases in fixture order (adapter switches follow the server's
/// request order) and returns the mismatching ones.
fn replay(model: &Model, cases: &[Value]) -> Vec<String> {
    let mut mismatches = Vec::new();
    for case in cases {
        let request = Request {
            images: case
                .find("images")
                .map(|images| images.items().iter().map(pattern).collect())
                .unwrap_or_default(),
            negative_prompt: case.member_str("negative_prompt", ""),
            guidance_scale: case
                .find("guidance_scale")
                .map(|scale| scale.as_double(0.0) as f32),
            init_image: case.find("init_image").map(pattern),
            strength: case.member_double("strength", 1.0),
            prompt: case.member_str("prompt", ""),
            width: case.member_double("width", 0.0) as i32,
            height: case.member_double("height", 0.0) as i32,
            steps: case.member_double("steps", 0.0) as i32,
            seed: case.member_double("seed", 0.0) as u64,
            loras: case
                .find("loras")
                .map(|loras| {
                    loras
                        .items()
                        .iter()
                        .map(|lora| Lora {
                            name: lora.member_str("name", ""),
                            scale: lora.member_double("scale", 1.0) as f32,
                        })
                        .collect()
                })
                .unwrap_or_default(),
        };
        let generation = model.generate(&request, None, None).unwrap();
        let digest: String = Sha256::digest(&generation.image.rgba)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let expected_steps = case.member_double("executed_steps", 0.0) as i32;
        assert_eq!(
            generation.metrics.steps,
            expected_steps,
            "{}",
            case.member_str("name", "")
        );
        if digest != case.member_str("rgba_sha256", "") {
            mismatches.push(case.member_str("name", ""));
        }
    }
    mismatches
}

#[test]
fn turbo_generations_match_the_cpp_server() {
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let model = Model::load(&turbo_root()).unwrap();
    assert!(model.sampling().is_turbo());
    model.add_lora("fix", &adapter()).unwrap();
    let cases = cases("turbo");
    assert!(!cases.is_empty());
    assert_eq!(replay(&model, &cases), Vec::<String>::new());
}

#[test]
fn adapter_generations_match_the_cpp_server() {
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let model = Model::load(&common::model_root()).unwrap();
    let info = model.add_lora("fix", Path::new(&adapter())).unwrap();
    assert_eq!(info.format, "peft+dora+gate_up");
    let cases = cases("base");
    assert!(!cases.is_empty());
    assert_eq!(replay(&model, &cases), Vec::<String>::new());
}
