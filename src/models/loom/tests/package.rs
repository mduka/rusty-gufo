//! The package layer (upstream's `tests/package_test.cpp`): the preset per
//! GPU, parameter files found by origin (the layout `gufo model install`
//! writes), and a loom-fun repository resolved to a model. No GPU, no Loom,
//! no network.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use gufo_core::json;
use gufo_loom::package::{self, Gpu, Override};
use gufo_loom::source;
use gufo_model::source::Hub;

const CARD: &str = r#"{
  "schema_version": 1,
  "model": {"id": "Test/Model"},
  "programs": {"source": {"inputs": ["program/service.loom"]}},
  "services": {"chat": {"kind": "text", "version": 1}},
  "variants": {"gguf": {"services": {"chat": {"programs": ["source"],
    "parameters": {
      "model": {"files": [{"path": "parameter/model-Q4_K_M.gguf", "format": "gguf",
                           "origin": "@checkpoint/sub/model-Q4_K_M.gguf"}]},
      "draft": {"files": [{"path": "parameter/draft.gguf", "format": "gguf",
                           "origin": "@drafter/draft.gguf"}]}}}}}},
  "presets": {
    "chat": {"service": "chat", "variant": "gguf"},
    "chat-r9700": {"service": "chat", "variant": "gguf"},
    "chat-16gb": {"service": "chat", "variant": "gguf"}},
  "origins": {"checkpoint": {"kind": "hf", "repository": "a/b", "revision": "x"},
              "drafter": {"kind": "hf", "repository": "c/d", "revision": "y"}}
}"#;

fn write(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn gpu(target: &str, gib: u64) -> Gpu {
    Gpu { target: target.into(), memory_bytes: gib << 30 }
}

fn strix() -> Gpu {
    gpu("gfx1151", 128)
}

fn preset(card: &json::Value, target: &str, gib: u64) -> (String, String) {
    let choice = package::choose_preset(card, &gpu(target, gib)).unwrap();
    (choice.preset, choice.warning)
}

#[test]
fn presets_follow_the_gpu() {
    let card = json::parse_str(CARD).unwrap();
    assert_eq!(preset(&card, "gfx1151", 128).0, "chat", "Strix Halo serves chat");
    assert_eq!(preset(&card, "gfx1201", 32).0, "chat-r9700");
    assert_eq!(preset(&card, "gfx1201", 16).0, "chat-16gb");
    let apus = json::parse_str(
        r#"{"presets": {"chat": {"variant": "gguf"}, "chat-gfx1150": {"variant": "gguf"}, "chat-gfx1152": {"variant": "gguf"}}}"#,
    )
    .unwrap();
    assert_eq!(preset(&apus, "gfx1150", 64).0, "chat-gfx1150");
    assert_eq!(preset(&apus, "gfx1152", 32).0, "chat-gfx1152");
    assert_eq!(
        preset(&card, "gfx1152", 32),
        ("chat".to_owned(), String::new()),
        "gfx1152 without its preset serves chat, as published"
    );
    for target in ["gfx1200", "gfx90a", ""] {
        let (name, warning) = preset(&card, target, 16);
        let gpu_name = if target.is_empty() { "unknown GPU" } else { target };
        assert_eq!(name, "chat");
        assert!(warning.contains(&format!("no preset for {gpu_name}")), "{warning}");
    }
    let (name, warning) = preset(&apus, "gfx1201", 32);
    assert!(name == "chat" && !warning.is_empty());
    // A card that names its presets for its service (Qwen4 35B-A3B's).
    let vision = json::parse_str(
        r#"{"presets": {"vision-mtp": {}, "vision-mtp-512k": {}, "vision-mtp-32k": {}}}"#,
    )
    .unwrap();
    for target in ["gfx1151", "gfx1150", "gfx1201"] {
        let (name, warning) = preset(&vision, target, 128);
        assert_eq!(name, "vision-mtp", "no chat preset: the first one on {target}");
        assert!(warning.contains("serving its first preset vision-mtp"), "{warning}");
    }
    let other_gpus = json::parse_str(r#"{"presets": {"chat-r9700": {}, "x": {}}}"#).unwrap();
    assert_eq!(preset(&other_gpus, "gfx1151", 128).0, "x", "never another GPU's chat- preset");
    let none = json::parse_str(r#"{"presets": {"chat-r9700": {}, "chat-16gb": {}}}"#).unwrap();
    let error = package::choose_preset(&none, &gpu("gfx1151", 128)).unwrap_err();
    assert!(error.message().contains("no gfx1151 preset"), "only other GPUs' presets");
    let (name, warning) =
        preset(&json::parse_str(r#"{"presets": {"a": {}, "b": {}}}"#).unwrap(), "gfx1200", 16);
    assert!(name == "a" && warning.contains("no chat preset"), "{name}: {warning}");
    let single = json::parse_str(r#"{"presets": {"chat": {"variant": "gguf"}}}"#).unwrap();
    assert_eq!(preset(&single, "gfx1201", 32).0, "", "one preset: Loom picks it");
}

/// A package directory and a private temporary directory.
fn dirs() -> (tempfile::TempDir, tempfile::TempDir) {
    (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap())
}

fn resolve(
    root: &Path,
    overrides: &BTreeMap<String, Override>,
    temp: &Path,
) -> Result<package::Resolved, String> {
    package::resolve_in(&root.to_string_lossy(), overrides, &strix(), "", temp)
        .map_err(|error| error.message().to_owned())
}

#[test]
fn installed_layouts_link_files_found_by_origin() {
    let (root, temp) = dirs();
    let root = root.path();
    write(&root.join("model.json"), CARD);
    write(&root.join("program/service.loom"), "program");
    write(&root.join("tokenizer.json"), "{}");
    write(&root.join("sub/model-Q4_K_M.gguf"), "weights");
    write(&root.join("draft.gguf"), "draft");
    let overlay: PathBuf;
    {
        let resolved = resolve(root, &BTreeMap::new(), temp.path()).unwrap();
        assert_eq!(resolved.preset, "chat");
        overlay = resolved.overlay.clone().expect("a links directory");
        assert_eq!(resolved.load_path, overlay.to_string_lossy());
        assert_eq!(
            fs::read_to_string(overlay.join("parameter/model-Q4_K_M.gguf")).unwrap(),
            "weights"
        );
        assert!(overlay.join("parameter/draft.gguf").exists());
        assert!(overlay.join("program/service.loom").exists());
        assert!(overlay.join("model.json").exists());
    }
    assert!(!overlay.exists(), "removed with the value");
}

#[test]
fn fetched_layouts_open_in_place() {
    let (root, temp) = dirs();
    let root = root.path();
    write(&root.join("model.json"), CARD);
    write(&root.join("parameter/model-Q4_K_M.gguf"), "weights");
    write(&root.join("parameter/draft.gguf"), "draft");
    let resolved = resolve(root, &BTreeMap::new(), temp.path()).unwrap();
    assert!(resolved.overlay.is_none());
    assert_eq!(resolved.load_path, root.to_string_lossy());
}

#[test]
fn options_replace_their_groups_file() {
    let (root, temp) = dirs();
    let elsewhere = tempfile::tempdir().unwrap();
    let root = root.path();
    write(&root.join("model.json"), CARD);
    write(&root.join("sub/model-Q4_K_M.gguf"), "weights");
    write(&root.join("parameter/draft.gguf"), "packaged draft");
    let draft = elsewhere.path().join("my-draft.gguf");
    write(&draft, "draft");
    let given = |group: &str, file: PathBuf, option: &str| {
        BTreeMap::from([(group.to_owned(), Override { file, option: option.into() })])
    };
    {
        let resolved =
            resolve(root, &given("draft", draft.clone(), "--mtp-model"), temp.path()).unwrap();
        let overlay = resolved.overlay.clone().unwrap();
        assert_eq!(fs::read_to_string(overlay.join("parameter/draft.gguf")).unwrap(), "draft");
        assert_eq!(
            fs::read_to_string(overlay.join("parameter/model-Q4_K_M.gguf")).unwrap(),
            "weights"
        );
    }
    let error = resolve(root, &given("vision", draft, "--mmproj"), temp.path()).unwrap_err();
    assert!(
        error.contains("--mmproj replaces the package's vision file, but this preset has none"),
        "{error}"
    );
    let missing = elsewhere.path().join("missing.gguf");
    let error = resolve(root, &given("draft", missing, "--mtp-model"), temp.path()).unwrap_err();
    assert!(error.contains("is not a file"), "{error}");
}

#[test]
fn missing_files_are_named_with_their_origin() {
    let (root, temp) = dirs();
    let root = root.path();
    write(&root.join("model.json"), CARD);
    write(&root.join("sub/model-Q4_K_M.gguf"), "weights");
    let error = resolve(root, &BTreeMap::new(), temp.path()).unwrap_err();
    assert!(error.contains("parameter/draft.gguf (@drafter/draft.gguf)"), "{error}");
    assert!(error.contains("gufo model install"));
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0, "nothing left behind");
}

#[test]
fn stale_directories_go_and_linked_directories_become_real() {
    let (root, temp) = dirs();
    let root = root.path();
    // A private directory whose owner lock nobody holds is removed; a locked
    // one is kept.
    let stale = temp.path().join("gufo_loom_999999999_abcdef");
    write(&stale.join("model.json"), "{}");
    write(&stale.join(".owner"), "");
    let live = temp.path().join("gufo_loom_999999998_abcdef");
    write(&live.join(".owner"), "");
    let owner = fs::OpenOptions::new().read(true).write(true).open(live.join(".owner")).unwrap();
    rustix::fs::flock(&owner, rustix::fs::FlockOperation::NonBlockingLockExclusive).unwrap();
    write(&root.join("model.json"), CARD);
    write(&root.join("sub/model-Q4_K_M.gguf"), "weights");
    write(&root.join("draft.gguf"), "draft");
    // The package's own parameter/ directory, reached through a link.
    let shared = tempfile::tempdir().unwrap();
    write(&shared.path().join("extra.bin"), "x");
    std::os::unix::fs::symlink(shared.path(), root.join("parameter")).unwrap();
    {
        let resolved = resolve(root, &BTreeMap::new(), temp.path()).unwrap();
        let overlay = resolved.overlay.clone().unwrap();
        assert!(!stale.exists(), "a dead process's directory is removed");
        assert!(live.exists(), "a live process's directory is kept");
        assert!(overlay.join("parameter/extra.bin").exists());
        assert!(overlay.join("parameter/model-Q4_K_M.gguf").exists());
        assert!(!overlay.join("parameter").is_symlink(), "a real directory");
    }
    drop(owner);
    fs::remove_file(root.join("parameter")).unwrap();
    write(&root.join("parameter"), "a file");
    let error = resolve(root, &BTreeMap::new(), temp.path()).unwrap_err();
    assert!(error.contains("expects a directory"), "{error}");
}

#[test]
fn packages_for_another_sdk_series_are_refused() {
    let (root, temp) = dirs();
    let root = root.path();
    write(&root.join("model.json"), CARD);
    write(&root.join("sub/model-Q4_K_M.gguf"), "weights");
    write(&root.join("draft.gguf"), "draft");
    let refused = |runtime: &str| {
        package::resolve_in(
            &root.to_string_lossy(),
            &BTreeMap::new(),
            &Gpu::default(),
            runtime,
            temp.path(),
        )
        .err()
        .is_some_and(|error| error.message().contains("built for Loom SDK"))
    };
    assert!(!refused("0.2.0"), "no llm_config.json: nothing to check");
    write(&root.join("llm_config.json"), r#"{"chat": {}}"#);
    assert_eq!(package::package_sdk(root), "0.1.0");
    assert!(refused("0.2.0"));
    write(&root.join("llm_config.json"), r#"{"sdk": {"hrx_loom": "0.2.0", "source": "pypi"}}"#);
    assert!(!refused("0.2.0") && !refused("0.2.1"), "same series serves");
    assert!(refused("0.3.0"));
    assert!(!refused(""), "no runtime version: nothing to check");
    assert_eq!(package::sdk_series("0.2.0"), "0.2");
    assert_eq!(package::sdk_series("1.10.3"), "1.10");
}

#[test]
fn card_paths_stay_inside_the_package() {
    assert!(package::safe_relative("parameter/a.gguf"));
    assert!(!package::safe_relative("../a.gguf"));
    assert!(!package::safe_relative("parameter/../../a"));
    assert!(!package::safe_relative("/etc/passwd"));
    assert!(!package::safe_relative("a//b"));
    let (root, temp) = dirs();
    let root = root.path();
    write(&root.join("model.json"), &CARD.replacen("parameter/draft.gguf", "../escaped.gguf", 1));
    write(&root.join("sub/model-Q4_K_M.gguf"), "weights");
    write(&root.join("draft.gguf"), "draft");
    let error = resolve(root, &BTreeMap::new(), temp.path()).unwrap_err();
    assert!(error.contains("invalid parameter path"), "{error}");
}

#[test]
fn probes_claim_loom_text_cards_only() {
    let root = tempfile::tempdir().unwrap();
    assert!(!gufo_loom::probe(root.path()));
    write(&root.path().join("model.json"), CARD);
    assert!(gufo_loom::probe(root.path()));
    assert!(gufo_loom::probe(&root.path().join("model.json")));
    write(
        &root.path().join("model.json"),
        r#"{"schema_version":1,"programs":{},"services":{"up":{"kind":"image"}}}"#,
    );
    assert!(!gufo_loom::probe(root.path()));
}

/// A Hub that serves one package: `sdk` in its llm_config.json, `tags` in
/// its refs, and a card with a checkpoint and a drafter origin.
struct FakeHub {
    sdk: String,
    tags: String,
    kind: String,
    drafter: String,
}

fn hub(sdk: &str, tags: &str) -> FakeHub {
    FakeHub { sdk: sdk.into(), tags: tags.into(), kind: "text".into(), drafter: "drafter".into() }
}

impl Hub for FakeHub {
    fn api(&self, path: &str) -> gufo_model::Result<String> {
        Ok(match path {
            "models/loom-fun/Test-loom/refs" => {
                format!(r#"{{"tags":[{}],"branches":[]}}"#, self.tags)
            }
            "models/loom-fun/Test-loom" => format!(r#"{{"sha":"{}"}}"#, "a".repeat(40)),
            "models/org/Test-GGUF" => r#"{"cardData":{"license":"apache-2.0"}}"#.into(),
            _ => r#"{"tags":["license:mit"]}"#.into(),
        })
    }

    fn file(&self, _repo: &str, _revision: &str, path: &str) -> gufo_model::Result<String> {
        if path == "llm_config.json" {
            return Ok(format!(r#"{{"sdk":{{"hrx_loom":"{}"}}}}"#, self.sdk));
        }
        let weights = "c".repeat(40);
        let (kind, drafter) = (&self.kind, &self.drafter);
        Ok(format!(
            r#"{{"schema_version":1,"programs":{{}},"model":{{"id":"Org/Test"}},"services":{{"chat":{{"kind":"{kind}"}}}},"origins":{{"checkpoint":{{"kind":"hf","repository":"org/Test-GGUF","revision":"{weights}"}},"{drafter}":{{"kind":"hf","repository":"org/Draft","revision":"{weights}"}}}},"variants":{{"v":{{"services":{{"chat":{{"parameters":{{"m":{{"files":[{{"path":"parameter/a.gguf","origin":"@checkpoint/a.gguf"}},{{"path":"parameter/mmproj.gguf","origin":"@checkpoint/mmproj.gguf"}}]}},"d":{{"files":[{{"path":"parameter/d.gguf","origin":"@{drafter}/sub/d.gguf"}}]}}}}}}}}}}}}}}"#
        ))
    }
}

#[test]
fn loom_fun_repositories_resolve_to_models() {
    // The default branch serves a package built for this SDK series.
    let model = source::resolve("loom-fun/Test-loom", &hub("0.2.0", ""), "0.2.0").unwrap();
    assert_eq!(model.id, "test-loom");
    assert_eq!(model.components.len(), 3);
    let package = &model.components[0];
    assert_eq!(package.option, "--model");
    assert_eq!(package.revision, "a".repeat(40));
    assert!(package.include.is_empty() && !package.exclude.is_empty());
    let checkpoint = &model.components[1];
    assert_eq!(checkpoint.role, "checkpoint");
    assert_eq!(checkpoint.repo, "org/Test-GGUF");
    assert_eq!(checkpoint.include, ["a.gguf", "mmproj.gguf"]);
    assert_eq!(checkpoint.entry, ".");
    assert!(model.components[2].option.is_empty());
    assert_eq!(model.components[2].entry, "sub/d.gguf");
    assert_eq!(model.license, "apache-2.0; drafter (org/Draft): mit");
    assert_eq!(model.description, "Org/Test on AMD Loom (loom-fun/Test-loom)");
    // A v<sdk> tag wins over the default branch.
    let tag = format!(r#"{{"name":"v0.2.0","targetCommit":"{}"}}"#, "b".repeat(40));
    let model = source::resolve("loom-fun/Test-loom", &hub("0.2.0", &tag), "0.2.0").unwrap();
    assert_eq!(model.components[0].revision, "b".repeat(40));
    // Any Hugging Face origin installs, without an option.
    let quantized = FakeHub { drafter: "quantized".into(), ..hub("0.2.0", "") };
    let model = source::resolve("loom-fun/Test-loom", &quantized, "0.2.0").unwrap();
    assert_eq!(model.components[2].role, "quantized");
    assert_eq!(model.components[2].include, ["sub/d.gguf"]);
    assert!(source::resolve("loom-fun/Test-loom", &hub("0.3.0", ""), "0.2.0").is_err());
    let image = FakeHub { kind: "image".into(), ..hub("0.2.0", "") };
    assert!(source::resolve("loom-fun/Test-loom", &image, "0.2.0").is_err());
    assert!(source::resolve("other/Test-loom", &hub("0.2.0", ""), "0.2.0").is_err());
    assert_eq!(source::model_id("loom-fun/unsloth-Qwen3.5-2B-loom"), "unsloth-qwen3.5-2b-loom");
}
