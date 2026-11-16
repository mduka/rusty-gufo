//! The component cache's model identities
//! (`tests/models/qwen38_flash_next/continuation_identity_test.cpp`): the
//! compatibility identity byte for byte as C++ writes it (C++'s goldens in
//! `fixtures/continuation_identity`), its fingerprint checks, and a process
//! identity that tells models, contexts, modes, draft lengths and
//! concurrencies apart.

#![allow(clippy::unwrap_used)]

use gufo_qwen38_flash_next::continuation::{compatibility_identity, process_identity};

const ARTIFACT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const DRAFT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const YARN: &str =
    "absolute-yarn-v1;factor=0x1p+1;original=262144;beta_fast=0x1p+5;beta_slow=0x1p+0";

fn golden(name: &str, identity: &[u8]) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/continuation_identity")
        .join(format!("{name}.txt"));
    let expected = std::fs::read(&path).unwrap();
    assert!(
        identity == expected,
        "identity bytes differ: {}\n{}",
        path.display(),
        String::from_utf8_lossy(identity)
    );
}

fn flash(
    artifact: &str,
    draft: &str,
    mtp: bool,
    context: u32,
    tokens: u32,
    concurrency: u32,
    policy: &str,
) -> Vec<u8> {
    compatibility_identity(artifact, draft, mtp, context, tokens, concurrency, policy).unwrap()
}

#[test]
fn compatibility_identities_match_cpp() {
    for mtp in [false, true] {
        let m = u8::from(mtp);
        golden(
            &format!("draft-{m}"),
            &flash(ARTIFACT, DRAFT, mtp, 4096, 4, 1, "absolute-v1"),
        );
        golden(
            &format!("context-{m}"),
            &flash(ARTIFACT, DRAFT, mtp, 131_072, 4, 1, "absolute-v1"),
        );
        golden(
            &format!("position-{m}"),
            &flash(ARTIFACT, DRAFT, mtp, 4096, 4, 1, YARN),
        );
        golden(
            &format!("concurrency-{m}"),
            &flash(ARTIFACT, DRAFT, mtp, 4096, 4, 8, "absolute-v1"),
        );
        golden(
            &format!("tokens-{m}"),
            &flash(ARTIFACT, DRAFT, mtp, 4096, 7, 1, "absolute-v1"),
        );
    }
    golden(
        "artifact",
        &flash(DRAFT, ARTIFACT, true, 4096, 4, 1, "absolute-v1"),
    );
    // Without MTP the draft fingerprint is ignored.
    golden(
        "draft-0",
        &flash(ARTIFACT, "ignored", false, 4096, 4, 1, "absolute-v1"),
    );
}

#[test]
fn fingerprints_are_checked() {
    for bad in [
        String::new(),
        "a".repeat(63),
        "A".repeat(64),
        "g".repeat(64),
        "a".repeat(65),
    ] {
        assert_eq!(
            compatibility_identity(&bad, DRAFT, false, 4096, 4, 1, "absolute-v1").unwrap_err(),
            "Qwen3.8-Flash-Next disk cache requires an artifact fingerprint"
        );
        assert_eq!(
            compatibility_identity(ARTIFACT, &bad, true, 4096, 4, 1, "absolute-v1").unwrap_err(),
            "Qwen3.8-Flash-Next MTP disk cache requires a draft artifact fingerprint"
        );
    }
}

#[test]
fn process_identities_tell_their_settings_apart() {
    assert_eq!(
        String::from_utf8(process_identity(7, 4096, true, 4, 8)).unwrap(),
        "schema=gufo-process-text-continuation-v1\nmodel_instance=7\n\
         context_tokens=4096\nmtp=1\ndraft_max_tokens=4\ndraft_cost_concurrency=8\n"
    );
    let baseline = process_identity(7, 4096, false, 4, 1);
    assert_eq!(
        String::from_utf8(baseline.clone()).unwrap(),
        "schema=gufo-process-text-continuation-v1\nmodel_instance=7\n\
         context_tokens=4096\nmtp=0\ndraft_max_tokens=4\ndraft_cost_concurrency=1\n"
    );
    assert_ne!(baseline, process_identity(8, 4096, false, 4, 1));
    assert_ne!(baseline, process_identity(7, 8192, false, 4, 1));
    assert_ne!(baseline, process_identity(7, 4096, true, 4, 1));
    assert_ne!(baseline, process_identity(7, 4096, false, 7, 1));
    assert_ne!(baseline, process_identity(7, 4096, false, 4, 8));
}
