//! The component cache's model identities
//! (`tests/models/qwen38_flash_next/continuation_identity_test.cpp`): the
//! compatibility identity byte for byte as C++ writes it (Flash-Next's C++
//! goldens with Qwen4's state ABI, tags and template digest, in
//! `fixtures/continuation_identity`), its fingerprint checks, and a process
//! identity that tells models, contexts, modes, draft lengths and
//! concurrencies apart.

#![allow(clippy::unwrap_used)]

use gufo_qwen4_35b_a3b::TRAITS;
use gufo_qwen4_35b_a3b::continuation::{compatibility_identity, process_identity};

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
    compatibility_identity(&TRAITS, artifact, draft, mtp, context, tokens, concurrency, policy, "")
        .unwrap()
}

#[test]
fn compatibility_identities_match_cpp() {
    for mtp in [false, true] {
        let m = u8::from(mtp);
        golden(&format!("draft-{m}"), &flash(ARTIFACT, DRAFT, mtp, 4096, 4, 1, "absolute-v1"));
        golden(&format!("context-{m}"), &flash(ARTIFACT, DRAFT, mtp, 131_072, 4, 1, "absolute-v1"));
        golden(&format!("position-{m}"), &flash(ARTIFACT, DRAFT, mtp, 4096, 4, 1, YARN));
        golden(
            &format!("concurrency-{m}"),
            &flash(ARTIFACT, DRAFT, mtp, 4096, 4, 8, "absolute-v1"),
        );
        golden(&format!("tokens-{m}"), &flash(ARTIFACT, DRAFT, mtp, 4096, 7, 1, "absolute-v1"));
    }
    golden("artifact", &flash(DRAFT, ARTIFACT, true, 4096, 4, 1, "absolute-v1"));
    // Without MTP the draft fingerprint is ignored.
    golden("draft-0", &flash(ARTIFACT, "ignored", false, 4096, 4, 1, "absolute-v1"));
}

#[test]
fn fingerprints_are_checked() {
    for bad in [String::new(), "a".repeat(63), "A".repeat(64), "g".repeat(64), "a".repeat(65)] {
        assert_eq!(
            compatibility_identity(&TRAITS, &bad, DRAFT, false, 4096, 4, 1, "absolute-v1", "")
                .unwrap_err(),
            "Qwen4-35B-A3B disk cache requires an artifact fingerprint"
        );
        assert_eq!(
            compatibility_identity(&TRAITS, ARTIFACT, &bad, true, 4096, 4, 1, "absolute-v1", "")
                .unwrap_err(),
            "Qwen4-35B-A3B MTP disk cache requires a draft artifact fingerprint"
        );
    }
}

/// A DFlash2 drafter keys the identity by its artifact (Gufo #1660);
/// without one the identity is the autoregressive one.
#[test]
fn dflash2_drafters_key_the_identity() {
    let id = |fingerprint: &str| {
        compatibility_identity(&TRAITS, ARTIFACT, "", false, 4096, 7, 1, "absolute-v1", fingerprint)
    };
    let ar = id("").unwrap();
    let a = id(DRAFT).unwrap();
    let b = id(&"c".repeat(64)).unwrap();
    assert_eq!(ar, flash(ARTIFACT, "ignored", false, 4096, 7, 1, "absolute-v1"));
    assert!(a != ar && a != b, "DFlash2 drafters share an identity");
    let text = String::from_utf8(a).unwrap();
    assert!(text.ends_with(&format!(
        "draft_backend=qfn-dflash2-v1\ndraft_artifact_id=gguf-sha256-v1:{DRAFT}\n\
         draft_max_tokens=7\ndraft_cost_concurrency=1\n"
    )));
    for bad in ["a".repeat(63), "A".repeat(64)] {
        assert_eq!(
            id(&bad).unwrap_err(),
            "Qwen4-35B-A3B DFlash2 disk cache requires a drafter fingerprint"
        );
    }
    // With MTP the drafter is refused.
    assert_eq!(
        compatibility_identity(&TRAITS, ARTIFACT, DRAFT, true, 4096, 7, 1, "absolute-v1", DRAFT)
            .unwrap_err(),
        "Qwen4-35B-A3B DFlash2 disk cache requires a drafter fingerprint"
    );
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
