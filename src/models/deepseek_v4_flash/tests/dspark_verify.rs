//! DSpark verification leaves the target state plain decoding leaves
//! (`dspark_verify_test.cpp`, `ds4.dspark_verify`). While a layer holds at
//! most `N_INDEXER_TOP_K` compressed rows, the indexer selects every row, so
//! logits cannot catch a wrong indexer compressor row; the session
//! snapshot's target sections can. An AR and a DSpark session sync one short
//! chat prompt and generate 32 greedy tokens. After every DSpark cycle the
//! emitted tokens must be AR's choices, and the target sections of both
//! snapshots (tokens, logits, raw rows, compressed rows and compressor
//! state) must be equal; a failure names each section that differs. The
//! header, the DSpark request state and the drafter rows differ by mode and
//! are not compared. Needs the model, the support model and a gfx1151:
//! cargo test --profile gpu-test -p gufo-deepseek-v4-flash --features gpu,models \
//!   --test dspark_verify

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

mod common;

use gufo_deepseek_v4_flash::dspark_model::MAX_TARGET_LAYERS;
use gufo_deepseek_v4_flash::engine::Engine;
use gufo_deepseek_v4_flash::session::Session;
use gufo_deepseek_v4_flash::shape::{
    N_HEAD_DIM, N_INDEXER_HEAD_DIM, N_LAYER, N_VOCAB, expected_compress_ratio,
};

const GENERATED_TOKENS: usize = 32;

/// A named byte range of a snapshot payload.
struct Section<'a> {
    name: String,
    bytes: &'a [u8],
}

/// Splits a payload into its sections in order.
struct Sections<'a> {
    payload: &'a [u8],
    at: usize,
    sections: Vec<Section<'a>>,
}

impl<'a> Sections<'a> {
    fn word(&self, index: usize) -> u32 {
        u32::from_le_bytes(self.payload[index * 4..index * 4 + 4].try_into().unwrap())
    }

    fn add(&mut self, name: String, bytes: usize) {
        assert!(
            self.at + bytes <= self.payload.len(),
            "snapshot holds {name}"
        );
        self.sections.push(Section {
            name,
            bytes: &self.payload[self.at..self.at + bytes],
        });
        self.at += bytes;
    }
}

/// The target sections of a payload (`TargetSections`), which follow the
/// header and the DSpark request state.
fn target_sections(payload: &[u8]) -> (Vec<Section<'_>>, usize) {
    const HEADER_WORDS: usize = 19 + MAX_TARGET_LAYERS as usize;
    const REQUEST_STATE_BYTES: usize = 12 * 8 + 8 * 4;
    let mut s = Sections {
        payload,
        at: HEADER_WORDS * 4 + REQUEST_STATE_BYTES,
        sections: Vec::new(),
    };
    let tokens = s.word(7) as usize;
    let raw_rows = s.word(12) as usize;
    let head_dim = N_HEAD_DIM as usize;
    let index_dim = N_INDEXER_HEAD_DIM as usize;
    s.add("tokens".into(), tokens * 4);
    s.add("logits".into(), N_VOCAB as usize * 4);
    let comp_counts = s.at / 4;
    s.add("n_comp".into(), N_LAYER as usize * 4);
    let index_counts = s.at / 4;
    s.add("n_index_comp".into(), N_LAYER as usize * 4);
    for il in 0..N_LAYER {
        let layer = format!("L{il}.");
        s.add(format!("{layer}raw"), raw_rows * head_dim * 4);
        let ratio = expected_compress_ratio(il) as usize;
        if ratio == 0 {
            continue;
        }
        let coff = if ratio == 4 { 2 } else { 1 };
        let attn_state = coff * head_dim * coff * ratio * 4;
        let comp_rows = s.word(comp_counts + il as usize) as usize;
        s.add(format!("{layer}attn_comp"), comp_rows * head_dim * 4);
        s.add(format!("{layer}attn_state_kv"), attn_state);
        s.add(format!("{layer}attn_state_score"), attn_state);
        if ratio != 4 {
            continue;
        }
        let index_state = coff * index_dim * coff * ratio * 4;
        let index_rows = s.word(index_counts + il as usize) as usize;
        s.add(format!("{layer}index_comp"), index_rows * index_dim * 4);
        s.add(format!("{layer}index_state_kv"), index_state);
        s.add(format!("{layer}index_state_score"), index_state);
    }
    let end = s.at;
    (s.sections, end)
}

/// The target sections in which the DSpark snapshot differs from the AR
/// one, as `name:differing words/words` (`TargetStateDifference`); empty
/// when they are equal.
fn target_state_difference(engine: &Engine, ar: &Session, dspark: &Session) -> String {
    let ar_bytes = ar.save_snapshot(engine).unwrap();
    let dspark_bytes = dspark.save_snapshot(engine).unwrap();
    let (expected, end) = target_sections(&ar_bytes);
    let (actual, _) = target_sections(&dspark_bytes);
    assert_eq!(
        end,
        ar_bytes.len(),
        "the AR snapshot ends after its target sections"
    );
    let mut difference = Vec::new();
    for (e, a) in expected.iter().zip(&actual) {
        if e.bytes == a.bytes {
            continue;
        }
        let words = e
            .bytes
            .chunks(4)
            .zip(a.bytes.chunks(4))
            .filter(|(x, y)| x != y)
            .count();
        difference.push(format!("{}:{words}/{}", e.name, e.bytes.len() / 4));
    }
    difference.join(",")
}

#[test]
fn dspark_target_state_matches_ar() {
    let dspark_path = common::dspark_path();
    let mut engine = Engine::open(&common::model_path(), Some(&dspark_path)).unwrap();
    let mut prompt = Vec::new();
    engine.vocab.encode_chat(
        b"",
        b"Continue this technical explanation with concrete examples and \
          tradeoffs: Virtual memory lets an operating system",
        &mut prompt,
    );
    let mut ar = engine.create_session(4096, false).unwrap();
    let mut dspark = engine.create_session(4096, true).unwrap();
    ar.sync(&mut engine, &prompt).unwrap();
    dspark.sync(&mut engine, &prompt).unwrap();
    let prefill = target_state_difference(&engine, &ar, &dspark);
    assert!(
        prefill.is_empty(),
        "AR and DSpark prefill leave different target state: {prefill}"
    );

    let mut generated = 0;
    while generated < GENERATED_TOKENS {
        let emitted = dspark
            .dspark_step(&mut engine, GENERATED_TOKENS - generated, 7, None, false)
            .unwrap();
        assert!(!emitted.is_empty(), "DSpark step emits a token");
        for token in emitted {
            let expected = ar.argmax();
            assert!(
                token == expected,
                "DSpark token {generated} is {token}, AR chose {expected}"
            );
            ar.eval(&mut engine, token).unwrap();
            generated += 1;
        }
        let state = target_state_difference(&engine, &ar, &dspark);
        assert!(
            state.is_empty(),
            "after {generated} tokens at position {} the DSpark target state differs from AR: \
             {state}",
            dspark.position()
        );
    }
    let stats = dspark.dspark_stats();
    assert!(stats.support_drafted > 0, "DSpark verified drafted tokens");
    println!(
        "DSpark target state matches AR through {generated} tokens at position {} ({} steps, \
         {}/{} drafts accepted)",
        dspark.position(),
        stats.steps,
        stats.support_accepted,
        stats.support_drafted
    );
}
