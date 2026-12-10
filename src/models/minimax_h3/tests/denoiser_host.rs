//! Host checks of the denoiser against Gufo v0.40.0: the gate score of a
//! block's modulation table and the gate-ranked block selection
//! (`DenoiserGateScore`, `SelectGateRankedDenoiserBlocks`). The synthetic
//! inputs are `cpp_host_dump`'s (`tests/reference/cpp_host_dump.cpp`), whose
//! results are pinned here; with `--features models` the whole recorded set
//! of its `host` stage (`GUFO_MINIMAX_H3_FIXTURES`, default
//! `target/minimax-h3`) is compared too.

use gufo_minimax_h3::denoiser::{gate_score, select_gate_ranked_blocks};
use gufo_minimax_h3::dit::{BLOCKS, HIDDEN_SIZE, MODULATION_SLOTS};
use gufo_minimax_h3::runtime::ErrorKind;
use sha2::{Digest, Sha256};

const TIME_ROWS: u32 = 3;

/// Gufo's host `ToBf16` (round to nearest even, no NaN handling).
fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// `cpp_host_dump`'s gate modulation: `ToBf16(sin(index · 0.00071) · 0.3)`
/// in f32 over three table rows.
fn dump_modulation() -> Vec<u16> {
    (0..TIME_ROWS as usize * 3 * MODULATION_SLOTS * HIDDEN_SIZE)
        .map(|index| to_bf16((index as f32 * 0.00071f32).sin() * 0.3f32))
        .collect()
}

/// `cpp_host_dump`'s gate scores, with repeats that force ties.
fn dump_scores() -> Vec<f64> {
    (0..BLOCKS)
        .map(|block| {
            ((block * 37) % 11) as f64 * 0.125
                + if block % 4 == 0 { 0.0 } else { 1.0e-3 * (block % 3) as f64 }
        })
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn the_gate_score_is_gufos() {
    let modulation = dump_modulation();
    let bytes: Vec<u8> = modulation.iter().flat_map(|value| value.to_le_bytes()).collect();
    // misc/gate/modulation of the host stage.
    assert_eq!(
        hex(&Sha256::digest(&bytes)),
        "09b97403cd8c56e6892f57407e59d999acb6e272e2f15da3ef83d3686c11d4fc"
    );
    let score = gate_score(&modulation, TIME_ROWS).expect("gate score");
    // misc/gate/score: 0.19216728718934714.
    assert_eq!(score.to_bits(), 0x3fc8_98f0_0aeb_6db7, "score {score:e}");
}

#[test]
fn gate_scores_refuse_what_gufo_refuses() {
    let modulation = dump_modulation();
    for (table, rows) in [(&modulation[..], 0), (&modulation[..], 2), (&modulation[1..], 3)] {
        let error = gate_score(table, rows).expect_err("refused");
        assert_eq!(error.message(), "invalid MiniMax H3 block modulation for gate scoring");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }
    let mut non_finite = modulation;
    // Slot 5 of modality 1 in row 2: a gate the score reads.
    non_finite[((2 * 3 + 1) * MODULATION_SLOTS + 5) * HIDDEN_SIZE + 7] = 0x7F80;
    let error = gate_score(&non_finite, TIME_ROWS).expect_err("non-finite");
    assert_eq!(error.message(), "non-finite MiniMax H3 AdaLN gate during block ranking");
    // Slot 0 is no gate: a non-finite shift does not count.
    let mut shift = dump_modulation();
    shift[3] = 0x7FC0;
    assert!(gate_score(&shift, TIME_ROWS).is_ok());
}

#[test]
fn gate_ranked_selection_is_gufos() {
    let scores = dump_scores();
    // misc/gate/selected_<n> of the host stage.
    let expected: [(i32, &[usize]); 4] = [
        (
            45,
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24,
                25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 37, 38, 39, 40, 41, 42, 43, 45, 46, 47, 48,
                49,
            ],
        ),
        (
            47,
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 45, 46,
                47, 48, 49,
            ],
        ),
        (
            48,
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 45,
                46, 47, 48, 49,
            ],
        ),
        (
            49,
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                45, 46, 47, 48, 49,
            ],
        ),
    ];
    for (active, blocks) in expected {
        assert_eq!(select_gate_ranked_blocks(&scores, active).expect("selection"), blocks);
    }
    assert_eq!(select_gate_ranked_blocks(&scores, 3).expect("three"), [0, 1, 49]);
    assert_eq!(
        select_gate_ranked_blocks(&scores, 50).expect("all"),
        (0..BLOCKS).collect::<Vec<_>>()
    );
    for active in [2, 51] {
        let error = select_gate_ranked_blocks(&scores, active).expect_err("refused");
        assert_eq!(error.message(), "invalid MiniMax H3 gate-ranked block selection");
    }
    assert!(select_gate_ranked_blocks(&scores[1..], 40).is_err());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let mut scores = dump_scores();
        scores[30] = bad;
        let error = select_gate_ranked_blocks(&scores, 40).expect_err("bad score");
        assert_eq!(error.message(), "invalid MiniMax H3 AdaLN gate score");
    }
    // Blocks 0, 1 and 49 are not ranked: their scores are not read.
    let mut unranked = dump_scores();
    unranked[0] = f64::NAN;
    unranked[49] = -1.0;
    assert!(select_gate_ranked_blocks(&unranked, 40).is_ok());
}

/// The whole recorded gate set of `cpp_host_dump`'s `host` stage.
#[cfg(feature = "models")]
#[test]
fn gate_ranking_matches_the_host_dump() {
    use std::path::PathBuf;

    use gufo_json::{Limits, parse_value};

    let root = std::env::var_os("GUFO_MINIMAX_H3_FIXTURES")
        .map_or_else(|| PathBuf::from("../../../target/minimax-h3"), PathBuf::from)
        .join("host");
    let index = std::fs::read(root.join("index.json"))
        .unwrap_or_else(|error| panic!("{}: {error}", root.join("index.json").display()));
    let index = parse_value(&index, Limits::NONE).expect("index.json");
    let values = index.get("values").expect("values");
    let read = |name: &str| {
        std::fs::read(root.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
    };
    let modulation: Vec<u16> = read("misc/gate/modulation.u16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u16::from_le_bytes(*bytes))
        .collect();
    assert_eq!(modulation, dump_modulation());
    let score = values.get("misc/gate/score").and_then(|value| value.as_number()).expect("score");
    assert_eq!(
        gate_score(&modulation, TIME_ROWS).expect("score").to_bits(),
        score.value().to_bits()
    );
    let scores: Vec<f64> = read("misc/gate/scores.f64")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect();
    assert_eq!(scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(), {
        dump_scores().iter().map(|s| s.to_bits()).collect::<Vec<_>>()
    });
    for active in 2..=51 {
        let key = format!("misc/gate/selected_{active}");
        let ours = select_gate_ranked_blocks(&scores, active);
        match values.get(&key).and_then(|value| value.as_str()) {
            Some(error) => {
                let ours = ours.expect_err(&key);
                assert_eq!(format!("error: {}", ours.message()), error, "{key}");
            }
            None => {
                let expected: Vec<usize> = read(&format!("{key}.u64"))
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|bytes| u64::from_le_bytes(*bytes) as usize)
                    .collect();
                assert_eq!(ours.expect(&key), expected, "{key}");
            }
        }
    }
}
