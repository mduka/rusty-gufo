//! The DFlash2 selector over a draft vocabulary (upstream
//! `TestDraftVocabSelector` of `tests/models/qwen27b/attention_test.cpp`):
//! cargo test --profile gpu-test -p gufo-qwen-kernels --features gpu --test dflash
//!
//! A sequence that scores the head's leading rows plus its table must select
//! what the full-vocabulary selector selects when every other ID scores
//! -inf: the same tokens, candidates, probabilities and confidences, bit for
//! bit, greedy and sampled, over full rows whose table scores are gathered
//! from them and over prefix-wide rows with the table's own scores. Either
//! way the selector launcher scores the table's empty slots -inf itself.

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{Bf16, DeviceBuffer, DeviceCopy, IndexSpec, Stream};
use gufo_qwen_kernels as k;

/// The prefix is not block aligned; the table holds 40 IDs and 8 empty
/// slots between them.
const VOCAB: u32 = 6200;
const RANK: u32 = 32;
const PREFIX: u32 = 4100;
const TABLE_ROWS: u32 = 48;
const TOP_K: u32 = 16;

/// A deterministic value in [-1, 1) per index and salt.
fn sample(index: usize, salt: u32) -> f32 {
    let mut x = (index as u32).wrapping_mul(0x9E37_79B1) ^ salt.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    x = x.wrapping_mul(0x297A_2D39);
    x ^= x >> 15;
    (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
}

fn upload<T: DeviceCopy>(stream: &Stream, values: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(values.len()).unwrap();
    stream.upload(values, buffer.as_mut_slice()).unwrap();
    buffer
}

fn download<T: DeviceCopy + Default + Clone>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut host = vec![T::default(); buffer.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// What a selector launch left: tokens, candidates, probability and
/// confidence bits.
type Selected = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

/// Where the scores come from.
enum Rows<'a> {
    /// Full-vocabulary rows with every ID outside the vocabulary at -inf.
    Masked(&'a DeviceBuffer<f32>),
    /// Rows `stride` apart and the table's scores, gathered from `source`
    /// (full rows) when given; the selector scores empty slots -inf.
    Vocab {
        logits: &'a DeviceBuffer<f32>,
        stride: u32,
        source: Option<&'a DeviceBuffer<f32>>,
        table: &'a mut DeviceBuffer<f32>,
    },
}

#[test]
fn draft_vocabulary_selects_as_the_masked_full_vocabulary() {
    let stream = Stream::new().unwrap();
    let s = &stream;
    let codebook = |salt| -> Vec<Bf16> {
        (0..(VOCAB * RANK) as usize)
            .map(|i| Bf16((sample(i, salt).to_bits() >> 16) as u16))
            .collect()
    };
    let predecessor = upload(s, &codebook(31));
    let successor = upload(s, &codebook(47));
    let mut ids = vec![u32::MAX; TABLE_ROWS as usize];
    for slot in 0..40u32 {
        ids[(slot + if slot >= 20 { 8 } else { 0 }) as usize] =
            PREFIX + (slot * 47) % (VOCAB - PREFIX);
    }
    let mut table_ids = s
        .zeroed_indices_with(
            s.alloc(TABLE_ROWS as usize).unwrap(),
            IndexSpec::below(VOCAB).signed().padded(),
        )
        .unwrap();
    s.upload_indices(&ids, &mut table_ids).unwrap();
    for (count, temperature) in [
        (1u32, 0.0f32),
        (4, 0.0),
        (7, 0.0),
        (1, 0.8),
        (4, 1.2),
        (7, 0.8),
    ] {
        let n = count as usize;
        let what = format!("{count} rows at temperature {temperature}");
        let (vocab, prefix, table_rows) = (VOCAB as usize, PREFIX as usize, TABLE_ROWS as usize);
        // Strong scores outside the draft vocabulary: masking must matter.
        let logits: Vec<f32> = (0..n * vocab)
            .map(|i| sample(i, 73 + count) + if i % vocab >= prefix { 0.4 } else { 0.0 })
            .collect();
        let mut masked = logits.clone();
        let mut narrow = vec![0f32; n * prefix];
        let mut own = vec![0f32; n * table_rows];
        for row in 0..n {
            let full = &logits[row * vocab..(row + 1) * vocab];
            narrow[row * prefix..(row + 1) * prefix].copy_from_slice(&full[..prefix]);
            for (slot, &id) in ids.iter().enumerate() {
                // Empty slots hold scores that would win unless masked.
                own[row * table_rows + slot] = if id == u32::MAX {
                    1e4 + sample(slot, 5)
                } else {
                    full[id as usize]
                };
            }
            let out = &mut masked[row * vocab..(row + 1) * vocab];
            out[prefix..].fill(f32::NEG_INFINITY);
            for &id in ids.iter().filter(|&&id| id != u32::MAX) {
                out[id as usize] = full[id as usize];
            }
        }
        let hidden: Vec<f32> = (0..n * RANK as usize).map(|i| sample(i, 89)).collect();
        let uniforms: Vec<f32> = (0..n)
            .map(|row| ((row * 37) % 101) as f32 / 101.0)
            .collect();
        let d_logits = upload(s, &logits);
        let d_masked = upload(s, &masked);
        let d_narrow = upload(s, &narrow);
        let d_hidden = upload(s, &hidden);
        let d_uniforms = upload(s, &uniforms);
        let mut anchor = s.zeroed_indices(s.alloc(1).unwrap(), VOCAB).unwrap();
        s.upload_indices(&[7 + count], &mut anchor).unwrap();
        let partials = n * (vocab.div_ceil(2048) * 16);
        let run = |rows: Rows<'_>| -> Selected {
            let mut tokens = upload(s, &vec![0u32; n + 1]);
            let mut confidences = upload(s, &vec![-1f32; n]);
            let mut scores = s.alloc::<f32>(partials).unwrap();
            let mut partial_ids = s.alloc::<u32>(partials).unwrap();
            let top = n * TOP_K as usize;
            let mut candidates = upload(s, &vec![VOCAB; top]);
            let mut probabilities = upload(s, &vec![-1f32; top]);
            let sampled = temperature > 0.0;
            match rows {
                Rows::Masked(logits) if !sampled => k::dflash_selector(
                    s,
                    logits.as_slice(),
                    d_hidden.as_slice(),
                    predecessor.as_slice(),
                    successor.as_slice(),
                    anchor.slice(0..1),
                    tokens.as_mut_slice(),
                    confidences.as_mut_slice(),
                    scores.as_mut_slice(),
                    partial_ids.as_mut_slice(),
                    count,
                    VOCAB,
                    RANK,
                    TOP_K,
                    1.0,
                    0.0,
                    0.0,
                    0,
                    None,
                    0,
                    None,
                    0,
                ),
                Rows::Masked(logits) => k::dflash_selector_sampled(
                    s,
                    logits.as_slice(),
                    d_hidden.as_slice(),
                    predecessor.as_slice(),
                    successor.as_slice(),
                    anchor.slice(0..1),
                    tokens.as_mut_slice(),
                    confidences.as_mut_slice(),
                    scores.as_mut_slice(),
                    partial_ids.as_mut_slice(),
                    d_uniforms.as_slice(),
                    candidates.as_mut_slice(),
                    probabilities.as_mut_slice(),
                    count,
                    temperature,
                    VOCAB,
                    RANK,
                    TOP_K,
                    1.0,
                    0.0,
                    0.0,
                    0,
                    None,
                    0,
                    None,
                    0,
                ),
                Rows::Vocab {
                    logits,
                    stride,
                    source,
                    table,
                } => {
                    let (candidate_ids, candidate_probabilities) = if sampled {
                        (
                            Some(candidates.as_mut_slice()),
                            Some(probabilities.as_mut_slice()),
                        )
                    } else {
                        (None, None)
                    };
                    k::dflash_selector_vocab_strided(
                        s,
                        logits.slice(0..(n - 1) * stride as usize + prefix),
                        stride,
                        source.map(DeviceBuffer::as_slice),
                        d_hidden.as_slice(),
                        predecessor.as_slice(),
                        successor.as_slice(),
                        anchor.slice(0..1),
                        tokens.as_mut_slice(),
                        confidences.as_mut_slice(),
                        scores.as_mut_slice(),
                        partial_ids.as_mut_slice(),
                        d_uniforms.as_slice(),
                        candidate_ids,
                        candidate_probabilities,
                        table.as_mut_slice(),
                        table_ids.view(),
                        TABLE_ROWS,
                        PREFIX,
                        count,
                        temperature,
                        VOCAB,
                        RANK,
                        TOP_K,
                        1.0,
                        0.0,
                        0.0,
                        0,
                        None,
                        0,
                        None,
                        0,
                    )
                }
            }
            .unwrap();
            (
                download(s, &tokens),
                download(s, &candidates),
                bits(&download(s, &probabilities)),
                bits(&download(s, &confidences)),
            )
        };
        let expected = run(Rows::Masked(&d_masked));
        // Full rows: the selector gathers each row's own table scores over
        // whatever the table held.
        let mut table = upload(s, &vec![1e4f32; n * table_rows]);
        assert!(
            run(Rows::Vocab {
                logits: &d_logits,
                stride: VOCAB,
                source: Some(&d_logits),
                table: &mut table,
            }) == expected,
            "{what}: the draft vocabulary over full rows differs from the masked vocabulary"
        );
        // Prefix-wide rows: the table's own scores, whose empty slots hold
        // finite garbage the selector scores -inf itself (taken as
        // candidates, they would send it outside the codebooks).
        let mut table = upload(s, &own);
        assert!(
            run(Rows::Vocab {
                logits: &d_narrow,
                stride: PREFIX,
                source: None,
                table: &mut table,
            }) == expected,
            "{what}: the draft vocabulary over prefix rows differs from the masked vocabulary"
        );
    }
}
