//! The cases of Gufo #1781's `tests/models/qwen3_tts/prefix_cache_test.cpp`:
//! CPU contracts of the Qwen3-TTS prompt-state caches, namely bitwise prefix
//! keys, the reusable-prefix cap, most-recently-used order with count and
//! byte bounds, and the lossless BF16 KV snapshot layout.

use gufo_qwen3_tts::prefix_cache::{
    common_prefix_rows, mru_find, mru_insert, pack_kv_prefix_bf16, reusable_prefix_rows,
    unpack_kv_prefix_bf16,
};

/// Round to nearest even, as the talker kernels do.
fn bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    f32::from_bits(rounded & 0xffff_0000)
}

#[test]
fn common_prefix_rows_compare_bits() {
    const HIDDEN: usize = 4;
    let mut left: Vec<f32> = (0..5 * HIDDEN).map(|i| i as f32 * 0.25).collect();
    let mut right = left.clone();
    assert_eq!(common_prefix_rows(&left, 5, &right, 5, HIDDEN), 5, "equal rows");
    assert_eq!(
        common_prefix_rows(&left, 3, &right, 5, HIDDEN),
        3,
        "bounded by the shorter row count"
    );
    right[2 * HIDDEN + 3] = right[2 * HIDDEN + 3].next_up();
    assert_eq!(
        common_prefix_rows(&left, 5, &right, 5, HIDDEN),
        2,
        "one ulp in the last column ends the prefix"
    );
    right.clone_from(&left);
    right[HIDDEN] = -0.0;
    left[HIDDEN] = 0.0;
    assert_eq!(
        common_prefix_rows(&left, 5, &right, 5, HIDDEN),
        1,
        "signed zeros differ bitwise, so they miss rather than alias"
    );
    assert_eq!(common_prefix_rows(&left, 5, &right, 5, 0), 0, "zero width");
    assert_eq!(
        common_prefix_rows(&left, 9, &left, 9, HIDDEN),
        5,
        "row count past the span is clamped to the data"
    );
}

#[test]
fn reusable_prefix_rows_leave_the_suffix() {
    assert_eq!(reusable_prefix_rows(10, 10, 1), 9, "keep one row to prefill");
    assert_eq!(reusable_prefix_rows(3, 10, 1), 3, "matched rows bound it");
    assert_eq!(reusable_prefix_rows(10, 10, 4), 6, "NPU suffix of four rows");
    assert_eq!(reusable_prefix_rows(10, 3, 4), 0, "short prompt reuses none");
    assert_eq!(reusable_prefix_rows(10, 4, 4), 0, "exactly the suffix");
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Entry {
    key: i32,
    bytes: usize,
}

fn keys(list: &[Entry]) -> Vec<i32> {
    list.iter().map(|entry| entry.key).collect()
}

#[test]
fn most_recently_used_lists_keep_their_bounds() {
    let mut list = Vec::new();
    let bytes = |entry: &Entry| entry.bytes;
    for key in 0..4 {
        mru_insert(&mut list, Entry { key, bytes: 10 }, 3, 1000, bytes);
    }
    assert_eq!(keys(&list), [3, 2, 1], "count bound evicts the least recently used");
    let hit = mru_find(&mut list, |entry| entry.key == 1).map(|entry| entry.key);
    assert_eq!(hit, Some(1), "a hit is found");
    assert_eq!(keys(&list), [1, 3, 2], "a hit moves to the front and keeps the others in order");
    assert!(mru_find(&mut list, |entry| entry.key == 9).is_none(), "a miss changes nothing");
    assert_eq!(keys(&list)[..2], [1, 3], "order after a miss");

    mru_insert(&mut list, Entry { key: 7, bytes: 985 }, 3, 1000, bytes);
    assert_eq!(keys(&list), [7, 1], "byte bound evicts from the back");
    mru_insert(&mut list, Entry { key: 8, bytes: 5000 }, 3, 1000, bytes);
    assert_eq!(keys(&list), [8], "an entry over the byte bound stays alone");
}

#[test]
fn kv_snapshots_restore_bf16_values_bit_for_bit() {
    const HEADS: usize = 3;
    const CAPACITY: usize = 9;
    const TOKENS: usize = 5;
    const COPY_TOKENS: usize = 4;
    const HEAD_DIM: usize = 6;
    let mut cache: Vec<f32> = (0..HEADS * CAPACITY * HEAD_DIM)
        .map(|i| {
            let scale = 2.0f32.powi((i % 40) as i32 - 20);
            bf16((i as f32 * 0.7).sin() * scale)
        })
        .collect();
    cache[5] = -0.0;
    cache[7] = f32::INFINITY;
    let mut snapshot = vec![0u16; HEADS * TOKENS * HEAD_DIM];
    pack_kv_prefix_bf16(&cache, &mut snapshot, HEADS, CAPACITY, TOKENS, HEAD_DIM);
    let mut restored = vec![99.0f32; cache.len()];
    unpack_kv_prefix_bf16(&snapshot, &mut restored, HEADS, CAPACITY, TOKENS, COPY_TOKENS, HEAD_DIM);
    for head in 0..HEADS {
        for position in 0..CAPACITY {
            for d in 0..HEAD_DIM {
                let index = (head * CAPACITY + position) * HEAD_DIM + d;
                if position < COPY_TOKENS {
                    assert_eq!(
                        restored[index].to_bits(),
                        cache[index].to_bits(),
                        "BF16 snapshot restores BF16 values bit for bit"
                    );
                } else {
                    assert_eq!(restored[index], 99.0, "restore writes only the copied positions");
                }
            }
        }
    }
}
