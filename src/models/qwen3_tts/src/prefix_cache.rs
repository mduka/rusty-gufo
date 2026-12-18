//! Host-side helpers for reusing prompt state (Gufo #1781's
//! `src/models/qwen3_tts/prefix_cache.hpp`). Reuse is exact only when the
//! reused state is a pure function of the key, so every key compares the
//! inputs bit for bit.

/// `CommonPrefixRows`: the number of leading rows of `hidden_size` floats on
/// which `left` and `right` are bit-identical. Causal KV at row i depends
/// only on rows `[0, i]`, so this many rows of a cached prefix can be reused.
pub fn common_prefix_rows(
    left: &[f32],
    left_rows: usize,
    right: &[f32],
    right_rows: usize,
    hidden_size: usize,
) -> usize {
    if hidden_size == 0 {
        return 0;
    }
    let limit =
        left_rows.min(right_rows).min(left.len() / hidden_size).min(right.len() / hidden_size);
    left.chunks_exact(hidden_size)
        .zip(right.chunks_exact(hidden_size))
        .take(limit)
        .take_while(|(a, b)| a.iter().zip(b.iter()).all(|(x, y)| x.to_bits() == y.to_bits()))
        .count()
}

/// `ReusablePrefixRows`: the longest prefix of a `tokens`-row prompt that may
/// be reused while still leaving `minimum_suffix` rows to prefill, given
/// `matched` reusable rows.
pub const fn reusable_prefix_rows(matched: usize, tokens: usize, minimum_suffix: usize) -> usize {
    let limit = tokens.saturating_sub(minimum_suffix);
    if matched < limit { matched } else { limit }
}

/// `MruFind`: finds the first entry of a most-recently-used list for which
/// `matches` holds, moves it to the front and returns it; `None` when none
/// matches.
pub fn mru_find<T>(list: &mut [T], matches: impl FnMut(&T) -> bool) -> Option<&mut T> {
    let found = list.iter().position(matches)?;
    list[..=found].rotate_right(1);
    list.first_mut()
}

/// `MruInsert`: inserts `entry` at the front of a most-recently-used list,
/// then evicts from the back while the list holds more than
/// `maximum_entries` entries or more than `maximum_bytes` by `bytes`. The new
/// entry always stays, so a single large entry behaves like the one-slot
/// cache it replaces. Returns the new front.
pub fn mru_insert<T>(
    list: &mut Vec<T>,
    entry: T,
    maximum_entries: usize,
    maximum_bytes: usize,
    bytes: impl Fn(&T) -> usize,
) -> &mut T {
    list.insert(0, entry);
    let mut total: usize = list.iter().map(&bytes).sum();
    while list.len() > 1 && (list.len() > maximum_entries || total > maximum_bytes) {
        if let Some(evicted) = list.pop() {
            total -= bytes(&evicted);
        }
    }
    &mut list[0]
}

/// `PackKvPrefixBf16`: packs positions `[0, tokens)` of a
/// `[heads, capacity, head_dim]` f32 cache into a `[heads, tokens, head_dim]`
/// BF16 bit snapshot by dropping the low 16 bits. Lossless when every value
/// is BF16-representable, which holds for the talker caches: K leaves RoPE
/// rounded to BF16 and V is rounded first.
pub fn pack_kv_prefix_bf16(
    cache: &[f32],
    snapshot: &mut [u16],
    heads: usize,
    capacity: usize,
    tokens: usize,
    head_dim: usize,
) {
    for head in 0..heads {
        let source = &cache[head * capacity * head_dim..][..tokens * head_dim];
        let destination = &mut snapshot[head * tokens * head_dim..][..tokens * head_dim];
        for (packed, &value) in destination.iter_mut().zip(source) {
            *packed = (value.to_bits() >> 16) as u16;
        }
    }
}

/// `UnpackKvPrefixBf16`: restores positions `[0, copy_tokens)` of a
/// `[heads, snapshot_tokens, head_dim]` BF16 snapshot into a
/// `[heads, capacity, head_dim]` f32 cache.
pub fn unpack_kv_prefix_bf16(
    snapshot: &[u16],
    cache: &mut [f32],
    heads: usize,
    capacity: usize,
    snapshot_tokens: usize,
    copy_tokens: usize,
    head_dim: usize,
) {
    for head in 0..heads {
        let source = &snapshot[head * snapshot_tokens * head_dim..][..copy_tokens * head_dim];
        let destination = &mut cache[head * capacity * head_dim..][..copy_tokens * head_dim];
        for (value, &packed) in destination.iter_mut().zip(source) {
            *value = f32::from_bits(u32::from(packed) << 16);
        }
    }
}
