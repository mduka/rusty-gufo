//! Attention rows before the token budget: a decode or verification row's
//! context does not depend on the chain it is computed in. A query before
//! the 2048-token budget sweeps its keys densely when decoded alone (no
//! mask); a chain that crosses the budget passes the selector's mask, which
//! marks every block of such rows, and the launcher's dense extent keeps
//! them on the dense sweep (`CheckBudgetRows`):
//! cargo test --profile gpu-test -p gufo-qwen38-flash-next-kernels --features gpu --test attention

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceCopy, F16, IndexSpec, Stream};
use gufo_qwen38_flash_next_kernels as k;

// The model's full-attention geometry: 24 query heads over 2 KV heads,
// head_dim 256, 4-token selection blocks.
const HEADS: u32 = 24;
const KV_HEADS: u32 = 2;
const DIM: u32 = 256;
const RATIO: u32 = 4;
const Q_WIDTH: usize = (HEADS * DIM) as usize;
const KV_WIDTH: usize = (KV_HEADS * DIM) as usize;

fn next_random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// `MakeValues`: values in `[-scale, scale)` from a xorshift stream.
fn make_values(count: usize, mut seed: u32, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|_| scale * ((next_random(&mut seed) & 0xFFFF) as i32 - 32768) as f32 / 32768.0)
        .collect()
}

fn upload<T: DeviceCopy>(stream: &Stream, host: &[T]) -> DeviceBuffer<T> {
    let mut buffer = stream.alloc::<T>(host.len()).unwrap();
    stream.upload(host, buffer.as_mut_slice()).unwrap();
    buffer
}

/// Every row of chains starting at 2040..2047 (one launch, eight splits,
/// compact lists) equals the same row launched alone bit for bit, and the
/// mask walk would have differed on some of them.
#[test]
fn rows_before_the_budget_do_not_depend_on_the_chain() {
    const BUDGET: u32 = 512;
    const TOP_K: u32 = BUDGET * RATIO;
    const SPLITS: u32 = 8;
    const CHAIN: u32 = 8;
    const FIRST: u32 = TOP_K - 8;
    let seed = 0xB0D6E7u32;
    let n_kv = FIRST + 7 + CHAIN;
    let mask_words = n_kv.div_ceil(RATIO).div_ceil(32);
    let stream = Stream::new().unwrap();
    let kv_count = n_kv as usize * KV_WIDTH;
    let half = |values: Vec<f32>| {
        let host: Vec<F16> = values.into_iter().map(F16::from_f32).collect();
        upload(&stream, &host)
    };
    let k_cache = half(make_values(kv_count, seed ^ 0xAAAA, 1.0));
    let v_cache = half(make_values(kv_count, seed ^ 0x3333, 1.0));
    let q_count = CHAIN as usize * Q_WIDTH;
    let words = mask_words as usize;
    let mut lists = stream.alloc::<u32>((CHAIN * BUDGET) as usize).unwrap();
    let mut counts = stream.alloc::<u32>(CHAIN as usize).unwrap();
    let mut partials = stream
        .alloc::<f32>((CHAIN * HEADS * SPLITS * (DIM + 2)) as usize)
        .unwrap();
    let mut out = stream.alloc::<f32>(q_count).unwrap();
    // One position buffer per launch width: the contract bounds the start
    // by the rows the launch attends.
    let mut alone_pos = stream
        .alloc_indices_with(1, IndexSpec::below(n_kv))
        .unwrap();
    let mut chain_pos = stream
        .alloc_indices_with(1, IndexSpec::below(n_kv - CHAIN + 1))
        .unwrap();
    let mut state = seed ^ 0x7777_7777;
    let mut walk_differs = 0;
    for first in FIRST..TOP_K {
        let q = upload(&stream, &make_values(q_count, seed + first, 4.0));
        // The selector's mask: every word of a row within the budget, else
        // a random full budget of complete blocks.
        let mut mask = vec![0u32; CHAIN as usize * words];
        for t in 0..CHAIN {
            let complete = (first + t + 1) / RATIO;
            let row = &mut mask[t as usize * words..(t as usize + 1) * words];
            if complete <= BUDGET {
                row.fill(u32::MAX);
                continue;
            }
            let mut selected = 0;
            while selected < BUDGET {
                let block = next_random(&mut state) % complete;
                if row[(block / 32) as usize] & (1 << (block % 32)) == 0 {
                    row[(block / 32) as usize] |= 1 << (block % 32);
                    selected += 1;
                }
            }
        }
        let mask = upload(&stream, &mask);
        let mut launch = |row: u32, rows: u32, masked: bool, dense_extent: u32| {
            let position = if rows == 1 {
                &mut alone_pos
            } else {
                &mut chain_pos
            };
            stream.upload_indices(&[first + row], position).unwrap();
            let at = row as usize * Q_WIDTH;
            k::attention_split(
                &stream,
                q.slice(at..q_count),
                k_cache.as_slice(),
                v_cache.as_slice(),
                masked.then(|| mask.slice(row as usize * words..mask.len())),
                mask_words,
                out.slice_mut(at..q_count),
                partials.as_mut_slice(),
                SPLITS,
                rows,
                position.view(),
                HEADS,
                KV_HEADS,
                DIM,
                RATIO,
                lists.as_mut_slice(),
                counts.as_mut_slice(),
                BUDGET,
                dense_extent,
                n_kv,
            )
            .unwrap();
            let mut host = vec![0f32; q_count];
            stream.download(out.as_slice(), &mut host).unwrap();
            host
        };
        let mut alone = vec![0f32; q_count];
        for t in 0..CHAIN {
            let rows = launch(t, 1, first + t >= TOP_K, TOP_K);
            let at = t as usize * Q_WIDTH;
            alone[at..at + Q_WIDTH].copy_from_slice(&rows[at..at + Q_WIDTH]);
        }
        let chained = launch(0, CHAIN, true, TOP_K);
        let walk = launch(0, CHAIN, true, 0);
        for t in 0..CHAIN as usize {
            let row = t * Q_WIDTH..(t + 1) * Q_WIDTH;
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(
                bits(&alone[row.clone()]) == bits(&chained[row.clone()]),
                "attention row {} differs between a budget-crossing chain and decoding alone",
                first + t as u32
            );
            walk_differs += usize::from(bits(&alone[row.clone()]) != bits(&walk[row]));
        }
    }
    // Rows with an incomplete tail block before the budget take another tile
    // partition on the mask walk; the check must be able to see that.
    assert!(
        walk_differs > 0,
        "the budget check cannot tell the routes apart"
    );
}
