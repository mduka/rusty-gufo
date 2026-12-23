//! Deep prompt selection (Gufo #2250, `select_ops_test.cpp`'s `CheckDeep`):
//! select_blocks_deep, with select_blocks_deep_rows finishing the rows it
//! hands back in score-scratch chunks (a last chunk of eight rows or fewer
//! selects every row again), writes select_blocks' own mask bit for bit, at
//! depths from just below SELECT_DEEP_MIN_BLOCKS blocks to a 1M-token
//! context, with ties at zero, a threshold tie group and wider sweep bounds:
//! cargo test --profile gpu-test -p gufo-qwen4exp-kernels --features gpu --test select_deep

#![cfg(feature = "gpu")]
#![allow(clippy::unwrap_used)]

use gufo_hip::{DeviceBuffer, DeviceCopy, F16, IndexSpec, Launch, Stream};
use gufo_qwen4exp_kernels as k;

// The model's indexer: 4 heads of 128, 4-token blocks, a 2048-token budget.
const HEADS: usize = 4;
const DIM: usize = 128;
const RATIO: u32 = 4;
const BUDGET: u32 = 2048 / RATIO;

/// `NextRandom`: xorshift32.
fn next_random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// `MakeValues`: `count` values in `[-scale, scale)`.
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

fn download<T: DeviceCopy + Default>(stream: &Stream, buffer: &DeviceBuffer<T>) -> Vec<T> {
    let mut host = vec![T::default(); buffer.len()];
    stream.download(buffer.as_slice(), &mut host).unwrap();
    host
}

/// How `check_deep` shapes its queries and keys (`CheckDeep`'s `mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Random,
    /// Every query ties at zero: every row is handed back.
    Tied,
    /// BUDGET + 7 tied high blocks: a tie group that needs the
    /// lowest-index prefix.
    TieGroup,
    /// A few rows with a doubled query: a wider sweep bound.
    Doubled,
}

fn check_deep(stream: &Stream, n_tokens: u32, start_pos: u32, seed: u32, mode: Mode) {
    let max_context = start_pos + n_tokens + 64;
    let max_blocks = max_context.div_ceil(RATIO).div_ceil(32) * 32;
    let mask_words = max_blocks / 32;
    let q_count = n_tokens as usize * HEADS * DIM;
    let mut qv =
        if mode == Mode::Tied { vec![0.0; q_count] } else { make_values(q_count, seed, 1.0) };
    let mut blocks = make_values(max_blocks as usize * DIM, seed ^ 0x7777, 1.0);
    if mode == Mode::TieGroup {
        // Every head scores 4 relu(k0): a dense low background, 500 blocks
        // at 8 and 30 at 4, so the budget takes the lowest-index 12 of the
        // 30 ties.
        qv.fill(0.0);
        for row in qv.chunks_mut(DIM) {
            row[0] = 1.0;
        }
        for block in blocks.chunks_mut(DIM) {
            block[0] /= 64.0;
        }
        let mut state = seed;
        let mut i = 0;
        while i < 530 {
            let b = (next_random(&mut state) % (start_pos / RATIO)) as usize;
            if blocks[b * DIM] >= 1.0 {
                continue;
            }
            blocks[b * DIM] = if i < 500 { 2.0 } else { 1.0 };
            i += 1;
        }
    }
    if mode == Mode::Doubled {
        for row in qv.chunks_mut(5 * HEADS * DIM) {
            for value in &mut row[..HEADS * DIM] {
                *value *= 2.0;
            }
        }
    }
    let q = upload(stream, &qv);
    let blocks_f32 = upload(stream, &blocks);
    let mut keys = stream.alloc::<F16>(blocks.len()).unwrap();
    k::narrow_f16(stream, blocks_f32.as_slice(), keys.as_mut_slice(), blocks.len()).unwrap();
    let mut position =
        stream.alloc_indices_with(1, IndexSpec::below(max_context - n_tokens + 1)).unwrap();
    stream.upload_indices(&[start_pos], &mut position).unwrap();
    let mask_count = n_tokens as usize * mask_words as usize;
    let mut want = upload(stream, &vec![0xA5A5_A5A5u32; mask_count]);
    let mut got = upload(stream, &vec![0x5A5A_5A5Au32; mask_count]);
    let mut scores = upload(
        stream,
        &vec![-1.0f32; n_tokens as usize * max_blocks as usize + k::SELECT_SCORE_EXTRA_FLOATS],
    );
    let live = (start_pos + n_tokens) / RATIO;
    k::select_blocks(
        stream,
        q.as_slice(),
        keys.as_slice(),
        want.as_mut_slice(),
        scores.as_mut_slice(),
        n_tokens,
        position.view(),
        0,
        HEADS as u32,
        DIM as u32,
        RATIO,
        BUDGET,
        mask_words,
        max_blocks,
        live,
        max_context,
    )
    .unwrap();
    let words = k::select_deep_scratch_words(n_tokens as usize);
    let mut deep = stream.alloc::<u32>(words).unwrap();
    let launched = k::select_blocks_deep(
        stream,
        q.as_slice(),
        keys.as_slice(),
        got.as_mut_slice(),
        deep.as_mut_slice(),
        words,
        n_tokens,
        position.view(),
        0,
        RATIO,
        BUDGET,
        mask_words,
        max_blocks,
        live,
        max_context,
    )
    .unwrap();
    assert_eq!(launched, Launch::Launched, "the exact scratch was refused");
    // The ordinary path finishes handed-back rows in score-scratch chunks.
    const CHUNK: u32 = 23;
    let mut first = 0;
    while first < n_tokens {
        let count = CHUNK.min(n_tokens - first);
        let launched = k::select_blocks_deep_rows(
            stream,
            q.slice(first as usize * HEADS * DIM..q_count),
            keys.as_slice(),
            got.slice_mut(first as usize * mask_words as usize..mask_count),
            scores.as_mut_slice(),
            count,
            position.view(),
            first,
            HEADS as u32,
            DIM as u32,
            RATIO,
            BUDGET,
            mask_words,
            max_blocks,
            (start_pos + first + count) / RATIO,
            deep.as_slice(),
            words,
            n_tokens,
            first,
            max_context,
        )
        .unwrap();
        assert_eq!(launched, Launch::Launched, "the hand-back pass was refused");
        first += count;
    }
    let want = download(stream, &want);
    let got = download(stream, &got);
    // Row states: floor, threshold, kept blocks, handed back.
    let rows = download(stream, &deep);
    let rows = &rows[..n_tokens as usize * 4];
    let handed = rows.chunks(4).filter(|row| row[3] != 0).count();
    let kept: usize = rows.chunks(4).filter(|row| row[3] == 0).map(|row| row[2] as usize).sum();
    let mismatches = want.iter().zip(&got).filter(|(a, b)| a != b).count();
    println!(
        "deep selection n={n_tokens} start={start_pos} mode={mode:?}: {handed} rows handed back, \
         {} kept blocks per row, mask mismatches {mismatches}",
        if n_tokens as usize > handed { kept / (n_tokens as usize - handed) } else { 0 }
    );
    assert_eq!(mismatches, 0, "n={n_tokens} start={start_pos}: deep selection changed the mask");
    match mode {
        Mode::Tied => assert_eq!(handed, n_tokens as usize, "tied rows were not handed back"),
        Mode::TieGroup => assert_eq!(handed, 0, "the tie-group rows were handed back"),
        Mode::Random if start_pos >= 4 * k::SELECT_DEEP_MIN_BLOCKS => {
            assert_eq!(handed, 0, "random deep rows were handed back");
        }
        _ => {}
    }
}

#[test]
fn deep_selection_keeps_the_ordinary_mask() {
    let stream = Stream::new().unwrap();
    check_deep(&stream, 100, 70_000, 0x0DEE_0001, Mode::Random);
    // The shallow rows are handed back.
    check_deep(&stream, 97, 65_480, 0x0DEE_0002, Mode::Random);
    check_deep(&stream, 64, 260_013, 0x0DEE_0003, Mode::Doubled);
    check_deep(&stream, 33, 200_000, 0x0DEE_0004, Mode::Tied);
    check_deep(&stream, 40, 300_000, 0x0DEE_0005, Mode::TieGroup);
    check_deep(&stream, 48, 1_046_000, 0x0DEE_0006, Mode::Random);
}
