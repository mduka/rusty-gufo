//! The page-split rule of pitched copies over state regions (Gufo #1368's
//! `CopyKvRows`): every copy stays inside one 2 MiB page of either operand,
//! rows that fit go whole, and only rows that straddle a boundary split.

use gufo_mem::{PAGE_BYTES, PagePiece, page_pieces};

/// A page-aligned device address.
const BASE: usize = 0x7f40_0000_0000;

/// Checks that `pieces` cover every row's bytes once, in ascending order,
/// each inside one page of either side, and splits only rows that
/// straddle a boundary.
fn check(destination: usize, dp: usize, source: usize, sp: usize, width: usize, rows: usize) {
    let pieces = page_pieces(destination, dp, source, sp, width, rows);
    let one_page = |start: usize, end: usize| start / PAGE_BYTES == (end - 1) / PAGE_BYTES;
    let (mut row, mut offset) = (0, 0);
    for piece in &pieces {
        match *piece {
            PagePiece::Rows { row: first, count } => {
                assert_eq!((first, offset), (row, 0), "{pieces:?}");
                assert!(count >= 1 && first + count <= rows);
                let (from, to) = (source + first * sp, destination + first * dp);
                assert!(one_page(from, from + (count - 1) * sp + width));
                assert!(one_page(to, to + (count - 1) * dp + width));
                row += count;
            }
            PagePiece::Part {
                row: at,
                offset: start,
                bytes,
            } => {
                assert_eq!((at, start), (row, offset), "{pieces:?}");
                assert!(bytes > 0 && start + bytes <= width);
                let (from, to) = (source + at * sp + start, destination + at * dp + start);
                assert!(one_page(from, from + bytes) && one_page(to, to + bytes));
                // Only a row that does not fit whole is split.
                let (row_from, row_to) = (source + at * sp, destination + at * dp);
                assert!(
                    !(one_page(row_from, row_from + width) && one_page(row_to, row_to + width))
                );
                offset += bytes;
                if offset == width {
                    (row, offset) = (row + 1, 0);
                }
            }
        }
    }
    assert_eq!((row, offset), (rows, 0));
}

/// Gufo #1368's fixture: five rows of five floats at pitches of seven and
/// half a page plus three floats; the first source row and the second
/// destination row straddle different page boundaries.
#[test]
fn rows_across_page_edges_split_at_both_operands() {
    let float = 4;
    let page = PAGE_BYTES / float;
    let source = BASE + (3 * page - 2) * float;
    let dp = (page / 2 + 3) * float;
    let destination = BASE + (page - dp / float - 2) * float;
    let (width, rows, sp) = (5 * float, 5, 7 * float);
    check(destination, dp, source, sp, width, rows);
    let pieces = page_pieces(destination, dp, source, sp, width, rows);
    // Row 0: two floats left in the source page.
    assert_eq!(
        &pieces[..2],
        [
            PagePiece::Part {
                row: 0,
                offset: 0,
                bytes: 2 * float
            },
            PagePiece::Part {
                row: 0,
                offset: 2 * float,
                bytes: 3 * float
            },
        ]
    );
    // Row 1 starts in the destination's first page, two floats before
    // its end.
    assert_eq!(
        pieces[2],
        PagePiece::Part {
            row: 1,
            offset: 0,
            bytes: 2 * float
        }
    );
    // Both directions.
    check(source, sp, destination, dp, width, rows);
}

/// Gufo #1310's capture: at capacity 128 each FP16 K row of a layer
/// starts 256 KiB after the previous one; eight fit in a page, so 16 rows
/// take two 2D copies.
#[test]
fn small_pitches_take_whole_rows_per_page() {
    let (pitch, width) = (262_144, 49_152);
    let snapshot = BASE + 7 * PAGE_BYTES;
    assert_eq!(
        page_pieces(snapshot, width, BASE, pitch, width, 16),
        [
            PagePiece::Rows { row: 0, count: 8 },
            PagePiece::Rows { row: 8, count: 8 }
        ]
    );
    check(snapshot, width, BASE, pitch, width, 16);
}

/// Qwen 27B FP16 K/V (rows of 2 KiB per position, planes
/// `[layer][context][width]`) against snapshots of `valid` positions per
/// layer, both ways, at contexts whose layers start on and off page
/// boundaries; also the 1 KiB rows of a dense Qwen3.5.
#[test]
fn fp16_kv_planes_split_at_page_boundaries() {
    let snapshot = BASE + (1 << 40) + 256;
    for row_bytes in [2048, 1024] {
        for context in [1usize, 100, 128, 1000, 1023, 1024, 1025, 4097, 6144] {
            for valid in [1usize, 7, 64, 353, 1000, 1024, 1025, 4097, 6144] {
                if valid > context {
                    continue;
                }
                let (pitch, width, layers) = (context * row_bytes, valid * row_bytes, 16);
                for plane in 0..2 {
                    let cache = BASE + plane * layers * pitch;
                    let copy = snapshot + plane * layers * width;
                    check(copy, width, cache, pitch, width, layers);
                    check(cache, pitch, copy, width, width, layers);
                }
            }
        }
    }
}

#[test]
fn empty_and_single_rows() {
    assert!(page_pieces(BASE, 0, BASE + 4096, 0, 0, 5).is_empty());
    assert!(page_pieces(BASE, 64, BASE + 4096, 64, 64, 0).is_empty());
    // A pitch of zero only ever takes one row per copy.
    check(BASE, 0, BASE + PAGE_BYTES, 0, 64, 3);
}
