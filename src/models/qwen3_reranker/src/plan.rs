//! The packed attention plan of one micro-batch: rr_attn.hpp's `BuildPlan`,
//! rr_kvprep.hpp's `BuildRowSlots` and kernels.hip's `BuildAttnPlan`, host
//! code in Gufo's kernel headers ported to Rust, with the check of the tile
//! table the attention launch relies on ([`AttnPlan::check`]).
//!
//! Sequences live in key slots: each owns `[slot_base, slot_base +
//! 32 * ceil(len / 32))`, so a sequence's result is independent of where it
//! sits in the pack. Query work is a table of tiles of up to 16 queries.

/// Tiles (16 queries each) per attention block (`kTilesPerBlock`).
pub const TILES_PER_BLOCK: usize = 2;

/// One sequence of the packed batch (`SeqSpec`). Query rows `q_row0 ..
/// q_row0 + q_count` hold positions `first_pos ..`. Key position `p` (`0 ..
/// first_pos + q_count`) lives in packed K/V row `pre_row0 + p` when `p <
/// pre_len` (the pair's own prefix rows, or the shared prefix stored once),
/// else in row `own_row + (p - pre_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SeqSpec {
    pub q_row0: i32,
    pub q_count: i32,
    pub first_pos: i32,
    pub pre_len: i32,
    pub own_row: i32,
    pub pre_row0: i32,
}

/// One query tile (`rra::Tile`): query `i` is row `q_begin + i` at sequence
/// position `pos0 + i` and sees positions `0 ..= pos0 + i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub q_begin: u32,
    pub q_count: u32,
    pub slot_base: u32,
    pub pos0: u32,
}

/// `AttnPlan`: the attention's tables for one launch geometry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AttnPlan {
    /// Four words per tile: `q_begin`, `q_count`, `slot_base`, `pos0`.
    pub tiles: Vec<u32>,
    /// Query row to `tile * 16 + i` (the Q fragment layout), -1 if none.
    pub q_row_slot: Vec<i32>,
    /// Row `r` of the packed K/V rows feeds the slots
    /// `row_slots[row_slot_off[r] .. row_slot_off[r + 1]]`.
    pub row_slot_off: Vec<i32>,
    pub row_slots: Vec<i32>,
    pub ntiles: u32,
    /// Key tiles of 16 slots over all sequences.
    pub nkt: u32,
}

/// `rra::BuildPlan`: the tiles, the slot-to-row map and the query slots.
fn build_plan(seqs: &[SeqSpec]) -> (Vec<Tile>, Vec<i32>, u32, Vec<i32>) {
    let mut tiles: Vec<Tile> = Vec::new();
    let mut slot_row: Vec<i32> = Vec::new();
    let mut slot: u32 = 0;
    for s in seqs {
        let total = s.first_pos + s.q_count;
        let span = (((total + 31) / 32) * 32) as u32;
        slot_row.resize((slot + span) as usize, -1);
        for p in 0..total {
            slot_row[(slot as i32 + p) as usize] =
                if p < s.pre_len { s.pre_row0 + p } else { s.own_row + (p - s.pre_len) };
        }
        let first = tiles.len();
        let mut i0 = 0;
        while i0 < s.q_count {
            tiles.push(Tile {
                q_begin: (s.q_row0 + i0) as u32,
                q_count: 16.min(s.q_count - i0) as u32,
                slot_base: slot,
                pos0: (s.first_pos + i0) as u32,
            });
            i0 += 16;
        }
        // Pad: the staged kernel works on groups of TILES_PER_BLOCK tiles of
        // one sequence.
        while !(tiles.len() - first).is_multiple_of(TILES_PER_BLOCK) {
            tiles.push(Tile {
                q_begin: s.q_row0 as u32,
                q_count: 0,
                slot_base: slot,
                pos0: s.first_pos as u32,
            });
        }
        // Sequence-major (L2 locality), heavy-first inside a sequence.
        tiles[first..].reverse();
        slot += span;
    }
    let nkt = slot / 16;
    let maxq = seqs.iter().map(|s| s.q_row0 + s.q_count).fold(0, i32::max);
    let mut q_row_slot = vec![-1i32; maxq.max(0) as usize];
    for (t, tile) in tiles.iter().enumerate() {
        for i in 0..tile.q_count {
            q_row_slot[(tile.q_begin + i) as usize] = (t * 16) as i32 + i as i32;
        }
    }
    (tiles, slot_row, nkt, q_row_slot)
}

/// `rra::BuildRowSlots`: the slot-to-row map inverted into a row-to-slots
/// CSR over `rows` packed K/V rows. A slot naming a row outside them is an
/// error (UB in the C++).
fn build_row_slots(slot_row: &[i32], rows: usize) -> Result<(Vec<i32>, Vec<i32>), String> {
    let mut off = vec![0i32; rows + 1];
    for &r in slot_row {
        if r >= 0 {
            *off.get_mut(r as usize + 1).ok_or("attention plan: a key slot outside the rows")? += 1;
        }
    }
    for i in 0..rows {
        off[i + 1] += off[i];
    }
    let mut slots = vec![0i32; off[rows] as usize];
    let mut fill: Vec<i32> = off[..rows].to_vec();
    for (s, &r) in slot_row.iter().enumerate() {
        if r >= 0 {
            let at = &mut fill[r as usize];
            slots[*at as usize] = s as i32;
            *at += 1;
        }
    }
    Ok((off, slots))
}

/// `BuildAttnPlan`: `rows` is the number of packed K/V rows.
pub fn build_attn_plan(seqs: &[SeqSpec], rows: usize) -> Result<AttnPlan, String> {
    let (tiles, slot_row, nkt, q_row_slot) = build_plan(seqs);
    let (row_slot_off, row_slots) = build_row_slots(&slot_row, rows)?;
    Ok(AttnPlan {
        ntiles: tiles.len() as u32,
        tiles: tiles.iter().flat_map(|t| [t.q_begin, t.q_count, t.slot_base, t.pos0]).collect(),
        q_row_slot,
        row_slot_off,
        row_slots,
        nkt,
    })
}

impl AttnPlan {
    /// The tile at `index`.
    pub fn tile(&self, index: usize) -> Tile {
        let w = &self.tiles[index * 4..index * 4 + 4];
        Tile { q_begin: w[0], q_count: w[1], slot_base: w[2], pos0: w[3] }
    }

    /// The bounds the attention kernel (`AttnKernelL`) relies on and its
    /// launch contract cannot state: every tile's queries lie within the
    /// `rows` query rows of the output and hold at most 16, and every block
    /// of [`TILES_PER_BLOCK`] tiles reads only key tiles below `nkt` (from
    /// its first tile's slot base, two key tiles per 32-key chunk up to the
    /// furthest position of its tiles).
    pub fn check(&self, rows: usize) -> Result<(), String> {
        let ntiles = self.ntiles as usize;
        if self.tiles.len() != ntiles * 4 || !ntiles.is_multiple_of(TILES_PER_BLOCK) {
            return Err("attention plan: malformed tile table".into());
        }
        for block in 0..ntiles / TILES_PER_BLOCK {
            let first = self.tile(block * TILES_PER_BLOCK);
            let mut chunks: u64 = 0;
            for i in 0..TILES_PER_BLOCK {
                let t = self.tile(block * TILES_PER_BLOCK + i);
                if t.q_count > 16 || u64::from(t.q_begin) + u64::from(t.q_count) > rows as u64 {
                    return Err("attention plan: a tile's queries lie outside the rows".into());
                }
                if t.q_count > 0 {
                    chunks = chunks.max((u64::from(t.pos0) + u64::from(t.q_count) - 1) / 32 + 1);
                }
            }
            if chunks > 0 && u64::from(first.slot_base >> 4) + 2 * chunks > u64::from(self.nkt) {
                return Err("attention plan: a tile reads keys outside the key tiles".into());
            }
        }
        Ok(())
    }

    /// Entries of `row_slots`.
    pub fn slot_count(&self) -> usize {
        self.row_slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_prefix_feeds_every_pair_and_pads_tiles_in_pairs() {
        // Prefix of 5 rows, then two pairs of 3 and 20 own rows.
        let seqs = [
            SeqSpec { q_row0: 0, q_count: 5, ..SeqSpec::default() },
            SeqSpec { q_row0: 5, q_count: 3, first_pos: 5, pre_len: 5, own_row: 5, pre_row0: 0 },
            SeqSpec { q_row0: 8, q_count: 20, first_pos: 5, pre_len: 5, own_row: 8, pre_row0: 0 },
        ];
        let plan = build_attn_plan(&seqs, 28).unwrap();
        // 32 + 32 + 32 slots; one tile per short sequence padded to two,
        // two tiles for the 20 queries.
        assert_eq!(plan.nkt, 6);
        assert_eq!(plan.ntiles, 6);
        // The padding tile comes first after the reverse.
        assert_eq!(plan.tile(0), Tile { q_begin: 0, q_count: 0, slot_base: 0, pos0: 0 });
        assert_eq!(plan.tile(1), Tile { q_begin: 0, q_count: 5, slot_base: 0, pos0: 0 });
        assert_eq!(plan.tile(4), Tile { q_begin: 24, q_count: 4, slot_base: 64, pos0: 21 });
        assert_eq!(plan.tile(5), Tile { q_begin: 8, q_count: 16, slot_base: 64, pos0: 5 });
        // Each prefix row feeds three slots, an own row one.
        assert_eq!(plan.row_slot_off[1] - plan.row_slot_off[0], 3);
        assert_eq!(&plan.row_slots[0..3], &[0, 32, 64]);
        assert_eq!(plan.row_slot_off[28], 5 * 3 + 23);
        assert_eq!(plan.q_row_slot[0], 16);
        assert_eq!(plan.q_row_slot[8], 5 * 16);
        assert_eq!(plan.q_row_slot.len(), 28);
        plan.check(28).unwrap();
        assert!(plan.check(27).is_err());
    }

    #[test]
    fn the_check_refuses_tiles_past_the_key_tiles() {
        let mut plan =
            build_attn_plan(&[SeqSpec { q_row0: 0, q_count: 40, ..SeqSpec::default() }], 40)
                .unwrap();
        plan.check(40).unwrap();
        plan.nkt -= 1;
        assert!(plan.check(40).is_err());
    }

    #[test]
    fn a_slot_outside_the_rows_is_an_error() {
        let seqs = [SeqSpec { q_row0: 0, q_count: 4, own_row: 2, ..SeqSpec::default() }];
        assert!(build_attn_plan(&seqs, 4).is_err());
    }
}
