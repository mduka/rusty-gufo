//! Decode rounds while adapted requests run (Gufo #1536,
//! `src/serving/text/decode_round.hpp`): a round steps each row of its
//! unserved prefix once, in batches of rows whose adapter selections may
//! share a pass.

use std::collections::VecDeque;

use gufo_core::text::{Error, Result};

/// Removes stopped rows among the first `scan` without moving the boundary
/// between the round's unserved rows and their successors
/// (`RetireStoppedDecoders`): each stopped unserved row shortens the
/// unserved prefix `remaining` by one. A yielded pass polls only its
/// outstanding prefix. `stopped` runs once per scanned row, in order.
pub(super) fn retire_stopped_decoders<T>(
    rows: &mut VecDeque<T>,
    remaining: &mut usize,
    scan: usize,
    mut stopped: impl FnMut(&mut T) -> bool,
) {
    let prefix = *remaining;
    let mut index = 0;
    rows.retain_mut(|row| {
        let position = index;
        index += 1;
        if position >= scan || !stopped(row) {
            return true;
        }
        if position < prefix && *remaining != 0 {
            *remaining -= 1;
        }
        false
    });
}

/// Moves the next batch of a round from `rows` into `batch`
/// (`TakeCompatibleDecoders`): the first eligible row of the unserved
/// prefix `remaining` (all of `rows` when it is zero) anchors it, and the
/// eligible rows after it that are compatible with the anchor join, up to
/// `limit` and the plan `width` gives for their count. Surviving decoders
/// rejoin at the back, so an ordinary or yield round stays within its
/// unserved prefix even when a compatible survivor is next to it. Without
/// an eligible row in the prefix, a newly due arrival after it may run; its
/// turn does not consume the outstanding prefix. An error when no row is
/// eligible.
pub(super) fn take_compatible_decoders<T>(
    rows: &mut VecDeque<T>,
    remaining: &mut usize,
    limit: usize,
    batch: &mut Vec<T>,
    eligible: impl Fn(&T) -> bool,
    compatible: impl Fn(&T, &T) -> bool,
    width: impl FnOnce(usize) -> usize,
) -> Result<()> {
    if *remaining == 0 {
        *remaining = rows.len();
    }
    let boundary = (*remaining).min(rows.len());
    let mut end = boundary;
    let mut first = rows.range(..end).position(&eligible);
    let unserved = first.is_some();
    if !unserved {
        end = rows.len();
        first = rows.range(boundary..).position(&eligible).map(|index| boundary + index);
    }
    let Some(first) = first else {
        return Err(Error::logic("decode work has no eligible row"));
    };
    let matches = |row: &T| eligible(row) && compatible(&rows[first], row);
    let count = rows.range(first..end).filter(|row| matches(row)).count();
    let capacity = limit.min(count).min(width(count));
    let taken: Vec<usize> =
        (first..end).filter(|&index| matches(&rows[index])).take(capacity).collect();
    // The rows the batch skips keep their order and place.
    let start = batch.len();
    batch.reserve(taken.len());
    for &index in taken.iter().rev() {
        batch.extend(rows.remove(index));
    }
    batch[start..].reverse();
    if unserved {
        *remaining -= taken.len();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Odd rows use one selection, even rows another; a plan is two wide.
    fn take(
        rows: &mut VecDeque<i32>,
        remaining: &mut usize,
        eligible: impl Fn(&i32) -> bool,
    ) -> Vec<i32> {
        let mut batch = Vec::new();
        take_compatible_decoders(
            rows,
            remaining,
            rows.len(),
            &mut batch,
            eligible,
            |a, b| a % 2 == b % 2,
            |_| 2,
        )
        .unwrap();
        rows.extend(batch.iter().copied());
        batch
    }

    /// `TestOrdinaryAdapterRound`: survivors remain runnable in turn order.
    #[test]
    fn an_ordinary_round_serves_every_row_once_in_turn() {
        let any = |_: &i32| true;
        let mut rows: VecDeque<i32> = (1..=6).collect();
        let mut remaining = 0;
        let mut turns = Vec::new();
        while turns.len() < 6 {
            turns.extend(take(&mut rows, &mut remaining, any));
        }
        assert_eq!(turns, [1, 3, 2, 4, 5, 6], "six distinct turns before any repeat");

        let mut rows: VecDeque<i32> = (1..=6).collect();
        let mut remaining = 0;
        assert_eq!(
            take(&mut rows, &mut remaining, |&r| r == 2 || r == 6),
            [2, 6],
            "ordinary due-only group skips non-due peers"
        );
        rows.push_back(7);
        assert_eq!(
            take(&mut rows, &mut remaining, |&r| r == 7),
            [7],
            "new due arrival does not consume an outstanding turn"
        );
        assert_eq!(remaining, 4, "new due arrival does not consume an outstanding turn");
        let scan = rows.len();
        retire_stopped_decoders(&mut rows, &mut remaining, scan, |&mut r| r == 3 || r == 6);
        assert_eq!(take(&mut rows, &mut remaining, any), [1, 5]);
        assert_eq!(take(&mut rows, &mut remaining, any), [4]);
        assert_eq!(remaining, 0, "cancellation on either side preserves the round");
    }

    #[test]
    fn retiring_counts_only_unserved_rows_and_scans_a_prefix() {
        let mut rows: VecDeque<i32> = (1..=6).collect();
        let mut remaining = 3;
        retire_stopped_decoders(&mut rows, &mut remaining, 5, |&mut r| r % 2 == 0);
        assert_eq!(rows, [1, 3, 5, 6], "the sixth row is past the scan");
        assert_eq!(remaining, 2, "only the stopped row of the prefix shortens it");
        let mut polled = Vec::new();
        retire_stopped_decoders(&mut rows, &mut remaining, 2, |&mut r| {
            polled.push(r);
            false
        });
        assert_eq!(polled, [1, 3], "a yielded pass polls only its outstanding prefix");
    }

    #[test]
    fn a_batch_is_bounded_by_the_limit_and_the_plan_width() {
        let mut rows: VecDeque<i32> = [1, 3, 5, 7, 2].into();
        let mut remaining = 0;
        let mut batch = Vec::new();
        let mut asked = 0;
        take_compatible_decoders(
            &mut rows,
            &mut remaining,
            3,
            &mut batch,
            |_| true,
            |a, b| a % 2 == b % 2,
            |count| {
                asked = count;
                count
            },
        )
        .unwrap();
        assert_eq!(asked, 4, "the plan is chosen for every compatible eligible row");
        assert_eq!(batch, [1, 3, 5]);
        assert_eq!(rows, [7, 2]);
        assert_eq!(remaining, 2);
    }

    /// With an eligible row anywhere in `rows`, whatever the prefix, a unit
    /// of at least one candidate on a plan at least one wide takes it or an
    /// earlier eligible row: the error below needs a unit without any.
    #[test]
    fn an_eligible_row_is_always_taken() {
        for count in 1..=5usize {
            for pattern in 1..1u32 << count {
                for prefix in 0..=count + 1 {
                    for limit in 1..=3 {
                        let mut rows: VecDeque<usize> = (0..count).collect();
                        let mut remaining = prefix;
                        let mut batch = Vec::new();
                        let eligible = |&row: &usize| pattern & (1 << row) != 0;
                        take_compatible_decoders(
                            &mut rows,
                            &mut remaining,
                            limit,
                            &mut batch,
                            eligible,
                            |a, b| a % 2 == b % 2,
                            |_| 1,
                        )
                        .unwrap();
                        assert!(
                            !batch.is_empty() && batch.iter().all(eligible),
                            "{count} rows, pattern {pattern:b}, prefix {prefix}: {batch:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn decode_work_without_an_eligible_row_is_a_logic_error() {
        let mut rows: VecDeque<i32> = [1, 2].into();
        let mut remaining = 0;
        let mut batch = Vec::new();
        let error = take_compatible_decoders(
            &mut rows,
            &mut remaining,
            2,
            &mut batch,
            |_| false,
            |_, _| true,
            |_| 2,
        )
        .unwrap_err();
        assert_eq!(error.message(), "decode work has no eligible row");
        assert_eq!(rows, [1, 2]);
    }
}
