//! The host's words of a chained recurrent state (Gufo #1459's
//! `GdnChainWords` and the session fields `chain_start_`, `chain_rows_`,
//! `gdn_conv_pending_` and `chain_spec_` that `Forward`, `Rollback` and
//! `MaterializeGdn` keep), so the executor and the launch checks share them.

use crate::{GDN_CHAIN_ROWS, GDN_CHAIN_SLOTS};

// A pass of up to eight rows writes after a chain of GDN_CHAIN_ROWS.
const _: () = assert!(GDN_CHAIN_SLOTS >= GDN_CHAIN_ROWS + 8);

/// A session's chained recurrent state. Decode passes leave their update
/// rows in each layer's ring instead of storing the state, and a pass that
/// would grow the chain past [`GDN_CHAIN_ROWS`] stores it first (a flush);
/// a chained verification's rollback drops its rejected rows from the chain
/// and leaves the history to the next pass. The state in memory lacks the
/// chain's rows (and the history the rollback left) until a pass flushes
/// them or a reader applies them ([`GdnChain::take`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GdnChain {
    /// Ring slot of the first row the state in memory lacks.
    start: u32,
    /// Update rows the state in memory lacks.
    rows: u32,
    /// The rollback row (+1) whose history replaces the one in memory, or 0.
    conv: u32,
    /// The last pass was a chained verification whose rollback is pending.
    speculative: bool,
}

/// What a reader applies before it reads the state ([`GdnChain::take`]):
/// `rows` update rows from ring slot `start` (`apply_gdn_chains`), then the
/// history of rollback row `conv` - 1 when `conv` is nonzero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnChainApply {
    pub start: u32,
    pub rows: u32,
    pub conv: u32,
}

impl GdnChain {
    /// Whether the state or history in memory lacks chained work.
    pub fn deferred(&self) -> bool {
        self.rows != 0 || self.conv != 0
    }

    /// Whether a chained verification waits for its rollback.
    pub fn speculative(&self) -> bool {
        self.speculative
    }

    /// The words of a chained pass of `n` rows (`GdnChainWords`: history
    /// row, ring slot, chained rows, flush), whose launches take the
    /// history the chain left. It flushes when its rows would grow the chain
    /// past [`GDN_CHAIN_ROWS`] (Gufo also flushes a pass that rebuilds a
    /// pending rollback, which this engine's verifications never leave).
    pub fn begin(&mut self, n: u32) -> [u32; 4] {
        let flush = self.rows + n > GDN_CHAIN_ROWS;
        let words = [self.conv, self.start, self.rows, u32::from(flush)];
        self.conv = 0;
        words
    }

    /// After the chained pass of `n` rows that ran with `words`
    /// ([`begin`](Self::begin)): a flush stored the chain, and the pass's
    /// rows follow it.
    pub fn end(&mut self, words: [u32; 4], n: u32, speculative: bool) {
        if words[3] != 0 {
            self.start = (self.start + self.rows) % GDN_CHAIN_SLOTS;
            self.rows = 0;
        }
        self.rows += n;
        self.speculative = speculative;
    }

    /// After a pass that stored its state (it ran with nothing deferred).
    pub fn stored(&mut self) {
        self.speculative = false;
    }

    /// Keeps the first `keep` of the last verification's `n` rows. True
    /// when that verification chained: its rejected rows leave the chain and
    /// the next pass takes the history of rollback row `keep` - 1; false
    /// when it stored its state, which the caller restores from the rollback
    /// rows (`Rollback`).
    pub fn rollback(&mut self, n: u32, keep: u32) -> Result<bool, &'static str> {
        if !std::mem::take(&mut self.speculative) {
            return Ok(false);
        }
        if keep < n {
            if keep == 0 || self.rows < n - keep {
                return Err("chained rollback outside its pass");
            }
            self.rows -= n - keep;
            self.conv = keep;
        }
        Ok(true)
    }

    /// Takes the chained work a reader applies first (`MaterializeGdn`);
    /// `None` when nothing is deferred. Refused while a chained
    /// verification waits for its rollback, which drops rows of the chain.
    pub fn take(&mut self) -> Result<Option<GdnChainApply>, &'static str> {
        if self.speculative && self.deferred() {
            return Err("recurrent state with a pending speculative batch; roll back first");
        }
        if !self.deferred() {
            return Ok(None);
        }
        let apply = GdnChainApply { start: self.start, rows: self.rows, conv: self.conv };
        self.start = (self.start + self.rows) % GDN_CHAIN_SLOTS;
        self.rows = 0;
        self.conv = 0;
        Ok(Some(apply))
    }

    /// Takes the history word alone (`gdn_conv_pending_`): the rollback
    /// row (+1) whose history a reader copies into memory before a pass
    /// that chains on (a batched decode pass), or 0. Refused, like
    /// [`take`](Self::take), while a chained verification waits for its
    /// rollback.
    pub fn take_conv(&mut self) -> Result<u32, &'static str> {
        if self.speculative && self.deferred() {
            return Err("recurrent state with a pending speculative batch; roll back first");
        }
        Ok(std::mem::take(&mut self.conv))
    }

    /// Forgets the chain of a state the caller overwrites or clears
    /// (`TrimRollback`, `Reset`).
    pub fn discard(&mut self) {
        self.rows = 0;
        self.conv = 0;
        self.speculative = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gufo's `Forward` and `Rollback` bookkeeping over a decode sequence:
    /// the chain never outgrows the ring, flushes exactly when a pass would
    /// pass [`GDN_CHAIN_ROWS`], and its rows count what the state lacks.
    #[test]
    fn chain_words_follow_forward_and_rollback() {
        let mut chain = GdnChain::default();
        // Rows a stored state lacks, counted independently.
        let mut lacking = 0u32;
        let mut flushes = 0;
        let steps = [(1, 1), (8, 3), (1, 1), (8, 8), (5, 2), (8, 1), (1, 1), (7, 7), (8, 4)];
        for _ in 0..6 {
            for (n, keep) in steps {
                let before = chain;
                let words = chain.begin(n);
                assert_eq!(words[0], before.conv);
                assert_eq!(words[1], before.start);
                assert_eq!(words[2], before.rows);
                let flush = words[3] != 0;
                assert_eq!(flush, before.rows + n > GDN_CHAIN_ROWS);
                if flush {
                    flushes += 1;
                    lacking = 0;
                }
                chain.end(words, n, n > 1);
                lacking += n;
                assert!(chain.rows <= GDN_CHAIN_ROWS && chain.start < GDN_CHAIN_SLOTS);
                assert!(chain.speculative() == (n > 1));
                if n > 1 {
                    assert_eq!(chain.rollback(n, keep), Ok(true));
                    lacking -= n - keep;
                }
                // The pass took the history word; a cut verification leaves
                // its own.
                assert_eq!(chain.conv, if keep < n { keep } else { 0 });
                assert_eq!(chain.rows, lacking);
                assert!(!chain.speculative());
            }
        }
        assert!(flushes >= 4, "the sequence did not flush");
        let GdnChain { start, rows, conv, .. } = chain;
        assert_eq!(chain.take(), Ok(Some(GdnChainApply { start, rows, conv })));
        assert!(!chain.deferred() && chain.start == (start + rows) % GDN_CHAIN_SLOTS);
        assert_eq!(chain.take(), Ok(None));
    }

    /// A reader between a chained verification and its rollback is refused:
    /// applying the chain would store the rows the rollback drops.
    #[test]
    fn readers_wait_for_a_chained_rollback() {
        let mut chain = GdnChain::default();
        let words = chain.begin(4);
        chain.end(words, 4, true);
        assert!(chain.take().is_err());
        assert_eq!(chain.rollback(4, 2), Ok(true));
        assert_eq!(chain.take(), Ok(Some(GdnChainApply { start: 0, rows: 2, conv: 2 })));
        // A stored verification rolls back from the rollback rows.
        chain.stored();
        assert_eq!(chain.rollback(4, 2), Ok(false));
        // A rollback past what the chain holds is refused.
        let words = chain.begin(3);
        chain.end(words, 3, true);
        chain.rows = 1;
        assert!(chain.rollback(3, 1).is_err());
        chain.discard();
        assert!(!chain.deferred() && !chain.speculative());
        // A batched pass takes the history and chains on: its words carry
        // the rows alone.
        let words = chain.begin(4);
        chain.end(words, 4, true);
        assert!(chain.take_conv().is_err());
        assert_eq!(chain.rollback(4, 3), Ok(true));
        assert_eq!(chain.take_conv(), Ok(3));
        let start = chain.start;
        assert_eq!(chain.begin(1), [0, start, 3, 0]);
    }
}
