//! Prompt lookup (upstream `src/core/speculative/prompt_lookup.hpp`):
//! draft proposals copied from the session's own committed tokens. Qwen3.8
//! Flash-Next proposes them beside its MTP head, the dense Qwen DFlash2
//! draft instead of a neural block.
//!
//! The drafter's context (committed tokens plus the cycle's chain so far)
//! ends in a key of [`KEY_TOKENS`]; among the most recent earlier
//! occurrences of that key, the one whose preceding tokens match the context
//! furthest back wins, and the tokens that followed it are the proposals.
//! Greedy requests require [`MIN_MATCH`] tokens; sampled requests require the
//! longer [`SAMPLED_MIN_MATCH`]: common code syntax and field names alone
//! poorly predict their continuation at temperature and can displace useful
//! neural drafts. Sampled requests index only their starting context: earlier
//! parts of a freshly generated answer are especially poor sources for new
//! prose or code. Greedy requests can also copy repetition within their
//! current answer.
//!
//! Where the last verified copy left off, [`RESUME_MIN_MATCH`] tokens are
//! enough: output that edits a line of the text it is copying rejoins it a
//! few tokens later. A copy that keeps fewer than half of its tokens cannot
//! enable this shorter gate. A new request starts with nothing to resume.
//!
//! A request's first speculative step copies nothing. Its position also
//! bounds later query matches: a shared chat wrapper or tool header must not
//! count as a long matching answer before that answer has been generated.
//!
//! Proposals depend only on the prefix, so rejection sampling (with the
//! proposal as a point mass) keeps the target distribution exact.

pub const KEY_TOKENS: usize = 3;
pub const MIN_MATCH: usize = 12;
/// Sampled code and field extraction often share short syntax without
/// sharing the continuation: a longer match comes first.
pub const SAMPLED_MIN_MATCH: usize = 24;
pub const MAX_MATCH: usize = 64;
pub const MAX_CANDIDATES: usize = 16;
pub const RESUME_MIN_MATCH: usize = 5;
/// A resumed copy continues at most this far past the last copy's end, or
/// [`RESUME_BACK`] tokens before it (the output repeated a few tokens).
pub const RESUME_WINDOW: usize = 512;
pub const RESUME_BACK: usize = 8;
/// Structured copies ([`PromptLookup::splice`]): a field is at least this
/// many tokens of an earlier answer line matching a whole prompt line up to
/// its line break.
pub const SPLICE_MIN_FIELD: usize = 6;
/// Prompt occurrences of a field's first tokens examined, and the longest
/// list entry spliced in.
pub const SPLICE_CANDIDATES: usize = 64;
pub const SPLICE_MAX_FIELD: usize = 64;

/// A token ID the index keys on: the low 21 bits of its two's-complement
/// value, as the C++ `PromptLookup<TokenId>` packs `std::int32_t` and
/// `std::uint32_t` IDs alike.
pub trait LookupToken: Copy + PartialEq + Default {
    fn bits(self) -> u32;
}

impl LookupToken for i32 {
    fn bits(self) -> u32 {
        self as u32
    }
}

impl LookupToken for u32 {
    fn bits(self) -> u32 {
        self
    }
}

/// A match: committed index of the first proposal and the matched context
/// tokens (at least [`KEY_TOKENS`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Match {
    pub start: usize,
    pub length: usize,
}

/// Copy state the index cannot rebuild from the tokens (`State`). Session
/// snapshots carry it, so a restored session copies as the original would
/// have and seeded sampled output replays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupState {
    pub resume: u32,
    pub request_start: u32,
}

/// No resume point or request boundary (`kNoState`).
pub const NO_STATE: u32 = u32::MAX;

impl Default for LookupState {
    fn default() -> Self {
        Self { resume: NO_STATE, request_start: NO_STATE }
    }
}

impl LookupState {
    pub const BYTES: usize = 8;

    pub fn write(&self, out: &mut [u8]) {
        out[..4].copy_from_slice(&self.resume.to_le_bytes());
        out[4..8].copy_from_slice(&self.request_start.to_le_bytes());
    }

    pub fn read(bytes: &[u8]) -> Self {
        let word = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        Self { resume: word(0), request_start: word(4) }
    }

    /// Whether the state can belong to a history of `tokens` committed
    /// tokens (`Valid`).
    pub fn valid(&self, tokens: usize) -> bool {
        (self.request_start == NO_STATE || self.request_start as usize <= tokens)
            && (self.resume == NO_STATE || self.resume as usize <= tokens)
    }
}

const NONE: u32 = u32::MAX;

/// The index of one session (`PromptLookup<TokenId>`).
#[derive(Debug, Default)]
pub struct PromptLookup<T = i32> {
    head: Heads,
    /// `prev[end]` chains the occurrences of the key ending just before
    /// `end`.
    prev: Vec<u32>,
    /// `committed[prev.len() - 1]` when indexed.
    last: T,
    /// Where the last copy's source continues.
    resume: Option<usize>,
    request_start: Option<usize>,
}

impl<T: LookupToken> PromptLookup<T> {
    pub fn clear(&mut self) {
        self.clear_index();
        self.request_start = None;
    }

    /// A request starts: nothing to resume yet (`BeginRequest`).
    pub fn begin_request(&mut self) {
        self.resume = None;
        self.request_start = None;
    }

    /// Called once per decode step; false on a request's first step.
    pub fn step(&mut self, position: usize) -> bool {
        if self.request_start.is_some() {
            return true;
        }
        self.request_start = Some(position);
        false
    }

    pub fn save(&self) -> LookupState {
        let state = |value: Option<usize>| value.map_or(NO_STATE, |v| v as u32);
        LookupState { resume: state(self.resume), request_start: state(self.request_start) }
    }

    /// Clears the index and adopts `state` (checked with
    /// [`LookupState::valid`]).
    pub fn restore(&mut self, state: LookupState) {
        self.clear();
        let value = |v: u32| (v != NO_STATE).then_some(v as usize);
        self.resume = value(state.resume);
        self.request_start = value(state.request_start);
    }

    /// Records a verified copy of `proposed` tokens from committed index
    /// `start` of which `accepted` were kept; the copied text continues at
    /// `start + accepted`. Only a mostly accepted copy enables short
    /// matches. After a splice the accepted tokens need not map one to one
    /// onto the source (entries differ in length); the resume window absorbs
    /// the offset.
    pub fn observe(&mut self, start: usize, proposed: usize, accepted: usize) {
        self.resume = (2 * accepted >= proposed).then_some(start + accepted);
    }

    /// Indexes committed tokens appended since the last call. `committed`
    /// must extend what was indexed before ([`Self::clear`] after anything
    /// else); a shorter history, or one whose last indexed token changed,
    /// restarts the index, so a missed clear never proposes stale copies.
    pub fn extend(&mut self, committed: &[T], prompt_only: bool) {
        let committed = match self.request_start {
            Some(start) if prompt_only => &committed[..committed.len().min(start)],
            _ => committed,
        };
        if committed.len() < self.prev.len()
            || (!self.prev.is_empty() && committed[self.prev.len() - 1] != self.last)
        {
            // begin_request/step may already have set the new request's
            // boundary before its shorter restored history is indexed.
            self.clear_index();
        }
        for end in self.prev.len()..committed.len() {
            let previous = if end >= KEY_TOKENS {
                self.head.exchange(key(&committed[end - KEY_TOKENS..end]), end as u32)
            } else {
                NONE
            };
            self.prev.push(previous);
        }
        if let Some(&last) = committed.get(self.prev.len().wrapping_sub(1)) {
            self.last = last;
        }
        // The newest key (ending at committed.len()) has no continuation yet;
        // it is indexed once the next token commits.
    }

    /// Structured copy (greedy, `Splice`, Gufo #1655): an answer repeating
    /// a line template over a list in the prompt (tool calls over listed
    /// files) copies its previous line, which holds the previous entry. When
    /// the copy from `start` holds a run of [`SPLICE_MIN_FIELD`] or more
    /// tokens ending a prompt line (entry j), and the next prompt line starts
    /// like that line (not only blanks), `out` gets the copy with entry
    /// j + 1 in place of the run, up to `limit` tokens. Returns false with
    /// `out` empty otherwise.
    pub fn splice(
        &self,
        committed: &[T],
        start: usize,
        limit: usize,
        is_break: impl Fn(T) -> bool,
        is_blank: impl Fn(T) -> bool,
        out: &mut Vec<T>,
    ) -> bool {
        out.clear();
        let Some(request_start) = self.request_start else {
            return false;
        };
        if start < request_start || start >= committed.len() || limit <= KEY_TOKENS {
            return false;
        }
        let source_end = committed.len().min(start + limit);
        let mut a = start;
        while a + KEY_TOKENS <= source_end {
            let mut end = self.head.find(key(&committed[a..a + KEY_TOKENS]));
            let mut n = 0;
            while n < SPLICE_CANDIDATES && end != NONE {
                let end_at = end as usize;
                let next_candidate = self.prev[end_at];
                n += 1;
                // The prompt run's start.
                let ps = end_at - KEY_TOKENS;
                if end_at >= request_start || ps == 0 {
                    end = next_candidate;
                    continue;
                }
                // Extend the run forward to the prompt line's break.
                let mut len = KEY_TOKENS;
                while end_at + (len - KEY_TOKENS) < request_start
                    && a + len < committed.len()
                    && !is_break(committed[ps + len])
                    && committed[a + len] == committed[ps + len]
                {
                    len += 1;
                }
                let brk = ps + len;
                if len < SPLICE_MIN_FIELD || brk >= request_start || !is_break(committed[brk]) {
                    end = next_candidate;
                    continue;
                }
                // The run's offset in its prompt line, and the next line's
                // same span. The template before the run is short: a line
                // starting further back (minified JSON, base64) is not
                // walked.
                let mut line = ps;
                while line > 0 && ps - line < SPLICE_MAX_FIELD && !is_break(committed[line - 1]) {
                    line -= 1;
                }
                if line > 0 && !is_break(committed[line - 1]) {
                    end = next_candidate;
                    continue;
                }
                let (offset, next) = (ps - line, brk + 1);
                if next + offset >= request_start {
                    end = next_candidate;
                    continue;
                }
                let (mut same, mut marked) = (offset != 0, false);
                let mut i = 0;
                while i < offset && same {
                    same = committed[line + i] == committed[next + i];
                    marked = marked || !is_blank(committed[line + i]);
                    i += 1;
                }
                if !same || !marked {
                    end = next_candidate;
                    continue;
                }
                let mut next_end = next + offset;
                while next_end < request_start
                    && next_end - next - offset < SPLICE_MAX_FIELD
                    && !is_break(committed[next_end])
                {
                    next_end += 1;
                }
                if next_end >= request_start
                    || !is_break(committed[next_end])
                    || next_end == next + offset
                {
                    end = next_candidate;
                    continue;
                }
                // Template before the run, entry j + 1, template after the
                // run.
                let pieces = committed[start..a]
                    .iter()
                    .chain(&committed[next + offset..next_end])
                    .chain(&committed[a + len..]);
                out.extend(pieces.take(limit).copied());
                return true;
            }
            a += 1;
        }
        false
    }

    /// Copies must end inside the indexed source, even when the query's
    /// committed history has grown beyond a sampled request's source.
    pub fn indexed_tokens(&self) -> usize {
        self.prev.len()
    }

    /// The best match for the context `committed` + `tail` among the indexed
    /// committed tokens, or a zero-length match. `tail` holds the
    /// uncommitted chain (anchor and drafts). With `require_resume`, only a
    /// full match at the last copy's resume point counts: skipping a sampled
    /// neural proposal needs an established copy.
    pub fn find(&self, committed: &[T], tail: &[T], minimum: usize, require_resume: bool) -> Match {
        self.find_accepted(committed, tail, minimum, |_| true, require_resume)
    }

    /// [`Self::find`] among the sources `accept_source` admits, by the
    /// committed index of their first proposal. A backend may reject a
    /// source whose continuation crosses message framing: the search keeps
    /// looking at earlier matches instead of proposing the same rejected
    /// boundary again. Flash-Next admits every source.
    pub fn find_accepted(
        &self,
        committed: &[T],
        tail: &[T],
        minimum: usize,
        accept_source: impl Fn(usize) -> bool,
        require_resume: bool,
    ) -> Match {
        self.search(committed, committed, tail, minimum, accept_source, require_resume, None)
    }

    /// [`Self::find_accepted`] with the indexed tokens in `source` instead of
    /// the context's own committed history: a view of the context, such as
    /// its numbered lines without their numbers
    /// ([`crate::numbered_lines::strip_numbered_lines`]). The match's start
    /// indexes `source`.
    pub fn find_in(
        &self,
        source: &[T],
        committed: &[T],
        tail: &[T],
        minimum: usize,
        accept_source: impl Fn(usize) -> bool,
        require_resume: bool,
    ) -> Match {
        self.search(source, committed, tail, minimum, accept_source, require_resume, None)
    }

    /// [`Self::find_accepted`] that also reports how many tokens of the best
    /// match's continuation every competing occurrence (any other candidate
    /// matching at least half as long, gated or not) proposes too; without
    /// competitors that is the rest of the indexed source (the agreement
    /// rule of the Gemma 4 extension's copy, `Find(..., agreed)`). Repeated
    /// syntax (a log line's timestamp, a declaration's type) matches several
    /// occurrences about as well, and their continuations show how much of
    /// the copy is ambiguous. `None` with a zero-length match. Rejected
    /// sources still compete.
    pub fn find_agreed(
        &self,
        committed: &[T],
        tail: &[T],
        minimum: usize,
        accept_source: impl Fn(usize) -> bool,
        require_resume: bool,
    ) -> (Match, Option<usize>) {
        let mut agreed = None;
        let found = self.search(
            committed,
            committed,
            tail,
            minimum,
            accept_source,
            require_resume,
            Some(&mut agreed),
        );
        (found, agreed)
    }

    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        source: &[T],
        committed: &[T],
        tail: &[T],
        minimum: usize,
        accept_source: impl Fn(usize) -> bool,
        require_resume: bool,
        agreed: Option<&mut Option<usize>>,
    ) -> Match {
        let context = committed.len() + tail.len();
        let available = match self.request_start {
            Some(start) => context - context.min(start),
            None => context,
        };
        let max_match = MAX_MATCH.min(available);
        if max_match < KEY_TOKENS
            || (require_resume && (self.resume.is_none() || max_match < minimum))
        {
            return Match::default();
        }
        let at = |i: usize| {
            if i < committed.len() { committed[i] } else { tail[i - committed.len()] }
        };
        let mut key_tokens = [T::default(); KEY_TOKENS];
        for (i, token) in key_tokens.iter_mut().enumerate() {
            *token = at(context - KEY_TOKENS + i);
        }
        let mut best = Match::default();
        let mut candidates = [Match::default(); MAX_CANDIDATES];
        let mut candidate_count = 0;
        let mut end = self.head.find(key(&key_tokens));
        for _ in 0..MAX_CANDIDATES {
            if end == NONE {
                break;
            }
            let end_at = end as usize;
            // An occurrence ending at `end` proposes source[end..]. The key
            // matched; extend backwards against the context.
            let mut length = KEY_TOKENS;
            while length < max_match
                && end_at > length
                && source[end_at - length - 1] == at(context - length - 1)
            {
                length += 1;
            }
            let resumes = self.resume.is_some_and(|resume| {
                end_at + RESUME_BACK >= resume && end_at <= resume + RESUME_WINDOW
            });
            let allowed = if require_resume {
                resumes && length >= minimum
            } else {
                length >= minimum || (resumes && length >= RESUME_MIN_MATCH)
            };
            if end_at < self.prev.len() {
                candidates[candidate_count] = Match { start: end_at, length };
                candidate_count += 1;
                if length > best.length && allowed && accept_source(end_at) {
                    best = Match { start: end_at, length };
                }
            }
            end = self.prev[end_at];
        }
        if let Some(agreed) = agreed
            && best.length != 0
        {
            let mut same = self.prev.len() - best.start;
            for other in &candidates[..candidate_count] {
                if other.start == best.start || 2 * other.length < best.length {
                    continue;
                }
                let mut k = 0;
                while k < same
                    && other.start + k < self.prev.len()
                    && source[other.start + k] == source[best.start + k]
                {
                    k += 1;
                }
                same = k;
            }
            *agreed = Some(same);
        }
        best
    }

    fn clear_index(&mut self) {
        self.head.clear();
        self.prev.clear();
        self.resume = None;
    }
}

/// Token ids fit in 21 bits (vocabularies up to 2M), so a key packs exactly:
/// equal keys are equal token triples.
fn key<T: LookupToken>(tokens: &[T]) -> u64 {
    tokens.iter().fold(0u64, |key, &t| (key << 21) | (u64::from(t.bits()) & 0x1F_FFFF))
}

/// Key -> end of its most recent occurrence: open addressing with linear
/// probing, at most half full. Clearing keeps the capacity, so a session
/// re-indexing after a restore allocates nothing.
#[derive(Debug)]
struct Heads {
    keys: Vec<u64>,
    values: Vec<u32>,
    size: usize,
    shift: u32,
}

/// Keys use 63 bits (three 21-bit ids), so all ones is never a key.
const EMPTY: u64 = u64::MAX;

impl Default for Heads {
    fn default() -> Self {
        Self { keys: Vec::new(), values: Vec::new(), size: 0, shift: 64 }
    }
}

impl Heads {
    /// Sets `key` to `value` and returns its previous value, or `NONE`.
    fn exchange(&mut self, key: u64, value: u32) -> u32 {
        if 2 * (self.size + 1) > self.keys.len() {
            self.grow();
        }
        let mask = self.keys.len() - 1;
        let mut i = self.slot(key);
        while self.keys[i] != EMPTY && self.keys[i] != key {
            i = (i + 1) & mask;
        }
        if self.keys[i] == EMPTY {
            self.keys[i] = key;
            self.size += 1;
            self.values[i] = value;
            return NONE;
        }
        std::mem::replace(&mut self.values[i], value)
    }

    fn find(&self, key: u64) -> u32 {
        if self.size == 0 {
            return NONE;
        }
        let mask = self.keys.len() - 1;
        let mut i = self.slot(key);
        loop {
            if self.keys[i] == key {
                return self.values[i];
            }
            if self.keys[i] == EMPTY {
                return NONE;
            }
            i = (i + 1) & mask;
        }
    }

    fn clear(&mut self) {
        if self.size != 0 {
            self.keys.fill(EMPTY);
            self.size = 0;
        }
    }

    /// Fibonacci hashing: the multiply's top bits index the table.
    fn slot(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    fn grow(&mut self) {
        let capacity = if self.keys.is_empty() { 1024 } else { 2 * self.keys.len() };
        let keys = std::mem::replace(&mut self.keys, vec![EMPTY; capacity]);
        let values = std::mem::replace(&mut self.values, vec![0; capacity]);
        self.shift = 64 - capacity.trailing_zeros();
        self.size = 0;
        let mask = capacity - 1;
        for (key, value) in keys.into_iter().zip(values) {
            if key != EMPTY {
                let mut j = self.slot(key);
                while self.keys[j] != EMPTY {
                    j = (j + 1) & mask;
                }
                self.keys[j] = key;
                self.values[j] = value;
                self.size += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(first: i32, count: usize) -> Vec<i32> {
        (0..count as i32).map(|i| first + i).collect()
    }

    /// A copied passage is proposed once the context repeats MIN_MATCH of
    /// its tokens, continuing where the earlier occurrence continued
    /// (upstream `CheckCopy`).
    #[test]
    fn copies_a_repeated_passage() {
        let mut committed = range(1000, 40);
        committed.extend(range(5000, 7));
        let quote = committed[5..15].to_vec();
        committed.extend(quote);
        let mut lookup = PromptLookup::default();
        lookup.extend(&committed, false);
        let found = lookup.find(&committed, &[1015, 1016], MIN_MATCH, false);
        assert_eq!((found.length, found.start), (12, 17));
        assert_eq!(committed[found.start], 1017);
        assert_eq!(lookup.find(&committed, &[1015], MIN_MATCH, false).length, 0, "11 tokens");
        assert_eq!(
            lookup.find(&committed, &[1015, 1016], SAMPLED_MIN_MATCH, false).length,
            0,
            "a short match passed the sampled gate"
        );
        let sampled = lookup.find(&committed, &range(1015, 14), SAMPLED_MIN_MATCH, false);
        assert_eq!((sampled.length, sampled.start), (24, 29));
    }

    /// Unsigned IDs, as the dense Qwen draft keeps them, key exactly like
    /// the same signed IDs.
    #[test]
    fn unsigned_ids_match_like_signed_ones() {
        let signed = {
            let mut committed = range(1000, 40);
            committed.extend(range(5000, 7));
            let quote = committed[5..15].to_vec();
            committed.extend(quote);
            committed
        };
        let unsigned: Vec<u32> = signed.iter().map(|&t| t as u32).collect();
        let mut lookup = PromptLookup::<u32>::default();
        lookup.extend(&unsigned, false);
        let found = lookup.find(&unsigned, &[1015, 1016], MIN_MATCH, false);
        assert_eq!((found.length, found.start), (12, 17));
    }

    /// The occurrence matching furthest back wins, not the most recent one
    /// (`CheckLongestWins`).
    #[test]
    fn the_longest_match_wins() {
        let a = range(100, 20);
        let mut committed = a.clone();
        committed.push(7);
        committed.extend([900, 901, 117, 118, 119, 8]);
        committed.extend(&a[..17]);
        let mut lookup = PromptLookup::default();
        lookup.extend(&committed, false);
        let found = lookup.find(&committed, &[117, 118, 119], MIN_MATCH, false);
        assert!(found.length >= 12 && committed[found.start] == 7);
    }

    /// The nearest repeated passage ends at a message boundary: rejecting
    /// that source finds an earlier complete continuation, while the default
    /// search Flash-Next uses still takes the nearest one, and a filtered
    /// search still needs an established copy when one is required
    /// (`CheckFilteredContinuation`).
    #[test]
    fn a_rejected_source_selects_an_earlier_continuation() {
        let passage = range(1000, 40);
        let mut committed = passage.clone();
        committed.extend(&passage[..24]);
        committed.extend([9000, 9001, 9002]);
        committed.extend(&passage[..23]);
        let mut lookup = PromptLookup::default();
        lookup.extend(&committed, false);
        let tail = [1023];
        let nearest = lookup.find(&committed, &tail, 24, false);
        assert!(
            nearest.start == 64 && committed[nearest.start] == 9000,
            "unfiltered lookup no longer chooses the nearest equal match"
        );
        let valid_source = |start: usize| {
            let count = 7.min(committed.len() - start);
            !committed[start..start + count].contains(&9000)
        };
        let filtered = lookup.find_accepted(&committed, &tail, 24, valid_source, false);
        assert!(
            filtered.start == 24 && filtered.length == 24 && committed[filtered.start] == 1024,
            "rejected boundary did not select an earlier valid continuation"
        );
        assert_eq!(
            lookup.find_accepted(&committed, &tail, 24, |_| false, false).length,
            0,
            "lookup ignored a source rejection"
        );
        assert_eq!(
            lookup.find_accepted(&committed, &tail, 24, valid_source, true).length,
            0,
            "filtering bypassed the required accepted copy"
        );
        lookup.observe(23, 1, 1);
        let resumed = lookup.find_accepted(&committed, &tail, 24, valid_source, true);
        assert!(
            resumed.start == 24 && resumed.length == 24,
            "a valid filtered continuation did not resume"
        );
        lookup.observe(63, 1, 1);
        assert_eq!(
            lookup.find_accepted(&committed, &tail, 24, valid_source, true).length,
            0,
            "filtering resumed a different source outside the resume window"
        );
    }

    /// Once a sampled thinking request closed its reasoning, indexing the
    /// history up to its `</think>` lets the answer copy drafted code or
    /// text from the reasoning, while `</think>` and the live answer stay
    /// out, and a restored state indexes the same span
    /// (`CheckClosedReasoningSources`, Gufo #1814).
    #[test]
    fn a_sampled_answer_copies_from_closed_reasoning() {
        const THINK_END: i32 = 99_999;
        // A prompt ending with <think>.
        let mut committed = range(1000, 32);
        let request_start = committed.len();
        let mut sampled = PromptLookup::default();
        assert!(!sampled.step(request_start), "first step copied");
        // Drafted code inside the reasoning: still open, so the sampled
        // lookup indexes the prompt only.
        let draft_code = range(6000, 48);
        committed.extend(&draft_code);
        sampled.extend(&committed, true);
        assert_eq!(sampled.indexed_tokens(), request_start, "open reasoning leaked");
        // The reasoning closes; the answer starts repeating the code.
        let think_close = committed.len();
        committed.push(THINK_END);
        committed.extend(&draft_code[..23]);
        let tail = [6023];
        sampled.extend(&committed[..think_close], false);
        assert_eq!(sampled.indexed_tokens(), think_close, "closed reasoning not indexed");
        let found = sampled.find(&committed, &tail, SAMPLED_MIN_MATCH, false);
        assert_eq!((found.length, found.start), (24, request_start + 24));
        assert_eq!(committed[found.start], 6024);
        // The copy stops strictly before </think>.
        assert_eq!(sampled.indexed_tokens() - found.start, 24);
        assert_eq!(committed[sampled.indexed_tokens()], THINK_END);
        // Text generated only after </think> stays unindexed.
        let live = range(8000, 32);
        committed.extend(&live);
        committed.extend(&live[..23]);
        sampled.extend(&committed[..think_close], false);
        assert_eq!(sampled.indexed_tokens(), think_close);
        assert_eq!(sampled.find(&committed, &[8023], SAMPLED_MIN_MATCH, false).length, 0);
        // A snapshot restored mid-answer indexes the same span again.
        let mut restored = PromptLookup::default();
        restored.restore(sampled.save());
        restored.extend(&committed[..think_close], false);
        assert_eq!(restored.indexed_tokens(), think_close);
    }

    /// Incremental indexing equals a full build; a shorter or rewritten
    /// history restarts the index (`CheckIncremental`, `CheckRewrite`).
    #[test]
    fn incremental_and_rewritten_histories() {
        let mut committed = range(1, 30);
        committed.extend(range(1, 20));
        let mut whole = PromptLookup::default();
        whole.extend(&committed, false);
        let mut steps = PromptLookup::default();
        for n in (1..=committed.len()).step_by(3) {
            steps.extend(&committed[..n], false);
        }
        steps.extend(&committed, false);
        let (a, b) = (
            whole.find(&committed, &[21], MIN_MATCH, false),
            steps.find(&committed, &[21], MIN_MATCH, false),
        );
        assert!(a == b && a.length >= 12);
        let fresh = range(500, 10);
        steps.extend(&fresh, false);
        assert_eq!(steps.find(&fresh, &[21], MIN_MATCH, false).length, 0);

        let rewritten = range(700, committed.len());
        whole.extend(&rewritten, false);
        assert_eq!(whole.find(&rewritten, &[1, 2, 3], MIN_MATCH, false).length, 0);
        let mut longer = range(300, 25);
        longer.extend(range(300, 15));
        whole.extend(&longer, false);
        let found = whole.find(&longer, &[315], MIN_MATCH, false);
        assert!(found.length >= 12 && longer[found.start] == 316);
    }

    /// A mostly accepted copy lets five tokens resume it, only near where it
    /// left off; snapshots carry that state; a new request forgets it
    /// (`CheckResume`).
    #[test]
    fn resumes_a_verified_copy() {
        let mut committed = range(1000, 40);
        committed.extend(range(5000, 3));
        committed.extend(&range(1000, 40)[20..25]);
        let mut lookup = PromptLookup::default();
        lookup.extend(&committed, false);
        let tail = [1025];
        assert_eq!(lookup.find(&committed, &tail, MIN_MATCH, false).length, 0, "no resume yet");
        lookup.observe(20, 4, 1);
        assert_eq!(lookup.find(&committed, &tail, MIN_MATCH, false).length, 0, "a rejected copy");
        lookup.observe(20, 4, 4);
        let found = lookup.find(&committed, &tail, MIN_MATCH, false);
        assert_eq!((found.length, found.start), (6, 26));
        let state = lookup.save();
        assert!(state.valid(committed.len()) && !state.valid(19));
        let mut bytes = [0u8; LookupState::BYTES];
        state.write(&mut bytes);
        let mut restored = PromptLookup::default();
        restored.restore(LookupState::read(&bytes));
        restored.extend(&committed, false);
        assert_eq!(restored.find(&committed, &tail, MIN_MATCH, false), found);
        restored.begin_request();
        assert_eq!(restored.find(&committed, &tail, MIN_MATCH, false).length, 0);
        // A sampled copy skips the neural head only from a resume point and
        // with a full sampled match.
        assert_eq!(lookup.find(&committed, &tail, SAMPLED_MIN_MATCH, true).length, 0);
    }

    /// A request's first step copies nothing and bounds later matches to
    /// its own output (`Step`).
    #[test]
    fn the_first_step_bounds_matches() {
        let mut committed = range(1, 30);
        committed.extend(range(1, 20));
        let mut lookup = PromptLookup::default();
        assert!(!lookup.step(committed.len()));
        assert!(lookup.step(committed.len()));
        lookup.extend(&committed, false);
        assert_eq!(lookup.find(&committed, &[21], MIN_MATCH, false).length, 0);
    }

    /// Structured copy: the prompt lists entries `U P1..P6 X_i S <break>`;
    /// the answer writes `T.. Q P1..P6 X_i S E1 E2 <break>` per entry (Q
    /// differs from U, as a quote fused with the path's first segment does).
    /// A copy of the answer's previous line splices in the next entry where
    /// that line had its own (upstream `CheckSplice`, Gufo #1655).
    #[test]
    fn splices_the_next_list_entry() {
        const BREAK: i32 = 9;
        const S: i32 = 8;
        const E1: i32 = 7;
        const E2: i32 = 6;
        const U: i32 = 5;
        const Q: i32 = 4;
        let is_break = |t: i32| t == BREAK;
        let is_blank = |_: i32| false;
        let prefix = range(100, 6);
        let template = range(200, 4);
        // The list follows a line break.
        let mut committed = vec![1, 2, BREAK];
        for i in 0..4 {
            committed.push(U);
            committed.extend(&prefix);
            committed.extend([300 + i, S, BREAK]);
        }
        let mut lookup = PromptLookup::<i32>::default();
        lookup.begin_request();
        assert!(!lookup.step(committed.len()), "a request's first step copied");
        let line0 = committed.len();
        committed.extend(&template);
        committed.push(Q);
        committed.extend(&prefix);
        committed.extend([300, S, E1, E2, BREAK]);
        lookup.extend(&committed, false);
        let mut out = Vec::new();
        // A copy of line 0 from its template start: entry 1 replaces entry 0.
        assert!(lookup.splice(&committed, line0, 16, is_break, is_blank, &mut out));
        let mut want = template.clone();
        want.push(Q);
        want.extend(&prefix);
        want.extend([301, S, E1, E2, BREAK]);
        assert_eq!(out, want, "the splice is not template, entry 1, template");
        // The limit bounds the proposal.
        assert!(lookup.splice(&committed, line0, 8, is_break, is_blank, &mut out));
        assert_eq!(out.len(), 8, "the splice exceeded its limit");
        // A source in the prompt, or a window without a field, keeps the
        // plain copy.
        assert!(!lookup.splice(&committed, 3, 16, is_break, is_blank, &mut out));
        assert!(out.is_empty(), "a prompt source was spliced");
        assert!(
            !lookup.splice(&committed, line0, 4, is_break, is_blank, &mut out),
            "a window without a whole field was spliced"
        );
        // A blank shared prefix (indentation) does not make a list.
        let all_blank = |t: i32| t == U || t == Q || (100..106).contains(&t);
        assert!(
            !lookup.splice(&committed, line0, 16, is_break, all_blank, &mut out),
            "a blank shared prefix was spliced"
        );
    }

    /// Prompt lines whose text before the run is longer than
    /// [`SPLICE_MAX_FIELD`] (minified JSON, base64) are not walked back to
    /// their start, nor spliced (upstream `CheckSpliceLongLine`).
    #[test]
    fn long_prompt_lines_are_not_spliced() {
        const BREAK: i32 = 9;
        const S: i32 = 8;
        let is_break = |t: i32| t == BREAK;
        let is_blank = |_: i32| false;
        let lead = range(500, SPLICE_MAX_FIELD + 6);
        let prefix = range(100, 6);
        let mut committed = vec![1, 2, BREAK];
        for i in 0..4 {
            committed.extend(&lead);
            committed.extend(&prefix);
            committed.extend([300 + i, S, BREAK]);
        }
        let mut lookup = PromptLookup::<i32>::default();
        lookup.begin_request();
        assert!(!lookup.step(committed.len()), "a request's first step copied");
        let line0 = committed.len();
        committed.extend(&prefix);
        committed.extend([300, S, BREAK]);
        lookup.extend(&committed, false);
        let mut out = Vec::new();
        assert!(
            !lookup.splice(&committed, line0, 16, is_break, is_blank, &mut out),
            "a line longer than SPLICE_MAX_FIELD before the run was spliced"
        );
    }

    /// `find_in` matches the context against another source (a view of
    /// it): the context's own history is not searched, and the proposal
    /// indexes the view (upstream `CheckFindInView`).
    #[test]
    fn finds_in_a_view_of_the_context() {
        let view = range(1000, 40);
        // A prompt that does not hold the view.
        let mut committed = range(5000, 30);
        committed.extend(&view[5..15]);
        let mut lookup = PromptLookup::default();
        lookup.extend(&view, false);
        let tail = [1015, 1016];
        let found = lookup.find_in(&view, &committed, &tail, MIN_MATCH, |_| true, false);
        assert_eq!(
            (found.length, found.start),
            (12, 17),
            "the view match does not continue the view"
        );
        let mut own = PromptLookup::default();
        own.extend(&committed, false);
        assert_eq!(
            own.find(&committed, &tail, MIN_MATCH, false).length,
            0,
            "the context's own history matched the view's passage"
        );
    }
}
