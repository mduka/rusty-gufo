//! An immutable Unicode DFA for the intersection of string predicates
//! (`src/core/json_schema_regex.cpp`). gufo-json-schema, Gufo 0.36.0's
//! compiler, turns the patterns into the DFA's tables, as in C++; this
//! steps over them. Unicode properties and `\s` resolve through
//! [`unicode_set`], where C++ asks ICU. Every admitted prefix has an
//! accepting continuation within the length bounds.

use std::sync::Arc;

use gufo_json_schema::{Chars, Dfa, UnicodeSets};

use super::SchemaError;
use super::unicode_set::{self, CodepointSet};

type Id = u32;

/// The dead DFA state (`JsonSchemaRegex::kDead`).
pub(crate) const DEAD: Id = gufo_json_schema::DEAD;

/// ECMA-262 WhiteSpace and LineTerminator, the set the compiler asks for
/// `\s`.
const WHITESPACE: &str = "[\\p{Zs}\\u0009-\\u000d\\u2028\\u2029\\ufeff]";

/// Resolves the UnicodeSet patterns the compiler asks for (`ResolveSet`):
/// `\s`'s set, `[\p{NAME}]` and `[\P{NAME}]`. Any other pattern, and an
/// unknown property, is rejected as ICU rejects it.
struct Sets;

fn resolve(pattern: &str) -> Option<CodepointSet> {
    if pattern == WHITESPACE {
        let mut set = unicode_set::property("Zs")?;
        set.add(0x09, 0x0d);
        set.add(0x2028, 0x2029);
        set.add(0xfeff, 0xfeff);
        return Some(set);
    }
    let (negated, rest) = match pattern.strip_prefix("[\\p{") {
        Some(rest) => (false, rest),
        None => (true, pattern.strip_prefix("[\\P{")?),
    };
    let mut set = unicode_set::property(rest.strip_suffix("}]")?)?;
    if negated {
        set.complement();
    }
    Some(set)
}

impl UnicodeSets for Sets {
    fn resolve(&mut self, pattern: &str) -> gufo_json_schema::Result<Option<Chars>> {
        Ok(resolve(pattern).map(|set| {
            let mut chars = Chars::new();
            for &(first, last) in set.ranges() {
                chars.add(first, last);
            }
            chars
        }))
    }
}

/// Whether the sorted, disjoint `ranges` hold a code point of
/// `first..=last` (`ContainsSome`).
fn contains_some(ranges: &[(u32, u32)], first: u32, last: u32) -> bool {
    // The first range whose end reaches `first`.
    let index = ranges.partition_point(|&(_, end)| end < first);
    ranges.get(index).is_some_and(|&(start, _)| start <= last)
}

fn gcd(mut a: Id, mut b: Id) -> Id {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The compiled DFA (`JsonSchemaRegex`): gufo-json-schema's tables. The
/// alphabet partitions Unicode by membership in every character class of
/// the patterns.
#[derive(Debug)]
pub(crate) struct JsonSchemaRegex {
    dfa: Dfa,
    /// Every accepting walk has length `distance[start]` plus the sum of its
    /// edge slacks (`1 + distance[next] - distance[current]`): the GCD of
    /// these slacks over all live edges.
    period: Id,
    /// The largest of the cheapest slacks that keep a path going at each
    /// nonterminal; [`DEAD`] when some nonterminal can only step into
    /// terminal states.
    max_continuation_slack: Id,
}

impl JsonSchemaRegex {
    /// The intersection of `patterns`, admitting at most `maximum` code
    /// points.
    pub(crate) fn compile(patterns: &[&[u8]], maximum: Id) -> Result<Arc<Self>, SchemaError> {
        let dfa = gufo_json_schema::compile_regex(patterns, maximum, &mut Sets)?;
        let mut regex = Self { dfa, period: 0, max_continuation_slack: 0 };
        regex.summarize_lengths();
        Ok(Arc::new(regex))
    }

    fn next(&self, state: Id, class: usize) -> Id {
        self.dfa.next[state as usize * self.dfa.alphabet.len() + class]
    }

    fn distance(&self, state: Id) -> Id {
        self.dfa.distance[state as usize]
    }

    /// The successors of `state`, dead ones included.
    fn successors(&self, state: Id) -> &[Id] {
        let offsets = &self.dfa.successor_offsets;
        &self.dfa.successors[offsets[state as usize] as usize..offsets[state as usize + 1] as usize]
    }

    /// Whether a successor of `state` accepts within `remaining` code
    /// points (`HasAcceptingSuccessorWithin`).
    fn has_accepting_successor_within(&self, state: Id, remaining: Id) -> bool {
        self.successors(state).iter().any(|&next| self.distance(next) <= remaining)
    }

    /// [`JsonSchemaRegex::period`] and
    /// [`JsonSchemaRegex::max_continuation_slack`] (`SummarizeLengths`).
    fn summarize_lengths(&mut self) {
        let states = self.dfa.states();
        if self.dfa.successor_offsets[states] == 0 {
            return;
        }
        let continues: Vec<bool> = (0..states as Id)
            .map(|state| match self.distance(state) {
                0 => self.has_accepting_successor_within(state, DEAD - 1),
                distance => distance != DEAD,
            })
            .collect();
        let (mut period, mut max_continuation_slack) = (0, 0);
        for state in 0..states as Id {
            if !continues[state as usize] {
                continue;
            }
            let mut least_slack = DEAD;
            for &next in self.successors(state) {
                if self.distance(next) == DEAD {
                    continue;
                }
                let slack = 1 + self.distance(next) - self.distance(state);
                if slack != 0 && period != 1 {
                    period = gcd(period, slack);
                }
                if continues[next as usize] {
                    least_slack = least_slack.min(slack);
                }
            }
            max_continuation_slack = max_continuation_slack.max(least_slack);
        }
        self.period = period;
        self.max_continuation_slack = max_continuation_slack;
    }

    pub(crate) fn start(&self) -> Id {
        0
    }

    pub(crate) fn accepting(&self, state: Id) -> bool {
        state != DEAD && self.dfa.accepting[state as usize] != 0
    }

    pub(crate) fn maximum_suffix(&self) -> Id {
        self.dfa.maximum_suffix
    }

    pub(crate) fn advance(&self, state: Id, code_point: u32) -> Id {
        if state == DEAD || code_point > 0x10ffff {
            return DEAD;
        }
        // The lookup starts at 0 and ends at 0x110000.
        let index = self.dfa.lookup_starts.partition_point(|&start| start <= code_point) - 1;
        match self.dfa.lookup_classes[index] {
            DEAD => DEAD,
            class => self.next(state, class as usize),
        }
    }

    /// Whether some accepted value continues `state` with between `minimum`
    /// and `maximum` more code points.
    pub(crate) fn can_finish(&self, state: Id, minimum: Id, maximum: Id) -> bool {
        if state == DEAD || minimum > maximum {
            return false;
        }
        let distance = self.distance(state);
        if distance == DEAD || distance > maximum {
            return false;
        }
        if distance >= minimum {
            return true;
        }
        self.can_finish_beyond_shortest(state, distance, minimum, maximum)
    }

    /// [`JsonSchemaRegex::can_finish`] when the shortest suffix, of
    /// `distance` code points, is shorter than `minimum`
    /// (`CanFinishBeyondShortest`).
    fn can_finish_beyond_shortest(
        &self,
        state: Id,
        distance: Id,
        minimum: Id,
        maximum: Id,
    ) -> bool {
        if minimum == 1 {
            return self.has_accepting_successor_within(state, maximum - 1);
        }
        let stride = self.period;
        if stride == 0 || (distance == 0 && !self.has_accepting_successor_within(state, DEAD - 1)) {
            return false;
        }
        let window = maximum - minimum;
        if self.max_continuation_slack != DEAD && window >= self.dfa.maximum_suffix {
            // Follow any continuing path for minimum steps, then finish.
            return true;
        }
        // Align the interval to the only possible residue without rounding
        // past u32::MAX. A shortest walk witnesses the first length in the
        // progression.
        if stride > 1 && window < stride - 1 {
            let remainder = (minimum - distance) % stride;
            if remainder != 0 && stride - remainder > window {
                return false;
            }
        }
        // When each nonterminal has a continuing edge of slack 0 or one
        // period, every later length in its progression is attainable: take
        // that edge and apply the same argument to the shorter remaining
        // length.
        if self.max_continuation_slack <= stride {
            return true;
        }
        // The caller already ruled out the shortest suffix.
        if self.dfa.longer[state as usize] == 0 {
            return false;
        }
        let distances = &self.dfa.distance;
        let mut active: Vec<Id> = vec![state];
        let mut anchor = active.clone();
        let mut reachable = vec![0u64; self.dfa.states().div_ceil(64)];
        let (mut steps, mut block, mut cycle_length) = (0u32, 1u32, 0u32);
        let mut cycle = false;
        while steps < minimum {
            for &current in &active {
                for &successor in self.successors(current) {
                    if distances[successor as usize] != DEAD {
                        reachable[successor as usize / 64] |= 1 << (successor % 64);
                    }
                }
            }
            active.clear();
            for (word, bits) in reachable.iter_mut().enumerate() {
                let mut set = std::mem::take(bits);
                while set != 0 {
                    active.push(word as Id * 64 + set.trailing_zeros());
                    set &= set - 1;
                }
            }
            if active.is_empty() {
                return false;
            }
            steps += 1;
            if !cycle {
                cycle_length += 1;
                if active == anchor {
                    // Brent cycle detection bounds scratch memory even for
                    // very large minLength. Whole periods preserve the set of
                    // possible DFA states.
                    steps += ((minimum - steps) / cycle_length) * cycle_length;
                    cycle = true;
                } else if cycle_length == block {
                    anchor.clone_from(&active);
                    block = block.wrapping_mul(2);
                    cycle_length = 0;
                }
            }
        }
        active.iter().any(|&current| distances[current as usize] <= maximum - minimum)
    }

    /// Whether a code point of `first..=last` continues `state` towards an
    /// accepted value within the bounds.
    pub(crate) fn can_advance(
        &self,
        state: Id,
        first: u32,
        last: u32,
        minimum: Id,
        maximum: Id,
    ) -> bool {
        if state == DEAD || first > last {
            return false;
        }
        // Without a minimum, the shortest suffix decides the bound exactly.
        self.dfa.alphabet.iter().enumerate().any(|(class, chars)| {
            let next = self.next(state, class);
            next != DEAD
                && contains_some(chars.ranges(), first, last)
                && if minimum == 0 {
                    self.distance(next) <= maximum
                } else {
                    self.can_finish(next, minimum, maximum)
                }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regex(pattern: &str) -> Arc<JsonSchemaRegex> {
        JsonSchemaRegex::compile(&[pattern.as_bytes()], u32::MAX).unwrap()
    }

    fn matches(regex: &JsonSchemaRegex, text: &str) -> bool {
        let state = text.chars().fold(regex.start(), |state, c| regex.advance(state, u32::from(c)));
        regex.accepting(state)
    }

    #[test]
    fn properties_and_whitespace_resolve() {
        let letters = regex("^\\p{L}+\\s\\P{L}$");
        assert!(matches(&letters, "éa\u{2028}1"));
        assert!(!matches(&letters, "a b"));
        assert!(matches(&regex("^\\p{Lu}$"), "Ä"));
        assert_eq!(
            JsonSchemaRegex::compile(&[b"\\p{NoSuchProperty}".as_slice()], u32::MAX).unwrap_err(),
            SchemaError::Invalid("JSON Schema: invalid regex Unicode property".into())
        );
    }

    /// `can_finish` and `can_advance` from the start state and after "a",
    /// including lengths far beyond the states (the cycle skip): the
    /// `Lengths` cases of Gufo's `json_schema_test.cpp`.
    #[test]
    fn lengths() {
        const ANY: u32 = u32::MAX;
        const ALL: u32 = 0x10ffff;
        type Finish = (u32, u32, bool);
        type Step = (u32, u32, u32, u32, bool);
        /// A pattern, `can_finish` from the start and after "a", and
        /// `can_advance` from the start.
        type Case<'a> = (&'a str, &'a [Finish], &'a [Finish], &'a [Step]);
        let a = u32::from('a');
        let (b, c, d, x) = (u32::from('b'), u32::from('c'), u32::from('d'), u32::from('x'));
        let (zero, two, three) = (u32::from('0'), u32::from('2'), u32::from('3'));
        let (five, six, eight, nine) =
            (u32::from('5'), u32::from('6'), u32::from('8'), u32::from('9'));
        let cases: [Case<'_>; 10] = [
            (
                "^(?:abc)*$",
                &[
                    (0, 0, true),
                    (2, 2, false),
                    (1, 40, true),
                    (1_000_003, ANY, true),
                    (1_000_003, 1_000_003, false),
                    (4_294_967_290, ANY, true),
                    (ANY, ANY, true),
                    (999_999_937, 999_999_942, true),
                    (999_999_937, 999_999_938, false),
                ],
                &[(0, 0, false), (2, 2, true), (1_000_001, ANY, true)],
                &[
                    (0, ALL, 1, 1, false),
                    (0, ALL, 2, 2, true),
                    (a, a, 2, 2, true),
                    (b, c, 2, 2, false),
                    (0, ALL, 1_000_003, ANY, true),
                    (0, ALL, 1_000_002, 1_000_002, false),
                    (5, 4, 2, 2, false),
                ],
            ),
            (
                "^(?:ab|ba)*$",
                &[
                    (2, 2, true),
                    (1_000_003, 1_000_003, false),
                    (4_294_967_290, ANY, true),
                    (ANY, ANY, false),
                    (999_999_937, 999_999_938, true),
                ],
                &[(0, 0, false), (2, 2, false), (1_000_001, ANY, true)],
                &[(b, c, 1, 1, true), (0, ALL, 2, 2, false), (0, ALL, 1_000_002, 1_000_002, false)],
            ),
            (
                "^(?:abc)*d$",
                &[
                    (63, 63, false),
                    (64, 64, true),
                    (65, 65, false),
                    (65, 67, true),
                    (1_000_000, 1_000_000, true),
                ],
                &[(63, 63, true), (64, 64, false), (65, 66, true)],
                &[(a, d, 63, 63, true), (d, d, 64, 64, false)],
            ),
            // Sharing a residue does not make every intervening length
            // reachable.
            (
                "^(?:a|b{5}|c{13})$",
                &[(5, 5, true), (9, 9, false), (9, 13, true), (14, ANY, false)],
                &[(0, 0, true), (1, ANY, false)],
                &[],
            ),
            (
                "^(?:aa|bbb)*$",
                &[(1, 1, false), (2, 2, true), (5, 5, true), (ANY, ANY, true)],
                &[(0, 0, false), (1, 1, true)],
                &[],
            ),
            // One arm can loop forever while the other ends after a long
            // chain.
            (
                "^(?:a*|x(?:ab){65})$",
                &[(ANY, ANY, true)],
                &[(1000, 1000, true)],
                &[(x, x, 129, 129, false), (x, x, 130, 130, true), (x, x, 131, ANY, false)],
            ),
            (
                "^[a-c]{2,5}$",
                &[(0, 0, false), (0, 3, true), (7, 1000, false), (1_000_003, ANY, false)],
                &[(0, 0, false), (2, 2, true), (1_000_001, ANY, false)],
                &[
                    (0, ALL, 0, 0, false),
                    (0, ALL, 3, 3, true),
                    (zero, nine, 1, 1, false),
                    (0, ALL, 1_000_003, ANY, false),
                ],
            ),
            // A class can have disjoint ranges. Exactly four more code points
            // are needed after any matching first digit.
            (
                "^[0-246-8]{5}$",
                &[],
                &[],
                &[
                    (zero, zero, 0, 3, false),
                    (two, three, 0, 4, true),
                    (three, three, 0, 4, false),
                    (five, six, 4, 4, true),
                    (eight, nine, 5, ANY, false),
                    (nine, ALL, 0, ANY, false),
                ],
            ),
            (
                "^(?:a|bc)+$",
                &[(0, 0, false), (1_000_003, 1_000_003, true)],
                &[(0, 0, true)],
                &[(b, c, 0, 0, false), (b, c, 1, 1, true)],
            ),
            ("^[^]*$", &[], &[], &[]),
        ];
        for (pattern, start, after_a, steps) in cases {
            let regex = regex(pattern);
            let after = regex.advance(regex.start(), a);
            for (state, checks, label) in [(regex.start(), start, ""), (after, after_a, " after a")]
            {
                for &(low, high, expected) in checks {
                    assert_eq!(
                        regex.can_finish(state, low, high),
                        expected,
                        "{pattern}{label}: can_finish({low}, {high})"
                    );
                }
            }
            for &(first, last, low, high, expected) in steps {
                assert_eq!(
                    regex.can_advance(regex.start(), first, last, low, high),
                    expected,
                    "{pattern}: can_advance({first}-{last}, {low}, {high})"
                );
            }
        }
        // Surrogates and code points past U+10FFFF are dead.
        let any = regex("^[^]*$");
        for code_point in [0xd800, 0xdfff, 0x11_0000] {
            assert_eq!(any.advance(0, code_point), DEAD);
        }
        assert_ne!(any.advance(0, 0x10ffff), DEAD);
    }

    #[test]
    fn bounds_and_ranges() {
        let digits = regex("^[0-9]{2,3}$");
        assert!(digits.can_finish(digits.start(), 2, 3));
        assert!(!digits.can_finish(digits.start(), 4, 9));
        assert!(digits.can_advance(digits.start(), u32::from('5'), u32::from('z'), 1, 2));
        assert!(!digits.can_advance(digits.start(), u32::from('a'), u32::from('z'), 1, 2));
        assert_eq!(digits.advance(digits.start(), 0xd800), DEAD);
    }
}
