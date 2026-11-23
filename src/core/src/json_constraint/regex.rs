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

/// The compiled DFA (`JsonSchemaRegex`): gufo-json-schema's tables. The
/// alphabet partitions Unicode by membership in every character class of
/// the patterns.
#[derive(Debug)]
pub(crate) struct JsonSchemaRegex {
    dfa: Dfa,
}

impl JsonSchemaRegex {
    /// The intersection of `patterns`, admitting at most `maximum` code
    /// points.
    pub(crate) fn compile(patterns: &[Vec<u8>], maximum: Id) -> Result<Arc<Self>, SchemaError> {
        let patterns: Vec<&[u8]> = patterns.iter().map(Vec::as_slice).collect();
        let dfa = gufo_json_schema::compile_regex(&patterns, maximum, &mut Sets)?;
        Ok(Arc::new(Self { dfa }))
    }

    fn next(&self, state: Id, class: usize) -> Id {
        self.dfa.next[state as usize * self.dfa.alphabet.len() + class]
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
        let index = self
            .dfa
            .lookup_starts
            .partition_point(|&start| start <= code_point)
            - 1;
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
        let distances = &self.dfa.distance;
        let distance = distances[state as usize];
        if distance == DEAD || distance > maximum {
            return false;
        }
        if distance >= minimum {
            return true;
        }
        let offsets = &self.dfa.successor_offsets;
        let successors = &self.dfa.successors;
        let mut active: Vec<Id> = vec![state];
        let mut anchor = active.clone();
        let mut reachable = vec![false; self.dfa.states()];
        let (mut steps, mut block, mut period) = (0u32, 1u32, 0u32);
        let mut cycle = false;
        while steps < minimum {
            reachable.fill(false);
            for &current in &active {
                let range =
                    offsets[current as usize] as usize..offsets[current as usize + 1] as usize;
                for &successor in &successors[range] {
                    if distances[successor as usize] != DEAD {
                        reachable[successor as usize] = true;
                    }
                }
            }
            active.clear();
            active.extend(
                reachable
                    .iter()
                    .enumerate()
                    .filter(|&(_, &r)| r)
                    .map(|(n, _)| n as Id),
            );
            if active.is_empty() {
                return false;
            }
            steps += 1;
            if !cycle {
                period += 1;
                if active == anchor {
                    // Brent cycle detection bounds scratch memory even for
                    // very large minLength. Whole periods preserve the set of
                    // possible DFA states.
                    steps += ((minimum - steps) / period) * period;
                    cycle = true;
                } else if period == block {
                    anchor.clone_from(&active);
                    block = block.wrapping_mul(2);
                    period = 0;
                }
            }
        }
        active
            .iter()
            .any(|&current| distances[current as usize] <= maximum - minimum)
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
        self.dfa.alphabet.iter().enumerate().any(|(class, chars)| {
            let next = self.next(state, class);
            next != DEAD
                && contains_some(chars.ranges(), first, last)
                && self.can_finish(next, minimum, maximum)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regex(pattern: &str) -> Arc<JsonSchemaRegex> {
        JsonSchemaRegex::compile(&[pattern.as_bytes().to_vec()], u32::MAX).unwrap()
    }

    fn matches(regex: &JsonSchemaRegex, text: &str) -> bool {
        let state = text
            .chars()
            .fold(regex.start(), |state, c| regex.advance(state, u32::from(c)));
        regex.accepting(state)
    }

    #[test]
    fn properties_and_whitespace_resolve() {
        let letters = regex("^\\p{L}+\\s\\P{L}$");
        assert!(matches(&letters, "éa\u{2028}1"));
        assert!(!matches(&letters, "a b"));
        assert!(matches(&regex("^\\p{Lu}$"), "Ä"));
        assert_eq!(
            JsonSchemaRegex::compile(&[b"\\p{NoSuchProperty}".to_vec()], u32::MAX).unwrap_err(),
            SchemaError::Invalid("JSON Schema: invalid regex Unicode property".into())
        );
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
