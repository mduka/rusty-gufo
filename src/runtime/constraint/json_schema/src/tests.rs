//! The interface. The C++ differential test compares the compiler with the
//! frozen C++ one; these cover the interface and a few languages (Gufo's C
//! ABI tests, on the safe interface).

use super::*;

/// ICU stand-in: `\s`'s set, `\p{L}` as ASCII letters, `\p{Fail}` as a
/// resolver failure, `\p{Flags}` as a set of one string; every other
/// pattern is rejected.
struct Sets;

impl UnicodeSets for Sets {
    fn resolve(&mut self, pattern: &str) -> Result<Option<Chars>> {
        let ranges: &[(u32, u32)] = match pattern {
            "[\\p{Zs}\\u0009-\\u000d\\u2028\\u2029\\ufeff]" => {
                &[(0x09, 0x0d), (0x20, 0x20), (0xa0, 0xa0), (0x2028, 0x2029), (0xfeff, 0xfeff)]
            }
            "[\\p{L}]" => &[(0x41, 0x5a), (0x61, 0x7a)],
            "[\\p{Fail}]" => return Err(Failure::Stopped),
            "[\\p{Flags}]" => {
                let mut chars = Chars::new();
                chars.add_string(&[0x1f1e6, 0x1f1e8]);
                return Ok(Some(chars));
            }
            _ => return Ok(None),
        };
        let mut chars = Chars::new();
        for &(first, last) in ranges {
            chars.add(first, last);
        }
        Ok(Some(chars))
    }
}

struct Compiled {
    dfa: Dfa,
}

impl Compiled {
    fn advance(&self, state: u32, cp: u32) -> u32 {
        let dfa = &self.dfa;
        if state == DEAD || cp > 0x10ffff {
            return DEAD;
        }
        let class = dfa.lookup_classes[dfa.lookup_starts.partition_point(|&s| s <= cp) - 1];
        if class == DEAD {
            return DEAD;
        }
        dfa.next[state as usize * dfa.alphabet.len() + class as usize]
    }

    fn matches(&self, text: &str) -> bool {
        let mut state = 0;
        for c in text.chars() {
            state = self.advance(state, u32::from(c));
        }
        state != DEAD && self.dfa.accepting[state as usize] != 0
    }
}

fn compile(patterns: &[&str], maximum: u32) -> Result<Compiled> {
    let patterns: Vec<&[u8]> = patterns.iter().map(|p| p.as_bytes()).collect();
    compile_regex(&patterns, maximum, &mut Sets).map(|dfa| Compiled { dfa })
}

fn rejected(pattern: &str) -> String {
    match compile(&[pattern], u32::MAX) {
        Err(Failure::Rejected(reason)) => reason,
        other => panic!("{pattern:?} gave {:?}", other.map(|_| ())),
    }
}

#[test]
fn languages() {
    let digits = compile(&["^[0-9]{2,3}$"], u32::MAX).unwrap();
    assert!(digits.matches("12") && digits.matches("123"));
    assert!(!digits.matches("1") && !digits.matches("1234") && !digits.matches("1a"));
    // Unanchored patterns match anywhere; the intersection must hold.
    let both = compile(&["a", "b"], u32::MAX).unwrap();
    assert!(both.matches("xaxbx") && !both.matches("aaa"));
    let words = compile(&["^\\p{L}+\\s\\w$"], u32::MAX).unwrap();
    assert!(words.matches("ab\u{a0}_") && !words.matches("a1 _"));
    let lookahead = compile(&["^(?=.*1)(?!.*2)[0-9]+$"], u32::MAX).unwrap();
    assert!(lookahead.matches("31") && !lookahead.matches("312") && !lookahead.matches("3"));
    let boundary = compile(&["^a\\b"], u32::MAX).unwrap();
    assert!(boundary.matches("a b") && !boundary.matches("ab"));
    let astral = compile(&["^\\u{1F600}\\ud83d\\ude00$"], u32::MAX).unwrap();
    assert!(astral.matches("\u{1f600}\u{1f600}"));
    // The bound caps repetitions; the lexeme counts the rest.
    let bounded = compile(&["^a{0,5}$"], 3).unwrap();
    assert!(bounded.matches("aaa") && !bounded.matches("aaaa"));
    let suffix = compile(&["^a{3}$"], 3).unwrap();
    assert_eq!(suffix.dfa.maximum_suffix, 3);
    // States first reached at the bound have no transitions.
    let cut = compile(&["^(?:ab|ba)*$"], 1).unwrap();
    assert!(!cut.matches("ab"));
    // A set of strings matches no codepoint but is not empty: the class
    // stays distinct from `[^]`, as in ICU.
    let flags = compile(&["^[^\\p{Flags}]$"], u32::MAX).unwrap();
    assert!(flags.matches("a") && !flags.matches(""));
    let strings = compile(&["^\\p{Flags}?$"], u32::MAX).unwrap();
    assert!(strings.matches("") && !strings.matches("\u{1f1e6}"));
    assert_eq!(rejected("[\\p{Flags}-z]"), "invalid regex character range");
    let any = compile(&[], u32::MAX).unwrap();
    assert!(any.matches("") && any.matches("\u{10ffff}"));
    // The start state alone matches `^`.
    assert_eq!(any.dfa.states(), 2);
}

#[test]
fn longer_suffix_flags_match_exact_lengths() {
    for pattern in ["^$", "^(?:abc|xyz)$", "^(?:x|a(?:b|cde))$", "^(?:a|bb)*c$", "^a{5}$"] {
        for maximum in [2, u32::MAX] {
            let regex = compile(&[pattern], maximum).unwrap();
            let t = &regex.dfa;
            let states = t.states();
            let classes = t.alphabet.len();
            let mut accepts = t.accepting.clone();
            let mut first = vec![None; states];
            let mut longer = vec![0; states];
            // A witness can reach one detour edge on a simple path and
            // finish along a shortest path, in fewer than 3 * states steps.
            for length in 0..=3 * states {
                for (state, &accept) in accepts.iter().enumerate() {
                    if accept != 0 && *first[state].get_or_insert(length) < length {
                        longer[state] = 1;
                    }
                }
                accepts = t
                    .next
                    .chunks_exact(classes)
                    .map(|row| {
                        u8::from(row.iter().any(|&s| s != regex::DEAD && accepts[s as usize] != 0))
                    })
                    .collect();
            }
            assert_eq!(longer, t.longer, "{pattern} at {maximum}");
        }
    }
}

#[test]
fn rejections() {
    assert_eq!(rejected("(a"), "truncated regex");
    assert_eq!(rejected("a)"), "unbalanced regex parentheses");
    assert_eq!(rejected("*"), "regex repetition has no preceding atom");
    assert_eq!(rejected("a{2,1}"), "invalid regex repetition");
    assert_eq!(rejected("a{4294967295}"), "regex repetition is too large");
    assert_eq!(rejected("\\1"), "unsupported regex escape or backreference");
    assert_eq!(rejected("(?<=a)"), "unsupported regex group, lookbehind or inline flag");
    assert_eq!(rejected("\\p{Nope}"), "invalid regex Unicode property");
    assert_eq!(rejected("\\pL"), "Unicode property escape requires braces");
    assert_eq!(rejected("[b-a]"), "invalid regex character range");
    assert_eq!(rejected("\\ud800"), "truncated regex");
    assert_eq!(rejected("\\ud800x"), "unpaired surrogate in regex");
    assert_eq!(rejected("\\ud800\\u0041"), "unpaired surrogate in regex");
    assert_eq!(rejected("\\u{110000}"), "invalid regex Unicode code point");
    assert_eq!(rejected("\\u{}"), "empty regex Unicode code point");
    assert_eq!(rejected("\\01"), "legacy octal regex escapes are unsupported");
    assert_eq!(rejected("\\c1"), "regex control escape requires an ASCII letter");
    assert_eq!(rejected("\\xg0"), "invalid regex Unicode escape");
    assert_eq!(
        rejected("(^)*"),
        "regex assertions in unbounded or large repetitions are unsupported"
    );
    assert_eq!(rejected(&"(".repeat(40)), "regex nesting exceeds 32 levels");
    assert_eq!(rejected(&"a".repeat(16385)), "regex exceeds 16384 bytes");
    assert_eq!(rejected("^[ab]*a[ab]{12}$"), "compiled regex exceeds the state budget");
    assert!(matches!(compile(&["\\p{Fail}"], u32::MAX), Err(Failure::Stopped)));
}

#[test]
fn string_and_format() {
    let keywords = [
        Value::Number { value: 1.0, text: b"1" },
        Value::Absent,
        Value::String(b"x"),
        Value::String(b"hostname"),
    ];
    let plan = string_plan(&keywords).unwrap();
    assert_eq!((plan.minimum, plan.maximum), (1, 253));
    // The pattern is borrowed from its keyword, the format's built.
    let patterns: Vec<&[u8]> = plan.patterns.iter().flatten().map(|p| p.as_ref()).collect();
    assert_eq!(patterns.len(), 2);
    assert_eq!(patterns[0], b"x");
    assert!(matches!(plan.patterns[0], Some(std::borrow::Cow::Borrowed(_))));
    assert_eq!(format(b"nope"), Err(Failure::Rejected("unsupported string format".into())));
    // Every format compiles.
    for name in
        ["date", "time", "date-time", "uuid", "ipv4", "ipv6", "hostname", "email", "duration"]
    {
        let (pattern, cap) = format(name.as_bytes()).unwrap();
        let compiled = compile(&[&pattern], cap).unwrap();
        let sample = match name {
            "date" => "2024-02-29",
            "time" => "23:59:60.5Z",
            "date-time" => "2023-12-31T00:00:00+01:00",
            "uuid" => "123e4567-e89b-12d3-a456-426614174000",
            "ipv4" => "192.168.0.255",
            "ipv6" => "::ffff:10.0.0.1",
            "hostname" => "example.com.",
            "email" => "a@b",
            _ => "P1Y2MT3.5S",
        };
        assert!(compiled.matches(sample), "{name}");
    }
    assert!(!compile(&[&format(b"date").unwrap().0], u32::MAX).unwrap().matches("2023-02-29"));
}

#[test]
fn number_lexeme() {
    let mut keywords = [Value::Absent; 5];
    keywords[0] = Value::Number { value: 0.5, text: b"0.5" };
    let number = Number::new(&keywords, true, 16).unwrap();
    let check = |text: &[u8]| {
        let found = number.check(text);
        (found.prefix, found.complete)
    };
    assert_eq!(check(b"0"), (false, false));
    assert_eq!(check(b"1"), (true, true));
    assert_eq!(check(b"-"), (false, false));
    assert_eq!(number.accept(b"2"), Ok(true));

    let two = Value::Number { value: 0.2, text: b"0.2" };
    let three = Value::Number { value: 0.03, text: b"0.03" };
    assert_eq!(intersect_multiple_of(&two, &three).unwrap(), b"6e-1");
    assert_eq!(number_equal(b"0.6", b"6e-1"), Ok(true));
}

#[test]
fn a_set_without_a_resolver_stops() {
    struct NoSets;
    impl UnicodeSets for NoSets {
        fn resolve(&mut self, _: &str) -> Result<Option<Chars>> {
            Err(Failure::Stopped)
        }
    }
    assert_eq!(compile_regex(&[b"\\s"], 0, &mut NoSets).map(|_| ()), Err(Failure::Stopped));
}
