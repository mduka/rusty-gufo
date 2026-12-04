//! The body generators shared by the request decoder comparisons
//! (`embedding_request`, `speech_request`), as Gufo 0.39.0's
//! tests/serving/api/*_request_test.cpp each spell them: the C++ tests'
//! random engine, a grid dimension's pick, and the tree mutations and byte
//! edits of a body.

#![allow(clippy::unwrap_used)]

use gufo_json::{Limits, Numbers, Object, Value, parse_value};

/// `std::mt19937_64`, so a seed draws the bodies the C++ tests draw.
pub struct Random {
    state: [u64; 312],
    index: usize,
}

impl Random {
    pub fn new(seed: u64) -> Self {
        let mut state = [0u64; 312];
        state[0] = seed;
        for i in 1..312 {
            let previous = state[i - 1];
            state[i] = 6_364_136_223_846_793_005u64
                .wrapping_mul(previous ^ (previous >> 62))
                .wrapping_add(i as u64);
        }
        Self { state, index: 312 }
    }

    pub fn next(&mut self) -> u64 {
        if self.index == 312 {
            for i in 0..312 {
                let bits = (self.state[i] & 0xFFFF_FFFF_8000_0000)
                    | (self.state[(i + 1) % 312] & 0x7FFF_FFFF);
                let mut twisted = bits >> 1;
                if bits & 1 != 0 {
                    twisted ^= 0xB502_6F5A_A966_19E9;
                }
                self.state[i] = self.state[(i + 156) % 312] ^ twisted;
            }
            self.index = 0;
        }
        let mut x = self.state[self.index];
        self.index += 1;
        x ^= (x >> 29) & 0x5555_5555_5555_5555;
        x ^= (x << 17) & 0x71D6_7FFF_EDA6_0000;
        x ^= (x << 37) & 0xFFF7_EEE0_0000_0000;
        x ^ (x >> 43)
    }

    /// `random() % n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub fn printable(text: &[u8], limit: usize) -> String {
    let mut out = String::new();
    for &c in text.iter().take(limit) {
        if !(0x20..0x7F).contains(&c) {
            out.push_str(&format!("\\x{c:02x}"));
        } else {
            out.push(char::from(c));
        }
    }
    if text.len() > limit {
        out.push_str("...");
    }
    out
}

pub fn put(out: &mut String, name: &str, value: &str) {
    out.push_str(&format!("{name}={}:{value};", value.len()));
}

/// One member's spellings, valid ones first.
pub struct Dimension {
    pub valid: &'static [&'static str],
    pub invalid: &'static [&'static str],
}

/// A JSON object of the nonempty members.
pub fn join(members: &[String]) -> String {
    let members: Vec<&str> =
        members.iter().map(String::as_str).filter(|member| !member.is_empty()).collect();
    format!("{{{}}}", members.join(","))
}

impl Random {
    /// A spelling of `dimension`: any of them a third of the time unless
    /// `valid_only`.
    pub fn pick(&mut self, valid_only: bool, dimension: &Dimension) -> String {
        let any = !valid_only && !dimension.invalid.is_empty() && self.below(3) == 0;
        let choices = if any { dimension.invalid } else { dimension.valid };
        choices[self.below(choices.len())].to_owned()
    }

    // ------------------------------------------------------------------------
    // Mutations of a body: a value at a random path changes type, an object
    // loses, renames or repeats a member, a number changes spelling, or a
    // string or key gains a NUL or non-ASCII byte.

    /// A NUL, é, a zero-width space, a space or a framing character, at a
    /// byte offset moved back to a character boundary: a Rust string cannot
    /// split a character, as C++ bytes can (the byte edits below can).
    pub fn spice(&mut self, mut text: String) -> String {
        const INSERTS: [&str; 5] = ["\0", "\u{e9}", "\u{200b}", " ", "<"];
        let insert = INSERTS[self.below(5)];
        let mut at = if text.is_empty() { 0 } else { self.below(text.len() + 1) };
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        text.insert_str(at, insert);
        text
    }

    pub fn mutate(&mut self, value: &Value, target: &mut usize) -> Value {
        const NUMBERS: [&str; 8] =
            ["1.0", "1e2", "-0", "9007199254740993", "4294967296", "-1", "0.5", "2147483648"];
        const VALUES: [&str; 8] = ["null", "true", "false", "1", "\"s\"", "[]", "{}", "\"\""];
        let hit = *target == 0;
        *target = target.wrapping_sub(1);
        if hit {
            match self.below(4) {
                0 => return parse(VALUES[self.below(VALUES.len())]),
                1 => {
                    if let Value::Object(object) = value
                        && !object.is_empty()
                    {
                        let mut out = Object::new();
                        let pick = self.below(object.len());
                        // Drop, rename or repeat the member at `pick`.
                        let edit = self.below(3);
                        for (index, (key, member)) in object.members().iter().enumerate() {
                            let picked = index == pick;
                            if picked && edit == 0 {
                                continue;
                            }
                            let key = if picked && edit == 1 {
                                self.spice(key.clone())
                            } else {
                                key.clone()
                            };
                            out.push(key, member.clone()).unwrap();
                            if picked && edit == 2 {
                                out.push(object.members()[index].0.clone(), member.clone())
                                    .unwrap();
                            }
                        }
                        return Value::Object(out);
                    }
                }
                2 => {
                    if matches!(value, Value::Number(_) | Value::Bool(_) | Value::Null) {
                        return parse(NUMBERS[self.below(NUMBERS.len())]);
                    }
                }
                _ => {
                    if let Value::String(text) = value {
                        return Value::String(self.spice(text.clone()));
                    }
                }
            }
            return parse(VALUES[self.below(VALUES.len())]);
        }
        match value {
            Value::Array(items) => {
                Value::Array(items.iter().map(|item| self.mutate(item, target)).collect())
            }
            Value::Object(object) => {
                let mut out = Object::new();
                for (key, member) in object.members() {
                    let member = self.mutate(member, target);
                    out.push(key.clone(), member).unwrap();
                }
                Value::Object(out)
            }
            _ => value.clone(),
        }
    }

    pub fn edit_bytes(&mut self, mut text: Vec<u8>) -> Vec<u8> {
        const BYTES: [u8; 12] =
            [b'"', b'{', b'}', b',', b'\\', b':', 0, 0xC3, 0xFF, b'1', b']', b'n'];
        let at = self.below(text.len() + 1);
        match self.below(3) {
            0 => text.truncate(at),
            1 => {
                if at < text.len() {
                    text.remove(at);
                }
            }
            _ => text.insert(at, BYTES[self.below(BYTES.len())]),
        }
        text
    }

    pub fn mutate_text(&mut self, text: &str) -> Vec<u8> {
        let Ok(value) = parse_value(text.as_bytes(), Limits::NONE) else {
            return self.edit_bytes(text.as_bytes().to_vec()); // A body that repeats a member.
        };
        let mut target = self.below(count(&value));
        let mutated = self.mutate(&value, &mut target);
        gufo_json::dump(&mutated, Numbers::AsParsed).unwrap().into_bytes()
    }
}

pub fn parse(text: &str) -> Value {
    parse_value(text.as_bytes(), Limits::NONE).unwrap()
}

pub fn count(value: &Value) -> usize {
    1 + match value {
        Value::Array(items) => items.iter().map(count).sum(),
        Value::Object(object) => object.members().iter().map(|(_, member)| count(member)).sum(),
        _ => 0,
    }
}

/// The generator is the standard's: its 10000th draw from the default seed.
#[test]
fn random_is_mt19937_64() {
    let mut random = Random::new(5489);
    let mut last = 0;
    for _ in 0..10_000 {
        last = random.next();
    }
    assert_eq!(last, 9_981_545_732_273_789_042);
}
