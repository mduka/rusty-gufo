//! The JSON Schema compiler of constrained decoding: Gufo 0.39.0's
//! `src/runtime/constraint/json_schema`, whose modules are taken verbatim,
//! without its C ABI (its ABI tests are ported to this interface). String `pattern`s
//! (ECMA-262 without backreferences, lookbehind or flags) compile to the
//! tables of an immutable Unicode DFA for their intersection; the string
//! keywords and formats become length bounds and patterns; numbers are
//! checked exactly against their bounds and `multipleOf`, as decimals.
//!
//! The caller steps over the tables ([`Dfa`]) and resolves Unicode
//! properties for the patterns ([`UnicodeSets`]). Keyword values arrive as
//! [`Value`]s, a finite number with its canonical spelling. A [`Failure`]
//! carries the reason without the `JSON Schema: ` prefix.

#![forbid(unsafe_code)]

mod chars;
mod decimal;
mod error;
mod number;
mod regex;
mod string;
mod value;

pub use chars::Chars;
pub use error::{Failure, Result};
pub use number::{
    KEYWORDS as NUMBER_KEYWORDS, Match, Number, equal as number_equal, intersect_multiple_of,
};
pub use regex::{DEAD, Dfa, Id, UnicodeSets, compile as compile_regex};
pub use string::{KEYWORDS as STRING_KEYWORDS, Plan as StringPlan, format, plan as string_plan};
pub use value::Value;

#[cfg(test)]
mod tests;
