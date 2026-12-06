//! The float readings of the C++ host the dispatcher asks for
//! (`ParseFloat` and `ParseFloatChars` of Gufo's src/cli/cli_host.cpp):
//! `std::stof` for the options typed `float`, `std::from_chars` for
//! `--lora-default`'s scale.

/// A float as `std::from_chars` reads it: the whole text, no leading `+`,
/// and values outside the float range refused (infinity and NaN spelled
/// out are values).
pub fn from_chars(text: &str) -> Option<f32> {
    if text.is_empty() || text.starts_with('+') {
        return None;
    }
    let value: f32 = text.parse().ok()?;
    let body = text.strip_prefix('-').unwrap_or(text).to_ascii_lowercase();
    if body.starts_with("inf") || body.starts_with("nan") {
        return Some(value);
    }
    let mantissa = body.split('e').next().unwrap_or_default();
    let underflow = value == 0.0 && mantissa.bytes().any(|c| matches!(c, b'1'..=b'9'));
    (value.is_finite() && !underflow).then_some(value)
}

/// The number `strtod` would read from the start of `text`.
enum Scanned {
    /// `[sign]digits[.digits][e[sign]digits]`, ready for Rust's parser.
    Decimal {
        literal: String,
        nonzero: bool,
    },
    Hex {
        negative: bool,
        mantissa: u128,
        exponent: i64,
        nonzero: bool,
    },
    Infinity {
        negative: bool,
    },
    NaN,
}

/// Scans like glibc `strtod`: leading C whitespace, sign, `inf`/`infinity`,
/// `nan[(chars)]`, hexadecimal and decimal forms. Returns the number and the
/// consumed length, or `None` when no conversion is possible.
fn scan_c_float(text: &str) -> Option<(Scanned, usize)> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let rest = &bytes[i..];
    let starts_with =
        |word: &[u8]| rest.len() >= word.len() && rest[..word.len()].eq_ignore_ascii_case(word);
    if starts_with(b"infinity") {
        return Some((Scanned::Infinity { negative }, i + 8));
    }
    if starts_with(b"inf") {
        return Some((Scanned::Infinity { negative }, i + 3));
    }
    if starts_with(b"nan") {
        let mut end = i + 3;
        if bytes.get(end) == Some(&b'(') {
            let mut j = end + 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if bytes.get(j) == Some(&b')') {
                end = j + 1;
            }
        }
        return Some((Scanned::NaN, end));
    }
    let hex_digit = |b: u8| (b as char).to_digit(16);
    if rest.len() >= 2 && rest[0] == b'0' && (rest[1] == b'x' || rest[1] == b'X') {
        let mut j = i + 2;
        let mut mantissa: u128 = 0;
        let mut exponent: i64 = 0;
        let mut digits = 0;
        let mut nonzero = false;
        let mut accumulate = |digit: u32, fraction: bool, exponent: &mut i64| {
            nonzero |= digit != 0;
            if mantissa >> 120 == 0 {
                mantissa = (mantissa << 4) | u128::from(digit);
                if fraction {
                    *exponent -= 4;
                }
            } else if !fraction {
                *exponent += 4;
            }
        };
        while let Some(digit) = bytes.get(j).and_then(|&b| hex_digit(b)) {
            accumulate(digit, false, &mut exponent);
            digits += 1;
            j += 1;
        }
        if bytes.get(j) == Some(&b'.') {
            let mut k = j + 1;
            let mut fraction_digits = 0;
            while let Some(digit) = bytes.get(k).and_then(|&b| hex_digit(b)) {
                accumulate(digit, true, &mut exponent);
                fraction_digits += 1;
                k += 1;
            }
            if digits + fraction_digits > 0 {
                digits += fraction_digits;
                j = k;
            }
        }
        if digits > 0 {
            if matches!(bytes.get(j), Some(b'p' | b'P')) {
                let mut k = j + 1;
                let mut exponent_negative = false;
                if matches!(bytes.get(k), Some(b'+' | b'-')) {
                    exponent_negative = bytes[k] == b'-';
                    k += 1;
                }
                let start = k;
                let mut value: i64 = 0;
                while let Some(&b) = bytes.get(k).filter(|b| b.is_ascii_digit()) {
                    value = value.saturating_mul(10).saturating_add(i64::from(b - b'0'));
                    k += 1;
                }
                if k > start {
                    exponent += if exponent_negative { -value } else { value };
                    j = k;
                }
            }
            return Some((Scanned::Hex { negative, mantissa, exponent, nonzero }, j));
        }
        // "0x" without digits reads as the zero before the x.
    }
    let mut j = i;
    let mut literal = String::from(if negative { "-" } else { "" });
    let mut digits = 0;
    let mut nonzero = false;
    while let Some(&b) = bytes.get(j).filter(|b| b.is_ascii_digit()) {
        literal.push(b as char);
        nonzero |= b != b'0';
        digits += 1;
        j += 1;
    }
    if bytes.get(j) == Some(&b'.') {
        let mut k = j + 1;
        let mut fraction = String::from(".");
        while let Some(&b) = bytes.get(k).filter(|b| b.is_ascii_digit()) {
            fraction.push(b as char);
            nonzero |= b != b'0';
            digits += 1;
            k += 1;
        }
        if digits > 0 {
            literal.push_str(&fraction);
            j = k;
        }
    }
    if digits == 0 {
        return None;
    }
    if matches!(bytes.get(j), Some(b'e' | b'E')) {
        let mut k = j + 1;
        let mut exponent = String::from("e");
        if matches!(bytes.get(k), Some(b'+' | b'-')) {
            exponent.push(bytes[k] as char);
            k += 1;
        }
        let start = k;
        while let Some(&b) = bytes.get(k).filter(|b| b.is_ascii_digit()) {
            exponent.push(b as char);
            k += 1;
        }
        if k > start {
            literal.push_str(&exponent);
            j = k;
        }
    }
    Some((Scanned::Decimal { literal, nonzero }, j))
}

fn ldexp(mantissa: u128, exponent: i64) -> f64 {
    let mut value = mantissa as f64;
    let mut exponent = exponent;
    while exponent > 0 {
        let step = exponent.min(1000);
        value *= 2f64.powi(step as i32);
        exponent -= step;
    }
    while exponent < 0 {
        let step = (-exponent).min(1000);
        value /= 2f64.powi(step as i32);
        exponent += step;
    }
    value
}

/// `std::stof`: the whole text must convert, and out-of-range results
/// (`ERANGE`: overflow, or underflow to zero or an inexact subnormal) fail.
pub fn stof(text: &str) -> Option<f32> {
    let (scanned, end) = scan_c_float(text)?;
    if end != text.len() {
        return None;
    }
    match scanned {
        Scanned::Infinity { negative } => {
            Some(if negative { f32::NEG_INFINITY } else { f32::INFINITY })
        }
        Scanned::NaN => Some(f32::NAN),
        Scanned::Decimal { literal, nonzero } => {
            let value: f32 = literal.parse().ok()?;
            let wide: f64 = literal.parse().ok()?;
            float_in_range(value, wide, nonzero)
        }
        Scanned::Hex { negative, mantissa, exponent, nonzero } => {
            let wide = ldexp(mantissa, exponent);
            let wide = if negative { -wide } else { wide };
            float_in_range(wide as f32, wide, nonzero)
        }
    }
}

fn float_in_range(value: f32, wide: f64, nonzero: bool) -> Option<f32> {
    if value.is_infinite() || (value == 0.0 && nonzero) {
        return None;
    }
    if value.is_subnormal() && f64::from(value) != wide {
        return None;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stof_follows_the_cpp_reader() {
        for (text, expected) in [
            ("0.5", Some(0.5)),
            (" \t0.5", Some(0.5)),
            ("+1e2", Some(100.0)),
            (".5", Some(0.5)),
            ("5.", Some(5.0)),
            ("0x1p-1", Some(0.5)),
            ("0x.8", Some(0.5)),
            ("1e", None),
            ("0x", None),
            ("1e50", None),
            ("1e-50", None),
            ("0.5 ", None),
            ("", None),
            (" ", None),
            ("abc", None),
        ] {
            assert_eq!(stof(text), expected, "{text:?}");
        }
        assert_eq!(stof("-INFINITY"), Some(f32::NEG_INFINITY));
        assert!(stof("nan(12)").is_some_and(f32::is_nan));
        assert_eq!(stof("0e999"), Some(0.0));
    }

    #[test]
    fn from_chars_reads_the_whole_text() {
        assert_eq!(from_chars("0.5"), Some(0.5));
        assert_eq!(from_chars("-1"), Some(-1.0));
        assert_eq!(from_chars("inf"), Some(f32::INFINITY));
        for text in ["", "+1", " 1", "1 ", "1e50", "1e-50", "0x1p-1", "b"] {
            assert_eq!(from_chars(text), None, "{text:?}");
        }
    }
}
