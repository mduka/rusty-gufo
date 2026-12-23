//! Numbered lines (upstream `src/runtime/speculative/numbered_lines.hpp`):
//! text that tools show with line numbers (`cat -n`, read tools) and that an
//! answer copies without them. A numbered line is optional blanks, a line
//! number, and a separator: a tab, `→`, or `:`/`|` with one optional space.
//! Runs of at least [`MIN_NUMBERED_LINES`] lines numbered n, n + 1, ... form
//! a block; each block's text, without the numbers, is one entry.
//!
//! The text is bytes: a decoded token range may hold an incomplete or
//! ill-formed UTF-8 sequence, which passes through as it is.

pub const MIN_NUMBERED_LINES: usize = 3;

/// A line number of at most nine digits and the offset of the line's text
/// after its separator, or `None` for a line that is not numbered.
fn parse_numbered_line(line: &[u8]) -> Option<(u64, usize)> {
    let mut i = line.iter().take_while(|&&b| b == b' ' || b == b'\t').count();
    let digits = i;
    let mut number = 0u64;
    while i < line.len() && i - digits < 9 && line[i].is_ascii_digit() {
        number = 10 * number + u64::from(line[i] - b'0');
        i += 1;
    }
    if i == digits || i == line.len() {
        return None;
    }
    match line[i] {
        b'\t' => Some((number, i + 1)),
        b':' | b'|' => {
            i += 1;
            if line.get(i) == Some(&b' ') {
                i += 1;
            }
            Some((number, i))
        }
        _ if line[i..].starts_with("→".as_bytes()) => Some((number, i + 3)),
        _ => None,
    }
}

/// The numbered blocks of `text`, without their line numbers.
pub fn strip_numbered_lines(text: &[u8]) -> Vec<Vec<u8>> {
    let mut blocks = Vec::new();
    let mut block = Vec::new();
    let mut lines = 0usize;
    let mut next = 0u64;
    let mut finish = |block: &mut Vec<u8>, lines: &mut usize| {
        if *lines >= MIN_NUMBERED_LINES {
            blocks.push(std::mem::take(block));
        }
        block.clear();
        *lines = 0;
    };
    // Every line, the empty one after a final line break too.
    for line in text.split(|&b| b == b'\n') {
        let parsed = parse_numbered_line(line);
        if parsed.is_none_or(|(number, _)| lines != 0 && number != next) {
            finish(&mut block, &mut lines);
        }
        if let Some((number, text)) = parsed {
            if lines != 0 {
                block.push(b'\n');
            }
            block.extend_from_slice(&line[text..]);
            lines += 1;
            next = number + 1;
        }
    }
    finish(&mut block, &mut lines);
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip(text: &str) -> Vec<String> {
        strip_numbered_lines(text.as_bytes())
            .into_iter()
            .map(|block| String::from_utf8(block).unwrap())
            .collect()
    }

    /// Numbered tool output loses its line numbers; text that is not a run
    /// of consecutively numbered lines is not a block (upstream
    /// `CheckNumberedLines`).
    #[test]
    fn numbered_blocks_lose_their_numbers() {
        assert_eq!(
            strip("Tool result:\n     7\tint a;\n     8\t  int b;\n     9\t\n    10\t}\nDone."),
            ["int a;\n  int b;\n\n}"],
            "cat -n lines were not stripped"
        );
        assert_eq!(strip("1→a\n2→ b\n3→c"), ["a\n b\nc"], "arrow-numbered lines were not stripped");
        assert_eq!(
            strip("00001| x\n00002| y\n00003| z"),
            ["x\ny\nz"],
            "pipe-numbered lines were not stripped"
        );
        assert_eq!(
            strip("  9: a\n 10:  b\n 11: c\n"),
            ["a\n b\nc"],
            "colon-numbered lines were not stripped"
        );
        assert!(strip("1: a\n2: b\n").is_empty(), "two numbered lines formed a block");
        assert!(strip("1: a\n3: b\n4: c\n").is_empty(), "non-consecutive numbers formed a block");
        assert!(
            strip("1 a\n2 b\n3 c\nplain text").is_empty(),
            "lines without a separator formed a block"
        );
        assert_eq!(
            strip("1:a\n2:b\n3:c\n\n1:d\n2:e\n3:f"),
            ["a\nb\nc", "d\ne\nf"],
            "separate numbered blocks were not kept apart"
        );
    }

    /// Ten digits are no line number, a number that ends its line has no
    /// separator, and bytes that are not UTF-8 stay as they are.
    #[test]
    fn numbers_need_a_separator_and_bytes_pass_through() {
        assert!(strip("1234567890: a\n1234567891: b\n1234567892: c").is_empty());
        assert!(strip("1\n2\n3").is_empty());
        let blocks = strip_numbered_lines(b"1\t\xE2\x86\n2\t\xFFx\n3\t\xC3");
        assert_eq!(blocks, [b"\xE2\x86\n\xFFx\n\xC3".to_vec()]);
    }
}
