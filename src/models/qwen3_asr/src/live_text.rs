//! The text of live transcription (`live_text.cpp`, Gufo #1812): which part
//! of a growing hypothesis is stable enough to send, and how a piece's final
//! text continues what was sent. Byte positions as Gufo computes them; every
//! cut lands on a character boundary.

fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n')
}

fn is_continuation(byte: u8) -> bool {
    byte & 0xC0 == 0x80
}

/// Whether the code point starting at `at` belongs to a script written
/// without spaces between words: Han, kana, Bopomofo, CJK punctuation and
/// full-width forms. Hangul is written with spaces and is not one of them.
fn is_standalone_character(text: &[u8], at: usize) -> bool {
    let lead = u32::from(text[at]);
    if lead < 0xE0 {
        return false; // ASCII and two-byte sequences stay below U+0800.
    }
    let continuation = |offset: usize| u32::from(text[at + offset]) & 0x3F;
    if lead >= 0xF0 {
        if lead > 0xF4 || at + 3 >= text.len() {
            return false;
        }
        let point = ((lead & 0x07) << 18)
            | (continuation(1) << 12)
            | (continuation(2) << 6)
            | continuation(3);
        return (0x20000..=0x2FA1F).contains(&point) // CJK Ext B-F + Compat
            || (0x30000..=0x323AF).contains(&point); // CJK Ext G-I
    }
    if at + 2 >= text.len() {
        return false;
    }
    let point = ((lead & 0x0F) << 12) | (continuation(1) << 6) | continuation(2);
    (0x2E80..0x3130).contains(&point) // Radicals to Bopomofo
        || (0x3190..0xA000).contains(&point) // Kanbun to Han
        || (0xF900..0xFB00).contains(&point) // Compatibility Han
        || (0xFF00..0xFFF0).contains(&point) // Full-width forms
}

/// The end of the unit after any spaces at `at`.
fn skip_unit(text: &[u8], mut at: usize) -> usize {
    while at < text.len() && is_space(text[at]) {
        at += 1;
    }
    if at == text.len() {
        return at;
    }
    if is_standalone_character(text, at) {
        at += 1;
        while at < text.len() && is_continuation(text[at]) {
            at += 1;
        }
        return at;
    }
    while at < text.len() && !is_space(text[at]) && !is_standalone_character(text, at) {
        at += 1;
        while at < text.len() && is_continuation(text[at]) {
            at += 1;
        }
    }
    at
}

/// Units of `text[begin..end]` that are not only spaces.
fn count_units(text: &[u8], begin: usize, end: usize) -> usize {
    let range = &text[..end];
    let mut units = 0;
    let mut at = begin;
    while at < range.len() {
        let next = skip_unit(range, at);
        if next == at {
            break;
        }
        if !range[at..next].iter().all(|&byte| is_space(byte)) {
            units += 1;
        }
        at = next;
    }
    units
}

/// The longest stable prefix two consecutive live hypotheses share
/// (LocalAgreement-2), stopping before the provisional word that touches the
/// audio frontier; a prefix of one unfinished ASCII word is held back
/// (`StableLivePrefix`).
pub fn stable_live_prefix<'a>(previous: &str, current: &'a str) -> &'a str {
    let (previous_bytes, current_bytes) = (previous.as_bytes(), current.as_bytes());
    let common = previous_bytes.iter().zip(current_bytes).take_while(|(a, b)| a == b).count();
    if common == 0 {
        return "";
    }
    let last_space = previous_bytes[..common].iter().rposition(|&byte| is_space(byte));
    let mut boundary = match last_space {
        Some(space) => space,
        None => {
            // An ASCII prefix without a space is one unfinished word: hold it
            // back.
            if previous_bytes[common - 1] < 0x80 {
                return "";
            }
            // Scripts without spaces (e.g. CJK): hold back at least one full
            // code point before committing.
            let mut boundary = common;
            while boundary > 0
                && boundary < previous_bytes.len()
                && is_continuation(previous_bytes[boundary])
            {
                boundary -= 1;
            }
            if boundary > 0 {
                boundary -= 1;
                while boundary > 0 && is_continuation(previous_bytes[boundary]) {
                    boundary -= 1;
                }
            }
            boundary
        }
    };
    while boundary > 0 && is_continuation(previous_bytes[boundary]) {
        boundary -= 1;
    }
    current.get(..boundary).unwrap_or_default()
}

/// The text to send after `emitted` so that a live piece's final transcript
/// reads as `final_text` without revising sent text (`LiveFinalSuffix`).
/// Where the final text differs, it resumes after as many words (or CJK
/// characters) as were sent, so a revised word stays as sent and the next
/// one follows it.
pub fn live_final_suffix(emitted: &str, final_text: &str) -> String {
    if final_text.is_empty() {
        return String::new();
    }
    if emitted.is_empty() {
        return final_text.to_string();
    }
    if let Some(rest) = final_text.strip_prefix(emitted) {
        return rest.to_string();
    }
    // A revision inside text already sent: the sent text stays, and the
    // final text continues after as many units as were sent past the last
    // space both agree on, so nothing is sent twice or cut inside a
    // character. A unit is a run of characters between spaces, except that
    // each character of a script written without spaces (Han, kana) is a
    // unit of its own.
    let (sent, text) = (emitted.as_bytes(), final_text.as_bytes());
    let common = sent.iter().zip(text).take_while(|(a, b)| a == b).count();
    let mut boundary = common;
    while boundary > 0 && !is_space(sent[boundary - 1]) {
        boundary -= 1;
    }
    let sent_units = count_units(sent, boundary, sent.len());
    let mut at = boundary;
    for _ in 0..sent_units {
        if at >= text.len() {
            break;
        }
        at = skip_unit(text, at);
    }
    final_text.get(at..).unwrap_or_default().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `live_text_test.cpp`.
    #[test]
    fn live_text_agrees_and_continues_without_revising() {
        // Agreement stops before the word touching the audio frontier.
        assert_eq!(stable_live_prefix("Hi there frie", "Hi there friend"), "Hi there");
        // One unfinished ASCII word is held back.
        assert_eq!(stable_live_prefix("Hel", "Hello"), "");
        // Each case joins `sent + suffix` and must not revise or repeat a
        // word.
        let cases = [
            ("", "Hello there", "Hello there"),
            ("Hello", "Hello there", "Hello there"),
            ("Uh huh. Oh", "Uh huh. Oh yeah, yeah.", "Uh huh. Oh yeah, yeah."),
            // The first word is revised.
            ("Hi", "Hey there", "Hi there"),
            ("Hi there", "Hey there friend", "Hi there friend"),
            // A later word is revised; "in" must not match inside
            // "listening".
            (
                "listening to him, but in",
                "listening to him, but and his solo",
                "listening to him, but in his solo",
            ),
            // Text without spaces advances by characters, never inside one.
            ("\u{7b2c}1\u{4e2a}", "\u{7b2c}\u{4e00}\u{4e2a}\u{4eba}", "\u{7b2c}1\u{4e2a}\u{4eba}"),
            // The final text resumes after as many characters as were sent,
            // even when a revision inserted one: two sent, so 2 of the
            // final's 4 follow.
            (
                "\u{4f60}\u{597d}",
                "\u{4f60}\u{4eec}\u{597d}\u{554a}",
                "\u{4f60}\u{597d}\u{597d}\u{554a}",
            ),
            // A CJK run after a space counts by characters too.
            (
                "Python \u{662f}\u{4e00}\u{79cd}",
                "Python \u{662f}\u{4e00}\u{95e8}\u{7f16}\u{7a0b}",
                "Python \u{662f}\u{4e00}\u{79cd}\u{7f16}\u{7a0b}",
            ),
            // Hangul is written with spaces: whole words, not syllables.
            (
                "\u{c800}\u{b294} \u{d559}\u{c0dd}\u{c785}\u{b2c8}\u{b2e4}",
                "\u{c800}\u{b294} \u{d559}\u{c0dd}\u{c774}\u{c57c} \u{adf8}\u{b9ac}\u{ace0}",
                "\u{c800}\u{b294} \u{d559}\u{c0dd}\u{c785}\u{b2c8}\u{b2e4} \u{adf8}\u{b9ac}\u{ace0}",
            ),
            // Accented Latin words stay whole words.
            ("caf\u{e9} ol", "cafe olive oil", "caf\u{e9} ol oil"),
            // Plane-2 CJK Extension B counts per character, while Plane-1
            // non-CJK symbols stay grouped with their word.
            ("\u{20000}\u{20001}", "\u{20000}\u{20002}\u{20003}", "\u{20000}\u{20001}\u{20003}"),
            ("go\u{1F600}", "run\u{1F600} fast", "go\u{1F600} fast"),
            // The final text is shorter than what was sent.
            ("Hello there", "Hello", "Hello there"),
        ];
        for (sent, final_text, joined) in cases {
            assert_eq!(
                format!("{sent}{}", live_final_suffix(sent, final_text)),
                joined,
                "live suffix of {sent:?} then {final_text:?}"
            );
        }
    }

    #[test]
    fn stable_prefixes_end_on_character_boundaries() {
        // A CJK hypothesis holds back its last agreed character.
        assert_eq!(
            stable_live_prefix("\u{4f60}\u{597d}\u{554a}", "\u{4f60}\u{597d}\u{5417}"),
            "\u{4f60}"
        );
        // Agreement that ends inside a multi-byte character backs up to it.
        assert_eq!(stable_live_prefix("ab \u{e9}x", "ab \u{e8}y"), "ab");
        assert_eq!(stable_live_prefix("", "Hello"), "");
        assert_eq!(live_final_suffix("Hello", ""), "");
    }
}
