//! The MTP draft table's extension groups by writing system
//! (`script_extension.cpp`, Gufo #1872), which Qwen4-35B-A3B gives its
//! table ([`crate::model_traits::ModelTraits::draft_extension`]).
//!
//! One group per writing system: the non-special tokens above the draft
//! prefix that are Latin words or word pieces with an optional leading space
//! ("ování", " nebo"), and for each other script the tokens holding one of
//! its letters (Greek, Cyrillic, Armenian, Hebrew, Arabic, the Indic
//! scripts, Thai, Georgian, Hangul, Kana, Han). A group is triggered by any
//! token holding one of its letters, for Latin one outside ASCII ("é",
//! "ř"), so English and code keep their table until they write such a
//! letter. Tokens are classified by their decoded text alone, so any
//! vocabulary gets the groups its tokens fall into.

use gufo_core::qwen_tokenizer::QwenTokenizer;
use gufo_qwen::draft_vocab::DRAFT_EXTENSION_GROUPS;

use crate::model_traits::{DraftExtensionGroup, DraftExtensionTokens};

/// Extension groups in device order. Kana sits next to Han, so Japanese,
/// which triggers both, scores one contiguous run of rows.
const LATIN: usize = 0;
const GREEK: usize = 1;
const CYRILLIC: usize = 2;
const ARMENIAN: usize = 3;
const HEBREW: usize = 4;
const ARABIC: usize = 5;
const INDIC: usize = 6;
const THAI: usize = 7;
const GEORGIAN: usize = 8;
const HANGUL: usize = 9;
const KANA: usize = 10;
const HAN: usize = 11;
const SCRIPTS: usize = 12;
const _: () = assert!(SCRIPTS <= DRAFT_EXTENSION_GROUPS as usize);

/// The script of a letter outside ASCII, by Unicode block (`ScriptOf`).
fn script_of(c: u32) -> Option<usize> {
    Some(match c {
        0xC0..0x250 if c != 0xD7 && c != 0xF7 => LATIN,
        0x1E00..0x1F00 => LATIN,
        0x370..0x400 | 0x1F00..0x2000 => GREEK,
        0x400..0x530 => CYRILLIC,
        0x530..0x590 => ARMENIAN,
        0x590..0x600 => HEBREW,
        0x600..0x700 | 0x750..0x780 | 0xFB50..0xFE00 | 0xFE70..0xFF00 => ARABIC,
        0x900..0xE00 => INDIC,
        0xE00..0xE80 => THAI,
        0x10A0..0x1100 => GEORGIAN,
        0xAC00..0xD7B0 | 0x1100..0x1200 | 0x3130..0x3190 => HANGUL,
        0x3040..0x3100 => KANA,
        0x4E00..0xA000 | 0x3400..0x4DC0 | 0xF900..0xFB00 => HAN,
        _ => return None,
    })
}

/// A token's text as code points (`Decoded`). A byte-level token may hold
/// part of a UTF-8 sequence; `valid` is false then, and the whole sequences
/// it does hold are still decoded.
struct Decoded {
    text: Vec<u32>,
    valid: bool,
}

/// `DecodeUtf8`: whole sequences by their lead byte, without checking for
/// overlong forms or surrogates, as Gufo's decoder does.
fn decode_utf8(bytes: &[u8]) -> Decoded {
    let mut out = Decoded { text: Vec::new(), valid: true };
    let mut i = 0;
    while i < bytes.len() {
        let lead = bytes[i];
        let (length, mut c) = match lead {
            0..0x80 => (1, u32::from(lead)),
            _ if lead & 0xE0 == 0xC0 => (2, u32::from(lead & 0x1F)),
            _ if lead & 0xF0 == 0xE0 => (3, u32::from(lead & 0x0F)),
            _ if lead & 0xF8 == 0xF0 => (4, u32::from(lead & 0x07)),
            _ => (0, 0),
        };
        let mut whole = length != 0 && i + length <= bytes.len();
        for k in 1..length {
            if !whole {
                break;
            }
            let next = bytes[i + k];
            whole = next & 0xC0 == 0x80;
            c = c << 6 | u32::from(next & 0x3F);
        }
        if !whole {
            out.valid = false;
            i += 1;
            continue;
        }
        out.text.push(c);
        i += length;
    }
    out
}

fn ascii_letter(c: u32) -> bool {
    (u32::from(b'a')..=u32::from(b'z')).contains(&c)
        || (u32::from(b'A')..=u32::from(b'Z')).contains(&c)
}

/// A Latin word or word piece, optionally after one space: " nebo",
/// "ování" (`LatinWord`).
fn latin_word(token: &Decoded) -> bool {
    let text = match token.text.split_first() {
        Some((&first, rest)) if first == u32::from(b' ') => rest,
        _ => &token.text[..],
    };
    token.valid
        && !text.is_empty()
        && text.iter().all(|&c| ascii_letter(c) || script_of(c) == Some(LATIN))
}

/// The groups of the tokens `0..vocab`, each read by `text` as its decoded
/// bytes, `None` for a special token (`ScriptDraftExtension`'s loop).
pub fn script_groups(
    prefix: u32,
    vocab: u32,
    text: impl Fn(u32) -> Option<Vec<u8>>,
) -> DraftExtensionTokens {
    let mut groups = vec![DraftExtensionGroup::default(); SCRIPTS];
    for id in 0..vocab {
        let Some(bytes) = text(id) else {
            continue;
        };
        let decoded = decode_utf8(&bytes);
        let mut has = [false; SCRIPTS];
        for &c in &decoded.text {
            if let Some(script) = script_of(c) {
                has[script] = true;
            }
        }
        for (group, _) in groups.iter_mut().zip(has).filter(|(_, has)| *has) {
            group.triggers.push(id as i32);
        }
        if id < prefix {
            continue;
        }
        // Each token joins one group: Latin words first, then the first
        // script it holds in device order.
        let group =
            if latin_word(&decoded) { Some(LATIN) } else { (LATIN + 1..SCRIPTS).find(|&s| has[s]) };
        if let Some(group) = group {
            groups[group].ids.push(id as i32);
        }
    }
    DraftExtensionTokens { groups }
}

/// One extension group per writing system over the tokenizer's tokens
/// `[0, vocab)`, groups above `prefix` (`ScriptDraftExtension`).
pub fn script_draft_extension(
    tokenizer: &QwenTokenizer,
    prefix: u32,
    vocab: u32,
) -> DraftExtensionTokens {
    let mut special = vec![false; vocab as usize];
    for id in tokenizer.special_ids() {
        if let Some(slot) = special.get_mut(id as usize) {
            *slot = true;
        }
    }
    script_groups(prefix, vocab, |id| (!special[id as usize]).then(|| tokenizer.decode(&[id])))
}

/// `script_extension_test.cpp`: the grouping and triggers on a small
/// vocabulary (its decoded texts; the C++ test spells them byte-level to
/// build a tokenizer).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts_group_and_trigger_by_letter() {
        // IDs 0-3 stand for the draft prefix.
        let texts: [&[u8]; 15] = [
            b"a",               // 0
            "é".as_bytes(),     // 1: triggers Latin from the prefix
            "я".as_bytes(),     // 2: triggers Cyrillic from the prefix
            b"!",               // 3
            b" nebo",           // 4: Latin word without an accent
            "ování".as_bytes(), // 5: Latin word
            "é,".as_bytes(),    // 6: triggers Latin, not a word
            "при".as_bytes(),   // 7: Cyrillic
            "日本".as_bytes(),  // 8: Han
            "です".as_bytes(),  // 9: Kana
            "日の".as_bytes(),  // 10: Kana and Han, joins Kana
            b"\xC3",            // 11: half of a letter
            "→".as_bytes(),     // 12: no script
            b"x2",              // 13: not a word
            b"<|im_end|>",      // 14: special
        ];
        let extension = script_groups(4, texts.len() as u32, |id| {
            (id != 14).then(|| texts[id as usize].to_vec())
        });
        let groups = &extension.groups;
        // Latin, Greek, Cyrillic, Armenian, Hebrew, Arabic, Indic, Thai,
        // Georgian, Hangul, Kana, Han.
        assert_eq!(groups.len(), 12, "one group per script");
        assert_eq!((&groups[0].ids[..], &groups[0].triggers[..]), (&[4, 5][..], &[1, 5, 6][..]));
        assert_eq!((&groups[2].ids[..], &groups[2].triggers[..]), (&[7][..], &[2, 7][..]));
        assert_eq!((&groups[10].ids[..], &groups[10].triggers[..]), (&[9, 10][..], &[9, 10][..]));
        assert_eq!((&groups[11].ids[..], &groups[11].triggers[..]), (&[8][..], &[8, 10][..]));
        for g in [1, 3, 4, 5, 6, 7, 8, 9] {
            assert!(
                groups[g].ids.is_empty() && groups[g].triggers.is_empty(),
                "a script without tokens has a group"
            );
        }
    }
}
