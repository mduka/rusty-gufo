//! Word and segment times of a transcription, from the encoder frames the
//! RNN-T decoder emitted its tokens at. Neither the C++ extension nor Gufo
//! reports them for this model.

use gufo_ext_asr::{TranscriptionSegment, TranscriptionWord};

use crate::config::Config;
use crate::tokenizer::{TextDecoder, TimedWord, clean_text};

/// A pause between two words that ends a segment, in seconds.
const PAUSE: f64 = 2.0;

/// Seconds an encoder frame covers.
pub fn frame_seconds(config: &Config) -> f64 {
    (config.encoder.subsampling_factor * config.features.hop) as f64
        / config.features.sample_rate as f64
}

/// Whether a word ends a sentence, behind closing quotes and brackets.
fn ends_sentence(word: &str) -> bool {
    word.trim_end_matches(['"', '\'', ')', ']', '»', '«', '“', '”', '’', '」', '』'])
        .ends_with(['.', '!', '?', '…', '。', '！', '？', '؟', '।', '۔'])
}

/// The words of `text`, whose audio is `duration` seconds long, and its
/// segments: sentences, also ended by a long pause. A word lasts from its
/// first token's frame to the end of its last one's.
pub fn timed_rows(
    text: &TextDecoder,
    frame_seconds: f64,
    duration: f64,
) -> (Vec<TranscriptionWord>, Vec<TranscriptionSegment>) {
    let timed = text.words();
    let raw = text.raw();
    let start = |word: &TimedWord| (word.first as f64 * frame_seconds).min(duration);
    let end = |word: &TimedWord| ((word.last + 1) as f64 * frame_seconds).min(duration);
    let words = timed
        .iter()
        .map(|word| TranscriptionWord {
            start: start(word),
            end: end(word),
            text: raw[word.range.clone()].to_owned(),
            speaker: None,
        })
        .collect();
    let mut segments = Vec::new();
    let mut first = 0;
    for (at, word) in timed.iter().enumerate() {
        let more = timed.get(at + 1);
        if more.is_some_and(|next| {
            !ends_sentence(&raw[word.range.clone()]) && start(next) - end(word) < PAUSE
        }) {
            continue;
        }
        segments.push(TranscriptionSegment {
            start: start(&timed[first]),
            end: end(word),
            text: clean_text(&raw[timed[first].range.start..word.range.end]),
            speaker: None,
        });
        first = at + 1;
    }
    (words, segments)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::tokenizer::Tokenizer;

    /// A decoder over `pieces` (IDs by position; the last is a language
    /// tag), fed `(piece, frame)`.
    fn decoder(tokens: &[(&str, usize)]) -> TextDecoder {
        let mut pieces: Vec<&str> = tokens.iter().map(|(piece, _)| *piece).collect();
        pieces.sort_unstable();
        pieces.dedup();
        let vocab: Vec<String> = pieces
            .iter()
            .enumerate()
            .filter(|(_, piece)| **piece != "<de-DE>")
            .map(|(id, piece)| format!("{piece:?}:{id}"))
            .collect();
        let tag =
            pieces.iter().position(|piece| *piece == "<de-DE>").map_or_else(String::new, |id| {
                format!(r#"{{"id":{id},"content":"<de-DE>","special":true}}"#)
            });
        let json = format!(
            r#"{{"model":{{"type":"BPE","vocab":{{{}}}}},"decoder":{{"type":"Metaspace"}},"added_tokens":[{tag}]}}"#,
            vocab.join(",")
        );
        let mut text = TextDecoder::new(Arc::new(Tokenizer::parse(&json).unwrap()));
        for (piece, frame) in tokens {
            let id = pieces.iter().position(|known| known == piece).unwrap();
            text.push(id as u32, *frame);
        }
        text
    }

    fn row(text: &str, start: f64, end: f64) -> (String, f64, f64) {
        (text.into(), start, end)
    }

    fn rows(tokens: &[(&str, usize)], duration: f64) -> [Vec<(String, f64, f64)>; 2] {
        let (words, segments) = timed_rows(&decoder(tokens), 0.5, duration);
        [
            words.into_iter().map(|w| (w.text, w.start, w.end)).collect(),
            segments.into_iter().map(|s| (s.text, s.start, s.end)).collect(),
        ]
    }

    #[test]
    fn words_join_their_pieces_and_ignore_late_punctuation() {
        let [words, segments] = rows(
            &[
                ("▁Gu", 2),
                ("ten", 3),
                ("▁Tag", 5),
                (".", 9),
                ("<de-DE>", 9),
                ("▁E", 10),
                ("-", 10),
                ("Mail", 11),
                ("?", 12),
            ],
            6.25,
        );
        assert_eq!(
            words,
            [row("Guten", 1.0, 2.0), row("Tag.", 2.5, 3.0), row("E-Mail?", 5.0, 6.0)]
        );
        assert_eq!(segments, [row("Guten Tag.", 1.0, 3.0), row("E-Mail?", 5.0, 6.0)]);
    }

    #[test]
    fn a_pause_ends_a_segment_and_the_audio_bounds_every_time() {
        let [words, segments] = rows(&[("▁ja", 0), ("▁gut", 4), ("▁dann", 9)], 4.75);
        assert_eq!(words[2], row("dann", 4.5, 4.75));
        assert_eq!(segments, [row("ja gut", 0.0, 2.5), row("dann", 4.5, 4.75)]);
        assert_eq!(rows(&[("<de-DE>", 0)], 1.0), [vec![], vec![]], "no words");
    }

    #[test]
    fn ideographs_are_words_of_their_own() {
        let [words, segments] =
            rows(&[("▁我用", 0), ("Rust", 2), ("写", 3), ("。", 4), ("好", 5)], 9.0);
        let texts: Vec<&str> = words.iter().map(|(text, ..)| text.as_str()).collect();
        assert_eq!(texts, ["我", "用", "Rust", "写。", "好"]);
        assert_eq!(segments, [row("我用Rust写。", 0.0, 2.0), row("好", 2.5, 3.0)]);
    }
}
