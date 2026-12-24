//! Speaker labels from a diarization model beside the speech recognition
//! model (only in rusty-gufo): each word goes to the speaker who talks while
//! the model hears it, and segments end where the speaker changes.

use std::time::Instant;

use gufo_ext_asr::{
    Diarizer, SpeakerActivity, TranscriptionResult, TranscriptionSegment, TranscriptionWord,
};

/// The probability above which a frame is speech of a speaker.
const SPEECH: f32 = 0.5;
/// The least probability a word counts for a speaker, so that a pause in the
/// speaker's activity costs a bounded amount.
const FLOOR: f64 = 0.01;
/// What a change of the speaker between two words costs, in units of the log
/// probability: a clear word in between changes the speaker, a doubtful one
/// stays with its neighbours.
const CHANGE: f64 = 1.0;

/// Runs `diarizer` over the audio of `result` and labels its words and
/// segments. A result without word times stays as it is.
pub fn diarize(
    diarizer: &dyn Diarizer,
    pcm16k: &[f32],
    result: &mut TranscriptionResult,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    if result.words.is_empty() {
        return Ok(());
    }
    let begin = Instant::now();
    let activity = diarizer.diarize(pcm16k, is_cancelled)?;
    label_speakers(result, &activity);
    let elapsed = begin.elapsed().as_secs_f64() * 1000.0;
    result.timings.diarization_ms += elapsed;
    result.timings.total_ms += elapsed;
    Ok(())
}

/// Labels the words of `result` with the speakers of `activity`, A for the
/// first to say a word, B for the second and so on, and splits its segments
/// where the speaker changes. Nothing is labelled when nobody talks.
pub fn label_speakers(result: &mut TranscriptionResult, activity: &SpeakerActivity) {
    let Some(speakers) = assign(&result.words, activity) else {
        return;
    };
    let mut order: Vec<usize> = Vec::new();
    for (word, speaker) in result.words.iter_mut().zip(speakers) {
        let place = order.iter().position(|&known| known == speaker).unwrap_or_else(|| {
            order.push(speaker);
            order.len() - 1
        });
        word.speaker = Some(label(place));
    }
    // Without the words' places in the transcript there are no segments: the
    // labelled words then stand for themselves.
    result.segments = segments(result).unwrap_or_default();
    result.segment_timestamp_source =
        result.word_timestamp_source.filter(|_| !result.segments.is_empty());
}

fn label(place: usize) -> String {
    match u8::try_from(place) {
        Ok(place @ 0..26) => char::from(b'A' + place).to_string(),
        _ => format!("S{}", place + 1),
    }
}

/// The speaker of each word: of all sequences the most likely one, with a
/// cost for each change. `None` when no speaker ever talks.
fn assign(words: &[TranscriptionWord], activity: &SpeakerActivity) -> Option<Vec<usize>> {
    let &SpeakerActivity { frame_seconds, speakers, ref probabilities } = activity;
    let frames = probabilities.len().checked_div(speakers)?;
    let talking: Vec<usize> = (0..speakers)
        .filter(|&speaker| {
            probabilities.iter().skip(speaker).step_by(speakers).any(|&p| p > SPEECH)
        })
        .collect();
    if talking.is_empty() {
        return None;
    }
    // Per word and speaker the cost of the best sequence up to it, and the
    // speaker of the word before in that sequence.
    let mut costs = vec![0.0f64; talking.len()];
    let mut before: Vec<Vec<usize>> = Vec::with_capacity(words.len());
    for word in words {
        let first = ((word.start / frame_seconds) as usize).min(frames - 1);
        let end = ((word.end / frame_seconds).ceil() as usize).clamp(first + 1, frames);
        let best = lowest(&costs);
        let changed = costs[best] + CHANGE;
        let mut from = Vec::with_capacity(talking.len());
        for (place, &speaker) in talking.iter().enumerate() {
            let stays = costs[place] <= changed;
            from.push(if stays { place } else { best });
            let sum: f64 = (first..end)
                .map(|frame| f64::from(probabilities[frame * speakers + speaker]))
                .sum();
            let likely = (sum / (end - first) as f64).max(FLOOR);
            costs[place] = costs[place].min(changed) - likely.ln();
        }
        before.push(from);
    }
    let mut place = lowest(&costs);
    let mut assigned = vec![0; words.len()];
    for (speaker, from) in assigned.iter_mut().zip(&before).rev() {
        *speaker = talking[place];
        place = from[place];
    }
    Some(assigned)
}

/// The place of the lowest cost, the first of equal ones.
fn lowest(costs: &[f64]) -> usize {
    (1..costs.len()).fold(0, |best, place| if costs[place] < costs[best] { place } else { best })
}

/// The segments of labelled words: the model's own, also ended where the
/// speaker changes. `None` when a word is not found in the transcript.
fn segments(result: &TranscriptionResult) -> Option<Vec<TranscriptionSegment>> {
    let text = result.text.as_str();
    let mut starts = result.segments.iter().skip(1).map(|segment| segment.start).peekable();
    let mut at = 0;
    // Each segment's words and the place of its first in the transcript.
    let mut open: Vec<(usize, &[TranscriptionWord])> = Vec::new();
    for (index, word) in result.words.iter().enumerate() {
        let begin = at + text[at..].find(&word.text)?;
        at = begin + word.text.len();
        let mut ended = false;
        while starts.next_if(|&start| word.start >= start).is_some() {
            ended = true;
        }
        match open.last_mut() {
            Some((_, words)) if !ended && words[0].speaker == word.speaker => {
                *words = &result.words[index - words.len()..=index];
            }
            _ => open.push((begin, &result.words[index..=index])),
        }
    }
    let ends = open.iter().skip(1).map(|&(begin, _)| begin).chain([text.len()]);
    Some(
        open.iter()
            .zip(ends)
            .map(|(&(begin, words), end)| TranscriptionSegment {
                start: words[0].start,
                end: words[words.len() - 1].end,
                text: text[begin..end].trim_end().to_owned(),
                speaker: words[0].speaker.clone(),
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use gufo_ext_asr::TranscriptionTimestampSource;

    use super::*;

    fn word(start: f64, end: f64, text: &str) -> TranscriptionWord {
        TranscriptionWord { start, end, text: text.into(), speaker: None }
    }

    /// Frames of half a second, each naming who talks.
    fn activity(speakers: usize, frames: &[&[usize]]) -> SpeakerActivity {
        let talks = |frame: &[usize], speaker| if frame.contains(&speaker) { 0.95 } else { 0.02 };
        SpeakerActivity {
            frame_seconds: 0.5,
            speakers,
            probabilities: frames
                .iter()
                .flat_map(|frame| (0..speakers).map(|speaker| talks(frame, speaker)))
                .collect(),
        }
    }

    fn result(text: &str, words: Vec<TranscriptionWord>, starts: &[f64]) -> TranscriptionResult {
        TranscriptionResult {
            text: text.into(),
            words,
            word_timestamp_source: Some(TranscriptionTimestampSource::Native),
            segments: starts
                .iter()
                .map(|&start| TranscriptionSegment { start, ..TranscriptionSegment::default() })
                .collect(),
            segment_timestamp_source: Some(TranscriptionTimestampSource::Native),
            ..TranscriptionResult::default()
        }
    }

    fn rows(result: &TranscriptionResult) -> Vec<(f64, f64, &str, &str)> {
        let speaker = |row: &TranscriptionSegment| (row.start, row.end);
        result
            .segments
            .iter()
            .map(|row| {
                let (start, end) = speaker(row);
                (start, end, row.speaker.as_deref().unwrap_or("-"), row.text.as_str())
            })
            .collect()
    }

    #[test]
    fn segments_end_with_the_speaker_and_the_sentence() {
        let words = vec![
            word(0.0, 0.5, "Kommst"),
            word(0.5, 1.0, "du?"),
            word(1.0, 1.5, "Ja,"),
            word(1.5, 2.0, "gleich."),
            word(2.5, 3.0, "Gut."),
        ];
        let mut result = result("Kommst du? Ja, gleich. Gut.", words, &[0.0, 1.0, 2.5]);
        // The first to talk is the model's third speaker.
        let activity = activity(3, &[&[2], &[2], &[0], &[0], &[], &[0]]);
        label_speakers(&mut result, &activity);
        assert_eq!(
            rows(&result),
            [
                (0.0, 1.0, "A", "Kommst du?"),
                (1.0, 2.0, "B", "Ja, gleich."),
                (2.5, 3.0, "B", "Gut."),
            ]
        );
        let speakers: Vec<_> = result.words.iter().map(|w| w.speaker.as_deref()).collect();
        assert_eq!(speakers, [Some("A"), Some("A"), Some("B"), Some("B"), Some("B")]);
    }

    #[test]
    fn a_change_inside_a_sentence_splits_it_and_a_pause_does_not() {
        let words = vec![
            word(0.0, 0.5, "我"),
            word(0.5, 1.0, "用"),
            word(1.0, 1.5, "Rust"),
            word(1.5, 2.0, "写。"),
        ];
        let mut both = result("我用 Rust写。", words, &[0.0]);
        // Nobody seems to talk during the second word, while the first
        // speaker fades: it stays with them.
        let mut fading = activity(2, &[&[0], &[], &[1], &[1]]);
        fading.probabilities[2] = 0.1;
        label_speakers(&mut both, &fading);
        assert_eq!(rows(&both), [(0.0, 1.0, "A", "我用"), (1.0, 2.0, "B", "Rust写。")]);
    }

    #[test]
    fn overlapping_speech_stays_with_the_speaker_who_was_talking() {
        let words = vec![word(0.0, 0.5, "a"), word(0.5, 1.0, "b"), word(1.0, 1.5, "c")];
        let mut result = result("a b c", words, &[0.0]);
        label_speakers(&mut result, &activity(2, &[&[1], &[0, 1], &[1]]));
        assert_eq!(rows(&result), [(0.0, 1.5, "A", "a b c")]);
    }

    #[test]
    fn nothing_is_labelled_without_speech_and_words_stand_alone_without_a_place() {
        let words = vec![word(0.0, 0.5, "a"), word(9.0, 9.5, "b")];
        let mut silent = result("a b", words.clone(), &[0.0]);
        let unchanged = silent.clone();
        label_speakers(&mut silent, &activity(2, &[&[], &[]]));
        label_speakers(&mut silent, &activity(2, &[]));
        label_speakers(&mut silent, &SpeakerActivity::default());
        assert_eq!(silent, unchanged);

        // The transcript lacks a word, and the second is past the activity.
        let mut other = result("a", words, &[0.0]);
        label_speakers(&mut other, &activity(1, &[&[0]]));
        assert!(other.segments.is_empty() && other.segment_timestamp_source.is_none());
        assert!(other.words.iter().all(|word| word.speaker.as_deref() == Some("A")));
    }
}
