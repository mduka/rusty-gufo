//! Speaker turns from the probabilities, as transformers'
//! `Nemotron3DiarizationProcessor.extract_speaker_dict` reads them.

/// The probability above which a frame is speech of a speaker.
pub const THRESHOLD: f32 = 0.5;

/// A speaker talking without a pause, in output frames `first..end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Turn {
    pub first: usize,
    pub end: usize,
    /// Numbered in order of arrival.
    pub speaker: usize,
}

/// The turns of `probabilities [frames][speakers]`, by start and speaker.
/// Speakers who talk at once have overlapping turns.
pub fn turns(probabilities: &[f32], speakers: usize, threshold: f32) -> Vec<Turn> {
    let mut turns = Vec::new();
    for speaker in 0..speakers {
        let mut open = None;
        let frames = probabilities.len() / speakers;
        for frame in 0..=frames {
            let talks = frame < frames && probabilities[frame * speakers + speaker] > threshold;
            match (open, talks) {
                (None, true) => open = Some(frame),
                (Some(first), false) => {
                    turns.push(Turn { first, end: frame, speaker });
                    open = None;
                }
                _ => {}
            }
        }
    }
    turns.sort_by_key(|turn| (turn.first, turn.speaker));
    turns
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_end_with_the_audio_and_may_overlap() {
        #[rustfmt::skip]
        let probabilities = [
            0.9, 0.1,
            0.8, 0.6,
            0.5, 0.7,
            0.6, 0.2,
        ];
        assert_eq!(
            turns(&probabilities, 2, THRESHOLD),
            [
                Turn { first: 0, end: 2, speaker: 0 },
                Turn { first: 1, end: 3, speaker: 1 },
                Turn { first: 3, end: 4, speaker: 0 },
            ]
        );
        assert!(turns(&[], 2, THRESHOLD).is_empty());
    }
}
