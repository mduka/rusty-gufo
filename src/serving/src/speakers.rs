//! Speaker labels from a diarization model beside the speech recognition
//! model (only in rusty-gufo): each word goes to the speaker who talks while
//! the model hears it, and segments end where the speaker changes. For a
//! whole transcription ([`diarize`]) and for the items of a realtime session
//! while their audio arrives ([`LiveSpeakers`]). With a model of speaker
//! prints known speakers have their name by their voice.

use std::ops::Range;
use std::time::Instant;

use gufo_ext_asr::{
    AUDIO_SAMPLE_RATE, Diarizer, LiveDiarization, SpeakerActivity, SpeakerPrints,
    TranscriptionResult, TranscriptionSegment, TranscriptionWord,
};

use crate::known_speakers::KnownSpeakers;
use crate::voices::{Heard, Voice, Voices};

/// The probability above which a frame is speech of a speaker.
pub(crate) const SPEECH: f32 = 0.5;
/// The least probability a word counts for a speaker, so that a pause in the
/// speaker's activity costs a bounded amount.
const FLOOR: f64 = 0.01;
/// What a change of the speaker between two words costs, in units of the log
/// probability: a clear word in between changes the speaker, a doubtful one
/// stays with its neighbours.
const CHANGE: f64 = 1.0;
/// The longest pause within a speaker's turn, in seconds: after it someone
/// else may talk whom the diarization model takes for them.
const PAUSE: f64 = 1.0;
/// The seconds of a turn's latest speech a print is made of.
const PRINTED: f64 = 5.0;
/// The seconds of a live item whose audio is kept for prints, from which its
/// next segment takes its speech.
const KEPT: usize = 60;

/// The models that tell speakers apart.
pub struct SpeakerModels {
    pub diarizer: Box<dyn Diarizer>,
    /// Tells known speakers from strangers.
    pub prints: Option<Box<dyn SpeakerPrints>>,
}

impl SpeakerModels {
    /// The voices of `known` speakers, where prints name them.
    pub(crate) fn voices(&self, known: Option<&KnownSpeakers>) -> Option<Voices<'_>> {
        Some(Voices::new(self.prints.as_deref()?, &known?.voices))
    }
}

/// Runs `models` over the audio of `result` and labels its words and
/// segments, those of `known` speakers with their names. A result without
/// word times stays as it is.
pub fn diarize(
    models: &SpeakerModels,
    pcm16k: &[f32],
    known: Option<&KnownSpeakers>,
    result: &mut TranscriptionResult,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    if result.words.is_empty() {
        return Ok(());
    }
    let begin = Instant::now();
    let heard = known.map(|known| &known.heard);
    let activity = models.diarizer.diarize(pcm16k, heard, is_cancelled)?;
    let voices = models.voices(known);
    let heard = Heard { activity: &activity, samples: pcm16k, rate: AUDIO_SAMPLE_RATE, start: 0.0 };
    let mut labels = Labels::new(known);
    label_speakers(result, &activity, |speaker, turn| {
        let voice = match &voices {
            Some(voices) => voices.of(heard, speaker, (turn, PRINTED), is_cancelled)?,
            None => Voice::Unclear,
        };
        Ok(labels.of(speaker, voice))
    })?;
    let elapsed = begin.elapsed().as_secs_f64() * 1000.0;
    result.timings.diarization_ms += elapsed;
    result.timings.total_ms += elapsed;
    Ok(())
}

/// Labels the words of `result` with the speakers of `activity`, and splits
/// its segments where the label changes. `name` gives a speaker's turn, those
/// seconds of the activity, its label. Nothing is labelled when nobody talks.
fn label_speakers(
    result: &mut TranscriptionResult,
    activity: &SpeakerActivity,
    mut name: impl FnMut(usize, Range<f64>) -> Result<String, String>,
) -> Result<(), String> {
    let talking = talking(&activity.probabilities, activity.speakers);
    let Some(Assigned { speakers, .. }) = assign(&result.words, 0.0, activity, &talking, None)
    else {
        return Ok(());
    };
    // The place of each word's label among all there are.
    let mut labels: Vec<String> = Vec::new();
    let mut places = Vec::with_capacity(speakers.len());
    for end in 1..=speakers.len() {
        let words = &mut result.words;
        let goes_on = words.get(end).is_some_and(|next| {
            speakers[end] == speakers[end - 1] && next.start - words[end - 1].end <= PAUSE
        });
        if goes_on {
            continue;
        }
        let turn = places.len()..end;
        let label = name(speakers[turn.start], words[turn.start].start..words[end - 1].end)?;
        words[turn].iter_mut().for_each(|word| word.speaker = Some(label.clone()));
        let place = labels.iter().position(|known| *known == label).unwrap_or(labels.len());
        if place == labels.len() {
            labels.push(label);
        }
        places.resize(end, Some(place));
    }
    // Without the words' places in the transcript there are no segments: the
    // labelled words then stand for themselves.
    let pieces = pieces(&result.text, &result.words, &result.segments, &places);
    result.segments = segments(&result.text, &result.words, &pieces.unwrap_or_default());
    result.segment_timestamp_source =
        result.word_timestamp_source.filter(|_| !result.segments.is_empty());
    Ok(())
}

/// The speakers with a label: their name when they are known, and otherwise A
/// for the first to say a word, B for the second and so on.
#[derive(Debug, Default)]
struct Labels {
    names: Vec<(usize, String)>,
    letters: Vec<(usize, String)>,
}

impl Labels {
    fn new(known: Option<&KnownSpeakers>) -> Self {
        let voices = known.map_or(&[][..], |known| &known.voices);
        let names = voices.iter().map(|voice| (voice.channel, voice.name.clone())).collect();
        Self { names, letters: Vec::new() }
    }

    /// The label of `speaker`, whose voice the prints heard as `voice`.
    fn of(&mut self, speaker: usize, voice: Voice<'_>) -> String {
        let label = |labels: &[(usize, String)]| {
            labels.iter().find(|(known, _)| *known == speaker).map(|(_, label)| label.clone())
        };
        let name = match voice {
            Voice::Known(name) => Some(name.to_owned()),
            Voice::Unclear => label(&self.names),
            Voice::Stranger => None,
        };
        name.or_else(|| label(&self.letters)).unwrap_or_else(|| self.letter(speaker))
    }

    /// The first letter nobody has yet, as a known speaker's name may be
    /// one, for `speaker`. Models tell far fewer speakers apart than there
    /// are letters.
    fn letter(&mut self, speaker: usize) -> String {
        let label = (b'A'..=b'Z')
            .map(|letter| char::from(letter).to_string())
            .find(|letter| self.names.iter().chain(&self.letters).all(|(_, label)| label != letter))
            .unwrap_or_else(|| format!("S{}", self.letters.len() + 1));
        self.letters.push((speaker, label.clone()));
        label
    }
}

#[derive(Debug)]
struct Assigned {
    /// The speaker of each word.
    speakers: Vec<usize>,
    /// The first words, whose speakers no later word can change.
    settled: usize,
}

/// The `speakers` who talk in frames of `probabilities`, in their order.
fn talking(probabilities: &[f32], speakers: usize) -> Vec<usize> {
    (0..speakers)
        .filter(|&speaker| {
            probabilities.iter().skip(speaker).step_by(speakers).any(|&p| p > SPEECH)
        })
        .collect()
}

/// The speaker of each word, one of those `talking`: of all sequences the
/// most likely one, with a cost for each change. The words begin `shift`
/// seconds later in `activity`, and follow one of the speaker `before`.
/// `None` when no speaker ever talks.
fn assign(
    words: &[TranscriptionWord],
    shift: f64,
    activity: &SpeakerActivity,
    talking: &[usize],
    before: Option<usize>,
) -> Option<Assigned> {
    let &SpeakerActivity { frame_seconds, speakers, ref probabilities } = activity;
    let frames = probabilities.len().checked_div(speakers).filter(|&frames| frames > 0)?;
    if talking.is_empty() {
        return None;
    }
    // Per word and speaker the cost of the best sequence up to it, and the
    // speaker of the word before in that sequence.
    let mut costs: Vec<f64> = talking
        .iter()
        .map(|&speaker| if before.is_none_or(|before| before == speaker) { 0.0 } else { CHANGE })
        .collect();
    let mut sequences: Vec<Vec<usize>> = Vec::with_capacity(words.len());
    for word in words {
        let first = (((word.start + shift) / frame_seconds) as usize).min(frames - 1);
        let end = (((word.end + shift) / frame_seconds).ceil() as usize).clamp(first + 1, frames);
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
        sequences.push(from);
    }
    let mut place = lowest(&costs);
    let mut assigned = Assigned { speakers: vec![0; words.len()], settled: 0 };
    // The places at a word of the best sequences to each later one: where
    // they meet, whatever follows leaves the words before as they are.
    let mut open: Vec<usize> = (0..talking.len()).collect();
    for (index, from) in sequences.iter().enumerate().rev() {
        if assigned.settled == 0 && open.iter().all(|&other| other == open[0]) {
            assigned.settled = index + 1;
        }
        for other in &mut open {
            *other = from[*other];
        }
        assigned.speakers[index] = talking[place];
        place = from[place];
    }
    Some(assigned)
}

/// The place of the lowest cost, the first of equal ones.
fn lowest(costs: &[f64]) -> usize {
    (1..costs.len()).fold(0, |best, place| if costs[place] < costs[best] { place } else { best })
}

/// Words of one speaker without the end of a segment in between.
#[derive(Debug, Default)]
struct Piece {
    /// Its bytes of the transcript, up to the next piece.
    text: Range<usize>,
    words: Range<usize>,
    speaker: Option<usize>,
    /// It begins where a segment of the model does.
    segment: bool,
}

/// The model's `segments` of `words`, also ended where the speaker changes.
/// `None` when a word is not found in `text`.
fn pieces(
    text: &str,
    words: &[TranscriptionWord],
    segments: &[TranscriptionSegment],
    speakers: &[Option<usize>],
) -> Option<Vec<Piece>> {
    let mut starts = segments.iter().map(|segment| segment.start).peekable();
    let mut at = 0;
    let mut pieces: Vec<Piece> = Vec::new();
    for (index, (word, &speaker)) in words.iter().zip(speakers).enumerate() {
        let begin = at + text[at..].find(&word.text)?;
        at = begin + word.text.len();
        let mut segment = false;
        while starts.next_if(|&start| word.start >= start).is_some() {
            segment = true;
        }
        match pieces.last_mut() {
            Some(piece) if !segment && piece.speaker == speaker => piece.words.end = index + 1,
            last => {
                if let Some(piece) = last {
                    piece.text.end = begin;
                }
                pieces.push(Piece {
                    text: begin..text.len(),
                    words: index..index + 1,
                    speaker,
                    segment,
                });
            }
        }
    }
    Some(pieces)
}

/// The segments of `pieces`, with the speaker of their labelled words.
fn segments(
    text: &str,
    words: &[TranscriptionWord],
    pieces: &[Piece],
) -> Vec<TranscriptionSegment> {
    pieces
        .iter()
        .map(|piece| {
            let words = &words[piece.words.clone()];
            TranscriptionSegment {
                start: words[0].start,
                end: words[words.len() - 1].end,
                text: text[piece.text.clone()].trim_end().to_owned(),
                speaker: words[0].speaker.clone(),
            }
        })
        .collect()
}

/// Speaker labels for the items of a realtime session, one after the other
/// and each while its audio arrives. A speaker keeps their label for the
/// whole session: the diarization model hears the items as one stream.
pub struct LiveSpeakers<'a> {
    stream: Box<dyn LiveDiarization + 'a>,
    rate: u32,
    labels: Labels,
    voices: Option<Voices<'a>>,
    /// Samples pushed and frames decided over all items.
    samples: u64,
    decided: usize,
    item: Item,
}

/// The item being transcribed.
#[derive(Default)]
struct Item {
    /// Where its audio begins in the stream, in seconds.
    start: f64,
    /// From the frame on that holds its beginning.
    activity: SpeakerActivity,
    /// The speakers who talk in it, in their order.
    talking: Vec<usize>,
    /// Its words in the segments returned so far, the end of their text, the
    /// last one's speaker and when that speaker's turn began and ended.
    words: usize,
    text: usize,
    speaker: Option<usize>,
    turn: Range<f64>,
    /// Its latest audio when prints need it, and the samples before.
    audio: Vec<f32>,
    dropped: usize,
}

impl Item {
    /// Appends frames that follow the stream's first `decided` ones, except
    /// those of the items before.
    fn hear(&mut self, heard: &SpeakerActivity, decided: usize) {
        if heard.probabilities.is_empty() {
            return;
        }
        let earlier =
            self.first_frame(heard.frame_seconds).saturating_sub(decided) * heard.speakers;
        self.activity.frame_seconds = heard.frame_seconds;
        self.activity.speakers = heard.speakers;
        let new = heard.probabilities.get(earlier..).unwrap_or_default();
        self.activity.probabilities.extend(new);
        self.talking.extend(talking(new, heard.speakers));
        self.talking.sort_unstable();
        self.talking.dedup();
    }

    /// The stream's frame that holds the item's beginning.
    fn first_frame(&self, frame_seconds: f64) -> usize {
        (self.start / frame_seconds) as usize
    }
}

impl<'a> LiveSpeakers<'a> {
    /// Labels for a session whose audio arrives at `rate` Hz, those of
    /// `known` speakers their names.
    pub fn new(
        models: &'a SpeakerModels,
        rate: u32,
        known: Option<&KnownSpeakers>,
    ) -> Result<Self, String> {
        Ok(Self {
            stream: models.diarizer.live(rate, known.map(|known| &known.heard))?,
            rate,
            labels: Labels::new(known),
            voices: models.voices(known),
            samples: 0,
            decided: 0,
            item: Item::default(),
        })
    }

    /// The samples from here on belong to a new item.
    pub fn begin(&mut self) {
        let start = self.samples as f64 / f64::from(self.rate);
        self.item = Item { start, ..Item::default() };
    }

    /// Appends samples of the item.
    pub fn push(&mut self, samples: &[f32], is_cancelled: &dyn Fn() -> bool) -> Result<(), String> {
        let heard = self.stream.push(samples, is_cancelled)?;
        self.samples += samples.len() as u64;
        self.item.hear(&heard, self.decided);
        self.decided += heard.probabilities.len().checked_div(heard.speakers).unwrap_or(0);
        if self.voices.is_some() {
            let Item { audio, dropped, .. } = &mut self.item;
            audio.extend_from_slice(samples);
            let kept = KEPT * self.rate as usize;
            if audio.len() > 2 * kept {
                *dropped += audio.len() - kept;
                audio.drain(..audio.len() - kept);
            }
        }
        Ok(())
    }

    /// The item's next segments, given its transcript so far with all its
    /// words and the model's segments. While the item is not `finished`, only
    /// those that later words leave as they are. Without anyone who talks
    /// there are none.
    pub fn segments(
        &mut self,
        text: &str,
        (words, segments_of_model): (&[TranscriptionWord], &[TranscriptionSegment]),
        finished: bool,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<TranscriptionSegment>, String> {
        let words = &words[self.item.words.min(words.len())..];
        if words.is_empty() {
            return Ok(Vec::new());
        }
        if finished {
            // The next item's audio decides these frames for good.
            self.item.hear(&self.stream.rest(is_cancelled)?, self.decided);
        }
        let activity = &self.item.activity;
        let shift = self.item.start
            - self.item.first_frame(activity.frame_seconds) as f64 * activity.frame_seconds;
        let ready = if finished {
            words.len()
        } else {
            // The last word may still grow, and the model decides who said a
            // word a little later than the word is recognized.
            let frames = activity.probabilities.len().checked_div(activity.speakers).unwrap_or(0);
            let heard = frames as f64 * activity.frame_seconds - shift;
            words[..words.len() - 1].iter().take_while(|word| word.end <= heard).count()
        };
        let &Item { ref talking, speaker, .. } = &self.item;
        let Some(assigned) = assign(&words[..ready], shift, activity, talking, speaker) else {
            return Ok(Vec::new());
        };
        let settled = if finished { ready } else { assigned.settled };
        let mut speakers = vec![None; words.len()];
        for (speaker, assigned) in speakers.iter_mut().zip(&assigned.speakers[..settled]) {
            *speaker = Some(*assigned);
        }
        let text = text.get(self.item.text..).unwrap_or_default();
        let Some(mut pieces) = pieces(text, words, segments_of_model, &speakers) else {
            return Ok(Vec::new());
        };
        // A piece is complete when the next one begins: with a segment of the
        // model or a word of a known speaker.
        let complete = (0..pieces.len())
            .take_while(|&index| {
                pieces[index].words.end <= settled
                    && pieces
                        .get(index + 1)
                        .map_or(finished, |next| next.segment || next.words.start < settled)
            })
            .count();
        pieces.truncate(complete);
        if let Some(last) = pieces.last() {
            self.item.words += last.words.end;
            self.item.text += last.text.end;
        }
        let mut rows = segments(text, words, &pieces);
        let Item { activity, audio, dropped, speaker: before, turn, .. } = &mut self.item;
        let start = shift + *dropped as f64 / f64::from(self.rate);
        let heard = Heard { activity, samples: audio, rate: self.rate, start };
        for (row, piece) in rows.iter_mut().zip(&pieces) {
            let goes_on = *before == piece.speaker && row.start - turn.end <= PAUSE;
            *turn = if goes_on { turn.start } else { row.start }..row.end;
            *before = piece.speaker;
            let Some(speaker) = piece.speaker else {
                continue;
            };
            let voice = match &self.voices {
                Some(voices) => {
                    let turn = turn.start + shift..turn.end + shift;
                    voices.of(heard, speaker, (turn, PRINTED), is_cancelled)?
                }
                None => Voice::Unclear,
            };
            row.speaker = Some(self.labels.of(speaker, voice));
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gufo_ext_asr::{HeardSpeakers, TranscriptionTimestampSource};

    use super::*;
    use crate::known_speakers::KnownVoice;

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

    /// Labels a result without prints.
    fn label(
        result: &mut TranscriptionResult,
        activity: &SpeakerActivity,
        known: Option<&KnownSpeakers>,
    ) {
        let mut labels = Labels::new(known);
        label_speakers(result, activity, |speaker, _| Ok(labels.of(speaker, Voice::Unclear)))
            .unwrap();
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
        label(&mut result, &activity, None);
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
        label(&mut both, &fading, None);
        assert_eq!(rows(&both), [(0.0, 1.0, "A", "我用"), (1.0, 2.0, "B", "Rust写。")]);
    }

    #[test]
    fn overlapping_speech_stays_with_the_speaker_who_was_talking() {
        let words = vec![word(0.0, 0.5, "a"), word(0.5, 1.0, "b"), word(1.0, 1.5, "c")];
        let mut result = result("a b c", words, &[0.0]);
        label(&mut result, &activity(2, &[&[1], &[0, 1], &[1]]), None);
        assert_eq!(rows(&result), [(0.0, 1.5, "A", "a b c")]);
    }

    #[test]
    fn nothing_is_labelled_without_speech_and_words_stand_alone_without_a_place() {
        let words = vec![word(0.0, 0.5, "a"), word(9.0, 9.5, "b")];
        let mut silent = result("a b", words.clone(), &[0.0]);
        let unchanged = silent.clone();
        label(&mut silent, &activity(2, &[&[], &[]]), None);
        label(&mut silent, &activity(2, &[]), None);
        label(&mut silent, &SpeakerActivity::default(), None);
        assert_eq!(silent, unchanged);

        // The transcript lacks a word, and the second is past the activity.
        let mut other = result("a", words, &[0.0]);
        label(&mut other, &activity(1, &[&[0]]), None);
        assert!(other.segments.is_empty() && other.segment_timestamp_source.is_none());
        assert!(other.words.iter().all(|word| word.speaker.as_deref() == Some("A")));
    }

    /// Known speakers have their names, the others letters nobody has.
    #[test]
    fn known_speakers_have_their_names() {
        let voice = |name: &str, channel| KnownVoice {
            name: name.into(),
            channel,
            speech_seconds: 2.0,
            print: Vec::new(),
        };
        let known = KnownSpeakers {
            id: "spk_1".into(),
            created_at: 0,
            voices: vec![voice("Anna", 1), voice("A", 0)],
            heard: Arc::new(()),
        };
        let words = vec![word(0.0, 0.5, "Ja."), word(0.5, 1.0, "Nein."), word(1.0, 1.5, "Doch.")];
        let mut result = result("Ja. Nein. Doch.", words, &[0.0, 0.5, 1.0]);
        label(&mut result, &activity(3, &[&[2], &[1], &[0]]), Some(&known));
        let labels: Vec<_> = rows(&result).into_iter().map(|row| row.2).collect();
        assert_eq!(labels, ["B", "Anna", "A"]);
    }

    /// A stream at 100 Hz whose samples name who talks, a bit per speaker;
    /// frames of a tenth of a second, each decided a second after its end.
    /// No two probabilities are equal, so that no two sequences are.
    #[derive(Default)]
    struct Stream {
        samples: Vec<f32>,
        decided: usize,
    }

    const RATE: u32 = 100;
    /// Samples of a frame, and frames of a word.
    const FRAME: usize = 10;
    const WORD: usize = 5;

    impl Stream {
        fn from(&self, first: usize, end: usize) -> SpeakerActivity {
            let frames =
                self.samples.as_chunks::<FRAME>().0.iter().enumerate().take(end).skip(first);
            let probability = |frame: usize, speaker: usize, talks: bool| {
                let vary = ((frame * 3 + speaker) as f32 * 0.618_034).fract();
                if talks { 0.6 + 0.35 * vary } else { 0.02 + 0.02 * vary }
            };
            let probabilities = frames.flat_map(|(index, frame)| {
                let bits = frame[FRAME / 2] as u32;
                [0, 1, 2].map(|speaker| probability(index, speaker, bits >> speaker & 1 == 1))
            });
            SpeakerActivity {
                frame_seconds: 0.1,
                speakers: 3,
                probabilities: probabilities.collect(),
            }
        }
    }

    impl LiveDiarization for Stream {
        fn push(
            &mut self,
            samples: &[f32],
            is_cancelled: &dyn Fn() -> bool,
        ) -> Result<SpeakerActivity, String> {
            if is_cancelled() {
                return Err("cancelled".into());
            }
            self.samples.extend_from_slice(samples);
            let end = (self.samples.len() / FRAME).saturating_sub(10).max(self.decided);
            let first = std::mem::replace(&mut self.decided, end);
            Ok(self.from(first, end))
        }

        fn rest(&self, _: &dyn Fn() -> bool) -> Result<SpeakerActivity, String> {
            Ok(self.from(self.decided, usize::MAX))
        }
    }

    struct Streams;

    fn models() -> SpeakerModels {
        SpeakerModels { diarizer: Box::new(Streams), prints: None }
    }

    impl Diarizer for Streams {
        fn model_id(&self) -> &str {
            "stream"
        }

        fn diarize(
            &self,
            _: &[f32],
            _: Option<&HeardSpeakers>,
            _: &dyn Fn() -> bool,
        ) -> Result<SpeakerActivity, String> {
            Err("only live".into())
        }

        fn hear(
            &self,
            _: &[f32],
            _: &dyn Fn() -> bool,
        ) -> Result<(SpeakerActivity, HeardSpeakers), String> {
            Err("only live".into())
        }

        fn live(
            &self,
            rate: u32,
            _: Option<&HeardSpeakers>,
        ) -> Result<Box<dyn LiveDiarization + '_>, String> {
            assert_eq!(rate, RATE);
            Ok(Box::new(Stream::default()))
        }
    }

    /// An item: half a second of audio per word, a speaker each; a word that
    /// ends with a full stop ends a sentence.
    fn item(words: &[(&str, u32)]) -> (Vec<f32>, TranscriptionResult) {
        let audio = words.iter().flat_map(|&(_, bits)| [bits as f32; WORD * FRAME]).collect();
        let place = |index: usize| index as f64 * 0.5;
        let timed: Vec<_> = (0..words.len())
            .map(|index| word(place(index), place(index + 1), words[index].0))
            .collect();
        let sentences =
            (0..words.len()).filter(|&index| index == 0 || words[index - 1].0.ends_with('.'));
        let text = words.iter().map(|(text, _)| *text).collect::<Vec<_>>().join(" ");
        let starts: Vec<f64> = sentences.map(place).collect();
        (audio, result(&text, timed, &starts))
    }

    /// The item with its first `words`, as a live transcription reports it.
    fn first_words(result: &TranscriptionResult, words: usize) -> TranscriptionResult {
        let texts: Vec<&str> = result.words[..words].iter().map(|w| w.text.as_str()).collect();
        let end = result.words[..words].last().map_or(0.0, |word| word.end);
        TranscriptionResult {
            text: texts.join(" "),
            words: result.words[..words].to_vec(),
            segments: result.segments.iter().filter(|s| s.start < end).cloned().collect(),
            ..result.clone()
        }
    }

    /// Transcribes an item live, a word recognized with its audio, and
    /// returns its segments with the words there were when each came.
    fn live(
        speakers: &mut LiveSpeakers<'_>,
        words: &[(&str, u32)],
    ) -> Vec<(usize, TranscriptionSegment)> {
        let (audio, result) = item(words);
        let mut rows = Vec::new();
        speakers.begin();
        for (index, samples) in audio.chunks(WORD * FRAME).enumerate() {
            speakers.push(samples, &|| false).unwrap();
            let now = first_words(&result, index + 1);
            let timed = (&now.words[..], &now.segments[..]);
            let next = speakers.segments(&now.text, timed, false, &|| false).unwrap();
            rows.extend(next.into_iter().map(|row| (index + 1, row)));
        }
        let timed = (&result.words[..], &result.segments[..]);
        let last = speakers.segments(&result.text, timed, true, &|| false).unwrap();
        rows.extend(last.into_iter().map(|row| (0, row)));
        rows
    }

    #[test]
    fn live_segments_come_once_nothing_can_change_them() {
        let models = models();
        let mut speakers = LiveSpeakers::new(&models, RATE, None).unwrap();
        let words = [("Kommst", 4), ("du.", 4), ("Ja", 1), ("gleich", 1), ("gut", 4), ("dann", 4)];
        let rows = live(&mut speakers, &words);
        let brief: Vec<_> = rows
            .iter()
            .map(|(words, row)| (*words, row.speaker.as_deref().unwrap(), row.text.as_str()))
            .collect();
        // "du." ends at 1.0 s and is decided at 2.0 s, with the fourth word.
        // The change after "gleich" stands once "dann" is decided, a word
        // after "gut", with the eighth. The finish (0) needs no more audio.
        assert_eq!(brief, [(4, "A", "Kommst du."), (0, "B", "Ja gleich"), (0, "A", "gut dann")]);
        assert_eq!((rows[1].1.start, rows[1].1.end), (1.0, 2.0));
        let words = [words.as_slice(), &[("bis", 4), ("morgen", 4)]].concat();
        let mut speakers = LiveSpeakers::new(&models, RATE, None).unwrap();
        let came: Vec<usize> =
            live(&mut speakers, &words).iter().map(|(words, _)| *words).collect();
        assert_eq!(came, [4, 8, 0]);
    }

    #[test]
    fn speakers_keep_their_label_over_the_items_of_a_session() {
        let models = models();
        let mut speakers = LiveSpeakers::new(&models, RATE, None).unwrap();
        let said = |rows: Vec<(usize, TranscriptionSegment)>| -> Vec<(String, f64, String)> {
            rows.into_iter().map(|(_, row)| (row.speaker.unwrap(), row.start, row.text)).collect()
        };
        assert_eq!(said(live(&mut speakers, &[("eins", 2)])), [("A".into(), 0.0, "eins".into())]);
        // An item that ends inside a frame: the next begins there.
        speakers.push(&[0.0; 3], &|| false).unwrap();
        let rows = said(live(&mut speakers, &[("zwei.", 1), ("drei", 1), ("vier", 2)]));
        assert_eq!(
            rows,
            [
                ("B".into(), 0.0, "zwei.".into()),
                ("B".into(), 0.5, "drei".into()),
                ("A".into(), 1.0, "vier".into())
            ]
        );
        // Nobody talks: no segments, whatever the text says.
        assert!(live(&mut speakers, &[("hm", 0), ("hm", 0)]).is_empty());
        assert!(live(&mut speakers, &[]).is_empty());
        assert!(speakers.push(&[0.0], &|| true).is_err());
    }

    /// Prints of voices that are the amplitude of their samples.
    struct Amplitudes;

    impl SpeakerPrints for Amplitudes {
        fn model_id(&self) -> &str {
            "amplitudes"
        }

        fn same_voice(&self) -> f32 {
            0.4
        }

        fn print(&self, pcm16k: &[f32], _: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
            let voice = pcm16k[pcm16k.len() / 2].round() as usize;
            Ok((0..5).map(|other| if other == voice { 1.0 } else { 0.0 }).collect())
        }
    }

    /// The diarization model has Anna's voice on another channel than the one
    /// she was learned with, which a stranger has instead.
    #[test]
    fn prints_name_the_speakers_of_live_segments() {
        let models = SpeakerModels { prints: Some(Box::new(Amplitudes)), ..models() };
        let known = KnownSpeakers {
            id: "spk_1".into(),
            created_at: 0,
            voices: vec![KnownVoice {
                name: "Anna".into(),
                channel: 0,
                speech_seconds: 2.0,
                print: vec![0.0, 0.0, 1.0, 0.0, 0.0],
            }],
            heard: Arc::new(()),
        };
        let mut speakers = LiveSpeakers::new(&models, RATE, Some(&known)).unwrap();
        let mut said = |words: &[(&str, u32)]| -> Vec<String> {
            live(&mut speakers, words).into_iter().map(|(_, row)| row.speaker.unwrap()).collect()
        };
        assert_eq!(said(&[("eins", 1), ("zwei.", 1), ("drei", 2)]), ["A", "Anna"]);
        // An item so long that its first audio is dropped before its end.
        let mut long = vec![("so", 1); 4 * KEPT];
        long.extend([("ja", 2); 4]);
        assert_eq!(said(&long), ["A", "Anna"]);
        assert_eq!(said(&[("eins", 4), ("zwei", 2)]), ["B", "Anna"]);
    }

    #[test]
    fn live_labels_are_those_of_the_whole_item() {
        let mut random = 11u32;
        let mut next = |below: u32| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (random >> 16) % below
        };
        let models = models();
        let names = ["ja", "nein.", "gut", "so.", "eben"];
        for _ in 0..200 {
            // Up to three talk at once. A word nobody says could go to a
            // speaker only heard later, whom a live session does not know.
            let words: Vec<(&str, u32)> =
                (0..next(30) + 1).map(|_| (names[next(5) as usize], next(7) + 1)).collect();
            let (audio, mut whole) = item(&words);
            let activity = Stream { samples: audio, decided: 0 }.from(0, usize::MAX);
            label(&mut whole, &activity, None);
            let mut speakers = LiveSpeakers::new(&models, RATE, None).unwrap();
            let rows: Vec<_> =
                live(&mut speakers, &words).into_iter().map(|(_, row)| row).collect();
            assert_eq!(rows, whole.segments, "{words:?}");
        }
    }
}
