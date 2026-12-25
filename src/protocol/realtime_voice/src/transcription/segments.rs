//! Sessions of a host with a diarization model:
//! `conversation.item.input_audio_transcription.segment` events tell what a
//! speaker said within an item, and `speakers.clear` forgets the speakers
//! heard. Only in rusty-gufo; Gufo's sessions report no speakers.

use gufo_json::{Number, Value};

use super::{Host, Session, Step, event, text};
use crate::session::num_i64;

/// A segment of an item's transcript.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Segment {
    pub id: String,
    pub speaker: String,
    pub text: String,
    /// Seconds from the beginning of the item's audio.
    pub start: f64,
    pub end: f64,
}

/// Whom a session knows after `speakers.clear`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Known<'a> {
    /// Those it knew before anyone talked.
    Same,
    /// Nobody.
    Nobody,
    /// The speakers of this set.
    Set(&'a str),
}

/// The error of `speakers.clear` without a diarization model.
pub const NO_SPEAKERS: &str = "the session has no diarization model";

impl<H: Host> Session<H> {
    /// Forgets the speakers heard, from the next item on, and reports the set
    /// of those the session knows then.
    pub(super) fn clear_speakers(&self, known: Option<&Value>) -> Step {
        let known = match known {
            None => Known::Same,
            Some(Value::Null) => Known::Nobody,
            Some(Value::String(set)) => Known::Set(set),
            Some(_) => return Err("known_speakers must be a string or null".into()),
        };
        let set = self.host.clear_speakers(known)?;
        let set = set.map_or(Value::Null, text);
        self.send(event("speakers.cleared", [("known_speakers", set)]))
    }

    /// Sends the segments the last runner call completed.
    pub(super) fn send_segments(&self, item: &str) -> Step {
        let seconds = |time| Value::Number(Number::new(time).expect("a time is finite"));
        for segment in self.host.segments() {
            self.send(event(
                "conversation.item.input_audio_transcription.segment",
                [
                    ("item_id", text(item)),
                    ("content_index", num_i64(0)),
                    ("id", text(segment.id)),
                    ("speaker", text(segment.speaker)),
                    ("text", text(segment.text)),
                    ("start", seconds(segment.start)),
                    ("end", seconds(segment.end)),
                ],
            ))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::super::ffi::{GufoRealtimeVadEvent, RunFailure, Transcription, TranscriptionHost};
    use super::{Known, Segment};

    /// A host whose every runner call completes the next of `segments`; the
    /// second live stream fails.
    #[derive(Default)]
    struct Host {
        sent: Rc<RefCell<Vec<String>>>,
        segments: RefCell<Vec<Segment>>,
        ready: RefCell<Vec<Segment>>,
        opened: RefCell<usize>,
        delays: Rc<RefCell<Vec<String>>>,
    }

    impl Host {
        fn complete(&self) {
            self.ready.borrow_mut().extend(self.segments.borrow_mut().pop());
        }
    }

    impl TranscriptionHost for Host {
        type Live = usize;
        type Vad = ();

        fn send_text(&self, text: &str) -> bool {
            self.sent.borrow_mut().push(text.to_string());
            true
        }

        fn cancelled(&self) -> bool {
            false
        }

        fn serves_model(&self, _: &str) -> bool {
            true
        }

        fn log_info(&self, _: &str) {}

        fn transcribe(
            &self,
            _: &[u8],
            _: &str,
            _: &str,
            _: &mut dyn FnMut(&[u8]) -> bool,
        ) -> (Result<String, RunFailure>, usize, usize) {
            self.complete();
            (Ok("c".to_string()), 1, 0)
        }

        fn live_open(&self, _: &str) -> Result<usize, String> {
            *self.opened.borrow_mut() += 1;
            Ok(*self.opened.borrow())
        }

        fn live_push(
            &self,
            live: &mut usize,
            _: &[f32],
            on_text: &mut dyn FnMut(&[u8]) -> bool,
        ) -> Result<(), RunFailure> {
            assert!(on_text(b"a"));
            if *live == 2 {
                return Err(RunFailure::Failed("lost".into()));
            }
            self.complete();
            Ok(())
        }

        fn live_finish(
            &self,
            _: &mut usize,
            _: &mut dyn FnMut(&[u8]) -> bool,
        ) -> Result<String, RunFailure> {
            self.complete();
            Ok("a b".to_string())
        }

        fn vad_open(&self, _: f64, _: i32) -> Result<(), String> {
            Ok(())
        }

        fn vad_push(&self, _: &mut (), _: &[f32], _: &mut Vec<GufoRealtimeVadEvent>) -> bool {
            true
        }

        fn segments(&self) -> Vec<Segment> {
            std::mem::take(&mut self.ready.borrow_mut())
        }

        fn set_delay(&self, delay: &str) -> Result<(), String> {
            self.delays.borrow_mut().push(delay.into());
            if delay == "high" { Ok(()) } else { Err("no such delay".into()) }
        }

        fn clear_speakers(&self, known: Known<'_>) -> Result<Option<String>, String> {
            match known {
                Known::Same => Ok(Some("first".into())),
                Known::Nobody => Ok(None),
                Known::Set("second") => Ok(Some("second".into())),
                Known::Set(_) => Err("no such set".into()),
            }
        }
    }

    fn segment(id: &str, speaker: &str, text: &str, start: f64, end: f64) -> Segment {
        Segment { id: id.into(), speaker: speaker.into(), text: text.into(), start, end }
    }

    #[test]
    fn segments_follow_their_text_and_precede_the_transcript() {
        let host = Host::default();
        let sent = host.sent.clone();
        *host.segments.borrow_mut() = vec![
            segment("seg_2", "A", "c", 0.0, 0.5),
            segment("seg_1", "B", "b", 1.5, 2.25),
            segment("seg_0", "A", "a", 0.08, 1.0),
        ];
        let mut session = Transcription::new("r".into(), "asr".into(), true, host);
        let append =
            format!(r#"{{"type":"input_audio_buffer.append","audio":"{}"}}"#, "A".repeat(6400));
        let commit = r#"{"type":"input_audio_buffer.commit"}"#;
        let german = r#"{"type":"session.update","session":{"audio":{"input":{"transcription":{"language":"de"}}}}}"#;
        let mut run = |events: &[&str]| -> Vec<String> {
            sent.borrow_mut().clear();
            for event in events {
                assert!(session.handle(event.as_bytes()));
            }
            let prefix = "conversation.item.input_audio_transcription.";
            let sent = sent.borrow();
            sent.iter().filter(|event| event.contains(prefix)).cloned().collect()
        };
        let live = run(&[&append, commit]);
        let kinds = ["delta", "segment", "segment", "completed"];
        assert_eq!(live.len(), kinds.len(), "{live:?}");
        for (event, kind) in live.iter().zip(kinds) {
            assert!(event.contains(&format!("transcription.{kind}\"")), "{event}");
        }
        assert_eq!(
            live[1],
            r#"{"type":"conversation.item.input_audio_transcription.segment","item_id":"item_r_1","content_index":0,"id":"seg_0","speaker":"A","text":"a","start":0.08,"end":1,"event_id":"event_r_2"}"#
        );
        assert!(live[2].contains(r#""item_id":"item_r_1""#) && live[2].contains(r#""end":2.25"#));
        // A stream that fails completes nothing.
        let failed = run(&[&append]);
        assert_eq!(failed.len(), 1, "{failed:?}");
        // An item transcribed after its commit has its segments then.
        let buffered = run(&[german, &append, commit]);
        assert_eq!(buffered.len(), 2, "{buffered:?}");
        assert!(buffered[0].contains(r#""id":"seg_2","speaker":"A""#), "{buffered:?}");
        assert!(buffered[1].contains("transcription.completed"));
    }

    /// The delay belongs to the configuration a session reports; a refused
    /// one changes nothing.
    #[test]
    fn a_session_chooses_its_delay() {
        let host = Host::default();
        let (sent, delays) = (host.sent.clone(), host.delays.clone());
        let mut session = Transcription::new("r".into(), "asr".into(), true, host);
        let mut update = |transcription: &str| -> String {
            let event = format!(
                r#"{{"type":"session.update","session":{{"audio":{{"input":{{"transcription":{transcription}}}}}}}}}"#
            );
            assert!(session.handle(event.as_bytes()));
            sent.borrow_mut().pop().expect("an answer")
        };
        let high = update(r#"{"delay":"high"}"#);
        assert!(high.contains(r#""transcription":{"model":"asr","delay":"high"}"#), "{high}");
        assert!(update(r#"{"delay":"x","language":"de"}"#).contains("no such delay"));
        assert!(update(r#"{"delay":1}"#).contains("delay must be a string"));
        // A session that names none keeps its own, and the host is not asked.
        let english = update(r#"{"language":"en"}"#);
        assert!(english.contains(r#"{"model":"asr","delay":"high","language":"en"}"#), "{english}");
        assert_eq!(*delays.borrow(), ["high", "x"]);
    }

    #[test]
    fn speakers_are_cleared_on_request() {
        let host = Host::default();
        let sent = host.sent.clone();
        let mut session = Transcription::new("r".into(), "asr".into(), true, host);
        let mut answer = |members: &str| -> String {
            let event = format!(r#"{{"type":"speakers.clear"{members}}}"#);
            assert!(session.handle(event.as_bytes()));
            sent.borrow_mut().pop().expect("an answer")
        };
        for (members, set) in [
            ("", r#""first""#),
            (r#","known_speakers":"second""#, r#""second""#),
            (r#","known_speakers":null"#, "null"),
        ] {
            let cleared = format!(r#"{{"type":"speakers.cleared","known_speakers":{set},"#);
            let answer = answer(members);
            assert!(answer.starts_with(&cleared), "{answer}");
        }
        for (members, message) in [
            (r#","known_speakers":"third""#, "no such set"),
            (r#","known_speakers":["x"]"#, "known_speakers must be a string or null"),
            (r#","x":1"#, "unsupported transcription field: x"),
        ] {
            let answer = answer(members);
            assert!(answer.contains(message) && answer.contains(r#""type":"error""#), "{answer}");
        }
    }
}
