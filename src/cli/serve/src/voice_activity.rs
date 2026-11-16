//! Server turn detection of realtime sessions (`voice_activity.hpp`):
//! OpenAI Realtime's `server_vad` settings and an energy voice activity
//! detector. Gufo's guard for a reply still playing on the client serves
//! only spoken conversations, which this server does not hold.

use gufo_core::json::Value;

/// OpenAI Realtime `server_vad` settings (`VadSettings`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadSettings {
    /// 0 (most sensitive) to 1: the level above the noise floor that counts
    /// as speech, from 6 dB to 30 dB.
    pub threshold: f64,
    pub prefix_padding_ms: i32,
    pub silence_duration_ms: i32,
    pub create_response: bool,
    pub interrupt_response: bool,
}

impl Default for VadSettings {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 500,
            create_response: true,
            interrupt_response: true,
        }
    }
}

/// A change of speech (`VoiceActivity::Event`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VadEvent {
    /// Speech started (true) or stopped (false).
    pub start: bool,
    /// Stream sample where speech started (its first voiced frame) or where
    /// the turn ends (after the trailing silence).
    pub sample: u64,
    /// Its offset in the pushed piece (0 when it lies in an earlier piece).
    pub offset: usize,
    /// Voiced audio of a stopped turn; below [`MIN_SPEECH_MS`] it was noise.
    pub voiced_ms: i32,
}

/// Turns with less voiced audio are noise (`kMinSpeechMs`).
pub const MIN_SPEECH_MS: i32 = 200;
/// Voiced frames that start speech (`kStartFrames`).
const START_FRAMES: i32 = 5;
/// Frames quieter than this are never voiced, in dBFS (`kSilenceDb`).
const SILENCE_DB: f64 = -50.0;
/// Frame levels of the noise floor: three seconds.
const LEVELS: usize = 150;

/// Energy voice activity (`VoiceActivity`): 20 ms frames are voiced when
/// their level is above -50 dBFS and above the noise floor (the 10th
/// percentile of the last three seconds; speech always has pauses) by the
/// threshold margin. Speech starts after 100 ms of voiced frames and stops
/// after `silence_duration_ms` without one; a turn with less than
/// [`MIN_SPEECH_MS`] of voiced frames is noise.
#[derive(Debug, Clone)]
pub struct VoiceActivity {
    settings: VadSettings,
    frame: usize,
    silence_frames: i32,
    margin_db: f64,
    energy: f64,
    /// Three seconds of frame levels.
    levels: [f64; LEVELS],
    filled: usize,
    next: usize,
    position: u64,
    run: i32,
    quiet: i32,
    voiced: i32,
    speaking: bool,
}

impl VoiceActivity {
    pub fn new(settings: VadSettings, rate: u32) -> Self {
        Self {
            settings,
            frame: (rate / 50) as usize,
            silence_frames: (settings.silence_duration_ms / 20).max(1),
            margin_db: 6.0 + 24.0 * settings.threshold.clamp(0.0, 1.0),
            energy: 0.0,
            levels: [0.0; LEVELS],
            filled: 0,
            next: 0,
            position: 0,
            run: 0,
            quiet: 0,
            voiced: 0,
            speaking: false,
        }
    }

    pub fn speaking(&self) -> bool {
        self.speaking
    }

    pub fn settings(&self) -> &VadSettings {
        &self.settings
    }

    /// The changes of speech within `samples`.
    pub fn push(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        let mut events = Vec::new();
        for (i, &sample) in samples.iter().enumerate() {
            self.energy += f64::from(sample) * f64::from(sample);
            self.filled += 1;
            if self.filled < self.frame {
                continue;
            }
            self.end_frame(i + 1, &mut events);
            self.filled = 0;
            self.energy = 0.0;
        }
        self.position += samples.len() as u64;
        events
    }

    /// Classifies the frame that ends at `end` within the pushed piece.
    fn end_frame(&mut self, end: usize, events: &mut Vec<VadEvent>) {
        let level = 10.0 * (self.energy / self.frame as f64 + 1e-12).log10(); // dBFS
        self.levels[self.next % LEVELS] = level;
        self.next += 1;
        let filled = self.next.min(LEVELS);
        let mut sorted = self.levels;
        let (_, floor, _) = sorted[..filled].select_nth_unstable_by(filled / 10, f64::total_cmp);
        let floor = *floor;
        let voiced = level > SILENCE_DB && level > floor + self.margin_db;
        let at = self.position + end as u64;
        if !self.speaking {
            self.run = if voiced { self.run + 1 } else { 0 };
            if self.run >= START_FRAMES {
                self.speaking = true;
                self.quiet = 0;
                self.voiced = self.run;
                let start = at - self.run as u64 * self.frame as u64;
                events.push(VadEvent {
                    start: true,
                    sample: start,
                    offset: if start > self.position {
                        (start - self.position) as usize
                    } else {
                        0
                    },
                    voiced_ms: 0,
                });
            }
            return;
        }
        self.quiet = if voiced { 0 } else { self.quiet + 1 };
        self.voiced += i32::from(voiced);
        if self.quiet >= self.silence_frames {
            self.speaking = false;
            self.run = 0;
            events.push(VadEvent {
                start: false,
                sample: at,
                offset: end,
                voiced_ms: self.voiced * 20,
            });
        }
    }
}

/// Reads a Realtime `turn_detection` value (`ParseTurnDetection`): null
/// (the client commits turns) or `{"type": "server_vad", threshold,
/// prefix_padding_ms, silence_duration_ms, create_response,
/// interrupt_response}`.
pub fn parse_turn_detection(value: &Value) -> Result<Option<VadSettings>, String> {
    if value.is_null() {
        return Ok(None);
    }
    if !value.is_object() {
        return Err("turn_detection must be null or an object".into());
    }
    let mut settings = VadSettings::default();
    for (name, field) in value.members() {
        match name.as_str() {
            "type" => {
                if !field.is_string() || field.str() != "server_vad" {
                    return Err(
                        "turn_detection.type must be server_vad (semantic_vad is not supported)"
                            .into(),
                    );
                }
            }
            "threshold" => {
                let threshold = field.as_double(0.0);
                if !field.is_number() || !(0.0..=1.0).contains(&threshold) {
                    return Err("turn_detection.threshold is in [0, 1]".into());
                }
                settings.threshold = threshold;
            }
            "prefix_padding_ms" | "silence_duration_ms" => {
                let ms = field.as_double(0.0);
                if !field.is_number() || !(0.0..=10000.0).contains(&ms) || ms != ms.floor() {
                    return Err(format!("turn_detection.{name} is an integer in [0, 10000]"));
                }
                if name == "prefix_padding_ms" {
                    settings.prefix_padding_ms = ms as i32;
                } else {
                    settings.silence_duration_ms = ms as i32;
                }
            }
            "create_response" | "interrupt_response" => {
                if !field.is_bool() {
                    return Err(format!("turn_detection.{name} must be a boolean"));
                }
                if name == "create_response" {
                    settings.create_response = field.as_bool(false);
                } else {
                    settings.interrupt_response = field.as_bool(false);
                }
            }
            "idle_timeout_ms" if field.is_null() => {}
            _ => return Err(format!("unsupported turn_detection field: {name}")),
        }
    }
    if value.find("type").is_none() {
        return Err("turn_detection needs type server_vad".into());
    }
    Ok(Some(settings))
}

/// The session's view of the turn detection settings
/// (`TurnDetectionJson`).
pub fn turn_detection_json(vad: Option<&VadSettings>) -> Value {
    let Some(vad) = vad else {
        return Value::Null;
    };
    Value::object()
        .with("type", "server_vad")
        .with("threshold", vad.threshold)
        .with("prefix_padding_ms", vad.prefix_padding_ms)
        .with("silence_duration_ms", vad.silence_duration_ms)
        .with("create_response", vad.create_response)
        .with("interrupt_response", vad.interrupt_response)
}
