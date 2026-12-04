//! Compares the speech handler, whose body the Rust decoder
//! (gufo-speech-request) reads, with a frozen copy of the handler it replaced
//! (`audio_tts_api_reference`), as Gufo 0.39.0's
//! tests/serving/api/speech_request_test.cpp does. Each body runs on both,
//! through `POST /v1/audio/speech` and `validate_audio_tts_request`, each with
//! its own service and recording runner under the same settings; the
//! responses (status, reason, headers, body, logs, streamed bytes) and the
//! synthesis request each runner received must match. Bodies come from a
//! seeded grid of members, valid ones built for a setting, fixed edge bodies,
//! tree mutations and byte edits. The crate's tests cover the decoder's own
//! edges.

#![allow(clippy::unwrap_used)]

mod audio_tts_api_reference;
mod body_mutations;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gufo_serve::audio_stream::encode_audio_base64;
use gufo_serve::audio_tts_api::{handle_audio_tts_api_request, validate_audio_tts_request};
use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::tts_model::{
    AudioBuffer, ConditioningCapabilities, ConditioningMode, ModelVariant, SynthesisRequest,
    SynthesisResult,
};
use gufo_serve::tts_service::{TtsService, TtsServiceOptions, TtsVoicePreset};

use body_mutations::{Dimension, Random, join, printable, put};

fn bits(value: f32) -> String {
    value.to_bits().to_string()
}

fn record(request: &SynthesisRequest) -> String {
    let mut out = String::new();
    put(&mut out, "text", &request.text);
    put(&mut out, "speaker", &request.speaker);
    put(&mut out, "language", &request.language);
    put(&mut out, "instruct", &request.instruct);
    let audio = &request.reference_audio;
    out.push_str(&format!("reference={}/{}:", audio.sample_rate, audio.channels));
    for &sample in &audio.samples {
        out.push_str(&bits(sample));
        out.push(',');
    }
    out.push(';');
    put(&mut out, "reference_text", &request.reference_text);
    let s = &request.sampling;
    out.push_str(&format!(
        "embedding_only={};max_new_tokens={};sample={};seed={};top_k={};temperature={};\
         top_p={};predictor_sample={};predictor_top_k={};predictor_temperature={};\
         predictor_top_p={};repetition_penalty={};\n",
        u8::from(request.speaker_embedding_only),
        request.max_new_tokens,
        u8::from(s.sample),
        s.seed,
        s.top_k,
        bits(s.temperature),
        bits(s.top_p),
        u8::from(s.predictor_sample),
        s.predictor_top_k,
        bits(s.predictor_temperature),
        bits(s.predictor_top_p),
        bits(s.repetition_penalty)
    ));
    out
}

/// A service whose runner records the whole synthesis request and returns
/// eight fixed samples, streaming them when asked.
struct Side {
    received: Arc<Mutex<String>>,
    service: Arc<TtsService>,
}

impl Side {
    fn new(mut options: TtsServiceOptions) -> Self {
        let received = Arc::new(Mutex::new(String::new()));
        let recorder = received.clone();
        options.runner = Some(Box::new(move |request, on_audio, _| {
            recorder.lock().unwrap().push_str(&record(request));
            let samples = vec![0.0f32, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4];
            if let Some(on_audio) = on_audio {
                on_audio(&samples);
            }
            Ok(SynthesisResult {
                sample_rate: 24000,
                code_groups: 16,
                codes: vec![7; 32],
                sample_count: samples.len(),
                samples,
            })
        }));
        Self { received, service: Arc::new(TtsService::new(options)) }
    }
}

/// Wall time differs between runs.
fn normalize(log: &str) -> String {
    const KEY: &str = "synthesis_ms=";
    let mut out = String::new();
    let mut rest = log;
    while let Some(at) = rest.find(KEY) {
        let after = &rest[at + KEY.len()..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        out.push_str(&rest[..at + KEY.len()]);
        if digits == 0 {
            rest = after;
            continue;
        }
        out.push('N');
        rest = &after[digits..];
    }
    out + rest
}

fn describe(mut response: HttpResponse) -> String {
    let mut out = format!("{} {}\n", response.status, response.reason);
    for (name, value) in &response.headers {
        out.push_str(&format!("{name}: {value}\n"));
    }
    put(&mut out, "body", &String::from_utf8_lossy(&response.body));
    put(&mut out, "log", &normalize(&response.log_details));
    if let Some(body) = response.streaming_body.take() {
        let mut written = Vec::new();
        let mut write = |bytes: &[u8]| {
            written.extend_from_slice(bytes);
            true
        };
        if let Err(error) = body(&mut write) {
            out.push_str(&format!("stream failed: {};", error.message()));
        }
        put(&mut out, "stream", &String::from_utf8_lossy(&written));
    }
    if let Some(log) = &response.stream_log {
        let log = log.lock().unwrap();
        put(&mut out, "stream_log", &normalize(&log.details));
        put(&mut out, "stream_error", &log.error_code);
        out.push_str(&format!("error_event={};", u8::from(log.error_event_sent)));
    }
    out
}

fn run(side: &Side, rust: bool, request: &HttpRequest) -> String {
    side.received.lock().unwrap().clear();
    let handled = if rust {
        handle_audio_tts_api_request(request, &side.service)
    } else {
        audio_tts_api_reference::handle_audio_tts_api_request(request, &side.service)
    };
    let result = match handled {
        Ok(response) => {
            let validated = if rust {
                validate_audio_tts_request(request, &side.service)
            } else {
                audio_tts_api_reference::validate_audio_tts_request(request, &side.service)
            };
            describe(response) + "\nvalidate:" + &describe(validated)
        }
        Err(error) => format!("exception: {}", error.message()),
    };
    result + &side.received.lock().unwrap()
}

// ---------------------------------------------------------------------------
// Settings.

fn wav(channels: u16) -> Vec<u8> {
    let mut out = b"RIFF".to_vec();
    let data = 8u32;
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&16000u32.to_le_bytes());
    out.extend_from_slice(&(16000u32 * u32::from(channels) * 2).to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for sample in [0x0000u16, 0x4000, 0xC000, 0x7FFF] {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

struct Setting {
    name: &'static str,
    reference: Side,
    rust: Side,
}

fn options(
    conditioning: ConditioningCapabilities,
    voices: &[&str],
    presets: BTreeMap<String, TtsVoicePreset>,
) -> TtsServiceOptions {
    TtsServiceOptions {
        native_context_tokens: 4096,
        validate_model: false,
        sample_rate: 24000,
        variant: ModelVariant::CustomVoice,
        conditioning: Some(conditioning),
        model_id: "qwen3-tts-test".into(),
        model_aliases: vec!["alias".into()],
        voices: voices.iter().map(|voice| (*voice).to_owned()).collect(),
        voice_presets: presets,
        ..TtsServiceOptions::default()
    }
}

/// Each setting's service options.
fn setting_options() -> Vec<(&'static str, TtsServiceOptions)> {
    let audio = AudioBuffer { sample_rate: 16000, channels: 1, samples: vec![0.25, -0.25, 0.5] };
    let presets = BTreeMap::from([
        (
            "it".to_owned(),
            TtsVoicePreset {
                reference_audio: audio.clone(),
                reference_text: "ciao".into(),
                speaker_embedding_only: false,
                language: "italian".into(),
            },
        ),
        (
            "emb".to_owned(),
            TtsVoicePreset {
                reference_audio: audio,
                reference_text: String::new(),
                speaker_embedding_only: true,
                language: String::new(),
            },
        ),
    ]);
    let hybrid = ConditioningCapabilities {
        unconditioned: true,
        require_voice: false,
        default_voice: "missing".into(),
        reference_audio: ConditioningMode::Optional,
        reference_presets: false,
        instructions: ConditioningMode::Unsupported,
    };
    let defaults = ConditioningCapabilities::for_variant;
    let italian = BTreeMap::from([("it".to_owned(), presets["it"].clone())]);
    vec![
        (
            "custom",
            options(defaults(ModelVariant::CustomVoice), &["vivian", "ryan"], BTreeMap::new()),
        ),
        ("design", options(defaults(ModelVariant::VoiceDesign), &[], BTreeMap::new())),
        ("base", options(defaults(ModelVariant::Base), &[], presets)),
        ("hybrid", options(hybrid.clone(), &["zeta", "alpha"], BTreeMap::new())),
        ("no-voices", options(defaults(ModelVariant::CustomVoice), &[], BTreeMap::new())),
        ("unsupported-preset", options(hybrid, &["alpha", "it"], italian)),
    ]
}

fn settings() -> Vec<Setting> {
    setting_options()
        .into_iter()
        .zip(setting_options())
        .map(|((name, reference), (_, rust))| Setting {
            name,
            reference: Side::new(reference),
            rust: Side::new(rust),
        })
        .collect()
}

/// The grid runs under the first four settings; edge bodies under all.
const GRID_SETTINGS: usize = 4;

struct Comparison {
    settings: Vec<Setting>,
    /// Cases and accepted cases per setting.
    cases: Vec<(usize, usize)>,
    failures: usize,
}

impl Comparison {
    fn compare(&mut self, body: &[u8], index: usize) {
        let setting = &self.settings[index];
        let request = HttpRequest {
            method: "POST".into(),
            path: "/v1/audio/speech".into(),
            body: body.to_vec(),
            headers: vec![("Content-Type".into(), "application/json".into())],
            ..HttpRequest::default()
        };
        self.cases[index].0 += 1;
        let expected = run(&setting.reference, false, &request);
        let actual = run(&setting.rust, true, &request);
        if expected.starts_with("200 ") {
            self.cases[index].1 += 1;
        }
        if expected != actual {
            self.failures += 1;
            if self.failures <= 10 {
                println!(
                    "DIFFERENCE {}\nbody: {}\nreference: {}\nrust: {}",
                    setting.name,
                    printable(body, 600),
                    printable(expected.as_bytes(), 2000),
                    printable(actual.as_bytes(), 2000)
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The grid: one choice per member, valid spellings first.

fn quote(text: &str) -> String {
    format!("\"{text}\"")
}

/// A dimension built at run time, kept for the test's duration.
fn leak(valid: Vec<String>, invalid: Vec<String>) -> Dimension {
    let leak = |strings: Vec<String>| -> &'static [&'static str] {
        let strings: Vec<&'static str> =
            strings.into_iter().map(|text| &*Box::leak(text.into_boxed_str())).collect();
        Box::leak(strings.into_boxed_slice())
    };
    Dimension { valid: leak(valid), invalid: leak(invalid) }
}

fn long() -> String {
    "a".repeat(16384)
}

const MODELS: Dimension = Dimension {
    valid: &[r#""qwen3-tts""#, r#""qwen3-tts-test""#, r#""alias""#],
    invalid: &[r#""other""#, "1", "null"],
};
const VOICES: Dimension = Dimension {
    valid: &[
        r#""vivian""#,
        r#""ryan""#,
        r#""voice-design""#,
        r#""emb""#,
        r#""it""#,
        r#""voice-clone""#,
        r#""alpha""#,
        r#""zeta""#,
    ],
    invalid: &["null", r#""unknown""#, "1"],
};
const TEXTS: Dimension =
    Dimension { valid: &[r#""""#, r#""speak softly""#], invalid: &["null", "1"] };
const REFERENCE_TEXT: Dimension =
    Dimension { valid: &[r#""""#, r#""the text""#], invalid: &["null", "1"] };
const CLONE_MODES: Dimension = Dimension {
    valid: &[r#""icl""#, r#""speaker_embedding_only""#],
    invalid: &[r#""other""#, "null"],
};
const STREAM_FORMATS: Dimension =
    Dimension { valid: &[r#""audio""#, r#""sse""#], invalid: &[r#""other""#, "null"] };
const RESPONSE_FORMATS: Dimension =
    Dimension { valid: &[r#""wav""#, r#""pcm""#], invalid: &[r#""mp3""#, "null", "1"] };
const SPEEDS: Dimension =
    Dimension { valid: &["1", "1.0", "1e0"], invalid: &["-0", "0.5", r#""1""#, "null"] };
const MAX_NEW_TOKENS: Dimension =
    Dimension { valid: &["1", "8192"], invalid: &["0", "8193", "1.5", "-0", "null"] };
const SEEDS: Dimension = Dimension { valid: &["0", "4294967295"], invalid: &["4294967296", "-1"] };
const BOOLS: Dimension = Dimension { valid: &["true", "false"], invalid: &["0", "null"] };
const TOP_K: Dimension = Dimension { valid: &["0", "50", "4294967295"], invalid: &["4294967296"] };
const TEMPERATURES: Dimension =
    Dimension { valid: &["0.9", "3.4028235e38"], invalid: &["0", "1e-46", "3.5e38", "1e39"] };
const TOP_P: Dimension = Dimension { valid: &["1", "1.00000001", "0.5"], invalid: &["1.0000001"] };
const ICL: Dimension = Dimension { valid: &[r#""icl""#], invalid: &[] };
const EMPTY_TEXT: Dimension = Dimension { valid: &[r#""""#], invalid: &[] };
const PCM: Dimension = Dimension { valid: &[r#""pcm""#], invalid: &[] };

/// The voices each grid setting accepts; "" omits the member.
const SETTING_VOICES: [&[&str]; GRID_SETTINGS] = [
    &["vivian", "ryan"],
    &["", "voice-design"],
    &["", "voice-clone", "it", "emb"],
    &["", "zeta", "alpha"],
];

struct Generator {
    random: Random,
    /// Valid grid bodies use the members their setting accepts.
    valid_only: bool,
    inputs: Dimension,
    reference_audio: Dimension,
}

impl Generator {
    fn new() -> Self {
        let long = long();
        let inputs = leak(
            vec![quote("hello"), quote(&long), quote(&format!("{}\u{e9}", &long[2..]))],
            vec![
                r#""""#.into(),
                quote(&format!("{long}a")),
                quote(&format!("{}\u{e9}", &long[1..])),
                quote(&format!("{}\\u00e9", &long[1..])),
                "1".into(),
                "null".into(),
            ],
        );
        let reference_audio = leak(
            vec![quote(&encode_audio_base64(&wav(1)))],
            vec![
                quote(&encode_audio_base64(&wav(2))),
                r#""!!!""#.into(),
                quote(&encode_audio_base64(b"hello world!")),
                "null".into(),
            ],
        );
        Self { random: Random::new(1506), valid_only: false, inputs, reference_audio }
    }

    fn pick(&mut self, dimension: &Dimension) -> String {
        self.random.pick(self.valid_only, dimension)
    }

    fn member(&mut self, name: &str, dimension: &Dimension) -> String {
        if self.random.below(2) == 0 {
            String::new()
        } else {
            format!("{}:{}", quote(name), self.pick(dimension))
        }
    }

    /// The voice, instructions, reference and format members: any spelling,
    /// or ones `setting` accepts.
    fn conditioning(&mut self, setting: usize, members: &mut Vec<String>) {
        let reference_audio =
            Dimension { valid: self.reference_audio.valid, invalid: self.reference_audio.invalid };
        if !self.valid_only {
            members.push(self.member("voice", &VOICES));
            members.push(self.member("language", &TEXTS));
            members.push(self.member("instructions", &TEXTS));
            if self.random.below(3) == 0 {
                members.push(self.member("reference_audio", &reference_audio));
            }
            if self.random.below(3) == 0 {
                members.push(self.member("reference_text", &REFERENCE_TEXT));
            }
            if self.random.below(4) == 0 {
                members.push(self.member("voice_clone_mode", &CLONE_MODES));
            }
            members.push(self.member("stream_format", &STREAM_FORMATS));
            members.push(self.member("response_format", &RESPONSE_FORMATS));
            return;
        }
        let voices = SETTING_VOICES[setting];
        let voice = voices[self.random.below(voices.len())];
        if !voice.is_empty() {
            members.push(format!(r#""voice":{}"#, quote(voice)));
        }
        members.push(self.member("language", &TEXTS));
        // VoiceDesign requires instructions; the hybrid refuses non-empty ones.
        if setting == 1 {
            members.push(r#""instructions":"speak softly""#.into());
        } else {
            let instructions = if setting == 3 { &EMPTY_TEXT } else { &TEXTS };
            members.push(self.member("instructions", instructions));
        }
        // Base clones unless the voice is a preset; the hybrid may clone.
        let preset = voice == "it" || voice == "emb";
        if (setting == 2 && !preset) || (setting == 3 && self.random.below(2) == 0) {
            members.push(format!(r#""reference_audio":{}"#, reference_audio.valid[0]));
            if self.random.below(2) == 0 {
                members.push(r#""voice_clone_mode":"speaker_embedding_only""#.into());
                members.push(self.member("reference_text", &REFERENCE_TEXT));
            } else {
                members.push(self.member("voice_clone_mode", &ICL));
                members.push(r#""reference_text":"the text""#.into());
            }
        }
        // SSE requires PCM.
        members.push(self.member("stream_format", &STREAM_FORMATS));
        let sse = members.last().is_some_and(|member| member.ends_with(r#""sse""#));
        members.push(self.member("response_format", if sse { &PCM } else { &RESPONSE_FORMATS }));
    }

    fn body(&mut self, setting: usize) -> String {
        let inputs = Dimension { valid: self.inputs.valid, invalid: self.inputs.invalid };
        let model = if self.valid_only {
            format!(r#""model":{}"#, self.pick(&MODELS))
        } else {
            self.member("model", &MODELS)
        };
        let input = if self.valid_only || self.random.below(4) != 0 {
            format!(r#""input":{}"#, self.pick(&inputs))
        } else {
            String::new()
        };
        let mut members = vec![model, input];
        self.conditioning(setting, &mut members);
        for (name, dimension) in [
            ("speed", &SPEEDS),
            ("max_new_tokens", &MAX_NEW_TOKENS),
            ("seed", &SEEDS),
            ("greedy", &BOOLS),
            ("subtalker_dosample", &BOOLS),
            ("top_k", &TOP_K),
            ("subtalker_top_k", &TOP_K),
            ("temperature", &TEMPERATURES),
            ("subtalker_temperature", &TEMPERATURES),
            ("repetition_penalty", &TEMPERATURES),
            ("top_p", &TOP_P),
            ("subtalker_top_p", &TOP_P),
        ] {
            members.push(self.member(name, dimension));
        }
        join(&members)
    }
}

// ---------------------------------------------------------------------------
// Fixed edge bodies.

fn edge_bodies() -> Vec<Vec<u8>> {
    let mut bodies: Vec<Vec<u8>> = Vec::new();
    let body = |members: &str| format!(r#"{{"model":"qwen3-tts","input":"hi"{members}}}"#);
    let long = long();
    // The 16 KiB limit counts unescaped UTF-8 bytes.
    for input in [
        long.clone(),
        format!("{long}a"),
        format!("{}\u{e9}", &long[1..]),
        format!("{}\u{e9}", &long[2..]),
        format!("{}\\u00e9", &long[1..]),
        format!("{}\\u00e9", &long[2..]),
        format!("{}\\n", &long[1..]),
    ] {
        bodies.push(format!(r#"{{"model":"qwen3-tts","input":"{input}"}}"#).into_bytes());
    }
    // The order of the top-level checks.
    bodies.push(format!(r#"{{"model":"other","input":"{long}a"}}"#).into_bytes());
    bodies.push(
        format!(r#"{{"model":"qwen3-tts","voice":"unknown","input":"{long}a"}}"#).into_bytes(),
    );
    for text in [
        r#"{"model":"other","input":""}"#,
        r#"{"model":1,"input":"","voice":"unknown"}"#,
        r#"{"model":"qwen3-tts","input":"","voice":1}"#,
        r#"{"input":"hi"}"#,
        r#"{"model":"qwen3-tts"}"#,
    ] {
        bodies.push(text.as_bytes().to_vec());
    }
    // Every conditioning error, and the order between them.
    let wav = quote(&encode_audio_base64(&wav(1)));
    for members in [
        String::new(),
        r#","voice":"unknown""#.into(),
        r#","voice":"unknown","language":1"#.into(),
        r#","language":1"#.into(),
        r#","language":null"#.into(),
        r#","instructions":1,"language":1"#.into(),
        r#","instructions":"""#.into(),
        r#","instructions":"calm""#.into(),
        r#","instructions":null"#.into(),
        r#","reference_audio":null"#.into(),
        r#","reference_text":"t""#.into(),
        r#","voice_clone_mode":"icl""#.into(),
        r#","voice_clone_mode":"other","reference_text":1"#.into(),
        r#","reference_audio":1,"voice_clone_mode":"x""#.into(),
        format!(r#","reference_audio":{wav}"#),
        format!(r#","reference_audio":{wav},"reference_text":"""#),
        format!(r#","reference_audio":{wav},"reference_text":1"#),
        format!(
            r#","reference_audio":{wav},"reference_text":1,"voice_clone_mode":"speaker_embedding_only""#
        ),
        format!(r#","reference_audio":{wav},"voice_clone_mode":"speaker_embedding_only""#),
        format!(r#","reference_audio":{wav},"reference_text":"t""#),
        r#","reference_audio":"!!!","reference_text":"t""#.into(),
        r#","reference_audio":"!!!","reference_text":"t","speed":2"#.into(),
    ] {
        bodies.push(body(&members).into_bytes());
        for voice in ["vivian", "voice-design", "voice-clone", "alpha", "zeta", "emb", "it"] {
            bodies.push(body(&format!(r#","voice":"{voice}"{members}"#)).into_bytes());
        }
    }
    // A preset with each reference field, null included, and its language.
    for voice in ["it", "emb"] {
        for members in [
            r#","reference_audio":null"#.to_owned(),
            r#","reference_text":null"#.into(),
            r#","voice_clone_mode":null"#.into(),
            format!(r#","reference_audio":{wav}"#),
            r#","reference_text":"t""#.into(),
            r#","voice_clone_mode":"icl""#.into(),
            r#","language":"german""#.into(),
            r#","language":"""#.into(),
            r#","stream_format":"sse""#.into(),
        ] {
            bodies.push(body(&format!(r#","voice":"{voice}"{members}"#)).into_bytes());
        }
    }
    for text in [
        &b""[..],
        b"[]",
        b"null",
        b"\"x\"",
        b"{}",
        b" {} ",
        br#"{"voice":"a","voice":"b"}"#,
        b"{\"model\":\"qwen3-tts\",\"input\":\"\xFF\"}",
    ] {
        bodies.push(text.to_vec());
    }
    bodies
}

#[test]
fn rust_decoder_matches_the_frozen_handler() {
    const BODIES: usize = 800;
    let settings = settings();
    let mut comparison = Comparison { cases: vec![(0, 0); settings.len()], settings, failures: 0 };
    for body in edge_bodies() {
        for setting in 0..comparison.settings.len() {
            comparison.compare(&body, setting);
        }
    }
    // Each round builds three valid bodies for one setting and one body of
    // any spellings. The valid bodies and their edits run under that
    // setting, and so does the other body, which in every other cycle of
    // rounds also runs under the other grid settings.
    let mut generator = Generator::new();
    for body in 0..BODIES {
        let setting = body % GRID_SETTINGS;
        generator.valid_only = true;
        let first = generator.body(setting);
        let second = generator.body(setting);
        let third = generator.body(setting);
        generator.valid_only = false;
        let any = generator.body(setting);
        let texts = [
            first.clone().into_bytes(),
            second.clone().into_bytes(),
            third.clone().into_bytes(),
            generator.random.mutate_text(&first),
            generator.random.mutate_text(&second),
            generator.random.edit_bytes(third.into_bytes()),
            any.clone().into_bytes(),
        ];
        for text in &texts {
            comparison.compare(text, setting);
        }
        for other in 0..GRID_SETTINGS {
            if other != setting && body % 8 < 4 {
                comparison.compare(any.as_bytes(), other);
            }
        }
    }
    let mut total = 0;
    for (setting, (cases, accepted)) in comparison.settings.iter().zip(&comparison.cases) {
        println!("{}: {cases} cases, {accepted} accepted", setting.name);
        total += cases;
    }
    println!("{total} cases, {} differences", comparison.failures);
    assert_eq!(comparison.failures, 0);
}
