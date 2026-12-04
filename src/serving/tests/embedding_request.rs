//! Compares the embeddings handler, whose body the Rust decoder
//! (gufo-embedding-request) reads, with a frozen copy of the handler it
//! replaced (`embeddings_api_reference`), as Gufo 0.39.0's
//! tests/serving/api/embedding_request_test.cpp does. Each body runs on
//! both, each with its own service and recording runner under the same
//! settings; the responses (status, reason, body, headers, log details) and
//! the inputs and options each runner received must match. Bodies come from
//! a seeded grid of members, fixed edge bodies, tree mutations and byte
//! edits. The crate's tests cover the decoder's own edges.

#![allow(clippy::unwrap_used)]

mod body_mutations;
mod embeddings_api_reference;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gufo_serve::embedding_service::{
    EmbeddingBatch, EmbeddingInput, EmbeddingRequestOptions, EmbeddingService,
    EmbeddingServiceOptions, EmbeddingStatus,
};
use gufo_serve::embeddings_api::handle_embeddings_api_request;
use gufo_serve::http::{HttpRequest, HttpResponse};

use body_mutations::{Dimension, Random, join, printable, put};

const WIDTH: usize = 768;

/// A service whose runner records what it receives and returns one fixed
/// vector per input; components differ so truncated prefixes renormalize.
struct Side {
    received: Arc<Mutex<String>>,
    service: Arc<EmbeddingService>,
}

fn record(inputs: &[EmbeddingInput], request: &EmbeddingRequestOptions) -> String {
    let video = &request.video;
    let mut out = format!(
        "truncate={};image_soft_tokens={};fps={:?};max_frames={};timestamps={};\
         truncate_overflow={};video_soft_tokens={};\n",
        request.truncate,
        request.image_soft_tokens,
        video.fps,
        video.max_frames,
        video.timestamps,
        video.truncate_overflow,
        video.max_soft_tokens
    );
    for input in inputs {
        out.push_str("input:");
        for part in &input.content {
            put(&mut out, &format!("{:?}", part.kind), &part.value);
        }
        out.push('\n');
    }
    out
}

impl Side {
    fn new(prompts: bool) -> Self {
        let received = Arc::new(Mutex::new(String::new()));
        let recorder = received.clone();
        let mut options = EmbeddingServiceOptions {
            validate_model: false,
            model_id: "m".into(),
            model_aliases: vec!["alias".into()],
            runner: Some(Box::new(move |inputs, request, batch: &mut EmbeddingBatch, _| {
                *recorder.lock().unwrap() = record(inputs, request);
                for i in 0..inputs.len() {
                    batch
                        .embeddings
                        .push((0..WIDTH).map(|j| (1 + (i + j) % 7) as f32 / 64.0).collect());
                    batch.token_counts.push(i + 3);
                }
                EmbeddingStatus::Ok
            })),
            ..EmbeddingServiceOptions::default()
        };
        if prompts {
            options.prompts = BTreeMap::from([
                ("query".into(), "task: search result | query: ".into()),
                ("document".into(), "title: none | text: ".into()),
            ]);
            options.default_prompt_name = "document".into();
        }
        Self { received, service: Arc::new(EmbeddingService::new(options)) }
    }
}

fn describe(response: &HttpResponse) -> String {
    let mut out = format!("{} {}\n", response.status, response.reason);
    for (name, value) in &response.headers {
        out.push_str(&format!("{name}: {value}\n"));
    }
    put(&mut out, "body", &String::from_utf8_lossy(&response.body));
    put(&mut out, "log", &response.log_details);
    out
}

fn run(side: &Side, rust: bool, request: &HttpRequest) -> String {
    side.received.lock().unwrap().clear();
    let result = if rust {
        handle_embeddings_api_request(request, &side.service)
    } else {
        embeddings_api_reference::handle_embeddings_api_request(request, &side.service)
    };
    let result = match result {
        Ok(response) => describe(&response),
        Err(error) => format!("exception: {}", error.message()),
    };
    result + &side.received.lock().unwrap()
}

struct Setting {
    reference: Side,
    rust: Side,
}

const ROUTES: [&str; 3] = ["/v1/embeddings", "/embeddings", "/embedding"];

#[derive(Default)]
struct Totals {
    cases: usize,
    accepted: usize,
    failures: usize,
}

struct Comparison {
    settings: Vec<Setting>,
    totals: Totals,
}

impl Comparison {
    fn new() -> Self {
        let settings = [false, true]
            .into_iter()
            .map(|prompts| Setting { reference: Side::new(prompts), rust: Side::new(prompts) })
            .collect();
        Self { settings, totals: Totals::default() }
    }

    fn compare(&mut self, body: &[u8], index: usize) {
        let count = self.settings.len();
        let setting = &self.settings[index % count];
        let request = HttpRequest {
            method: "POST".into(),
            path: ROUTES[(index / count) % ROUTES.len()].into(),
            body: body.to_vec(),
            headers: vec![("Content-Type".into(), "application/json".into())],
            ..HttpRequest::default()
        };
        self.totals.cases += 1;
        let expected = run(&setting.reference, false, &request);
        let actual = run(&setting.rust, true, &request);
        if expected.starts_with("200 ") {
            self.totals.accepted += 1;
        }
        if expected != actual {
            self.totals.failures += 1;
            if self.totals.failures <= 10 {
                println!(
                    "DIFFERENCE {} prompts={}\nbody: {}\nreference: {}\nrust: {}",
                    request.path,
                    index % count,
                    printable(body, 600),
                    printable(expected.as_bytes(), 2000),
                    printable(actual.as_bytes(), 2000)
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The grid: one choice per dimension, valid spellings first.

struct Generator {
    random: Random,
    /// Half the generated bodies use valid spellings only.
    valid_only: bool,
}

// Base64 heads: a PNG, a WAV, an ID3 tag, an MPEG sync word, FLAC, Ogg, and
// text that is not base64.
const FILES: Dimension = Dimension {
    valid: &[
        r#""iVBORw0KGgoAAAANSUhEUgAA""#,
        r#""UklGRiQAAABXQVZFZm10IBAA""#,
        r#""SUQzBAAAAAAAI1RTU0UAAAAP""#,
        r#""//uQxAAAAAAAAAAAAAAAAAAA""#,
        r#""ZkxhQwAAACISAAAAAAAAAAAA""#,
        r#""T2dnUwACAAAAAAAAAAA+HgAA""#,
    ],
    invalid: &[r#""""#, "1", "null", r#""<__media__>""#, r#""UklGRiQA!AABXQVZF""#, r#""UklGRiQ""#],
};

const PARTS: Dimension = Dimension {
    valid: &[
        r#"{"type":"text","text":"hello"}"#,
        r#"{"type":"text","text":""}"#,
        r#"{"type":"text","text":"a <__media__> b"}"#,
        r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBO"}}"#,
        r#"{"type":"input_video","input_video":{"data":"AAAAIGZ0eXA"}}"#,
        r#"{"type":"input_video","input_video":{"url":"https://v/x.mp4"}}"#,
        r#"{"type":"input_audio","input_audio":{"data":"UklGR","format":"wav"}}"#,
        r#"{"type":"input_audio","input_audio":{"url":"u","data":"d"}}"#,
    ],
    invalid: &[
        r#"{"type":"text"}"#,
        r#"{"type":"text","text":1}"#,
        r#"{"type":"text","text":"x","extra":1}"#,
        r#"{"text":"x"}"#,
        r#"{"type":"image_url","image_url":"u"}"#,
        r#"{"type":"image_url","image_url":{"url":""}}"#,
        r#"{"type":"image_url","image_url":{"url":"u","detail":"low"}}"#,
        r#"{"type":"input_video","input_video":{"data":""}}"#,
        r#"{"type":"input_video","input_video":{"format":"mp4"}}"#,
        r#"{"type":"input_video","input_video":{}}"#,
        r#"{"type":"input_audio","input_audio":{"data":1}}"#,
        r#"{"type":"input_audio","input_audio":{"format":"wav"}}"#,
        r#"{"type":"image","image":"u"}"#,
        r#"{"type":7}"#,
        "\"text\"",
        "[]",
    ],
};

const MODELS: Dimension = Dimension {
    valid: &[r#""model":"m""#, r#""model":"alias""#, r#""model":null"#],
    invalid: &[r#""model":"other""#, r#""model":1"#, r#""model":"""#, r#""model":["m"]"#],
};
const FORMATS: Dimension = Dimension {
    valid: &[
        r#""encoding_format":"float""#,
        r#""encoding_format":"base64""#,
        r#""encoding_format":null"#,
    ],
    invalid: &[r#""encoding_format":"Float""#, r#""encoding_format":1"#, r#""encoding_format":"""#],
};
const NORMALIZE: Dimension = Dimension {
    valid: &[r#""embd_normalize":2"#, r#""embd_normalize":2.0"#, r#""embd_normalize":null"#],
    invalid: &[
        r#""embd_normalize":1"#,
        r#""embd_normalize":-1"#,
        r#""embd_normalize":"2""#,
        r#""embd_normalize":true"#,
    ],
};
const DIMENSIONS: Dimension = Dimension {
    valid: &[
        r#""dimensions":128"#,
        r#""dimensions":256"#,
        r#""dimensions":512"#,
        r#""dimensions":768"#,
        r#""dimensions":768.0"#,
        r#""dimensions":1.28e2"#,
        r#""dimensions":null"#,
    ],
    invalid: &[
        r#""dimensions":127"#,
        r#""dimensions":768.5"#,
        r#""dimensions":"128""#,
        r#""dimensions":-0"#,
        r#""dimensions":18446744073709551616"#,
        r#""dimensions":1024"#,
        r#""dimensions":0"#,
    ],
};
const USERS: Dimension = Dimension {
    valid: &[r#""user":"u""#, r#""user":"""#, r#""user":null"#],
    invalid: &[r#""user":1"#, r#""user":{}"#],
};
const PROMPT_NAMES: Dimension = Dimension {
    valid: &[
        r#""prompt_name":"query""#,
        r#""prompt_name":"document""#,
        r#""prompt_name":"""#,
        r#""prompt_name":null"#,
    ],
    invalid: &[r#""prompt_name":"nope""#, r#""prompt_name":1"#, r#""prompt_name":"Query""#],
};
const VIDEO_MEMBERS: Dimension = Dimension {
    valid: &[
        r#""fps":1"#,
        r#""fps":120"#,
        r#""fps":0.5"#,
        r#""max_frames":1"#,
        r#""max_frames":32"#,
        r#""max_frames":8.0"#,
        r#""add_timestamps":true"#,
        r#""add_timestamps":false"#,
        r#""overflow_strategy":"uniform""#,
        r#""overflow_strategy":"truncate""#,
        r#""max_soft_tokens":70"#,
        r#""max_soft_tokens":1120"#,
        r#""max_soft_tokens":280.0"#,
    ],
    invalid: &[
        r#""fps":0"#,
        r#""fps":120.0001"#,
        r#""fps":"1""#,
        r#""fps":-1"#,
        r#""max_frames":0"#,
        r#""max_frames":33"#,
        r#""max_frames":1.5"#,
        r#""max_frames":"8""#,
        r#""add_timestamps":1"#,
        r#""overflow_strategy":"drop""#,
        r#""max_soft_tokens":1121"#,
        r#""max_soft_tokens":71"#,
        r#""max_soft_tokens":"70""#,
        r#""seconds":3"#,
    ],
};
const TRUNCATE: Dimension = Dimension {
    valid: &[r#""truncate":true"#, r#""truncate":false"#, r#""truncate":null"#],
    invalid: &[r#""truncate":"true""#, r#""truncate":1"#],
};
const KWARGS: Dimension = Dimension {
    valid: &[
        r#""mm_processor_kwargs":{"max_soft_tokens":70}"#,
        r#""mm_processor_kwargs":{"max_soft_tokens":560}"#,
        r#""mm_processor_kwargs":{"max_soft_tokens":1120.0}"#,
        r#""mm_processor_kwargs":{}"#,
        r#""mm_processor_kwargs":null"#,
    ],
    invalid: &[
        r#""mm_processor_kwargs":{"max_soft_tokens":1121}"#,
        r#""mm_processor_kwargs":{"max_soft_tokens":"70"}"#,
        r#""mm_processor_kwargs":{"max_soft_tokens":true}"#,
        r#""mm_processor_kwargs":{"other":1}"#,
        r#""mm_processor_kwargs":[]"#,
        r#""mm_processor_kwargs":{"max_soft_tokens":70,"x":1}"#,
    ],
};

const MARKER: &str = "<__media__>";

impl Generator {
    fn pick(&mut self, dimension: &Dimension) -> String {
        self.random.pick(self.valid_only, dimension)
    }

    /// Present half the time.
    fn maybe(&mut self, dimension: &Dimension) -> String {
        if self.random.below(2) == 0 { String::new() } else { self.pick(dimension) }
    }

    fn typed(&mut self) -> String {
        let mut parts = String::new();
        for i in 0..self.random.below(4) {
            if i != 0 {
                parts.push(',');
            }
            parts += &self.pick(&PARTS);
        }
        let content = format!(r#""content":[{parts}]"#);
        if !self.valid_only && self.random.below(8) == 0 {
            return join(&[content, r#""extra":1"#.into()]);
        }
        join(&[content])
    }

    fn prompt(&mut self) -> String {
        const SEGMENTS: [&str; 5] = ["", "a ", "<__media__>", "x\\n", "<__media__><__media__>"];
        let mut prompt = String::new();
        let mut markers = 0;
        for _ in 0..self.random.below(4) {
            let segment = SEGMENTS[self.random.below(SEGMENTS.len())];
            prompt += segment;
            markers += segment.matches(MARKER).count();
        }
        if !self.valid_only && self.random.below(6) == 0 {
            markers += self.random.below(3);
        }
        let mut files = String::new();
        for i in 0..markers {
            if i != 0 {
                files.push(',');
            }
            files += &self.pick(&FILES);
        }
        let string = format!(r#""prompt_string":"{prompt}""#);
        if markers == 0 && self.random.below(2) == 0 {
            return join(&[string]);
        }
        if !self.valid_only && self.random.below(8) == 0 {
            return join(&[string, r#""multimodal_data":null"#.into()]);
        }
        join(&[string, format!(r#""multimodal_data":[{files}]"#)])
    }

    fn item(&mut self) -> String {
        match self.random.below(6) {
            0 | 1 => {
                const TEXTS: [&str; 3] = [r#""hello""#, r#""the quick fox""#, r#""é <__media__>""#];
                TEXTS[self.random.below(TEXTS.len())].into()
            }
            2 => self.typed(),
            3 => self.prompt(),
            4 => {
                if !self.valid_only {
                    const OTHERS: [&str; 6] = [r#""""#, "[1,2,3]", "7", "null", "true", "[[1]]"];
                    return OTHERS[self.random.below(OTHERS.len())].into();
                }
                r#""valid""#.into()
            }
            _ => self.typed(),
        }
    }

    fn input(&mut self) -> String {
        match self.random.below(5) {
            0 => self.item(),
            1 => {
                if self.random.below(2) == 0 {
                    self.typed()
                } else {
                    self.prompt()
                }
            }
            _ => {
                let count =
                    if self.valid_only { 1 + self.random.below(4) } else { self.random.below(5) };
                let mut items = String::new();
                for i in 0..count {
                    if i != 0 {
                        items.push(',');
                    }
                    items += &self.item();
                }
                format!("[{items}]")
            }
        }
    }

    fn video(&mut self) -> String {
        if !self.valid_only && self.random.below(8) == 0 {
            return r#""video_options":[]"#.into();
        }
        let mut members = Vec::new();
        for _ in 0..self.random.below(4) {
            members.push(self.pick(&VIDEO_MEMBERS));
        }
        // A key may repeat, which the parser rejects.
        format!(r#""video_options":{}"#, join(&members))
    }

    fn body(&mut self) -> String {
        let input = match self.random.below(6) {
            0 => format!(r#""content":{}"#, self.input()),
            1 => format!(r#""input":null,"content":{}"#, self.input()),
            2 => format!(r#""input":{},"content":"ignored""#, self.input()),
            3 => {
                if self.valid_only {
                    r#""input":"x""#.into()
                } else {
                    String::new()
                }
            }
            _ => format!(r#""input":{}"#, self.input()),
        };
        // In order, as C++ evaluates a braced list.
        let members = [
            self.maybe(&MODELS),
            input,
            self.maybe(&FORMATS),
            self.maybe(&NORMALIZE),
            self.maybe(&DIMENSIONS),
            self.maybe(&USERS),
            self.maybe(&PROMPT_NAMES),
            if self.random.below(3) == 0 { self.video() } else { String::new() },
            self.maybe(&TRUNCATE),
            self.maybe(&KWARGS),
        ];
        join(&members)
    }
}

// ---------------------------------------------------------------------------
// Fixed edge bodies.

fn repeat(item: &str, count: usize) -> String {
    format!("[{}]", vec![item; count].join(","))
}

fn input(bodies: &mut Vec<String>, value: &str, extra: &str) {
    bodies.push(format!(r#"{{"input":{value}{extra}}}"#));
}

fn edge_bodies() -> Vec<String> {
    let mut bodies = Vec::new();
    input(&mut bodies, &repeat(r#""x""#, 2048), "");
    input(&mut bodies, &repeat(r#""x""#, 2049), "");
    let png = r#""iVBORw0KGgoAAAANSUhEUgAA""#;
    let wav = r#""UklGRiQAAABXQVZFZm10IBAA""#;
    let image = r#"{"type":"image_url","image_url":{"url":"u"}}"#;
    let audio = r#"{"type":"input_audio","input_audio":{"data":"a"}}"#;
    let video = r#"{"type":"input_video","input_video":{"url":"v"}}"#;
    for count in [32, 33] {
        for part in [image, audio, video] {
            input(
                &mut bodies,
                &repeat(&format!(r#"{{"content":{}}}"#, repeat(part, count)), 1),
                "",
            );
        }
        // Across both item forms: half typed, half llama.cpp prompts.
        for file in [png, wav] {
            let half = count / 2;
            let prompt = format!(
                r#"{{"prompt_string":"{}","multimodal_data":{}}}"#,
                MARKER.repeat(count - half),
                repeat(file, count - half)
            );
            let typed = format!(
                r#"{{"content":{}}}"#,
                repeat(if file == png { image } else { audio }, half)
            );
            bodies.push(format!(r#"{{"content":[{typed},{prompt}]}}"#));
        }
    }
    for markers in [0, 1, 33] {
        bodies.push(format!(
            r#"{{"content":{{"prompt_string":"a{}","multimodal_data":{}}}}}"#,
            format!("{MARKER}b").repeat(markers),
            repeat(png, markers)
        ));
    }
    for value in ["127", "128", "768.0", "768.5", "18446744073709551616", "18446744073709551615"] {
        input(&mut bodies, r#""x""#, &format!(r#","dimensions":{value}"#));
    }
    for value in ["0", "120", "120.0", "120.0001", "1e-300"] {
        input(&mut bodies, r#""x""#, &format!(r#","video_options":{{"fps":{value}}}"#));
    }
    for value in ["0", "1", "32", "33", "1.5", "32.0"] {
        input(&mut bodies, r#""x""#, &format!(r#","video_options":{{"max_frames":{value}}}"#));
    }
    for value in ["70", "140", "280", "560", "1120", "1121"] {
        input(&mut bodies, r#""x""#, &format!(r#","video_options":{{"max_soft_tokens":{value}}}"#));
        input(
            &mut bodies,
            r#""x""#,
            &format!(r#","mm_processor_kwargs":{{"max_soft_tokens":{value}}}"#),
        );
    }
    for name in
        ["", r#","prompt_name":"query""#, r#","prompt_name":"unknown""#, r#","prompt_name":"""#]
    {
        let image_item = r#"["x",{"content":[{"type":"image_url","image_url":{"url":"u"}}]}]"#;
        input(&mut bodies, image_item, name);
        let empty_text = r#"{"content":[{"type":"text","text":""},{"type":"text","text":"y"}]}"#;
        input(&mut bodies, empty_text, name);
    }
    // Video options in order: the first bad one is the rejection.
    input(&mut bodies, r#""x""#, r#","video_options":{"fps":2,"max_frames":0,"bogus":1}"#);
    input(&mut bodies, r#""x""#, r#","video_options":{"bogus":1,"fps":0}"#);
    // The check order: each later check is reached only when the earlier pass.
    input(&mut bodies, "[]", r#","dimensions":1,"model":"nope""#);
    input(&mut bodies, r#""x""#, r#","dimensions":1,"prompt_name":"unknown","truncate":1"#);
    input(&mut bodies, r#""x""#, r#","prompt_name":"unknown","video_options":[]"#);
    input(&mut bodies, r#""x""#, r#","truncate":1,"mm_processor_kwargs":[]"#);
    for text in
        ["", "{", "[]", "1", "\"x\"", "null", "{}", " {} ", "{\"input\":\"x\"} x", "\u{feff}{}"]
    {
        bodies.push(text.into());
    }
    bodies
}

#[test]
fn rust_decoder_matches_the_frozen_handler() {
    const BODIES: usize = 1500;
    const MUTATIONS: usize = 3;
    let mut comparison = Comparison::new();
    let mut generator = Generator { random: Random::new(1506), valid_only: false };
    let mut index = 0;
    // Each edge body once; routes and settings rotate.
    for body in edge_bodies() {
        comparison.compare(body.as_bytes(), index);
        index += 1;
    }
    for body in 0..BODIES {
        generator.valid_only = body % 2 == 1;
        let text = generator.body();
        comparison.compare(text.as_bytes(), index);
        index += 1;
        for _ in 0..MUTATIONS {
            let mutated = generator.random.mutate_text(&text);
            comparison.compare(&mutated, index);
            index += 1;
        }
        let edited = generator.random.edit_bytes(text.clone().into_bytes());
        comparison.compare(&edited, index);
        index += 1;
    }
    let Totals { cases, accepted, failures } = comparison.totals;
    println!("{cases} cases, {accepted} accepted, {failures} differences");
    assert_eq!(failures, 0);
}
