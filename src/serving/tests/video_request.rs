//! Compares `decode_video_request`, whose body the Rust decoder
//! (gufo-video-request) reads, with a frozen copy of the handler it replaced
//! (`video_api_reference`), as Gufo v0.40.0's
//! tests/serving/api/video_request_test.cpp does. Both run against one real
//! `VideoJobService`, configured with aliases but never ready, so neither
//! creates a job: the reference's recording service keeps the request its
//! `create` got. A rejection must match the reference's response (status,
//! reason, headers, body); an accepted request must match the one the
//! reference built, field by field. Bodies come from seeded pools of valid
//! members, seeded mutations and fixed edge cases, as JSON and as multipart
//! forms; they are drawn with the shared mt19937_64 and a plain
//! Fisher-Yates shuffle, not libstdc++'s mt19937 and `std::shuffle`, so the
//! bodies are not the C++ test's. The model's presets and durations are the
//! fake model's copy of MiniMax H3's. The crate's tests cover the decoder's
//! own edges.

#![allow(clippy::unwrap_used)]

#[allow(dead_code)]
mod body_mutations;
mod fake_video;
mod video_api_reference;

use std::time::Instant;

use gufo_serve::http::{HttpRequest, HttpResponse};
use gufo_serve::image_url::MAX_ENCODED_IMAGE_BYTES;
use gufo_serve::logging::{self, LogLevel};
use gufo_serve::video_api::decode_video_request;
use gufo_serve::video_jobs::{VideoJobRequest, VideoJobService, VideoJobServiceOptions};

use body_mutations::{Random, printable};
use fake_video::FakeVideoModel;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cell {
    Json,
    Form,
}

const CELL_NAMES: [&str; 2] = ["json", "multipart"];
const BOUNDARY: &str = "gufoV";

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(1_469_598_103_934_665_603u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
    })
}

fn describe_request(request: &VideoJobRequest) -> String {
    let p = &request.parameters;
    let frames: String = p.selected_frames.iter().map(|frame| format!("{frame},")).collect();
    let bytes = |keyframe: &[u8]| format!("{}/{}", keyframe.len(), fnv(keyframe));
    let flag = |value: bool| u8::from(value).to_string();
    format!(
        "model={} prompt={} size={} seconds={} format={} seed={} preset={} internal={}x{} \
         output={}x{} frames={} evaluations={} blocks={} reuse={} flags={}{}{} selected={} \
         first={} last={}",
        request.model,
        request.prompt,
        request.size,
        request.seconds,
        request.output_format,
        request.seed,
        p.preset,
        p.internal_width,
        p.internal_height,
        p.output_width,
        p.output_height,
        p.frames,
        p.evaluations,
        p.active_blocks,
        p.reuse_interval,
        flag(p.row_parallel_attention),
        flag(p.decode_audio),
        flag(p.mux),
        frames,
        bytes(&request.first_frame_bytes),
        bytes(&request.last_frame_bytes)
    )
}

fn describe_response(response: &HttpResponse) -> String {
    let mut out = format!("{} {}", response.status, response.reason);
    for (name, value) in &response.headers {
        out.push_str(&format!(" [{name}: {value}]"));
    }
    out.push(' ');
    out.push_str(&String::from_utf8_lossy(&response.body));
    out
}

#[derive(Default)]
struct Totals {
    cases: [usize; 2],
    accepted: [usize; 2],
    differences: usize,
}

struct Harness<'a> {
    service: &'a VideoJobService,
}

impl Harness<'_> {
    fn check(&self, totals: &mut Totals, cell: Cell, request: &HttpRequest, label: &str) {
        let recording = video_api_reference::VideoJobService::new(self.service);
        let expected = match video_api_reference::handle_video_api_request(request, &recording) {
            Ok(response) => match recording.created.borrow().as_ref() {
                Some(created) => format!("accepted {}", describe_request(created)),
                None => describe_response(&response),
            },
            Err(error) => format!("escaped: {}", error.message()),
        };
        let actual = match decode_video_request(request, self.service) {
            Ok(Ok(job)) => format!("accepted {}", describe_request(&job)),
            Ok(Err(response)) => describe_response(&response),
            Err(error) => format!("escaped: {}", error.message()),
        };
        let c = cell as usize;
        totals.cases[c] += 1;
        if recording.created.borrow().is_some() {
            totals.accepted[c] += 1;
        }
        if expected == actual {
            return;
        }
        totals.differences += 1;
        if totals.differences <= 8 {
            println!(
                "DIFF {} {label}\n  body: {}\n  old: {}\n  new: {}",
                CELL_NAMES[c],
                printable(&request.body, 400),
                printable(expected.as_bytes(), 400),
                printable(actual.as_bytes(), 400)
            );
        }
    }
}

fn post(body: Vec<u8>, content_type: &str) -> HttpRequest {
    let headers = if content_type.is_empty() {
        Vec::new()
    } else {
        vec![("Content-Type".into(), content_type.into())]
    };
    HttpRequest {
        method: "POST".into(),
        path: "/v1/videos".into(),
        headers,
        body,
        ..HttpRequest::default()
    }
}

/// An RGBA PNG: a pattern, or with `noise` bytes drawn from `width`'s seed.
fn png(width: u32, height: u32, noise: bool) -> Vec<u8> {
    let mut random = Random::new(u64::from(width));
    let rgba: Vec<u8> = (0..width as usize * height as usize * 4)
        .map(|i| {
            if i % 4 == 3 {
                255
            } else if noise {
                random.next() as u8
            } else {
                (i * 37) as u8
            }
        })
        .collect();
    gufo_core::image::encode_png_rgba(width, height, &rgba).unwrap()
}

fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", gufo_base64::encode_to_string(bytes))
}

struct Fixtures {
    /// 16x16 and 33x20.
    valid: Vec<Vec<u8>>,
    truncated: Vec<u8>,
    blob: Vec<u8>,
    /// JSON texts of `valid` as data URLs.
    urls: Vec<String>,
}

fn fixtures() -> Fixtures {
    let valid = vec![png(16, 16, false), png(33, 20, false)];
    let truncated = valid[0][..valid[0].len() / 2].to_vec();
    let urls = valid.iter().map(|png| format!("\"{}\"", data_url(png))).collect();
    Fixtures { valid, truncated, blob: b"1234567".to_vec(), urls }
}

/// A member: a JSON text, or with `file` the raw bytes of a file part.
#[derive(Clone)]
struct Member {
    name: Vec<u8>,
    value: Vec<u8>,
    file: bool,
}

fn member(name: &str, value: impl AsRef<[u8]>) -> Member {
    Member { name: name.as_bytes().to_vec(), value: value.as_ref().to_vec(), file: false }
}

fn file(name: &str, value: impl AsRef<[u8]>) -> Member {
    Member { file: true, ..member(name, value) }
}

type Members = Vec<Member>;

fn json(members: &[Member]) -> Vec<u8> {
    let mut out = b"{".to_vec();
    for member in members {
        out.extend_from_slice(if out.len() > 1 { b",\"" } else { b"\"" });
        out.extend_from_slice(&member.name);
        out.extend_from_slice(b"\":");
        out.extend_from_slice(&member.value);
    }
    out.push(b'}');
    out
}

fn unquote(value: &[u8]) -> &[u8] {
    if value.len() >= 2 && value[0] == b'"' && value[value.len() - 1] == b'"' {
        &value[1..value.len() - 1]
    } else {
        value
    }
}

fn part(name: &[u8], content: &[u8], file: bool) -> Vec<u8> {
    let mut out = format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"").into_bytes();
    out.extend_from_slice(name);
    out.push(b'"');
    if file {
        out.extend_from_slice(b"; filename=\"f.png\"");
    }
    out.extend_from_slice(b"\r\n\r\n");
    out.extend_from_slice(content);
    out.extend_from_slice(b"\r\n");
    out
}

/// Text fields hold the JSON string's text, or the JSON text itself.
fn form(members: &[Member]) -> Vec<u8> {
    let mut out = Vec::new();
    for member in members {
        let content = if member.file { &member.value[..] } else { unquote(&member.value) };
        out.extend_from_slice(&part(&member.name, content, member.file));
    }
    out.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    out
}

fn form_type() -> String {
    format!("multipart/form-data; boundary={BOUNDARY}")
}

fn remove(members: &mut Members, name: &[u8]) {
    members.retain(|member| member.name != name);
}

struct Generator<'f> {
    random: Random,
    images: &'f Fixtures,
}

impl Generator<'_> {
    fn pick<'v>(&mut self, values: &[&'v str]) -> &'v str {
        values[self.random.below(values.len())]
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.random.below(100) < percent
    }

    fn shuffle(&mut self, members: &mut Members) {
        for i in (1..members.len()).rev() {
            let j = self.random.below(i + 1);
            members.swap(i, j);
        }
    }

    /// A valid body: top-level members and the `gufo` object's members.
    fn valid(&mut self, cell: Cell) -> (Members, Members) {
        // JSON text and its 24-fps frame count.
        const DURATIONS: [&str; 8] = ["\"1\"", "1", "1.0", "1e0", "\"5\"", "5.5", "10", "14.375"];
        const MODELS: [&str; 8] = [
            "minimax-h3",
            "minimax-h3-exact",
            "minimax-h3-fast",
            "minimax-h3-dev",
            "minimax-h3-aggressive",
            "minimax-h3-fullres",
            "sora-2",
            "video",
        ];
        const PROMPTS: [&str; 3] =
            ["\"a red fox\"", "\"a goalkeeper saves a shot\"", "\"caf\\u00e9\""];
        // Form text is bytes; the prompt must reach the request unchanged.
        const FORM_PROMPTS: [&[u8]; 2] = [b"\"a red fox\"", b"\xff\xfe caf\xe9"];
        let (mut top, mut gufo) = (Members::new(), Members::new());
        let model = self.pick(&MODELS);
        top.push(member("model", format!("\"{model}\"")));
        let prompt: &[u8] = if cell == Cell::Form {
            FORM_PROMPTS[self.random.below(2)]
        } else {
            self.pick(&PROMPTS).as_bytes()
        };
        top.push(member("prompt", prompt));
        let seconds = self.pick(&DURATIONS);
        top.push(member("seconds", seconds));
        let unquoted = String::from_utf8_lossy(unquote(seconds.as_bytes())).into_owned();
        let frames = fake_video::resolve_duration_frames(&unquoted).unwrap_or(1);
        let root = matches!(model, "minimax-h3" | "sora-2" | "video");
        let dev = model == "minimax-h3-dev" || (root && self.chance(25));
        if dev {
            top.push(member("size", "\"256x256\""));
            gufo.push(member("output_format", "\"ppm\""));
            if root {
                gufo.push(member("preset", "\"dev\""));
            }
            if self.chance(50) {
                let frame = self.random.below(frames as usize);
                gufo.push(member("selected_frame", frame.to_string()));
            }
        } else if model == "minimax-h3-fullres" || (root && self.chance(30)) {
            if !root || self.chance(70) {
                top.push(member("size", "\"1344x768\""));
            }
        } else if self.chance(60) {
            top.push(member("size", "\"512x512\""));
        }
        if self.chance(20) {
            gufo.push(member("output_format", "\"mp4\""));
        }
        if self.chance(40) {
            let seed = self.pick(&["0", "42", "9007199254740991", "7"]);
            gufo.push(member("seed", seed));
        }
        if self.chance(40) {
            gufo.push(member("frames", frames.to_string()));
        }
        if self.chance(30) {
            for field in ["first_frame", "last_frame"] {
                if !self.chance(60) {
                    continue;
                }
                let index = self.random.below(self.images.valid.len());
                if cell == Cell::Form && self.chance(60) {
                    top.push(file(field, &self.images.valid[index]));
                } else {
                    top.push(member(field, &self.images.urls[index]));
                }
            }
        }
        if self.chance(20) {
            top.push(member("user", "\"u1\""));
        }
        self.shuffle(&mut top);
        self.shuffle(&mut gufo);
        (top, gufo)
    }

    fn mutate(&mut self, top: &mut Members, gufo: &mut Members, truncate: &mut bool) {
        const SWAPS: [&str; 8] = ["1", "\"x\"", "true", "[]", "{}", "-1.5", "\"\"", "null"];
        const EDGES: [&str; 8] = [
            "-1",
            "-0",
            "1.5",
            "9007199254740991",
            "9007199254740992",
            "2147483647",
            "2147483648",
            "0",
        ];
        let use_top = gufo.is_empty() || self.chance(50);
        match self.random.below(10) {
            0 => {
                let either = if use_top { &mut *top } else { &mut *gufo };
                if !either.is_empty() {
                    let at = self.random.below(either.len());
                    either.remove(at);
                }
            }
            1 => {
                let either = if use_top { &mut *top } else { &mut *gufo };
                if !either.is_empty() {
                    let at = self.random.below(either.len());
                    either[at].value = b"null".to_vec();
                }
            }
            2 => {
                let length = if use_top { top.len() } else { gufo.len() };
                if length != 0 {
                    let at = self.random.below(length);
                    let swap = self.pick(&SWAPS);
                    let either = if use_top { &mut *top } else { &mut *gufo };
                    let name = either[at].name.clone();
                    either[at] = Member { name, value: swap.as_bytes().to_vec(), file: false };
                }
            }
            3 => {
                let key = self.pick(&["seed", "frames", "selected_frame", "seconds"]);
                let edge = self.pick(&EDGES);
                let target = if key == "seconds" { &mut *top } else { &mut *gufo };
                remove(target, key.as_bytes());
                target.push(member(key, edge));
            }
            4 => gufo.push(member("steps", "4")),
            5 => {
                remove(gufo, b"preset");
                let preset = self.pick(&[
                    "\"fast\"",
                    "\"exact\"",
                    "\"dev\"",
                    "\"fullres\"",
                    "\"exact-1344x768\"",
                    "\"nope\"",
                ]);
                gufo.push(member("preset", preset));
            }
            6 => {
                remove(gufo, b"output_format");
                gufo.push(member("output_format", "\"gif\""));
            }
            7 => *truncate = true,
            _ => {
                // Another valid body's member (twice as likely), so mutated
                // bodies are often accepted.
                let fresh = self.valid(Cell::Json).0;
                let picked = fresh[self.random.below(fresh.len())].clone();
                remove(top, &picked.name);
                top.push(picked);
            }
        }
    }
}

/// The body for `cell`, with `gufo` as a member unless it is empty.
fn encode(cell: Cell, mut top: Members, gufo: &[Member]) -> Vec<u8> {
    if !gufo.is_empty() {
        top.push(Member { name: b"gufo".to_vec(), value: json(gufo), file: false });
    }
    if cell == Cell::Json { json(&top) } else { form(&top) }
}

fn grid(harness: &Harness<'_>, generator: &mut Generator<'_>, cell: Cell, totals: &mut Totals) {
    let content_type = if cell == Cell::Json { "application/json".to_owned() } else { form_type() };
    for body in 0..150 {
        let (top, gufo) = generator.valid(cell);
        for variant in 0..8 {
            let (mut mutated_top, mut mutated_gufo) = (top.clone(), gufo.clone());
            let mut truncate = false;
            if variant > 0 {
                generator.mutate(&mut mutated_top, &mut mutated_gufo, &mut truncate);
            }
            let mut text = encode(cell, mutated_top, &mutated_gufo);
            if truncate {
                let length = generator.random.below(text.len() + 1);
                text.truncate(length);
            }
            harness.check(
                totals,
                cell,
                &post(text, &content_type),
                &format!("grid {body}.{variant}"),
            );
        }
    }
}

fn base() -> Members {
    vec![member("model", "\"minimax-h3\""), member("prompt", "\"x\""), member("seconds", "5")]
}

fn with(mut members: Members, more: &[Member]) -> Members {
    for extra in more {
        remove(&mut members, &extra.name);
        members.push(extra.clone());
    }
    members
}

fn json_edges(harness: &Harness<'_>, images: &Fixtures, totals: &mut Totals) {
    let mut check = |body: Vec<u8>, label: &str, content_type: &str| {
        harness.check(totals, Cell::Json, &post(body, content_type), label);
    };
    for body in [
        "[]",
        "\"x\"",
        "5",
        "{",
        "",
        "null",
        "{}",
        "{\"model\":1}",
        "{\"model\":\"a\",\"model\":\"b\"}",
    ] {
        check(body.as_bytes().to_vec(), &format!("json {body}"), "application/json");
    }
    let quoted = |text: String| format!("\"{text}\"");
    let edges: Vec<Vec<Member>> = vec![
        vec![member("input_reference", "null")],
        vec![member("references", "[]")],
        vec![member("references", "1"), member("model", "1")],
        vec![member("first_frame", "\"data:image/png;base64,!!!\"")],
        vec![member(
            "first_frame",
            quoted(format!(
                "data:text/plain;base64,{}",
                gufo_base64::encode_to_string(&images.valid[0])
            )),
        )],
        vec![member("last_frame", "\"http://x\"")],
        vec![member("first_frame", "7")],
        vec![member("last_frame", "null")],
        vec![
            member("first_frame", quoted(data_url(&images.truncated))),
            member("last_frame", "\"http://x\""),
        ],
        vec![member("last_frame", quoted(data_url(&images.blob)))],
        vec![member("seconds", "1e21")],
        vec![member("seconds", "-0")],
        vec![member("seconds", "5.50")],
        vec![member("seconds", "true")],
        vec![member("seconds", "\"\"")],
        vec![member("model", "\"\"")],
        vec![member("model", "\"sora-2-pro\"")],
        vec![member("model", "\"minimax-h3-turbo\"")],
        vec![member("model", "\"MiniMax-H3\"")],
        vec![member("size", "null")],
        vec![member("prompt", "\"\"")],
        vec![member("gufo", "[]")],
        vec![member("gufo", "{\"seed\":-0}")],
        vec![member("gufo", "{\"seed\":1e300}")],
        vec![member("gufo", "{\"frames\":121.0}")],
        vec![member("gufo", "{\"preset\":null}")],
    ];
    for more in &edges {
        let label = format!("json {}", printable(&json(more), 80));
        check(json(&with(base(), more)), &label, "application/json");
    }
    // The media type check: C isspace trims, ASCII case folds.
    let body = json(&base());
    for content_type in [
        "application/json",
        " Application/JSON ; charset=utf-8",
        "application/json\x0b",
        "\x0bapplication/json",
        "application/json\x0b;x",
        "\x0capplication/json\r\n",
        "\tAPPLICATION/json",
        "\u{a0}application/json",
        "application/jsonx",
        "text/plain",
        "multipart/mixed",
        " ",
        ";",
        "application/json;x",
        "APPLICATION/JSO",
    ] {
        check(
            body.clone(),
            &format!("type {}", printable(content_type.as_bytes(), 80)),
            content_type,
        );
    }
    check(body, "no type", "");
}

fn form_edges(harness: &Harness<'_>, images: &Fixtures, totals: &mut Totals) {
    let typed = form_type();
    let mut check = |body: Vec<u8>, label: &str, content_type: &str| {
        harness.check(totals, Cell::Form, &post(body, content_type), label);
    };
    let form_base =
        vec![member("model", "minimax-h3"), member("prompt", "x"), member("seconds", "5")];
    let edge = |more: &[Member]| form(&with(form_base.clone(), more));
    // Form text is bytes and must reach the request byte for byte.
    check(edge(&[member("prompt", b"\xff\xfe")]), "prompt ff fe", &typed);
    check(edge(&[member("prompt", b"caf\xe9")]), "prompt latin-1", &typed);
    check(edge(&[member("size", b"\xff")]), "size ff", &typed);
    check(edge(&[member("seconds", b"\xff")]), "seconds ff", &typed);
    check(edge(&[member("model", b"\xff")]), "model ff", &typed);
    {
        let mut repeat = form_base.clone();
        let named = |value: &str| Member { name: b"\xff".to_vec(), ..member("", value) };
        repeat.push(named("a"));
        repeat.push(named("b"));
        check(form(&repeat), "name ff repeated", &typed);
    }
    check(edge(&[member("gufo", b"\xff")]), "gufo ff", &typed);
    check(edge(&[member("gufo", "{\"seed\":3}")]), "gufo object", &typed);
    check(edge(&[member("gufo", "[1]")]), "gufo array", &typed);
    check(edge(&[member("gufo", "{")]), "gufo invalid", &typed);
    check(edge(&[file("gufo", "{\"seed\":3}")]), "gufo file", &typed);
    check(edge(&[file("model", "minimax-h3")]), "model file", &typed);
    check(edge(&[file("prompt", "x")]), "prompt file", &typed);
    check(edge(&[file("seconds", "5")]), "seconds file", &typed);
    check(edge(&[member("input_reference", "x")]), "input_reference", &typed);
    check(edge(&[file("first_frame", &images.valid[1])]), "first upload", &typed);
    check(edge(&[file("last_frame", "")]), "empty upload", &typed);
    check(edge(&[file("first_frame", &images.truncated)]), "truncated upload", &typed);
    check(edge(&[file("last_frame", &images.blob)]), "blob upload", &typed);
    check(edge(&[member("first_frame", data_url(&images.valid[0]))]), "text data URL", &typed);
    check(edge(&[member("first_frame", "http://x")]), "text http", &typed);
    check(edge(&[file("other", "x")]), "other file", &typed);
    // Field limits: 16 fields pass, 17 do not; a repeat before or after a
    // bad `gufo` field.
    let mut many = form_base.clone();
    let mut i = 0;
    while many.len() < 16 {
        many.push(member(&format!("f{i}"), "x"));
        i += 1;
    }
    check(form(&many), "16 fields", &typed);
    many.push(member("f99", "x"));
    check(form(&many), "17 fields", &typed);
    check(
        form(&with(form_base.clone(), &[member("x", "1"), member("gufo", "{")])),
        "bad gufo",
        &typed,
    );
    {
        let mut repeat = form_base.clone();
        repeat.push(member("prompt", "y"));
        repeat.push(member("gufo", "{"));
        check(form(&repeat), "repeat before bad gufo", &typed);
        let mut late = form_base.clone();
        late.insert(0, member("gufo", "{"));
        late.push(member("prompt", "y"));
        check(form(&late), "repeat after bad gufo", &typed);
    }
    // Malformed forms.
    let body = form(&form_base);
    check(body.clone(), "no boundary", "multipart/form-data");
    check(body.clone(), "bad boundary", "multipart/form-data; boundary=");
    check(body.clone(), "other boundary", "multipart/form-data; boundary=zz");
    check(body[..body.len() - 12].to_vec(), "no closing boundary", &typed);
    let raw = |headers: &str| {
        format!("--{BOUNDARY}\r\n{headers}\r\n\r\nx\r\n--{BOUNDARY}--\r\n").into_bytes()
    };
    check(raw("Content-Type: x"), "no name", &typed);
    check(raw("bad header"), "bad headers", &typed);
    // An upload one byte over the encoded image limit, built in place.
    let mut large = form(&form_base);
    large.truncate(large.len() - BOUNDARY.len() - 6);
    large.extend_from_slice(
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"first_frame\"; \
             filename=\"f.png\"\r\n\r\n"
        )
        .as_bytes(),
    );
    large.resize(large.len() + MAX_ENCODED_IMAGE_BYTES + 1, b'x');
    large.extend_from_slice(format!("\r\n--{BOUNDARY}--\r\n").as_bytes());
    check(large, "upload 20 MiB + 1", &typed);
}

/// Never ready: no storage, inventory or generation is touched.
fn service() -> VideoJobService {
    VideoJobService::new(VideoJobServiceOptions {
        model_aliases: vec!["sora-2".into(), "video".into()],
        validate_model_inventory: false,
        model: Some(FakeVideoModel::failing()),
        ..VideoJobServiceOptions::default()
    })
}

#[test]
fn video_request_matches_its_reference() {
    logging::set_level(LogLevel::Error);
    let images = fixtures();
    let service = service();
    assert!(!service.ready());
    let harness = Harness { service: &service };
    let start = Instant::now();
    let mut totals = Totals::default();
    let mut generator = Generator { random: Random::new(1506), images: &images };
    grid(&harness, &mut generator, Cell::Json, &mut totals);
    grid(&harness, &mut generator, Cell::Form, &mut totals);
    json_edges(&harness, &images, &mut totals);
    form_edges(&harness, &images, &mut totals);
    for (cell, name) in CELL_NAMES.iter().enumerate() {
        println!("{name:<9} accepted {}/{}", totals.accepted[cell], totals.cases[cell]);
    }
    println!(
        "video_request: {} cases, {} differences, {:.3} s",
        totals.cases[0] + totals.cases[1],
        totals.differences,
        start.elapsed().as_secs_f64()
    );
    assert_eq!(totals.differences, 0);
    // Both cells reach admission as well as rejections.
    assert!(totals.accepted.iter().all(|&accepted| accepted > 0));
}

/// A few answers spelled out, so the comparison above cannot pass on two
/// paths that agree on nothing useful.
#[test]
fn known_answers() {
    let images = fixtures();
    let service = service();
    let decode = |body: Vec<u8>, content_type: &str| match decode_video_request(
        &post(body, content_type),
        &service,
    )
    .unwrap()
    {
        Ok(job) => describe_request(&job),
        Err(response) => describe_response(&response),
    };
    let alias = decode(
        json(&[
            member("model", "\"video\""),
            member("prompt", "\"p\""),
            member("seconds", "5"),
            member("first_frame", &images.urls[1]),
        ]),
        "application/json",
    );
    assert!(alias.starts_with("model=minimax-h3 prompt=p size=512x512 seconds=5 format=mp4"));
    assert!(alias.contains(" preset=exact-512 internal=512x512 output=512x512 frames=124 "));
    assert!(alias.contains(&format!(" first={}/", images.valid[1].len())));
    assert!(alias.ends_with(" last=0/1469598103934665603"));
    let ppm = decode(
        form(&[
            member("model", "minimax-h3-dev"),
            member("prompt", b"caf\xe9"),
            member("seconds", "1"),
            member("size", "256x256"),
            member("gufo", "{\"output_format\":\"ppm\",\"seed\":7}"),
            file("last_frame", &images.valid[0]),
        ]),
        &form_type(),
    );
    assert!(ppm.starts_with("model=minimax-h3-dev prompt=caf\u{fffd} size=256x256 seconds=1"));
    assert!(ppm.contains(" format=ppm seed=7 preset=development-256 "));
    assert!(ppm.contains(" flags=100 selected=11, first=0/"));
    let bad = decode(
        form(&[
            member("model", "minimax-h3"),
            member("prompt", "p"),
            member("seconds", "5"),
            file("first_frame", &images.blob),
        ]),
        &form_type(),
    );
    assert_eq!(
        bad,
        "400 Bad Request {\"error\":{\"message\":\"'first_frame' is not a decodable PNG, JPEG, or \
         WebP image\",\"type\":\"invalid_request_error\",\"code\":\"invalid_frame_image\"}}"
    );
}

/// Gufo's `--timing N`: the two timing bodies, rejected at their last
/// keyframe, per call on each path (`cargo test --release -- --ignored`).
#[test]
#[ignore = "timing, on demand"]
fn timing() {
    const REPEATS: u32 = 20;
    logging::set_level(LogLevel::Error);
    let images = fixtures();
    let service = service();
    let first = png(1024, 1024, true);
    let fields = vec![
        member("model", "minimax-h3"),
        member("size", "512x512"),
        member("seconds", "5"),
        member("prompt", "a fox"),
        file("first_frame", &first),
        file("last_frame", &images.blob),
    ];
    let json_members = vec![
        member("model", "\"minimax-h3\""),
        member("size", "\"512x512\""),
        member("seconds", "\"5\""),
        member("prompt", "\"a fox\""),
        member("first_frame", format!("\"{}\"", data_url(&first))),
        member("last_frame", format!("\"{}\"", data_url(&images.blob))),
    ];
    let requests =
        [post(json(&json_members), "application/json"), post(form(&fields), &form_type())];
    for (cell, request) in requests.iter().enumerate() {
        let recording = video_api_reference::VideoJobService::new(&service);
        let start = Instant::now();
        for _ in 0..REPEATS {
            let _ = video_api_reference::handle_video_api_request(request, &recording);
        }
        let old = start.elapsed().as_secs_f64() * 1e3 / f64::from(REPEATS);
        let start = Instant::now();
        for _ in 0..REPEATS {
            let _ = decode_video_request(request, &service);
        }
        let now = start.elapsed().as_secs_f64() * 1e3 / f64::from(REPEATS);
        let decoded = decode_video_request(request, &service).unwrap();
        let rejected =
            decoded.err().map(|response| String::from_utf8_lossy(&response.body).into_owned());
        assert!(
            rejected.is_some_and(|body| body.contains("'last_frame' is not a decodable")),
            "timing body {} was not rejected at last_frame",
            CELL_NAMES[cell]
        );
        println!(
            "timing {} ({} bytes, {REPEATS} calls): reference {old:.3} ms, Rust {now:.3} ms",
            CELL_NAMES[cell],
            request.body.len()
        );
    }
}
