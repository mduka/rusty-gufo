//! Shared helpers of the text tests (`tests/text/text_tests.cpp`): the
//! goldens, the conversion of a golden's messages and the check groups.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::sync::OnceLock;

use gufo_inkling2::text::chat_template::{
    Content, ContentPart, Message, PartKind, RenderOptions, Tool, ToolCall,
};
use gufo_inkling2::text::json::{self, DumpOptions, Value};
use gufo_inkling2::text::tokenizer::{TokenId, Tokenizer};
use gufo_inkling2::text::unicode;

/// `tests/fixtures/<name>`.
pub fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

/// A golden's JSON, parsed by the module under test as C++ does
/// (`LoadJson`).
pub fn load_json(name: &str) -> Value {
    let text = std::fs::read(fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    json::parse(&text).unwrap_or_else(|e| panic!("cannot parse {name}: {e}"))
}

/// The tokenizer of the GGUF that `GUFO_INKLING2_MODEL` names, built once
/// per test binary (`LoadTokenizer`). The model tests fail without it,
/// since a missing model is not a pass.
pub fn tokenizer() -> &'static Tokenizer {
    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();
    TOKENIZER.get_or_init(|| {
        let path = std::env::var_os("GUFO_INKLING2_MODEL")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                panic!(
                    "GUFO_INKLING2_MODEL must name the Inkling 2 Mini GGUF (only its tokenizer \
                     metadata is read): the models feature runs the tokenizer checks"
                )
            });
        Tokenizer::from_gguf_path(&path)
            .unwrap_or_else(|e| panic!("cannot load the tokenizer from {}: {e}", path.display()))
    })
}

/// A golden's id list (`ToIds`).
pub fn ids(a: &Value) -> Vec<TokenId> {
    a.items().iter().map(|x| x.str().parse().expect("a token id")).collect()
}

/// `Ids`: the first 24 ids.
pub fn show_ids(v: &[TokenId]) -> String {
    let shown: Vec<String> = v.iter().take(24).map(|id| id.to_string()).collect();
    format!("[{}{}]", shown.join(","), if v.len() > 24 { ",..." } else { "" })
}

pub fn hex(s: &[u8]) -> String {
    s.iter().map(|b| format!("{b:02x}")).collect()
}

/// A short quoted excerpt of a text for messages.
pub fn excerpt(s: &[u8]) -> String {
    let cut = &s[..s.len().min(60)];
    json::quote_string(&String::from_utf8_lossy(cut))
}

/// Whether every code point of `s` decodes (`ValidUtf8`).
pub fn valid_utf8(s: &[u8]) -> bool {
    let mut i = 0;
    while i < s.len() {
        let d = unicode::decode_utf8(s, i);
        if d.cp >= 0x11_0000 {
            return false;
        }
        i += usize::from(d.len);
    }
    true
}

/// A group of checks that reports its first failures together (`Group`).
pub struct Group {
    name: &'static str,
    pass: usize,
    fail: usize,
    /// The first six failures.
    failures: Vec<String>,
}

impl Group {
    pub fn new(name: &'static str) -> Self {
        Self { name, pass: 0, fail: 0, failures: Vec::new() }
    }

    pub fn record(&mut self, ok: bool, what: impl FnOnce() -> String) {
        if ok {
            self.pass += 1;
            return;
        }
        self.fail += 1;
        if self.failures.len() < 6 {
            self.failures.push(what());
        }
    }

    /// Prints the counts (`Summary`); fails with the first failures, or when
    /// the group checked nothing.
    pub fn finish(self) {
        println!("{:<34} {:5} passed, {} failed", self.name, self.pass, self.fail);
        assert!(
            self.fail == 0,
            "[{}] {} of {} failed:\n{}",
            self.name,
            self.fail,
            self.fail + self.pass,
            self.failures.join("\n")
        );
        assert!(self.pass > 0, "[{}] checked nothing", self.name);
    }
}

/// A golden's messages as the renderer's, or `None` when a part type is not
/// representable and the template raises (`ToMessages`).
pub fn to_messages(msgs: &Value) -> Option<Vec<Message>> {
    let mut out = Vec::new();
    for m in msgs.items() {
        let mut r = Message { role: m.find("role")?.str().to_owned(), ..Message::default() };
        r.content = match m.find("content") {
            None | Some(Value::Null) => Content::None,
            Some(Value::String(s)) => Content::Text(s.clone()),
            Some(Value::Array(items)) => {
                let mut parts = Vec::new();
                for p in items {
                    let part = if let Value::String(s) = p {
                        ContentPart::new(PartKind::Text, s.as_str())
                    } else {
                        let ty = p.find("type");
                        let t = ty.map_or("text", Value::str);
                        if ty.is_none() || t == "text" || t == "input_text" {
                            let text = p.find("text").filter(|v| v.is_string());
                            ContentPart::new(PartKind::Text, text.map_or("", Value::str))
                        } else if matches!(t, "image" | "input_image" | "image_url") {
                            ContentPart::new(PartKind::Image, "")
                        } else if matches!(t, "audio" | "input_audio" | "audio_url") {
                            ContentPart::new(PartKind::Audio, "")
                        } else {
                            return None;
                        }
                    };
                    parts.push(part);
                }
                Content::Parts(parts)
            }
            Some(_) => return None,
        };
        let text_of = |key: &str| {
            m.find(key).filter(|v| v.is_string()).map(|v| v.str().to_owned()).unwrap_or_default()
        };
        r.name = text_of("name");
        r.reasoning_content = text_of("reasoning_content");
        r.tool_call_id = text_of("tool_call_id");
        if let Some(Value::Array(calls)) = m.find("tool_calls") {
            for c in calls {
                let f = c.find("function").expect("a function");
                r.tool_calls.push(ToolCall {
                    id: c.find("id").map(|v| v.str().to_owned()).unwrap_or_default(),
                    name: f.find("name").expect("a name").str().to_owned(),
                    arguments_json: f
                        .find("arguments")
                        .map(|a| json::dump(a, &DumpOptions::default()))
                        .unwrap_or_default(),
                });
            }
        }
        out.push(r);
    }
    Some(out)
}

/// A golden render case as the renderer's input, or why it does not apply
/// to the port (`TestRender`).
pub struct RenderCase<'a> {
    pub name: &'a str,
    pub case: &'a Value,
    pub messages: Option<Vec<Message>>,
    pub tools: Vec<Tool>,
    pub options: RenderOptions,
}

/// The render goldens that apply: not marked `cpp_skip`, not the empty
/// conversation the template refuses before rendering, and no Python bool
/// effort. Returns them and the number skipped.
pub fn render_cases(goldens: &Value) -> (Vec<RenderCase<'_>>, usize) {
    let mut cases = Vec::new();
    let mut skipped = 0;
    for c in goldens.find("cases").expect("cases").items() {
        let want_err = c.find("error").is_some_and(Value::as_bool);
        let expected = c.find("expected").map_or("", Value::str);
        if c.find("cpp_skip").is_some()
            || (want_err && expected.starts_with("Cannot apply chat template to an empty"))
        {
            skipped += 1;
            continue;
        }
        let mut options = RenderOptions::default();
        match c.find("reasoning_effort") {
            Some(Value::String(e)) => options.effort_name = Some(e.clone()),
            // A Python bool: not representable.
            Some(Value::Bool(_)) => {
                skipped += 1;
                continue;
            }
            Some(Value::Null) | None => {}
            Some(e) => options.effort_number = Some(e.as_double()),
        }
        let tools = c
            .find("tools")
            .map(|t| {
                t.items()
                    .iter()
                    .map(|tool| Tool { definition_json: json::dump(tool, &DumpOptions::default()) })
                    .collect()
            })
            .unwrap_or_default();
        cases.push(RenderCase {
            name: c.find("name").expect("name").str(),
            case: c,
            messages: to_messages(c.find("messages").expect("messages")),
            tools,
            options,
        });
    }
    (cases, skipped)
}
