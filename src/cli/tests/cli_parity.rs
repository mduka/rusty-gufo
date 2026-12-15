//! Help, parse-error and exit-code parity with Gufo v0.42.0 for every
//! subcommand, as a process (Gufo #1518, #1580, `tests/cli/cli_parity.py`).
//!
//! `tests/fixtures/cli_parity/` holds Gufo 0.42.0's goldens verbatim: one
//! help text per parser (`<parser>.help.txt`, the extension providers'
//! options taken out) and one recorded invocation per line of `cases.jsonl`,
//! each ending in two unknown options so that parsing fails before anything
//! loads. Gufo 0.42.0 parses every command line with gufo-cli, which this
//! binary carries verbatim, so the commands rusty-gufo does not port parse as
//! Gufo's do and are refused only after their parser.
//! `tests/fixtures/serve_cli_cases.json` adds `gufo serve` cases that get past
//! the parser, recorded from Gufo's C++ build without its startup log lines
//! (`tests/reference/`); the ones whose parser Gufo 0.40.0 replaced replay
//! gufo-cli's reply. `tests/fixtures/video_cli_cases.json` adds `gufo video`
//! cases refused by the checks after the parser (`ResolveVideoOptions` of
//! Gufo 0.40.0's `src/cli/video/video.cpp`: its message, the usage, exit 2),
//! written from that source; they stop before anything loads or is written.
//! `rusty-gufo.json` lists where rusty-gufo differs on
//! purpose, each with its reason: its edits to the help texts and the cases
//! whose reply differs.
//!
//! Every probe runs as Gufo's do: an empty working directory, empty model,
//! extension, home and XDG directories, `LC_ALL=C`, stdin from /dev/null, a
//! timeout, and no files left behind.
//! cargo test -p gufo --test cli_parity

#![allow(clippy::unwrap_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt as _;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;

const WORKERS: usize = 4;
const TIMEOUT: Duration = Duration::from_secs(10);
/// The parsers Gufo's goldens cover (`PARSERS` of `cli_parity.py`).
const PARSERS: [&str; 22] = [
    "prompt",
    "chat",
    "bench",
    "eval",
    "video",
    "transcribe",
    "speak",
    "decide",
    "probe",
    "diagnose",
    "serve",
    "serve-llm",
    "serve-video",
    "serve-tts",
    "serve-asr",
    "serve-image",
    "serve-embedding",
    "serve-decision",
    "serve-rerank",
    "serve-audio-generation",
    "serve-frame-postprocess",
    "serve-object-generation",
];

/// A probe's arguments after `gufo`, as bytes.
type Argv = Vec<Vec<u8>>;
/// Variables a probe adds to the hermetic environment.
type Env = Vec<(String, String)>;
/// A recorded probe: arguments, environment and the stored reply.
type Case = (Argv, Env, Value);

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// A stored argument or stream: text, or `{"base64": ...}` bytes.
fn bytes(value: &Value) -> Vec<u8> {
    match value {
        Value::String(text) => text.as_bytes().to_vec(),
        Value::Object(object) => {
            let text = object["base64"].as_str().unwrap().as_bytes();
            gufo_base64::decode_to_vec(text, true, usize::MAX).unwrap()
        }
        other => panic!("not a byte string: {other}"),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Reply {
    exit: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// The hermetic directories and environment of every probe.
struct Runner {
    root: tempfile::TempDir,
    env: Vec<(String, OsString)>,
}

impl Runner {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let names =
            ["cwd", "models", "extensions", "home", "data", "cache", "config", "state", "tmp"];
        for name in names {
            std::fs::create_dir(root.path().join(name)).unwrap();
        }
        let mut env: Vec<(String, OsString)> = ["PATH", "LD_LIBRARY_PATH"]
            .into_iter()
            .filter_map(|key| std::env::var_os(key).map(|value| (key.to_owned(), value)))
            .collect();
        env.push(("LC_ALL".into(), "C".into()));
        for (key, name) in [
            ("GUFO_MODELS_DIR", "models"),
            ("GUFO_EXTENSIONS_DIR", "extensions"),
            ("HOME", "home"),
            ("XDG_DATA_HOME", "data"),
            ("XDG_CACHE_HOME", "cache"),
            ("XDG_CONFIG_HOME", "config"),
            ("XDG_STATE_HOME", "state"),
            ("TMPDIR", "tmp"),
        ] {
            env.push((key.into(), root.path().join(name).into()));
        }
        Self { root, env }
    }

    /// `gufo <argv>` with argv[0] `gufo`, so that no path reaches the help.
    fn run(&self, argv: &[Vec<u8>], extra: &[(String, String)]) -> Reply {
        let output = tempfile::tempdir_in(self.root.path().join("tmp")).unwrap();
        let (out, err) = (output.path().join("out"), output.path().join("err"));
        let mut child = Command::new(env!("CARGO_BIN_EXE_gufo"))
            .arg0("gufo")
            .args(argv.iter().map(|arg| OsString::from_vec(arg.clone())))
            .current_dir(self.root.path().join("cwd"))
            .env_clear()
            .envs(self.env.iter().map(|(key, value)| (key, value)))
            .envs(extra.iter().map(|(key, value)| (key, value)))
            .stdin(Stdio::null())
            .stdout(std::fs::File::create(&out).unwrap())
            .stderr(std::fs::File::create(&err).unwrap())
            .spawn()
            .unwrap();
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break Some(status);
            }
            if started.elapsed() > TIMEOUT {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        Reply {
            exit: status.and_then(|status| status.code()),
            stdout: std::fs::read(&out).unwrap(),
            stderr: std::fs::read(&err).unwrap(),
        }
    }

    fn run_all(&self, probes: &[(Argv, Env)]) -> Vec<Reply> {
        let next = AtomicUsize::new(0);
        let replies = Mutex::new(vec![None; probes.len()]);
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some((argv, env)) = probes.get(index) else {
                            break;
                        };
                        let reply = self.run(argv, env);
                        replies.lock().unwrap()[index] = Some(reply);
                    }
                });
            }
        });
        replies.into_inner().unwrap().into_iter().map(Option::unwrap).collect()
    }

    /// Files the probes left outside the empty directories.
    fn leftovers(&self) -> Vec<String> {
        fn walk(path: &Path, depth: usize, found: &mut Vec<String>) {
            for entry in std::fs::read_dir(path).unwrap() {
                let path = entry.unwrap().path();
                if depth > 0 {
                    found.push(path.display().to_string());
                }
                if path.is_dir() {
                    walk(&path, depth + 1, found);
                }
            }
        }
        let mut found = Vec::new();
        walk(self.root.path(), 0, &mut found);
        // The per-probe output directories live in tmp/.
        found.retain(|path| !path.contains("/tmp/"));
        found
    }
}

/// Gufo's `PROVIDER_BLOCK` and `PROVIDER_TAIL`: the options installed
/// extensions add, a block clap may also print last.
fn strip_provider_options(text: &str) -> String {
    let mut out = String::new();
    let mut lines = text.split_inclusive('\n');
    while let Some(line) = lines.next() {
        if line == "Provider options:\n" {
            let mut block = vec![line];
            let mut closed = false;
            for next in lines.by_ref() {
                block.push(next);
                if next == "\n" {
                    closed = true;
                    break;
                }
            }
            if closed {
                continue;
            }
            // The last block: its blank line before goes with it.
            if out.ends_with("\n\n") && block[1..].iter().all(|line| line.len() > 1) {
                out.pop();
                continue;
            }
            out.extend(block);
            continue;
        }
        out.push_str(line);
    }
    out
}

/// What rusty-gufo declares about Gufo's goldens.
struct Differences {
    /// The help texts after rusty-gufo's documented edits.
    helps: BTreeMap<String, String>,
    /// Replies that differ on purpose, by the probe's arguments.
    cases: BTreeMap<Vec<Vec<u8>>, Value>,
}

impl Differences {
    fn load() -> Self {
        let directory = fixtures().join("cli_parity");
        let declared: Value =
            serde_json::from_str(&read(&directory.join("rusty-gufo.json"))).unwrap();
        let mut helps = BTreeMap::new();
        for entry in std::fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            let Some(name) = path.file_name().unwrap().to_str().unwrap().strip_suffix(".help.txt")
            else {
                continue;
            };
            helps.insert(name.to_owned(), edit(name, read(&path), &declared["help"][name]));
        }
        let parsers: BTreeSet<&str> = PARSERS.into_iter().collect();
        assert!(helps.keys().map(String::as_str).eq(parsers), "one help text per parser");
        for name in declared["help"].as_object().unwrap().keys() {
            assert!(helps.contains_key(name), "edits of an unknown help {name}");
        }
        let mut cases = BTreeMap::new();
        for case in declared["cases"].as_array().unwrap() {
            assert!(!case["reason"].as_str().unwrap_or_default().is_empty(), "{case}");
            let argv: Vec<Vec<u8>> = case["argv"].as_array().unwrap().iter().map(bytes).collect();
            assert!(cases.insert(argv, case.clone()).is_none(), "{case}: listed twice");
        }
        Self { helps, cases }
    }

    /// A stored stdout: `@help:<parser>` is that parser's help text.
    fn stdout(&self, value: &Value) -> Vec<u8> {
        match value.as_str().and_then(|text| text.strip_prefix("@help:")) {
            Some(name) => self.helps[name].as_bytes().to_vec(),
            None => bytes(value),
        }
    }

    /// The `recorded` reply, or rusty-gufo's documented one for `argv`: the
    /// fields its entry gives replace the recorded ones, and its `edits`
    /// change the stdout as the help edits change a help text.
    fn expected(&self, argv: &[Vec<u8>], recorded: &Value) -> (Reply, Option<String>) {
        let exit = |value: &Value| value.as_i64().map(|exit| i32::try_from(exit).unwrap());
        let mut reply = Reply {
            exit: exit(&recorded["exit"]),
            stdout: self.stdout(&recorded["stdout"]),
            stderr: bytes(&recorded["stderr"]),
        };
        let Some(case) = self.cases.get(argv) else {
            return (reply, None);
        };
        if let Some(value) = case.get("exit") {
            reply.exit = exit(value);
        }
        if let Some(value) = case.get("stdout") {
            reply.stdout = self.stdout(value);
        }
        if let Some(value) = case.get("stderr") {
            reply.stderr = bytes(value);
        }
        if let Some(edits) = case.get("edits") {
            let text = String::from_utf8(reply.stdout).unwrap();
            reply.stdout = edit(&format!("{argv:?}"), text, edits).into_bytes();
        }
        (reply, Some(case["reason"].as_str().unwrap().to_owned()))
    }
}

/// `text` after `edits` (`[{"old", "new", "reason"}]`, in order), each of
/// whose old text occurs once.
fn edit(name: &str, mut text: String, edits: &Value) -> String {
    for edit in edits.as_array().map_or(&[][..], Vec::as_slice) {
        let old = edit["old"].as_str().unwrap();
        let new = edit["new"].as_str().unwrap();
        assert!(!edit["reason"].as_str().unwrap_or_default().is_empty(), "{name}: {edit}");
        assert_eq!(
            text.matches(old).count(),
            1,
            "{name}: the edit's text must occur once: {old:?}"
        );
        text = text.replacen(old, new, 1);
    }
    text
}

/// The reply as Gufo's goldens store it: help texts without the provider
/// options (rusty-gufo's built-in models stand in for Gufo's extensions).
fn normalize(reply: &Reply) -> Reply {
    let strip = |data: &[u8]| match std::str::from_utf8(data) {
        Ok(text) => strip_provider_options(text).into_bytes(),
        Err(_) => data.to_vec(),
    };
    Reply { exit: reply.exit, stdout: strip(&reply.stdout), stderr: strip(&reply.stderr) }
}

fn describe(argv: &[Vec<u8>], expected: &Reply, actual: &Reply) -> String {
    let text = |data: &[u8]| String::from_utf8_lossy(data).into_owned();
    let argv: Vec<String> = argv.iter().map(|arg| text(arg)).collect();
    let mut message = format!("gufo {argv:?}\n");
    if expected.exit != actual.exit {
        message += &format!("  exit {:?}, expected {:?}\n", actual.exit, expected.exit);
    }
    if expected.stderr != actual.stderr {
        message += &format!(
            "  stderr {:?}\n  expected {:?}\n",
            text(&actual.stderr),
            text(&expected.stderr)
        );
    }
    if expected.stdout != actual.stdout {
        let (actual, expected) = (text(&actual.stdout), text(&expected.stdout));
        let first = actual.lines().zip(expected.lines()).position(|(a, b)| a != b);
        let line = first.unwrap_or(actual.lines().count().min(expected.lines().count()));
        message += &format!(
            "  stdout differs at line {}: {:?}\n  expected {:?}\n",
            line + 1,
            actual.lines().nth(line).unwrap_or_default(),
            expected.lines().nth(line).unwrap_or_default()
        );
    }
    message
}

/// Replays `cases` (arguments, environment, stored reply) and returns the
/// mismatches and the number of cases each kind of difference covers.
fn replay(
    runner: &Runner,
    differences: &Differences,
    cases: &[Case],
) -> (Vec<String>, BTreeMap<&'static str, usize>) {
    let probes: Vec<_> = cases.iter().map(|(argv, env, _)| (argv.clone(), env.clone())).collect();
    let replies = runner.run_all(&probes);
    let mut failures = Vec::new();
    let mut counts = BTreeMap::new();
    for ((argv, _, stored), reply) in cases.iter().zip(&replies) {
        let actual = normalize(reply);
        let (expected, reason) = differences.expected(argv, stored);
        let kind = match &reason {
            Some(_) => "documented",
            None if stored["stdout"].as_str().is_some_and(|out| {
                out.strip_prefix("@help:").is_some_and(|name| {
                    read(&fixtures().join(format!("cli_parity/{name}.help.txt")))
                        != differences.helps[name]
                })
            }) =>
            {
                "edited help"
            }
            None => "equal",
        };
        *counts.entry(kind).or_default() += 1;
        if actual != expected {
            let why =
                reason.map(|reason| format!("  (documented: {reason})\n")).unwrap_or_default();
            failures.push(describe(argv, &expected, &actual) + &why);
        }
    }
    (failures, counts)
}

fn report(failures: &[String], counts: &BTreeMap<&str, usize>) {
    if !failures.is_empty() {
        let shown: Vec<&str> = failures.iter().take(40).map(String::as_str).collect();
        panic!(
            "{} of {} cases differ ({counts:?}):\n{}",
            failures.len(),
            counts.values().sum::<usize>(),
            shown.join("\n")
        );
    }
    eprintln!("{counts:?}");
}

/// Gufo's goldens: `<parser> --help` equals the help text after the
/// documented edits, and every recorded invocation replies as recorded.
#[test]
fn gufo_cli_parity_cases() {
    let differences = Differences::load();
    let runner = Runner::new();
    let text = read(&fixtures().join("cli_parity/cases.jsonl"));
    let cases: Vec<_> = text
        .lines()
        .map(|line| {
            let case: Value = serde_json::from_str(line).unwrap();
            let argv: Vec<Vec<u8>> = case["argv"].as_array().unwrap().iter().map(bytes).collect();
            (argv, Vec::new(), case)
        })
        .collect();
    assert!(cases.len() > 700, "{}", cases.len());
    // Each documented case is one of the recorded ones.
    let serve = serve_cases();
    let recorded: Vec<&Vec<Vec<u8>>> =
        cases.iter().map(|case| &case.0).chain(serve.iter().map(|case| &case.0)).collect();
    for argv in differences.cases.keys() {
        assert!(recorded.contains(&argv), "a documented case was not recorded: {argv:?}");
    }
    let (mut failures, counts) = replay(&runner, &differences, &cases);
    for (name, help) in &differences.helps {
        let prefix: Vec<Vec<u8>> = match name.strip_prefix("serve-") {
            Some(modality) => vec![b"serve".to_vec(), modality.as_bytes().to_vec()],
            None => vec![name.as_bytes().to_vec()],
        };
        let argv: Vec<Vec<u8>> = prefix.into_iter().chain([b"--help".to_vec()]).collect();
        let reply = normalize(&runner.run(&argv, &[]));
        let expected = Reply { exit: Some(0), stdout: help.as_bytes().to_vec(), stderr: vec![] };
        if reply != expected {
            failures.push(format!("the help of {name}:\n{}", describe(&argv, &expected, &reply)));
        }
    }
    let leftovers = runner.leftovers();
    assert!(leftovers.is_empty(), "the probes wrote files: {leftovers:?}");
    report(&failures, &counts);
}

/// `serve_cli_cases.json`: arguments after `gufo serve`, environment and
/// reply.
fn serve_cases() -> Vec<Case> {
    command_cases("serve_cli_cases.json", b"serve")
}

/// The cases of `file`: arguments after `gufo <command>`, environment and
/// reply.
fn command_cases(file: &str, command: &[u8]) -> Vec<Case> {
    let cases: Value = serde_json::from_str(&read(&fixtures().join(file))).unwrap();
    cases
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let args = case["args"].as_array().unwrap().iter().map(bytes);
            let argv: Vec<Vec<u8>> = std::iter::once(command.to_vec()).chain(args).collect();
            let env: Vec<(String, String)> = case["env"].as_object().map_or_else(Vec::new, |env| {
                env.iter()
                    .map(|(key, value)| (key.clone(), value.as_str().unwrap().to_owned()))
                    .collect()
            });
            (argv, env, case.clone())
        })
        .collect()
}

/// `serve_cli_cases.json`: `gufo serve` invocations that reach the checks
/// after the parser, with their environment.
#[test]
fn gufo_serve_cases() {
    let differences = Differences::load();
    let runner = Runner::new();
    let cases = serve_cases();
    assert!(cases.len() > 100, "{}", cases.len());
    let (failures, counts) = replay(&runner, &differences, &cases);
    let leftovers = runner.leftovers();
    assert!(leftovers.is_empty(), "the probes wrote files: {leftovers:?}");
    report(&failures, &counts);
}

/// `video_cli_cases.json`: `gufo video` invocations refused by the checks
/// after the parser, before the model loads or a report is written.
#[test]
fn gufo_video_cases() {
    let differences = Differences::load();
    let runner = Runner::new();
    let cases = command_cases("video_cli_cases.json", b"video");
    assert!(cases.len() > 10, "{}", cases.len());
    let (failures, counts) = replay(&runner, &differences, &cases);
    let leftovers = runner.leftovers();
    assert!(leftovers.is_empty(), "the probes wrote files: {leftovers:?}");
    report(&failures, &counts);
}
