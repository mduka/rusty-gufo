//! `gufo model` end to end against a private store and a local server that
//! answers like Hugging Face: `/resolve` redirects to a CDN host that serves
//! byte ranges, `/api/models/<repo>/tree` lists a repository (Gufo 0.41.0's
//! `tests/extensions/model_cli_test.py`, without its extension store and
//! registry). Each test runs again in a child process whose environment
//! names its store, as gufo-extension-manager reads `GUFO_MODELS_DIR` from
//! the process. Nothing leaves 127.0.0.1:
//! cargo test -p gufo-model --test model_cli

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::io::{BufRead as _, BufReader, Write as _};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gufo_model::download::Options;
use gufo_model::source::{Hub, ModelSource, SourceComponent, SourceModel};
use gufo_model::{Builtins, Console, Context, Environment, Error};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const TOKEN: &str = "hf_fixture_token";
/// The tests' range size: files above it are fetched in ranges.
const CHUNK: u64 = 1 << 20;

fn sha256(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|byte| format!("{byte:02x}")).collect()
}

fn git_blob_id(data: &[u8]) -> String {
    let mut hasher = gufo_sha1::Sha1::new();
    hasher.update(format!("blob {}\0", data.len()).as_bytes());
    hasher.update(data);
    hasher.finish().iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The child process's root directory, set by its parent.
const CHILD: &str = "GUFO_MODEL_CLI_TEST_ROOT";

/// A test's private directory, its store `<root>/<store>`.
struct Root(PathBuf);

impl Root {
    /// In the child, the root of `test`. Here, `None` once `test` passed in
    /// a child process started with `GUFO_MODELS_DIR` at `<root>/<store>`.
    fn new(test: &str, store: &str) -> Option<Self> {
        if let Some(root) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root);
            assert_eq!(std::env::var_os("GUFO_MODELS_DIR"), Some(root.join(store).into()));
            return Some(Self(root));
        }
        let root = tempfile::tempdir().unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test])
            .env(CHILD, root.path())
            .env("GUFO_MODELS_DIR", root.path().join(store))
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&output.stdout);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{test} failed in its child process:\n{report}{errors}");
        assert!(report.contains("1 passed"), "{test} did not run:\n{report}");
        None
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

/// Deterministic bytes.
fn noise(seed: u64, length: usize) -> Vec<u8> {
    let mut state = seed | 1;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

#[derive(Debug, Clone)]
struct Request {
    path: String,
    authorization: Option<String>,
    range: Option<String>,
}

#[derive(Default)]
struct State {
    /// Repository → path → content.
    repos: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    /// `repo/path` whose tree entry gives a wrong Git object ID.
    wrong_oid: Vec<String>,
    requests: Mutex<Vec<Request>>,
    /// Cut the first response for the first range of a file larger than two
    /// ranges after 512 KiB, once.
    break_first_range: AtomicBool,
    broken: AtomicBool,
}

/// The fake Hub: a thread per connection, HTTP/1.1 with keep-alive.
struct FakeHub {
    port: u16,
    state: Arc<State>,
}

impl FakeHub {
    fn start(state: State) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let state = Arc::new(state);
        let shared = Arc::clone(&state);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let state = Arc::clone(&shared);
                std::thread::spawn(move || serve(stream, &state, port));
            }
        });
        Self { port, state }
    }

    fn requests(&self) -> Vec<Request> {
        self.state.requests.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.state.requests.lock().unwrap().clear();
    }
}

fn respond(
    stream: &mut TcpStream,
    status: &str,
    headers: &[(&str, String)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\n", body.len());
    for (name, value) in headers {
        head += &format!("{name}: {value}\r\n");
    }
    head += "\r\n";
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)
}

fn serve(stream: TcpStream, state: &State, port: u16) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut stream = stream;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let path = line.split_whitespace().nth(1).unwrap_or_default().to_owned();
        let mut headers = BTreeMap::new();
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).unwrap_or(0) == 0 {
                return;
            }
            let header = header.trim_end();
            if header.is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
            }
        }
        let request = Request {
            path: path.clone(),
            authorization: headers.get("authorization").cloned(),
            range: headers.get("range").cloned(),
        };
        state.requests.lock().unwrap().push(request.clone());
        if handle(&mut stream, state, port, &request).is_err() {
            return;
        }
    }
}

/// Answers one request; an error closes the connection.
fn handle(
    stream: &mut TcpStream,
    state: &State,
    port: u16,
    request: &Request,
) -> std::io::Result<()> {
    let path = request.path.as_str();
    if let Some(rest) = path.strip_prefix("/api/models/") {
        let (repo, tail) = rest.split_once("/tree/").unwrap_or((rest, ""));
        let Some(files) =
            state.repos.get(repo).filter(|_| tail == format!("{REVISION}?recursive=true"))
        else {
            return respond(stream, "404 Not Found", &[], b"");
        };
        let mut tree = vec![json!({"type": "directory", "path": "docs"})];
        for (name, data) in files {
            let mut entry = json!({"type": "file", "path": name, "size": data.len(),
                                   "oid": git_blob_id(data)});
            if state.wrong_oid.contains(&format!("{repo}/{name}")) {
                entry["oid"] = json!("0".repeat(40));
            }
            if name.ends_with(".bin") {
                entry["lfs"] = json!({"oid": sha256(data), "size": data.len()});
            }
            tree.push(entry);
        }
        return respond(stream, "200 OK", &[], Value::Array(tree).to_string().as_bytes());
    }
    if let Some((repo, file)) = path.split_once(&format!("/resolve/{REVISION}/")) {
        let repo = repo.trim_start_matches('/');
        let Some(data) = state.repos.get(repo).and_then(|files| files.get(file)) else {
            return respond(stream, "404 Not Found", &[], b"");
        };
        if file == "gated.bin"
            && request.authorization.as_deref() != Some(&format!("Bearer {TOKEN}"))
        {
            return respond(stream, "401 Unauthorized", &[], b"");
        }
        // Another host name: the token must not follow the redirect.
        let location = format!("http://localhost:{port}/cdn/{}", sha256(data));
        return respond(stream, "302 Found", &[("Location", location)], b"");
    }
    if let Some(sha) = path.strip_prefix("/cdn/") {
        let Some(data) =
            state.repos.values().flat_map(BTreeMap::values).find(|data| sha256(data) == sha)
        else {
            return respond(stream, "404 Not Found", &[], b"");
        };
        let (mut begin, mut end) = (0, data.len() - 1);
        if let Some(range) = &request.range {
            let (first, last) = range.trim_start_matches("bytes=").split_once('-').unwrap();
            begin = first.parse().unwrap();
            end = last.parse::<usize>().unwrap().min(data.len() - 1);
        }
        let body = &data[begin..=end];
        let content_range = format!("bytes {begin}-{end}/{}", data.len());
        if data.len() as u64 > 2 * CHUNK
            && begin == 0
            && end > 0
            && state.break_first_range.load(Ordering::SeqCst)
            && !state.broken.swap(true, Ordering::SeqCst)
        {
            let head = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: {content_range}\r\n\r\n",
                body.len()
            );
            stream.write_all(head.as_bytes())?;
            stream.write_all(&body[..512 << 10])?;
            return Err(std::io::Error::other("cut"));
        }
        return respond(stream, "206 Partial Content", &[("Content-Range", content_range)], body);
    }
    respond(stream, "404 Not Found", &[], b"")
}

fn component(
    role: &str,
    option: &str,
    install: &str,
    include: &[&str],
    entry: Option<&str>,
) -> Value {
    let mut item = json!({"role": role, "option": option, "install": install,
                          "source": {"hf": "owner/repo", "revision": REVISION}, "include": include});
    if let Some(entry) = entry {
        item["entry"] = json!(entry);
    }
    item
}

/// The lock of `item` over `files`: exact paths and `prefix*` patterns.
fn lock_entry(item: &Value, files: &BTreeMap<String, Vec<u8>>) -> Value {
    let include: Vec<&str> =
        item["include"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let pinned: Vec<Value> = files
        .iter()
        .filter(|(path, _)| {
            include.iter().any(|glob| {
                *glob == path.as_str()
                    || glob.strip_suffix('*').is_some_and(|prefix| path.starts_with(prefix))
            })
        })
        .map(|(path, data)| json!({"path": path, "size": data.len(), "sha256": sha256(data)}))
        .collect();
    json!({"source": item["source"], "include": item["include"], "exclude": [], "files": pinned})
}

/// One manifest pair: `models` (id → components) with their locks.
fn manifest(
    name: &str,
    version: &str,
    models: &[(&str, Vec<Value>)],
    files: &BTreeMap<String, Vec<u8>>,
) -> (String, String) {
    let declared: Vec<Value> = models
        .iter()
        .map(|(id, components)| {
            json!({"id": id, "provider": "fixture", "license": "mit",
                   "description": format!("Fixture {id}"), "components": components})
        })
        .collect();
    let mut locks = serde_json::Map::new();
    for (id, components) in models {
        let mut roles = serde_json::Map::new();
        for item in components {
            roles.insert(item["role"].as_str().unwrap().to_owned(), lock_entry(item, files));
        }
        locks.insert((*id).to_owned(), Value::Object(roles));
    }
    (
        json!({"schema": 1, "name": name, "version": version, "models": declared}).to_string(),
        json!({"schema": 1, "models": locks}).to_string(),
    )
}

fn context(root: &Path, hub: &FakeHub, builtins: Builtins) -> Context {
    let mut environment = Environment::default();
    environment.set("HF_ENDPOINT", format!("http://127.0.0.1:{}", hub.port));
    environment.set("HF_HOME", root.join("hf"));
    environment.set("HOME", root);
    Context { builtins, environment, download: Options { connections: 16, chunk_bytes: CHUNK } }
}

struct Output {
    status: i32,
    out: String,
    err: String,
}

fn gufo(context: &Context, args: &[&str]) -> Output {
    let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let status = gufo_model::run(context, &args, &mut Console::new(&mut out, &mut err, false));
    Output { status, out: String::from_utf8(out).unwrap(), err: String::from_utf8(err).unwrap() }
}

/// The exit status, standard output and standard error.
fn exactly(output: Output, status: i32, out: &str, err: &str) {
    assert_eq!((output.status, output.out.as_str()), (status, out), "{}", output.err);
    assert_eq!(output.err, err);
}

/// The table row of `id`, its cells separated by one space.
fn table_row(text: &str, id: &str) -> String {
    text.lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .find(|cells| cells.first() == Some(&id))
        .unwrap_or_else(|| panic!("no row {id}:\n{text}"))
        .join(" ")
}

fn ok(context: &Context, args: &[&str]) -> Output {
    let output = gufo(context, args);
    assert_eq!(output.status, 0, "gufo model {args:?}:\n{}\n{}", output.out, output.err);
    output
}

fn listing(context: &Context) -> Value {
    serde_json::from_str(&ok(context, &["list", "--json"]).out).unwrap()
}

fn row<'a>(listing: &'a Value, id: &str) -> &'a Value {
    listing["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == id)
        .unwrap_or_else(|| panic!("no row {id} in {listing}"))
}

fn resolve(context: &Context, args: &[&str]) -> Result<Vec<String>, Error> {
    let args: Vec<String> = args.iter().map(|arg| (*arg).to_owned()).collect();
    gufo_model::resolve_model_arguments(context, &args)
}

fn blobs(store: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(store.join("blobs"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn install_verify_and_remove() {
    let Some(root) = Root::new("install_verify_and_remove", "models") else {
        return;
    };
    let files: BTreeMap<String, Vec<u8>> = [
        // Four of the tests' ranges, the first cut once.
        ("weights/big.bin", noise(1, (3 * CHUNK + 4321) as usize)),
        ("weights/config.json", b"{\"fixture\": true}\n".to_vec()),
        ("extra.json", b"{\"extra\": true}\n".to_vec()),
        ("gated.bin", b"gated\n".to_vec()),
    ]
    .into_iter()
    .map(|(path, data)| (path.to_owned(), data))
    .collect();
    let mut state = State::default();
    state.repos.insert("owner/repo".into(), files.clone());
    state.break_first_range.store(true, Ordering::SeqCst);
    let hub = FakeHub::start(state);
    let weights =
        component("weights", "--model", "required", &["weights/*"], Some("weights/big.bin"));
    let extra = component("extra", "--extra-model", "optional", &["extra.json"], None);
    let gated = component("weights", "--model", "required", &["gated.bin"], None);
    let mut builtins = Builtins::default();
    let (models, lock) = manifest(
        "fixture_models",
        "1.0.0",
        &[("fixture-model", vec![weights, extra]), ("gated-model", vec![gated])],
        &files,
    );
    builtins.add_catalog(models, lock);
    // A lock for another selection: the model is not offered.
    let stale = component("weights", "--model", "required", &["extra.json"], None);
    let (models, lock) =
        manifest("fixture_stale", "1.0.0", &[("stale-model", vec![stale])], &files);
    builtins.add_catalog(
        models,
        lock.replace("\"include\":[\"extra.json\"]", "\"include\":[\"other\"]"),
    );
    let store = root.path().join("models");
    let mut context = context(root.path(), &hub, builtins);

    let report = listing(&context);
    assert_eq!(report["store"], store.to_str().unwrap());
    let source = format!("owner/repo@{REVISION}");
    let big = files["weights/big.bin"].len() + files["weights/config.json"].len();
    assert_eq!(
        *row(&report, "fixture-model"),
        json!({
            "id": "fixture-model", "extension": "fixture_models", "description": "Fixture fixture-model",
            "status": "available", "downloadable": true, "extensionStatus": "built-in",
            "extensionVersion": "1.0.0", "provider": "fixture", "license": "mit", "defaultBytes": big,
            "components": [
                {"role": "weights", "option": "--model", "install": "required", "source": source,
                 "bytes": big, "installed": false},
                {"role": "extra", "option": "--extra-model", "install": "optional", "source": source,
                 "bytes": files["extra.json"].len(), "installed": false}]})
    );
    assert!(report["models"].as_array().unwrap().iter().all(|row| row["id"] != "stale-model"));
    let problem = "fixture_stale: model stale-model: component weights: models.lock.json is stale; \
                   run tools/models/lock.py";
    assert_eq!(report["problems"], json!([problem]));
    let table = ok(&context, &["list"]);
    assert!(table.out.starts_with(&format!("Models (installed in {}):\n", store.display())));
    assert_eq!(
        table_row(&table.out, "fixture-model"),
        "fixture-model fixture_models 3 MB available Fixture fixture-model"
    );
    assert_eq!(table.err, format!("Warning: {problem}\n"));
    assert!(!store.join("installed.json").exists());

    // The help, the usage errors clap reports and a refused command.
    let help = ok(&context, &["--help"]);
    assert!(help.out.starts_with("Download and manage the model weights"), "{}", help.out);
    assert!(help.out.contains("\nUsage: gufo model <COMMAND>\n"), "{}", help.out);
    exactly(gufo(&context, &["-h"]), 0, &help.out, "");
    for (args, error) in [
        (&[][..], "error: 'gufo model' requires a subcommand but one was not provided\n"),
        (&["list", "x"], "error: unexpected argument 'x' found\n"),
        (&["list", "--registry"], "error: unexpected argument '--registry' found\n"),
        (&["install", "--json"], "error: unexpected argument '--json' found\n"),
        (
            &["update", "--connections", "65"],
            "error: invalid value '65' for '--connections <N>': takes a number from 1 to 64\n",
        ),
        (&["bogus"], "error: unrecognized subcommand 'bogus'\n"),
    ] {
        let output = gufo(&context, args);
        assert_eq!((output.status, output.out.as_str()), (2, ""), "{args:?}: {}", output.err);
        assert!(output.err.starts_with(error), "{args:?}: {}", output.err);
    }
    exactly(
        gufo(&context, &["verify", "fixture-model"]),
        1,
        "",
        "Error: model fixture-model is not installed\n",
    );
    assert!(!store.join("installed.json").exists());

    let missing = resolve(&context, &["prompt", "--model", "fixture-model"]).unwrap_err();
    assert_eq!(
        missing.to_string(),
        "model fixture-model is not installed; run gufo model install fixture-model"
    );
    let unknown = ["serve", "llm", "--model", "not-a-model", "-m", "Upper/Case"];
    assert_eq!(resolve(&context, &unknown).unwrap(), unknown);

    // Without a token the gated file is refused, with a hint.
    let denied = gufo(&context, &["install", "gated-model"]);
    exactly(
        denied,
        1,
        "Installing gated-model from fixture_models 1.0.0, license mit: weights (0 MB)\n",
        "Downloading 0.0 MB over 16 connections\nError: owner/repo@0123456789ab gated.bin: access denied \
         (HTTP 401). Accept the model's terms on Hugging Face and set HF_TOKEN.\n",
    );
    // Its partial download is all a remove finds.
    let gated_part = store.join("downloads").join(format!("{}.part", sha256(&files["gated.bin"])));
    std::fs::create_dir_all(store.join("downloads")).unwrap();
    std::fs::write(&gated_part, b"x").unwrap();
    let removed = gufo(&context, &["remove", "gated-model"]);
    exactly(removed, 0, "Removed the partial download of gated-model\n", "");
    let removed = gufo(&context, &["remove", "gated-model"]);
    exactly(removed, 1, "", "Error: model gated-model is not installed\n");

    context.environment.set("HF_TOKEN", TOKEN);
    hub.clear();
    let installed = ok(&context, &["install", "fixture-model", "--connections", "4"]);
    let directory = store.join("fixture-model");
    assert_eq!(
        installed.out,
        format!(
            "Installing fixture-model from fixture_models 1.0.0, license mit: weights (3 MB)\n\
             Installed fixture-model in {}\nUse it with --model fixture-model\n",
            directory.display()
        )
    );
    assert!(installed.err.contains("Downloading 3.2 MB over 4 connections\n"), "{}", installed.err);
    assert!(installed.err.contains("Downloaded 3.2 MB in "), "{}", installed.err);
    for path in ["weights/big.bin", "weights/config.json"] {
        assert_eq!(std::fs::read(directory.join(path)).unwrap(), files[path], "{path}");
    }
    assert!(!directory.join("extra.json").exists());
    assert!(hub.state.broken.load(Ordering::SeqCst), "the interrupted range was not exercised");
    // The token reaches the endpoint only, never the CDN host.
    let requests = hub.requests();
    for request in &requests {
        if request.path.contains("/resolve/") {
            assert_eq!(
                request.authorization.as_deref(),
                Some(format!("Bearer {TOKEN}").as_str()),
                "{request:?}"
            );
        } else {
            assert!(request.path.starts_with("/cdn/"), "{request:?}");
            assert_eq!(request.authorization, None, "{request:?}");
        }
    }
    // The large file resolves once and takes its ranges from the CDN.
    let big = sha256(&files["weights/big.bin"]);
    assert_eq!(requests.iter().filter(|r| r.path.ends_with("/weights/big.bin")).count(), 1);
    assert!(requests.iter().filter(|r| r.path == format!("/cdn/{big}")).count() >= 5);
    let partials: Vec<_> = std::fs::read_dir(store.join("downloads"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert!(
        partials
            .iter()
            .all(|name| name.to_str().unwrap().starts_with(&sha256(&files["gated.bin"]))),
        "{partials:?}"
    );

    let extra = ok(&context, &["install", "fixture-model", "--component", "extra"]);
    assert_eq!(
        extra.out,
        format!(
            "Installing fixture-model from fixture_models 1.0.0, license mit: weights, extra (3 MB)\n\
             Installed fixture-model in {}\nUse it with --model fixture-model\n  --extra-model {}\n",
            directory.display(),
            directory.join("extra.json").display()
        )
    );
    assert_eq!(std::fs::read(directory.join("extra.json")).unwrap(), files["extra.json"]);
    let report = listing(&context);
    let fixture = row(&report, "fixture-model");
    assert_eq!(fixture["status"], "installed");
    assert_eq!(fixture["path"], directory.join("weights/big.bin").to_str().unwrap());
    let components = fixture["components"].as_array().unwrap();
    assert_eq!(components.iter().map(|c| &c["installed"]).collect::<Vec<_>>(), [true, true]);
    let table = ok(&context, &["list"]).out;
    assert_eq!(
        table_row(&table, "fixture-model"),
        "fixture-model fixture_models 3 MB installed (weights, extra) Fixture fixture-model"
    );

    let unknown = gufo(&context, &["install", "fixture-model", "--component", "nope"]);
    assert_eq!(unknown.status, 1);
    assert_eq!(
        unknown.err,
        "Error: fixture-model has no component nope; it has weights (required), extra (optional)\n"
    );

    // `--model` takes the installed path, in each spelling.
    let path = directory.join("weights/big.bin").display().to_string();
    assert_eq!(
        resolve(&context, &["serve", "llm", "--model", "fixture-model"]).unwrap(),
        ["serve", "llm", "--model", path.as_str()]
    );
    assert_eq!(
        resolve(&context, &["prompt", "-m", "fixture-model"]).unwrap(),
        ["prompt", "-m", path.as_str()]
    );
    assert_eq!(
        resolve(&context, &["bench", "--model=fixture-model"]).unwrap(),
        ["bench", format!("--model={path}").as_str()]
    );
    // rusty-gufo's own option for a second model.
    assert_eq!(
        resolve(&context, &["transcribe", "--diarization-model", "fixture-model"]).unwrap(),
        ["transcribe", "--diarization-model", path.as_str()]
    );
    assert_eq!(
        resolve(&context, &["serve", "asr", "--diarization-model=fixture-model"]).unwrap(),
        ["serve", "asr", format!("--diarization-model={path}").as_str()]
    );
    for option in
        [["--speaker-model", "fixture-model"].as_slice(), &["--speaker-model=fixture-model"]]
    {
        let resolved = resolve(&context, &[&["serve", "asr"], option].concat()).unwrap();
        assert!(resolved.last().unwrap().ends_with(&path), "{resolved:?}");
    }
    // An existing file keeps its name, and `model` and `help` keep theirs.
    let file = root.path().join("fixture-model");
    std::fs::write(&file, b"").unwrap();
    let local = file.display().to_string();
    assert_eq!(
        resolve(&context, &["serve", "--model", local.as_str()]).unwrap(),
        ["serve", "--model", local.as_str()]
    );
    assert_eq!(
        resolve(&context, &["model", "--model", "fixture-model"]).unwrap(),
        ["model", "--model", "fixture-model"]
    );

    exactly(gufo(&context, &["verify"]), 0, "fixture-model: ok\n", "");
    exactly(gufo(&context, &["update"]), 0, "fixture-model is up to date\n", "");

    // A damaged file is reported, its blob dropped, and install repairs it.
    std::fs::write(directory.join("weights/config.json"), b"{\"fixture\": fals}\n").unwrap();
    let damaged = gufo(&context, &["verify", "fixture-model"]);
    assert_eq!(damaged.status, 1);
    assert_eq!(
        damaged.out,
        "fixture-model: weights/config.json: SHA-256 mismatch\nRun gufo model install <ID> again to repair a model.\n"
    );
    assert!(!store.join("blobs").join(sha256(&files["weights/config.json"])).exists());
    ok(&context, &["install", "fixture-model"]);
    assert_eq!(
        std::fs::read(directory.join("weights/config.json")).unwrap(),
        files["weights/config.json"]
    );
    assert_eq!(ok(&context, &["verify", "fixture-model"]).out, "fixture-model: ok\n");

    ok(&context, &["install", "gated-model"]);
    exactly(gufo(&context, &["clean"]), 0, "Nothing to clean\n", "");
    std::fs::create_dir(store.join("fixture-model.staging")).unwrap();
    let listed = ok(&context, &["clean", "--keep", "gated-model"]).out;
    let listed: Vec<&str> = listed.lines().take(2).collect();
    // Gufo's big file has 70 MiB (73 MB), this one three chunks.
    assert_eq!(
        listed,
        [
            "fixture-model.staging  directory  left by an interrupted install",
            "fixture-model/  3 MB  installed, not kept"
        ]
    );
    assert!(directory.exists(), "clean without --delete deletes nothing");
    exactly(
        gufo(&context, &["clean", "--delete"]),
        0,
        "Deleted fixture-model.staging\nDeleted 1 entry, 0 MB. Running gufo processes keep open \
         files until they exit.\n",
        "",
    );
    let removed = ok(&context, &["remove", "fixture-model"]);
    assert_eq!(
        removed.out,
        "Removed fixture-model. Running gufo processes keep its files until they exit.\n"
    );
    assert!(!directory.exists());
    assert_eq!(blobs(&store), [sha256(&files["gated.bin"])]);
    ok(&context, &["remove", "gated-model"]);
    assert!(blobs(&store).is_empty());
    let absent = gufo(&context, &["remove", "gated-model"]);
    exactly(absent, 1, "", "Error: model gated-model is not installed\n");
}

/// A store path with a character outside ASCII.
#[test]
fn accented_store() {
    let Some(root) = Root::new("accented_store", "modèles") else {
        return;
    };
    let files: BTreeMap<String, Vec<u8>> =
        [("gated.bin".to_owned(), b"gated\n".to_vec())].into_iter().collect();
    let mut state = State::default();
    state.repos.insert("owner/repo".into(), files.clone());
    let hub = FakeHub::start(state);
    let gated = component("weights", "--model", "required", &["gated.bin"], None);
    let mut builtins = Builtins::default();
    let (models, lock) =
        manifest("fixture_models", "1.0.0", &[("gated-model", vec![gated])], &files);
    builtins.add_catalog(models, lock);
    let mut context = context(root.path(), &hub, builtins);
    context.environment.set("HF_TOKEN", TOKEN);
    ok(&context, &["install", "gated-model"]);
    let accented = root.path().join("modèles/gated-model/gated.bin");
    assert_eq!(std::fs::read(&accented).unwrap(), files["gated.bin"]);
    let path = accented.display().to_string();
    assert_eq!(
        resolve(&context, &["prompt", "--model", "gated-model"]).unwrap(),
        ["prompt", "--model", path.as_str()]
    );
    let report = listing(&context);
    assert_eq!(report["store"], root.path().join("modèles").to_str().unwrap());
    assert_eq!(row(&report, "gated-model")["path"], path);
}

#[test]
fn resume_reuse_and_mismatch() {
    let Some(root) = Root::new("resume_reuse_and_mismatch", "models") else {
        return;
    };
    let files: BTreeMap<String, Vec<u8>> = [
        ("big.bin", noise(2, (2 * CHUNK + 77) as usize)),
        ("cached.bin", noise(3, 5000)),
        ("damaged.bin", noise(4, 6000)),
        ("bad.bin", noise(5, 7000)),
        ("staged.bin", noise(6, (2 * CHUNK + 77) as usize)),
        ("linked.bin", noise(7, 4000)),
    ]
    .into_iter()
    .map(|(path, data)| (path.to_owned(), data))
    .collect();
    let mut state = State::default();
    state.repos.insert("owner/repo".into(), files.clone());
    let hub = FakeHub::start(state);
    let mut builtins = Builtins::default();
    let model = |id: &'static str, file: &str| {
        (id, vec![component("weights", "--model", "required", &[file], None)])
    };
    let (models, mut lock) = manifest(
        "fixture_models",
        "1.0.0",
        &[
            model("resume-model", "big.bin"),
            model("cached-model", "cached.bin"),
            model("damaged-model", "damaged.bin"),
            model("bad-model", "bad.bin"),
            model("staged-model", "staged.bin"),
            model("linked-model", "linked.bin"),
        ],
        &files,
    );
    // The lock pins other content than the server has.
    let wrong = "f".repeat(64);
    lock = lock.replace(&sha256(&files["bad.bin"]), &wrong);
    builtins.add_catalog(models, lock);
    let store = root.path().join("models");
    let context = context(root.path(), &hub, builtins);

    // A previous run wrote the first range.
    let big = &files["big.bin"];
    let downloads = store.join("downloads");
    std::fs::create_dir_all(&downloads).unwrap();
    let mut part = vec![0; big.len()];
    part[..CHUNK as usize].copy_from_slice(&big[..CHUNK as usize]);
    std::fs::write(downloads.join(format!("{}.part", sha256(big))), part).unwrap();
    std::fs::write(
        downloads.join(format!("{}.progress", sha256(big))),
        json!({"size": big.len(), "chunk": CHUNK, "done": [0]}).to_string(),
    )
    .unwrap();
    let resumed = ok(&context, &["install", "resume-model"]);
    assert!(resumed.err.contains("Resuming big.bin\n"), "{}", resumed.err);
    assert!(
        resumed.err.contains(&format!(
            "Downloading {:.1} MB over 16 connections",
            (big.len() as u64 - CHUNK) as f64 / 1e6
        )),
        "{}",
        resumed.err
    );
    assert_eq!(std::fs::read(store.join("resume-model/big.bin")).unwrap(), *big);
    let ranges: Vec<Option<String>> = hub
        .requests()
        .iter()
        .filter(|r| r.path.starts_with("/cdn/"))
        .map(|r| r.range.clone())
        .collect();
    assert!(!ranges.contains(&Some(format!("bytes=0-{}", CHUNK - 1))), "{ranges:?}");
    assert!(ranges.contains(&Some(format!("bytes={}-{}", CHUNK, 2 * CHUNK - 1))), "{ranges:?}");
    assert!(!downloads.join(format!("{}.progress", sha256(big))).exists());

    // Files in the Hugging Face cache are linked, not downloaded; a damaged
    // one is downloaded once more.
    let cache = root.path().join("hf/hub/models--owner--repo/blobs");
    std::fs::create_dir_all(&cache).unwrap();
    let cached = cache.join(sha256(&files["cached.bin"]));
    std::fs::write(&cached, &files["cached.bin"]).unwrap();
    std::fs::write(cache.join(sha256(&files["damaged.bin"])), noise(9, 6000)).unwrap();
    hub.clear();
    let reused = ok(&context, &["install", "cached-model"]);
    assert!(
        reused.err.starts_with(&format!(
            "Reusing 1 files (0.0 MB) from {}\n",
            root.path().join("hf/hub").display()
        )),
        "{}",
        reused.err
    );
    assert!(hub.requests().is_empty(), "{:?}", hub.requests());
    let installed = store.join("cached-model/cached.bin");
    assert_eq!(std::fs::read(&installed).unwrap(), files["cached.bin"]);
    assert_eq!(
        std::fs::metadata(&installed).unwrap().ino(),
        std::fs::metadata(&cached).unwrap().ino()
    );
    ok(&context, &["install", "damaged-model"]);
    assert_eq!(
        std::fs::read(store.join("damaged-model/damaged.bin")).unwrap(),
        files["damaged.bin"]
    );
    assert_eq!(
        hub.requests()
            .iter()
            .filter(|r| r.path == format!("/cdn/{}", sha256(&files["damaged.bin"])))
            .count(),
        1
    );

    // A reuse that cannot be staged keeps the partial download and its
    // progress, which then resume (Gufo #1883): a directory stands where the
    // staged copy would go.
    let staged = &files["staged.bin"];
    std::fs::write(cache.join(sha256(staged)), staged).unwrap();
    let mut part = vec![0; staged.len()];
    part[..CHUNK as usize].copy_from_slice(&staged[..CHUNK as usize]);
    std::fs::write(downloads.join(format!("{}.part", sha256(staged))), part).unwrap();
    std::fs::write(
        downloads.join(format!("{}.progress", sha256(staged))),
        json!({"size": staged.len(), "chunk": CHUNK, "done": [0]}).to_string(),
    )
    .unwrap();
    std::fs::create_dir_all(downloads.join(format!("{}.reuse", sha256(staged))).join("held"))
        .unwrap();
    hub.clear();
    let kept = ok(&context, &["install", "staged-model"]);
    assert!(kept.err.contains("Resuming staged.bin\n"), "{}", kept.err);
    assert!(!kept.err.contains("Reusing"), "{}", kept.err);
    assert_eq!(std::fs::read(store.join("staged-model/staged.bin")).unwrap(), *staged);
    let ranges: Vec<Option<String>> = hub
        .requests()
        .iter()
        .filter(|r| r.path.starts_with("/cdn/"))
        .map(|r| r.range.clone())
        .collect();
    assert!(!ranges.contains(&Some(format!("bytes=0-{}", CHUNK - 1))), "{ranges:?}");

    // A Hugging Face cache whose blob is a relative symlink into a shared
    // store, as deduplicating tools leave it, is reused through its target
    // (Gufo #1908).
    let linked = &files["linked.bin"];
    let linked_sha = sha256(linked);
    let shared = root.path().join("hf/hub/blobs").join(&linked_sha[..2]).join(&linked_sha);
    std::fs::create_dir_all(shared.parent().unwrap()).unwrap();
    std::fs::write(&shared, linked).unwrap();
    let link = cache.join(&linked_sha);
    std::os::unix::fs::symlink(
        std::path::Path::new("../../blobs").join(&linked_sha[..2]).join(&linked_sha),
        &link,
    )
    .unwrap();
    hub.clear();
    let reused = ok(&context, &["install", "linked-model"]);
    assert!(reused.err.starts_with("Reusing 1 files"), "{}", reused.err);
    assert!(hub.requests().is_empty(), "{:?}", hub.requests());
    assert_eq!(std::fs::read(store.join("linked-model/linked.bin")).unwrap(), *linked);
    assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    assert_eq!(std::fs::read(&shared).unwrap(), *linked);

    // A file that never matches its pin fails after one fresh download.
    hub.clear();
    let mismatch = gufo(&context, &["install", "bad-model"]);
    assert_eq!(mismatch.status, 1);
    assert_eq!(
        mismatch.err.lines().last().unwrap(),
        format!(
            "Error: owner/repo/bad.bin: SHA-256 {} does not match {wrong}",
            sha256(&files["bad.bin"])
        )
    );
    assert_eq!(hub.requests().iter().filter(|r| r.path.starts_with("/cdn/")).count(), 2);
    assert!(!store.join("blobs").join(&wrong).exists());
    assert!(!store.join("bad-model").exists());
    let report = listing(&context);
    assert_eq!(row(&report, "bad-model")["status"], "available");
    assert_eq!(row(&report, "cached-model")["status"], "installed");
}

/// A source over the fixture owner: a card names the model ID, the package
/// installs without its prose, and one origin adds a pinned file.
fn fixture_source() -> ModelSource {
    ModelSource {
        owner: "fixture-src".into(),
        provider: "fixture".into(),
        extension: "fixture_source".into(),
        extension_version: "2.0.0".into(),
        resolve: Box::new(|repo: &str, hub: &dyn Hub| {
            let card: Value = serde_json::from_str(&hub.file(repo, REVISION, "card.json")?)
                .map_err(|error| Error::new(error.to_string()))?;
            Ok(SourceModel {
                id: card["id"].as_str().unwrap_or_default().to_owned(),
                license: "mit".into(),
                description: format!("Fixture package {repo}"),
                components: vec![
                    SourceComponent {
                        role: "package".into(),
                        option: "--model".into(),
                        repo: repo.into(),
                        revision: REVISION.into(),
                        exclude: vec!["*.md".into()],
                        ..SourceComponent::default()
                    },
                    SourceComponent {
                        role: "checkpoint".into(),
                        repo: "owner/repo".into(),
                        revision: REVISION.into(),
                        entry: "weights/config.json".into(),
                        include: vec!["weights/config.json".into()],
                        ..SourceComponent::default()
                    },
                ],
            })
        }),
    }
}

#[test]
fn model_sources() {
    let Some(root) = Root::new("model_sources", "models") else {
        return;
    };
    let package: BTreeMap<String, Vec<u8>> = [
        ("card.json", b"{\"id\": \"pkg-model\"}".to_vec()),
        ("model.bin", noise(6, 3000)),
        ("config/settings.json", b"{}".to_vec()),
        ("README.md", b"# prose\n".to_vec()),
        ("docs/notes.md", b"notes\n".to_vec()),
    ]
    .into_iter()
    .map(|(path, data)| (path.to_owned(), data))
    .collect();
    let mut state = State::default();
    state.repos.insert("fixture-src/pkg".into(), package.clone());
    state.repos.insert(
        "owner/repo".into(),
        [("weights/config.json".to_owned(), b"{\"fixture\": true}\n".to_vec())].into(),
    );
    state.repos.insert(
        "fixture-src/broken".into(),
        [("card.json".to_owned(), b"{\"id\": \"broken\"}".to_vec())].into(),
    );
    state.wrong_oid.push("fixture-src/broken/card.json".into());
    let hub = FakeHub::start(state);
    let mut builtins = Builtins::default();
    builtins.add_source(fixture_source());
    let store = root.path().join("models");
    let context = context(root.path(), &hub, builtins);

    let missing = resolve(&context, &["serve", "--model", "fixture-src/pkg"]).unwrap_err();
    assert_eq!(
        missing.to_string(),
        "model fixture-src/pkg is not installed; run gufo model install fixture-src/pkg"
    );
    let refused = gufo(&context, &["install", "fixture-src/pkg", "--component", "x"]);
    assert_eq!(
        refused.err,
        "Error: --component applies to declared models; a resolved model installs every component\n"
    );

    let installed = ok(&context, &["install", "fixture-src/pkg"]);
    let directory = store.join("pkg-model");
    assert_eq!(
        installed.out,
        format!(
            "Resolving fixture-src/pkg\nInstalling fixture-src/pkg (fixture_source 2.0.0, license mit): \
             package fixture-src/pkg@01234567, checkpoint owner/repo@01234567 (0 MB)\n\
             Installed fixture-src/pkg in {}\nUse it with --model fixture-src/pkg\n",
            directory.display()
        )
    );
    for path in ["card.json", "model.bin", "config/settings.json"] {
        assert_eq!(std::fs::read(directory.join(path)).unwrap(), package[path], "{path}");
    }
    assert!(directory.join("weights/config.json").is_file());
    assert!(!directory.join("README.md").exists() && !directory.join("docs").exists());

    let report = listing(&context);
    let pkg = row(&report, "fixture-src/pkg");
    assert_eq!(pkg["status"], "installed");
    assert_eq!(pkg["extension"], "fixture_source");
    assert_eq!(pkg["path"], directory.to_str().unwrap());
    assert_eq!(report["sources"], json!([{"owner": "fixture-src", "extension": "fixture_source"}]));
    let table = ok(&context, &["list"]).out;
    assert!(table.ends_with(
        "\nAny fixture_source model installs by its repository: gufo model install fixture-src/<NAME>\n(https://huggingface.co/fixture-src)\n"
    ), "{table}");

    // The repository names the model everywhere, in any case.
    let path = directory.display().to_string();
    assert_eq!(
        resolve(&context, &["serve", "--model", "fixture-src/PKG"]).unwrap(),
        ["serve", "--model", path.as_str()]
    );
    assert_eq!(ok(&context, &["update"]).out, "fixture-src/pkg is up to date\n");
    assert_eq!(ok(&context, &["verify", "fixture-src/pkg"]).out, "fixture-src/pkg: ok\n");

    let broken = gufo(&context, &["install", "fixture-src/broken"]);
    assert_eq!(
        broken.err,
        "Error: fixture-src/broken: card.json does not match its Git object ID\n"
    );

    let removed = ok(&context, &["remove", "fixture-src/pkg"]);
    assert!(removed.out.starts_with("Removed fixture-src/pkg."));
    assert!(!directory.exists());
    assert!(blobs(&store).is_empty());
}

#[test]
fn update_follows_the_pins() {
    let Some(root) = Root::new("update_follows_the_pins", "models") else {
        return;
    };
    let files: BTreeMap<String, Vec<u8>> =
        [("a.bin", noise(7, 100)), ("b.bin", noise(8, 200)), ("mmproj.bin", noise(10, 50))]
            .into_iter()
            .map(|(path, data)| (path.to_owned(), data))
            .collect();
    let mut state = State::default();
    state.repos.insert("owner/repo".into(), files.clone());
    let hub = FakeHub::start(state);
    let store = root.path().join("models");
    let catalog = |version: &str, file: &str, offered: bool| {
        let mut builtins = Builtins::default();
        let models: Vec<(&str, Vec<Value>)> = if offered {
            vec![(
                "upd",
                vec![
                    component("weights", "--model", "required", &[file], None),
                    component("mmproj", "--mmproj", "default", &["mmproj.bin"], None),
                ],
            )]
        } else {
            Vec::new()
        };
        let (models, lock) = manifest("fixture", version, &models, &files);
        builtins.add_catalog(models, lock);
        context(root.path(), &hub, builtins)
    };

    let first = catalog("1.0.0", "a.bin", true);
    let installed = ok(&first, &["install", "upd"]);
    assert!(
        installed.out.ends_with(&format!(
            "Use it with --model upd\n  --mmproj {}\n",
            store.join("upd/mmproj.bin").display()
        )),
        "{}",
        installed.out
    );
    let old_blob = store.join("blobs").join(sha256(&files["a.bin"]));
    assert!(old_blob.exists());

    let second = catalog("2.0.0", "b.bin", true);
    assert_eq!(row(&listing(&second), "upd")["status"], "update available");
    assert_eq!(ok(&second, &["update", "upd"]).out, "Updating upd to fixture 2.0.0\nUpdated upd\n");
    assert!(store.join("upd/b.bin").is_file() && !store.join("upd/a.bin").exists());
    assert!(!old_blob.exists());
    assert_eq!(ok(&second, &["update"]).out, "upd is up to date\n");

    let third = catalog("3.0.0", "b.bin", false);
    let dropped = gufo(&third, &["update"]);
    assert_eq!(dropped.status, 1);
    assert_eq!(
        dropped.err,
        "upd: no loaded extension offers it any more (fixture 2.0.0); keeping the installed files\n"
    );
    assert_eq!(row(&listing(&third), "upd")["status"], "installed, no loaded extension offers it");
    assert!(store.join("upd/b.bin").is_file());
    let unknown = gufo(&third, &["update", "missing"]);
    assert_eq!(unknown.err, "Error: model missing is not installed\n");
    let state: Value =
        serde_json::from_str(&std::fs::read_to_string(store.join("installed.json")).unwrap())
            .unwrap();
    assert_eq!(state["models"][0]["extension_version"], "2.0.0");
    assert_eq!(state["models"][0]["components"][0]["files"][0]["path"], "b.bin");
}
