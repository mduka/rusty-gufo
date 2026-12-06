//! Port of Gufo 0.40.0's `tests/ext/extension_manager/http_client_golden.py`: model
//! downloads (`Client::get`, `download::fetch` and `escape_path`) against
//! fixtures that answer like Hugging Face, where /resolve redirects through a
//! relative hop to a CDN on another host with a signed-like query, and an
//! HTTP proxy. Each case's result and every request head, ports replaced by
//! names, must equal Gufo's (`tests/ext/extension_manager/http_client_expected.json`,
//! recorded from its curl implementation), except for the differences Gufo
//! documents. Its extension registry cases stay with Gufo's extensions. The
//! client reads proxies and roots from the environment, so each case runs in
//! a child process of this test with its own environment:
//! cargo test -p gufo-model --test http_client_golden

#![allow(clippy::unwrap_used)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use gufo_model::download::{self, Client, Item, Options};
use gufo_model::{Console, Environment};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const TOKEN: &str = "hf_fixture_token";
const CHUNK: usize = 1 << 20;
/// The query of a signed CDN location: escapes in both cases, '+', '|',
/// '{}', a space.
const SIGNED: &str = "?X-Sig=a%2fb%2F+c|{}&e= x";
/// The command of the case a child process runs, as a JSON array.
const CASE: &str = "GUFO_TEST_HTTP_CLIENT_GOLDEN_CASE";
/// Where the child writes its result.
const RESULT: &str = "GUFO_TEST_HTTP_CLIENT_GOLDEN_RESULT";
/// case -> (key, the value this implementation gives): Gufo's differences
/// from the curl recording, as its error texts are the client's code names.
const KNOWN: [(&str, &str, &str); 3] = [
    ("get limit", "error", "cannot read https://127.0.0.1:{E}/api/big: response_too_large"),
    (
        "get https downgrade",
        "error",
        "cannot read https://127.0.0.1:{E}/api/downgrade: redirect_refused",
    ),
    (
        "get 31 redirects",
        "error",
        "cannot read https://127.0.0.1:{E}/api/hop/31: too_many_redirects",
    ),
];

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn fixture(name: &str) -> PathBuf {
    repository().join("tests/fixtures/tls").join(name)
}

fn sha256(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Deterministic bytes per name.
fn noise(name: &str, length: usize) -> Vec<u8> {
    let mut state = name.bytes().fold(0x9e37_79b9_7f4a_7c15_u64, |state, byte| {
        (state ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

fn files() -> BTreeMap<&'static str, Vec<u8>> {
    let half = 5 * CHUNK / 2;
    [
        ("big.bin", half),
        ("short.bin", half),
        ("gone.bin", half),
        ("whole.bin", half),
        ("nope.bin", half),
        ("expired.bin", half),
        ("corrupt.bin", half),
        ("small.bin", 1000),
        ("gated.bin", 100),
        ("wrongsize.bin", 3 * CHUNK),
    ]
    .into_iter()
    .map(|(name, size)| (name, noise(name, size)))
    .collect()
}

/// A request line and its headers, stripped as Python's `read_head` does.
type Head = (String, Vec<(String, String)>);
type Records = Arc<Mutex<Vec<Head>>>;

trait Stream: Read + Write {}
impl<T: Read + Write> Stream for T {}

fn read_head(stream: &mut dyn Stream) -> Option<Head> {
    let mut data = Vec::new();
    let mut byte = [0];
    while !data.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte).ok()? == 0 {
            return None;
        }
        data.push(byte[0]);
    }
    // latin-1
    let text: String = data[..data.len() - 4].iter().map(|&byte| char::from(byte)).collect();
    let mut lines = text.split("\r\n");
    let line = lines.next()?.to_owned();
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_owned(), value.trim().to_owned()))
        .collect();
    Some((line, headers))
}

fn header<'a>(head: &'a Head, name: &str) -> Option<&'a str> {
    head.1.iter().find(|(key, _)| key.to_lowercase() == name).map(|(_, value)| value.as_str())
}

/// Each connection serves one request.
fn reply(stream: &mut dyn Stream, status: u16, body: &[u8], extra: &str) {
    let head = format!(
        "HTTP/1.1 {status} X\r\n{extra}Connection: close\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(&[head.as_bytes(), body].concat());
}

#[derive(Default)]
struct State {
    once: HashSet<String>,
    signed: HashMap<String, u32>,
}

/// The fixtures' shared state, cleared for each case.
struct Hub {
    files: BTreeMap<&'static str, Vec<u8>>,
    state: Mutex<State>,
}

impl Hub {
    /// A new location per resolve, as signed URLs are.
    fn sign(&self, name: &str) -> String {
        let mut state = self.state.lock().unwrap();
        let count = state.signed.entry(name.to_owned()).or_default();
        *count += 1;
        format!("{SIGNED}&n={count}")
    }

    fn first(&self, key: &str) -> bool {
        self.state.lock().unwrap().once.insert(key.to_owned())
    }
}

/// Where a hub server's redirects lead.
struct Routes {
    plain: u16,
    secure: String,
    cdn: String,
    peer: String,
}

/// The Hub API, /resolve and the CDN, by path.
fn hub(hub: &Hub, routes: &Routes, stream: &mut dyn Stream, records: &Records) {
    let Some(head) = read_head(stream) else { return };
    records.lock().unwrap().push(head.clone());
    let path = head.0.split(' ').nth(1).unwrap_or_default().to_owned();
    let route = path.split('?').next().unwrap_or_default();
    if let Some(hops) = route.strip_prefix("/api/hop/") {
        let hops: u32 = hops.parse().unwrap();
        return if hops > 0 {
            reply(stream, 302, b"", &format!("Location: {}\r\n", hops - 1));
        } else {
            reply(stream, 200, b"[]", "");
        };
    }
    let big = vec![b'x'; 2000];
    let simple: [(&str, u16, &[u8]); 3] =
        [("/api/ok", 200, b"{\"ok\":true}"), ("/api/404", 404, b"no"), ("/api/big", 200, &big)];
    if let Some(&(_, status, body)) = simple.iter().find(|(path, ..)| *path == route) {
        return reply(stream, status, body, "");
    }
    let moved = [
        ("/api/away", format!("{}/api/back", routes.peer)),
        ("/api/back", format!("{}/api/ok", routes.peer)),
        ("/api/downgrade", format!("http://127.0.0.1:{}/api/ok", routes.plain)),
        ("/api/upgrade", format!("{}/api/ok", routes.secure)),
    ];
    if let Some((_, location)) = moved.iter().find(|(path, _)| *path == route) {
        return reply(stream, 302, b"", &format!("Location: {location}\r\n"));
    }
    let prefix = format!("/owner/repo/resolve/{REVISION}/");
    if route.starts_with(&prefix) || route.starts_with("/hop/") {
        let name = route.rsplit('/').next().unwrap_or_default();
        let Some(data) = hub.files.get(name) else {
            return reply(stream, 404, b"", "");
        };
        if name == "gated.bin" && header(&head, "authorization") != Some(&format!("Bearer {TOKEN}"))
        {
            return reply(stream, 401, b"", "");
        }
        if name == "wrongsize.bin" {
            let range = format!("Content-Range: bytes 0-0/{}\r\n", data.len() + 1);
            return reply(stream, 206, b"x", &range);
        }
        if route.starts_with(&prefix) {
            return reply(stream, 302, b"", &format!("Location: /hop/{name}\r\n"));
        }
        let query = if name == "expired.bin" { hub.sign(name) } else { SIGNED.to_owned() };
        let location = format!("{}/cdn/{name}{query}", routes.cdn);
        return reply(stream, 302, b"", &format!("Location: {location}\r\n"));
    }
    if let Some((name, data)) =
        route.strip_prefix("/cdn/").and_then(|name| hub.files.get_key_value(name))
    {
        let name = *name;
        let (mut begin, mut end) = (0, data.len() - 1);
        if let Some(value) = header(&head, "range") {
            let (first, last) = value.trim_start_matches("bytes=").split_once('-').unwrap();
            (begin, end) = (first.parse().unwrap(), last.parse().unwrap());
        }
        let chunk = end > 0;
        if name == "nope.bin" && chunk {
            return reply(stream, 416, b"", "");
        }
        // Both later chunks meet the first location expired.
        if name == "expired.bin" && chunk && begin > 0 && path.ends_with("&n=1") {
            return reply(stream, 410, b"", "");
        }
        if name == "gone.bin" && chunk && begin == CHUNK && hub.first(name) {
            return reply(stream, 410, b"", "");
        }
        if name == "small.bin" || (name == "whole.bin" && chunk && begin == 0 && hub.first(name)) {
            return reply(stream, 200, data, "");
        }
        let mut body = data[begin..=end].to_vec();
        // The first download of each range is damaged; the hash check
        // refetches.
        if name == "corrupt.bin" && chunk && hub.first(&format!("{name}{begin}")) {
            body = vec![0; body.len()];
        }
        let extra = format!("Content-Range: bytes {begin}-{end}/{}\r\n", data.len());
        if name == "short.bin" && chunk && begin == 0 && hub.first(name) {
            let head = format!(
                "HTTP/1.1 206 X\r\n{extra}Connection: close\r\nContent-Length: {}\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body[..body.len() / 2]);
            return;
        }
        return reply(stream, 206, &body, &extra);
    }
    reply(stream, 404, b"", "");
}

fn pipe(mut source: TcpStream, mut target: TcpStream) {
    let _ = std::io::copy(&mut source, &mut target);
    let _ = source.shutdown(Shutdown::Both);
    let _ = target.shutdown(Shutdown::Both);
}

/// Forwards `conn` to 127.0.0.1:`port` both ways until either closes.
fn splice(conn: TcpStream, port: u16, rest: &[u8]) {
    let Ok(mut upstream) = TcpStream::connect(("127.0.0.1", port)) else { return };
    let _ = upstream.write_all(rest);
    let (back_from, back_to) = (upstream.try_clone().unwrap(), conn.try_clone().unwrap());
    let back = std::thread::spawn(move || pipe(back_from, back_to));
    pipe(conn, upstream);
    let _ = back.join();
}

/// CONNECT or absolute-form forwarding to the fixture origins; any target
/// host goes to 127.0.0.1.
fn proxy(mut conn: TcpStream, records: &Records) {
    let Some(head) = read_head(&mut conn) else { return };
    records.lock().unwrap().push(head.clone());
    let mut parts = head.0.split(' ');
    let (method, target, version) =
        (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap());
    if method == "CONNECT" {
        let port = target.rsplit(':').next().unwrap().parse().unwrap();
        let _ = conn.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n");
        return splice(conn, port, b"");
    }
    let rest = target.split_once("://").unwrap().1;
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let port = authority.rsplit_once(':').map_or(80, |(_, port)| port.parse().unwrap());
    let mut lines = vec![format!("{method} /{path} {version}")];
    lines.extend(head.1.iter().map(|(name, value)| format!("{name}: {value}")));
    let forwarded: Vec<u8> = (lines.join("\r\n") + "\r\n\r\n").chars().map(|c| c as u8).collect();
    splice(conn, port, &forwarded);
}

struct Server {
    port: u16,
    records: Records,
}

impl Server {
    fn bind() -> (TcpListener, Server) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        (listener, Server { port, records: Records::default() })
    }

    fn take(&self) -> Vec<Head> {
        std::mem::take(&mut *self.records.lock().unwrap())
    }
}

fn tls() -> Arc<ServerConfig> {
    let certificates = CertificateDer::pem_file_iter(fixture("server.pem"))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let key = PrivateKeyDer::from_pem_file(fixture("server.key")).unwrap();
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(certificates, key)
        .unwrap();
    Arc::new(config)
}

/// Serves `hub` on `listener`, each connection on its own thread.
fn serve_hub(
    listener: TcpListener,
    server: &Server,
    state: &Arc<Hub>,
    routes: Routes,
    tls: Option<Arc<ServerConfig>>,
) {
    let (records, state, routes) = (server.records.clone(), state.clone(), Arc::new(routes));
    std::thread::spawn(move || {
        for tcp in listener.incoming().flatten() {
            let (records, state, routes, tls) =
                (records.clone(), state.clone(), routes.clone(), tls.clone());
            std::thread::spawn(move || match tls {
                Some(config) => {
                    let Ok(connection) = ServerConnection::new(config) else { return };
                    let mut stream = StreamOwned::new(connection, tcp);
                    hub(&state, &routes, &mut stream, &records);
                    stream.conn.send_close_notify();
                    let _ = stream.flush();
                }
                None => {
                    let mut stream = tcp;
                    hub(&state, &routes, &mut stream, &records);
                }
            });
        }
    });
}

/// Python's `json.dumps` of a string.
fn dumps(text: &str) -> String {
    let mut out = String::from('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            c => {
                let mut units = [0; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
    out
}

/// The driver's `Quoted`.
fn quoted(text: &str) -> String {
    let text: String =
        text.chars().map(|c| if c == '"' || c == '\\' || c < ' ' { '?' } else { c }).collect();
    format!("\"{text}\"")
}

/// `model_download_driver`: one command, its result as one JSON object.
fn drive(command: &[String]) -> String {
    let environment = Environment::from_process();
    let result = match command[0].as_str() {
        "get" => Client::new(&environment, Options::default())
            .get(&command[1], command[2].parse().unwrap())
            .map(|body| {
                format!("\"body_sha256\":\"{}\",\"body_length\":{}", sha256(&body), body.len())
            }),
        "fetch" => {
            let store = Path::new(&command[1]);
            let options = Options {
                connections: command[2].parse().unwrap(),
                chunk_bytes: command[3].parse().unwrap(),
            };
            let items: Vec<Item> = command[4..]
                .chunks(5)
                .map(|item| Item {
                    repo: item[0].clone(),
                    revision: item[1].clone(),
                    path: item[2].clone(),
                    size: item[3].parse().unwrap(),
                    sha256: item[4].clone(),
                })
                .collect();
            let client = Client::new(&environment, options);
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let mut console = Console::new(&mut out, &mut err, false);
            download::fetch(&items, store, &client, &mut console).map(|()| {
                let blobs: Vec<&str> = items
                    .iter()
                    .map(|item| {
                        let present = store.join("blobs").join(&item.sha256).is_file();
                        if present { "true" } else { "false" }
                    })
                    .collect();
                format!("\"blobs\":[{}]", blobs.join(","))
            })
        }
        "escape" => {
            let bytes: Vec<u8> = (0..command[1].len())
                .step_by(2)
                .map(|at| u8::from_str_radix(&command[1][at..at + 2], 16).unwrap())
                .collect();
            Ok(format!("\"escaped\":{}", quoted(&download::escape_path(bytes))))
        }
        _ => panic!("usage"),
    };
    match result {
        Ok(result) => format!("{{\"ok\":true,{result}}}"),
        Err(error) => format!("{{\"ok\":false,\"error\":{}}}", quoted(error.message())),
    }
}

struct Case {
    name: String,
    command: Vec<String>,
    env: Vec<(String, String)>,
}

fn strings(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| (*part).to_owned()).collect()
}

fn pairs(parts: &[(&str, &str)]) -> Vec<(String, String)> {
    parts.iter().map(|(name, value)| ((*name).to_owned(), (*value).to_owned())).collect()
}

fn cases(files: &BTreeMap<&str, Vec<u8>>, endpoint: &str, plain: &str, proxy: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut case = |name: &str, command: Vec<String>, env: Vec<(String, String)>| {
        cases.push(Case { name: name.to_owned(), command, env });
    };
    let token = || pairs(&[("HF_TOKEN", TOKEN)]);
    let with_token = |more: &[(&str, &str)]| [pairs(more), token()].concat();
    let get = |url: String| strings(&["get", &url, "1000"]);
    let fetch = |name: &str, connections: usize| {
        let data = &files[name];
        let (connections, chunk, size) =
            (connections.to_string(), CHUNK.to_string(), data.len().to_string());
        let sha = sha256(data);
        strings(&[
            "fetch",
            "{store}",
            &connections,
            &chunk,
            "owner/repo",
            REVISION,
            name,
            &size,
            &sha,
        ])
    };
    case("get token", get(format!("{endpoint}/api/ok")), token());
    case("get relative hops", get(format!("{endpoint}/api/hop/3")), token());
    case("get token leaves and returns", get(format!("{endpoint}/api/away")), token());
    case("get 404", get(format!("{endpoint}/api/404")), vec![]);
    case("get limit", get(format!("{endpoint}/api/big")), vec![]);
    case("get https downgrade", get(format!("{endpoint}/api/downgrade")), vec![]);
    case(
        "get http endpoint upgrade",
        get(format!("{plain}/api/upgrade")),
        with_token(&[("HF_ENDPOINT", plain)]),
    );
    case(
        "get http endpoint downgrade",
        get(format!("{endpoint}/api/downgrade")),
        pairs(&[("HF_ENDPOINT", plain)]),
    );
    case("get 30 redirects", get(format!("{endpoint}/api/hop/30")), vec![]);
    case("get 31 redirects", get(format!("{endpoint}/api/hop/31")), vec![]);
    case(
        "get https_proxy",
        get(format!("{endpoint}/api/ok")),
        with_token(&[("https_proxy", proxy)]),
    );
    case(
        "get http_proxy",
        get(format!("{plain}/api/ok")),
        with_token(&[("HF_ENDPOINT", plain), ("http_proxy", proxy)]),
    );
    case(
        "get NO_PROXY",
        get(format!("{endpoint}/api/ok")),
        pairs(&[("https_proxy", proxy), ("NO_PROXY", "127.0.0.1")]),
    );
    for name in [
        "big.bin",
        "small.bin",
        "short.bin",
        "gone.bin",
        "whole.bin",
        "nope.bin",
        "expired.bin",
        "corrupt.bin",
        "wrongsize.bin",
        "gated.bin",
    ] {
        let env = if name == "gated.bin" { vec![] } else { token() };
        case(&format!("fetch {name}"), fetch(name, 4), env);
    }
    let missing =
        [&fetch("big.bin", 4)[..6], &strings(&["missing.bin", "1", &"0".repeat(64)])].concat();
    case("fetch missing", missing, vec![]);
    case(
        "fetch http endpoint through http_proxy",
        fetch("big.bin", 2),
        with_token(&[("HF_ENDPOINT", plain), ("http_proxy", proxy)]),
    );
    let every: String = (0..=255u8).map(|byte| format!("{byte:02x}")).collect();
    case("escape every byte", strings(&["escape", &every]), vec![]);
    cases
}

/// `text` with each server's port, after 127.0.0.1 or localhost, replaced
/// by its name.
fn label(text: &str, names: &[(&str, u16)]) -> String {
    let mut text = text.to_owned();
    for (key, port) in names {
        for host in ["127.0.0.1", "localhost"] {
            let from = format!("{host}:{port}");
            let to = format!("{host}:{{{key}}}");
            let mut out = String::new();
            let mut rest = text.as_str();
            while let Some(at) = rest.find(&from) {
                let after = &rest[at + from.len()..];
                let whole = !after.starts_with(|c: char| c.is_ascii_digit());
                out.push_str(&rest[..at]);
                out.push_str(if whole { &to } else { &from });
                rest = after;
            }
            out.push_str(rest);
            text = out;
        }
    }
    text
}

#[test]
fn http_client_golden() {
    if let Ok(command) = std::env::var(CASE) {
        let command: Vec<String> = serde_json::from_str(&command).unwrap();
        let result = drive(&command);
        std::fs::write(std::env::var(RESULT).unwrap(), result).unwrap();
        return;
    }
    let state = Arc::new(Hub { files: files(), state: Mutex::default() });
    let (web_listener, web) = Server::bind();
    let (secure_listener, secure) = Server::bind();
    let (cdn_listener, cdn) = Server::bind();
    let (proxy_listener, prox) = Server::bind();
    let secure_url = format!("https://127.0.0.1:{}", secure.port);
    let cdn_url = format!("https://localhost:{}", cdn.port);
    // The token leaves the endpoint for another host, then comes back to it.
    let routes = |peer: String| Routes {
        plain: web.port,
        secure: secure_url.clone(),
        cdn: cdn_url.clone(),
        peer,
    };
    let config = tls();
    serve_hub(web_listener, &web, &state, routes(format!("http://localhost:{}", web.port)), None);
    serve_hub(secure_listener, &secure, &state, routes(cdn_url.clone()), Some(config.clone()));
    serve_hub(cdn_listener, &cdn, &state, routes(secure_url.clone()), Some(config));
    let proxy_records = prox.records.clone();
    std::thread::spawn(move || {
        for conn in proxy_listener.incoming().flatten() {
            let records = proxy_records.clone();
            std::thread::spawn(move || proxy(conn, &records));
        }
    });
    let servers = [("E", &secure), ("W", &web), ("C", &cdn), ("P", &prox)];
    let names: Vec<(&str, u16)> = servers.iter().map(|(key, server)| (*key, server.port)).collect();
    let (endpoint, plain) = (secure_url.clone(), format!("http://127.0.0.1:{}", web.port));
    let cases = cases(&state.files, &endpoint, &plain, &format!("127.0.0.1:{}", prox.port));

    let expected: Value = serde_json::from_str(
        &std::fs::read_to_string(
            repository().join("tests/ext/extension_manager/http_client_expected.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let base: Vec<(String, String)> = std::env::vars()
        .filter(|(name, _)| {
            !name.to_lowercase().ends_with("_proxy")
                && !["SSL_CERT_DIR", "NIX_SSL_CERT_FILE", "CURL_CA_BUNDLE", "HF_TOKEN"]
                    .contains(&name.as_str())
        })
        .collect();
    let temporary = tempfile::tempdir().unwrap();
    let mut failures = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        *state.state.lock().unwrap() = State::default();
        for (_, server) in &servers {
            server.take();
        }
        let root = temporary.path().join(index.to_string());
        std::fs::create_dir_all(root.join("hub")).unwrap();
        let store = root.join("store").display().to_string();
        let command: Vec<String> =
            case.command.iter().map(|part| part.replace("{store}", &store)).collect();
        let result = root.join("result.json");
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "http_client_golden", "--nocapture", "--test-threads=1"])
            .env_clear()
            .envs(base.iter().cloned())
            .env("HF_ENDPOINT", &endpoint)
            .env("HF_HOME", &root)
            .env("SSL_CERT_FILE", fixture("ca.pem"))
            .env("HF_HUB_CACHE", root.join("hub"))
            .envs(case.env.iter().cloned())
            .env(CASE, serde_json::to_string(&command).unwrap())
            .env(RESULT, &result)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}: {}",
            case.name,
            String::from_utf8_lossy(&output.stderr)
        );
        let result = std::fs::read_to_string(&result).unwrap();
        let result: Value = serde_json::from_str(&label(&result, &names)).unwrap();
        let mut requests: Vec<String> = servers
            .iter()
            .flat_map(|(key, server)| {
                server.take().into_iter().map(move |(line, headers)| {
                    let mut headers: Vec<(String, String)> = headers
                        .into_iter()
                        .map(|(name, value)| (name.to_lowercase(), value))
                        .filter(|(name, _)| name != "proxy-connection")
                        .collect();
                    headers.sort();
                    let headers: Vec<String> = headers
                        .iter()
                        .map(|(name, value)| format!("[{}, {}]", dumps(name), dumps(value)))
                        .collect();
                    format!("{key} {line} [{}]", headers.join(", "))
                })
            })
            .map(|request| label(&request, &names))
            .collect();
        requests.sort();
        let got = serde_json::json!({"result": result, "requests": requests});
        let mut want = expected[&case.name].clone();
        let mut notes = Vec::new();
        for (name, key, value) in KNOWN {
            if name == case.name {
                notes.push(format!("{key}: {} -> {value:?}", want["result"][key]));
                want["result"][key] = Value::from(value);
            }
        }
        let problem =
            if got == want { String::new() } else { format!("expected {want}, got {got}") };
        println!(
            "{:4} {} {}",
            if problem.is_empty() { "ok" } else { "FAIL" },
            case.name,
            [notes.join("; "), problem.clone()].join(" ")
        );
        if !problem.is_empty() {
            failures.push(case.name.clone());
        }
    }
    assert!(failures.is_empty(), "{} cases; FAILED: {}", cases.len(), failures.join(", "));
}
