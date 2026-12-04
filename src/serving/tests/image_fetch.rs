//! Port of the image cases of Gufo 0.39.0's
//! `tests/tooling/eval/http_client_parity.py`: image URL downloads through
//! `fetch_media_url` with a filter that allows 127.0.0.1 only, and through
//! `read_image_url` with its public filter, against a loopback HTTPS origin
//! that serves the certificate of `tests/fixtures/tls` and records each
//! request target. The client reads its roots and proxies from the
//! environment, so the test runs itself again with the fixture CA as
//! `SSL_CERT_FILE` and a listening proxy in every proxy variable, which no
//! download may reach.

use std::io::{ErrorKind, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gufo_serve::image_url::{ImageReadBudget, fetch_media_url, read_image_url};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};

/// Set in the run with the fixture CA: the proxy's address.
const CHILD: &str = "GUFO_TEST_IMAGE_FETCH_PROXY";
const FAILED: &str = "cannot download image within size/time limits";
const BIG: usize = 64 * 1024 * 1024 + 1;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tls").join(name)
}

fn read_head(stream: &mut impl Read) -> Option<String> {
    let mut head = Vec::new();
    let mut byte = [0];
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte).ok()? == 0 {
            return None;
        }
        head.push(byte[0]);
    }
    Some(String::from_utf8_lossy(&head).into_owned())
}

/// The parity script's `origin` for the paths the image cases request.
fn answer(stream: &mut impl Write, path: &str) {
    let route = path.split('?').next().unwrap_or_default();
    let fixed: Option<&[u8]> = match path {
        "/empty" => Some(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"),
        "/no-location" => Some(b"HTTP/1.1 302 Found\r\nContent-Length: 2\r\n\r\n{}"),
        _ => None,
    };
    if let Some(response) = fixed {
        let _ = stream.write_all(response);
        return;
    }
    if path == "/stall" {
        std::thread::sleep(Duration::from_secs(2));
        return;
    }
    if path == "/big-chunked" {
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n");
        let block = vec![b'x'; 1 << 20];
        for sent in (0..BIG).step_by(block.len()) {
            let part = &block[..block.len().min(BIG - sent)];
            let chunk = [format!("{:x}\r\n", part.len()).as_bytes(), part, b"\r\n"].concat();
            if stream.write_all(&chunk).is_err() {
                return;
            }
        }
        let _ = stream.write_all(b"0\r\n\r\n");
        return;
    }
    let (mut status, mut extra) = (200, String::new());
    if let Some(rest) = path.strip_prefix("/r/") {
        let (code, location) = rest.split_once('/').expect("/r/<status>/<hex Location>");
        status = code.parse().expect("status");
        let bytes: Vec<u8> = (0..location.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&location[at..at + 2], 16).expect("hex"))
            .collect();
        extra = format!("Location: {}\r\n", String::from_utf8(bytes).expect("location"));
    } else if let Some(hops) = path.strip_prefix("/hop/").and_then(|n| n.parse::<u32>().ok())
        && hops > 0
    {
        (status, extra) = (302, format!("Location: /hop/{}\r\n", hops - 1));
    } else if let Some(code) = route.strip_prefix("/status/") {
        status = code.parse().expect("status");
    }
    let body = format!("{{\"path\": \"{path}\"}}");
    let response = format!(
        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
}

/// A loopback HTTPS origin that records the target of every request.
struct Origin {
    port: u16,
    targets: Arc<Mutex<Vec<String>>>,
}

impl Origin {
    fn new() -> Self {
        let certificates = CertificateDer::pem_file_iter(fixture("server.pem"))
            .expect("server.pem")
            .collect::<Result<Vec<_>, _>>()
            .expect("certificates");
        let key = PrivateKeyDer::from_pem_file(fixture("server.key")).expect("server.key");
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let config = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .expect("protocol versions")
            .with_no_client_auth()
            .with_single_cert(certificates, key)
            .expect("server certificate");
        let config = Arc::new(config);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("address").port();
        let targets = Arc::new(Mutex::new(Vec::new()));
        let record = targets.clone();
        std::thread::spawn(move || {
            for tcp in listener.incoming().flatten() {
                let (config, record) = (config.clone(), record.clone());
                std::thread::spawn(move || {
                    let Ok(connection) = ServerConnection::new(config) else { return };
                    let mut stream = StreamOwned::new(connection, tcp);
                    let Some(head) = read_head(&mut stream) else { return };
                    let target = head.split(' ').nth(1).unwrap_or_default().to_owned();
                    record.lock().expect("targets").push(target.clone());
                    answer(&mut stream, &target);
                    stream.conn.send_close_notify();
                    let _ = stream.flush();
                });
            }
        });
        Self { port, targets }
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.targets.lock().expect("targets"))
    }
}

fn loopback(address: &[u8]) -> bool {
    address == [127, 0, 0, 1]
}

/// The bytes or the error message of one download.
fn download(
    url: &str,
    budget_bytes: usize,
    timeout_ms: u64,
    public: bool,
) -> Result<usize, String> {
    let mut budget = ImageReadBudget {
        remaining_bytes: budget_bytes,
        deadline: Instant::now() + Duration::from_millis(timeout_ms),
        ..ImageReadBudget::default()
    };
    let bytes = if public {
        read_image_url(url, &mut budget)
    } else {
        fetch_media_url(url, &mut budget, loopback)
    };
    bytes.map(|bytes| bytes.len()).map_err(|error| error.message().to_owned())
}

fn failed<T>() -> Result<T, String> {
    Err(FAILED.to_owned())
}

fn to(status: u16, location: &str) -> String {
    let hex: String = location.bytes().map(|byte| format!("{byte:02x}")).collect();
    format!("/r/{status}/{hex}")
}

fn cases() {
    let origin = Origin::new();
    let web = TcpListener::bind("127.0.0.1:0").expect("bind");
    let (port, web_port) = (origin.port, web.local_addr().expect("address").port());
    let (https, http) =
        (format!("https://127.0.0.1:{port}"), format!("http://127.0.0.1:{web_port}"));
    let ok = "{\"path\": \"/status/200\"}".len();
    let check = |name: &str, url: String, expected: Result<Option<usize>, String>| {
        let got = download(&url, 1 << 20, 10_000, false);
        match (&got, &expected) {
            (Ok(_), Ok(None)) => {}
            _ => assert_eq!(got, expected.map(|length| length.unwrap_or_default()), "{name}"),
        }
        origin.take()
    };

    check("image 200", format!("{https}/status/200"), Ok(Some(ok)));
    check("image 404", format!("{https}/status/404"), failed());
    check("image 500", format!("{https}/status/500"), failed());
    check("image empty body", format!("{https}/empty"), failed());
    check("image 302 without Location", format!("{https}/no-location"), Ok(Some(2)));
    for status in [300, 301, 302, 303, 304, 307, 308] {
        let url = format!("{https}{}", to(status, "/status/200"));
        check(&format!("image {status} followed"), url, Ok(Some(ok)));
    }
    for (name, location, seen) in [
        ("absolute", format!("{https}/status/200"), "/status/200"),
        ("relative", "../../status/200".into(), "/status/200"),
        ("dot segments", "/x/../status/./200".into(), "/status/200"),
        ("query", "/status/200?q=a b".into(), "/status/200?q=a+b"),
        ("authority", format!("//127.0.0.1:{port}/status/200"), "/status/200"),
        ("localhost", format!("https://localhost:{port}/status/200"), "/status/200"),
        ("space", "/sp ace".into(), "/sp%20ace"),
        ("escapes", "/a%2fb?c=%2f+|{}".into(), "/a%2Fb?c=%2F+|{}"),
    ] {
        let name = format!("image Location {name}");
        let targets = check(&name, format!("{https}{}", to(302, &location)), Ok(None));
        assert_eq!(targets.last().map(String::as_str), Some(seen), "{name}");
    }
    check("image 3 redirects", format!("{https}/hop/3"), Ok(None));
    check("image 4 redirects", format!("{https}/hop/4"), failed());
    let downgrade = to(302, &format!("{http}/status/200"));
    check("image downgrade to http", format!("{https}{downgrade}"), failed());
    let elsewhere = to(302, &format!("https://127.0.0.2:{port}/status/200"));
    check("image redirect to 127.0.0.2", format!("{https}{elsewhere}"), failed());
    check("image literal 127.0.0.2", format!("https://127.0.0.2:{port}/"), failed());
    check("image decimal 127.0.0.2", format!("https://2130706434:{port}/"), failed());
    check("image userinfo", format!("https://user@127.0.0.1:{port}/status/200"), failed());
    let refused = Err("image URL must use HTTPS or a base64 data URL".to_owned());
    check("image http", format!("{http}/"), refused);
    // Raw bytes are percent-encoded as in a redirect.
    let targets = check("image non-ASCII path", format!("{https}/caf\u{e9} x"), Ok(None));
    assert_eq!(targets, ["/caf%C3%A9%20x"]);

    let budget = |name: &str, path: &str, bytes: usize, expected: Result<usize, String>| {
        assert_eq!(download(&format!("{https}{path}"), bytes, 10_000, false), expected, "{name}");
        origin.take();
    };
    budget("image budget exact", "/status/200", ok, Ok(ok));
    budget("image budget by length", "/status/200", ok - 1, failed());
    budget("image budget chunked", "/big-chunked", 1 << 20, failed());

    let started = Instant::now();
    assert_eq!(download(&format!("{https}/stall"), 1 << 20, 300, false), failed(), "image stall");
    assert!(started.elapsed() < Duration::from_secs(5), "image stall");

    // The real filter refuses every loopback form before connecting.
    origin.take();
    for host in ["127.0.0.1", "localhost", "[::1]", "2130706433"] {
        let url = format!("https://{host}:{port}/status/200");
        assert_eq!(download(&url, 1 << 20, 10_000, true), failed(), "public filter {host}");
    }
    assert_eq!(origin.take(), Vec::<String>::new(), "the origin was reached");
}

#[test]
fn image_url_downloads() {
    if std::env::var_os(CHILD).is_some() {
        return cases();
    }
    let proxy = TcpListener::bind("127.0.0.1:0").expect("bind");
    let address = proxy.local_addr().expect("address").to_string();
    let mut command = Command::new(std::env::current_exe().expect("test binary"));
    command.args(["--exact", "image_url_downloads", "--nocapture"]).env(CHILD, &address);
    for name in ["NIX_SSL_CERT_FILE", "SSL_CERT_DIR", "no_proxy", "NO_PROXY"] {
        command.env_remove(name);
    }
    for name in ["http_proxy", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"] {
        command.env(name, &address);
    }
    let status = command.env("SSL_CERT_FILE", fixture("ca.pem")).status().expect("run the cases");
    assert!(status.success(), "the image cases failed");
    proxy.set_nonblocking(true).expect("nonblocking");
    let reached = proxy.accept().map(|_| ()).map_err(|error| error.kind());
    assert_eq!(reached, Err(ErrorKind::WouldBlock), "a download reached the proxy");
}
