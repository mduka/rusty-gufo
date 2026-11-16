//! A client's HTTP/1.x request head (RFC 9112, parsed by httparse) and the
//! body length it declares (upstream `src/core/http/src/request.rs`).

/// A complete request head.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Head<'a> {
    /// Bytes up to and including the empty line that ends the head.
    pub(super) len: usize,
    pub(super) method: &'a str,
    /// The target before its first `?`.
    pub(super) path: &'a str,
    /// The target after its first `?`, without it.
    pub(super) query: &'a str,
    pub(super) http11: bool,
    pub(super) headers: Vec<httparse::Header<'a>>,
    /// The body length from Content-Length, 0 without one; `None` when the
    /// framing is invalid: a Transfer-Encoding field (chunked bodies are not
    /// implemented), or Content-Length values that are not decimal digits,
    /// overflow or disagree.
    pub(super) content_length: Option<u64>,
    /// An `Expect: 100-continue` field.
    pub(super) expect_continue: bool,
}

/// The most header fields a head may have, as in cpp-httplib (llama-server).
pub(super) const MAXIMUM_FIELDS: usize = 100;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum HeadParse<'a> {
    /// No empty line has ended the head yet.
    Partial,
    /// Not an origin-form HTTP/1.0 or HTTP/1.1 request head.
    Malformed,
    /// More than [`MAXIMUM_FIELDS`] lines after the request line.
    TooManyFields,
    Complete(Head<'a>),
}

/// The offset of the empty line that ends a head in `buffer`, searching from
/// `from`: CRLF CRLF, or a bare LF on either line.
pub(super) fn head_end(buffer: &[u8], from: usize) -> Option<usize> {
    buffer[from.min(buffer.len())..]
        .windows(2)
        .position(|pair| pair == b"\n\n" || pair == b"\n\r")
        .map(|at| from + at)
}

/// Parses the head at the start of `buffer` once an empty line has ended
/// it. Bytes before `known_partial` were already parsed as `Partial`; the
/// head can only end in the bytes after them, so a buffer filled a little at
/// a time is searched once and parsed once, not once per read.
pub(super) fn parse_head(buffer: &[u8], known_partial: usize) -> HeadParse<'_> {
    // RFC 9112 2.2: one empty line before the request line is ignored. A
    // second one is rejected, so that empty lines cannot end every read.
    let start = match buffer {
        [] | [b'\r'] => return HeadParse::Partial,
        [b'\r', b'\n', ..] => 2,
        [b'\n', ..] => 1,
        _ => 0,
    };
    if matches!(buffer.get(start), Some(b'\r' | b'\n')) {
        return HeadParse::Malformed;
    }
    if head_end(buffer, known_partial.saturating_sub(3)).is_none() {
        return HeadParse::Partial;
    }
    // A slot per line of the head: every line after the request line is a
    // field or makes the head malformed, so too many are rejected before
    // anything is allocated.
    let Some(end) = head_end(buffer, start) else {
        return HeadParse::Partial;
    };
    let lines = buffer[start..=end]
        .iter()
        .filter(|&&byte| byte == b'\n')
        .count();
    if lines > MAXIMUM_FIELDS + 1 {
        return HeadParse::TooManyFields;
    }
    let mut slots = vec![httparse::EMPTY_HEADER; lines];
    let mut request = httparse::Request::new(&mut slots);
    let len = match request.parse(buffer) {
        Ok(httparse::Status::Complete(len)) => len,
        Ok(httparse::Status::Partial) => return HeadParse::Partial,
        Err(_) => return HeadParse::Malformed,
    };
    let (Some(method), Some(target), Some(version)) =
        (request.method, request.path, request.version)
    else {
        return HeadParse::Malformed;
    };
    // Origin form only: the server has no proxy or `OPTIONS *` behavior.
    if !target.starts_with('/') {
        return HeadParse::Malformed;
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let fields = request.headers.len();
    let mut headers = slots;
    headers.truncate(fields);
    HeadParse::Complete(Head {
        len,
        method,
        path,
        query,
        http11: version == 1,
        content_length: content_length(&headers),
        expect_continue: headers.iter().any(|header| {
            header.name.eq_ignore_ascii_case("expect")
                && header.value.eq_ignore_ascii_case(b"100-continue")
        }),
        headers,
    })
}

fn content_length(headers: &[httparse::Header<'_>]) -> Option<u64> {
    let mut length = None;
    for httparse::Header { name, value } in headers {
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return None;
        }
        if !name.eq_ignore_ascii_case("content-length") {
            continue;
        }
        if value.is_empty() {
            return None;
        }
        let parsed = value.iter().try_fold(0u64, |length, &digit| {
            if !digit.is_ascii_digit() {
                return None;
            }
            length.checked_mul(10)?.checked_add(u64::from(digit - b'0'))
        })?;
        if length.is_some_and(|length| length != parsed) {
            return None;
        }
        length = Some(parsed);
    }
    Some(length.unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(text: &[u8]) -> Head<'_> {
        match parse_head(text, 0) {
            HeadParse::Complete(head) => head,
            other => panic!("{:?}: {other:?}", String::from_utf8_lossy(text)),
        }
    }

    #[test]
    fn heads_and_framing() {
        let text = b"POST /v1/chat?stream=true HTTP/1.1\r\nHost: a\r\nContent-Length: 5\r\nExpect: 100-Continue\r\n\r\nhello";
        let parsed = head(text);
        assert_eq!(parsed.len, text.len() - 5);
        assert_eq!(
            (parsed.method, parsed.path, parsed.query),
            ("POST", "/v1/chat", "stream=true")
        );
        assert!(parsed.http11 && parsed.expect_continue);
        assert_eq!(parsed.content_length, Some(5));
        let field = |header: &httparse::Header<'_>| (header.name.to_owned(), header.value.to_vec());
        assert_eq!(field(&parsed.headers[0]), ("Host".into(), b"a".to_vec()));
        // RFC 9112 2.2: a bare LF ends a line, and an empty line before the
        // request line is ignored.
        let fields = head(b"\r\nGET / HTTP/1.0\nX: 1\n\n").headers;
        assert_eq!(
            fields.iter().map(field).collect::<Vec<_>>(),
            [("X".into(), b"1".to_vec())]
        );
        assert!(!head(b"GET / HTTP/1.0\r\n\r\n").http11);
        for framing in [
            &b"Transfer-Encoding: chunked"[..],
            b"Content-Length: +5",
            b"Content-Length: 5\r\nContent-Length: 6",
            b"Content-Length: 99999999999999999999",
            b"Content-Length: 0x5",
        ] {
            let text = [&b"POST / HTTP/1.1\r\n"[..], framing, b"\r\n\r\n"].concat();
            assert_eq!(head(&text).content_length, None, "{framing:?}");
        }
        assert_eq!(
            head(b"POST / HTTP/1.1\r\nContent-Length: 05\r\ncontent-length: 5\r\n\r\n")
                .content_length,
            Some(5)
        );
    }

    #[test]
    fn rejections_and_partial_heads() {
        for text in [
            &b"GET  / HTTP/1.1\r\n\r\n"[..],
            b"GET\t/ HTTP/1.1\r\n\r\n",
            b"G@T / HTTP/1.1\r\n\r\n",
            b"GET /a\x01b HTTP/1.1\r\n\r\n",
            b"GET / HTTP/2\r\n\r\n",
            b"GET http://h/ HTTP/1.1\r\n\r\n",
            b"GET / HTTP/1.1\r\nX : v\r\n\r\n",
            b"GET / HTTP/1.1\r\nX: a\r\n b\r\n\r\n",
            b"GET / HTTP/1.1\r\nX: a\x00b\r\n\r\n",
            b"\r\n\r\nGET / HTTP/1.1\r\n\r\n",
            b"\n\n",
        ] {
            assert_eq!(
                parse_head(text, 0),
                HeadParse::Malformed,
                "{:?}",
                String::from_utf8_lossy(text)
            );
        }
        let text = b"GET / HTTP/1.1\r\nHost: a\r\n\r\n";
        for len in 0..text.len() {
            assert_eq!(parse_head(&text[..len], 0), HeadParse::Partial, "{len}");
        }
        // A head is parsed only once it has ended, and bytes known to be
        // partial are not searched again.
        assert_eq!(
            parse_head(b"GET\t/ HTTP/1.1\r\nHost: a\r\n", 0),
            HeadParse::Partial
        );
        assert_eq!(
            parse_head(b"GET / HTTP/1.1\r\nHost: a\r\n", 10),
            HeadParse::Partial
        );
        assert!(matches!(
            parse_head(text, text.len() - 2),
            HeadParse::Complete(_)
        ));
    }

    #[test]
    fn field_limit() {
        let with_fields = |count: usize, line_end: &str| {
            let mut text = format!("\r\nGET / HTTP/1.1{line_end}");
            for index in 0..count {
                text += &format!("X-{index}: v{line_end}");
            }
            text + line_end
        };
        assert_eq!(
            head(with_fields(MAXIMUM_FIELDS, "\r\n").as_bytes())
                .headers
                .len(),
            MAXIMUM_FIELDS
        );
        assert_eq!(
            head(with_fields(MAXIMUM_FIELDS, "\n").as_bytes())
                .headers
                .len(),
            MAXIMUM_FIELDS
        );
        for line_end in ["\r\n", "\n"] {
            let text = with_fields(MAXIMUM_FIELDS + 1, line_end);
            assert_eq!(parse_head(text.as_bytes(), 0), HeadParse::TooManyFields);
        }
        // A line that is no field still counts.
        let text = with_fields(MAXIMUM_FIELDS, "\r\n").replacen("\r\n\r\n", "\r\n x\r\n\r\n", 1);
        assert_eq!(parse_head(text.as_bytes(), 0), HeadParse::TooManyFields);
    }
}
