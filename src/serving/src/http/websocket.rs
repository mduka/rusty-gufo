//! RFC 6455 server connections (`src/protocol/websocket/cpp/websocket.cpp`):
//! the handshake, and a thin wrapper over gufo-http-server's session, whose
//! reader answers ping and close while the handler consumes a bounded queue
//! of complete messages.

use gufo_http_server::{
    GufoWsSession, ws_session_close, ws_session_is_closed, ws_session_receive,
    ws_session_send_binary, ws_session_send_text,
};
use gufo_websocket::accept_key;

use super::{HttpRequest, HttpResponse, WebSocketHandler, has_token};
use crate::audio_stream::decode_audio_base64;

/// Whether the comma-separated header `value` lists `token` (lowercase),
/// ignoring ASCII case and the blanks around each item.
pub fn is_websocket_upgrade(request: &HttpRequest) -> bool {
    has_token(&request.header("Upgrade"), "websocket")
}

/// The 101 response that hands the connection to `handler`, or 400 for an
/// invalid handshake.
pub fn upgrade_websocket(request: &HttpRequest, handler: WebSocketHandler) -> HttpResponse {
    let key = request.header("Sec-WebSocket-Key");
    let content_length = request.header("Content-Length");
    let key_ok = decode_audio_base64(key.as_bytes(), 16).is_some_and(|k| k.len() == 16);
    if request.method != "GET"
        || !is_websocket_upgrade(request)
        || !has_token(&request.header("Connection"), "upgrade")
        || request.header("Sec-WebSocket-Version") != "13"
        || (!content_length.is_empty() && content_length != "0")
        || !key_ok
    {
        return HttpResponse::new(
            400,
            "Bad Request",
            r#"{"error":{"message":"invalid WebSocket handshake","code":"invalid_websocket"}}"#,
        );
    }
    // The accept key is base64, so ASCII.
    let accept = String::from_utf8_lossy(&accept_key(key.as_bytes())).into_owned();
    let mut response = HttpResponse::new(101, "Switching Protocols", Vec::new())
        .with_header("Upgrade", "websocket")
        .with_header("Connection", "Upgrade")
        .with_header("Sec-WebSocket-Accept", accept);
    // Browser Realtime clients offer "realtime" (and may carry their API key
    // as a second protocol); the handshake must select one they offered.
    if has_token(&request.header("Sec-WebSocket-Protocol"), "realtime") {
        response = response.with_header("Sec-WebSocket-Protocol", "realtime");
    }
    response.websocket = Some(handler);
    response
}

/// One upgraded connection, for the duration of its handler.
pub struct WebSocket<'a> {
    session: &'a GufoWsSession,
}

impl<'a> WebSocket<'a> {
    pub(crate) fn new(session: &'a GufoWsSession) -> Self {
        Self { session }
    }

    /// The next complete text message; `None` once the connection closed.
    /// The frame reader hands out UTF-8 text only; anything else closes the
    /// session as invalid data.
    pub fn receive(&self) -> Option<String> {
        let message = ws_session_receive(self.session)?;
        match String::from_utf8(message) {
            Ok(text) => Some(text),
            Err(_) => {
                self.close(gufo_websocket::INVALID_DATA);
                None
            }
        }
    }

    pub fn send_text(&self, text: &str) -> bool {
        ws_session_send_text(self.session, text.as_bytes())
    }

    pub fn send_binary(&self, bytes: &[u8]) -> bool {
        ws_session_send_binary(self.session, bytes)
    }

    pub fn close(&self, code: u16) {
        ws_session_close(self.session, code);
    }

    pub fn cancelled(&self) -> bool {
        ws_session_is_closed(self.session)
    }
}

impl Drop for WebSocket<'_> {
    fn drop(&mut self) {
        self.close(1000);
    }
}
