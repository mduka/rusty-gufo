//! What a client's HTTP/1.x request says about itself, and the forms it
//! sends: Gufo 0.39.0's `src/protocol/http`, whose `request.rs` and
//! `multipart.rs` are taken verbatim, without its C ABI. The server reads
//! the request head (RFC 9112, through httparse) and its body length with
//! `request::parse_head`, query parameters with `request::query_param`,
//! token lists such as `Connection: upgrade` with `request::has_token`, and
//! the `multipart/form-data` bodies (RFC 7578) of the ASR, image-edit and
//! video APIs with `multipart::parse`.

#![forbid(unsafe_code)]

pub mod multipart;
pub mod request;
