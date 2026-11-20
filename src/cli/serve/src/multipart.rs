//! `multipart/form-data` bodies for the ASR, image-edit and video APIs
//! (`src/cli/serve/multipart.{hpp,cpp}`): gufo-http's RFC 7578 parser
//! (Gufo's `multipart.rs`) with field names as text. Each API passes its
//! field limit and whether names must be unique, maps the failures to its
//! own statuses and messages, and passes on the parser's messages for
//! malformed bodies (`Failure::Malformed`).

pub use gufo_http::multipart::{Failure, Limits};

/// One field of a form (`MultipartField`).
pub struct Field<'a> {
    /// The field name; bytes that are not UTF-8 become U+FFFD.
    pub name: String,
    /// Its Content-Disposition has a `filename` (or `filename*`) parameter.
    pub has_filename: bool,
    pub content: &'a [u8],
}

/// `ParseMultipart`: reads the form in `body`, handing each field to
/// `on_field` in body order, each after the checks before it, until
/// `on_field` returns false (`Failure::Stopped`).
pub fn parse(
    content_type: &str,
    body: &[u8],
    limits: Limits,
    on_field: &mut dyn FnMut(Field<'_>) -> bool,
) -> Result<(), Failure> {
    gufo_http::multipart::parse(content_type.as_bytes(), body, limits, &mut |field| {
        on_field(Field {
            name: String::from_utf8_lossy(field.name).into_owned(),
            has_filename: field.has_filename,
            content: field.content,
        })
    })
}
