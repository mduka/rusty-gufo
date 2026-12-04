//! The host-only text stack (`src/models/inkling2/text`): the byte-level BPE
//! tokenizer with its hand-written pre-tokenizer and Unicode tables, the
//! GGUF tokenizer metadata, the chat template's renderer, the tool-call
//! dialect and the pure part of the glue to Gufo's text API. Output equals
//! the official tokenizer and `chat_template.jinja`, as the C++ checks with
//! the goldens of `tests/fixtures`.

pub mod chat_template;
pub mod gguf_meta;
pub mod gufo_adapter;
pub mod json;
pub mod pretokenizer;
pub mod tokenizer;
pub mod tool_dialect;
pub mod unicode;
mod unicode_tables;
