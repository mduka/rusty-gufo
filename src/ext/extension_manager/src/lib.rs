//! `gufo model`: installs, updates, removes, verifies and lists model weights,
//! and gives `--model <ID>` an installed model's path, with the checks, check
//! order and messages of the C++ command it replaced
//! (src/cli/model/{catalog,source,store,model}.cpp at gufo-org/gufo#1516).
//! The console output, SHA-256, the Hugging Face transfers and the model
//! sources run through the [`host::Host`], which gufo-model implements.
//!
//! Gufo 0.39.0's src/ext/extension_manager without its C ABI (`abi/`) and
//! what only `gufo extension` and the extension registry use (`command/`,
//! `build.rs`, `fetch.rs`, `index.rs`, `sdk.rs`, `source.rs`, `version.rs`,
//! `model/registry.rs`): rusty-gufo builds every model in. The other modules
//! are verbatim but for the lines marked `rusty-gufo:` (the catalog holds the
//! built-in models only and `list` takes no `--registry`; installed.json's
//! file records and a model source's repositories and LFS digests are
//! checked; the host has no registry callback; tests that need a store set it
//! in a child process).

#![forbid(unsafe_code)]

pub mod config;
pub mod digest;
pub mod error;
pub mod fields;
pub mod fs;
pub mod host;
pub mod model;
pub mod store;
