//! The `gufo` command dispatcher: `--model` resolution, the top-level help
//! and version, the commands written in Rust (`eval`, `extension`, `model`)
//! and the command lines of every other command, all parsed with clap. The
//! startup banner, the extension lines of `--version`, the extension host,
//! the registry and what the commands run after parsing come from the
//! [`Host`].
//!
//! rusty-gufo takes Gufo 0.44.0's `src/cli/dispatch` (#1580, #1582, #1585,
//! #1590) without its C ABI: `abi.rs`, `parse_abi.rs`, `values.rs` and
//! `include/gufo/cli.h` are not taken, and the `gufo` binary implements
//! [`Host`] in Rust over its own commands. The other modules are verbatim but
//! for the lines marked `rusty-gufo:` and the `use` lines they change: the
//! C mirrors of the requests and their `ffi` conversions are cut, the
//! registry carries no handle, the top-level help and the serve overview
//! list what this build runs, TP=2 across two hosts is not ported (no
//! `serve llm --tp-*` options, no `diagnose --section rdma`), and
//! rusty-gufo's own options and commands come from [`rusty_gufo`]. The
//! host, the requests and the dispatcher are `pub` (Gufo's are
//! `pub(crate)`) for the binary.

#![forbid(unsafe_code)]

mod args;
pub mod bench;
pub mod decide;
pub mod diagnose;
mod dispatch;
pub mod draft;
mod help;
pub mod lora;
mod parser;
mod probe;
pub mod prompt;
pub mod provider;
pub mod rusty_gufo;
pub mod sampling;
pub mod serve;
pub mod speak;
pub mod transcribe;
pub mod video;

pub use dispatch::{Host, Registry, dispatch};
