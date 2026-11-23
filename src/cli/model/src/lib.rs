//! `gufo model`: Gufo 0.36.0's `src/cli/model` (Gufo #1203, with the model
//! sources of #1315). It lists, installs, updates, removes and verifies the
//! weights that the built-in models pin by Hugging Face revision, size and
//! SHA-256, and replaces `--model <ID>` with an installed model's path in
//! every other command.
//!
//! - [`catalog`]: the models on offer, from the manifests the model crates
//!   embed (the "models" entries of Gufo's extension manifests and their
//!   `models.lock.json`).
//! - [`store`]: the installed models in `$GUFO_MODELS_DIR`, else
//!   `$XDG_DATA_HOME/gufo/models`: `installed.json`, content-addressed
//!   blobs, hard-linked model directories, garbage collection.
//! - [`download`]: parallel, ranged and resumable downloads hashed with
//!   SHA-256, and the reuse of the Hugging Face cache.
//! - [`source`]: models resolved from a Hugging Face owner's repositories at
//!   install time (`gufo model install <OWNER>/<NAME>`).
//!
//! The installed extensions, `gufo model list --registry` and the NixOS
//! model sync of Gufo are not ported: rusty-gufo builds every model in.

#![forbid(unsafe_code)]

pub mod catalog;
mod command;
pub mod download;
pub mod source;
pub mod store;

use std::borrow::Cow;
use std::ffi::OsString;
use std::fmt;
use std::io::Write;
use std::path::PathBuf;

pub use command::{resolve_model_arguments, run};

/// A failure of a model command: the message printed after `Error: `.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    /// `context: error`, for a failed file system call.
    pub(crate) fn io(context: impl fmt::Display, error: &std::io::Error) -> Self {
        Self(format!("{context}: {error}"))
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// The environment variables `gufo model` reads, captured once, so that a
/// test can give its own without changing the process environment. An empty
/// value counts as unset, as in Gufo.
#[derive(Debug, Clone, Default)]
pub struct Environment {
    variables: Vec<(&'static str, OsString)>,
}

impl Environment {
    /// Every variable `gufo model` reads.
    pub const NAMES: [&'static str; 8] = [
        "GUFO_MODELS_DIR",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_TOKEN",
        "HF_ENDPOINT",
    ];

    /// The process's values of [`Environment::NAMES`].
    pub fn from_process() -> Self {
        let mut environment = Self::default();
        for name in Self::NAMES {
            if let Some(value) = std::env::var_os(name) {
                environment.set(name, value);
            }
        }
        environment
    }

    /// Sets `name`, one of [`Environment::NAMES`]; other names are ignored.
    pub fn set(&mut self, name: &str, value: impl Into<OsString>) {
        let Some(name) = Self::NAMES.into_iter().find(|known| *known == name) else {
            return;
        };
        let value = value.into();
        match self.variables.iter_mut().find(|(known, _)| *known == name) {
            Some(entry) => entry.1 = value,
            None => self.variables.push((name, value)),
        }
    }

    pub fn remove(&mut self, name: &str) {
        self.variables.retain(|(known, _)| *known != name);
    }

    /// The value of `name` when it is set and not empty.
    pub(crate) fn path(&self, name: &str) -> Option<PathBuf> {
        self.variables
            .iter()
            .find(|(known, value)| *known == name && !value.is_empty())
            .map(|(_, value)| PathBuf::from(value))
    }

    /// The text of `name`, empty when it is unset.
    pub(crate) fn text(&self, name: &str) -> String {
        self.path(name)
            .map(|value| value.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// XDG_DATA_HOME, else $HOME/.local/share (`UserDataDirectory`).
    pub(crate) fn user_data_directory(&self) -> Option<PathBuf> {
        self.path("XDG_DATA_HOME").or_else(|| {
            self.path("HOME")
                .map(|home| home.join(".local").join("share"))
        })
    }

    /// XDG_CACHE_HOME, else $HOME/.cache (`UserCacheDirectory`).
    pub(crate) fn user_cache_directory(&self) -> Option<PathBuf> {
        self.path("XDG_CACHE_HOME")
            .or_else(|| self.path("HOME").map(|home| home.join(".cache")))
    }
}

/// Where a command writes: its report to `out`, warnings, errors and
/// download progress to `err`, which redraws its progress line in place when
/// it is a terminal.
pub struct Console<'a> {
    out: &'a mut dyn Write,
    err: &'a mut dyn Write,
    terminal: bool,
}

impl<'a> Console<'a> {
    pub fn new(out: &'a mut dyn Write, err: &'a mut dyn Write, terminal: bool) -> Self {
        Self { out, err, terminal }
    }

    /// Writes to standard output and flushes, as the C++ `std::flush` after
    /// each step of an install.
    pub(crate) fn out(&mut self, text: &str) {
        let _ = self.out.write_all(text.as_bytes());
        let _ = self.out.flush();
    }

    pub(crate) fn err(&mut self, text: &str) {
        let _ = self.err.write_all(text.as_bytes());
        let _ = self.err.flush();
    }

    pub(crate) fn terminal(&self) -> bool {
        self.terminal
    }
}

/// What this build offers: the manifests the model crates embed and the
/// registered model sources (`RegisterBuiltExtensions` in Gufo).
#[derive(Default)]
pub struct Builtins {
    catalogs: Vec<catalog::Builtin>,
    sources: Vec<source::ModelSource>,
}

impl Builtins {
    /// Adds a model crate's `models.json` and `models.lock.json`.
    pub fn add_catalog(
        &mut self,
        manifest: impl Into<Cow<'static, str>>,
        lock: impl Into<Cow<'static, str>>,
    ) {
        self.catalogs.push(catalog::Builtin {
            manifest: manifest.into(),
            lock: lock.into(),
        });
    }

    /// Registers the source of a Hugging Face owner; it replaces an earlier
    /// one of the same owner (`Registry::AddModelSource`).
    pub fn add_source(&mut self, source: source::ModelSource) {
        match self
            .sources
            .iter_mut()
            .find(|existing| existing.owner == source.owner)
        {
            Some(existing) => *existing = source,
            None => self.sources.push(source),
        }
    }

    pub(crate) fn catalogs(&self) -> &[catalog::Builtin] {
        &self.catalogs
    }

    /// The source for `reference` when it is `<owner>/<name>` and a source is
    /// registered for the owner.
    pub(crate) fn find_source(&self, reference: &str) -> Option<&source::ModelSource> {
        if !catalog::is_repository(reference) {
            return None;
        }
        let owner = reference.split('/').next()?;
        self.sources.iter().find(|source| source.owner == owner)
    }

    /// True when `reference` is `<owner>/<name>` and a source is registered
    /// for the owner (`HasSource`).
    pub fn has_source(&self, reference: &str) -> bool {
        self.find_source(reference).is_some()
    }

    /// Every registered source, by owner.
    pub(crate) fn sources(&self) -> Vec<&source::ModelSource> {
        let mut sources: Vec<_> = self.sources.iter().collect();
        sources.sort_by(|a, b| a.owner.cmp(&b.owner));
        sources
    }
}

/// Everything a model command needs besides its arguments.
pub struct Context {
    pub builtins: Builtins,
    pub environment: Environment,
    /// The download settings; `--connections` replaces the connection count.
    pub download: download::Options,
}

impl Context {
    /// `builtins` with the process environment and the default downloads.
    pub fn from_process(builtins: Builtins) -> Self {
        Self {
            builtins,
            environment: Environment::from_process(),
            download: download::Options::default(),
        }
    }
}
