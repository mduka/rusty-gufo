//! `gufo model`'s host: rusty-gufo's side of Gufo 0.43.0's `gufo model`,
//! whose commands run in gufo-extension-manager (`src/ext/extension_manager`,
//! Gufo #1522, #1582) as they do in Gufo. This crate is what Gufo's host
//! provides there (the C host `abi/host.rs` with its `transfer` modules, and
//! `src/cli/extension_host/extension_host.cpp`): the built-in catalog, the
//! console, the store lock, SHA-256, reflinks, the model sources and the
//! Hugging Face transfers.
//!
//! - [`download`]: parallel, ranged and resumable downloads hashed with
//!   SHA-256, and the reuse of the Hugging Face cache (Gufo 0.43.0's
//!   `transfer/download.rs` and `transfer/hub.rs`, over
//!   `gufo-http-client`).
//! - [`source`]: the model sources that resolve a Hugging Face owner's
//!   repositories at install time (`gufo model install <OWNER>/<NAME>`).
//! - [`Builtins`]: what this build offers, from the manifests the model
//!   crates embed (the "models" entries of Gufo's extension manifests and
//!   their `models.lock.json`), as Gufo's generated `BuiltinModelCatalog`.

#![forbid(unsafe_code)]

pub mod download;
mod host;
pub mod source;
mod store;

use std::borrow::Cow;
use std::ffi::OsString;
use std::fmt;
use std::io::Write;
use std::path::PathBuf;

use gufo_extension_manager::config::Config;
use gufo_extension_manager::error::Error as HostError;
use gufo_extension_manager::model;
use gufo_json::{Object, Value};

/// A failure: the message printed after `Error: `.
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

/// The environment variables the host reads, captured once, so that a test
/// can give its own without changing the process environment. An empty value
/// counts as unset, as in Gufo. The store's `GUFO_MODELS_DIR` is not among
/// them: gufo-extension-manager reads it from the process.
#[derive(Debug, Clone, Default)]
pub struct Environment {
    variables: Vec<(&'static str, OsString)>,
}

impl Environment {
    /// Every variable the host reads.
    pub const NAMES: [&'static str; 7] = [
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
        self.path(name).map(|value| value.to_string_lossy().into_owned()).unwrap_or_default()
    }

    /// XDG_DATA_HOME, else $HOME/.local/share (`UserDataDirectory`).
    pub(crate) fn user_data_directory(&self) -> Option<PathBuf> {
        self.path("XDG_DATA_HOME")
            .or_else(|| self.path("HOME").map(|home| home.join(".local").join("share")))
    }

    /// XDG_CACHE_HOME, else $HOME/.cache (`UserCacheDirectory`).
    pub(crate) fn user_cache_directory(&self) -> Option<PathBuf> {
        self.path("XDG_CACHE_HOME").or_else(|| self.path("HOME").map(|home| home.join(".cache")))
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

    /// Writes to standard output and flushes, so that a step's line shows
    /// before its download starts.
    pub(crate) fn out_bytes(&mut self, text: &[u8]) {
        let _ = self.out.write_all(text);
        let _ = self.out.flush();
    }

    pub(crate) fn err_bytes(&mut self, text: &[u8]) {
        let _ = self.err.write_all(text);
        let _ = self.err.flush();
    }

    pub(crate) fn err(&mut self, text: &str) {
        self.err_bytes(text.as_bytes());
    }

    /// `std::cout << std::flush`.
    pub(crate) fn flush(&mut self) {
        let _ = self.out.flush();
    }

    pub(crate) fn terminal(&self) -> bool {
        self.terminal
    }
}

/// One model crate's embedded manifest and lock.
#[derive(Debug, Clone)]
struct Builtin {
    /// `{"schema", "name", "version", "models"}` of the extension manifest.
    manifest: Cow<'static, str>,
    /// `models.lock.json`.
    lock: Cow<'static, str>,
}

/// What this build offers: the manifests the model crates embed and the
/// registered model sources (`RegisterBuiltExtensions` in Gufo).
#[derive(Default)]
pub struct Builtins {
    catalogs: Vec<Builtin>,
    sources: Vec<source::ModelSource>,
}

impl Builtins {
    /// Adds a model crate's `models.json` and `models.lock.json`.
    pub fn add_catalog(
        &mut self,
        manifest: impl Into<Cow<'static, str>>,
        lock: impl Into<Cow<'static, str>>,
    ) {
        self.catalogs.push(Builtin { manifest: manifest.into(), lock: lock.into() });
    }

    /// Registers the source of a Hugging Face owner; it replaces an earlier
    /// one of the same owner (`Registry::AddModelSource`).
    pub fn add_source(&mut self, source: source::ModelSource) {
        match self.sources.iter_mut().find(|existing| existing.owner == source.owner) {
            Some(existing) => *existing = source,
            None => self.sources.push(source),
        }
    }

    /// `BuiltinModelCatalog()`: per manifest that declares models, its name,
    /// version, models and lock (`null` without one), in the order they were
    /// added, as Gufo's build writes it (cmake/GufoExtension.cmake).
    fn catalog(&self) -> Result<Vec<u8>> {
        let parse = |text: &str, what: &str| {
            gufo_extension_manager::error::parse(text.as_bytes())
                .map_err(|error| Error::new(format!("built-in model {what}: {}", failure(error))))
        };
        let memory = |_| Error::new("out of memory");
        let mut entries = Vec::new();
        for builtin in &self.catalogs {
            let manifest = parse(&builtin.manifest, "manifest")?;
            let Some(models) = manifest.get("models") else {
                continue;
            };
            let lock = match builtin.lock.trim().is_empty() {
                true => Value::Null,
                false => parse(&builtin.lock, "lock")?,
            };
            let mut entry = Object::new();
            for key in ["name", "version"] {
                let value = manifest.get(key).cloned().unwrap_or(Value::String(String::new()));
                entry.push(key.to_owned(), value).map_err(memory)?;
            }
            entry.push("models".to_owned(), models.clone()).map_err(memory)?;
            entry.push("lock".to_owned(), lock).map_err(memory)?;
            entries.push(Value::Object(entry));
        }
        let catalog = gufo_json::dump(&Value::Array(entries), gufo_json::Numbers::Canonical);
        Ok(catalog.map_err(memory)?.into_bytes())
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

    /// What the commands know about this gufo (`extension_host::Config`):
    /// the user data and cache directories and the built-in catalog.
    fn config(&self) -> Result<Config> {
        Ok(Config {
            user_data_directory: self.environment.user_data_directory(),
            builtin_models: self.builtins.catalog()?,
            user_cache_directory: self.environment.user_cache_directory(),
            ..Config::default()
        })
    }
}

/// The message gufo prints for a failed call (`RunModel`'s handlers).
fn failure(error: HostError) -> String {
    match error {
        HostError::Message(text) => String::from_utf8_lossy(&text).into_owned(),
        HostError::NoMemory => "std::bad_alloc".into(),
        HostError::Stopped | HostError::Internal => "internal error in gufo model".into(),
    }
}

/// Runs `gufo model <args>` and returns its exit status (`model_run`): 0
/// after the help, 2 after a usage error, 1 after an error.
pub fn run(context: &Context, args: &[String], console: &mut Console) -> i32 {
    let config = match context.config() {
        Ok(config) => config,
        Err(error) => {
            console.err(&format!("Error: {error}\n"));
            return 1;
        }
    };
    let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
    let result = model::run(&mut host::ModelHost::new(context, console), &config, &args);
    match result {
        Ok(status) => status,
        Err(error) => {
            console.err(&format!("Error: {}\n", failure(error)));
            1
        }
    }
}

/// Replaces the value of `--model`/`-m` with an installed model's path when
/// it names an installed model rather than an existing file
/// (`ResolveModelArguments`). `args` follow the program name; `model`,
/// `extension` and `help` keep theirs, and so does a command line without
/// `--model`. `--diarization-model` and `--speaker-model` take a name as
/// `--model` does. Fails when the value names a known model that is not
/// installed.
pub fn resolve_model_arguments(context: &Context, args: &[String]) -> Result<Vec<String>> {
    let mut resolved = args.to_vec();
    let model = |arg: &String| {
        let option = arg.split_once('=').map_or(arg.as_str(), |(option, _)| option);
        matches!(option, "--model" | "--diarization-model" | "--speaker-model") || arg == "-m"
    };
    if resolved.len() < 2
        || matches!(resolved[0].as_str(), "model" | "extension" | "help")
        || !resolved[1..].iter().any(model)
    {
        return Ok(resolved);
    }
    let config = context.config()?;
    // Resolving writes nothing.
    let (mut out, mut err) = (std::io::sink(), std::io::sink());
    let mut console = Console::new(&mut out, &mut err, false);
    let mut host = host::ModelHost::new(context, &mut console);
    let line: Vec<&[u8]> =
        std::iter::once(&b"gufo"[..]).chain(args.iter().map(|arg| arg.as_bytes())).collect();
    let mut replace = |index: usize, value: &[u8]| {
        let slot = index.checked_sub(1).and_then(|index| resolved.get_mut(index));
        *slot.ok_or(HostError::Internal)? = String::from_utf8_lossy(value).into_owned();
        Ok(())
    };
    let result = model::resolve_arguments(&mut host, &config, &line, &mut replace);
    result.map_err(|error| Error::new(failure(error)))?;
    Ok(resolved)
}
