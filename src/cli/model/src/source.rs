//! Models resolved when they are installed (`src/ext/model_source.hpp`, and
//! `resolve_model_source` of `src/cli/extension/host.cpp`). A model crate
//! registers a source for a Hugging Face owner
//! ([`crate::Builtins::add_source`]); `gufo model install <owner>/<name>`
//! asks it for the model's components, which gufo-extension-manager then pins
//! file by file from the Hub.

use std::fmt;

use gufo_json::Value;

use crate::download::{self, Client};
use crate::{Error, Result};

/// Reads from the Hugging Face Hub for a source's resolver, with the endpoint
/// and token `gufo model` uses (`ModelSourceHub`).
pub trait Hub {
    /// The body of `<endpoint>/api/<path>`, such as `models/<repo>/refs`.
    fn api(&self, path: &str) -> Result<String>;
    /// The text of one file of `repo` at a 40-hex `revision`.
    fn file(&self, repo: &str, revision: &str, path: &str) -> Result<String>;
}

/// One component of a resolved model: the files of one Hugging Face
/// repository at a pinned revision, installed at their repository paths in
/// the model directory (`ModelSourceComponent`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceComponent {
    pub role: String,
    /// The command option the component's path fills; `--model` for the one
    /// the model is served from, empty when the runner finds the component
    /// in the model directory on its own.
    pub option: String,
    pub repo: String,
    /// 40-hex commit.
    pub revision: String,
    /// The path passed to `option`, relative to the model directory; "." is
    /// the model directory itself.
    pub entry: String,
    /// Exact repository paths to install; empty installs every file except
    /// those matching `exclude`.
    pub include: Vec<String>,
    /// Patterns (`*` matches any run within one path part) a file's path or
    /// name must not match when `include` is empty.
    pub exclude: Vec<String>,
}

impl Default for SourceComponent {
    fn default() -> Self {
        Self {
            role: String::new(),
            option: String::new(),
            repo: String::new(),
            revision: String::new(),
            entry: ".".into(),
            include: Vec::new(),
            exclude: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceModel {
    /// The model ID: lowercase letters, digits, '.', '_' and '-'.
    pub id: String,
    pub license: String,
    pub description: String,
    pub components: Vec<SourceComponent>,
}

/// Resolves `repo` (`<owner>/<name>`) to a model with pinned revisions, or
/// fails saying why it cannot be installed.
pub type Resolve = Box<dyn Fn(&str, &dyn Hub) -> Result<SourceModel> + Send + Sync>;

/// Models resolved when they are installed rather than declared in a
/// manifest: `gufo model install <owner>/<name>` asks the source registered
/// for `<owner>`, whose every repository is approved (`ModelSource`).
pub struct ModelSource {
    /// The Hugging Face owner whose repositories this source resolves.
    pub owner: String,
    /// The provider that serves the resolved models.
    pub provider: String,
    /// The extension (model) the models are recorded under, and its version.
    pub extension: String,
    pub extension_version: String,
    pub resolve: Resolve,
}

impl fmt::Debug for ModelSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelSource")
            .field("owner", &self.owner)
            .field("provider", &self.provider)
            .field("extension", &self.extension)
            .field("extension_version", &self.extension_version)
            .finish_non_exhaustive()
    }
}

/// [`Hub`] over the client `gufo model` downloads with (`ModelSourceHub`).
struct ClientHub<'a>(&'a Client);

/// The largest API reply or file a resolver reads (`download::Get`'s
/// default limit).
const HUB_LIMIT: u64 = 64 << 20;

fn utf8(bytes: Vec<u8>, what: &str) -> Result<String> {
    String::from_utf8(bytes).map_err(|_| Error::new(format!("{what} is not UTF-8 text")))
}

impl Hub for ClientHub<'_> {
    fn api(&self, path: &str) -> Result<String> {
        let url = format!("{}/api/{path}", self.0.endpoint());
        utf8(self.0.get(&url, HUB_LIMIT)?, &url)
    }

    fn file(&self, repo: &str, revision: &str, path: &str) -> Result<String> {
        let url = file_url(self.0.endpoint(), repo, revision, path);
        utf8(self.0.get(&url, HUB_LIMIT)?, &url)
    }
}

/// The URL of one repository file at a revision (`HubFileUrl`).
pub(crate) fn file_url(endpoint: &str, repo: &str, revision: &str, path: &str) -> String {
    format!("{endpoint}/{repo}/resolve/{revision}/{}", download::escape_path(path))
}

fn strings(items: &[String]) -> Value {
    Value::Array(items.iter().cloned().map(Value::String).collect())
}

/// The object of `members`, in order.
fn object(members: Vec<(&str, Value)>) -> Result<Value> {
    let mut object = gufo_json::Object::new();
    for (key, value) in members {
        object.push(key.to_owned(), value).map_err(|_| Error::new("out of memory"))?;
    }
    Ok(Value::Object(object))
}

/// What `source` resolves `reference` to, as the JSON the model command
/// reads: the model with its provider and extension, and each component's
/// repository, revision, entry and file selection.
pub(crate) fn resolve(source: &ModelSource, reference: &str, client: &Client) -> Result<Vec<u8>> {
    let resolved = (source.resolve)(reference, &ClientHub(client))?;
    let text = |text: &str| Value::String(text.to_owned());
    let components = resolved
        .components
        .iter()
        .map(|component| {
            object(vec![
                ("role", text(&component.role)),
                ("option", text(&component.option)),
                ("repo", text(&component.repo)),
                ("revision", text(&component.revision)),
                ("entry", text(&component.entry)),
                ("include", strings(&component.include)),
                ("exclude", strings(&component.exclude)),
            ])
        })
        .collect::<Result<Vec<_>>>()?;
    let model = object(vec![
        ("id", text(&resolved.id)),
        ("license", text(&resolved.license)),
        ("description", text(&resolved.description)),
        ("provider", text(&source.provider)),
        ("extension", text(&source.extension)),
        ("extension_version", text(&source.extension_version)),
        ("components", Value::Array(components)),
    ])?;
    let dumped = gufo_json::dump(&model, gufo_json::Numbers::Canonical);
    Ok(dumped.map_err(|_| Error::new("out of memory"))?.into_bytes())
}
