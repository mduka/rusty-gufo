//! Models resolved when they are installed (`src/cli/model/source.cpp`,
//! `src/ext/model_source.hpp`). A model crate registers a source for a
//! Hugging Face owner ([`crate::Builtins::add_source`]); `gufo model install
//! <owner>/<name>` then asks it for the model's components and pins each
//! file's size and SHA-256 from the Hub: LFS files by their recorded SHA-256,
//! other files by downloading them and checking their Git object ID.

use std::fmt;
use std::fs;
use std::path::Path;

use sha2::{Digest as _, Sha256};

use crate::catalog::{self, Component, File, Install, Model};
use crate::download::{self, Client};
use crate::store;
use crate::{Builtins, Error, Result};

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
    /// Patterns ([`matches`]) a file's path or name must not match when
    /// `include` is empty.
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

/// `pattern` against all of `text`; `*` matches any run of characters
/// within one path part.
fn glob(pattern: &[u8], text: &[u8]) -> bool {
    match pattern.split_first() {
        None => text.is_empty(),
        Some((b'*', rest)) => {
            for skip in 0..=text.len() {
                if skip > 0 && text[skip - 1] == b'/' {
                    return false;
                }
                if glob(rest, &text[skip..]) {
                    return true;
                }
            }
            false
        }
        Some((first, rest)) => text
            .split_first()
            .is_some_and(|(byte, text)| byte == first && glob(rest, text)),
    }
}

/// True when `path` (a repository path) or its file name matches `pattern`,
/// in which `*` matches any run of characters within one path part.
pub fn matches(pattern: &str, path: &str) -> bool {
    glob(pattern.as_bytes(), path.as_bytes())
        || path
            .rsplit_once('/')
            .is_some_and(|(_, name)| glob(pattern.as_bytes(), name.as_bytes()))
}

/// The Git object ID of a file's content, as the Hub reports a non-LFS file.
pub fn git_blob_id(content: &[u8]) -> String {
    let mut hasher = gufo_sha1::Sha1::new();
    hasher.update(format!("blob {}\0", content.len()).as_bytes());
    hasher.update(content);
    hasher
        .finish()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// [`Hub`] over the client `gufo model` downloads with.
struct ClientHub<'a>(&'a Client);

/// The largest API reply or file a resolver reads.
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
        let url = format!(
            "{}/{repo}/resolve/{revision}/{}",
            self.0.endpoint(),
            download::escape_path(path)
        );
        utf8(self.0.get(&url, HUB_LIMIT)?, &url)
    }
}

/// Writes `content` as the blob `sha256` unless the store has it.
fn store_blob(store: &Path, sha256: &str, content: &[u8]) -> Result<()> {
    let blob = store::blob_path(store, sha256);
    if blob.is_file() {
        return Ok(());
    }
    if let Some(parent) = blob.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| Error::io(format!("cannot create {}", parent.display()), &error))?;
    }
    let mut temporary = blob.clone().into_os_string();
    temporary.push(".tmp");
    let temporary = std::path::PathBuf::from(temporary);
    fs::write(&temporary, content)
        .map_err(|error| Error::io(format!("cannot write {}", temporary.display()), &error))?;
    store::rename(&temporary, &blob)
}

/// The component's files at its revision, with their sizes and SHA-256.
/// Small files that are not in LFS are downloaded into the store's blobs
/// here.
fn files(component: &SourceComponent, store: &Path, client: &Client) -> Result<Vec<File>> {
    let url = format!(
        "{}/api/models/{}/tree/{}?recursive=true",
        client.endpoint(),
        component.repo,
        component.revision
    );
    let tree = gufo_core::json::parse(&client.get(&url, HUB_LIMIT)?)
        .map_err(|error| Error::new(format!("cannot list {}: {error}", component.repo)))?;
    if !tree.is_array() {
        return Err(Error::new(format!("cannot list {}", component.repo)));
    }
    let entries = tree.items();
    let mut files = Vec::new();
    for entry in entries {
        if catalog::text(entry, "type") != "file" {
            continue;
        }
        let path = catalog::text(entry, "path");
        let wanted = if component.include.is_empty() {
            !component
                .exclude
                .iter()
                .any(|pattern| matches(pattern, &path))
        } else {
            component.include.contains(&path)
        };
        if !wanted {
            continue;
        }
        if !catalog::safe_relative_path(&path) {
            return Err(Error::new(format!(
                "{} has an invalid path {path}",
                component.repo
            )));
        }
        let size = entry.member_double("size", 0.0) as u64;
        if let Some(lfs) = entry.find("lfs").filter(|lfs| lfs.is_object()) {
            let sha256 = catalog::text(lfs, "oid");
            if !catalog::is_sha256(&sha256) {
                return Err(Error::new(format!(
                    "{}: no SHA-256 for {path}",
                    component.repo
                )));
            }
            files.push(File { path, size, sha256 });
            continue;
        }
        let content = client.get(
            &format!(
                "{}/{}/resolve/{}/{}",
                client.endpoint(),
                component.repo,
                component.revision,
                download::escape_path(&path)
            ),
            size,
        )?;
        if content.len() as u64 != size || git_blob_id(&content) != catalog::text(entry, "oid") {
            return Err(Error::new(format!(
                "{}: {path} does not match its Git object ID",
                component.repo
            )));
        }
        let sha256 = download::hex(&Sha256::digest(&content));
        store_blob(store, &sha256, &content)?;
        files.push(File { path, size, sha256 });
    }
    if !component.include.is_empty() && files.len() != component.include.len() {
        return Err(Error::new(format!(
            "{}@{} lacks files the package names",
            component.repo,
            component.revision.get(..8).unwrap_or(&component.revision)
        )));
    }
    if files.is_empty() {
        return Err(Error::new(format!(
            "{} has no files to install",
            component.repo
        )));
    }
    Ok(files)
}

/// The model `reference` resolves to, with every component required. Files
/// that are not in LFS are stored as blobs of `store` while their SHA-256 is
/// computed.
pub fn resolve(
    reference: &str,
    store: &Path,
    builtins: &Builtins,
    client: &Client,
) -> Result<Model> {
    let Some(source) = builtins.find_source(reference) else {
        return Err(Error::new(format!("no extension resolves {reference}")));
    };
    let resolved = (source.resolve)(reference, &ClientHub(client))?;
    if !catalog::is_model_id(&resolved.id) {
        return Err(Error::new(format!(
            "{reference} resolved to an invalid ID '{}'",
            resolved.id
        )));
    }
    let mut model = Model {
        id: resolved.id,
        provider: source.provider.clone(),
        license: resolved.license,
        description: resolved.description,
        extension: source.extension.clone(),
        extension_version: source.extension_version.clone(),
        extension_status: "built-in".into(),
        components: Vec::with_capacity(resolved.components.len()),
    };
    let mut primary = 0;
    for component in &resolved.components {
        if !catalog::is_revision(&component.revision)
            || !catalog::is_repository(&component.repo)
            || (component.entry != "." && !catalog::safe_relative_path(&component.entry))
        {
            return Err(Error::new(format!(
                "{reference}: invalid component {}",
                component.role
            )));
        }
        if component.option == "--model" {
            primary += 1;
        }
        model.components.push(Component {
            role: component.role.clone(),
            option: component.option.clone(),
            install: Install::Required,
            repo: component.repo.clone(),
            revision: component.revision.clone(),
            entry: component.entry.clone(),
            files: files(component, store, client)?,
        });
    }
    if primary != 1 {
        return Err(Error::new(format!(
            "{reference} must resolve to exactly one --model component"
        )));
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_match_paths_and_names() {
        assert!(matches("*.png", "a.png"));
        assert!(matches("*.png", "images/a.png"));
        assert!(!matches("*.png", "a.png.txt"));
        assert!(matches("README.md", "README.md"));
        assert!(matches("README.md", "docs/README.md"));
        // The name matches where the whole path cannot.
        assert!(matches("*", "a/b"));
        assert!(matches("assets/*", "assets/x.jpg"));
        assert!(!matches("assets/*", "assets/x/y.jpg"));
        assert!(!matches("a*c", "ab/c"));
        assert!(matches("", "") && !matches("", "a"));
    }

    #[test]
    fn git_object_ids() {
        assert_eq!(
            git_blob_id(b"hello\n"),
            "ce013625030ba8dba906f756967f9e9ca394464a"
        );
        assert_eq!(git_blob_id(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
    }
}
