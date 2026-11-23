//! Installed model weights (`src/cli/model/store.cpp`). The store lives in
//! `$GUFO_MODELS_DIR`, else `<user data>/gufo/models`:
//!
//! ```text
//! installed.json        state, written atomically
//! blobs/<sha256>        each file once, named by its content
//! <id>/<path>           the model directory: hard links to blobs, laid out
//!                       as in the source repository
//! downloads/            partial downloads, resumed by the next install
//! ```
//!
//! Models that share a file share its blob; a blob no installed model lists
//! is deleted.

use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Write as _};
use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::catalog::{self, File};
use crate::{Environment, Error, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    pub role: String,
    pub option: String,
    pub repo: String,
    pub revision: String,
    pub entry: String,
    pub files: Vec<File>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Installed {
    pub id: String,
    pub extension: String,
    pub extension_version: String,
    /// The repository a model source resolved it from (`<owner>/<name>`);
    /// empty for a model a manifest declares.
    pub source: String,
    pub components: Vec<Component>,
}

impl Installed {
    pub fn find(&self, role: &str) -> Option<&Component> {
        self.components
            .iter()
            .find(|component| component.role == role)
    }
}

/// `$GUFO_MODELS_DIR`, else `<user data>/gufo/models`.
pub fn store_directory(environment: &Environment) -> Result<PathBuf> {
    if let Some(directory) = environment.path("GUFO_MODELS_DIR") {
        return Ok(directory);
    }
    environment
        .user_data_directory()
        .map(|data| data.join("gufo").join("models"))
        .ok_or_else(|| Error::new("cannot determine the user data directory; set GUFO_MODELS_DIR"))
}

fn read_text(path: &Path) -> Result<String> {
    fs::read_to_string(path)
        .map_err(|error| Error::io(format!("cannot read {}", path.display()), &error))
}

/// The installed models; none when there is no `installed.json`.
pub fn read(store: &Path) -> Result<Vec<Installed>> {
    let path = store.join("installed.json");
    let exists = path
        .try_exists()
        .map_err(|error| Error::io(format!("cannot read {}", path.display()), &error))?;
    if !exists {
        return Ok(Vec::new());
    }
    let state: Value = serde_json::from_str(&read_text(&path)?)
        .map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
    if state.get("schema").and_then(Value::as_f64) != Some(1.0) {
        return Err(Error::new(format!(
            "{}: unsupported schema",
            path.display()
        )));
    }
    let Some(models) = state.get("models").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let text = catalog::text;
    let mut installed = Vec::with_capacity(models.len());
    for entry in models {
        let mut model = Installed {
            id: text(entry, "id"),
            extension: text(entry, "extension"),
            extension_version: text(entry, "extension_version"),
            source: text(entry, "source"),
            components: Vec::new(),
        };
        if !catalog::safe_relative_path(&model.id) {
            return Err(Error::new(format!("{}: invalid model id", path.display())));
        }
        for item in entry
            .get("components")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let mut component = Component {
                role: text(item, "role"),
                option: text(item, "option"),
                repo: text(item, "repo"),
                revision: text(item, "revision"),
                entry: text(item, "entry"),
                files: Vec::new(),
            };
            for file in item
                .get("files")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                component.files.push(File {
                    path: text(file, "path"),
                    size: file.get("size").and_then(catalog::size).unwrap_or(0),
                    sha256: text(file, "sha256"),
                });
            }
            // The paths become file names under the store: refuse a record
            // that would reach outside it.
            let unsafe_file = component.files.iter().any(|file| {
                !catalog::safe_relative_path(&file.path) || !catalog::is_sha256(&file.sha256)
            });
            if unsafe_file
                || (component.entry != "." && !catalog::safe_relative_path(&component.entry))
            {
                return Err(Error::new(format!(
                    "{}: invalid file of model {}",
                    path.display(),
                    model.id
                )));
            }
            model.components.push(component);
        }
        installed.push(model);
    }
    Ok(installed)
}

/// Replaces `installed.json` through a rename.
pub fn write(store: &Path, installed: &[Installed]) -> Result<()> {
    let models: Vec<Value> = installed
        .iter()
        .map(|model| {
            let mut entry = Map::new();
            entry.insert("id".into(), json!(model.id));
            entry.insert("extension".into(), json!(model.extension));
            entry.insert("extension_version".into(), json!(model.extension_version));
            if !model.source.is_empty() {
                entry.insert("source".into(), json!(model.source));
            }
            let components: Vec<Value> = model
                .components
                .iter()
                .map(|component| {
                    let files: Vec<Value> = component
                        .files
                        .iter()
                        .map(|file| json!({"path": file.path, "size": file.size, "sha256": file.sha256}))
                        .collect();
                    json!({
                        "role": component.role,
                        "option": component.option,
                        "repo": component.repo,
                        "revision": component.revision,
                        "entry": component.entry,
                        "files": files,
                    })
                })
                .collect();
            entry.insert("components".into(), Value::Array(components));
            Value::Object(entry)
        })
        .collect();
    let state = json!({"schema": 1, "models": models});
    fs::create_dir_all(store)
        .map_err(|error| Error::io(format!("cannot create {}", store.display()), &error))?;
    let temporary = store.join("installed.json.tmp");
    let written = fs::File::create(&temporary).and_then(|mut output| writeln!(output, "{state}"));
    if let Err(error) = written {
        return Err(Error::io(
            format!("cannot write {}", temporary.display()),
            &error,
        ));
    }
    rename(&temporary, &store.join("installed.json"))
}

pub fn blob_path(store: &Path, sha256: &str) -> PathBuf {
    store.join("blobs").join(sha256)
}

pub fn model_directory(store: &Path, id: &str) -> PathBuf {
    store.join(id)
}

/// The path a component's option takes.
pub fn entry_path(store: &Path, model: &Installed, component: &Component) -> PathBuf {
    let directory = model_directory(store, &model.id);
    if component.entry == "." {
        directory
    } else {
        directory.join(&component.entry)
    }
}

pub(crate) fn rename(from: &Path, to: &Path) -> Result<()> {
    fs::rename(from, to).map_err(|error| {
        Error::io(
            format!("cannot rename {} to {}", from.display(), to.display()),
            &error,
        )
    })
}

/// Removes a file or a directory tree; a missing one is no error
/// (`std::filesystem::remove_all`).
pub(crate) fn remove_all(path: &Path) -> io::Result<()> {
    let removed = match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(error) => Err(error),
    };
    match removed {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Creates `to`, which must not exist, sharing the data of `from` without a
/// copy: a reflink (FICLONE), on btrfs and XFS also across subvolumes of one
/// file system (`platform::CloneFile`). Leaves no `to` when it fails.
pub(crate) fn clone_file(from: &Path, to: &Path) -> io::Result<()> {
    let source = fs::File::open(from)?;
    let mode = source.metadata()?.mode() & 0o777;
    let target = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(to)?;
    if let Err(error) = rustix::fs::ioctl_ficlone(&target, &source) {
        drop(target);
        let _ = fs::remove_file(to);
        return Err(error.into());
    }
    Ok(())
}

/// Links `target` to `blob`; where the file system has no hard link between
/// them, a reflink shares the data, and only then is it copied.
fn link(blob: &Path, target: &Path) -> Result<()> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| Error::io(format!("cannot create {}", parent.display()), &error))?;
    }
    if fs::hard_link(blob, target).is_ok() {
        return Ok(());
    }
    let _ = fs::remove_file(target);
    if clone_file(blob, target).is_ok() {
        return Ok(());
    }
    fs::copy(blob, target).map(|_| ()).map_err(|error| {
        Error::io(
            format!("cannot copy {} to {}", blob.display(), target.display()),
            &error,
        )
    })
}

/// Lays out the model directory from blobs, replacing the previous one.
pub fn materialize(store: &Path, model: &Installed) -> Result<()> {
    let directory = model_directory(store, &model.id);
    let mut staging = directory.clone().into_os_string();
    staging.push(".staging");
    let staging = PathBuf::from(staging);
    remove_all(&staging)
        .map_err(|error| Error::io(format!("cannot remove {}", staging.display()), &error))?;
    for component in &model.components {
        for file in &component.files {
            let target = staging.join(&file.path);
            if !target.exists() {
                link(&blob_path(store, &file.sha256), &target)?;
            }
        }
    }
    // Running gufo processes keep the files they opened: replacing the
    // directory never truncates a blob.
    remove_all(&directory)
        .map_err(|error| Error::io(format!("cannot remove {}", directory.display()), &error))?;
    rename(&staging, &directory)
}

/// Deletes the blobs no installed model lists.
pub fn collect_garbage(store: &Path, installed: &[Installed]) {
    let referenced: BTreeSet<&str> = installed
        .iter()
        .flat_map(|model| &model.components)
        .flat_map(|component| &component.files)
        .map(|file| file.sha256.as_str())
        .collect();
    let Ok(entries) = fs::read_dir(store.join("blobs")) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_str().is_some_and(|name| referenced.contains(name)) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Takes the store's lock, which serializes the commands that change it,
/// until the returned file is dropped (`LockStore`).
pub fn lock(store: &Path) -> Result<fs::File> {
    fs::create_dir_all(store)
        .map_err(|error| Error::io(format!("cannot create {}", store.display()), &error))?;
    let path = store.join(".lock");
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(&path)
        .map_err(|error| Error::io(format!("cannot open lock file {}", path.display()), &error))?;
    file.lock()
        .map_err(|error| Error::io(format!("cannot lock {}", path.display()), &error))?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn installed(id: &str, files: &[(&str, &str)]) -> Installed {
        Installed {
            id: id.into(),
            extension: "fixture".into(),
            extension_version: "1.0.0".into(),
            source: String::new(),
            components: vec![Component {
                role: "weights".into(),
                option: "--model".into(),
                repo: "owner/repo".into(),
                revision: "0".repeat(40),
                entry: ".".into(),
                files: files
                    .iter()
                    .map(|(path, sha)| File {
                        path: (*path).into(),
                        size: 1,
                        sha256: sha.repeat(64),
                    })
                    .collect(),
            }],
        }
    }

    #[test]
    fn state_round_trips_and_garbage_goes() {
        let store = tempfile::tempdir().unwrap();
        let models = vec![
            installed("a", &[("x/one", "1"), ("two", "2")]),
            installed("b", &[("three", "3")]),
        ];
        write(store.path(), &models).unwrap();
        assert_eq!(read(store.path()).unwrap(), models);
        let text = fs::read_to_string(store.path().join("installed.json")).unwrap();
        assert!(text.starts_with(r#"{"schema":1,"models":[{"id":"a","extension":"fixture","extension_version":"1.0.0","components":[{"role":"weights""#));
        assert!(text.ends_with("}\n"));

        fs::create_dir_all(store.path().join("blobs")).unwrap();
        for sha in ["1", "2", "3", "4"] {
            fs::write(blob_path(store.path(), &sha.repeat(64)), sha).unwrap();
        }
        materialize(store.path(), &models[0]).unwrap();
        let one = model_directory(store.path(), "a").join("x/one");
        assert_eq!(fs::read_to_string(&one).unwrap(), "1");
        // A hard link to the blob.
        assert_eq!(
            fs::metadata(&one).unwrap().ino(),
            fs::metadata(blob_path(store.path(), &"1".repeat(64)))
                .unwrap()
                .ino()
        );
        collect_garbage(store.path(), &models);
        assert!(!blob_path(store.path(), &"4".repeat(64)).exists());
        assert!(blob_path(store.path(), &"3".repeat(64)).exists());
    }

    #[test]
    fn unsafe_records_are_refused() {
        let store = tempfile::tempdir().unwrap();
        write(store.path(), &[installed("a", &[("../escape", "1")])]).unwrap();
        assert!(
            read(store.path())
                .unwrap_err()
                .to_string()
                .contains("invalid file of model a")
        );
        fs::write(store.path().join("installed.json"), r#"{"schema":2}"#).unwrap();
        assert!(
            read(store.path())
                .unwrap_err()
                .to_string()
                .ends_with("unsupported schema")
        );
    }

    #[test]
    fn store_directory_follows_the_environment() {
        let mut environment = Environment::default();
        assert!(store_directory(&environment).is_err());
        environment.set("HOME", "/home/user");
        assert_eq!(
            store_directory(&environment).unwrap(),
            Path::new("/home/user/.local/share/gufo/models")
        );
        environment.set("XDG_DATA_HOME", "/data");
        assert_eq!(
            store_directory(&environment).unwrap(),
            Path::new("/data/gufo/models")
        );
        environment.set("GUFO_MODELS_DIR", "");
        assert_eq!(
            store_directory(&environment).unwrap(),
            Path::new("/data/gufo/models")
        );
        environment.set("GUFO_MODELS_DIR", "/models");
        assert_eq!(store_directory(&environment).unwrap(), Path::new("/models"));
    }
}
