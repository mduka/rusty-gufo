//! The file operations of the model store that the host provides: the lock
//! the commands that change the store hold (`LockStore`), reflinks
//! (`platform::CloneFile`), and the blob and rename helpers of the downloads.
//! The store itself (installed.json, model directories, garbage collection)
//! is gufo-extension-manager's.

use std::fs;
use std::io;
use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};

use crate::{Error, Result};

pub(crate) fn blob_path(store: &Path, sha256: &str) -> PathBuf {
    store.join("blobs").join(sha256)
}

pub(crate) fn rename(from: &Path, to: &Path) -> Result<()> {
    fs::rename(from, to).map_err(|error| {
        Error::io(format!("cannot rename {} to {}", from.display(), to.display()), &error)
    })
}

/// Creates `to`, which must not exist, sharing the data of `from` without a
/// copy: a reflink (FICLONE), on btrfs and XFS also across subvolumes of one
/// file system (`platform::CloneFile`). Leaves no `to` when it fails.
pub(crate) fn clone_file(from: &Path, to: &Path) -> io::Result<()> {
    let source = fs::File::open(from)?;
    let mode = source.metadata()?.mode() & 0o777;
    let target = fs::OpenOptions::new().write(true).create_new(true).mode(mode).open(to)?;
    if let Err(error) = rustix::fs::ioctl_ficlone(&target, &source) {
        drop(target);
        let _ = fs::remove_file(to);
        return Err(error.into());
    }
    Ok(())
}

/// Creates `store` and takes its lock, which serializes the commands that
/// change it, until the returned file is dropped (`LockStore`).
pub(crate) fn lock(store: &Path) -> Result<fs::File> {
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
    file.lock().map_err(|error| Error::io(format!("cannot lock {}", path.display()), &error))?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clones_or_leaves_nothing() {
        let directory = tempfile::tempdir().unwrap();
        let (from, to) = (directory.path().join("from"), directory.path().join("to"));
        fs::write(&from, b"blob").unwrap();
        // Only some file systems reflink.
        match clone_file(&from, &to) {
            Ok(()) => {
                assert_eq!(fs::read(&to).unwrap(), b"blob");
                assert!(clone_file(&from, &to).is_err(), "the target must be new");
            }
            Err(_) => assert!(!to.exists(), "a failed clone leaves no file"),
        }
        assert!(
            clone_file(&directory.path().join("missing"), &directory.path().join("x")).is_err()
        );
    }

    #[test]
    fn the_lock_creates_the_store() {
        let directory = tempfile::tempdir().unwrap();
        let store = directory.path().join("a/b");
        let held = lock(&store).unwrap();
        assert!(store.join(".lock").is_file());
        drop(held);
        let file = directory.path().join("file");
        fs::write(&file, b"x").unwrap();
        assert!(lock(&file.join("store")).unwrap_err().message().starts_with("cannot create "));
    }
}
