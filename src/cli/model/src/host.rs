//! What `gufo model` asks of its host (`src/cli/extension/host.cpp`): the
//! console, the store lock, SHA-256, the Hugging Face API and file reads, the
//! downloads ([`crate::download`]), reflinks and the model sources. The
//! callbacks only `gufo extension` uses answer `Error::Internal`: rusty-gufo
//! has no extension commands.

use std::fs::File;
use std::path::Path;

use gufo_extension_manager::error::{Error as HostError, Result as HostResult};
use gufo_extension_manager::host::{Host, Item, Stream};
use sha2::{Digest as _, Sha256};

use crate::download::{self, Client};
use crate::{Console, Context, Error, source, store};

/// A host error carrying `error`'s message, as a C++ `std::exception`.
fn message(error: Error) -> HostError {
    HostError::Message(error.message().as_bytes().to_vec())
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

pub(crate) struct ModelHost<'a, 'c> {
    context: &'a Context,
    console: &'a mut Console<'c>,
    /// The store locks, held until the host is dropped.
    locks: Vec<File>,
    hashers: Vec<Option<Sha256>>,
}

impl<'a, 'c> ModelHost<'a, 'c> {
    pub(crate) fn new(context: &'a Context, console: &'a mut Console<'c>) -> Self {
        Self { context, console, locks: Vec::new(), hashers: Vec::new() }
    }

    /// A client with the environment's endpoint and token.
    fn client(&self, connections: usize) -> Client {
        let options = download::Options { connections, ..self.context.download };
        Client::new(&self.context.environment, options)
    }

    fn hasher(&mut self, hasher: u64) -> HostResult<&mut Sha256> {
        let slot = usize::try_from(hasher).ok().and_then(|index| self.hashers.get_mut(index));
        slot.and_then(Option::as_mut).ok_or(HostError::Internal)
    }
}

impl Host for ModelHost<'_, '_> {
    fn write(&mut self, stream: Stream, text: &[u8]) -> HostResult<()> {
        match stream {
            Stream::Out => self.console.out_bytes(text),
            Stream::Err => self.console.err_bytes(text),
        }
        Ok(())
    }

    fn ask(&mut self, _prompt: &[u8]) -> HostResult<Option<Vec<u8>>> {
        Err(HostError::Internal)
    }

    fn set_env_default(&mut self, _name: &[u8], _value: &[u8]) -> HostResult<()> {
        Err(HostError::Internal)
    }

    fn canonical(&mut self, _path: &Path) -> HostResult<Vec<u8>> {
        Err(HostError::Internal)
    }

    fn copy_source(&mut self, _from: &Path, _to: &Path) -> HostResult<()> {
        Err(HostError::Internal)
    }

    fn lock_store(&mut self, directory: &Path) -> HostResult<()> {
        self.locks.push(store::lock(directory).map_err(message)?);
        Ok(())
    }

    fn find_executable(&mut self, _name: &[u8]) -> HostResult<Vec<u8>> {
        Err(HostError::Internal)
    }

    fn run(&mut self, _program: &[u8], _arguments: &[&[u8]]) -> HostResult<Option<Vec<u8>>> {
        Err(HostError::Internal)
    }

    fn http_get(&mut self, _url: &[u8]) -> HostResult<Vec<u8>> {
        Err(HostError::Internal)
    }

    fn sha256_begin(&mut self) -> HostResult<u64> {
        self.hashers.push(Some(Sha256::new()));
        u64::try_from(self.hashers.len() - 1).map_err(|_| HostError::Internal)
    }

    fn sha256_update(&mut self, hasher: u64, data: &[u8]) -> HostResult<()> {
        self.hasher(hasher)?.update(data);
        Ok(())
    }

    fn sha256_finish(&mut self, hasher: u64) -> HostResult<Vec<u8>> {
        let digest = self.hasher(hasher)?.clone().finalize();
        let slot = usize::try_from(hasher).map_err(|_| HostError::Internal)?;
        self.hashers[slot] = None;
        Ok(download::hex(&digest).into_bytes())
    }

    fn module_build_id(&mut self, _manifest: &[u8]) -> HostResult<Vec<u8>> {
        Err(HostError::Internal)
    }

    fn builtin_extensions(&mut self) -> HostResult<Vec<(String, String)>> {
        Err(HostError::Internal)
    }

    fn check_conflicts_builtin(&mut self, _manifest: &[u8], _ignore: &[u8]) -> HostResult<()> {
        Err(HostError::Internal)
    }

    fn check_conflicts_installed(&mut self, _manifest: &[u8], _other: &[u8]) -> HostResult<()> {
        Err(HostError::Internal)
    }

    fn check_dependencies(
        &mut self,
        _manifest: &[u8],
        _available: &[String],
        _unavailable: &[u8],
    ) -> HostResult<()> {
        Err(HostError::Internal)
    }

    fn verify_module(&mut self, _path: &Path) -> HostResult<()> {
        Err(HostError::Internal)
    }

    fn hub_api(&mut self, path: &[u8], limit: u64) -> HostResult<Vec<u8>> {
        let client = self.client(self.context.download.connections);
        let url = format!("{}/api/{}", client.endpoint(), text(path));
        client.get(&url, limit).map_err(message)
    }

    fn hub_file(
        &mut self,
        repo: &str,
        revision: &str,
        path: &str,
        limit: u64,
    ) -> HostResult<Vec<u8>> {
        let client = self.client(self.context.download.connections);
        let url = source::file_url(client.endpoint(), repo, revision, path);
        client.get(&url, limit).map_err(message)
    }

    fn fetch_models(&mut self, items: &[Item], store: &Path, connections: u32) -> HostResult<()> {
        self.console.flush();
        let items: Vec<download::Item> = items
            .iter()
            .map(|item| download::Item {
                repo: item.repo.clone(),
                revision: item.revision.clone(),
                path: item.path.clone(),
                size: item.size,
                sha256: item.sha256.clone(),
            })
            .collect();
        let connections = usize::try_from(connections).map_err(|_| HostError::Internal)?;
        let client = self.client(connections);
        download::fetch(&items, store, &client, self.console).map_err(message)
    }

    fn clone_file(&mut self, from: &Path, to: &Path) -> HostResult<bool> {
        Ok(store::clone_file(from, to).is_ok())
    }

    fn model_sources(&mut self) -> HostResult<Vec<(String, String)>> {
        let sources = self.context.builtins.sources.iter();
        Ok(sources.map(|source| (source.owner.clone(), source.extension.clone())).collect())
    }

    fn resolve_model_source(&mut self, reference: &[u8]) -> HostResult<Vec<u8>> {
        self.console.flush();
        let name = text(reference);
        let owner = name.split('/').next().unwrap_or_default();
        let sources = &self.context.builtins.sources;
        let Some(source) = sources.iter().find(|source| source.owner == owner) else {
            return Err(message(Error::new(format!("no extension resolves {name}"))));
        };
        let client = self.client(self.context.download.connections);
        source::resolve(source, &name, &client).map_err(message)
    }
}
