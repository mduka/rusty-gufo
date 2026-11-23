//! `gufo model <COMMAND>` and `--model <ID>` (`src/cli/model/model.cpp`).

use std::cmp::max;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::catalog::{self, Catalog, Component, Install, Model};
use crate::download::{self, Client, Item, Options};
use crate::source;
use crate::store::{self, Installed};
use crate::{Console, Context, Error, Result};

const USAGE: &str = "Usage: gufo model <COMMAND> [OPTIONS]

Download and manage the model weights that extensions offer. Each
extension pins its files by revision, size and SHA-256.

Commands:
  list [--json]        List every model, the extension that offers it
                       and what is installed
  install <ID>         Download a model
  install <OWNER>/<NAME>
                       Download a model by its Hugging Face repository,
                         e.g. loom-fun/<NAME> for any Loom package
      --component ROLE   Install this optional component as well;
                         repeat for several. Without it, the default
                         components are installed
  update [ID...]       Move installed models to the files their
                       extension pins now
  remove <ID>          Remove a model and the files no other model uses
  verify [ID...]       Check installed files against their SHA-256

Options for install and update:
      --connections N  Parallel connections (default 16)

A model installed by repository goes by that repository everywhere.
Pass an installed model's ID or repository to --model to use it.
Models live in
$GUFO_MODELS_DIR, else $XDG_DATA_HOME/gufo/models. HF_TOKEN, or the
token `hf auth login` saved, is sent to Hugging Face for gated models
and higher rate limits; HF_ENDPOINT selects a mirror. Files already in
the Hugging Face cache are reused.
";

/// `%.1f GB` or `%.0f MB`.
fn bytes(bytes: u64) -> String {
    let value = bytes as f64;
    if value >= 1e9 {
        format!("{:.1} GB", value / 1e9)
    } else {
        format!("{:.0} MB", value / 1e6)
    }
}

fn size(components: &[&Component]) -> u64 {
    components
        .iter()
        .flat_map(|component| &component.files)
        .map(|file| file.size)
        .sum()
}

fn defaults(model: &Model) -> Vec<&Component> {
    model
        .components
        .iter()
        .filter(|component| component.install != Install::Optional)
        .collect()
}

/// Hugging Face repository names ignore case.
fn same_repository(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

/// What users type for an installed model: the repository it was resolved
/// from (`loom-fun/<name>`), else its ID.
fn name(model: &Installed) -> &str {
    if model.source.is_empty() {
        &model.id
    } else {
        &model.source
    }
}

/// The installed model `name` (an ID, or the repository it came from)
/// names.
fn find_installed<'a>(installed: &'a [Installed], name: &str) -> Option<&'a Installed> {
    installed.iter().find(|model| {
        model.id == name || (!model.source.is_empty() && same_repository(&model.source, name))
    })
}

/// The store IDs of `names`; fails for one that is not installed.
fn installed_ids(installed: &[Installed], names: &[String]) -> Result<Vec<String>> {
    names
        .iter()
        .map(|name| {
            find_installed(installed, name)
                .map(|model| model.id.clone())
                .ok_or_else(|| Error::new(format!("model {name} is not installed")))
        })
        .collect()
}

fn component_roles(model: &Model) -> String {
    model
        .components
        .iter()
        .map(|component| format!("{} ({})", component.role, component.install.name()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn require<'a>(models: &'a Catalog, id: &str) -> Result<&'a Model> {
    if let Some(model) = models.find(id) {
        return Ok(model);
    }
    let mut message = format!("no extension offers a model '{id}'; see gufo model list");
    for problem in &models.problems {
        message += &format!("\n  {problem}");
    }
    Err(Error::new(message))
}

/// True when the installed files are exactly the ones the manifest pins.
fn current(installed: &Installed, model: &Model) -> bool {
    for component in &installed.components {
        let Some(pinned) = model.find(&component.role) else {
            return false;
        };
        if pinned.entry != component.entry
            || pinned.option != component.option
            || pinned.files.len() != component.files.len()
            || pinned
                .files
                .iter()
                .zip(&component.files)
                .any(|(pinned, file)| pinned.path != file.path || pinned.sha256 != file.sha256)
        {
            return false;
        }
    }
    model.primary().is_some_and(|primary| {
        installed
            .components
            .iter()
            .any(|component| component.role == primary.role)
    })
}

/// Downloads `components` of `model` and records them; the store is locked.
fn apply(
    directory: &Path,
    model: &Model,
    components: &[&Component],
    installed: &mut Vec<Installed>,
    client: &Client,
    source: &str,
    console: &mut Console,
) -> Result<()> {
    let mut items: Vec<Item> = Vec::new();
    for component in components {
        for file in &component.files {
            if !items.iter().any(|item| item.sha256 == file.sha256) {
                items.push(Item {
                    repo: component.repo.clone(),
                    revision: component.revision.clone(),
                    path: file.path.clone(),
                    size: file.size,
                    sha256: file.sha256.clone(),
                });
            }
        }
    }
    download::fetch(&items, directory, client, console)?;
    let record = Installed {
        id: model.id.clone(),
        extension: model.extension.clone(),
        extension_version: model.extension_version.clone(),
        source: source.to_owned(),
        components: components
            .iter()
            .map(|component| store::Component {
                role: component.role.clone(),
                option: component.option.clone(),
                repo: component.repo.clone(),
                revision: component.revision.clone(),
                entry: component.entry.clone(),
                files: component.files.clone(),
            })
            .collect(),
    };
    store::materialize(directory, &record)?;
    installed.retain(|other| other.id != model.id);
    installed.push(record);
    installed.sort_by(|a, b| a.id.cmp(&b.id));
    store::write(directory, installed)?;
    store::collect_garbage(directory, installed);
    Ok(())
}

fn print_usage(directory: &Path, model: &Installed, console: &mut Console) {
    console.out(&format!("Use it with --model {}\n", name(model)));
    // A resolved model's runner finds its other files in the model
    // directory.
    if !model.source.is_empty() {
        return;
    }
    for component in &model.components {
        if component.option != "--model" {
            console.out(&format!(
                "  {} {}\n",
                component.option,
                store::entry_path(directory, model, component).display()
            ));
        }
    }
}

/// The components of a resolved model, in order.
fn every_component(model: &Model) -> Vec<&Component> {
    model.components.iter().collect()
}

/// Installs the model a source resolves `reference` to.
fn install_resolved(
    context: &Context,
    reference: &str,
    roles: &[String],
    options: &Options,
    console: &mut Console,
) -> Result<i32> {
    if !roles.is_empty() {
        return Err(Error::new(
            "--component applies to declared models; a resolved model installs every component",
        ));
    }
    let directory = store::store_directory(&context.environment)?;
    let _lock = store::lock(&directory)?;
    let mut installed = store::read(&directory)?;
    console.out(&format!("Resolving {reference}\n"));
    let client = Client::new(&context.environment, *options);
    let model = source::resolve(reference, &directory, &context.builtins, &client)?;
    if find_installed(&installed, &model.id)
        .is_some_and(|existing| !same_repository(&existing.source, reference))
    {
        return Err(Error::new(format!(
            "model {} is already installed from another source; remove it first",
            model.id
        )));
    }
    let selected = every_component(&model);
    let license = if model.license.is_empty() {
        String::new()
    } else {
        format!(", license {}", model.license)
    };
    let parts: Vec<String> = selected
        .iter()
        .map(|component| {
            format!(
                "{} {}@{}",
                component.role,
                component.repo,
                component.revision.get(..8).unwrap_or(&component.revision)
            )
        })
        .collect();
    console.out(&format!(
        "Installing {reference} ({} {}{license}): {} ({})\n",
        model.extension,
        model.extension_version,
        parts.join(", "),
        bytes(size(&selected))
    ));
    apply(
        &directory,
        &model,
        &selected,
        &mut installed,
        &client,
        reference,
        console,
    )?;
    console.out(&format!(
        "Installed {reference} in {}\n",
        store::model_directory(&directory, &model.id).display()
    ));
    if let Some(record) = find_installed(&installed, &model.id) {
        print_usage(&directory, record, console);
    }
    Ok(0)
}

fn install(
    context: &Context,
    id: &str,
    roles: &[String],
    options: &Options,
    console: &mut Console,
) -> Result<i32> {
    let models = catalog::load(context.builtins.catalogs());
    if models.find(id).is_none() && context.builtins.has_source(id) {
        return install_resolved(context, id, roles, options, console);
    }
    let model = require(&models, id)?;
    let directory = store::store_directory(&context.environment)?;
    let _lock = store::lock(&directory)?;
    let mut installed = store::read(&directory)?;
    let existing = find_installed(&installed, id);
    let selected: Vec<&Component> = model
        .components
        .iter()
        .filter(|component| {
            let asked = roles.contains(&component.role);
            let kept = existing.is_some_and(|existing| existing.find(&component.role).is_some());
            component.install == Install::Required
                || asked
                || kept
                || (roles.is_empty() && component.install == Install::Default)
        })
        .collect();
    for role in roles {
        if model.find(role).is_none() {
            return Err(Error::new(format!(
                "{id} has no component {role}; it has {}",
                component_roles(model)
            )));
        }
    }
    let license = if model.license.is_empty() {
        String::new()
    } else {
        format!(", license {}", model.license)
    };
    let names: Vec<&str> = selected
        .iter()
        .map(|component| component.role.as_str())
        .collect();
    console.out(&format!(
        "Installing {} from {} {}{license}: {} ({})\n",
        model.id,
        model.extension,
        model.extension_version,
        names.join(", "),
        bytes(size(&selected))
    ));
    let client = Client::new(&context.environment, *options);
    apply(
        &directory,
        model,
        &selected,
        &mut installed,
        &client,
        "",
        console,
    )?;
    console.out(&format!(
        "Installed {} in {}\n",
        model.id,
        store::model_directory(&directory, &model.id).display()
    ));
    if let Some(record) = find_installed(&installed, id) {
        print_usage(&directory, record, console);
    }
    Ok(0)
}

fn update(
    context: &Context,
    names: &[String],
    options: &Options,
    console: &mut Console,
) -> Result<i32> {
    let models = catalog::load(context.builtins.catalogs());
    let directory = store::store_directory(&context.environment)?;
    let _lock = store::lock(&directory)?;
    let mut installed = store::read(&directory)?;
    let ids = installed_ids(&installed, names)?;
    let client = Client::new(&context.environment, *options);
    let mut status = 0;
    let snapshot = installed.clone();
    for current_model in &snapshot {
        if !ids.is_empty() && !ids.contains(&current_model.id) {
            continue;
        }
        if !current_model.source.is_empty() {
            // Like a declared model no manifest offers any more, a repository
            // that cannot be resolved keeps its files while the others
            // update.
            let resolved = match source::resolve(
                &current_model.source,
                &directory,
                &context.builtins,
                &client,
            ) {
                Ok(resolved) => resolved,
                Err(error) => {
                    console.err(&format!(
                        "{}: {error}; keeping the installed files\n",
                        current_model.source
                    ));
                    status = 1;
                    continue;
                }
            };
            if current(current_model, &resolved) {
                console.out(&format!("{} is up to date\n", current_model.source));
                continue;
            }
            // The repository's card may now name another ID; it must not take
            // over a model installed from elsewhere.
            if resolved.id != current_model.id && find_installed(&installed, &resolved.id).is_some()
            {
                console.err(&format!(
                    "{} now resolves to {}, which is already installed; keeping the installed files\n",
                    current_model.source, resolved.id
                ));
                status = 1;
                continue;
            }
            console.out(&format!("Updating {}\n", current_model.source));
            apply(
                &directory,
                &resolved,
                &every_component(&resolved),
                &mut installed,
                &client,
                &current_model.source,
                console,
            )?;
            if resolved.id != current_model.id {
                // Apply recorded the new ID; the old record would shadow it.
                installed.retain(|model| model.id != current_model.id);
                store::write(&directory, &installed)?;
                let old = store::model_directory(&directory, &current_model.id);
                store::remove_all(&old).map_err(|error| {
                    Error::io(format!("cannot remove {}", old.display()), &error)
                })?;
                store::collect_garbage(&directory, &installed);
            }
            console.out(&format!("Updated {}\n", current_model.source));
            continue;
        }
        let Some(model) = models.find(&current_model.id) else {
            console.err(&format!(
                "{}: no loaded extension offers it any more ({} {}); keeping the installed files\n",
                current_model.id, current_model.extension, current_model.extension_version
            ));
            status = 1;
            continue;
        };
        if current(current_model, model) {
            console.out(&format!("{} is up to date\n", current_model.id));
            continue;
        }
        let selected: Vec<&Component> = model
            .components
            .iter()
            .filter(|component| {
                component.install == Install::Required
                    || current_model.find(&component.role).is_some()
            })
            .collect();
        console.out(&format!(
            "Updating {} to {} {}\n",
            current_model.id, model.extension, model.extension_version
        ));
        apply(
            &directory,
            model,
            &selected,
            &mut installed,
            &client,
            "",
            console,
        )?;
        console.out(&format!("Updated {}\n", current_model.id));
    }
    Ok(status)
}

fn remove(context: &Context, name: &str, console: &mut Console) -> Result<i32> {
    let directory = store::store_directory(&context.environment)?;
    let _lock = store::lock(&directory)?;
    let mut installed = store::read(&directory)?;
    let id =
        find_installed(&installed, name).map_or_else(|| name.to_owned(), |model| model.id.clone());
    // Partial downloads of this model go too.
    let mut partials = 0;
    let models = catalog::load(context.builtins.catalogs());
    if let Some(model) = models.find(&id) {
        for file in model
            .components
            .iter()
            .flat_map(|component| &component.files)
        {
            for suffix in [".part", ".progress"] {
                let partial = directory
                    .join("downloads")
                    .join(format!("{}{suffix}", file.sha256));
                if std::fs::remove_file(partial).is_ok() {
                    partials += 1;
                }
            }
        }
    }
    let before = installed.len();
    installed.retain(|model| model.id != id);
    if installed.len() == before {
        if partials == 0 {
            return Err(Error::new(format!("model {id} is not installed")));
        }
        console.out(&format!("Removed the partial download of {id}\n"));
        return Ok(0);
    }
    store::write(&directory, &installed)?;
    let model_directory = store::model_directory(&directory, &id);
    store::remove_all(&model_directory).map_err(|error| {
        Error::io(
            format!("cannot remove {}", model_directory.display()),
            &error,
        )
    })?;
    store::collect_garbage(&directory, &installed);
    console.out(&format!(
        "Removed {name}. Running gufo processes keep its files until they exit.\n"
    ));
    Ok(0)
}

fn verify(context: &Context, names: &[String], console: &mut Console) -> Result<i32> {
    let directory = store::store_directory(&context.environment)?;
    let installed = store::read(&directory)?;
    let ids = installed_ids(&installed, names)?;
    let mut status = 0;
    for model in &installed {
        if !ids.is_empty() && !ids.contains(&model.id) {
            continue;
        }
        let mut bad = 0;
        for file in model
            .components
            .iter()
            .flat_map(|component| &component.files)
        {
            let path = store::model_directory(&directory, &model.id).join(&file.path);
            let problem = match std::fs::metadata(&path) {
                Ok(metadata) if !metadata.is_file() => "missing",
                Err(_) => "missing",
                Ok(metadata) if metadata.len() != file.size => "wrong size",
                Ok(_) => match download::sha256_file(&path, None) {
                    Ok(digest) if digest == file.sha256 => "",
                    Ok(_) => "SHA-256 mismatch",
                    Err(error) => {
                        return Err(Error::io(format!("cannot read {}", path.display()), &error));
                    }
                },
            };
            if !problem.is_empty() {
                console.out(&format!("{}: {}: {problem}\n", name(model), file.path));
                // Install trusts the blobs it finds: drop the damaged one.
                let _ = std::fs::remove_file(store::blob_path(&directory, &file.sha256));
                bad += 1;
            }
        }
        if bad == 0 {
            console.out(&format!("{}: ok\n", name(model)));
        } else {
            status = 1;
        }
    }
    if status != 0 {
        console.out("Run gufo model install <ID> again to repair a model.\n");
    }
    Ok(status)
}

struct Row<'a> {
    id: String,
    extension: String,
    description: String,
    size: u64,
    status: String,
    model: Option<&'a Model>,
    installed: Option<&'a Installed>,
}

fn list(context: &Context, json_mode: bool, console: &mut Console) -> Result<i32> {
    let models = catalog::load(context.builtins.catalogs());
    let directory = store::store_directory(&context.environment)?;
    let installed = store::read(&directory)?;
    let mut rows: Vec<Row> = Vec::new();
    for model in &models.models {
        let mut row = Row {
            id: model.id.clone(),
            extension: model.extension.clone(),
            description: model.description.clone(),
            size: size(&defaults(model)),
            status: "available".into(),
            model: Some(model),
            installed: None,
        };
        if let Some(found) = installed.iter().find(|installed| installed.id == model.id) {
            row.installed = Some(found);
            row.status = if model.components.is_empty() || current(found, model) {
                "installed".into()
            } else {
                "update available".into()
            };
        }
        rows.push(row);
    }
    for model in &installed {
        if models.find(&model.id).is_some() {
            continue;
        }
        let (id, status) = if model.source.is_empty() {
            (model.id.clone(), "installed, no loaded extension offers it")
        } else {
            (model.source.clone(), "installed")
        };
        rows.push(Row {
            id,
            extension: model.extension.clone(),
            description: String::new(),
            size: 0,
            status: status.into(),
            model: None,
            installed: Some(model),
        });
    }
    rows.sort_by(|a, b| a.id.cmp(&b.id));

    if json_mode {
        let entries: Vec<Value> = rows
            .iter()
            .map(|row| {
                let mut entry = Map::new();
                entry.insert("id".into(), json!(row.id));
                entry.insert("extension".into(), json!(row.extension));
                entry.insert("description".into(), json!(row.description));
                entry.insert("status".into(), json!(row.status));
                entry.insert(
                    "downloadable".into(),
                    json!(row.model.is_some_and(|model| !model.components.is_empty())),
                );
                entry.insert(
                    "extensionStatus".into(),
                    json!(row.model.map_or("not installed", |model| model.extension_status.as_str())),
                );
                if let Some(model) = row.model {
                    entry.insert("extensionVersion".into(), json!(model.extension_version));
                    entry.insert("provider".into(), json!(model.provider));
                    entry.insert("license".into(), json!(model.license));
                    entry.insert("defaultBytes".into(), json!(row.size));
                    let components: Vec<Value> = model
                        .components
                        .iter()
                        .map(|component| {
                            json!({
                                "role": component.role,
                                "option": component.option,
                                "install": component.install.name(),
                                "source": format!("{}@{}", component.repo, component.revision),
                                "bytes": size(&[component]),
                                "installed": row.installed.is_some_and(|installed| installed.find(&component.role).is_some()),
                            })
                        })
                        .collect();
                    entry.insert("components".into(), Value::Array(components));
                }
                if let Some(installed) = row.installed {
                    for component in &installed.components {
                        if component.option == "--model" {
                            entry.insert(
                                "path".into(),
                                json!(store::entry_path(&directory, installed, component).to_string_lossy()),
                            );
                        }
                    }
                }
                Value::Object(entry)
            })
            .collect();
        let sources: Vec<Value> = context
            .builtins
            .sources()
            .iter()
            .map(|source| json!({"owner": source.owner, "extension": source.extension}))
            .collect();
        let report = json!({
            "store": directory.to_string_lossy(),
            "problems": models.problems,
            "models": entries,
            "sources": sources,
        });
        console.out(&format!("{report}\n"));
        return Ok(0);
    }
    for problem in &models.problems {
        console.err(&format!("Warning: {problem}\n"));
    }
    console.out(&format!("Models (installed in {}):\n", directory.display()));
    for row in &mut rows {
        if let (Some(installed), Some(_)) = (row.installed, row.model) {
            let roles: Vec<&str> = installed
                .components
                .iter()
                .map(|component| component.role.as_str())
                .collect();
            row.status += &format!(" ({})", roles.join(", "));
        }
    }
    let (mut id_width, mut extension_width, mut status_width) = (2, 9, 6);
    for row in &rows {
        id_width = max(id_width, row.id.len());
        extension_width = max(extension_width, row.extension.len());
        status_width = max(status_width, row.status.len());
    }
    let pad = |text: &str, width: usize| {
        format!("{text}{}", " ".repeat(width.saturating_sub(text.len()) + 2))
    };
    let mut table = format!(
        "  {}{}{}{}DESCRIPTION\n",
        pad("ID", id_width),
        pad("EXTENSION", extension_width),
        pad("SIZE", 8),
        pad("STATUS", status_width)
    );
    for row in &rows {
        let size = if row.size > 0 {
            bytes(row.size)
        } else {
            String::new()
        };
        table += &format!(
            "  {}{}{}{}{}\n",
            pad(&row.id, id_width),
            pad(&row.extension, extension_width),
            pad(&size, 8),
            pad(&row.status, status_width),
            row.description
        );
    }
    console.out(&table);
    for source in context.builtins.sources() {
        console.out(&format!(
            "\nAny {} model installs by its repository: gufo model install {}/<NAME>\n(https://huggingface.co/{})\n",
            source.extension, source.owner, source.owner
        ));
    }
    Ok(0)
}

fn parse_connections(text: &str) -> Result<usize> {
    let invalid = || Error::new("--connections takes a number from 1 to 64");
    let mut value: usize = 0;
    for byte in text.bytes() {
        if !byte.is_ascii_digit() || value > 1000 {
            return Err(invalid());
        }
        value = value * 10 + usize::from(byte - b'0');
    }
    if (1..=64).contains(&value) {
        Ok(value)
    } else {
        Err(invalid())
    }
}

fn dispatch(
    context: &Context,
    command: &str,
    rest: &[String],
    console: &mut Console,
) -> Result<i32> {
    let mut options = context.download;
    let mut positional: Vec<String> = Vec::new();
    let mut roles: Vec<String> = Vec::new();
    let mut json_mode = false;
    let mut index = 0;
    while index < rest.len() {
        let arg = rest[index].as_str();
        let has_value = index + 1 < rest.len();
        if arg == "--json" && command == "list" {
            json_mode = true;
        } else if arg == "--component" && command == "install" && has_value {
            index += 1;
            roles.push(rest[index].clone());
        } else if arg == "--connections" && matches!(command, "install" | "update") && has_value {
            index += 1;
            options.connections = parse_connections(&rest[index])?;
        } else if arg.starts_with('-') {
            return Err(Error::new(format!(
                "unexpected argument {arg}; see gufo model --help"
            )));
        } else {
            positional.push(arg.to_owned());
        }
        index += 1;
    }
    match command {
        "list" => {
            if !positional.is_empty() {
                return Err(Error::new("usage: gufo model list [--json]"));
            }
            list(context, json_mode, console)
        }
        "install" => {
            let [id] = positional.as_slice() else {
                return Err(Error::new("usage: gufo model install <ID>"));
            };
            install(context, id, &roles, &options, console)
        }
        "update" => update(context, &positional, &options, console),
        "remove" => {
            let [name] = positional.as_slice() else {
                return Err(Error::new("usage: gufo model remove <ID>"));
            };
            remove(context, name, console)
        }
        "verify" => verify(context, &positional, console),
        _ => Err(Error::new(format!("unknown model command {command}"))),
    }
}

/// Runs `gufo model <args>` and returns its exit status (`RunModel`): 2 and
/// the usage without a command, 1 after an error.
pub fn run(context: &Context, args: &[String], console: &mut Console) -> i32 {
    let Some(command) = args
        .first()
        .filter(|arg| !matches!(arg.as_str(), "--help" | "-h"))
    else {
        console.out(USAGE);
        return if args.is_empty() { 2 } else { 0 };
    };
    match dispatch(context, command, &args[1..], console) {
        Ok(status) => status,
        Err(error) => {
            console.err(&format!("Error: {error}\n"));
            1
        }
    }
}

/// Replaces the value of `--model`/`-m` with an installed model's path when
/// it names an installed model rather than an existing file
/// (`ResolveModelArguments`). `args` follow the program name; `model` and
/// `help` keep theirs. Fails when the value names a known model that is not
/// installed.
pub fn resolve_model_arguments(context: &Context, args: &[String]) -> Result<Vec<String>> {
    let mut resolved = args.to_vec();
    if resolved.len() < 2 || matches!(resolved[0].as_str(), "model" | "help") {
        return Ok(resolved);
    }
    let mut store: Option<(Option<PathBuf>, Vec<Installed>)> = None;
    let mut index = 1;
    while index < resolved.len() {
        let (at, prefix) =
            if matches!(resolved[index].as_str(), "--model" | "-m") && index + 1 < resolved.len() {
                index += 1;
                (index, "")
            } else if resolved[index].starts_with("--model=") {
                (index, "--model=")
            } else {
                index += 1;
                continue;
            };
        index += 1;
        let id = resolved[at][prefix.len()..].to_owned();
        if Path::new(&id).exists() {
            continue;
        }
        let reference = id.contains('/') && context.builtins.has_source(&id);
        if !reference && !catalog::is_model_id(&id) {
            continue;
        }
        let (directory, installed) =
            store.get_or_insert_with(|| match store::store_directory(&context.environment) {
                Ok(directory) => match store::read(&directory) {
                    Ok(installed) => (Some(directory), installed),
                    Err(_) => (None, Vec::new()),
                },
                Err(_) => (None, Vec::new()),
            });
        if let (Some(found), Some(directory)) = (find_installed(installed, &id), directory.as_ref())
        {
            for component in &found.components {
                if component.option == "--model" {
                    resolved[at] = format!(
                        "{prefix}{}",
                        store::entry_path(directory, found, component).display()
                    );
                }
            }
            continue;
        }
        if reference
            || catalog::load(context.builtins.catalogs())
                .find(&id)
                .is_some()
        {
            return Err(Error::new(format!(
                "model {id} is not installed; run gufo model install {id}"
            )));
        }
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connections() {
        assert_eq!(parse_connections("1").unwrap(), 1);
        assert_eq!(parse_connections("64").unwrap(), 64);
        for text in ["0", "65", "", "-1", "4x", "99999999999999999999999"] {
            assert_eq!(
                parse_connections(text).unwrap_err().to_string(),
                "--connections takes a number from 1 to 64"
            );
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(bytes(931_146_432), "931 MB");
        assert_eq!(bytes(19_733_560_512), "19.7 GB");
    }
}
