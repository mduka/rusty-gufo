//! Serving a Loom package as it is published (`loom_package.hpp`): the
//! card's preset for this GPU, and parameter files found by their origin
//! when they are not at their card path (the layout `gufo model install`
//! writes: the loom-fun repository with each origin's files at their
//! repository paths beside it).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};

use gufo_core::json::{self, Value};

use crate::Error;

type Result<T> = std::result::Result<T, Error>;

pub(crate) fn read_text(path: &Path) -> Result<String> {
    fs::read_to_string(path)
        .map_err(|_| Error::runtime(format!("loom: cannot read {}", path.display())))
}

fn parse(text: &str) -> Result<Value> {
    json::parse_str(text).map_err(|error| Error::runtime(error.message().to_owned()))
}

/// The GPU Loom opens by default, as its driver reports it
/// (`loom_text_embed_query_gpu`): its target (`gfx1151`; empty when unknown)
/// and device-local memory (zero when unknown).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gpu {
    pub target: String,
    pub memory_bytes: u64,
}

/// What [`choose_preset`] said about its choice: a note for the log and a
/// warning said once at load.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PresetChoice {
    pub preset: String,
    pub note: String,
    pub warning: String,
}

/// The preset to serve (`ChoosePreset`): the card's only one, or the one
/// loom-fun cards publish for this GPU: `chat` for Strix Halo (gfx1151),
/// `chat-gfx1150` or `chat-gfx1152` (else `chat`) for those APUs,
/// `chat-r9700` for a gfx1201 with 24 GB or more (else `chat-16gb`). Any
/// other GPU, or a card without the GPU's preset, serves gfx1151's `chat`,
/// with a warning. A card without `chat` names its presets for its service
/// instead (`vision-mtp`, `vision-mtp-32k`, ...): it serves the first one
/// the card lists that is not a `chat-` preset for another GPU, warned; the
/// rows and context are set here, so those presets differ only in limits
/// that are overridden. Empty lets Loom decide (one preset).
pub fn choose_preset(card: &Value, gpu: &Gpu) -> Result<PresetChoice> {
    let Some(presets) = card.find("presets").filter(|p| p.is_object() && p.len() >= 2) else {
        return Ok(PresetChoice::default());
    };
    let has = |name: &str| presets.find(name).is_some();
    let names =
        presets.members().iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", ");
    let gpu_name = if gpu.target.is_empty() { "unknown GPU" } else { gpu.target.as_str() };
    let wanted: Vec<String> = match gpu.target.as_str() {
        "gfx1151" => vec!["chat".into()],
        "gfx1150" | "gfx1152" => vec![format!("chat-{}", gpu.target), "chat".into()],
        "gfx1201" if gpu.memory_bytes >= 24 << 30 => {
            vec!["chat-r9700".into(), "chat-16gb".into()]
        }
        "gfx1201" => vec!["chat-16gb".into()],
        _ => Vec::new(),
    };
    for name in wanted {
        if has(&name) {
            return Ok(PresetChoice {
                note: format!("preset {name} for {gpu_name}"),
                preset: name,
                warning: String::new(),
            });
        }
    }
    if !has("chat") {
        if let Some((name, _)) =
            presets.members().iter().find(|(name, _)| !name.starts_with("chat-"))
        {
            return Ok(PresetChoice {
                preset: name.clone(),
                note: String::new(),
                warning: format!(
                    "this package has no chat preset; serving its first preset {name} (presets: \
                     {names})"
                ),
            });
        }
        return Err(Error::runtime(format!(
            "loom: this package has no preset for {gpu_name} and no gfx1151 preset (presets: \
             {names})"
        )));
    }
    Ok(PresetChoice {
        preset: "chat".into(),
        note: String::new(),
        warning: format!(
            "this package has no preset for {gpu_name}; serving the gfx1151 preset chat \
             (presets: {names})"
        ),
    })
}

/// The Loom SDK release a package was built for (`PackageSdk`): its
/// llm_config.json's `"sdk": {"hrx_loom": "X.Y.Z"}`, `0.1.0` for a package
/// from before the field, or empty when the package has no llm_config.json
/// (nothing to check).
pub fn package_sdk(root: &Path) -> String {
    let path = root.join("llm_config.json");
    if !path.is_file() {
        return String::new();
    }
    let Ok(config) = read_text(&path).and_then(|text| parse(&text)) else {
        return String::new();
    };
    if let Some(sdk) = config.find("sdk").filter(|sdk| sdk.is_object()) {
        let version = sdk.member_str("hrx_loom", "");
        if !version.is_empty() {
            return version;
        }
    }
    "0.1.0".into()
}

/// `0.2` of `0.2.0`: releases with the same major.minor share package
/// formats (`SdkSeries`).
pub fn sdk_series(version: &str) -> &str {
    match version.find('.') {
        Some(first) => match version[first + 1..].find('.') {
            Some(second) => &version[..first + 1 + second],
            None => version,
        },
        None => version,
    }
}

/// Refuses a package built for another Loom SDK series, which fails inside
/// Loom in ways that do not say why (`CheckSdk`).
pub fn check_sdk(root: &Path, runtime: &str) -> Result<()> {
    let built = package_sdk(root);
    if built.is_empty() || runtime.is_empty() || sdk_series(&built) == sdk_series(runtime) {
        return Ok(());
    }
    Err(Error::runtime(format!(
        "loom: this package is built for Loom SDK {built}, and this extension runs Loom SDK \
         {runtime}. Install the model with `gufo model install` (it pins packages built for \
         {runtime}), or fetch the package revision for it: loom-fun tags the last revision for \
         each earlier SDK (v{}.0, ...), and the default branch serves the newest.",
        sdk_series(&built)
    )))
}

/// A normalized relative path (no `..`, `.`, empty or absolute parts), as
/// Loom requires of card paths (`SafeRelative`).
pub fn safe_relative(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') || path.contains(':') {
        return false;
    }
    path.split('/').all(|part| !part.is_empty() && part != "." && part != "..")
}

/// A parameter file the card names: its group (`model`, `draft`,
/// `vision`), its path in the package and, when the card says where it
/// comes from, its origin (`checkpoint`) and repository path.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParameterFile {
    pub group: String,
    pub path: String,
    pub origin: String,
    pub origin_path: String,
}

fn collect_files(files: &Value, group: &str, out: &mut Vec<ParameterFile>) {
    for item in files.items().iter().filter(|item| item.is_object()) {
        let mut file = ParameterFile {
            group: group.to_owned(),
            path: item.member_str("path", ""),
            ..ParameterFile::default()
        };
        let origin = item.member_str("origin", "");
        if origin.len() > 1
            && let Some(rest) = origin.strip_prefix('@')
            && let Some((name, path)) = rest.split_once('/')
        {
            file.origin = name.to_owned();
            file.origin_path = path.to_owned();
        }
        if !file.path.is_empty() {
            out.push(file);
        }
    }
}

/// Every parameter file of the preset's variant, all variants when the
/// preset names none (`ParameterFiles`).
pub fn parameter_files(card: &Value, preset: &str) -> Vec<ParameterFile> {
    let mut variant_name = String::new();
    if let Some(presets) = card.find("presets").filter(|p| p.is_object()) {
        let chosen = if !preset.is_empty() {
            presets.find(preset)
        } else if presets.len() == 1 {
            presets.members().first().map(|(_, value)| value)
        } else {
            None
        };
        if let Some(chosen) = chosen.filter(|c| c.is_object()) {
            variant_name = chosen.member_str("variant", "");
        }
    }
    let mut files = Vec::new();
    let Some(variants) = card.find("variants").filter(|v| v.is_object()) else {
        return files;
    };
    for (name, variant) in variants.members() {
        if !variant_name.is_empty() && *name != variant_name {
            continue;
        }
        let Some(services) = variant.find("services").filter(|s| s.is_object()) else {
            continue;
        };
        for (_, service) in services.members() {
            let Some(parameters) = service.find("parameters").filter(|p| p.is_object()) else {
                continue;
            };
            for (group, parameter) in parameters.members() {
                if let Some(list) = parameter.find("files") {
                    collect_files(list, group, &mut files);
                }
            }
        }
    }
    files
}

/// Where a parameter file is found when it is not at its card path: at its
/// origin's repository path in the package directory (`Locate`).
fn locate(file: &ParameterFile, root: &Path) -> Option<PathBuf> {
    let path = root.join(&file.origin_path);
    (!file.origin_path.is_empty() && path.is_file()).then_some(path)
}

/// The owner lock file of a private package directory.
const OWNER_LOCK: &str = ".owner";
const OVERLAY_PREFIX: &str = "gufo_loom_";

/// Opens and locks a private package directory's owner file; `None` when
/// another process holds it or it cannot be opened (`LockOwner`).
fn lock_owner(directory: &Path) -> Option<File> {
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32)
        .open(directory.join(OWNER_LOCK))
        .ok()?;
    rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive).ok()?;
    Some(file)
}

/// Removes private package directories (`gufo_loom_*`) whose process ended
/// without closing its model: their owner lock is free (`RemoveStale`). The
/// lock is `flock`, as Gufo's, so C++ and Rust servers respect each other's
/// directories.
fn remove_stale(temp: &Path) {
    let Ok(entries) = fs::read_dir(temp) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let path = entry.path();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if !name.to_string_lossy().starts_with(OVERLAY_PREFIX)
            || kind.is_symlink()
            || !kind.is_dir()
            || !path.join(OWNER_LOCK).exists()
        {
            continue;
        }
        let Some(owner) = lock_owner(&path) else {
            continue;
        };
        drop(owner);
        let _ = fs::remove_dir_all(&path);
    }
}

/// Links `at` to `target` (`Link`): a symbolic link, else for a directory a
/// real one holding links, else a hard link.
fn link(target: &Path, at: &Path) -> Result<()> {
    if let Some(parent) = at.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            Error::runtime(format!("loom: cannot create {}: {e}", parent.display()))
        })?;
    }
    let Err(error) = std::os::unix::fs::symlink(target, at) else {
        return Ok(());
    };
    if target.is_dir() {
        fs::create_dir(at)
            .map_err(|e| Error::runtime(format!("loom: cannot create {}: {e}", at.display())))?;
        let entries = fs::read_dir(target)
            .map_err(|e| Error::runtime(format!("loom: cannot read {}: {e}", target.display())))?;
        for entry in entries.flatten() {
            link(&entry.path(), &at.join(entry.file_name()))?;
        }
        return Ok(());
    }
    if fs::hard_link(target, at).is_ok() {
        return Ok(());
    }
    Err(Error::runtime(format!(
        "loom: cannot link {} at {}: {error}",
        target.display(),
        at.display()
    )))
}

/// A file given for a card group with Gufo's own options (`--mmproj` for
/// `vision`, the draft model for `draft`), replacing that group's only
/// file; the option names it in errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Override {
    pub file: PathBuf,
    pub option: String,
}

/// A package as Loom should open it (`Resolved`). `load_path` is the
/// package directory, or a private directory of links (removed on drop,
/// after Loom closed the package) when parameter files had to be found by
/// origin.
#[derive(Debug, Default)]
pub struct Resolved {
    pub load_path: String,
    pub preset: String,
    pub overlay: Option<PathBuf>,
    /// Held locked while the overlay is in use (see [`remove_stale`]).
    owner: Option<File>,
    pub note: String,
    /// Said once at load, as a warning.
    pub warning: String,
}

impl Drop for Resolved {
    fn drop(&mut self) {
        self.owner = None;
        if let Some(overlay) = self.overlay.take() {
            let _ = fs::remove_dir_all(overlay);
        }
    }
}

/// Six random bytes as hex, for a private directory's name.
fn random_hex() -> Option<String> {
    let mut bytes = [0u8; 6];
    File::open("/dev/urandom").and_then(|mut random| random.read_exact(&mut bytes)).ok()?;
    Some(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

/// The package directory of `path` (a directory or its model.json).
pub fn package_root(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().map(Path::to_path_buf).unwrap_or_default()
    }
}

/// Resolves the package at `path` for `gpu` (`Resolve`): checks its SDK
/// against `runtime_sdk`, chooses the preset and, when parameter files must
/// be found by origin or replaced by `overrides`, builds the private
/// directory of links Loom opens instead.
pub fn resolve(
    path: &str,
    overrides: &BTreeMap<String, Override>,
    gpu: &Gpu,
    runtime_sdk: &str,
) -> Result<Resolved> {
    resolve_in(path, overrides, gpu, runtime_sdk, &std::env::temp_dir())
}

/// [`resolve`] with the private directory in `temp` instead of the system's
/// temporary directory.
pub fn resolve_in(
    path: &str,
    overrides: &BTreeMap<String, Override>,
    gpu: &Gpu,
    runtime_sdk: &str,
    temp: &Path,
) -> Result<Resolved> {
    let mut resolved = Resolved::default();
    resolved.load_path = path.to_owned();
    let root = package_root(Path::new(path));
    check_sdk(&root, runtime_sdk)?;
    let card = parse(&read_text(&root.join("model.json"))?)?;
    let choice = choose_preset(&card, gpu)?;
    resolved.preset = choice.preset;
    resolved.note = choice.note;
    resolved.warning = choice.warning;
    let files = parameter_files(&card, &resolved.preset);
    for (group, given) in overrides {
        let count = files.iter().filter(|file| file.group == *group).count();
        if count != 1 {
            return Err(Error::runtime(format!(
                "loom: {} replaces the package's {group} file, but this preset has {}",
                given.option,
                if count == 0 { "none".to_owned() } else { format!("{count} files") }
            )));
        }
        if !given.file.is_file() {
            return Err(Error::runtime(format!(
                "loom: {} {} is not a file",
                given.option,
                given.file.display()
            )));
        }
    }
    let absolute = |path: &Path| std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut links: Vec<(String, PathBuf)> = Vec::new();
    let mut missing = Vec::new();
    for file in &files {
        if !safe_relative(&file.path)
            || (!file.origin_path.is_empty() && !safe_relative(&file.origin_path))
        {
            return Err(Error::runtime(format!(
                "loom: the card names an invalid parameter path '{}'",
                file.path
            )));
        }
        if let Some(given) = overrides.get(&file.group) {
            links.push((file.path.clone(), absolute(&given.file)));
            continue;
        }
        if root.join(&file.path).exists() {
            continue;
        }
        match locate(file, &root) {
            Some(found) => links.push((file.path.clone(), absolute(&found))),
            None if file.origin.is_empty() => missing.push(file.path.clone()),
            None => missing.push(format!("{} (@{}/{})", file.path, file.origin, file.origin_path)),
        }
    }
    if !missing.is_empty() {
        let list: String = missing.iter().map(|item| format!("\n  {item}")).collect();
        return Err(Error::runtime(format!(
            "loom: the package's parameter files are missing:{list}\nInstall the model with \
             `gufo model install`, fetch the package with loom-fetch, or download each origin's \
             files into the package directory at their repository paths."
        )));
    }
    if links.is_empty() {
        return Ok(resolved);
    }
    // A directory of links: the package's own entries, plus each found file
    // at its card path. Loom resolves every path the card names inside it.
    remove_stale(temp);
    for _ in 0..100 {
        let Some(random) = random_hex() else {
            break;
        };
        let candidate = temp.join(format!("{OVERLAY_PREFIX}{}_{random}", std::process::id()));
        if fs::create_dir(&candidate).is_ok() {
            // From here on, `resolved` removes it on an error.
            resolved.overlay = Some(candidate);
            break;
        }
    }
    let Some(overlay) = resolved.overlay.clone() else {
        return Err(Error::runtime(format!(
            "loom: cannot create a private package directory in {}",
            temp.display()
        )));
    };
    resolved.owner = lock_owner(&overlay);
    if resolved.owner.is_none() {
        return Err(Error::runtime(format!(
            "loom: cannot lock {}",
            overlay.join(OWNER_LOCK).display()
        )));
    }
    let absolute_root = absolute(&root);
    // First components of the card paths to place.
    let parents: BTreeSet<String> = links
        .iter()
        .filter_map(|(card_path, _)| card_path.split_once('/').map(|(first, _)| first.to_owned()))
        .collect();
    let entries = fs::read_dir(&absolute_root).map_err(|e| {
        Error::runtime(format!("loom: cannot read {}: {e}", absolute_root.display()))
    })?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let entry_path = entry.path();
        if !parents.contains(&name) {
            link(&entry_path, &overlay.join(&name))?;
            continue;
        }
        // A directory the card places files in: a real one here, holding
        // links to the package's own files in it.
        if !entry_path.is_dir() {
            return Err(Error::runtime(format!(
                "loom: the package has a file '{name}' where its card expects a directory"
            )));
        }
        link_tree(&entry_path, &entry_path, &overlay.join(&name))?;
    }
    for (card_path, target) in &links {
        // An override replaces the package's own file there.
        let at = overlay.join(card_path);
        let _ = fs::remove_file(&at);
        link(target, &at)?;
    }
    resolved.load_path = overlay.to_string_lossy().into_owned();
    Ok(resolved)
}

/// Links every file below `directory` (following directory links) at its
/// path relative to `base` under `at`.
fn link_tree(base: &Path, directory: &Path, at: &Path) -> Result<()> {
    let entries = fs::read_dir(directory)
        .map_err(|e| Error::runtime(format!("loom: cannot read {}: {e}", directory.display())))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            link_tree(base, &path, at)?;
        } else {
            let relative = path.strip_prefix(base).unwrap_or(&path);
            link(&path, &at.join(relative))?;
        }
    }
    Ok(())
}
