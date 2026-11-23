//! The models offered for download (`src/cli/model/catalog.cpp`). Each model
//! crate embeds the "models" entries of its Gufo extension's
//! `extension.json` (`models.json`: the extension's name, version and models)
//! and the `models.lock.json` beside it, which pins every file's size and
//! SHA-256 (Gufo's `tools/models/lock.py`).

use std::borrow::Cow;

use gufo_core::json::{self, Value};

use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File {
    /// Relative to the repository root, '/'-separated.
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Install {
    Required,
    Default,
    Optional,
}

impl Install {
    fn parse(text: &str) -> Result<Self> {
        match text {
            "required" => Ok(Self::Required),
            "default" => Ok(Self::Default),
            "optional" => Ok(Self::Optional),
            _ => Err(Error::new("install must be required, default or optional")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Default => "default",
            Self::Optional => "optional",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    pub role: String,
    /// The command option this component's path fills.
    pub option: String,
    pub install: Install,
    /// Hugging Face repository, `<owner>/<name>`.
    pub repo: String,
    /// 40-hex commit.
    pub revision: String,
    /// The path passed to `option`; "." is the model directory.
    pub entry: String,
    pub files: Vec<File>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    pub id: String,
    pub provider: String,
    pub license: String,
    pub description: String,
    pub extension: String,
    pub extension_version: String,
    pub extension_status: String,
    pub components: Vec<Component>,
}

impl Model {
    pub fn find(&self, role: &str) -> Option<&Component> {
        self.components
            .iter()
            .find(|component| component.role == role)
    }

    /// The component that `--model` takes.
    pub fn primary(&self) -> Option<&Component> {
        self.components
            .iter()
            .find(|component| component.option == "--model")
    }
}

/// One model crate's embedded manifest and lock.
#[derive(Debug, Clone)]
pub struct Builtin {
    /// `{"schema", "name", "version", "models"}` of the extension manifest.
    pub manifest: Cow<'static, str>,
    /// `models.lock.json`.
    pub lock: Cow<'static, str>,
}

#[derive(Debug, Default)]
pub struct Catalog {
    pub models: Vec<Model>,
    /// Manifests whose models could not be read, with the reason.
    pub problems: Vec<String>,
}

impl Catalog {
    pub fn find(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|model| model.id == id)
    }
}

/// `text` is non-empty, starts with a `first` byte and continues with
/// `rest` bytes.
fn word(text: &str, first: fn(u8) -> bool, rest: fn(u8) -> bool) -> bool {
    let bytes = text.as_bytes();
    !bytes.is_empty() && first(bytes[0]) && bytes[1..].iter().all(|&byte| rest(byte))
}

fn lower_alphanumeric(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit()
}

fn repository_part(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
}

fn lower_hex(text: &str, length: usize) -> bool {
    text.len() == length
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// `^[a-z0-9][a-z0-9._-]*$`: a model ID.
pub fn is_model_id(text: &str) -> bool {
    word(text, lower_alphanumeric, |byte| {
        lower_alphanumeric(byte) || matches!(byte, b'.' | b'_' | b'-')
    })
}

/// `^[a-z][a-z0-9_-]*$`: a component role.
fn is_role(text: &str) -> bool {
    word(
        text,
        |byte| byte.is_ascii_lowercase(),
        |byte| lower_alphanumeric(byte) || matches!(byte, b'_' | b'-'),
    )
}

/// `^--[a-z][a-z0-9-]*$`: a command option.
fn is_option(text: &str) -> bool {
    text.strip_prefix("--").is_some_and(|name| {
        word(
            name,
            |byte| byte.is_ascii_lowercase(),
            |byte| lower_alphanumeric(byte) || byte == b'-',
        )
    })
}

/// `<owner>/<name>`, each `[A-Za-z0-9][A-Za-z0-9._-]*`.
pub fn is_repository(text: &str) -> bool {
    let mut parts = text.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    [owner, name]
        .iter()
        .all(|part| word(part, |byte| byte.is_ascii_alphanumeric(), repository_part))
}

/// A 40-hex commit.
pub fn is_revision(text: &str) -> bool {
    lower_hex(text, 40)
}

/// A lowercase hex SHA-256.
pub fn is_sha256(text: &str) -> bool {
    lower_hex(text, 64)
}

/// True when `path` is a safe relative path inside a model directory.
pub fn safe_relative_path(path: &str) -> bool {
    if path.is_empty()
        || path.starts_with('/')
        || path.ends_with('/')
        || path.contains(['\\', ':', '\0'])
    {
        return false;
    }
    path.split('/')
        .all(|segment| !matches!(segment, "" | "." | ".."))
}

/// The string member `key` of `value`, empty when it is missing or not a
/// string (`member_str`).
pub(crate) fn text(value: &Value, key: &str) -> String {
    value.member_str(key, "")
}

/// The array of strings `key`, empty when it is missing.
fn strings(object: &Value, key: &str) -> Result<Vec<String>> {
    let Some(array) = object.find(key) else {
        return Ok(Vec::new());
    };
    let invalid = || Error::new(format!("{key} must be an array of strings"));
    if !array.is_array() {
        return Err(invalid());
    }
    array
        .items()
        .iter()
        .map(|item| match item {
            Value::String(item) => Ok(item.clone()),
            _ => Err(invalid()),
        })
        .collect()
}

/// A JSON number as a byte count: a non-negative number, rounded down like
/// the C++ conversion from double.
pub(crate) fn size(value: &Value) -> Option<u64> {
    match value {
        Value::Number(size, _) if *size >= 0.0 => Some(*size as u64),
        _ => None,
    }
}

fn parse_component(declared: &Value, lock: Option<&Value>) -> Result<Component> {
    let role = text(declared, "role");
    if !is_role(&role) {
        return Err(Error::new(format!("invalid component role '{role}'")));
    }
    let at = format!("component {role}: ");
    let option = text(declared, "option");
    if !is_option(&option) {
        return Err(Error::new(format!("{at}invalid option '{option}'")));
    }
    let install = Install::parse(&text(declared, "install"))?;
    let Some(source) = declared.find("source").filter(|source| source.is_object()) else {
        return Err(Error::new(format!("{at}missing source")));
    };
    let repo = text(source, "hf");
    let revision = text(source, "revision");
    if !is_repository(&repo) {
        return Err(Error::new(format!("{at}source.hf must be <owner>/<name>")));
    }
    if !is_revision(&revision) {
        return Err(Error::new(format!(
            "{at}source.revision must be a 40-hex commit"
        )));
    }
    let Some(lock) = lock.filter(|lock| lock.is_object()) else {
        return Err(Error::new(format!(
            "{at}not in models.lock.json; run tools/models/lock.py"
        )));
    };
    // The lock must describe exactly this source and selection.
    let stale = match lock.find("source") {
        None => true,
        Some(locked) => {
            text(locked, "hf") != repo
                || text(locked, "revision") != revision
                || strings(lock, "include")? != strings(declared, "include")?
                || strings(lock, "exclude")? != strings(declared, "exclude")?
        }
    };
    if stale {
        return Err(Error::new(format!(
            "{at}models.lock.json is stale; run tools/models/lock.py"
        )));
    }
    let items = lock
        .find("files")
        .filter(|files| files.is_array() && !files.is_empty())
        .map(Value::items)
        .ok_or_else(|| Error::new(format!("{at}the lock lists no files")))?;
    let mut files = Vec::with_capacity(items.len());
    for item in items {
        let path = text(item, "path");
        let sha256 = text(item, "sha256");
        if !safe_relative_path(&path) {
            return Err(Error::new(format!("{at}unsafe file path '{path}'")));
        }
        if !is_sha256(&sha256) {
            return Err(Error::new(format!("{at}{path} has no SHA-256")));
        }
        let Some(size) = item.find("size").and_then(size) else {
            return Err(Error::new(format!("{at}{path} has no size")));
        };
        files.push(File { path, size, sha256 });
    }
    let mut entry = text(declared, "entry");
    if entry.is_empty() {
        if files.len() != 1 {
            return Err(Error::new(format!(
                "{at}several files: name the entry, or \".\" for the model directory"
            )));
        }
        entry = files[0].path.clone();
    } else if entry != "." && !files.iter().any(|file| file.path == entry) {
        return Err(Error::new(format!(
            "{at}entry {entry} is not one of its files"
        )));
    }
    Ok(Component {
        role,
        option,
        install,
        repo,
        revision,
        entry,
        files,
    })
}

fn parse_model(declared: &Value, lock: &Value) -> Result<Model> {
    let id = text(declared, "id");
    if !is_model_id(&id) || id.contains("..") {
        return Err(Error::new(format!("invalid model id '{id}'")));
    }
    let mut model = Model {
        provider: text(declared, "provider"),
        license: text(declared, "license"),
        description: text(declared, "description"),
        id,
        extension: String::new(),
        extension_version: String::new(),
        extension_status: "built-in".into(),
        components: Vec::new(),
    };
    if model.provider.is_empty() {
        return Err(Error::new(format!("model {}: missing provider", model.id)));
    }
    let Some(components) = declared
        .find("components")
        .filter(|components| components.is_array() && !components.is_empty())
        .map(Value::items)
    else {
        return Err(Error::new(format!("model {}: no components", model.id)));
    };
    let locked = lock.find(&model.id).filter(|locked| locked.is_object());
    let mut primary = 0;
    for item in components {
        let role_lock = locked.and_then(|locked| locked.find(&text(item, "role")));
        let added = parse_component(item, role_lock).and_then(|component| {
            if model.find(&component.role).is_some() {
                return Err(Error::new(format!(
                    "duplicate component {}",
                    component.role
                )));
            }
            if component.option == "--model" {
                if component.install != Install::Required {
                    return Err(Error::new("the --model component must be required"));
                }
                primary += 1;
            }
            model.components.push(component);
            Ok(())
        });
        if let Err(error) = added {
            return Err(Error::new(format!("model {}: {error}", model.id)));
        }
    }
    if primary != 1 {
        return Err(Error::new(format!(
            "model {}: exactly one component must fill --model",
            model.id
        )));
    }
    // Components share the model directory: one path, one file.
    let files: Vec<&File> = model
        .components
        .iter()
        .flat_map(|component| &component.files)
        .collect();
    for (index, file) in files.iter().enumerate() {
        if files[..index]
            .iter()
            .any(|other| other.path == file.path && other.sha256 != file.sha256)
        {
            return Err(Error::new(format!(
                "model {}: two files at {}",
                model.id, file.path
            )));
        }
    }
    Ok(model)
}

/// Validates one extension's models against its lock (`Parse`).
pub fn parse(models: &Value, lock: &Value, extension: &str, version: &str) -> Result<Vec<Model>> {
    if !models.is_array() {
        return Err(Error::new("models must be an array"));
    }
    let items = models.items();
    let mut parsed: Vec<Model> = Vec::with_capacity(items.len());
    for item in items {
        let mut model = parse_model(item, lock)?;
        if parsed.iter().any(|other| other.id == model.id) {
            return Err(Error::new(format!("duplicate model {}", model.id)));
        }
        model.extension = extension.to_owned();
        model.extension_version = version.to_owned();
        parsed.push(model);
    }
    Ok(parsed)
}

/// Adds one extension's models; a broken manifest becomes a problem.
fn add(catalog: &mut Catalog, models: &Value, lock: &Value, extension: &str, version: &str) {
    match parse(models, lock, extension, version) {
        Ok(models) => {
            for model in models {
                if let Some(other) = catalog.find(&model.id) {
                    let problem = format!(
                        "{extension}: model {} is already provided by {}",
                        model.id, other.extension
                    );
                    catalog.problems.push(problem);
                    continue;
                }
                catalog.models.push(model);
            }
        }
        Err(error) => catalog.problems.push(format!("{extension}: {error}")),
    }
}

/// The models of the built-in manifests, sorted by ID (`Load`).
pub fn load(builtins: &[Builtin]) -> Catalog {
    let mut catalog = Catalog::default();
    for builtin in builtins {
        let manifest = match json::parse_str(&builtin.manifest) {
            Ok(manifest) => manifest,
            Err(error) => {
                catalog
                    .problems
                    .push(format!("built-in model manifest: {error}"));
                continue;
            }
        };
        let name = text(&manifest, "name");
        let lock = match json::parse_str(&builtin.lock) {
            Ok(lock) => lock,
            Err(error) => {
                catalog
                    .problems
                    .push(format!("{name}: models.lock.json: {error}"));
                continue;
            }
        };
        let empty_models = Value::array();
        let empty_lock = Value::object();
        let models = manifest.find("models").unwrap_or(&empty_models);
        let locked = lock
            .find("models")
            .filter(|locked| locked.is_object())
            .unwrap_or(&empty_lock);
        add(
            &mut catalog,
            models,
            locked,
            &name,
            &text(&manifest, "version"),
        );
    }
    catalog.models.sort_by(|a, b| a.id.cmp(&b.id));
    catalog
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A manifest or lock written with `json!`, as the catalog reads it.
    fn value(written: serde_json::Value) -> Value {
        json::parse_str(&written.to_string()).unwrap()
    }

    const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
    const SHA: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn component(role: &str, option: &str, install: &str, include: &[&str]) -> serde_json::Value {
        json!({"role": role, "option": option, "install": install,
               "source": {"hf": "owner/repo", "revision": REVISION}, "include": include})
    }

    fn lock_entry(include: &[&str], files: &[(&str, u64)]) -> serde_json::Value {
        json!({"source": {"hf": "owner/repo", "revision": REVISION}, "include": include,
               "exclude": [],
               "files": files.iter().map(|(path, size)| json!({"path": path, "size": size,
                                                               "sha256": SHA}))
                             .collect::<Vec<_>>()})
    }

    fn error(models: serde_json::Value, lock: serde_json::Value) -> String {
        match parse(&value(models), &value(lock), "fixture", "1.0.0") {
            Ok(_) => String::from("parsed"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn patterns() {
        assert!(is_model_id("qwen-image-2.1-turbo"));
        assert!(!is_model_id("Qwen") && !is_model_id("-a") && !is_model_id(""));
        assert!(is_repository("loom-fun/unsloth-Qwen3.5-2B-loom"));
        assert!(!is_repository("a/b/c") && !is_repository("a/") && !is_repository("/b"));
        assert!(!is_repository("a/.b") && !is_repository("a b/c"));
        assert!(is_option("--dflash-model") && !is_option("--") && !is_option("-m"));
        assert!(is_role("mmproj") && !is_role("1x"));
        assert!(is_revision(REVISION) && !is_revision(&REVISION.to_uppercase()));
    }

    #[test]
    fn safe_paths() {
        for path in [
            "a",
            "a/b.gguf",
            "UD-Q4_K_XL/x-00001-of-00004.gguf",
            ".gitattributes",
        ] {
            assert!(safe_relative_path(path), "{path}");
        }
        for path in [
            "", "/a", "a/", "a//b", "./a", "a/../b", "..", "a\\b", "c:a", "a\0b",
        ] {
            assert!(!safe_relative_path(path), "{path:?}");
        }
    }

    #[test]
    fn entry_defaults_to_the_single_file() {
        let models = json!([{"id": "m", "provider": "p",
                             "components": [component("weights", "--model", "required", &["w.gguf"])]}]);
        let lock = json!({"m": {"weights": lock_entry(&["w.gguf"], &[("w.gguf", 3)])}});
        let parsed = parse(&value(models), &value(lock), "fixture", "1.0.0").unwrap();
        assert_eq!(parsed[0].components[0].entry, "w.gguf");
        assert_eq!(parsed[0].extension, "fixture");
        assert_eq!(parsed[0].components[0].files[0].size, 3);
    }

    #[test]
    fn invalid_manifests() {
        let weights = component("weights", "--model", "required", &["a", "b"]);
        let lock = json!({"m": {"weights": lock_entry(&["a", "b"], &[("a", 1), ("b", 2)])}});
        let model = |components: serde_json::Value| json!([{"id": "m", "provider": "p", "components": components}]);
        assert_eq!(
            error(model(json!([weights])), lock.clone()),
            "model m: component weights: several files: name the entry, or \".\" for the model directory"
        );
        let mut stale = lock.clone();
        stale["m"]["weights"]["include"] = json!(["other"]);
        let mut named = weights.clone();
        named["entry"] = json!("a");
        assert_eq!(
            error(model(json!([named.clone()])), stale),
            "model m: component weights: models.lock.json is stale; run tools/models/lock.py"
        );
        assert_eq!(
            error(model(json!([named.clone()])), json!({})),
            "model m: component weights: not in models.lock.json; run tools/models/lock.py"
        );
        let mut optional = named.clone();
        optional["install"] = json!("optional");
        assert_eq!(
            error(model(json!([optional])), lock.clone()),
            "model m: the --model component must be required"
        );
        let mut extra = named.clone();
        extra["role"] = json!("extra");
        extra["option"] = json!("--extra-model");
        extra["install"] = json!("default");
        assert_eq!(
            error(
                model(json!([extra])),
                json!({"m": {"extra": lock["m"]["weights"]}})
            ),
            "model m: exactly one component must fill --model"
        );
        assert_eq!(
            error(model(json!([named.clone(), named.clone()])), lock.clone()),
            "model m: duplicate component weights"
        );
        let mut missing = named.clone();
        missing["entry"] = json!("c");
        assert_eq!(
            error(model(json!([missing])), lock.clone()),
            "model m: component weights: entry c is not one of its files"
        );
        assert_eq!(
            error(
                json!([{"id": "M", "provider": "p", "components": []}]),
                json!({})
            ),
            "invalid model id 'M'"
        );
        let mut unsafe_lock = lock.clone();
        unsafe_lock["m"]["weights"]["files"][0]["path"] = json!("../a");
        assert_eq!(
            error(model(json!([named])), unsafe_lock),
            "model m: component weights: unsafe file path '../a'"
        );
    }

    #[test]
    fn duplicates_across_manifests_become_problems() {
        let manifest = |name: &str| {
            json!({"schema": 1, "name": name, "version": "1.0.0",
                   "models": [{"id": "m", "provider": "p",
                               "components": [component("weights", "--model", "required", &["w"])]}]})
            .to_string()
        };
        let lock =
            json!({"schema": 1, "models": {"m": {"weights": lock_entry(&["w"], &[("w", 1)])}}})
                .to_string();
        let builtins = [
            Builtin {
                manifest: manifest("first").into(),
                lock: lock.clone().into(),
            },
            Builtin {
                manifest: manifest("second").into(),
                lock: lock.into(),
            },
            Builtin {
                manifest: "{".into(),
                lock: "{}".into(),
            },
        ];
        let catalog = load(&builtins);
        assert_eq!(catalog.models.len(), 1);
        assert_eq!(catalog.models[0].extension, "first");
        assert_eq!(
            catalog.problems[0],
            "second: model m is already provided by first"
        );
        assert!(catalog.problems[1].starts_with("built-in model manifest: "));
    }
}
