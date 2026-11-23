//! Every loom-fun package as a Gufo model, resolved when it is installed:
//! `gufo model install loom-fun/<repo>` (`loom_source.hpp`). The package
//! revision built for this runtime's Loom SDK, and one component per origin
//! its card's parameter files come from, at the revision the card pins.

use gufo_core::json::{self, Value};
use gufo_model::source::{Hub, ModelSource, SourceComponent, SourceModel};
use gufo_model::{Error, Result};

use crate::package;

/// The Hugging Face owner whose repositories are Loom packages.
pub const OWNER: &str = "loom-fun";

/// Package files the runtime does not read: the card's prose, reports,
/// images.
const PACKAGE_EXCLUDE: [&str; 7] = [
    "README.md",
    "REPORT.md",
    "info.json",
    ".gitattributes",
    "*.png",
    "*.jpg",
    "*.svg",
];

fn parse(text: &str) -> Result<Value> {
    json::parse_str(text).map_err(|error| Error::new(format!("loom: {}", error.message())))
}

/// The package revision for `sdk`: its `v<sdk>` tag, else the default branch
/// (`SdkRevision`).
fn sdk_revision(repo: &str, sdk: &str, hub: &dyn Hub) -> Result<String> {
    let refs = parse(&hub.api(&format!("models/{repo}/refs"))?)?;
    if let Some(tags) = refs.find("tags").filter(|tags| tags.is_array()) {
        let wanted = format!("v{sdk}");
        if let Some(tag) = tags
            .items()
            .iter()
            .find(|tag| tag.member_str("name", "") == wanted)
        {
            return Ok(tag.member_str("targetCommit", ""));
        }
    }
    Ok(parse(&hub.api(&format!("models/{repo}"))?)?.member_str("sha", ""))
}

/// The license a repository's card states, else the one its tags name
/// (`License`).
fn license(repo: &str, hub: &dyn Hub) -> Result<String> {
    let info = parse(&hub.api(&format!("models/{repo}"))?)?;
    let mut value = String::new();
    if let Some(card) = info.find("cardData").filter(|card| card.is_object()) {
        value = card.member_str("license", "");
        let name = card.member_str("license_name", "");
        if value == "other" && !name.is_empty() {
            value = name;
        }
    }
    if value.is_empty()
        && let Some(tags) = info.find("tags").filter(|tags| tags.is_array())
        && let Some(tag) = tags
            .items()
            .iter()
            .find_map(|tag| tag.str().strip_prefix("license:"))
    {
        value = tag.to_owned();
    }
    Ok(value)
}

/// The model ID: the repository name, lowercased (`ModelId`):
/// `unsloth-qwen3.5-2b-loom`.
pub fn model_id(repo: &str) -> String {
    let name = repo.split_once('/').map_or(repo, |(_, name)| name);
    let id: String = name
        .chars()
        .map(|c| {
            let lower = c.to_ascii_lowercase();
            if lower.is_ascii_alphanumeric() || matches!(lower, '.' | '_' | '-') {
                lower
            } else {
                '-'
            }
        })
        .collect();
    id.trim_start_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_owned()
}

/// Resolves `repo` (`loom-fun/<name>`) for the runtime's SDK `sdk`
/// (`Resolve`).
pub fn resolve(repo: &str, hub: &dyn Hub, sdk: &str) -> Result<SourceModel> {
    if !repo.starts_with(&format!("{OWNER}/")) {
        return Err(Error::new(format!(
            "loom: {repo} is not a {OWNER} repository"
        )));
    }
    let revision = sdk_revision(repo, sdk, hub)?;
    if revision.len() != 40 {
        return Err(Error::new(format!("loom: no revision of {repo}")));
    }
    let card = parse(&hub.file(repo, &revision, "model.json")?)?;
    // The loom-text provider serves text packages only (image packages, such
    // as upscalers, have no text service).
    let text =
        card.find("services")
            .filter(|services| services.is_object())
            .is_some_and(|services| {
                services.members().iter().any(|(_, service)| {
                    service.is_object() && service.member_str("kind", "") == "text"
                })
            });
    if !text {
        return Err(Error::new(format!(
            "loom: {repo} is not a text model package; Gufo serves Loom text packages only"
        )));
    }
    // A package for another SDK series fails inside Loom: refuse it here.
    let config = parse(&hub.file(repo, &revision, "llm_config.json")?)?;
    let built = config
        .find("sdk")
        .filter(|field| field.is_object())
        .map(|field| field.member_str("hrx_loom", ""))
        .filter(|built| !built.is_empty())
        .unwrap_or_else(|| "0.1.0".into());
    if package::sdk_series(&built) != package::sdk_series(sdk) {
        return Err(Error::new(format!(
            "loom: {repo}@{} is built for Loom SDK {built}, and this Gufo runs Loom SDK {sdk}; \
             the package has no v{sdk} tag",
            &revision[..8]
        )));
    }

    let mut model = SourceModel {
        id: model_id(repo),
        components: vec![SourceComponent {
            role: "package".into(),
            option: "--model".into(),
            repo: repo.to_owned(),
            revision: revision.clone(),
            entry: ".".into(),
            include: Vec::new(),
            exclude: PACKAGE_EXCLUDE.iter().map(|&p| p.to_owned()).collect(),
        }],
        ..SourceModel::default()
    };
    // Each origin's files, in the order the card names them.
    let mut origins: Vec<(String, Vec<String>)> = Vec::new();
    for file in package::parameter_files(&card, "") {
        if file.origin.is_empty() {
            continue;
        }
        if !package::safe_relative(&file.origin_path) {
            return Err(Error::new(format!(
                "loom: the card names an invalid path '{}'",
                file.origin_path
            )));
        }
        let index = match origins
            .iter()
            .position(|(origin, _)| *origin == file.origin)
        {
            Some(index) => index,
            None => {
                origins.push((file.origin.clone(), Vec::new()));
                origins.len() - 1
            }
        };
        if !origins[index].1.contains(&file.origin_path) {
            origins[index].1.push(file.origin_path);
        }
    }
    let declared = card.find("origins");
    let mut primary = origins
        .first()
        .map(|(origin, _)| origin.clone())
        .unwrap_or_default();
    for (origin, _) in &origins {
        if origin == "checkpoint" {
            primary = origin.clone();
        }
    }
    let mut licenses = String::new();
    for (origin, paths) in &origins {
        // Any Hugging Face origin installs: the runner finds its files in
        // the model directory, so none fills an option.
        let entry = declared.and_then(|declared| declared.find(origin));
        let Some(entry) = entry.filter(|entry| entry.member_str("kind", "") == "hf") else {
            return Err(Error::new(format!(
                "loom: {repo}: origin {origin} is not on Hugging Face"
            )));
        };
        let source = entry.member_str("repository", "");
        let pinned = entry.member_str("revision", "");
        if !source.contains('/') || pinned.len() != 40 {
            return Err(Error::new(format!(
                "loom: {repo}: origin {origin} is not pinned to a revision"
            )));
        }
        model.components.push(SourceComponent {
            role: origin.clone(),
            option: String::new(),
            repo: source.clone(),
            revision: pinned,
            entry: if paths.len() == 1 {
                paths[0].clone()
            } else {
                ".".into()
            },
            include: paths.clone(),
            exclude: Vec::new(),
        });
        let mut stated = license(&source, hub)?;
        if stated.is_empty() {
            stated = "no license stated".into();
        }
        // The checkpoint's license comes first, else the first origin's.
        if *origin == primary {
            licenses = if licenses.is_empty() {
                stated
            } else {
                format!("{stated}; {licenses}")
            };
        } else if !licenses.contains(&stated) {
            if !licenses.is_empty() {
                licenses.push_str("; ");
            }
            licenses.push_str(&format!("{origin} ({source}): {stated}"));
        }
    }
    model.license = if licenses.is_empty() {
        "no license stated".into()
    } else {
        licenses
    };
    let name = card
        .find("model")
        .map(|model| model.member_str("id", ""))
        .unwrap_or_default();
    model.description = format!(
        "{} on AMD Loom ({repo})",
        if name.is_empty() { repo } else { &name }
    );
    Ok(model)
}

/// The loom-fun source for `gufo model` (`Registry::AddModelSource` of
/// Gufo's Loom provider): models of the `loom` provider, built in.
pub fn model_source() -> ModelSource {
    ModelSource {
        owner: OWNER.into(),
        provider: "loom-text".into(),
        extension: "loom".into(),
        extension_version: crate::EXTENSION_VERSION.into(),
        resolve: Box::new(|repo, hub| resolve(repo, hub, gufo_loom_embed::HRX_LOOM)),
    }
}
