//! The command line's speculative backend and draft model for `prompt`,
//! `chat` and `bench` (`SpeculativeConfigFor` and `RequireDraftModel` of
//! Gufo's `speculative_settings.cpp`, #1373 and #1374).
//!
//! A model's own driver reads the draft model from the command line, so it
//! needs one; a runner (a Loom package) decides, as under `gufo serve`, since
//! a checkpoint may carry its own draft.

use std::path::Path;
use std::time::Instant;

use gufo_core::gguf::{self, Gguf};

use crate::bench::cpp_double;
use crate::exit::ExitCode;
use crate::serve_cli::SpeculativeBackend;

/// The backend a runner loads with and the draft model of the backend's own
/// option (`TextSpeculativeConfig` without the draft settings, which each
/// model sets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeConfig {
    pub backend: SpeculativeBackend,
    /// Empty when the option was not given, and always without speculation.
    pub draft_model_path: String,
    /// `--speculative off` was given (`backend` is then `Disabled`): a model
    /// that drafts without being asked, such as a Loom package with its own
    /// drafter, decodes without drafting; without the option it keeps its
    /// default (Gufo #1907).
    pub off: bool,
}

/// The configuration for `backend` (`""` or `"off"` disables speculation),
/// drafting from the model the backend's own option names; that model may
/// be empty (`SpeculativeConfigFor`). An unknown backend is an error.
pub fn speculative_config_for(
    backend: &str,
    mtp_model_path: &str,
    dflash_model_path: &str,
    dspark_model_path: &str,
) -> Result<SpeculativeConfig, String> {
    let backend_name = backend;
    let (backend, draft_model_path) = match backend {
        "" | "off" => (SpeculativeBackend::Disabled, ""),
        "mtp" => (SpeculativeBackend::Mtp, mtp_model_path),
        "dflash2" => (SpeculativeBackend::DFlash, dflash_model_path),
        "dspark" => (SpeculativeBackend::DSpark, dspark_model_path),
        other => return Err(format!("speculative backend '{other}' is not supported")),
    };
    Ok(SpeculativeConfig {
        backend,
        draft_model_path: draft_model_path.to_owned(),
        off: backend_name == "off",
    })
}

/// The backend of the command line (`SetDraft` and `CheckTextCommandLine`):
/// gufo-cli reads both `--speculative none` and `off` as a present, empty
/// backend, which becomes `off`, so a runner can tell it from an omitted
/// option and decode without a drafter of its own (Gufo #2191); without the
/// option, the draft model given implies the backend ([`implied_backend`]).
pub fn command_line_backend(
    speculative: Option<&[u8]>,
    dflash_model_path: &str,
    dspark_model_path: &str,
) -> String {
    match speculative {
        Some([]) => "off".into(),
        Some(backend) => String::from_utf8_lossy(backend).into_owned(),
        None => implied_backend(dflash_model_path, dspark_model_path).into(),
    }
}

/// `backend` for a model's own driver, which decodes autoregressively with
/// an empty backend: `off` becomes empty (`PrepareForProvider` and
/// `RunBench` with a driver, Gufo #2191).
pub fn clear_off_for_driver(backend: &mut String) {
    if backend == "off" {
        backend.clear();
    }
}

/// The backend a draft model implies when `--speculative` is not given
/// (`ImpliedSpeculativeBackend`, Gufo #1527): DSpark's model selects
/// DSpark, else DFlash2's selects DFlash2; none selects nothing.
pub fn implied_backend(dflash_model_path: &str, dspark_model_path: &str) -> &'static str {
    if !dspark_model_path.is_empty() {
        "dspark"
    } else if !dflash_model_path.is_empty() {
        "dflash2"
    } else {
        ""
    }
}

/// The `--mtp-model` a model's own driver gets for `backend`
/// (`DefaultMtpModelPath`, Gufo #1853): the one given, or, for `mtp` without
/// one, `model_path` itself when its GGUF carries its own MTP block
/// (`<architecture>.nextn_predict_layers` set below `block_count`, and the
/// first `nextn.eh_proj` tensor present), as `gufo serve` binds it.
/// Anything that is not a readable GGUF file, or set of split files, keeps
/// the given (empty) path (`DefaultMtpModelPathForFile`).
pub fn default_mtp_model_path(backend: &str, model_path: &str, mtp_model_path: &str) -> String {
    if backend != "mtp" || !mtp_model_path.is_empty() || !carries_mtp_block(Path::new(model_path)) {
        return mtp_model_path.to_owned();
    }
    model_path.to_owned()
}

/// Whether the GGUF at `path` (with its other shards when it is split)
/// declares MTP blocks and holds the first one's `nextn.eh_proj` tensor; the
/// metadata is the first shard's, as `GgufReader::OpenFile` keeps it.
fn carries_mtp_block(path: &Path) -> bool {
    let carries = || -> Option<bool> {
        if !path.is_file() {
            return None;
        }
        let file = gufo_hip::MappedFile::open(path).ok()?;
        let paths = gguf::split_paths(path, &Gguf::parse(file.bytes()).ok()?).ok()?;
        let files = paths
            .iter()
            .map(|shard| gufo_hip::MappedFile::open(shard).ok())
            .collect::<Option<Vec<_>>>()?;
        let shards =
            files.iter().map(|file| Gguf::parse(file.bytes()).ok()).collect::<Option<Vec<_>>>()?;
        gguf::check_split(&shards).ok()?;
        let first = shards.first()?;
        let architecture = first.string("general.architecture").filter(|name| !name.is_empty())?;
        let architecture = String::from_utf8_lossy(architecture);
        let blocks = first.u32(&format!("{architecture}.block_count"))?;
        let nextn = first.u32(&format!("{architecture}.nextn_predict_layers")).unwrap_or(0);
        if nextn == 0 || nextn >= blocks {
            return Some(false);
        }
        // The MTP blocks are the last `nextn` blocks of the checkpoint.
        let head = format!("blk.{}.nextn.eh_proj.weight", blocks - nextn);
        Some(shards.iter().any(|shard| shard.tensor(&head).is_some()))
    };
    carries().unwrap_or(false)
}

/// An error when `backend` has no draft model (`RequireDraftModel`).
pub fn require_draft_model(
    backend: &str,
    mtp_model_path: &str,
    dflash_model_path: &str,
    dspark_model_path: &str,
) -> Result<(), String> {
    let config =
        speculative_config_for(backend, mtp_model_path, dflash_model_path, dspark_model_path)?;
    if config.backend == SpeculativeBackend::Disabled || !config.draft_model_path.is_empty() {
        return Ok(());
    }
    Err(match config.backend {
        SpeculativeBackend::Mtp => {
            "MTP requires --mtp-model PATH: this GGUF carries no MTP block of its own. Pass the \
             model's separate MTP draft GGUF."
        }
        SpeculativeBackend::DFlash => "DFlash2 requires --dflash-model",
        _ => "DSpark requires --dspark-model",
    }
    .into())
}

/// The refusal of a model's own driver without its draft model
/// (`PrepareForProvider` with `driver`): the error and the failed load
/// time, status 2. Gufo opens the GGUF first, so a file that does not open
/// as one is left to the driver's load error.
pub fn refuse_driver_without_draft(
    model_path: &str,
    backend: &str,
    mtp_model_path: &str,
    dflash_model_path: &str,
    dspark_model_path: &str,
    start: Instant,
) -> Option<ExitCode> {
    let error =
        require_draft_model(backend, mtp_model_path, dflash_model_path, dspark_model_path).err()?;
    refuse_driver(model_path, &error, start)
}

/// A model's own driver refusing its command line before it loads
/// (`PrepareForProvider` with `driver`): `error` and the failed load time,
/// status 2. Gufo opens the GGUF first, so a file that does not open as one
/// is left to the driver's load error.
pub fn refuse_driver(model_path: &str, error: &str, start: Instant) -> Option<ExitCode> {
    let readable = gufo_hip::MappedFile::open(Path::new(model_path))
        .is_ok_and(|file| gufo_core::gguf::Gguf::parse(file.bytes()).is_ok());
    if !readable {
        return None;
    }
    eprintln!("Error: {error}");
    eprintln!("[Model Load]: {} s (failed)", cpp_double(start.elapsed().as_secs_f64()));
    Some(ExitCode::from(2))
}

/// The backend of a Loom package's options.
pub fn loom_backend(backend: SpeculativeBackend) -> gufo_loom::SpeculativeBackend {
    match backend {
        SpeculativeBackend::Disabled => gufo_loom::SpeculativeBackend::Disabled,
        SpeculativeBackend::Mtp => gufo_loom::SpeculativeBackend::Mtp,
        SpeculativeBackend::DFlash => gufo_loom::SpeculativeBackend::DFlash,
        SpeculativeBackend::DSpark => gufo_loom::SpeculativeBackend::DSpark,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Without `--speculative`, DSpark's model selects DSpark, else
    /// DFlash2's selects DFlash2 (`ImpliedSpeculativeBackend`, Gufo #1527).
    #[test]
    fn a_draft_model_implies_its_backend() {
        assert_eq!(implied_backend("", ""), "");
        assert_eq!(implied_backend("d.gguf", ""), "dflash2");
        assert_eq!(implied_backend("", "s.gguf"), "dspark");
        assert_eq!(implied_backend("d.gguf", "s.gguf"), "dspark");
    }

    /// Each backend drafts from its own option's model, which may be empty;
    /// unknown backends are refused, and `require_draft_model` refuses an
    /// empty draft model (upstream's `CheckSpeculativeConfig`).
    #[test]
    fn each_backend_drafts_from_its_own_option() {
        let is = |backend: &str, draft: &str, expected: SpeculativeBackend, model: &str| {
            speculative_config_for(backend, draft, draft, draft)
                == Ok(SpeculativeConfig {
                    backend: expected,
                    draft_model_path: model.into(),
                    off: backend == "off",
                })
        };
        assert!(is("", "d", SpeculativeBackend::Disabled, ""));
        assert!(is("off", "d", SpeculativeBackend::Disabled, ""));
        let draft = |backend| speculative_config_for(backend, "m", "f", "s").unwrap();
        assert_eq!(draft("mtp").draft_model_path, "m");
        assert_eq!(draft("dflash2").draft_model_path, "f");
        assert_eq!(draft("dspark").draft_model_path, "s");
        assert!(is("mtp", "d", SpeculativeBackend::Mtp, "d"));
        assert!(is("dflash2", "d", SpeculativeBackend::DFlash, "d"));
        assert!(is("dspark", "d", SpeculativeBackend::DSpark, "d"));
        assert!(is("mtp", "", SpeculativeBackend::Mtp, ""));
        // Only an explicit off turns off a model's own drafter.
        assert!(speculative_config_for("off", "", "", "").unwrap().off);
        assert!(!speculative_config_for("", "", "", "").unwrap().off);
        assert!(!speculative_config_for("mtp", "m", "", "").unwrap().off);
        assert_eq!(require_draft_model("", "", "", ""), Ok(()));
        assert_eq!(require_draft_model("off", "", "", ""), Ok(()));
        assert_eq!(require_draft_model("mtp", "m", "", ""), Ok(()));
        let rejects = |backend: &str, message: &str| {
            assert_eq!(require_draft_model(backend, "", "", ""), Err(message.into()), "{backend}");
        };
        rejects(
            "mtp",
            "MTP requires --mtp-model PATH: this GGUF carries no MTP block of its own. Pass the \
             model's separate MTP draft GGUF.",
        );
        rejects("dflash2", "DFlash2 requires --dflash-model");
        rejects("dspark", "DSpark requires --dspark-model");
        rejects("eagle", "speculative backend 'eagle' is not supported");
    }

    /// A GGUF of architecture `test-text` with two blocks, the last an MTP
    /// block, and, with `head`, that block's `nextn.eh_proj` tensor
    /// (upstream's `CheckBuiltInMtpHead` fixture).
    pub(crate) fn mtp_gguf(path: &Path, head: bool) {
        let string = |bytes: &mut Vec<u8>, text: &str| {
            bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        };
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&u64::from(head).to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "test-text");
        for (key, value) in [("test-text.block_count", 2u32), ("test-text.nextn_predict_layers", 1)]
        {
            string(&mut bytes, key);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        if head {
            string(&mut bytes, "blk.1.nextn.eh_proj.weight");
            bytes.extend_from_slice(&2u32.to_le_bytes());
            bytes.extend_from_slice(&32u64.to_le_bytes());
            bytes.extend_from_slice(&16u64.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
            bytes.resize(bytes.len().next_multiple_of(32) + 32 * 16 * 4, 0);
        }
        std::fs::write(path, bytes).unwrap();
    }

    /// `--speculative mtp` without `--mtp-model` drafts from a GGUF that
    /// carries its own MTP block; an explicit `--mtp-model` wins, and other
    /// backends, a GGUF that declares the block without its tensors, a
    /// directory or a missing file keep the given path (upstream's
    /// `CheckBuiltInMtpHead` and `CheckServeMtpDefault`, Gufo #1853).
    #[test]
    fn a_gguf_with_its_mtp_block_drafts_from_itself() {
        let dir = tempfile::tempdir().unwrap();
        let (with_head, without_head) =
            (dir.path().join("head.gguf"), dir.path().join("plain.gguf"));
        mtp_gguf(&with_head, true);
        mtp_gguf(&without_head, false);
        let path = |path: &Path| path.to_string_lossy().into_owned();
        let (with_head, without_head) = (path(&with_head), path(&without_head));
        assert!(Gguf::parse(&std::fs::read(&with_head).unwrap()).is_ok());
        assert_eq!(default_mtp_model_path("mtp", &with_head, ""), with_head);
        assert_eq!(default_mtp_model_path("mtp", &with_head, "draft"), "draft");
        assert_eq!(default_mtp_model_path("", &with_head, ""), "");
        assert_eq!(default_mtp_model_path("off", &with_head, ""), "");
        assert_eq!(default_mtp_model_path("dflash2", &with_head, ""), "");
        assert_eq!(default_mtp_model_path("mtp", &without_head, ""), "");
        assert_eq!(default_mtp_model_path("mtp", &path(dir.path()), ""), "");
        assert_eq!(default_mtp_model_path("mtp", &path(&dir.path().join("missing.gguf")), ""), "");
    }

    /// A file that does not open as a GGUF is left to the driver; the rest
    /// fail without their draft model.
    #[test]
    fn drivers_refuse_a_missing_draft_model_of_a_readable_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("model.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&gguf, bytes).unwrap();
        let gguf = gguf.to_string_lossy().into_owned();
        let missing = dir.path().join("missing.gguf").to_string_lossy().into_owned();
        let refuse = |path: &str, backend: &str, mtp: &str| {
            refuse_driver_without_draft(path, backend, mtp, "", "", Instant::now())
        };
        assert_eq!(refuse(&gguf, "mtp", ""), Some(ExitCode::from(2)));
        assert_eq!(refuse(&gguf, "dspark", ""), Some(ExitCode::from(2)));
        assert_eq!(refuse(&gguf, "mtp", "mtp.gguf"), None);
        assert_eq!(refuse(&gguf, "", ""), None);
        assert_eq!(refuse(&missing, "mtp", ""), None);
    }
}
