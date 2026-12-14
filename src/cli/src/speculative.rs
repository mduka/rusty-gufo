//! The command line's speculative backend and draft model for `prompt`,
//! `chat` and `bench` (`SpeculativeConfigFor` and `RequireDraftModel` of
//! Gufo's `speculative_settings.cpp`, #1373 and #1374).
//!
//! A model's own driver reads the draft model from the command line, so it
//! needs one; a runner (a Loom package) decides, as under `gufo serve`, since
//! a checkpoint may carry its own draft.

use std::path::Path;
use std::time::Instant;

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
    let (backend, draft_model_path) = match backend {
        "" | "off" => (SpeculativeBackend::Disabled, ""),
        "mtp" => (SpeculativeBackend::Mtp, mtp_model_path),
        "dflash2" => (SpeculativeBackend::DFlash, dflash_model_path),
        "dspark" => (SpeculativeBackend::DSpark, dspark_model_path),
        other => return Err(format!("speculative backend '{other}' is not supported")),
    };
    Ok(SpeculativeConfig { backend, draft_model_path: draft_model_path.to_owned() })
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
            "MTP requires --mtp-model PATH. For Qwen4-35B-A3B with embedded MTP weights, use the \
             same GGUF as --model (the first shard if split). For other models, use the separate \
             MTP draft GGUF."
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
mod tests {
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
                == Ok(SpeculativeConfig { backend: expected, draft_model_path: model.into() })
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
        assert_eq!(require_draft_model("", "", "", ""), Ok(()));
        assert_eq!(require_draft_model("off", "", "", ""), Ok(()));
        assert_eq!(require_draft_model("mtp", "m", "", ""), Ok(()));
        let rejects = |backend: &str, message: &str| {
            assert_eq!(require_draft_model(backend, "", "", ""), Err(message.into()), "{backend}");
        };
        rejects(
            "mtp",
            "MTP requires --mtp-model PATH. For Qwen4-35B-A3B with embedded MTP weights, use the \
             same GGUF as --model (the first shard if split). For other models, use the separate \
             MTP draft GGUF.",
        );
        rejects("dflash2", "DFlash2 requires --dflash-model");
        rejects("dspark", "DSpark requires --dspark-model");
        rejects("eagle", "speculative backend 'eagle' is not supported");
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
