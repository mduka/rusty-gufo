//! `gufo model` and `--model <ID>` (`src/cli/model/model.cpp`): the
//! manifests the model crates embed and the model sources, handed to
//! `gufo-model`, which runs Gufo's commands (gufo-extension-manager).

use std::io::IsTerminal as _;

use gufo_model::{Builtins, Console, Context};

use crate::exit::ExitCode;

/// What `gufo model` offers: every model crate's pinned weights, and the
/// sources that resolve a Hugging Face owner's repositories at install time.
fn builtins() -> Builtins {
    let mut builtins = Builtins::default();
    for (manifest, lock) in [
        (gufo_deepseek_v4_flash::MODEL_MANIFEST, gufo_deepseek_v4_flash::MODEL_LOCK),
        (gufo_embedding_gemma2::MODEL_MANIFEST, gufo_embedding_gemma2::MODEL_LOCK),
        (gufo_inkling2::MODEL_MANIFEST, gufo_inkling2::MODEL_LOCK),
        (gufo_minimax_h3::MODEL_MANIFEST, gufo_minimax_h3::MODEL_LOCK),
        (gufo_nemochonk_nano::MODEL_MANIFEST, gufo_nemochonk_nano::MODEL_LOCK),
        (gufo_nemotron::MODEL_MANIFEST, gufo_nemotron::MODEL_LOCK),
        (gufo_nemotron_asr::MODEL_MANIFEST, gufo_nemotron_asr::MODEL_LOCK),
        (gufo_nemotron_diarization::MODEL_MANIFEST, gufo_nemotron_diarization::MODEL_LOCK),
        (gufo_omnivoice::MODEL_MANIFEST, gufo_omnivoice::MODEL_LOCK),
        (gufo_qwen35::MODEL_MANIFEST, gufo_qwen35::MODEL_LOCK),
        (gufo_qwen38_flash_next::MODEL_MANIFEST, gufo_qwen38_flash_next::MODEL_LOCK),
        (gufo_qwen3_asr::MODEL_MANIFEST, gufo_qwen3_asr::MODEL_LOCK),
        (gufo_qwen3_reranker::MODEL_MANIFEST, gufo_qwen3_reranker::MODEL_LOCK),
        (gufo_qwen3_tts::MODEL_MANIFEST, gufo_qwen3_tts::MODEL_LOCK),
        (gufo_qwen4_35b_a3b::MODEL_MANIFEST, gufo_qwen4_35b_a3b::MODEL_LOCK),
        (gufo_qwen_image_21::MODEL_MANIFEST, gufo_qwen_image_21::MODEL_LOCK),
        (gufo_redimnet2::MODEL_MANIFEST, gufo_redimnet2::MODEL_LOCK),
        (gufo_titanet::MODEL_MANIFEST, gufo_titanet::MODEL_LOCK),
        (gufo_voxcpm::MODEL_MANIFEST, gufo_voxcpm::MODEL_LOCK),
    ] {
        builtins.add_catalog(manifest, lock);
    }
    // Model sources (`gufo model install <OWNER>/<NAME>`): every loom-fun
    // package.
    builtins.add_source(gufo_loom::model_source());
    builtins
}

/// `gufo model <args>`.
pub fn run(args: &[String]) -> ExitCode {
    let context = Context::from_process(builtins());
    let (stdout, stderr) = (std::io::stdout(), std::io::stderr());
    let terminal = stderr.is_terminal();
    let (mut out, mut err) = (stdout.lock(), stderr.lock());
    let status = gufo_model::run(&context, args, &mut Console::new(&mut out, &mut err, terminal));
    ExitCode::from(u8::try_from(status).unwrap_or(1))
}

/// Replaces `--model <ID>` with the installed model's path, for every
/// command but `model` and `help`; `args` follow the program name.
pub fn resolve_arguments(args: Vec<String>) -> Result<Vec<String>, gufo_model::Error> {
    if args.len() < 2 {
        return Ok(args);
    }
    gufo_model::resolve_model_arguments(&Context::from_process(builtins()), &args)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every embedded manifest parses against its lock, and each model ID
    /// is offered once. The store comes from `GUFO_MODELS_DIR` of the
    /// process, so the test runs again in a child process with an empty one.
    #[test]
    fn builtin_catalog() {
        const CHILD: &str = "GUFO_BUILTIN_CATALOG_TEST_STORE";
        let Some(store) = std::env::var_os(CHILD) else {
            let store = tempfile::tempdir().unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "model::tests::builtin_catalog"])
                .env(CHILD, store.path())
                .env("GUFO_MODELS_DIR", store.path())
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && report.contains("1 passed"), "{report}");
            return;
        };
        assert_eq!(std::env::var_os("GUFO_MODELS_DIR"), Some(store));
        let context = Context {
            builtins: builtins(),
            environment: gufo_model::Environment::default(),
            download: gufo_model::download::Options::default(),
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let args = ["list".to_owned(), "--json".to_owned()];
        let status = gufo_model::run(&context, &args, &mut Console::new(&mut out, &mut err, false));
        assert_eq!(status, 0, "{}", String::from_utf8_lossy(&err));
        let report: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(report["problems"], serde_json::json!([]));
        let models = report["models"].as_array().unwrap();
        let ids: Vec<&str> = models.iter().map(|model| model["id"].as_str().unwrap()).collect();
        assert_eq!(
            ids,
            [
                "deepseek4",
                "embeddinggemma-2",
                "flash-next-q4",
                "inkling-2-mini",
                "minimax-h3",
                "nemochonk-nano-95b-a7b-q4",
                "nemotron-3-diarization",
                "nemotron-3.5-asr",
                "nemotron-3.5-bolt",
                "omnivoice",
                "qwen-image-2.1",
                "qwen-image-2.1-turbo",
                "qwen27-q4",
                "qwen27-q8",
                "qwen3-asr",
                "qwen3-reranker-0.6b",
                "qwen3-tts",
                "qwen4-35b-a3b-q4",
                "redimnet2-plus",
                "titanet-large",
                "voxcpm2",
                "voxcpm2-q8",
            ]
        );
        assert!(
            models
                .iter()
                .all(|model| model["status"] == "available" && model["downloadable"] == true)
        );
    }
}
