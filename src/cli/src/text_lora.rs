//! The text adapters of `--lora`, `--lora-scaled`, `--steering-ablation` and
//! `--steering-addition` (Gufo #1536, #1537, #1538, #1681, #1978). Dense
//! Qwen's runner (the 27B, dense Qwen3.5), Inkling 2 Mini's, Flash-Next's
//! and Qwen4-35B-A3B's register them; `serve`, and `prompt`, `chat` and
//! `bench` on the server's backend in-process, load those with them. Every
//! other runner of this build has none, and the registry's refusal is
//! printed before its model loads instead of after it.
//! `--lora-init-without-apply` alone registers nothing.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gufo_cli::lora::Lora;
use gufo_core::gguf::Gguf;
use gufo_core::text::TextModelRunner;
use gufo_core::text::lora::{TextAdapterKind, TextLoraFile, TextLoraOptions};
use gufo_serve::pool::{TextRunnerPool, TextRunnerRamCacheOptions};
use gufo_serve::scheduled_backend::ScheduledBackend;
use gufo_serve::scheduler::TextSchedulerPolicy;
use gufo_serve::text_lora::TextLoraRegistry;

use crate::exit::ExitCode;
use crate::host::text;
use crate::serve::{
    DenseQwen, Qwen4expLoad, context_of, dense_qwen_runner, flash_next_runner, qwen4_runner,
};
use crate::speculative::SpeculativeConfig;

/// The adapter files of `lora` in adapter ID order, with their scales and
/// kinds (`TextLoraOf`).
pub fn options(lora: &Lora) -> TextLoraOptions {
    TextLoraOptions {
        files: lora
            .files
            .iter()
            .map(|(path, scale, kind)| TextLoraFile {
                path: text(path),
                scale: *scale,
                kind: match kind {
                    1 => TextAdapterKind::SteeringAblation,
                    2 => TextAdapterKind::SteeringAddition,
                    _ => TextAdapterKind::Lora,
                },
            })
            .collect(),
        init_without_apply: lora.init_without_apply,
    }
}

/// Whether the model at `path` loads a runner with text adapters: Inkling
/// 2 Mini, Flash-Next, Qwen4-35B-A3B, or a `qwen35` GGUF (dense Qwen),
/// whose loader reports what it cannot run.
pub fn adapter_model(path: &str) -> bool {
    let model = Path::new(path);
    if gufo_inkling2::runner::supports(model)
        || gufo_qwen38_flash_next::runner::supports(model)
        || gufo_qwen4_35b_a3b::runner::supports(model)
    {
        return true;
    }
    let Ok(file) = gufo_hip::MappedFile::open(model) else {
        return false;
    };
    let Ok(gguf) = Gguf::parse(file.bytes()) else {
        return false;
    };
    gguf.string("general.architecture") == Some(b"qwen35")
}

/// The load error of `model` with adapters its runner does not register;
/// `None` without adapters or for a model whose runner has them.
pub fn refusal(model: &str, lora: &TextLoraOptions) -> Option<String> {
    let unsupported = lora.unsupported()?;
    if adapter_model(model) {
        return None;
    }
    Some(format!("Error loading model '{model}': {unsupported}"))
}

/// [`refusal`], printed, and its status.
pub fn refuse(model: &str, lora: &TextLoraOptions) -> Option<ExitCode> {
    eprintln!("{}", refusal(model, lora)?);
    Some(ExitCode::from(1))
}

/// What an adapted `prompt`, `chat` or `bench` loads: the model, its
/// context (zero: the native one), the drafter and the adapters.
pub struct AdaptedLoad<'a> {
    pub model: &'a str,
    pub max_context: u32,
    pub speculative: &'a SpeculativeConfig,
    pub vision_model: &'a str,
    pub lora: &'a TextLoraOptions,
}

/// The provider's draft limit for an adapted command (`speculative_defaults`
/// of the 27B, Flash-Next and Qwen4-35B-A3B: blocks of seven proposals), as
/// `serve` takes it.
const DRAFT_TOKENS: u32 = 7;

/// A command an adapted backend runs, whichever runner it holds.
pub trait OnBackend {
    fn run<R: TextModelRunner + 'static>(&self, backend: &ScheduledBackend<R>) -> ExitCode;
}

/// Runs `command` on the server's backend in-process with one session of
/// the model's runner and the adapters (`LoadBackend` of Gufo's
/// `runner_cli.cpp` with `options.lora`): requests apply the adapters'
/// default scales. Inkling 2 Mini, which runs there without adapters too,
/// loads through its own loader
/// ([`crate::prompt::inkling2::load_backend`]).
pub fn run_adapted(load: &AdaptedLoad<'_>, start: Instant, command: &impl OnBackend) -> ExitCode {
    let model = Path::new(load.model);
    if gufo_inkling2::runner::supports(model) {
        let backend = crate::prompt::inkling2::load_backend(
            load.model,
            load.max_context,
            load.vision_model,
            Ok(load.speculative.clone()),
            load.lora,
            start,
        );
        return run_loaded(backend, command);
    }
    let speculative = load.speculative.backend;
    let draft_model_path = load.speculative.draft_model_path.as_str();
    let qwen4exp = |max_context| Qwen4expLoad {
        model: load.model,
        max_context,
        speculative,
        draft_model_path,
        max_draft_tokens: DRAFT_TOKENS,
        min_draft_tokens: 1,
        vision_model: load.vision_model,
        enable_yarn: false,
    };
    if gufo_qwen38_flash_next::runner::supports(model) {
        return run_on(load, start, command, |max_context| {
            flash_next_runner(&qwen4exp(max_context), 1, false)
        });
    }
    if gufo_qwen4_35b_a3b::runner::supports(model) {
        return run_on(load, start, command, |max_context| {
            qwen4_runner(&qwen4exp(max_context), 1, false)
        });
    }
    run_on(load, start, command, |max_context| {
        dense_qwen_runner(
            &DenseQwen {
                model: load.model,
                max_context,
                speculative,
                draft_model_path,
                max_draft_tokens: DRAFT_TOKENS,
                min_draft_tokens: 1,
                vision_model: load.vision_model,
            },
            1,
            false,
        )
    })
}

/// [`run_adapted`] with the runner `runner` loads at the resolved context.
fn run_on<R: TextModelRunner + 'static>(
    load: &AdaptedLoad<'_>,
    start: Instant,
    command: &impl OnBackend,
    runner: impl FnOnce(u32) -> gufo_core::text::Result<R>,
) -> ExitCode {
    let loaded = (|| {
        let max_context = context_of(load.model, load.max_context)?;
        one_session_backend(runner(max_context)?, load.lora)
    })();
    run_loaded(crate::prompt::loom::loaded_backend(loaded, load.model, start), command)
}

/// `command` on the loaded backend; status 1 when it failed to load.
fn run_loaded<R: TextModelRunner + 'static>(
    backend: Option<ScheduledBackend<R>>,
    command: &impl OnBackend,
) -> ExitCode {
    match backend {
        Some(backend) => command.run(&backend),
        None => ExitCode::from(1),
    }
}

/// The server's backend with one session of `runner` (`LoadBackend`) and
/// the adapters of `lora`, if any, whose default scales requests apply.
pub fn one_session_backend<R: TextModelRunner + 'static>(
    runner: R,
    lora: &TextLoraOptions,
) -> gufo_core::text::Result<ScheduledBackend<R>> {
    crate::serve::record_device_arch();
    let registry = TextLoraRegistry::for_sessions(&runner, lora, 1)?;
    let pool = TextRunnerPool::with_ram_cache(
        Arc::new(runner),
        1,
        None,
        TextRunnerRamCacheOptions::default(),
    )?;
    let backend = ScheduledBackend::new(Arc::new(pool), TextSchedulerPolicy::default())?;
    Ok(match registry {
        Some(registry) => backend.with_text_lora(registry),
        None => backend,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, scale: f32, kind: TextAdapterKind) -> TextLoraFile {
        TextLoraFile { path: path.into(), scale, kind }
    }

    /// Every flag's files keep their order, scale and kind; the apply flag
    /// alone requests nothing.
    #[test]
    fn options_keep_order_scales_and_kinds() {
        let lora = Lora {
            files: vec![
                (b"a.gguf".to_vec(), 1.0, 0),
                (b"s.gguf".to_vec(), 0.5, 1),
                (b"t.gguf".to_vec(), -2.0, 2),
            ],
            init_without_apply: true,
        };
        let parsed = options(&lora);
        assert_eq!(
            parsed.files,
            [
                file("a.gguf", 1.0, TextAdapterKind::Lora),
                file("s.gguf", 0.5, TextAdapterKind::SteeringAblation),
                file("t.gguf", -2.0, TextAdapterKind::SteeringAddition),
            ]
        );
        assert!(parsed.init_without_apply);
        assert!(!options(&Lora { files: Vec::new(), init_without_apply: true }).requested());
    }

    /// A model no adapter runner loads refuses the first file by its kind.
    #[test]
    fn other_models_refuse_the_first_file() {
        let mut lora = TextLoraOptions::default();
        assert_eq!(refusal("m.gguf", &lora), None);
        lora.files.push(file("a.gguf", 1.0, TextAdapterKind::Lora));
        lora.files.push(file("b.gguf", 1.0, TextAdapterKind::SteeringAddition));
        assert_eq!(
            refusal("m.gguf", &lora).as_deref(),
            Some("Error loading model 'm.gguf': a.gguf: runner does not support text LoRA")
        );
        lora.files.swap(0, 1);
        assert_eq!(
            refusal("m.gguf", &lora).as_deref(),
            Some("Error loading model 'm.gguf': b.gguf: runner does not support steering vectors")
        );
    }
}
