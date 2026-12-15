//! The text adapters of `--lora` and `--lora-scaled` (Gufo #1536). No runner
//! of this build registers text adapters, so a command line that names one
//! fails to load as Gufo's `TextLoraRegistry` fails it for a runner without
//! the capability, with the same message and status; it fails before the
//! model loads instead of after it. `--lora-init-without-apply` alone
//! registers nothing.

use gufo_cli::lora::Lora;

use crate::exit::ExitCode;
use crate::host::text;

/// The adapter files of `lora`, in adapter ID order.
pub fn adapter_paths(lora: &Lora) -> Vec<String> {
    lora.files.iter().map(|(path, _)| text(path)).collect()
}

/// The load error of `model` with `adapters`; `None` without adapters.
pub fn refusal(model: &str, adapters: &[String]) -> Option<String> {
    let path = adapters.first()?;
    Some(format!("Error loading model '{model}': {path}: runner does not support text LoRA"))
}

/// The load error of `model` with `lora`'s adapters, printed, and its
/// status; `None` without adapters.
pub fn refuse(model: &str, lora: &Lora) -> Option<ExitCode> {
    eprintln!("{}", refusal(model, &adapter_paths(lora))?);
    Some(ExitCode::from(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first adapter is refused, as the registry refuses it.
    #[test]
    fn the_first_adapter_is_refused() {
        assert_eq!(refusal("m.gguf", &[]), None);
        let adapters = ["a.gguf".to_owned(), "b.gguf".to_owned()];
        assert_eq!(
            refusal("m.gguf", &adapters).as_deref(),
            Some("Error loading model 'm.gguf': a.gguf: runner does not support text LoRA")
        );
    }
}
