//! Request-scoped text adapters (Gufo #1536, #1978): the optional text-runner
//! capability of `src/ext/text.hpp` (`TextLoraCapability` and its types) and
//! the HIP-free parts of `src/runtime/lora` the host and the prompt cache
//! read (`kTextLoraMaxRank`, `TextLoraMultiplier`, `LoraNumerics`,
//! `PlanTags`). A runner that does not offer the capability keeps its
//! behaviour, and the host refuses adapter files for it.

use std::any::Any;
use std::sync::Arc;

use super::{Error, Result};

/// Largest rank a pair may have (`kTextLoraMaxRank`); the device kernels
/// accept the same.
pub const TEXT_LORA_MAX_RANK: u32 = 512;

/// One entry of a request's or the defaults' adapter list
/// (`TextLoraScale`): a registered adapter ID and its scale. Scales compare
/// by their bits: the host admits only finite scales and drops zero ones.
#[derive(Debug, Clone, Copy)]
pub struct TextLoraScale {
    pub id: usize,
    pub scale: f32,
}

impl PartialEq for TextLoraScale {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.scale.to_bits() == other.scale.to_bits()
    }
}

impl Eq for TextLoraScale {}

/// What a registered request adapter does (`TextAdapterKind`). Steering
/// vectors are llama.cpp control-vector GGUFs applied to the selected
/// layers' residual writes: ablation removes the component along each
/// layer's unit direction, `w <- w - s*(w.v)*v`, and addition adds the
/// scaled vector to the layer's output write, `w <- w + s*v`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TextAdapterKind {
    #[default]
    Lora,
    SteeringAblation,
    SteeringAddition,
}

/// One adapter file of the command line (`TextLoraFile`).
#[derive(Debug, Clone, PartialEq)]
pub struct TextLoraFile {
    pub path: String,
    pub scale: f32,
    pub kind: TextAdapterKind,
}

/// The adapter files of `--lora`, `--lora-scaled`, `--steering-ablation`
/// and `--steering-addition` in the order given, and
/// `--lora-init-without-apply` (`TextLoraOptions`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextLoraOptions {
    pub files: Vec<TextLoraFile>,
    pub init_without_apply: bool,
}

impl TextLoraOptions {
    /// Adapters to register. The flag alone registers none, as in
    /// llama-server.
    pub fn requested(&self) -> bool {
        !self.files.is_empty()
    }

    /// The load error of a runner without the capability
    /// (`TextLoraRegistry`): the first file, by its kind.
    pub fn unsupported(&self) -> Option<String> {
        let first = self.files.first()?;
        Some(format!(
            "{}: runner does not support {}",
            first.path,
            match first.kind {
                TextAdapterKind::Lora => "text LoRA",
                _ => "steering vectors",
            }
        ))
    }
}

/// The refusal of a control vector at `path` by a runner that registers
/// LoRA adapters only.
pub fn unsupported_steering(path: &str) -> Error {
    Error::invalid(format!("{path}: runner does not support steering vectors"))
}

/// Which arithmetic a registration's pairs can use (`LoraNumerics`): only
/// registered pairs decide it, so the HIP-free prompt cache reads it from
/// the handle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoraNumerics {
    #[default]
    Factors,
    DenseTile,
    IndexedTile,
}

/// Provider-owned allocations of one registration (`TextLoraHandle`);
/// dropping the last reference releases them, an unsuccessful registration
/// too.
pub trait TextLoraHandle: Any + Send + Sync {
    /// The arithmetic its pairs select (`DeviceLoraHandle::numerics`).
    fn numerics(&self) -> LoraNumerics {
        LoraNumerics::Factors
    }

    /// For providers that downcast their own handles.
    fn as_any(&self) -> &dyn Any;
}

/// A registered adapter (`TextLoraRegistration`).
#[derive(Clone)]
pub struct TextLoraRegistration {
    pub handle: Arc<dyn TextLoraHandle>,
    /// Lowercase `GgufIdentityHex` of the read file (a steering vector's is
    /// its mode's), stable across path changes.
    pub fingerprint: String,
    pub task_name: String,
    pub prompt_prefix: String,
    pub alpha: f32,
    /// LoRA ranks in pair order; empty for a steering vector.
    pub ranks: Vec<u32>,
    pub kind: TextAdapterKind,
    /// Nonfatal registration findings for the host log, such as a steering
    /// vector's mismatched model hint.
    pub warnings: Vec<String>,
}

/// One selected adapter (`TextLoraTerm`).
#[derive(Clone)]
pub struct TextLoraTerm {
    pub handle: Arc<dyn TextLoraHandle>,
    /// A steering vector's coefficient s.
    pub scale: f32,
    /// In the registration's pair order; empty for a steering vector.
    pub multipliers: Vec<f32>,
}

/// The adapters a request runs, in registration order
/// (`TextLoraSelection`).
pub type TextLoraSelection = Vec<TextLoraTerm>;

/// The cache and snapshot tags of a selection's arithmetic (`LoraTags`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoraTags {
    pub cache: &'static str,
    pub snapshot: &'static str,
}

/// The tags of `terms` (`PlanTags`): steering terms have no multipliers,
/// and with no factors the original cache tag and the unprefixed snapshot
/// digest stay.
pub fn plan_tags(terms: &[TextLoraTerm]) -> LoraTags {
    if terms.iter().all(|term| term.multipliers.is_empty()) {
        return LoraTags { cache: "gufo-text-lora-fp32-v1", snapshot: "" };
    }
    match terms.iter().map(|term| term.handle.numerics()).max().unwrap_or_default() {
        LoraNumerics::IndexedTile => {
            LoraTags { cache: "gufo-text-lora-f16-v3", snapshot: "gufo-device-lora-f16-v3" }
        }
        LoraNumerics::DenseTile => {
            LoraTags { cache: "gufo-text-lora-f16-v2", snapshot: "gufo-device-lora-f16-v2" }
        }
        LoraNumerics::Factors => {
            LoraTags { cache: "gufo-text-lora-f16-v1", snapshot: "gufo-device-lora-f16-v1" }
        }
    }
}

/// The effective FP32 multiplier of a selected (nonzero) scale and a bound
/// rank (`TextLoraMultiplier`): `scale * alpha / rank`, or `scale` without
/// an alpha. The float product is exact in double; the range is checked
/// after the division.
pub fn text_lora_multiplier(scale: f32, alpha: f32, rank: u32) -> Result<f32> {
    let exact = if alpha == 0.0 {
        f64::from(scale)
    } else {
        f64::from(scale) * f64::from(alpha) / f64::from(rank)
    };
    // NaN fails as well.
    if exact.is_nan() || exact.abs() > f64::from(f32::MAX) {
        return Err(Error::invalid("effective multiplier exceeds float32 range"));
    }
    let multiplier = exact as f32;
    if multiplier == 0.0 {
        return Err(Error::invalid("effective multiplier rounds to zero in float32"));
    }
    Ok(multiplier)
}

/// The optional text-runner capability for GGUF adapters
/// (`TextLoraCapability`), over the runner's state type `S`.
pub trait TextLoraCapability<S>: Send + Sync {
    /// Validates, allocates and accounts for the factors before sessions
    /// are fitted.
    fn register(&self, path: &str) -> Result<TextLoraRegistration>;

    /// Validates and uploads a steering vector of a kind other than
    /// [`TextAdapterKind::Lora`]. Its terms join the same selections,
    /// install and cache identity as LoRA terms. The default rejects
    /// steering.
    fn register_steering(&self, path: &str, kind: TextAdapterKind) -> Result<TextLoraRegistration> {
        let _ = kind;
        Err(unsupported_steering(path))
    }

    /// `None` selects stock. The state keeps the selection alive through
    /// its executions. A changed selection invalidates a populated
    /// continuation, so the host replays the prompt; equivalent ordered
    /// factors and coefficients keep the frontier, a restored one too. An
    /// update that produces nonfinite logits fails the execution, so the
    /// host invalidates the state before its next acquisition.
    fn install(&self, state: &mut S, selection: Option<Arc<TextLoraSelection>>) -> Result<()>;

    /// Fits session resources once every registration and the defaults
    /// validated, before the pool reads the resource claim or allocates a
    /// slot.
    fn finalize_registration(&self, sessions: usize) -> Result<()> {
        let _ = sessions;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Handle(LoraNumerics);

    impl TextLoraHandle for Handle {
        fn numerics(&self) -> LoraNumerics {
            self.0
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn term(numerics: LoraNumerics, multipliers: &[f32]) -> TextLoraTerm {
        TextLoraTerm {
            handle: Arc::new(Handle(numerics)),
            scale: 1.0,
            multipliers: multipliers.to_vec(),
        }
    }

    #[test]
    fn multipliers_are_exact_in_double_and_checked_in_float() {
        assert_eq!(text_lora_multiplier(0.5, 16.0, 8).unwrap(), 1.0);
        assert_eq!(text_lora_multiplier(-2.0, 0.0, 64).unwrap(), -2.0);
        let message = |r: Result<f32>| r.unwrap_err().message().to_owned();
        assert_eq!(
            message(text_lora_multiplier(f32::MAX, 4.0, 1)),
            "effective multiplier exceeds float32 range"
        );
        assert_eq!(
            message(text_lora_multiplier(f32::MIN_POSITIVE * 1e-6, 1e-10, 512)),
            "effective multiplier rounds to zero in float32"
        );
    }

    #[test]
    fn tags_follow_the_widest_arithmetic_and_steering_keeps_the_original() {
        let steering = term(LoraNumerics::Factors, &[]);
        assert_eq!(plan_tags(std::slice::from_ref(&steering)).cache, "gufo-text-lora-fp32-v1");
        assert_eq!(plan_tags(std::slice::from_ref(&steering)).snapshot, "");
        let factors = term(LoraNumerics::Factors, &[1.0]);
        assert_eq!(plan_tags(&[factors.clone(), steering]).cache, "gufo-text-lora-f16-v1");
        let dense = term(LoraNumerics::DenseTile, &[1.0]);
        assert_eq!(
            plan_tags(&[factors.clone(), dense.clone()]).snapshot,
            "gufo-device-lora-f16-v2"
        );
        let indexed = term(LoraNumerics::IndexedTile, &[1.0]);
        assert_eq!(plan_tags(&[dense, indexed, factors]).cache, "gufo-text-lora-f16-v3");
    }

    #[test]
    fn the_refusal_names_the_first_file_by_its_kind() {
        let file = |path: &str, kind| TextLoraFile { path: path.into(), scale: 1.0, kind };
        let mut options = TextLoraOptions::default();
        assert_eq!(options.unsupported(), None);
        options.files.push(file("s.gguf", TextAdapterKind::SteeringAddition));
        options.files.push(file("a.gguf", TextAdapterKind::Lora));
        assert_eq!(
            options.unsupported().unwrap(),
            "s.gguf: runner does not support steering vectors"
        );
        options.files.swap(0, 1);
        assert_eq!(options.unsupported().unwrap(), "a.gguf: runner does not support text LoRA");
    }
}
