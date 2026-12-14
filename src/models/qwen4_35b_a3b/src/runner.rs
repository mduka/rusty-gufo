//! The serving options of Qwen4-35B-A3B and what claims its artifacts
//! (`ProbeQwen4`, `probe.cpp`); the `qwen4exp` engine's runner loads them
//! ([`gufo_qwen4exp::runner`]).

use std::path::{Path, PathBuf};

use gufo_core::gguf::Gguf;
use gufo_formats::GgmlType;
use gufo_qwen4exp::model_traits::ModelTraits;
pub use gufo_qwen4exp::runner::*;
use gufo_qwen4exp::weights::GgufFiles;

/// The stream width of Qwen4-35B-A3B; Qwen3.8-Flash-Next shares the
/// `qwen4exp` architecture at 2,560.
const HIDDEN_SIZE: u32 = 2048;

/// The routed expert formats the trunk may carry (`ProbeQwen4Gguf`).
const EXPERT_FORMATS: [GgmlType; 5] =
    [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q5_1, GgmlType::Q8_0];

/// Whether the parsed shards of a GGUF are a Qwen4-35B-A3B `qwen4exp`
/// artifact (a 2048-wide stream) whose trunk experts this engine loads
/// (`ProbeQwen4Gguf`); its chat template is checked when the model loads.
fn probe(shards: &[Gguf<'_>]) -> bool {
    let Some(first) = shards.first() else {
        return false;
    };
    // Qwen3.8 Flash-Next shares the `qwen4exp` architecture at a 2560-wide
    // stream; this engine runs only Qwen4-35B-A3B's 2048-wide one.
    if first.string("general.architecture") != Some(b"qwen4exp")
        || first.u32("qwen4exp.embedding_length") != Some(HIDDEN_SIZE)
    {
        return false;
    }
    let Some(block_count) = first.u32("qwen4exp.block_count") else {
        return false;
    };
    let nextn_layers = first.u32("qwen4exp.nextn_predict_layers").unwrap_or(0);
    if nextn_layers >= block_count {
        return false;
    }
    let trunk_layers = block_count - nextn_layers;
    // Only the canonical weights the trunk binds: appended MTP layers and
    // unrelated tensors are not loaded as part of it.
    shards.iter().flat_map(|gguf| gguf.tensors()).all(|tensor| {
        let Some(rest) = tensor.name.strip_prefix("blk.") else {
            return true;
        };
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let (number, name) = rest.split_at(digits);
        let Ok(layer) = number.parse::<u32>() else {
            return true;
        };
        if layer >= trunk_layers || (number.len() > 1 && number.starts_with('0')) {
            return true;
        }
        if !matches!(
            name,
            ".ffn_gate_exps.weight" | ".ffn_up_exps.weight" | ".ffn_down_exps.weight"
        ) {
            return true;
        }
        EXPERT_FORMATS.contains(&tensor.ty)
    })
}

/// Whether the model at `path` (all its shards) is a Qwen4-35B-A3B artifact
/// this engine runs (`ProbeQwen4`).
pub fn supports(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    GgufFiles::open(path).is_ok_and(|files| files.parse().is_ok_and(|shards| probe(&shards)))
}

/// The MTP block to load ([`ModelTraits::resolve_mtp_path`]): `requested`
/// (a sidecar) when set, else the model file itself when it carries its
/// `nextn` block, else none.
pub fn resolve_mtp_path(model_path: &Path, requested: Option<&Path>) -> Option<PathBuf> {
    crate::TRAITS.resolve_mtp_path(model_path, requested)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A metadata-only fixture plus one trunk expert tensor of `ty`
    /// (`tests/probe_test.cpp`).
    fn fixture(width: u32, ty: GgmlType, architecture: &str) -> Vec<u8> {
        let text = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        text(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes());
        text(&mut b, architecture);
        for (key, value) in [
            ("qwen4exp.block_count", 41u32),
            ("qwen4exp.nextn_predict_layers", 1),
            ("qwen4exp.embedding_length", width),
        ] {
            text(&mut b, key);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&value.to_le_bytes());
        }
        text(&mut b, "blk.39.ffn_down_exps.weight");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&256u64.to_le_bytes());
        b.extend_from_slice(&ty.id().to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 2048, 0);
        b
    }

    fn claims(width: u32, ty: GgmlType, architecture: &str) -> bool {
        let bytes = fixture(width, ty, architecture);
        probe(&[Gguf::parse(&bytes).unwrap()])
    }

    /// The provider claims only its own `qwen4exp` geometry: a 2560-wide
    /// Qwen3.8 Flash-Next GGUF of the same architecture stays with that
    /// model's engine (`probe_test.cpp`).
    #[test]
    fn only_the_2048_wide_geometry_is_claimed() {
        for ty in [GgmlType::Q5K, GgmlType::Q6K] {
            assert!(claims(2048, ty, "qwen4exp"), "the 2048-wide geometry is claimed");
            assert!(!claims(2560, ty, "qwen4exp"), "Flash-Next's geometry is left to its engine");
        }
        assert!(!claims(2048, GgmlType::Iq4Xs, "qwen4exp"), "an expert format it cannot load");
        assert!(!claims(2048, GgmlType::Q5K, "qwen35"), "another architecture");
        if let Some(path) = std::env::var_os("GUFO_QWEN4_GGUF") {
            assert!(supports(Path::new(&path)), "the Qwen4-35B-A3B GGUF is claimed");
        }
    }
}
