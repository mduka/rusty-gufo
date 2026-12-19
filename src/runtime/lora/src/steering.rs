//! llama.cpp control-vector GGUFs as steering vectors (Gufo #1978,
//! `src/runtime/lora/steering.cpp`).

use std::path::Path;

use gufo_core::GgmlType;
use gufo_core::gguf::Gguf;
use gufo_core::gguf_identity::identity_hex_of_bytes;
use sha2::{Digest, Sha256};

use crate::text_adapter::read_file;

/// What a steering vector does to its layers' residual writes
/// (`SteeringMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteeringMode {
    Ablation,
    Addition,
}

/// One layer's direction (`SteeringDirection`): ablation keeps the unit
/// direction, addition the file's vector unchanged, as llama.cpp adds it.
#[derive(Debug, Clone, PartialEq)]
pub struct SteeringDirection {
    pub layer: u32,
    pub values: Vec<f32>,
}

/// A read control vector (`SteeringVector`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SteeringVector {
    /// Lowercase SHA-256 hex of the mode and the file's GGUF identity.
    pub fingerprint: String,
    /// Ascending layers; all-zero tensors are left out.
    pub layers: Vec<SteeringDirection>,
    /// Nonfatal findings for the host log.
    pub warnings: Vec<String>,
}

/// `sizeof(float)`.
const FLOAT_BYTES: usize = 4;

/// The layer of `direction.N` with a canonical decimal `N` that fits in
/// 32 bits (`DirectionLayer`).
fn direction_layer(name: &str) -> Option<u32> {
    let digits = name.strip_prefix("direction.")?;
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    digits.parse().ok()
}

/// Reads the control vector at `path` (`ReadSteeringVector`): a llama.cpp
/// control-vector GGUF (`general.architecture` = "controlvector",
/// `direction.N` F32 tensors of the hidden width). Direction N steers the
/// residual writes of layer N, so N must be below `layers`. Refuses a wrong
/// type or width, nonfinite values and, for addition, a direction whose norm
/// overflows float32; warns on a `controlvector.model_hint` other than
/// `architecture`. The error is the C++ message, prefixed with the path.
pub fn read_steering_vector(
    path: &Path,
    architecture: &str,
    hidden: u64,
    layers: u32,
    mode: SteeringMode,
    staging_budget: usize,
) -> Result<SteeringVector, String> {
    read(path, architecture, hidden, layers, mode, staging_budget)
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn read(
    path: &Path,
    architecture: &str,
    hidden: u64,
    layers: u32,
    mode: SteeringMode,
    mut staging_budget: usize,
) -> Result<SteeringVector, String> {
    // Hashing and the copied directions observe the same bytes.
    let bytes = read_file(path, &mut staging_budget, "steering vector")?;
    let reader = Gguf::parse_single_file(&bytes, &mut staging_budget)?;
    if reader.string("general.architecture") != Some(b"controlvector".as_slice()) {
        return Err("general.architecture must be controlvector".into());
    }
    let mut result = SteeringVector::default();
    if let Some(hint) = reader.string("controlvector.model_hint")
        && hint != architecture.as_bytes()
    {
        result.warnings.push(format!(
            "controlvector.model_hint {} differs from {architecture}",
            String::from_utf8_lossy(hint)
        ));
    }
    let mut seen = vec![false; layers as usize];
    for info in reader.tensors() {
        let name = info.name;
        let Some(layer) = direction_layer(name) else {
            return Err(format!("{name} is not a direction.N tensor"));
        };
        if layer >= layers {
            return Err(format!("{name} exceeds the model's {layers} layers"));
        }
        if std::mem::replace(&mut seen[layer as usize], true) {
            return Err(format!("{name} is duplicated"));
        }
        if info.ty != GgmlType::F32 {
            return Err(format!("{name} must be F32"));
        }
        if info.dims.len() != 1 || info.dims[0] != hidden {
            return Err(format!("{name} must hold the hidden width {hidden}"));
        }
        if hidden.checked_mul(FLOAT_BYTES as u64) != Some(info.bytes as u64) {
            return Err(format!("{name} has an invalid byte extent"));
        }
        if hidden > (staging_budget / FLOAT_BYTES) as u64 {
            return Err(format!("{name} exceeds available FP32 staging memory"));
        }
        staging_budget -= hidden as usize * FLOAT_BYTES;
        // Tensor alignment is the file's: each value comes from its bytes.
        let mut values: Vec<f32> = bytes[info.offset..info.offset + info.bytes]
            .as_chunks::<FLOAT_BYTES>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        let mut square = 0.0f64;
        for &v in &values {
            if !v.is_finite() {
                return Err(format!("{name} contains a nonfinite value"));
            }
            square += f64::from(v) * f64::from(v);
        }
        if square == 0.0 {
            result.warnings.push(format!("{name} is all zero and steers nothing"));
            continue;
        }
        match mode {
            SteeringMode::Ablation => {
                // Divide in double so subnormal directions normalize to finite
                // values.
                let norm = square.sqrt();
                for v in &mut values {
                    *v = (f64::from(*v) / norm) as f32;
                }
            }
            SteeringMode::Addition => {
                // A sum of finite squares is never NaN.
                if square.sqrt() > f64::from(f32::MAX) {
                    return Err(format!("{name} norm exceeds float32 range"));
                }
            }
        }
        result.layers.push(SteeringDirection { layer, values });
    }
    if result.layers.is_empty() {
        return Err("no nonzero direction.N tensor".into());
    }
    result.layers.sort_by_key(|direction| direction.layer);
    let tag = match mode {
        SteeringMode::Ablation => "gufo-steering-ablation-v1:",
        SteeringMode::Addition => "gufo-steering-addition-v1:",
    };
    let identity = tag.to_owned() + &identity_hex_of_bytes(&bytes);
    result.fingerprint =
        Sha256::digest(identity.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direction_names_are_canonical() {
        assert_eq!(direction_layer("direction.0"), Some(0));
        assert_eq!(direction_layer("direction.17"), Some(17));
        assert_eq!(direction_layer("direction.4294967295"), Some(u32::MAX));
        for name in [
            "direction.",
            "direction.01",
            "direction.00",
            "direction.+1",
            "direction.-1",
            "direction.1a",
            "direction.4294967296",
            "Direction.1",
            "steer.1",
        ] {
            assert_eq!(direction_layer(name), None, "{name}");
        }
    }
}
