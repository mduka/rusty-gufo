//! The control-vector reader's cases of `tests/runtime/lora/steering_test.cpp`
//! (Gufo #1978): accepted directions, normalization and refusals, with the
//! C++ messages.

use std::path::PathBuf;

use gufo_core::GgmlType;
use gufo_lora::fixture::{ControlDirection, TemporaryDirectory, write_control_vector};
use gufo_lora::steering::{SteeringMode, SteeringVector, read_steering_vector};

const HIDDEN: u64 = 8;
const LAYERS: u32 = 4;

struct Files {
    directory: TemporaryDirectory,
}

impl Files {
    fn new() -> Self {
        Self { directory: TemporaryDirectory::new("gufo-steering-test") }
    }

    /// `Write`: a control vector with the model hint "qwen4exp" unless
    /// another is given.
    fn write_with(
        &self,
        file: &str,
        directions: &[ControlDirection],
        architecture: &str,
        hint: Option<&str>,
    ) -> PathBuf {
        let path = self.directory.path().join(file);
        write_control_vector(&path, directions, architecture, hint, LAYERS);
        path
    }

    fn write(&self, file: &str, directions: &[ControlDirection]) -> PathBuf {
        self.write_with(file, directions, "controlvector", Some("qwen4exp"))
    }
}

fn direction(name: &str, values: Vec<f32>) -> ControlDirection {
    ControlDirection::new(name, values)
}

/// `Ramp`: `scale * (i + 1)` with alternating signs.
fn ramp(scale: f32) -> Vec<f32> {
    (0..HIDDEN as usize)
        .map(|i| scale * (i + 1) as f32 * if i % 2 == 1 { -1.0 } else { 1.0 })
        .collect()
}

fn read(path: &std::path::Path, architecture: &str, mode: SteeringMode) -> SteeringVector {
    read_steering_vector(path, architecture, HIDDEN, LAYERS, mode, usize::MAX)
        .unwrap_or_else(|error| panic!("{error}"))
}

/// `Rejects`: the refusal is exactly `why`, prefixed with the path.
fn rejects(path: PathBuf, why: &str, mode: SteeringMode) {
    match read_steering_vector(&path, "qwen4exp", HIDDEN, LAYERS, mode, usize::MAX) {
        Ok(_) => panic!("accepted {} (wanted {why})", path.display()),
        Err(error) => assert_eq!(error, format!("{}: {why}", path.display())),
    }
    std::fs::remove_file(path).expect("the refused file is removed");
}

#[test]
fn accepted_directions() {
    let files = Files::new();
    let path = files.write(
        "ok.gguf",
        &[
            direction("direction.3", ramp(3.0)),
            direction("direction.1", ramp(0.5)),
            direction("direction.2", vec![0.0; HIDDEN as usize]),
        ],
    );
    let ablation = read(&path, "qwen4exp", SteeringMode::Ablation);
    let addition = read(&path, "qwen4exp", SteeringMode::Addition);
    // Ascending layers, the all-zero direction left out with a warning.
    let layers: Vec<_> = ablation.layers.iter().map(|d| d.layer).collect();
    assert_eq!(layers, [1, 3]);
    assert_eq!(ablation.warnings, ["direction.2 is all zero and steers nothing"]);
    for d in &ablation.layers {
        let square: f64 = d.values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((square - 1.0).abs() < 1e-6, "{square}");
    }
    // Ablation divides in double: the exact unit direction rounded once.
    let square: f64 = ramp(3.0).iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let unit: Vec<f32> = ramp(3.0).iter().map(|&v| (f64::from(v) / square.sqrt()) as f32).collect();
    assert_eq!(ablation.layers[1].values, unit);
    // Addition keeps the file's values.
    assert_eq!(addition.layers[1].values, ramp(3.0));
    assert_eq!(addition.layers[0].values, ramp(0.5));
    // The kind is part of the fingerprint.
    assert_eq!(ablation.fingerprint.len(), 64);
    assert_ne!(ablation.fingerprint, addition.fingerprint);
    let again = read(&path, "qwen4exp", SteeringMode::Ablation);
    assert_eq!(again.fingerprint, ablation.fingerprint);
    // A mismatched hint loads with a warning.
    let other = read(&path, "inkling2", SteeringMode::Addition);
    assert_eq!(other.layers.len(), 2);
    assert_eq!(
        other.warnings,
        [
            "controlvector.model_hint qwen4exp differs from inkling2",
            "direction.2 is all zero and steers nothing"
        ]
    );
    // Without a hint there is nothing to compare.
    let unhinted = files.write_with(
        "unhinted.gguf",
        &[direction("direction.0", ramp(1.0))],
        "controlvector",
        None,
    );
    assert!(read(&unhinted, "inkling2", SteeringMode::Addition).warnings.is_empty());
    std::fs::remove_file(path).unwrap();

    // Subnormal directions normalize to finite unit vectors.
    let tiny = vec![f32::from_bits(1); HIDDEN as usize];
    let small = files.write("tiny.gguf", &[direction("direction.0", tiny)]);
    let unit = read(&small, "qwen4exp", SteeringMode::Ablation);
    for v in &unit.layers[0].values {
        assert!(v.is_finite() && (v - 1.0 / 8f32.sqrt()).abs() < 1e-6, "{v}");
    }
}

/// The fingerprint is the SHA-256 of the mode's tag and the file's GGUF
/// identity.
#[test]
fn the_fingerprint_names_mode_and_file() {
    use sha2::{Digest, Sha256};
    let files = Files::new();
    let path = files.write("ok.gguf", &[direction("direction.1", ramp(1.0))]);
    let identity = gufo_core::gguf_identity::identity_hex_of_bytes(&std::fs::read(&path).unwrap());
    for (mode, tag) in [
        (SteeringMode::Ablation, "gufo-steering-ablation-v1:"),
        (SteeringMode::Addition, "gufo-steering-addition-v1:"),
    ] {
        let expected: String = Sha256::digest(format!("{tag}{identity}").as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(read(&path, "qwen4exp", mode).fingerprint, expected);
    }
}

#[test]
fn refusals() {
    let files = Files::new();
    let ablation = SteeringMode::Ablation;
    let addition = SteeringMode::Addition;
    rejects(
        files.write_with(
            "arch.gguf",
            &[direction("direction.1", ramp(1.0))],
            "qwen4exp",
            Some("qwen4exp"),
        ),
        "general.architecture must be controlvector",
        ablation,
    );
    rejects(
        files.write("width.gguf", &[direction("direction.1", vec![1.0; 7])]),
        "direction.1 must hold the hidden width 8",
        ablation,
    );
    rejects(
        files.write("layer.gguf", &[direction("direction.4", ramp(1.0))]),
        "direction.4 exceeds the model's 4 layers",
        ablation,
    );
    rejects(
        files.write("name.gguf", &[direction("direction.01", ramp(1.0))]),
        "direction.01 is not a direction.N tensor",
        ablation,
    );
    rejects(
        files.write("other.gguf", &[direction("steer.1", ramp(1.0))]),
        "steer.1 is not a direction.N tensor",
        ablation,
    );
    let mut bad = ramp(1.0);
    bad[3] = f32::NAN;
    rejects(
        files.write("nan.gguf", &[direction("direction.1", bad.clone())]),
        "direction.1 contains a nonfinite value",
        ablation,
    );
    bad[3] = f32::INFINITY;
    rejects(
        files.write("inf.gguf", &[direction("direction.1", bad)]),
        "direction.1 contains a nonfinite value",
        addition,
    );
    rejects(
        files.write("zero.gguf", &[direction("direction.1", vec![0.0; HIDDEN as usize])]),
        "no nonzero direction.N tensor",
        ablation,
    );
    rejects(
        files.write(
            "f16.gguf",
            &[ControlDirection { ty: GgmlType::F16, ..direction("direction.1", ramp(1.0)) }],
        ),
        "direction.1 must be F32",
        ablation,
    );
    // Addition keeps the vector, so its norm must stay in float32 range.
    rejects(
        files.write("huge.gguf", &[direction("direction.1", vec![f32::MAX; HIDDEN as usize])]),
        "direction.1 norm exceeds float32 range",
        addition,
    );
    // Ablation keeps only the unit direction.
    let huge =
        files.write("huge.gguf", &[direction("direction.1", vec![f32::MAX; HIDDEN as usize])]);
    let unit = read(&huge, "qwen4exp", ablation);
    assert!(unit.layers[0].values.iter().all(|&v| (v - 1.0 / 8f32.sqrt()).abs() < 1e-6));
    rejects(
        files.write(
            "twice.gguf",
            &[direction("direction.1", ramp(1.0)), direction("direction.1", ramp(2.0))],
        ),
        "Duplicate GGUF tensor name: direction.1",
        ablation,
    );
    rejects(files.write("empty.gguf", &[]), "no nonzero direction.N tensor", ablation);
}

#[test]
fn the_staging_budget_bounds_file_descriptors_and_directions() {
    let files = Files::new();
    let path = files.write(
        "ok.gguf",
        &[direction("direction.1", ramp(1.0)), direction("direction.2", ramp(2.0))],
    );
    let size = std::fs::metadata(&path).unwrap().len() as usize;
    let bytes = std::fs::read(&path).unwrap();
    let mut allowance = usize::MAX;
    gufo_core::gguf::Gguf::parse_single_file(&bytes, &mut allowance).unwrap();
    let descriptors = usize::MAX - allowance;
    let at = |budget: usize| {
        read_steering_vector(&path, "qwen4exp", HIDDEN, LAYERS, SteeringMode::Addition, budget)
    };
    let refused = |budget: usize, why: &str| {
        assert_eq!(at(budget).unwrap_err(), format!("{}: {why}", path.display()));
    };
    let floats = 4 * HIDDEN as usize;
    assert_eq!(at(size + descriptors + 2 * floats).unwrap().layers.len(), 2);
    refused(
        size + descriptors + 2 * floats - 1,
        "direction.2 exceeds available FP32 staging memory",
    );
    refused(size + descriptors + floats - 1, "direction.1 exceeds available FP32 staging memory");
    refused(
        size + descriptors - 1,
        &format!(
            "GGUF metadata and tensor index exceed the header limit of {} bytes",
            descriptors - 1
        ),
    );
    refused(size - 1, "file exceeds available registration staging memory");
    let missing = files.directory.path().join("missing.gguf");
    assert_eq!(
        read_steering_vector(
            &missing,
            "qwen4exp",
            HIDDEN,
            LAYERS,
            SteeringMode::Addition,
            usize::MAX
        )
        .unwrap_err(),
        format!("{}: cannot read steering vector file size", missing.display())
    );
}
