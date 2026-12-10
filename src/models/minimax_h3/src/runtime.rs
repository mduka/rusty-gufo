//! The model inventory: the model root checked against the source manifest
//! ([`crate::SOURCE_MANIFEST`]), tensor descriptors and dtypes, the tensor
//! phases (`TensorPhase`), load options, cancellation (`CancellationToken`,
//! a check the caller passes in, without Gufo's 10 ms polling thread) and the
//! runtime telemetry.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/runtime.cpp` and
//! `runtime.hpp` (without the residency part, see [`crate::residency`]);
//! `json.cpp` and `json.hpp` are replaced by `gufo-json`.
//!
//! Owner: WP1 (host foundation); S1 adds the shared types and signatures.
//! The crate's error type, [`CancelCheck`] and the dtype, phase and mode
//! names are S1's.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use gufo_json::{Limits, Value};
use sha2::{Digest, Sha256};

/// The crate's error: Gufo's error string (`std::string* error`) with the
/// kind that decides a request's status (invalid arguments are the
/// request's fault, everything else the model's).
pub use gufo_core::text::{Error, ErrorKind};

/// The crate's results.
pub type Result<T> = std::result::Result<T, Error>;

/// A failed HIP or BLAS step as Gufo words it (`HipError(operation,
/// status)`): `"<operation>: <error>"`, a runtime error.
pub fn hip_error(operation: &str, error: impl fmt::Display) -> Error {
    Error::runtime(format!("{operation}: {error}"))
}

/// Gufo's `CancellationToken` (`const CancellationToken*`, null for none):
/// the caller's check itself, polled where Gufo reads the token. Gufo's
/// provider bridges the host's check into a token with a thread that polls
/// it every 10 ms; here the model polls the check, so no thread wakes the
/// CPU while the GPU works. `Sync`, so helper threads a component scopes
/// (the prompt encoder's prefetch) poll it too.
#[derive(Clone, Copy, Default)]
pub struct CancelCheck<'a> {
    check: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl<'a> CancelCheck<'a> {
    /// No cancellation (a null token).
    pub const NONE: CancelCheck<'static> = CancelCheck { check: None };

    pub fn new(check: &'a (dyn Fn() -> bool + Sync)) -> Self {
        Self { check: Some(check) }
    }

    /// `IsCancelled(cancellation)`: whether the caller asked to stop.
    pub fn is_cancelled(&self) -> bool {
        self.check.is_some_and(|check| check())
    }
}

impl fmt::Debug for CancelCheck<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelCheck").field("set", &self.check.is_some()).finish()
    }
}

/// A tensor's element type (`DType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    BFloat16,
    Float32,
    Int32,
}

impl DType {
    /// `ToString(DType)`: the safetensors spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::BFloat16 => "BF16",
            Self::Float32 => "F32",
            Self::Int32 => "I32",
        }
    }

    /// `DTypeSize`: bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::BFloat16 => 2,
            Self::Float32 | Self::Int32 => 4,
        }
    }
}

/// The pipeline phase a tensor belongs to (`Phase`); a phase's tensors are
/// resident together and released together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    PromptEncoder,
    AdaLnPrecompute,
    DitCore,
    VisualVae,
    AudioVae,
}

impl Phase {
    /// `ToString(Phase)`.
    pub fn name(self) -> &'static str {
        match self {
            Self::PromptEncoder => "prompt-encoder",
            Self::AdaLnPrecompute => "adaln-precompute",
            Self::DitCore => "dit-core",
            Self::VisualVae => "visual-vae",
            Self::AudioVae => "audio-vae",
        }
    }
}

/// Where a phase's weights live (`ResidencyMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ResidencyMode {
    /// Copied into device memory (`DefaultResidencyMode`).
    #[default]
    DeviceCopy,
    /// The shards' read-only mapping, registered with the device.
    MappedReadOnly,
}

impl ResidencyMode {
    /// `ToString(ResidencyMode)`.
    pub fn name(self) -> &'static str {
        match self {
            Self::DeviceCopy => "device-copy",
            Self::MappedReadOnly => "mapped-read-only",
        }
    }
}

/// One tensor of the checkpoint (`TensorDescriptor`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    /// The checkpoint directory it belongs to (`text_encoder`,
    /// `transformer`, `video_vae`, `audio_vae`).
    pub component: String,
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// The shard, relative to the model root.
    pub shard: PathBuf,
    /// The payload's offset in the shard file.
    pub file_offset: u64,
    pub payload_bytes: u64,
    pub phase: Phase,
}

/// One safetensors shard (`ShardDescriptor`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShardDescriptor {
    pub relative_path: PathBuf,
    pub file_bytes: u64,
    pub payload_offset: u64,
    pub tensor_count: usize,
}

/// What inspecting a model root read (`InspectionTelemetry`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InspectionTelemetry {
    pub json_bytes_read: u64,
    pub safetensors_header_bytes_read: u64,
    pub payload_bytes_read: u64,
    pub mapped_bytes: u64,
    pub device_bytes: u64,
}

/// `InspectionOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InspectionOptions {
    /// The source manifest must be Gufo's pinned FL2VA manifest.
    pub require_pinned_manifest: bool,
}

impl Default for InspectionOptions {
    fn default() -> Self {
        Self { require_pinned_manifest: true }
    }
}

/// The checked model root (`ModelInventory`): every tensor with its shard,
/// dtype, shape, byte range and phase.
#[derive(Debug, Clone, Default)]
pub struct ModelInventory {
    model_root: PathBuf,
    tensors: Vec<TensorDescriptor>,
    shards: Vec<ShardDescriptor>,
    tensor_index: HashMap<String, usize>,
    telemetry: InspectionTelemetry,
}

impl ModelInventory {
    /// Checks `model_root` against the source manifest (`Inspect`):
    /// `source_manifest` names a manifest file, `None` selects the embedded
    /// [`crate::SOURCE_MANIFEST`].
    pub fn inspect(
        model_root: &Path,
        source_manifest: Option<&Path>,
        options: &InspectionOptions,
    ) -> Result<Self> {
        inspect(model_root, source_manifest, options).map_err(|error| {
            Error::runtime(format!("MiniMax H3 inspection failed: {}", error.message()))
        })
    }

    pub fn model_root(&self) -> &Path {
        &self.model_root
    }

    pub fn tensors(&self) -> &[TensorDescriptor] {
        &self.tensors
    }

    pub fn shards(&self) -> &[ShardDescriptor] {
        &self.shards
    }

    pub fn telemetry(&self) -> &InspectionTelemetry {
        &self.telemetry
    }

    /// `FindTensor`.
    pub fn find_tensor(&self, name: &str) -> Option<&TensorDescriptor> {
        self.tensor_index.get(name).map(|&index| &self.tensors[index])
    }

    /// `TensorsForPhase`, in inventory order.
    pub fn tensors_for_phase(&self, phase: Phase) -> Vec<&TensorDescriptor> {
        self.tensors.iter().filter(|tensor| tensor.phase == phase).collect()
    }

    /// The indices in [`ModelInventory::tensors`] of a phase's tensors, in
    /// inventory order.
    pub(crate) fn phase_tensor_indices(&self, phase: Phase) -> Vec<usize> {
        (0..self.tensors.len()).filter(|&index| self.tensors[index].phase == phase).collect()
    }
}

/// `kManifestSchema`, `kModelKind`, `kRevision`: the identity of the pinned
/// checkpoint.
const MANIFEST_SCHEMA: &str = "gufo.minimax-h3-source.v1";
const MODEL_KIND: &str = "minimax-h3-fl2va-bf16";
const REVISION: &str = "42ed227ee7df40d41602854ae760620d6eb651fe";
/// `kSourceManifestSha256`: the embedded [`crate::SOURCE_MANIFEST`].
const SOURCE_MANIFEST_SHA256: &str =
    "00a83367b87017f1f3d5547a963b20567a46d7aea44f0aac495c816147720d89";
/// `kMaximumJsonBytes`.
const MAXIMUM_JSON_BYTES: usize = 64 << 20;
/// The indexed components and their indexes, relative to the model root.
const INDEXES: [(&str, &str); 2] = [
    ("text_encoder", "FL2VA/text_encoder/model.safetensors.index.json"),
    ("transformer", "FL2VA/transformer/model.safetensors.index.json"),
];

/// An inspection failure before Gufo's prefix (`json::Error`).
fn fail(message: impl Into<String>) -> Error {
    Error::runtime(message)
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `json::ParseFile`'s value tree within `kMaximumJsonBytes`; the parse
/// errors are gufo-json's words.
fn parse_json(bytes: &[u8]) -> Result<Value> {
    gufo_json::parse_value(bytes, Limits { bytes: MAXIMUM_JSON_BYTES, values: usize::MAX }).map_err(
        |error| match error {
            gufo_json::ValueError::Rejected(reason) => fail(format!("JSON parse error: {reason}")),
            gufo_json::ValueError::TooLarge => fail("JSON file exceeds size limit"),
            gufo_json::ValueError::NoMemory => fail("out of memory parsing JSON"),
            gufo_json::ValueError::Internal => fail("JSON parser failed"),
        },
    )
}

/// `RequireField`.
fn require<'v>(object: &'v Value, key: &str) -> Result<&'v Value> {
    object.get(key).ok_or_else(|| fail(format!("missing required field {key}")))
}

/// `Value::AsString`.
fn as_str(value: &Value) -> Result<&str> {
    value.as_str().ok_or_else(|| fail("JSON value is not a string"))
}

/// `Value::AsArray`.
fn as_array(value: &Value) -> Result<&[Value]> {
    value.as_array().ok_or_else(|| fail("JSON value is not an array"))
}

/// `Value::AsUint64`: an integer token without sign, fraction or exponent.
fn as_u64(value: &Value) -> Result<u64> {
    value
        .as_number()
        .and_then(|number| number.token())
        .and_then(|token| token.parse::<u64>().ok())
        .ok_or_else(|| fail("JSON value is not an unsigned integer"))
}

/// `SafeRelativePath`: a relative path in normal form without `.` or `..`
/// (a trailing `/`, which Gufo's normal form keeps, is refused too).
fn safe_relative_path(value: &str) -> Result<PathBuf> {
    if value.is_empty()
        || value.starts_with('/')
        || value.split('/').any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(fail(format!("unsafe relative path {value}")));
    }
    Ok(PathBuf::from(value))
}

/// `ParseDType`.
fn parse_dtype(value: &str) -> Result<DType> {
    match value {
        "BF16" => Ok(DType::BFloat16),
        "F32" => Ok(DType::Float32),
        "I32" => Ok(DType::Int32),
        _ => Err(fail(format!("unsupported H3 tensor dtype {value}"))),
    }
}

/// `TensorPhase`: the pipeline phase of a checkpoint tensor.
fn tensor_phase(component: &str, name: &str) -> Result<Phase> {
    match component {
        "text_encoder" => Ok(Phase::PromptEncoder),
        "video_vae" => Ok(Phase::VisualVae),
        "audio_vae" => Ok(Phase::AudioVae),
        "transformer" if name.contains("adaln_proj") || name.starts_with("time_embedder.") => {
            Ok(Phase::AdaLnPrecompute)
        }
        "transformer" => Ok(Phase::DitCore),
        _ => Err(fail(format!("unsupported H3 component {component}"))),
    }
}

/// A tensor of a safetensors header (`HeaderTensor`).
struct HeaderTensor {
    dtype: DType,
    shape: Vec<u64>,
    begin: u64,
    end: u64,
}

/// `ParsedHeader`.
struct ParsedHeader {
    payload_offset: u64,
    file_bytes: u64,
    tensors: HashMap<String, HeaderTensor>,
}

/// gufo-safetensors' message of a refused file (`safetensors::Error`).
fn safetensors_message(reason: gufo_safetensors::Reason, name: &str, message: &str) -> String {
    let kind = if reason == gufo_safetensors::Reason::File { "file" } else { "header" };
    if name.is_empty() {
        format!("invalid safetensors {kind}: {message}")
    } else {
        format!("invalid safetensors {kind}: {name}: {message}")
    }
}

/// `ParseSafetensorsHeader`: reads only the length and the header.
fn parse_safetensors_header(
    path: &Path,
    telemetry: &mut InspectionTelemetry,
) -> Result<ParsedHeader> {
    let shown = path.display();
    let file = File::open(path).map_err(|error| fail(format!("cannot open {shown}: {error}")))?;
    let file_size = file.metadata().map_err(|_| fail(format!("cannot stat {shown}")))?.len();
    // A file shorter than the length gives a shorter prefix, which the
    // reader refuses.
    let mut prefix = vec![0u8; file_size.min(gufo_safetensors::LENGTH_BYTES) as usize];
    file.read_exact_at(&mut prefix, 0)
        .map_err(|_| fail(format!("cannot read safetensors length {shown}")))?;
    let header_bytes =
        gufo_safetensors::header_length(&prefix, file_size).map_err(|(reason, message)| {
            fail(format!("{shown}: {}", safetensors_message(reason, "", message)))
        })?;
    let mut header = vec![0u8; header_bytes as usize];
    file.read_exact_at(&mut header, gufo_safetensors::LENGTH_BYTES)
        .map_err(|_| fail(format!("cannot read safetensors header {shown}")))?;
    telemetry.safetensors_header_bytes_read += gufo_safetensors::LENGTH_BYTES + header_bytes;
    let checked = gufo_safetensors::parse(&header, file_size).map_err(|failure| {
        let message = match failure {
            gufo_safetensors::Failure::Rejected(rejection) => {
                safetensors_message(rejection.reason, &rejection.name, &rejection.message)
            }
            gufo_safetensors::Failure::NoMemory => "out of memory".to_owned(),
            gufo_safetensors::Failure::Internal => "safetensors header reader failed".to_owned(),
        };
        fail(format!("{shown}: {message}"))
    })?;
    let mut parsed = ParsedHeader {
        payload_offset: gufo_safetensors::LENGTH_BYTES + header_bytes,
        file_bytes: file_size,
        tensors: HashMap::new(),
    };
    for (name, entry) in checked.tensors() {
        let dtype = parse_dtype(entry.dtype.name())?;
        if entry.begin == entry.end {
            return Err(fail(format!("{shown}: {name}: tensor has no elements")));
        }
        // The reader refuses duplicate names, so every insert is new.
        parsed.tensors.insert(
            name.to_owned(),
            HeaderTensor {
                dtype,
                shape: entry.shape().to_vec(),
                begin: entry.begin,
                end: entry.end,
            },
        );
    }
    Ok(parsed)
}

/// `ParseWeightMap`: an index's tensor names and their shards.
fn parse_weight_map(
    path: &Path,
    telemetry: &mut InspectionTelemetry,
) -> Result<Vec<(String, PathBuf)>> {
    let bytes =
        std::fs::read(path).map_err(|_| fail(format!("cannot stat index {}", path.display())))?;
    telemetry.json_bytes_read += bytes.len() as u64;
    let root = parse_json(&bytes)?;
    let weight_map = require(&root, "weight_map")?
        .as_object()
        .ok_or_else(|| fail("JSON value is not an object"))?;
    let mut result = Vec::with_capacity(weight_map.len());
    for (name, shard) in weight_map.members() {
        result.push((name.clone(), safe_relative_path(as_str(shard)?)?));
    }
    Ok(result)
}

/// A manifest tensor and its offsets in the shard's payload
/// (`ExpectedTensor`).
struct ExpectedTensor {
    descriptor: TensorDescriptor,
    relative_begin: u64,
    relative_end: u64,
}

/// The manifest's tensors (`expected_tensors`).
fn manifest_tensors(manifest: &Value) -> Result<Vec<ExpectedTensor>> {
    let mut expected_tensors = Vec::new();
    for tensor in as_array(require(manifest, "tensors")?)? {
        let component = as_str(require(tensor, "component")?)?.to_owned();
        let name = as_str(require(tensor, "name")?)?.to_owned();
        let dtype = parse_dtype(as_str(require(tensor, "dtype")?)?)?;
        let shape =
            as_array(require(tensor, "shape")?)?.iter().map(as_u64).collect::<Result<Vec<_>>>()?;
        let shard = safe_relative_path(as_str(require(tensor, "shard")?)?)?;
        let payload_bytes = as_u64(require(tensor, "byte_count")?)?;
        let phase = tensor_phase(&component, &name)?;
        let offsets = as_array(require(tensor, "data_offsets")?)?;
        if offsets.len() != 2 {
            return Err(fail("source manifest tensor has invalid offsets"));
        }
        let begin = as_u64(&offsets[0])?;
        let end = as_u64(&offsets[1])?;
        if begin >= end || end - begin != payload_bytes {
            return Err(fail("source manifest tensor byte count differs"));
        }
        expected_tensors.push(ExpectedTensor {
            descriptor: TensorDescriptor {
                component,
                name,
                dtype,
                shape,
                shard,
                file_offset: 0,
                payload_bytes,
                phase,
            },
            relative_begin: begin,
            relative_end: end,
        });
    }
    if expected_tensors.is_empty() {
        return Err(fail("source manifest contains no tensors"));
    }
    Ok(expected_tensors)
}

/// `ModelInventory::Inspect` without the failure prefix.
fn inspect(
    model_root: &Path,
    source_manifest: Option<&Path>,
    options: &InspectionOptions,
) -> Result<ModelInventory> {
    let mut inventory = ModelInventory {
        // std::filesystem::weakly_canonical: a root that does not resolve
        // stays as given and fails the directory check.
        model_root: std::fs::canonicalize(model_root).unwrap_or_else(|_| model_root.to_owned()),
        ..ModelInventory::default()
    };
    if !inventory.model_root.is_dir() {
        return Err(fail("model root is not a directory"));
    }
    let manifest_bytes = match source_manifest {
        Some(path) => std::fs::read(path).map_err(|_| fail("cannot stat source manifest"))?,
        None => crate::SOURCE_MANIFEST.to_vec(),
    };
    inventory.telemetry.json_bytes_read += manifest_bytes.len() as u64;
    if options.require_pinned_manifest && sha256_hex(&manifest_bytes) != SOURCE_MANIFEST_SHA256 {
        return Err(fail("source manifest SHA-256 does not match the compiled contract"));
    }
    let manifest = parse_json(&manifest_bytes)?;
    if as_str(require(&manifest, "schema")?)? != MANIFEST_SCHEMA
        || as_str(require(&manifest, "model_kind")?)? != MODEL_KIND
        || as_str(require(&manifest, "revision")?)? != REVISION
    {
        return Err(fail("source manifest identity does not match MiniMax H3"));
    }

    let mut expected_file_sizes = BTreeMap::new();
    for file in as_array(require(&manifest, "files")?)? {
        let relative = safe_relative_path(as_str(require(file, "path")?)?)?;
        let size = as_u64(require(file, "size")?)?;
        if expected_file_sizes.insert(relative, size).is_some() {
            return Err(fail("duplicate file in source manifest"));
        }
    }
    let mut expected_tensors = manifest_tensors(&manifest)?;

    let mut indexed = HashMap::new();
    for (component, relative_index) in INDEXES {
        let index_path = inventory.model_root.join(relative_index);
        let directory = Path::new(relative_index).parent().unwrap_or(Path::new(""));
        for (name, shard) in parse_weight_map(&index_path, &mut inventory.telemetry)? {
            let key = format!("{component}:{name}");
            if indexed.insert(key.clone(), directory.join(shard)).is_some() {
                return Err(fail(format!("duplicate indexed tensor {key}")));
            }
        }
    }

    // Shards in path order, as Gufo's std::map of paths: both compare
    // component by component.
    let mut expected_by_shard: BTreeMap<PathBuf, Vec<usize>> = BTreeMap::new();
    for (position, expected) in expected_tensors.iter().enumerate() {
        let descriptor = &expected.descriptor;
        expected_by_shard.entry(descriptor.shard.clone()).or_default().push(position);
        if descriptor.component == "text_encoder" || descriptor.component == "transformer" {
            let key = format!("{}:{}", descriptor.component, descriptor.name);
            match indexed.remove(&key) {
                Some(shard) if shard == descriptor.shard => {}
                _ => return Err(fail(format!("safetensors index differs for {key}"))),
            }
        }
    }
    if !indexed.is_empty() {
        return Err(fail("safetensors index contains an unknown tensor"));
    }

    inventory.shards.reserve(expected_by_shard.len());
    for (relative_shard, positions) in &expected_by_shard {
        let Some(&expected_size) = expected_file_sizes.get(relative_shard) else {
            return Err(fail("source manifest lacks shard file inventory"));
        };
        let actual = parse_safetensors_header(
            &inventory.model_root.join(relative_shard),
            &mut inventory.telemetry,
        )?;
        if actual.file_bytes != expected_size || actual.tensors.len() != positions.len() {
            return Err(fail(format!(
                "safetensors shard inventory differs: {}",
                relative_shard.display()
            )));
        }
        for &position in positions {
            let tensor = &mut expected_tensors[position];
            let name = &tensor.descriptor.name;
            let Some(header) = actual.tensors.get(name) else {
                return Err(fail(format!("safetensors shard lacks tensor {name}")));
            };
            if header.dtype != tensor.descriptor.dtype
                || header.shape != tensor.descriptor.shape
                || header.begin != tensor.relative_begin
                || header.end != tensor.relative_end
            {
                return Err(fail(format!("safetensors tensor metadata differs: {name}")));
            }
            tensor.descriptor.file_offset = actual.payload_offset + tensor.relative_begin;
        }
        inventory.shards.push(ShardDescriptor {
            relative_path: relative_shard.clone(),
            file_bytes: actual.file_bytes,
            payload_offset: actual.payload_offset,
            tensor_count: positions.len(),
        });
    }

    expected_tensors.sort_by(|left, right| {
        (&left.descriptor.component, &left.descriptor.name)
            .cmp(&(&right.descriptor.component, &right.descriptor.name))
    });
    inventory.tensors.reserve(expected_tensors.len());
    for expected in expected_tensors {
        let index = inventory.tensors.len();
        if inventory.tensor_index.insert(expected.descriptor.name.clone(), index).is_some() {
            return Err(fail("duplicate tensor name across H3 components"));
        }
        inventory.tensors.push(expected.descriptor);
    }
    Ok(inventory)
}

/// Fails the operation after a given count (`FailureInjector`), for the
/// tests of every failure path of a phase load.
#[derive(Debug, Clone, Default)]
pub struct FailureInjector {
    fail_after: Option<usize>,
    operations: usize,
    last_operation: String,
}

impl FailureInjector {
    pub fn new(fail_after: Option<usize>) -> Self {
        Self { fail_after, operations: 0, last_operation: String::new() }
    }

    /// `ShouldFail`: counts `operation` and says whether it fails.
    pub fn should_fail(&mut self, operation: &str) -> bool {
        operation.clone_into(&mut self.last_operation);
        let result = self.fail_after == Some(self.operations);
        self.operations += 1;
        result
    }

    pub fn operations(&self) -> usize {
        self.operations
    }

    pub fn last_operation(&self) -> &str {
        &self.last_operation
    }
}

/// How a phase loads (`LoadOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOptions {
    pub mode: ResidencyMode,
    /// Device bytes the phase keeps beside its weights.
    pub persistent_bytes: usize,
    /// Device scratch of the phase.
    pub scratch_bytes: usize,
    /// Touch every page of a mapping before use.
    pub prefault: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            mode: ResidencyMode::DeviceCopy,
            persistent_bytes: 0,
            scratch_bytes: 0,
            prefault: true,
        }
    }
}

/// Memory of a loaded phase (`MemoryTelemetry`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryTelemetry {
    pub file_backed_bytes: u64,
    pub registered_host_bytes: u64,
    pub device_weight_bytes: u64,
    pub persistent_bytes: u64,
    pub scratch_bytes: u64,
    pub current_live_bytes: u64,
    pub peak_live_bytes: u64,
    pub prefaulted_bytes: u64,
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    #[test]
    fn a_cancel_check_polls_the_callers_check() {
        assert!(!CancelCheck::NONE.is_cancelled());
        assert!(!CancelCheck::default().is_cancelled());
        let flag = AtomicBool::new(false);
        let check = || flag.load(Ordering::Acquire);
        let cancel = CancelCheck::new(&check);
        assert!(!cancel.is_cancelled());
        flag.store(true, Ordering::Release);
        assert!(cancel.is_cancelled());
    }

    #[test]
    fn names_and_sizes_are_gufos() {
        assert_eq!(
            [DType::BFloat16, DType::Float32, DType::Int32]
                .map(|dtype| (dtype.name(), dtype.size())),
            [("BF16", 2), ("F32", 4), ("I32", 4)]
        );
        assert_eq!(
            [
                Phase::PromptEncoder,
                Phase::AdaLnPrecompute,
                Phase::DitCore,
                Phase::VisualVae,
                Phase::AudioVae
            ]
            .map(Phase::name),
            ["prompt-encoder", "adaln-precompute", "dit-core", "visual-vae", "audio-vae"]
        );
        assert_eq!(ResidencyMode::default(), ResidencyMode::DeviceCopy);
        assert_eq!(
            [ResidencyMode::DeviceCopy, ResidencyMode::MappedReadOnly].map(ResidencyMode::name),
            ["device-copy", "mapped-read-only"]
        );
    }

    #[test]
    fn hip_errors_read_as_gufos() {
        let error = hip_error("validate MiniMax H3 BF16 GEMM", "invalid argument");
        assert_eq!(error.message(), "validate MiniMax H3 BF16 GEMM: invalid argument");
        assert_eq!(error.kind(), ErrorKind::Runtime);
    }

    #[test]
    fn defaults_are_gufos() {
        assert!(InspectionOptions::default().require_pinned_manifest);
        let load = LoadOptions::default();
        assert!(load.prefault && load.mode == ResidencyMode::DeviceCopy);
        assert_eq!((load.persistent_bytes, load.scratch_bytes), (0, 0));
    }
}
