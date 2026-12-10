//! The runtime foundation on synthetic model roots: inspection against a
//! source manifest, phase classification, device-copy and mapped residency
//! over a counting fake backend, transactional failure injection, cancellation
//! and one phase at a time. A port of Gufo v0.40.0's
//! `tests/models/minimax_h3_runtime_test.cpp`; its `TestStrictJson` is not
//! carried, as `json.cpp` is replaced by gufo-json, which has its own tests.

use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gufo_hip::MappedFile;
use gufo_minimax_h3::Result;
use gufo_minimax_h3::residency::{PhaseSession, ResidencyBackend, TensorLocation};
use gufo_minimax_h3::runtime::{
    CancelCheck, FailureInjector, InspectionOptions, LoadOptions, ModelInventory, Phase,
    ResidencyMode,
};
use tempfile::TempDir;

const MANIFEST: &str = "source-manifest.json";
const TEXT_SHARD: &str = "FL2VA/text_encoder/model-00001-of-00001.safetensors";
const TRANSFORMER_SHARD: &str = "FL2VA/transformer/model-00001-of-00001.safetensors";

struct TensorSpec {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<u64>,
    begin: u64,
    end: u64,
}

impl TensorSpec {
    fn new(name: &'static str, dtype: &'static str, shape: &[u64]) -> Self {
        Self { name, dtype, shape: shape.to_vec(), begin: 0, end: 0 }
    }
}

/// Writes a safetensors file of `tensors` (filling in their byte ranges) with
/// the payload byte `(index * 17 + 3) & 0xFF`; returns the file size.
fn write_safetensors(path: &Path, tensors: &mut [TensorSpec]) -> u64 {
    fs::create_dir_all(path.parent().expect("a file in a directory"))
        .expect("the directory is created");
    let mut header = String::from("{");
    let mut offset = 0u64;
    for (index, tensor) in tensors.iter_mut().enumerate() {
        let elements: u64 = tensor.shape.iter().product();
        let element_bytes = if tensor.dtype == "BF16" { 2 } else { 4 };
        tensor.begin = offset;
        tensor.end = offset + elements * element_bytes;
        offset = tensor.end;
        if index != 0 {
            header.push(',');
        }
        let shape = tensor.shape.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{shape}],\"data_offsets\":[{},{}]}}",
            tensor.name, tensor.dtype, tensor.begin, tensor.end
        ));
    }
    header.push('}');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend((0..offset).map(|index| ((index * 17 + 3) & 0xFF) as u8));
    fs::write(path, &bytes).expect("the shard is written");
    bytes.len() as u64
}

fn write_text(path: &Path, value: &str) {
    fs::create_dir_all(path.parent().expect("a file in a directory"))
        .expect("the directory is created");
    fs::write(path, value).expect("the file is written");
}

struct FixtureTensor {
    component: &'static str,
    shard: PathBuf,
    tensor: TensorSpec,
}

/// `ModelFixture`: one shard per component, the two safetensors indexes and a
/// source manifest that describes them (not the pinned one).
struct ModelFixture {
    directory: TempDir,
    shard_sizes: BTreeMap<PathBuf, u64>,
    tensors: Vec<FixtureTensor>,
}

impl ModelFixture {
    fn new() -> Self {
        let mut fixture = Self {
            directory: tempfile::Builder::new()
                .prefix("gufo-h3-runtime")
                .tempdir()
                .expect("a temporary model root"),
            shard_sizes: BTreeMap::new(),
            tensors: Vec::new(),
        };
        fixture.add_shard(
            "text_encoder",
            TEXT_SHARD,
            vec![TensorSpec::new("model.language_model.embed_tokens.weight", "BF16", &[4])],
        );
        fixture.add_shard(
            "transformer",
            TRANSFORMER_SHARD,
            vec![
                TensorSpec::new("blocks.0.adaln_proj.linear.weight", "BF16", &[4]),
                TensorSpec::new("blocks.0.attn.qkv_proj.weight", "BF16", &[8]),
            ],
        );
        fixture.add_shard(
            "video_vae",
            "FL2VA/video_vae/source/model.safetensors",
            vec![TensorSpec::new("decoder.proj_out.weight", "F32", &[4])],
        );
        fixture.add_shard(
            "audio_vae",
            "FL2VA/audio_vae/model.safetensors",
            vec![TensorSpec::new("decoder.weight", "F32", &[4])],
        );
        fixture.write_indexes(false);
        fixture.write_manifest();
        fixture
    }

    fn root(&self) -> &Path {
        self.directory.path()
    }

    fn manifest(&self) -> PathBuf {
        self.root().join(MANIFEST)
    }

    fn add_shard(&mut self, component: &'static str, relative: &str, mut specs: Vec<TensorSpec>) {
        let relative = PathBuf::from(relative);
        let size = write_safetensors(&self.root().join(&relative), &mut specs);
        self.shard_sizes.insert(relative.clone(), size);
        for tensor in specs {
            self.tensors.push(FixtureTensor { component, shard: relative.clone(), tensor });
        }
    }

    fn write_indexes(&self, extra_transformer: bool) {
        write_text(
            &self.root().join("FL2VA/text_encoder/model.safetensors.index.json"),
            "{\"weight_map\":{\"model.language_model.embed_tokens.weight\":\
             \"model-00001-of-00001.safetensors\"}}",
        );
        let mut transformer = String::from(
            "{\"weight_map\":{\"blocks.0.adaln_proj.linear.weight\":\
             \"model-00001-of-00001.safetensors\",\"blocks.0.attn.qkv_proj.weight\":\
             \"model-00001-of-00001.safetensors\"",
        );
        if extra_transformer {
            transformer
                .push_str(",\"blocks.99.unknown.weight\":\"model-00001-of-00001.safetensors\"");
        }
        transformer.push_str("}}");
        write_text(
            &self.root().join("FL2VA/transformer/model.safetensors.index.json"),
            &transformer,
        );
    }

    fn write_manifest(&self) {
        let files = self
            .shard_sizes
            .iter()
            .map(|(path, size)| format!("{{\"path\":\"{}\",\"size\":{size}}}", path.display()))
            .collect::<Vec<_>>()
            .join(",");
        let tensors = self
            .tensors
            .iter()
            .map(|entry| {
                let tensor = &entry.tensor;
                let shape = tensor.shape.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
                format!(
                    "{{\"component\":\"{}\",\"name\":\"{}\",\"dtype\":\"{}\",\"shape\":[{shape}],\
                     \"shard\":\"{}\",\"data_offsets\":[{},{}],\"byte_count\":{}}}",
                    entry.component,
                    tensor.name,
                    tensor.dtype,
                    entry.shard.display(),
                    tensor.begin,
                    tensor.end,
                    tensor.end - tensor.begin
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        write_text(
            &self.manifest(),
            &format!(
                "{{\"schema\":\"gufo.minimax-h3-source.v1\",\
                 \"model_kind\":\"minimax-h3-fl2va-bf16\",\
                 \"revision\":\"42ed227ee7df40d41602854ae760620d6eb651fe\",\
                 \"files\":[{files}],\"tensors\":[{tensors}]}}"
            ),
        );
    }
}

/// A live resource of the fake backend; dropping it releases it.
struct Live {
    counter: Arc<AtomicUsize>,
}

impl Live {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter: Arc::clone(counter) }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

struct FakeStream {
    _live: Live,
}

struct FakeAllocation {
    data: Vec<u8>,
    _live: Live,
}

struct FakeRegistration {
    range: Range<usize>,
    _live: Live,
}

/// `FakeBackend`: host memory instead of device memory, counting the live
/// streams, allocations and registrations.
#[derive(Default)]
struct FakeBackend {
    streams: Arc<AtomicUsize>,
    allocations: Arc<AtomicUsize>,
    registrations: Arc<AtomicUsize>,
    copied_bytes: AtomicUsize,
    phase: AtomicBool,
}

impl FakeBackend {
    fn live_resources(&self) -> usize {
        self.streams.load(Ordering::Relaxed)
            + self.allocations.load(Ordering::Relaxed)
            + self.registrations.load(Ordering::Relaxed)
    }
}

impl Drop for FakeBackend {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        assert_eq!(self.allocations.load(Ordering::Relaxed), 0, "fake backend allocations leaked");
        assert_eq!(
            self.registrations.load(Ordering::Relaxed),
            0,
            "fake backend registrations leaked"
        );
        assert_eq!(self.streams.load(Ordering::Relaxed), 0, "fake backend streams leaked");
    }
}

impl ResidencyBackend for FakeBackend {
    type Stream = FakeStream;
    type Allocation = FakeAllocation;
    type Registration = FakeRegistration;

    fn is_supported_target(&self) -> Result<()> {
        Ok(())
    }

    fn create_stream(&self) -> Result<FakeStream> {
        Ok(FakeStream { _live: Live::new(&self.streams) })
    }

    fn allocate(&self, bytes: usize, _stream: &FakeStream) -> Result<FakeAllocation> {
        Ok(FakeAllocation { data: vec![0; bytes], _live: Live::new(&self.allocations) })
    }

    fn register_read_only_mapped(
        &self,
        file: &Arc<MappedFile>,
        range: Range<usize>,
        _stream: &FakeStream,
    ) -> Result<FakeRegistration> {
        assert!(
            range.start <= range.end && range.end <= file.len(),
            "registration inside the file"
        );
        Ok(FakeRegistration { range, _live: Live::new(&self.registrations) })
    }

    fn copy_to_device(
        &self,
        device: &mut FakeAllocation,
        offset: usize,
        host: &[u8],
        _stream: &FakeStream,
    ) -> Result<()> {
        device.data[offset..offset + host.len()].copy_from_slice(host);
        self.copied_bytes.fetch_add(host.len(), Ordering::Relaxed);
        Ok(())
    }

    fn synchronize(&self, _stream: &FakeStream) -> Result<()> {
        Ok(())
    }

    fn phase_lease(&self) -> &AtomicBool {
        &self.phase
    }
}

fn inspect_fixture(fixture: &ModelFixture) -> ModelInventory {
    ModelInventory::inspect(
        fixture.root(),
        Some(&fixture.manifest()),
        &InspectionOptions { require_pinned_manifest: false },
    )
    .unwrap_or_else(|error| panic!("{}", error.message()))
}

fn load<'b>(
    inventory: &ModelInventory,
    phase: Phase,
    options: &LoadOptions,
    backend: &'b FakeBackend,
) -> Result<PhaseSession<'b, FakeBackend>> {
    PhaseSession::load(inventory, phase, options, backend, CancelCheck::NONE, None)
}

#[test]
fn inspection_and_inventory() {
    let fixture = ModelFixture::new();
    let inventory = inspect_fixture(&fixture);
    assert_eq!(inventory.tensors().len(), 5, "all fixture tensors inspected");
    assert_eq!(inventory.shards().len(), 4, "all fixture shards inspected");
    let telemetry = inventory.telemetry();
    assert_eq!(telemetry.payload_bytes_read, 0, "metadata inspection reads no tensor payload");
    assert_eq!(telemetry.mapped_bytes, 0, "metadata inspection maps no weights");
    assert_eq!(telemetry.device_bytes, 0, "metadata inspection allocates no device memory");
    assert!(telemetry.json_bytes_read > 0 && telemetry.safetensors_header_bytes_read > 0);
    assert_eq!(
        inventory.tensors_for_phase(Phase::AdaLnPrecompute).len(),
        1,
        "AdaLN tensor classified separately"
    );
    assert_eq!(
        inventory.tensors_for_phase(Phase::DitCore).len(),
        1,
        "DiT core excludes AdaLN tensor"
    );

    // The descriptors carry the shard's byte ranges: each payload is the
    // fixture's byte pattern at the safetensors offset.
    for tensor in inventory.tensors() {
        let found = inventory.find_tensor(&tensor.name).expect("every tensor is indexed");
        assert_eq!(found, tensor);
        let bytes = fs::read(fixture.root().join(&tensor.shard)).unwrap();
        let shard = inventory.shards().iter().find(|shard| shard.relative_path == tensor.shard);
        let shard = shard.expect("the tensor's shard is inventoried");
        assert_eq!(shard.file_bytes, bytes.len() as u64);
        let relative = tensor.file_offset - shard.payload_offset;
        let expected: Vec<u8> = (relative..relative + tensor.payload_bytes)
            .map(|index| ((index * 17 + 3) & 0xFF) as u8)
            .collect();
        let begin = tensor.file_offset as usize;
        assert_eq!(&bytes[begin..begin + tensor.payload_bytes as usize], &expected[..]);
    }
    assert!(inventory.find_tensor("blocks.1.attn.qkv_proj.weight").is_none());
    assert_eq!(
        inventory.find_tensor("blocks.0.attn.qkv_proj.weight").map(|tensor| tensor.phase),
        Some(Phase::DitCore)
    );
    assert_eq!(
        inventory
            .find_tensor("decoder.weight")
            .map(|tensor| (tensor.phase, tensor.component.as_str())),
        Some((Phase::AudioVae, "audio_vae"))
    );
}

#[test]
fn unknown_architecture_rejected() {
    let fixture = ModelFixture::new();
    fixture.write_indexes(true);
    let error = ModelInventory::inspect(
        fixture.root(),
        Some(&fixture.manifest()),
        &InspectionOptions { require_pinned_manifest: false },
    )
    .expect_err("unknown indexed tensor rejected");
    assert!(
        error.message().contains("unknown tensor"),
        "unknown tensor diagnostic retained: {}",
        error.message()
    );
}

#[test]
fn pinned_manifest_required_by_default() {
    let fixture = ModelFixture::new();
    let error = ModelInventory::inspect(
        fixture.root(),
        Some(&fixture.manifest()),
        &InspectionOptions::default(),
    )
    .expect_err("look-alike source manifest rejected");
    assert!(
        error.message().contains("SHA-256"),
        "pinned-manifest rejection identifies SHA-256: {}",
        error.message()
    );
    assert_eq!(
        ResidencyMode::default(),
        ResidencyMode::DeviceCopy,
        "measured initial default is explicit device copy"
    );
}

#[test]
fn the_embedded_manifest_is_the_pinned_one() {
    // The embedded manifest passes the SHA-256 check; the synthetic root
    // then fails against its tensors.
    let fixture = ModelFixture::new();
    let error = ModelInventory::inspect(fixture.root(), None, &InspectionOptions::default())
        .expect_err("a synthetic root is not the pinned checkpoint");
    assert!(error.message().starts_with("MiniMax H3 inspection failed: "), "{}", error.message());
    assert!(!error.message().contains("SHA-256"), "{}", error.message());
}

#[test]
fn device_copy_and_mapped_residency() {
    let fixture = ModelFixture::new();
    let inventory = inspect_fixture(&fixture);
    let backend = FakeBackend::default();
    {
        let options = LoadOptions {
            mode: ResidencyMode::DeviceCopy,
            persistent_bytes: 128,
            scratch_bytes: 256,
            ..LoadOptions::default()
        };
        let mut session = load(&inventory, Phase::DitCore, &options, &backend)
            .unwrap_or_else(|error| panic!("{}", error.message()));
        assert_eq!(session.phase(), Phase::DitCore);
        assert_eq!(session.mode(), ResidencyMode::DeviceCopy);
        assert_eq!(session.tensors().len(), 1, "DiT core loaded one tensor");
        let telemetry = *session.telemetry();
        assert!(telemetry.device_weight_bytes >= 16, "device copy accounts weight bytes");
        assert_eq!(telemetry.registered_host_bytes, 0, "device copy releases file mappings");
        assert_eq!((telemetry.persistent_bytes, telemetry.scratch_bytes), (128, 256));
        assert_eq!(
            telemetry.peak_live_bytes,
            telemetry.device_weight_bytes + telemetry.persistent_bytes + telemetry.scratch_bytes
        );
        assert!(telemetry.file_backed_bytes > 0 && telemetry.prefaulted_bytes > 0);
        assert_eq!(session.persistent().map(|allocation| allocation.data.len()), Some(128));
        assert_eq!(session.scratch().map(|allocation| allocation.data.len()), Some(256));

        // The device copy holds the shard's payload bytes.
        let weights = session.device_weights().expect("device copy allocates weights");
        let mut copied = 0;
        for resident in session.tensors() {
            let descriptor = &inventory.tensors()[resident.descriptor];
            assert_eq!(resident.bytes as u64, descriptor.payload_bytes);
            let TensorLocation::Device { offset } = resident.location else {
                panic!("a device-copied tensor lives in device memory");
            };
            assert_eq!(offset % 256, 0, "device tensors are 256-byte aligned");
            let file = fs::read(fixture.root().join(&descriptor.shard)).unwrap();
            let begin = descriptor.file_offset as usize;
            assert_eq!(
                &weights.data[offset..offset + resident.bytes],
                &file[begin..begin + resident.bytes],
                "{} copied byte for byte",
                descriptor.name
            );
            copied += resident.bytes;
        }
        assert_eq!(backend.copied_bytes.load(Ordering::Relaxed), copied);
        let found = session.find_tensor(&inventory, "blocks.0.attn.qkv_proj.weight");
        assert_eq!(found, session.tensors().first());
        assert!(session.find_tensor(&inventory, "blocks.0.adaln_proj.linear.weight").is_none());

        let resources_before = backend.live_resources();
        session.begin_timed_execution();
        assert!(session.timed_execution());
        assert_eq!(
            backend.live_resources(),
            resources_before,
            "timed transition allocates nothing"
        );
    }
    assert_eq!(backend.live_resources(), 0, "device-copy phase fully released");

    {
        let options = LoadOptions {
            mode: ResidencyMode::MappedReadOnly,
            persistent_bytes: 64,
            scratch_bytes: 96,
            ..LoadOptions::default()
        };
        let session = load(&inventory, Phase::AudioVae, &options, &backend)
            .unwrap_or_else(|error| panic!("{}", error.message()));
        let telemetry = *session.telemetry();
        assert!(telemetry.registered_host_bytes > 0, "mapped mode accounts registered bytes");
        assert_eq!(telemetry.device_weight_bytes, 0, "mapped mode does not copy weights");
        assert!(session.device_weights().is_none());
        assert_eq!(backend.copied_bytes.load(Ordering::Relaxed), 16, "mapped mode copies nothing");
        for resident in session.tensors() {
            let TensorLocation::Mapped { mapping, offset } = resident.location else {
                panic!("a mapped tensor lives in its registration");
            };
            let registration = session.registration(mapping).expect("the tensor's registration");
            assert!(offset + resident.bytes <= registration.range.len());
        }
    }
    assert_eq!(backend.live_resources(), 0, "mapped phase fully released");
}

#[test]
fn failure_injection_is_transactional() {
    let fixture = ModelFixture::new();
    let inventory = inspect_fixture(&fixture);
    for mode in [ResidencyMode::MappedReadOnly, ResidencyMode::DeviceCopy] {
        let options =
            LoadOptions { mode, persistent_bytes: 128, scratch_bytes: 256, prefault: true };
        let operation_count = {
            let backend = FakeBackend::default();
            let mut observer = FailureInjector::default();
            let session = PhaseSession::load(
                &inventory,
                Phase::PromptEncoder,
                &options,
                &backend,
                CancelCheck::NONE,
                Some(&mut observer),
            );
            assert!(
                session.is_ok(),
                "{}",
                session.err().map(|error| error.message().to_owned()).unwrap_or_default()
            );
            drop(session);
            observer.operations()
        };
        assert!(operation_count >= 7, "failure test observes every load stage ({operation_count})");

        for fail_after in 0..operation_count {
            let backend = FakeBackend::default();
            let mut failure = FailureInjector::new(Some(fail_after));
            let session = PhaseSession::load(
                &inventory,
                Phase::PromptEncoder,
                &options,
                &backend,
                CancelCheck::NONE,
                Some(&mut failure),
            );
            let Err(error) = session else {
                panic!("injected failure must reject {} at operation {fail_after}", mode.name());
            };
            assert_eq!(
                error.message(),
                format!("injected MiniMax H3 load failure at {}", failure.last_operation())
            );
            assert_eq!(backend.live_resources(), 0, "injected failure restores resource baseline");
            assert!(!backend.phase.load(Ordering::Acquire), "injected failure releases the phase");
        }
    }
}

#[test]
fn cancellation_and_phase_peaks() {
    let fixture = ModelFixture::new();
    let inventory = inspect_fixture(&fixture);
    let backend = FakeBackend::default();
    let cancelled = || true;
    let error = PhaseSession::load(
        &inventory,
        Phase::VisualVae,
        &LoadOptions::default(),
        &backend,
        CancelCheck::new(&cancelled),
        None,
    )
    .err()
    .expect("pre-cancelled phase rejected");
    assert_eq!(error.message(), "MiniMax H3 phase load cancelled");
    assert_eq!(backend.live_resources(), 0, "cancelled phase leaks no resources");

    let prompt_peak;
    {
        let prompt = load(
            &inventory,
            Phase::PromptEncoder,
            &LoadOptions {
                mode: ResidencyMode::DeviceCopy,
                persistent_bytes: 64,
                scratch_bytes: 128,
                prefault: true,
            },
            &backend,
        )
        .unwrap_or_else(|error| panic!("{}", error.message()));
        prompt_peak = prompt.telemetry().peak_live_bytes;
        let overlapping = load(
            &inventory,
            Phase::VisualVae,
            &LoadOptions {
                mode: ResidencyMode::DeviceCopy,
                persistent_bytes: 32,
                scratch_bytes: 64,
                prefault: true,
            },
            &backend,
        );
        let Err(error) = overlapping else {
            panic!("overlapping phase residency rejected");
        };
        assert!(
            error.message().contains("active residency phase"),
            "overlapping phase has a precise diagnostic: {}",
            error.message()
        );
    }
    assert_eq!(backend.live_resources(), 0, "prompt phase releases before decoder");
    let decoder_peak;
    {
        let decoder = load(
            &inventory,
            Phase::VisualVae,
            &LoadOptions {
                mode: ResidencyMode::DeviceCopy,
                persistent_bytes: 32,
                scratch_bytes: 64,
                prefault: true,
            },
            &backend,
        )
        .unwrap_or_else(|error| panic!("{}", error.message()));
        decoder_peak = decoder.telemetry().peak_live_bytes;
    }
    assert_eq!(backend.live_resources(), 0, "decoder phase releases all resources");
    assert!(prompt_peak > 0 && decoder_peak > 0, "phase residency reports independent peaks");
}

#[test]
fn the_failure_injector_counts_operations() {
    let mut never = FailureInjector::new(None);
    assert!(!never.should_fail("target-validation"));
    assert!(!never.should_fail("stream-create"));
    assert_eq!((never.operations(), never.last_operation()), (2, "stream-create"));
    let mut second = FailureInjector::new(Some(1));
    assert!(!second.should_fail("a"));
    assert!(second.should_fail("b"));
    assert!(!second.should_fail("c"));
    assert_eq!((second.operations(), second.last_operation()), (3, "c"));
}
