//! Device residency of a phase's tensors: the phase session over gufo-hip
//! (device copies with prefault, or the read-only registered mapping of the
//! shards), resident tensors, release at the end of a phase and the
//! residency telemetry with page faults and swap.
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/runtime_hip.cpp` and the
//! `ResidencyBackend` and phase session parts of `runtime.hpp` and
//! `runtime.cpp`; `ReadPageFaults` and `ReadSwapBytes` of the component
//! sources (`audio_vae.hip`, `denoiser.hip`, `video_vae.hip`).
//!
//! Owner: WP1 (host foundation); S1 adds the shared types and signatures.
//!
//! Gufo's backend is an abstract class over `void*` streams and device
//! pointers with explicit frees, so its tests can count allocations with a
//! fake. Here it is a trait whose streams, allocations and registrations are
//! associated types that release themselves when dropped: the HIP backend
//! ([`HipResidency`]) uses gufo-hip's, a test backend its own. In Gufo only
//! the runtime's own tests use phase sessions; the components load their
//! tensors through [`ModelInventory::find_tensor`].
//!
//! Two differences from Gufo, both in the HIP backend: allocations belong to
//! the session's stream (gufo-hip's buffers have a home stream), and the
//! mapped mode registers each shard's whole read-only mapping once, through
//! gufo-hip's [`Placement::Map`], instead of each page-aligned range of it.
//! Device copies, the default and the mode every component uses, copy the
//! same bytes; the prompt encoder maps and registers its ranges itself
//! (gufo-hip's `MappedFile::open_range`).

use std::fs;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gufo_hip::{DeviceBuffer, DeviceTensor, MappedFile, Placement, Stream, WeightLoader};

use crate::runtime::{
    CancelCheck, Error, FailureInjector, LoadOptions, MemoryTelemetry, ModelInventory, Phase,
    ResidencyMode, Result,
};

/// Device offsets of tensors in a phase's weight allocation
/// (`kDeviceAlignment`).
const DEVICE_ALIGNMENT: usize = 256;
/// The page size of the file intervals (`SystemPageSize`).
const PAGE_SIZE: u64 = 4096;

/// Where a phase's weights go (`ResidencyBackend`). One phase may be loaded
/// on a backend at a time ([`ResidencyBackend::phase_lease`]).
pub trait ResidencyBackend {
    /// `hipStream_t`.
    type Stream;
    /// A device allocation, freed when dropped (`Allocate`, `Free`).
    type Allocation;
    /// A registered read-only host range and its device alias, unregistered
    /// when dropped (`RegisterReadOnlyMapped`, `Unregister`).
    type Registration;

    /// `IsSupportedTarget`: the device is gfx1151.
    fn is_supported_target(&self) -> Result<()>;
    /// `CreateStream`; the stream is destroyed when dropped.
    fn create_stream(&self) -> Result<Self::Stream>;
    /// `Allocate`: `bytes` (never 0) of device memory for work on `stream`.
    fn allocate(&self, bytes: usize, stream: &Self::Stream) -> Result<Self::Allocation>;
    /// Registers bytes `range` of a shard's read-only mapping `file` for
    /// work on `stream`.
    fn register_read_only_mapped(
        &self,
        file: &Arc<MappedFile>,
        range: Range<usize>,
        stream: &Self::Stream,
    ) -> Result<Self::Registration>;
    /// `CopyToDevice`: `host` into `device` at `offset` bytes, on `stream`.
    fn copy_to_device(
        &self,
        device: &mut Self::Allocation,
        offset: usize,
        host: &[u8],
        stream: &Self::Stream,
    ) -> Result<()>;
    fn synchronize(&self, stream: &Self::Stream) -> Result<()>;
    /// Set while a phase is loaded on this backend (`TryAcquirePhase`,
    /// `ReleasePhase`).
    fn phase_lease(&self) -> &AtomicBool;
}

/// A failed gufo-hip step.
fn hip(error: gufo_hip::HipError) -> Error {
    Error::runtime(error.to_string())
}

/// The HIP backend (`CreateHipResidencyBackend`).
pub struct HipResidency {
    phase_active: AtomicBool,
}

impl HipResidency {
    /// Fails off gfx1151 or without a device.
    pub fn new() -> Result<Self> {
        let backend = Self { phase_active: AtomicBool::new(false) };
        backend.is_supported_target()?;
        Ok(backend)
    }
}

impl ResidencyBackend for HipResidency {
    type Stream = Stream;
    type Allocation = DeviceBuffer<u8>;
    /// The registered range: a tensor over the shard's registered mapping.
    type Registration = DeviceTensor<u8>;

    fn is_supported_target(&self) -> Result<()> {
        let properties = gufo_hip::device_properties(0).map_err(hip)?;
        if properties.arch_name.starts_with("gfx1151") && properties.integrated {
            return Ok(());
        }
        Err(Error::runtime(format!(
            "MiniMax H3 supports only the integrated gfx1151 Strix Halo GPU; detected {}",
            properties.arch_name
        )))
    }

    fn create_stream(&self) -> Result<Stream> {
        Stream::new().map_err(hip)
    }

    fn allocate(&self, bytes: usize, stream: &Stream) -> Result<Self::Allocation> {
        // hipMalloc, as Gufo: exactly sized, not from the stream pool.
        stream.alloc_persistent::<u8>(bytes).map_err(hip)
    }

    fn register_read_only_mapped(
        &self,
        file: &Arc<MappedFile>,
        range: Range<usize>,
        stream: &Stream,
    ) -> Result<Self::Registration> {
        let mut loader = WeightLoader::new(stream, Placement::Map);
        let pending = loader.add::<u8>(file, range.start, range.len()).map_err(hip)?;
        let weights = loader.finish().map_err(hip)?;
        Ok(weights.get(pending))
    }

    fn copy_to_device(
        &self,
        device: &mut Self::Allocation,
        offset: usize,
        host: &[u8],
        stream: &Stream,
    ) -> Result<()> {
        let end = offset
            .checked_add(host.len())
            .filter(|&end| end <= device.len())
            .ok_or_else(|| Error::runtime("hipMemcpyAsync: copy past the allocation"))?;
        stream.upload(host, device.slice_mut(offset..end)).map_err(hip)
    }

    fn synchronize(&self, stream: &Stream) -> Result<()> {
        stream.synchronize().map_err(hip)
    }

    fn phase_lease(&self) -> &AtomicBool {
        &self.phase_active
    }
}

/// Where a resident tensor's bytes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorLocation {
    /// At this byte offset of the session's device weights.
    Device { offset: usize },
    /// At this byte offset of the session's registration `mapping`.
    Mapped { mapping: usize, offset: usize },
}

/// A tensor of a loaded phase (`ResidentTensor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentTensor {
    /// Its index in [`ModelInventory::tensors`].
    pub descriptor: usize,
    pub location: TensorLocation,
    pub bytes: usize,
}

/// A mapped interval of a shard (`PhaseSession::Mapping`).
struct Mapping<R> {
    shard: PathBuf,
    file: Arc<MappedFile>,
    /// The interval's first byte in the file, page-aligned.
    file_offset: u64,
    bytes: usize,
    registration: Option<R>,
}

/// A file interval of a phase's tensors (`FileInterval`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct FileInterval {
    shard: PathBuf,
    begin: u64,
    end: u64,
}

/// `BuildIntervals`: the tensors' byte ranges from their pages' start,
/// sorted and merged where they touch or overlap.
fn build_intervals(inventory: &ModelInventory, tensors: &[usize]) -> Result<Vec<FileInterval>> {
    let mut intervals = Vec::with_capacity(tensors.len());
    for &index in tensors {
        let tensor = &inventory.tensors()[index];
        let begin = tensor.file_offset / PAGE_SIZE * PAGE_SIZE;
        let end = tensor.file_offset.checked_add(tensor.payload_bytes).ok_or_else(|| {
            Error::runtime("MiniMax H3 phase load failed: tensor file interval overflow")
        })?;
        intervals.push(FileInterval { shard: tensor.shard.clone(), begin, end });
    }
    intervals.sort();
    let mut merged: Vec<FileInterval> = Vec::with_capacity(intervals.len());
    for interval in intervals {
        match merged.last_mut() {
            Some(last) if last.shard == interval.shard && interval.begin <= last.end => {
                last.end = last.end.max(interval.end);
            }
            _ => merged.push(interval),
        }
    }
    Ok(merged)
}

/// `UpdatePeak`.
fn update_peak(telemetry: &mut MemoryTelemetry) {
    telemetry.current_live_bytes = telemetry.registered_host_bytes
        + telemetry.device_weight_bytes
        + telemetry.persistent_bytes
        + telemetry.scratch_bytes;
    telemetry.peak_live_bytes = telemetry.peak_live_bytes.max(telemetry.current_live_bytes);
}

/// `Cancelled`.
fn cancelled(cancel: CancelCheck<'_>) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(Error::runtime("MiniMax H3 phase load cancelled"));
    }
    Ok(())
}

/// `InjectFailure`: counts `operation` and fails it when its turn comes.
fn inject(failures: &mut Option<&mut FailureInjector>, operation: &str) -> Result<()> {
    if let Some(failures) = failures
        && failures.should_fail(operation)
    {
        return Err(Error::runtime(format!("injected MiniMax H3 load failure at {operation}")));
    }
    Ok(())
}

/// `AlignUp`.
fn align_up(value: usize, alignment: usize) -> Result<usize> {
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or_else(|| Error::runtime("MiniMax H3 phase load failed: allocation size overflow"))
}

/// Touches every page of `bytes` and its last byte (`prefault`).
fn prefault(bytes: &[u8]) {
    let mut accumulator = 0u8;
    for offset in (0..bytes.len()).step_by(PAGE_SIZE as usize) {
        accumulator ^= std::hint::black_box(bytes[offset]);
    }
    if let Some(&last) = bytes.last() {
        accumulator ^= std::hint::black_box(last);
    }
    std::hint::black_box(accumulator);
}

/// A loaded phase (`PhaseSession`): its tensors resident on the device until
/// the session drops, which releases the phase on the backend.
pub struct PhaseSession<'b, B: ResidencyBackend> {
    backend: &'b B,
    phase: Phase,
    mode: ResidencyMode,
    stream: Option<B::Stream>,
    device_weights: Option<B::Allocation>,
    persistent: Option<B::Allocation>,
    scratch: Option<B::Allocation>,
    mappings: Vec<Mapping<B::Registration>>,
    tensors: Vec<ResidentTensor>,
    telemetry: MemoryTelemetry,
    timed_execution: bool,
    phase_lease: bool,
}

impl<'b, B: ResidencyBackend> PhaseSession<'b, B> {
    /// Loads `phase` of `inventory` (`Load`); `failures` injects a failure
    /// at a counted step. A failed load releases what it took.
    pub fn load(
        inventory: &ModelInventory,
        phase: Phase,
        options: &LoadOptions,
        backend: &'b B,
        cancel: CancelCheck<'_>,
        mut failures: Option<&mut FailureInjector>,
    ) -> Result<Self> {
        let mut session = Self {
            backend,
            phase,
            mode: options.mode,
            stream: None,
            device_weights: None,
            persistent: None,
            scratch: None,
            mappings: Vec::new(),
            tensors: Vec::new(),
            telemetry: MemoryTelemetry::default(),
            timed_execution: false,
            phase_lease: false,
        };
        inject(&mut failures, "target-validation")?;
        backend.is_supported_target()?;
        if backend
            .phase_lease()
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::runtime("MiniMax H3 backend already has an active residency phase"));
        }
        session.phase_lease = true;
        cancelled(cancel)?;
        inject(&mut failures, "stream-create")?;
        session.stream = Some(backend.create_stream()?);
        session.load_tensors(inventory, options, cancel, &mut failures)?;
        Ok(session)
    }

    /// The steps of `Load` after the stream exists.
    fn load_tensors(
        &mut self,
        inventory: &ModelInventory,
        options: &LoadOptions,
        cancel: CancelCheck<'_>,
        failures: &mut Option<&mut FailureInjector>,
    ) -> Result<()> {
        let backend = self.backend;
        let phase_tensors = inventory.phase_tensor_indices(self.phase);
        if phase_tensors.is_empty() {
            return Err(Error::runtime(format!(
                "MiniMax H3 phase has no tensors: {}",
                self.phase.name()
            )));
        }
        let intervals = build_intervals(inventory, &phase_tensors)?;
        self.mappings.reserve(intervals.len());
        let mut files: Vec<(PathBuf, Arc<MappedFile>)> = Vec::new();
        for interval in intervals {
            cancelled(cancel)?;
            inject(failures, "file-map")?;
            let path = inventory.model_root().join(&interval.shard);
            let length = usize::try_from(interval.end - interval.begin)
                .map_err(|_| Error::runtime("MiniMax H3 mapping is too large"))?;
            let file = match files.iter().find(|(shard, _)| *shard == interval.shard) {
                Some((_, file)) => Arc::clone(file),
                None => {
                    let file = MappedFile::open(&path).map_err(|error| {
                        Error::runtime(format!("cannot map {}: {error}", path.display()))
                    })?;
                    files.push((interval.shard.clone(), Arc::clone(&file)));
                    file
                }
            };
            let begin = interval.begin as usize;
            if begin.checked_add(length).is_none_or(|end| end > file.len()) {
                return Err(Error::runtime(format!(
                    "cannot map {}: range past the end of the file",
                    path.display()
                )));
            }
            self.telemetry.file_backed_bytes += length as u64;
            if options.prefault {
                inject(failures, "prefault")?;
                prefault(&file.bytes()[begin..begin + length]);
                self.telemetry.prefaulted_bytes += length as u64;
            }
            self.mappings.push(Mapping {
                shard: interval.shard,
                file,
                file_offset: interval.begin,
                bytes: length,
                registration: None,
            });
        }

        // `find_mapping`: the interval holding a tensor.
        let find_mapping = |mappings: &[Mapping<B::Registration>], index: usize| {
            let tensor = &inventory.tensors()[index];
            mappings
                .iter()
                .position(|mapping| {
                    mapping.shard == tensor.shard
                        && tensor.file_offset >= mapping.file_offset
                        && tensor.file_offset + tensor.payload_bytes
                            <= mapping.file_offset + mapping.bytes as u64
                })
                .ok_or_else(|| Error::runtime("MiniMax H3 tensor mapping was not found"))
        };

        let stream = self.stream.as_ref().expect("the stream exists before the tensors load");
        if options.mode == ResidencyMode::MappedReadOnly {
            for mapping in &mut self.mappings {
                cancelled(cancel)?;
                inject(failures, "host-register")?;
                let begin = mapping.file_offset as usize;
                mapping.registration = Some(backend.register_read_only_mapped(
                    &mapping.file,
                    begin..begin + mapping.bytes,
                    stream,
                )?);
                self.telemetry.registered_host_bytes += mapping.bytes as u64;
                update_peak(&mut self.telemetry);
            }
            for &index in &phase_tensors {
                let mapping = find_mapping(&self.mappings, index)?;
                let tensor = &inventory.tensors()[index];
                let offset = (tensor.file_offset - self.mappings[mapping].file_offset) as usize;
                self.tensors.push(ResidentTensor {
                    descriptor: index,
                    location: TensorLocation::Mapped { mapping, offset },
                    bytes: tensor.payload_bytes as usize,
                });
            }
        } else {
            let mut total_bytes = 0usize;
            let mut offsets = Vec::with_capacity(phase_tensors.len());
            for &index in &phase_tensors {
                let payload = inventory.tensors()[index].payload_bytes;
                total_bytes = align_up(total_bytes, DEVICE_ALIGNMENT)?;
                offsets.push(total_bytes);
                total_bytes = usize::try_from(payload)
                    .ok()
                    .and_then(|payload| total_bytes.checked_add(payload))
                    .ok_or_else(|| {
                        Error::runtime("MiniMax H3 device weight allocation overflows")
                    })?;
            }
            inject(failures, "weight-allocate")?;
            let weights = self.device_weights.insert(backend.allocate(total_bytes, stream)?);
            self.telemetry.device_weight_bytes = total_bytes as u64;
            update_peak(&mut self.telemetry);
            for (&index, &offset) in phase_tensors.iter().zip(&offsets) {
                cancelled(cancel)?;
                inject(failures, "weight-copy")?;
                let tensor = &inventory.tensors()[index];
                let mapping = &self.mappings[find_mapping(&self.mappings, index)?];
                let source = tensor.file_offset as usize;
                let bytes = tensor.payload_bytes as usize;
                backend.copy_to_device(
                    weights,
                    offset,
                    &mapping.file.bytes()[source..source + bytes],
                    stream,
                )?;
                self.tensors.push(ResidentTensor {
                    descriptor: index,
                    location: TensorLocation::Device { offset },
                    bytes,
                });
            }
            inject(failures, "weight-synchronize")?;
            backend.synchronize(stream)?;
            // The copies are complete: the mappings go.
            self.mappings.clear();
        }

        if options.persistent_bytes != 0 {
            inject(failures, "persistent-allocate")?;
            self.persistent = Some(backend.allocate(options.persistent_bytes, stream)?);
            self.telemetry.persistent_bytes = options.persistent_bytes as u64;
            update_peak(&mut self.telemetry);
        }
        if options.scratch_bytes != 0 {
            inject(failures, "scratch-allocate")?;
            self.scratch = Some(backend.allocate(options.scratch_bytes, stream)?);
            self.telemetry.scratch_bytes = options.scratch_bytes as u64;
            update_peak(&mut self.telemetry);
        }
        cancelled(cancel)
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn mode(&self) -> ResidencyMode {
        self.mode
    }

    pub fn tensors(&self) -> &[ResidentTensor] {
        &self.tensors
    }

    /// `FindTensor` by the inventory's tensor name.
    pub fn find_tensor(&self, inventory: &ModelInventory, name: &str) -> Option<&ResidentTensor> {
        self.tensors.iter().find(|tensor| {
            inventory.tensors().get(tensor.descriptor).is_some_and(|found| found.name == name)
        })
    }

    pub fn telemetry(&self) -> &MemoryTelemetry {
        &self.telemetry
    }

    pub fn stream(&self) -> &B::Stream {
        self.stream.as_ref().expect("a loaded session has its stream")
    }

    /// The phase's device weights (device-copy mode): tensors at
    /// [`TensorLocation::Device`] offsets.
    pub fn device_weights(&self) -> Option<&B::Allocation> {
        self.device_weights.as_ref()
    }

    /// The registration of mapped interval `mapping` (mapped mode): tensors
    /// at [`TensorLocation::Mapped`] offsets.
    pub fn registration(&self, mapping: usize) -> Option<&B::Registration> {
        self.mappings.get(mapping).and_then(|mapping| mapping.registration.as_ref())
    }

    pub fn persistent(&self) -> Option<&B::Allocation> {
        self.persistent.as_ref()
    }

    pub fn scratch(&self) -> Option<&B::Allocation> {
        self.scratch.as_ref()
    }

    pub fn begin_timed_execution(&mut self) {
        self.timed_execution = true;
    }

    pub fn timed_execution(&self) -> bool {
        self.timed_execution
    }
}

impl<B: ResidencyBackend> Drop for PhaseSession<'_, B> {
    /// `Release`: frees scratch, persistent and weights, unregisters and
    /// unmaps the mappings last to first, destroys the stream and releases
    /// the phase.
    fn drop(&mut self) {
        drop(self.scratch.take());
        drop(self.persistent.take());
        drop(self.device_weights.take());
        while let Some(mapping) = self.mappings.pop() {
            drop(mapping.registration);
            drop(mapping.file);
        }
        drop(self.stream.take());
        self.tensors.clear();
        self.telemetry.current_live_bytes = 0;
        if self.phase_lease {
            self.backend.phase_lease().store(false, Ordering::Release);
            self.phase_lease = false;
        }
    }
}

/// The process's page faults and swap (`ReadPageFaults`, `ReadSwapBytes`),
/// for the components' residency telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessFaults {
    pub minor_page_faults: u64,
    pub major_page_faults: u64,
    pub swap_bytes: u64,
}

impl ProcessFaults {
    /// The counters now: the process's faults (`getrusage` in Gufo; the same
    /// process-wide counters from `/proc/self/stat`) and `VmSwap` of
    /// `/proc/self/status`; 0 where a file cannot be read.
    pub fn now() -> Self {
        let (minor_page_faults, major_page_faults) = read_faults();
        Self { minor_page_faults, major_page_faults, swap_bytes: read_swap_bytes() }
    }

    /// Faults and swap growth since `earlier`.
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            minor_page_faults: self.minor_page_faults.saturating_sub(earlier.minor_page_faults),
            major_page_faults: self.major_page_faults.saturating_sub(earlier.major_page_faults),
            swap_bytes: self.swap_bytes.saturating_sub(earlier.swap_bytes),
        }
    }
}

/// Minor and major faults from `/proc/self/stat`.
fn read_faults() -> (u64, u64) {
    let Ok(stat) = fs::read_to_string("/proc/self/stat") else {
        return (0, 0);
    };
    // The fields after the command name, which may hold spaces: the state
    // first, minflt the seventh and majflt the ninth.
    let Some((_, rest)) = stat.rsplit_once(')') else {
        return (0, 0);
    };
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let field = |index: usize| fields.get(index).and_then(|value| value.parse().ok()).unwrap_or(0);
    (field(7), field(9))
}

/// `ReadSwapBytes`: `VmSwap` in bytes.
fn read_swap_bytes() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmSwap:"))
        .and_then(|value| value.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .map_or(0, |kib| kib * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_faults_count_up() {
        let before = ProcessFaults::now();
        let touched = vec![1u8; 1 << 20];
        std::hint::black_box(&touched);
        let after = ProcessFaults::now();
        assert!(after.minor_page_faults >= before.minor_page_faults);
        assert_eq!(before.since(&after).minor_page_faults, 0);
    }

    #[test]
    fn alignment_rounds_up() {
        assert_eq!(align_up(0, 256).unwrap(), 0);
        assert_eq!(align_up(1, 256).unwrap(), 256);
        assert_eq!(align_up(256, 256).unwrap(), 256);
        assert!(align_up(usize::MAX, 256).is_err());
    }
}
