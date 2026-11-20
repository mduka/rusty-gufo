//! Device memory for the large-request checks (`hip/memory.hpp`), Linux
//! path: `hipMemGetInfo` free memory is what the process can still
//! allocate. Gufo's Windows DXGI segment accounting is not ported.

use gufo_hip::device_memory;

const MIB: u64 = 1 << 20;

/// `DeviceMemory`: one reading of the device and host memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceMemory {
    /// `hipMemGetInfo` free and total bytes; `None` when the query failed.
    pub hip: Option<(u64, u64)>,
    /// `MemAvailable` of `/proc/meminfo`.
    pub host_available: u64,
}

impl DeviceMemory {
    /// `QueryDeviceMemory`.
    pub fn query() -> Self {
        Self {
            hip: device_memory()
                .ok()
                .map(|(free, total)| (free as u64, total as u64)),
            host_available: host_available(),
        }
    }

    /// `Available`: the free device memory; without a reading the check is
    /// skipped (`u64::MAX`) rather than refusing every large request.
    pub fn available(&self) -> u64 {
        self.hip.map_or(u64::MAX, |(free, _)| free)
    }

    /// `Describe`: the reading as log fields.
    pub fn describe(&self) -> String {
        let (free, total) = self.hip.unwrap_or_default();
        format!(
            "hip_free_mib={} hip_total_mib={} host_available_mib={}",
            free / MIB,
            total / MIB,
            self.host_available / MIB
        )
    }
}

/// `platform::AvailableMemoryBytes`: `MemAvailable`, 0 when unreadable.
fn host_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|rest| rest.split_whitespace().next())
                    .and_then(|kib| kib.parse::<u64>().ok())
            })
        })
        .map_or(0, |kib| kib * 1024)
}

/// A memory event of a large request, which Gufo's engine logs at Info
/// level itself. The model crate has no logger: the caller logs
/// [`MemoryEvent::line`] (from `Metrics::memory_check` after a generation,
/// or from the refusal).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryEvent {
    /// `event=memory_check`: the estimate before the condition caches fill.
    Check {
        need: u64,
        available: u64,
        memory: DeviceMemory,
    },
    /// `event=memory_exhausted`: free memory fell below 512 MiB before a
    /// step.
    Exhausted { step: usize, memory: DeviceMemory },
}

impl MemoryEvent {
    /// The C++ log message (component `image`).
    pub fn line(&self) -> String {
        match self {
            Self::Check {
                need,
                available,
                memory,
            } => format!(
                "event=memory_check need_mib={} available_mib={} {}",
                need >> 20,
                available >> 20,
                memory.describe()
            ),
            Self::Exhausted { step, memory } => {
                format!("event=memory_exhausted step={step} {}", memory.describe())
            }
        }
    }
}
