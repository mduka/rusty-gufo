//! The hardware and software inventory (`system_inventory.cpp`). The
//! toolchain fields describe this build: its compiler, language edition and
//! the ROCm release it was built against and runs on. Every field comes from
//! the host or is "unknown"; unlike C++, nothing defaults to a Strix Halo.

use std::collections::BTreeMap;
use std::fmt::Write;

use super::sysfs::{GttInfo, LinuxSysfs, SysfsGpuDevice};

/// The compiler of this binary, e.g. "rustc 1.98.1".
pub const COMPILER: &str = env!("GUFO_RUSTC_VERSION");
/// The language standard of the host code.
pub const LANGUAGE_STANDARD: &str = "Rust 2024";
/// A field no source reported.
pub const UNKNOWN: &str = "unknown";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuInventory {
    pub model_name: String,
    pub vendor: String,
    pub architecture: String,
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub numa_nodes: u32,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryInventory {
    /// Host physical memory. In a container whose `/proc/meminfo` reports
    /// its cgroup limit (LXCFS), the NUMA node total.
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub free_bytes: u64,
    /// The process's cgroup v2 memory limit; 0 without one.
    pub cgroup_limit_bytes: u64,
    pub memory_type: String,
    pub is_unified: bool,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInventory {
    pub name: String,
    pub architecture: String,
    pub raw_arch_name: String,
    pub compute_units: u32,
    pub total_memory_bytes: u64,
    pub driver_name: String,
    pub pci_id: String,
    pub pci_slot: String,
    pub power_mode: String,
    /// HIP's index of the RDNA 3.5 card, matched by PCI slot: HIP numbers
    /// its devices in ROCr topology order, so with a discrete AMD GPU in the
    /// machine the iGPU need not be device 0, on which inference runs. -1
    /// when no HIP device matches the sysfs card.
    pub hip_device_index: i32,
    /// The amdgpu GTT pool; absent without DRM sysfs.
    pub gtt: Option<GttInfo>,
    pub clock_state: String,
    pub temperatures: BTreeMap<String, String>,
    pub availability: String,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolchainInventory {
    pub kernel_release: String,
    pub amdgpu_status: String,
    pub rocm_version: String,
    pub compiler: String,
    pub language_standard: String,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemInventory {
    pub cpu: CpuInventory,
    pub memory: MemoryInventory,
    pub gpu: GpuInventory,
    pub toolchain: ToolchainInventory,
}

impl Default for SystemInventory {
    fn default() -> Self {
        Self {
            cpu: CpuInventory {
                model_name: String::new(),
                vendor: String::new(),
                architecture: "x86_64".into(),
                logical_cores: 0,
                physical_cores: 0,
                numa_nodes: 1,
                source: "/proc/cpuinfo".into(),
            },
            memory: MemoryInventory {
                total_bytes: 0,
                available_bytes: 0,
                free_bytes: 0,
                cgroup_limit_bytes: 0,
                memory_type: UNKNOWN.into(),
                is_unified: false,
                source: "/proc/meminfo".into(),
            },
            gpu: GpuInventory {
                name: UNKNOWN.into(),
                architecture: UNKNOWN.into(),
                raw_arch_name: String::new(),
                compute_units: 0,
                total_memory_bytes: 0,
                driver_name: UNKNOWN.into(),
                pci_id: UNKNOWN.into(),
                pci_slot: String::new(),
                power_mode: UNKNOWN.into(),
                hip_device_index: -1,
                gtt: None,
                clock_state: "unavailable (sysfs unreadable or power-managed)".into(),
                temperatures: BTreeMap::new(),
                availability: UNKNOWN.into(),
                source: "HIP + /sys/class/drm".into(),
            },
            toolchain: ToolchainInventory {
                kernel_release: String::new(),
                amdgpu_status: UNKNOWN.into(),
                rocm_version: gufo_hip::BUILD_ROCM_VERSION.into(),
                compiler: COMPILER.into(),
                language_standard: LANGUAGE_STANDARD.into(),
                source: "Build Toolchain + Linux UAPI".into(),
            },
        }
    }
}

/// `EscapeJsonStr` of the inventory: quotes, backslashes, newlines, tabs.
pub(super) fn escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            _ => escaped.push(character),
        }
    }
    escaped
}

/// The architecture of an RDNA 3.5 APU by its PCI device ID, the only
/// identifier sysfs gives without HIP (`Rdna35PciArch` of Gufo's
/// `arch.hpp`, Gufo #682): Strix Point (gfx1150) is 1002:150e, Strix Halo
/// (gfx1151) 1002:1586, 1587 or 1588. This build runs on gfx1151 only.
pub(super) fn rdna35_pci_arch(pci_id: &str) -> Option<&'static str> {
    if pci_id.contains("1002:150e") {
        Some("gfx1150")
    } else if ["1002:1586", "1002:1587", "1002:1588"].iter().any(|id| pci_id.contains(id)) {
        Some("gfx1151")
    } else {
        None
    }
}

/// The DRM card that carries the RDNA 3.5 iGPU (`SelectRdna35Device`):
/// `/sys/class/drm` lists cards in index order, so with a discrete AMD GPU
/// the lowest card is that GPU, whose PCI ID, compute units and GTT would
/// otherwise describe the machine.
pub(super) fn select_rdna35_device(gpus: &[SysfsGpuDevice]) -> Option<&SysfsGpuDevice> {
    gpus.iter().find(|gpu| rdna35_pci_arch(&gpu.pci_id).is_some())
}

/// The HIP device at `slot`, a sysfs PCI slot, compared in lower case; HIP
/// numbers its devices independently of `/sys/class/drm`.
fn hip_device_at(slot: &str, count: i32) -> Option<i32> {
    let want = slot.to_ascii_lowercase();
    (0..count).find(|&device| {
        gufo_hip::device_pci_bus_id(device).is_ok_and(|have| have.to_ascii_lowercase() == want)
    })
}

/// Collects the inventory from `sysfs` and the HIP device of the RDNA 3.5
/// card (Gufo #682): the card is matched to HIP's devices by PCI slot, so
/// that the name, architecture and compute units describe one part.
pub fn collect(sysfs: &LinuxSysfs) -> SystemInventory {
    let mut inventory = SystemInventory::default();
    if let Some(cpu) = sysfs.query_cpu_info() {
        inventory.cpu.model_name = cpu.model_name;
        inventory.cpu.vendor = cpu.vendor_id;
        inventory.cpu.architecture = cpu.architecture;
        inventory.cpu.logical_cores = cpu.logical_cores;
        inventory.cpu.physical_cores = cpu.physical_cores;
        inventory.cpu.numa_nodes = cpu.numa_nodes;
    } else {
        inventory.cpu.model_name = "unavailable (could not read /proc/cpuinfo)".into();
    }
    if let Some(memory) = sysfs.query_mem_info() {
        inventory.memory.total_bytes = memory.total_bytes;
        inventory.memory.available_bytes = memory.available_bytes;
        inventory.memory.free_bytes = memory.free_bytes;
        // LXCFS reports the container's limit as MemTotal; the node files
        // still count the host's RAM, which the GTT limit is measured
        // against.
        if let Some(nodes) = sysfs.query_node_mem_total()
            && nodes > inventory.memory.total_bytes
        {
            inventory.memory.total_bytes = nodes;
        }
        inventory.memory.cgroup_limit_bytes = sysfs.query_cgroup_memory_limit().unwrap_or(0);
    }
    inventory.toolchain.kernel_release = sysfs.kernel_release().unwrap_or_else(|| "unknown".into());
    inventory.toolchain.amdgpu_status = sysfs.module_state("amdgpu");

    // Prefer the card that is the RDNA 3.5 iGPU over a discrete AMD GPU in
    // the same machine.
    let gpus = sysfs.query_drm_gpu_devices();
    let selected = select_rdna35_device(&gpus).cloned();
    let mut kfd_compute_units = 0;
    if let Some(primary) = selected.clone().or_else(|| gpus.into_iter().next()) {
        kfd_compute_units = primary.compute_units;
        let gpu = &mut inventory.gpu;
        gpu.driver_name =
            if primary.driver.is_empty() { "amdgpu".into() } else { primary.driver.clone() };
        gpu.pci_id = primary.pci_id.clone();
        gpu.pci_slot = primary.pci_slot;
        gpu.power_mode = primary.power_mode;
        gpu.gtt = primary.gtt;
        if let Some(clock_state) = primary.clock_state {
            gpu.clock_state = clock_state;
        }
        gpu.temperatures = primary.hwmon_sensors;
        if primary.compute_units != 0 {
            gpu.compute_units = primary.compute_units;
        }
        if let Some(architecture) = rdna35_pci_arch(&primary.pci_id) {
            gpu.architecture = architecture.into();
            gpu.availability = "available".into();
        } else {
            gpu.architecture = primary.pci_id.clone();
            gpu.availability = format!("unsupported GPU ({})", primary.pci_id);
        }
    }

    let mut integrated = None;
    let slot = selected.as_ref().map(|card| card.pci_slot.as_str()).filter(|slot| !slot.is_empty());
    match gufo_hip::device_count() {
        Ok(count) if count > 0 => {
            // Without an RDNA 3.5 card, HIP's first device.
            let chosen = match slot {
                Some(slot) => hip_device_at(slot, count),
                None => Some(0),
            };
            if let Some(chosen) = chosen {
                inventory.gpu.hip_device_index = chosen;
                if let Ok(properties) = gufo_hip::device_properties(chosen) {
                    integrated = Some(properties.integrated);
                    let gpu = &mut inventory.gpu;
                    gpu.name = properties.name;
                    gpu.total_memory_bytes = properties.total_global_memory;
                    // multiProcessorCount counts WGPs (two CUs each) when HIP
                    // runs in WGP mode, the RDNA default; prefer the KFD CU
                    // count rocminfo reports.
                    if kfd_compute_units == 0 {
                        gpu.compute_units = properties.multiprocessor_count as u32;
                    }
                    // The driver's architecture: gfx1150 and gfx1151 are
                    // distinct machines and must not share a fingerprint.
                    if let Some(architecture) = ["gfx1151", "gfx1150"]
                        .into_iter()
                        .find(|architecture| properties.arch_name.starts_with(architecture))
                    {
                        gpu.architecture = architecture.into();
                        gpu.availability = "available".into();
                    } else {
                        gpu.architecture = properties.arch_name.clone();
                        gpu.availability = "unsupported architecture".into();
                    }
                    gpu.raw_arch_name = properties.arch_name;
                }
            } else {
                // The sysfs inventory already identifies the card; HIP's
                // numbers would come from another device.
                inventory.gpu.availability = format!(
                    "available (no HIP device matches the RDNA 3.5 card {}; run with \
                     ROCR_VISIBLE_DEVICES=<index>)",
                    slot.unwrap_or_default()
                );
            }
        }
        result => {
            let code = result.err().map_or(0, |error| error.code);
            inventory.gpu.availability = format!("unavailable ({})", gufo_hip::error_name(code));
        }
    }
    // Strix Halo is an APU and takes only LPDDR5X; other memory types are
    // not readable without privileges (DMI).
    let strix_halo = inventory.gpu.architecture == "gfx1151";
    inventory.memory.is_unified = integrated.unwrap_or(strix_halo);
    inventory.memory.memory_type = match (inventory.memory.is_unified, strix_halo) {
        (true, true) => "LPDDR5X (Unified)",
        (true, false) => "unknown (Unified)",
        (false, _) => UNKNOWN,
    }
    .into();
    inventory
}

impl SystemInventory {
    pub fn to_json(&self) -> String {
        let (cpu, memory, gpu, toolchain) = (&self.cpu, &self.memory, &self.gpu, &self.toolchain);
        let mut out = String::from("{\n");
        let _ = write!(
            out,
            "  \"cpu\": {{\n    \"modelName\": \"{}\",\n    \"vendor\": \"{}\",\n    \
             \"architecture\": \"{}\",\n    \"logicalCores\": {},\n    \
             \"physicalCores\": {},\n    \"numaNodes\": {},\n    \"source\": \"{}\"\n  }},\n",
            escape(&cpu.model_name),
            escape(&cpu.vendor),
            escape(&cpu.architecture),
            cpu.logical_cores,
            cpu.physical_cores,
            cpu.numa_nodes,
            escape(&cpu.source)
        );
        let _ = write!(
            out,
            "  \"memory\": {{\n    \"totalBytes\": {},\n    \"availableBytes\": {},\n    \
             \"freeBytes\": {},\n{}    \"memoryType\": \"{}\",\n    \"isUnified\": {},\n    \
             \"source\": \"{}\"\n  }},\n",
            memory.total_bytes,
            memory.available_bytes,
            memory.free_bytes,
            if memory.cgroup_limit_bytes != 0 {
                format!("    \"cgroupLimitBytes\": {},\n", memory.cgroup_limit_bytes)
            } else {
                String::new()
            },
            escape(&memory.memory_type),
            memory.is_unified,
            escape(&memory.source)
        );
        let _ = write!(
            out,
            "  \"gpu\": {{\n    \"name\": \"{}\",\n    \"architecture\": \"{}\",\n    \
             \"rawArchName\": \"{}\",\n    \"computeUnits\": {},\n    \
             \"totalMemoryBytes\": {},\n    \"driverName\": \"{}\",\n    \"pciId\": \"{}\",\n    \
             \"pciSlot\": \"{}\",\n    \"powerMode\": \"{}\",\n    \"clockState\": \"{}\",\n    \
             \"availability\": \"{}\",\n    \"temperatures\": {{",
            escape(&gpu.name),
            escape(&gpu.architecture),
            escape(&gpu.raw_arch_name),
            gpu.compute_units,
            gpu.total_memory_bytes,
            escape(&gpu.driver_name),
            escape(&gpu.pci_id),
            escape(&gpu.pci_slot),
            escape(&gpu.power_mode),
            escape(&gpu.clock_state),
            escape(&gpu.availability)
        );
        if gpu.temperatures.is_empty() {
            out.push_str("},\n");
        } else {
            out.push('\n');
            for (index, (key, value)) in gpu.temperatures.iter().enumerate() {
                let _ = write!(out, "      \"{}\": \"{}\"", escape(key), escape(value));
                if index + 1 < gpu.temperatures.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("    },\n");
        }
        let _ = write!(out, "    \"source\": \"{}\"\n  }},\n", escape(&gpu.source));
        let _ = write!(
            out,
            "  \"toolchain\": {{\n    \"kernelRelease\": \"{}\",\n    \
             \"amdgpuStatus\": \"{}\",\n    \"rocmVersion\": \"{}\",\n    \
             \"cxxCompiler\": \"{}\",\n    \"cppStandard\": \"{}\",\n    \
             \"source\": \"{}\"\n  }}\n}}\n",
            escape(&toolchain.kernel_release),
            escape(&toolchain.amdgpu_status),
            escape(&toolchain.rocm_version),
            escape(&toolchain.compiler),
            escape(&toolchain.language_standard),
            escape(&toolchain.source)
        );
        out
    }

    pub fn to_human(&self) -> String {
        const GIB: u64 = 1 << 30;
        let limit = match self.memory.cgroup_limit_bytes {
            0 => String::new(),
            bytes if bytes < GIB => format!("Memory Limit        : {} MiB (cgroup)\n", bytes >> 20),
            bytes => format!("Memory Limit        : {} GiB (cgroup)\n", bytes / GIB),
        };
        format!(
            "=== Hardware and Software Inventory ===\n\n\
             CPU Model           : {} ({} threads, {})\n\
             System Memory       : {} GiB ({})\n\
             {limit}\
             GPU Model           : {} [{}, {} CUs] ({})\n\
             Linux Kernel        : {}\n\
             ROCm Version        : {}\n",
            self.cpu.model_name,
            self.cpu.logical_cores,
            self.cpu.architecture,
            self.memory.total_bytes / GIB,
            self.memory.memory_type,
            self.gpu.name,
            self.gpu.architecture,
            self.gpu.compute_units,
            self.gpu.availability,
            self.toolchain.kernel_release,
            self.toolchain.rocm_version
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &std::path::Path, path: &str, content: &str) {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, content).expect("write");
    }

    /// An LXC container (Gufo #2030, #2066): `/proc/meminfo` is LXCFS's view
    /// of the 92 GiB `memory.max`, the NUMA node file still counts the
    /// host's 188 GiB, and the limit sits on the container's cgroup above a
    /// service that says "max". `collect` would open the HIP runtime, so the
    /// sysfs queries and the reports are checked apart.
    #[test]
    fn a_container_reports_host_memory_and_its_limit() {
        const GIB: u64 = 1 << 30;
        let root = tempfile::tempdir().expect("tempdir");
        let lxc = root.path();
        write(
            lxc,
            "proc/meminfo",
            "MemTotal:       96468992 kB\nMemFree:        90000000 kB\n\
             MemAvailable:   93032328 kB\n",
        );
        write(
            lxc,
            "sys/devices/system/node/node0/meminfo",
            "Node 0 MemTotal:       197132288 kB\nNode 0 MemFree:         20000000 kB\n",
        );
        write(lxc, "proc/self/cgroup", "0::/system.slice/gufo.service\n");
        write(lxc, "sys/fs/cgroup/memory.max", &format!("{}\n", 92 * GIB));
        write(lxc, "sys/fs/cgroup/system.slice/gufo.service/memory.max", "max\n");
        let container = LinuxSysfs::new(&lxc.join("sys"), &lxc.join("proc"));
        assert_eq!(
            container.query_node_mem_total(),
            Some(197_132_288 * 1024),
            "the node files report the host's memory"
        );
        assert_eq!(
            container.query_cgroup_memory_limit(),
            Some(92 * GIB),
            "the limit of a limited ancestor is found"
        );
        let mut inventory = SystemInventory::default();
        inventory.memory.total_bytes = 197_132_288 * 1024;
        inventory.memory.cgroup_limit_bytes = 92 * GIB;
        assert!(
            inventory.to_human().contains("Memory Limit        : 92 GiB (cgroup)\n"),
            "the human report names the limit"
        );
        assert!(
            inventory.to_json().contains(&format!("\"cgroupLimitBytes\": {},\n", 92 * GIB)),
            "the JSON report names the limit"
        );
        inventory.memory.cgroup_limit_bytes = 512 << 20;
        assert!(inventory.to_human().contains("Memory Limit        : 512 MiB (cgroup)\n"));
        inventory.memory.cgroup_limit_bytes = 0;
        assert!(
            !inventory.to_human().contains("Memory Limit")
                && !inventory.to_json().contains("cgroupLimitBytes"),
            "no limit, no line"
        );
        write(lxc, "sys/fs/cgroup/memory.max", "max\n");
        assert_eq!(
            container.query_cgroup_memory_limit(),
            None,
            "unlimited cgroups report no limit"
        );
        assert_eq!(
            LinuxSysfs::new(&lxc.join("none"), &lxc.join("none")).query_node_mem_total(),
            None,
            "without node files there is no node total"
        );
    }

    /// A laptop with a discrete AMD GPU enumerated first: the RDNA 3.5 card
    /// is selected by its PCI device ID, which amdgpu prints in upper case,
    /// with its own compute units and GTT (`linux_sysfs_test.cpp`, Gufo
    /// #682).
    #[test]
    fn the_rdna35_card_is_selected_over_a_discrete_gpu() {
        let root = tempfile::tempdir().expect("tempdir");
        let sys = root.path().join("sys");
        let nodes = "class/kfd/kfd/topology/nodes";
        // location_id = bus << 8 | device << 3 | function: 03:00.0 is 768,
        // c4:00.0 50176.
        write(
            &sys,
            &format!("{nodes}/0/properties"),
            "cpu_cores_count 0\nsimd_count 128\nsimd_per_cu 2\nlocation_id 768\ndomain 0\n",
        );
        write(
            &sys,
            &format!("{nodes}/1/properties"),
            "cpu_cores_count 0\nsimd_count 32\nsimd_per_cu 2\nlocation_id 50176\ndomain 0\n",
        );
        // card0: a Radeon 7600M XT (RDNA 3, gfx1102).
        write(
            &sys,
            "class/drm/card0/device/uevent",
            "DRIVER=amdgpu\nPCI_ID=1002:7480\nPCI_SLOT_NAME=0000:03:00.0\n",
        );
        write(&sys, "class/drm/card0/device/mem_info_gtt_total", "1\n");
        // card1: the Strix Point iGPU, its ID in upper case.
        write(
            &sys,
            "class/drm/card1/device/uevent",
            "DRIVER=amdgpu\nPCI_ID=1002:150E\nPCI_SLOT_NAME=0000:c4:00.0\n",
        );
        write(&sys, "class/drm/card1/device/mem_info_gtt_total", "51539607552\n");
        write(&sys, "class/drm/card1/device/mem_info_gtt_used", "25833472\n");
        let sysfs = LinuxSysfs::new(&sys, &root.path().join("proc"));
        let cards = sysfs.query_drm_gpu_devices();
        assert_eq!(cards.len(), 2, "both DRM cards are enumerated");
        let rdna = select_rdna35_device(&cards).expect("the RDNA 3.5 card");
        assert_eq!(rdna.card_name, "card1");
        assert_eq!(rdna.pci_id, "1002:150e", "the PCI ID in lower case, as HIP spells it");
        assert_eq!(rdna.compute_units, 16);
        assert_eq!(rdna.gtt.map(|gtt| gtt.total_bytes), Some(51_539_607_552));
        assert_eq!(rdna35_pci_arch(&rdna.pci_id), Some("gfx1150"));
        for id in ["1002:1586", "1002:1587", "1002:1588"] {
            assert_eq!(rdna35_pci_arch(id), Some("gfx1151"), "{id}");
        }
        assert_eq!(rdna35_pci_arch("1002:7480"), None);
        let discrete: Vec<_> = cards.into_iter().filter(|card| card.card_name == "card0").collect();
        assert!(select_rdna35_device(&discrete).is_none());
    }
}
