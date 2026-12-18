//! Host facts from `/proc`, `/sys` and `uname` (`linux_sysfs.cpp`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostCpuInfo {
    pub model_name: String,
    pub vendor_id: String,
    pub architecture: String,
    pub logical_cores: u32,
    pub physical_cores: u32,
    pub numa_nodes: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostMemInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub free_bytes: u64,
}

/// The amdgpu GTT pool: the system memory the GPU can map
/// (`mem_info_gtt_total`, `mem_info_gtt_used`), and beside it the VRAM, on an
/// APU the memory the BIOS reserves for the GPU (`mem_info_vram_total`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GttInfo {
    pub total_bytes: u64,
    pub used_bytes: u64,
    /// 0 when the driver does not report it.
    pub vram_total_bytes: u64,
}

/// The GTT size the README's memory settings recommend: RAM less 4 GiB.
pub const fn recommended_gtt_bytes(ram_bytes: u64) -> u64 {
    const SYSTEM_SHARE: u64 = 4 << 30;
    ram_bytes.saturating_sub(SYSTEM_SHARE)
}

/// True when `gtt_bytes` is more than 1 GiB below the recommended size; the
/// slack absorbs MiB rounding of `amdgpu.gttsize`. The sum wraps as Gufo's
/// unsigned arithmetic does.
pub const fn gtt_below_recommended(gtt_bytes: u64, ram_bytes: u64) -> bool {
    gtt_bytes.wrapping_add(1 << 30) < recommended_gtt_bytes(ram_bytes)
}

/// True when the BIOS reserves more than 1 GiB above the 512 MiB minimum
/// the README's memory settings recommend. The reserve is missing from
/// MemTotal, so GTT advice derived from MemTotal is wrong until it is
/// lowered.
pub const fn carve_out_above_minimum(vram_bytes: u64) -> bool {
    vram_bytes > (512 << 20) + (1 << 30)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SysfsGpuDevice {
    pub card_name: String,
    pub pci_id: String,
    pub pci_slot: String,
    pub driver: String,
    pub vendor_id: String,
    pub device_id: String,
    pub power_mode: String,
    /// Compute units from the matching KFD topology node, as `rocminfo` and
    /// ROCr report them (`simd_count / simd_per_cu`); 0 when no node
    /// matches. HIP's `multiProcessorCount` halves this in WGP mode, the
    /// RDNA default.
    pub compute_units: u32,
    /// The current core and memory clock levels (`pp_dpm_sclk`,
    /// `pp_dpm_mclk`), e.g. "sclk 2900Mhz, mclk 1000Mhz".
    pub clock_state: Option<String>,
    /// Absent when the driver does not expose the GTT counters.
    pub gtt: Option<GttInfo>,
    pub hwmon_sensors: BTreeMap<String, String>,
}

/// Reads below a sysfs and a procfs root, so tests can supply fixtures.
pub struct LinuxSysfs {
    sys_root: PathBuf,
    proc_root: PathBuf,
}

impl Default for LinuxSysfs {
    fn default() -> Self {
        Self::new(Path::new("/sys"), Path::new("/proc"))
    }
}

fn trim(text: &str) -> &str {
    text.trim_matches([' ', '\t', '\r', '\n'])
}

/// `std::from_chars` into `uint32_t`: the leading digits, or 0 when there
/// are none or they overflow.
fn parse_uint(text: &str) -> u32 {
    let end = text.find(|c: char| !c.is_ascii_digit()).unwrap_or(text.len());
    text[..end].parse().unwrap_or(0)
}

/// `sscanf("%x")`: the leading hex digits of `text` and the rest, `None`
/// without any.
fn scan_hex(text: &str) -> Option<(u32, &str)> {
    let end = text.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(text.len());
    Some((u32::from_str_radix(&text[..end], 16).ok()?, &text[end..]))
}

/// A PCI slot `DDDD:BB:DD.F` as (domain, bus, device, function), as
/// `sscanf("%x:%x:%x.%x")` reads it.
fn parse_pci_slot(slot: &str) -> Option<(u32, u32, u32, u32)> {
    let (domain, rest) = scan_hex(slot)?;
    let (bus, rest) = scan_hex(rest.strip_prefix(':')?)?;
    let (device, rest) = scan_hex(rest.strip_prefix(':')?)?;
    let (function, _) = scan_hex(rest.strip_prefix('.')?)?;
    Some((domain, bus, device, function))
}

/// `std::from_chars` into `uint64_t` over all of `text`: digits only, `None`
/// when there are none, anything follows them or they overflow.
fn parse_uint64(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// `std::istream >> std::uint64_t`: an optional sign and digits; a negative
/// value wraps as in `strtoull`, and none or an overflow fail.
fn stream_u64(text: &str) -> Option<u64> {
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
    let value: u64 = digits[..end].parse().ok()?;
    Some(if negative { value.wrapping_neg() } else { value })
}

impl LinuxSysfs {
    pub fn new(sys_root: &Path, proc_root: &Path) -> Self {
        let absolute = |path: &Path| std::path::absolute(path).unwrap_or_else(|_| path.into());
        Self { sys_root: absolute(sys_root), proc_root: absolute(proc_root) }
    }

    /// The trimmed contents of `path`, or of `path` below the sysfs root when
    /// `path` does not exist.
    pub fn read_file(&self, path: &Path) -> Option<String> {
        let target = if path.exists() { path.to_path_buf() } else { self.sys_root.join(path) };
        let bytes = fs::read(target).ok()?;
        Some(trim(&String::from_utf8_lossy(&bytes)).to_string())
    }

    /// The kernel release of `uname`.
    pub fn kernel_release(&self) -> Option<String> {
        Some(rustix::system::uname().release().to_string_lossy().into_owned())
    }

    pub fn query_cpu_info(&self) -> Option<HostCpuInfo> {
        let content = self.read_file(&self.proc_root.join("cpuinfo"))?;
        let mut info = HostCpuInfo {
            model_name: String::new(),
            vendor_id: String::new(),
            architecture: "x86_64".into(),
            logical_cores: 0,
            physical_cores: 0,
            numa_nodes: 1,
        };
        let mut processors = 0u32;
        let mut physical_ids = BTreeSet::new();
        for line in content.split('\n') {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let (key, value) = (trim(key), trim(value));
            match key {
                "model name" if info.model_name.is_empty() => info.model_name = value.into(),
                "vendor_id" if info.vendor_id.is_empty() => info.vendor_id = value.into(),
                "processor" => processors += 1,
                "siblings" if info.logical_cores == 0 => info.logical_cores = parse_uint(value),
                "cpu cores" if info.physical_cores == 0 => {
                    info.physical_cores = parse_uint(value);
                }
                "physical id" => {
                    physical_ids.insert(value.to_string());
                }
                _ => {}
            }
        }
        if info.logical_cores == 0 {
            info.logical_cores = processors;
        }
        if info.physical_cores == 0 {
            info.physical_cores = processors / 2;
        }
        info.numa_nodes = if physical_ids.is_empty() { 1 } else { physical_ids.len() as u32 };
        Some(info)
    }

    pub fn query_mem_info(&self) -> Option<HostMemInfo> {
        let content = self.read_file(&self.proc_root.join("meminfo"))?;
        let mut info = HostMemInfo::default();
        for line in content.split('\n') {
            let Some((key, rest)) = line.split_once(':') else {
                continue;
            };
            let Some(kib) = stream_u64(trim(rest)) else {
                continue;
            };
            let bytes = kib.wrapping_mul(1024);
            match trim(key) {
                "MemTotal" => info.total_bytes = bytes,
                "MemAvailable" => info.available_bytes = bytes,
                "MemFree" => info.free_bytes = bytes,
                _ => {}
            }
        }
        Some(info)
    }

    /// Physical memory over the NUMA nodes
    /// (`devices/system/node/node*/meminfo` MemTotal). A container's
    /// `/proc/meminfo` may report its cgroup limit instead (LXCFS); the node
    /// files keep the host's figure (`QueryNodeMemTotal`).
    pub fn query_node_mem_total(&self) -> Option<u64> {
        let nodes = self.sys_root.join("devices/system/node");
        let mut total = 0u64;
        let mut found = false;
        for entry in fs::read_dir(nodes).into_iter().flatten().flatten() {
            if !entry.file_name().to_string_lossy().starts_with("node") {
                continue;
            }
            let Ok(content) = fs::read_to_string(entry.path().join("meminfo")) else {
                continue;
            };
            // "Node 0 MemTotal:       131156748 kB"
            let kib = content.lines().find_map(|line| {
                let mut fields = line.split_whitespace();
                let (_, _, key) = (fields.next()?, fields.next()?, fields.next()?);
                if key != "MemTotal:" {
                    return None;
                }
                stream_u64(fields.next()?)
            });
            if let Some(kib) = kib {
                total = total.wrapping_add(kib.wrapping_mul(1024));
                found = true;
            }
        }
        (found && total != 0).then_some(total)
    }

    /// The process's cgroup v2 memory limit: the smallest `memory.max` from
    /// its cgroup (`<proc>/self/cgroup`) up to `<sys>/fs/cgroup`; `None`
    /// without one (`QueryCgroupMemoryLimit`).
    pub fn query_cgroup_memory_limit(&self) -> Option<u64> {
        let membership = self.read_file(&self.proc_root.join("self/cgroup"))?;
        let relative = membership.lines().find_map(|line| line.strip_prefix("0::/"))?;
        if Path::new(relative).has_root() || relative.split('/').any(|part| part == "..") {
            return None;
        }
        // A child may say "max" beneath a limited ancestor: walk to the
        // root.
        let root = self.sys_root.join("fs/cgroup");
        let mut path = root.join(relative);
        let mut limit: Option<u64> = None;
        loop {
            if let Some(value) = fs::read_to_string(path.join("memory.max"))
                .ok()
                .and_then(|text| parse_uint64(trim(&text)))
            {
                limit = Some(limit.map_or(value, |limit| limit.min(value)));
            }
            if path == root || !path.pop() {
                break;
            }
        }
        limit
    }

    /// The state of kernel module `name`: "loaded" when it is live,
    /// "built-in" when the kernel has it without a module, else "not
    /// loaded" or the module's transitional state.
    pub fn module_state(&self, name: &str) -> String {
        let module = self.sys_root.join("module").join(name);
        match self.read_file(&module.join("initstate")) {
            Some(state) if state == "live" => "loaded".into(),
            Some(state) => state,
            None if module.is_dir() => "built-in".into(),
            None => "not loaded".into(),
        }
    }

    /// The level marked current in a `pp_dpm_*` table, e.g. "2900Mhz".
    fn current_level(&self, path: &Path) -> Option<String> {
        let table = self.read_file(path)?;
        table.split('\n').find_map(|line| {
            let level = trim(line.strip_suffix('*')?);
            let (_, value) = level.split_once(':')?;
            Some(trim(value).to_string())
        })
    }

    /// Compute units of the KFD topology node at PCI slot `pci_slot`
    /// (`DDDD:BB:DD.F`), or `None` when KFD exposes no matching GPU node.
    pub fn query_kfd_compute_units(&self, pci_slot: &str) -> Option<u32> {
        // KFD encodes the PCI address as domain plus location_id = bus << 8 |
        // device << 3 | function, the layout ROCr decodes for its BDF id.
        let (domain, bus, device, function) = parse_pci_slot(pci_slot)?;
        let location = u64::from((bus << 8) | (device << 3) | function);
        let nodes = self.sys_root.join("class/kfd/kfd/topology/nodes");
        for node in fs::read_dir(nodes).ok()? {
            let Ok(node) = node else {
                break;
            };
            let Some(properties) = self.read_file(&node.path().join("properties")) else {
                continue;
            };
            // `stream >> key >> value` until a value fails to parse.
            let mut values = BTreeMap::new();
            let mut words = properties.split_whitespace();
            while let (Some(key), Some(value)) = (words.next(), words.next()) {
                let Some(value) = stream_u64(value) else {
                    break;
                };
                values.insert(key, value);
            }
            let field = |name: &str| values.get(name).copied().unwrap_or(0);
            if field("simd_count") == 0
                || field("simd_per_cu") == 0
                || field("location_id") != location
                || field("domain") != u64::from(domain)
            {
                continue;
            }
            return Some((field("simd_count") / field("simd_per_cu")) as u32);
        }
        None
    }

    /// The DRM cards (`cardN` without connector suffix) in directory order.
    pub fn query_drm_gpu_devices(&self) -> Vec<SysfsGpuDevice> {
        let mut devices = Vec::new();
        let Ok(entries) = fs::read_dir(self.sys_root.join("class/drm")) else {
            return devices;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                break;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let device = entry.path().join("device");
            if !device.exists() {
                continue;
            }
            let mut gpu = SysfsGpuDevice {
                card_name: name,
                vendor_id: self.read_file(&device.join("vendor")).unwrap_or_default(),
                device_id: self.read_file(&device.join("device")).unwrap_or_default(),
                ..SysfsGpuDevice::default()
            };
            if let Some(uevent) = self.read_file(&device.join("uevent")) {
                for line in uevent.split('\n') {
                    if let Some(driver) = line.strip_prefix("DRIVER=") {
                        gpu.driver = driver.into();
                    } else if let Some(pci_id) = line.strip_prefix("PCI_ID=") {
                        // amdgpu prints the IDs in upper case ("1002:150E"),
                        // HIP and the PCI database in lower case: keep one
                        // spelling so either compares (Gufo #682).
                        gpu.pci_id = pci_id.to_ascii_lowercase();
                    } else if let Some(slot) = line.strip_prefix("PCI_SLOT_NAME=") {
                        gpu.pci_slot = slot.into();
                    }
                }
            }
            gpu.compute_units = self.query_kfd_compute_units(&gpu.pci_slot).unwrap_or(0);
            gpu.gtt = self.read_gtt(&device);
            gpu.power_mode = self
                .read_file(&device.join("power_dpm_force_performance_level"))
                .unwrap_or_else(|| "unavailable (unreadable or not exposed)".into());
            let clocks: Vec<String> = [("sclk", "pp_dpm_sclk"), ("mclk", "pp_dpm_mclk")]
                .iter()
                .filter_map(|(label, file)| {
                    Some(format!("{label} {}", self.current_level(&device.join(file))?))
                })
                .collect();
            gpu.clock_state = (!clocks.is_empty()).then(|| clocks.join(", "));
            if let Ok(monitors) = fs::read_dir(device.join("hwmon")) {
                for monitor in monitors {
                    let Ok(monitor) = monitor else {
                        break;
                    };
                    let Some(input) = self.read_file(&monitor.path().join("temp1_input")) else {
                        continue;
                    };
                    let millicelsius = parse_uint(&input);
                    if millicelsius > 0 {
                        // std::to_string(double) is "%f"; C++ keeps five characters.
                        let celsius = format!("{:.6}", f64::from(millicelsius) / 1000.0);
                        gpu.hwmon_sensors
                            .insert("edge_temperature_c".into(), celsius[..5].to_string());
                    }
                }
            }
            devices.push(gpu);
        }
        devices
    }

    /// The `device` directories of the DRM cards, `card0` before `card1`.
    fn drm_card_devices(&self) -> Vec<PathBuf> {
        let mut devices = Vec::new();
        let Ok(entries) = fs::read_dir(self.sys_root.join("class/drm")) else {
            return devices;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                break;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let device = entry.path().join("device");
            if device.exists() {
                devices.push(device);
            }
        }
        // read_dir order is unspecified.
        devices.sort();
        devices
    }

    fn read_gtt(&self, device: &Path) -> Option<GttInfo> {
        let total = self.read_file(&device.join("mem_info_gtt_total"))?;
        let used = self.read_file(&device.join("mem_info_gtt_used"))?;
        let total_bytes = parse_uint64(&total)?;
        let used_bytes = parse_uint64(&used)?;
        if total_bytes == 0 {
            return None;
        }
        let vram_total_bytes = self
            .read_file(&device.join("mem_info_vram_total"))
            .and_then(|vram| parse_uint64(&vram))
            .unwrap_or(0);
        Some(GttInfo { total_bytes, used_bytes, vram_total_bytes })
    }

    /// GTT of the first DRM card that reports it; `None` without amdgpu
    /// sysfs. Reads only the counters, so a log line can afford it.
    pub fn query_gtt(&self) -> Option<GttInfo> {
        self.drm_card_devices().iter().find_map(|device| self.read_gtt(device))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, path: &str, content: &str) {
        let path = root.join(path);
        fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        fs::write(path, content).expect("write");
    }

    #[test]
    fn cpu_memory_and_cards_parse_like_cpp() {
        let root = tempfile::tempdir().expect("tempdir");
        let (sys, proc) = (root.path().join("sys"), root.path().join("proc"));
        write(
            &proc,
            "cpuinfo",
            "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: Test CPU\n\
             physical id\t: 0\nsiblings\t: 4x\ncpu cores\t: 99999999999\n\n\
             processor\t: 1\nmodel name\t: Other\nphysical id\t: 1\n",
        );
        write(
            &proc,
            "meminfo",
            "MemTotal:       1000 kB\nMemFree:  +5 kB\nMemAvailable:   250 kB\nBogus\n",
        );
        write(&sys, "class/drm/card1/device/vendor", "0x1002\n");
        write(
            &sys,
            "class/drm/card1/device/uevent",
            "DRIVER=amdgpu\nPCI_ID=1002:1586\nPCI_SLOT_NAME=0000:c5:00.0\n",
        );
        write(&sys, "class/drm/card1/device/hwmon/hwmon3/temp1_input", "104250\n");
        write(
            &sys,
            "class/drm/card1/device/pp_dpm_sclk",
            "0: 600Mhz \n1: 1786Mhz *\n2: 2900Mhz \n",
        );
        write(&sys, "class/drm/card1-DP-1/device/vendor", "x");
        write(&sys, "class/drm/renderD128/device/vendor", "x");
        let sysfs = LinuxSysfs::new(&sys, &proc);

        let cpu = sysfs.query_cpu_info().expect("cpuinfo");
        assert_eq!((cpu.model_name.as_str(), cpu.vendor_id.as_str()), ("Test CPU", "AuthenticAMD"));
        // "4x" parses its digits; an overflowing count reads as 0, so half
        // the processors.
        assert_eq!((cpu.logical_cores, cpu.physical_cores, cpu.numa_nodes), (4, 1, 2));

        let memory = sysfs.query_mem_info().expect("meminfo");
        assert_eq!(
            (memory.total_bytes, memory.available_bytes, memory.free_bytes),
            (1_024_000, 256_000, 5_120)
        );

        let cards = sysfs.query_drm_gpu_devices();
        assert_eq!(cards.len(), 1);
        let card = &cards[0];
        assert_eq!(
            (card.card_name.as_str(), card.driver.as_str(), card.pci_id.as_str()),
            ("card1", "amdgpu", "1002:1586")
        );
        assert_eq!(card.pci_slot, "0000:c5:00.0");
        assert_eq!(card.power_mode, "unavailable (unreadable or not exposed)");
        // Without `pp_dpm_mclk` only the core clock is known.
        assert_eq!(card.clock_state.as_deref(), Some("sclk 1786Mhz"));
        assert_eq!(card.hwmon_sensors["edge_temperature_c"], "104.2");
        assert!(
            LinuxSysfs::new(&root.path().join("none"), &proc).query_drm_gpu_devices().is_empty()
        );
    }

    /// `linux_sysfs_test.cpp`: the KFD node at the GPU's PCI slot gives the
    /// compute units rocminfo reports.
    #[test]
    fn kfd_compute_units_match_the_pci_slot() {
        let root = tempfile::tempdir().expect("tempdir");
        let sys = root.path().join("sys");
        let nodes = "class/kfd/kfd/topology/nodes";
        // Strix Halo layout: a CPU node without SIMDs and the gfx1151 node at
        // 0000:c5:00.0 (location_id 0xc500) with 80 SIMDs, two per CU.
        write(
            &sys,
            &format!("{nodes}/0/properties"),
            "cpu_cores_count 32\nsimd_count 0\nlocation_id 0\ndomain 0\n",
        );
        write(
            &sys,
            &format!("{nodes}/1/properties"),
            "cpu_cores_count 0\nsimd_count 80\nsimd_per_cu 2\n\
             location_id 50432\ndomain 0\n",
        );
        write(
            &sys,
            "class/drm/card1/device/uevent",
            "DRIVER=amdgpu\nPCI_ID=1002:1586\nPCI_SLOT_NAME=0000:c5:00.0\n",
        );
        let sysfs = LinuxSysfs::new(&sys, &root.path().join("proc"));
        assert_eq!(sysfs.query_kfd_compute_units("0000:c5:00.0"), Some(40));
        assert_eq!(
            sysfs.query_kfd_compute_units("0000:c6:00.0"),
            None,
            "no KFD node matches another PCI slot"
        );
        assert_eq!(
            sysfs.query_kfd_compute_units("0001:c5:00.0"),
            None,
            "no KFD node matches another PCI domain"
        );
        assert_eq!(
            sysfs.query_kfd_compute_units("not-a-slot"),
            None,
            "a malformed PCI slot matches nothing"
        );
        let gpus = sysfs.query_drm_gpu_devices();
        assert!(
            gpus.len() == 1 && gpus[0].compute_units == 40,
            "the DRM card carries its KFD compute units"
        );

        assert!(
            gpus[0].gtt.is_none() && sysfs.query_gtt().is_none(),
            "a card without GTT counters reports no GTT"
        );

        // The amdgpu default GTT on a 128 GB Strix Halo (62.5 GiB), and a
        // card without counters listed first that query_gtt skips.
        write(&sys, "class/drm/card1/device/mem_info_gtt_total", "67147419648\n");
        write(&sys, "class/drm/card1/device/mem_info_gtt_used", "19386368\n");
        write(&sys, "class/drm/card0/device/uevent", "DRIVER=simpledrm\n");
        assert_eq!(
            sysfs.query_gtt(),
            Some(GttInfo {
                total_bytes: 67_147_419_648,
                used_bytes: 19_386_368,
                vram_total_bytes: 0
            }),
            "query_gtt reads the first card with GTT counters; one without VRAM counters \
             reports 0"
        );
        assert!(
            sysfs.query_drm_gpu_devices().iter().any(|gpu| gpu.card_name == "card1"
                && gpu.gtt.is_some_and(|gtt| gtt.total_bytes == 67_147_419_648)),
            "the DRM card carries its GTT counters"
        );
        // The 96 GiB BIOS reserve of Gufo #2105.
        write(&sys, "class/drm/card1/device/mem_info_vram_total", "103079215104\n");
        assert_eq!(
            sysfs.query_gtt().map(|gtt| gtt.vram_total_bytes),
            Some(103_079_215_104),
            "query_gtt reads the VRAM size beside GTT"
        );
        write(&sys, "class/drm/card1/device/mem_info_gtt_used", "not-a-number\n");
        assert_eq!(sysfs.query_gtt(), None, "unparsable GTT counters report no GTT");
    }

    /// `linux_sysfs_test.cpp`'s static assertions: MemTotal 128073 MiB
    /// recommends 123977 MiB of GTT, and a BIOS reserve counts from 1.5 GiB
    /// up.
    #[test]
    fn gtt_recommendation_leaves_four_gib() {
        const MIB: u64 = 1 << 20;
        const RAM: u64 = 128_073 * MIB;
        const _: () = {
            assert!(recommended_gtt_bytes(RAM) == 123_977 * MIB);
            assert!(gtt_below_recommended(67_147_419_648, RAM));
            assert!(!gtt_below_recommended(123_977 * MIB, RAM));
            assert!(!gtt_below_recommended(126_976 * MIB, RAM));
            assert!(!gtt_below_recommended(123_977 * MIB - 1000 * MIB, RAM));
            assert!(recommended_gtt_bytes(1 << 30) == 0);
            assert!(!carve_out_above_minimum(0));
            assert!(!carve_out_above_minimum(512 * MIB));
            assert!(!carve_out_above_minimum(1536 * MIB));
            assert!(carve_out_above_minimum(2048 * MIB));
            assert!(carve_out_above_minimum(96 << 30));
        };
        for (text, expected) in [
            ("67147419648", Some(67_147_419_648)),
            ("0", Some(0)),
            ("", None),
            ("+1", None),
            ("-1", None),
            ("1 ", None),
            ("18446744073709551615", Some(u64::MAX)),
            ("18446744073709551616", None),
        ] {
            assert_eq!(parse_uint64(text), expected, "{text:?}");
        }
    }

    #[test]
    fn module_states_distinguish_loaded_built_in_and_absent() {
        let root = tempfile::tempdir().expect("tempdir");
        write(root.path(), "module/amdgpu/initstate", "live\n");
        write(root.path(), "module/ext4/parameters/x", "");
        write(root.path(), "module/going/initstate", "going\n");
        let sysfs = LinuxSysfs::new(root.path(), &root.path().join("proc"));
        assert_eq!(sysfs.module_state("amdgpu"), "loaded");
        assert_eq!(sysfs.module_state("ext4"), "built-in");
        assert_eq!(sysfs.module_state("going"), "going");
        assert_eq!(sysfs.module_state("absent"), "not loaded");
    }
}
