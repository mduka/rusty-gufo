//! `gufo diagnose` and `gufo probe` (`src/cli/diagnose/diagnose.cpp`) with
//! the diagnostics of `src/core/diagnostics`: inventory, compatibility,
//! machine fingerprint, artifact validation and the bandwidth benchmark.
//!
//! The toolchain fields and labels describe this build (rustc, the Rust
//! edition, the ROCm release of `gufo-hip`, the gufo revision), where C++
//! prints its fixed Nix pins; fingerprint IDs therefore differ from the C++
//! build's. gufo-cli parses the command line.

mod allocation;
mod bandwidth;
mod compatibility;
mod fingerprint;
mod inventory;
mod report;
pub(crate) mod sysfs;
mod validator;

use std::path::Path;

use report::{Check, DiagnosticReport, Status};
use sysfs::LinuxSysfs;

use crate::exit::ExitCode;
use crate::host::text;

fn output_content(content: &str, output_file: &str) {
    print!("{content}");
    if !output_file.is_empty() && std::fs::write(output_file, content).is_err() {
        eprintln!("Warning: could not write output to file: {output_file}");
    }
}

fn split_comma_separated(csv: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut rest = csv;
    while !rest.is_empty() {
        match rest.split_once(',') {
            Some((item, tail)) => {
                result.push(item.to_string());
                rest = tail;
            }
            None => {
                result.push(rest.to_string());
                break;
            }
        }
    }
    result
}

/// `std::fixed << std::setprecision(1)` of `bytes` in GiB.
fn format_gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1u64 << 30) as f64)
}

/// `gufo::hip::IsRdna35`: Strix Point (gfx1150) or Strix Halo (gfx1151).
fn is_rdna35(architecture: &str) -> bool {
    architecture.starts_with("gfx1150") || architecture.starts_with("gfx1151")
}

/// Whether the GTT limit reaches RAM less 4 GiB, with the boot parameters
/// that would; on an RDNA 3.5 APU whose BIOS reserves more than the minimum,
/// that reserve comes first.
fn gtt_check(gtt: sysfs::GttInfo, ram_bytes: u64, architecture: &str) -> Check {
    let recommended = sysfs::recommended_gtt_bytes(ram_bytes);
    // A BIOS reserve is missing from RAM, so a GTT derived from RAM would
    // stay small: the reserve is the setting to change first (Gufo #2105).
    // Only an RDNA 3.5 APU's VRAM is such a reserve; a discrete card's is its
    // own memory.
    let reserve = is_rdna35(architecture) && sysfs::carve_out_above_minimum(gtt.vram_total_bytes);
    let (status, message) = if reserve {
        (
            Status::Warn,
            format!(
                "The BIOS reserves {} GiB as GPU memory, leaving {} GiB of RAM and a GTT limit \
                 of {} GiB; set the UMA frame buffer to its 512 MiB minimum, then rerun gufo \
                 diagnose for the amdgpu.gttsize to boot with (see README.md)",
                format_gib(gtt.vram_total_bytes),
                format_gib(ram_bytes),
                format_gib(gtt.total_bytes)
            ),
        )
    } else if sysfs::gtt_below_recommended(gtt.total_bytes, ram_bytes) {
        let recommended_mib = recommended >> 20;
        (
            Status::Warn,
            format!(
                "GTT limit {} GiB is well below RAM less 4 GiB ({} GiB); boot with \
                 amdgpu.gttsize={recommended_mib} ttm.pages_limit={} (see README.md)",
                format_gib(gtt.total_bytes),
                format_gib(recommended),
                recommended_mib * 256
            ),
        )
    } else {
        (
            Status::Pass,
            format!(
                "GTT limit {} GiB reaches RAM less 4 GiB ({} GiB)",
                format_gib(gtt.total_bytes),
                format_gib(recommended)
            ),
        )
    };
    let check = Check::new("gtt", status, message)
        .detail("totalBytes", gtt.total_bytes)
        .detail("usedBytes", gtt.used_bytes)
        .detail("recommendedBytes", recommended);
    if gtt.vram_total_bytes == 0 {
        return check;
    }
    check.detail("vramBytes", gtt.vram_total_bytes)
}

/// The report of `section`: inventory, compatibility, fingerprint and the
/// section's checks.
fn collect_diagnostics(sysfs: &LinuxSysfs, section: &str) -> DiagnosticReport {
    let inventory = inventory::collect(sysfs);
    let mut report = DiagnosticReport::new(crate::REVISION);
    report.set_compatibility(compatibility::evaluate(&inventory, section));
    report.set_fingerprint(fingerprint::generate(&inventory));

    if matches!(section, "all" | "platform" | "inventory") {
        let check = if inventory.cpu.architecture == "x86_64" {
            Check::new("platform", Status::Pass, "Supported architecture: Linux x86-64")
                .detail("targetArchitecture", "x86_64-linux")
        } else {
            report.add_error("Unsupported platform architecture detected");
            Check::new(
                "platform",
                Status::Fail,
                "Unsupported target platform: only Linux x86-64 is supported",
            )
        };
        report.add_check(check);
    }
    if matches!(section, "all" | "inventory") {
        report.add_check(
            Check::new("system", Status::Pass, "Host operating system and kernel identified")
                .detail("kernelRelease", &inventory.toolchain.kernel_release),
        );
        report.add_check(
            Check::new("cpu", Status::Pass, "CPU processor topology queried")
                .detail("modelName", &inventory.cpu.model_name)
                .detail("logicalCores", inventory.cpu.logical_cores)
                .detail("physicalCores", inventory.cpu.physical_cores),
        );
        let memory = if inventory.memory.is_unified {
            "Host unified memory pool identified"
        } else {
            "Host memory identified"
        };
        let mut check = Check::new("memory", Status::Pass, memory)
            .detail("totalBytes", inventory.memory.total_bytes)
            .detail("availableBytes", inventory.memory.available_bytes)
            .detail("memoryType", &inventory.memory.memory_type);
        // Under a container limit the host's RAM and the limit differ; both
        // matter: the GTT limit is the host's, the RAM cache's room the
        // limit's.
        if inventory.memory.cgroup_limit_bytes != 0 {
            check = check.detail("cgroupLimitBytes", inventory.memory.cgroup_limit_bytes);
        }
        report.add_check(check);
    }
    if matches!(section, "all" | "gpu" | "inventory") {
        let gpu = &inventory.gpu;
        let (status, message) = gpu_verdict(gpu, &inventory.cpu.model_name);
        if status == Status::Fail {
            report.add_error(format!("Unsupported GPU architecture: {}", gpu.architecture));
        }
        let mut check = Check::new("gpu", status, message)
            .detail("name", &gpu.name)
            .detail("architecture", &gpu.architecture)
            .detail("computeUnits", gpu.compute_units)
            .detail("driverName", &gpu.driver_name)
            .detail("pciId", &gpu.pci_id)
            .detail("powerMode", &gpu.power_mode);
        if gpu.hip_device_index >= 0 {
            check = check.detail("hipDeviceIndex", gpu.hip_device_index);
        }
        report.add_check(check);

        // The GTT pool caps how much system memory the GPU can map. The
        // amdgpu default is half of RAM; the README recommends RAM less
        // 4 GiB.
        if let Some(gtt) = gpu.gtt
            && inventory.memory.total_bytes != 0
        {
            report.add_check(gtt_check(gtt, inventory.memory.total_bytes, &gpu.architecture));
        }
    }
    if matches!(section, "all" | "inventory") {
        let toolchain = &inventory.toolchain;
        let (status, message) = if matches!(toolchain.amdgpu_status.as_str(), "loaded" | "built-in")
        {
            (Status::Pass, "Toolchain and driver stack verified".to_string())
        } else {
            let message = format!("amdgpu kernel driver: {}", toolchain.amdgpu_status);
            report.add_error(message.clone());
            (Status::Fail, message)
        };
        report.add_check(
            Check::new("toolchain", status, message)
                .detail("kernelRelease", &toolchain.kernel_release)
                .detail("amdgpuStatus", &toolchain.amdgpu_status)
                .detail("rocmVersion", &toolchain.rocm_version),
        );
    }
    report.set_inventory(inventory);
    report
}

/// Runs `gufo diagnose` as gufo-cli parsed it (`RunDiagnose`).
pub fn run(request: &gufo_cli::diagnose::Request) -> ExitCode {
    let json = request.json;
    let fingerprint_mode = request.fingerprint;
    let validate_artifact = text(&request.validate_artifact);
    let benchmark = text(&request.benchmark);
    let backends = text(&request.backends);
    let (warmup, repetitions, duration_ms) =
        (request.warmup, request.repetitions, request.duration_ms);
    let output = text(&request.output);
    let section = text(&request.section);
    let working_set_mib = text(&request.working_set_mib);

    if matches!(section.as_str(), "npu" | "extensions") {
        eprintln!(
            "Error: --section {section} is not ported: rusty-gufo neither drives an NPU nor \
             loads extension modules (docs/development/PARITY.md)"
        );
        return ExitCode::from(2);
    }
    if !matches!(section.as_str(), "all" | "inventory" | "platform" | "gpu") {
        eprintln!("Error: unknown diagnostic section '{section}'");
        return ExitCode::from(2);
    }
    let render = |json_text: String, human: String| if json { json_text } else { human };

    if !validate_artifact.is_empty() {
        let result = validator::validate_file(Path::new(&validate_artifact));
        output_content(&render(result.to_json(), result.to_human()), &output);
        return if result.is_valid { ExitCode::SUCCESS } else { ExitCode::from(1) };
    }

    if !benchmark.is_empty() {
        if !matches!(benchmark.as_str(), "bandwidth" | "allocation" | "hip-allocation") {
            eprintln!(
                "Error: unsupported benchmark '{benchmark}'. Supported: bandwidth, allocation"
            );
            return ExitCode::from(2);
        }
        if benchmark != "bandwidth" {
            return run_allocation(warmup, repetitions, &working_set_mib, json, &output);
        }
        let options = bandwidth::BandwidthOptions {
            backends: split_comma_separated(&backends),
            warmup,
            repetitions,
            duration_ms,
            ..bandwidth::BandwidthOptions::default()
        };
        if options.backends.is_empty() {
            eprintln!("Error: --backends requires at least one backend");
            return ExitCode::from(2);
        }
        if let Some(backend) = options.backends.iter().find(|b| *b != "cpu" && *b != "hip") {
            eprintln!("Error: unknown bandwidth backend '{backend}'");
            return ExitCode::from(2);
        }
        let inventory = inventory::collect(&LinuxSysfs::default());
        let fingerprint = fingerprint::generate(&inventory);
        return match bandwidth::run(&options, &fingerprint, crate::REVISION) {
            Ok(report) => {
                output_content(&render(report.to_json(), report.to_human()), &output);
                ExitCode::SUCCESS
            }
            Err(message) => {
                eprintln!("Error: {message}");
                ExitCode::from(2)
            }
        };
    }

    if fingerprint_mode {
        let fingerprint = fingerprint::generate(&inventory::collect(&LinuxSysfs::default()));
        output_content(&render(fingerprint.to_json(), fingerprint.to_human()), &output);
        return ExitCode::SUCCESS;
    }

    let report = collect_diagnostics(&LinuxSysfs::default(), &section);
    output_content(&render(report.to_json(), report.to_human()), &output);
    if report.status() == Status::Fail { ExitCode::from(1) } else { ExitCode::SUCCESS }
}

/// `gufo diagnose --benchmark allocation`: exit status 1 when a path fails.
fn run_allocation(
    warmup: u32,
    repetitions: u32,
    working_set_mib: &str,
    json: bool,
    output: &str,
) -> ExitCode {
    let inventory = inventory::collect(&LinuxSysfs::default());
    let fingerprint = fingerprint::generate(&inventory);
    if repetitions == 0 {
        eprintln!("Error: --repetitions must be at least 1 for the allocation diagnostic");
        return ExitCode::from(2);
    }
    let working_set_bytes = match allocation::parse_working_set_sizes(working_set_mib) {
        Ok(sizes) => sizes,
        Err(message) => {
            eprintln!("Error: {message}");
            return ExitCode::from(2);
        }
    };
    let options = allocation::AllocationOptions {
        working_set_bytes,
        warmup,
        repetitions,
        ..allocation::AllocationOptions::default()
    };
    let report = allocation::run(&options, &inventory, &fingerprint, crate::REVISION);
    let content = if json { report.to_json() } else { report.to_human() };
    output_content(&content, output);
    if report.success() { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

/// `GUFO_REQUIRE_HIP`, else `GUFO_REQUIRE_GPU`, else `GUFO_REQUIRE_GFX1151`,
/// set to anything but `0` or `false`.
fn hip_required() -> bool {
    ["GUFO_REQUIRE_HIP", "GUFO_REQUIRE_GPU", "GUFO_REQUIRE_GFX1151"]
        .iter()
        .find_map(std::env::var_os)
        .is_some_and(|value| value != "0" && value != "false")
}

/// Prints the HIP devices; `false` when a required device is missing.
fn check_gpu() -> bool {
    println!("ROCm version: {}", gufo_hip::BUILD_ROCM_VERSION);
    let hip = gufo_hip::runtime_version().unwrap_or(gufo_hip::BUILD_HIP_VERSION);
    println!("HIP version: {}.{}.{}", hip / 10_000_000, hip / 100_000 % 100, hip % 100_000);
    let count = match gufo_hip::device_count() {
        Ok(count) => count,
        Err(error) => {
            eprintln!("HIP error on hipGetDeviceCount: {}", gufo_hip::error_name(error.code));
            if hip_required() {
                return false;
            }
            println!("SKIP: HIP device discovery failed");
            return true;
        }
    };
    println!("HIP device count: {count}");
    if count == 0 {
        println!("No HIP device found — is kfd loaded / device in render group?");
        return !hip_required();
    }
    for device in 0..count {
        let Ok(properties) = gufo_hip::device_properties(device) else {
            continue;
        };
        println!("device[{device}]: {}", properties.name);
        println!("  arch:        {}", properties.arch_name);
        println!("  computeCap:  {}.{}", properties.major, properties.minor);
        println!(
            "  totalMem:    {:.2} GiB (unified)",
            properties.total_global_memory as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    true
}

/// The GPU check's status and message (`CollectDiagnostics`, Gufo #682):
/// the gfx1151 card passes unless inference, which opens HIP device 0, would
/// land on another device, and is named by its product line, which the CPU
/// model tells, else the GPU name (Gufo #2226). This build runs on gfx1151
/// only: Gufo's gfx1150 target (Strix Point, Gorgon Point) is not built.
fn gpu_verdict(gpu: &inventory::GpuInventory, cpu_model: &str) -> (Status, String) {
    if gpu.architecture != "gfx1151" {
        let message = format!(
            "Unsupported GPU architecture: expected gfx1151 (Strix Halo or Gorgon Halo), \
             detected {}",
            gpu.architecture
        );
        return (Status::Fail, message);
    }
    let name = gfx1151_product(&gpu.name, cpu_model).name();
    if gpu.availability.starts_with("available (no HIP device") {
        // HIP enumerates devices, but none is this card.
        (Status::Warn, format!("{name} is {}", gpu.availability))
    } else if gpu.hip_device_index > 0 {
        let index = gpu.hip_device_index;
        let message = format!(
            "{name} is HIP device {index}; inference uses device 0, run with \
             ROCR_VISIBLE_DEVICES={index}"
        );
        (Status::Warn, message)
    } else {
        (Status::Pass, name.into())
    }
}

/// The product lines of gfx1151 (`Rdna35Product` of Gufo's
/// `src/runtime/hip/arch.hpp`, #2226): Gorgon Halo (Ryzen AI Max 4xx,
/// Radeon 8065S) refreshes Strix Halo (Ryzen AI Max 3xx, Radeon
/// 8060S/8050S) with the same GPU target and PCI device ID, so only the CPU
/// model or the GPU's marketing name tells them apart. `Unknown` is a
/// gfx1151 part neither identifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gfx1151Product {
    StrixHalo,
    GorgonHalo,
    Unknown,
}

impl Gfx1151Product {
    /// `Rdna35MarketingName`: without a CPU model or GPU name that
    /// identifies the product line, the GPU target alone rather than a
    /// guess between a part and its refresh.
    fn name(self) -> &'static str {
        match self {
            Self::StrixHalo => "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)",
            Self::GorgonHalo => "AMD Gorgon Halo GPU (gfx1151, Radeon 8065S)",
            Self::Unknown => "AMD RDNA 3.5 GPU (gfx1151)",
        }
    }
}

/// `Rdna35ProductOf` for gfx1151, from the CPU model (/proc/cpuinfo's
/// "model name", such as "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S") and
/// then the GPU's marketing name (HIP's device name, such as "AMD Radeon
/// 8065S").
fn gfx1151_product(gpu_name: &str, cpu_model: &str) -> Gfx1151Product {
    match ryzen_ai_model_number(cpu_model, "Ryzen AI Max") {
        300..400 => return Gfx1151Product::StrixHalo,
        400..500 => return Gfx1151Product::GorgonHalo,
        _ => {}
    }
    if contains_word(gpu_name, "Radeon 8060S") || contains_word(gpu_name, "Radeon 8050S") {
        Gfx1151Product::StrixHalo
    } else if contains_word(gpu_name, "Radeon 8065S") {
        Gfx1151Product::GorgonHalo
    } else {
        Gfx1151Product::Unknown
    }
}

/// A letter, digit or underscore (`IsWordChar`).
fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// The position after `word` when it starts at `text[pos]`, ignoring ASCII
/// case (`MatchAt`).
fn match_at(text: &[u8], pos: usize, word: &str) -> Option<usize> {
    let end = pos.checked_add(word.len())?;
    text.get(pos..end)?.eq_ignore_ascii_case(word.as_bytes()).then_some(end)
}

/// The position after `word` at `text[pos]`, or `pos` (`SkipOptional`).
fn skip_optional(text: &[u8], pos: usize, word: &str) -> usize {
    match_at(text, pos, word).unwrap_or(pos)
}

/// Whether `word` occurs in `text` as a whole word, ignoring ASCII case
/// (`ContainsWord`).
fn contains_word(text: &str, word: &str) -> bool {
    let text = text.as_bytes();
    (0..text.len()).any(|start| {
        (start == 0 || !is_word_byte(text[start - 1]))
            && match_at(text, start, word)
                .is_some_and(|end| end == text.len() || !is_word_byte(text[end]))
    })
}

/// The three-digit model number of a Ryzen AI CPU of `series`, matched like
/// `\b<series>\+? (?:PRO )?(?:HX )?(?:PRO )?\d{3}\b` ignoring case; 0 when
/// the CPU model names none (`RyzenAiModelNumber`).
fn ryzen_ai_model_number(cpu_model: &str, series: &str) -> u32 {
    let text = cpu_model.as_bytes();
    for start in 0..text.len() {
        if start > 0 && is_word_byte(text[start - 1]) {
            continue;
        }
        let Some(pos) = match_at(text, start, series) else {
            continue;
        };
        let pos = skip_optional(text, pos, "+");
        let Some(pos) = match_at(text, pos, " ") else {
            continue;
        };
        // "PRO HX" and "HX PRO" both ship (Ryzen AI 9 HX PRO 375).
        let pos = skip_optional(text, pos, "PRO ");
        let pos = skip_optional(text, pos, "HX ");
        let pos = skip_optional(text, pos, "PRO ");
        let Some(digits) = text.get(pos..pos + 3).filter(|d| d.iter().all(u8::is_ascii_digit))
        else {
            continue;
        };
        if text.get(pos + 3).is_some_and(|&next| is_word_byte(next)) {
            continue;
        }
        return digits.iter().fold(0, |number, &digit| number * 10 + u32::from(digit - b'0'));
    }
    0
}

/// `gufo probe`, after gufo-cli parsed its command line.
pub fn run_probe() -> ExitCode {
    println!("Hello, Strix Halo!");
    println!("Build: Cargo, {}, ROCm/HIP enabled", inventory::LANGUAGE_STANDARD);
    if !check_gpu() {
        return ExitCode::from(1);
    }
    println!("OK");
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 128 GB Strix Halo at the amdgpu default warns with the boot
    /// parameters for RAM less 4 GiB; at those parameters it passes.
    #[test]
    fn gtt_check_names_the_boot_parameters() {
        const MIB: u64 = 1 << 20;
        let ram = 128_073 * MIB;
        let gtt = sysfs::GttInfo {
            total_bytes: 67_147_419_648,
            used_bytes: 19_386_368,
            vram_total_bytes: 0,
        };
        let low = gtt_check(gtt, ram, "gfx1151");
        assert_eq!(low.status, Status::Warn);
        assert_eq!(
            low.message,
            "GTT limit 62.5 GiB is well below RAM less 4 GiB (121.1 GiB); boot with \
             amdgpu.gttsize=123977 ttm.pages_limit=31738112 (see README.md)"
        );
        assert_eq!(
            low.details.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
            ["recommendedBytes=129999306752", "totalBytes=67147419648", "usedBytes=19386368"]
        );
        let gtt = sysfs::GttInfo { total_bytes: 123_977 * MIB, used_bytes: 0, vram_total_bytes: 0 };
        let set = gtt_check(gtt, ram, "gfx1151");
        assert_eq!(set.status, Status::Pass);
        assert_eq!(set.message, "GTT limit 121.1 GiB reaches RAM less 4 GiB (121.1 GiB)");
        // Exact ties round to even as printf does.
        assert_eq!(format_gib((1 << 30) / 4), "0.2");
        assert_eq!(format_gib(3 * (1 << 30) / 4), "0.8");
    }

    /// Gufo #2105's machine: a 96 GiB BIOS reserve leaves 30 GiB of RAM and
    /// the amdgpu default GTT of half of it. The reserve is named instead of
    /// a gttsize from the reduced RAM; at the 512 MiB minimum, or on a
    /// discrete card, the GTT advice comes back (`linux_sysfs_test.cpp`).
    #[test]
    fn a_bios_reserve_comes_before_the_gtt_advice() {
        const MIB: u64 = 1 << 20;
        let ram = 30 << 30;
        let mut gtt = sysfs::GttInfo {
            total_bytes: 16_106_127_360,
            used_bytes: 0,
            vram_total_bytes: 96 << 30,
        };
        let check = gtt_check(gtt, ram, "gfx1151");
        assert_eq!(check.status, Status::Warn);
        assert_eq!(
            check.message,
            "The BIOS reserves 96.0 GiB as GPU memory, leaving 30.0 GiB of RAM and a GTT limit \
             of 15.0 GiB; set the UMA frame buffer to its 512 MiB minimum, then rerun gufo \
             diagnose for the amdgpu.gttsize to boot with (see README.md)"
        );
        assert_eq!(check.details.get("vramBytes").map(String::as_str), Some("103079215104"));
        assert_eq!(gtt_check(gtt, ram, "gfx1150").message, check.message, "Strix Point too");

        gtt.vram_total_bytes = 512 * MIB;
        let check = gtt_check(gtt, ram, "gfx1151");
        assert_eq!(check.status, Status::Warn);
        assert!(check.message.contains("amdgpu.gttsize=26624 "), "{}", check.message);

        // A discrete card's VRAM is not a reserve: its GTT advice is
        // unchanged.
        gtt.vram_total_bytes = 25_753_026_560;
        for architecture in ["gfx1100", "1002:744c"] {
            let check = gtt_check(gtt, ram, architecture);
            assert!(
                !check.message.contains("BIOS") && check.message.contains("amdgpu.gttsize=26624 "),
                "{}",
                check.message
            );
        }
    }

    /// The gfx1151 card passes on HIP device 0 and warns when HIP numbers
    /// it otherwise or not at all; any other part fails (Gufo #682, #2226).
    #[test]
    fn the_gpu_check_names_the_hip_device() {
        const CPU: &str = "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S";
        let mut gpu = inventory::SystemInventory::default().gpu;
        gpu.architecture = "gfx1151".into();
        gpu.availability = "available".into();
        gpu.hip_device_index = 0;
        let name = "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)";
        assert_eq!(gpu_verdict(&gpu, CPU), (Status::Pass, name.into()));
        assert_eq!(
            gpu_verdict(&gpu, "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S"),
            (Status::Pass, "AMD Gorgon Halo GPU (gfx1151, Radeon 8065S)".into())
        );
        assert_eq!(gpu_verdict(&gpu, ""), (Status::Pass, "AMD RDNA 3.5 GPU (gfx1151)".into()));
        gpu.hip_device_index = 1;
        assert_eq!(
            gpu_verdict(&gpu, CPU),
            (
                Status::Warn,
                format!(
                    "{name} is HIP device 1; inference uses device 0, run with \
                     ROCR_VISIBLE_DEVICES=1"
                )
            )
        );
        gpu.hip_device_index = -1;
        gpu.availability = "available (no HIP device matches the RDNA 3.5 card 0000:c5:00.0; \
                            run with ROCR_VISIBLE_DEVICES=<index>)"
            .into();
        assert_eq!(
            gpu_verdict(&gpu, CPU),
            (Status::Warn, format!("{name} is {}", gpu.availability))
        );
        for architecture in ["gfx1150", "1002:7480"] {
            gpu.architecture = architecture.into();
            assert_eq!(
                gpu_verdict(&gpu, CPU),
                (
                    Status::Fail,
                    format!(
                        "Unsupported GPU architecture: expected gfx1151 (Strix Halo or Gorgon \
                         Halo), detected {architecture}"
                    )
                )
            );
        }
    }

    /// Gorgon Halo shares gfx1151 and the PCI id with Strix Halo; the CPU
    /// model, then the GPU name, tells them apart, as on real hosts
    /// (upstream's `arch_product_test.cpp`, Gufo #2226).
    #[test]
    fn the_cpu_model_or_gpu_name_names_the_product_line() {
        use Gfx1151Product::{GorgonHalo, StrixHalo, Unknown};
        const STRIX_HALO_CPU: &str = "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S";
        const GORGON_HALO_CPU: &str = "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S";
        for (gpu_name, cpu_model, product) in [
            ("AMD Radeon 8060S Graphics", STRIX_HALO_CPU, StrixHalo),
            ("AMD Radeon 8065S", GORGON_HALO_CPU, GorgonHalo),
            ("", "AMD Ryzen AI Max 385", StrixHalo),
            ("", "AMD Ryzen AI Max PRO 485", GorgonHalo),
            ("AMD Radeon 8065S Graphics", "", GorgonHalo),
            ("AMD Radeon 8050S", "", StrixHalo),
            // The CPU model wins over the GPU name.
            ("AMD Radeon 8060S", GORGON_HALO_CPU, GorgonHalo),
            // Neither known: the generic gfx1151 name, not a guess.
            ("AMD Radeon Graphics", "AMD Eng Sample", Unknown),
            ("", "", Unknown),
            // Model numbers are whole words: 3950 is not a 395.
            ("", "Ryzen AI Max 3950", Unknown),
            // A Strix Point CPU does not name a gfx1151 part.
            ("", "AMD Ryzen AI 9 HX 370", Unknown),
        ] {
            assert_eq!(gfx1151_product(gpu_name, cpu_model), product, "{gpu_name:?} {cpu_model:?}");
        }
        assert_eq!(
            gfx1151_product("AMD Radeon 8065S", GORGON_HALO_CPU).name(),
            "AMD Gorgon Halo GPU (gfx1151, Radeon 8065S)"
        );
        assert_eq!(
            gfx1151_product("", STRIX_HALO_CPU).name(),
            "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)"
        );
        assert_eq!(gfx1151_product("", "").name(), "AMD RDNA 3.5 GPU (gfx1151)");
        // Gufo's gfx1150 pattern reads the same model numbers.
        assert_eq!(ryzen_ai_model_number("AMD Ryzen AI 9 HX PRO 375", "Ryzen AI 9"), 375);
        assert_eq!(ryzen_ai_model_number("AMD Ryzen AI 9 465", "Ryzen AI 9"), 465);
    }

    #[test]
    fn comma_lists_split_like_cpp() {
        assert_eq!(split_comma_separated("cpu,hip"), ["cpu", "hip"]);
        assert_eq!(split_comma_separated("cpu,"), ["cpu"]);
        assert_eq!(split_comma_separated(",cpu"), ["", "cpu"]);
        assert!(split_comma_separated("").is_empty());
    }
}
