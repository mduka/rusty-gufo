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

/// Whether the GTT limit reaches RAM less 4 GiB, with the boot parameters
/// that would.
fn gtt_check(gtt: sysfs::GttInfo, ram_bytes: u64) -> Check {
    let recommended = sysfs::recommended_gtt_bytes(ram_bytes);
    let (status, message) = if sysfs::gtt_below_recommended(gtt.total_bytes, ram_bytes) {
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
    Check::new("gtt", status, message)
        .detail("totalBytes", gtt.total_bytes)
        .detail("usedBytes", gtt.used_bytes)
        .detail("recommendedBytes", recommended)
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
        let (status, message) = gpu_verdict(gpu);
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
            report.add_check(gtt_check(gtt, inventory.memory.total_bytes));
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
/// the Strix Halo card passes unless inference, which opens HIP device 0,
/// would land on another device. This build runs on gfx1151 only: Gufo's
/// gfx1150 target is not built.
fn gpu_verdict(gpu: &inventory::GpuInventory) -> (Status, String) {
    const NAME: &str = "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)";
    if gpu.architecture != "gfx1151" {
        let message = format!(
            "Unsupported GPU architecture: expected gfx1151, detected {}",
            gpu.architecture
        );
        return (Status::Fail, message);
    }
    if gpu.availability.starts_with("available (no HIP device") {
        // HIP enumerates devices, but none is this card.
        (Status::Warn, format!("{NAME} is {}", gpu.availability))
    } else if gpu.hip_device_index > 0 {
        let index = gpu.hip_device_index;
        let message = format!(
            "{NAME} is HIP device {index}; inference uses device 0, run with \
             ROCR_VISIBLE_DEVICES={index}"
        );
        (Status::Warn, message)
    } else {
        (Status::Pass, NAME.into())
    }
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
        let low =
            gtt_check(sysfs::GttInfo { total_bytes: 67_147_419_648, used_bytes: 19_386_368 }, ram);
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
        let set = gtt_check(sysfs::GttInfo { total_bytes: 123_977 * MIB, used_bytes: 0 }, ram);
        assert_eq!(set.status, Status::Pass);
        assert_eq!(set.message, "GTT limit 121.1 GiB reaches RAM less 4 GiB (121.1 GiB)");
        // Exact ties round to even as printf does.
        assert_eq!(format_gib((1 << 30) / 4), "0.2");
        assert_eq!(format_gib(3 * (1 << 30) / 4), "0.8");
    }

    /// The Strix Halo card passes on HIP device 0 and warns when HIP numbers
    /// it otherwise or not at all; any other part fails (Gufo #682).
    #[test]
    fn the_gpu_check_names_the_hip_device() {
        let mut gpu = inventory::SystemInventory::default().gpu;
        gpu.architecture = "gfx1151".into();
        gpu.availability = "available".into();
        gpu.hip_device_index = 0;
        let name = "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)";
        assert_eq!(gpu_verdict(&gpu), (Status::Pass, name.into()));
        gpu.hip_device_index = 1;
        assert_eq!(
            gpu_verdict(&gpu),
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
        assert_eq!(gpu_verdict(&gpu), (Status::Warn, format!("{name} is {}", gpu.availability)));
        for architecture in ["gfx1150", "1002:7480"] {
            gpu.architecture = architecture.into();
            assert_eq!(
                gpu_verdict(&gpu),
                (
                    Status::Fail,
                    format!(
                        "Unsupported GPU architecture: expected gfx1151, detected {architecture}"
                    )
                )
            );
        }
    }

    #[test]
    fn comma_lists_split_like_cpp() {
        assert_eq!(split_comma_separated("cpu,hip"), ["cpu", "hip"]);
        assert_eq!(split_comma_separated("cpu,"), ["cpu"]);
        assert_eq!(split_comma_separated(",cpu"), ["", "cpu"]);
        assert!(split_comma_separated("").is_empty());
    }
}
