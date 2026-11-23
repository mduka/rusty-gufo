//! Checks the Rust declarations against the verbatim C API and records where
//! the build's Loom runtime is, without linking it.
//!
//! - `layout.c` is compiled (syntax only) against `loom_text_embed.h`: its
//!   static assertions hold the structure layouts and function signatures
//!   that `src/sys.rs` declares.
//! - The header's `LOOM_TEXT_EMBED_HRX_LOOM`, the Loom SDK release packages
//!   must be built for, becomes `GUFO_LOOM_HRX_LOOM`.
//! - When a `loom-text-embed` pkg-config module is found (as upstream's
//!   `runtime.cmake` looks for one), its library becomes
//!   `GUFO_LOOM_BUILD_LIBRARY`, one of the places the runtime is searched.

use std::path::PathBuf;
use std::process::Command;
use std::{env, fs};

const HEADER: &str = "loom_text_embed.h";
const LIBRARY: &str = "libloom_text_embed.so";

/// The string value of `#define <name> "..."` in the header.
fn defined_string(header: &str, name: &str) -> String {
    let prefix = format!("#define {name} \"");
    header
        .lines()
        .find_map(|line| line.strip_prefix(&prefix)?.strip_suffix('"'))
        .unwrap_or_else(|| panic!("gufo-loom-embed: {HEADER} does not define {name}"))
        .to_owned()
}

fn main() {
    println!("cargo:rerun-if-changed=layout.c");
    println!("cargo:rerun-if-changed={HEADER}");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("set by Cargo"));

    let header = fs::read_to_string(dir.join(HEADER))
        .unwrap_or_else(|e| panic!("gufo-loom-embed: cannot read {HEADER}: {e}"));
    let sdk = defined_string(&header, "LOOM_TEXT_EMBED_HRX_LOOM");
    println!("cargo:rustc-env=GUFO_LOOM_HRX_LOOM={sdk}");

    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let status = Command::new(&cc)
        .args(["-std=c11", "-fsyntax-only", "-Wall", "-Wextra", "-Werror"])
        .arg("-I")
        .arg(&dir)
        .arg(dir.join("layout.c"))
        .status()
        .unwrap_or_else(|e| panic!("gufo-loom-embed: cannot run {cc}: {e}"));
    assert!(
        status.success(),
        "gufo-loom-embed: layout.c does not hold against {HEADER}: update src/sys.rs and \
         layout.c together"
    );

    let libdir = Command::new(env::var("PKG_CONFIG").unwrap_or_else(|_| "pkg-config".into()))
        .args(["--variable=libdir", "loom-text-embed"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .filter(|libdir| !libdir.is_empty());
    let library = libdir.map_or_else(String::new, |libdir| {
        PathBuf::from(libdir).join(LIBRARY).display().to_string()
    });
    println!("cargo:rustc-env=GUFO_LOOM_BUILD_LIBRARY={library}");
}
