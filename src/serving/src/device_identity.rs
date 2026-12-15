//! The device the text cache keys its identity on (Gufo #1854,
//! `src/serving/text/device_identity.cpp`). Gufo reads the architecture
//! from HIP's current device where each cache is built; gufo-serve links no
//! HIP, so the binary records the device's `gcnArchName` once
//! ([`set_device_arch`]) before it builds its text caches, which read it.

use std::sync::OnceLock;

use gufo_cache::Identity;
use gufo_cache::device_arch::{device_arch_label, with_device_arch};

use crate::logging;

static DEVICE_ARCH: OnceLock<String> = OnceLock::new();

/// Records the driver's architecture string of the device this process
/// serves on, such as `gfx1151:xnack-`, or empty when the query failed. Read
/// from the device rather than the build, since one binary can carry code
/// objects for several targets. The first call wins.
pub fn set_device_arch(arch: &str) {
    let _ = DEVICE_ARCH.set(arch.to_owned());
}

/// The adapter's compatibility identity as the text cache keys it on this
/// device (`OnThisDevice`): [`with_device_arch`] over the recorded
/// architecture, `unknown` when none was recorded. Logs the architecture as
/// `event=device_identity`.
pub(crate) fn on_this_device(identity: Identity) -> Identity {
    let arch = DEVICE_ARCH.get().map_or("", String::as_str);
    logging::info(
        "cache",
        &format!(
            "schema=component-cache-v1 event=device_identity device_arch={}",
            device_arch_label(arch)
        ),
    );
    with_device_arch(identity, arch)
}
