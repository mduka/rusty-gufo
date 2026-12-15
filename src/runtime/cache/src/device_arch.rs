//! The GPU architecture in the compatibility identity (Gufo #1854,
//! `src/runtime/cache/device_arch.hpp`).

use crate::identity::Identity;

/// The architecture as the cache records it: a HIP `gcnArchName` without its
/// feature suffixes (`gfx1151:xnack-` -> `gfx1151`), or `unknown` when there
/// is no device (a failed query).
pub fn device_arch_label(device_arch: &str) -> &str {
    let arch = device_arch.split(':').next().unwrap_or_default();
    if arch.is_empty() { "unknown" } else { arch }
}

/// The adapter identity with the GPU architecture appended as a final
/// `device_arch=<arch>` line (`WithDeviceArch`). Adapters describe the model
/// and its state layout but not the device, and gfx1150 and gfx1151 share an
/// instruction set but not a CU count or memory subsystem: nothing
/// guarantees bit-identical accumulation across the two, so a snapshot
/// written on one must never restore on the other. gfx1151 keeps the bare
/// adapter identity: builds before this line existed targeted only gfx1151,
/// so their checkpoints keep restoring there.
pub fn with_device_arch(mut identity: Identity, device_arch: &str) -> Identity {
    let arch = device_arch_label(device_arch);
    if arch == "gfx1151" {
        return identity;
    }
    const KEY: &[u8] = b"device_arch=";
    identity.reserve(KEY.len() + arch.len() + 1);
    identity.extend_from_slice(KEY);
    identity.extend_from_slice(arch.as_bytes());
    identity.push(b'\n');
    identity
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(identity: &Identity) -> String {
        String::from_utf8(identity.clone()).expect("text")
    }

    /// `tests/runtime/cache/device_arch_test.cpp`.
    #[test]
    fn identity_carries_the_architecture_except_gfx1151() {
        let adapter = "schema=test\nmodel_kind=example\n";
        let base: Identity = adapter.as_bytes().to_vec();
        let with = |arch: &str| with_device_arch(base.clone(), arch);

        // gfx1151, the only target of earlier builds, keeps the adapter
        // identity so their checkpoints still restore.
        assert_eq!(with("gfx1151"), base);
        // Other architectures are appended as the final line, after the
        // adapter bytes.
        assert_eq!(text(&with("gfx1150")), format!("{adapter}device_arch=gfx1150\n"));
        // Feature suffixes from gcnArchName do not change the identity.
        assert_eq!(with("gfx1151:sramecc-:xnack-"), base);
        assert_eq!(with("gfx1150:xnack-"), with("gfx1150"));
        // Strix Point and Strix Halo never share an identity.
        assert_ne!(with("gfx1150"), with("gfx1151"));
        // No device (a failed query) is recorded, not omitted.
        assert_eq!(text(&with("")), format!("{adapter}device_arch=unknown\n"));
        assert_eq!(with(":xnack-"), with(""));
        assert_ne!(with(""), with("gfx1151"));
        // An empty adapter identity still gets the line.
        assert_eq!(text(&with_device_arch(Identity::new(), "gfx1150")), "device_arch=gfx1150\n");
        // The label the cache logs is the same string the identity carries.
        assert_eq!(device_arch_label("gfx1150:xnack-"), "gfx1150");
        assert_eq!(device_arch_label("gfx1151:xnack-"), "gfx1151");
        assert_eq!(device_arch_label(""), "unknown");
    }
}
