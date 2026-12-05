//! Embeds gufo-hip's HIP runtime directory as rpath in this package's tests.

fn main() {
    gufo_kernel_build::link_hip_runtime();
}
