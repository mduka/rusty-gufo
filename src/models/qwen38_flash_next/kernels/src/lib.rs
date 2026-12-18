//! Qwen3.8-Flash-Next's `qwen4exp` operator table (`Qwen4expOps`, Gufo #1628):
//! the entries the shared engine (`gufo-qwen4exp`) launches per model, here
//! the family's fused decode mixer (`HcMixQ8Fused`) instantiated at this
//! model's geometry by `rocm/model_ops.hip.cpp`. The launchers are generated
//! from `launch.toml`; the generated FFI calls are the crate's only `unsafe`.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/launch.rs"));
}

pub use generated::*;

use gufo_qwen4exp_kernels::Qwen4expOps;

/// Qwen3.8-Flash-Next's operator table (`Ops()`), which its engine passes to
/// the shared one (`ModelOptions::ops`).
pub static OPS: Qwen4expOps = Qwen4expOps {
    load_code_objects,
    hc_mix_q8_fused,
    hc_mix_q8_fused_moe,
    hc_mix_q8_fused_state_words: HC_MIX_Q8_FUSED_STATE_WORDS,
};

/// `u32` words of `hc_mix_q8_fused`'s state (`HcFusedState`, sized for the
/// widest known geometry: its counters, the down projection's outputs and
/// the epilogue's inject sums for up to twelve rows of the 4 x 2560-stream,
/// rank-320 mixer, `kFusedMaxTokens` since Gufo #2035;
/// `Ops().hc_mix_q8_fused_state_bytes() / 4`).
pub const HC_MIX_Q8_FUSED_STATE_WORDS: usize = 9 + 2560 / 256 + 12 * 320 + 12 * 4 * (2560 / 32);

#[cfg(test)]
mod tests {
    #[test]
    fn the_state_matches_the_cpp_struct() {
        assert_eq!(super::HC_MIX_Q8_FUSED_STATE_WORDS * 4, 30_796);
    }
}
