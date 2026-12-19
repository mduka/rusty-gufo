//! Request-scoped text adapters on one gfx1151 device (`src/runtime/lora`,
//! Gufo #1535, #1536, #1978): the GGUF LoRA reader that binds factor pairs
//! to a model's declared sites, the llama.cpp control-vector reader, the
//! device copies of their factors and directions, and the selection plans
//! an executor applies beside its projections and residual writes.

#![forbid(unsafe_code)]

pub mod device;
#[cfg(feature = "testing")]
pub mod fixture;
pub mod steering;
pub mod text_adapter;
