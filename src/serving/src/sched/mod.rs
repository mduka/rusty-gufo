//! Scheduling policy for text serving (`src/sched`): which work unit the
//! scheduler runs next and how prompt passes split by layers beside
//! decoders. Like the C++ library it needs no serving, model or device code:
//! the [scheduler](crate::scheduler) owns the requests and executes each
//! decision.

mod policy;
mod prefill_rate;

pub use gufo_core::text::TextSchedulingProfile;
pub use policy::{
    DecodeWork, DecodingRequest, PREFILL_AGING, PREFILL_UNIT_TOKENS, Policy, PolicyOptions,
    PrefillWork, PrefillingRequest, TARGET_DECODER_WAIT_MS, Work, WorkQueues,
};
pub use prefill_rate::PrefillRate;
