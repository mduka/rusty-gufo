//! A logit row summarized on the device (`logit_head.cpp`), so that top-k
//! sampling need not pass over the whole vocabulary. The types are the
//! extension API's ([`gufo_ext_llm::head`]): the host's sampler asks for the
//! head, the engine's kernels fill it.

pub use gufo_ext_llm::head::{LogitHead, LogitHeadFilter, head_filter_for, sample_with_head};
