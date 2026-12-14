#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_SAMPLING_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_SAMPLING_HPP_

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "src/core/sampling.hpp"

namespace gufo::models::qwen4exp {

// Candidates per MTP draft row the kernels write; proposal sampling and
// verification are Rust (gufo-qwen4exp `policy`).
inline constexpr std::size_t kMtpCandidates = 64;

}  // namespace gufo::models::qwen4exp

#endif
