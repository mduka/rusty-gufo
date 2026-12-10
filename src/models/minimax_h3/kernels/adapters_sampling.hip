// Flat launcher of the MiniMax H3 device Euler update
// (adapters_sampling.hpp) over sampling.hip's HipEulerUpdate, which compiles
// in its own translation unit as in Gufo's build.
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/models/minimax_h3/kernels/adapters_sampling.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3::flat {

bool LaunchEulerUpdate(float* sample, std::size_t sample_elements,
                       std::size_t sample_offset, const float* last,
                       const float* previous, std::size_t velocity_elements,
                       float sigma_from_timestep, float ratio,
                       float extrapolation, hipStream_t stream) {
  std::string error;
  if (HipEulerUpdate(sample, sample_elements, sample_offset, last, previous,
                     velocity_elements, sigma_from_timestep, ratio,
                     extrapolation, stream, &error)) {
    return true;
  }
  // HipEulerUpdate's two refusals, which launch nothing; every other message
  // is a HIP failure (the device queries, or the launch, whose
  // hipGetLastError HipEulerUpdate has already read).
  const std::string_view message(error);
  if (message == "invalid MiniMax H3 HIP Euler update" ||
      message.starts_with("MiniMax H3 Euler sampling supports only")) {
    return false;
  }
  throw std::runtime_error(error);
}

}  // namespace gufo::minimax_h3::flat
