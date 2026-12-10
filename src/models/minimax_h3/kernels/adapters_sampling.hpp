// Flat launcher of the MiniMax H3 device Euler update: Gufo v0.40.0's
// HipEulerUpdate (src/models/minimax_h3/sampling.hip), whose untyped
// pointers, opaque stream and std::string error the launch contract cannot
// describe. Fixes belong to the denoiser work package (WP4).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::minimax_h3::flat {

/// HipEulerUpdate over `velocity_elements` values of `sample` from
/// `sample_offset` on. Returns false, launching nothing, for an update
/// HipEulerUpdate refuses (its argument checks, a device other than an
/// integrated gfx1151); throws std::runtime_error with Gufo's message when a
/// HIP call fails (the device queries or the launch).
bool LaunchEulerUpdate(float* sample, std::size_t sample_elements,
                       std::size_t sample_offset, const float* last,
                       const float* previous, std::size_t velocity_elements,
                       float sigma_from_timestep, float ratio,
                       float extrapolation, hipStream_t stream);

}  // namespace gufo::minimax_h3::flat
