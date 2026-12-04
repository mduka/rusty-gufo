// Probe kernels of the remap barrier's GPU tests (feature `gpu`), after
// Gufo v0.36.0's docs/internal/state-memory-shared-pages/{rules,idle2}.hip.
// A test fills pages through one address and reads them through another, so
// it sees which page an address reaches by the device's own translation (a
// runtime copy can disagree with a kernel after a remap).
//
// Callers (src/runtime/hip/src/remap_probe.rs) pass only memory that is mapped and
// accessible: Fill writes words [0, words) of `data`; Read reads
// data[i * stride_words] for i < count, count at most 64, and writes
// out[0, count).

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {
__global__ void Fill(std::uint32_t* data, std::size_t words,
                     std::uint32_t value) {
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < words; i += std::size_t{gridDim.x} * blockDim.x)
    data[i] = value;
}

__global__ void Read(const std::uint32_t* data, std::size_t stride_words,
                     unsigned count, std::uint32_t* out) {
  if (threadIdx.x < count)
    out[threadIdx.x] = data[threadIdx.x * stride_words];
}
}  // namespace

extern "C" {

// 64 blocks of 256 threads, as the probes' Fill.
hipError_t gufo_hip_remap_probe_fill(std::uint32_t* data, std::size_t words,
                                     std::uint32_t value, hipStream_t stream) {
  hipLaunchKernelGGL(Fill, dim3(64), dim3(256), 0, stream, data, words, value);
  return hipGetLastError();
}

// One block of 64 threads: at most 64 words.
hipError_t gufo_hip_remap_probe_read(const std::uint32_t* data,
                                     std::size_t stride_words, unsigned count,
                                     std::uint32_t* out, hipStream_t stream) {
  if (count > 64)
    return hipErrorInvalidValue;
  hipLaunchKernelGGL(Read, dim3(1), dim3(64), 0, stream, data, stride_words,
                     count, out);
  return hipGetLastError();
}

}  // extern "C"
