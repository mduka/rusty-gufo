#ifndef GUFO_MODELS_REDIMNET2_KERNELS_ROWS_HPP_
#define GUFO_MODELS_REDIMNET2_KERNELS_ROWS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::models::redimnet2::kernels {

/// `use(read(row))` for every row in order. A thread that sums a column waits
/// for memory at every row: rows are read in groups, requested together.
template<typename Read, typename Use>
__device__ void OverRows(std::size_t rows, Read read, Use use) {
  constexpr std::size_t kGroup = 16;
  for (std::size_t first = 0; first < rows; first += kGroup) {
    decltype(read(first)) values[kGroup];
#pragma unroll
    for (std::size_t i = 0; i < kGroup; ++i)
      values[i] = read(min(first + i, rows - 1));
#pragma unroll
    for (std::size_t i = 0; i < kGroup; ++i)
      if (first + i < rows)
        use(values[i]);
  }
}

}  // namespace gufo::models::redimnet2::kernels

#endif  // GUFO_MODELS_REDIMNET2_KERNELS_ROWS_HPP_
