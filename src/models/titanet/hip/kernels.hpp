#ifndef GUFO_MODELS_TITANET_KERNELS_HPP_
#define GUFO_MODELS_TITANET_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// What the TitaNet speaker network needs beside the matrix-core products and
// conversions of Nemotron 3.5 ASR. Activations are [frames][columns]; float16
// travels as raw std::uint16_t bits.
namespace gufo::models::titanet::kernels {

/// y[rows][columns] = every column of x convolved over the rows with its
/// weight[columns][taps], zeros past the ends. Returns false, nothing
/// launched, unless there are 1, 3, 7, 11 or 15 taps.
bool Temporal(const float* x, const float* weight, std::uint16_t* y,
              std::size_t rows, std::size_t columns, std::size_t taps,
              hipStream_t stream);

/// x[r][c] *= sigmoid(scores[c]), then ReLU when `relu`.
void Gate(float* x, const float* scores, std::size_t rows, std::size_t columns,
          bool relu, hipStream_t stream);

/// y[r][c] = tanh(x[r][c] * scale[c] + shift[c]).
void ScaledTanh(const float* x, const float* scale, const float* shift,
                std::uint16_t* y, std::size_t rows, std::size_t columns,
                hipStream_t stream);

/// y = means of x's columns.
void Means(const float* x, std::uint16_t* y, std::size_t rows,
           std::size_t columns, hipStream_t stream);

/// y = [means of x's columns | their standard deviations, sqrt(max(variance,
/// 1e-10))].
void Moments(const float* x, std::uint16_t* y, std::size_t rows,
             std::size_t columns, hipStream_t stream);

/// Moments weighted by the softmax of every column of `scores`.
void AttentiveMoments(const float* x, const float* scores, float* y,
                      std::size_t rows, std::size_t columns,
                      hipStream_t stream);

}  // namespace gufo::models::titanet::kernels

#endif  // GUFO_MODELS_TITANET_KERNELS_HPP_
