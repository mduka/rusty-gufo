#ifndef GUFO_MODELS_NEMOTRON_DIARIZATION_KERNELS_HPP_
#define GUFO_MODELS_NEMOTRON_DIARIZATION_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// What the diarization encoder needs beside the Nemotron ASR kernels (the
// matrix-core products, the LayerNorm and the conversions): full attention
// with rotary positions, the exact GELU and the upsampler's neighbour rows.
// float16 travels as raw std::uint16_t bits; heads have 64 dimensions.
namespace gufo::models::nemotron_diarization::kernels {

inline constexpr std::size_t kHeadDim = 64;
/// Rows an attention takes at most: its scores stay in LDS.
inline constexpr std::size_t kMaxRows = 1008;

/// Splits qkv [rows][q heads | k heads | v heads] into head-major float16 for
/// Attention, `padded` being rows rounded up to 16: q and k
/// [heads][padded][64] turned by `rope` [rows][32 cosines | 32 sines]
/// (dimension i pairs with i + 32), q also scaled by 1 / sqrt(64); v
/// [heads][padded / 16][64][16 rows]. The rows past `rows` are zero.
void SplitHeads(const float* qkv, const float* rope, std::uint16_t* q,
                std::uint16_t* k, std::uint16_t* v, std::size_t rows,
                std::size_t heads, hipStream_t stream);

/// out[rows][heads * 64] = softmax(q k^T) v per head over all rows, from
/// SplitHeads' operands: float32 sums and softmax, float16 output. False
/// (nothing launched) for more than kMaxRows rows, or q, k or v not 16-byte
/// aligned.
bool Attention(const std::uint16_t* q, const std::uint16_t* k,
               const std::uint16_t* v, std::uint16_t* out, std::size_t rows,
               std::size_t heads, hipStream_t stream);

/// y = gelu(x) (with the error function) as float16 over n elements.
void GeluHalf(const float* x, std::uint16_t* y, std::size_t n,
              hipStream_t stream);

/// y[r] = [x[r - 1] | x[r] | x[r + 1]] for rows of `width`, zeros past the
/// ends: the input of a convolution of size 3 as a matrix product.
void Neighbours(const std::uint16_t* x, std::uint16_t* y, std::size_t rows,
                std::size_t width, hipStream_t stream);

}  // namespace gufo::models::nemotron_diarization::kernels

#endif  // GUFO_MODELS_NEMOTRON_DIARIZATION_KERNELS_HPP_
