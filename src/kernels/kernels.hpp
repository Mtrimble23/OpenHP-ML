#pragma once

#include <cstddef>

#include "openhp/config.hpp"

namespace openhp::kernels {

void matmul_naive_f32(const float* OPENHP_RESTRICT A,
                       const float* OPENHP_RESTRICT B,
                       float* OPENHP_RESTRICT C,
                       std::size_t M, std::size_t N, std::size_t K) noexcept;

void matmul_tiled_f32(const float* OPENHP_RESTRICT A,
                      const float* OPENHP_RESTRICT B,
                      float* OPENHP_RESTRICT C,
                      std::size_t M, std::size_t N, std::size_t K) noexcept;

#if defined(OPENHP_WITH_METAL)
bool metal_available() noexcept;
void matmul_metal_f32(const float* A, const float* B, float* C,
                      std::size_t M, std::size_t N, std::size_t K);
#endif

#if defined(OPENHP_WITH_CUDA)
bool cuda_available() noexcept;
void matmul_cuda_f32(const float* A, const float* B, float* C,
                     std::size_t M, std::size_t N, std::size_t K);
#endif

} // namespace openhp::kernels