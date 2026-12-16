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

// y (M) = A (M x N) * x (N)
void matvec_scalar_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                       float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
void matvec_simd_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                     float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
void matvec_blocked_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                        float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
void matvec_threaded_f32(const float* A, const float* x, float* y,
                         std::size_t M, std::size_t N);

// y (N) = x (M) * A (M x N)
void vecmat_scalar_f32(const float* OPENHP_RESTRICT x, const float* OPENHP_RESTRICT A,
                       float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
void vecmat_simd_f32(const float* OPENHP_RESTRICT x, const float* OPENHP_RESTRICT A,
                     float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
void vecmat_blocked_f32(const float* OPENHP_RESTRICT x, const float* OPENHP_RESTRICT A,
                        float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
void vecmat_threaded_f32(const float* x, const float* A, float* y,
                         std::size_t M, std::size_t N);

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