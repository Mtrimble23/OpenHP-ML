#pragma once

#include <cstddef>

#include "openhp/config.hpp"

namespace openhp::kernels {

template <typename T>
void matmul_naive(const T* OPENHP_RESTRICT A,
                       const T* OPENHP_RESTRICT B,
                       T* OPENHP_RESTRICT C,
                       std::size_t M, std::size_t N, std::size_t K) noexcept;

template <typename T>
void matmul_tiled(const T* OPENHP_RESTRICT A,
                      const T* OPENHP_RESTRICT B,
                      T* OPENHP_RESTRICT C,
                      std::size_t M, std::size_t N, std::size_t K) noexcept;

// y (M) = A (M x N) * x (N)
template <typename T>
void matvec_scalar(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT x,
                       T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
template <typename T>
void matvec_simd(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT x,
                     T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
template <typename T>
void matvec_blocked(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT x,
                        T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
template <typename T>
void matvec_rows(const T* OPENHP_RESTRICT A, std::size_t lda,
                     const T* OPENHP_RESTRICT x, T* OPENHP_RESTRICT y,
                     std::size_t r0, std::size_t r1, std::size_t n) noexcept;

inline constexpr std::size_t kMatvecRowBlock = 4;

// y (N) = x (M) * A (M x N)
template <typename T>
void vecmat_scalar(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A,
                       T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
template <typename T>
void vecmat_simd(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A,
                     T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
template <typename T>
void vecmat_blocked(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A,
                        T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept;
template <typename T>
void vecmat_cols(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A, 
                     T* OPENHP_RESTRICT y, std::size_t M, std::size_t N, 
                     std::size_t c0, std::size_t c1) noexcept;

inline constexpr std::size_t kVecmatRowBlock = 8;

// GPU backends (Metal, CUDA) are in the C API: include/openhp/c/gpu.h

} // namespace openhp::kernels