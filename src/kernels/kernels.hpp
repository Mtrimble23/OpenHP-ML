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

template <typename T>
std::size_t gemm_workspace(std::size_t M, std::size_t N, std::size_t K) noexcept;
template <typename T>
void gemm(const T* OPENHP_RESTRICT A, std::size_t rsa, std::size_t csa,
          const T* OPENHP_RESTRICT B, std::size_t rsb, std::size_t csb,
          T* OPENHP_RESTRICT C, std::size_t ldc,
          std::size_t M, std::size_t N, std::size_t K,
          bool accumulate, T* OPENHP_RESTRICT work) noexcept;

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

enum class BinaryOp : int { kAdd = 0, kSub = 1, kMul = 2, kDiv = 3, kMax = 4, kMin = 5 };
enum class UnaryOp : int {
    kNeg = 0, kAbs = 1, kExp = 2, kLog = 3, kSqrt = 4, kTanh = 5, kSigmoid = 6, kRelu = 7,
};
enum class ReduceOp : int { kSum = 0, kMax = 1, kMin = 2 };

template <typename T>
void binary(BinaryOp op, const T* OPENHP_RESTRICT a, std::size_t sa, const T* OPENHP_RESTRICT b,
            std::size_t sb, T* OPENHP_RESTRICT out, std::size_t n) noexcept;

template <typename T>
void unary(UnaryOp op, const T* OPENHP_RESTRICT x, T* OPENHP_RESTRICT y, std::size_t n) noexcept;

template <typename T>
void reduce(ReduceOp op, const T* OPENHP_RESTRICT x, std::size_t outer, std::size_t n, 
            std::size_t inner, T* OPENHP_RESTRICT out) noexcept;

// GPU backends (Metal, CUDA) are in the C API: include/openhp/c/gpu.h

} // namespace openhp::kernels