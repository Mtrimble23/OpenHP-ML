// The C API (include/openhp/c/kernels.h): extern "C" wrappers that forward to
// the C++ kernels. extern "C" gives each function a plain C name and calling
// convention, without C++ name mangling, so other languages can link to it.

#include "openhp/c/kernels.h"

#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace k = openhp::kernels;

static_assert(int(k::BinaryOp::kAdd) == OPENHP_BINARY_ADD && int(k::BinaryOp::kSub) == OPENHP_BINARY_SUB &&
              int(k::BinaryOp::kMul) == OPENHP_BINARY_MUL && int(k::BinaryOp::kDiv) == OPENHP_BINARY_DIV &&
              int(k::BinaryOp::kMax) == OPENHP_BINARY_MAX && int(k::BinaryOp::kMin) == OPENHP_BINARY_MIN);
static_assert(int(k::UnaryOp::kNeg) == OPENHP_UNARY_NEG && int(k::UnaryOp::kAbs) == OPENHP_UNARY_ABS &&
              int(k::UnaryOp::kExp) == OPENHP_UNARY_EXP && int(k::UnaryOp::kLog) == OPENHP_UNARY_LOG &&
              int(k::UnaryOp::kSqrt) == OPENHP_UNARY_SQRT && int(k::UnaryOp::kTanh) == OPENHP_UNARY_TANH &&
              int(k::UnaryOp::kSigmoid) == OPENHP_UNARY_SIGMOID && int(k::UnaryOp::kRelu) == OPENHP_UNARY_RELU);
static_assert(int(k::ReduceOp::kSum) == OPENHP_REDUCE_SUM && int(k::ReduceOp::kMax) == OPENHP_REDUCE_MAX &&
              int(k::ReduceOp::kMin) == OPENHP_REDUCE_MIN);

extern "C" {

const char* openhp_simd_backend(void) { return k::simd::kName; }

size_t openhp_matvec_row_block(void) { return k::kMatvecRowBlock; }
size_t openhp_vecmat_row_block(void) { return k::kVecmatRowBlock; }

#define OPENHP_C_KERNELS(T, S)                                                           \
    void openhp_matmul_naive_##S(const T* A, const T* B, T* C, size_t M, size_t N,       \
                                 size_t K) {                                             \
        k::matmul_naive(A, B, C, M, N, K);                                               \
    }                                                                                    \
    void openhp_matmul_tiled_##S(const T* A, const T* B, T* C, size_t M, size_t N,       \
                                 size_t K) {                                             \
        k::matmul_tiled(A, B, C, M, N, K);                                               \
    }                                                                                    \
        size_t openhp_gemm_workspace_##S(size_t M, size_t N, size_t K) {                 \
        return k::gemm_workspace<T>(M, N, K);                                            \
    }                                                                                    \
    void openhp_gemm_##S(const T* A, size_t rsa, size_t csa, const T* B, size_t rsb,     \
                         size_t csb, T* C, size_t ldc, size_t M, size_t N, size_t K,     \
                         int accumulate, T* work) {                                      \
        k::gemm(A, rsa, csa, B, rsb, csb, C, ldc, M, N, K, accumulate != 0, work);       \
    }                                                                                    \
    void openhp_matvec_scalar_##S(const T* A, const T* x, T* y, size_t M, size_t N) {    \
        k::matvec_scalar(A, x, y, M, N);                                                 \
    }                                                                                    \
    void openhp_matvec_simd_##S(const T* A, const T* x, T* y, size_t M, size_t N) {      \
        k::matvec_simd(A, x, y, M, N);                                                   \
    }                                                                                    \
    void openhp_matvec_blocked_##S(const T* A, const T* x, T* y, size_t M, size_t N) {   \
        k::matvec_blocked(A, x, y, M, N);                                                \
    }                                                                                    \
    void openhp_matvec_rows_##S(const T* A, size_t lda, const T* x, T* y, size_t r0,     \
                                size_t r1, size_t n) {                                   \
        k::matvec_rows(A, lda, x, y, r0, r1, n);                                         \
    }                                                                                    \
    void openhp_vecmat_scalar_##S(const T* x, const T* A, T* y, size_t M, size_t N) {    \
        k::vecmat_scalar(x, A, y, M, N);                                                 \
    }                                                                                    \
    void openhp_vecmat_simd_##S(const T* x, const T* A, T* y, size_t M, size_t N) {      \
        k::vecmat_simd(x, A, y, M, N);                                                   \
    }                                                                                    \
    void openhp_vecmat_blocked_##S(const T* x, const T* A, T* y, size_t M, size_t N) {   \
        k::vecmat_blocked(x, A, y, M, N);                                                \
    }                                                                                    \
    void openhp_vecmat_cols_##S(const T* x, const T* A, T* y, size_t M, size_t N,        \
                                size_t c0, size_t c1) {                                  \
        k::vecmat_cols(x, A, y, M, N, c0, c1);                                           \
    }                                                                                    \
    void openhp_binary_##S(int op, const T* a, size_t sa, const T* b, size_t sb, T* out, \
                           size_t n) {                                                   \
        k::binary(static_cast<k::BinaryOp>(op), a, sa, b, sb, out, n);                   \
    }                                                                                    \
    void openhp_unary_##S(int op, const T* x, T* y, size_t n) {                          \
        k::unary(static_cast<k::UnaryOp>(op), x, y, n);                                  \
    }                                                                                    \
    void openhp_reduce_##S(int op, const T* x, size_t outer, size_t n, size_t inner,     \
                           T* out) {                                                     \
        k::reduce(static_cast<k::ReduceOp>(op), x, outer, n, inner, out);                \
    }

OPENHP_C_KERNELS(float, f32)
OPENHP_C_KERNELS(double, f64)
#undef OPENHP_C_KERNELS

}  // extern "C"