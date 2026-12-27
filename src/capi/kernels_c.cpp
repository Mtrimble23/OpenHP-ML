// The C API (include/openhp/c/kernels.h): extern "C" wrappers that forward to
// the C++ kernels. extern "C" gives each function a plain C name and calling
// convention, without C++ name mangling, so other languages can link to it.

#include "openhp/c/kernels.h"

#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace k = openhp::kernels;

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
    }

OPENHP_C_KERNELS(float, f32)
OPENHP_C_KERNELS(double, f64)
#undef OPENHP_C_KERNELS

}  // extern "C"