// The C API (include/openhp/c/kernels.h): extern "C" wrappers that forward to
// the C++ kernels. extern "C" gives each function a plain C name and calling
// convention, without C++ name mangling, so other languages can link to it.

#include "openhp/c/kernels.h"

#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace k = openhp::kernels;

extern "C" {

const char* openhp_simd_backend(void) { return k::simd::kName; }

void openhp_matmul_naive_f32(const float* A, const float* B, float* C,
                             size_t M, size_t N, size_t K) {
    k::matmul_naive_f32(A, B, C, M, N, K);
}
void openhp_matmul_tiled_f32(const float* A, const float* B, float* C,
                             size_t M, size_t N, size_t K) {
    k::matmul_tiled_f32(A, B, C, M, N, K);
}

void openhp_matvec_scalar_f32(const float* A, const float* x, float* y, size_t M, size_t N) {
    k::matvec_scalar_f32(A, x, y, M, N);
}
void openhp_matvec_simd_f32(const float* A, const float* x, float* y, size_t M, size_t N) {
    k::matvec_simd_f32(A, x, y, M, N);
}
void openhp_matvec_blocked_f32(const float* A, const float* x, float* y, size_t M, size_t N) {
    k::matvec_blocked_f32(A, x, y, M, N);
}
void openhp_matvec_rows_f32(const float* A, size_t lda, const float* x, float* y,
                            size_t r0, size_t r1, size_t n) {
    k::matvec_rows_f32(A, lda, x, y, r0, r1, n);
}

void openhp_vecmat_scalar_f32(const float* x, const float* A, float* y, size_t M, size_t N) {
    k::vecmat_scalar_f32(x, A, y, M, N);
}
void openhp_vecmat_simd_f32(const float* x, const float* A, float* y, size_t M, size_t N) {
    k::vecmat_simd_f32(x, A, y, M, N);
}
void openhp_vecmat_blocked_f32(const float* x, const float* A, float* y, size_t M, size_t N) {
    k::vecmat_blocked_f32(x, A, y, M, N);
}
void openhp_vecmat_cols_f32(const float* x, const float* A, float* y, size_t M, size_t N,
                            size_t c0, size_t c1) {
    k::vecmat_cols_f32(x, A, y, M, N, c0, c1);
}

size_t openhp_matvec_row_block(void) { return k::kMatvecRowBlock; }
size_t openhp_vecmat_row_block(void) { return k::kVecmatRowBlock; }

}  // extern "C"