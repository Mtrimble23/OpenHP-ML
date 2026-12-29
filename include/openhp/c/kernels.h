/* OpenHP-ML kernels: the C API.
 *
 * Plain C functions over the C++ kernels (src/kernels), so any language
 * that can call C can use them: Rust, Python, C, ...
 *
 * Same rules as the kernels: raw pointers and sizes in, results written to
 * memory the caller provides, no allocation, no error checks, no threads.
 * Outputs must not overlap inputs. Matrices are row-major and contiguous,
 * except where a function takes strides.
 * None of these functions throw (the kernels are noexcept), which matters:
 * a C++ exception escaping into Rust or C is undefined behavior.
 *
 * Every kernel comes in two precisions with the same arguments:
 * _f32 (float) and _f64 (double).
 */
#ifndef OPENHP_C_KERNELS_H
#define OPENHP_C_KERNELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* openhp_simd_backend(void);

size_t openhp_matvec_row_block(void);
size_t openhp_vecmat_row_block(void);

/* Element-wise and reduction ops, chosen by code. */
#define OPENHP_BINARY_ADD 0
#define OPENHP_BINARY_SUB 1
#define OPENHP_BINARY_MUL 2
#define OPENHP_BINARY_DIV 3
#define OPENHP_BINARY_MAX 4
#define OPENHP_BINARY_MIN 5

#define OPENHP_UNARY_NEG 0
#define OPENHP_UNARY_ABS 1
#define OPENHP_UNARY_EXP 2
#define OPENHP_UNARY_LOG 3
#define OPENHP_UNARY_SQRT 4
#define OPENHP_UNARY_TANH 5
#define OPENHP_UNARY_SIGMOID 6
#define OPENHP_UNARY_RELU 7

#define OPENHP_REDUCE_SUM 0
#define OPENHP_REDUCE_MAX 1
#define OPENHP_REDUCE_MIN 2

/* ---- f32 ---------------------------------------------------------------- */

void openhp_matmul_naive_f32(const float* A, const float* B, float* C,
                             size_t M, size_t N, size_t K);
void openhp_matmul_tiled_f32(const float* A, const float* B, float* C,
                             size_t M, size_t N, size_t K);

size_t openhp_gemm_workspace_f32(size_t M, size_t N, size_t K);
void openhp_gemm_f32(const float* A, size_t rsa, size_t csa, const float* B, size_t rsb, size_t csb,
                     float* C, size_t ldc, size_t M, size_t N, size_t K, int accumulate, float* work);

void openhp_matvec_scalar_f32(const float* A, const float* x, float* y, size_t M, size_t N);
void openhp_matvec_simd_f32(const float* A, const float* x, float* y, size_t M, size_t N);
void openhp_matvec_blocked_f32(const float* A, const float* x, float* y, size_t M, size_t N);
void openhp_matvec_rows_f32(const float* A, size_t lda, const float* x, float* y,
                            size_t r0, size_t r1, size_t n);

void openhp_vecmat_scalar_f32(const float* x, const float* A, float* y, size_t M, size_t N);
void openhp_vecmat_simd_f32(const float* x, const float* A, float* y, size_t M, size_t N);
void openhp_vecmat_blocked_f32(const float* x, const float* A, float* y, size_t M, size_t N);
void openhp_vecmat_cols_f32(const float* x, const float* A, float* y, size_t M, size_t N,
                            size_t c0, size_t c1);

void openhp_binary_f32(int op, const float* a, size_t sa, const float* b, size_t sb,
                       float* out, size_t n);
void openhp_unary_f32(int op, const float* x, float* y, size_t n);
void openhp_reduce_f32(int op, const float* x, size_t outer, size_t n, size_t inner, float* out);

/* ---- f64 ---------------------------------------------------------------- */

void openhp_matmul_naive_f64(const double* A, const double* B, double* C,
                             size_t M, size_t N, size_t K);
void openhp_matmul_tiled_f64(const double* A, const double* B, double* C,
                             size_t M, size_t N, size_t K);

size_t openhp_gemm_workspace_f64(size_t M, size_t N, size_t K);
void openhp_gemm_f64(const double* A, size_t rsa, size_t csa, const double* B, size_t rsb, size_t csb,
                     double* C, size_t ldc, size_t M, size_t N, size_t K, int accumulate, double* work);

void openhp_matvec_scalar_f64(const double* A, const double* x, double* y, size_t M, size_t N);
void openhp_matvec_simd_f64(const double* A, const double* x, double* y, size_t M, size_t N);
void openhp_matvec_blocked_f64(const double* A, const double* x, double* y, size_t M, size_t N);
void openhp_matvec_rows_f64(const double* A, size_t lda, const double* x, double* y,
                            size_t r0, size_t r1, size_t n);

void openhp_vecmat_scalar_f64(const double* x, const double* A, double* y, size_t M, size_t N);
void openhp_vecmat_simd_f64(const double* x, const double* A, double* y, size_t M, size_t N);
void openhp_vecmat_blocked_f64(const double* x, const double* A, double* y, size_t M, size_t N);
void openhp_vecmat_cols_f64(const double* x, const double* A, double* y, size_t M, size_t N,
                            size_t c0, size_t c1);

void openhp_binary_f64(int op, const double* a, size_t sa, const double* b, size_t sb,
                       double* out, size_t n);
void openhp_unary_f64(int op, const double* x, double* y, size_t n);
void openhp_reduce_f64(int op, const double* x, size_t outer, size_t n, size_t inner, double* out);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* OPENHP_C_KERNELS_H */