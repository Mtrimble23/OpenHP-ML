// Matrix-vector product: y = A x
//   A is M x N (row-major), x has N elements, y has M elements.
//   y[i] = dot(row i of A, x)
// In BLAS this is sgemv with no transpose.
//
// Each row of A is read once and used once, so GEMV does only 2 flops per
// 4 bytes loaded. For matrices bigger than the caches it's limited by memory
// bandwidth, not arithmetic: the later techniques matter most when A fits in
// cache, and multithreading matters most when it doesn't (one core can't use
// all of the memory bandwidth on its own).

#include <algorithm>
#include <vector>

#include "core/thread_pool.hpp"
#include "kernels/cpu/gemv_split.hpp"
#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

using namespace simd;

constexpr std::size_t kRows = 4;

float dot_simd(const float* OPENHP_RESTRICT a, const float* OPENHP_RESTRICT x,
               std::size_t n) noexcept {
    vf32 acc = zero();
    std::size_t j = 0;
    for (; j + kWidth <= n; j += kWidth) {
        acc = fmadd(acc, load(a + j), load(x + j));
    }
    float sum = hsum(acc);
    for (; j < n; ++j) sum += a[j] * x[j];
    return sum;
}

float dot_blocked(const float* OPENHP_RESTRICT a, const float* OPENHP_RESTRICT x,
                  std::size_t n) noexcept {
    vf32 s0 = zero(), s1 = zero(), s2 = zero(), s3 = zero();
    std::size_t j = 0;
    for (; j + 4 * kWidth <= n; j += 4 * kWidth) {
        s0 = fmadd(s0, load(a + j), load(x + j));
        s1 = fmadd(s1, load(a + j + kWidth), load(x + j + kWidth));
        s2 = fmadd(s2, load(a + j + 2 * kWidth), load(x + j + 2 * kWidth));
        s3 = fmadd(s3, load(a + j + 3 * kWidth), load(x + j + 3 * kWidth));
    }
    for (; j + kWidth <= n; j += kWidth) {
        s0 = fmadd(s0, load(a + j), load(x + j));
    }
    float sum = hsum(add(add(s0, s1), add(s2, s3)));
    for (; j < n; ++j) sum += a[j] * x[j];
    return sum;
}

// Register-blocked y[r0, r1) = A[r0:r1, 0:n] x[0:n].
void matvec_rows_blocked(const float* OPENHP_RESTRICT A, std::size_t lda,
                         const float* OPENHP_RESTRICT x, float* OPENHP_RESTRICT y,
                         std::size_t r0, std::size_t r1, std::size_t n) noexcept {
    std::size_t i = r0;
    for (; i + kRows <= r1; i += kRows) {
        const float* a0 = A + i * lda;
        const float* a1 = a0 + lda;
        const float* a2 = a1 + lda;
        const float* a3 = a2 + lda;

        vf32 s00 = zero(), s01 = zero();
        vf32 s10 = zero(), s11 = zero();
        vf32 s20 = zero(), s21 = zero();
        vf32 s30 = zero(), s31 = zero();

        std::size_t j = 0;
        for (; j + 2 * kWidth <= n; j += 2 * kWidth) {
            const vf32 x0 = load(x + j);
            const vf32 x1 = load(x + j + kWidth);
            s00 = fmadd(s00, load(a0 + j), x0);
            s01 = fmadd(s01, load(a0 + j + kWidth), x1);
            s10 = fmadd(s10, load(a1 + j), x0);
            s11 = fmadd(s11, load(a1 + j + kWidth), x1);
            s20 = fmadd(s20, load(a2 + j), x0);
            s21 = fmadd(s21, load(a2 + j + kWidth), x1);
            s30 = fmadd(s30, load(a3 + j), x0);
            s31 = fmadd(s31, load(a3 + j + kWidth), x1);
        }
        for (; j + kWidth <= n; j += kWidth) {
            const vf32 x0 = load(x + j);
            s00 = fmadd(s00, load(a0 + j), x0);
            s10 = fmadd(s10, load(a1 + j), x0);
            s20 = fmadd(s20, load(a2 + j), x0);
            s30 = fmadd(s30, load(a3 + j), x0);
        }

        float t0 = hsum(add(s00, s01));
        float t1 = hsum(add(s10, s11));
        float t2 = hsum(add(s20, s21));
        float t3 = hsum(add(s30, s31));
        for (; j < n; ++j) {
            const float xj = x[j];
            t0 += a0[j] * xj;
            t1 += a1[j] * xj;
            t2 += a2[j] * xj;
            t3 += a3[j] * xj;
        }
        y[i] = t0;
        y[i + 1] = t1;
        y[i + 2] = t2;
        y[i + 3] = t3;
    }
    for (; i < r1; ++i) {
        y[i] = dot_blocked(A + i * lda, x, n);
    }
}

// Threading split 1: threads take groups of rows and write y directly.
void matvec_split_rows(const float* A, const float* x, float* y, std::size_t M, std::size_t N,
                       detail::ThreadPool& pool) {
    const std::size_t units = (M + kRows - 1) / kRows;
    const std::size_t grain = std::max<std::size_t>(1, kThreadGrainWork / (kRows * std::max<std::size_t>(N, 1)));

    pool.parallel_for(units, grain, [&](std::size_t u0, std::size_t u1) {
        matvec_rows_blocked(A, N, x, y, u0 * kRows, std::min(u1 * kRows, M), N);
    });
}

// Threading split 2:
void matvec_split_cols(const float* A, const float* x, float* y, std::size_t M, std::size_t N,
                       detail::ThreadPool& pool) {
    const SplitPlan plan = plan_split(N, M * N, 32, pool.size());
    if (plan.parts == 1) { 
        matvec_rows_blocked(A, N, x, y, 0, M, N);
        return;
    }

    std::vector<float> partial(plan.parts * M);
    pool.parallel_for(plan.parts, 1, [&](std::size_t p0, std::size_t p1) {
        for (std::size_t p = p0; p < p1; ++p) {
            const std::size_t c0 = p * plan.step;
            const std::size_t c1 = std::min(c0 + plan.step, N);
            matvec_rows_blocked(A + c0, N, x + c0, partial.data() + p * M, 0, M, c1 - c0);
        }
    });
    sum_partials(partial.data(), plan.parts, M, y);
}

}  // namespace

// 1. Scalar: one multiply-add at a time. The baseline.
void matvec_scalar_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                       float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        const float* row = A + i * N;
        float sum = 0.0f;
        OPENHP_NO_VECTORIZE
        for (std::size_t j = 0; j < N; ++j) {
            sum += row[j] * x[j];
        }
        y[i] = sum;
    }
}

// 2. SIMD: kWidth multiply-adds per instruction, one accumulator per row.
void matvec_simd_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                     float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        y[i] = dot_simd(A + i * N, x, N);
    }
}

// 3. SIMD + register blocking.
void matvec_blocked_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                        float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    matvec_rows_blocked(A, N, x, y, 0, M, N);
}

// 4. Multithreaded: register-blocked, split across the thread pool.
void matvec_threaded_f32(const float* A, const float* x, float* y,
                         std::size_t M, std::size_t N) {
    detail::ThreadPool& pool = detail::ThreadPool::instance();
    const std::size_t row_units = (M + kRows - 1) / kRows;
    if (2 * row_units >= pool.size()) {
        matvec_split_rows(A, x, y, M, N, pool);
    } else {
        matvec_split_cols(A, x, y, M, N, pool);
    }
}

}  // namespace openhp::kernels