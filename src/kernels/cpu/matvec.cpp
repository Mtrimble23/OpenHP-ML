#include <algorithm>

#include "core/thread_pool.hpp"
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

void matvec_rows_blocked(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                         float* OPENHP_RESTRICT y, std::size_t r0, std::size_t r1,
                         std::size_t N) noexcept {
    std::size_t i = r0;
    for (; i + kRows <= r1; i += kRows) {
        const float* a0 = A + i * N;
        const float* a1 = a0 + N;
        const float* a2 = a1 + N;
        const float* a3 = a2 + N;

        vf32 s00 = zero(), s01 = zero();
        vf32 s10 = zero(), s11 = zero();
        vf32 s20 = zero(), s21 = zero();
        vf32 s30 = zero(), s31 = zero();

        std::size_t j = 0;
        for (; j + 2 * kWidth <= N; j += 2 * kWidth) {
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
        for (; j + kWidth <= N; j += kWidth) {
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
        for (; j < N; ++j) {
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
        y[i] = dot_simd(A + i * N, x, N);
    }
}

} // namespace

// 1. Scalar: one multiply-add at a time.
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

// 2. SIMD: kWidth multiply-adds per instruction, one accumulator per row
void matvec_simd_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                     float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        y[i] = dot_simd(A + i * N, x, N);
    }
}

// 3. SIMD + Register blocking.
void matvec_blocked_f32(const float* OPENHP_RESTRICT A, const float* OPENHP_RESTRICT x,
                        float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    matvec_rows_blocked(A, x, y, 0, M, N);
}

// 4. Multithreaded
void matvec_threaded_f32(const float* A, const float* x, float* y,
                         std::size_t M, std::size_t N) {
    const std::size_t units = (M + kRows - 1) / kRows;
    const std::size_t grain = std::max<std::size_t>(1, (std::size_t{1} << 18) / (kRows * std::max<std::size_t>(N, 1)));

    detail::ThreadPool::instance().parallel_for(units, grain, [&](std::size_t u0, std::size_t u1) {
        matvec_rows_blocked(A, x, y, u0 * kRows, std::min(u1 * kRows, M), N);
    });
}

} // namespace openhp::kernels