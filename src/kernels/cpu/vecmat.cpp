#include <algorithm>
#include <vector>

#include "core/thread_pool.hpp"
#include "kernels/cpu/gemv_split.hpp"
#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

using namespace simd;

constexpr std::size_t kRows = 8;

void vecmat_cols_blocked(const float* OPENHP_RESTRICT x, const float* OPENHP_RESTRICT A,
                         float* OPENHP_RESTRICT y, std::size_t M, std::size_t N,
                         std::size_t c0, std::size_t c1) noexcept {
    std::fill(y + c0, y + c1, 0.0f);

    std::size_t i = 0;
    for (; i + kRows <= M; i += kRows) {
        const float* a[kRows];
        vf32 xv[kRows];
        for (std::size_t r = 0; r < kRows; ++r) {
            a[r] = A + (i + r) * N;
            xv[r] = broadcast(x[i + r]);
        }

        std::size_t j = c0;
        for (; j + kWidth <= c1; j += kWidth) {
            vf32 acc0 = load(y + j);
            vf32 acc1 = zero();
            for (std::size_t r = 0; r < kRows / 2; ++r) {
                acc0 = fmadd(acc0, xv[r], load(a[r] + j));
                acc1 = fmadd(acc1, xv[r + kRows / 2], load(a[r + kRows / 2] + j));
            }
            store(y + j, add(acc0, acc1));
        }
        for (; j < c1; ++j) {
            float acc = y[j];
            for (std::size_t r = 0; r < kRows; ++r) acc += x[i + r] * a[r][j];
            y[j] = acc;
        } 
    }

    for(; i < M; ++i) {
        const vf32 xi = broadcast(x[i]);
        const float* row = A + i * N;
        std::size_t j = c0;
        for (; j + kWidth <= c1; j +=kWidth) {
            store(y + j, fmadd(load(y + j), xi, load(row + j)));
        }
        for (; j < c1; ++j) y[j] += x[i] * row[j];
    }
}

// Threading split 1: threads take slices of columns and write y directly.

void vecmat_split_cols(const float* x, const float* A, float* y, std::size_t M, std::size_t N,
                       detail::ThreadPool& pool) {
    constexpr std::size_t kUnit = 32;
    const std::size_t units = (N + kUnit - 1) / kUnit;
    const std::size_t grain = std::max<std::size_t>(1, kThreadGrainWork / (kUnit * std::max<std::size_t>(M, 1)));

    pool.parallel_for(units, grain, [&](std::size_t u0, std::size_t u1) {
        vecmat_cols_blocked(x, A, y, M, N, u0 * kUnit, std::min(u1 * kUnit, N));
    });
}

// Threading split 2: for tall, skinny A. Part p computes a partial y from
void vecmat_split_rows(const float* x, const float* A, float* y, std::size_t M, std::size_t N,
                       detail::ThreadPool& pool) {
    const SplitPlan plan = plan_split(M, M * N, kRows, pool.size());
    if (plan.parts == 1) {
        vecmat_cols_blocked(x, A, y, M, N, 0, N);
        return;
    }

    std::vector<float> partial(plan.parts * N);
    pool.parallel_for(plan.parts, 1, [&](std::size_t p0, std::size_t p1) {
        for (std::size_t p = p0; p < p1; ++p) {
            const std::size_t r0 = p * plan.step;
            const std::size_t r1 = std::min(r0 + plan.step, M);
            vecmat_cols_blocked(x + r0, A + r0 * N, partial.data() + p * N, r1 - r0, N, 0, N);
        }
    });
    sum_partials(partial.data(), plan.parts, N, y);
}

} // namespace

// Scalar
void vecmat_scalar_f32(const float* OPENHP_RESTRICT x, const float* OPENHP_RESTRICT A,
                       float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    std::fill_n(y, N, 0.0f);
    for (std::size_t i = 0; i < M; ++i) {
        const float xi = x[i];
        const float* row = A + i * N;
        OPENHP_NO_VECTORIZE
        for (std::size_t j = 0; j < N; ++j) {
            y[j] += xi * row[j];
        }
    }
}

// SIMD
void vecmat_simd_f32(const float* OPENHP_RESTRICT x, const float* OPENHP_RESTRICT A,
                     float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    std::fill_n(y, N, 0.0f);
    for (std::size_t i = 0; i < M; ++i) {
        const vf32 xi = broadcast(x[i]);
        const float* row = A + i * N;
        std::size_t j = 0;
        for (; j + kWidth <= N; j += kWidth) {
            store(y + j, fmadd(load(y + j), xi, load(row + j)));
        }
        for (; j < N; ++j) y[j] += x[i] * row[j];
    }
}

// SIMD + register blocking
void vecmat_blocked_f32(const float* OPENHP_RESTRICT x, const float* OPENHP_RESTRICT A,
                        float* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    vecmat_cols_blocked(x, A, y, M, N, 0, N);
}

// Multithreaded
void vecmat_threaded_f32(const float* x, const float* A, float* y,
                         std::size_t M, std::size_t N) {
    detail::ThreadPool& pool = detail::ThreadPool::instance();
    if (M >= N) {
        vecmat_split_rows(x, A, y, M, N, pool);
    } else {
        vecmat_split_cols(x, A, y, M, N, pool);
    }
}

} // namespace: openhp::kernels