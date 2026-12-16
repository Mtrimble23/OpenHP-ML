#include <algorithm>

#include "core/thread_pool.hpp"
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
    constexpr std::size_t kUnit = 32;
    const std::size_t units = (N + kUnit - 1) / kUnit;
    const std::size_t grain = std::max<std::size_t>(1, (std::size_t{1} << 18) / (kUnit * std::max<std::size_t>(M, 1)));

    detail::ThreadPool::instance().parallel_for(units, grain, [&](std::size_t u0, std::size_t u1) {
        vecmat_cols_blocked(x, A, y, M, N, u0 * kUnit, std::min(u1 * kUnit, N));
    });
}

} // namespace: openhp::kernels