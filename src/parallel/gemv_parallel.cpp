#include <algorithm>
#include <cstddef>
#include <vector>

#include "kernels/kernels.hpp"
#include "parallel/parallel.hpp"
#include "parallel/thread_pool.hpp"

namespace openhp::parallel {

namespace {

constexpr std::size_t kThreadGrainWork = std::size_t{1} << 18;

struct SplitPlan {
    std::size_t parts;
    std::size_t step;
};

SplitPlan plan_split(std::size_t length, std::size_t work, std::size_t align,
                     std::size_t threads) noexcept {
    std::size_t parts = std::min(threads * 4, work / kThreadGrainWork);
    parts = std::max<std::size_t>(parts, 1);

    std::size_t step = (length + parts - 1) / parts;
    step = (step + align - 1) / align * align;
    step = std::max<std::size_t>(step, 1);
    return {std::max<std::size_t>((length + step - 1) / step, 1), step};
}

void sum_partials(const float* partial, std::size_t parts, std::size_t n, float* y) noexcept {
    std::copy_n(partial, n, y);
    for (std::size_t p = 1; p < parts; ++p) {
        const float* part = partial + p * n;
        for (std::size_t i = 0; i < n; ++i) y[i] += part[i];
    }
}

// Split: threads take groups of rows and write y directly.
void matvec_split_rows(const float* A, const float* x, float* y, std::size_t M, std::size_t N,
                       ThreadPool& pool) {
    constexpr std::size_t kRows = kernels::kMatvecRowBlock;
    const std::size_t units = (M + kRows - 1) / kRows;
    const std::size_t grain = std::max<std::size_t>(1, kThreadGrainWork / (kRows * std::max<std::size_t>(N, 1)));

    pool.parallel_for(units, grain, [&](std::size_t u0, std::size_t u1) {
        kernels::matvec_rows_f32(A, N, x, y, u0 * kRows, std::min(u1 * kRows, M), N);
    });
}

// Split 2: for short, wide A
void matvec_split_cols(const float* A, const float* x, float* y, std::size_t M, std::size_t N,
                       ThreadPool& pool) {
    const SplitPlan plan = plan_split(N, M * N, 32, pool.size());
    if (plan.parts == 1) {
        kernels::matvec_rows_f32(A, N, x, y, 0, M, N);
        return;
    }

    std::vector<float> partial(plan.parts * M);
    pool.parallel_for(plan.parts, 1, [&](std::size_t p0, std::size_t p1) {
        for (std::size_t p = p0; p < p1; ++p) {
            const std::size_t c0 = p * plan.step;
            const std::size_t c1 = std::min(c0 + plan.step, N);
            kernels::matvec_rows_f32(A + c0, N, x + c0, partial.data() + p * M, 0, M, c1 - c0);
        }
    });
    sum_partials(partial.data(), plan.parts, M, y);
}

// Split 1: threads take slices of columns and write y directly
void vecmat_split_cols(const float* x, const float* A, float* y, std::size_t M, std::size_t N,
                       ThreadPool& pool) {
    constexpr std::size_t kUnit = 32;
    const std::size_t units = (N + kUnit - 1) / kUnit;
    const std::size_t grain = std::max<std::size_t>(1, kThreadGrainWork / (kUnit * std::max<std::size_t>(M, 1)));

    pool.parallel_for(units, grain, [&](std::size_t u0, std::size_t u1) {
        kernels::vecmat_cols_f32(x, A, y, M, N, u0 * kUnit, std::min(u1 * kUnit, N));
    });
}

// Split 2: for tall, skinny A
void vecmat_split_rows(const float* x, const float* A, float* y, std::size_t M, std::size_t N,
                       ThreadPool& pool) {
    const SplitPlan plan = plan_split(M, M * N, kernels::kVecmatRowBlock, pool.size());
    if (plan.parts == 1) {
        kernels::vecmat_cols_f32(x, A, y, M, N, 0, N);
        return;
    }

    std::vector<float> partial(plan.parts * N);
    pool.parallel_for(plan.parts, 1, [&](std::size_t p0, std::size_t p1) {
        for (std::size_t p = p0; p < p1; ++p) {
            const std::size_t r0 = p * plan.step;
            const std::size_t r1 = std::min(r0 + plan.step, M);
            kernels::vecmat_cols_f32(x + r0, A + r0 * N, partial.data() + p * N, r1 - r0, N, 0, N);
        }
    });
    sum_partials(partial.data(), plan.parts, N, y);
}

} // namespace

void matvec_threaded_f32(const float* A, const float* x, float* y,
                         std::size_t M, std::size_t N) {
    ThreadPool& pool = ThreadPool::instance();
    const std::size_t row_units = (M + kernels::kMatvecRowBlock - 1) / kernels::kMatvecRowBlock;
    if (2 * row_units >= pool.size()) {
        matvec_split_rows(A, x, y, M, N, pool);
    } else {
        matvec_split_cols(A, x, y, M, N, pool);
    }
}

void vecmat_threaded_f32(const float* x, const float* A, float* y,
                         std::size_t M, std::size_t N) {
    ThreadPool& pool = ThreadPool::instance();
    if (M >= N) {
        vecmat_split_rows(x, A, y, M, N, pool);
    } else {
        vecmat_split_cols(x, A, y, M, N, pool);
    }
}

} // namespace openhp::parallel