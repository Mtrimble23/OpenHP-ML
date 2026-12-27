// Vector-matrix product: y = x A
//   x has M elements, A is M x N (row-major), y has N elements.
//   y = sum over i of x[i] * (row i of A)
// In BLAS this is sgemv/dgemv with a transpose.

#include <algorithm>

#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

constexpr std::size_t kRows = kVecmatRowBlock;

}  // namespace

template <typename T>
void vecmat_cols(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A,
                 T* OPENHP_RESTRICT y, std::size_t M, std::size_t N,
                 std::size_t c0, std::size_t c1) noexcept {
    using S = simd::Simd<T>;
    using V = typename S::V;
    constexpr std::size_t W = S::kWidth;

    std::fill(y + c0, y + c1, T(0));

    std::size_t i = 0;
    for (; i + kRows <= M; i += kRows) {
        const T* a[kRows];
        V xv[kRows];
        for (std::size_t r = 0; r < kRows; ++r) {
            a[r] = A + (i + r) * N;
            xv[r] = S::broadcast(x[i + r]);
        }

        std::size_t j = c0;
        for (; j + W <= c1; j += W) {
            V acc0 = S::load(y + j);
            V acc1 = S::zero();
            for (std::size_t r = 0; r < kRows / 2; ++r) {
                acc0 = S::fmadd(acc0, xv[r], S::load(a[r] + j));
                acc1 = S::fmadd(acc1, xv[r + kRows / 2], S::load(a[r + kRows / 2] + j));
            }
            S::store(y + j, S::add(acc0, acc1));
        }
        for (; j < c1; ++j) {
            T acc = y[j];
            for (std::size_t r = 0; r < kRows; ++r) acc += x[i + r] * a[r][j];
            y[j] = acc;
        }
    }

    for (; i < M; ++i) {
        const V xi = S::broadcast(x[i]);
        const T* row = A + i * N;
        std::size_t j = c0;
        for (; j + W <= c1; j += W) {
            S::store(y + j, S::fmadd(S::load(y + j), xi, S::load(row + j)));
        }
        for (; j < c1; ++j) y[j] += x[i] * row[j];
    }
}

// Scalar
template <typename T>
void vecmat_scalar(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A,
                   T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    std::fill_n(y, N, T(0));
    for (std::size_t i = 0; i < M; ++i) {
        const T xi = x[i];
        const T* row = A + i * N;
        OPENHP_NO_VECTORIZE
        for (std::size_t j = 0; j < N; ++j) {
            y[j] += xi * row[j];
        }
    }
}

// SIMD
template <typename T>
void vecmat_simd(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A,
                 T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    using S = simd::Simd<T>;
    std::fill_n(y, N, T(0));
    for (std::size_t i = 0; i < M; ++i) {
        const typename S::V xi = S::broadcast(x[i]);
        const T* row = A + i * N;
        std::size_t j = 0;
        for (; j + S::kWidth <= N; j += S::kWidth) {
            S::store(y + j, S::fmadd(S::load(y + j), xi, S::load(row + j)));
        }
        for (; j < N; ++j) y[j] += x[i] * row[j];
    }
}

// SIMD + register blocking
template <typename T>
void vecmat_blocked(const T* OPENHP_RESTRICT x, const T* OPENHP_RESTRICT A,
                    T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    vecmat_cols(x, A, y, M, N, 0, N);
}

#define OPENHP_INSTANTIATE(T)                                                               \
    template void vecmat_cols<T>(const T*, const T*, T*, std::size_t, std::size_t,          \
                                 std::size_t, std::size_t) noexcept;                        \
    template void vecmat_scalar<T>(const T*, const T*, T*, std::size_t, std::size_t) noexcept; \
    template void vecmat_simd<T>(const T*, const T*, T*, std::size_t, std::size_t) noexcept;   \
    template void vecmat_blocked<T>(const T*, const T*, T*, std::size_t, std::size_t) noexcept;

OPENHP_INSTANTIATE(float)
OPENHP_INSTANTIATE(double)
#undef OPENHP_INSTANTIATE

}  // namespace openhp::kernels