// Matrix-vector product: y = A x
//   A is M x N (row-major), x has N elements, y has M elements.
//   y[i] = dot(row i of A, x)
// In BLAS this is sgemv/dgemv with no transpose.
//
// Each row of A is read once and used once, so GEMV does only 2 flops per
// element loaded. For matrices bigger than the caches it's limited by memory
// bandwidth, not arithmetic: the later techniques matter most when A fits in
// cache, and multithreading matters most when it doesn't (one core can't use
// all of the memory bandwidth on its own).

#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

constexpr std::size_t kRows = kMatvecRowBlock;

template <typename T>
T dot_simd(const T* OPENHP_RESTRICT a, const T* OPENHP_RESTRICT x, std::size_t n) noexcept {
    using S = simd::Simd<T>;
    typename S::V acc = S::zero();
    std::size_t j = 0;
    for (; j + S::kWidth <= n; j += S::kWidth) {
        acc = S::fmadd(acc, S::load(a + j), S::load(x + j));
    }
    T sum = S::hsum(acc);
    for (; j < n; ++j) sum += a[j] * x[j];
    return sum;
}

template <typename T>
T dot_blocked(const T* OPENHP_RESTRICT a, const T* OPENHP_RESTRICT x, std::size_t n) noexcept {
    using S = simd::Simd<T>;
    constexpr std::size_t W = S::kWidth;
    typename S::V s0 = S::zero(), s1 = S::zero(), s2 = S::zero(), s3 = S::zero();
    std::size_t j = 0;
    for (; j + 4 * W <= n; j += 4 * W) {
        s0 = S::fmadd(s0, S::load(a + j), S::load(x + j));
        s1 = S::fmadd(s1, S::load(a + j + W), S::load(x + j + W));
        s2 = S::fmadd(s2, S::load(a + j + 2 * W), S::load(x + j + 2 * W));
        s3 = S::fmadd(s3, S::load(a + j + 3 * W), S::load(x + j + 3 * W));
    }
    for (; j + W <= n; j += W) {
        s0 = S::fmadd(s0, S::load(a + j), S::load(x + j));
    }
    T sum = S::hsum(S::add(S::add(s0, s1), S::add(s2, s3)));
    for (; j < n; ++j) sum += a[j] * x[j];
    return sum;
}

}  // namespace

// Register-blocked y[r0, r1) = A[r0:r1, 0:n] x[0:n].
template <typename T>
void matvec_rows(const T* OPENHP_RESTRICT A, std::size_t lda, const T* OPENHP_RESTRICT x,
                 T* OPENHP_RESTRICT y, std::size_t r0, std::size_t r1, std::size_t n) noexcept {
    using S = simd::Simd<T>;
    using V = typename S::V;
    constexpr std::size_t W = S::kWidth;

    std::size_t i = r0;
    for (; i + kRows <= r1; i += kRows) {
        const T* a0 = A + i * lda;
        const T* a1 = a0 + lda;
        const T* a2 = a1 + lda;
        const T* a3 = a2 + lda;

        V s00 = S::zero(), s01 = S::zero();
        V s10 = S::zero(), s11 = S::zero();
        V s20 = S::zero(), s21 = S::zero();
        V s30 = S::zero(), s31 = S::zero();

        std::size_t j = 0;
        for (; j + 2 * W <= n; j += 2 * W) {
            const V x0 = S::load(x + j);
            const V x1 = S::load(x + j + W);
            s00 = S::fmadd(s00, S::load(a0 + j), x0);
            s01 = S::fmadd(s01, S::load(a0 + j + W), x1);
            s10 = S::fmadd(s10, S::load(a1 + j), x0);
            s11 = S::fmadd(s11, S::load(a1 + j + W), x1);
            s20 = S::fmadd(s20, S::load(a2 + j), x0);
            s21 = S::fmadd(s21, S::load(a2 + j + W), x1);
            s30 = S::fmadd(s30, S::load(a3 + j), x0);
            s31 = S::fmadd(s31, S::load(a3 + j + W), x1);
        }
        for (; j + W <= n; j += W) {
            const V x0 = S::load(x + j);
            s00 = S::fmadd(s00, S::load(a0 + j), x0);
            s10 = S::fmadd(s10, S::load(a1 + j), x0);
            s20 = S::fmadd(s20, S::load(a2 + j), x0);
            s30 = S::fmadd(s30, S::load(a3 + j), x0);
        }

        T t0 = S::hsum(S::add(s00, s01));
        T t1 = S::hsum(S::add(s10, s11));
        T t2 = S::hsum(S::add(s20, s21));
        T t3 = S::hsum(S::add(s30, s31));
        for (; j < n; ++j) {
            const T xj = x[j];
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

// 1. Scalar: one multiply-add at a time. The baseline.
template <typename T>
void matvec_scalar(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT x,
                   T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        const T* row = A + i * N;
        T sum = T(0);
        OPENHP_NO_VECTORIZE
        for (std::size_t j = 0; j < N; ++j) {
            sum += row[j] * x[j];
        }
        y[i] = sum;
    }
}

// 2. SIMD: kWidth multiply-adds per instruction, one accumulator per row.
template <typename T>
void matvec_simd(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT x,
                 T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        y[i] = dot_simd(A + i * N, x, N);
    }
}

// 3. SIMD + register blocking.
template <typename T>
void matvec_blocked(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT x,
                    T* OPENHP_RESTRICT y, std::size_t M, std::size_t N) noexcept {
    matvec_rows(A, N, x, y, 0, M, N);
}

#define OPENHP_INSTANTIATE(T)                                                               \
    template void matvec_rows<T>(const T*, std::size_t, const T*, T*, std::size_t,          \
                                 std::size_t, std::size_t) noexcept;                        \
    template void matvec_scalar<T>(const T*, const T*, T*, std::size_t, std::size_t) noexcept; \
    template void matvec_simd<T>(const T*, const T*, T*, std::size_t, std::size_t) noexcept;   \
    template void matvec_blocked<T>(const T*, const T*, T*, std::size_t, std::size_t) noexcept;

OPENHP_INSTANTIATE(float)
OPENHP_INSTANTIATE(double)
#undef OPENHP_INSTANTIATE

}  // namespace openhp::kernels