#include <algorithm>

#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

template <typename T>
T max_nan(T x, T y) noexcept {
    return (x > y || x != x) ? x : y;
}
template <typename T>
T min_nan(T x, T y) noexcept {
    return (x < y || x != x) ? x : y;
}

template <typename T>
T sum_contiguous(const T* OPENHP_RESTRICT x, std::size_t n) noexcept {
    using S = simd::Simd<T>;
    constexpr std::size_t W = S::kWidth;
    typename S::V s0 = S::zero(), s1 = S::zero(), s2 = S::zero(), s3 = S::zero();
    std::size_t k = 0;
    for (; k + 4 * W <= n; k += 4 * W) {
        s0 = S::add(s0, S::load(x + k));
        s1 = S::add(s1, S::load(x + k + W));
        s2 = S::add(s2, S::load(x + k + 2 * W));
        s3 = S::add(s3, S::load(x + k + 3 * W));
    }
    for (; k + W <= n; k += W) s0 = S::add(s0, S::load(x + k));
    T sum = S::hsum(S::add(S::add(s0, s1), S::add(s2, s3)));
    for (; k < n; ++k) sum += x[k];
    return sum;
}

template <typename T, typename F>
T fold_contiguous(const T* OPENHP_RESTRICT x, std::size_t n, F f) noexcept {
    T acc = x[0];
    for (std::size_t k = 1; k < n; ++k) acc = f(acc, x[k]);
    return acc;
}

template <typename T, typename F>
void fold_slices(const T* OPENHP_RESTRICT x, std::size_t n, std::size_t inner,
                 T* OPENHP_RESTRICT out, F f) noexcept {
    std::copy_n(x, inner, out);
    for (std::size_t k = 1; k < n; ++k) {
        const T* slice = x + k * inner;
        for (std::size_t i = 0; i < inner; ++i) out[i] = f(out[i], slice[i]);
    }
}

} // namespace

template <typename T>
void reduce(ReduceOp op, const T* OPENHP_RESTRICT x, std::size_t outer, std::size_t n,
            std::size_t inner, T* OPENHP_RESTRICT out) noexcept {
    if (n == 0) {
        std::fill_n(out, outer * inner, T(0));
        return;
    }
    for (std::size_t o = 0; o < outer; ++o) {
        const T* block = x + o * n * inner;
        T* dst = out + o * inner;
        if (inner == 1) {
            switch (op) {
                case ReduceOp::kSum: *dst = sum_contiguous(block, n); break;
                case ReduceOp::kMax: *dst = fold_contiguous(block, n, max_nan<T>); break;
                case ReduceOp::kMin: *dst = fold_contiguous(block, n, min_nan<T>); break;
            }
        } else {
            switch (op) {
                case ReduceOp::kSum: fold_slices(block, n, inner, dst, [](T a, T b) { return a + b; }); break;
                case ReduceOp::kMax: fold_slices(block, n, inner, dst, max_nan<T>); break;
                case ReduceOp::kMin: fold_slices(block, n, inner, dst, min_nan<T>); break;
            }
        }
    }
}

template void reduce<float>(ReduceOp, const float*, std::size_t, std::size_t, std::size_t,
                            float*) noexcept;
template void reduce<double>(ReduceOp, const double*, std::size_t, std::size_t, std::size_t,
                            double*) noexcept;

} // namespace openph::kernels