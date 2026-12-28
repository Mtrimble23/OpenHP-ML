// Element-wise kernels: out = a op b, and y = f(x)

#include <cmath>

#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

template <typename T, typename F>
void binary_loop(const T* OPENHP_RESTRICT a, std::size_t sa, const T* OPENHP_RESTRICT b,
                 std::size_t sb, T* OPENHP_RESTRICT out, std::size_t n, F f) noexcept {
    if (sa == 1 && sb == 1) {
        for (std::size_t i = 0; i < n; ++i) out[i] = f(a[i], b[i]);
    } else if (sa == 1 && sb == 0) {
        const T bv = *b;
        for (std::size_t i = 0; i < n; ++i) out[i] = f(a[i], bv);
    } else if (sa == 0 && sb == 1) {
        const T av = *a;
        for (std::size_t i = 0; i < n; ++i) out[i] = f(av, b[i]);
    } else {
        for (std::size_t i = 0; i < n; ++i) out[i] = f(a[i * sa], b[i * sb]);
    }
}

template <typename T, typename F>
void unary_loop(const T* OPENHP_RESTRICT x, T* OPENHP_RESTRICT y, std::size_t n, F f) noexcept {
    for (std::size_t i = 0; i < n; ++i) y[i] = f(x[i]);
}

template <typename T>
T max_nan(T x, T y) noexcept {
    return (x > y || x != x) ? x : y;
}
template <typename T>
T min_nan(T x, T y) noexcept {
    return (x < y || x != x) ? x : y;
}

template <typename T>
T sigmoid(T x) noexcept {
    if (x >= T(0)) return T(1) / (T(1) + std::exp(-x));
    const T e = std::exp(x);
    return e / (T(1) + e);
}

} // namespace

template <typename T>
void binary(BinaryOp op, const T* OPENHP_RESTRICT a, std::size_t sa, const T* OPENHP_RESTRICT b,
            std::size_t sb, T* OPENHP_RESTRICT out, std::size_t n) noexcept {
    switch (op) {
        case BinaryOp::kAdd: return binary_loop(a, sa, b, sb, out, n, [](T x, T y) { return x + y; });
        case BinaryOp::kSub: return binary_loop(a, sa, b, sb, out, n, [](T x, T y) { return x - y; });
        case BinaryOp::kMul: return binary_loop(a, sa, b, sb, out, n, [](T x, T y) { return x * y; });
        case BinaryOp::kDiv: return binary_loop(a, sa, b, sb, out, n, [](T x, T y) { return x / y; });
        case BinaryOp::kMax: return binary_loop(a, sa, b, sb, out, n, max_nan<T>);
        case BinaryOp::kMin: return binary_loop(a, sa, b, sb, out, n, min_nan<T>);
    }
}

template <typename T>
void unary(UnaryOp op, const T* OPENHP_RESTRICT x, T* OPENHP_RESTRICT y, std::size_t n) noexcept {
    switch (op) {
        case UnaryOp::kNeg: return unary_loop(x, y, n, [](T v) { return -v; });
        case UnaryOp::kAbs: return unary_loop(x, y, n, [](T v) { return std::abs(v); });
        case UnaryOp::kExp: return unary_loop(x, y, n, [](T v) { return std::exp(v); });
        case UnaryOp::kLog: return unary_loop(x, y, n, [](T v) { return std::log(v); });
        case UnaryOp::kSqrt: return unary_loop(x, y, n, [](T v) { return std::sqrt(v); });
        case UnaryOp::kTanh: return unary_loop(x, y, n, [](T v) { return std::tanh(v); });
        case UnaryOp::kSigmoid: return unary_loop(x, y, n, sigmoid<T>);
        case UnaryOp::kRelu: return unary_loop(x, y, n, [](T v) { return v < T(0) ? T(0) : v; });
    }
}

#define OPENHP_INSTANTIATE(T)                                                               \
    template void binary<T>(BinaryOp, const T*, std::size_t, const T*, std::size_t, T*,     \
                            std::size_t) noexcept;                                          \
    template void unary<T>(UnaryOp, const T*, T*, std::size_t) noexcept;

OPENHP_INSTANTIATE(float)
OPENHP_INSTANTIATE(double)
#undef OPENHP_INSTANTIATE

} // namespace openhp::kernels