#include <algorithm>
#include <chrono>
#include <cstdio>

#include "openhp/ops/gemv.hpp"

using openhp::Tensor;
using openhp::ops::GemvMethod;

namespace {

template <typename F>
double seconds_per_call(F&& f) {
    f();
    std::size_t reps = 1;
    for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t r = 0; r < reps; ++r) f();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s > 0.2) return s / double(reps);
        reps *= 2;
    }
}

} // namespace

int main() {
    const struct { GemvMethod m; const char* name; } methods[] = {
        {GemvMethod::Scalar, "scalar"},
        {GemvMethod::Simd, "simd"},
        {GemvMethod::RegisterBlocked, "blocked"},
        {GemvMethod::Multithreaded, "threaded"},
    };

    std::printf("%-8s %-7s", "n", "op");
    for (const auto& m : methods) std::printf(" %17s", m.name);
    std::printf("\n");

    for (std::size_t n : {std::size_t{256}, std::size_t{1024}, std::size_t{4096}, std::size_t{8192}}) {
        Tensor<float> A({n, n});
        Tensor<float> x({n});
        for (std::size_t i = 0; i < A.size(); ++i) A.data()[i] = float(i % 13) * 0.01f;
        for (std::size_t i = 0; i < n; ++i) x.data()[i] = float(i % 7) * 0.1f;
        const double bytes = double(n) * double(n) * sizeof(float);
        const double flops = 2.0 * double(n) * double(n);

        for (int op = 0; op < 2; ++op) {
            std::printf("%-8zu %-7s", n, op == 0 ? "A*x" : "x*A");
            for (const auto& m : methods) {
                const double s = seconds_per_call([&] {
                    auto y = op == 0 ? openhp::ops::matvec(A, x, m.m) : openhp::ops::vecmat(x, A, m.m);
                    (void)y;
                });
                std::printf("  %6.1f GF %5.0f GB/s", flops / s / 1e9, bytes / s / 1e9);
            }
            std::printf("\n");
        }
    }
}