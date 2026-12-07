#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

#include "openhp/ops/matmul.hpp"

using openhp::Tensor;
using openhp::ops::matmul;
using openhp::ops::MatmulBackend;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                  \
        }                                                              \
    } while (0)

namespace {

Tensor<float> random_matrix(std::size_t rows, std::size_t cols, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tensor<float> t({rows, cols});
    for (std::size_t i = 0; i < t.size(); ++i) t.data()[i] = dist(rng);
    return t;
}

// Faster kernels add in a different order than the naive one, so float results
// differ slightly. Compare with a tolerance that grows with K.
bool close(const Tensor<float>& x, const Tensor<float>& y, std::size_t K) {
    if (x.size() != y.size()) return false;
    const float tol = 1e-5f * static_cast<float>(K + 1);
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (std::fabs(x.data()[i] - y.data()[i]) > tol) return false;
    }
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(42);

    // Hand-checked 2x3 @ 3x2
    {
        Tensor<float> a({2, 3});
        Tensor<float> b({3, 2});
        const float av[] = {1, 2, 3, 4, 5, 6};
        const float bv[] = {7, 8, 9, 10, 11, 12};
        for (std::size_t i = 0; i < 6; ++i) { a.data()[i] = av[i]; b.data()[i] = bv[i]; }
        auto c = matmul(a, b, MatmulBackend::CpuTiled);
        CHECK(c.shape()[0] == 2 && c.shape()[1] == 2);
        CHECK(c({0, 0}) == 58.f && c({0, 1}) == 64.f && c({1, 0}) == 139.f && c({1, 1}) == 154.f);
    }

    // Every available backend matches the naive reference, including odd
    // sizes that exercise the edge tiles and the block boundaries.
    const MatmulBackend backends[] = {MatmulBackend::CpuTiled, MatmulBackend::Metal,
                                      MatmulBackend::Cuda, MatmulBackend::Auto};
    const std::size_t sizes[][3] = {  // M, N, K
        {1, 1, 1}, {3, 5, 7}, {4, 16, 1}, {17, 33, 9}, {64, 64, 64},
        {100, 257, 300}, {257, 513, 129}, {300, 300, 600},
    };
    for (const auto& s : sizes) {
        const std::size_t M = s[0], N = s[1], K = s[2];
        auto a = random_matrix(M, K, rng);
        auto b = random_matrix(K, N, rng);
        auto ref = matmul(a, b, MatmulBackend::CpuNaive);
        for (MatmulBackend be : backends) {
            if (!openhp::ops::backend_available(be)) continue;
            CHECK(close(matmul(a, b, be), ref, K));
        }
    }

    // Transposed (non-contiguous) inputs are handled
    {
        auto at = random_matrix(40, 30, rng);  // a = at^T is 30 x 40
        auto b = random_matrix(40, 20, rng);
        auto ref = matmul(at.transpose(0, 1).contiguous(), b, MatmulBackend::CpuNaive);
        CHECK(close(matmul(at.transpose(0, 1), b), ref, 40));
    }

    // K = 0 gives zeros; M = 0 gives an empty result
    {
        auto c = matmul(Tensor<float>({3, 0}), Tensor<float>({0, 4}));
        CHECK(c.size() == 12);
        for (std::size_t i = 0; i < c.size(); ++i) CHECK(c.data()[i] == 0.f);
        CHECK(matmul(Tensor<float>({0, 5}), Tensor<float>({5, 2})).size() == 0);
    }

    // Bad shapes are rejected
    bool threw = false;
    try { (void)matmul(Tensor<float>({2, 3}), Tensor<float>({4, 2})); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { (void)matmul(Tensor<float>({2, 3, 4}), Tensor<float>({4, 2})); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    std::printf("test_matmul: all passed (Metal %s, CUDA %s)\n",
                openhp::ops::backend_available(MatmulBackend::Metal) ? "tested" : "not available",
                openhp::ops::backend_available(MatmulBackend::Cuda) ? "tested" : "not available");
    return 0;
}