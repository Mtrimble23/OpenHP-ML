#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "openhp/ops/gemv.hpp"
#include "openhp/ops/matmul.hpp"

using openhp::Tensor;
using openhp::ops::GemvMethod;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                  \
        }                                                              \
    } while (0)

namespace {

Tensor<float> random_tensor(std::initializer_list<std::size_t> shape, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    Tensor<float> t(shape);
    for (std::size_t i = 0; i < t.size(); ++i) t.data()[i] = dist(rng);
    return t;
}

// Reference results in double precision, straight from the definitions.
std::vector<double> ref_matvec(const Tensor<float>& A, const Tensor<float>& x) {
    const std::size_t M = A.shape()[0], N = A.shape()[1];
    std::vector<double> y(M, 0.0);
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < N; ++j) y[i] += double(A({i, j})) * double(x({j}));
    return y;
}
std::vector<double> ref_vecmat(const Tensor<float>& x, const Tensor<float>& A) {
    const std::size_t M = A.shape()[0], N = A.shape()[1];
    std::vector<double> y(N, 0.0);
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < N; ++j) y[j] += double(x({i})) * double(A({i, j}));
    return y;
}

// Float sums drift from the exact answer as the sum gets longer.
bool close(const Tensor<float>& got, const std::vector<double>& want, std::size_t sum_len) {
    if (got.ndim() != 1 || got.size() != want.size()) return false;
    const double tol = 1e-5 * double(sum_len + 1);
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (std::fabs(double(got.data()[i]) - want[i]) > tol) return false;
    }
    return true;
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    const GemvMethod methods[] = {GemvMethod::Scalar, GemvMethod::Simd, GemvMethod::RegisterBlocked,
                                  GemvMethod::Multithreaded, GemvMethod::Auto};

    // Sizes cover empty matrices, leftovers after 4-row and SIMD blocks, and
    // matrices big enough to actually split across threads.
    const std::size_t sizes[][2] = {  // M, N
        {0, 5}, {5, 0}, {1, 1}, {3, 7}, {4, 16}, {17, 33}, {64, 64}, {129, 257},
        {1000, 3}, {3, 1000}, {513, 2049}, {2000, 1500},
        {1000, 3}, {3, 1000}, {513, 2049}, {2000, 1500},
        {1, 600001}, {5, 200003}, {600001, 1}, {200003, 5}, {40000, 37},
    };

    for (const auto& s : sizes) {
        const std::size_t M = s[0], N = s[1];
        auto A = random_tensor({M, N}, rng);
        auto xn = random_tensor({N}, rng);  // for A x
        auto xm = random_tensor({M}, rng);  // for x A
        const auto want_mv = ref_matvec(A, xn);
        const auto want_vm = ref_vecmat(xm, A);
        for (GemvMethod m : methods) {
            CHECK(close(openhp::ops::matvec(A, xn, m), want_mv, N));
            CHECK(close(openhp::ops::vecmat(xm, A, m), want_vm, M));
        }
    }

    // Big short-wide and tall-skinny matrices, split into many parts (up to 4
    // per thread). Entries are -1, 0 or 1, so every partial sum is a small
    // integer that float holds exactly: the threaded result must match the
    // reference exactly, and a part that's missing or added twice shows up.
    {
        std::uniform_int_distribution<int> trit(-1, 1);
        auto small_ints = [&](std::initializer_list<std::size_t> shape) {
            Tensor<float> t(shape);
            for (std::size_t i = 0; i < t.size(); ++i) t.data()[i] = float(trit(rng));
            return t;
        };
        const std::size_t big[][2] = {{2, 3000017}, {3000017, 2}, {7, 1000003}, {1000003, 7}};
        for (const auto& s : big) {
            const std::size_t M = s[0], N = s[1];
            auto A = small_ints({M, N});
            auto xn = small_ints({N});
            auto xm = small_ints({M});
            const auto want_mv = ref_matvec(A, xn);
            const auto want_vm = ref_vecmat(xm, A);
            for (GemvMethod m : {GemvMethod::Multithreaded, GemvMethod::Auto}) {
                const auto mv = openhp::ops::matvec(A, xn, m);
                const auto vm = openhp::ops::vecmat(xm, A, m);
                for (std::size_t i = 0; i < M; ++i) CHECK(double(mv.data()[i]) == want_mv[i]);
                for (std::size_t j = 0; j < N; ++j) CHECK(double(vm.data()[j]) == want_vm[j]);
            }
        }
    }

    // Weights in read-only memory (like flash on a microcontroller), wrapped
    // with from_blob: no copy, including the transposed no-copy path.
    {
        static const float kW[6] = {1, 2, 3, 4, 5, 6};  // 2 x 3
        const auto W = Tensor<float>::from_blob(kW, {2, 3});
        auto x3 = Tensor<float>::zeros({3});
        x3.data()[0] = 1.0f; x3.data()[1] = 1.0f; x3.data()[2] = 1.0f;
        const auto y = openhp::ops::matvec(W, x3);  // row sums: 6, 15
        CHECK(y.data()[0] == 6.0f && y.data()[1] == 15.0f);
        auto x2 = Tensor<float>::zeros({2});
        x2.data()[0] = 1.0f; x2.data()[1] = 1.0f;
        const auto yt = openhp::ops::matvec(W.transpose(0, 1), x2);  // column sums: 5, 7, 9
        CHECK(yt.data()[0] == 5.0f && yt.data()[1] == 7.0f && yt.data()[2] == 9.0f);
    }

    // Transposed views take the no-copy path through the other kernel.
    {
        auto W = random_tensor({300, 200}, rng);
        auto At = W.transpose(0, 1);  // 200 x 300, not contiguous
        auto x300 = random_tensor({300}, rng);
        auto x200 = random_tensor({200}, rng);
        for (GemvMethod m : methods) {
            CHECK(close(openhp::ops::matvec(At, x300, m), ref_matvec(At, x300), 300));
            CHECK(close(openhp::ops::vecmat(x200, At, m), ref_vecmat(x200, At), 200));
        }
    }

    // matmul with one column or one row goes through GEMV and still matches.
    {
        using openhp::ops::MatmulBackend;
        auto A = random_tensor({70, 90}, rng);
        auto col = random_tensor({90, 1}, rng);
        auto row = random_tensor({1, 70}, rng);
        auto c1 = openhp::ops::matmul(A, col);
        auto r1 = openhp::ops::matmul(A, col, MatmulBackend::CpuNaive);
        CHECK(c1.shape()[0] == 70 && c1.shape()[1] == 1);
        for (std::size_t i = 0; i < 70; ++i) CHECK(std::fabs(c1({i, 0}) - r1({i, 0})) < 1e-3f);
        auto c2 = openhp::ops::matmul(row, A);
        auto r2 = openhp::ops::matmul(row, A, MatmulBackend::CpuNaive);
        CHECK(c2.shape()[0] == 1 && c2.shape()[1] == 90);
        for (std::size_t j = 0; j < 90; ++j) CHECK(std::fabs(c2({0, j}) - r2({0, j})) < 1e-3f);
    }

    // Bad shapes are rejected
    bool threw = false;
    try { (void)openhp::ops::matvec(Tensor<float>({3, 4}), Tensor<float>({3})); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { (void)openhp::ops::vecmat(Tensor<float>({4}), Tensor<float>({3, 4})); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { (void)openhp::ops::matvec(Tensor<float>({3, 4}), Tensor<float>({4, 1})); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    std::puts("test_gemv: all passed");
    return 0;
}