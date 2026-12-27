// Tests for the C++ kernels, through the C API that Rust calls.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "openhp/c/gpu.h"
#include "openhp/c/kernels.h"

namespace {

int g_failures = 0;

void check(bool ok, const char* what, std::size_t a = 0, std::size_t b = 0, std::size_t c = 0) {
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s (%zu, %zu, %zu)\n", what, a, b, c);
    }
}

struct Rng {
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    std::uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    float trit() { return float(int(next() % 3) - 1); }
};

std::vector<float> trits(Rng& rng, std::size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.trit();
    return v;
}

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

constexpr std::size_t kSizes[] = {0, 1, 3, 4, 7, 8, 9, 16, 17, 33, 64, 65, 130};

using VecKernel = void (*)(const float*, const float*, float*, std::size_t, std::size_t);

void test_matvec() {
    const VecKernel kernels[] = {openhp_matvec_scalar_f32, openhp_matvec_simd_f32,
                                 openhp_matvec_blocked_f32};
    Rng rng;
    for (std::size_t M : kSizes) {
        for (std::size_t N : kSizes) {
            const auto A = trits(rng, M * N);
            const auto x = trits(rng, N);
            for (VecKernel kernel : kernels) {
                std::vector<float> y(M, kNaN);
                kernel(A.data(), x.data(), y.data(), M, N);
                for (std::size_t i = 0; i < M; ++i) {
                    float ref = 0.0f;
                    for (std::size_t j = 0; j < N; ++j) ref += A[i * N + j] * x[j];
                    check(y[i] == ref, "matvec", M, N, i);
                }
            }
        }
    }
}

void test_vecmat() {
    const VecKernel kernels[] = {openhp_vecmat_scalar_f32, openhp_vecmat_simd_f32,
                                 openhp_vecmat_blocked_f32};
    Rng rng;
    for (std::size_t M : kSizes) {
        for (std::size_t N : kSizes) {
            const auto x = trits(rng, M);
            const auto A = trits(rng, M * N);
            for (VecKernel kernel : kernels) {
                std::vector<float> y(N, kNaN);
                kernel(x.data(), A.data(), y.data(), M, N);
                for (std::size_t j = 0; j < N; ++j) {
                    float ref = 0.0f;
                    for (std::size_t i = 0; i < M; ++i) ref += x[i] * A[i * N + j];
                    check(y[j] == ref, "vecmat", M, N, j);
                }
            }
        }
    }
}


void test_ranges() {
    Rng rng;
    const std::size_t M = 37;
    const std::size_t N = 29;
    const std::size_t lda = N + 3;
    const auto A = trits(rng, M * lda);
    const auto x_n = trits(rng, N);
    const auto x_m = trits(rng, M);

    for (std::size_t r0 = 0; r0 <= M; r0 += 6) {
        for (std::size_t r1 = r0; r1 <= M; r1 += 5) {
            std::vector<float> y(M, kNaN);
            openhp_matvec_rows_f32(A.data(), lda, x_n.data(), y.data(), r0, r1, N);
            for (std::size_t i = 0; i < M; ++i) {
                if (i < r0 || i >= r1) {
                    check(std::isnan(y[i]), "matvec_rows wrote outside its rows", r0, r1, i);
                    continue;
                }
                float ref = 0.0f;
                for (std::size_t j = 0; j < N; ++j) ref += A[i * lda + j] * x_n[j];
                check(y[i] == ref, "matvec_rows", r0, r1, i);
            }
        }
    }

    for (std::size_t c0 = 0; c0 <= N; c0 += 4) {
        for (std::size_t c1 = c0; c1 <= N; c1 += 7) {
            std::vector<float> y(N, kNaN);
            openhp_vecmat_cols_f32(x_m.data(), A.data(), y.data(), M, N, c0, c1);
            for (std::size_t j = 0; j < N; ++j) {
                if (j < c0 || j >= c1) {
                    check(std::isnan(y[j]), "vecmat_cols wrote outside its columns", c0, c1, j);
                    continue;
                }
                float ref = 0.0f;
                for (std::size_t i = 0; i < M; ++i) ref += x_m[i] * A[i * N + j];
                check(y[j] == ref, "vecmat_cols", c0, c1, j);
            }
        }
    }
}

std::vector<float> matmul_reference(const std::vector<float>& A, const std::vector<float>& B,
                                    std::size_t M, std::size_t N, std::size_t K) {
    std::vector<float> C(M * N, 0.0f);
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t k = 0; k < K; ++k)
            for (std::size_t j = 0; j < N; ++j) C[i * N + j] += A[i * K + k] * B[k * N + j];
    return C;
}

struct Shape {
    std::size_t M, N, K;
};
constexpr Shape kShapes[] = {{0, 5, 3},  {5, 0, 3},   {4, 5, 0},   {1, 1, 1},
                             {3, 5, 7},  {16, 16, 16}, {17, 33, 65}, {64, 1, 64},
                             {1, 64, 64}, {100, 70, 130}};

using MatmulKernel = void (*)(const float*, const float*, float*, std::size_t, std::size_t,
                              std::size_t);

void test_matmul_cpu() {
    const MatmulKernel kernels[] = {openhp_matmul_naive_f32, openhp_matmul_tiled_f32};
    Rng rng;
    for (Shape s : kShapes) {
        const auto A = trits(rng, s.M * s.K);
        const auto B = trits(rng, s.K * s.N);
        const auto ref = matmul_reference(A, B, s.M, s.N, s.K);
        for (MatmulKernel kernel : kernels) {
            std::vector<float> C(s.M * s.N, kNaN);
            kernel(A.data(), B.data(), C.data(), s.M, s.N, s.K);
            check(C == ref, "matmul cpu", s.M, s.N, s.K);
        }
    }
}

using GpuMatmul = int (*)(const float*, const float*, float*, std::size_t, std::size_t,
                          std::size_t, unsigned, const char**);

constexpr std::size_t kPage = 16 * 1024;
struct PagedBuffer {
    float* data;
    explicit PagedBuffer(std::size_t count) {
        const std::size_t bytes = (count * sizeof(float) + kPage - 1) / kPage * kPage;
        data = static_cast<float*>(std::aligned_alloc(kPage, bytes == 0 ? kPage : bytes));
    }
    ~PagedBuffer() { std::free(data); }
    PagedBuffer(const PagedBuffer&) = delete;
    PagedBuffer& operator=(const PagedBuffer&) = delete;
};

void test_matmul_gpu(const char* name, int available, GpuMatmul matmul) {
    if (!available) {
        const char* reason = nullptr;
        float c = 0.0f;
        const int status = matmul(&c, &c, &c, 1, 1, 1, 0u, &reason);
        check(status == OPENHP_ERR_UNAVAILABLE, "unavailable backend must say so");
        check(reason != nullptr, "unavailable backend must give a reason");
        std::printf("%s: not available (%s)\n", name, reason != nullptr ? reason : "?");
        return;
    }

    Rng rng;
    for (Shape s : kShapes) {
        const auto A = trits(rng, s.M * s.K);
        const auto B = trits(rng, s.K * s.N);
        const auto ref = matmul_reference(A, B, s.M, s.N, s.K);
        std::vector<float> C(s.M * s.N, kNaN);
        const char* reason = nullptr;
        const int status = matmul(A.data(), B.data(), C.data(), s.M, s.N, s.K, 0u, &reason);
        check(status == OPENHP_OK, name, s.M, s.N, s.K);
        if (status != OPENHP_OK) std::printf("  reason: %s\n", reason != nullptr ? reason : "?");
        check(C == ref, "gpu matmul result", s.M, s.N, s.K);
    }

    const std::size_t M = 70, N = 90, K = 110;
    const auto A = trits(rng, M * K);
    const auto B = trits(rng, K * N);
    const auto ref = matmul_reference(A, B, M, N, K);
    PagedBuffer pa(M * K), pb(K * N), pc(M * N);
    std::memcpy(pa.data, A.data(), A.size() * sizeof(float));
    std::memcpy(pb.data, B.data(), B.size() * sizeof(float));
    for (unsigned flags = 0; flags < 8; ++flags) {
        std::fill_n(pc.data, M * N, kNaN);
        const int status = matmul(pa.data, pb.data, pc.data, M, N, K, flags, nullptr);
        check(status == OPENHP_OK, "gpu matmul in_place", flags);
        check(std::equal(ref.begin(), ref.end(), pc.data), "gpu matmul in_place result", flags);
    }
    std::printf("%s: tested\n", name);
}

}  // namespace

int main() {
    std::printf("SIMD backend: %s\n", openhp_simd_backend());
    test_matvec();
    test_vecmat();
    test_ranges();
    test_matmul_cpu();
    test_matmul_gpu("Metal", openhp_metal_available(), openhp_matmul_metal_f32);
    test_matmul_gpu("CUDA", openhp_cuda_available(), openhp_matmul_cuda_f32);

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all kernel tests passed\n");
    return 0;
}