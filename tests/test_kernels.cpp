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

template <typename T>
struct Api;

template <>
struct Api<float> {
    static constexpr const char* kName = "f32";
    static constexpr auto matvec_scalar = openhp_matvec_scalar_f32;
    static constexpr auto matvec_simd = openhp_matvec_simd_f32;
    static constexpr auto matvec_blocked = openhp_matvec_blocked_f32;
    static constexpr auto matvec_rows = openhp_matvec_rows_f32;
    static constexpr auto vecmat_scalar = openhp_vecmat_scalar_f32;
    static constexpr auto vecmat_simd = openhp_vecmat_simd_f32;
    static constexpr auto vecmat_blocked = openhp_vecmat_blocked_f32;
    static constexpr auto vecmat_cols = openhp_vecmat_cols_f32;
    static constexpr auto matmul_naive = openhp_matmul_naive_f32;
    static constexpr auto matmul_tiled = openhp_matmul_tiled_f32;
    static constexpr auto gemm = openhp_gemm_f32;
    static constexpr auto gemm_workspace = openhp_gemm_workspace_f32;
    static constexpr auto binary = openhp_binary_f32;
    static constexpr auto unary = openhp_unary_f32;
    static constexpr auto reduce = openhp_reduce_f32;
};

template <>
struct Api<double> {
    static constexpr const char* kName = "f64";
    static constexpr auto matvec_scalar = openhp_matvec_scalar_f64;
    static constexpr auto matvec_simd = openhp_matvec_simd_f64;
    static constexpr auto matvec_blocked = openhp_matvec_blocked_f64;
    static constexpr auto matvec_rows = openhp_matvec_rows_f64;
    static constexpr auto vecmat_scalar = openhp_vecmat_scalar_f64;
    static constexpr auto vecmat_simd = openhp_vecmat_simd_f64;
    static constexpr auto vecmat_blocked = openhp_vecmat_blocked_f64;
    static constexpr auto vecmat_cols = openhp_vecmat_cols_f64;
    static constexpr auto matmul_naive = openhp_matmul_naive_f64;
    static constexpr auto matmul_tiled = openhp_matmul_tiled_f64;
    static constexpr auto gemm = openhp_gemm_f64;
    static constexpr auto gemm_workspace = openhp_gemm_workspace_f64;
    static constexpr auto binary = openhp_binary_f64;
    static constexpr auto unary = openhp_unary_f64;
    static constexpr auto reduce = openhp_reduce_f64;
};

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
    int trit() { return int(next() % 3) - 1; }
};

template <typename T>
std::vector<T> trits(Rng& rng, std::size_t n) {
    std::vector<T> v(n);
    for (T& x : v) x = T(rng.trit());
    return v;
}

template <typename T>
constexpr T kNaN = std::numeric_limits<T>::quiet_NaN();

constexpr std::size_t kSizes[] = {0, 1, 3, 4, 7, 8, 9, 16, 17, 33, 64, 65, 130};

template <typename T>
using VecKernel = void (*)(const T*, const T*, T*, std::size_t, std::size_t);

template <typename T>
void test_matvec() {
    const VecKernel<T> kernels[] = {Api<T>::matvec_scalar, Api<T>::matvec_simd,
                                    Api<T>::matvec_blocked};
    Rng rng;
    for (std::size_t M : kSizes) {
        for (std::size_t N : kSizes) {
            const auto A = trits<T>(rng, M * N);
            const auto x = trits<T>(rng, N);
            for (VecKernel<T> kernel : kernels) {
                std::vector<T> y(M, kNaN<T>);
                kernel(A.data(), x.data(), y.data(), M, N);
                for (std::size_t i = 0; i < M; ++i) {
                    T ref = 0;
                    for (std::size_t j = 0; j < N; ++j) ref += A[i * N + j] * x[j];
                    check(y[i] == ref, "matvec", M, N, i);
                }
            }
        }
    }
}

template <typename T>
void test_vecmat() {
    const VecKernel<T> kernels[] = {Api<T>::vecmat_scalar, Api<T>::vecmat_simd,
                                    Api<T>::vecmat_blocked};
    Rng rng;
    for (std::size_t M : kSizes) {
        for (std::size_t N : kSizes) {
            const auto x = trits<T>(rng, M);
            const auto A = trits<T>(rng, M * N);
            for (VecKernel<T> kernel : kernels) {
                std::vector<T> y(N, kNaN<T>);
                kernel(x.data(), A.data(), y.data(), M, N);
                for (std::size_t j = 0; j < N; ++j) {
                    T ref = 0;
                    for (std::size_t i = 0; i < M; ++i) ref += x[i] * A[i * N + j];
                    check(y[j] == ref, "vecmat", M, N, j);
                }
            }
        }
    }
}

template <typename T>
void test_ranges() {
    Rng rng;
    const std::size_t M = 37;
    const std::size_t N = 29;
    const std::size_t lda = N + 3;
    const auto A = trits<T>(rng, M * lda);
    const auto x_n = trits<T>(rng, N);
    const auto x_m = trits<T>(rng, M);

    for (std::size_t r0 = 0; r0 <= M; r0 += 6) {
        for (std::size_t r1 = r0; r1 <= M; r1 += 5) {
            std::vector<T> y(M, kNaN<T>);
            Api<T>::matvec_rows(A.data(), lda, x_n.data(), y.data(), r0, r1, N);
            for (std::size_t i = 0; i < M; ++i) {
                if (i < r0 || i >= r1) {
                    check(std::isnan(y[i]), "matvec_rows wrote outside its rows", r0, r1, i);
                    continue;
                }
                T ref = 0;
                for (std::size_t j = 0; j < N; ++j) ref += A[i * lda + j] * x_n[j];
                check(y[i] == ref, "matvec_rows", r0, r1, i);
            }
        }
    }

    for (std::size_t c0 = 0; c0 <= N; c0 += 4) {
        for (std::size_t c1 = c0; c1 <= N; c1 += 7) {
            std::vector<T> y(N, kNaN<T>);
            Api<T>::vecmat_cols(x_m.data(), A.data(), y.data(), M, N, c0, c1);
            for (std::size_t j = 0; j < N; ++j) {
                if (j < c0 || j >= c1) {
                    check(std::isnan(y[j]), "vecmat_cols wrote outside its columns", c0, c1, j);
                    continue;
                }
                T ref = 0;
                for (std::size_t i = 0; i < M; ++i) ref += x_m[i] * A[i * N + j];
                check(y[j] == ref, "vecmat_cols", c0, c1, j);
            }
        }
    }
}

template <typename T>
std::vector<T> matmul_reference(const std::vector<T>& A, const std::vector<T>& B,
                                std::size_t M, std::size_t N, std::size_t K) {
    std::vector<T> C(M * N, T(0));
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

template <typename T>
using MatmulKernel = void (*)(const T*, const T*, T*, std::size_t, std::size_t, std::size_t);

template <typename T>
void test_matmul_cpu() {
    const MatmulKernel<T> kernels[] = {Api<T>::matmul_naive, Api<T>::matmul_tiled};
    Rng rng;
    for (Shape s : kShapes) {
        const auto A = trits<T>(rng, s.M * s.K);
        const auto B = trits<T>(rng, s.K * s.N);
        const auto ref = matmul_reference(A, B, s.M, s.N, s.K);
        for (MatmulKernel<T> kernel : kernels) {
            std::vector<T> C(s.M * s.N, kNaN<T>);
            kernel(A.data(), B.data(), C.data(), s.M, s.N, s.K);
            check(C == ref, "matmul cpu", s.M, s.N, s.K);
        }
    }
}

// ---- GEMM, with any strides ------------------------------------------------------

struct Layout {
    bool transposed;
    std::size_t pad;
    const char* name;
};
constexpr Layout kLayouts[] = {{false, 0, "rows"}, {false, 3, "padded rows"}, {true, 2, "transposed"}};

template <typename T>
std::vector<T> store(const std::vector<T>& m, std::size_t rows, std::size_t cols, Layout l,
                     std::size_t& rs, std::size_t& cs) {
    if (l.transposed) {
        rs = 1;
        cs = rows + l.pad;
    } else {
        rs = cols + l.pad;
        cs = 1;
    }
    std::vector<T> out(l.transposed ? cols * cs : rows * rs, kNaN<T>);
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < cols; ++j) out[i * rs + j * cs] = m[i * cols + j];
    return out;
}

template <typename T>
void test_gemm_shape(Rng& rng, Shape s) {
    const auto A = trits<T>(rng, s.M * s.K);
    const auto B = trits<T>(rng, s.K * s.N);
    const auto ref = matmul_reference(A, B, s.M, s.N, s.K);
    const std::size_t ldc = s.N + 2;
    std::vector<T> work(Api<T>::gemm_workspace(s.M, s.N, s.K));
    for (Layout la : kLayouts) {
        for (Layout lb : kLayouts) {
            std::size_t rsa = 0, csa = 0, rsb = 0, csb = 0;
            const auto a = store(A, s.M, s.K, la, rsa, csa);
            const auto b = store(B, s.K, s.N, lb, rsb, csb);
            for (int accumulate : {0, 1}) {
                std::vector<T> C(s.M * ldc, accumulate ? T(1) : kNaN<T>);
                for (std::size_t i = 0; i < s.M; ++i)
                    for (std::size_t j = s.N; j < ldc; ++j) C[i * ldc + j] = T(7);
                Api<T>::gemm(a.data(), rsa, csa, b.data(), rsb, csb, C.data(), ldc, s.M, s.N, s.K,
                             accumulate, work.data());
                bool ok = true;
                for (std::size_t i = 0; i < s.M; ++i) {
                    for (std::size_t j = 0; j < s.N; ++j)
                        ok &= C[i * ldc + j] == ref[i * s.N + j] + T(accumulate);
                    for (std::size_t j = s.N; j < ldc; ++j) ok &= C[i * ldc + j] == T(7);
                }
                if (!ok) std::printf("  A %s, B %s, accumulate %d\n", la.name, lb.name, accumulate);
                check(ok, "gemm", s.M, s.N, s.K);
            }
        }
    }
}

template <typename T>
void test_gemm() {
    constexpr Shape kBlockShapes[] = {{130, 70, 600}, {7, 2100, 9}, {125, 33, 1030}};
    Rng rng;
    for (Shape s : kShapes) test_gemm_shape<T>(rng, s);
    for (Shape s : kBlockShapes) test_gemm_shape<T>(rng, s);
}

void test_f64_precision() {
    const double A[3] = {1e8, 1.0, -1e8};
    const double x[3] = {1.0, 1.0, 1.0};
    const VecKernel<double> matvecs[] = {Api<double>::matvec_scalar, Api<double>::matvec_simd,
                                         Api<double>::matvec_blocked};
    for (VecKernel<double> kernel : matvecs) {
        double y = 0.0;
        kernel(A, x, &y, 1, 3);
        check(y == 1.0, "f64 matvec precision");
    }
    double y = 0.0;
    Api<double>::vecmat_blocked(A, x, &y, 3, 1); 
    check(y == 1.0, "f64 vecmat precision");
    Api<double>::matmul_tiled(A, x, &y, 1, 1, 3);
    check(y == 1.0, "f64 matmul precision");
    std::vector<double> work(Api<double>::gemm_workspace(1, 1, 3));
    Api<double>::gemm(A, 3, 1, x, 1, 1, &y, 1, 1, 1, 3, 0, work.data());
    check(y == 1.0, "f64 gemm precision");
}

// ---- Element-wise and reductions ----------------------------------------------

template <typename T>
bool same(T x, T y) {
    return x == y || (std::isnan(x) && std::isnan(y));
}

template <typename T>
bool close_rel(T got, T want) {
    if (std::isinf(want) || want == T(0)) return got == want;
    return std::abs(double(got) - double(want)) <= 8.0 * double(std::numeric_limits<T>::epsilon()) *
                                                       std::abs(double(want));
}

template <typename T>
T ref_binary(int op, T x, T y) {
    switch (op) {
        case OPENHP_BINARY_ADD: return x + y;
        case OPENHP_BINARY_SUB: return x - y;
        case OPENHP_BINARY_MUL: return x * y;
        case OPENHP_BINARY_DIV: return x / y;
        case OPENHP_BINARY_MAX: return (std::isnan(x) || std::isnan(y)) ? kNaN<T> : std::max(x, y);
        default: return (std::isnan(x) || std::isnan(y)) ? kNaN<T> : std::min(x, y);
    }
}

template <typename T>
void test_binary() {
    Rng rng;
    const std::size_t n = 37;
    std::vector<T> a(3 * n), b(3 * n);
    for (T& v : a) v = T(rng.trit()) + T(2);
    for (T& v : b) v = T(rng.trit()) - T(2);
    a[5] = kNaN<T>;
    const std::size_t strides[][2] = {{1, 1}, {1, 0}, {0, 1}, {0, 0}, {2, 3}, {3, 1}};
    for (int op = OPENHP_BINARY_ADD; op <= OPENHP_BINARY_MIN; ++op) {
        for (const auto& st : strides) {
            std::vector<T> out(n, T(123));
            Api<T>::binary(op, a.data(), st[0], b.data(), st[1], out.data(), n);
            for (std::size_t i = 0; i < n; ++i) {
                const T want = ref_binary(op, a[i * st[0]], b[i * st[1]]);
                check(same(out[i], want), "binary", std::size_t(op), st[0] * 10 + st[1], i);
            }
        }
    }
    std::vector<T> sq(n);
    Api<T>::binary(OPENHP_BINARY_MUL, a.data(), 1, a.data(), 1, sq.data(), n);
    check(same(sq[0], a[0] * a[0]), "binary with a == b");
}

template <typename T>
void test_unary() {
    const T xs[] = {T(-1000), T(-3.5), T(-1), T(-0.25), T(0), T(0.25), T(1), T(2.5), T(1000)};
    const std::size_t n = sizeof(xs) / sizeof(xs[0]);
    std::vector<T> y(n);
    const auto run = [&](int op) { Api<T>::unary(op, xs, y.data(), n); };

    run(OPENHP_UNARY_NEG);
    for (std::size_t i = 0; i < n; ++i) check(y[i] == -xs[i], "neg", i);
    run(OPENHP_UNARY_ABS);
    for (std::size_t i = 0; i < n; ++i) check(y[i] == std::abs(xs[i]), "abs", i);
    run(OPENHP_UNARY_EXP);
    for (std::size_t i = 0; i < n; ++i) check(close_rel(y[i], std::exp(xs[i])), "exp", i);
    run(OPENHP_UNARY_TANH);
    for (std::size_t i = 0; i < n; ++i) check(close_rel(y[i], std::tanh(xs[i])), "tanh", i);
    run(OPENHP_UNARY_RELU);
    for (std::size_t i = 0; i < n; ++i) check(y[i] == (xs[i] < 0 ? T(0) : xs[i]), "relu", i);

    run(OPENHP_UNARY_SIGMOID);
    for (std::size_t i = 0; i < n; ++i) {
        const double want = 1.0 / (1.0 + std::exp(-double(xs[i])));
        check(std::abs(double(y[i]) - want) <= 1e-6, "sigmoid", i);
    }
    check(y[0] == T(0) && y[n - 1] == T(1) && y[4] == T(0.5), "sigmoid at -1000, 0, 1000");

    const T pos[] = {T(0), T(0.25), T(1), T(4), T(1e6)};
    std::vector<T> z(5);
    Api<T>::unary(OPENHP_UNARY_SQRT, pos, z.data(), 5);
    for (std::size_t i = 0; i < 5; ++i) check(z[i] == std::sqrt(pos[i]), "sqrt", i);
    Api<T>::unary(OPENHP_UNARY_LOG, pos, z.data(), 5);
    for (std::size_t i = 0; i < 5; ++i) check(close_rel(z[i], std::log(pos[i])), "log", i);

    const T nan_in[] = {kNaN<T>};
    T nan_out[1] = {T(0)};
    Api<T>::unary(OPENHP_UNARY_RELU, nan_in, nan_out, 1);
    check(std::isnan(nan_out[0]), "relu(NaN) is NaN");
}

template <typename T>
void test_reduce() {
    Rng rng;
    const std::size_t shapes[][3] = {{1, 1, 1}, {1, 100, 1},  {1, 1000, 1}, {7, 33, 1},
                                     {3, 5, 4}, {1, 17, 65}, {4, 1, 9},    {2, 129, 3}};
    for (const auto& sh : shapes) {
        const std::size_t outer = sh[0], n = sh[1], inner = sh[2];
        const auto x = trits<T>(rng, outer * n * inner);
        for (int op = OPENHP_REDUCE_SUM; op <= OPENHP_REDUCE_MIN; ++op) {
            std::vector<T> out(outer * inner, kNaN<T>);
            Api<T>::reduce(op, x.data(), outer, n, inner, out.data());
            for (std::size_t o = 0; o < outer; ++o) {
                for (std::size_t i = 0; i < inner; ++i) {
                    T want = x[(o * n) * inner + i];
                    for (std::size_t k = 1; k < n; ++k) {
                        const T v = x[(o * n + k) * inner + i];
                        want = op == OPENHP_REDUCE_SUM ? want + v
                             : op == OPENHP_REDUCE_MAX ? std::max(want, v)
                                                       : std::min(want, v);
                    }
                    check(out[o * inner + i] == want, "reduce", std::size_t(op), n, o * inner + i);
                }
            }
        }
    }
    std::vector<T> out(6, kNaN<T>);
    Api<T>::reduce(OPENHP_REDUCE_SUM, nullptr, 2, 0, 3, out.data());
    for (T v : out) check(v == T(0), "empty sum");
    const T with_nan[] = {T(1), kNaN<T>, T(3)};
    T m = T(0);
    Api<T>::reduce(OPENHP_REDUCE_MAX, with_nan, 1, 3, 1, &m);
    check(std::isnan(m), "max with a NaN is NaN");
}

template <typename T>
void test_cpu_kernels() {
    test_matvec<T>();
    test_vecmat<T>();
    test_ranges<T>();
    test_matmul_cpu<T>();
    test_gemm<T>();
    test_binary<T>();
    test_unary<T>();
    test_reduce<T>();
    std::printf("CPU kernels %s: tested\n", Api<T>::kName);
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
        const auto A = trits<float>(rng, s.M * s.K);
        const auto B = trits<float>(rng, s.K * s.N);
        const auto ref = matmul_reference(A, B, s.M, s.N, s.K);
        std::vector<float> C(s.M * s.N, kNaN<float>);
        const char* reason = nullptr;
        const int status = matmul(A.data(), B.data(), C.data(), s.M, s.N, s.K, 0u, &reason);
        check(status == OPENHP_OK, name, s.M, s.N, s.K);
        if (status != OPENHP_OK) std::printf("  reason: %s\n", reason != nullptr ? reason : "?");
        check(C == ref, "gpu matmul result", s.M, s.N, s.K);
    }

    const std::size_t M = 70, N = 90, K = 110;
    const auto A = trits<float>(rng, M * K);
    const auto B = trits<float>(rng, K * N);
    const auto ref = matmul_reference(A, B, M, N, K);
    PagedBuffer pa(M * K), pb(K * N), pc(M * N);
    std::memcpy(pa.data, A.data(), A.size() * sizeof(float));
    std::memcpy(pb.data, B.data(), B.size() * sizeof(float));
    for (unsigned flags = 0; flags < 8; ++flags) {
        std::fill_n(pc.data, M * N, kNaN<float>);
        const int status = matmul(pa.data, pb.data, pc.data, M, N, K, flags, nullptr);
        check(status == OPENHP_OK, "gpu matmul in_place", flags);
        check(std::equal(ref.begin(), ref.end(), pc.data), "gpu matmul in_place result", flags);
    }
    std::printf("%s: tested\n", name);
}

}  // namespace

int main() {
    std::printf("SIMD backend: %s\n", openhp_simd_backend());
    test_cpu_kernels<float>();
    test_cpu_kernels<double>();
    test_f64_precision();
    test_matmul_gpu("Metal", openhp_metal_available(), openhp_matmul_metal_f32);
    test_matmul_gpu("CUDA", openhp_cuda_available(), openhp_matmul_cuda_f32);

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all kernel tests passed\n");
    return 0;
}