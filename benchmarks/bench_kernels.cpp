// Benchmarks for the C++ kernels, single-threaded, against the system BLAS.
//
// Build in Release (-O3) for real numbers:
//   cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
//   cmake --build build-release && ./build-release/bench_kernels
//
// BLAS uses every core by default, and our kernels use one (threads belong to
// Rust). For a one-core comparison, limit BLAS to one thread:
//   VECLIB_MAXIMUM_THREADS=1 ./build-release/bench_kernels    (macOS, Accelerate)
//   OPENBLAS_NUM_THREADS=1 ./build-release/bench_kernels      (Linux, OpenBLAS)
// On Apple Silicon, Accelerate's matmul runs on the AMX matrix unit, not the
// CPU cores, so it stays far ahead even on one thread.
//
// End-to-end numbers, with the thread pool, come from Rust:
//   cargo run --release --example bench_gemv

#include <chrono>
#include <cstdio>
#include <vector>

#include "openhp/c/gpu.h"
#include "openhp/c/kernels.h"

#if defined(OPENHP_HAVE_BLAS)
#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#elif __has_include(<cblas.h>)
#include <cblas.h>
#else
#undef OPENHP_HAVE_BLAS
#endif
#endif

namespace {

using Clock = std::chrono::steady_clock;

template <typename Fn>
double time_per_call(Fn&& fn, double min_seconds = 0.2) {
    fn(); 
    long reps = 0;
    const auto start = Clock::now();
    double elapsed = 0.0;
    do {
        fn();
        ++reps;
        elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    } while (elapsed < min_seconds);
    return elapsed / double(reps);
}

std::vector<float> filled(std::size_t n) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = float(int(i % 17) - 8) * 0.125f;
    return v;
}

template <typename Fn>
void report_gemv(const char* name, std::size_t M, std::size_t N, Fn&& fn) {
    const double s = time_per_call(fn);
    const double bytes = double(M) * double(N) * sizeof(float);
    std::printf("  %-10s %8.1f GB/s %8.1f GFLOP/s %10.1f us\n", name, bytes / s * 1e-9,
                2.0 * double(M) * double(N) / s * 1e-9, s * 1e6);
}

template <typename Fn>
void report_matmul(const char* name, std::size_t n, Fn&& fn) {
    const double s = time_per_call(fn);
    const double flops = 2.0 * double(n) * double(n) * double(n);
    std::printf("  %-10s %8.1f GFLOP/s %10.1f us\n", name, flops / s * 1e-9, s * 1e6);
}

void bench_gemv() {
    constexpr std::size_t kSizes[] = {256, 1024, 4096};
    for (std::size_t n : kSizes) {
        const std::size_t M = n, N = n;
        const auto A = filled(M * N);
        const auto x = filled(n);
        std::vector<float> y(n);

        std::printf("y = A x, A is %zu x %zu (%.1f MB)\n", M, N, double(M * N * 4) / 1e6);
        report_gemv("scalar", M, N, [&] { openhp_matvec_scalar_f32(A.data(), x.data(), y.data(), M, N); });
        report_gemv("simd", M, N, [&] { openhp_matvec_simd_f32(A.data(), x.data(), y.data(), M, N); });
        report_gemv("blocked", M, N, [&] { openhp_matvec_blocked_f32(A.data(), x.data(), y.data(), M, N); });
#if defined(OPENHP_HAVE_BLAS)
        report_gemv("blas", M, N, [&] {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, int(M), int(N), 1.0f, A.data(), int(N),
                        x.data(), 1, 0.0f, y.data(), 1);
        });
#endif

        std::printf("y = x A\n");
        report_gemv("scalar", M, N, [&] { openhp_vecmat_scalar_f32(x.data(), A.data(), y.data(), M, N); });
        report_gemv("simd", M, N, [&] { openhp_vecmat_simd_f32(x.data(), A.data(), y.data(), M, N); });
        report_gemv("blocked", M, N, [&] { openhp_vecmat_blocked_f32(x.data(), A.data(), y.data(), M, N); });
#if defined(OPENHP_HAVE_BLAS)
        report_gemv("blas", M, N, [&] { 
            cblas_sgemv(CblasRowMajor, CblasTrans, int(M), int(N), 1.0f, A.data(), int(N),
                        x.data(), 1, 0.0f, y.data(), 1);
        });
#endif
    }
}

void bench_matmul() {
    const bool metal = openhp_metal_available() != 0;
    const bool cuda = openhp_cuda_available() != 0;
    constexpr std::size_t kSizes[] = {64, 128, 256, 512, 1024};
    for (std::size_t n : kSizes) {
        const auto A = filled(n * n);
        const auto B = filled(n * n);
        std::vector<float> C(n * n);

        std::printf("C = A B, %zu x %zu\n", n, n);
        if (n <= 256) { 
            report_matmul("naive", n, [&] { openhp_matmul_naive_f32(A.data(), B.data(), C.data(), n, n, n); });
        }
        report_matmul("tiled", n, [&] { openhp_matmul_tiled_f32(A.data(), B.data(), C.data(), n, n, n); });
        std::vector<float> work(openhp_gemm_workspace_f32(n, n, n));
        report_matmul("packed", n, [&] {
            openhp_gemm_f32(A.data(), n, 1, B.data(), n, 1, C.data(), n, n, n, n, 0, work.data());
        });
        // B read as its transpose (strides swapped): the same speed, no copy.
        report_matmul("packed B^T", n, [&] {
            openhp_gemm_f32(A.data(), n, 1, B.data(), 1, n, C.data(), n, n, n, n, 0, work.data());
        });
#if defined(OPENHP_HAVE_BLAS)
        report_matmul("blas", n, [&] {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, int(n), int(n), int(n), 1.0f,
                        A.data(), int(n), B.data(), int(n), 0.0f, C.data(), int(n));
        });
#endif
        if (metal) {
            report_matmul("metal", n, [&] {
                openhp_matmul_metal_f32(A.data(), B.data(), C.data(), n, n, n, 0u, nullptr);
            });
        }
        if (cuda) {
            report_matmul("cuda", n, [&] {
                openhp_matmul_cuda_f32(A.data(), B.data(), C.data(), n, n, n, 0u, nullptr);
            });
        }
    }
}

}  // namespace

int main() {
    std::printf("OpenHP-ML kernels, SIMD backend: %s\n", openhp_simd_backend());
#if defined(OPENHP_HAVE_BLAS)
    std::printf("compared with the system BLAS (multithreaded unless limited, see the top of this file)\n\n");
#else
    std::printf("no BLAS found: kernels only\n\n");
#endif
    bench_gemv();
    std::printf("\n");
    bench_matmul();
    return 0;
}