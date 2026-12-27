#include "openhp/ops/matmul.hpp"
#include "openhp/ops/gemv.hpp"
#include "openhp/core/error.hpp"
#include "kernels/kernels.hpp"
#include "openhp/c/gpu.h"

namespace openhp::ops {

namespace {

// Below this many multiply-adds (M*N*K), copying data to the GPU costs more
// than it saves, so Auto stays on the CPU. 2^24 is a 256^3 problem, which is
// where Metal overtook CpuTiled on an M5 Max. Re-tune when either kernel improves.
constexpr std::size_t kGpuMinWork = std::size_t{1} << 24;

MatmulBackend resolve(MatmulBackend requested, std::size_t M, std::size_t N, std::size_t K) {
    if (requested != MatmulBackend::Auto) {
        if (!backend_available(requested)) {
            detail::fail(Error::Runtime, "matmul: requested backend is not built in or has no device");
        }
        return requested;
    }

    const bool large = M != 0 && N != 0 && K != 0 && M * N >= kGpuMinWork / K;
    if (large && backend_available(MatmulBackend::Metal)) return MatmulBackend::Metal;
    if (large && backend_available(MatmulBackend::Cuda)) return MatmulBackend::Cuda;
    return MatmulBackend::CpuTiled;
}

} // namespace

bool backend_available(MatmulBackend backend) noexcept {
    switch(backend) {
        case MatmulBackend::Auto:
        case MatmulBackend::CpuNaive:
        case MatmulBackend::CpuTiled:
            return true;
        case MatmulBackend::Metal:
            return openhp_metal_available() != 0;
        case MatmulBackend::Cuda:
            return openhp_cuda_available() != 0;
    }
    return false;
}

Tensor<float> matmul(const Tensor<float>& a, const Tensor<float>& b, MatmulBackend backend) {
    if (a.ndim() != 2 || b.ndim() != 2) {
        detail::fail(Error::InvalidArgument, "matmul: both inputs must be 2-D");
    }
    const std::size_t M = a.shape()[0];
    const std::size_t K = a.shape()[1];
    const std::size_t N = b.shape()[1];
    if (b.shape()[0] != K) {
        detail::fail(Error::InvalidArgument, "matmul: inner dimensions differ (a is M x K, b must be K x N)");
    }

    if (backend == MatmulBackend::Auto && (N == 1 || M == 1)) {
        if (N == 1) return matvec(a, b.contiguous().reshape({K})).reshape({M, 1});
        return vecmat(a.contiguous().reshape({K}), b).reshape({1, N});
    }

    const Tensor<float> A = a.contiguous();
    const Tensor<float> B = b.contiguous();

    Tensor<float> C({M, N});

    const MatmulBackend resolved = resolve(backend, M, N, K);
    switch(resolved) {
        case MatmulBackend::CpuNaive:
            kernels::matmul_naive_f32(A.data(), B.data(), C.data(), M, N, K);
            break;
        case MatmulBackend::Auto:
        case MatmulBackend::CpuTiled:
            kernels::matmul_tiled_f32(A.data(), B.data(), C.data(), M, N, K);
            break;
        case MatmulBackend::Metal:
        case MatmulBackend::Cuda: {
            const bool metal = resolved == MatmulBackend::Metal;
            const auto run = metal ? openhp_matmul_metal_f32 : openhp_matmul_cuda_f32;
            const char* reason = "unknown error";
            if (run(A.data(), B.data(), C.data(), M, N, K, 0u, &reason) != OPENHP_OK) {
                detail::fail(Error::Runtime, reason);
            }
            break;
        }
    }
    return C;
}

} // namespace openhp::ops 