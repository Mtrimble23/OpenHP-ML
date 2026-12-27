// CUDA backend: matrix multiply on NVIDIA GPUs, behind the C API in
// include/openhp/c/gpu.h.
//
// No exceptions: every failure becomes a status code and a static reason
// string (cudaGetErrorString returns static strings), because errors must
// cross into Rust as plain values.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>

#include "openhp/c/gpu.h"

namespace {

constexpr unsigned kTile = 16;

template <unsigned Tile>
__global__ void matmul_tiled_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    unsigned M, unsigned N, unsigned K) {
    __shared__ float As[Tile][Tile];
    __shared__ float Bs[Tile][Tile];

    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const unsigned row = blockIdx.y * Tile + ty;
    const unsigned col = blockIdx.x * Tile + tx;

    float sum = 0.0f;
    const unsigned tiles = (K + Tile - 1) / Tile;
    for (unsigned t = 0; t < tiles; ++t) {
        const unsigned a_col = t * Tile + tx;
        const unsigned b_row = t * Tile + ty;
        As[ty][tx] = (row < M && a_col < K) ? A[std::size_t{row} * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[std::size_t{b_row} * N + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (unsigned k = 0; k < Tile; ++k) {
            sum = fmaf(As[ty][k], Bs[k][tx], sum);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[std::size_t{row} * N + col] = sum;
    }
}

struct DeviceBuffer {
    float* ptr = nullptr;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (ptr != nullptr) cudaFree(ptr);
    }

    cudaError_t allocate(std::size_t count) {
        return cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(float));
    }
};

int fail(const char** reason, int status, const char* why) {
    if (reason != nullptr) *reason = why;
    return status;
}

int fail_cuda(const char** reason, cudaError_t error) {
    const int status = error == cudaErrorMemoryAllocation ? OPENHP_ERR_NO_MEMORY : OPENHP_ERR_FAILED;
    return fail(reason, status, cudaGetErrorString(error));
}

}  // namespace

extern "C" int openhp_cuda_available(void) {
    static const bool available = [] {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }();
    return available;
}

extern "C" int openhp_matmul_cuda_f32(const float* A, const float* B, float* C,
                                      size_t M, size_t N, size_t K, unsigned,
                                      const char** reason) {
    if (!openhp_cuda_available()) {
        return fail(reason, OPENHP_ERR_UNAVAILABLE, "no CUDA GPU found");
    }
    if (M == 0 || N == 0) return OPENHP_OK;
    if (K == 0) {
        std::fill_n(C, M * N, 0.0f);
        return OPENHP_OK;
    }

    constexpr std::size_t kMaxDim = std::numeric_limits<unsigned>::max();
    if (M > kMaxDim || N > kMaxDim || K > kMaxDim || (M + kTile - 1) / kTile > 65535) {
        return fail(reason, OPENHP_ERR_TOO_LARGE, "matrix too large for this kernel");
    }

    DeviceBuffer a, b, c;
    cudaError_t err = a.allocate(M * K);
    if (err == cudaSuccess) err = b.allocate(K * N);
    if (err == cudaSuccess) err = c.allocate(M * N);
    if (err == cudaSuccess) err = cudaMemcpy(a.ptr, A, M * K * sizeof(float), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaMemcpy(b.ptr, B, K * N * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return fail_cuda(reason, err);

    const dim3 threads(kTile, kTile);
    const dim3 blocks(static_cast<unsigned>((N + kTile - 1) / kTile),
                      static_cast<unsigned>((M + kTile - 1) / kTile));
    matmul_tiled_kernel<kTile><<<blocks, threads>>>(
        a.ptr, b.ptr, c.ptr,
        static_cast<unsigned>(M), static_cast<unsigned>(N), static_cast<unsigned>(K));

    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpy(C, c.ptr, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return fail_cuda(reason, err);
    return OPENHP_OK;
}