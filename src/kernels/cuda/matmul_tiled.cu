#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

constexpr unsigned kTile = 16;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + what + ": " + cudaGetErrorString(status));
    }
}

template<unsigned Tile>
__global__ void matmul_tiled_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    unsigned M, unsigned N, unsigned K) {
    // Think about making these flat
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

    // write result
    if (row < M && col < N) {
        C[std::size_t{row} * N + col] = sum;
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(float)), "cudaMalloc");
    }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* get() const noexcept { return ptr_; }

private:
    float* ptr_ = nullptr;
};

} // namespace

bool cuda_available() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void matmul_cuda_f32(const float* A, const float* B, float* C,
                     std::size_t M, std::size_t N, std::size_t K) {
    if (M == 0 || N == 0) return;

    constexpr std::size_t kMaxDim = std::numeric_limits<unsigned>::max();
    if (M > kMaxDim || N > kMaxDim || K > kMaxDim || (M + kTile - 1) / kTile > 65535) {
        throw std::invalid_argument("CUDA matmul: matrix too large for this kernel");
    }

    DeviceBuffer a(M * K), b(K * N), c(M * N);
    check(cudaMemcpy(a.get(), A, M * K * sizeof(float), cudaMemcpyHostToDevice), "copy A");
    check(cudaMemcpy(b.get(), B, K * N * sizeof(float), cudaMemcpyHostToDevice), "copy B");

    const dim3 threads(kTile, kTile);
    const dim3 blocks(static_cast<unsigned>((N + kTile - 1) / kTile),
                      static_cast<unsigned>((M + kTile - 1) / kTile));
    matmul_tiled_kernel<kTile><<<blocks, threads>>>(
        a.get(), b.get(), c.get(),
        static_cast<unsigned>(M), static_cast<unsigned>(N), static_cast<unsigned>(K));
    check(cudaGetLastError(), "kernel launch");

    check(cudaMemcpy(C, c.get(), M * N * sizeof(float), cudaMemcpyDeviceToHost), "copy C");
}

} // namespace openhp::kernels