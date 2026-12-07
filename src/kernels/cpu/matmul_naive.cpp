#include "kernels/kernels.hpp"

namespace openhp::kernels {

void matmul_naive_f32(const float* OPENHP_RESTRICT A,
                       const float* OPENHP_RESTRICT B,
                       float* OPENHP_RESTRICT C,
                       std::size_t M, std::size_t N, std::size_t K) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

} // namespace openhp::kernels