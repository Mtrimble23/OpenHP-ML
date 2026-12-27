#include "kernels/kernels.hpp"

namespace openhp::kernels {

template <typename T>
void matmul_naive(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT B,
                  T* OPENHP_RESTRICT C, std::size_t M, std::size_t N, std::size_t K) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            T sum = T(0);
            for (std::size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

template void matmul_naive<float>(const float*, const float*, float*, std::size_t, std::size_t,
                                  std::size_t) noexcept;
template void matmul_naive<double>(const double*, const double*, double*, std::size_t,
                                   std::size_t, std::size_t) noexcept;

}  // namespace openhp::kernels