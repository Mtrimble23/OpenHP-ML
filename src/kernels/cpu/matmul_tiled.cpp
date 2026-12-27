#include <algorithm>

#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

constexpr std::size_t kBlockN = 256;
constexpr std::size_t kBlockK = 256;
constexpr std::size_t kMr = 4;

template <typename T>
constexpr std::size_t kNr = 64 / sizeof(T);

template <typename T>
void tile_full(const T* OPENHP_RESTRICT a, std::size_t lda,
               const T* OPENHP_RESTRICT b, std::size_t ldb,
               T* OPENHP_RESTRICT c, std::size_t ldc,
               std::size_t kb) noexcept {
    constexpr std::size_t Nr = kNr<T>;
    T acc[kMr][Nr] = {};
    for (std::size_t p = 0; p < kb; ++p) {
        const T* brow = b + p * ldb;
        for (std::size_t r = 0; r < kMr; ++r) {
            const T av = a[r * lda + p];
            for (std::size_t j = 0; j < Nr; ++j) {
                acc[r][j] += av * brow[j];
            }
        }
    }
    for (std::size_t r = 0; r < kMr; ++r) {
        for (std::size_t j = 0; j < Nr; ++j) {
            c[r * ldc + j] += acc[r][j];
        }
    }
}

template <typename T>
void tile_edge(const T* OPENHP_RESTRICT a, std::size_t lda,
               const T* OPENHP_RESTRICT b, std::size_t ldb,
               T* OPENHP_RESTRICT c, std::size_t ldc,
               std::size_t kb, std::size_t mr, std::size_t nr) noexcept {
    T acc[kMr][kNr<T>] = {};
    for (std::size_t p = 0; p < kb; ++p) {
        const T* brow = b + p * ldb;
        for (std::size_t r = 0; r < mr; ++r) {
            const T av = a[r * lda + p];
            for (std::size_t j = 0; j < nr; ++j) {
                acc[r][j] += av * brow[j];
            }
        }
    }
    for (std::size_t r = 0; r < mr; ++r) {
        for (std::size_t j = 0; j < nr; ++j) {
            c[r * ldc + j] += acc[r][j];
        }
    }
}

}  // namespace

template <typename T>
void matmul_tiled(const T* OPENHP_RESTRICT A, const T* OPENHP_RESTRICT B,
                  T* OPENHP_RESTRICT C, std::size_t M, std::size_t N, std::size_t K) noexcept {
    constexpr std::size_t Nr = kNr<T>;
    std::fill_n(C, M * N, T(0));

    for (std::size_t j0 = 0; j0 < N; j0 += kBlockN) {
        const std::size_t j_end = std::min(j0 + kBlockN, N);
        for (std::size_t p0 = 0; p0 < K; p0 += kBlockK) {
            const std::size_t kb = std::min(kBlockK, K - p0);
            for (std::size_t i = 0; i < M; i += kMr) {
                const std::size_t mr = std::min(kMr, M - i);
                for (std::size_t j = j0; j < j_end; j += Nr) {
                    const std::size_t nr = std::min(Nr, j_end - j);
                    const T* a = A + i * K + p0;
                    const T* b = B + p0 * N + j;
                    T* c = C + i * N + j;
                    if (mr == kMr && nr == Nr) {
                        tile_full(a, K, b, N, c, N, kb);
                    } else {
                        tile_edge(a, K, b, N, c, N, kb, mr, nr);
                    }
                }
            }
        }
    }
}

template void matmul_tiled<float>(const float*, const float*, float*, std::size_t, std::size_t,
                                  std::size_t) noexcept;
template void matmul_tiled<double>(const double*, const double*, double*, std::size_t,
                                   std::size_t, std::size_t) noexcept;

}  // namespace openhp::kernels