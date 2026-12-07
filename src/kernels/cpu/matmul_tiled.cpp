#include <algorithm>

#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

constexpr std::size_t kBlockN = 256;
constexpr std::size_t kBlockK = 256;
constexpr std::size_t kMr = 4; // rows of C per register tile
constexpr std::size_t kNr = 16; // colums of C per register tile (4 NEON or 2 AVX registers)

// Full kMr x kNr tile. Sizes are compile-time constants, so the compiler
// unrolls the inner loops, keeps acc in registers and vectorizes over j.
//   a: kMr rows of A, row stride lda, kb columns used
//   b: kb rows of B, row stride ldb, kNr columns used
//   c: kMr x kNr tile of C, row stride ldc (accumulated into)
void tile_full(const float* OPENHP_RESTRICT a, std::size_t lda,
               const float* OPENHP_RESTRICT b, std::size_t ldb,
               float* OPENHP_RESTRICT c, std::size_t ldc,
               std::size_t kb) noexcept {
    float acc[kMr][kNr] = {};
    for (std::size_t p = 0; p < kb; ++p) {
        const float* brow = b + p * ldb;
        for (std::size_t r = 0; r < kMr; ++r) {
            const float av = a[r * lda + p];
            for (std::size_t j = 0; j < kNr; ++j) {
                acc[r][j] += av * brow[j];
            }
        }
    }
    for (std::size_t r = 0; r < kMr; ++r) {
        for (std::size_t j = 0; j < kNr; ++j) {
            c[r * ldc + j] += acc[r][j];
        }
    }
}

void tile_edge(const float* OPENHP_RESTRICT a, std::size_t lda,
               const float* OPENHP_RESTRICT b, std::size_t ldb,
               float* OPENHP_RESTRICT c, std::size_t ldc,
               std::size_t kb, std::size_t mr, std::size_t nr) noexcept {
    float acc[kMr][kNr] = {};
    for (std::size_t p = 0; p < kb; ++p) {
        const float* brow = b + p * ldb;
        for (std::size_t r = 0; r < mr; ++r) {
            const float av = a[r * lda + p];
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

} // namespace

void matmul_tiled_f32(const float* OPENHP_RESTRICT A,
                      const float* OPENHP_RESTRICT B,
                      float* OPENHP_RESTRICT C,
                      std::size_t M, std::size_t N, std::size_t K) noexcept {
    // Tiles accumulate into C, and C is split along K into blocks, so start at 0.
    std::fill_n(C, M * N, 0.0f);

    for(std::size_t j0 = 0; j0 < N; j0 += kBlockN) {
        const std::size_t j_end = std::min(j0 + kBlockN, N);
        for (std::size_t p0 = 0; p0 < K; p0 += kBlockK) {
            const std::size_t kb = std::min(kBlockK, K - p0);
            for (std::size_t i = 0; i < M; i += kMr) {
                const std::size_t mr = std::min(kMr, M - i);
                for (std::size_t j = j0; j < j_end; j += kNr) {
                    const std::size_t nr = std::min(kNr, j_end - j);
                    const float* a = A + i * K + p0;
                    const float* b = B +p0 * N + j;
                    float* c = C + i * N + j;
                    if (mr == kMr && nr == kNr) {
                        tile_full(a, K, b, N, c, N, kb);
                    } else {
                        tile_edge(a, K, b, N, c, N, kb, mr, nr);
                    }
                }
            }
        }
    }
}

} // namespace openhp::kernels