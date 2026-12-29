#include <algorithm>

#include "kernels/cpu/simd.hpp"
#include "kernels/kernels.hpp"

namespace openhp::kernels {

namespace {

#if defined(OPENHP_SIMD_NEON) || defined(OPENHP_SIMD_AVX2)
constexpr std::size_t kMr = 6;
template <typename T>
constexpr std::size_t kNr = 64 / sizeof(T);
#else
constexpr std::size_t kMr = 4;
template <typename T>
constexpr std::size_t kNr = 4;
#endif

constexpr std::size_t kMc = 120;
constexpr std::size_t kKc = 512;
constexpr std::size_t kNc = 2048;

static_assert(kMc % kMr == 0, "Mc must be a whole number of micro-tiles");

constexpr std::size_t round_up(std::size_t n, std::size_t m) noexcept { return (n + m - 1) / m * m; }

template <typename T>
void pack_a(const T* OPENHP_RESTRICT a, std::size_t rsa, std::size_t csa, std::size_t mb,
            std::size_t kb, T* OPENHP_RESTRICT out) noexcept {
    const std::size_t full = mb / kMr * kMr;
    if (rsa <= csa) {
        for (std::size_t p = 0; p < kb; ++p) {
            const T* col = a + p * csa;
            T* dst = out + p * kMr;
            for (std::size_t i = 0; i < full; i += kMr) {
                for (std::size_t r = 0; r < kMr; ++r) dst[r] = col[(i + r) * rsa];
                dst += kMr * kb;
            }
        }
    } else {
        for (std::size_t i = 0; i < full; i += kMr) {
            const T* rows = a + i * rsa;
            for (std::size_t p = 0; p < kb; ++p) {
                for (std::size_t r = 0; r < kMr; ++r) out[r] = rows[r * rsa + p * csa];
                out += kMr;
            }
        }
    }
    if (full < mb) {
        T* dst = out + (rsa <= csa ? full * kb : 0);
        for (std::size_t p = 0; p < kb; ++p) {
            for (std::size_t r = 0; r < kMr; ++r) {
                dst[r] = full + r < mb ? a[(full + r) * rsa + p * csa] : T(0);
            }
            dst += kMr;
        }
    }
}

template <typename T>
void pack_b(const T* OPENHP_RESTRICT b, std::size_t rsb, std::size_t csb, std::size_t kb,
            std::size_t nb, T* OPENHP_RESTRICT out) noexcept {
    using S = simd::Simd<T>;
    constexpr std::size_t Nr = kNr<T>;
    constexpr std::size_t W = S::kWidth;
    const std::size_t full = nb / Nr * Nr;
    if (csb == 1) {
        for (std::size_t j = 0; j < full; j += Nr) {
            for (std::size_t p = 0; p < kb; ++p) {
                const T* src = b + p * rsb + j;
                for (std::size_t v = 0; v < Nr; v += W) S::store(out + v, S::load(src + v));
                out += Nr;
            }
        }
    } else {
        for (std::size_t j = 0; j < full; j += Nr) {
            for (std::size_t c = 0; c < Nr; ++c) {
                const T* col = b + (j + c) * csb;
                for (std::size_t p = 0; p < kb; ++p) out[p * Nr + c] = col[p * rsb];
            }
            out += kb * Nr;
        }
    }
    if (full < nb) {
        for (std::size_t p = 0; p < kb; ++p) {
            for (std::size_t c = 0; c < Nr; ++c) {
                out[c] = full + c < nb ? b[p * rsb + (full + c) * csb] : T(0);
            }
            out += Nr;
        }
    }
}

template <typename T>
void micro_kernel(std::size_t kb, const T* OPENHP_RESTRICT a, const T* OPENHP_RESTRICT b,
                  T* OPENHP_RESTRICT c, std::size_t ldc, std::size_t mr, std::size_t nr) noexcept {
    using S = simd::Simd<T>;
    using V = typename S::V;
    constexpr std::size_t W = S::kWidth;
    constexpr std::size_t Nr = kNr<T>;
    constexpr std::size_t Nv = Nr / W;
    static_assert(Nr % W == 0, "a micro-tile row must be whole vectors");

    V acc[kMr][Nv];
    for (std::size_t r = 0; r < kMr; ++r) {
        for (std::size_t v = 0; v < Nv; ++v) acc[r][v] = S::zero();
    }
    for (std::size_t p = 0; p < kb; ++p) {
        V bv[Nv];
        for (std::size_t v = 0; v < Nv; ++v) bv[v] = S::load(b + v * W);
        for (std::size_t r = 0; r < kMr; ++r) {
            const V av = S::broadcast(a[r]);
            for (std::size_t v = 0; v < Nv; ++v) acc[r][v] = S::fmadd(acc[r][v], av, bv[v]);
        }
        a += kMr;
        b += Nr;
    }

    if (mr == kMr && nr == Nr) {
        for (std::size_t r = 0; r < kMr; ++r) {
            for (std::size_t v = 0; v < Nv; ++v) {
                T* dst = c + r * ldc + v * W;
                S::store(dst, S::add(S::load(dst), acc[r][v]));
            }
        }
    } else {
        T tile[kMr][Nr];
        for (std::size_t r = 0; r < kMr; ++r) {
            for (std::size_t v = 0; v < Nv; ++v) S::store(&tile[r][v * W], acc[r][v]);
        }
        for (std::size_t r = 0; r < mr; ++r) {
            for (std::size_t j = 0; j < nr; ++j) c[r * ldc + j] += tile[r][j];
        }
    }
}

}  // namespace

template <typename T>
std::size_t gemm_workspace(std::size_t M, std::size_t N, std::size_t K) noexcept {
    const std::size_t kc = std::max<std::size_t>(1, std::min(K, kKc));
    const std::size_t mc = round_up(std::min(M, kMc), kMr);
    const std::size_t nc = round_up(std::min(N, kNc), kNr<T>);
    return kc * (mc + nc);
}

template <typename T>
void gemm(const T* OPENHP_RESTRICT A, std::size_t rsa, std::size_t csa,
          const T* OPENHP_RESTRICT B, std::size_t rsb, std::size_t csb,
          T* OPENHP_RESTRICT C, std::size_t ldc,
          std::size_t M, std::size_t N, std::size_t K,
          bool accumulate, T* OPENHP_RESTRICT work) noexcept {
    constexpr std::size_t Nr = kNr<T>;
    if (!accumulate) {
        for (std::size_t i = 0; i < M; ++i) std::fill_n(C + i * ldc, N, T(0));
    }
    if (M == 0 || N == 0 || K == 0) return;

    const std::size_t kc_max = std::min(K, kKc);
    T* const packed_b = work;
    T* const packed_a = work + kc_max * round_up(std::min(N, kNc), Nr);

    for (std::size_t j0 = 0; j0 < N; j0 += kNc) {
        const std::size_t nb = std::min(kNc, N - j0);
        for (std::size_t p0 = 0; p0 < K; p0 += kKc) {
            const std::size_t kb = std::min(kKc, K - p0);
            pack_b(B + p0 * rsb + j0 * csb, rsb, csb, kb, nb, packed_b);
            for (std::size_t i0 = 0; i0 < M; i0 += kMc) {
                const std::size_t mb = std::min(kMc, M - i0);
                pack_a(A + i0 * rsa + p0 * csa, rsa, csa, mb, kb, packed_a);
                for (std::size_t j = 0; j < nb; j += Nr) {
                    const T* bp = packed_b + j * kb;
                    for (std::size_t i = 0; i < mb; i += kMr) {
                        micro_kernel(kb, packed_a + i * kb, bp, C + (i0 + i) * ldc + j0 + j, ldc,
                                     std::min(kMr, mb - i), std::min(Nr, nb - j));
                    }
                }
            }
        }
    }
}

#define OPENHP_INSTANTIATE(T)                                                                  \
    template std::size_t gemm_workspace<T>(std::size_t, std::size_t, std::size_t) noexcept;    \
    template void gemm<T>(const T*, std::size_t, std::size_t, const T*, std::size_t,           \
                          std::size_t, T*, std::size_t, std::size_t, std::size_t, std::size_t, \
                          bool, T*) noexcept;
OPENHP_INSTANTIATE(float)
OPENHP_INSTANTIATE(double)
#undef OPENHP_INSTANTIATE

} // namespace openhp::kernels