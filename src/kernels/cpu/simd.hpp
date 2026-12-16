#pragma once

#include <cstddef>

#if defined(__aarch64__) && defined(__ARM_NEON)
#define OPENHP_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define OPENHP_SIMD_AVX2 1
#include <immintrin.h>
#endif

#if defined(__clang__)
#define OPENHP_NO_VECTORIZE _Pragma("clang loop vectorize(disable) interleave(disable)")
#elif defined(__GNUC__) && __GNUC__ >= 14
#define OPENHP_NO_VECTORIZE _Pragma("GCC novector")
#elif defined(_MSC_VER)
#define OPENHP_NO_VECTORIZE __pragma(loop(no_vector))
#else
#define OPENHP_NO_VECTORIZE
#endif

namespace openhp::kernels::simd {

#if defined(OPENHP_SIMD_NEON)

using vf32 = float32x4_t;
inline constexpr std::size_t kWidth = 4;
inline constexpr const char* kName = "NEON";

inline vf32 load(const float* p) noexcept { return vld1q_f32(p); }
inline void store(float *p, vf32 v) noexcept { vst1q_f32(p, v); }
inline vf32 zero() noexcept { return vdupq_n_f32(0.0f); }
inline vf32 broadcast(float s) noexcept { return vdupq_n_f32(s); }
inline vf32 add(vf32 a, vf32 b) noexcept { return vaddq_f32(a, b); }
inline vf32 fmadd(vf32 acc, vf32 a, vf32 b) noexcept { return vfmaq_f32(acc, a, b); }
inline float hsum(vf32 v) noexcept { return vaddvq_f32(v); }

#elif defined(OPENHP_SIMD_AVX2)

using vf32 = __m256;
inline constexpr std::size_t kWidth = 8;
inline constexpr const char* kName = "AVX2";

inline vf32 load(const float* p) noexcept { return _mm256_loadu_ps(p); }
inline void store (float* p, vf32 v) noexcept { _mm256_storeu_ps(p, v); }
inline vf32 zero() noexcept { return _mm256_setzero_ps(); }
inline vf32 broadcast(float s) noexcept { return _mm256_set1_ps(s); }
inline vf32 add(vf32 a, vf32 b) noexcept { return _mm256_add_ps(a, b); }
inline vf32 fmadd(vf32 acc, vf32 a, vf32 b) noexcept { return _mm256_fmadd_ps(a, b, acc); }
inline float hsum(vf32 v) noexcept {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}

#else

using vf32 = float;
inline constexpr std::size_t kWidth = 1;
inline constexpr const char* kName = "scalar fallback";

inline vf32 load(const float* p) noexcept { return *p; }
inline void store(float* p, vf32 v) noexcept { *p = v; }
inline vf32 zero() noexcept { return 0.0f; }
inline vf32 broadcast(float s) noexcept { return s; }
inline vf32 add(vf32 a, vf32 b) noexcept { return a + b; }
inline vf32 fmadd(vf32 acc, vf32 a, vf32 b) noexcept { return acc + a * b; }
inline float hsum(vf32 v) noexcept { return v; }

#endif

} // namespace openhp::kernels::simd