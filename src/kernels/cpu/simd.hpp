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

template <typename T>
struct Scalar {
    using V = T;
    static constexpr std::size_t kWidth = 1;
    static V load(const T* p) noexcept { return *p; }
    static void store(T* p, V v) noexcept { *p = v; }
    static V zero() noexcept { return T(0); }
    static V broadcast(T s) noexcept { return s; }
    static V add(V a, V b) noexcept { return a + b; }
    static V fmadd(V acc, V a, V b) noexcept { return acc + a * b; }
    static T hsum(V v) noexcept { return v; }
};

#if defined(OPENHP_SIMD_NEON)

inline constexpr const char* kName = "NEON";

template <typename T>
struct Simd;

template<>
struct Simd<float> {
    using V = float32x4_t;
    static constexpr std::size_t kWidth = 4;
    static V load(const float* p) noexcept { return vld1q_f32(p); }
    static void store(float *p, V v) noexcept { vst1q_f32(p, v); }
    static V zero() noexcept { return vdupq_n_f32(0.0f); }
    static V broadcast(float s) noexcept { return vdupq_n_f32(s); }
    static V add(V a, V b) noexcept { return vaddq_f32(a, b); }
    static V fmadd(V acc, V a, V b) noexcept { return vfmaq_f32(acc, a, b); }
    static float hsum(V v) noexcept { return vaddvq_f32(v); }
};

template<>
struct Simd<double> {
    using V = float64x2_t;
    static constexpr std::size_t kWidth = 2;
    static V load(const double* p) noexcept { return vld1q_f64(p); }
    static void store(double *p, V v) noexcept { vst1q_f64(p, v); }
    static V zero() noexcept { return vdupq_n_f64(0.0); }
    static V broadcast(double s) noexcept { return vdupq_n_f64(s); }
    static V add(V a, V b) noexcept { return vaddq_f64(a, b); }
    static V fmadd(V acc, V a, V b) noexcept { return vfmaq_f64(acc, a, b); }
    static double hsum(V v) noexcept { return vaddvq_f64(v); }
};

#elif defined(OPENHP_SIMD_AVX2)

inline constexpr const char* kName = "AVX2";

template <typename T>
struct Simd;

template<>
struct Simd<float> {
    using V = __m256;
    static constexpr std::size_t kWidth = 8;
    static V load(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static void store(float* p, V v) noexcept { _mm256_storeu_ps(p, v); }
    static V zero() noexcept { return _mm256_setzero_ps(); }
    static V broadcast(float s) noexcept { return _mm256_set1_ps(s); }
    static V add(V a, V b) noexcept { return _mm256_add_ps(a, b); }
    static V fmadd(V acc, V a, V b) noexcept { return _mm256_fmadd_ps(a, b, acc); }
    static float hsum(V v) noexcept {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        __m128 shuf = _mm_movehdup_ps(lo);
        __m128 sums = _mm_add_ps(lo, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
    }
};

template<>
struct Simd<double> {
    using V = __m256d;
    static constexpr std::size_t kWidth = 4;
    static V load(const double* p) noexcept { return _mm256_loadu_pd(p); }
    static void store(double* p, V v) noexcept { _mm256_storeu_pd(p, v); }
    static V zero() noexcept { return _mm256_setzero_pd(); }
    static V broadcast(double s) noexcept { return _mm256_set1_pd(s); }
    static V add(V a, V b) noexcept { return _mm256_add_pd(a, b); }
    static V fmadd(V acc, V a, V b) noexcept { return _mm256_fmadd_pd(a, b, acc); }
    static double hsum(V v) noexcept {
        __m128d lo = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        return _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
    }
};

#else

inline constexpr const char* kName = "scalar fallback";

template <typename T>
struct Simd : Scalar<T> {}; 

#endif

} // namespace openhp::kernels::simd