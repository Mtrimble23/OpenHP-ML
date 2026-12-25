#pragma once

#include <cstddef>

#ifndef OPENHP_MAX_DIMS
#define OPENHP_MAX_DIMS 16
#endif

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
#define OPENHP_HAS_EXCEPTIONS 1
#else
#define OPENHP_HAS_EXCEPTIONS 0
#endif

namespace openhp {

inline constexpr std::size_t kMaxDims = OPENHP_MAX_DIMS;
inline constexpr std::size_t kDefaultAlignment = 64;

static_assert(kMaxDims >= 1, "OPENHP_MAX_DIMS must be at least 1");

} // namespace openhp

#if defined(_MSC_VER)
#define OPENHP_RESTRICT __restrict
#else
#define OPENHP_RESTRICT __restrict__
#endif