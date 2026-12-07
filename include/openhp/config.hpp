#pragma once

#include <cstddef>

namespace openhp {

inline constexpr std::size_t kMaxDims = 16;
inline constexpr std::size_t kDefaultAlignment = 64;

}

#if defined(_MSC_VER)
#define OPENHP_RESTRICT __restrict
#else
#define OPENHP_RESTRICT __restrict__
#endif