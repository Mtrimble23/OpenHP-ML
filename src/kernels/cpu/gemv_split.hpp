#pragma once

#include <algorithm>
#include <cstddef>

#include "openhp/config.hpp"

namespace openhp::kernels {

inline constexpr std::size_t kThreadGrainWork = std::size_t{1} << 18;

struct SplitPlan {
    std::size_t parts;
    std::size_t step;
};

inline SplitPlan plan_split(std::size_t length, std::size_t work, std::size_t align,
                            std::size_t threads) noexcept {
    std::size_t parts = std::min(threads * 4, work / kThreadGrainWork);
    parts = std::max<std::size_t>(parts, 1);

    std::size_t step = (length + parts - 1) / parts;
    step = (step + align - 1) / align * align;
    step = std::max<std::size_t>(step, 1);
    return { std::max<std::size_t>((length + step - 1) / step, 1), step};
}

inline void sum_partials(const float* OPENHP_RESTRICT partial, std::size_t parts,
                         std::size_t n, float* OPENHP_RESTRICT y) noexcept {
    std::copy_n(partial, n, y);
    for (std::size_t p = 1; p < parts; ++p) {
        const float* part = partial + p * n;
        for (std::size_t i = 0; i < n; ++i) y[i] += part[i];
    }
}

} // namespace: openhp::kernels