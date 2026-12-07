#pragma once

#include "openhp/core/tensor.hpp"

namespace openhp::ops {

// Implementation option to run the multiply
enum class MatmulBackend {
    Auto,
    CpuNaive,
    CpuTiled,
    Metal,
    Cuda,
};

Tensor<float> matmul(const Tensor<float>& a, const Tensor<float>& b,
                     MatmulBackend backend = MatmulBackend::Auto);

bool backend_available(MatmulBackend backend) noexcept;

}