#pragma once

#include "openhp/core/tensor.hpp"

namespace openhp::ops {

enum class GemvMethod {
    Auto,
    Scalar,
    Simd,
    RegisterBlocked,
    Multithreaded,
};

Tensor<float> matvec(const Tensor<float>& A, const Tensor<float>& x,
                     GemvMethod method = GemvMethod::Auto);

Tensor<float> vecmat(const Tensor<float>& x, const Tensor<float>& A,
                     GemvMethod method = GemvMethod::Auto);

} // namespace: openhp::ops