#pragma once

#include <cstddef>

namespace openhp::parallel {

void matvec_threaded_f32(const float* A, const float* x, float* y,
                         std::size_t M, std::size_t N);

void vecmat_threaded_f32(const float* x, const float* A, float* y,
                         std::size_t M, std::size_t N);

} // nmespace openhp::parallel