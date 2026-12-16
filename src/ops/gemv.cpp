#include "openhp/ops/gemv.hpp"

#include <stdexcept>
#include <string>

#include "kernels/kernels.hpp"

namespace openhp::ops {

namespace {

constexpr std::size_t kThreadMinWork = std::size_t{1} << 18;

using MatvecKernel = void (*)(const float*, const float*, float*, std::size_t, std::size_t);

GemvMethod resolve(GemvMethod method, std::size_t work) {
    if (method != GemvMethod::Auto) return method;
    return work >= kThreadMinWork ? GemvMethod::Multithreaded : GemvMethod::RegisterBlocked;
}

MatvecKernel matvec_kernel(GemvMethod method) {
    switch (method) {
        case GemvMethod::Scalar:            return kernels::matvec_scalar_f32;
        case GemvMethod::Simd:              return kernels::matvec_simd_f32;
        case GemvMethod::Auto:
        case GemvMethod::RegisterBlocked:   return kernels::matvec_blocked_f32;
        case GemvMethod::Multithreaded:     return kernels::matvec_threaded_f32;
    }
    return kernels::matvec_blocked_f32;
}

MatvecKernel vecmat_kernel(GemvMethod method) {
    switch (method) {
        case GemvMethod::Scalar:            return kernels::vecmat_scalar_f32;
        case GemvMethod::Simd:              return kernels::vecmat_simd_f32;
        case GemvMethod::Auto:
        case GemvMethod::RegisterBlocked:   return kernels::vecmat_blocked_f32;
        case GemvMethod::Multithreaded:     return kernels::vecmat_threaded_f32;
    }
    return kernels::vecmat_blocked_f32;
}

bool is_transposed_contiguous(const Tensor<float>& t) {
    return t.ndim() == 2 && !t.is_contiguous() && t.transpose(0, 1).is_contiguous();
}

void check_shapes(const char* op, const Tensor<float>& matrix, const Tensor<float>& vec,
                  std::size_t matrix_dim) {
    if (matrix.ndim() != 2 || vec.ndim() != 1) {
        throw std::invalid_argument(std::string(op) + ": the matrix must be 2-D and the vector 1-D");
    }
    if (vec.shape()[0] != matrix.shape()[matrix_dim]) {
        throw std::invalid_argument(std::string(op) + ": vector length doesn't match the matrix");
    }
}

} // namespace

Tensor<float> matvec(const Tensor<float>& A, const Tensor<float>& x, GemvMethod method) {
    check_shapes("matvec", A, x, 1);
    const std::size_t M = A.shape()[0];
    const std::size_t N = A.shape()[1];

    const Tensor<float> xc = x.contiguous();
    Tensor<float> y({M});
    const GemvMethod how = resolve(method, M * N);

    if (is_transposed_contiguous(A)) {
        vecmat_kernel(how)(xc.data(), A.data(), y.data(), N, M);
    } else {
        const Tensor<float> Ac = A.contiguous();
        matvec_kernel(how)(Ac.data(), xc.data(), y.data(), M, N);
    }
    return y;
}

Tensor<float> vecmat(const Tensor<float>& x, const Tensor<float>& A, GemvMethod method) {
    check_shapes("vecmat", A, x, 0);
    const std::size_t M = A.shape()[0];
    const std::size_t N = A.shape()[1];

    const Tensor<float> xc = x.contiguous();
    Tensor<float> y({N});
    const GemvMethod how = resolve(method, M * N);

    if (is_transposed_contiguous(A)) {
        matvec_kernel(how)(A.data(), xc.data(), y.data(), N, M);
    } else {
        const Tensor<float> Ac = A.contiguous();
        vecmat_kernel(how)(xc.data(), Ac.data(), y.data(), M, N);
    }
    return y;
}

} // namespace: openhp::ops