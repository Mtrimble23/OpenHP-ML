#include "openhp/ops/gemv.hpp"

#include "kernels/kernels.hpp"
#include "openhp/core/error.hpp"

#if defined(OPENHP_WITH_THREADS)
#include "parallel/parallel.hpp"
#endif

namespace openhp::ops {

namespace {

#if defined(OPENHP_WITH_THREADS)
constexpr std::size_t kThreadMinWork = std::size_t{1} << 18;
#endif

using MatvecKernel = void (*)(const float*, const float*, float*, std::size_t, std::size_t);

GemvMethod resolve(GemvMethod method, std::size_t work) {
    if (method != GemvMethod::Auto) return method;
#if defined(OPENHP_WITH_THREADS)
    return work >= kThreadMinWork ? GemvMethod::Multithreaded : GemvMethod::RegisterBlocked;
#else
    (void)work;
    return GemvMethod::RegisterBlocked;
#endif
}

MatvecKernel matvec_kernel(GemvMethod method) {
    switch (method) {
        case GemvMethod::Scalar:            return kernels::matvec_scalar_f32;
        case GemvMethod::Simd:              return kernels::matvec_simd_f32;
        case GemvMethod::Auto:
        case GemvMethod::RegisterBlocked:   return kernels::matvec_blocked_f32;
        case GemvMethod::Multithreaded:
#if defined(OPENHP_WITH_THREADS)
            return parallel::matvec_threaded_f32;
#else
            return kernels::matvec_blocked_f32;
#endif
    }
    return kernels::matvec_blocked_f32;
}

MatvecKernel vecmat_kernel(GemvMethod method) {
    switch (method) {
        case GemvMethod::Scalar:            return kernels::vecmat_scalar_f32;
        case GemvMethod::Simd:              return kernels::vecmat_simd_f32;
        case GemvMethod::Auto:
        case GemvMethod::RegisterBlocked:   return kernels::vecmat_blocked_f32;
        case GemvMethod::Multithreaded:
#if defined(OPENHP_WITH_THREADS)
            return parallel::vecmat_threaded_f32;
#else
            return kernels::vecmat_blocked_f32;
#endif
    }
    return kernels::vecmat_blocked_f32;
}

bool is_transposed_contiguous(const Tensor<float>& t) {
    return t.ndim() == 2 && !t.is_contiguous() && t.transpose(0, 1).is_contiguous();
}

void check_shapes(const Tensor<float>& matrix, const Tensor<float>& vec, std::size_t matrix_dim,
                  const char* rank_message, const char* length_message) {
    if (matrix.ndim() != 2 || vec.ndim() != 1) detail::fail(Error::InvalidArgument, rank_message);
    if (vec.shape()[0] != matrix.shape()[matrix_dim]) detail::fail(Error::InvalidArgument, length_message);
}

} // namespace

Tensor<float> matvec(const Tensor<float>& A, const Tensor<float>& x, GemvMethod method) {
    check_shapes(A, x, 1, "matvec: the matrix must be 2-D and the vector 1-D",
                 "matvec: vector length doesn't match the matrix's columns");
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
    check_shapes(A, x, 0, "vecmat: the matrix must be 2-D and the vector 1-D",
                 "vecmat: vector length doesn't match the matrix's rows");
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