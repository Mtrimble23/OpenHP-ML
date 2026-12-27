#include "openhp/c/gpu.h"

namespace {

int unavailable(const char** reason, const char* why) {
    if (reason != nullptr) *reason = why;
    return OPENHP_ERR_UNAVAILABLE;
}

} // namespace

extern "C" {

#if !defined(OPENHP_WITH_METAL)
int openhp_metal_available(void) { return 0; }
int openhp_matmul_metal_f32(const float*, const float*, float*, size_t, size_t, size_t,
                            unsigned, const char** reason) {
    return unavailable(reason, "this build has no Metal backend (Apple only, `metal` feature)");
}
#endif

#if !defined(OPENHP_WITH_CUDA)
int openhp_cuda_available(void) { return 0; }
int openhp_matmul_cuda_f32(const float*, const float*, float*, size_t, size_t, size_t,
                           unsigned, const char** reason) {
    return unavailable(reason, "this build has no CUDA backend (build with the `cuda` feature)");
}
#endif

} // extern "C"