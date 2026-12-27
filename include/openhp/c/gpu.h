/*
* OpenHP-ML GPU backends: C API
*/
#ifndef OPENHP_C_GPU_H
#define OPENHP_C_GPU_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status Codes. */
#define OPENHP_OK 0
#define OPENHP_ERR_UNAVAILABLE 1
#define OPENHP_ERR_TOO_LARGE 2
#define OPENHP_ERR_NO_MEMORY 3
#define OPENHP_ERR_FAILED 4

#define OPENHP_IN_PLACE_A 1u
#define OPENHP_IN_PLACE_B 2u
#define OPENHP_IN_PLACE_C 4u

int openhp_metal_available(void);
int openhp_cuda_available(void);

int openhp_matmul_metal_f32(const float* A, const float* B, float* C,
                            size_t M, size_t N, size_t K, unsigned in_place,
                            const char** reason);
int openhp_matmul_cuda_f32(const float* A, const float* B, float* C,
                           size_t M, size_t N, size_t K, unsigned in_place,
                           const char** reason);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OPENHP_C_GPU_H */