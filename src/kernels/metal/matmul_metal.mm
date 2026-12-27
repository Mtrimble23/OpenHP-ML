// Metal backend: matrix multiply on Apple GPUs, behind the C API in
// include/openhp/c/gpu.h. Compiled as Objective-C++ with ARC (-fobjc-arc),
// which releases the Metal objects automatically.
//
// No exceptions: every failure becomes a status code and a static reason
// string, because errors must cross into Rust as plain values.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unistd.h>

#include "openhp/c/gpu.h"

namespace {

constexpr std::size_t kTile = 16;
constexpr const char* kShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant constexpr uint TILE = 16;

struct MatmulDims {
    uint M;
    uint N;
    uint K;
};

kernel void matmul_tiled_f32(device const float* A      [[buffer(0)]],
                             device const float* B      [[buffer(1)]],
                             device float*       C      [[buffer(2)]],
                             constant MatmulDims& d     [[buffer(3)]],
                             uint2 group                [[threadgroup_position_in_grid]],
                             uint2 tid                  [[thread_position_in_threadgroup]]) {
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];

    const uint row = group.y * TILE + tid.y;
    const uint col = group.x * TILE + tid.x;

    float sum = 0.0f;
    const uint tiles = (d.K + TILE - 1) / TILE;
    for (uint t = 0; t < tiles; ++t) {
        const uint a_col = t * TILE + tid.x;
        const uint b_row = t * TILE + tid.y;
        // Out of range threads load 0, so edge tiles don't need special cases
        As[tid.y][tid.x] = (row < d.M && a_col < d.K) ? A[row * d.K + a_col] : 0.0f;
        Bs[tid.y][tid.x] = (b_row < d.K && col < d.N) ? B[b_row * d.N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TILE; ++k) {
            sum = fma(As[tid.y][k], Bs[k][tid.x], sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < d.M && col < d.N) {
        C[row * d.N + col] = sum;
    }
}
)METAL";

struct MatmulDims {
    std::uint32_t M;
    std::uint32_t N;
    std::uint32_t K;
};

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pipeline = nil;
    const char* error = nullptr;
};

MetalContext create_context() {
    MetalContext ctx;
    @autoreleasepool {
        ctx.device = MTLCreateSystemDefaultDevice();
        if (ctx.device == nil) {
            ctx.error = "no Metal GPU found";
            return ctx;
        }
        NSError* ns_error = nil;
        id<MTLLibrary> library = [ctx.device newLibraryWithSource:@(kShaderSource)
                                                          options:nil
                                                            error:&ns_error];
        id<MTLFunction> function = [library newFunctionWithName:@"matmul_tiled_f32"];
        if (function != nil) {
            ctx.pipeline = [ctx.device newComputePipelineStateWithFunction:function
                                                                     error:&ns_error];
        }
        ctx.queue = [ctx.device newCommandQueue];
        if (ctx.pipeline == nil || ctx.queue == nil) {
            if (ns_error != nil) NSLog(@"OpenHP Metal: %@", ns_error.localizedDescription);
            ctx.error = "failed to build the matmul kernel";
        }
    }
    return ctx;
}

const MetalContext& context() {
    static const MetalContext ctx = create_context();
    return ctx;
}

int fail(const char** reason, int status, const char* why) {
    if (reason != nullptr) *reason = why;
    return status;
}

id<MTLBuffer> make_buffer(id<MTLDevice> device, const float* data, std::size_t bytes,
                          bool in_place, bool copy_in) {
    const std::size_t page = static_cast<std::size_t>(getpagesize());
    if (in_place && reinterpret_cast<std::uintptr_t>(data) % page == 0) {
        const std::size_t length = (bytes + page - 1) / page * page;
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:const_cast<float*>(data)
                                                         length:length
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (buffer != nil) return buffer;
    }
    if (copy_in) {
        return [device newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
    }
    return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

}  // namespace

extern "C" int openhp_metal_available(void) {
    return context().error == nullptr;
}

extern "C" int openhp_matmul_metal_f32(const float* A, const float* B, float* C,
                                       size_t M, size_t N, size_t K, unsigned in_place,
                                       const char** reason) {
    const MetalContext& ctx = context();
    if (ctx.error != nullptr) return fail(reason, OPENHP_ERR_UNAVAILABLE, ctx.error);

    if (M == 0 || N == 0) return OPENHP_OK;
    if (K == 0) {
        std::fill_n(C, M * N, 0.0f);
        return OPENHP_OK;
    }

    constexpr std::size_t kMax = std::numeric_limits<std::uint32_t>::max();
    if (M > kMax / K || K > kMax / N || M > kMax / N) {
        return fail(reason, OPENHP_ERR_TOO_LARGE, "matrix too large for 32-bit indexing");
    }

    const std::size_t a_bytes = M * K * sizeof(float);
    const std::size_t b_bytes = K * N * sizeof(float);
    const std::size_t c_bytes = M * N * sizeof(float);
    const MatmulDims dims{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(N),
                          static_cast<std::uint32_t>(K)};

    @autoreleasepool {
        id<MTLBuffer> a_buf = make_buffer(ctx.device, A, a_bytes, (in_place & OPENHP_IN_PLACE_A) != 0, true);
        id<MTLBuffer> b_buf = make_buffer(ctx.device, B, b_bytes, (in_place & OPENHP_IN_PLACE_B) != 0, true);
        id<MTLBuffer> c_buf = make_buffer(ctx.device, C, c_bytes, (in_place & OPENHP_IN_PLACE_C) != 0, false);
        if (a_buf == nil || b_buf == nil || c_buf == nil) {
            return fail(reason, OPENHP_ERR_NO_MEMORY, "GPU buffer allocation failed");
        }

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:b_buf offset:0 atIndex:1];
        [enc setBuffer:c_buf offset:0 atIndex:2];
        [enc setBytes:&dims length:sizeof(dims) atIndex:3];

        const MTLSize groups = MTLSizeMake((N + kTile - 1) / kTile, (M + kTile - 1) / kTile, 1);
        const MTLSize threads = MTLSizeMake(kTile, kTile, 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.status == MTLCommandBufferStatusError) {
            return fail(reason, OPENHP_ERR_FAILED, "the matmul kernel failed on the GPU");
        }
        if (c_buf.contents != C) std::memcpy(C, c_buf.contents, c_bytes);
    }
    return OPENHP_OK;
}