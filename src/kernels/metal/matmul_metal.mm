#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "kernels/kernels.hpp"

namespace openhp::kernels {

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
                             uint2 tid                   [[thread_position_in_threadgroup]]) {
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
};

MetalContext create_context() {
    MetalContext ctx;
    std::string error;
    @autoreleasepool {
        ctx.device = MTLCreateSystemDefaultDevice();
        if (ctx.device == nil) {
            error = "no Metal GPU found";
        } else {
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
                error = "failed to build the matmul kernel";
                if (ns_error != nil) {
                    error += std::string(": ") + ns_error.localizedDescription.UTF8String;
                }
            }
        }
    }
    if (!error.empty()) throw std::runtime_error("Metal: " + error);
    return ctx;
}

MetalContext& context() {
    static MetalContext ctx = create_context();
    return ctx;
}

} // namespace

bool metal_available() noexcept {
    try {
        context();
        return true;
    } catch (...) {
        return false;
    }
}

void matmul_metal_f32(const float* A, const float* B, float* C,
                      std::size_t M, std::size_t N, std::size_t K) {
    if (M == 0 || N == 0) return;
    if (K == 0) {
        std::fill_n(C, M * N, 0.0f);
        return;
    }

    constexpr std::size_t kMax = std::numeric_limits<std::uint32_t>::max();
    if (M > kMax / K || K > kMax / N || M > kMax / N) {
        throw std::invalid_argument("Metal matmul: matrix too large for 32-bit indexing");
    }

    MetalContext& ctx = context();
    const std::size_t a_bytes = M * K * sizeof(float);
    const std::size_t b_bytes = K * N * sizeof(float);
    const std::size_t c_bytes = M * N * sizeof(float);
    const MatmulDims dims{static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(N),
                          static_cast<std::uint32_t>(K)};
    
    std::string error;
    @autoreleasepool {
        id<MTLBuffer> a_buf = [ctx.device newBufferWithBytes:A length:a_bytes
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_buf = [ctx.device newBufferWithBytes:B length:b_bytes
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> c_buf = [ctx.device newBufferWithLength:c_bytes
                                                      options:MTLResourceStorageModeShared];
        if (a_buf == nil || b_buf == nil || c_buf == nil) {
            error = "buffer allocation failed";
        } else {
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
                error = "kernel failed";
                if (cmd.error != nil) {
                    error += std::string(": ") + cmd.error.localizedDescription.UTF8String;
                }
            } else {
                std::memcpy(C, c_buf.contents, c_bytes);
            }
        }
    }
    if (!error.empty()) throw std::runtime_error("Metal matmul: " + error);
}

} // namespace openhp::kernels