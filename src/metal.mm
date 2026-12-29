#import <Metal/Metal.h>
#include "metal.hpp"
#include "shader.hpp"
#include <cstring>
#include <stdexcept>
#include <unistd.h>

namespace spillway {
namespace {
void check(bool success, NSError* error, const char* fallback) {
    if (!success) throw std::runtime_error(error ? error.localizedDescription.UTF8String : fallback);
}
}

struct MetalQ8::Impl {
    Bytes region;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> weights, activation, result;

    explicit Impl(Bytes bytes) : region(bytes) {
        device = MTLCreateSystemDefaultDevice();
        check(device && device.hasUnifiedMemory, nil, "Requires unified-memory Metal");
        const auto page = static_cast<std::size_t>(getpagesize());
        // Metal requires whole pages. The file mapping already covers the last
        // partial page, but tensor range checks use the unpadded file length.
        if (bytes.empty() || reinterpret_cast<uintptr_t>(bytes.data()) % page ||
            bytes.size() > device.maxBufferLength - (page - 1))
            throw std::invalid_argument("Invalid dense Metal backing region");
        const auto length = ((bytes.size() + page - 1) / page) * page;
        weights = [device newBufferWithBytesNoCopy:const_cast<std::byte*>(bytes.data())
                                            length:length options:MTLResourceStorageModeShared
                                       deallocator:nil];
        check(weights != nil, nil, "Unable to share weights with Metal");
        queue = [device newCommandQueue];
        check(queue != nil, nil, "Metal queue unavailable");

        NSError* error = nil;
        auto* options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        NSString* source = [NSString stringWithUTF8String:shader_source];
        auto lib = [device newLibraryWithSource:source options:options error:&error];
        check(lib != nil, error, "Shader compilation failed");
        auto fn = [lib newFunctionWithName:@"q8_matvec"];
        check(fn != nil, nil, "Missing q8_matvec");
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        check(pipeline && pipeline.threadExecutionWidth % 8 == 0, error, "Unsupported SIMD group");
    }

    void reserve(id<MTLBuffer> __strong& buffer, std::size_t size) {
        if (!buffer || buffer.length < size)
            buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        check(buffer != nil, nil, "Metal staging allocation failed");
    }

    Vec run(Bytes matrix, std::span<const float> x) {
        const auto offset = reinterpret_cast<uintptr_t>(matrix.data()) -
                            reinterpret_cast<uintptr_t>(region.data());
        // INVARIANT: the GPU must see only complete pairs of Q8 blocks in
        // the original mapping. Reject invalid strides before scheduling.
        if (x.empty() || x.size() % 64 || offset > region.size() || offset % 4 ||
            matrix.empty() || matrix.size() > region.size() - offset ||
            matrix.size() % (x.size()/32 * sizeof(Block)) ||
            matrix.size() / sizeof(Block) > UINT32_MAX)
            throw std::invalid_argument("Invalid Q8 Metal matrix");
        auto packed = pack_q8(x);
        const auto blocks = static_cast<std::uint32_t>(packed.size());
        const auto stride = blocks * sizeof(Block);
        Vec out(matrix.size() / stride);
        reserve(activation, stride);
        reserve(result, out.size() * sizeof(float));
        std::memcpy(activation.contents, packed.data(), stride);

        auto commands = [queue commandBuffer];
        auto encoder = [commands computeCommandEncoder];
        check(encoder != nil, nil, "Metal encoder unavailable");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:weights offset:offset atIndex:0];
        [encoder setBuffer:activation offset:0 atIndex:1];
        [encoder setBuffer:result offset:0 atIndex:2];
        [encoder setBytes:&blocks length:sizeof(blocks) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(out.size()*8, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        // The CPU consumes the result immediately. A completion fence protects
        // both the readback and the next reuse of the shared activation buffer.
        [commands waitUntilCompleted];
        check(commands.status == MTLCommandBufferStatusCompleted, commands.error, "Metal dispatch failed");
        std::memcpy(out.data(), result.contents, out.size() * sizeof(float));
        return out;
    }
};

MetalQ8::MetalQ8(Bytes bytes) {
    @autoreleasepool { impl_ = std::make_unique<Impl>(bytes); }
}
MetalQ8::~MetalQ8() = default;
Vec MetalQ8::multiply(Bytes matrix, std::span<const float> input) {
    @autoreleasepool { return impl_->run(matrix, input); }
}
} // namespace spillway
