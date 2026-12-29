#import <Metal/Metal.h>
#include "metal.hpp"
#include "shader.hpp"
#include "kmath.hpp"
#include <cstring>
#include <stdexcept>
#include <unistd.h>

namespace spillway {
namespace {
void check(bool success, NSError* error, const char* fallback) {
    if (!success) throw std::runtime_error(error ? error.localizedDescription.UTF8String : fallback);
}
}

struct MetalMatrix::Impl {
    Bytes region;
    bool head;
    unsigned lanes;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> weights, activation, result;

    Impl(Bytes bytes, MetalFormat format) : region(bytes), head(format == MetalFormat::q6_k),
                                           lanes(head ? 16 : 8) {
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
        auto fn = [lib newFunctionWithName:(head ? @"q6_head" : @"q8_matvec")];
        check(fn != nil, nil, "Missing matrix kernel");
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        check(pipeline && pipeline.threadExecutionWidth % lanes == 0, error, "Unsupported SIMD group");
    }

    void reserve(id<MTLBuffer> __strong& buffer, std::size_t size) {
        if (!buffer || buffer.length < size)
            buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        check(buffer != nil, nil, "Metal staging allocation failed");
    }

    template<class T>
    void upload(const std::vector<T>& packed) {
        auto size = packed.size() * sizeof(T);
        reserve(activation, size);
        std::memcpy(activation.contents, packed.data(), size);
    }

    Vec run(Bytes matrix, std::span<const float> x) {
        const auto offset = reinterpret_cast<uintptr_t>(matrix.data()) -
                            reinterpret_cast<uintptr_t>(region.data());
        // INVARIANT: no dispatch may access padding outside the GGUF
        // range, or split a group of quantized weights between rows.
        const auto block_bytes = head ? 210u : 34u;
        if (x.empty() || x.size() % (head ? 256 : 64) || x.size() > UINT32_MAX ||
            offset > region.size() || offset % 4 || matrix.empty() ||
            matrix.size() > region.size()-offset || matrix.size()/block_bytes > UINT32_MAX)
            throw std::invalid_argument("Invalid Metal matrix");
        const auto blocks = static_cast<std::uint32_t>(x.size() / (head ? 256 : 32));
        const auto stride = std::size_t(blocks) * block_bytes;
        if (matrix.size() % stride) throw std::invalid_argument("Incomplete row");
        Vec out(matrix.size()/stride);
        if (head) upload(pack_k(x));
        else upload(pack_q8(x));
        reserve(result, out.size() * sizeof(float));

        auto commands = [queue commandBuffer];
        auto encoder = [commands computeCommandEncoder];
        check(encoder != nil, nil, "Metal encoder unavailable");
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:weights offset:offset atIndex:0];
        [encoder setBuffer:activation offset:0 atIndex:1];
        [encoder setBuffer:result offset:0 atIndex:2];
        [encoder setBytes:&blocks length:sizeof(blocks) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(out.size()*lanes, 1, 1)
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

MetalMatrix::MetalMatrix(Bytes bytes, MetalFormat format) {
    @autoreleasepool { impl_ = std::make_unique<Impl>(bytes, format); }
}
MetalMatrix::~MetalMatrix() = default;
Vec MetalMatrix::multiply(Bytes matrix, std::span<const float> input) {
    @autoreleasepool { return impl_->run(matrix, input); }
}
std::function<Vec(std::span<const float>)> make_metal_head(Bytes matrix) {
    if (matrix.size() != 248320 * 8 * 210)
        throw std::invalid_argument("Unexpected Q6_K vocabulary size");
    // Metal registration starts on a page boundary. Bind just the output
    // pages and leave the 18.125 GiB of routed experts outside this buffer.
    const auto page = static_cast<std::uintptr_t>(getpagesize());
    const auto prefix = reinterpret_cast<std::uintptr_t>(matrix.data()) % page;
    Bytes region(matrix.data() - prefix, matrix.size() + prefix);
    auto gpu = std::make_shared<MetalMatrix>(region, MetalFormat::q6_k);
    return [gpu, matrix](std::span<const float> input) {
        if (input.size() != 2048) throw std::invalid_argument("Invalid vocabulary input");
        return gpu->multiply(matrix, input);
    };
}

} // namespace spillway
