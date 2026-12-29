// Startup helper for the pinned b13791 arm64 release on M3 Pro.
// Compile the embedded sources in sequence before the normal parallel loader
// starts. The reference library, kernel selection and decode path stay intact.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
constexpr const char* modules[] = {
    "argsort", "binbcast", "conv", "fa_aux", "fa_f16", "fa_f32", "fa_f8_e4m3",
    "fa_q4_0", "fa_q4_1", "fa_q5_0", "fa_q5_1", "fa_q8_0", "fa_tensor",
    "fa_vec_f16", "fa_vec_f32", "fa_vec_f8_e4m3", "fa_vec_q4_0", "fa_vec_q4_1",
    "fa_vec_q5_0", "fa_vec_q5_1", "fa_vec_q8_0", "gated_delta_net", "misc",
    "mul_mm", "mul_mm_tensor", "mul_mv", "mul_mv_mma", "norm", "pool", "quantize",
    "reduce", "rope", "softmax", "solve_tri", "ssm", "tri", "unary", "upscale", "wkv"
};
static_assert(std::size(modules) == 39);

NSString* source(const char* module) {
    auto name = std::string("ggml_metallib_") + module;
    auto start = dlsym(RTLD_DEFAULT, (name+"_start").c_str());
    auto end = dlsym(RTLD_DEFAULT, (name+"_end").c_str());
    auto size = uintptr_t(end) - uintptr_t(start);
    // Each module in this build is below 1 MiB. Reject missing or reversed
    // boundaries before constructing a view over the linked library.
    if (!start || !end || !size || size > 1024*1024)
        throw std::runtime_error("Unexpected Metal source bounds for " + name);
    NSString* text = [[NSString alloc] initWithBytes:start length:size encoding:NSUTF8StringEncoding];
    if (!text) throw std::runtime_error("Invalid Metal source for " + name);
    return text;
}
}

void warm_reference_metal() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        // These macros and the default language version match the reference
        // on M3 Pro. A different feature set requires a new validation run.
        if (![device.name isEqualToString:@"Apple M3 Pro"])
            throw std::runtime_error("Serial warmup requires the M3 Pro configuration");
        NSMutableDictionary* prep = [NSMutableDictionary dictionary];
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_BF16"];
        [prep setObject:@"1" forKey:@"GGML_METAL_EMBED_LIBRARY"];
        for (auto module : modules) {
            @autoreleasepool {
                MTLCompileOptions* options = [MTLCompileOptions new];
                options.preprocessorMacros = prep;
                NSError* error = nil;
                if (![device newLibraryWithSource:source(module) options:options error:&error])
                    throw std::runtime_error(std::string("Failed Metal warmup for ") + module);
            }
        }
        std::cerr << "Serial warmup completed for " << std::size(modules) << " libraries\n";
    }
}
