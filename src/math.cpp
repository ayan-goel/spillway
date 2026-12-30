#include "math.hpp"
#ifdef __APPLE__
#include "parallel.hpp"
#endif

#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace spillway {
namespace {

Block load(const std::byte* src) {
    Block b;
    std::memcpy(&b, src, sizeof(b));
    return b;
}

Block quantize(const float* x) {
    float peak = 0;
    for (int j = 0; j < 32; ++j) {
        if (!std::isfinite(x[j])) throw std::invalid_argument("Nonfinite activation");
        peak = std::max(peak, std::abs(x[j]));
    }
    Block block{};
    if (peak == 0) return block;
    // Match the CPU reference's symmetric signed activation range. Round the
    // stored scale to half precision only after computing the float multiplier.
    const float scale = peak / 127.0f;
    block.scale = static_cast<_Float16>(scale);
    if (!std::isfinite(static_cast<float>(block.scale)))
        throw std::invalid_argument("Activation scale overflow");
    if (block.scale == 0) return block;
    const float inv = 1.0f / scale;
    for (int j = 0; j < 32; ++j)
        block.values[j] = static_cast<std::int8_t>(std::nearbyint(x[j] * inv));
    return block;
}

} // namespace

float exp_approx(float x) {
    // Match the ggml b13791 ARM exponential polynomial (ggml-cpu/vec.h,
    // third_party/ggml-LICENSE.txt). Even one ulp can change Q8 block rounding.
    if (std::abs(x) > 85.0f) return std::exp(x);
    const float n = std::fma(x, 0x1.715476p+0f, 0x1.8p23f) - 0x1.8p23f;
    const float r = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const float square = r * r;
    const float low = std::fma(0x1.555e66p-3f, r, 0x1.fffdb6p-2f);
    const float high = std::fma(0x1.0e4020p-7f, r, 0x1.573e2ep-5f);
    const float tail = std::fma(std::fma(high, square, low), square, 0x1.ffffecp-1f * r);
    return std::ldexp(1.0f + tail, static_cast<int>(n));
}

float silu(float value) {
    return value / (1.0f + exp_approx(-value));
}

Vec decode_q8(Bytes blocks) {
    if (blocks.size() % sizeof(Block)) throw std::invalid_argument("Incomplete Q8_0 block");
    Vec result(blocks.size() / sizeof(Block) * 32);
    for (std::size_t i = 0; i < result.size() / 32; ++i) {
        auto b = load(blocks.data() + i * sizeof(Block));
        for (int j = 0; j < 32; ++j)
            result[i * 32 + j] = static_cast<float>(b.scale) * b.values[j];
    }
    return result;
}

std::vector<Block> pack_q8(std::span<const float> input) {
    if (input.empty() || input.size() % 32) throw std::invalid_argument("Invalid input width");
    const auto blocks = input.size() / 32;

    // Quantize once per input. Every output row reuses these blocks, so the
    // inner loop needs no full-size floating-point copy of the weight matrix.
    std::vector<Block> x(blocks);
    for (std::size_t k = 0; k < blocks; ++k) x[k] = quantize(input.data() + k * 32);
    return x;
}

namespace {
void multiply_rows(Bytes matrix, std::span<const Block> x, std::span<float> out,
                   std::size_t begin, std::size_t end) {
    const auto blocks = x.size();
    const auto stride = blocks * sizeof(Block);
    for (std::size_t i = begin; i < end; ++i) {
        const auto* row = matrix.data() + i * stride;
        float sum = 0;
        std::size_t k = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        // Match the b13791 ARM CPU reduction order. A different float sum can
        // round an activation across a quantization boundary in the next layer.
        float32x4_t lanes[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
        for (; k < blocks - blocks % 2; ++k) {
            auto b = load(row + k * sizeof(Block));
            auto dot = vdotq_s32(vdupq_n_s32(0), vld1q_s8(b.values), vld1q_s8(x[k].values));
            dot = vdotq_s32(dot, vld1q_s8(b.values + 16), vld1q_s8(x[k].values + 16));
            float scale = float(b.scale) * float(x[k].scale);
            lanes[k % 2] = vfmaq_n_f32(lanes[k % 2], vcvtq_f32_s32(dot), scale);
        }
        sum = vaddvq_f32(lanes[0]) + vaddvq_f32(lanes[1]);
#endif
        for (; k < blocks; ++k) {
            const auto b = load(row + k * sizeof(Block));
            int dot = 0;
            for (int j = 0; j < 32; ++j) dot += b.values[j] * x[k].values[j];
            sum += dot * (static_cast<float>(b.scale) * static_cast<float>(x[k].scale));
        }
        out[i] = sum;
    }
}
}

Vec matvec_q8(Bytes matrix, std::span<const float> input) {
    return matvec_q8_split(matrix, input, 1);
}

Vec matvec_q8_split(Bytes matrix, std::span<const float> input, unsigned workers) {
    const auto x = pack_q8(input);
    const auto stride = x.size() * sizeof(Block);
    if (matrix.empty() || matrix.size() % stride) throw std::invalid_argument("Incomplete Q8_0 row");
    if (!workers || workers > 8) throw std::invalid_argument("Unsupported row partition");
    Vec out(matrix.size() / stride);
#ifdef __APPLE__
    // Pack once and split only the output rows. Every dot product retains
    // the serial accumulation order, including the unpaired last block.
    const auto count = std::min<std::size_t>(workers, out.size());
    parallel_eight(count, [&](std::size_t i) {
        multiply_rows(matrix, x, out, out.size()*i/count, out.size()*(i+1)/count);
    });
#else
    multiply_rows(matrix, x, out, 0, out.size());
#endif
    return out;
}

void rms_norm(std::span<float> values, std::span<const float> weights, float epsilon) {
    if (values.empty() || values.size() != weights.size())
        throw std::invalid_argument("RMSNorm shape mismatch");
    double sum = 0;
    for (float v : values) sum += static_cast<double>(v * v);
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / values.size()) + epsilon);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = (values[i] * scale) * weights[i];
}

} // namespace spillway
